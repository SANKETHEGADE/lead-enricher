"""External web search behind one interface, with a provider fallback chain.

Order: Tavily (``TAVILY_API_KEY``) -> SerpAPI (``SERPAPI_API_KEY``) -> DuckDuckGo via ``ddgs`` (no key).
A provider that errors, times out or returns nothing hands over to the next one; if all fail the caller gets
a structured, non-raising :class:`SearchResponse` with ``error`` set. Every hit keeps its source URL so the
verifier can audit provenance.

The keyless ``ddgs`` path is flaky per engine (a query can fail on DuckDuckGo and Bing yet succeed on
Google or Mojeek), so :class:`DuckDuckGoProvider` tries a configurable list of engines in order within one
time budget. Result titles are cleaned of a parser artefact where two results' titles arrive glued together
("Ann Lee - Acme | LinkedInBob Ray - CTO ..."), which would otherwise attribute one person's text to another.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import httpx

from lead_enricher.config import Settings

TAVILY_ENDPOINT: Final[str] = "https://api.tavily.com/search"
SERPAPI_ENDPOINT: Final[str] = "https://serpapi.com/search.json"
_MAX_SNIPPET_CHARS: Final[int] = 500
_MAX_TITLE_CHARS: Final[int] = 140
# Camel-case brands whose internal capital is not a glued-title boundary.
_PROTECTED_WORDS_RE: Final[re.Pattern[str]] = re.compile(
    r"LinkedIn|YouTube|GitHub|GitLab|PayPal|TikTok|WhatsApp|PostgreSQL|MySQL|GraphQL|OpenAI|HubSpot|JavaScript|"
    r"TypeScript|SaaS|PaaS|iOS|macOS|DevOps|WordPress|DeepMind|PlayStation|SoundCloud|DoorDash|SpaceX|FinTech|"
    r"eCommerce|iPhone|eBay|OAuth|NoSQL|DynamoDB|MongoDB|BigQuery|CloudFlare|DataDog|ClickHouse|SendGrid|IaaS|"
    r"BaaS|DaaS"
)
# A capitalised word glued on ("LinkedInBob"), a one-letter word glued on ("LinkedInI am", "LinkedInA guide";
# never "U.S.A " or an acronym such as "APIs"), or an ellipsis glued to a capital ("...Bob").
_GLUED_BOUNDARY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<=[a-z0-9)\].!?])(?=[A-Z][a-z])|(?<=[a-z0-9)\]])(?=[IA]\s|I['’][a-z])|(?:\.\.\.|…)(?=[A-Z])"
)
_TITLE_SEPARATOR_RE: Final[re.Pattern[str]] = re.compile(r"\s[-|·–—]\s")
_MAX_DDGS_THREADS: Final[int] = 2


class SearchProviderError(Exception):
    """A provider could not answer (bad key, rate limit, network, malformed payload)."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    title: str
    url: str
    snippet: str
    provider: str


@dataclass(slots=True)
class SearchResponse:
    query: str
    provider: str | None = None
    hits: list[SearchHit] = field(default_factory=list)
    error: str | None = None
    attempts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.hits)


class SearchProvider(Protocol):
    name: str

    async def search(self, query: str, max_results: int) -> list[SearchHit]: ...


def _clean(value: object, limit: int = _MAX_SNIPPET_CHARS) -> str:
    return " ".join(str(value or "").split())[:limit]


def clean_title(value: object) -> str:
    """Normalise a result title and cut it at the first point where a second title was glued on.

    A boundary is a lower-case letter, digit or closing punctuation immediately followed by a capitalised
    word ("LinkedInBob") or by the one-letter words "I" / "A" ("LinkedInI am ..."), or an ellipsis glued
    to a capital ("...Bob"). Acronyms ("API", "CTO") are never split. It only counts when the text before it
    already looks like a complete title (it contains a " - " / " | " separator) and it is not inside a
    camel-case brand such as LinkedIn or GitHub, or a Mc/Mac surname.
    """
    title = _clean(value, 400)
    protected = [match.span() for match in _PROTECTED_WORDS_RE.finditer(title)]
    for match in _GLUED_BOUNDARY_RE.finditer(title):
        cut = match.start()
        if any(start < cut < end for start, end in protected):
            continue
        word_start = max(title.rfind(" ", 0, cut), title.rfind("-", 0, cut)) + 1
        if title[word_start:cut] in ("Mc", "Mac", "O", "De", "Di", "Le", "La", "Van", "Von"):
            continue
        head = title[:cut].rstrip(" .…")
        if _TITLE_SEPARATOR_RE.search(head):
            title = head
            break
    return title[:_MAX_TITLE_CHARS].rstrip()


def _hits_from_rows(
    rows: object, provider: str, *, url_key: str, snippet_key: str, max_results: int
) -> list[SearchHit]:
    if not isinstance(rows, list):
        raise SearchProviderError(f"{provider}: unexpected response shape")
    hits: list[SearchHit] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = _clean(row.get(url_key), 500)
        if not url.startswith(("http://", "https://")):
            continue
        hits.append(SearchHit(clean_title(row.get("title")), url, _clean(row.get(snippet_key)), provider))
        if len(hits) >= max_results:
            break
    return hits


class TavilyProvider:
    name = "tavily"

    def __init__(self, api_key: str, http_client: httpx.AsyncClient, timeout_s: float) -> None:
        self._api_key = api_key
        self._http = http_client
        self._timeout = timeout_s

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        try:
            response = await self._http.post(
                TAVILY_ENDPOINT,
                json={"query": query, "max_results": max_results, "search_depth": "basic"},
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchProviderError(f"tavily: {type(exc).__name__}: {str(exc)[:160]}") from exc
        rows = payload.get("results") if isinstance(payload, dict) else None
        return _hits_from_rows(rows, self.name, url_key="url", snippet_key="content", max_results=max_results)


class SerpApiProvider:
    name = "serpapi"

    def __init__(self, api_key: str, http_client: httpx.AsyncClient, timeout_s: float) -> None:
        self._api_key = api_key
        self._http = http_client
        self._timeout = timeout_s

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        try:
            response = await self._http.get(
                SERPAPI_ENDPOINT,
                params={"engine": "google", "q": query, "num": max_results, "api_key": self._api_key},
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Never echo the exception text for SerpAPI: the request URL carries the API key.
            raise SearchProviderError(f"serpapi: {type(exc).__name__}") from exc
        if isinstance(payload, dict) and payload.get("error"):
            raise SearchProviderError(f"serpapi: {_clean(payload.get('error'), 160)}")
        rows = payload.get("organic_results") if isinstance(payload, dict) else None
        return _hits_from_rows(rows, self.name, url_key="link", snippet_key="snippet", max_results=max_results)


class DuckDuckGoProvider:
    """Zero-key fallback using the ``ddgs`` package (synchronous, so each attempt runs in a worker thread).

    ``backends`` are ``ddgs`` engine names tried in order until one returns rows; all attempts together
    stay within about twice the per-query timeout, and each attempt's own ``DDGS`` timeout is bounded by
    what is left of that budget. ``ddgs`` is synchronous, so at most ``_MAX_DDGS_THREADS`` queries of one
    provider run in worker threads at a time (parallel tool calls and backfill searches would otherwise pile
    up threads that outlive their timeouts).
    """

    name = "duckduckgo"

    def __init__(self, timeout_s: float, backends: tuple[str, ...] = ("auto",)) -> None:
        self._timeout = timeout_s
        self._backends = backends or ("auto",)
        self._threads = asyncio.Semaphore(_MAX_DDGS_THREADS)

    def _search_sync(
        self, query: str, max_results: int, backend: str = "auto", timeout_s: float | None = None
    ) -> list[dict[str, Any]]:
        from ddgs import DDGS

        timeout = max(1, int(timeout_s if timeout_s is not None else self._timeout))
        return list(DDGS(timeout=timeout).text(query, max_results=max_results, backend=backend))

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        deadline = time.monotonic() + self._timeout * (1 if len(self._backends) == 1 else 2) + 2
        failures: list[str] = []
        for backend in self._backends:
            remaining = deadline - time.monotonic()
            if remaining <= 0.5:
                failures.append(f"{backend}: skipped (time budget spent)")
                break
            try:
                await asyncio.wait_for(self._threads.acquire(), timeout=remaining)
            except TimeoutError:
                failures.append(f"{backend}: skipped (no free search thread)")
                break
            remaining = deadline - time.monotonic()
            attempt_s = max(1.0, min(self._timeout, remaining))
            worker = asyncio.ensure_future(asyncio.to_thread(self._search_sync, query, max_results, backend, attempt_s))
            worker.add_done_callback(self._release_thread)  # held until the thread really ends
            try:
                rows = await asyncio.wait_for(asyncio.shield(worker), timeout=max(0.5, remaining))
            except TimeoutError:
                failures.append(f"{backend}: timed out")
                continue
            except Exception as exc:  # ddgs raises its own hierarchy plus transport errors
                detail = str(exc)
                if "no results found" in detail.lower():
                    failures.append(f"{backend}: no results")
                else:
                    failures.append(f"{backend}: {type(exc).__name__}: {detail[:120]}")
                continue
            hits = _hits_from_rows(rows, self.name, url_key="href", snippet_key="body", max_results=max_results)
            if hits:
                return hits
            failures.append(f"{backend}: no results")
        if failures and all(failure.endswith(": no results") for failure in failures):
            engines = ", ".join(failure.split(": ", 1)[0] for failure in failures)
            raise SearchProviderError(f"duckduckgo: no results ({engines})")
        if len(self._backends) == 1 and failures:
            raise SearchProviderError(f"duckduckgo: {failures[0].split(': ', 1)[1]}")
        raise SearchProviderError(f"duckduckgo: {'; '.join(failures)}"[:400])

    def _release_thread(self, worker: asyncio.Future[list[dict[str, Any]]]) -> None:
        self._threads.release()
        if not worker.cancelled():
            worker.exception()  # an abandoned attempt's error is already reported; don't log it as unhandled


class SearchClient:
    """Tries each provider in order and returns the first non-empty result set."""

    def __init__(self, providers: list[SearchProvider], max_results: int = 5) -> None:
        self._providers = providers
        self._max_results = max_results

    @property
    def provider_names(self) -> list[str]:
        return [provider.name for provider in self._providers]

    async def search(self, query: str) -> SearchResponse:
        response = SearchResponse(query=query)
        cleaned = " ".join(query.split())[:300]
        if not cleaned:
            response.error = "empty query"
            return response
        for provider in self._providers:
            try:
                hits = await provider.search(cleaned, self._max_results)
            except SearchProviderError as exc:
                response.attempts.append(str(exc))
                continue
            if hits:
                response.provider = provider.name
                response.hits = hits
                return response
            response.attempts.append(f"{provider.name}: no results")
        response.error = "; ".join(response.attempts) or "no search provider configured"
        return response


def build_search_client(settings: Settings, http_client: httpx.AsyncClient) -> SearchClient:
    """Assemble the provider chain from whichever keys are configured; DuckDuckGo is always last."""
    providers: list[SearchProvider] = []
    if settings.tavily_api_key and settings.tavily_api_key.get_secret_value().strip():
        providers.append(
            TavilyProvider(settings.tavily_api_key.get_secret_value().strip(), http_client, settings.search_timeout_s)
        )
    if settings.serpapi_api_key and settings.serpapi_api_key.get_secret_value().strip():
        providers.append(
            SerpApiProvider(settings.serpapi_api_key.get_secret_value().strip(), http_client, settings.search_timeout_s)
        )
    backends = tuple(name.strip() for name in settings.ddgs_backends.split(",") if name.strip())
    providers.append(DuckDuckGoProvider(settings.search_timeout_s, backends))
    return SearchClient(providers, settings.search_max_results)
