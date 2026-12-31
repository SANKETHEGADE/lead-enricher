"""Tool definitions (strict JSON schemas) and their Python implementations.

The four tools the navigator can call are declared in :data:`TOOL_DEFINITIONS`. Each sets ``strict: True``,
``additionalProperties: False`` and an explicit ``required`` list, and none uses ``minimum`` / ``maximum`` /
``minLength`` / ``maxLength`` - :func:`find_strict_schema_violations` enforces that at import time.

:class:`ToolExecutor` runs a tool call against the per-domain :class:`ResearchState`. All budget checks and
reservations happen synchronously before the first ``await``, so parallel tool calls in one model turn can
never overshoot ``max_pages`` or ``max_searches``.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Final, Literal

from anthropic.types import ToolParam
from pydantic import BaseModel, ConfigDict, ValidationError

from lead_enricher.agent.errors import FatalAPIError
from lead_enricher.agent.state import Conclusion, FetchFailure, PageRecord, ResearchState, SearchRecord
from lead_enricher.config import Settings
from lead_enricher.evidence import (
    is_abbreviated_name,
    llms_txt_preamble,
    profile_title_name,
    render_page_observation,
    render_search_block,
)
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.prompts import wrap_untrusted
from lead_enricher.scraper.browser import FetchResult, PageFetcher
from lead_enricher.scraper.cleaner import LinkRef, PageMetrics, content_fingerprint, process_page
from lead_enricher.scraper.discovery import (
    Candidate,
    SiteMap,
    build_candidates,
    classify_path,
    probe_high_signal_paths,
    read_child_sitemaps,
    read_root_resources,
)
from lead_enricher.scraper.extractors import extract_emails
from lead_enricher.scraper.urls import brand_label, canonical_key
from lead_enricher.tools.search import SearchClient

TriageFn = Callable[[str, list[Candidate]], Awaitable[list[Candidate] | None]]

DISCOVER_SITE_MAP: Final[str] = "discover_site_map"
FETCH_PAGE: Final[str] = "fetch_page_playwright"
SEARCH_WEB: Final[str] = "search_external_web"
CONCLUDE: Final[str] = "conclude_research"

_FORBIDDEN_SCHEMA_KEYWORDS: Final[frozenset[str]] = frozenset({"minimum", "maximum", "minLength", "maxLength"})
_EMAIL_PAGE_TYPES: Final[frozenset[str]] = frozenset({"contact", "legal", "security", "press", "about"})
_LEADERSHIP_PAGE_TYPES: Final[frozenset[str]] = frozenset({"leadership", "team", "about"})
_GATE_MIN_SECONDS: Final[float] = 25.0
# Words that show a page actually names leaders, not merely that its path looks like /about.
_LEADER_ROLE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:co-?founders?|founders?|ceo|cto|coo|cfo|chief [a-z]+ officer|president|managing director)\b",
    re.IGNORECASE,
)

TOOL_DEFINITIONS: Final[tuple[ToolParam, ...]] = (
    {
        "name": DISCOVER_SITE_MAP,
        "description": (
            "Map the target company's website. Renders the homepage in a headless browser, reads robots.txt, "
            "sitemap.xml and llms.txt, and returns the homepage content plus a ranked list of candidate pages "
            "(about, team, leadership, contact, pricing, security ...). Call this first, exactly once per "
            "domain, before any fetch_page_playwright call."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": FETCH_PAGE,
        "description": (
            "Fetch one page of the target company's website with a headless browser and return its cleaned "
            "content together with the e-mail addresses, LinkedIn profiles, social links and contact forms "
            "harvested from the full page (navigation and footer included). Use it for pages likely to hold "
            "missing overview, ICP, contact or leadership information. Only URLs on the target domain are "
            "accepted; login/signup pages, files and documentation are rejected. Call it several times in one "
            "turn to fetch pages in parallel."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Absolute URL or site-relative path on the target domain, e.g. /about.",
                },
                "purpose": {
                    "type": "string",
                    "description": "Which missing information this page is expected to provide.",
                },
            },
            "required": ["url", "purpose"],
            "additionalProperties": False,
        },
    },
    {
        "name": SEARCH_WEB,
        "description": (
            "Search the public web. Use it only when the company's own pages leave leadership names, founder "
            "LinkedIn profile URLs or core company facts missing, or when the site blocked the crawl. Write "
            "one targeted query per call, such as '<Company> founders CEO LinkedIn'. Each result is returned "
            "with its source URL. The per-domain search budget is small (two or three queries)."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A single focused web-search query."},
                "purpose": {
                    "type": "string",
                    "enum": ["leadership_linkedin", "company_details", "contact_info"],
                    "description": "The gap this search is meant to fill.",
                },
            },
            "required": ["query", "purpose"],
            "additionalProperties": False,
        },
    },
    {
        "name": CONCLUDE,
        "description": (
            "End the research phase. Call this when the collected evidence covers the company overview, the "
            "ideal customer profile, contact points and leadership, or when the budget is nearly spent. The "
            "extractor then writes the record from everything the tools fetched."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Two or three sentences on what was found and where.",
                },
                "leadership_found": {
                    "type": "boolean",
                    "description": "True if at least one founder or executive was identified.",
                },
                "unresolved_gaps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Information that could not be found, e.g. 'founder LinkedIn URLs'.",
                },
            },
            "required": ["summary", "leadership_found", "unresolved_gaps"],
            "additionalProperties": False,
        },
    },
)


def find_strict_schema_violations(tools: tuple[ToolParam, ...] | list[ToolParam]) -> list[str]:
    """List every way a tool definition breaks the strict-schema rules (empty list = compliant)."""
    problems: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for keyword in _FORBIDDEN_SCHEMA_KEYWORDS & node.keys():
                problems.append(f"{path}: forbidden keyword '{keyword}'")
            if node.get("type") == "object":
                if node.get("additionalProperties") is not False:
                    problems.append(f"{path}: object must set additionalProperties to false")
                required = node.get("required")
                properties = node.get("properties", {})
                if not isinstance(required, list):
                    problems.append(f"{path}: object must declare an explicit 'required' array")
                elif isinstance(properties, dict) and set(required) != set(properties):
                    problems.append(f"{path}: 'required' must list every property")
            for key, value in node.items():
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]")

    for tool in tools:
        name = str(tool.get("name", "<unnamed>"))
        if tool.get("strict") is not True:
            problems.append(f"{name}: strict must be True")
        walk(tool.get("input_schema"), f"{name}.input_schema")
    return problems


_violations = find_strict_schema_violations(TOOL_DEFINITIONS)
if _violations:  # pragma: no cover - guards against a bad edit to the schemas above
    raise RuntimeError(f"tool schemas are not strict-compliant: {_violations}")


def build_tools(*, search_enabled: bool) -> list[ToolParam]:
    """The tool list for one run. Fixed for the whole run, so the cached prefix never changes mid-run."""
    return [tool for tool in TOOL_DEFINITIONS if search_enabled or tool["name"] != SEARCH_WEB]


# --------------------------------------------------------------------------------------
# Tool inputs (validated again client-side: strict mode is a server guarantee, not a reason to trust)
# --------------------------------------------------------------------------------------


class _ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DiscoverInput(_ToolInput):
    pass


class FetchPageInput(_ToolInput):
    url: str
    purpose: str


class SearchInput(_ToolInput):
    query: str
    purpose: Literal["leadership_linkedin", "company_details", "contact_info"]


class ConcludeInput(_ToolInput):
    summary: str
    leadership_found: bool
    unresolved_gaps: list[str]


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """Result of one tool call: the text for the ``tool_result`` block plus loop-control flags."""

    content: str
    is_error: bool = False
    productive: bool = True
    concluded: bool = False


def _error(message: str) -> ToolOutcome:
    return ToolOutcome(message, is_error=True, productive=False)


# --------------------------------------------------------------------------------------
# Executor
# --------------------------------------------------------------------------------------


class ToolExecutor:
    def __init__(
        self,
        state: ResearchState,
        fetcher: PageFetcher,
        search: SearchClient | None,
        settings: Settings,
        reporter: RunReporter,
        tracker: CostTracker,
        triage: TriageFn | None = None,
    ) -> None:
        self._state = state
        self._fetcher = fetcher
        self._search = search
        self._settings = settings
        self._reporter = reporter
        self._tracker = tracker
        self._triage = triage

    async def execute(self, name: str, tool_input: object) -> ToolOutcome:
        """Run one tool call. Every failure becomes an ``is_error`` outcome the model can read.

        Cancellation and :class:`FatalAPIError` (e.g. a triage call with a bad key or model id) propagate
        instead, so the orchestrator can abort the remaining domains.
        """
        try:
            if name == DISCOVER_SITE_MAP:
                DiscoverInput.model_validate(tool_input)
                return await self._discover()
            if name == FETCH_PAGE:
                fetch_input = FetchPageInput.model_validate(tool_input)
                return await self._fetch_page(fetch_input.url)
            if name == SEARCH_WEB:
                search_input = SearchInput.model_validate(tool_input)
                return await self._search_web(search_input.query, search_input.purpose)
            if name == CONCLUDE:
                conclude_input = ConcludeInput.model_validate(tool_input)
                return self._conclude(conclude_input)
        except ValidationError as exc:
            return _error(f"status: invalid_input\ndetail: {exc.error_count()} validation error(s) in tool input")
        except (asyncio.CancelledError, FatalAPIError):
            raise
        except Exception as exc:
            self._state.warn(f"tool {name} failed: {type(exc).__name__}: {str(exc)[:160]}")
            return _error(f"status: error\ndetail: {name} failed internally ({type(exc).__name__})")
        return _error(f"status: error\ndetail: unknown tool '{name}'")

    # -- discover_site_map --------------------------------------------------------------------
    async def _discover(self) -> ToolOutcome:
        state = self._state
        if state.site_map is not None:
            return ToolOutcome(
                "status: already_done\ndetail: discover_site_map already ran for this domain.\n"
                + self._render_candidates(state.site_map),
                productive=False,
            )
        scope = state.scope
        resources = await read_root_resources(self._fetcher, scope)
        if self._settings.respect_robots_txt and resources.robots is not None:
            scope.robots = resources.robots

        homepage_url = f"{scope.preferred_origin}/"
        homepage_section: str
        homepage_status = "robots_disallowed"
        homepage_links: list[LinkRef] = []
        decision = scope.check("/")
        if not decision.allowed:
            state.failures.append(FetchFailure(homepage_url, "blocked", None, "robots.txt disallows the homepage"))
            state.warn("robots.txt disallows crawling the homepage")
            homepage_section = "homepage: not fetched (robots.txt disallows it)"
        else:
            key = canonical_key(decision.url)
            state.visited_keys.add(key)
            state.fetch_attempts += 1
            state.pages_reserved += 1
            result = await self._fetcher.fetch(decision.url)
            if result.ok:
                adopted = scope.adopt_origin(result.final_url)
                if adopted:
                    message = f"homepage redirected to {adopted}; treating it as the same site"
                    state.warn(message)
                    self._reporter.fallback(state.domain, message)
                elif scope.foreign_redirect:
                    message = (
                        f"homepage redirected to unrelated domain {scope.foreign_redirect}; not adopted, so its "
                        "content is not attributed to this company"
                    )
                    state.warn(message)
                    self._reporter.warning(state.domain, message)
            outcome, page = await self._absorb_fetch(result)
            homepage_status = result.status
            homepage_section = outcome.content
            if page is not None and page.harvest is not None:
                homepage_links = page.harvest.internal_links
                homepage_url = page.url

        # Child sitemaps are filtered by the scope the homepage settled (a redirect to the real origin).
        await read_child_sitemaps(self._fetcher, scope, resources)
        notes = list(resources.notes)
        if resources.llms_text:
            self._record_llms_txt(resources.llms_url, resources.llms_text)

        known_keys = {canonical_key(link.url) for link in homepage_links}
        known_keys.update(canonical_key(url) for url in resources.sitemap_urls[:2000])
        probes = await probe_high_signal_paths(self._fetcher, scope, known_keys)
        candidates = build_candidates(
            scope,
            homepage_links=homepage_links,
            sitemap_urls=resources.sitemap_urls,
            llms_links=resources.llms_links,
            probe_results=probes,
            exclude_keys=set(state.visited_keys),
            limit=self._settings.triage_candidate_limit,
        )
        triaged = False
        if self._triage is not None and len(candidates) > self._settings.site_map_candidate_limit:
            ranked = await self._triage(state.domain, candidates)
            if ranked:
                candidates = ranked
                triaged = True
            else:
                notes.append("triage unavailable; candidates ranked by URL heuristics")
                state.warn("site-map triage gave no ranking; candidates ranked by URL heuristics")
        candidates = candidates[: self._settings.site_map_candidate_limit]

        site_map = SiteMap(
            domain=state.domain,
            homepage_url=homepage_url,
            homepage_status=homepage_status,
            blocked=homepage_status == "blocked",
            candidates=candidates,
            sitemap_url_count=len(resources.sitemap_urls),
            llms_txt_found=bool(resources.llms_text),
            robots_found=resources.robots_found,
            triaged=triaged,
            notes=notes,
        )
        state.site_map = site_map
        self._reporter.tool(
            state.domain,
            DISCOVER_SITE_MAP,
            f"homepage={homepage_status} sitemap_urls={site_map.sitemap_url_count} "
            f"llms.txt={'yes' if site_map.llms_txt_found else 'no'} candidates={len(candidates)}"
            f"{' (llm-triaged)' if triaged else ''}",
            ok=homepage_status == "ok",
        )

        parts = [
            f"status: {'ok' if homepage_status == 'ok' else 'partial'}",
            f"domain: {state.domain}",
            f"sitemap_urls_found: {site_map.sitemap_url_count}",
            f"llms_txt: {'found - stored in full as evidence' if site_map.llms_txt_found else 'not found'}",
            f"robots_txt: {'found' if site_map.robots_found else 'not found'}",
        ]
        preamble = llms_txt_preamble(resources.llms_text, state.estimator) if resources.llms_text else ""
        if site_map.blocked:
            parts.append(
                "note: the homepage is blocked by bot protection. Do not retry it. Try the candidates below "
                "once at most, then rely on search_external_web."
            )
        if preamble:
            parts.append("")
            parts.append("== llms.txt (opening) ==")
            parts.append(wrap_untrusted(preamble, source_type="on_site", kind="llms_txt", url=resources.llms_url))
        parts.append("")
        parts.append("== homepage ==")
        parts.append(homepage_section)
        parts.append("")
        parts.append(self._render_candidates(site_map))
        return ToolOutcome("\n".join(parts), is_error=False, productive=state.has_evidence or bool(candidates))

    def _render_candidates(self, site_map: SiteMap) -> str:
        if not site_map.candidates:
            return "== candidate pages ==\n(none discovered)"
        lines = [
            f"- [{candidate.priority}] {candidate.url} | type={candidate.page_type} | "
            f"seen_in={'+'.join(candidate.sources)}"
            + (f" | label={candidate.label}" if candidate.label else "")
            + (f" | why={candidate.reason}" if candidate.reason else "")
            for candidate in site_map.candidates
        ]
        ranking = "ranked by the triage model" if site_map.triaged else "ranked by URL heuristics"
        return f"== candidate pages ({ranking}) ==\n" + wrap_untrusted("\n".join(lines), source_type="on_site_links")

    def _record_llms_txt(self, url: str, text: str) -> None:
        state = self._state
        cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
        fingerprint = content_fingerprint(cleaned)
        if not cleaned or fingerprint in state.content_hashes:
            return
        metrics = PageMetrics(
            url=url,
            raw_html_bytes=len(text.encode("utf-8", errors="replace")),
            clean_markdown_chars=len(cleaned),
            raw_tokens_est=state.estimator.count(text),
            clean_tokens_est=state.estimator.count(cleaned),
        )
        state.content_hashes[fingerprint] = url
        state.visited_keys.add(canonical_key(url))
        state.pages.append(
            PageRecord(
                url=url,
                requested_url=url,
                kind="llms_txt",
                title="llms.txt",
                markdown=cleaned,
                harvest=None,
                metrics=metrics,
                content_hash=fingerprint,
                fetch_method="httpx",
                http_status=200,
            )
        )
        self._reporter.info(state.domain, f"llms.txt found ({len(cleaned):,} chars) - stored as evidence")

    # -- fetch_page_playwright ----------------------------------------------------------------
    async def _fetch_page(self, raw_url: str) -> ToolOutcome:
        state = self._state
        decision = state.scope.check(raw_url)
        if not decision.allowed:
            self._reporter.tool(state.domain, FETCH_PAGE, f"rejected {raw_url} ({decision.reason})", ok=False)
            return _error(f"status: rejected\nurl: {decision.url}\nreason: {decision.describe()}")
        key = canonical_key(decision.url)
        if key in state.visited_keys:
            return ToolOutcome(
                f"status: already_fetched\nurl: {decision.url}\ndetail: this URL was already requested in this run.",
                productive=False,
            )
        if state.pages_remaining <= 0:
            return _error("status: budget_exhausted\ndetail: page budget is spent. Call conclude_research.")
        if state.fetch_attempts_remaining <= 0:
            return _error("status: budget_exhausted\ndetail: fetch-attempt budget is spent. Call conclude_research.")
        # Reserve before the first await so parallel calls in the same turn cannot overshoot the budget.
        state.visited_keys.add(key)
        state.fetch_attempts += 1
        state.pages_reserved += 1
        result = await self._fetcher.fetch(decision.url)
        outcome, _ = await self._absorb_fetch(result)
        return outcome

    async def _absorb_fetch(self, result: FetchResult) -> tuple[ToolOutcome, PageRecord | None]:
        """Turn a raw fetch into evidence (or a structured failure). Serialised: the de-duplicator is stateful."""
        state = self._state
        async with state.lock:
            if result.fallback_used:
                self._reporter.fallback(state.domain, f"{result.requested_url}: {result.detail}")
            if not result.ok:
                return self._record_failure(result, result.status, result.detail), None

            final_decision = state.scope.check(result.final_url)
            if not final_decision.allowed:
                detail = f"redirected to {result.final_url} ({final_decision.describe()})"
                return self._record_failure(result, "rejected", detail), None
            final_key = canonical_key(final_decision.url)
            requested_key = canonical_key(result.requested_url)
            if final_key != requested_key and final_key in state.visited_keys:
                state.pages_reserved -= 1
                return (
                    ToolOutcome(
                        f"status: duplicate\nurl: {result.requested_url}\n"
                        f"detail: redirects to {final_decision.url}, which was already fetched.",
                        productive=False,
                    ),
                    None,
                )
            state.visited_keys.add(final_key)

            processed = await asyncio.to_thread(
                process_page,
                result.html,
                final_decision.url,
                state.estimator,
                state.scope,
                state.deduper,
                set(state.content_hashes),
            )
            if processed.duplicate:
                state.pages_reserved -= 1
                original = state.content_hashes[processed.content_hash]
                return (
                    ToolOutcome(
                        f"status: duplicate\nurl: {final_decision.url}\n"
                        f"detail: content is identical to {original} (same page under another URL).",
                        productive=False,
                    ),
                    None,
                )
            state.content_hashes[processed.content_hash] = final_decision.url
            page = PageRecord(
                url=final_decision.url,
                requested_url=result.requested_url,
                kind="html",
                title=processed.harvest.title,
                markdown=processed.markdown,
                harvest=processed.harvest,
                metrics=processed.metrics,
                content_hash=processed.content_hash,
                fetch_method=result.method,
                http_status=result.http_status,
            )
            state.pages.append(page)
            self._reporter.compression(
                state.domain,
                page.url,
                processed.metrics.raw_html_bytes,
                processed.metrics.clean_markdown_chars,
                processed.deduped_blocks,
            )
            observation = render_page_observation(
                page, self._settings.navigator_page_token_budget, state.estimator, state.visited_keys
            )
            if len(processed.markdown) < 200:
                observation = (
                    "note: very little readable text was rendered on this page (app shell or media-only hero).\n"
                    + observation
                )
            return ToolOutcome(observation), page

    def _record_failure(self, result: FetchResult, status: str, detail: str) -> ToolOutcome:
        state = self._state
        state.pages_reserved = max(0, state.pages_reserved - 1)
        state.failures.append(FetchFailure(result.requested_url, status, result.http_status, detail))
        self._reporter.tool(state.domain, FETCH_PAGE, f"{status} {result.requested_url} ({detail})", ok=False)
        guidance = {
            "blocked": (
                "This page is protected against automated access. Do not retry it or similar URLs; use other "
                "candidates, the llms.txt evidence, or search_external_web."
            ),
            "not_found": "This page does not exist. Do not guess variants; use listed candidates or search.",
            "timeout": "The page did not load in time. Try a different page.",
            "rejected": "The page redirected outside this run's scope. Choose a different page.",
        }.get(status, "The page could not be loaded. Try a different page.")
        if status == "blocked":
            state.warn(f"blocked by bot protection: {result.requested_url} ({detail})")
        lines = [
            f"status: {status}",
            f"url: {result.requested_url}",
            f"http_status: {result.http_status if result.http_status is not None else 'n/a'}",
            f"detail: {detail or 'n/a'}",
            f"guidance: {guidance}",
        ]
        if not state.scope.docs_unlocked and len(state.failures) >= 2 and len(state.html_pages) <= 1:
            state.scope.docs_unlocked = True
            lines.append("note: documentation pages are now allowed as a last resort.")
        return ToolOutcome("\n".join(lines), is_error=True, productive=False)

    # -- search_external_web ------------------------------------------------------------------
    async def _search_web(self, query: str, purpose: str) -> ToolOutcome:
        state = self._state
        if self._search is None:
            return _error("status: disabled\ndetail: external search is disabled for this run.")
        normalized = " ".join(query.lower().split())
        if not normalized:
            return _error("status: invalid_input\ndetail: the query is empty.")
        if any(" ".join(record.query.lower().split()) == normalized for record in state.searches):
            return ToolOutcome(
                "status: already_searched\ndetail: this exact query already ran. Use a different query.",
                productive=False,
            )
        if state.searches_remaining <= 0:
            return _error("status: budget_exhausted\ndetail: search budget is spent. Call conclude_research.")
        state.searches_reserved += 1
        response = await self._search.search(query)
        self._tracker.record_search()
        record = SearchRecord(query, purpose, response.provider, response.hits, response.error)
        state.searches.append(record)
        if len(response.attempts) > 0 and response.ok:
            self._reporter.fallback(
                state.domain, f"search fell back to {response.provider} ({'; '.join(response.attempts)})"
            )
        if not response.ok:
            state.warn(f"search failed for {query!r}: {response.error}")
            self._reporter.tool(state.domain, SEARCH_WEB, f"no results for {query!r} ({response.error})", ok=False)
            return _error(
                f"status: no_results\nquery: {query}\ndetail: {response.error}\n"
                "guidance: rephrase once if budget allows, otherwise conclude with what you have."
            )
        self._reporter.tool(state.domain, SEARCH_WEB, f"{response.provider}: {len(response.hits)} hits for {query!r}")
        header = f"status: ok\nprovider: {response.provider}\nquery: {query}\nresults: {len(response.hits)}"
        return ToolOutcome(f"{header}\n{render_search_block(record)}")

    # -- conclude_research --------------------------------------------------------------------
    def research_gaps(self) -> list[tuple[str, frozenset[str]]]:
        """Core evidence still missing, each with the page types that usually supply it."""
        state = self._state
        gaps: list[tuple[str, frozenset[str]]] = []
        has_email = any(
            (page.harvest is not None and page.harvest.email_addresses()) or extract_emails(page.markdown)
            for page in state.pages
        ) or any(extract_emails(f"{hit.title} {hit.snippet}") for hit in state.search_hits)
        if not has_email:
            gaps.append(("a public contact e-mail address", _EMAIL_PAGE_TYPES))
        # A /company or /about path alone is not leadership evidence: the page must link profiles, carry a
        # JSON-LD Person or name leader roles. A LinkedIn result only counts when its title spells out a full
        # name ("Jordan D." still leaves the verifier without a name it can ground).
        has_leadership = (
            any(
                page.harvest is not None
                and (
                    page.harvest.linkedin_profiles
                    or '"person"' in json.dumps(page.harvest.json_ld, ensure_ascii=False).lower()
                )
                for page in state.html_pages
            )
            or any(
                classify_path(page.url)[0] in _LEADERSHIP_PAGE_TYPES and _LEADER_ROLE_RE.search(page.markdown)
                for page in state.html_pages
            )
            or any(_names_full_profile(hit.url, hit.title) for hit in state.search_hits)
        )
        if not has_leadership:
            gaps.append(("founder or executive names", _LEADERSHIP_PAGE_TYPES))
        return gaps

    def _conclude_pushback(self) -> ToolOutcome | None:
        """Refuse an early conclude once, when cheap targeted pages - or, failing those, searches - could fill a gap."""
        state = self._state
        if not self._settings.conclude_gate or state.conclude_pushbacks or state.site_map is None:
            return None
        seconds_left = state.seconds_remaining
        if state.steps_remaining < 2:
            return None
        if seconds_left is not None and seconds_left < _GATE_MIN_SECONDS:
            return None
        gaps = self.research_gaps()
        if not gaps:
            return None
        wanted = frozenset().union(*(types for _, types in gaps))
        suggestions: list[str] = []
        if state.pages_remaining >= 1 and state.fetch_attempts_remaining >= 1:
            suggestions = [
                candidate.url
                for candidate in state.site_map.candidates
                if candidate.page_type in wanted
                and canonical_key(candidate.url) not in state.visited_keys
                and state.scope.check(candidate.url).allowed
            ][:3]
        missing = " and ".join(label for label, _ in gaps)
        if suggestions:
            detail = (
                f"detail: the evidence still lacks {missing}, and budget remains. These unvisited candidate pages "
                f"usually hold it: {', '.join(suggestions)}. Fetch them in one turn (in parallel), then call "
                "conclude_research. This check runs only once; if the pages do not help, conclude next turn."
            )
        elif self._search is not None and state.searches_remaining > 0:
            queries = self._gap_queries(gaps)
            detail = (
                f"detail: the evidence still lacks {missing}, no unvisited candidate page is likely to hold it, "
                f"and search budget remains. Run search_external_web with short unquoted queries such as "
                f"{' / '.join(queries)}, then call conclude_research. This check runs only once."
            )
        else:
            return None
        state.conclude_pushbacks += 1
        self._reporter.tool(state.domain, CONCLUDE, f"pushed back once: still missing {missing}", ok=False)
        return ToolOutcome(f"status: not_yet\n{detail}", productive=True)

    def _gap_queries(self, gaps: list[tuple[str, frozenset[str]]]) -> list[str]:
        brand = brand_label(self._state.domain).replace("-", " ")
        queries: list[str] = []
        for label, types in gaps:
            if types == _LEADERSHIP_PAGE_TYPES:
                queries.append(f"{brand} founders CEO")
            elif types == _EMAIL_PAGE_TYPES:
                queries.append(f"{brand} contact email")
            else:
                queries.append(f"{brand} {label}")
        return queries

    def _conclude(self, tool_input: ConcludeInput) -> ToolOutcome:
        pushback = self._conclude_pushback()
        if pushback is not None:
            return pushback
        self._state.conclusion = Conclusion(
            summary=tool_input.summary.strip()[:1200],
            leadership_found=tool_input.leadership_found,
            unresolved_gaps=tuple(gap.strip()[:200] for gap in tool_input.unresolved_gaps[:10] if gap.strip()),
        )
        self._reporter.tool(self._state.domain, CONCLUDE, tool_input.summary)
        return ToolOutcome("status: concluded\ndetail: research phase closed; extraction starts now.", concluded=True)


def _names_full_profile(url: str, title: str) -> bool:
    """A personal LinkedIn result whose title opens with a full (not abbreviated) name."""
    if "linkedin.com/in/" not in url.lower():
        return False
    name = profile_title_name(title)
    return name is not None and not is_abbreviated_name(name)
