"""Shared offline fixtures: sample HTML, scripted Claude client, in-memory fetcher and search provider.

Nothing in this suite touches the network or the Anthropic API. Responses are built from the real SDK types
(``Message``, ``ThinkingBlock``, ``ToolUseBlock`` ...) so the code under test sees exactly what it would see
in production.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
from collections import deque
from collections.abc import Callable
from itertools import pairwise
from typing import Any

import anthropic
import httpx
import pytest
from anthropic.types import (
    Message,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
)
from rich.console import Console

from lead_enricher.agent.state import Budget, PageRecord, ResearchState, SearchRecord
from lead_enricher.config import Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.scraper.browser import FetchResult, TextFetchResult
from lead_enricher.scraper.cleaner import TokenEstimator, process_page
from lead_enricher.scraper.urls import DomainScope, canonical_key
from lead_enricher.tools.search import SearchHit, SearchProviderError

ACME_HOME = "https://www.acme-corp.com/"

SAMPLE_HTML = """<!doctype html>
<html lang="en">
<head>
  <title>Acme Corp | API testing platform for developers</title>
  <meta name="description" content="Acme builds an API testing platform used by engineering teams.">
  <meta property="og:description" content="Ship reliable APIs faster with Acme.">
  <meta property="og:site_name" content="Acme">
  <style>.hero { color: red; } .tracking { display: none; }</style>
  <script>window.dataLayer = []; var secretTracking = "do-not-leak-this-script-body";</script>
  <script type="application/ld+json">
  {"@context": "https://schema.org", "@graph": [
    {"@type": "Organization", "name": "Acme Corp", "legalName": "Acme Corporation, Inc.",
     "url": "https://www.acme-corp.com", "foundingDate": "2016",
     "sameAs": ["https://www.linkedin.com/company/acme-corp", "https://github.com/acme-corp"],
     "contactPoint": {"@type": "ContactPoint", "contactType": "sales", "email": "sales@acme-corp.com",
                      "telephone": "+1-415-555-0100"},
     "founder": {"@type": "Person", "name": "Jane Roe", "jobTitle": "Co-founder & CEO"}}
  ]}
  </script>
</head>
<body>
  <div id="onetrust-banner-sdk" class="cookie-consent">
    We use cookies to improve your experience. <button>Accept All</button>
  </div>
  <header class="site-header">
    <nav aria-label="Main">
      <a href="/pricing?utm_source=nav">Pricing</a>
      <a href="/about#team">About</a>
      <a href="/docs/getting-started">Docs</a>
      <a href="/login">Log in</a>
      <a href="https://careers.acme-corp.com/">Careers</a>
    </nav>
  </header>
  <main>
    <header class="hero">
      <h1>The API platform for fast-moving teams</h1>
      <p>Acme helps <strong>30,000 engineering teams</strong> design, test and monitor APIs.</p>
    </header>
    <section>
      <h2>Built for developers</h2>
      <p>Developers and platform teams at startups and enterprises use Acme to catch API regressions.</p>
      <ul>
        <li>Contract testing</li>
        <li>Monitoring <ul><li>Uptime checks</li></ul></li>
      </ul>
      <p>Read our <a href="https://partner.example.org/review">independent review</a> or
         <a href="/contact">contact sales</a>.</p>
      <svg viewBox="0 0 10 10"><text>svg-noise-text</text></svg>
      <img src="/img/logo@2x.png" alt="logo">
      <div style="display:none">hidden-inline-style-text</div>
      <div aria-hidden="true">aria-hidden-decoration-text</div>
    </section>
    <section>
      <h2>Pricing</h2>
      <table>
        <thead><tr><th>Plan</th><th>Price</th><th>Seats</th></tr></thead>
        <tbody>
          <tr><td>Free</td><td>$0</td><td>3</td></tr>
          <tr><td>Team</td><td>$49 / month</td><td>25</td></tr>
          <tr><td>Enterprise</td><td>Custom</td><td>Unlimited</td></tr>
        </tbody>
      </table>
    </section>
    <section>
      <h2>Leadership</h2>
      <div class="card">
        <h3>Jane Roe</h3><p>Co-founder &amp; CEO</p>
        <a href="https://www.linkedin.com/in/jane-roe-acme/" aria-label="Jane Roe on LinkedIn"></a>
      </div>
      <div class="card">
        <h3>Raj Patel</h3><p>Co-founder &amp; CTO</p>
        <a href="https://www.linkedin.com/in/rajpatel?trk=team">LinkedIn</a>
      </div>
    </section>
    <noscript>noscript-fallback-text</noscript>
  </main>
  <footer>
    <p>&copy; 2026 Acme Corporation, Inc. All rights reserved.</p>
    <p>548 Market Street, Suite 100, San Francisco, CA 94104</p>
    <a href="mailto:hello@acme-corp.com?subject=Hi">hello@acme-corp.com</a>
    <a href="mailto:security@acme-corp.com">Report a vulnerability</a>
    <a href="tel:+14155550100">+1 (415) 555-0100</a>
    <a href="https://www.linkedin.com/company/acme-corp">LinkedIn</a>
    <a href="https://github.com/acme-corp">GitHub</a>
    <a href="https://x.com/acmecorp">X</a>
    <a href="https://discord.gg/acme">Discord</a>
    <a href="/security">Security</a>
    <a href="/legal/privacy">Privacy</a>
  </footer>
  <script id="__NEXT_DATA__" type="application/json">
    {"props": {"support": "support@acme-corp.com", "asset": "hero@2x.png",
               "sample": "name@example.com", "cto": "https:\\/\\/www.linkedin.com\\/in\\/rajpatel"}}
  </script>
</body>
</html>
"""


ABOUT_URL = "https://www.acme-corp.com/about"
CONTACT_URL = "https://www.acme-corp.com/contact"

ABOUT_HTML = """<!doctype html>
<html lang="en"><head><title>About Acme Corp</title>
<meta name="description" content="The story, mission and leadership team behind Acme."></head>
<body><main>
  <h1>About Acme</h1>
  <p>Acme was founded in 2016 by Jane Roe and Raj Patel after they spent years debugging broken API integrations
     at a payments company. The company is headquartered in San Francisco and employs 240 people across nine
     countries, with engineering hubs in Lisbon and Bengaluru.</p>
  <p>Today more than 30,000 engineering teams, from seed-stage startups to Fortune 500 enterprises, rely on Acme
     to design, test and monitor the APIs that power their products. Acme is backed by Northwind Ventures and
     has raised 85 million dollars across three funding rounds.</p>
  <h2>Our mission</h2>
  <p>We believe every engineering team deserves the confidence to ship API changes on a Friday afternoon. Our
     open-source command-line runner has been downloaded more than four million times, and the hosted platform
     adds collaboration, scheduled monitors and enterprise single sign-on on top of it.</p>
  <h2>Leadership team</h2>
  <div class="person"><h3>Jane Roe</h3><p>Co-founder and Chief Executive Officer. Jane previously led platform
     engineering at Paywell.</p><a href="https://www.linkedin.com/in/jane-roe-acme/">Jane on LinkedIn</a></div>
  <div class="person"><h3>Raj Patel</h3><p>Co-founder and Chief Technology Officer. Raj wrote the first version
     of the Acme runner.</p><a href="https://www.linkedin.com/in/rajpatel">Raj on LinkedIn</a></div>
  <div class="person"><h3>Maria Gomez</h3><p>Vice President of Engineering. Maria joined from Cloudline in 2021
     and runs the product engineering organisation.</p></div>
  <h2>Press</h2>
  <p>For media enquiries write to <a href="mailto:press@acme-corp.com">press@acme-corp.com</a>.</p>
</main></body></html>
"""

CONTACT_HTML = """<!doctype html>
<html lang="en"><head><title>Contact Acme</title></head>
<body><main>
  <h1>Talk to our team</h1>
  <p>Questions about plans, procurement or a proof of concept? Our sales engineers answer within one business
     day. Existing customers can reach support around the clock from inside the product.</p>
  <form action="/api/contact" method="post">
    <label>Full name</label><input type="text" name="name">
    <label>Work email</label><input type="email" name="email">
    <label>How can we help?</label><textarea name="message"></textarea>
    <button type="submit">Send message</button>
  </form>
  <p>Prefer e-mail? Reach sales at sales@acme-corp.com or support at support@acme-corp.com.</p>
</main></body></html>
"""


def page_html(title: str, paragraphs: int = 6) -> str:
    """A unique, content-rich page (so neither the duplicate check nor the block de-duplicator fires)."""
    body = "".join(
        f"<p>{title} paragraph {index}: details about the {title.lower()} offering that are specific to this "
        f"page and long enough to count as real content for the cleaner.</p>"
        for index in range(1, paragraphs + 1)
    )
    return f"<html><head><title>{title}</title></head><body><main><h1>{title}</h1>{body}</main></body></html>"


def make_settings(**overrides: Any) -> Settings:
    """Settings isolated from the developer's real environment and ``.env`` file."""
    values: dict[str, Any] = {
        "anthropic_api_key": "test-key",
        "token_estimator": "heuristic",
        "domain_timeout_s": 60.0,
        "extraction_timeout_s": 30.0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def reporter() -> RunReporter:
    return RunReporter(Console(file=io.StringIO(), width=200, force_terminal=False))


@pytest.fixture
def estimator() -> TokenEstimator:
    return TokenEstimator("heuristic")


def make_state(domain: str = "acme-corp.com", settings: Settings | None = None) -> ResearchState:
    settings = settings or make_settings()
    return ResearchState(
        domain=domain,
        scope=DomainScope(domain),
        estimator=TokenEstimator("heuristic"),
        budget=Budget(
            max_steps=settings.max_steps,
            max_pages=settings.max_pages,
            max_fetch_attempts=settings.max_fetch_attempts,
            max_searches=settings.max_searches,
        ),
    )


def add_page(state: ResearchState, url: str = ACME_HOME, html: str = SAMPLE_HTML) -> PageRecord:
    """Put a fetched page into the state exactly as the fetch tool would."""
    processed = process_page(html, url, state.estimator, state.scope, state.deduper, set(state.content_hashes))
    record = PageRecord(
        url=url,
        requested_url=url,
        kind="html",
        title=processed.harvest.title,
        markdown=processed.markdown,
        harvest=processed.harvest,
        metrics=processed.metrics,
        content_hash=processed.content_hash,
        fetch_method="playwright",
        http_status=200,
    )
    state.pages.append(record)
    state.content_hashes[processed.content_hash] = url
    state.visited_keys.add(canonical_key(url))
    return record


SEARCH_HITS = [
    SearchHit(
        "Jane Roe - Co-founder & CEO - Acme Corp | LinkedIn",
        "https://www.linkedin.com/in/jane-roe-acme",
        "Jane Roe is the co-founder and CEO of Acme Corp, an API testing platform for developers.",
        "fake",
    ),
    SearchHit(
        "Acme Corp raises Series B to expand its API testing platform",
        "https://technews.example.org/acme-series-b",
        "Acme Corp, founded by Jane Roe and Raj Patel in 2016, builds API testing tools used by 30,000 teams. "
        "CTO Raj Patel (https://www.linkedin.com/in/rajpatel) said the round funds enterprise features. "
        "Investor relations: founders@acme-corp.com",
        "fake",
    ),
]


def add_search(state: ResearchState, query: str = "Acme Corp founders CEO LinkedIn") -> SearchRecord:
    record = SearchRecord(query, "leadership_linkedin", "fake", list(SEARCH_HITS))
    state.searches.append(record)
    return record


def draft_payload(**overrides: Any) -> str:
    """A LeadExtractionDraft JSON document that is fully supported by SAMPLE_HTML at ACME_HOME."""
    payload: dict[str, Any] = {
        "company_name": "Acme Corp",
        "company_overview": (
            "Acme builds an API testing platform for engineering teams. "
            "It is used by 30,000 engineering teams to design, test and monitor APIs."
        ),
        "target_audience_icp": "Developers and platform teams at startups and enterprises that ship APIs.",
        "icp_segments": ["Startups", "Enterprise platform teams", "API developers"],
        "emails": [
            {"email": "hello@acme-corp.com", "category": "general", "source_url": ACME_HOME},
            {"email": "sales@acme-corp.com", "category": "general", "source_url": ACME_HOME},
        ],
        "contact_form_urls": [CONTACT_URL],
        "phones": ["+1 (415) 555-0100"],
        "social_channels": [
            {"platform": "linkedin", "url": "https://www.linkedin.com/company/acme-corp"},
            {"platform": "github", "url": "https://github.com/acme-corp"},
        ],
        "key_leadership": [
            {
                "name": "Jane Roe",
                "role": "Co-founder & CEO",
                "linkedin_url": "https://www.linkedin.com/in/jane-roe-acme/",
                "source_url": ACME_HOME,
            },
            {
                "name": "Raj Patel",
                "role": "Co-founder & CTO",
                "linkedin_url": "https://www.linkedin.com/in/rajpatel",
                "source_url": ACME_HOME,
            },
        ],
        "data_confidence_score": 0.92,
        "confidence_rationale": "Overview, ICP, contacts and leadership are all stated on the company's own pages.",
        "missing_fields": [],
        "sources_used": [{"url": ACME_HOME, "used_for": "overview, contacts, leadership"}],
    }
    payload.update(overrides)
    return json.dumps(payload)


_API_REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def api_status_error(
    kind: type[anthropic.APIStatusError], status: int, text_: str = "boom"
) -> anthropic.APIStatusError:
    return kind(text_, response=httpx.Response(status, request=_API_REQUEST), body=None)


def api_connection_error() -> anthropic.APIConnectionError:
    return anthropic.APIConnectionError(request=_API_REQUEST)


def assert_valid_history(messages: list[Any]) -> None:
    """The Messages API contract for tool use: strict alternation and one tool_result per tool_use id."""
    assert messages[0]["role"] == "user"
    for previous, current in pairwise(messages):
        assert previous["role"] != current["role"], "roles must alternate"
    for index, entry in enumerate(messages):
        if entry["role"] != "assistant":
            continue
        tool_ids = [block.id for block in entry["content"] if getattr(block, "type", None) == "tool_use"]
        reply = messages[index + 1]
        assert reply["role"] == "user"
        result_ids = [block["tool_use_id"] for block in reply["content"] if block["type"] == "tool_result"]
        assert result_ids == tool_ids, "exactly one tool_result per tool_use id, in order, in a single user message"


# --------------------------------------------------------------------------------------
# Claude test doubles
# --------------------------------------------------------------------------------------


def usage(input_tokens: int = 100, output_tokens: int = 20, cache_read: int = 0, cache_write: int = 0) -> Usage:
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )


def message(
    content: list[Any],
    stop_reason: str = "tool_use",
    *,
    model: str = "claude-sonnet-5-6",
    usage_: Usage | None = None,
) -> Message:
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model=model,
        content=content,
        stop_reason=stop_reason,  # type: ignore[arg-type]
        stop_sequence=None,
        usage=usage_ or usage(),
    )


def thinking(text: str = "", signature: str = "sig-abc") -> ThinkingBlock:
    return ThinkingBlock(type="thinking", thinking=text, signature=signature)


def redacted(data: str = "opaque-redacted-payload") -> RedactedThinkingBlock:
    return RedactedThinkingBlock(type="redacted_thinking", data=data)


def tool_use(name: str, tool_input: dict[str, Any], block_id: str) -> ToolUseBlock:
    return ToolUseBlock(type="tool_use", id=block_id, name=name, input=tool_input)


def text(value: str) -> TextBlock:
    return TextBlock(type="text", text=value, citations=None)


def json_message(payload: str, stop_reason: str = "end_turn", **kwargs: Any) -> Message:
    return message([text(payload)], stop_reason, **kwargs)


Scripted = Message | BaseException | Callable[[dict[str, Any]], Message]


class FakeMessages:
    """Stands in for ``client.messages``: replays scripted responses and records every request."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.delays: dict[str, float] = {}
        self._queues: dict[str, deque[Scripted]] = {}
        self._defaults: dict[str, Scripted] = {}

    @staticmethod
    def stage_of(kwargs: dict[str, Any]) -> str:
        if "tools" in kwargs:
            return "navigator"
        schema = kwargs.get("output_config", {}).get("format", {}).get("schema", {})
        return str(schema.get("title", "unknown"))

    def script(self, stage: str, *responses: Scripted) -> None:
        self._queues.setdefault(stage, deque()).extend(responses)

    def default(self, stage: str, response: Scripted) -> None:
        self._defaults[stage] = response

    def calls_for(self, stage: str) -> list[dict[str, Any]]:
        return [call for call in self.calls if call["_stage"] == stage]

    async def create(self, **kwargs: Any) -> Message:
        stage = self.stage_of(kwargs)
        # Snapshot the message list: the caller keeps appending to the same list object afterwards.
        snapshot = {**kwargs, "messages": list(kwargs["messages"]), "_stage": stage, "_live": kwargs["messages"]}
        self.calls.append(snapshot)
        if self.delays.get(stage):
            await asyncio.sleep(self.delays[stage])
        queue = self._queues.get(stage)
        if queue:
            item: Scripted = queue.popleft()
        elif stage in self._defaults:
            item = self._defaults[stage]
        else:
            raise AssertionError(f"no scripted response left for stage {stage!r}")
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(kwargs)
        return copy.copy(item)


class FakeClient:
    def __init__(self) -> None:
        self.messages = FakeMessages()

    async def close(self) -> None:
        return None


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


# --------------------------------------------------------------------------------------
# Fetch / search test doubles
# --------------------------------------------------------------------------------------


class FakeFetcher:
    """In-memory ``PageFetcher``: pages, text resources and probe statuses keyed by canonical URL."""

    def __init__(self) -> None:
        self.pages: dict[str, FetchResult | BaseException] = {}
        self.texts: dict[str, str] = {}
        self.probes: dict[str, int | None] = {}
        self.fetch_calls: list[str] = []
        self.closed = False

    def add_page(self, url: str, html: str = SAMPLE_HTML, *, final_url: str | None = None) -> None:
        self.pages[canonical_key(url)] = FetchResult(url, final_url or url, "ok", 200, html=html, method="playwright")

    def add_failure(self, url: str, status: str, http_status: int | None, detail: str = "") -> None:
        self.pages[canonical_key(url)] = FetchResult(
            url,
            url,
            status,  # type: ignore[arg-type]
            http_status,
            method="playwright",
            detail=detail,
        )

    def add_error(self, url: str, error: BaseException) -> None:
        self.pages[canonical_key(url)] = error

    async def fetch(self, url: str) -> FetchResult:
        self.fetch_calls.append(url)
        result = self.pages.get(canonical_key(url))
        if result is None:
            return FetchResult(url, url, "not_found", 404, method="playwright", detail="HTTP 404")
        if isinstance(result, BaseException):
            raise result
        return copy.copy(result)

    async def fetch_text(self, url: str, max_bytes: int = 1_500_000) -> TextFetchResult:
        body = self.texts.get(canonical_key(url))
        if body is None:
            return TextFetchResult(url, url, 404)
        return TextFetchResult(url, url, 200, text=body[:max_bytes])

    async def probe(self, url: str) -> int | None:
        return self.probes.get(canonical_key(url), 404)

    async def close(self) -> None:
        self.closed = True


class FakeSessionFactory:
    def __init__(self, fetchers: dict[str, FakeFetcher] | None = None) -> None:
        self.fetchers = fetchers or {}
        self.order: list[FakeFetcher] = []
        self.fail_on_call: set[int] = set()
        self._calls = 0

    def queue(self, *fetchers: FakeFetcher) -> None:
        self.order.extend(fetchers)

    async def new_session(self) -> FakeFetcher:
        self._calls += 1
        if self._calls in self.fail_on_call:
            raise RuntimeError("browser context could not be created")
        return self.order.pop(0) if self.order else FakeFetcher()


class FakeSearchProvider:
    def __init__(self, name: str, hits: list[SearchHit] | None = None, error: str | None = None) -> None:
        self.name = name
        self._hits = hits or []
        self._error = error
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        self.queries.append(query)
        if self._error:
            raise SearchProviderError(f"{self.name}: {self._error}")
        return self._hits[:max_results]
