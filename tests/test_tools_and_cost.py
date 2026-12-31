"""Tool schemas, the budget-safe tool executor, the search fallback chain and Decimal cost accounting."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import anthropic
import httpx
import pytest
from anthropic.types import CacheCreation, Usage

from conftest import (
    ABOUT_HTML,
    ABOUT_URL,
    ACME_HOME,
    SAMPLE_HTML,
    SEARCH_HITS,
    FakeClient,
    FakeFetcher,
    FakeSearchProvider,
    api_status_error,
    make_settings,
    make_state,
    page_html,
    usage,
)
from lead_enricher.agent.errors import FatalAPIError
from lead_enricher.agent.state import ResearchState
from lead_enricher.agent.triage import triage_candidates
from lead_enricher.config import Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker, compute_cost
from lead_enricher.prompts import UNTRUSTED_TAG
from lead_enricher.scraper.browser import FetchResult
from lead_enricher.scraper.discovery import Candidate
from lead_enricher.scraper.urls import canonical_key
from lead_enricher.tools.registry import (
    CONCLUDE,
    DISCOVER_SITE_MAP,
    FETCH_PAGE,
    SEARCH_WEB,
    TOOL_DEFINITIONS,
    ToolExecutor,
    build_tools,
    find_strict_schema_violations,
)
from lead_enricher.tools.search import (
    SERPAPI_ENDPOINT,
    TAVILY_ENDPOINT,
    DuckDuckGoProvider,
    SearchClient,
    SearchHit,
    SerpApiProvider,
    TavilyProvider,
    build_search_client,
    clean_title,
)

SERP_KEY = "serp-secret-key-123456"

# --------------------------------------------------------------------------------------
# Strict tool schemas
# --------------------------------------------------------------------------------------


def test_shipped_tool_definitions_are_strict_compliant() -> None:
    assert find_strict_schema_violations(TOOL_DEFINITIONS) == []
    assert {tool["name"] for tool in TOOL_DEFINITIONS} == {DISCOVER_SITE_MAP, FETCH_PAGE, SEARCH_WEB, CONCLUDE}


def test_build_tools_drops_search_only_when_disabled() -> None:
    assert [tool["name"] for tool in build_tools(search_enabled=True)] == [tool["name"] for tool in TOOL_DEFINITIONS]
    assert SEARCH_WEB not in [tool["name"] for tool in build_tools(search_enabled=False)]


def test_strict_schema_violations_are_all_reported() -> None:
    bad: dict[str, Any] = {
        "name": "bad_tool",
        "input_schema": {
            "type": "object",
            "properties": {
                "count": {"type": "integer", "minimum": 1, "maximum": 5},
                "name": {"type": "string", "maxLength": 20},
                "filters": {"type": "object", "properties": {"tag": {"type": "string"}}},
            },
            "required": ["count"],
        },
    }
    problems = find_strict_schema_violations([bad])  # type: ignore[list-item]
    assert "bad_tool: strict must be True" in problems
    assert "bad_tool.input_schema: object must set additionalProperties to false" in problems
    assert "bad_tool.input_schema: 'required' must list every property" in problems
    assert any("properties.count: forbidden keyword 'minimum'" in problem for problem in problems)
    assert any("properties.count: forbidden keyword 'maximum'" in problem for problem in problems)
    assert any("properties.name: forbidden keyword 'maxLength'" in problem for problem in problems)
    assert "bad_tool.input_schema.properties.filters: object must declare an explicit 'required' array" in problems
    assert "bad_tool.input_schema.properties.filters: object must set additionalProperties to false" in problems


def test_a_compliant_custom_tool_passes() -> None:
    good: dict[str, Any] = {
        "name": "ok",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {"type": "string"}}},
            "required": ["items"],
            "additionalProperties": False,
        },
    }
    assert find_strict_schema_violations([good]) == []  # type: ignore[list-item]


# --------------------------------------------------------------------------------------
# ToolExecutor: synchronous budget reservation
# --------------------------------------------------------------------------------------


class SlowFetcher(FakeFetcher):
    """Yields to the event loop inside every fetch so parallel calls genuinely overlap."""

    def __init__(self) -> None:
        super().__init__()
        self.in_flight = 0
        self.peak = 0

    async def fetch(self, url: str) -> FetchResult:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0.02)
            return await super().fetch(url)
        finally:
            self.in_flight -= 1


class SlowSearchProvider(FakeSearchProvider):
    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        await asyncio.sleep(0.02)
        return await super().search(query, max_results)


def executor_for(
    reporter: RunReporter,
    settings: Settings,
    fetcher: FakeFetcher | None = None,
    search: SearchClient | None = None,
) -> tuple[ToolExecutor, ResearchState, CostTracker, FakeFetcher]:
    state = make_state(settings=settings)
    tracker = CostTracker(settings.search_cost_per_query_usd)
    fetcher = fetcher or FakeFetcher()
    return ToolExecutor(state, fetcher, search, settings, reporter, tracker), state, tracker, fetcher


def fetch_input(path: str) -> dict[str, str]:
    return {"url": path, "purpose": "find leadership"}


async def test_parallel_fetches_never_overshoot_max_pages(reporter: RunReporter) -> None:
    fetcher = SlowFetcher()
    paths = ["/about", "/team", "/leadership", "/contact", "/pricing"]
    for path in paths:
        fetcher.add_page(f"https://acme-corp.com{path}", page_html(path.strip("/").title()))
    executor, state, _, _ = executor_for(reporter, make_settings(max_pages=2), fetcher)

    outcomes = await asyncio.gather(*(executor.execute(FETCH_PAGE, fetch_input(path)) for path in paths))

    assert len(fetcher.fetch_calls) == 2 and fetcher.peak == 2, "both admitted fetches ran concurrently"
    assert len(state.html_pages) == 2
    assert state.pages_reserved == 2 and state.pages_remaining == 0
    exhausted = [outcome for outcome in outcomes if outcome.content.startswith("status: budget_exhausted")]
    assert len(exhausted) == 3 and all(outcome.is_error and not outcome.productive for outcome in exhausted)


async def test_failed_fetches_release_their_page_reservation(reporter: RunReporter) -> None:
    fetcher = FakeFetcher()
    fetcher.add_failure("https://acme-corp.com/team", "not_found", 404, "HTTP 404")
    fetcher.add_page(ABOUT_URL, ABOUT_HTML)
    executor, state, _, _ = executor_for(reporter, make_settings(max_pages=1), fetcher)

    missing = await executor.execute(FETCH_PAGE, fetch_input("/team"))
    assert missing.is_error and "status: not_found" in missing.content
    assert state.pages_reserved == 0 and state.fetch_attempts == 1

    found = await executor.execute(FETCH_PAGE, fetch_input("/about"))
    assert not found.is_error and len(state.html_pages) == 1


async def test_fetch_attempt_budget_is_enforced(reporter: RunReporter) -> None:
    executor, state, _, fetcher = executor_for(reporter, make_settings(max_fetch_attempts=2, max_pages=6))
    outcomes = [await executor.execute(FETCH_PAGE, fetch_input(f"/missing-{index}")) for index in range(3)]
    assert len(fetcher.fetch_calls) == 2
    assert "fetch-attempt budget is spent" in outcomes[2].content
    assert state.fetch_attempts == 2


async def test_the_same_url_in_one_turn_is_fetched_once(reporter: RunReporter) -> None:
    fetcher = SlowFetcher()
    fetcher.add_page(ABOUT_URL, ABOUT_HTML)
    executor, state, _, _ = executor_for(reporter, make_settings(), fetcher)

    first, second = await asyncio.gather(
        executor.execute(FETCH_PAGE, fetch_input("/about")),
        executor.execute(FETCH_PAGE, fetch_input("https://www.acme-corp.com/about/?utm_source=nav#team")),
    )
    assert len(fetcher.fetch_calls) == 1 and len(state.html_pages) == 1
    assert second.content.startswith("status: already_fetched") and not second.productive
    assert not first.is_error


@pytest.mark.parametrize(
    "url",
    ["http://169.254.169.254/latest/meta-data/", "https://evil.example.org/about", "file:///etc/passwd", "/login"],
)
async def test_out_of_scope_and_ssrf_urls_are_rejected_without_fetching(reporter: RunReporter, url: str) -> None:
    executor, state, _, fetcher = executor_for(reporter, make_settings())
    outcome = await executor.execute(FETCH_PAGE, fetch_input(url))
    assert outcome.is_error and outcome.content.startswith("status: rejected")
    assert fetcher.fetch_calls == [] and state.pages_reserved == 0


async def test_fetched_page_content_is_wrapped_as_untrusted(reporter: RunReporter) -> None:
    fetcher = FakeFetcher()
    fetcher.add_page(ABOUT_URL, ABOUT_HTML)
    executor, state, _, _ = executor_for(reporter, make_settings(), fetcher)
    outcome = await executor.execute(FETCH_PAGE, fetch_input("/about"))
    assert f"<{UNTRUSTED_TAG}" in outcome.content and f"</{UNTRUSTED_TAG}>" in outcome.content
    assert state.pages[0].metrics.raw_html_bytes > state.pages[0].metrics.clean_markdown_chars


async def test_invalid_and_unknown_tool_calls_become_error_results(reporter: RunReporter) -> None:
    executor, _, _, fetcher = executor_for(reporter, make_settings())
    invalid = await executor.execute(FETCH_PAGE, {"url": "/about", "purpose": "x", "extra": True})
    assert invalid.is_error and invalid.content.startswith("status: invalid_input")
    unknown = await executor.execute("delete_everything", {})
    assert unknown.is_error and "unknown tool" in unknown.content
    assert fetcher.fetch_calls == []


async def test_internal_tool_errors_never_escape(reporter: RunReporter) -> None:
    fetcher = FakeFetcher()
    fetcher.add_error(ABOUT_URL, RuntimeError("browser crashed"))
    executor, state, _, _ = executor_for(reporter, make_settings(), fetcher)
    outcome = await executor.execute(FETCH_PAGE, fetch_input("/about"))
    assert outcome.is_error and "failed internally (RuntimeError)" in outcome.content
    assert any("browser crashed" in warning for warning in state.warnings)


async def test_parallel_searches_never_overshoot_max_searches(reporter: RunReporter) -> None:
    provider = SlowSearchProvider("fake", SEARCH_HITS)
    settings = make_settings(max_searches=2, search_cost_per_query_usd=0.005)
    executor, state, tracker, _ = executor_for(reporter, settings, search=SearchClient([provider]))

    queries = ["acme founders", "acme ceo linkedin", "acme headquarters", "acme contact email"]
    outcomes = await asyncio.gather(
        *(executor.execute(SEARCH_WEB, {"query": query, "purpose": "leadership_linkedin"}) for query in queries)
    )

    assert len(provider.queries) == 2 and len(state.searches) == 2
    assert tracker.search_calls == 2 and tracker.search_cost == Decimal("0.010")
    assert sum(outcome.content.startswith("status: budget_exhausted") for outcome in outcomes) == 2
    ok = [outcome for outcome in outcomes if outcome.content.startswith("status: ok")]
    assert len(ok) == 2 and all("https://www.linkedin.com/in/jane-roe-acme" in outcome.content for outcome in ok)


async def test_repeated_and_disabled_searches(reporter: RunReporter) -> None:
    provider = FakeSearchProvider("fake", SEARCH_HITS)
    executor, state, _, _ = executor_for(reporter, make_settings(), search=SearchClient([provider]))
    await executor.execute(SEARCH_WEB, {"query": "Acme founders", "purpose": "leadership_linkedin"})
    repeat = await executor.execute(SEARCH_WEB, {"query": "  acme   FOUNDERS ", "purpose": "leadership_linkedin"})
    assert repeat.content.startswith("status: already_searched") and len(provider.queries) == 1

    disabled, _, _, _ = executor_for(reporter, make_settings())
    outcome = await disabled.execute(SEARCH_WEB, {"query": "Acme founders", "purpose": "company_details"})
    assert outcome.is_error and outcome.content.startswith("status: disabled")
    assert state.searches_reserved == 1


async def test_a_failed_search_is_recorded_without_raising(reporter: RunReporter) -> None:
    client = SearchClient([FakeSearchProvider("tavily", error="HTTP 401"), FakeSearchProvider("duckduckgo")])
    executor, state, tracker, _ = executor_for(reporter, make_settings(), search=client)
    outcome = await executor.execute(SEARCH_WEB, {"query": "Acme founders", "purpose": "leadership_linkedin"})
    assert outcome.is_error and outcome.content.startswith("status: no_results")
    assert state.searches[0].error == "tavily: HTTP 401; duckduckgo: no results"
    assert tracker.search_calls == 1


# --------------------------------------------------------------------------------------
# discover_site_map / conclude_research
# --------------------------------------------------------------------------------------

LLMS_TXT = "# Acme\n\n> Acme is the API testing platform for engineering teams.\n\n- [About](/about): company story\n"
ROBOTS_TXT = "User-agent: *\nDisallow: /admin\nSitemap: https://acme-corp.com/sitemap.xml\n"
SITEMAP = (
    "<urlset><url><loc>https://acme-corp.com/team</loc></url>"
    "<url><loc>https://acme-corp.com/blog/2024/launch-post</loc></url></urlset>"
)


def site_fetcher() -> FakeFetcher:
    fetcher = FakeFetcher()
    fetcher.add_page(ACME_HOME)
    fetcher.texts[canonical_key("https://acme-corp.com/llms.txt")] = LLMS_TXT
    fetcher.texts[canonical_key("https://acme-corp.com/robots.txt")] = ROBOTS_TXT
    fetcher.texts[canonical_key("https://acme-corp.com/sitemap.xml")] = SITEMAP
    fetcher.probes[canonical_key("https://acme-corp.com/leadership")] = 200
    return fetcher


async def test_discover_site_map_maps_the_site_and_stores_evidence(reporter: RunReporter) -> None:
    executor, state, _, fetcher = executor_for(reporter, make_settings(), site_fetcher())

    outcome = await executor.execute(DISCOVER_SITE_MAP, {})

    assert not outcome.is_error and outcome.productive
    assert outcome.content.startswith("status: ok\ndomain: acme-corp.com")
    assert "llms_txt: found" in outcome.content and "robots_txt: found" in outcome.content
    assert "sitemap_urls_found: 2" in outcome.content
    assert "== homepage ==" in outcome.content and f"<{UNTRUSTED_TAG}" in outcome.content

    site_map = state.site_map
    assert site_map is not None and site_map.homepage_status == "ok"
    assert state.scope.preferred_origin == "https://www.acme-corp.com"  # learned from the homepage redirect
    kinds = sorted(page.kind for page in state.pages)
    assert kinds == ["html", "llms_txt"]
    candidate_keys = {candidate.key for candidate in site_map.candidates}
    assert canonical_key("https://acme-corp.com/team") in candidate_keys  # sitemap
    assert canonical_key("https://acme-corp.com/leadership") in candidate_keys  # probe
    assert canonical_key("https://acme-corp.com/about") in candidate_keys  # homepage nav
    assert not any("/blog/" in key or "/login" in key for key in candidate_keys)
    assert canonical_key(ACME_HOME) not in candidate_keys
    assert state.pages_reserved == 1 and len(fetcher.fetch_calls) == 1

    again = await executor.execute(DISCOVER_SITE_MAP, {})
    assert again.content.startswith("status: already_done") and not again.productive
    assert len(fetcher.fetch_calls) == 1


async def test_a_fatal_api_error_in_triage_propagates_out_of_the_executor(reporter: RunReporter) -> None:
    # A bad key or model id on the triage call must abort the batch, not be reported as a failed tool call.
    settings = make_settings(site_map_candidate_limit=4)  # more candidates than fit, so triage runs
    client = FakeClient()
    client.messages.script("TriageResult", api_status_error(anthropic.AuthenticationError, 401, "invalid x-api-key"))
    tracker = CostTracker()
    state = make_state(settings=settings)

    async def triage(domain: str, found: list[Candidate]) -> list[Candidate] | None:
        return await triage_candidates(client, settings, tracker, reporter, domain, found)

    executor = ToolExecutor(state, triage_site_fetcher(), None, settings, reporter, tracker, triage)

    with pytest.raises(FatalAPIError, match="invalid x-api-key"):
        await executor.execute(DISCOVER_SITE_MAP, {})

    assert len(client.messages.calls_for("TriageResult")) == 1
    assert not any(warning.startswith("tool discover_site_map failed") for warning in state.warnings)


def triage_site_fetcher() -> FakeFetcher:
    """A site whose sitemap lists enough pages (more than six candidates) for discovery to call triage."""
    paths = ("about", "team", "leadership", "customers", "press", "careers", "pricing", "contact", "security")
    fetcher = FakeFetcher()
    fetcher.add_page(ACME_HOME, page_html("Acme home"))
    fetcher.texts[canonical_key("https://acme-corp.com/sitemap.xml")] = (
        "<urlset>" + "".join(f"<url><loc>https://acme-corp.com/{path}</loc></url>" for path in paths) + "</urlset>"
    )
    return fetcher


async def test_discover_reports_a_blocked_homepage(reporter: RunReporter) -> None:
    fetcher = FakeFetcher()
    fetcher.add_failure("https://acme-corp.com/", "blocked", 403, "HTTP 403 (Cloudflare)")
    executor, state, _, _ = executor_for(reporter, make_settings(), fetcher)

    outcome = await executor.execute(DISCOVER_SITE_MAP, {})

    assert outcome.content.startswith("status: partial")
    assert "blocked by bot protection" in outcome.content
    assert state.site_map is not None and state.site_map.blocked
    assert state.site_blocked and state.pages_reserved == 0
    assert any(warning.startswith("blocked by bot protection") for warning in state.warnings)


async def test_discover_honours_a_robots_txt_homepage_disallow(reporter: RunReporter) -> None:
    fetcher = FakeFetcher()
    fetcher.texts[canonical_key("https://acme-corp.com/robots.txt")] = "User-agent: *\nDisallow: /\n"
    executor, state, _, _ = executor_for(reporter, make_settings(), fetcher)

    outcome = await executor.execute(DISCOVER_SITE_MAP, {})

    assert "homepage: not fetched (robots.txt disallows it)" in outcome.content
    assert fetcher.fetch_calls == []
    assert "robots.txt disallows crawling the homepage" in state.warnings


async def test_conclude_research_records_a_bounded_conclusion(reporter: RunReporter) -> None:
    executor, state, _, _ = executor_for(reporter, make_settings())
    outcome = await executor.execute(
        CONCLUDE,
        {
            "summary": "  Overview and contacts found on the homepage.  ",
            "leadership_found": False,
            "unresolved_gaps": ["founder LinkedIn URLs", "   ", "x" * 500],
        },
    )
    assert outcome.concluded and not outcome.is_error
    assert state.conclusion is not None
    assert state.conclusion.summary == "Overview and contacts found on the homepage."
    assert state.conclusion.leadership_found is False
    assert state.conclusion.unresolved_gaps == ("founder LinkedIn URLs", "x" * 200)

    rejected = await executor.execute(CONCLUDE, {"summary": "done"})
    assert rejected.is_error and not rejected.concluded


# --------------------------------------------------------------------------------------
# SearchClient: provider chain
# --------------------------------------------------------------------------------------


async def test_search_client_falls_back_in_order_and_keeps_provenance() -> None:
    tavily = FakeSearchProvider("tavily", error="HTTP 429 rate limited")
    serpapi = FakeSearchProvider("serpapi", [])
    ddg = FakeSearchProvider("duckduckgo", [SearchHit("Acme", "https://acme.example.org", "Acme team", "duckduckgo")])
    client = SearchClient([tavily, serpapi, ddg], max_results=3)

    response = await client.search("  Acme   founders  ")

    assert response.ok and response.provider == "duckduckgo"
    assert response.hits[0].url == "https://acme.example.org" and response.hits[0].provider == "duckduckgo"
    assert response.attempts == ["tavily: HTTP 429 rate limited", "serpapi: no results"]
    assert tavily.queries == serpapi.queries == ddg.queries == ["Acme founders"]


async def test_search_client_stops_at_the_first_provider_with_hits() -> None:
    tavily = FakeSearchProvider("tavily", SEARCH_HITS)
    ddg = FakeSearchProvider("duckduckgo", SEARCH_HITS)
    response = await SearchClient([tavily, ddg], max_results=1).search("Acme")
    assert response.provider == "tavily" and len(response.hits) == 1 and ddg.queries == []
    assert response.attempts == []


async def test_search_client_fails_gracefully_when_every_provider_fails() -> None:
    client = SearchClient(
        [
            FakeSearchProvider("tavily", error="HTTP 401"),
            FakeSearchProvider("serpapi", error="HTTPStatusError"),
            FakeSearchProvider("duckduckgo", error="timed out"),
        ]
    )
    response = await client.search("Acme founders")
    assert not response.ok and response.provider is None and response.hits == []
    assert response.error == "tavily: HTTP 401; serpapi: HTTPStatusError; duckduckgo: timed out"

    assert (await SearchClient([]).search("Acme")).error == "no search provider configured"
    assert (await client.search("   ")).error == "empty query"


async def test_build_search_client_orders_providers_by_configured_keys() -> None:
    async with httpx.AsyncClient() as http:
        both = build_search_client(make_settings(tavily_api_key="tv", serpapi_api_key="sp"), http)
        assert both.provider_names == ["tavily", "serpapi", "duckduckgo"]
        assert build_search_client(make_settings(serpapi_api_key="sp"), http).provider_names == [
            "serpapi",
            "duckduckgo",
        ]
        assert build_search_client(make_settings(tavily_api_key="   "), http).provider_names == ["duckduckgo"]


def mock_http(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_tavily_provider_parses_results_and_sends_a_bearer_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Acme  team", "url": "https://acme.example.org/team", "content": "x" * 900},
                    {"title": "bad", "url": "javascript:alert(1)", "content": "ignored"},
                    "not-a-row",
                ]
            },
        )

    async with mock_http(handler) as http:
        hits = await TavilyProvider("tv-key", http, 5).search("Acme team", 5)

    assert str(seen[0].url) == TAVILY_ENDPOINT
    assert seen[0].headers["authorization"] == "Bearer tv-key"
    assert hits == [SearchHit("Acme team", "https://acme.example.org/team", "x" * 500, "tavily")]


async def test_serpapi_provider_maps_organic_results() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["api_key"] == SERP_KEY and request.url.params["q"] == "Acme"
        rows = [{"title": f"r{i}", "link": f"https://r{i}.example.org", "snippet": "s"} for i in range(4)]
        return httpx.Response(200, json={"organic_results": rows})

    async with mock_http(handler) as http:
        hits = await SerpApiProvider(SERP_KEY, http, 5).search("Acme", 2)
    assert [hit.url for hit in hits] == ["https://r0.example.org", "https://r1.example.org"]
    assert {hit.provider for hit in hits} == {"serpapi"}


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="upstream exploded"),
        httpx.Response(200, text="<html>not json</html>"),
        "connect-error",
    ],
    ids=["http_500", "bad_json", "connect_error"],
)
async def test_serpapi_errors_never_leak_the_api_key(response: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if response == "connect-error":
            raise httpx.ConnectError(f"cannot reach {request.url}", request=request)
        return response

    async with mock_http(handler) as http:
        client = SearchClient([SerpApiProvider(SERP_KEY, http, 5)])
        result = await client.search("Acme founders")

    assert not result.ok and result.error is not None and result.error.startswith("serpapi: ")
    assert SERP_KEY not in result.error and all(SERP_KEY not in attempt for attempt in result.attempts)
    assert SERPAPI_ENDPOINT not in result.error


async def test_serpapi_error_payload_is_surfaced_without_the_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": "Invalid API key. Your API key should be here: https://serpapi.com"})

    async with mock_http(handler) as http:
        result = await SearchClient([SerpApiProvider(SERP_KEY, http, 5)]).search("Acme")
    assert result.error is not None and "Invalid API key" in result.error and SERP_KEY not in result.error


async def test_duckduckgo_provider_runs_in_a_thread_and_wraps_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_rows(self: DuckDuckGoProvider, query: str, max_results: int, *_: object) -> list[dict[str, Any]]:
        return [{"title": "Acme", "href": "https://acme.example.org", "body": "Acme builds API tools."}]

    monkeypatch.setattr(DuckDuckGoProvider, "_search_sync", fake_rows)
    hits = await DuckDuckGoProvider(5).search("Acme", 5)
    assert hits == [SearchHit("Acme", "https://acme.example.org", "Acme builds API tools.", "duckduckgo")]

    def explode(self: DuckDuckGoProvider, query: str, max_results: int, *_: object) -> list[dict[str, Any]]:
        raise RuntimeError("Ratelimit")

    monkeypatch.setattr(DuckDuckGoProvider, "_search_sync", explode)
    response = await SearchClient([DuckDuckGoProvider(5)]).search("Acme")
    assert response.error == "duckduckgo: RuntimeError: Ratelimit"


async def test_duckduckgo_falls_through_flaky_engines_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    # Observed live: "Paul Copplestone Supabase LinkedIn" failed on auto/duckduckgo/bing but Google answered.
    tried: list[str] = []

    def by_engine(
        self: DuckDuckGoProvider, query: str, max_results: int, backend: str, timeout_s: float
    ) -> list[dict[str, Any]]:
        tried.append(backend)
        if backend == "auto":
            raise RuntimeError("No results found.")
        if backend == "bing":
            return []
        return [
            {"title": "Paul Copplestone - Supabase | LinkedIn", "href": "https://www.linkedin.com/in/paulcopplestone"}
        ]

    monkeypatch.setattr(DuckDuckGoProvider, "_search_sync", by_engine)
    hits = await DuckDuckGoProvider(5, ("auto", "bing", "google", "mojeek")).search("Paul Copplestone Supabase", 5)

    assert tried == ["auto", "bing", "google"]  # stops at the first engine with rows
    assert hits[0].url == "https://www.linkedin.com/in/paulcopplestone"

    monkeypatch.setattr(DuckDuckGoProvider, "_search_sync", lambda self, q, n, backend, timeout_s: [])
    response = await SearchClient([DuckDuckGoProvider(5, ("auto", "google"))]).search("nobody")
    assert response.error == "duckduckgo: no results (auto, google)"


async def test_ddgs_no_results_exceptions_collapse_into_one_short_error(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    def no_results(self: DuckDuckGoProvider, query: str, n: int, backend: str, timeout_s: float) -> list[Any]:
        timeouts.append(timeout_s)
        raise RuntimeError(f"No results found. (engine {backend}: https://html.duckduckgo.com/html ...)")

    monkeypatch.setattr(DuckDuckGoProvider, "_search_sync", no_results)
    engines = ("auto", "google", "mojeek", "brave", "bing")
    response = await SearchClient([DuckDuckGoProvider(5, engines)]).search("Vapi founders CEO")

    # One line instead of five engine exception dumps in errors_or_warnings.
    assert response.error == "duckduckgo: no results (auto, google, mojeek, brave, bing)"
    assert all(0 < timeout <= 5 for timeout in timeouts)  # each attempt's DDGS timeout fits the budget


async def test_ddgs_runs_at_most_two_worker_threads_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time as time_module

    running = 0
    peak = 0
    lock = threading.Lock()

    def slow(self: DuckDuckGoProvider, query: str, n: int, backend: str, timeout_s: float) -> list[dict[str, Any]]:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time_module.sleep(0.2)
        with lock:
            running -= 1
        return [{"title": query, "href": f"https://example.org/{query}", "body": ""}]

    monkeypatch.setattr(DuckDuckGoProvider, "_search_sync", slow)
    provider = DuckDuckGoProvider(5)
    results = await asyncio.gather(*(provider.search(f"q{index}", 5) for index in range(5)))

    assert all(hits for hits in results) and peak == 2


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        (
            "Jordan Dearsley - Vapi | LinkedInNikhil Gupta - Co-founder - Vapi | LinkedIn",
            "Jordan Dearsley - Vapi | LinkedIn",
        ),
        ("Ankit Sobti - Postman | LinkedIn...Abhinav Asthana - CEO", "Ankit Sobti - Postman | LinkedIn"),
        (  # postman.com run: a one-letter word ("I am ...") glued onto the previous title
            "Abhijit Kane - Postman (API Tools) | LinkedInI am Ankit Sobti, CTO and co-founder of Postman - LinkedIn",
            "Abhijit Kane - Postman (API Tools) | LinkedIn",
        ),
        ("Jane Roe - CEO - Acme | LinkedInI'm the founder of Beta", "Jane Roe - CEO - Acme | LinkedIn"),
        ("Acme Corp - Made in U.S.A | Shop", "Acme Corp - Made in U.S.A | Shop"),
        ("Acme - IaaS and APIs for CTOs | CEO notes", "Acme - IaaS and APIs for CTOs | CEO notes"),
        ("Abhijit Kane - Co-founder - Postman | LinkedIn", "Abhijit Kane - Co-founder - Postman | LinkedIn"),
        ("Supabase on GitHub - Open source Postgres", "Supabase on GitHub - Open source Postgres"),
        ("Ryan McDonald - CTO - Acme | LinkedIn", "Ryan McDonald - CTO - Acme | LinkedIn"),
        ("DeAndre Jones - VP Sales - Acme", "DeAndre Jones - VP Sales - Acme"),  # no complete title before "De"
        ("  Acme   raises\nSeries B  ", "Acme raises Series B"),
    ],
)
def test_result_titles_are_cut_where_a_second_title_was_glued_on(raw: str, clean: str) -> None:
    assert clean_title(raw) == clean


# --------------------------------------------------------------------------------------
# CostTracker
# --------------------------------------------------------------------------------------


def test_sonnet_cost_is_exact_with_cache_reads_and_default_5m_writes() -> None:
    tracker = CostTracker()
    record = tracker.record("navigator", "claude-sonnet-5-6", usage(1_000, 500, cache_read=2_000, cache_write=4_000))
    assert record is not None and record.priced
    # 1000 * $2 + 500 * $10 + 4000 * $2.50 (5m write) + 2000 * $0.10 (read), per million tokens.
    assert record.cost_usd == Decimal("0.0172")
    assert (record.cache_creation_5m_tokens, record.cache_creation_1h_tokens) == (4_000, 0)
    assert record.prompt_tokens == 7_000


def test_1h_cache_writes_are_priced_at_twice_the_input_rate() -> None:
    tracker = CostTracker()
    split = Usage(
        input_tokens=0,
        output_tokens=0,
        cache_creation_input_tokens=4_000,
        cache_read_input_tokens=0,
        cache_creation=CacheCreation(ephemeral_5m_input_tokens=3_000, ephemeral_1h_input_tokens=1_000),
    )
    record = tracker.record("navigator", "claude-sonnet-5-6", split)
    assert record is not None
    assert (record.cache_creation_5m_tokens, record.cache_creation_1h_tokens) == (3_000, 1_000)
    assert record.cost_usd == Decimal("0.0115")  # 3000 * $2.50 + 1000 * $4.00 per million
    assert tracker.cache_creation_tokens == 4_000


def test_haiku_long_context_multiplier_applies_only_above_100k_prompt_tokens() -> None:
    tracker = CostTracker()
    at_threshold = tracker.record("triage", "claude-haiku-5-5", usage(100_000, 1_000))
    above = tracker.record("triage", "claude-haiku-5-5", usage(100_001, 1_000))
    via_cache = tracker.record("triage", "claude-haiku-5-5", usage(50_000, 0, cache_read=60_000))
    assert at_threshold is not None and above is not None and via_cache is not None
    assert at_threshold.cost_usd == Decimal("0.0105")  # 100000 * $0.10 + 1000 * $0.50, per million
    assert above.cost_usd == Decimal("0.0525005")  # (100001 * $0.10 + 1000 * $0.50) * 5, per million
    assert via_cache.cost_usd == Decimal("0.028")  # (50000 * $0.10 + 60000 * $0.01) * 5, per million


def test_costs_accumulate_exactly_across_stages_and_models() -> None:
    tracker = CostTracker(search_cost_per_query_usd=0.01)
    tracker.record("triage", "claude-haiku-5-5", usage(2_000, 300))
    tracker.record("navigator", "claude-sonnet-5-6", usage(1_000, 200, cache_write=3_000))
    tracker.record("navigator", "us.anthropic.claude-sonnet-5-6", usage(500, 100, cache_read=3_000))
    tracker.record("extractor", "claude-opus-5-6", usage(8_000, 1_500))
    tracker.record("repair", "claude-opus-5-6", usage(200, 50))
    for _ in range(3):
        tracker.record_search()

    expected = {
        "triage": Decimal("0.00035"),  # 2000*0.10 + 300*0.50
        "navigator": Decimal("0.0138"),  # (1000*2 + 200*10 + 3000*2.5) + (500*2 + 100*10 + 3000*0.10)
        "extractor": Decimal("0.062"),  # 8000*4 + 1500*20
        "repair": Decimal("0.0018"),  # 200*4 + 50*20
    }
    assert tracker.llm_cost == sum(expected.values(), Decimal(0))
    assert tracker.search_cost == Decimal("0.03")
    assert tracker.total_cost == Decimal("0.10795")
    assert tracker.total_cost_usd == 0.10795
    assert tracker.cost_by_stage() == {
        "extractor": 0.062,
        "navigator": 0.0138,
        "repair": 0.0018,
        "search": 0.03,
        "triage": 0.00035,
    }
    assert (tracker.input_tokens, tracker.output_tokens) == (11_700, 2_150)
    assert (tracker.cache_read_tokens, tracker.cache_creation_tokens) == (3_000, 3_000)
    assert tracker.total_tokens == 11_700 + 2_150 + 3_000 + 3_000


def test_compute_cost_matches_the_tracker() -> None:
    from lead_enricher.config import PRICING_TABLE

    assert compute_cost(PRICING_TABLE["claude-opus-5-6"], input_tokens=1_000_000, output_tokens=1_000_000) == Decimal(
        "24"
    )


def test_unpriced_models_are_counted_but_not_costed() -> None:
    tracker = CostTracker()
    record = tracker.record("navigator", "claude-mystery-9", usage(1_000, 100))
    assert record is not None and not record.priced and record.cost_usd == Decimal(0)
    assert tracker.unpriced_models == {"claude-mystery-9"}
    assert tracker.input_tokens == 1_000 and tracker.total_cost == Decimal(0)
    assert tracker.record("navigator", "claude-sonnet-5-6", None) is None
    assert len(tracker.records) == 1


def test_search_stage_only_appears_when_searches_cost_money() -> None:
    free = CostTracker()
    free.record_search()
    assert "search" not in free.cost_by_stage() and free.search_cost == Decimal(0)


# --------------------------------------------------------------------------------------
# Calls that outlive their deadline are still costed
# --------------------------------------------------------------------------------------


class _Reply:
    def __init__(self, input_tokens: int, output_tokens: int) -> None:
        self.usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)


async def test_a_call_that_outlives_its_deadline_is_recorded_when_it_finishes() -> None:
    tracker = CostTracker()
    release = asyncio.Event()

    async def slow_call() -> _Reply:
        await release.wait()
        return _Reply(1_000_000, 100_000)

    with pytest.raises(TimeoutError):
        await tracker.guarded(
            slow_call(), stage="navigator", model="claude-sonnet-5-6", usage_of=lambda r: r.usage, within_s=0.01
        )
    assert tracker.pending_calls == 1 and tracker.records == []

    release.set()
    abandoned = await tracker.settle(1.0)

    assert abandoned == 0 and tracker.late_recorded == 1
    assert tracker.cost_by_stage() == {"navigator_late": 3.0}  # $2/MTok in + $10/MTok out (Sonnet 5.6)


async def test_a_cancelled_caller_does_not_lose_the_usage_and_stragglers_are_bounded() -> None:
    tracker = CostTracker()
    finish = asyncio.Event()

    async def call(tokens: int, gate: asyncio.Event) -> _Reply:
        await gate.wait()
        return _Reply(tokens, 0)

    caller = asyncio.ensure_future(
        tracker.guarded(call(500, finish), stage="extractor", model="claude-sonnet-5-6", usage_of=lambda r: r.usage)
    )
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    never = asyncio.Event()
    with pytest.raises(TimeoutError):
        await tracker.guarded(
            call(9, never), stage="navigator", model="claude-sonnet-5-6", usage_of=lambda r: r.usage, within_s=0.01
        )

    finish.set()
    await asyncio.sleep(0.01)
    abandoned = await tracker.settle(0.05)

    assert abandoned == 1  # the never-finishing call is cancelled, not awaited forever
    assert [(record.stage, record.input_tokens) for record in tracker.records] == [("extractor_late", 500)]


# --------------------------------------------------------------------------------------
# One-time conclude gate
# --------------------------------------------------------------------------------------


def thin_site_fetcher() -> FakeFetcher:
    """A homepage with no e-mail and no people, plus discoverable /about and /contact pages."""
    fetcher = FakeFetcher()
    fetcher.add_page("https://acme-corp.com/", page_html("Home"))
    fetcher.add_page("https://acme-corp.com/about", page_html("About"))
    fetcher.add_page("https://acme-corp.com/contact", page_html("Contact"))
    for path in ("/about", "/contact"):
        fetcher.probes[canonical_key(f"https://acme-corp.com{path}")] = 200
    return fetcher


CONCLUDE_ARGS = {"summary": "Homepage only.", "leadership_found": False, "unresolved_gaps": ["emails"]}


async def test_an_early_conclude_with_core_gaps_is_pushed_back_exactly_once(reporter: RunReporter) -> None:
    executor, state, _, _ = executor_for(reporter, make_settings(), thin_site_fetcher())
    await executor.execute(DISCOVER_SITE_MAP, {})
    state.steps_taken = 2

    first = await executor.execute(CONCLUDE, CONCLUDE_ARGS)
    second = await executor.execute(CONCLUDE, CONCLUDE_ARGS)

    assert first.content.startswith("status: not_yet") and not first.concluded and first.productive
    assert "a public contact e-mail address and founder or executive names" in first.content
    assert "https://acme-corp.com/contact" in first.content and "https://acme-corp.com/about" in first.content
    assert second.concluded and state.conclusion is not None and state.conclude_pushbacks == 1


@pytest.mark.parametrize(
    "condition",
    ["last_step", "no_pages_left", "little_time", "disabled", "no_gaps"],
)
async def test_the_conclude_gate_never_fires_when_another_step_cannot_help(
    reporter: RunReporter, condition: str
) -> None:
    settings = make_settings(conclude_gate=condition != "disabled")
    fetcher = thin_site_fetcher()
    if condition == "no_gaps":
        fetcher.add_page("https://acme-corp.com/", SAMPLE_HTML)  # e-mails and leaders on the homepage
    executor, state, _, _ = executor_for(reporter, settings, fetcher)
    await executor.execute(DISCOVER_SITE_MAP, {})
    if condition == "last_step":
        state.steps_taken = settings.max_steps - 1
    if condition == "no_pages_left":
        state.pages_reserved = settings.max_pages
    if condition == "little_time":
        state.deadline, state.clock = 100.0, lambda: 90.0

    outcome = await executor.execute(CONCLUDE, CONCLUDE_ARGS)

    assert outcome.concluded
