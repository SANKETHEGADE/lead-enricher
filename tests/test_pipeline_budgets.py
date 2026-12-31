"""Time budgets, the --high-precision fallback, bounded model calls, the dossier budget and the research gaps.

Everything runs offline against the scripted fakes in ``conftest.py``.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import anthropic
import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from conftest import (
    ABOUT_HTML,
    ABOUT_URL,
    ACME_HOME,
    SAMPLE_HTML,
    FakeClient,
    FakeFetcher,
    FakeMessages,
    FakeSessionFactory,
    add_page,
    api_status_error,
    draft_payload,
    json_message,
    make_settings,
    make_state,
    page_html,
)
from lead_enricher.agent import gemini as gemini_module
from lead_enricher.agent import orchestrator as orchestrator_module
from lead_enricher.agent.extractor import build_dossier
from lead_enricher.agent.gemini import GeminiClient, gemini_structured_call, transient_backoff, usage_from_gemini
from lead_enricher.agent.llm import FatalAPIError, structured_call
from lead_enricher.agent.orchestrator import LeadEnrichmentPipeline
from lead_enricher.agent.state import PageRecord, ResearchState, SearchRecord
from lead_enricher.agent.triage import triage_candidates
from lead_enricher.config import Settings
from lead_enricher.evidence import (
    compact_llms_txt,
    is_abbreviated_name,
    llms_txt_preamble,
    profile_title_name,
    render_harvest,
)
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.schemas import LeadExtractionDraft, OverviewRepair
from lead_enricher.scraper.browser import TextFetchResult
from lead_enricher.scraper.cleaner import PageMetrics, TokenEstimator, harvest_page
from lead_enricher.scraper.discovery import Candidate, read_root_resources, read_text_resources
from lead_enricher.scraper.urls import DomainScope, canonical_key
from lead_enricher.tools.registry import CONCLUDE, DISCOVER_SITE_MAP, ToolExecutor
from lead_enricher.tools.search import SearchClient, SearchHit
from test_gemini_backend import FakeGeminiModels, gemini_response, gemini_usage
from test_orchestrator_output_cli import ScriptedSearchProvider, acme_fetcher, new_client, script_acme_navigation
from test_tools_and_cost import triage_site_fetcher

HP_MODEL = "claude-opus-5-6"
STANDARD_MODEL = "claude-sonnet-5-6"
THREE_SENTENCES = "Acme builds API tools. Teams use it daily. It is popular."


class SlowModelMessages(FakeMessages):
    """Never answers requests for ``slow_model`` (until cancelled); everything else is scripted as usual."""

    def __init__(self, slow_model: str) -> None:
        super().__init__()
        self.slow_model = slow_model

    async def create(self, **kwargs: Any) -> Any:
        if kwargs.get("model") == self.slow_model and "tools" not in kwargs:
            self.calls.append({**kwargs, "_stage": self.stage_of(kwargs)})
            await asyncio.sleep(30)
        return await super().create(**kwargs)


@pytest.fixture
def quick_settle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Abandoned slow calls are cancelled after 0.2 s instead of 10 s, to keep the suite fast."""
    monkeypatch.setattr(orchestrator_module, "_LATE_CALL_WAIT_S", 0.2)


# -- --high-precision: one bounded attempt, then the standard extractor ------------------------------------


async def test_a_timed_out_high_precision_extraction_falls_back_to_the_standard_model(
    reporter: RunReporter, quick_settle: None
) -> None:
    messages = SlowModelMessages(HP_MODEL)
    client = new_client(messages)
    script_acme_navigation(messages)
    messages.script("LeadExtractionDraft", json_message(draft_payload()))
    sessions = FakeSessionFactory()
    sessions.queue(acme_fetcher())
    settings = make_settings(extraction_timeout_s=4.0)  # high-precision budget: min(80, 4 x 0.55) = 2.2 s
    runner = LeadEnrichmentPipeline(settings, client, sessions, None, reporter, high_precision=True)  # type: ignore[arg-type]

    started = time.monotonic()
    [report] = await runner.run_batch(["acme-corp.com"])

    assert report.status == "success"  # the draft from the fallback model, not a failed record
    assert time.monotonic() - started < 10
    extractor_calls = messages.calls_for("LeadExtractionDraft")
    assert [call["model"] for call in extractor_calls] == [HP_MODEL, STANDARD_MODEL]
    telemetry = report.telemetry
    assert any(
        w.startswith(f"high-precision extraction on {HP_MODEL} gave no draft; fell back to {STANDARD_MODEL}: timeout")
        for w in telemetry.errors_or_warnings
    )
    # The report names the model whose draft was used, and the attempted one separately.
    assert telemetry.models["extractor"] == STANDARD_MODEL
    assert telemetry.models["high_precision_attempted"] == HP_MODEL
    assert telemetry.abandoned_calls == 1 and telemetry.late_calls == 0


async def test_a_successful_high_precision_draft_is_used_and_repair_runs_on_the_standard_model(
    reporter: RunReporter,
) -> None:
    client = new_client()
    client.messages.script("LeadExtractionDraft", json_message(draft_payload(company_overview=THREE_SENTENCES)))
    client.messages.script(
        "OverviewRepair", json_message('{"company_overview": "Acme builds API tools. Teams use it daily."}')
    )
    state = make_state()
    add_page(state)
    add_page(state, ABOUT_URL, ABOUT_HTML)
    runner = LeadEnrichmentPipeline(make_settings(), client, FakeSessionFactory(), None, reporter, high_precision=True)  # type: ignore[arg-type]

    verified = await runner._extract_and_verify(state, CostTracker())

    assert verified is not None and verified.overview_valid and verified.repair_used
    [extract_call] = client.messages.calls_for("LeadExtractionDraft")
    [repair_call] = client.messages.calls_for("OverviewRepair")
    assert extract_call["model"] == HP_MODEL and extract_call["output_config"]["effort"] == "high"
    assert repair_call["model"] == STANDARD_MODEL and repair_call["output_config"]["effort"] == "low"
    assert "thinking" not in repair_call  # a mechanical rewrite: no extended thinking
    assert state.extraction_model == HP_MODEL


def acme_state() -> ResearchState:
    state = make_state()
    add_page(state)
    add_page(state, ABOUT_URL, ABOUT_HTML)
    return state


def drafted_models(client: FakeClient) -> list[str]:
    return [call["model"] for call in client.messages.calls_for("LeadExtractionDraft")]


@pytest.mark.parametrize(("kind", "status"), [(anthropic.NotFoundError, 404), (anthropic.PermissionDeniedError, 403)])
async def test_a_high_precision_model_the_key_cannot_use_falls_back_to_the_standard_model(
    reporter: RunReporter, kind: type[anthropic.APIStatusError], status: int
) -> None:
    client = new_client()
    script_acme_navigation(client.messages)
    client.messages.script(
        "LeadExtractionDraft", api_status_error(kind, status, "model not available"), json_message(draft_payload())
    )
    sessions = FakeSessionFactory()
    sessions.queue(acme_fetcher())
    runner = LeadEnrichmentPipeline(make_settings(), client, sessions, None, reporter, high_precision=True)  # type: ignore[arg-type]

    [report] = await runner.run_batch(["acme-corp.com"])

    assert report.status == "success"  # not a batch-wide fatal error: the standard model can still extract
    assert drafted_models(client) == [HP_MODEL, STANDARD_MODEL]
    telemetry = report.telemetry
    assert telemetry.models["extractor"] == STANDARD_MODEL
    assert telemetry.models["high_precision_attempted"] == HP_MODEL
    [warning] = [w for w in telemetry.errors_or_warnings if w.startswith(f"high-precision model {HP_MODEL}")]
    assert f"HTTP {status}" in warning and warning.endswith(f"fell back to {STANDARD_MODEL}")
    assert not any(w.startswith("fatal API error") for w in telemetry.errors_or_warnings)


async def test_an_invalid_key_on_the_high_precision_model_still_fails_the_batch_fast(reporter: RunReporter) -> None:
    client = new_client()
    script_acme_navigation(client.messages)
    client.messages.script(
        "LeadExtractionDraft", api_status_error(anthropic.AuthenticationError, 401, "invalid x-api-key")
    )
    sessions = FakeSessionFactory()
    sessions.queue(acme_fetcher())
    runner = LeadEnrichmentPipeline(make_settings(), client, sessions, None, reporter, high_precision=True)  # type: ignore[arg-type]

    reports = await runner.run_batch(["acme-corp.com", "globex.com"])

    assert [report.status for report in reports] == ["failed", "failed"]
    assert drafted_models(client) == [HP_MODEL]  # no fallback attempt: a bad key fails every model
    assert any(w.startswith("fatal API error: AuthenticationError") for w in reports[0].telemetry.errors_or_warnings)
    assert reports[1].telemetry.errors_or_warnings[0].startswith("skipped after a fatal API error")


async def test_a_fatal_error_on_the_standard_model_after_the_fallback_propagates(reporter: RunReporter) -> None:
    client = new_client()
    client.messages.script(
        "LeadExtractionDraft",
        api_status_error(anthropic.NotFoundError, 404, "no access to the high-precision model"),
        api_status_error(anthropic.NotFoundError, 404, "no access to the standard model"),
    )
    runner = LeadEnrichmentPipeline(make_settings(), client, FakeSessionFactory(), None, reporter, high_precision=True)  # type: ignore[arg-type]

    with pytest.raises(FatalAPIError, match="no access to the standard model") as caught:
        await runner._extract_and_verify(acme_state(), CostTracker())

    assert caught.value.status_code == 404
    assert drafted_models(client) == [HP_MODEL, STANDARD_MODEL]


@pytest.mark.parametrize(
    ("status", "message", "unavailable"),
    [
        (404, "models/gemini-3.8-flash is not found", True),
        (403, "Permission denied on this model", True),
        (401, "Request had invalid authentication credentials", False),
        (400, "API key not valid. Please pass a valid API key.", False),
    ],
)
async def test_gemini_fatal_errors_say_whether_only_the_model_is_unavailable(
    status: int, message: str, unavailable: bool
) -> None:
    models = FakeGeminiModels()
    models.script(genai_errors.ClientError(status, {"error": {"message": message}}))

    with pytest.raises(FatalAPIError) as caught:
        await gemini_structured_call(
            GeminiClient("unused", models_api=models),
            model="gemini-3.8-flash",
            system_prompt="s",
            user_content="u",
            schema=OverviewRepair,
            max_tokens=100,
            effort="high",
            stage="extractor",
            tracker=CostTracker(),
        )

    assert caught.value.status_code == status
    assert caught.value.model_unavailable is unavailable


async def test_a_failed_triage_call_is_reported_in_the_domain_warnings(reporter: RunReporter) -> None:
    settings = make_settings(site_map_candidate_limit=4)  # more candidates than fit, so triage runs
    client = FakeClient()
    client.messages.script("TriageResult", api_status_error(anthropic.InternalServerError, 503, "overloaded"))
    tracker = CostTracker()
    state = make_state(settings=settings)

    async def triage(domain: str, found: list[Candidate]) -> list[Candidate] | None:
        return await triage_candidates(client, settings, tracker, reporter, domain, found)

    executor = ToolExecutor(state, triage_site_fetcher(), None, settings, reporter, tracker, triage)
    await executor.execute(DISCOVER_SITE_MAP, {})

    assert len(client.messages.calls_for("TriageResult")) == 1
    assert state.site_map is not None and not state.site_map.triaged
    assert "triage unavailable; candidates ranked by URL heuristics" in state.site_map.notes
    assert "site-map triage gave no ranking; candidates ranked by URL heuristics" in state.warnings  # telemetry


async def test_optional_searches_are_skipped_when_little_extraction_budget_is_left(reporter: RunReporter) -> None:
    client = new_client()
    client.messages.script("LeadExtractionDraft", json_message(draft_payload()))
    state = make_state()
    add_page(state)
    provider = ScriptedSearchProvider({})
    runner = LeadEnrichmentPipeline(make_settings(), client, FakeSessionFactory(), SearchClient([provider]), reporter)  # type: ignore[arg-type]

    verified = await runner._extract_and_verify(state, CostTracker(), deadline=time.monotonic() + 12.0)

    assert verified is not None  # the draft is kept
    assert provider.queries == []
    assert any(w.startswith("leader confirmation searches skipped: only") for w in state.warnings)


async def test_a_slow_optional_search_is_abandoned_without_losing_the_draft(reporter: RunReporter) -> None:
    class HangingProvider(ScriptedSearchProvider):
        async def search(self, query: str, max_results: int) -> list[SearchHit]:
            self.queries.append(query)
            await asyncio.sleep(30)
            return []

    client = new_client()
    jane = {"name": "Jane Roe", "role": "CEO", "linkedin_url": None, "source_url": ACME_HOME}
    client.messages.script("LeadExtractionDraft", json_message(draft_payload(key_leadership=[jane])))
    state = make_state()
    add_page(state)  # one drafted leader: the generic "<company> founders CEO" confirmation query runs (and hangs)
    provider = HangingProvider({})
    runner = LeadEnrichmentPipeline(make_settings(), client, FakeSessionFactory(), SearchClient([provider]), reporter)  # type: ignore[arg-type]

    started = time.monotonic()
    verified = await runner._extract_and_verify(state, CostTracker(), deadline=time.monotonic() + 15.5)

    assert provider.queries == ["Acme Corp founders CEO"]
    assert verified is not None and [leader.name for leader in verified.lead.key_leadership] == ["Jane Roe"]
    assert time.monotonic() - started < 9  # abandoned before the 10 s reserve for repair and verification
    assert any("abandoned after" in w and "to keep the extracted draft" in w for w in state.warnings)


async def test_batches_run_domains_concurrently_up_to_the_limit_and_keep_input_order(
    reporter: RunReporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    running = 0
    peak = 0

    async def fake_enrich(self: LeadEnrichmentPipeline, domain: str) -> Any:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05 if domain.startswith("a") else 0.01)
        running -= 1
        return self._failed_report(domain, "stub", 0.0)

    monkeypatch.setattr(LeadEnrichmentPipeline, "enrich_domain", fake_enrich)
    runner = LeadEnrichmentPipeline(make_settings(concurrency=2), FakeClient(), FakeSessionFactory(), None, reporter)  # type: ignore[arg-type]

    reports = await runner.run_batch(["a1.com", "b2.com", "a3.com", "b4.com", "a5.com"])

    assert [report.lead.domain for report in reports] == ["a1.com", "b2.com", "a3.com", "b4.com", "a5.com"]
    assert peak == 2


# -- bounded model calls ------------------------------------------------------------------------------------


async def test_an_anthropic_structured_call_past_its_budget_is_a_retryable_timeout(client: FakeClient) -> None:
    client.messages.delays["OverviewRepair"] = 5.0
    client.messages.default("OverviewRepair", json_message('{"company_overview": "A. B."}'))
    tracker = CostTracker()

    result = await structured_call(
        client,  # type: ignore[arg-type]
        model=STANDARD_MODEL,
        system_prompt="s",
        user_content="u",
        schema=OverviewRepair,
        max_tokens=100,
        effort="low",
        stage="repair",
        tracker=tracker,
        within_s=0.05,
    )

    assert result.value is None and result.failure == "timeout after 0s" and result.retryable
    assert client.messages.calls[0]["timeout"] == 1.0  # the SDK's own per-request timeout is bounded too
    assert await tracker.settle(0.0) == 1 and tracker.abandoned_calls == 1


async def test_a_bounded_gemini_call_gets_one_sdk_attempt_and_a_matching_http_timeout() -> None:
    models = FakeGeminiModels()
    draft_json = LeadExtractionDraft.model_validate_json(draft_payload()).model_dump_json()
    models.script(gemini_response([genai_types.Part.from_text(text=draft_json)]))
    client = GeminiClient("unused", models_api=models)

    result = await gemini_structured_call(
        client,
        model="gemini-3.8-flash",
        system_prompt="s",
        user_content="u",
        schema=LeadExtractionDraft,
        max_tokens=100,
        effort="high",
        stage="extractor",
        tracker=CostTracker(),
        within_s=42.0,
    )

    assert result.value is not None
    config = models.calls[0]["config"]
    assert config.http_options.timeout == 42_000
    assert config.http_options.retry_options.attempts == 1  # no hidden 3 x 120 s SDK retries
    assert config.thinking_config.thinking_level == genai_types.ThinkingLevel.HIGH


async def test_gemini_minimal_thinking_and_an_unbounded_call_keep_the_client_defaults() -> None:
    models = FakeGeminiModels()
    models.script(gemini_response([genai_types.Part.from_text(text='{"company_overview": "A b. C d."}')]))
    client = GeminiClient("unused", models_api=models)

    await gemini_structured_call(
        client,
        model="gemini-3.5-flash-lite",
        system_prompt="s",
        user_content="u",
        schema=OverviewRepair,
        max_tokens=100,
        effort="low",
        stage="repair",
        tracker=CostTracker(),
        minimal_thinking=True,
    )

    config = models.calls[0]["config"]
    assert config.http_options is None
    assert config.thinking_config.thinking_level == genai_types.ThinkingLevel.MINIMAL


async def test_a_gemini_call_past_its_budget_is_a_retryable_timeout() -> None:
    class HangingModels(FakeGeminiModels):
        async def generate_content(self, **kwargs: Any) -> genai_types.GenerateContentResponse:
            await asyncio.sleep(30)
            raise AssertionError("unreachable")

    tracker = CostTracker()
    result = await gemini_structured_call(
        GeminiClient("unused", models_api=HangingModels()),
        model="gemini-3.8-flash",
        system_prompt="s",
        user_content="u",
        schema=OverviewRepair,
        max_tokens=100,
        effort="high",
        stage="extractor",
        tracker=tracker,
        within_s=0.05,
    )

    assert result.value is None and result.failure == "timeout after 0s" and result.retryable
    assert await tracker.settle(0.0) == 1


def test_gemini_tool_use_prompt_tokens_are_billed_as_input() -> None:
    meta = gemini_usage(prompt=1_000, candidates=50, thoughts=10, cached=200)
    meta.tool_use_prompt_token_count = 300

    usage = usage_from_gemini(meta)

    assert usage is not None
    assert (usage.input_tokens, usage.cache_read_input_tokens, usage.output_tokens) == (1_100, 200, 60)


async def test_transient_backoff_is_short_jittered_and_stays_inside_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def record(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(gemini_module.asyncio, "sleep", record)
    await transient_backoff(2, remaining_s=100.0)
    await transient_backoff(1, remaining_s=3.5)  # only 0.5 s above the minimum step time
    await transient_backoff(3, remaining_s=2.0)  # nothing to spare: no sleep

    assert 0.8 <= sleeps[0] <= 1.2 and sleeps[1] <= 0.5 and len(sleeps) == 2


async def test_settle_freezes_the_totals_against_stragglers() -> None:
    tracker = CostTracker()
    release = asyncio.Event()

    class Reply:
        usage = type("U", (), {"input_tokens": 10, "output_tokens": 1})()

    async def call() -> Reply:
        await release.wait()
        return Reply()

    with pytest.raises(TimeoutError):
        await tracker.guarded(
            call(), stage="extractor", model=STANDARD_MODEL, usage_of=lambda r: r.usage, within_s=0.01
        )

    assert await tracker.settle(0.0) == 1
    release.set()
    await asyncio.sleep(0.01)
    assert tracker.records == [] and tracker.abandoned_calls == 1 and tracker.late_recorded == 0


def test_a_claude_model_id_never_reaches_the_gemini_provider() -> None:
    def settings(**values: Any) -> Settings:
        return Settings(_env_file=None, llm_provider="gemini", gemini_api_key="k", **values)  # type: ignore[call-arg]

    # NAVIGATOR_MODEL=claude-... left uncommented (the old .env.example) used to send a Claude id to Gemini.
    assert settings(navigator_model="claude-sonnet-5-6").effective_model("navigator") == "gemini-3.5-flash-lite"
    assert settings(navigator_model="gemini-3.8-flash").effective_model("navigator") == "gemini-3.8-flash"
    anthropic = Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key="k", navigator_model="claude-x")  # type: ignore[call-arg]
    assert anthropic.effective_model("navigator") == "claude-x"


# -- dossier budget and evidence helpers --------------------------------------------------------------------

LLMS_TXT = (
    "# Acme\n\n> Acme builds API testing tools for engineering teams.\n\nAcme is used by 30,000 teams.\n\n"
    "## Docs\n"
    + "".join(
        f"- [Endpoint {index}](https://acme-corp.com/docs/api/{index}): reference page.\n" for index in range(400)
    )
    + "\n## Company\n- [About](https://acme-corp.com/about): who we are\n"
)


def llms_state(html_pages: int) -> ResearchState:
    state = make_state()
    for index in range(html_pages):
        add_page(state, f"https://www.acme-corp.com/page-{index}", page_html(f"Page {index}"))
    tokens = state.estimator.count(LLMS_TXT)
    url = "https://acme-corp.com/llms.txt"
    state.pages.append(
        PageRecord(
            url=url,
            requested_url=url,
            kind="llms_txt",
            title="llms.txt",
            markdown=LLMS_TXT,
            harvest=None,
            metrics=PageMetrics(url, len(LLMS_TXT), len(LLMS_TXT), tokens, tokens),
            content_hash="llms",
            fetch_method="httpx",
        )
    )
    return state


def test_llms_txt_is_compacted_in_the_dossier_once_real_pages_were_read() -> None:
    estimator = TokenEstimator("heuristic")
    compacted = compact_llms_txt(LLMS_TXT, estimator, 800)

    assert "Endpoint 7" not in compacted and "who we are" in compacted and estimator.count(compacted) <= 800
    dossier = build_dossier(llms_state(html_pages=2), make_settings())
    assert "Endpoint 399" not in dossier and "Acme builds API testing tools" in dossier
    # With fewer than two HTML pages llms.txt may be the main source, so it is not trimmed that way.
    assert "Endpoint 3" in build_dossier(llms_state(html_pages=1), make_settings())


def test_the_navigator_sees_the_opening_of_llms_txt() -> None:
    preamble = llms_txt_preamble(LLMS_TXT, TokenEstimator("heuristic"))

    assert preamble.startswith("# Acme") and "30,000 teams" in preamble and "Endpoint" not in preamble


def test_optimization_metrics_cover_html_pages_only() -> None:
    state = llms_state(html_pages=2)
    metrics = state.optimization_metrics()

    assert [page.url for page in metrics.pages] == [page.url for page in state.html_pages]
    assert metrics.raw_html_bytes == sum(page.metrics.raw_html_bytes for page in state.html_pages)


def test_repeated_harvest_items_are_rendered_once_per_dossier() -> None:
    state = make_state()
    add_page(state)
    # A second page with the same site chrome: footer, social links, e-mails and JSON-LD.
    add_page(state, "https://www.acme-corp.com/pricing", SAMPLE_HTML.replace("<title>", "<title>Pricing - "))
    dossier = build_dossier(state, make_settings())

    for key in ("social_links_found:", "footer_legal_hq:", "json_ld:", "emails_found:"):
        assert dossier.count(key) == 1, key  # listed under the first page only, which keeps the provenance
    assert dossier.count("linkedin_profiles_found:") == 2  # per-page people cards are not de-duplicated
    # Without a shared ``seen`` set each page lists everything, as the navigator's per-page observations do.
    second = render_harvest(state.html_pages[1].harvest)  # type: ignore[arg-type]
    assert any(line.startswith("social_links_found:") for line in second)


@pytest.mark.parametrize(
    ("title", "name", "abbreviated"),
    [
        ("Jordan D. - Founder, CEO @ Vapi | LinkedIn", "Jordan D.", True),
        ("Nikhil Gupta - Vapi (YC W21) | LinkedIn", "Nikhil Gupta", False),
        ("A. Smith - CTO - Acme | LinkedIn", "A. Smith", True),
        ("Paul Copplestone - CEO @ supabase.com. Go to supabase.com ... - LinkedIn", "Paul Copplestone", False),
        ("Vapi | LinkedIn", None, False),
    ],
)
def test_profile_titles_yield_the_person_and_whether_the_surname_is_abbreviated(
    title: str, name: str | None, abbreviated: bool
) -> None:
    assert profile_title_name(title) == name
    assert (name is not None and is_abbreviated_name(name)) is abbreviated


# -- research gaps and the conclude gate --------------------------------------------------------------------


def gate_executor(
    reporter: RunReporter, fetcher: FakeFetcher, *, search: SearchClient | None = None
) -> tuple[ToolExecutor, ResearchState]:
    settings = make_settings()
    state = make_state(settings=settings)
    return ToolExecutor(state, fetcher, search, settings, reporter, CostTracker()), state


async def test_an_about_page_without_leader_roles_is_not_leadership_evidence(reporter: RunReporter) -> None:
    fetcher = FakeFetcher()
    fetcher.add_page("https://acme-corp.com/", page_html("Home"))
    fetcher.add_page("https://acme-corp.com/about", page_html("About us"))
    executor, state = gate_executor(reporter, fetcher)
    await executor.execute(DISCOVER_SITE_MAP, {})
    await executor.execute("fetch_page_playwright", {"url": "/about", "purpose": "leadership"})

    assert "founder or executive names" in [label for label, _ in executor.research_gaps()]
    record = SearchRecord(
        "q",
        "leadership_linkedin",
        "fake",
        [SearchHit("Jane D. - CEO @ Acme", "https://www.linkedin.com/in/janed", "", "fake")],
    )
    state.searches.append(record)
    assert "founder or executive names" in [label for label, _ in executor.research_gaps()]  # "Jane D." only
    record.hits.append(SearchHit("Jane Doe - CEO - Acme | LinkedIn", "https://www.linkedin.com/in/janedoe", "", "fake"))
    assert "founder or executive names" not in [label for label, _ in executor.research_gaps()]


async def test_with_no_page_left_to_suggest_the_gate_suggests_targeted_searches(reporter: RunReporter) -> None:
    fetcher = FakeFetcher()
    fetcher.add_page("https://acme-corp.com/", page_html("Home"))
    executor, state = gate_executor(reporter, fetcher, search=SearchClient([ScriptedSearchProvider({})]))
    await executor.execute(DISCOVER_SITE_MAP, {})
    state.site_map.candidates = []  # type: ignore[union-attr]
    state.steps_taken = 2

    first = await executor.execute(
        CONCLUDE, {"summary": "Home only.", "leadership_found": False, "unresolved_gaps": []}
    )
    second = await executor.execute(
        CONCLUDE, {"summary": "Home only.", "leadership_found": False, "unresolved_gaps": []}
    )

    assert first.content.startswith("status: not_yet") and "search_external_web" in first.content
    assert "acme corp founders CEO" in first.content and "acme corp contact email" in first.content
    assert second.concluded


async def test_discovery_does_not_call_triage_when_the_candidates_already_fit(reporter: RunReporter) -> None:
    calls: list[int] = []

    async def triage(domain: str, found: list[Any]) -> list[Any] | None:
        calls.append(len(found))
        return None

    fetcher = FakeFetcher()
    fetcher.add_page("https://acme-corp.com/", page_html("Home"))
    fetcher.texts[canonical_key("https://acme-corp.com/llms.txt")] = LLMS_TXT
    settings = make_settings()
    state = make_state(settings=settings)
    executor = ToolExecutor(state, fetcher, None, settings, reporter, CostTracker(), triage)

    outcome = await executor.execute(DISCOVER_SITE_MAP, {})

    assert calls == []
    assert "== llms.txt (opening) ==" in outcome.content and "30,000 teams" in outcome.content


def test_off_site_form_and_booking_links_reach_the_dossier_once() -> None:
    html = """<html><body><nav><a href="https://calendly.com/acme/demo">Book a demo</a></nav>
      <main><h1>Acme</h1><a href="https://example.org/calendly.com/x">Not a booking page</a></main></body></html>"""
    harvest = harvest_page(html, ACME_HOME)
    seen: set[str] = set()

    first = render_harvest(harvest, seen)
    again = render_harvest(harvest, seen)

    assert "form_and_booking_links: https://calendly.com/acme/demo - Book a demo" in first
    assert not any(line.startswith("form_and_booking_links:") for line in again)


# -- discovery order ----------------------------------------------------------------------------------------


REBRAND_ORIGIN = "https://acme-corp.io"


class RebrandFetcher(FakeFetcher):
    """acme-corp.com redirects to acme-corp.io: the homepage, and llms.txt (served from the new origin)."""

    async def fetch_text(self, url: str, max_bytes: int = 1_500_000) -> TextFetchResult:
        if canonical_key(url) == canonical_key("https://acme-corp.com/llms.txt"):
            return TextFetchResult(url, f"{REBRAND_ORIGIN}/llms.txt", 200, text="# Acme\n- [Team](/team)\n")
        return await super().fetch_text(url, max_bytes)


def rebrand_fetcher() -> RebrandFetcher:
    fetcher = RebrandFetcher()
    fetcher.add_page("https://acme-corp.com/", page_html("Home"), final_url=f"{REBRAND_ORIGIN}/")
    child = f"{REBRAND_ORIGIN}/sitemap-pages.xml"
    index = f'<?xml version="1.0"?><sitemapindex><sitemap><loc>{child}</loc></sitemap></sitemapindex>'
    pages = f'<?xml version="1.0"?><urlset><url><loc>{REBRAND_ORIGIN}/about</loc></url></urlset>'
    fetcher.texts[canonical_key("https://acme-corp.com/sitemap.xml")] = index
    fetcher.texts[canonical_key(child)] = pages
    return fetcher


async def test_llms_txt_links_resolve_against_the_url_it_was_served_from() -> None:
    resources = await read_root_resources(rebrand_fetcher(), DomainScope("acme-corp.com"))

    assert resources.llms_links == [(f"{REBRAND_ORIGIN}/team", "Team")]


async def test_child_sitemaps_are_filtered_by_the_origin_the_homepage_landed_on(reporter: RunReporter) -> None:
    # Before the homepage is fetched, the rebranded origin is out of scope and its child sitemap is skipped.
    unadopted = await read_text_resources(rebrand_fetcher(), DomainScope("acme-corp.com"))
    assert unadopted.sitemap_urls == []

    settings = make_settings()
    state = make_state(settings=settings)
    executor = ToolExecutor(state, rebrand_fetcher(), None, settings, reporter, CostTracker())
    await executor.execute(DISCOVER_SITE_MAP, {})

    assert state.site_map is not None and state.site_map.sitemap_url_count == 1
    candidate_urls = {candidate.url for candidate in state.site_map.candidates}
    assert {f"{REBRAND_ORIGIN}/about", f"{REBRAND_ORIGIN}/team"} <= candidate_urls
