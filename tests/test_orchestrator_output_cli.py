"""Batch orchestration with failure isolation, the JSON/CSV writers, and the Typer CLI - fully offline."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Any, ClassVar

import anthropic
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from conftest import (
    ABOUT_HTML,
    ABOUT_URL,
    ACME_HOME,
    CONTACT_HTML,
    CONTACT_URL,
    FakeClient,
    FakeFetcher,
    FakeMessages,
    FakeSearchProvider,
    FakeSessionFactory,
    add_page,
    api_status_error,
    draft_payload,
    json_message,
    make_settings,
    make_state,
    message,
    page_html,
    thinking,
    tool_use,
)
from lead_enricher import cli
from lead_enricher.agent.navigator import NavigatorOutcome
from lead_enricher.agent.orchestrator import LeadEnrichmentPipeline, decide_status, empty_lead
from lead_enricher.agent.state import FetchFailure, ResearchState, SearchRecord
from lead_enricher.agent.verifier import VerifiedLead
from lead_enricher.config import DEFAULT_DOMAINS, Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.output import (
    CSV_COLUMNS,
    _safe_cell,
    append_checkpoint,
    build_batch_output,
    read_checkpoint,
    report_to_row,
    validate_json_file,
    write_csv,
    write_json,
)
from lead_enricher.schemas import (
    ContactPoints,
    DomainTelemetry,
    EmailEntry,
    EnrichedDomainReport,
    LeaderProfile,
    LeadExtractionResult,
    SourceCitation,
    TokenOptimizationMetrics,
)
from lead_enricher.tools.registry import CONCLUDE, DISCOVER_SITE_MAP, FETCH_PAGE
from lead_enricher.tools.search import SearchClient, SearchHit

TWO_SENTENCES = "Acme builds an API testing platform. It is used by 30,000 engineering teams."
CONCLUDE_INPUT = {"summary": "Done.", "leadership_found": True, "unresolved_gaps": []}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def script_acme_navigation(messages: FakeMessages) -> None:
    """discover -> two parallel fetches -> conclude, with thinking blocks as the real API returns them."""
    messages.script(
        "navigator",
        message([thinking("map first"), tool_use(DISCOVER_SITE_MAP, {}, "toolu_a1")]),
        message(
            [
                thinking("about + contact"),
                tool_use(FETCH_PAGE, {"url": "/about", "purpose": "leadership"}, "toolu_a2"),
                tool_use(FETCH_PAGE, {"url": "/contact", "purpose": "contacts"}, "toolu_a3"),
            ]
        ),
        message([tool_use(CONCLUDE, CONCLUDE_INPUT, "toolu_a4")]),
    )


def script_short_navigation(messages: FakeMessages, prefix: str) -> None:
    messages.script(
        "navigator",
        message([tool_use(DISCOVER_SITE_MAP, {}, f"toolu_{prefix}1")]),
        message([tool_use(CONCLUDE, CONCLUDE_INPUT, f"toolu_{prefix}2")]),
    )


def acme_fetcher() -> FakeFetcher:
    fetcher = FakeFetcher()
    fetcher.add_page(ACME_HOME)
    fetcher.add_page(ABOUT_URL, ABOUT_HTML)
    fetcher.add_page(CONTACT_URL, CONTACT_HTML)
    return fetcher


class HangingMessages(FakeMessages):
    """Hangs (until cancelled) on extractor calls for one domain - simulates a stuck extraction request."""

    def __init__(self, hang_domain: str) -> None:
        super().__init__()
        self.hang_domain = hang_domain

    async def create(self, **kwargs: Any) -> Any:
        content = kwargs["messages"][0]["content"]
        if "tools" not in kwargs and isinstance(content, str) and f"Target domain: {self.hang_domain}\n" in content:
            await asyncio.sleep(30)
        return await super().create(**kwargs)


def new_client(messages: FakeMessages | None = None) -> FakeClient:
    client = FakeClient()
    if messages is not None:
        client.messages = messages
    client.messages.default("TriageResult", json_message('{"candidates": []}'))
    return client


def pipeline(
    client: FakeClient, sessions: FakeSessionFactory, reporter: RunReporter, settings: Settings | None = None
) -> LeadEnrichmentPipeline:
    return LeadEnrichmentPipeline(settings or make_settings(), client, sessions, None, reporter)  # type: ignore[arg-type]


def lead(**overrides: Any) -> LeadExtractionResult:
    values: dict[str, Any] = {
        "company_name": "Acme Corp",
        "domain": "acme-corp.com",
        "company_overview": TWO_SENTENCES,
        "target_audience_icp": "Platform teams that ship APIs.",
        "icp_segments": ["Startups"],
        "contact_points": ContactPoints(
            emails=[EmailEntry(email="hello@acme-corp.com", category="general", source_url=ACME_HOME)]
        ),
        "key_leadership": [LeaderProfile(name="Jane Roe", role="CEO", source_type="on_site", source_url=ACME_HOME)],
        "data_confidence_score": 0.9,
        "confidence_rationale": "All on-site.",
    }
    values.update(overrides)
    return LeadExtractionResult(**values)


def report(status: str = "success", **telemetry: Any) -> EnrichedDomainReport:
    return EnrichedDomainReport(
        status=status,  # type: ignore[arg-type]
        lead=lead() if status != "failed" else empty_lead("acme-corp.com", "no evidence"),
        optimization_metrics=TokenOptimizationMetrics(
            raw_html_bytes=1000, clean_markdown_chars=100, reduction_pct=90.0
        ),
        telemetry=DomainTelemetry(**telemetry),
    )


# --------------------------------------------------------------------------------------
# Pipeline: end-to-end and failure isolation
# --------------------------------------------------------------------------------------


async def test_a_fully_grounded_domain_is_a_success(reporter: RunReporter) -> None:
    client = new_client()
    script_acme_navigation(client.messages)
    client.messages.script("LeadExtractionDraft", json_message(draft_payload()))
    fetcher = acme_fetcher()
    sessions = FakeSessionFactory()
    sessions.queue(fetcher)

    [result] = await pipeline(client, sessions, reporter).run_batch(["https://www.Acme-Corp.com/pricing"])

    assert result.status == "success"
    assert result.lead.domain == "acme-corp.com" and result.lead.company_name == "Acme Corp"
    assert {leader.name for leader in result.lead.key_leadership} == {"Jane Roe", "Raj Patel"}
    assert result.telemetry.pages_visited == 3 and result.telemetry.steps_taken == 3
    assert result.telemetry.estimated_cost_usd > 0
    assert set(result.telemetry.cost_by_stage_usd) == {"navigator", "extractor"}
    assert result.telemetry.models["navigator"] == "claude-sonnet-5-6"
    assert result.optimization_metrics.reduction_pct > 0
    assert fetcher.closed


async def test_one_domain_failing_never_stops_the_batch(reporter: RunReporter) -> None:
    messages = HangingMessages(hang_domain="hooli.xyz")
    client = new_client(messages)
    script_short_navigation(messages, "g")  # globex.com: homepage blocked by bot protection
    # initech.io: the browser session cannot be created, so no model call is made at all
    script_short_navigation(messages, "h")  # hooli.xyz: extraction hangs past its timeout
    script_acme_navigation(messages)  # acme-corp.com: the healthy domain after three failures
    messages.script("LeadExtractionDraft", json_message(draft_payload()))

    blocked = FakeFetcher()
    blocked.add_failure("https://globex.com/", "blocked", 403, "HTTP 403 (Cloudflare challenge)")
    hooli = FakeFetcher()
    hooli.add_page("https://hooli.xyz/", page_html("Hooli"))
    healthy = acme_fetcher()
    sessions = FakeSessionFactory()
    sessions.fail_on_call = {2}
    sessions.queue(blocked, hooli, healthy)

    settings = make_settings(extraction_timeout_s=1.0)
    reports = await pipeline(client, sessions, reporter, settings).run_batch(
        ["globex.com", "initech.io", "hooli.xyz", "acme-corp.com"]
    )

    assert [r.lead.domain for r in reports] == ["globex.com", "initech.io", "hooli.xyz", "acme-corp.com"]
    assert [r.status for r in reports] == ["failed", "failed", "failed", "success"]
    globex, initech, hooli_report, acme = (r.telemetry.errors_or_warnings for r in reports)
    assert any(w.startswith("blocked by bot protection") for w in globex)
    assert any("no evidence was collected" in w for w in globex)
    assert any(w.startswith("unexpected error: RuntimeError") for w in initech)
    assert any("extraction failed: timeout after 1s" in w for w in hooli_report)
    assert reports[2].telemetry.pages_visited == 1  # the evidence gathered before the hang is still reported
    for failed in reports[:3]:
        assert failed.lead.company_overview == "" and failed.lead.data_confidence_score == 0.0
        assert failed.lead.key_leadership == [] and failed.lead.missing_fields
    assert blocked.closed and hooli.closed and healthy.closed
    assert acme == [] or all("fatal" not in w for w in acme)


async def test_a_fatal_api_error_fails_fast_for_the_remaining_domains(reporter: RunReporter) -> None:
    client = new_client()
    client.messages.script("navigator", api_status_error(anthropic.AuthenticationError, 401, "invalid x-api-key"))
    sessions = FakeSessionFactory()
    first = acme_fetcher()
    sessions.queue(first)

    reports = await pipeline(client, sessions, reporter).run_batch(["acme-corp.com", "globex.com", "hooli.xyz"])

    assert [r.status for r in reports] == ["failed", "failed", "failed"]
    assert any(w.startswith("fatal API error: AuthenticationError") for w in reports[0].telemetry.errors_or_warnings)
    for skipped in reports[1:]:
        assert skipped.telemetry.errors_or_warnings[0].startswith("skipped after a fatal API error")
    assert len(client.messages.calls) == 1, "no further API calls after credentials are known to be bad"
    assert sessions._calls == 1 and first.closed


async def test_unexpected_errors_escaping_a_domain_are_contained(
    reporter: RunReporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = pipeline(new_client(), FakeSessionFactory(), reporter)
    original = runner.enrich_domain

    async def flaky(domain: str) -> EnrichedDomainReport:
        if domain == "globex.com":
            raise KeyError("boom")
        return await original(domain)

    monkeypatch.setattr(runner, "enrich_domain", flaky)
    runner._client.messages.default("navigator", message([tool_use(CONCLUDE, CONCLUDE_INPUT, "t")]))  # type: ignore[attr-defined]
    reports = await runner.run_batch(["globex.com", "hooli.xyz"])
    assert reports[0].status == "failed"
    assert reports[0].telemetry.errors_or_warnings == ["unexpected error: KeyError: 'boom'"]
    assert reports[1].lead.domain == "hooli.xyz"


async def test_invalid_domains_and_unpriced_models_are_reported(reporter: RunReporter) -> None:
    client = new_client()
    client.messages.default("navigator", message([tool_use(CONCLUDE, CONCLUDE_INPUT, "t")]))
    runner = pipeline(client, FakeSessionFactory(), reporter, make_settings(navigator_model="claude-unreleased-9"))
    invalid, unpriced = await runner.run_batch(["http://127.0.0.1", "acme-corp.com"])
    assert invalid.status == "failed" and invalid.telemetry.errors_or_warnings[0].startswith("invalid domain")
    assert "no pricing entry for model 'claude-unreleased-9'" in " ".join(unpriced.telemetry.errors_or_warnings)


async def test_a_time_budget_too_small_for_one_step_fails_cleanly(reporter: RunReporter) -> None:
    client = new_client()
    runner = pipeline(client, FakeSessionFactory(), reporter, make_settings(domain_timeout_s=2.0))
    [result] = await runner.run_batch(["acme-corp.com"])
    assert result.status == "failed" and client.messages.calls == []
    assert any("domain time budget" in w for w in result.telemetry.errors_or_warnings)


# --------------------------------------------------------------------------------------
# decide_status
# --------------------------------------------------------------------------------------


@pytest.fixture
def readable_state() -> ResearchState:
    state = make_state()
    add_page(state)
    return state


CONCLUDED = NavigatorOutcome("concluded", 3)


def test_complete_record_from_a_readable_site_is_success(readable_state: ResearchState) -> None:
    assert decide_status(readable_state, VerifiedLead(lead()), CONCLUDED) == "success"
    assert decide_status(readable_state, VerifiedLead(lead()), None) == "success"


@pytest.mark.parametrize(
    ("verified", "navigation"),
    [
        (VerifiedLead(lead(key_leadership=[])), CONCLUDED),
        (VerifiedLead(lead(contact_points=ContactPoints())), CONCLUDED),
        (VerifiedLead(lead(target_audience_icp="")), CONCLUDED),
        (VerifiedLead(lead(company_overview=""), overview_valid=False), CONCLUDED),
        (VerifiedLead(lead()), NavigatorOutcome("timeout", 5)),
        (VerifiedLead(lead()), NavigatorOutcome("errors", 3)),
        (VerifiedLead(lead()), NavigatorOutcome("api_stop", 1, "max_tokens")),
    ],
    ids=["no_leaders", "no_contacts", "no_icp", "invalid_overview", "timeout", "errors", "api_stop"],
)
def test_incomplete_records_are_partial_success(
    readable_state: ResearchState, verified: VerifiedLead, navigation: NavigatorOutcome
) -> None:
    assert decide_status(readable_state, verified, navigation) == "partial_success"


def test_a_contact_form_alone_counts_as_a_contact_channel(readable_state: ResearchState) -> None:
    form_only = lead(contact_points=ContactPoints(contact_form_urls=[CONTACT_URL]))
    assert decide_status(readable_state, VerifiedLead(form_only), CONCLUDED) == "success"


def test_search_only_evidence_from_a_blocked_site_is_never_success() -> None:
    state = make_state()
    state.failures.append(FetchFailure("https://acme-corp.com/", "blocked", 403, "challenge"))
    assert state.site_blocked
    assert decide_status(state, VerifiedLead(lead()), CONCLUDED) == "partial_success"


def test_no_record_or_an_empty_record_is_failed(readable_state: ResearchState) -> None:
    assert decide_status(readable_state, None, CONCLUDED) == "failed"
    empty = VerifiedLead(lead(company_overview="", target_audience_icp=""), overview_valid=False)
    assert decide_status(readable_state, empty, CONCLUDED) == "failed"


# --------------------------------------------------------------------------------------
# output.py
# --------------------------------------------------------------------------------------


def test_batch_totals_sum_every_report() -> None:
    reports = [
        report(
            "success",
            input_tokens=1_000,
            output_tokens=200,
            cache_read_tokens=50,
            cache_creation_tokens=10,
            search_queries_run=1,
            estimated_cost_usd=0.0123456,
            duration_seconds=12.345,
        ),
        report(
            "partial_success", input_tokens=500, output_tokens=100, estimated_cost_usd=0.0000014, duration_seconds=1.001
        ),
        report("failed"),
    ]
    batch = build_batch_output(reports, high_precision=True, search_enabled=False)
    totals = batch.totals
    assert (totals.domains, totals.succeeded, totals.partial, totals.failed) == (3, 1, 1, 1)
    assert (totals.input_tokens, totals.output_tokens) == (1_500, 300)
    assert (totals.cache_read_tokens, totals.cache_creation_tokens, totals.search_queries_run) == (50, 10, 1)
    assert totals.estimated_cost_usd == 0.012347
    assert totals.duration_seconds == 13.35
    assert batch.high_precision and not batch.search_enabled
    assert batch.pricing_snapshot and batch.generated_at.endswith("+00:00")


def test_write_json_is_atomic_and_round_trips(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "dir" / "output.json"
    batch = build_batch_output([report(), report("failed")], high_precision=False, search_enabled=True)

    write_json(target, batch)

    assert validate_json_file(target) == batch
    assert [path.name for path in target.parent.iterdir()] == ["output.json"], "no temp file may be left behind"
    assert json.loads(target.read_text(encoding="utf-8"))["totals"]["domains"] == 2


def test_a_failed_write_leaves_the_previous_file_intact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "output.json"
    first = build_batch_output([report()], high_precision=False, search_enabled=True)
    write_json(target, first)
    before = target.read_text(encoding="utf-8")

    def crash(self: Path, destination: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", crash)
    with pytest.raises(OSError, match="disk full"):
        write_json(target, build_batch_output([report("failed")] * 3, high_precision=True, search_enabled=False))
    assert target.read_text(encoding="utf-8") == before


def test_validate_json_file_rejects_records_that_break_the_schema(tmp_path: Path) -> None:
    target = tmp_path / "output.json"
    write_json(target, build_batch_output([report()], high_precision=False, search_enabled=True))
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["results"][0]["lead"]["company_overview"] = "Only one sentence here."
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValidationError, match="exactly 2 sentences"):
        validate_json_file(target)

    target.write_text('{"results": [', encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_json_file(target)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('=HYPERLINK("https://evil.example","click")', '\'=HYPERLINK("https://evil.example","click")'),
        ("+1 (415) 555-0100", "'+1 (415) 555-0100"),
        ("-2+3", "'-2+3"),
        ("@SUM(A1:A9)", "'@SUM(A1:A9)"),
        ("  \t=cmd|' /C calc'!A0", "'=cmd|' /C calc'!A0"),
        ("Acme builds\nAPI   tools", "Acme builds API tools"),
        ("a=b", "a=b"),
        (0.25, "0.25"),
        ("", ""),
    ],
)
def test_safe_cell_neutralises_formula_injection(value: object, expected: str) -> None:
    assert _safe_cell(value) == expected


def test_write_csv_neutralises_scraped_text_and_flattens_records(tmp_path: Path) -> None:
    hostile = report(errors_or_warnings=['=IMPORTXML("http://evil","//a")', "second warning"])
    hostile.lead.company_name = "=1+1"
    hostile.lead.contact_points.social_channels = {"linkedin": "https://www.linkedin.com/company/acme-corp"}
    target = tmp_path / "out" / "output.csv"

    write_csv(target, [hostile, report("failed")])

    raw = target.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM so spreadsheet apps detect the encoding"
    with target.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(CSV_COLUMNS) and len(rows) == 2
    assert rows[0]["company_name"] == "'=1+1"
    assert rows[0]["errors_or_warnings"].startswith("'=IMPORTXML")
    assert rows[0]["emails"] == "hello@acme-corp.com (general)"
    assert rows[0]["key_leadership"] == "Jane Roe (CEO) [on_site]"
    assert rows[0]["social_channels"] == "linkedin: https://www.linkedin.com/company/acme-corp"
    assert rows[1]["status"] == "failed" and rows[1]["data_confidence_score"] == "0.00"
    assert report_to_row(hostile)["reduction_pct"] == "90.0"


# --------------------------------------------------------------------------------------
# cli.py
# --------------------------------------------------------------------------------------


def test_parse_domains_merges_normalises_and_deduplicates() -> None:
    domains = cli.parse_domains(
        ["https://www.Postman.com/pricing", "supabase.com"], ["vapi.ai,postman.com", "supabase.com  example.org"]
    )
    assert domains == ["vapi.ai", "postman.com", "supabase.com", "example.org"]
    assert cli.parse_domains(None, None) == list(DEFAULT_DOMAINS)
    assert cli.parse_domains([], [" , "]) == list(DEFAULT_DOMAINS)


@pytest.mark.parametrize("bad", ["localhost", "http://10.0.0.1", "intranet", "https://user:pw@acme.com:8443"])
def test_parse_domains_rejects_non_public_targets(bad: str) -> None:
    with pytest.raises(ValueError):
        cli.parse_domains([bad], None)


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the CLI in an empty directory (no .env) with a deterministic, credential-free environment."""
    monkeypatch.chdir(tmp_path)
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "GEMINI_API_KEY",
        "LLM_PROVIDER",
        "TAVILY_API_KEY",
        "SERPAPI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TOKEN_ESTIMATOR", "heuristic")
    return tmp_path


def test_cli_exits_2_without_credentials(cli_env: Path) -> None:
    result = CliRunner().invoke(cli.app, ["acme-corp.com"])
    assert result.exit_code == 2
    assert "No Anthropic credentials found" in result.output
    assert not (cli_env / "output.json").exists()


def test_cli_exits_2_on_an_invalid_domain(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    result = CliRunner().invoke(cli.app, ["--domains", "acme-corp.com,localhost"])
    assert result.exit_code == 2 and "Invalid domain" in result.output


def test_cli_help_lists_the_documented_options() -> None:
    result = CliRunner().invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for option in ("--domains", "--output", "--csv", "--high-precision", "--no-search", "--concurrency"):
        assert option in result.output


class FakeBrowserManager:
    instances: ClassVar[list[FakeBrowserManager]] = []

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.available = True
        self.launch_error: str | None = None
        self.http_client = None
        self.started = self.stopped = False
        self.sessions: list[FakeFetcher] = []
        FakeBrowserManager.instances.append(self)

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def new_session(self) -> FakeFetcher:
        fetcher = acme_fetcher()
        self.sessions.append(fetcher)
        return fetcher


@pytest.fixture
def mocked_runtime(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = new_client()
    monkeypatch.setattr(cli, "build_client", lambda settings: client)
    monkeypatch.setattr(cli, "BrowserManager", FakeBrowserManager)
    FakeBrowserManager.instances = []
    return client


def test_cli_end_to_end_writes_validated_json_and_csv(mocked_runtime: FakeClient, cli_env: Path) -> None:
    script_acme_navigation(mocked_runtime.messages)
    mocked_runtime.messages.script("LeadExtractionDraft", json_message(draft_payload()))

    result = CliRunner().invoke(
        cli.app,
        ["acme-corp.com", "--output", "out/run.json", "--csv", "out/run.csv", "--no-search", "--high-precision"],
    )

    assert result.exit_code == 0, result.output
    batch = validate_json_file(cli_env / "out" / "run.json")
    assert batch.high_precision and not batch.search_enabled
    assert batch.totals.domains == 1 and batch.totals.succeeded == 1
    [record] = batch.results
    assert record.status == "success" and record.lead.domain == "acme-corp.com"
    assert record.telemetry.models["extractor"] == "claude-opus-5-6"
    assert "search_external_web" not in [tool["name"] for tool in mocked_runtime.messages.calls[0]["tools"]]
    extractor_call = mocked_runtime.messages.calls_for("LeadExtractionDraft")[0]
    assert extractor_call["model"] == "claude-opus-5-6" and extractor_call["output_config"]["effort"] == "high"

    with (cli_env / "out" / "run.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and rows[0]["domain"] == "acme-corp.com" and rows[0]["status"] == "success"

    [browser] = FakeBrowserManager.instances
    assert browser.started and browser.stopped and all(session.closed for session in browser.sessions)
    assert "1 record(s) validated against the schema" in result.output


def test_cli_exits_1_when_every_domain_fails(
    mocked_runtime: FakeClient, cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mocked_runtime.messages.default("navigator", message([tool_use(CONCLUDE, CONCLUDE_INPUT, "t")]))

    class EmptySite(FakeBrowserManager):
        async def new_session(self) -> FakeFetcher:
            return FakeFetcher()

    monkeypatch.setattr(cli, "BrowserManager", EmptySite)
    result = CliRunner().invoke(cli.app, ["acme-corp.com", "--no-search"])

    assert result.exit_code == 1
    batch = validate_json_file(cli_env / "output.json")
    assert batch.totals.failed == 1 and batch.results[0].lead.company_overview == ""


# --------------------------------------------------------------------------------------
# Post-audit behaviour: LinkedIn backfill, checkpointing, honest totals
# --------------------------------------------------------------------------------------


async def test_leaders_without_a_profile_get_one_targeted_linkedin_search(reporter: RunReporter) -> None:
    client = new_client()
    script_acme_navigation(client.messages)
    leaders = [
        {
            "name": "Jane Roe",
            "role": "CEO",
            "linkedin_url": "https://www.linkedin.com/in/jane-roe-acme/",
            "source_url": ACME_HOME,
        },
        {"name": "Maria Gomez", "role": "VP of Engineering", "linkedin_url": None, "source_url": ABOUT_URL},
    ]
    client.messages.script("LeadExtractionDraft", json_message(draft_payload(key_leadership=leaders)))
    sessions = FakeSessionFactory()
    sessions.queue(acme_fetcher())
    provider = FakeSearchProvider(
        "fake",
        [
            SearchHit(
                "Maria Gomez - VP Engineering - Acme Corp | LinkedIn",
                "https://www.linkedin.com/in/maria-gomez-acme",
                "Maria Gomez leads product engineering at Acme Corp.",
                "fake",
            )
        ],
    )
    runner = LeadEnrichmentPipeline(make_settings(), client, sessions, SearchClient([provider]), reporter)  # type: ignore[arg-type]
    seen: list[str] = []

    [result] = await runner.run_batch(["acme-corp.com"], on_report=lambda done: seen.append(done.lead.domain))

    assert provider.queries == ['"Maria Gomez" Acme Corp LinkedIn']  # Jane already had a verified profile
    maria = result.lead.key_leadership[1]
    assert maria.linkedin_url == "https://www.linkedin.com/in/maria-gomez-acme"
    assert result.telemetry.search_queries == ['"Maria Gomez" Acme Corp LinkedIn']
    assert any("linkedin_url for Maria Gomez filled from evidence" in w for w in result.telemetry.errors_or_warnings)
    assert seen == ["acme-corp.com"]  # the per-domain callback fired as the domain finished
    assert result.telemetry.pages_visited == 3 and result.telemetry.text_resources_read == 0


class ScriptedSearchProvider:
    """Answers each query from a table (anything else gets no hits) and records the queries it was sent."""

    name = "fake"

    def __init__(self, answers: dict[str, list[SearchHit]]) -> None:
        self._answers = answers
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int) -> list[SearchHit]:
        self.queries.append(query)
        return self._answers.get(query, [])[:max_results]


JANE = {"name": "Jane Roe", "role": "CEO", "linkedin_url": "https://www.linkedin.com/in/jane-roe-acme/"}
SAM = {"name": "Sam Okafor", "role": "COO", "linkedin_url": "https://www.linkedin.com/in/samokafor"}


async def extract_and_verify_with_search(
    reporter: RunReporter,
    leaders: list[dict[str, Any]],
    answers: dict[str, list[SearchHit]],
    *,
    abbreviated: bool = True,
) -> tuple[VerifiedLead | None, ResearchState, CostTracker, ScriptedSearchProvider, FakeClient]:
    """vapi.ai run, in miniature: a LinkedIn title abbreviates the surname ("Sam O.") but the slug spells it out."""
    state = make_state()
    add_page(state)  # names Jane Roe and Raj Patel (two on-site LinkedIn profiles), never Sam Okafor
    if abbreviated:
        hit = SearchHit(
            "Sam O. - Co-founder, COO @ Acme Corp | LinkedIn",
            "https://www.linkedin.com/in/samokafor",
            "Sam O. Co-founder at Acme Corp. Building API testing tools.",
            "fake",
        )
        state.searches.append(SearchRecord("Acme Corp founders LinkedIn", "leadership_linkedin", "fake", [hit]))
    client = new_client()
    drafted = [{**leader, "source_url": ACME_HOME} for leader in leaders]
    client.messages.script("LeadExtractionDraft", json_message(draft_payload(key_leadership=drafted)))
    provider = ScriptedSearchProvider(answers)
    runner = LeadEnrichmentPipeline(make_settings(), client, FakeSessionFactory(), SearchClient([provider]), reporter)  # type: ignore[arg-type]
    tracker = CostTracker(0.0)
    verified = await runner._extract_and_verify(state, tracker)
    return verified, state, tracker, provider, client


PRESS_HIT = SearchHit(
    "Acme Corp names co-founder Sam Okafor COO",
    "https://technews.example.org/acme-coo",
    "Acme Corp co-founder Sam Okafor will run operations.",
    "fake",
)
PRE_EXTRACTION_QUERY = "acme corp founders CEO"  # brand label of acme-corp.com: the company name isn't known yet


async def test_an_abbreviated_founder_is_confirmed_by_a_bounded_non_linkedin_search(reporter: RunReporter) -> None:
    verified, state, tracker, provider, _ = await extract_and_verify_with_search(
        reporter, [JANE, SAM], {'"Sam Okafor" Acme Corp': [PRESS_HIT]}
    )

    # The abbreviated LinkedIn title triggers one search before extraction; after it, one name query (Sam's
    # first name and slug match affiliated evidence). The generic query already ran, so it is not repeated.
    assert provider.queries == [PRE_EXTRACTION_QUERY, '"Sam Okafor" Acme Corp']
    assert not any("linkedin" in query.lower() for query in provider.queries)
    assert [record.purpose for record in state.searches[1:]] == ["leader_confirmation"] * 2
    assert tracker.search_calls == 2
    assert verified is not None
    assert [(leader.name, leader.linkedin_url) for leader in verified.lead.key_leadership] == [
        ("Jane Roe", "https://www.linkedin.com/in/jane-roe-acme/"),  # the on-site link, as written
        ("Sam Okafor", "https://www.linkedin.com/in/samokafor"),  # grounded by the press hit, so the slug counts
    ]
    assert not any(item.startswith(("leader:", "linkedin_url:")) for item in verified.stripped)


async def test_the_pre_extraction_search_lets_the_extractor_see_the_full_name(reporter: RunReporter) -> None:
    verified, _, _, provider, client = await extract_and_verify_with_search(
        reporter, [JANE, SAM], {PRE_EXTRACTION_QUERY: [PRESS_HIT]}
    )

    dossier = client.messages.calls_for("LeadExtractionDraft")[0]["messages"][0]["content"]
    assert "Sam Okafor" in dossier  # the extractor read the full name, not only "Sam O."
    assert provider.queries == [PRE_EXTRACTION_QUERY]  # both leaders confirmed: nothing more to search
    assert verified is not None and [leader.name for leader in verified.lead.key_leadership] == [
        "Jane Roe",
        "Sam Okafor",
    ]


async def test_a_founder_the_confirmation_search_cannot_spell_out_is_still_stripped(reporter: RunReporter) -> None:
    namesake = SearchHit(
        "Sam Okafor - Head chef at Bistro Uno",
        "https://bistro.example.com/team",
        "Sam Okafor runs the kitchen.",
        "fake",
    )

    verified, state, tracker, provider, _ = await extract_and_verify_with_search(
        reporter, [JANE, SAM], {'"Sam Okafor" Acme Corp': [namesake]}
    )

    assert provider.queries == [PRE_EXTRACTION_QUERY, '"Sam Okafor" Acme Corp']  # a hit, so no unquoted retry
    assert tracker.search_calls == len(state.searches) - 1 == 2
    assert verified is not None
    assert [leader.name for leader in verified.lead.key_leadership] == ["Jane Roe"]
    assert "leader: Sam Okafor (named only in search results that never mention the company)" in verified.stripped
    assert any(f"leader confirmation search failed for {PRE_EXTRACTION_QUERY!r}" in w for w in state.warnings)


async def test_a_quoted_name_query_with_no_hits_is_retried_once_unquoted(reporter: RunReporter) -> None:
    verified, _, tracker, provider, _ = await extract_and_verify_with_search(
        reporter, [JANE, SAM], {"Sam Okafor Acme Corp": [PRESS_HIT]}
    )

    assert provider.queries == [PRE_EXTRACTION_QUERY, '"Sam Okafor" Acme Corp', "Sam Okafor Acme Corp"]
    assert tracker.search_calls == 3
    assert verified is not None and [leader.name for leader in verified.lead.key_leadership] == [
        "Jane Roe",
        "Sam Okafor",
    ]


async def test_fewer_than_two_confirmed_leaders_still_runs_the_generic_query(reporter: RunReporter) -> None:
    # Every drafted leader is grounded, but there is only one: look for the rest of the founding team.
    verified, _, _, provider, _ = await extract_and_verify_with_search(reporter, [JANE], {}, abbreviated=False)

    assert provider.queries == ["Acme Corp founders CEO"]
    assert verified is not None and [leader.name for leader in verified.lead.key_leadership] == ["Jane Roe"]


async def test_no_confirmation_search_without_a_partial_match_once_two_leaders_are_grounded(
    reporter: RunReporter,
) -> None:
    raj = {"name": "Raj Patel", "role": "CTO", "linkedin_url": "https://www.linkedin.com/in/rajpatel"}
    invented = {"name": "Zed Quill", "role": "CFO", "linkedin_url": None}

    verified, _, tracker, provider, _ = await extract_and_verify_with_search(
        reporter, [JANE, raj, invented], {}, abbreviated=False
    )

    # Two on-site profiles with full names: no pre-extraction search; two confirmed leaders: no generic query.
    assert provider.queries == [] and tracker.search_calls == 0
    assert verified is not None
    assert [leader.name for leader in verified.lead.key_leadership] == ["Jane Roe", "Raj Patel"]
    assert "leader: Zed Quill (name does not appear in fetched or search evidence)" in verified.stripped


def test_research_counts_as_complete_only_when_the_model_ended_it() -> None:
    from lead_enricher.agent.orchestrator import research_complete

    assert research_complete(NavigatorOutcome("concluded", 3)) and research_complete(NavigatorOutcome("max_steps", 8))
    assert research_complete(None)
    for stop in ("timeout", "errors", "api_stop"):
        assert not research_complete(NavigatorOutcome(stop, 2))  # type: ignore[arg-type]


def test_batch_duration_is_the_wall_clock_and_the_domain_sum_is_kept_separately() -> None:
    reports = [report(duration_seconds=10.0), report(duration_seconds=12.5)]

    concurrent = build_batch_output(reports, high_precision=False, search_enabled=True, wall_clock_s=13.04)

    assert concurrent.totals.duration_seconds == 13.04 and concurrent.totals.domain_seconds_total == 22.5


def test_checkpoint_round_trips_and_ignores_a_torn_last_line(tmp_path: Path) -> None:
    target = tmp_path / "output.json.partial.jsonl"
    append_checkpoint(target, report())
    append_checkpoint(target, report("failed"))
    with target.open("a", encoding="utf-8") as handle:
        handle.write('{"status": "succ')  # crash mid-write

    restored = read_checkpoint(target)

    assert [entry.status for entry in restored] == ["success", "failed"]
    assert read_checkpoint(tmp_path / "missing.jsonl") == []


def test_csv_carries_phones_sources_and_leader_provenance(tmp_path: Path) -> None:
    record = report(unverified_claims=["45,000"])
    record.lead.contact_points.phones = ["+14155550100"]
    record.lead.sources_used = [SourceCitation(url=ACME_HOME, source_type="on_site", used_for="overview")]
    target = tmp_path / "out.csv"

    write_csv(target, [record])

    with target.open(encoding="utf-8-sig", newline="") as handle:
        [row] = list(csv.DictReader(handle))
    assert row["phones"] == "'+14155550100"  # formula-safe: a leading "+" is neutralised
    assert row["sources_used"] == f"{ACME_HOME} [on_site]"
    assert row["leader_sources"] == f"Jane Roe: {ACME_HOME}"
    assert row["unverified_claims"] == "45,000"


def test_ctrl_c_keeps_every_finished_domain(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    async def interrupted_run(domains: list[str], settings: Settings, reporter: RunReporter, **kwargs: Any) -> Any:
        kwargs["on_report"](report())  # the first domain finished...
        raise KeyboardInterrupt  # ...then the operator pressed Ctrl+C

    monkeypatch.setattr(cli, "run_pipeline", interrupted_run)

    result = CliRunner().invoke(cli.app, ["acme-corp.com", "globex.com", "--output", "out/run.json"])

    assert result.exit_code == 130
    saved = validate_json_file(cli_env / "out" / "run.json")
    assert [entry.lead.domain for entry in saved.results] == ["acme-corp.com"]
    assert "Wrote 1 of 2 finished record(s)" in result.output
    assert not (cli_env / "out" / "run.json.partial.jsonl").exists()


def test_high_precision_warns_when_it_would_reuse_the_extractor_model(
    mocked_runtime: FakeClient, cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HIGH_PRECISION_MODEL", "claude-sonnet-5-6")
    script_acme_navigation(mocked_runtime.messages)
    mocked_runtime.messages.script("LeadExtractionDraft", json_message(draft_payload()))

    result = CliRunner().invoke(cli.app, ["acme-corp.com", "--no-search", "--high-precision"])

    assert "--high-precision uses the same model as the normal extractor" in result.output
