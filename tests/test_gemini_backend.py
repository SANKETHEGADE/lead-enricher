"""Gemini backend adapter: config routing, token accounting, structured outputs, and tool-loop history."""

from __future__ import annotations

import copy
from collections import deque
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from typer.testing import CliRunner

from conftest import (
    ABOUT_HTML,
    ABOUT_URL,
    ACME_HOME,
    CONTACT_HTML,
    CONTACT_URL,
    FakeFetcher,
    FakeSessionFactory,
    draft_payload,
    make_settings,
    make_state,
)
from lead_enricher import cli
from lead_enricher.agent.gemini import (
    GeminiClient,
    gemini_structured_call,
    gemini_tools_from,
    to_gemini_thinking_level,
    usage_from_gemini,
)
from lead_enricher.agent.llm import FatalAPIError, structured_call
from lead_enricher.agent.navigator import Navigator, NavigatorOutcome
from lead_enricher.agent.orchestrator import LeadEnrichmentPipeline
from lead_enricher.config import PRICING_TABLE, Settings, pricing_for
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker, compute_cost
from lead_enricher.schemas import LeadExtractionDraft
from lead_enricher.tools.registry import CONCLUDE, DISCOVER_SITE_MAP, FETCH_PAGE, ToolExecutor, build_tools


class FakeGeminiModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._queue: deque[genai_types.GenerateContentResponse | BaseException] = deque()

    def script(self, *items: genai_types.GenerateContentResponse | BaseException) -> None:
        self._queue.extend(items)

    async def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: genai_types.GenerateContentConfig,
    ) -> genai_types.GenerateContentResponse:
        snapshot_contents = copy.deepcopy(contents) if isinstance(contents, list) else contents
        self.calls.append({"model": model, "contents": snapshot_contents, "config": config, "_live": contents})
        if not self._queue:
            raise AssertionError("no scripted Gemini response left")
        item = self._queue.popleft()
        if isinstance(item, BaseException):
            raise item
        return item


def gemini_usage(
    prompt: int = 100, candidates: int = 20, thoughts: int = 10, cached: int = 0
) -> genai_types.GenerateContentResponseUsageMetadata:
    return genai_types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        cached_content_token_count=cached,
        total_token_count=prompt + candidates + thoughts,
    )


def gemini_response(
    parts: list[genai_types.Part],
    *,
    finish_reason: genai_types.FinishReason = genai_types.FinishReason.STOP,
    usage: genai_types.GenerateContentResponseUsageMetadata | None = None,
) -> genai_types.GenerateContentResponse:
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(role="model", parts=parts),
                finish_reason=finish_reason,
            )
        ],
        usage_metadata=usage or gemini_usage(),
    )


def fc_part(name: str, args: dict[str, Any], call_id: str, sig: bytes | None = None) -> genai_types.Part:
    return genai_types.Part(
        function_call=genai_types.FunctionCall(id=call_id, name=name, args=args),
        thought_signature=sig,
    )


# --------------------------------------------------------------------------------------
# Config routing & pricing
# --------------------------------------------------------------------------------------


def test_provider_resolution_and_effective_models() -> None:
    gemini_only = Settings(_env_file=None, gemini_api_key="gem-key")  # type: ignore[call-arg]
    assert gemini_only.resolve_provider() == "gemini"
    assert gemini_only.has_credentials_for() is True
    assert gemini_only.effective_model("navigator") == "gemini-3.5-flash-lite"
    assert gemini_only.effective_model("extractor") == "gemini-3.5-flash-lite"
    assert gemini_only.effective_model("high_precision") == "gemini-3.8-flash"
    assert gemini_only.effective_model("triage") == "gemini-3.5-flash-lite"

    both_auto = Settings(_env_file=None, anthropic_api_key="ant-key", gemini_api_key="gem-key")  # type: ignore[call-arg]
    assert both_auto.resolve_provider() == "anthropic"
    assert both_auto.effective_model("navigator") == "claude-sonnet-5-6"

    forced_gemini = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        anthropic_api_key="ant-key",
        gemini_api_key="gem-key",
        navigator_model="gemini-3.8-flash",
    )
    assert forced_gemini.resolve_provider() == "gemini"
    assert forced_gemini.effective_model("navigator") == "gemini-3.8-flash"
    assert forced_gemini.effective_model("extractor") == "gemini-3.5-flash-lite"


def test_gemini_pricing_and_usage_normalization() -> None:
    assert pricing_for("gemini-3.5-flash-lite") is PRICING_TABLE["gemini-3.5-flash-lite"]
    assert pricing_for("models/gemini-3.5-flash-lite") is PRICING_TABLE["gemini-3.5-flash-lite"]
    assert pricing_for("gemini-3.8-flash") is PRICING_TABLE["gemini-3.8-flash"]

    normalized = usage_from_gemini(gemini_usage(prompt=1_000, candidates=150, thoughts=50, cached=400))
    assert normalized is not None
    assert normalized.input_tokens == 600
    assert normalized.output_tokens == 200
    assert normalized.cache_read_input_tokens == 400
    assert normalized.cache_creation_input_tokens == 0

    tracker = CostTracker()
    record = tracker.record("extractor", "gemini-3.5-flash-lite", normalized)
    assert record is not None
    expected = compute_cost(
        PRICING_TABLE["gemini-3.5-flash-lite"],
        input_tokens=600,
        output_tokens=200,
        cache_read_tokens=400,
    )
    assert record.cost_usd == expected == Decimal("0.000692")
    assert to_gemini_thinking_level("max") == genai_types.ThinkingLevel.XHIGH


# --------------------------------------------------------------------------------------
# Structured calls & navigator loop
# --------------------------------------------------------------------------------------


async def test_gemini_structured_call_validates_and_handles_errors() -> None:
    models = FakeGeminiModels()
    client = GeminiClient("test-key", models_api=models)
    tracker = CostTracker()

    models.script(gemini_response([genai_types.Part.from_text(text=draft_payload())]))
    ok = await structured_call(
        client,
        model="gemini-3.5-flash-lite",
        system_prompt="Extract.",
        user_content="Dossier",
        schema=LeadExtractionDraft,
        max_tokens=2_000,
        effort="medium",
        stage="extractor",
        tracker=tracker,
    )
    assert ok.ok and ok.value is not None and ok.value.company_name == "Acme Corp"
    assert len(tracker.records) == 1

    models.script(
        gemini_response(
            [genai_types.Part.from_text(text='{"partial":')],
            finish_reason=genai_types.FinishReason.MAX_TOKENS,
        )
    )
    truncated = await gemini_structured_call(
        client,
        model="gemini-3.5-flash-lite",
        system_prompt="Extract.",
        user_content="Dossier",
        schema=LeadExtractionDraft,
        max_tokens=2_000,
        effort="low",
        stage="extractor",
        tracker=tracker,
    )
    assert not truncated.ok and truncated.retryable and truncated.failure == "finish_reason=MAX_TOKENS"

    models.script(genai_errors.ServerError(503, {"error": {"message": "high demand"}}))
    busy = await gemini_structured_call(
        client,
        model="gemini-3.5-flash-lite",
        system_prompt="Extract.",
        user_content="Dossier",
        schema=LeadExtractionDraft,
        max_tokens=2_000,
        effort="low",
        stage="extractor",
        tracker=tracker,
    )
    assert not busy.ok and busy.retryable

    models.script(genai_errors.ClientError(400, {"error": {"message": "API key not valid"}}))
    with pytest.raises(FatalAPIError, match="API key not valid"):
        await gemini_structured_call(
            client,
            model="gemini-3.5-flash-lite",
            system_prompt="Extract.",
            user_content="Dossier",
            schema=LeadExtractionDraft,
            max_tokens=2_000,
            effort="low",
            stage="extractor",
            tracker=tracker,
        )


async def test_gemini_navigator_preserves_thought_signatures_and_runs_parallel_tools(
    reporter: RunReporter,
) -> None:
    models = FakeGeminiModels()
    client = GeminiClient("test-key", models_api=models)
    models.script(
        gemini_response([fc_part(DISCOVER_SITE_MAP, {}, "call_1", sig=b"sig-1")]),
        gemini_response(
            [
                fc_part(FETCH_PAGE, {"url": "/about", "purpose": "leadership"}, "call_2", sig=b"sig-2"),
                fc_part(FETCH_PAGE, {"url": "/contact", "purpose": "contacts"}, "call_3"),
            ]
        ),
        gemini_response(
            [fc_part(CONCLUDE, {"summary": "Done.", "leadership_found": True, "unresolved_gaps": []}, "call_4")]
        ),
    )

    settings = make_settings(llm_provider="gemini", gemini_api_key="gem-key")
    state = make_state(settings=settings)
    fetcher = FakeFetcher()
    fetcher.add_page(ACME_HOME)
    fetcher.add_page(ABOUT_URL, ABOUT_HTML)
    fetcher.add_page(CONTACT_URL, CONTACT_HTML)
    executor = ToolExecutor(state, fetcher, None, settings, reporter, CostTracker())
    tracker = CostTracker()

    outcome = await Navigator(client, settings, reporter).run(
        state,
        executor,
        tracker,
        build_tools(search_enabled=False),
        deadline=1e12,
        search_enabled=False,
    )

    assert outcome == NavigatorOutcome("concluded", 3)
    assert len(models.calls) == 3
    history = models.calls[-1]["_live"]
    assert history[1].parts[0].thought_signature == b"sig-1"
    assert history[3].parts[0].thought_signature == b"sig-2"
    reply_parts = history[4].parts
    assert [part.function_response.id for part in reply_parts[:2]] == ["call_2", "call_3"]
    assert (reply_parts[-1].text or "").startswith("[budget]")
    assert len(state.html_pages) == 3
    assert len(gemini_tools_from(build_tools(search_enabled=True))[0].function_declarations or []) == 4


async def test_gemini_navigator_discards_malformed_tool_call_turns(reporter: RunReporter) -> None:
    models = FakeGeminiModels()
    client = GeminiClient("test-key", models_api=models)
    models.script(
        gemini_response(
            [fc_part(FETCH_PAGE, {}, "bad")],
            finish_reason=genai_types.FinishReason.MALFORMED_FUNCTION_CALL,
        ),
        gemini_response(
            [fc_part(CONCLUDE, {"summary": "Done.", "leadership_found": True, "unresolved_gaps": []}, "ok")]
        ),
    )

    settings = make_settings(llm_provider="gemini", gemini_api_key="gem-key")
    state = make_state(settings=settings)
    executor = ToolExecutor(state, FakeFetcher(), None, settings, reporter, CostTracker())
    outcome = await Navigator(client, settings, reporter).run(
        state, executor, CostTracker(), build_tools(search_enabled=False), deadline=1e12, search_enabled=False
    )

    assert outcome == NavigatorOutcome("concluded", 2)
    assert "navigator turn discarded: MALFORMED_FUNCTION_CALL" in state.warnings


async def test_gemini_pipeline_and_cli_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reporter: RunReporter
) -> None:
    models = FakeGeminiModels()
    models.script(
        gemini_response([fc_part(DISCOVER_SITE_MAP, {}, "c1")]),
        gemini_response(
            [fc_part(FETCH_PAGE, {"url": "/about", "purpose": "leadership"}, "c2")],
        ),
        gemini_response(
            [fc_part(CONCLUDE, {"summary": "Done.", "leadership_found": True, "unresolved_gaps": []}, "c3")]
        ),
        gemini_response([genai_types.Part.from_text(text=draft_payload())]),
    )
    fake_client = GeminiClient("gem-key", models_api=models)
    fetcher = FakeFetcher()
    fetcher.add_page(ACME_HOME)
    fetcher.add_page(ABOUT_URL, ABOUT_HTML)
    sessions = FakeSessionFactory()
    sessions.queue(fetcher)

    settings = Settings(_env_file=None, gemini_api_key="gem-key", token_estimator="heuristic")  # type: ignore[call-arg]
    pipeline = LeadEnrichmentPipeline(settings, fake_client, sessions, None, reporter)
    [report] = await pipeline.run_batch(["acme-corp.com"])
    assert report.status == "success"
    assert report.telemetry.models["navigator"] == "gemini-3.5-flash-lite"
    assert report.telemetry.estimated_cost_usd > 0

    monkeypatch.chdir(tmp_path)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GEMINI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    missing = CliRunner().invoke(cli.app, ["acme-corp.com", "--provider", "gemini"])
    assert missing.exit_code == 2
    assert "No Gemini credentials found" in missing.output

    built = cli.build_client(Settings(_env_file=None, gemini_api_key="gem-key"))  # type: ignore[call-arg]
    assert isinstance(built, GeminiClient)
    await built.close()


async def test_gemini_navigator_runs_no_tools_from_a_truncated_turn(reporter: RunReporter) -> None:
    # A turn cut off at MAX_TOKENS may carry incomplete calls: none of them may run.
    models = FakeGeminiModels()
    client = GeminiClient("test-key", models_api=models)
    models.script(
        gemini_response(
            [fc_part(FETCH_PAGE, {"url": "/about", "purpose": "leadership"}, "c1")],
            finish_reason=genai_types.FinishReason.MAX_TOKENS,
        )
    )
    settings = make_settings(llm_provider="gemini", gemini_api_key="gem-key")
    state = make_state(settings=settings)
    fetcher = FakeFetcher()
    executor = ToolExecutor(state, fetcher, None, settings, reporter, CostTracker())

    outcome = await Navigator(client, settings, reporter).run(
        state, executor, CostTracker(), build_tools(search_enabled=False), deadline=1e12, search_enabled=False
    )

    assert outcome == NavigatorOutcome("api_stop", 1, "MAX_TOKENS")
    assert fetcher.fetch_calls == []


# --------------------------------------------------------------------------------------
# Transport errors and empty turns
# --------------------------------------------------------------------------------------

# google-genai talks over httpx2 (or httpx) and re-raises these once its own retries are spent; none is an OSError.
TRANSPORT_ERRORS = [
    httpx2.ConnectError("connection refused"),
    httpx2.ReadTimeout("read timed out"),
    httpx2.RemoteProtocolError("Server disconnected without sending a response."),
    httpx.ConnectError("connection refused"),
]


@pytest.mark.parametrize("error", TRANSPORT_ERRORS, ids=lambda exc: f"{type(exc).__module__}.{type(exc).__name__}")
async def test_gemini_structured_call_turns_transport_errors_into_a_retryable_failure(error: Exception) -> None:
    assert not isinstance(error, OSError)
    models = FakeGeminiModels()
    models.script(error)

    result = await gemini_structured_call(
        GeminiClient("test-key", models_api=models),
        model="gemini-3.5-flash-lite",
        system_prompt="Extract.",
        user_content="Dossier",
        schema=LeadExtractionDraft,
        max_tokens=2_000,
        effort="low",
        stage="extractor",
        tracker=CostTracker(),
    )

    assert not result.ok and result.retryable
    assert result.failure is not None and result.failure.startswith(type(error).__name__)


async def run_scripted_gemini_navigator(
    reporter: RunReporter, *items: genai_types.GenerateContentResponse | BaseException
) -> tuple[NavigatorOutcome, list[str]]:
    models = FakeGeminiModels()
    models.script(*items)
    settings = make_settings(llm_provider="gemini", gemini_api_key="gem-key")
    state = make_state(settings=settings)
    executor = ToolExecutor(state, FakeFetcher(), None, settings, reporter, CostTracker())
    outcome = await Navigator(GeminiClient("test-key", models_api=models), settings, reporter).run(
        state, executor, CostTracker(), build_tools(search_enabled=False), deadline=1e12, search_enabled=False
    )
    return outcome, state.warnings


CONCLUDE_TURN = [fc_part(CONCLUDE, {"summary": "Done.", "leadership_found": True, "unresolved_gaps": []}, "ok")]


async def test_gemini_navigator_retries_after_a_transport_error(reporter: RunReporter) -> None:
    outcome, warnings = await run_scripted_gemini_navigator(
        reporter, httpx2.ConnectError("connection refused"), gemini_response(CONCLUDE_TURN)
    )

    assert outcome == NavigatorOutcome("concluded", 1)
    assert "navigator API error: ConnectError: connection refused" in warnings


async def test_gemini_navigator_stops_after_repeated_transport_errors(reporter: RunReporter) -> None:
    outcome, warnings = await run_scripted_gemini_navigator(
        reporter, *(httpx2.ReadTimeout("read timed out") for _ in range(3))
    )

    assert outcome == NavigatorOutcome("errors", 0, "API errors")
    assert warnings == ["navigator API error: ReadTimeout: read timed out"]  # repeated warnings are kept once


@pytest.mark.parametrize(
    ("response", "detail"),
    [
        (
            genai_types.GenerateContentResponse(
                candidates=[],
                prompt_feedback=genai_types.GenerateContentResponsePromptFeedback(
                    block_reason=genai_types.BlockedReason.PROHIBITED_CONTENT
                ),
                usage_metadata=gemini_usage(),
            ),
            "prompt blocked (PROHIBITED_CONTENT)",
        ),
        (
            genai_types.GenerateContentResponse(candidates=[], usage_metadata=gemini_usage()),
            "empty response (no candidates)",
        ),
        (gemini_response([]), "empty response (finish_reason=STOP)"),
    ],
    ids=["blocked-prompt", "no-candidates", "stop-without-content"],
)
async def test_an_empty_gemini_turn_is_an_early_stop_not_a_clean_finish(
    reporter: RunReporter, response: genai_types.GenerateContentResponse, detail: str
) -> None:
    outcome, warnings = await run_scripted_gemini_navigator(reporter, response)

    assert outcome == NavigatorOutcome("api_stop", 1, detail)
    assert f"navigator stopped early: {detail}" in warnings


async def test_a_text_only_gemini_turn_still_ends_the_research(reporter: RunReporter) -> None:
    outcome, warnings = await run_scripted_gemini_navigator(
        reporter, gemini_response([genai_types.Part.from_text(text="I have what the extractor needs.")])
    )

    assert outcome == NavigatorOutcome("end_turn", 1)
    assert not any(warning.startswith("navigator stopped early") for warning in warnings)


async def test_a_gemini_domain_survives_transport_errors_in_navigation_and_extraction(reporter: RunReporter) -> None:
    # Before the fix these escaped to the orchestrator's catch-all and the domain was reported as failed.
    models = FakeGeminiModels()
    models.script(
        gemini_response([fc_part(DISCOVER_SITE_MAP, {}, "c1")]),
        httpx2.RemoteProtocolError("Server disconnected without sending a response."),
        gemini_response([fc_part(FETCH_PAGE, {"url": "/about", "purpose": "leadership"}, "c2")]),
        gemini_response(CONCLUDE_TURN),
        httpx2.ConnectError("connection refused"),  # first extraction attempt
        gemini_response([genai_types.Part.from_text(text=draft_payload())]),
    )
    fetcher = FakeFetcher()
    fetcher.add_page(ACME_HOME)
    fetcher.add_page(ABOUT_URL, ABOUT_HTML)
    sessions = FakeSessionFactory()
    sessions.queue(fetcher)
    settings = Settings(_env_file=None, gemini_api_key="gem-key", token_estimator="heuristic")  # type: ignore[call-arg]

    pipeline = LeadEnrichmentPipeline(settings, GeminiClient("gem-key", models_api=models), sessions, None, reporter)
    [report] = await pipeline.run_batch(["acme-corp.com"])

    assert report.status == "success"
    assert report.lead.company_name == "Acme Corp" and report.lead.key_leadership
    assert any(
        item.startswith("navigator API error: RemoteProtocolError") for item in report.telemetry.errors_or_warnings
    )
    assert not any(item.startswith("unexpected error") for item in report.telemetry.errors_or_warnings)


def test_the_crawler_identifies_itself_and_matches_robots_rules_by_its_token() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.user_agent.endswith("LeadEnricher/1.0")
    assert settings.robots_user_agent == "LeadEnricher"
    assert settings.network_guard is True
    assert settings.domain_timeout_s == 120.0
