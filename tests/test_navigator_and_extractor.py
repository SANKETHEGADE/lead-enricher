"""The bounded navigator loop, the extraction stage and Haiku candidate triage - all against scripted fakes."""

from __future__ import annotations

import asyncio
import time
from itertools import pairwise
from typing import Any

import anthropic
import pytest

from conftest import (
    ABOUT_HTML,
    ABOUT_URL,
    ACME_HOME,
    CONTACT_HTML,
    CONTACT_URL,
    FakeClient,
    FakeFetcher,
    add_page,
    api_connection_error,
    api_status_error,
    assert_valid_history,
    draft_payload,
    json_message,
    make_settings,
    make_state,
    message,
    page_html,
    redacted,
    thinking,
    tool_use,
)
from lead_enricher.agent.extractor import Extractor, allocate_page_budgets, build_dossier
from lead_enricher.agent.llm import FatalAPIError
from lead_enricher.agent.navigator import Navigator, NavigatorOutcome
from lead_enricher.agent.state import ResearchState
from lead_enricher.agent.triage import apply_triage, triage_candidates
from lead_enricher.config import Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.prompts import UNTRUSTED_TAG
from lead_enricher.schemas import TriagedUrl, TriageResult
from lead_enricher.scraper.discovery import Candidate
from lead_enricher.scraper.urls import canonical_key
from lead_enricher.tools.registry import (
    CONCLUDE,
    DISCOVER_SITE_MAP,
    FETCH_PAGE,
    ToolExecutor,
    ToolOutcome,
    build_tools,
)

CONCLUDE_INPUT = {
    "summary": "Found the overview, contacts and both founders.",
    "leadership_found": True,
    "unresolved_gaps": [],
}


class StubExecutor:
    """Loop-control double: every tool call returns the same outcome (or runs ``on_call``)."""

    def __init__(self, outcome: ToolOutcome | None = None, delay: float = 0.0) -> None:
        self.outcome = outcome or ToolOutcome("status: ok")
        self.delay = delay
        self.calls: list[tuple[str, Any]] = []

    async def execute(self, name: str, tool_input: object) -> ToolOutcome:
        self.calls.append((name, tool_input))
        if self.delay:
            await asyncio.sleep(self.delay)
        if name == CONCLUDE:
            return ToolOutcome("status: concluded", concluded=True)
        return self.outcome


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def acme_fetcher() -> FakeFetcher:
    fetcher = FakeFetcher()
    fetcher.add_page(ACME_HOME)
    fetcher.add_page(ABOUT_URL, ABOUT_HTML)
    fetcher.add_page(CONTACT_URL, CONTACT_HTML)
    return fetcher


async def run_navigator(
    client: FakeClient,
    reporter: RunReporter,
    executor: Any,
    *,
    settings: Settings | None = None,
    state: ResearchState | None = None,
    clock: FakeClock | None = None,
    deadline: float | None = None,
) -> tuple[NavigatorOutcome, ResearchState, CostTracker]:
    settings = settings or make_settings()
    state = state or make_state(settings=settings)
    tracker = CostTracker()
    navigator = Navigator(client, settings, reporter, **({"clock": clock} if clock else {}))  # type: ignore[arg-type]
    if deadline is None:
        deadline = (clock() if clock else time.monotonic()) + settings.domain_timeout_s
    outcome = await navigator.run(
        state, executor, tracker, build_tools(search_enabled=False), deadline, search_enabled=False
    )
    return outcome, state, tracker


# --------------------------------------------------------------------------------------
# Navigator: history fidelity
# --------------------------------------------------------------------------------------


async def test_thinking_blocks_survive_verbatim_across_parallel_tool_turns(
    client: FakeClient, reporter: RunReporter
) -> None:
    first_thought = thinking("Map the site first.", signature="sig-turn-1")
    hidden = redacted("opaque-blob-turn-2")
    second_thought = thinking("About and contact pages should cover leadership and e-mail.", signature="sig-turn-2")
    final_thought = thinking("Enough evidence gathered.", signature="sig-turn-3")
    turn_1 = message([first_thought, tool_use(DISCOVER_SITE_MAP, {}, "toolu_01")])
    turn_2 = message(
        [
            hidden,
            second_thought,
            tool_use(FETCH_PAGE, {"url": "/about", "purpose": "leadership"}, "toolu_02"),
            tool_use(FETCH_PAGE, {"url": "/contact", "purpose": "contact e-mail"}, "toolu_03"),
        ]
    )
    turn_3 = message([final_thought, tool_use(CONCLUDE, CONCLUDE_INPUT, "toolu_04")])
    client.messages.script("navigator", turn_1, turn_2, turn_3)

    settings = make_settings()
    state = make_state(settings=settings)
    fetcher = acme_fetcher()
    executor = ToolExecutor(state, fetcher, None, settings, reporter, CostTracker())
    outcome, state, tracker = await run_navigator(client, reporter, executor, settings=settings, state=state)

    assert outcome == NavigatorOutcome("concluded", 3)
    assert outcome.clean
    calls = client.messages.calls_for("navigator")
    assert len(calls) == 3
    history = calls[-1]["_live"]
    assert_valid_history(history)

    # Assistant turns are the SDK content lists themselves: same objects, same order, nothing re-serialised.
    assert history[1]["content"] is turn_1.content
    assert history[3]["content"] is turn_2.content
    assert history[5]["content"] is turn_3.content
    assert [block.type for block in history[3]["content"]] == ["redacted_thinking", "thinking", "tool_use", "tool_use"]
    assert history[3]["content"][0].data == "opaque-blob-turn-2"
    assert history[3]["content"][1].signature == "sig-turn-2"

    # The prefix sent on each call is exactly the history of the previous call plus two appended messages.
    for previous, current in pairwise(calls):
        assert current["messages"][: len(previous["messages"])] == previous["messages"]
        assert len(current["messages"]) == len(previous["messages"]) + 2

    # Both parallel fetches ran, each answered by its own tool_result, then a budget status line.
    assert sorted(canonical_key(url) for url in fetcher.fetch_calls) == sorted(
        canonical_key(url) for url in (ACME_HOME, ABOUT_URL, CONTACT_URL)
    )
    parallel_reply = history[4]["content"]
    assert [block["tool_use_id"] for block in parallel_reply[:2]] == ["toolu_02", "toolu_03"]
    assert not any(block["is_error"] for block in parallel_reply[:2])
    assert parallel_reply[-1]["type"] == "text" and parallel_reply[-1]["text"].startswith("[budget]")

    for call in calls:
        assert call["thinking"] == {"type": "adaptive"}
        assert call["tool_choice"] == {"type": "auto"}
        assert call["system"] == calls[0]["system"] and call["tools"] == calls[0]["tools"]
    assert len(tracker.records) == 3 and {record.stage for record in tracker.records} == {"navigator"}
    assert state.conclusion is not None and state.conclusion.leadership_found
    assert len(state.html_pages) == 3


async def test_schema_enforcement_failed_turn_is_discarded_and_retried(
    client: FakeClient, reporter: RunReporter
) -> None:
    broken = message([thinking("x"), tool_use(FETCH_PAGE, {"url": "/about"}, "toolu_bad")], "schema_enforcement_failed")
    client.messages.script("navigator", broken, message([tool_use(CONCLUDE, CONCLUDE_INPUT, "toolu_ok")]))
    executor = StubExecutor()

    outcome, state, tracker = await run_navigator(client, reporter, executor)

    assert outcome.stop == "concluded"
    calls = client.messages.calls_for("navigator")
    assert len(calls) == 2
    assert calls[1]["messages"] == calls[0]["messages"], "the discarded turn must not enter the history"
    assert [name for name, _ in executor.calls] == [CONCLUDE], "no tool call of a discarded turn may run"
    assert "navigator turn discarded: schema_enforcement_failed" in state.warnings
    assert state.steps_taken == 2 and len(tracker.records) == 2  # the discarded turn is still paid for
    assert_valid_history(calls[-1]["_live"])


async def test_repeated_schema_enforcement_failures_exhaust_the_error_budget(
    client: FakeClient, reporter: RunReporter
) -> None:
    client.messages.default("navigator", message([tool_use(FETCH_PAGE, {}, "toolu_bad")], "schema_enforcement_failed"))
    executor = StubExecutor()

    outcome, _, _ = await run_navigator(client, reporter, executor, settings=make_settings(max_consecutive_errors=2))

    assert outcome.stop == "errors" and outcome.detail == "schema enforcement failures"
    assert len(client.messages.calls) == 2 and executor.calls == []


# --------------------------------------------------------------------------------------
# Navigator: Python-enforced stopping
# --------------------------------------------------------------------------------------


async def test_max_steps_stops_the_loop(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.default(
        "navigator",
        lambda kwargs: message(
            [tool_use(FETCH_PAGE, {"url": "/x", "purpose": "p"}, f"toolu_{len(kwargs['messages'])}")]
        ),
    )
    executor = StubExecutor()

    outcome, state, _ = await run_navigator(client, reporter, executor, settings=make_settings(max_steps=3))

    assert outcome == NavigatorOutcome("max_steps", 3)
    assert not outcome.clean
    assert len(client.messages.calls) == 3 and len(executor.calls) == 3
    assert "navigator stopped at the step limit (3)" in state.warnings
    last_status = client.messages.calls[-1]["messages"][-1]["content"][-1]["text"]
    assert "steps used 2/3" in last_status
    assert_valid_history(client.messages.calls[-1]["_live"])


async def test_domain_deadline_stops_the_loop_between_steps(client: FakeClient, reporter: RunReporter) -> None:
    clock = FakeClock()

    class SlowTools(StubExecutor):
        async def execute(self, name: str, tool_input: object) -> ToolOutcome:
            clock.now += 30  # each tool call "takes" 30 s of the 60 s budget
            return await super().execute(name, tool_input)

    client.messages.default(
        "navigator",
        lambda kwargs: message(
            [tool_use(FETCH_PAGE, {"url": "/x", "purpose": "p"}, f"toolu_{len(kwargs['messages'])}")]
        ),
    )
    outcome, state, _ = await run_navigator(client, reporter, SlowTools(), clock=clock, deadline=60.0)

    assert outcome == NavigatorOutcome("timeout", 2)
    assert len(client.messages.calls) == 2
    assert any("domain time budget" in warning for warning in state.warnings)
    final_status = client.messages.calls[-1]["_live"][-1]["content"][-1]["text"]
    assert "Final step reached: call conclude_research now." in final_status


async def test_a_tool_call_is_cut_off_at_the_domain_deadline(client: FakeClient, reporter: RunReporter) -> None:
    clock = FakeClock()

    def respond_near_deadline(kwargs: dict[str, Any]) -> Any:
        clock.now = 59.95  # the model answered with only 50 ms of budget left
        return message([tool_use(FETCH_PAGE, {"url": "/slow", "purpose": "p"}, "toolu_slow")])

    client.messages.script("navigator", respond_near_deadline)
    outcome, _, _ = await run_navigator(client, reporter, StubExecutor(delay=5.0), clock=clock, deadline=60.0)

    assert outcome.stop == "timeout"
    history = client.messages.calls[-1]["_live"]
    assert_valid_history(history)
    result = history[-1]["content"][0]
    assert result["is_error"] is True and result["content"].startswith("status: timeout")


async def test_no_call_is_made_when_the_budget_cannot_fit_a_step(client: FakeClient, reporter: RunReporter) -> None:
    clock = FakeClock(100.0)
    outcome, _, _ = await run_navigator(client, reporter, StubExecutor(), clock=clock, deadline=102.0)
    assert outcome.stop == "timeout" and outcome.steps == 0
    assert client.messages.calls == []


async def test_consecutive_unproductive_tool_steps_stop_the_loop(client: FakeClient, reporter: RunReporter) -> None:
    failing = StubExecutor(ToolOutcome("status: not_found", is_error=True, productive=False))
    client.messages.default(
        "navigator",
        lambda kwargs: message(
            [tool_use(FETCH_PAGE, {"url": "/x", "purpose": "p"}, f"toolu_{len(kwargs['messages'])}")]
        ),
    )

    outcome, state, _ = await run_navigator(
        client, reporter, failing, settings=make_settings(max_consecutive_errors=3, max_steps=8)
    )

    assert outcome == NavigatorOutcome("errors", 3, "consecutive tool failures")
    assert any("3 consecutive unproductive steps" in warning for warning in state.warnings)


async def test_transient_api_errors_are_retried_then_counted(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script(
        "navigator",
        api_status_error(anthropic.InternalServerError, 500),
        api_connection_error(),
        message([tool_use(CONCLUDE, CONCLUDE_INPUT, "toolu_1")]),
    )
    outcome, state, _ = await run_navigator(client, reporter, StubExecutor())
    assert outcome.stop == "concluded" and outcome.steps == 1
    assert len(client.messages.calls) == 3
    assert any("InternalServerError" in warning for warning in state.warnings)


async def test_persistent_api_errors_stop_the_loop(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.default("navigator", api_status_error(anthropic.RateLimitError, 429))
    outcome, _, _ = await run_navigator(
        client, reporter, StubExecutor(), settings=make_settings(max_consecutive_errors=3)
    )
    assert outcome == NavigatorOutcome("errors", 0, "API errors")
    assert len(client.messages.calls) == 3


@pytest.mark.parametrize(
    ("kind", "status"),
    [
        (anthropic.AuthenticationError, 401),
        (anthropic.PermissionDeniedError, 403),
        (anthropic.NotFoundError, 404),
    ],
)
async def test_credential_and_model_errors_raise_fatal_api_error(
    client: FakeClient, reporter: RunReporter, kind: type[anthropic.APIStatusError], status: int
) -> None:
    client.messages.script("navigator", api_status_error(kind, status, "invalid x-api-key"))
    with pytest.raises(FatalAPIError, match=kind.__name__):
        await run_navigator(client, reporter, StubExecutor())
    assert len(client.messages.calls) == 1


async def test_bad_request_ends_the_phase_without_raising(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script("navigator", api_status_error(anthropic.BadRequestError, 400, "prompt too long"))
    outcome, _, _ = await run_navigator(client, reporter, StubExecutor())
    assert outcome.stop == "api_stop" and "BadRequestError" in outcome.detail


async def test_truncated_turns_run_no_tools(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script(
        "navigator", message([tool_use(FETCH_PAGE, {"url": "/a", "purpose": "p"}, "t1")], "max_tokens")
    )
    executor = StubExecutor()
    outcome, _, _ = await run_navigator(client, reporter, executor)
    assert outcome == NavigatorOutcome("api_stop", 1, "max_tokens")
    assert executor.calls == []


async def test_end_turn_without_tools_is_a_clean_stop(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script("navigator", json_message("I have what I need."))
    outcome, _, _ = await run_navigator(client, reporter, StubExecutor())
    assert outcome == NavigatorOutcome("end_turn", 1) and outcome.clean


async def test_kickoff_message_carries_the_run_state_and_search_flag(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script("navigator", message([tool_use(CONCLUDE, CONCLUDE_INPUT, "t1")]))
    await run_navigator(client, reporter, StubExecutor(), settings=make_settings(max_steps=5, max_pages=4))
    kickoff = client.messages.calls[0]["messages"][0]["content"]
    assert "Research target: acme-corp.com" in kickoff
    assert "5 steps" in kickoff and "4 pages" in kickoff
    assert "External search: disabled" in kickoff  # run_navigator passes no search tool


# --------------------------------------------------------------------------------------
# Extractor
# --------------------------------------------------------------------------------------


def test_allocate_page_budgets_caps_each_page_then_scales_to_the_total() -> None:
    # Spare budget is water-filled into the page that was capped at per_page.
    assert allocate_page_budgets([1_000, 5_000], 3_500, 20_000) == [1_000, 5_000]
    assert allocate_page_budgets([1_000, 30_000, 30_000], 3_500, 20_000) == [1_000, 9_500, 9_500]
    scaled = allocate_page_budgets([3_500] * 10, 3_500, 20_000)
    assert scaled == [2_000] * 10 and sum(scaled) <= 20_000
    assert allocate_page_budgets([3_500] * 100, 3_500, 20_000) == [400] * 100  # floor keeps every page readable
    assert allocate_page_budgets([3_500] * 100 + [120], 3_500, 20_000)[-1] == 120  # the floor never exceeds a page
    assert allocate_page_budgets([], 3_500, 20_000) == []
    assert allocate_page_budgets([0, 0], 3_500, 20_000) == [0, 0]


@pytest.fixture
def evidence_state() -> ResearchState:
    state = make_state()
    add_page(state)
    add_page(state, ABOUT_URL, ABOUT_HTML)
    return state


def test_dossier_wraps_every_scraped_page_as_untrusted(evidence_state: ResearchState) -> None:
    dossier = build_dossier(evidence_state, make_settings())
    assert dossier.startswith("Target domain: acme-corp.com")
    assert dossier.count(f"<{UNTRUSTED_TAG}") >= 2
    assert "== External search evidence ==\n(none)" in dossier


async def test_extract_retries_once_after_a_retryable_failure(
    client: FakeClient, reporter: RunReporter, evidence_state: ResearchState
) -> None:
    client.messages.script("LeadExtractionDraft", json_message("{not json"), json_message(draft_payload()))
    tracker = CostTracker()

    draft = await Extractor(client, make_settings(), reporter).extract(
        evidence_state, tracker, model="claude-sonnet-5-6", effort="medium"
    )

    assert draft is not None and draft.company_name == "Acme Corp"
    calls = client.messages.calls_for("LeadExtractionDraft")
    assert len(calls) == 2 and calls[0]["messages"] == calls[1]["messages"]
    assert calls[0]["output_config"]["format"]["type"] == "json_schema"
    assert [record.stage for record in tracker.records] == ["extractor", "extractor"]
    assert not any("extraction failed" in warning for warning in evidence_state.warnings)


async def test_extract_gives_up_after_two_retryable_failures(
    client: FakeClient, reporter: RunReporter, evidence_state: ResearchState
) -> None:
    client.messages.default("LeadExtractionDraft", json_message("{}", stop_reason="max_tokens"))
    draft = await Extractor(client, make_settings(), reporter).extract(
        evidence_state, CostTracker(), model="claude-sonnet-5-6", effort="medium"
    )
    assert draft is None
    assert len(client.messages.calls) == 2
    assert "extraction failed: stop_reason=max_tokens" in evidence_state.warnings


@pytest.mark.parametrize(
    "failure",
    [
        api_status_error(anthropic.BadRequestError, 400),
        json_message("I can't help with that.", stop_reason="refusal"),
    ],
    ids=["bad_request", "refusal"],
)
async def test_extract_does_not_retry_non_retryable_failures(
    client: FakeClient, reporter: RunReporter, evidence_state: ResearchState, failure: Any
) -> None:
    client.messages.script("LeadExtractionDraft", failure, json_message(draft_payload()))
    draft = await Extractor(client, make_settings(), reporter).extract(
        evidence_state, CostTracker(), model="claude-sonnet-5-6", effort="medium"
    )
    assert draft is None
    assert len(client.messages.calls) == 1


async def test_extract_propagates_fatal_errors(
    client: FakeClient, reporter: RunReporter, evidence_state: ResearchState
) -> None:
    client.messages.script("LeadExtractionDraft", api_status_error(anthropic.AuthenticationError, 401))
    with pytest.raises(FatalAPIError):
        await Extractor(client, make_settings(), reporter).extract(
            evidence_state, CostTracker(), model="claude-sonnet-5-6", effort="medium"
        )


async def test_repair_overview_normalises_whitespace(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script(
        "OverviewRepair", json_message('{"company_overview": "  Acme builds API tools.\\n  Teams use it daily.  "}')
    )
    tracker = CostTracker()
    repaired = await Extractor(client, make_settings(), reporter).repair_overview(
        "Acme builds API tools.", 1, tracker, model="claude-sonnet-5-6", effort="low"
    )
    assert repaired == "Acme builds API tools. Teams use it daily."
    call = client.messages.calls[0]
    assert call["max_tokens"] == 4_096
    assert "has 1 sentence(s); it must have exactly 2" in call["messages"][0]["content"]
    assert [record.stage for record in tracker.records] == ["repair"]


async def test_repair_overview_states_the_word_limit_when_the_overview_is_too_long(
    client: FakeClient, reporter: RunReporter
) -> None:
    client.messages.script("OverviewRepair", json_message('{"company_overview": "Acme builds APIs. Teams use it."}'))
    await Extractor(client, make_settings(), reporter).repair_overview(
        "Acme builds APIs. Teams use it.", 2, CostTracker(), model="m", effort="low", word_count=61, max_words=50
    )
    request = client.messages.calls[0]["messages"][0]["content"]
    assert "has 2 sentence(s); it must have exactly 2. It has 61 words; it must have at most 50." in request


async def test_repair_overview_returns_none_on_failure(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script("OverviewRepair", api_status_error(anthropic.InternalServerError, 500))
    repaired = await Extractor(client, make_settings(), reporter).repair_overview(
        "One sentence.", 1, CostTracker(), model="claude-sonnet-5-6", effort="low"
    )
    assert repaired is None


# --------------------------------------------------------------------------------------
# Triage
# --------------------------------------------------------------------------------------


def candidates() -> list[Candidate]:
    return [
        Candidate("https://www.acme-corp.com/pricing", "pricing", 10.0, ["nav"], "Pricing"),
        Candidate("https://www.acme-corp.com/about", "about", 12.0, ["nav"], "About"),
        Candidate("https://www.acme-corp.com/contact", "contact", 11.0, ["main"], "contact sales"),
        Candidate("https://www.acme-corp.com/security", "security", 9.0, ["footer"], "Security"),
    ]


def triage_json(*picks: tuple[str, str, str]) -> str:
    result = TriageResult(
        candidates=[
            TriagedUrl(url=url, page_type=kind, priority=priority, reason="why") for url, kind, priority in picks
        ]  # type: ignore[arg-type]
    )
    return result.model_dump_json()


def test_apply_triage_keeps_known_urls_only_and_ranks_by_priority() -> None:
    result = TriageResult.model_validate_json(
        triage_json(
            ("https://www.acme-corp.com/pricing", "pricing", "low"),
            ("https://evil.example.org/phish", "about", "high"),
            ("acme-corp.com/about?utm_source=x", "about", "high"),
            ("https://www.acme-corp.com/about", "about", "high"),  # duplicate of the previous pick
            ("not a url at all", "other", "high"),
            ("https://www.acme-corp.com/contact", "contact", "medium"),
        )
    )
    ranked = apply_triage(result, candidates())
    assert [candidate.url for candidate in ranked] == [
        "https://www.acme-corp.com/about",
        "https://www.acme-corp.com/contact",
        "https://www.acme-corp.com/pricing",
    ]
    assert [candidate.priority for candidate in ranked] == ["high", "medium", "low"]
    assert ranked[0].sources == ["nav"] and ranked[0].label == "About"


def test_apply_triage_keeps_the_model_order_within_a_priority_level() -> None:
    # The heuristic scores rank /about (12) above /security (9); the model put /security first.
    result = TriageResult.model_validate_json(
        triage_json(
            ("https://www.acme-corp.com/security", "security", "high"),
            ("https://www.acme-corp.com/about", "about", "high"),
        )
    )

    assert [candidate.url for candidate in apply_triage(result, candidates())] == [
        "https://www.acme-corp.com/security",
        "https://www.acme-corp.com/about",
    ]


TRIAGE_SETTINGS = {"site_map_candidate_limit": 3}  # four candidates: more than fit, so triage runs


async def test_triage_is_skipped_when_the_candidates_already_fit(client: FakeClient, reporter: RunReporter) -> None:
    tracker = CostTracker()
    result = await triage_candidates(client, make_settings(), tracker, reporter, "acme-corp.com", candidates())

    assert result is None and client.messages.calls == [] and tracker.records == []


async def test_triage_tops_up_a_short_pick_list_with_heuristic_candidates(
    client: FakeClient, reporter: RunReporter
) -> None:
    client.messages.script(
        "TriageResult", json_message(triage_json(("https://www.acme-corp.com/contact", "contact", "high")))
    )
    settings = make_settings(**TRIAGE_SETTINGS)

    ranked = await triage_candidates(client, settings, CostTracker(), reporter, "acme-corp.com", candidates())

    assert ranked is not None
    assert [candidate.url for candidate in ranked] == [
        "https://www.acme-corp.com/contact",  # the model's pick first
        "https://www.acme-corp.com/pricing",  # then unpicked candidates in heuristic order, up to the limit
        "https://www.acme-corp.com/about",
    ]
    call = client.messages.calls[0]
    assert "thinking" not in call  # ranking URLs is a cheap classification: no extended thinking


async def test_triage_failure_returns_none_so_heuristics_are_kept(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script("TriageResult", api_status_error(anthropic.InternalServerError, 503))
    tracker = CostTracker()
    settings = make_settings(**TRIAGE_SETTINGS)
    result = await triage_candidates(client, settings, tracker, reporter, "acme-corp.com", candidates())
    assert result is None
    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-5-5" and call["output_config"]["effort"] == "low"
    assert f"<{UNTRUSTED_TAG}" in call["messages"][0]["content"]


async def test_triage_with_only_invented_urls_returns_none(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script(
        "TriageResult", json_message(triage_json(("https://www.acme-corp.com/made-up-team-page", "team", "high")))
    )
    tracker = CostTracker()
    settings = make_settings(**TRIAGE_SETTINGS)
    assert await triage_candidates(client, settings, tracker, reporter, "acme-corp.com", candidates()) is None
    assert [record.stage for record in tracker.records] == ["triage"]


SITEMAP_XML = (
    "<urlset>"
    + "".join(
        f"<url><loc>https://acme-corp.com/{path}</loc></url>"
        for path in ("about", "team", "leadership", "customers", "press", "careers", "pricing", "contact", "security")
    )
    + "</urlset>"
)


def discovery_fetcher() -> FakeFetcher:
    fetcher = FakeFetcher()
    fetcher.add_page(ACME_HOME, page_html("Acme home"))
    fetcher.texts[canonical_key("https://acme-corp.com/sitemap.xml")] = SITEMAP_XML
    return fetcher


async def discover_with_triage(client: FakeClient, reporter: RunReporter) -> ResearchState:
    settings = make_settings(site_map_candidate_limit=6)  # more candidates than fit, so triage runs
    state = make_state(settings=settings)
    tracker = CostTracker()

    async def triage(domain: str, found: list[Candidate]) -> list[Candidate] | None:
        return await triage_candidates(client, settings, tracker, reporter, domain, found)

    executor = ToolExecutor(state, discovery_fetcher(), None, settings, reporter, tracker, triage)
    outcome = await executor.execute(DISCOVER_SITE_MAP, {})
    assert not outcome.is_error
    return state


async def test_discovery_falls_back_to_heuristic_ranking_when_triage_invents_urls(
    client: FakeClient, reporter: RunReporter
) -> None:
    client.messages.script(
        "TriageResult", json_message(triage_json(("https://acme-corp.com/invented", "team", "high")))
    )
    state = await discover_with_triage(client, reporter)

    assert state.site_map is not None and not state.site_map.triaged
    assert "triage unavailable; candidates ranked by URL heuristics" in state.site_map.notes
    urls = [candidate.url for candidate in state.site_map.candidates]
    assert len(urls) == 6 and not any("invented" in url for url in urls)
    assert all(candidate.page_type != "other" for candidate in state.site_map.candidates)


async def test_discovery_uses_the_triage_ranking_when_it_succeeds(client: FakeClient, reporter: RunReporter) -> None:
    client.messages.script(
        "TriageResult",
        json_message(
            triage_json(
                ("https://acme-corp.com/leadership", "leadership", "high"),
                ("https://acme-corp.com/contact", "contact", "medium"),
            )
        ),
    )
    state = await discover_with_triage(client, reporter)
    assert state.site_map is not None and state.site_map.triaged
    keys = [canonical_key(candidate.url) for candidate in state.site_map.candidates]
    assert keys[:2] == [
        canonical_key("https://acme-corp.com/leadership"),
        canonical_key("https://acme-corp.com/contact"),
    ]
    assert len(keys) == 6 and len(set(keys)) == 6  # topped up with unpicked heuristic candidates
