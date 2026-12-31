"""The bounded, Python-governed tool-calling loop.

The model decides *what* to do (which pages, when to search, when to stop); Python decides *how much*: steps,
pages, searches, wall-clock time and consecutive failures are all enforced here, outside the model.

Anthropic API invariants this loop keeps:

* ``thinking={"type": "adaptive"}`` is always paired with ``tool_choice={"type": "auto"}``.
* The assistant turn is appended as ``response.content`` untouched, so thinking / redacted-thinking blocks
  and their order relative to ``tool_use`` blocks survive byte-for-byte.
* Each assistant turn is answered by exactly one ``user`` message holding one ``tool_result`` per
  ``tool_use`` id (followed by a budget status text block).
* ``system`` and ``tools`` are static; the message history is append-only.
* Tools run only when ``stop_reason == "tool_use"``.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import anthropic
from anthropic.types import MessageParam, TextBlockParam, ToolParam, ToolResultBlockParam, ToolUseBlock

from lead_enricher.agent.gemini import GeminiClient, run_gemini_navigator, transient_backoff
from lead_enricher.agent.llm import FatalAPIError, LLMClient, cached_system, describe_api_error
from lead_enricher.agent.state import ResearchState
from lead_enricher.agent.types import (
    NavigatorOutcome,
    NavigatorStop,
    ToolCallRequest,
    budget_status,
    execute_tool_calls,
    kickoff_message,
)
from lead_enricher.config import Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.prompts import NAVIGATOR_SYSTEM
from lead_enricher.tools.registry import ToolExecutor

__all__ = ["Navigator", "NavigatorOutcome", "NavigatorStop", "budget_status", "kickoff_message"]

_MIN_STEP_SECONDS = 3.0


class Navigator:
    def __init__(
        self,
        client: LLMClient,
        settings: Settings,
        reporter: RunReporter,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._settings = settings
        self._reporter = reporter
        self._clock = clock
        self._system: list[TextBlockParam] = cached_system(NAVIGATOR_SYSTEM)

    async def run(
        self,
        state: ResearchState,
        executor: ToolExecutor,
        tracker: CostTracker,
        tools: list[ToolParam],
        deadline: float,
        *,
        search_enabled: bool = True,
    ) -> NavigatorOutcome:
        state.deadline, state.clock = deadline, self._clock
        if isinstance(self._client, GeminiClient):
            return await run_gemini_navigator(
                self._client,
                self._settings,
                self._reporter,
                self._clock,
                state,
                executor,
                tracker,
                tools,
                deadline,
                search_enabled=search_enabled,
            )

        settings = self._settings
        model = settings.effective_model("navigator")
        messages: list[MessageParam] = [
            {"role": "user", "content": kickoff_message(state, settings, search_enabled=search_enabled)}
        ]
        consecutive_errors = 0

        while True:
            if state.steps_taken >= state.budget.max_steps:
                state.warn(f"navigator stopped at the step limit ({state.budget.max_steps})")
                return NavigatorOutcome("max_steps", state.steps_taken)
            remaining = deadline - self._clock()
            if remaining < _MIN_STEP_SECONDS:
                return self._timed_out(state)

            try:
                response = await tracker.guarded(
                    self._client.messages.create(
                        model=model,
                        max_tokens=settings.navigator_max_tokens,
                        system=self._system,
                        tools=tools,
                        tool_choice={"type": "auto"},
                        thinking={"type": "adaptive"},
                        output_config={"effort": settings.navigator_effort},
                        cache_control={"type": "ephemeral"},
                        messages=messages,
                    ),
                    stage="navigator",
                    model=model,
                    usage_of=lambda message: message.usage,
                    within_s=remaining,
                )
            except TimeoutError:
                return self._timed_out(state)
            except (
                anthropic.AuthenticationError,
                anthropic.PermissionDeniedError,
                anthropic.NotFoundError,
            ) as exc:
                raise FatalAPIError(describe_api_error(exc), status_code=exc.status_code) from exc
            except anthropic.BadRequestError as exc:
                state.warn(f"navigator request rejected: {describe_api_error(exc)}")
                return NavigatorOutcome("api_stop", state.steps_taken, describe_api_error(exc))
            except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
                consecutive_errors += 1
                state.warn(f"navigator API error: {describe_api_error(exc)}")
                if consecutive_errors >= settings.max_consecutive_errors:
                    return NavigatorOutcome("errors", state.steps_taken, "API errors")
                await transient_backoff(consecutive_errors, deadline - self._clock())
                continue

            tracker.record("navigator", model, response.usage)
            state.steps_taken += 1
            tool_uses = [block for block in response.content if isinstance(block, ToolUseBlock)]
            self._reporter.step(
                state.domain, state.steps_taken, state.budget.max_steps, [block.name for block in tool_uses]
            )

            if response.stop_reason == "tool_use" and tool_uses:
                # Verbatim: thinking/redacted_thinking blocks and block order must reach the API unchanged.
                messages.append({"role": "assistant", "content": response.content})
                requests = [ToolCallRequest(block.id, block.name, block.input) for block in tool_uses]
                outcomes = await execute_tool_calls(executor, requests, deadline, self._clock)
                results: list[ToolResultBlockParam | TextBlockParam] = [
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": outcome.content,
                        "is_error": outcome.is_error,
                    }
                    for block, outcome in zip(tool_uses, outcomes, strict=True)
                ]
                results.append({"type": "text", "text": budget_status(state, deadline - self._clock())})
                messages.append({"role": "user", "content": results})

                if any(outcome.concluded for outcome in outcomes):
                    return NavigatorOutcome("concluded", state.steps_taken)
                if any(outcome.productive for outcome in outcomes):
                    consecutive_errors = 0
                else:
                    consecutive_errors += 1
                    if consecutive_errors >= settings.max_consecutive_errors:
                        state.warn(f"navigator stopped after {consecutive_errors} consecutive unproductive steps")
                        return NavigatorOutcome("errors", state.steps_taken, "consecutive tool failures")
                continue

            if response.stop_reason == "end_turn":
                return NavigatorOutcome("end_turn", state.steps_taken)

            if response.stop_reason == "schema_enforcement_failed":
                # A strict tool call never matched its schema. Discard the turn (run none of its calls) and
                # resend the unchanged history; this counts against the error budget.
                consecutive_errors += 1
                state.warn("navigator turn discarded: schema_enforcement_failed")
                if consecutive_errors >= settings.max_consecutive_errors:
                    return NavigatorOutcome("errors", state.steps_taken, "schema enforcement failures")
                continue

            # max_tokens, refusal, pause_turn, ...: tool calls in such a turn may be incomplete - run none.
            state.warn(f"navigator stopped early: stop_reason={response.stop_reason}")
            return NavigatorOutcome("api_stop", state.steps_taken, str(response.stop_reason))

    def _timed_out(self, state: ResearchState) -> NavigatorOutcome:
        state.warn(
            f"research phase hit the {int(self._settings.domain_timeout_s)}s domain time budget; "
            "extracting from the evidence gathered so far"
        )
        return NavigatorOutcome("timeout", state.steps_taken)
