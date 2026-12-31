"""Google Gemini backend via ``google-genai``: bounded tool loop and schema-constrained structured calls."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

import httpx
import httpx2
from anthropic.types import ToolParam
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from lead_enricher.agent.state import ResearchState
from lead_enricher.agent.types import (
    FatalAPIError,
    NavigatorOutcome,
    StructuredResult,
    ToolCallRequest,
    budget_status,
    execute_tool_calls,
    kickoff_message,
)
from lead_enricher.config import EffortLevel, Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.prompts import NAVIGATOR_SYSTEM
from lead_enricher.tools.registry import ToolExecutor

_MIN_STEP_SECONDS = 3.0
_BAD_TOOL_FINISH_REASONS = frozenset(
    {
        genai_types.FinishReason.MALFORMED_FUNCTION_CALL,
        genai_types.FinishReason.UNEXPECTED_TOOL_CALL,
        genai_types.FinishReason.TOO_MANY_TOOL_CALLS,
        genai_types.FinishReason.MISSING_THOUGHT_SIGNATURE,
    }
)
# google-genai sends requests over httpx2 (or httpx, depending on the installed backend) and re-raises their
# connect/timeout/protocol errors once its own retries are spent. Neither package's errors subclass OSError.
_TRANSPORT_ERRORS: Final[tuple[type[Exception], ...]] = (OSError, httpx.HTTPError, httpx2.HTTPError)


class GeminiModelsAPI(Protocol):
    async def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: genai_types.GenerateContentConfig,
    ) -> genai_types.GenerateContentResponse: ...


@dataclass(frozen=True, slots=True)
class NormalizedUsage:
    """Normalizes Gemini ``usage_metadata`` to the attributes read by :class:`CostTracker`."""

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation: object | None = None


def usage_from_gemini(meta: genai_types.GenerateContentResponseUsageMetadata | None) -> NormalizedUsage | None:
    if meta is None:
        return None
    # Tool-use prompt tokens (function responses fed back to the model) are billed as input too.
    prompt_total = int(meta.prompt_token_count or 0) + int(meta.tool_use_prompt_token_count or 0)
    cached = min(prompt_total, int(meta.cached_content_token_count or 0))
    candidates = int(meta.candidates_token_count or 0)
    thoughts = int(meta.thoughts_token_count or 0)
    return NormalizedUsage(
        input_tokens=max(0, prompt_total - cached),
        output_tokens=candidates + thoughts,
        cache_read_input_tokens=cached,
    )


def to_gemini_thinking_level(effort: EffortLevel, *, minimal: bool = False) -> genai_types.ThinkingLevel:
    if minimal:
        return genai_types.ThinkingLevel.MINIMAL
    return {
        "low": genai_types.ThinkingLevel.LOW,
        "medium": genai_types.ThinkingLevel.MEDIUM,
        "high": genai_types.ThinkingLevel.HIGH,
        "xhigh": genai_types.ThinkingLevel.XHIGH,
        "max": genai_types.ThinkingLevel.XHIGH,
    }[effort]


def describe_gemini_error(exc: genai_errors.APIError) -> str:
    code = getattr(exc, "code", None)
    message = getattr(exc, "message", None) or str(exc)
    prefix = f"{type(exc).__name__}" + (f" (HTTP {code})" if code else "")
    return f"{prefix}: {str(message)[:200]}"


def is_fatal_gemini_error(exc: genai_errors.APIError) -> bool:
    code = getattr(exc, "code", 0) or 0
    text = (getattr(exc, "message", None) or str(exc)).lower()
    if code in (401, 403, 404):
        return True
    return code == 400 and ("api_key" in text or "api key not valid" in text)


class GeminiClient:
    """Async Gemini client wrapper supporting ``close()`` and fake-API injection in tests."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        models_api: GeminiModelsAPI | None = None,
    ) -> None:
        if models_api is not None:
            self._sdk_client: genai.Client | None = None
            self.models: GeminiModelsAPI = models_api
        else:
            attempts = max(1, min(3, max_retries))
            http_options = genai_types.HttpOptions(
                timeout=max(1_000, int(timeout_s * 1000)),
                retry_options=genai_types.HttpRetryOptions(
                    attempts=attempts,
                    initial_delay=1.0,
                    max_delay=5.0,
                ),
            )
            self._sdk_client = genai.Client(api_key=api_key, http_options=http_options)
            self.models = self._sdk_client.aio.models

    async def close(self) -> None:
        if self._sdk_client is not None:
            await self._sdk_client.aio.aclose()
            self._sdk_client.close()


async def transient_backoff(attempt: int, remaining_s: float) -> None:
    """A short jittered pause (about 0.5 s x attempt) before retrying a transient API error, within the budget."""
    delay = min(0.5 * attempt * random.uniform(0.8, 1.2), max(0.0, remaining_s - _MIN_STEP_SECONDS))
    if delay > 0:
        await asyncio.sleep(delay)


def gemini_tools_from(tools: Sequence[ToolParam]) -> list[genai_types.Tool]:
    declarations = [
        genai_types.FunctionDeclaration(
            name=tool["name"],
            description=tool.get("description", ""),
            parameters_json_schema=dict(tool["input_schema"]),
        )
        for tool in tools
    ]
    return [genai_types.Tool(function_declarations=declarations)]


def _empty_turn_detail(
    response: genai_types.GenerateContentResponse, finish_reason: genai_types.FinishReason | None
) -> str:
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason is not None:
        return f"prompt blocked ({feedback.block_reason.value})"
    if not response.candidates:
        return "empty response (no candidates)"
    return f"empty response (finish_reason={finish_reason.value if finish_reason is not None else 'none'})"


def _first_candidate(
    response: genai_types.GenerateContentResponse,
) -> tuple[genai_types.Content | None, genai_types.FinishReason | None]:
    candidates = response.candidates or []
    if not candidates:
        return None, None
    first = candidates[0]
    return first.content, first.finish_reason


def bounded_http_options(within_s: float) -> genai_types.HttpOptions:
    """Per-call HTTP options for a call with its own time budget: one attempt, timed out at that budget.

    The client-level options retry up to three times at ``api_request_timeout_s`` each, which can hide minutes
    of waiting inside one call. A bounded call is retried (if at all) by its caller, where the cost tracker and
    the time budget can see each attempt.
    """
    return genai_types.HttpOptions(
        timeout=max(1_000, int(within_s * 1000)), retry_options=genai_types.HttpRetryOptions(attempts=1)
    )


async def gemini_structured_call[T: BaseModel](
    client: GeminiClient,
    *,
    model: str,
    system_prompt: str,
    user_content: str,
    schema: type[T],
    max_tokens: int,
    effort: EffortLevel,
    stage: str,
    tracker: CostTracker,
    within_s: float | None = None,
    minimal_thinking: bool = False,
) -> StructuredResult[T]:
    """One Gemini JSON-schema-constrained call returning a validated Pydantic instance or failure.

    With ``within_s`` the call gets a single SDK attempt bounded to that many seconds, and a call still
    running then is abandoned (its usage is recorded if it finishes later) and reported as a retryable timeout.
    """
    config = genai_types.GenerateContentConfig(
        system_instruction=system_prompt,
        max_output_tokens=max_tokens,
        response_mime_type="application/json",
        response_json_schema=schema.model_json_schema(),
        thinking_config=genai_types.ThinkingConfig(
            thinking_level=to_gemini_thinking_level(effort, minimal=minimal_thinking)
        ),
        http_options=bounded_http_options(within_s) if within_s is not None else None,
    )
    try:
        response = await tracker.guarded(
            client.models.generate_content(model=model, contents=user_content, config=config),
            stage=stage,
            model=model,
            usage_of=lambda reply: usage_from_gemini(reply.usage_metadata),
            within_s=within_s,
        )
    except TimeoutError:
        return StructuredResult(None, f"timeout after {int(within_s or 0)}s", retryable=True)
    except genai_errors.APIError as exc:
        if is_fatal_gemini_error(exc):
            raise FatalAPIError(describe_gemini_error(exc), status_code=getattr(exc, "code", None)) from exc
        code = getattr(exc, "code", 0) or 0
        retryable = code == 429 or code >= 500
        return StructuredResult(None, describe_gemini_error(exc), retryable=retryable)
    except _TRANSPORT_ERRORS as exc:
        return StructuredResult(None, f"{type(exc).__name__}: {str(exc)[:180]}", retryable=True)

    tracker.record(stage, model, usage_from_gemini(response.usage_metadata))
    _, finish_reason = _first_candidate(response)
    if finish_reason is not None and finish_reason != genai_types.FinishReason.STOP:
        retryable = finish_reason in (
            genai_types.FinishReason.MAX_TOKENS,
            genai_types.FinishReason.MALFORMED_RESPONSE,
        )
        return StructuredResult(None, f"finish_reason={finish_reason.value}", retryable=retryable)

    text = response.text or ""
    if not text.strip():
        return StructuredResult(None, "empty structured output", retryable=True)
    try:
        return StructuredResult(schema.model_validate_json(text))
    except ValidationError as exc:
        return StructuredResult(None, f"output failed validation ({exc.error_count()} errors)", retryable=True)


async def run_gemini_navigator(
    client: GeminiClient,
    settings: Settings,
    reporter: RunReporter,
    clock: Callable[[], float],
    state: ResearchState,
    executor: ToolExecutor,
    tracker: CostTracker,
    tools: list[ToolParam],
    deadline: float,
    *,
    search_enabled: bool = True,
) -> NavigatorOutcome:
    """Bounded Gemini tool-calling navigation loop preserving ``thought_signature`` parts verbatim."""
    model = settings.effective_model("navigator")
    config = genai_types.GenerateContentConfig(
        system_instruction=NAVIGATOR_SYSTEM,
        max_output_tokens=settings.navigator_max_tokens,
        tools=gemini_tools_from(tools),
        automatic_function_calling=genai_types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=genai_types.ThinkingConfig(thinking_level=to_gemini_thinking_level(settings.navigator_effort)),
    )
    contents: list[genai_types.Content] = [
        genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=kickoff_message(state, settings, search_enabled=search_enabled))],
        )
    ]
    consecutive_errors = 0

    while True:
        if state.steps_taken >= state.budget.max_steps:
            state.warn(f"navigator stopped at the step limit ({state.budget.max_steps})")
            return NavigatorOutcome("max_steps", state.steps_taken)
        remaining = deadline - clock()
        if remaining < _MIN_STEP_SECONDS:
            state.warn(
                f"research phase hit the {int(settings.domain_timeout_s)}s domain time budget; "
                "extracting from the evidence gathered so far"
            )
            return NavigatorOutcome("timeout", state.steps_taken)

        try:
            response = await tracker.guarded(
                client.models.generate_content(model=model, contents=contents, config=config),
                stage="navigator",
                model=model,
                usage_of=lambda reply: usage_from_gemini(reply.usage_metadata),
                within_s=remaining,
            )
        except TimeoutError:
            state.warn(
                f"research phase hit the {int(settings.domain_timeout_s)}s domain time budget; "
                "extracting from the evidence gathered so far"
            )
            return NavigatorOutcome("timeout", state.steps_taken)
        except genai_errors.APIError as exc:
            if is_fatal_gemini_error(exc):
                raise FatalAPIError(describe_gemini_error(exc), status_code=getattr(exc, "code", None)) from exc
            code = getattr(exc, "code", 0) or 0
            detail = describe_gemini_error(exc)
            if code == 400:
                state.warn(f"navigator request rejected: {detail}")
                return NavigatorOutcome("api_stop", state.steps_taken, detail)
            consecutive_errors += 1
            state.warn(f"navigator API error: {detail}")
            if consecutive_errors >= settings.max_consecutive_errors:
                return NavigatorOutcome("errors", state.steps_taken, "API errors")
            await transient_backoff(consecutive_errors, deadline - clock())
            continue
        except _TRANSPORT_ERRORS as exc:
            consecutive_errors += 1
            state.warn(f"navigator API error: {type(exc).__name__}: {str(exc)[:180]}")
            if consecutive_errors >= settings.max_consecutive_errors:
                return NavigatorOutcome("errors", state.steps_taken, "API errors")
            await transient_backoff(consecutive_errors, deadline - clock())
            continue

        tracker.record("navigator", model, usage_from_gemini(response.usage_metadata))
        state.steps_taken += 1

        model_content, finish_reason = _first_candidate(response)
        raw_calls = list(response.function_calls or [])
        reporter.step(state.domain, state.steps_taken, state.budget.max_steps, [c.name or "" for c in raw_calls])

        if finish_reason in _BAD_TOOL_FINISH_REASONS:
            consecutive_errors += 1
            state.warn(f"navigator turn discarded: {finish_reason.value}")
            if consecutive_errors >= settings.max_consecutive_errors:
                return NavigatorOutcome("errors", state.steps_taken, "tool call enforcement failures")
            continue

        if raw_calls and model_content is not None and finish_reason in (None, genai_types.FinishReason.STOP):
            # Verbatim: preserve model parts (including thought_signature) unchanged across turns.
            # Only a cleanly finished turn runs tools: after MAX_TOKENS or a safety stop the calls may be
            # truncated, so that turn falls through to the early-stop branch below.
            contents.append(model_content)
            requests = [
                ToolCallRequest(call_id=call.id or f"call_{idx}", name=call.name or "", args=dict(call.args or {}))
                for idx, call in enumerate(raw_calls)
            ]
            outcomes = await execute_tool_calls(executor, requests, deadline, clock)
            reply_parts = [
                genai_types.Part.from_function_response(
                    name=call.name or "",
                    id=call.id,
                    response={"error": outcome.content} if outcome.is_error else {"result": outcome.content},
                )
                for call, outcome in zip(raw_calls, outcomes, strict=True)
            ]
            reply_parts.append(genai_types.Part.from_text(text=budget_status(state, deadline - clock())))
            contents.append(genai_types.Content(role="user", parts=reply_parts))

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

        if finish_reason in (None, genai_types.FinishReason.STOP):
            if not raw_calls and not (response.text or "").strip():
                # No tool call and no text (blocked prompt, no candidates, thoughts only): not a real finish.
                detail = _empty_turn_detail(response, finish_reason)
                state.warn(f"navigator stopped early: {detail}")
                return NavigatorOutcome("api_stop", state.steps_taken, detail)
            return NavigatorOutcome("end_turn", state.steps_taken)

        state.warn(f"navigator stopped early: finish_reason={finish_reason.value}")
        return NavigatorOutcome("api_stop", state.steps_taken, finish_reason.value)
