"""Shared LLM plumbing: fatal-error handling and the structured-output call across Anthropic and Gemini."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types import Message, TextBlockParam
from pydantic import BaseModel, ValidationError

from lead_enricher.agent.gemini import GeminiClient, gemini_structured_call
from lead_enricher.agent.types import FatalAPIError, StructuredResult
from lead_enricher.config import EffortLevel
from lead_enricher.observability.cost_tracker import CostTracker

LLMClient = AsyncAnthropic | GeminiClient

__all__ = [
    "FatalAPIError",
    "LLMClient",
    "StructuredResult",
    "cached_system",
    "describe_api_error",
    "last_text",
    "output_schema",
    "structured_call",
]


def cached_system(prompt: str) -> list[TextBlockParam]:
    """A static system prompt with a cache breakpoint (tools + system are cached together)."""
    return [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}]


@lru_cache(maxsize=16)
def output_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for structured outputs: unsupported constraints removed, objects closed."""
    return anthropic.transform_schema(model)


def last_text(message: Message) -> str:
    """The final text block of a response - where structured-output JSON lives."""
    for block in reversed(message.content):
        if block.type == "text":
            return block.text
    return ""


def describe_api_error(exc: anthropic.APIError) -> str:
    status = getattr(exc, "status_code", None)
    prefix = f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "")
    return f"{prefix}: {str(getattr(exc, 'message', exc))[:200]}"


async def structured_call[T: BaseModel](
    client: LLMClient,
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
    """One schema-constrained request. Dispatches to Gemini or Anthropic and returns a validated instance.

    ``within_s`` bounds the call: when it runs out the call is abandoned (its usage is still recorded if it
    finishes later) and a retryable ``timeout`` failure is returned, so the caller decides whether to retry.
    ``minimal_thinking`` is for small mechanical calls (triage, overview repair): no extended thinking on
    Anthropic, ``ThinkingLevel.MINIMAL`` on Gemini.
    """
    if isinstance(client, GeminiClient):
        return await gemini_structured_call(
            client,
            model=model,
            system_prompt=system_prompt,
            user_content=user_content,
            schema=schema,
            max_tokens=max_tokens,
            effort=effort,
            stage=stage,
            tracker=tracker,
            within_s=within_s,
            minimal_thinking=minimal_thinking,
        )

    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": cached_system(system_prompt),
        "messages": [{"role": "user", "content": user_content}],
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": output_schema(schema)}},
    }
    if not minimal_thinking:
        request["thinking"] = {"type": "adaptive"}
    if within_s is not None:
        request["timeout"] = max(1.0, within_s)  # per-request SDK timeout; the guard below bounds the total
    try:
        response = await tracker.guarded(
            client.messages.create(**request),
            stage=stage,
            model=model,
            usage_of=lambda message: message.usage,
            within_s=within_s,
        )
    except TimeoutError:
        return StructuredResult(None, f"timeout after {int(within_s or 0)}s", retryable=True)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError) as exc:
        raise FatalAPIError(describe_api_error(exc), status_code=exc.status_code) from exc
    except anthropic.BadRequestError as exc:
        return StructuredResult(None, describe_api_error(exc), retryable=False)
    except anthropic.RateLimitError as exc:
        return StructuredResult(None, describe_api_error(exc), retryable=True)
    except anthropic.APIStatusError as exc:
        return StructuredResult(None, describe_api_error(exc), retryable=exc.status_code >= 500)
    except anthropic.APIConnectionError as exc:
        return StructuredResult(None, describe_api_error(exc), retryable=True)

    tracker.record(stage, model, response.usage)
    if response.stop_reason != "end_turn":
        retryable = response.stop_reason in ("schema_enforcement_failed", "max_tokens")
        return StructuredResult(None, f"stop_reason={response.stop_reason}", retryable=retryable)
    text = last_text(response)
    if not text.strip():
        return StructuredResult(None, "empty structured output", retryable=True)
    try:
        return StructuredResult(schema.model_validate_json(text))
    except ValidationError as exc:
        return StructuredResult(None, f"output failed validation ({exc.error_count()} errors)", retryable=True)
