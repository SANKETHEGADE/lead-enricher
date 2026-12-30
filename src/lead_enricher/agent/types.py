"""Shared agent loop contracts, error types, and parallel tool execution."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from lead_enricher.agent.errors import FatalAPIError as FatalAPIError
from lead_enricher.agent.state import ResearchState
from lead_enricher.config import Settings
from lead_enricher.tools.registry import ToolExecutor, ToolOutcome

NavigatorStop = Literal["concluded", "end_turn", "max_steps", "timeout", "errors", "api_stop"]


@dataclass(frozen=True, slots=True)
class StructuredResult[T: BaseModel]:
    value: T | None
    failure: str | None = None
    retryable: bool = False

    @property
    def ok(self) -> bool:
        return self.value is not None


@dataclass(frozen=True, slots=True)
class NavigatorOutcome:
    stop: NavigatorStop
    steps: int
    detail: str = ""

    @property
    def clean(self) -> bool:
        """True when the model ended the research itself rather than being cut off."""
        return self.stop in ("concluded", "end_turn")


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    call_id: str
    name: str
    args: Any


def kickoff_message(state: ResearchState, settings: Settings, *, search_enabled: bool) -> str:
    """The first user turn: all per-run state lives here, never in the system prompt."""
    budget = state.budget
    search_line = (
        f"External search: enabled, up to {budget.max_searches} queries."
        if search_enabled and budget.max_searches > 0
        else "External search: disabled for this run - rely on the company's own pages."
    )
    return (
        f"Research target: {state.domain}\n"
        f"Budget: {budget.max_steps} steps (model turns), {budget.max_pages} pages, "
        f"about {int(settings.domain_timeout_s)} seconds of wall-clock time.\n"
        f"{search_line}\n"
        "Start by calling discover_site_map."
    )


def budget_status(state: ResearchState, seconds_left: float) -> str:
    budget = state.budget
    line = (
        f"[budget] steps used {state.steps_taken}/{budget.max_steps} | "
        f"pages fetched {len(state.html_pages)}/{budget.max_pages} | "
        f"searches used {len(state.searches)}/{budget.max_searches} | "
        f"~{max(0, int(seconds_left))}s left."
    )
    if state.steps_remaining <= 1 or seconds_left < 12:
        line += " Final step reached: call conclude_research now."
    elif state.pages_remaining == 0:
        line += " Page budget spent: search if a gap remains, otherwise call conclude_research."
    return line


async def execute_tool_calls(
    executor: ToolExecutor,
    calls: Sequence[ToolCallRequest],
    deadline: float,
    clock: Callable[[], float],
) -> list[ToolOutcome]:
    """Run every tool call of one turn concurrently, in order, each bounded by the domain deadline."""

    async def run_one(call: ToolCallRequest) -> ToolOutcome:
        remaining = deadline - clock()
        if remaining <= 0:
            return ToolOutcome(
                "status: skipped\ndetail: the domain time budget is exhausted.",
                is_error=True,
                productive=False,
            )
        try:
            return await asyncio.wait_for(executor.execute(call.name, call.args), timeout=remaining)
        except TimeoutError:
            return ToolOutcome(
                "status: timeout\ndetail: the tool call exceeded the remaining domain time budget.",
                is_error=True,
                productive=False,
            )

    return list(await asyncio.gather(*(run_one(call) for call in calls)))
