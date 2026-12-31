"""Exact token accounting and USD cost estimation per domain.

Every LLM call (triage, each navigator step, extraction, repair - Claude or Gemini) reports its ``usage``
here. Costs are computed with :class:`decimal.Decimal` from the explicit table in :mod:`lead_enricher.config`
so the numbers in ``output.json`` are reproducible to the micro-dollar.

A call that outlives a deadline is not cancelled mid-flight (the provider bills it either way): it is
*adopted* and its usage is recorded when it completes, and :meth:`CostTracker.settle` bounds how long the
domain waits for such stragglers before the report is written.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from lead_enricher.config import ModelPricing, pricing_for

_MTOK = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class UsageRecord:
    stage: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_creation_5m_tokens: int
    cache_creation_1h_tokens: int
    cache_read_tokens: int
    cost_usd: Decimal
    priced: bool

    @property
    def cache_creation_tokens(self) -> int:
        return self.cache_creation_5m_tokens + self.cache_creation_1h_tokens

    @property
    def prompt_tokens(self) -> int:
        """Full prompt size: uncached + cache-write + cache-read tokens."""
        return self.input_tokens + self.cache_creation_tokens + self.cache_read_tokens


def _as_int(value: object) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def compute_cost(
    pricing: ModelPricing,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_creation_5m_tokens: int = 0,
    cache_creation_1h_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> Decimal:
    """USD cost of one request. Applies the long-context multiplier when the prompt crosses the threshold."""
    prompt_tokens = input_tokens + cache_creation_5m_tokens + cache_creation_1h_tokens + cache_read_tokens
    multiplier = Decimal(1)
    if pricing.long_context_threshold is not None and prompt_tokens > pricing.long_context_threshold:
        multiplier = Decimal(str(pricing.long_context_multiplier))
    total = (
        Decimal(input_tokens) * Decimal(str(pricing.input_per_mtok))
        + Decimal(output_tokens) * Decimal(str(pricing.output_per_mtok))
        + Decimal(cache_creation_5m_tokens) * Decimal(str(pricing.cache_write_5m_per_mtok))
        + Decimal(cache_creation_1h_tokens) * Decimal(str(pricing.cache_write_1h_per_mtok))
        + Decimal(cache_read_tokens) * Decimal(str(pricing.cache_read_per_mtok))
    )
    return total * multiplier / _MTOK


@dataclass(slots=True)
class CostTracker:
    """Accumulates usage for one domain."""

    search_cost_per_query_usd: float = 0.0
    records: list[UsageRecord] = field(default_factory=list)
    search_calls: int = 0
    unpriced_models: set[str] = field(default_factory=set)
    late_recorded: int = 0
    abandoned_calls: int = 0
    _pending: set[asyncio.Future[Any]] = field(default_factory=set)
    _settled: bool = False

    def record(self, stage: str, model: str, usage: object | None) -> UsageRecord | None:
        """Add one response's ``usage``. Accepts the SDK ``Usage`` object or any object with the same fields."""
        if usage is None:
            return None
        input_tokens = _as_int(getattr(usage, "input_tokens", 0))
        output_tokens = _as_int(getattr(usage, "output_tokens", 0))
        cache_creation = _as_int(getattr(usage, "cache_creation_input_tokens", 0))
        cache_read = _as_int(getattr(usage, "cache_read_input_tokens", 0))
        breakdown = getattr(usage, "cache_creation", None)
        cache_1h = _as_int(getattr(breakdown, "ephemeral_1h_input_tokens", 0)) if breakdown is not None else 0
        cache_1h = min(cache_1h, cache_creation)
        cache_5m = cache_creation - cache_1h
        pricing = pricing_for(model)
        cost = Decimal(0)
        if pricing is None:
            self.unpriced_models.add(model)
        else:
            cost = compute_cost(
                pricing,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_creation_5m_tokens=cache_5m,
                cache_creation_1h_tokens=cache_1h,
                cache_read_tokens=cache_read,
            )
        record = UsageRecord(
            stage,
            model,
            input_tokens,
            output_tokens,
            cache_5m,
            cache_1h,
            cache_read,
            cost,
            pricing is not None,
        )
        self.records.append(record)
        return record

    def record_search(self) -> None:
        self.search_calls += 1

    # -- calls that outlive their deadline ----------------------------------------------------
    async def guarded[R](
        self,
        call: Awaitable[R],
        *,
        stage: str,
        model: str,
        usage_of: Callable[[R], object | None],
        within_s: float | None = None,
    ) -> R:
        """Await one model call; if the caller times out or is cancelled, keep the call to record its usage.

        The caller still records the usage of a call that returns normally. ``TimeoutError`` and
        ``CancelledError`` propagate unchanged, so callers keep their existing deadline handling.
        """
        task: asyncio.Future[R] = asyncio.ensure_future(call)
        try:
            if within_s is None:
                return await asyncio.shield(task)
            return await asyncio.wait_for(asyncio.shield(task), timeout=within_s)
        except (TimeoutError, asyncio.CancelledError):
            self._adopt(task, stage, model, usage_of)
            raise

    def _adopt[R](
        self, task: asyncio.Future[R], stage: str, model: str, usage_of: Callable[[R], object | None]
    ) -> None:
        if task.done():
            if not task.cancelled() and task.exception() is None:
                self._record_late(stage, model, usage_of(task.result()))
            return

        def finished(done: asyncio.Future[R]) -> None:
            self._pending.discard(done)
            # After settle() the domain's report is being built: a straggler must not change its totals.
            if self._settled or done.cancelled() or done.exception() is not None:
                return
            self._record_late(stage, model, usage_of(done.result()))

        self._pending.add(task)
        task.add_done_callback(finished)

    def _record_late(self, stage: str, model: str, usage: object | None) -> None:
        if self.record(f"{stage}_late", model, usage) is not None:
            self.late_recorded += 1

    @property
    def pending_calls(self) -> int:
        return sum(1 for task in self._pending if not task.done())

    async def settle(self, wait_s: float) -> int:
        """Wait up to ``wait_s`` seconds for adopted calls; cancel the rest and return how many were abandoned.

        After this, late completions are ignored (the totals are final) and ``abandoned_calls`` is set.
        """
        pending = [task for task in self._pending if not task.done()]
        if pending and wait_s > 0:
            await asyncio.wait(pending, timeout=wait_s)
        abandoned = [task for task in pending if not task.done()]
        self._settled = True
        for task in abandoned:
            task.cancel()
        if abandoned:
            await asyncio.wait(abandoned, timeout=0.5)  # let cancellation unwind their transports
        self._pending.clear()
        self.abandoned_calls += len(abandoned)
        return len(abandoned)

    # -- totals -------------------------------------------------------------------------------
    @property
    def input_tokens(self) -> int:
        return sum(record.input_tokens for record in self.records)

    @property
    def output_tokens(self) -> int:
        return sum(record.output_tokens for record in self.records)

    @property
    def cache_read_tokens(self) -> int:
        return sum(record.cache_read_tokens for record in self.records)

    @property
    def cache_creation_tokens(self) -> int:
        return sum(record.cache_creation_tokens for record in self.records)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_creation_tokens

    @property
    def llm_cost(self) -> Decimal:
        return sum((record.cost_usd for record in self.records), Decimal(0))

    @property
    def search_cost(self) -> Decimal:
        return Decimal(self.search_calls) * Decimal(str(self.search_cost_per_query_usd))

    @property
    def total_cost(self) -> Decimal:
        return self.llm_cost + self.search_cost

    @property
    def total_cost_usd(self) -> float:
        return float(round(self.total_cost, 6))

    def cost_by_stage(self) -> dict[str, float]:
        """USD per pipeline stage (``navigator``, ``triage``, ``extractor``, ``repair``, ``search``).

        Calls recorded after their deadline appear under ``<stage>_late``.
        """
        totals: dict[str, Decimal] = {}
        for record in self.records:
            totals[record.stage] = totals.get(record.stage, Decimal(0)) + record.cost_usd
        if self.search_calls and self.search_cost > 0:
            totals["search"] = self.search_cost
        return {stage: float(round(cost, 6)) for stage, cost in sorted(totals.items())}
