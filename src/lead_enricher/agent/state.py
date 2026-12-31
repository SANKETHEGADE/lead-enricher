"""Per-domain research state: the evidence the tools collect and the budgets that bound the loop."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from lead_enricher.schemas import PageOptimization, TokenOptimizationMetrics
from lead_enricher.scraper.cleaner import (
    BlockDeduper,
    PageHarvest,
    PageMetrics,
    TokenEstimator,
    reduction_pct,
)
from lead_enricher.scraper.discovery import SiteMap
from lead_enricher.scraper.urls import DomainScope
from lead_enricher.tools.search import SearchHit

PageKind = Literal["html", "llms_txt"]


@dataclass(slots=True)
class PageRecord:
    """One successfully fetched, cleaned page (or the site's llms.txt)."""

    url: str
    requested_url: str
    kind: PageKind
    title: str
    markdown: str
    harvest: PageHarvest | None
    metrics: PageMetrics
    content_hash: str
    fetch_method: str
    http_status: int | None = None


@dataclass(frozen=True, slots=True)
class FetchFailure:
    url: str
    status: str
    http_status: int | None
    detail: str


@dataclass(slots=True)
class SearchRecord:
    query: str
    purpose: str
    provider: str | None
    hits: list[SearchHit]
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Conclusion:
    summary: str
    leadership_found: bool
    unresolved_gaps: tuple[str, ...]


@dataclass(slots=True)
class Budget:
    max_steps: int
    max_pages: int
    max_fetch_attempts: int
    max_searches: int


@dataclass(slots=True)
class ResearchState:
    domain: str
    scope: DomainScope
    estimator: TokenEstimator
    budget: Budget
    deduper: BlockDeduper = field(default_factory=BlockDeduper)
    pages: list[PageRecord] = field(default_factory=list)
    failures: list[FetchFailure] = field(default_factory=list)
    searches: list[SearchRecord] = field(default_factory=list)
    site_map: SiteMap | None = None
    conclusion: Conclusion | None = None
    warnings: list[str] = field(default_factory=list)
    visited_keys: set[str] = field(default_factory=set)
    content_hashes: dict[str, str] = field(default_factory=dict)
    steps_taken: int = 0
    fetch_attempts: int = 0
    pages_reserved: int = 0
    searches_reserved: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Set by the navigator: lets tools reason about the time left (e.g. the one-time conclude check).
    deadline: float | None = None
    clock: Callable[[], float] = time.monotonic
    conclude_pushbacks: int = 0
    # The model whose draft became the record (differs from the configured one after a fallback).
    extraction_model: str = ""

    # -- derived views ----------------------------------------------------------------------
    @property
    def html_pages(self) -> list[PageRecord]:
        return [page for page in self.pages if page.kind == "html"]

    @property
    def pages_remaining(self) -> int:
        return max(0, self.budget.max_pages - self.pages_reserved)

    @property
    def fetch_attempts_remaining(self) -> int:
        return max(0, self.budget.max_fetch_attempts - self.fetch_attempts)

    @property
    def searches_remaining(self) -> int:
        return max(0, self.budget.max_searches - self.searches_reserved)

    @property
    def seconds_remaining(self) -> float | None:
        return None if self.deadline is None else self.deadline - self.clock()

    @property
    def steps_remaining(self) -> int:
        return max(0, self.budget.max_steps - self.steps_taken)

    @property
    def blocked_failures(self) -> list[FetchFailure]:
        return [failure for failure in self.failures if failure.status == "blocked"]

    @property
    def site_blocked(self) -> bool:
        """True when bot protection refused us and no HTML page of the site could be read."""
        return bool(self.blocked_failures) and not self.html_pages

    @property
    def search_hits(self) -> list[SearchHit]:
        return [hit for record in self.searches for hit in record.hits]

    @property
    def has_evidence(self) -> bool:
        return bool(self.pages) or bool(self.search_hits)

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def visited_urls(self) -> list[str]:
        return [page.url for page in self.pages]

    def optimization_metrics(self) -> TokenOptimizationMetrics:
        """Aggregate the per-page compression numbers for the report, over HTML pages only.

        ``llms.txt`` is stored verbatim (0% compression) and counted separately as a text resource, so
        including it would only dilute the figure that measures the DOM cleaner.
        """
        pages = [
            PageOptimization(
                url=page.url,
                raw_html_bytes=page.metrics.raw_html_bytes,
                clean_markdown_chars=page.metrics.clean_markdown_chars,
                raw_tokens_est=page.metrics.raw_tokens_est,
                clean_tokens_est=page.metrics.clean_tokens_est,
                reduction_pct=page.metrics.reduction_pct,
            )
            for page in self.html_pages
        ]
        raw_bytes = sum(page.raw_html_bytes for page in pages)
        clean_chars = sum(page.clean_markdown_chars for page in pages)
        return TokenOptimizationMetrics(
            raw_html_bytes=raw_bytes,
            clean_markdown_chars=clean_chars,
            reduction_pct=reduction_pct(raw_bytes, clean_chars),
            raw_tokens_est=sum(page.raw_tokens_est for page in pages),
            clean_tokens_est=sum(page.clean_tokens_est for page in pages),
            token_estimator=self.estimator.name,
            pages=pages,
        )
