"""Per-domain pipeline and batch runner.

``research (navigator loop) -> extract -> verify -> report`` for each domain, with failure isolation: a
timeout, a bot block, an API error or an unexpected exception in one domain produces a ``failed`` or
``partial_success`` report for that domain and the batch moves on.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Final, Protocol

from lead_enricher.agent.extractor import Extractor
from lead_enricher.agent.llm import FatalAPIError, LLMClient
from lead_enricher.agent.navigator import Navigator, NavigatorOutcome
from lead_enricher.agent.state import Budget, ResearchState, SearchRecord
from lead_enricher.agent.triage import triage_candidates
from lead_enricher.agent.verifier import EvidenceIndex, VerifiedLead, Verifier, company_terms
from lead_enricher.config import EffortLevel, Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.schemas import (
    DomainTelemetry,
    EnrichedDomainReport,
    LeadExtractionDraft,
    LeadExtractionResult,
    RunStatus,
    TokenOptimizationMetrics,
)
from lead_enricher.scraper.browser import PageFetcher
from lead_enricher.scraper.cleaner import TokenEstimator
from lead_enricher.scraper.discovery import Candidate
from lead_enricher.scraper.urls import DomainScope, normalize_domain
from lead_enricher.tools.registry import ToolExecutor, build_tools
from lead_enricher.tools.search import SearchClient

ReportCallback = Callable[[EnrichedDomainReport], None]
_TRUNCATED_STOPS: Final[frozenset[str]] = frozenset({"timeout", "errors", "api_stop"})
# How long a finished domain waits for model calls that outlived their deadline, so their usage is costed.
_LATE_CALL_WAIT_S: Final[float] = 10.0

_ALL_FIELDS = [
    "company_overview",
    "target_audience_icp",
    "icp_segments",
    "contact_points.emails",
    "contact_points.contact_form_urls",
    "contact_points.social_channels",
    "key_leadership",
]


class SessionFactory(Protocol):
    """Anything that can open a per-domain fetch session (the real ``BrowserManager`` or a test double)."""

    async def new_session(self) -> PageFetcher: ...


def empty_lead(domain: str, reason: str) -> LeadExtractionResult:
    """The record for a domain with no usable evidence: honest blanks, zero confidence, nothing invented."""
    return LeadExtractionResult(
        company_name=domain,
        domain=domain,
        company_overview="",
        target_audience_icp="",
        icp_segments=[],
        key_leadership=[],
        data_confidence_score=0.0,
        confidence_rationale=f"No record could be produced: {reason}",
        missing_fields=list(_ALL_FIELDS),
        sources_used=[],
    )


def decide_status(
    state: ResearchState, verified: VerifiedLead | None, navigation: NavigatorOutcome | None
) -> RunStatus:
    """``success`` needs a valid overview, an ICP, a contact channel and leadership from a readable site."""
    if verified is None:
        return "failed"
    lead = verified.lead
    if not lead.company_overview.strip() and not lead.target_audience_icp.strip():
        return "failed"
    contacts = lead.contact_points
    complete = (
        verified.overview_valid
        and bool(lead.target_audience_icp.strip())
        and bool(contacts.emails or contacts.contact_form_urls)
        and bool(lead.key_leadership)
        and bool(state.html_pages)
        and not state.site_blocked
        and research_complete(navigation)
    )
    return "success" if complete else "partial_success"


def research_complete(navigation: NavigatorOutcome | None) -> bool:
    """False when the research loop was cut off (time budget, API errors, an early API stop)."""
    return navigation is None or navigation.stop not in _TRUNCATED_STOPS


class LeadEnrichmentPipeline:
    def __init__(
        self,
        settings: Settings,
        client: LLMClient,
        sessions: SessionFactory,
        search: SearchClient | None,
        reporter: RunReporter,
        *,
        high_precision: bool = False,
        estimator: TokenEstimator | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._sessions = sessions
        self._search = search if settings.search_enabled else None
        self._reporter = reporter
        self._estimator = estimator or TokenEstimator(settings.token_estimator)
        self._extractor_model = settings.effective_model("high_precision" if high_precision else "extractor")
        self._extractor_effort: EffortLevel = "high" if high_precision else settings.extractor_effort
        self._navigator = Navigator(client, settings, reporter)
        self._extractor = Extractor(client, settings, reporter)
        self._verifier = Verifier(reporter, overview_max_words=settings.overview_max_words)
        self._tools = build_tools(search_enabled=self._search is not None)
        self._fatal_error: str | None = None

    @property
    def models(self) -> dict[str, str]:
        return {
            "navigator": self._settings.effective_model("navigator"),
            "extractor": self._extractor_model,
            "triage": self._settings.effective_model("triage"),
        }

    # -- batch --------------------------------------------------------------------------------------
    async def run_batch(
        self, domains: list[str], *, on_report: ReportCallback | None = None
    ) -> list[EnrichedDomainReport]:
        """Enrich every domain; results come back in input order and no exception escapes.

        ``on_report`` is called with each report as soon as its domain finishes (the CLI checkpoints them).
        """
        semaphore = asyncio.Semaphore(self._settings.concurrency)
        total = len(domains)

        async def run_one(index: int, domain: str) -> EnrichedDomainReport:
            async with semaphore:
                self._reporter.domain_start(index, total, domain)
                try:
                    report = await self.enrich_domain(domain)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # last line of defence: enrich_domain already isolates failures
                    report = self._failed_report(domain, f"unexpected error: {type(exc).__name__}: {exc}", 0.0)
                self._reporter.domain_done(report)
                if on_report is not None:
                    try:
                        on_report(report)
                    except Exception as exc:  # a failing checkpoint must not lose the batch
                        self._reporter.warning(report.lead.domain, f"report callback failed: {exc}")
                return report

        return list(await asyncio.gather(*(run_one(i, domain) for i, domain in enumerate(domains, start=1))))

    # -- one domain ---------------------------------------------------------------------------------
    async def enrich_domain(self, raw_domain: str) -> EnrichedDomainReport:
        started = time.monotonic()
        try:
            domain = normalize_domain(raw_domain)
        except ValueError as exc:
            return self._failed_report(raw_domain.strip() or "invalid", f"invalid domain: {exc}", 0.0)
        if self._fatal_error is not None:
            return self._failed_report(domain, f"skipped after a fatal API error: {self._fatal_error}", 0.0)

        settings = self._settings
        tracker = CostTracker(settings.search_cost_per_query_usd)
        state = ResearchState(
            domain=domain,
            scope=DomainScope(
                domain, respect_robots=settings.respect_robots_txt, robots_agent=settings.robots_user_agent
            ),
            estimator=self._estimator,
            budget=Budget(
                max_steps=settings.max_steps,
                max_pages=settings.max_pages,
                max_fetch_attempts=settings.max_fetch_attempts,
                max_searches=settings.max_searches if self._search is not None else 0,
            ),
        )
        session: PageFetcher | None = None
        verified: VerifiedLead | None = None
        navigation: NavigatorOutcome | None = None
        try:
            session = await self._sessions.new_session()

            async def triage(target: str, candidates: list[Candidate]) -> list[Candidate] | None:
                return await triage_candidates(self._client, settings, tracker, self._reporter, target, candidates)

            executor = ToolExecutor(state, session, self._search, settings, self._reporter, tracker, triage)
            navigation = await self._navigator.run(
                state,
                executor,
                tracker,
                self._tools,
                deadline=time.monotonic() + settings.domain_timeout_s,
                search_enabled=self._search is not None,
            )
            if state.has_evidence:
                verified = await asyncio.wait_for(
                    self._extract_and_verify(state, tracker, navigation), timeout=settings.extraction_timeout_s
                )
            else:
                state.warn("no evidence was collected (site unreachable or blocked, and no search results)")
        except FatalAPIError as exc:
            self._fatal_error = str(exc)
            state.warn(f"fatal API error: {exc}")
            self._reporter.warning(domain, f"fatal API error: {exc}")
        except TimeoutError:
            state.warn(f"extraction exceeded {int(settings.extraction_timeout_s)}s and was abandoned")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state.warn(f"unexpected error: {type(exc).__name__}: {str(exc)[:200]}")
            self._reporter.warning(domain, f"unexpected error: {type(exc).__name__}: {exc}")
        finally:
            if session is not None:
                await session.close()
        await self._settle_late_calls(state, tracker)

        return self._build_report(state, tracker, verified, navigation, time.monotonic() - started)

    async def _settle_late_calls(self, state: ResearchState, tracker: CostTracker) -> None:
        abandoned = await tracker.settle(_LATE_CALL_WAIT_S if tracker.pending_calls else 0.0)
        if tracker.late_recorded:
            state.warn(
                f"{tracker.late_recorded} model call(s) finished after their deadline; their usage is included "
                "under the '*_late' cost stages"
            )
        if abandoned:
            state.warn(
                f"{abandoned} model call(s) were still running {int(_LATE_CALL_WAIT_S)}s after their deadline and "
                "were abandoned; the provider may bill them, but their tokens are missing from this estimate"
            )

    async def _extract_and_verify(
        self, state: ResearchState, tracker: CostTracker, navigation: NavigatorOutcome | None = None
    ) -> VerifiedLead | None:
        draft = await self._extractor.extract(
            state, tracker, model=self._extractor_model, effort=self._extractor_effort
        )
        if draft is None:
            return None
        await self._backfill_linkedin_searches(state, tracker, draft)
        max_words = self._settings.overview_max_words

        async def repair(overview: str, sentence_count: int, word_count: int) -> str | None:
            problem = f"{sentence_count} sentence(s)" if sentence_count != 2 else f"{word_count} words"
            self._reporter.fallback(state.domain, f"overview has {problem}; running one bounded repair call")
            return await self._extractor.repair_overview(
                overview,
                sentence_count,
                tracker,
                model=self._extractor_model,
                effort="low",
                word_count=word_count,
                max_words=max_words,
            )

        return await self._verifier.verify(draft, state, repair, research_complete=research_complete(navigation))

    async def _backfill_linkedin_searches(
        self, state: ResearchState, tracker: CostTracker, draft: LeadExtractionDraft
    ) -> None:
        """Targeted ``"<name>" <company> LinkedIn`` searches for grounded leaders that have no profile yet.

        Runs after extraction (it needs the names), outside the navigator's search budget, at most
        ``linkedin_backfill_searches`` queries in parallel. The verifier then attaches a profile only when
        exactly one result passes its ownership and affiliation checks.
        """
        limit = self._settings.linkedin_backfill_searches
        if self._search is None or limit <= 0 or not draft.key_leadership:
            return
        company = " ".join(draft.company_name.split()) or state.domain
        terms = company_terms(company, state.domain)
        index = EvidenceIndex.build(state)
        profiles = index.linkedin_profile_keys()
        done = {" ".join(record.query.lower().split()) for record in state.searches}
        queries: list[str] = []
        for leader in draft.key_leadership:
            if len(queries) >= limit:
                break
            name = " ".join(leader.name.split())
            if not name or index.find_text(name, search_terms=terms) is None:
                continue  # the verifier will drop this leader anyway
            if any(index.linkedin_belongs_to(f"https://{key}", name, search_terms=terms) for key in profiles):
                continue
            query = f'"{name}" {company} LinkedIn'
            if " ".join(query.lower().split()) not in done:
                queries.append(query)
        if not queries:
            return
        self._reporter.info(state.domain, f"LinkedIn backfill: {len(queries)} targeted search(es)")
        responses = await asyncio.gather(*(self._search.search(query) for query in queries))
        for query, response in zip(queries, responses, strict=True):
            tracker.record_search()
            state.searches.append(
                SearchRecord(query, "linkedin_backfill", response.provider, response.hits, response.error)
            )
            if not response.ok:
                state.warn(f"LinkedIn backfill search failed for {query!r}: {response.error}")

    # -- reports ------------------------------------------------------------------------------------
    def _build_report(
        self,
        state: ResearchState,
        tracker: CostTracker,
        verified: VerifiedLead | None,
        navigation: NavigatorOutcome | None,
        duration: float,
    ) -> EnrichedDomainReport:
        warnings = list(state.warnings)
        if verified is not None:
            warnings.extend(verified.warnings)
        warnings.extend(
            f"no pricing entry for model {model!r}; its tokens are counted but not costed"
            for model in sorted(tracker.unpriced_models)
        )
        status = decide_status(state, verified, navigation)
        lead = verified.lead if verified is not None else empty_lead(state.domain, "; ".join(warnings) or "unknown")
        if verified is not None and status == "failed":
            lead = empty_lead(state.domain, "; ".join(warnings) or "extraction produced no usable content")
        telemetry = DomainTelemetry(
            pages_visited=len(state.html_pages),
            text_resources_read=sum(1 for page in state.pages if page.kind != "html"),
            search_queries_run=len(state.searches),
            steps_taken=state.steps_taken,
            input_tokens=tracker.input_tokens,
            output_tokens=tracker.output_tokens,
            cache_read_tokens=tracker.cache_read_tokens,
            cache_creation_tokens=tracker.cache_creation_tokens,
            estimated_cost_usd=tracker.total_cost_usd,
            duration_seconds=round(duration, 2),
            errors_or_warnings=warnings,
            visited_urls=state.visited_urls(),
            search_queries=[record.query for record in state.searches],
            verifier_stripped=list(verified.stripped) if verified is not None else [],
            unverified_claims=list(verified.unverified_claims) if verified is not None else [],
            models=self.models,
            cost_by_stage_usd=tracker.cost_by_stage(),
        )
        return EnrichedDomainReport(
            status=status, lead=lead, optimization_metrics=state.optimization_metrics(), telemetry=telemetry
        )

    def _failed_report(self, domain: str, reason: str, duration: float) -> EnrichedDomainReport:
        return EnrichedDomainReport(
            status="failed",
            lead=empty_lead(domain, reason),
            optimization_metrics=TokenOptimizationMetrics(token_estimator=self._estimator.name),
            telemetry=DomainTelemetry(
                duration_seconds=round(duration, 2), errors_or_warnings=[reason], models=self.models
            ),
        )
