"""Per-domain pipeline and batch runner.

``research (navigator loop) -> extract -> verify -> report`` for each domain, with failure isolation: a
timeout, a bot block, an API error or an unexpected exception in one domain produces a ``failed`` or
``partial_success`` report for that domain and the batch moves on.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from typing import Any, Final, Protocol

from lead_enricher.agent.extractor import Extractor
from lead_enricher.agent.llm import FatalAPIError, LLMClient
from lead_enricher.agent.navigator import Navigator, NavigatorOutcome
from lead_enricher.agent.state import Budget, ResearchState, SearchRecord
from lead_enricher.agent.triage import triage_candidates
from lead_enricher.agent.verifier import EvidenceIndex, VerifiedLead, Verifier, company_terms
from lead_enricher.config import EffortLevel, Settings
from lead_enricher.evidence import is_abbreviated_name, profile_title_name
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
from lead_enricher.scraper.extractors import evidence_key
from lead_enricher.scraper.urls import DomainScope, brand_label, normalize_domain
from lead_enricher.tools.registry import ToolExecutor, build_tools
from lead_enricher.tools.search import SearchClient, SearchResponse

ReportCallback = Callable[[EnrichedDomainReport], None]
_TRUNCATED_STOPS: Final[frozenset[str]] = frozenset({"timeout", "errors", "api_stop"})
# How long a finished domain waits for model calls that outlived their deadline, so their usage is costed.
_LATE_CALL_WAIT_S: Final[float] = 10.0
# The high-precision model gets one bounded attempt inside the extraction budget; the rest is the standard
# extractor's, so a slow or overloaded stronger model degrades to a normal record instead of none.
_HIGH_PRECISION_MAX_S: Final[float] = 80.0
_HIGH_PRECISION_SHARE: Final[float] = 0.55
# Optional searches after extraction only run with this much of the extraction budget left, and always leave
# _REPAIR_RESERVE_S for the overview repair call and verification.
_MIN_OPTIONAL_SEARCH_S: Final[float] = 15.0
_REPAIR_RESERVE_S: Final[float] = 10.0
_MIN_REPAIR_S: Final[float] = 3.0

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
        # The standard extractor model: the high-precision fallback, and always the overview-repair model.
        self._standard_model = settings.effective_model("extractor")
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
                # Every step below is bounded by this one deadline, so a slow search or repair never throws
                # away a draft that was already extracted.
                verified = await self._extract_and_verify(
                    state, tracker, navigation, deadline=time.monotonic() + settings.extraction_timeout_s
                )
            else:
                state.warn("no evidence was collected (site unreachable or blocked, and no search results)")
        except FatalAPIError as exc:
            self._fatal_error = str(exc)
            state.warn(f"fatal API error: {exc}")
            self._reporter.warning(domain, f"fatal API error: {exc}")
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
        self,
        state: ResearchState,
        tracker: CostTracker,
        navigation: NavigatorOutcome | None = None,
        *,
        deadline: float | None = None,
    ) -> VerifiedLead | None:
        """Pre-extraction search -> extract -> confirmation/backfill searches -> verify, all inside ``deadline``."""
        deadline = deadline if deadline is not None else time.monotonic() + self._settings.extraction_timeout_s
        await self._bounded_optional(
            self._pre_extraction_search(state, tracker), state, deadline, "pre-extraction leadership search"
        )
        draft = await self._extract_draft(state, tracker, deadline)
        if draft is None:
            return None
        await self._bounded_optional(
            self._confirm_leader_searches(state, tracker, draft), state, deadline, "leader confirmation searches"
        )
        await self._bounded_optional(
            self._backfill_linkedin_searches(state, tracker, draft), state, deadline, "LinkedIn backfill searches"
        )
        max_words = self._settings.overview_max_words

        async def repair(overview: str, sentence_count: int, word_count: int) -> str | None:
            left = deadline - time.monotonic()
            if left < _MIN_REPAIR_S:
                state.warn(f"overview repair skipped: {max(0, int(left))}s of the extraction budget left")
                return None
            problem = f"{sentence_count} sentence(s)" if sentence_count != 2 else f"{word_count} words"
            self._reporter.fallback(state.domain, f"overview has {problem}; running one bounded repair call")
            # Always the standard extractor model: a rewrite of two sentences never needs the slow one.
            return await self._extractor.repair_overview(
                overview,
                sentence_count,
                tracker,
                model=self._standard_model,
                effort="low",
                word_count=word_count,
                max_words=max_words,
                within_s=left,
            )

        return await self._verifier.verify(draft, state, repair, research_complete=research_complete(navigation))

    async def _extract_draft(
        self, state: ResearchState, tracker: CostTracker, deadline: float
    ) -> LeadExtractionDraft | None:
        """The extraction itself; ``--high-precision`` gets one bounded attempt, then the standard extractor."""
        settings = self._settings
        if self._extractor_model == self._standard_model:
            state.extraction_model = self._extractor_model
            return await self._extractor.extract(
                state, tracker, model=self._extractor_model, effort=self._extractor_effort, deadline=deadline
            )
        budget = min(_HIGH_PRECISION_MAX_S, settings.extraction_timeout_s * _HIGH_PRECISION_SHARE)
        try:
            draft = await self._extractor.extract(
                state,
                tracker,
                model=self._extractor_model,
                effort=self._extractor_effort,
                deadline=min(deadline, time.monotonic() + budget),
                attempts=1,
                failure_note=(
                    f"high-precision extraction on {self._extractor_model} gave no draft; "
                    f"fell back to {self._standard_model}"
                ),
            )
        except FatalAPIError as exc:
            if not exc.model_unavailable:
                raise  # a bad key (401) fails every model: abort fast, as on the standard path
            # The key cannot use this model (403/404); the standard model may still work. Its own fatal error,
            # if any, propagates from the call below.
            state.warn(
                f"high-precision model {self._extractor_model} is not available to this key ({exc}); "
                f"fell back to {self._standard_model}"
            )
            draft = None
        if draft is not None:
            state.extraction_model = self._extractor_model
            return draft
        state.extraction_model = self._standard_model
        self._reporter.fallback(
            state.domain, f"high-precision extraction failed; falling back to {self._standard_model}"
        )
        return await self._extractor.extract(
            state, tracker, model=self._standard_model, effort=settings.extractor_effort, deadline=deadline
        )

    async def _bounded_optional(
        self, step: Coroutine[Any, Any, None], state: ResearchState, deadline: float, label: str
    ) -> None:
        """Run an optional search step only with enough budget left, and abandon it before the repair reserve."""
        left = deadline - time.monotonic()
        if self._search is None:
            step.close()
            return
        if left < _MIN_OPTIONAL_SEARCH_S:
            step.close()
            state.warn(f"{label} skipped: only {max(0, int(left))}s of the extraction budget left")
            return
        try:
            await asyncio.wait_for(step, timeout=left - _REPAIR_RESERVE_S)
        except TimeoutError:
            state.warn(f"{label} abandoned after {int(left - _REPAIR_RESERVE_S)}s to keep the extracted draft")

    async def _run_searches(
        self, state: ResearchState, tracker: CostTracker, queries: list[str], purpose: str
    ) -> list[SearchResponse]:
        """Run ``queries`` in parallel outside the navigator's budget, costing and recording each one."""
        assert self._search is not None
        responses = await asyncio.gather(*(self._search.search(query) for query in queries))
        for query, response in zip(queries, responses, strict=True):
            tracker.record_search()
            state.searches.append(SearchRecord(query, purpose, response.provider, response.hits, response.error))
            if not response.ok:
                state.warn(f"{purpose.replace('_', ' ')} search failed for {query!r}: {response.error}")
        return list(responses)

    async def _pre_extraction_search(self, state: ResearchState, tracker: CostTracker) -> None:
        """One ``<company> founders CEO`` search before extraction when leadership names are thin or abbreviated.

        The extractor can only name people the dossier spells out. When fewer than two full names of leaders
        are in the evidence (on-site LinkedIn links, or company-affiliated LinkedIn results), or a LinkedIn
        result shows a leader only as "First L.", an unquoted query lets a press, accelerator or company page
        spell the full name out before the extractor runs.
        """
        if self._search is None or self._settings.leader_confirmation_searches <= 0:
            return
        brand = brand_label(state.domain).replace("-", " ")
        terms = company_terms(brand, state.domain)
        index = EvidenceIndex.build(state)
        # Distinct leader profiles with a full name, keyed by profile URL so one person seen on-site and in
        # search counts once.
        full_names: set[str] = set()
        abbreviated = False
        for page in state.html_pages:
            if page.harvest is not None:
                full_names.update(evidence_key(link.url) or link.url for link in page.harvest.linkedin_profiles)
        for hit in state.search_hits:
            if "linkedin.com/in/" not in hit.url.lower():
                continue
            name = profile_title_name(hit.title)
            if name is None or index.find_text(name, search_terms=terms) is None:
                continue  # not a person's title, or a namesake at another company
            if is_abbreviated_name(name):
                abbreviated = True
            else:
                full_names.add(evidence_key(hit.url) or hit.url)
        if len(full_names) >= 2 and not abbreviated:
            return
        query = f"{brand} founders CEO"
        if any(" ".join(record.query.lower().split()) == query.lower() for record in state.searches):
            return
        self._reporter.info(state.domain, f"leadership names thin or abbreviated: searching {query!r}")
        await self._run_searches(state, tracker, [query], "leader_confirmation")

    async def _confirm_leader_searches(
        self, state: ResearchState, tracker: CostTracker, draft: LeadExtractionDraft
    ) -> None:
        """Bounded non-LinkedIn searches so a leader whose surname the evidence only abbreviates can be confirmed.

        A LinkedIn title often shortens the surname ("Jordan D. - Founder, CEO @ Vapi") while the slug spells
        it out (``jordandearsley``), so the verifier rightly drops "Jordan Dearsley". A drafted leader counts
        as unconfirmed when the full name is not in company-affiliated evidence, or when the name itself is
        abbreviated ("Jordan D."). When an unconfirmed leader's first name, or a LinkedIn profile that fits
        them, is in affiliated evidence, ``"<name>" <company>`` runs (and, if it finds nothing, once more
        unquoted); when fewer than two leaders are confirmed, ``<company> founders CEO`` runs too. At most
        ``leader_confirmation_searches`` first-round queries. Nothing is accepted here: the verifier still
        needs the full name verbatim in evidence that mentions the company.
        """
        limit = self._settings.leader_confirmation_searches
        if self._search is None or limit <= 0 or not draft.key_leadership:
            return
        company = " ".join(draft.company_name.split()) or state.domain
        terms = company_terms(company, state.domain)
        index = EvidenceIndex.build(state)
        drafted = (" ".join(leader.name.split()) for leader in draft.key_leadership)
        names = [name for name in dict.fromkeys(drafted) if name]
        confirmed = [
            name
            for name in names
            if not is_abbreviated_name(name) and index.find_text(name, search_terms=terms) is not None
        ]
        missing = [name for name in names if name not in confirmed]
        profiles = index.linkedin_profile_keys()
        candidates = [
            f'"{name}" {company}'
            for name in missing
            if len(name.split()) > 1
            and not is_abbreviated_name(name)
            and (
                index.find_text(name.split()[0], search_terms=terms) is not None
                or any(index.linkedin_belongs_to(f"https://{key}", name, search_terms=terms) for key in profiles)
            )
        ]
        if len(confirmed) < 2:
            candidates.append(f"{company} founders CEO")
        done = {" ".join(record.query.lower().split()) for record in state.searches}
        queries = [query for query in candidates if " ".join(query.lower().split()) not in done][:limit]
        if not queries:
            return
        self._reporter.info(state.domain, f"leader confirmation: {len(queries)} search(es) for unconfirmed names")
        responses = await self._run_searches(state, tracker, queries, "leader_confirmation")
        # A quoted full name is strict; when it matches nothing, try the same words once without quotes.
        retries = [
            query.replace('"', "")
            for query, response in zip(queries, responses, strict=True)
            if query.startswith('"') and not response.hits
        ]
        done = {" ".join(record.query.lower().split()) for record in state.searches}
        retries = [query for query in retries if " ".join(query.lower().split()) not in done]
        if retries:
            await self._run_searches(state, tracker, retries, "leader_confirmation")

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
        await self._run_searches(state, tracker, queries, "linkedin_backfill")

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
            models=self._models_used(state),
            cost_by_stage_usd=tracker.cost_by_stage(),
            late_calls=tracker.late_recorded,
            abandoned_calls=tracker.abandoned_calls,
        )
        return EnrichedDomainReport(
            status=status, lead=lead, optimization_metrics=state.optimization_metrics(), telemetry=telemetry
        )

    def _models_used(self, state: ResearchState) -> dict[str, str]:
        """The configured models, with ``extractor`` set to the one whose draft was used after a fallback."""
        models = self.models
        if state.extraction_model and state.extraction_model != models["extractor"]:
            models["high_precision_attempted"] = models["extractor"]
            models["extractor"] = state.extraction_model
        return models

    def _failed_report(self, domain: str, reason: str, duration: float) -> EnrichedDomainReport:
        return EnrichedDomainReport(
            status="failed",
            lead=empty_lead(domain, reason),
            optimization_metrics=TokenOptimizationMetrics(token_estimator=self._estimator.name),
            telemetry=DomainTelemetry(
                duration_seconds=round(duration, 2), errors_or_warnings=[reason], models=self.models
            ),
        )
