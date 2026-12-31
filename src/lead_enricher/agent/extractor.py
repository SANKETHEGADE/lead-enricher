"""Final synthesis: turn the collected evidence into a schema-validated draft record."""

from __future__ import annotations

import time

from lead_enricher.agent.llm import LLMClient, structured_call
from lead_enricher.agent.state import ResearchState
from lead_enricher.config import EffortLevel, Settings
from lead_enricher.evidence import compact_llms_txt, render_page_block, render_search_block
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.prompts import EXTRACTOR_SYSTEM, REPAIR_SYSTEM, wrap_untrusted
from lead_enricher.schemas import LeadExtractionDraft, OverviewRepair

_MIN_PAGE_BUDGET = 400
# Once real pages were read, llms.txt (often a long docs index) is a supporting source, not the main one.
_LLMS_TXT_DOSSIER_TOKENS = 800
_MAX_ATTEMPTS = 2
# A retry needs a realistic chance of finishing inside the extraction budget.
_MIN_RETRY_S = 10.0


def allocate_page_budgets(page_tokens: list[int], per_page: int, total: int) -> list[int]:
    """Give each page ``min(its size, per_page)`` tokens, scaled down proportionally to fit ``total``.

    When that leaves part of ``total`` unused, the spare is shared out (water-filled) among the pages that
    are larger than ``per_page``. When scaling down, the floor of ``_MIN_PAGE_BUDGET`` keeps every page
    readable but never exceeds a page's own size.
    """
    wanted = [min(tokens, per_page) for tokens in page_tokens]
    needed = sum(wanted)
    if needed == 0:
        return wanted
    if needed <= total:
        budgets = list(wanted)
        spare = total - needed
        while spare > 0:
            hungry = [index for index, tokens in enumerate(page_tokens) if tokens > budgets[index]]
            if not hungry:
                break
            share = max(1, spare // len(hungry))
            for index in hungry:
                grant = min(share, page_tokens[index] - budgets[index], spare)
                budgets[index] += grant
                spare -= grant
                if spare <= 0:
                    break
        return budgets
    scale = total / needed
    return [min(tokens, max(_MIN_PAGE_BUDGET, int(tokens * scale))) for tokens in wanted]


def build_dossier(state: ResearchState, settings: Settings) -> str:
    """Assemble the extractor's single user message. All scraped text sits inside untrusted wrappers."""
    blocked = [failure.url for failure in state.blocked_failures]
    other_failures = [failure for failure in state.failures if failure.status != "blocked"]
    lines = [
        f"Target domain: {state.domain}",
        f"Crawl outcome: {len(state.html_pages)} on-site page(s) read, {len(blocked)} blocked, "
        f"{len(other_failures)} unavailable, {len(state.searches)} external search(es) run.",
    ]
    if blocked:
        lines.append(f"Blocked by bot protection (no content available): {', '.join(blocked[:6])}")
    if state.conclusion is not None:
        note = state.conclusion.summary
        if state.conclusion.unresolved_gaps:
            note += f"\nUnresolved gaps: {'; '.join(state.conclusion.unresolved_gaps)}"
        lines.append("Navigator's closing note (model-written from the evidence below; not itself evidence):")
        lines.append(wrap_untrusted(note, source_type="navigator_note"))

    lines.append("")
    lines.append("== On-site evidence ==")
    if state.pages:
        # With two or more real pages, llms.txt is trimmed so it never starves /pricing or /about of budget.
        # The full text stays in the state, so the verifier still grounds facts against all of it.
        compact_llms = len(state.html_pages) >= 2 and not state.site_blocked
        texts = [
            compact_llms_txt(page.markdown, state.estimator, _LLMS_TXT_DOSSIER_TOKENS)
            if compact_llms and page.kind == "llms_txt"
            else None
            for page in state.pages
        ]
        budgets = allocate_page_budgets(
            [
                state.estimator.count(text) if text is not None else page.metrics.clean_tokens_est
                for page, text in zip(state.pages, texts, strict=True)
            ],
            settings.extractor_page_token_budget,
            settings.extractor_total_token_budget,
        )
        seen: set[str] = set()
        for page, text, budget in zip(state.pages, texts, budgets, strict=True):
            lines.append(render_page_block(page, budget, state.estimator, seen=seen, markdown=text))
    else:
        lines.append("(none - no page of the company's site could be read)")

    lines.append("")
    lines.append("== External search evidence ==")
    records = [record for record in state.searches if record.hits]
    if records:
        lines.extend(render_search_block(record) for record in records)
    else:
        lines.append("(none)")

    lines.append("")
    lines.append(f"Write the record for {state.domain} from this dossier.")
    return "\n".join(lines)


class Extractor:
    def __init__(self, client: LLMClient, settings: Settings, reporter: RunReporter) -> None:
        self._client = client
        self._settings = settings
        self._reporter = reporter

    async def extract(
        self,
        state: ResearchState,
        tracker: CostTracker,
        *,
        model: str,
        effort: EffortLevel,
        deadline: float | None = None,
        attempts: int = _MAX_ATTEMPTS,
        failure_note: str = "extraction failed",
    ) -> LeadExtractionDraft | None:
        """Run the extraction, retrying once on a recoverable failure. Returns ``None`` if it cannot succeed.

        With a ``deadline`` (``time.monotonic()`` seconds) every attempt is bounded by the time left, and a
        retry is only made when at least ``_MIN_RETRY_S`` remain. A failure is logged as ``failure_note``.
        """
        dossier = build_dossier(state, self._settings)
        failure = "not attempted"
        for attempt in range(1, attempts + 1):
            within_s: float | None = None
            if deadline is not None:
                within_s = deadline - time.monotonic()
                if attempt > 1 and within_s < _MIN_RETRY_S:
                    failure += f" (no retry: {max(0, int(within_s))}s of the extraction budget left)"
                    break
                within_s = max(1.0, within_s)
            result = await structured_call(
                self._client,
                model=model,
                system_prompt=EXTRACTOR_SYSTEM,
                user_content=dossier,
                schema=LeadExtractionDraft,
                max_tokens=self._settings.extractor_max_tokens,
                effort=effort,
                stage="extractor",
                tracker=tracker,
                within_s=within_s,
            )
            if result.value is not None:
                return result.value
            failure = result.failure or "unknown failure"
            if not result.retryable or attempt == attempts:
                break
            self._reporter.fallback(state.domain, f"extraction attempt {attempt} failed ({failure}); retrying once")
        state.warn(f"{failure_note}: {failure}")
        return None

    async def repair_overview(
        self,
        overview: str,
        sentence_count: int,
        tracker: CostTracker,
        *,
        model: str,
        effort: EffortLevel,
        word_count: int | None = None,
        max_words: int | None = None,
        within_s: float | None = None,
    ) -> str | None:
        """One bounded repair call for an overview that is not exactly two sentences, or is too long.

        A mechanical rewrite, so it runs with minimal thinking; ``within_s`` bounds it.
        """
        problems = [f"The overview below has {sentence_count} sentence(s); it must have exactly 2."]
        if word_count is not None and max_words is not None and word_count > max_words:
            problems.append(f"It has {word_count} words; it must have at most {max_words}.")
        request = (
            f"{' '.join(problems)}\n"
            f"{wrap_untrusted(overview, source_type='draft_overview')}\n"
            "Return the corrected overview."
        )
        result = await structured_call(
            self._client,
            model=model,
            system_prompt=REPAIR_SYSTEM,
            user_content=request,
            schema=OverviewRepair,
            max_tokens=min(self._settings.extractor_max_tokens, 4_096),
            effort=effort,
            stage="repair",
            tracker=tracker,
            within_s=within_s,
            minimal_thinking=True,
        )
        if result.value is None:
            return None
        return " ".join(result.value.company_overview.split()) or None
