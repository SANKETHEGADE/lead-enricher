"""Cheap candidate triage with the small model.

``discover_site_map`` can surface dozens of URLs. Rather than paying navigator-model tokens to read them
all, a single low-effort triage-model call picks and labels the handful worth visiting. Triage is an optimisation,
never a dependency: any failure returns ``None`` and the caller keeps the deterministic heuristic ranking.
"""

from __future__ import annotations

from lead_enricher.agent.llm import LLMClient, structured_call
from lead_enricher.config import Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.observability.cost_tracker import CostTracker
from lead_enricher.prompts import TRIAGE_SYSTEM, wrap_untrusted
from lead_enricher.schemas import TriageResult
from lead_enricher.scraper.discovery import Candidate
from lead_enricher.scraper.urls import canonical_key

_PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}


def render_triage_request(domain: str, candidates: list[Candidate]) -> str:
    listing = "\n".join(
        f"{index}. {candidate.url} | label={candidate.label or '-'} | heuristic_type={candidate.page_type} | "
        f"seen_in={'+'.join(candidate.sources)}"
        for index, candidate in enumerate(candidates, start=1)
    )
    return (
        f"Company domain: {domain}\n"
        f"Candidate URLs ({len(candidates)}):\n"
        f"{wrap_untrusted(listing, source_type='on_site_links')}\n"
        "Return the URLs worth visiting."
    )


def apply_triage(result: TriageResult, candidates: list[Candidate]) -> list[Candidate]:
    """Map the model's picks back onto known candidates. URLs it invented are ignored, not trusted."""
    by_key = {candidate.key: candidate for candidate in candidates}
    selected: dict[str, Candidate] = {}
    for position, pick in enumerate(result.candidates):
        try:
            key = canonical_key(pick.url)
        except ValueError:
            continue
        known = by_key.get(key)
        if known is None or key in selected:
            continue
        selected[key] = Candidate(
            url=known.url,
            page_type=pick.page_type,
            score=known.score - position * 0.01,
            sources=list(known.sources),
            label=known.label,
            priority=pick.priority,
            reason=" ".join(pick.reason.split())[:120],
        )
    return sorted(selected.values(), key=lambda item: (_PRIORITY_RANK[item.priority], -item.score))


async def triage_candidates(
    client: LLMClient,
    settings: Settings,
    tracker: CostTracker,
    reporter: RunReporter,
    domain: str,
    candidates: list[Candidate],
) -> list[Candidate] | None:
    result = await structured_call(
        client,
        model=settings.effective_model("triage"),
        system_prompt=TRIAGE_SYSTEM,
        user_content=render_triage_request(domain, candidates),
        schema=TriageResult,
        max_tokens=settings.triage_max_tokens,
        effort=settings.triage_effort,
        stage="triage",
        tracker=tracker,
    )
    if result.value is None:
        reporter.fallback(domain, f"triage skipped ({result.failure}); using heuristic ranking")
        return None
    ranked = apply_triage(result.value, candidates)
    return ranked or None
