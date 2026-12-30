"""Renders collected evidence into the text blocks the model (Claude or Gemini) reads.

The same renderers serve both consumers: the navigator gets a small per-page budget (it only needs enough to
choose the next action) and the extractor gets a larger one (it writes the record). Every block is wrapped
in ``<untrusted_web_content>`` by :func:`lead_enricher.prompts.wrap_untrusted`.
"""

from __future__ import annotations

import json

from lead_enricher.agent.state import PageRecord, SearchRecord
from lead_enricher.prompts import wrap_untrusted
from lead_enricher.scraper.cleaner import (
    PageHarvest,
    TokenEstimator,
    fit_to_token_budget,
    format_compression,
)
from lead_enricher.scraper.discovery import classify_path
from lead_enricher.scraper.urls import canonical_key

_SOCIAL_LABELS = {"linkedin_company": "linkedin"}


def render_harvest(harvest: PageHarvest) -> list[str]:
    """Pass-1 findings as compact ``key: value`` lines (only the non-empty ones)."""
    lines: list[str] = []
    if harvest.title:
        lines.append(f"title: {harvest.title}")
    description = harvest.meta_description or harvest.og_description
    if description:
        lines.append(f"description: {description}")
    if harvest.emails:
        rendered = ", ".join(
            f"{entry.email} ({entry.origin}{'/' + entry.zone if entry.zone else ''})" for entry in harvest.emails[:15]
        )
        lines.append(f"emails_found: {rendered}")
    if harvest.phones:
        lines.append(f"phones_found: {', '.join(harvest.phones[:6])}")
    if harvest.linkedin_profiles:
        lines.append("linkedin_profiles_found:")
        for link in harvest.linkedin_profiles[:20]:
            context = f' - context: "{link.context}"' if link.context else ""
            lines.append(f"- {link.url}{context}")
    if harvest.social_links:
        rendered = ", ".join(
            f"{_SOCIAL_LABELS.get(link.platform, link.platform)}: {link.url} ({link.zone})"
            for link in harvest.social_links[:12]
        )
        lines.append(f"social_links_found: {rendered}")
    if harvest.contact_form:
        lines.append(f"contact_form_on_page: yes ({harvest.contact_form})")
    if harvest.careers_links:
        lines.append(f"careers_links: {', '.join(link.url for link in harvest.careers_links[:4])}")
    if harvest.footer_snippets:
        lines.append(f"footer_legal_hq: {' | '.join(harvest.footer_snippets[:5])}")
    if harvest.json_ld:
        blob = json.dumps(harvest.json_ld, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        lines.append(f"json_ld: {blob[:1800]}")
    return lines


def render_followup_links(harvest: PageHarvest, visited_keys: set[str], limit: int = 12) -> list[str]:
    """Typed internal links from this page that have not been visited yet, best first."""
    scored: list[tuple[float, str]] = []
    for link in harvest.internal_links:
        page_type, score = classify_path(link.url)
        if page_type == "other" or canonical_key(link.url) in visited_keys:
            continue
        label = f" - {link.text}" if link.text else ""
        scored.append((score, f"- [{page_type}/{link.zone}] {link.url}{label}"))
    scored.sort(key=lambda item: -item[0])
    return [line for _, line in scored[:limit]]


def render_page_block(
    page: PageRecord,
    budget_tokens: int,
    estimator: TokenEstimator,
    *,
    visited_keys: set[str] | None = None,
) -> str:
    """One fetched page as an untrusted block: harvest lines, optional follow-up links, budgeted content."""
    lines: list[str] = []
    if page.harvest is not None:
        lines.extend(render_harvest(page.harvest))
        if visited_keys is not None:
            followups = render_followup_links(page.harvest, visited_keys)
            if followups:
                lines.append("unvisited_internal_links:")
                lines.extend(followups)
    fitted = fit_to_token_budget(page.markdown, budget_tokens, estimator)
    header = "content:"
    if fitted.truncated:
        header = f"content (kept {fitted.kept_sections} of {fitted.total_sections} sections to fit the budget):"
    lines.append(header)
    lines.append(fitted.text or "(no readable text content)")
    source_type = "on_site"
    return wrap_untrusted("\n".join(lines), source_type=source_type, kind=page.kind, url=page.url)


def render_page_observation(
    page: PageRecord, budget_tokens: int, estimator: TokenEstimator, visited_keys: set[str]
) -> str:
    """Tool-result text for a successful fetch: trusted status header + the untrusted page block."""
    metrics = page.metrics
    header = [
        f"status: ok | http {page.http_status or 'n/a'} | fetched via {page.fetch_method}",
        f"url: {page.url}",
        f"compression: {format_compression(metrics.raw_html_bytes, metrics.clean_markdown_chars)} "
        f"(~{metrics.raw_tokens_est:,} -> ~{metrics.clean_tokens_est:,} tokens)",
    ]
    block = render_page_block(page, budget_tokens, estimator, visited_keys=visited_keys)
    return "\n".join(header) + "\n" + block


def render_search_block(record: SearchRecord) -> str:
    """Search hits as an untrusted block; every hit carries its own source URL."""
    if not record.hits:
        return wrap_untrusted(
            "(no results)",
            source_type="external_search",
            provider=record.provider or "none",
            query=record.query,
        )
    lines: list[str] = []
    for index, hit in enumerate(record.hits, start=1):
        lines.append(f"{index}. {hit.title or '(untitled)'}")
        lines.append(f"   url: {hit.url}")
        if hit.snippet:
            lines.append(f"   snippet: {hit.snippet}")
    return wrap_untrusted(
        "\n".join(lines),
        source_type="external_search",
        provider=record.provider or "unknown",
        query=record.query,
    )
