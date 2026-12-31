"""Renders collected evidence into the text blocks the model (Claude or Gemini) reads.

The same renderers serve both consumers: the navigator gets a small per-page budget (it only needs enough to
choose the next action) and the extractor gets a larger one (it writes the record). Every block is wrapped
in ``<untrusted_web_content>`` by :func:`lead_enricher.prompts.wrap_untrusted`.
"""

from __future__ import annotations

import json
import re
from typing import Final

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
# The name at the start of a result title, up to the first separator: "Jordan D. - Founder, CEO @ Vapi".
_TITLE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^\s*([^-|·–—,@(]+?)\s*(?:[-|·–—,@(]|$)")
_INITIAL_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]\.?")
# llms.txt list items that only point into the docs ("- [Webhooks](https://x.com/docs/webhooks): ...").
_DOCS_LINK_LINE_RE: Final[re.Pattern[str]] = re.compile(r"^\s*[-*]\s*\[[^\]]*\]\([^)]*/docs?/[^)]*\)", re.IGNORECASE)


def is_abbreviated_name(name: str) -> bool:
    """A multi-word name whose first or last word is just an initial: "Jordan D.", "A. Smith"."""
    tokens = name.split()
    return len(tokens) >= 2 and any(_INITIAL_RE.fullmatch(token) for token in (tokens[0], tokens[-1]))


def profile_title_name(title: str) -> str | None:
    """The person's name at the start of a LinkedIn profile result title, or ``None`` if it doesn't open one."""
    match = _TITLE_NAME_RE.match(title)
    if match is None:
        return None
    tokens = match.group(1).split()
    if not 2 <= len(tokens) <= 4 or not all(token[:1].isupper() for token in tokens):
        return None
    return " ".join(tokens)


def compact_llms_txt(text: str, estimator: TokenEstimator, max_tokens: int) -> str:
    """``llms.txt`` without pure documentation link dumps, fitted to ``max_tokens`` (most relevant sections first)."""
    kept = "\n".join(line for line in text.splitlines() if not _DOCS_LINK_LINE_RE.match(line))
    return fit_to_token_budget(kept, max_tokens, estimator).text


def llms_txt_preamble(text: str, estimator: TokenEstimator, max_tokens: int = 350) -> str:
    """The opening of ``llms.txt`` (title and summary, before the link lists) for the navigator to read."""
    lines: list[str] = []
    for line in text.splitlines():
        if _DOCS_LINK_LINE_RE.match(line) or (lines and line.lstrip().startswith(("- [", "* ["))):
            break
        lines.append(line.rstrip())
    preamble = "\n".join(lines).strip()
    while preamble and estimator.count(preamble) > max_tokens:
        preamble = preamble[: int(len(preamble) * 0.85)].rsplit(" ", 1)[0]
    return preamble


def render_harvest(harvest: PageHarvest, seen: set[str] | None = None) -> list[str]:
    """Pass-1 findings as compact ``key: value`` lines (only the non-empty ones).

    With ``seen`` (shared across the pages of one dossier), e-mails, phones, social links, the footer and
    JSON-LD already rendered for an earlier page are left out, so the first page keeps the provenance and
    site-wide chrome is not repeated on every page.
    """

    def fresh(kind: str, items: list[str]) -> list[str]:
        if seen is None:
            return items
        new = [item for item in items if f"{kind}:{item}" not in seen]
        seen.update(f"{kind}:{item}" for item in new)
        return new

    lines: list[str] = []
    if harvest.title:
        lines.append(f"title: {harvest.title}")
    description = harvest.meta_description or harvest.og_description
    if description:
        lines.append(f"description: {description}")
    emails = fresh(
        "email",
        [f"{entry.email} ({entry.origin}{'/' + entry.zone if entry.zone else ''})" for entry in harvest.emails[:15]],
    )
    if emails:
        lines.append(f"emails_found: {', '.join(emails)}")
    phones = fresh("phone", list(harvest.phones[:6]))
    if phones:
        lines.append(f"phones_found: {', '.join(phones)}")
    if harvest.linkedin_profiles:
        lines.append("linkedin_profiles_found:")
        for link in harvest.linkedin_profiles[:20]:
            context = f' - context: "{link.context}"' if link.context else ""
            lines.append(f"- {link.url}{context}")
    socials = fresh(
        "social",
        [
            f"{_SOCIAL_LABELS.get(link.platform, link.platform)}: {link.url} ({link.zone})"
            for link in harvest.social_links[:12]
        ],
    )
    if socials:
        lines.append(f"social_links_found: {', '.join(socials)}")
    if harvest.contact_form:
        lines.append(f"contact_form_on_page: yes ({harvest.contact_form})")
    forms = fresh("form", [f"{link.url}{' - ' + link.text if link.text else ''}" for link in harvest.form_links[:6]])
    if forms:
        lines.append(f"form_and_booking_links: {', '.join(forms)}")
    if harvest.careers_links:
        lines.append(f"careers_links: {', '.join(link.url for link in harvest.careers_links[:4])}")
    footer = fresh("footer", list(harvest.footer_snippets[:5]))
    if footer:
        lines.append(f"footer_legal_hq: {' | '.join(footer)}")
    if harvest.json_ld:
        blob = json.dumps(harvest.json_ld, ensure_ascii=False, separators=(",", ":"), sort_keys=True)[:1800]
        if fresh("json_ld", [blob]):
            lines.append(f"json_ld: {blob}")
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
    seen: set[str] | None = None,
    markdown: str | None = None,
) -> str:
    """One fetched page as an untrusted block: harvest lines, optional follow-up links, budgeted content.

    ``seen`` de-duplicates harvest items across the pages of one dossier; ``markdown`` replaces the stored
    page text (a compacted ``llms.txt``).
    """
    lines: list[str] = []
    if page.harvest is not None:
        lines.extend(render_harvest(page.harvest, seen))
        if visited_keys is not None:
            followups = render_followup_links(page.harvest, visited_keys)
            if followups:
                lines.append("unvisited_internal_links:")
                lines.extend(followups)
    fitted = fit_to_token_budget(page.markdown if markdown is None else markdown, budget_tokens, estimator)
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
