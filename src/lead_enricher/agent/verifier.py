"""Deterministic anti-hallucination guardrails applied to every extracted record.

Nothing here calls a model except the single optional overview-repair callback. The verifier:

1. builds a verbatim :class:`EvidenceIndex` from every fetched page and every search hit for the domain;
2. strips any e-mail, phone, social URL, contact-form URL or LinkedIn URL that is not in that index, drops
   leaders whose names never appear in the evidence (or appear only in search results that never mention
   the company), and logs each removal;
3. accepts a LinkedIn URL for a person only when the profile slug carries their surname (or their first
   name, with the surname in the link context), or an on-site link names them in full - and backfills a
   missing profile from the evidence when exactly one candidate qualifies;
4. recomputes provenance (``on_site`` vs ``external_search``) from where the evidence actually is;
5. enforces the exactly-two-sentence overview and checks its word cap (abbreviation-aware counter, at most
   one repair call; an overview that still is not two sentences is left empty rather than published out of
   contract, and one still over the cap is published with a warning) and flags figures in the prose that
   never occur in the evidence;
6. caps ``data_confidence_score`` with deterministic ceilings for blocked, sparse, truncated or
   incomplete evidence.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Final

from lead_enricher.agent.state import ResearchState
from lead_enricher.observability.console import RunReporter
from lead_enricher.prompts import RETIRED_PROMPT_EXAMPLES
from lead_enricher.schemas import (
    ContactPoints,
    EmailCategory,
    EmailEntry,
    LeaderProfile,
    LeadExtractionDraft,
    LeadExtractionResult,
    SourceCitation,
    SourceType,
)
from lead_enricher.scraper.cleaner import is_form_provider_url
from lead_enricher.scraper.extractors import (
    classify_social,
    evidence_key,
    extract_emails,
    extract_phones,
    extract_urls,
    fold_text,
    is_social_host,
    phone_digits,
)
from lead_enricher.scraper.urls import DomainScope, brand_label, canonicalize_url
from lead_enricher.text import count_sentences, count_words, extract_quantities, split_sentences

# (overview, sentence_count, word_count) -> repaired overview, or None when the repair call failed.
RepairFn = Callable[[str, int, int], Awaitable[str | None]]

_MAX_LEADERS: Final[int] = 8
_NAME_PART_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")
_NAME_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z'-]*")
_NAME_NOISE: Final[frozenset[str]] = frozenset(
    {"dr", "mr", "mrs", "ms", "prof", "sir", "jr", "sr", "ii", "iii", "iv", "phd", "md", "mba"}
)
_SMALL_QUANTITY: Final[float] = 10.0  # "2 products", "SOC 2", "24/7": too common to be worth checking

_EMAIL_TOKEN_CATEGORIES: Final[dict[str, EmailCategory]] = {
    **dict.fromkeys(("sales", "enterprise", "demo", "demos", "bizdev", "revenue", "deals", "quote", "quotes"), "sales"),
    **dict.fromkeys(
        ("support", "help", "helpdesk", "care", "success", "customers", "customer", "service", "servicedesk"),
        "support",
    ),
    **dict.fromkeys(
        ("security", "abuse", "vuln", "vulnerability", "psirt", "trust", "bugbounty", "disclosure", "cert"), "security"
    ),
    **dict.fromkeys(("press", "media", "pr", "comms", "news", "newsroom"), "press"),
    **dict.fromkeys(("legal", "compliance", "dmca", "copyright", "counsel"), "legal"),
    **dict.fromkeys(("privacy", "dpo", "gdpr", "dataprotection"), "privacy"),
    **dict.fromkeys(
        ("careers", "career", "jobs", "recruit", "recruiting", "recruitment", "talent", "hiring", "hr"), "careers"
    ),
    **dict.fromkeys(
        ("partners", "partner", "partnerships", "alliances", "affiliates", "affiliate", "integrations"), "partnerships"
    ),
    **dict.fromkeys(("billing", "invoices", "invoice", "accounts", "finance", "payments", "payment", "ar"), "billing"),
    **dict.fromkeys(
        (
            "info", "hello", "hi", "hey", "contact", "team", "office", "general", "mail", "ask", "founders",
            "enquiries", "enquiry", "inquiries", "inquiry",
        ),
        "general",
    ),
    **dict.fromkeys(
        ("events", "event", "community", "marketing", "devrel", "developers", "noreply", "no-reply"), "other"
    ),
}  # fmt: skip
# Longest stems first so "careersteam" is careers, not support via "care".
_EMAIL_STEMS: Final[tuple[str, ...]] = tuple(
    sorted((key for key in _EMAIL_TOKEN_CATEGORIES if len(key) >= 4), key=len, reverse=True)
)
_EMAIL_IGNORED_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "us", "uk", "eu", "de", "fr", "es", "it", "nl", "jp", "in", "au", "ca", "br", "sg", "emea", "apac",
        "latam", "amer", "na", "global", "intl", "dach", "anz", "the",
    }
)  # fmt: skip
_SOCIAL_PLATFORM_NAMES: Final[dict[str, str]] = {"linkedin_company": "linkedin"}
_KNOWN_FIELD_PREFIXES: Final[tuple[str, ...]] = (
    "company_overview",
    "target_audience_icp",
    "icp_segments",
    "contact_points",
    "key_leadership",
    "emails",
    "contact_form",
    "social",
    "phones",
    "linkedin",
    "leadership",
)
# Free-form names the model uses for fields the structural checks already decide ("ICP", "founder LinkedIn").
_STRUCTURAL_FIELD_RE: Final[re.Pattern[str]] = re.compile(
    r"e-?mail|linkedin|\bicp\b|ideal customer|customer profile|target (?:audience|market|customer)|overview|"
    r"company description|\bsegments?\b|contact (?:form|page)|social|leader|\bfounders?\b|\bexecutives?\b"
)
_PHONE_FIELD_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:tele)?phones?\b")
# A draft source cited for these entity fields only must still back one of the verified entities.
_LEADERSHIP_USE_RE: Final[re.Pattern[str]] = re.compile(
    r"leader|founder|executive|\bceo\b|\bcto\b|linkedin.?(?:url|profile)"
)
_EMAIL_USE_RE: Final[re.Pattern[str]] = re.compile(r"e-?mail")
_YEAR_RE: Final[re.Pattern[str]] = re.compile(r"(?:19|20)\d\d")


# --------------------------------------------------------------------------------------
# Evidence index
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Found:
    source_type: SourceType
    source_url: str
    original: str = ""


@dataclass(slots=True)
class EvidenceIndex:
    """Everything that was actually fetched or returned by search, keyed for exact lookup."""

    on_site_emails: dict[str, str] = field(default_factory=dict)
    search_emails: dict[str, str] = field(default_factory=dict)
    on_site_urls: dict[str, tuple[str, str]] = field(default_factory=dict)
    search_urls: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Phone digits -> (the number as the evidence writes it, source url).
    on_site_phones: dict[str, tuple[str, str]] = field(default_factory=dict)
    search_phones: dict[str, tuple[str, str]] = field(default_factory=dict)
    on_site_texts: list[tuple[str, str]] = field(default_factory=list)
    search_texts: list[tuple[str, str]] = field(default_factory=list)
    page_urls: dict[str, tuple[str, str]] = field(default_factory=dict)
    hit_urls: dict[str, tuple[str, str]] = field(default_factory=dict)
    # LinkedIn profile key -> folded text around each sighting (card context, or the whole search hit).
    link_contexts: dict[str, list[tuple[SourceType, str]]] = field(default_factory=dict)
    # LinkedIn profile key -> folded anchor text / aria-label of on-site links ("jane roe on linkedin").
    link_anchors: dict[str, list[str]] = field(default_factory=dict)
    # E-mail address / URL evidence key / phone digits -> (hit url, folded hit text) of each search hit the
    # value appears in: affiliation checks, and the hit a search-only contact is then attributed to.
    search_email_hits: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    search_url_hits: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    search_phone_hits: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    # Every figure in the evidence (see text.extract_quantities), for checking numbers in generated prose.
    quantities: set[float] = field(default_factory=set)

    @classmethod
    def build(cls, state: ResearchState) -> EvidenceIndex:
        index = cls()
        for page in state.pages:
            for url in (page.url, page.requested_url):
                key = evidence_key(url)
                if key:
                    index.page_urls.setdefault(key, (page.url, page.title))
            text_parts = [page.markdown]
            if page.harvest is not None:
                harvest = page.harvest
                text_parts.append(harvest.visible_text)
                if harvest.json_ld:
                    text_parts.append(json.dumps(harvest.json_ld, ensure_ascii=False))
                for address in harvest.email_addresses():
                    index.on_site_emails.setdefault(address, page.url)
                for key, original in harvest.url_index.items():
                    index.on_site_urls.setdefault(key, (original, page.url))
                for number in [*harvest.phones, *extract_phones(harvest.visible_text)]:
                    index._add_phone(index.on_site_phones, number, page.url)
                for link in harvest.linkedin_profiles:
                    key = evidence_key(link.url)
                    if key:
                        context = fold_text(f"{link.text} {link.context}")
                        index.link_contexts.setdefault(key, []).append(("on_site", context))
                        if link.text.strip():
                            index.link_anchors.setdefault(key, []).append(fold_text(link.text))
            else:
                for number in extract_phones(page.markdown):
                    index._add_phone(index.on_site_phones, number, page.url)
            for address in extract_emails(page.markdown):
                index.on_site_emails.setdefault(address, page.url)
            for url in extract_urls(page.markdown):
                key = evidence_key(url)
                if key:
                    index.on_site_urls.setdefault(key, (url, page.url))
            index.on_site_texts.append((page.url, fold_text(" ".join(text_parts))))

        for record in state.searches:
            for hit in record.hits:
                blob = f"{hit.title} {hit.url} {hit.snippet}"
                folded = fold_text(blob)
                hit_key = evidence_key(hit.url)
                sighting = (hit.url, folded)
                if hit_key:
                    index.hit_urls.setdefault(hit_key, (hit.url, hit.title))
                    index.search_urls.setdefault(hit_key, (hit.url, hit.url))
                    _append_once(index.search_url_hits, hit_key, sighting)
                for url in extract_urls(blob):
                    key = evidence_key(url)
                    if key:
                        index.search_urls.setdefault(key, (url, hit.url))
                        _append_once(index.search_url_hits, key, sighting)
                        if classify_social(url) == "linkedin_profile":
                            index.link_contexts.setdefault(key, []).append(("external_search", folded))
                for address in extract_emails(blob):
                    index.search_emails.setdefault(address, hit.url)
                    _append_once(index.search_email_hits, address, sighting)
                for number in extract_phones(blob):
                    index._add_phone(index.search_phones, number, hit.url)
                    _append_once(index.search_phone_hits, phone_digits(number), sighting)
                index.search_texts.append((hit.url, folded))
        for _, text in [*index.on_site_texts, *index.search_texts]:
            index.quantities.update(value for _, value in extract_quantities(text))
        return index

    @staticmethod
    def _add_phone(target: dict[str, tuple[str, str]], number: str, source_url: str) -> None:
        digits = phone_digits(number)
        if len(digits) >= 7:
            target.setdefault(digits, (" ".join(number.split()), source_url))

    # -- lookups --------------------------------------------------------------------------------
    def find_email(self, email: str) -> Found | None:
        address = email.strip().lower()
        if address in self.on_site_emails:
            return Found("on_site", self.on_site_emails[address], address)
        if address in self.search_emails:
            return Found("external_search", self.search_emails[address], address)
        return None

    def find_url(self, url: str) -> Found | None:
        key = evidence_key(url)
        if key is None:
            return None
        if key in self.on_site_urls:
            original, source = self.on_site_urls[key]
            return Found("on_site", source, original)
        if key in self.page_urls:
            page_url, _ = self.page_urls[key]
            return Found("on_site", page_url, page_url)
        if key in self.search_urls:
            original, source = self.search_urls[key]
            return Found("external_search", source, original)
        return None

    def find_page(self, url: str) -> Found | None:
        """The fetched page or search hit at ``url`` itself (not a page that merely links to it)."""
        key = evidence_key(url)
        if key is None:
            return None
        if key in self.page_urls:
            return Found("on_site", self.page_urls[key][0], url)
        if key in self.hit_urls:
            return Found("external_search", self.hit_urls[key][0], url)
        return None

    def find_phone(self, phone: str) -> Found | None:
        """Match a drafted number against the evidence; ``Found.original`` is the number as the evidence writes it.

        Digits match exactly, or a national/international variant matches when both sides are full numbers:
        ``415-555-0100`` matches ``+1 415 555 0100`` (10 vs 11 digits), but a 7-digit fragment such as
        ``616-1665`` never matches a longer number just because it is its tail. When both sides spell out a
        country code (``+`` or ``00``), those international digits must be identical, so ``+81 415 555 0100``
        does not match ``+1 415 555 0100``.
        """
        digits = phone_digits(phone)
        if len(digits) < 7:
            return None
        drafted_international = _international_digits(phone)
        tables: tuple[tuple[SourceType, dict[str, tuple[str, str]]], ...] = (
            ("on_site", self.on_site_phones),
            ("external_search", self.search_phones),
        )
        for source_type, table in tables:
            variant: Found | None = None
            for known, (original, source) in table.items():
                known_international = _international_digits(original)
                if drafted_international is not None and known_international is not None:
                    if drafted_international == known_international:
                        return Found(source_type, source, original)
                    continue
                if known == digits:
                    return Found(source_type, source, original)
                if (
                    variant is None
                    and min(len(known), len(digits)) >= 10
                    and (known.endswith(digits) or digits.endswith(known))
                ):
                    variant = Found(source_type, source, original)
            if variant is not None:
                return variant
        return None

    def email_hit(self, address: str, terms: tuple[str, ...]) -> str | None:
        """URL of the first search hit carrying ``address`` that also mentions the company (see _affiliated_hit)."""
        return _affiliated_hit(self.search_email_hits.get(address.strip().lower(), []), terms)

    def phone_hit(self, number: str, terms: tuple[str, ...]) -> str | None:
        """URL of the first search hit carrying ``number`` that also mentions the company (see _affiliated_hit)."""
        return _affiliated_hit(self.search_phone_hits.get(phone_digits(number), []), terms)

    def url_affiliated(self, url: str, terms: tuple[str, ...]) -> bool:
        """True when a search hit carrying ``url`` also mentions the company (always true without terms)."""
        key = evidence_key(url)
        hits = self.search_url_hits.get(key, []) if key else []
        return not terms or any(_mentions_any(text, terms) for _, text in hits)

    def _phrase_pattern(self, phrase: str) -> re.Pattern[str] | None:
        folded = fold_text(phrase)
        if len(folded) < 3:
            return None
        words = folded.split(" ")
        if len(words) == 2 and all(_NAME_WORD_RE.fullmatch(word) for word in words):
            # A two-word name also matches with a middle initial in the evidence: "Jane Q. Roe" grounds "Jane Roe".
            body = rf"{re.escape(words[0])}(?: [a-z]\.?)? {re.escape(words[1])}"
        else:
            body = re.escape(folded)
        return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])")

    def find_text(self, phrase: str, *, search_terms: tuple[str, ...] = ()) -> Found | None:
        """Locate a name/phrase as a whole-word match in the folded evidence text (on-site first).

        With ``search_terms``, a search hit only counts when it also mentions one of those terms (the
        company's name or brand), so a namesake at another company is not accepted as this company's leader.
        """
        pattern = self._phrase_pattern(phrase)
        if pattern is None:
            return None
        for url, text in self.on_site_texts:
            if pattern.search(text):
                return Found("on_site", url, phrase)
        for url, text in self.search_texts:
            if pattern.search(text) and (not search_terms or _mentions_any(text, search_terms)):
                return Found("external_search", url, phrase)
        return None

    def text_on_page(self, phrase: str, page_url: str) -> bool:
        """True when ``phrase`` occurs (whole-word) on the fetched page or search hit at ``page_url``."""
        pattern = self._phrase_pattern(phrase)
        key = evidence_key(page_url)
        if pattern is None or key is None:
            return False
        return any(
            evidence_key(url) == key and pattern.search(text) for url, text in [*self.on_site_texts, *self.search_texts]
        )

    def linkedin_belongs_to(self, linkedin_url: str, name: str, *, search_terms: tuple[str, ...] = ()) -> bool:
        """Decide whether a LinkedIn profile URL in the evidence is this person's.

        Accepted when (a) the slug carries the surname, ending at a token boundary or an id (not
        ``paullangley`` for Paul Lang), and the slug text before it fits the first name (``jane-roe``,
        ``janeroe``, ``jroe``, ``jon-roe`` for Jonathan, ``jane-a-roe``; not ``mariano-gomez`` for Maria Gomez,
        ``antonio-wilson`` for Ant Wilson or ``patrickcollison`` for John Collison), or the slug starts with the
        surname and carries nothing after it but the first name (``roe-jane``; not ``roe-mary``) or an id, and
        then the link's own context names the first name (``roe-8b1a2c`` next to "Jane Roe"); (b) the first
        name is a slug token, or a one-token slug starts with a first name of 4+ letters (``nikhilro``), no
        other slug word contradicts the surname (not ``jordan-miller`` for Jordan Dearsley), and the surname
        appears in the link's own context; or (c) the slug is not name-like for this person but an on-site
        link to it is labelled with the full name. Sightings that come only from search must also mention the
        company (``search_terms``) unless the URL itself is linked on the site. Surrounding text alone never
        suffices: a merged search title naming several people is not ownership.
        """
        key = evidence_key(linkedin_url)
        if key is None:
            return False
        parts = _name_parts(name)
        if not parts:
            return False
        contexts = self.link_contexts.get(key, [])
        # Linked from the site itself (a team card, or a bare URL in llms.txt): affiliated with the company.
        on_site = key in self.on_site_urls or any(source == "on_site" for source, _ in contexts)
        affiliated = on_site or not search_terms or any(_mentions_any(text, search_terms) for _, text in contexts)
        if not affiliated:
            return False
        first, last = parts[0], parts[-1]
        slug = fold_text(key.rsplit("/", 1)[-1])
        slug_tokens = [token for token in _NAME_PART_RE.findall(slug) if not token.isdigit()]
        compact = "".join(slug_tokens)
        position = compact.find(last) if last in slug_tokens or len(last) >= 4 else -1
        if position >= 0 and not _ends_name(slug_tokens, position + len(last)):
            position = -1  # the surname runs on into a longer word: "paullangley" is not Paul Lang's
        if position >= 0 and (len(parts) > 1 or len(last) >= 4):
            if position:
                if _fits_first_name(compact[:position], _tokens_before(slug_tokens, position), first):
                    return True
            else:
                # Surname first: only the first name or an id may follow ("roe-jane", not "roe-mary"), and a
                # bare surname or surname + id ("roe-8b1a2c") needs the first name in the link's own context.
                after = [token for token in _tokens_after(slug_tokens, len(last)) if token.isalpha()]
                if after and _fits_first_name("".join(after), after, first):
                    return True
                if not after and any(_names_first_name(text, first) for _, text in contexts):
                    return True
        glued = (first + last, first[0] + last, last + first)
        if len(parts) > 1 and any(compact.startswith(form) and _ends_name(slug_tokens, len(form)) for form in glued):
            return True  # short surnames glued to the first name or initial: "janeroe", "jroe", "roejane"
        # A multi-token slug must carry the first name as its own token ("nikhil-k", never "mariano-gomez").
        first_in_slug = first in slug_tokens or (
            len(slug_tokens) == 1 and len(first) >= 4 and compact.startswith(first)
        )
        if len(parts) > 1 and first_in_slug:
            # Every other slug word must fit the name or the company: "jordan-miller" is not Jordan Dearsley's
            # even when "Dearsley" appears in the link context.
            others = [token for token in slug_tokens if token != first] if len(slug_tokens) > 1 else []
            allowed = {*parts, *_NAME_NOISE, *_company_words(search_terms)}
            contradicted = any(
                token.isalpha() and len(token) >= 3 and token not in allowed and not last.startswith(token)
                for token in others
            )
            surname = re.compile(rf"(?<![a-z0-9]){re.escape(last)}(?![a-z0-9])")
            if not contradicted and any(surname.search(text) for _, text in contexts):
                return True
        full_name = " ".join(parts)
        return any(full_name in anchor for anchor in self.link_anchors.get(key, []))

    def linkedin_profile_keys(self) -> list[str]:
        """Every personal LinkedIn profile seen in the evidence (on-site first), as evidence keys."""
        keys = [*self.on_site_urls, *self.search_urls]
        return [key for key in dict.fromkeys(keys) if classify_social(f"https://{key}") == "linkedin_profile"]

    def unverified_quantities(self, text: str) -> list[str]:
        """Figures in ``text`` (generated prose) that occur nowhere in the evidence."""
        missing: list[str] = []
        for surface, value in extract_quantities(text):
            year = _YEAR_RE.fullmatch(surface) is not None and _is_year(value)
            if value < _SMALL_QUANTITY or self._quantity_known(value, year=year):
                continue
            if surface not in missing:
                missing.append(surface)
        return missing

    def _quantity_known(self, value: float, *, year: bool = False) -> bool:
        if any(abs(known - value) <= 1e-9 * max(1.0, value) for known in self.quantities):
            return True
        if year:
            return False  # a year is exact: a claimed "2000" is not "verified" by a 2010 in the evidence
        # A rounded-down claim ("over 30,000 teams") of a precise figure in the evidence (30,512); a year in the
        # evidence ("(c) 2024") never stands in for a rounded count ("over 2,000 teams").
        significant = f"{value:.15g}".rstrip("0").replace(".", "").lstrip("0")
        return len(significant) <= 2 and any(
            value <= known <= value * 1.15 and not _is_year(known) for known in self.quantities
        )


def _name_parts(name: str) -> list[str]:
    return [part for part in _NAME_PART_RE.findall(fold_text(name)) if part not in _NAME_NOISE]


def _tokens_before(tokens: list[str], position: int) -> list[str]:
    """The slug tokens (the last one possibly cut short) spelling the first ``position`` characters."""
    before: list[str] = []
    consumed = 0
    for token in tokens:
        if consumed >= position:
            break
        piece = token[: position - consumed]
        before.append(piece)
        consumed += len(piece)
    return before


def _tokens_after(tokens: list[str], position: int) -> list[str]:
    """The slug tokens (the first one possibly cut short) after the first ``position`` characters."""
    after: list[str] = []
    consumed = 0
    for token in tokens:
        start = max(0, position - consumed)
        if start < len(token):
            after.append(token[start:])
        consumed += len(token)
    return after


def _ends_name(tokens: list[str], end: int) -> bool:
    """Whether a name spelled up to ``end`` in the joined slug tokens stops at a token boundary or runs into an
    id (``lang-2b9``, ``lang2b9``) rather than into more letters (``langley``)."""
    return end in accumulate(len(token) for token in tokens) or "".join(tokens)[end : end + 1].isdigit()


def _names_first_name(text: str, first: str) -> bool:
    """Whether ``text`` carries the first name, or a 3+ letter shortening of it ("jon" for Jonathan), as a word."""
    return any(word == first or (len(word) >= 3 and first.startswith(word)) for word in _NAME_PART_RE.findall(text))


def _company_words(terms: tuple[str, ...]) -> set[str]:
    """The words of the company terms, and each term with its spaces dropped ("acme corp" -> acme, corp, acmecorp)."""
    return {word for term in terms for word in (*term.split(), term.replace(" ", ""))}


def _is_year(value: float) -> bool:
    return value.is_integer() and 1990 <= value <= 2035


def _fits_first_name(fragment: str, tokens: list[str], first: str) -> bool:
    """Whether the slug text beside the surname is consistent with this first name.

    The full first name, its initial, a 3+ letter shortening (``jon`` for Jonathan) or a run of tokens that
    includes the first name (``maria-c``) fit; a longer, different name (``mariano`` for Maria) does not.
    """
    return (
        fragment == first
        or fragment == first[0]
        or (len(fragment) >= 3 and first.startswith(fragment))
        or first in tokens
    )


def _international_digits(number: str) -> str | None:
    """Digits after an explicit international prefix (``+`` or ``00``); ``None`` for a national spelling."""
    compact = number.strip()
    if compact.startswith("+"):
        return phone_digits(compact)
    if compact.startswith("00"):
        return phone_digits(compact)[2:]
    return None


def _append_once(target: dict[str, list[tuple[str, str]]], key: str, sighting: tuple[str, str]) -> None:
    sightings = target.setdefault(key, [])
    if sighting not in sightings:
        sightings.append(sighting)


def _affiliated_hit(hits: list[tuple[str, str]], terms: tuple[str, ...]) -> str | None:
    """URL of the first ``(url, folded text)`` search hit that also mentions the company - the hit a search-only
    contact is attributed to - or the first hit when there are no terms; ``None`` when no hit qualifies."""
    return next((url for url, text in hits if not terms or _mentions_any(text, terms)), None)


def _is_form_provider(url: str) -> bool:
    """A hosted form or booking page (HubSpot, Typeform, Calendly ...): the provider must be the host or its
    parent domain (``share.hsforms.com``, not ``nothsforms.com``), and a social link never qualifies."""
    return is_form_provider_url(url) and classify_social(url) is None


def _over_limit_warning(overview: str, max_words: int, stage: str) -> str | None:
    words = count_words(overview)
    if words <= max_words:
        return None
    return f"company_overview is {words} words {stage} (limit {max_words}); published over the word cap"


def _mentions_any(text: str, terms: tuple[str, ...]) -> bool:
    """Whether folded ``text`` names the company. A short term (5 letters or fewer, such as "vapi" or "ant")
    must stand as a whole word, so it never matches inside "rapid" or "important"; a longer one may also
    match glued ("getpostman", "supabase.com") or with its spaces dropped."""
    compact = re.sub(r"[^a-z0-9]", "", text)
    for term in terms:
        squashed = term.replace(" ", "")
        if not squashed:
            continue
        if len(squashed) <= 5:
            if any(re.search(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", text) for form in {term, squashed}):
                return True
        elif term in text or squashed in compact:
            return True
    return False


def company_terms(company_name: str, domain: str) -> tuple[str, ...]:
    """Folded strings that identify the company in a search hit: its name and its domain's brand label."""
    terms = {fold_text(company_name), fold_text(brand_label(domain).replace("-", " "))}
    return tuple(sorted(term for term in terms if len(term.replace(" ", "")) >= 3))


# --------------------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class VerifiedLead:
    lead: LeadExtractionResult
    stripped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    overview_valid: bool = True
    repair_used: bool = False
    ceilings: list[str] = field(default_factory=list)
    unverified_claims: list[str] = field(default_factory=list)


def _email_token_category(token: str) -> EmailCategory | None:
    if token in _EMAIL_TOKEN_CATEGORIES:
        return _EMAIL_TOKEN_CATEGORIES[token]
    for stem in _EMAIL_STEMS:
        if token.startswith(stem):
            return _EMAIL_TOKEN_CATEGORIES[stem]
    return None


def categorize_email(email: str, proposed: EmailCategory) -> EmailCategory:
    """Deterministic category from the local part; the model's label is only kept when no rule matches.

    The local part is split on ``- _ . +``; region codes and digits are ignored (``emea-sales``,
    ``support.uk``), and a specific category beats a generic one (``team-security`` is security, not
    general). Among several specific tokens the last one wins (``help-events`` is about events).
    """
    local = email.split("@", 1)[0].lower()
    categories = [
        category
        for token in re.split(r"[-_.+]+", local)
        if token and not token.isdigit() and token not in _EMAIL_IGNORED_TOKENS
        if (category := _email_token_category(token)) is not None
    ]
    specific = [category for category in categories if category != "general"]
    if specific:
        return specific[-1]
    return categories[-1] if categories else proposed


def normalize_phone(phone: str) -> str:
    """E.164 (``+14155550100``) when the country code is explicit; otherwise the number as written."""
    compact = " ".join(phone.split())
    digits = phone_digits(compact)
    if compact.startswith("+") and 8 <= len(digits) <= 15:
        return f"+{digits}"
    if compact.startswith("00") and 10 <= len(digits) <= 17:
        return f"+{digits[2:]}"
    if len(digits) == 11 and digits.startswith("1") and re.match(r"^1\D", compact):
        return f"+{digits}"
    return compact


def _canonical_or_original(url: str) -> str:
    try:
        return canonicalize_url(url)
    except ValueError:
        return url


def apply_confidence_ceilings(
    proposed: float,
    lead: LeadExtractionResult,
    state: ResearchState,
    *,
    stripped: int,
    overview_valid: bool,
    research_complete: bool = True,
    leadership_search_only: bool = False,
    unverified_claims: int = 0,
) -> tuple[float, list[str]]:
    """Cap the model's self-reported score by what the evidence can actually support."""
    score = min(1.0, max(0.0, proposed))
    ceilings: list[tuple[float, str]] = []
    html_pages = state.html_pages
    clean_chars = sum(page.metrics.clean_markdown_chars for page in state.pages)
    if not html_pages:
        if state.search_hits:
            ceilings.append((0.5, "no on-site page could be read (blocked or unreachable); search evidence only"))
        else:
            ceilings.append((0.35, "no on-site page could be read and no search evidence"))
    elif state.blocked_failures:
        ceilings.append((0.8, "part of the site was blocked by bot protection"))
    if html_pages and len(html_pages) < 2:
        ceilings.append((0.7, "only one on-site page was read"))
    if state.pages and clean_chars < 1_500:
        ceilings.append((0.6, "very little readable content was retrieved"))
    if not research_complete:
        ceilings.append((0.75, "the research phase was cut short (time budget or API errors)"))
    contacts = lead.contact_points
    if not contacts.emails and not contacts.contact_form_urls:
        ceilings.append((0.75, "no verified e-mail address or contact form"))
    elif not contacts.emails:
        ceilings.append((0.9, "no verified e-mail address (contact form only)"))
    leaders = lead.key_leadership
    with_profiles = sum(1 for leader in leaders if leader.linkedin_url)
    if not leaders:
        ceilings.append((0.7, "no leadership identified"))
    elif not with_profiles:
        ceilings.append((0.85, "no verified LinkedIn profile for any leader"))
    elif with_profiles * 2 < len(leaders):
        ceilings.append((0.9, f"only {with_profiles} of {len(leaders)} leaders have a verified LinkedIn profile"))
    if leaders and leadership_search_only:
        ceilings.append((0.8, "leadership is named only in third-party search results"))
    if not overview_valid:
        ceilings.append((0.6, "no valid two-sentence company overview could be produced"))
    if unverified_claims:
        ceilings.append((0.8, f"{unverified_claims} figure(s) in the overview/ICP do not appear in the evidence"))
    if stripped:
        ceilings.append((max(0.5, 0.9 - 0.05 * stripped), f"{stripped} unverifiable value(s) were removed"))
    applied = [reason for ceiling, reason in ceilings if ceiling < score]
    final = min([score, *(ceiling for ceiling, _ in ceilings)])
    return round(final, 2), applied


def compute_missing_fields(lead: LeadExtractionResult, proposed: list[str], *, overview_valid: bool) -> list[str]:
    """Missing fields derived from the verified record, plus the model's free-form notes about other gaps."""
    missing: list[str] = []
    if not lead.company_overview.strip() or not overview_valid:
        missing.append("company_overview")
    if not lead.target_audience_icp.strip():
        missing.append("target_audience_icp")
    if not lead.icp_segments:
        missing.append("icp_segments")
    if not lead.contact_points.emails:
        missing.append("contact_points.emails")
    if not lead.contact_points.contact_form_urls:
        missing.append("contact_points.contact_form_urls")
    if not lead.contact_points.social_channels:
        missing.append("contact_points.social_channels")
    if not lead.key_leadership:
        missing.append("key_leadership")
    elif any(leader.linkedin_url is None for leader in lead.key_leadership):
        missing.append("key_leadership.linkedin_url")
    for item in proposed:
        label = " ".join(item.split())[:120]
        lowered = label.lower()
        if not label or label in missing:
            continue
        if _PHONE_FIELD_RE.search(lowered):
            # Phones are optional, so they are only reported when the model missed them and none was verified.
            if not lead.contact_points.phones and "contact_points.phones" not in missing:
                missing.append("contact_points.phones")
            continue
        if lowered.startswith(_KNOWN_FIELD_PREFIXES) or _STRUCTURAL_FIELD_RE.search(lowered):
            continue  # structural fields (and their synonyms) are decided by the checks above, not by the model
        missing.append(label)
    return missing


class Verifier:
    def __init__(self, reporter: RunReporter, *, overview_max_words: int = 50) -> None:
        self._reporter = reporter
        self._overview_max_words = overview_max_words

    async def verify(
        self,
        draft: LeadExtractionDraft,
        state: ResearchState,
        repair: RepairFn | None = None,
        *,
        research_complete: bool = True,
    ) -> VerifiedLead:
        index = EvidenceIndex.build(state)
        stripped: list[str] = []
        warnings: list[str] = []
        company_name = " ".join(draft.company_name.split()) or state.domain
        terms = company_terms(company_name, state.domain)

        def strip(kind: str, value: str, reason: str) -> None:
            entry = f"{kind}: {value} ({reason})"
            stripped.append(entry)
            self._reporter.verifier(state.domain, f"stripped {entry}")

        emails = self._verify_emails(draft, index, strip, terms)
        phones = self._verify_phones(draft, index, strip, terms)
        forms = self._verify_forms(draft, index, strip, state.scope)
        socials = self._verify_socials(draft, index, strip, terms)
        leaders, search_only = self._verify_leaders(draft, index, strip, terms)
        for message in self._backfill_linkedin(leaders, index, terms):
            warnings.append(message)
            self._reporter.verifier(state.domain, message)
        sources = self._verify_sources(draft, index, emails, leaders, state, strip)
        segments = self._verify_segments(draft, index, strip)

        overview = " ".join(draft.company_overview.split())
        overview, overview_valid, repair_used = await self._enforce_overview(
            overview, repair, warnings, self._overview_max_words
        )
        icp = " ".join(draft.target_audience_icp.split())
        unverified = list(dict.fromkeys(index.unverified_quantities(f"{overview}\n{icp}\n" + "\n".join(segments))))
        if unverified:
            message = f"figures not found in the evidence: {', '.join(unverified[:6])}"
            warnings.append(message)
            self._reporter.verifier(state.domain, message)

        lead = LeadExtractionResult(
            company_name=company_name,
            domain=state.domain,
            company_overview=overview,
            target_audience_icp=icp,
            icp_segments=segments,
            contact_points=ContactPoints(
                emails=emails, contact_form_urls=forms, social_channels=socials, phones=phones
            ),
            key_leadership=leaders,
            data_confidence_score=0.0,
            confidence_rationale="",
            missing_fields=[],
            sources_used=sources,
        )
        score, ceilings = apply_confidence_ceilings(
            draft.data_confidence_score,
            lead,
            state,
            stripped=len(stripped),
            overview_valid=overview_valid,
            research_complete=research_complete,
            leadership_search_only=search_only,
            unverified_claims=len(unverified),
        )
        rationale = " ".join(draft.confidence_rationale.split())
        if ceilings:
            rationale = f"{rationale} [Deterministic ceiling applied: {'; '.join(ceilings)}.]".strip()
        lead.data_confidence_score = score
        lead.confidence_rationale = rationale
        lead.missing_fields = compute_missing_fields(lead, draft.missing_fields, overview_valid=overview_valid)
        return VerifiedLead(lead, stripped, warnings, overview_valid, repair_used, ceilings, unverified)

    # -- contacts ---------------------------------------------------------------------------------
    @staticmethod
    def _verify_emails(
        draft: LeadExtractionDraft,
        index: EvidenceIndex,
        strip: Callable[[str, str, str], None],
        terms: tuple[str, ...],
    ) -> list[EmailEntry]:
        verified: dict[str, EmailEntry] = {}
        for entry in draft.emails:
            address = entry.email.strip().lower()
            found = index.find_email(address)
            if found is None:
                strip("email", entry.email, "not found verbatim in fetched or search evidence")
                continue
            if found.source_type == "external_search":
                # Attribute it to a hit that names the company, not merely the first hit carrying it.
                hit_url = index.email_hit(address, terms)
                if hit_url is None:
                    strip("email", entry.email, "seen only in search results that never mention the company")
                    continue
                found = Found(found.source_type, hit_url, found.original)
            verified.setdefault(
                address,
                EmailEntry(
                    email=address,
                    category=categorize_email(address, entry.category),
                    source_url=found.source_url,
                ),
            )
        return list(verified.values())

    @staticmethod
    def _verify_phones(
        draft: LeadExtractionDraft,
        index: EvidenceIndex,
        strip: Callable[[str, str, str], None],
        terms: tuple[str, ...] = (),
    ) -> list[str]:
        verified: dict[str, str] = {}
        for phone in draft.phones:
            found = index.find_phone(phone)
            if found is None:
                strip("phone", phone, "not found in fetched or search evidence")
                continue
            if found.source_type == "external_search" and index.phone_hit(found.original, terms) is None:
                strip("phone", phone, "seen only in search results that never mention the company")
                continue
            # Publish the evidence's own spelling, so a country code the model added never reaches the record.
            digits = phone_digits(found.original)
            # The same number written nationally and internationally is published once.
            if any(
                min(len(known), len(digits)) >= 10 and (known.endswith(digits) or digits.endswith(known))
                for known in verified
            ):
                continue
            verified[digits] = normalize_phone(found.original)
        return list(verified.values())

    @staticmethod
    def _verify_forms(
        draft: LeadExtractionDraft,
        index: EvidenceIndex,
        strip: Callable[[str, str, str], None],
        scope: DomainScope,
    ) -> list[str]:
        verified: dict[str, str] = {}
        for url in draft.contact_form_urls:
            found = index.find_url(url)
            if found is None or found.source_type != "on_site":
                strip("contact_form_url", url, "not a fetched page or a link seen on the site")
                continue
            # Raw HTML links to every kind of third party; only the company's own pages or a form host qualify.
            if not (scope.url_in_scope(found.original) or _is_form_provider(found.original)):
                strip("contact_form_url", url, "neither on the company's domain nor a known form provider")
                continue
            key = evidence_key(found.original) or found.original
            verified.setdefault(key, _canonical_or_original(found.original))
        return list(verified.values())

    @staticmethod
    def _verify_socials(
        draft: LeadExtractionDraft,
        index: EvidenceIndex,
        strip: Callable[[str, str, str], None],
        terms: tuple[str, ...],
    ) -> dict[str, str]:
        verified: dict[str, str] = {}
        for channel in draft.social_channels:
            found = index.find_url(channel.url)
            if found is None:
                strip("social_url", channel.url, "not found verbatim in fetched or search evidence")
                continue
            detected = classify_social(found.original)
            if detected == "linkedin_profile":
                strip("social_url", channel.url, "a personal LinkedIn profile is not a company channel")
                continue
            if detected is None and is_social_host(found.original):
                # x.com/intent/tweet, youtube.com/watch?v=..., facebook.com/sharer.php: a share or content link.
                strip("social_url", channel.url, "a share, intent or content link, not a company profile")
                continue
            if found.source_type == "external_search" and not index.url_affiliated(channel.url, terms):
                strip("social_url", channel.url, "seen only in search results that never mention the company")
                continue
            platform = _SOCIAL_PLATFORM_NAMES.get(detected or "", detected or channel.platform)
            verified.setdefault(platform, _canonical_or_original(found.original))
        return verified

    # -- leadership -------------------------------------------------------------------------------
    @staticmethod
    def _verify_leaders(
        draft: LeadExtractionDraft,
        index: EvidenceIndex,
        strip: Callable[[str, str, str], None],
        terms: tuple[str, ...],
    ) -> tuple[list[LeaderProfile], bool]:
        """Verified leaders, plus whether every one of them is named only in search results."""
        verified: dict[str, LeaderProfile] = {}
        named_on_site = False
        for leader in draft.key_leadership:
            name = " ".join(leader.name.split())
            name_found = index.find_text(name, search_terms=terms)
            if name_found is None:
                reason = (
                    "named only in search results that never mention the company"
                    if index.find_text(name) is not None
                    else "name does not appear in fetched or search evidence"
                )
                strip("leader", name, reason)
                continue
            if fold_text(name) in verified:
                continue
            if name_found.source_type == "on_site":
                named_on_site = True
            # Prefer the block the extractor cited when it really names the person.
            cited = index.find_page(leader.source_url) if leader.source_url else None
            if (
                cited is not None
                and cited.source_type == name_found.source_type
                and index.text_on_page(name, cited.source_url)
            ):
                name_found = Found(cited.source_type, cited.source_url, name)
            linkedin: str | None = None
            provenance = name_found
            if leader.linkedin_url:
                url_found = index.find_url(leader.linkedin_url)
                if classify_social(leader.linkedin_url) != "linkedin_profile":
                    strip("linkedin_url", leader.linkedin_url, f"not a personal profile URL (leader: {name})")
                elif url_found is None:
                    strip(
                        "linkedin_url",
                        leader.linkedin_url,
                        f"not found verbatim in evidence (leader: {name})",
                    )
                elif not index.linkedin_belongs_to(url_found.original, name, search_terms=terms):
                    strip("linkedin_url", leader.linkedin_url, f"no evidence it belongs to {name}")
                else:
                    linkedin = url_found.original.split("?", 1)[0].split("#", 1)[0]
                    provenance = url_found
            verified.setdefault(
                fold_text(name),
                LeaderProfile(
                    name=name,
                    role=" ".join(leader.role.split()),
                    linkedin_url=linkedin,
                    source_type=provenance.source_type,
                    source_url=provenance.source_url,
                ),
            )
            if len(verified) >= _MAX_LEADERS:
                break
        leaders = list(verified.values())
        return leaders, bool(leaders) and not named_on_site

    @staticmethod
    def _backfill_linkedin(leaders: list[LeaderProfile], index: EvidenceIndex, terms: tuple[str, ...]) -> list[str]:
        """Fill a missing LinkedIn URL from the evidence when exactly one profile qualifies for that person.

        A profile already attached to another leader, or one that would qualify for two leaders, is never
        used: ambiguity leaves the field empty.
        """
        taken = {evidence_key(leader.linkedin_url) for leader in leaders if leader.linkedin_url}
        profile_keys = [key for key in index.linkedin_profile_keys() if key not in taken]
        if not profile_keys:
            return []
        owners: dict[str, list[int]] = {}
        for position, leader in enumerate(leaders):
            for key in profile_keys:
                if index.linkedin_belongs_to(f"https://{key}", leader.name, search_terms=terms):
                    owners.setdefault(key, []).append(position)
        messages: list[str] = []
        for position, leader in enumerate(leaders):
            if leader.linkedin_url:
                continue
            mine = [key for key, holders in owners.items() if holders == [position]]
            contested = [key for key, holders in owners.items() if position in holders and len(holders) > 1]
            if len(mine) != 1 or contested:
                continue
            found = index.find_url(f"https://{mine[0]}")
            if found is None:
                continue
            leader.linkedin_url = found.original.split("?", 1)[0].split("#", 1)[0]
            # Provenance is the LinkedIn URL's once one is present (schemas.LeaderProfile, as in _verify_leaders).
            leader.source_type, leader.source_url = found.source_type, found.source_url
            messages.append(f"linkedin_url for {leader.name} filled from evidence: {leader.linkedin_url}")
        return messages

    @staticmethod
    def _verify_segments(
        draft: LeadExtractionDraft, index: EvidenceIndex, strip: Callable[[str, str, str], None]
    ) -> list[str]:
        retired = {fold_text(example) for example in RETIRED_PROMPT_EXAMPLES}
        segments: list[str] = []
        for raw in draft.icp_segments:
            segment = " ".join(raw.split())
            if not segment or segment in segments:
                continue
            if fold_text(segment) in retired and index.find_text(segment) is None:
                strip("icp_segment", segment, "copied from a prompt example, not from the evidence")
                continue
            segments.append(segment)
        return segments[:8]

    # -- sources ----------------------------------------------------------------------------------
    @staticmethod
    def _verify_sources(
        draft: LeadExtractionDraft,
        index: EvidenceIndex,
        emails: list[EmailEntry],
        leaders: list[LeaderProfile],
        state: ResearchState,
        strip: Callable[[str, str, str], None],
    ) -> list[SourceCitation]:
        citations: dict[str, SourceCitation] = {}
        drafted_names = [
            " ".join(parts) for leader in draft.key_leadership if len(parts := _name_parts(leader.name)) > 1
        ]

        def cite(url: str, used_for: str) -> None:
            key = evidence_key(url)
            if key is None:
                return
            if key in index.page_urls:
                page_url, title = index.page_urls[key]
                citations.setdefault(
                    key,
                    SourceCitation(url=page_url, source_type="on_site", title=title or None, used_for=used_for),
                )
            elif key in index.hit_urls:
                hit_url, title = index.hit_urls[key]
                citations.setdefault(
                    key,
                    SourceCitation(url=hit_url, source_type="external_search", title=title or None, used_for=used_for),
                )

        def backs_record(key: str, url: str, used_for: str) -> bool:
            """False when a source cited only for leaders and/or e-mails backs none of the verified ones: what it
            supported was stripped, so the citation would be orphaned. Other uses (overview, ICP ...) keep it."""
            kinds: set[str] = set()
            for item in filter(None, (part.strip() for part in re.split(r"[,;/&|+]|\band\b", fold_text(used_for)))):
                if _LEADERSHIP_USE_RE.search(item) or any(name in item for name in drafted_names):
                    kinds.add("leaders")
                elif _EMAIL_USE_RE.search(item):
                    kinds.add("emails")
                else:
                    return True
            backs_leader = any(
                key in (evidence_key(leader.source_url), evidence_key(leader.linkedin_url or ""))
                or index.text_on_page(leader.name, url)
                for leader in leaders
            )
            backs_email = any(
                evidence_key(entry.source_url) == key or index.text_on_page(entry.email, url) for entry in emails
            )
            return not kinds or ("leaders" in kinds and backs_leader) or ("emails" in kinds and backs_email)

        for source in draft.sources_used:
            used_for = " ".join(source.used_for.split())[:200]
            key = evidence_key(source.url) or ""
            if key not in index.page_urls and key not in index.hit_urls:
                strip("source", source.url, "not a fetched page or search result")
            elif backs_record(key, source.url, used_for):
                cite(source.url, used_for)
        for entry in emails:
            cite(entry.source_url, "contact_points.emails")
        # A leader's source is where their LinkedIn URL was found when one is set, backfilled ones included.
        for leader in leaders:
            cite(leader.source_url, "key_leadership")
        if not citations:
            for page in state.pages:
                cite(page.url, "general company evidence")
        return list(citations.values())

    # -- overview ---------------------------------------------------------------------------------
    @staticmethod
    async def _enforce_overview(
        overview: str, repair: RepairFn | None, warnings: list[str], max_words: int = 50
    ) -> tuple[str, bool, bool]:
        count = count_sentences(overview)
        words = count_words(overview)
        if count == 2 and words <= max_words:
            return overview, True, False
        original = overview
        repair_used = False
        if repair is not None and overview:
            repair_used = True
            repaired = await repair(overview, count, words)
            repaired_count = count_sentences(repaired) if repaired else 0
            if repaired and repaired_count == 2 and (count != 2 or count_words(repaired) <= max_words):
                if count != 2:
                    warnings.append(f"company_overview had {count} sentence(s); fixed by one repair call")
                else:
                    warnings.append(f"company_overview had {words} words; shortened by one repair call")
                if over_limit := _over_limit_warning(repaired, max_words, "after the repair call"):
                    warnings.append(over_limit)
                return repaired, True, True
            if repaired and repaired_count > 2 and count != 2:
                overview = repaired
        if count == 2:
            warnings.append(
                f"company_overview has {words} words (limit {max_words}); kept as the repair did not shorten it"
            )
            return original, True, repair_used
        sentences = split_sentences(overview)
        if len(sentences) > 2:
            truncated = " ".join(sentences[:2])
            warnings.append(f"company_overview had {len(sentences)} sentences; truncated to the first two")
            if over_limit := _over_limit_warning(truncated, max_words, "after truncation"):
                warnings.append(over_limit)
            return truncated, True, repair_used
        if overview:
            warnings.append(
                f"company_overview left empty: the draft had {len(sentences)} sentence(s) instead of 2 and could "
                f"not be repaired (draft text: {overview[:400]!r})"
            )
        else:
            warnings.append("company_overview left empty: the extractor returned no overview")
        return "", False, repair_used
