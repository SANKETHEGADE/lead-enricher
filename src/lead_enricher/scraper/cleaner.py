"""Deterministic two-pass DOM pipeline that runs before any page content reaches the model.

Pass 1 (:func:`harvest_page`) reads the *complete* rendered DOM - including ``<nav>``, ``<footer>``, inline
JSON and JSON-LD - and saves every contact signal: e-mails, phone numbers, LinkedIn/social links, legal/HQ
footer lines and zone-tagged internal links.

Pass 2 (:func:`clean_to_markdown`) then throws the noise away (scripts, styles, SVG, hidden nodes, consent
modals, navigation chrome) and renders what is left as compact Markdown, keeping headings, lists and
pricing tables.

:class:`BlockDeduper` removes boilerplate repeated across pages of one domain, :func:`fit_to_token_budget`
trims over-budget pages by keyword-weighted section instead of cutting the tail, and :func:`process_page`
ties it together and reports the compression metrics.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Final, Literal
from urllib.parse import unquote, urljoin, urlsplit

from bs4 import BeautifulSoup, FeatureNotFound, Tag
from bs4.element import Comment, NavigableString, PageElement

from lead_enricher.scraper.extractors import (
    classify_social,
    decode_cfemail,
    evidence_key,
    extract_emails,
    extract_urls,
    is_plausible_email,
    unescape_markup,
)
from lead_enricher.scraper.urls import DomainScope, canonical_key, canonicalize_url, strip_www

Zone = Literal["nav", "header", "footer", "main", "body"]
EmailOrigin = Literal["mailto", "text", "jsonld", "cfemail", "raw_html"]

_MAX_VISIBLE_TEXT_CHARS: Final[int] = 400_000
_MAX_LINKS: Final[int] = 400

_NOISE_TAGS: Final[tuple[str, ...]] = (
    "script", "style", "noscript", "svg", "canvas", "video", "audio", "iframe", "template", "object",
    "embed", "picture", "img", "source", "track", "map", "link", "meta", "head", "input", "select",
    "textarea", "button", "dialog", "math",
)  # fmt: skip
_HEADING_LEVELS: Final[dict[str, int]] = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_INLINE_TAGS: Final[frozenset[str]] = frozenset(
    {
        "a", "abbr", "b", "bdi", "bdo", "cite", "code", "data", "del", "dfn", "em", "i", "ins", "kbd",
        "label", "mark", "q", "s", "samp", "small", "span", "strong", "sub", "sup", "time", "u", "var",
        "wbr", "font", "br",
    }
)  # fmt: skip
_TABLE_ROLES: Final[frozenset[str]] = frozenset({"table", "grid"})
_CELL_ROLES: Final[frozenset[str]] = frozenset({"cell", "gridcell", "columnheader", "rowheader"})
# "truste" (TrustArc) and "cky-" (CookieYes) only as whole tokens: "trusted-by" logo walls and "sticky-nav" bars
# are not consent banners.
_CONSENT_RE: Final[re.Pattern[str]] = re.compile(
    r"cookie|consent|onetrust|ot-sdk|cookiebot|cybot|gdpr|osano|(?<![a-z])truste(?![a-z])|trustarc|"
    r"(?<![a-z])cky-|cc-window|cc-banner|privacy-banner|usercentrics|didomi|termly",
    re.IGNORECASE,
)
_CONTENT_ROOTS: Final[frozenset[str]] = frozenset({"main", "article"})
_SECTIONING_ROOTS: Final[frozenset[str]] = frozenset({"main", "article", "section"})
_HIDDEN_STYLE_RE: Final[re.Pattern[str]] = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)
_KEY_INTERNAL_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"/(?:about|company|team|leadership|people|founders|contact|contact-us|contact-sales|sales|demo|"
    r"pricing|plans|security|trust|careers|jobs|press|newsroom|customers|enterprise|support|legal|privacy)"
    r"(?:[/-]|$)",
    re.IGNORECASE,
)
_LEGAL_HQ_RE: Final[re.Pattern[str]] = re.compile(
    r"©|\(c\)|copyright|all rights reserved|\b(?:inc|llc|ltd|gmbh|corp|corporation|plc|pte|pty|s\.a\.|b\.v\.)\b\.?|"
    r"\b\d{5}(?:-\d{4})?\b|\b(?:street|st\.|avenue|ave\.?|suite|floor|blvd|boulevard|road|rd\.)\b|"
    r"headquarter|registered (?:office|in)",
    re.IGNORECASE,
)
_ATS_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|\.)(?:ashbyhq\.com|greenhouse\.io|lever\.co|workable\.com|bamboohr\.com|myworkdayjobs\.com|"
    r"smartrecruiters\.com|recruitee\.com|teamtailor\.com|rippling\.com|breezy\.hr|gem\.com)$",
    re.IGNORECASE,
)
_FORM_PROVIDER_RE: Final[re.Pattern[str]] = re.compile(
    r"hsforms\.(?:net|com)|hubspot\.com/meetings|meetings\.hubspot\.com/|typeform\.com|calendly\.com|tally\.so|jotform\.com|"
    r"docs\.google\.com/forms|formstack\.com|wufoo\.com|marketo\.(?:com|net)|pardot\.com|chilipiper\.com|"
    r"cal\.com/",
    re.IGNORECASE,
)
_SCHEME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
_JSONLD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "@type", "name", "legalName", "alternateName", "description", "url", "email", "telephone",
        "sameAs", "foundingDate", "founder", "founders", "employee", "employees", "member", "address",
        "streetAddress", "addressLocality", "addressRegion", "postalCode", "addressCountry",
        "contactPoint", "contactType", "jobTitle", "worksFor", "numberOfEmployees", "slogan",
        "areaServed", "parentOrganization", "applicationCategory",
    }
)  # fmt: skip
_JSONLD_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"organization|corporation|business|person|contactpoint|website|softwareapplication", re.IGNORECASE
)
DEFAULT_SIGNAL_KEYWORDS: Final[tuple[str, ...]] = (
    "founder", "ceo", "cto", "enterprise", "developer", "pricing", "contact", "support", "team", "leadership",
    "executive", "chief", "coo", "cfo", "president", "headquarter", "customers",
)  # fmt: skip
_SECTION_TRUNCATED: Final[str] = "[... section truncated ...]"
_HEADING_LINE_RE: Final[re.Pattern[str]] = re.compile(r"^(#{1,6}) \S")
_ZERO_WIDTH_RE: Final[re.Pattern[str]] = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_SPACE_RE: Final[re.Pattern[str]] = re.compile("[ \t\r\f\v\u00a0]+")


# --------------------------------------------------------------------------------------
# Token estimation
# --------------------------------------------------------------------------------------


class TokenEstimator:
    """Estimates token counts for logging and context budgeting.

    ``tiktoken`` is used when its vocabulary can be loaded; otherwise (offline, missing wheel) the estimator
    degrades to ``ceil(chars / 4)``. These are *estimates* for budgeting - billed usage always comes from the
    API's ``usage`` object, never from here.
    """

    def __init__(self, mode: Literal["auto", "tiktoken", "heuristic"] = "auto") -> None:
        self._encoding: Any = None
        self.name: str = "heuristic(chars/4)"
        if mode == "heuristic":
            return
        try:
            import tiktoken

            self._encoding = tiktoken.get_encoding("cl100k_base")
            self.name = "tiktoken(cl100k_base)"
        except Exception:
            if mode == "tiktoken":
                raise
            self._encoding = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            try:
                return len(self._encoding.encode(text, disallowed_special=()))
            except Exception:
                return math.ceil(len(text) / 4)
        return math.ceil(len(text) / 4)


# --------------------------------------------------------------------------------------
# Data carriers
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LinkRef:
    url: str
    text: str
    zone: Zone
    context: str = ""


@dataclass(frozen=True, slots=True)
class HarvestedEmail:
    email: str
    origin: EmailOrigin
    zone: Zone | None = None


@dataclass(frozen=True, slots=True)
class SocialLink:
    platform: str
    url: str
    zone: Zone
    text: str = ""
    context: str = ""


@dataclass(slots=True)
class PageHarvest:
    """Everything Pass 1 saved from the full DOM before Pass 2 strips it."""

    url: str
    title: str = ""
    meta_description: str = ""
    og_description: str = ""
    site_name: str = ""
    json_ld: list[dict[str, Any]] = field(default_factory=list)
    emails: list[HarvestedEmail] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    linkedin_profiles: list[SocialLink] = field(default_factory=list)
    social_links: list[SocialLink] = field(default_factory=list)
    careers_links: list[LinkRef] = field(default_factory=list)
    footer_snippets: list[str] = field(default_factory=list)
    internal_links: list[LinkRef] = field(default_factory=list)
    contact_form: str | None = None
    # Off-site booking/contact forms (Calendly, HubSpot, Typeform ...) linked or embedded on the page.
    form_links: list[LinkRef] = field(default_factory=list)
    # Evidence material for the verifier: every URL seen (normalised key -> original) and all visible text.
    url_index: dict[str, str] = field(default_factory=dict)
    visible_text: str = ""

    def email_addresses(self) -> list[str]:
        return [entry.email for entry in self.emails]


@dataclass(frozen=True, slots=True)
class PageMetrics:
    url: str
    raw_html_bytes: int
    clean_markdown_chars: int
    raw_tokens_est: int
    clean_tokens_est: int

    @property
    def reduction_pct(self) -> float:
        return reduction_pct(self.raw_html_bytes, self.clean_markdown_chars)


@dataclass(slots=True)
class ProcessedPage:
    harvest: PageHarvest
    markdown: str
    metrics: PageMetrics
    content_hash: str
    deduped_blocks: int
    duplicate: bool = False


@dataclass(frozen=True, slots=True)
class BudgetResult:
    text: str
    truncated: bool
    kept_sections: int
    total_sections: int


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def reduction_pct(raw_bytes: int, clean_chars: int) -> float:
    if raw_bytes <= 0:
        return 0.0
    return round(max(0.0, (1.0 - clean_chars / raw_bytes) * 100.0), 1)


def format_bytes(count: int) -> str:
    if count < 1024:
        return f"{count}B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f}KB"
    return f"{count / (1024 * 1024):.2f}MB"


def format_compression(raw_bytes: int, clean_chars: int) -> str:
    """``410.0KB -> 6.8KB (-98.3%)`` - the line shown in the terminal log."""
    return f"{format_bytes(raw_bytes)} -> {format_bytes(clean_chars)} (-{reduction_pct(raw_bytes, clean_chars):.1f}%)"


def _parse(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        return BeautifulSoup(html, "html.parser")


def _attr(tag: Tag, name: str) -> str:
    value = tag.get(name)
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return " ".join(str(item) for item in value).strip()


def _tags(root: Tag, *names: str) -> list[Tag]:
    return [node for node in root.find_all(list(names) if names else True) if isinstance(node, Tag)]


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", _ZERO_WIDTH_RE.sub("", text)).strip()


def _text_of(tag: Tag) -> str:
    return _squash(tag.get_text(" "))


def _role(tag: Tag) -> str:
    return _attr(tag, "role").lower()


def _zone_of(tag: Tag) -> Zone:
    for parent in tag.parents:
        name = parent.name
        role = _role(parent)
        if name == "nav" or role == "navigation":
            return "nav"
        if name == "footer" or role == "contentinfo":
            return "footer"
        if name == "header" or role == "banner":
            return "header"
        if name in ("main", "article") or role == "main":
            return "main"
    return "body"


def _inside(tag: Tag, names: frozenset[str]) -> bool:
    """True when ``tag`` is nested in one of ``names`` (``role="main"`` counts as ``<main>``)."""
    return any(parent.name in names or _role(parent) == "main" for parent in tag.parents)


def is_form_provider_url(url: str) -> bool:
    """True for a scheduling/form provider URL (Calendly, HubSpot forms, Typeform ...).

    The provider must match at a host-label boundary, so ``local.com/`` is not ``cal.com/`` and
    ``evil.com/calendly.com`` is not Calendly.
    """
    return _form_provider_match(url) is not None


def _form_provider_match(url: str) -> re.Match[str] | None:
    """The provider match for an http(s), protocol-relative (``//js.hsforms.net/...``) or scheme-less URL."""
    url = url.strip()
    if _SCHEME_RE.match(url) is None:
        url = f"https://{url.lstrip('/')}"
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not host:
        return None
    target = f"{host}{parts.path}"
    return next(
        (
            match
            for match in _FORM_PROVIDER_RE.finditer(target)
            if match.start() < len(host) and (match.start() == 0 or host[match.start() - 1] == ".")
        ),
        None,
    )


def _link_context(anchor: Tag) -> str:
    """Nearest enclosing text that describes a link (e.g. the team card around a LinkedIn icon)."""
    own = " ".join(part for part in (_text_of(anchor), _attr(anchor, "aria-label"), _attr(anchor, "title")) if part)
    for depth, parent in enumerate(anchor.parents):
        if depth >= 6 or not isinstance(parent, Tag) or parent.name in ("body", "html", "[document]"):
            break
        text = _text_of(parent)
        if len(text) > 320:
            break
        if len(text) >= 6 and text != _text_of(anchor):
            return _squash(f"{text} {own}")[:240] if own and own not in text else text[:240]
    return own[:240]


# --------------------------------------------------------------------------------------
# Pass 1 - harvest
# --------------------------------------------------------------------------------------


def _simplify_jsonld(value: Any, depth: int = 0) -> Any:
    if isinstance(value, str):
        return _squash(value)[:400]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if depth >= 4:
        return None
    if isinstance(value, list):
        items = [_simplify_jsonld(item, depth + 1) for item in value[:15]]
        return [item for item in items if item not in (None, "", [], {})]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in _JSONLD_KEYS:
                simplified = _simplify_jsonld(item, depth + 1)
                if simplified not in (None, "", [], {}):
                    out[key] = simplified
        return out
    return None


def _jsonld_type(node: dict[str, Any]) -> str:
    raw = node.get("@type", "")
    return " ".join(str(item) for item in raw) if isinstance(raw, list) else str(raw)


def _collect_jsonld(value: Any, out: list[dict[str, Any]], depth: int = 0) -> None:
    if depth > 6 or len(out) >= 25:
        return
    if isinstance(value, list):
        for item in value:
            _collect_jsonld(item, out, depth + 1)
        return
    if not isinstance(value, dict):
        return
    if _JSONLD_TYPE_RE.search(_jsonld_type(value)):
        simplified = _simplify_jsonld(value)
        if isinstance(simplified, dict) and len(simplified) > 1 and simplified not in out:
            out.append(simplified)
        return
    for key in ("@graph", "mainEntity", "about", "publisher", "author", "itemListElement", "item"):
        if key in value:
            _collect_jsonld(value[key], out, depth + 1)


def _parse_jsonld_blocks(soup: BeautifulSoup) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for script in _tags(soup, "script"):
        if "ld+json" not in _attr(script, "type").lower():
            continue
        raw = (script.string or script.get_text() or "").strip()
        raw = re.sub(r"^\s*(?:<!--|//<!\[CDATA\[|<!\[CDATA\[)|(?:-->|//\]\]>|\]\]>)\s*$", "", raw).strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            continue
        _collect_jsonld(payload, found)
    return found


def _meta_content(soup: BeautifulSoup, **attrs: str) -> str:
    criteria: dict[str, Any] = dict(attrs)
    node = soup.find("meta", attrs=criteria)
    return _squash(_attr(node, "content")) if isinstance(node, Tag) else ""


def _detect_contact_form(soup: BeautifulSoup, html: str) -> str | None:
    for form in _tags(soup, "form"):
        if _role(form) == "search":
            continue
        inputs = _tags(form, "input", "textarea", "select")
        visible = [
            node
            for node in inputs
            if _attr(node, "type").lower() not in ("hidden", "submit", "button", "search", "checkbox", "radio")
        ]
        has_email = any(
            _attr(node, "type").lower() == "email" or "email" in _attr(node, "name").lower() for node in visible
        )
        has_message = any(node.name == "textarea" for node in visible)
        if has_email and (has_message or len(visible) >= 3):
            return "native"
    for frame in _tags(soup, "iframe", "script"):
        source = _attr(frame, "src") or _attr(frame, "data-src")
        match = _form_provider_match(source) if source else None
        if match:
            return f"embedded:{match.group(0).split('/')[0]}"
    if "hbspt.forms.create" in html:
        return "embedded:hsforms.net"
    return None


def _footer_snippets(soup: BeautifulSoup) -> list[str]:
    snippets: dict[str, None] = {}
    containers = _tags(soup, "footer", "address")
    containers += [node for node in _tags(soup) if _role(node) == "contentinfo"]
    for container in containers:
        for line in container.get_text("\n").splitlines():
            text = _squash(line)
            if 6 <= len(text) <= 220 and _LEGAL_HQ_RE.search(text):
                snippets.setdefault(text, None)
            if len(snippets) >= 8:
                return list(snippets)
    return list(snippets)


def _same_site(host: str, page_host: str) -> bool:
    return strip_www(host) == strip_www(page_host)


def harvest_page(html: str, page_url: str, scope: DomainScope | None = None) -> PageHarvest:
    """Pass 1: save contacts, social links, JSON-LD and zone-tagged links from the untouched DOM."""
    soup = _parse(html)
    harvest = PageHarvest(url=page_url)
    page_host = (urlsplit(page_url).hostname or "").lower()

    title = soup.find("title")
    harvest.title = _text_of(title)[:300] if isinstance(title, Tag) else ""
    harvest.meta_description = _meta_content(soup, name="description")[:600]
    harvest.og_description = _meta_content(soup, property="og:description")[:600]
    harvest.site_name = _meta_content(soup, property="og:site_name")[:120]
    harvest.json_ld = _parse_jsonld_blocks(soup)

    emails: dict[str, HarvestedEmail] = {}
    phones: dict[str, None] = {}
    profiles: dict[str, SocialLink] = {}
    socials: dict[str, SocialLink] = {}
    careers: dict[str, LinkRef] = {}
    forms: dict[str, LinkRef] = {}
    internal: dict[str, LinkRef] = {}
    # Keys of nav/footer and key-path links: they keep their place even when the body links to hundreds of posts.
    reserved: set[str] = set()
    url_index: dict[str, str] = {}

    def remember_url(url: str) -> None:
        key = evidence_key(url)
        if key:
            url_index.setdefault(key, url)

    def remember_email(address: str, origin: EmailOrigin, zone: Zone | None) -> None:
        address = address.strip().lower()
        if address and is_plausible_email(address):
            emails.setdefault(address, HarvestedEmail(address, origin, zone))

    def remember_social(url: str, zone: Zone, text: str, context: str) -> None:
        platform = classify_social(url)
        key = evidence_key(url)
        if platform is None or key is None:
            return
        link = SocialLink(platform, url, zone, text[:120], context)
        if platform == "linkedin_profile":
            profiles.setdefault(key, link)
        else:
            socials.setdefault(key, link)

    def is_internal(url: str, host: str) -> bool:
        return scope.url_in_scope(url) if scope is not None else _same_site(host, page_host)

    def remember_form(url: str, text: str, zone: Zone) -> None:
        url = url.split("#", 1)[0]
        forms.setdefault(evidence_key(url) or url, LinkRef(url, text[:120], zone))

    for anchor in _tags(soup, "a"):
        href = _attr(anchor, "href")
        if not href or href.startswith(("#", "javascript:", "data:")):
            continue
        lowered = href.lower()
        zone = _zone_of(anchor)
        if lowered.startswith("mailto:"):
            for address in unquote(href[7:].split("?", 1)[0]).split(","):
                remember_email(address, "mailto", zone)
            continue
        if lowered.startswith("tel:"):
            number = _squash(unquote(href[4:]))
            if sum(char.isdigit() for char in number) >= 7:
                phones.setdefault(number, None)
            continue
        if lowered.startswith(("sms:", "whatsapp:", "skype:", "blob:", "about:")):
            continue
        try:
            absolute = urljoin(page_url, href)
            parts = urlsplit(absolute)
        except ValueError:
            continue
        host = (parts.hostname or "").lower()
        if parts.scheme not in ("http", "https") or not host:
            continue
        remember_url(absolute)
        text = _text_of(anchor) or _attr(anchor, "aria-label") or _attr(anchor, "title")
        if classify_social(absolute) is not None:
            remember_social(absolute, zone, text, _link_context(anchor))
            continue
        if _ATS_HOST_RE.search(host):
            careers.setdefault(absolute, LinkRef(absolute, text[:120], zone))
            continue
        if not is_internal(absolute, host):
            if is_form_provider_url(absolute):
                remember_form(absolute, text, zone)
            continue
        reserve = zone in ("nav", "footer") or bool(_KEY_INTERNAL_PATH_RE.search(parts.path))
        if reserve and len(reserved) >= _MAX_LINKS:
            continue
        if not reserve and len(internal) - len(reserved) >= _MAX_LINKS:
            continue
        try:
            canonical = canonicalize_url(absolute)
            key = canonical_key(canonical)
        except ValueError:
            continue
        existing = internal.get(key)
        # Prefer the richest label; a nav/footer sighting is kept as the zone because it signals site structure.
        if existing is None:
            internal[key] = LinkRef(canonical, text[:120], zone)
        elif not existing.text and text:
            internal[key] = LinkRef(canonical, text[:120], existing.zone)
        if reserve:
            reserved.add(key)

    for frame in _tags(soup, "iframe"):  # an embedded Calendly/HubSpot/Typeform widget is a form link too
        source = _attr(frame, "src") or _attr(frame, "data-src")
        if not source:
            continue
        try:
            absolute = urljoin(page_url, source)
            host = (urlsplit(absolute).hostname or "").lower()
        except ValueError:
            continue
        if is_form_provider_url(absolute) and not is_internal(absolute, host):
            remember_url(absolute)
            remember_form(absolute, _attr(frame, "title"), _zone_of(frame))

    for node in _tags(soup):
        encoded = _attr(node, "data-cfemail")
        if encoded:
            decoded = decode_cfemail(encoded)
            if decoded:
                emails.setdefault(decoded, HarvestedEmail(decoded, "cfemail", _zone_of(node)))

    jsonld_text = json.dumps(harvest.json_ld, ensure_ascii=False) if harvest.json_ld else ""
    for address in extract_emails(jsonld_text):
        remember_email(address, "jsonld", None)
    for url in extract_urls(jsonld_text):
        remember_url(url)
        remember_social(url, "body", "", "json-ld sameAs")

    harvest.footer_snippets = _footer_snippets(soup)
    harvest.contact_form = _detect_contact_form(soup, html)

    # Visible text of every zone (nav and footer included) - the verifier's evidence for names and phrases.
    for node in _tags(soup, "script", "style", "noscript", "template", "svg"):
        if not node.decomposed:
            node.decompose()
    for comment in soup.find_all(string=lambda value: isinstance(value, Comment)):
        comment.extract()
    harvest.visible_text = _squash(soup.get_text(" "))[:_MAX_VISIBLE_TEXT_CHARS]
    for address in extract_emails(harvest.visible_text):
        remember_email(address, "text", None)

    # Inline JSON (e.g. Next.js payloads) often carries contact data that never renders as a link.
    unescaped = unescape_markup(html)
    for address in extract_emails(unescaped):
        remember_email(address, "raw_html", None)
    for url in extract_urls(unescaped):
        remember_url(url)
        if classify_social(url) is not None:
            remember_social(url, "body", "", "")

    harvest.emails = list(emails.values())
    harvest.phones = list(phones)
    harvest.linkedin_profiles = list(profiles.values())
    harvest.social_links = list(socials.values())
    harvest.careers_links = list(careers.values())[:10]
    harvest.form_links = list(forms.values())[:10]
    ordinary_room = _MAX_LINKS - len(reserved)
    links: list[LinkRef] = []
    for key, link in internal.items():  # document order; ordinary links fill whatever the reserved ones leave
        if key in reserved:
            links.append(link)
        elif ordinary_room > 0:
            links.append(link)
            ordinary_room -= 1
    harvest.internal_links = links
    harvest.url_index = url_index
    return harvest


# --------------------------------------------------------------------------------------
# Pass 2 - strip noise and render Markdown
# --------------------------------------------------------------------------------------


def _is_hidden(tag: Tag) -> bool:
    if _attr(tag, "aria-hidden").lower() == "true" or tag.has_attr("hidden"):
        return True
    style = _attr(tag, "style")
    return bool(style) and bool(_HIDDEN_STYLE_RE.search(style))


def _is_modal(tag: Tag) -> bool:
    return _role(tag) in ("dialog", "alertdialog") or _attr(tag, "aria-modal").lower() == "true"


def _is_consent_ui(tag: Tag) -> bool:
    if tag.name in ("html", "body", "main", "article"):
        return False
    if _is_modal(tag):
        return True
    marker = f"{_attr(tag, 'id')} {_attr(tag, 'class')}"
    if not marker.strip() or not _CONSENT_RE.search(marker) or len(tag.get_text()) >= 2500:
        return False
    # Inside <main>/<article> a cookie/consent class is usually content (a cookie-policy table, a privacy
    # article), so there it only counts when its container is a modal.
    for parent in tag.parents:
        if parent.name in _CONTENT_ROOTS or _role(parent) == "main":
            return False
        if _is_modal(parent):
            return True
    return True


def _form_placeholder(soup: BeautifulSoup, form: Tag) -> Tag:
    labels: dict[str, None] = {}
    for node in _tags(form, "label", "input", "textarea", "select"):
        label = _text_of(node) if node.name == "label" else (_attr(node, "placeholder") or _attr(node, "name"))
        if node.name != "label" and _attr(node, "type").lower() in ("hidden", "submit", "button"):
            continue
        label = label[:40]
        if label:
            labels.setdefault(label, None)
        if len(labels) >= 8:
            break
    paragraph = soup.new_tag("p")
    paragraph.string = f"[Form on this page - fields: {', '.join(labels)}]" if labels else "[Form on this page]"
    return paragraph


def strip_noise(soup: BeautifulSoup) -> None:
    """Remove everything that carries no lead signal. Mutates ``soup`` in place."""
    for comment in soup.find_all(string=lambda value: isinstance(value, Comment)):
        comment.extract()
    for form in _tags(soup, "form"):
        if not form.decomposed:
            form.replace_with(_form_placeholder(soup, form))
    for node in _tags(soup, *_NOISE_TAGS):
        if not node.decomposed:
            node.decompose()
    for node in _tags(soup):
        if node.decomposed or node.name in ("html", "body"):
            continue
        if _is_hidden(node) or _is_consent_ui(node):
            node.decompose()
    for node in _tags(soup, "nav", "footer"):
        if not node.decomposed:
            node.decompose()
    for node in _tags(soup):
        if node.decomposed:
            continue
        role = _role(node)
        if role in ("navigation", "contentinfo", "search"):
            node.decompose()
        elif (
            (node.name == "header" or role == "banner")
            and node.find("h1") is None
            and not _inside(node, _SECTIONING_ROOTS)
        ):
            # A header that holds the hero <h1> is content; a top-level header without one is site chrome.
            # Article/section headers (title, byline, author role) are content too.
            node.decompose()


class _MarkdownRenderer:
    def __init__(self, page_url: str, scope: DomainScope | None) -> None:
        self._page_url = page_url
        self._scope = scope
        self._page_host = (urlsplit(page_url).hostname or "").lower()

    # -- inline ---------------------------------------------------------------------------
    def inline(self, node: PageElement) -> str:
        if isinstance(node, Comment):
            return ""
        if isinstance(node, NavigableString):
            return _SPACE_RE.sub(" ", str(node).replace("\n", " "))
        if not isinstance(node, Tag):
            return ""
        name = node.name
        if name == "br":
            return "\n"
        if name == "a":
            return self._link(node)
        inner = "".join(self.inline(child) for child in node.children)
        if name in ("strong", "b"):
            stripped = inner.strip()
            return f" **{stripped}** " if stripped and "**" not in stripped else inner
        if name in ("code", "kbd", "samp"):
            stripped = inner.strip()
            return f"`{stripped}`" if stripped and "`" not in stripped else inner
        if name not in _INLINE_TAGS:
            return f" {inner} "
        return inner

    def _inline_text(self, node: PageElement) -> str:
        text = _ZERO_WIDTH_RE.sub("", self.inline(node))
        lines = [_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
        return "\n".join(line for line in lines if line)

    def _link(self, anchor: Tag) -> str:
        text = _squash("".join(self.inline(child) for child in anchor.children))
        href = _attr(anchor, "href")
        if not href:
            return text
        lowered = href.lower()
        if lowered.startswith("mailto:"):
            address = unquote(href[7:].split("?", 1)[0]).strip()
            if not address:
                return text
            return address if not text or text.lower() == address.lower() else f"[{text}](mailto:{address})"
        if lowered.startswith("tel:"):
            number = unquote(href[4:]).strip()
            return number if not text or text == number else f"{text} ({number})"
        if lowered.startswith(("#", "javascript:", "data:")):
            return text
        try:
            absolute = urljoin(self._page_url, href)
            parts = urlsplit(absolute)
        except ValueError:
            return text
        host = (parts.hostname or "").lower()
        if classify_social(absolute) in ("linkedin_profile", "linkedin_company"):
            # Icon-only links carry their meaning in aria-label/title; tracking parameters are dropped.
            label = text or _attr(anchor, "aria-label") or _attr(anchor, "title") or "LinkedIn"
            return f"[{label}]({absolute.split('?', 1)[0].split('#', 1)[0]})"
        internal = self._scope.url_in_scope(absolute) if self._scope else _same_site(host, self._page_host)
        if internal and text and _KEY_INTERNAL_PATH_RE.search(parts.path):
            return f"[{text}]({absolute})"
        if not internal and is_form_provider_url(absolute):
            # An off-site booking/contact form (Calendly, HubSpot, Typeform ...) is a contact point: keep its URL.
            label = text or _attr(anchor, "aria-label") or _attr(anchor, "title") or "form"
            return f"[{label}]({absolute.split('#', 1)[0]})"
        return text

    # -- block ----------------------------------------------------------------------------
    def blocks(self, node: Tag) -> list[str]:
        out: list[str] = []
        buffer: list[str] = []

        def flush() -> None:
            text = self._collapse_inline("".join(buffer))
            buffer.clear()
            if text:
                out.append(text)

        for child in node.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                buffer.append(self.inline(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            role = _role(child)
            if name in _INLINE_TAGS and role not in _TABLE_ROLES and not self._wraps_blocks(child):
                buffer.append(self.inline(child))
                continue
            flush()
            if name in _HEADING_LEVELS or role == "heading":
                level = _HEADING_LEVELS.get(name) or self._aria_level(child)
                text = _squash(self._inline_text(child).replace("\n", " ")).replace("**", "")
                if text:
                    out.append(f"{'#' * level} {text}")
            elif name in ("ul", "ol", "menu"):
                rendered = self._list(child, 0)
                if rendered:
                    out.append(rendered)
            elif name == "table" or role in _TABLE_ROLES:
                rendered = self._table(child)
                if rendered:
                    out.append(rendered)
            elif name == "blockquote":
                inner = self.blocks(child)
                if inner:
                    out.append("\n".join(f"> {line}" for block in inner for line in block.split("\n")))
            elif name == "pre":
                code = child.get_text().strip("\n")
                if code.strip():
                    out.append(f"```\n{code[:1200]}\n```")
            elif name == "dl":
                out.extend(self._definition_list(child))
            elif name == "hr":
                continue
            else:
                out.extend(self.blocks(child))
        flush()
        return out

    @staticmethod
    def _wraps_blocks(tag: Tag) -> bool:
        """True for an inline wrapper (typically a card-sized ``<a>``) that contains block-level children."""
        return any(isinstance(node, Tag) and node.name not in _INLINE_TAGS for node in tag.descendants)

    @staticmethod
    def _aria_level(tag: Tag) -> int:
        try:
            return min(6, max(1, int(_attr(tag, "aria-level") or "2")))
        except ValueError:
            return 2

    @staticmethod
    def _collapse_inline(text: str) -> str:
        text = _ZERO_WIDTH_RE.sub("", text)
        lines = [_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
        collapsed = "\n".join(line for line in lines if line)
        return re.sub(r" +([,.;:!?])", r"\1", collapsed)

    def _list(self, node: Tag, depth: int) -> str:
        ordered = node.name == "ol"
        lines: list[str] = []
        index = 0
        for item in node.children:
            if not isinstance(item, Tag):
                continue
            if item.name != "li":
                nested_blocks = self.blocks(item)
                lines.extend(f"{'  ' * depth}- {block.replace(chr(10), ' ')}" for block in nested_blocks)
                continue
            index += 1
            nested: list[str] = []
            for sub in [child for child in item.children if isinstance(child, Tag)]:
                if sub.name in ("ul", "ol", "menu"):
                    rendered = self._list(sub, depth + 1)
                    if rendered:
                        nested.append(rendered)
                    sub.extract()
            body = " ".join(block.replace("\n", " ") for block in self.blocks(item))
            body = re.sub(r"^#{1,6} ", "", _squash(body))
            marker = f"{index}." if ordered else "-"
            if body:
                lines.append(f"{'  ' * depth}{marker} {body}")
            lines.extend(nested)
        return "\n".join(lines)

    def _definition_list(self, node: Tag) -> list[str]:
        out: list[str] = []
        for child in _tags(node, "dt", "dd"):
            text = _squash(self._inline_text(child).replace("\n", " "))
            if text:
                out.append(f"**{text}**" if child.name == "dt" and "**" not in text else text)
        return out

    def _rows(self, table: Tag) -> list[list[str]]:
        rows: list[list[str]] = []
        if table.name == "table":
            row_nodes = [row for row in _tags(table, "tr") if row.find_parent("table") is table]
        else:
            row_nodes = [node for node in _tags(table) if _role(node) == "row"]
        for row in row_nodes:
            if table.name == "table":
                cell_nodes = [cell for cell in row.children if isinstance(cell, Tag) and cell.name in ("td", "th")]
            else:
                cell_nodes = [node for node in _tags(row) if _role(node) in _CELL_ROLES]
            cells = [_squash(self._inline_text(cell).replace("\n", " ")).replace("|", "\\|") for cell in cell_nodes]
            if any(cells):
                rows.append(cells)
        return rows

    def _table(self, table: Tag) -> str:
        """Render a GitHub-flavoured table; the first row becomes the header (pricing grids keep their columns)."""
        rows = self._rows(table)
        if not rows:
            return ""
        width = max(len(cells) for cells in rows)
        if width < 2:
            return "\n".join(cells[0] for cells in rows if cells and cells[0])
        padded = [cells + [""] * (width - len(cells)) for cells in rows]
        header, body = padded[0], padded[1:]
        lines = [f"| {' | '.join(header)} |", f"| {' | '.join(['---'] * width)} |"]
        lines.extend(f"| {' | '.join(row)} |" for row in body)
        return "\n".join(lines)


def normalize_markdown(blocks: list[str]) -> str:
    """Join rendered blocks, dropping empty/symbol-only blocks and immediate repeats (carousels)."""
    cleaned: list[str] = []
    for block in blocks:
        text = "\n".join(line.rstrip() for line in block.split("\n")).strip()
        if not text or not re.search(r"[A-Za-z0-9]", text):
            continue
        if cleaned and cleaned[-1] == text:
            continue
        cleaned.append(text)
    return "\n\n".join(cleaned)


def clean_to_markdown(html: str, page_url: str, scope: DomainScope | None = None) -> str:
    """Pass 2: strip noise from the DOM and render the remainder as compact Markdown."""
    soup = _parse(html)
    strip_noise(soup)
    root = soup.body if isinstance(soup.body, Tag) else soup
    renderer = _MarkdownRenderer(page_url, scope)
    return normalize_markdown(renderer.blocks(root))


# --------------------------------------------------------------------------------------
# Cross-page de-duplication
# --------------------------------------------------------------------------------------


def split_blocks(markdown: str) -> list[str]:
    return [block for block in re.split(r"\n\s*\n", markdown) if block.strip()]


def _block_fingerprint(block: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", block.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def content_fingerprint(markdown: str) -> str:
    """SHA-256 of the whitespace/case-normalised page text - identical pages collide whatever their URL."""
    normalized = re.sub(r"\s+", " ", markdown.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def drop_orphan_headings(blocks: list[str]) -> list[str]:
    """Remove headings left with no content after de-duplication (next block is a same/higher-level heading)."""
    out: list[str] = []
    for index, block in enumerate(blocks):
        match = _HEADING_LINE_RE.match(block) if "\n" not in block else None
        if match is None:
            out.append(block)
            continue
        level = len(match.group(1))
        following = blocks[index + 1] if index + 1 < len(blocks) else None
        next_match = _HEADING_LINE_RE.match(following) if following and "\n" not in following else None
        if following is None or (next_match is not None and len(next_match.group(1)) <= level):
            if level == 1:
                out.append(block)  # the page title is kept even when everything under it was boilerplate
            continue
        out.append(block)
    return out


class BlockDeduper:
    """Hashes normalised text blocks across the pages of one domain so repeated banners appear once."""

    def __init__(self, min_chars: int = 40) -> None:
        self._min_chars = min_chars
        self._seen: set[str] = set()
        self.dropped_blocks: int = 0
        self.dropped_chars: int = 0

    def filter(self, markdown: str) -> tuple[str, int]:
        kept: list[str] = []
        dropped = 0
        for block in split_blocks(markdown):
            if len(re.sub(r"\s+", " ", block).strip()) < self._min_chars:
                kept.append(block)
                continue
            fingerprint = _block_fingerprint(block)
            if fingerprint in self._seen:
                dropped += 1
                self.dropped_chars += len(block)
                continue
            self._seen.add(fingerprint)
            kept.append(block)
        self.dropped_blocks += dropped
        return "\n\n".join(drop_orphan_headings(kept)), dropped


# --------------------------------------------------------------------------------------
# Token budgeting
# --------------------------------------------------------------------------------------


def _split_sections(markdown: str) -> list[str]:
    sections: list[list[str]] = [[]]
    for block in split_blocks(markdown):
        if _HEADING_LINE_RE.match(block) and sections[-1]:
            sections.append([])
        sections[-1].append(block)
    return ["\n\n".join(section) for section in sections if section]


def _truncate_to_tokens(text: str, budget: int, estimator: TokenEstimator) -> str:
    """Cut at a block (then line) boundary so the kept part stays within ``budget`` estimated tokens."""
    if budget <= 0:
        return ""
    kept: list[str] = []
    used = 0
    for block in split_blocks(text):
        cost = estimator.count(block) + 1
        if used + cost > budget:
            remaining_lines: list[str] = []
            for line in block.split("\n"):
                line_cost = estimator.count(line) + 1
                if used + line_cost > budget:
                    break
                remaining_lines.append(line)
                used += line_cost
            if remaining_lines:
                kept.append("\n".join(remaining_lines))
            break
        kept.append(block)
        used += cost
    if not kept:
        approx_chars = max(80, budget * 4)
        return text[:approx_chars].rsplit(" ", 1)[0]
    return "\n\n".join(kept)


def fit_to_token_budget(
    markdown: str,
    budget_tokens: int,
    estimator: TokenEstimator,
    keywords: tuple[str, ...] = DEFAULT_SIGNAL_KEYWORDS,
    head_fraction: float = 0.35,
) -> BudgetResult:
    """Fit a page into ``budget_tokens`` without blind tail truncation.

    The head of the page (hero + first sections, ``head_fraction`` of the budget) is always kept. The rest of
    the budget goes to the remaining sections ranked by how many signal keywords they contain, so a
    leadership or pricing block near the bottom survives while mid-page marketing filler is dropped. Kept
    sections stay in document order with an explicit omission marker between gaps. When the first section
    alone overflows its share, it grows into whatever budget the ranked sections leave unspent (single-section
    and sparse pages would otherwise use only ``head_fraction`` of the budget).
    """
    sections = _split_sections(markdown)
    if estimator.count(markdown) <= budget_tokens or not sections:
        return BudgetResult(markdown, False, len(sections), len(sections))

    # Acronyms match whole words (or their plural) only, so "coo" does not fire on "cookie" nor "cto" on "director".
    pattern = re.compile(
        "|".join(rf"\b{re.escape(keyword)}s?\b" if len(keyword) <= 3 else re.escape(keyword) for keyword in keywords),
        re.IGNORECASE,
    )
    costs = [estimator.count(section) + 2 for section in sections]
    chosen: dict[int, str] = {}
    used = 0

    head_budget = max(1, int(budget_tokens * head_fraction))
    index = 0
    while index < len(sections) and used + costs[index] <= head_budget:
        chosen[index] = sections[index]
        used += costs[index]
        index += 1
    head_cut: str | None = None  # set when even the first section overflows the head budget
    if not chosen:
        head_cut = _truncate_to_tokens(sections[0], head_budget, estimator)
        chosen[0] = f"{head_cut}\n\n{_SECTION_TRUNCATED}"
        used += estimator.count(chosen[0]) + 2

    def score(position: int) -> tuple[int, int]:
        hits = [match.group(0).lower() for match in pattern.finditer(sections[position])]
        return (len(set(hits)) * 3 + min(len(hits), 10), -position)

    remaining = sorted((pos for pos in range(len(sections)) if pos not in chosen), key=score, reverse=True)
    for position in remaining:
        available = budget_tokens - used
        if available < 40:
            break
        if costs[position] <= available:
            chosen[position] = sections[position]
            used += costs[position]
        elif score(position)[0] > 0 and available >= 120:
            partial = _truncate_to_tokens(sections[position], available - 12, estimator)
            if partial:
                chosen[position] = f"{partial}\n\n{_SECTION_TRUNCATED}"
                used += estimator.count(chosen[position]) + 2
            break

    text = _join_chosen_sections(chosen, len(sections))
    spare = budget_tokens - estimator.count(text)
    if head_cut is not None and spare > 0:
        head = _truncate_to_tokens(sections[0], estimator.count(head_cut) + spare, estimator)
        if len(head) > len(head_cut):
            chosen[0] = f"{head}\n\n{_SECTION_TRUNCATED}"
            text = _join_chosen_sections(chosen, len(sections))
    return BudgetResult(text, True, len(chosen), len(sections))


def _join_chosen_sections(chosen: dict[int, str], total: int) -> str:
    """Kept sections in document order, with an omission marker for every gap."""
    parts: list[str] = []
    previous = -1
    for position in sorted(chosen):
        gap = position - previous - 1
        if gap > 0:
            parts.append(f"[... {gap} lower-signal section(s) omitted ...]")
        parts.append(chosen[position])
        previous = position
    trailing = total - 1 - previous
    if trailing > 0:
        parts.append(f"[... {trailing} lower-signal section(s) omitted ...]")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------------------
# Pipeline entry point
# --------------------------------------------------------------------------------------


def process_page(
    html: str,
    page_url: str,
    estimator: TokenEstimator,
    scope: DomainScope | None = None,
    deduper: BlockDeduper | None = None,
    known_fingerprints: frozenset[str] | set[str] = frozenset(),
) -> ProcessedPage:
    """Run Pass 1 + Pass 2 (+ cross-page de-duplication) on one page and measure the compression.

    A page whose cleaned content hashes to one of ``known_fingerprints`` is flagged ``duplicate`` and is not
    fed to the block de-duplicator, so a redirect or soft-404 copy of an earlier page costs no tokens.
    """
    harvest = harvest_page(html, page_url, scope)
    markdown = clean_to_markdown(html, page_url, scope)
    fingerprint = content_fingerprint(markdown)
    duplicate = fingerprint in known_fingerprints
    dropped = 0
    if deduper is not None and not duplicate:
        markdown, dropped = deduper.filter(markdown)
    metrics = PageMetrics(
        url=page_url,
        raw_html_bytes=len(html.encode("utf-8", errors="replace")),
        clean_markdown_chars=len(markdown),
        raw_tokens_est=estimator.count(html),
        clean_tokens_est=estimator.count(markdown),
    )
    return ProcessedPage(harvest, markdown, metrics, fingerprint, dropped, duplicate)
