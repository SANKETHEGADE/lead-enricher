"""Site discovery: robots.txt, sitemap.xml, llms.txt, and ranking of candidate pages.

The navigator's ``discover_site_map`` tool uses this module to turn "a domain" into a short, ranked list of
pages worth visiting. Sources, in order of trust: links in the rendered homepage (zone-tagged), the sitemap,
``/llms.txt``, and finally the conventional high-signal paths probed with a cheap HTTP request.
"""

from __future__ import annotations

import asyncio
import html as html_lib
import re
from dataclasses import dataclass, field
from typing import Final, get_args
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from lead_enricher.schemas import PageType, Priority
from lead_enricher.scraper.browser import BLOCKED_STATUSES, PageFetcher
from lead_enricher.scraper.cleaner import LinkRef
from lead_enricher.scraper.urls import DomainScope, canonical_key, canonicalize_url

HIGH_SIGNAL_PATHS: Final[tuple[str, ...]] = (
    "/about",
    "/company",
    "/team",
    "/leadership",
    "/contact",
    "/pricing",
    "/security",
)
PAGE_TYPES: Final[frozenset[str]] = frozenset(get_args(PageType))
_MAX_SITEMAP_URLS: Final[int] = 5_000
_MAX_CHILD_SITEMAPS: Final[int] = 3
_PROBE_CONCURRENCY: Final[int] = 6

_LOC_RE: Final[re.Pattern[str]] = re.compile(
    r"<loc>\s*(?:<!\[CDATA\[)?\s*(.*?)\s*(?:\]\]>)?\s*</loc>", re.IGNORECASE | re.DOTALL
)
_MD_LINK_RE: Final[re.Pattern[str]] = re.compile(r"\[([^\]]{1,160})\]\(\s*(<?[^)\s>]+>?)[^)]*\)")
_LOW_VALUE_SITEMAP_RE: Final[re.Pattern[str]] = re.compile(
    r"post|blog|docs|tag|categor|author|product-|changelog|integration|template|glossary|video", re.IGNORECASE
)
_HIGH_VALUE_SITEMAP_RE: Final[re.Pattern[str]] = re.compile(r"page|company|core|static", re.IGNORECASE)
_SITEMAP_SHARD_RE: Final[re.Pattern[str]] = re.compile(r"(\d{1,9})\.xml(?:\.gz)?$", re.IGNORECASE)
# A path nobody linked to and the plain-HTTP probe could not confirm ranks below the same page type found on
# the site (and never reaches "high" priority).
_GUESS_PENALTY: Final[float] = 3.0

# (pattern over the URL path, page type, base score). First match wins, so order = precedence.
_RAW_PATH_RULES: Final[tuple[tuple[str, PageType, float], ...]] = (
    (r"/(?:leadership|management|executives?|founders?|board|our-leadership)(?:[/-]|$)", "leadership", 10.0),
    (r"/(?:team|people|our-team|meet-the-team|who-we-are)(?:[/-]|$)", "team", 10.0),
    (r"/(?:about|about-us|company|our-story|story|mission)(?:[/-]|$)", "about", 10.0),
    (
        r"/(?:contact|contact-us|contact-sales|talk-to-sales|get-in-touch|sales|demo|request-demo)(?:[/-]|$)",
        "contact",
        9.0,
    ),
    (r"/(?:pricing|plans)(?:[/-]|$)", "pricing", 8.0),
    (r"/(?:security|trust|trust-center|compliance)(?:[/-]|$)", "security", 7.0),
    (r"/(?:imprint|impressum)(?:[/-]|$)", "legal", 6.5),
    (r"/(?:customers|case-studies|customer-stories)(?:[/-]|$)", "customers", 6.0),
    (r"/(?:press|newsroom|media|media-kit|brand)(?:[/-]|$)", "press", 5.0),
    (r"/(?:enterprise|solutions|use-cases|industries|startups)(?:[/-]|$)", "product", 5.0),
    (r"/(?:careers|jobs|join-us)(?:[/-]|$)", "careers", 4.0),
    (r"/(?:product|products|platform|features)(?:[/-]|$)", "product", 4.0),
    (r"/(?:legal|privacy|privacy-policy|terms|terms-of-service)(?:[/-]|$)", "legal", 3.0),
)
_PATH_RULES: Final[tuple[tuple[re.Pattern[str], PageType, float], ...]] = tuple(
    (re.compile(pattern, re.IGNORECASE), page_type, score) for pattern, page_type, score in _RAW_PATH_RULES
)
_SOURCE_BONUS: Final[dict[str, float]] = {
    "nav": 2.0,
    "footer": 2.0,
    "header": 1.5,
    "main": 0.5,
    "body": 0.5,
    "llms": 1.0,
}


@dataclass(slots=True)
class Candidate:
    url: str
    page_type: PageType
    score: float
    sources: list[str] = field(default_factory=list)
    label: str = ""
    priority: Priority = "medium"
    reason: str = ""

    @property
    def key(self) -> str:
        return canonical_key(self.url)


@dataclass(slots=True)
class TextResources:
    robots: RobotFileParser | None = None
    robots_found: bool = False
    sitemap_urls: list[str] = field(default_factory=list)
    sitemaps_read: list[str] = field(default_factory=list)
    llms_text: str = ""
    llms_url: str = ""
    llms_links: list[tuple[str, str]] = field(default_factory=list)
    # Child / robots-declared sitemaps queued by read_root_resources for read_child_sitemaps.
    pending_sitemaps: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SiteMap:
    domain: str
    homepage_url: str
    homepage_status: str
    blocked: bool
    candidates: list[Candidate] = field(default_factory=list)
    sitemap_url_count: int = 0
    llms_txt_found: bool = False
    robots_found: bool = False
    triaged: bool = False
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------------------


def parse_sitemap(xml: str) -> tuple[list[str], list[str]]:
    """Return ``(page_urls, child_sitemap_urls)`` from a urlset or sitemap index (tolerates truncated XML)."""
    locations = [html_lib.unescape(match.group(1)).strip() for match in _LOC_RE.finditer(xml)]
    locations = [loc for loc in locations if loc.startswith(("http://", "https://"))]
    is_index = "<sitemapindex" in xml.lower()
    pages: list[str] = []
    children: list[str] = []
    for location in locations:
        path = urlsplit(location).path.lower()
        if is_index or path.endswith((".xml", ".xml.gz")):
            children.append(location)
        else:
            pages.append(location)
    return pages[:_MAX_SITEMAP_URLS], children


def _child_sitemap_rank(url: str) -> tuple[bool, bool, int, str]:
    """Sort key for child sitemaps: page/company/core/static first, numbered shards next, blog/docs/posts last.

    Only the path is inspected, so a host such as ``postman.com`` or ``pagerduty.com`` is not "post"/"page".
    """
    path = urlsplit(url).path.lower()
    shard = _SITEMAP_SHARD_RE.search(path)
    return (
        bool(_LOW_VALUE_SITEMAP_RE.search(path)),
        not _HIGH_VALUE_SITEMAP_RE.search(path),
        int(shard.group(1)) if shard else -1,  # unnumbered before sitemap-1.xml, sitemap-1 before sitemap-12
        url,
    )


def parse_robots(text: str) -> tuple[RobotFileParser, list[str]]:
    parser = RobotFileParser()
    parser.parse(text.splitlines())
    return parser, list(parser.site_maps() or [])


def parse_llms_txt(text: str, base_url: str) -> list[tuple[str, str]]:
    """Markdown links listed in an ``llms.txt`` file as ``(absolute_url, label)`` pairs."""
    links: dict[str, str] = {}
    for match in _MD_LINK_RE.finditer(text):
        label, target = match.group(1).strip(), match.group(2).strip("<>")
        try:
            url = canonicalize_url(target, base=base_url)
        except ValueError:
            continue
        links.setdefault(url, label)
    return list(links.items())


def classify_path(url: str) -> tuple[PageType, float]:
    """Score a URL by its path alone: page type plus a base score, discounted for depth."""
    path = urlsplit(url).path or "/"
    depth = len([segment for segment in path.split("/") if segment])
    for pattern, page_type, score in _PATH_RULES:
        if pattern.search(path):
            return page_type, score - 1.5 * max(0, depth - 2) - (0.5 if depth == 2 else 0.0)
    return "other", 1.0 - 0.5 * max(0, depth - 1)


def priority_for(score: float) -> Priority:
    if score >= 8.0:
        return "high"
    if score >= 4.5:
        return "medium"
    return "low"


# --------------------------------------------------------------------------------------
# Candidate assembly
# --------------------------------------------------------------------------------------


def build_candidates(
    scope: DomainScope,
    *,
    homepage_links: list[LinkRef],
    sitemap_urls: list[str],
    llms_links: list[tuple[str, str]],
    probe_results: dict[str, int | None],
    exclude_keys: set[str],
    limit: int,
) -> list[Candidate]:
    """Merge every discovery source into one ranked, de-duplicated, scope-checked candidate list."""
    merged: dict[str, Candidate] = {}

    def add(url: str, source: str, label: str = "", bonus: float = 0.0) -> None:
        decision = scope.check(url)
        if not decision.allowed:
            return
        key = canonical_key(decision.url)
        if key in exclude_keys:
            return
        page_type, base = classify_path(decision.url)
        existing = merged.get(key)
        if existing is None:
            merged[key] = Candidate(decision.url, page_type, base + bonus, [source], label[:80])
            return
        if source not in existing.sources and source != "guess":  # an unverified guess corroborates nothing
            existing.sources.append(source)
            existing.score += bonus if bonus > 0 else 0.25  # corroboration by a second source
        if not existing.label and label:
            existing.label = label[:80]

    for link in homepage_links:
        add(link.url, link.zone, link.text, _SOURCE_BONUS.get(link.zone, 0.5))
    for url, label in llms_links:
        add(url, "llms", label, _SOURCE_BONUS["llms"])
    for url in sitemap_urls:
        page_type, _ = classify_path(url)
        depth = len([segment for segment in urlsplit(url).path.split("/") if segment])
        if page_type == "other" and depth > 1:
            continue  # deep, untyped sitemap entries are almost always posts or docs
        add(url, "sitemap")
    for url, status in probe_results.items():
        if status is not None and status < 400:
            add(url, "probe", bonus=0.5)
        elif status is None or status in BLOCKED_STATUSES:
            # The plain-HTTP probe was refused or unreachable: existence is unknown, so keep it as a guess
            # for the real browser to try. Definite 404/410s are dropped.
            add(url, "guess", bonus=-_GUESS_PENALTY)

    ranked = sorted(merged.values(), key=lambda item: (-item.score, len(item.url)))
    typed = [item for item in ranked if item.page_type != "other"]
    untyped = [item for item in ranked if item.page_type == "other"]
    selected = (typed + untyped)[:limit]
    for candidate in selected:
        candidate.priority = priority_for(candidate.score)
    return selected


# --------------------------------------------------------------------------------------
# Network-backed discovery
# --------------------------------------------------------------------------------------


async def read_text_resources(fetcher: PageFetcher, scope: DomainScope) -> TextResources:
    """Fetch robots.txt, sitemap.xml and llms.txt concurrently; follow a few child sitemaps."""
    resources = await read_root_resources(fetcher, scope)
    await read_child_sitemaps(fetcher, scope, resources)
    return resources


async def read_root_resources(fetcher: PageFetcher, scope: DomainScope) -> TextResources:
    """Fetch robots.txt, sitemap.xml and llms.txt concurrently.

    Child sitemaps are only queued: the caller fetches the homepage first, so a redirect to the site's real
    origin (:meth:`DomainScope.adopt_origin`) is known before :func:`read_child_sitemaps` filters them by
    scope. ``llms.txt`` links resolve against the URL the file was actually served from.
    """
    origin = scope.preferred_origin
    resources = TextResources()
    robots_res, sitemap_res, llms_res = await asyncio.gather(
        fetcher.fetch_text(f"{origin}/robots.txt", 300_000),
        fetcher.fetch_text(f"{origin}/sitemap.xml"),
        fetcher.fetch_text(f"{origin}/llms.txt", 400_000),
    )

    declared_sitemaps: list[str] = []
    if robots_res.ok:
        resources.robots, declared_sitemaps = parse_robots(robots_res.text)
        resources.robots_found = True
    else:
        resources.notes.append("robots.txt not available")

    if sitemap_res.ok:
        pages, children = parse_sitemap(sitemap_res.text)
        resources.sitemap_urls.extend(pages)
        resources.sitemaps_read.append(sitemap_res.final_url)
        resources.pending_sitemaps.extend(children)
    else:
        resources.pending_sitemaps.extend(declared_sitemaps)

    if llms_res.ok:
        resources.llms_text = llms_res.text
        resources.llms_url = llms_res.final_url
        resources.llms_links = parse_llms_txt(llms_res.text, llms_res.final_url)
    else:
        resources.notes.append("llms.txt not available")
    return resources


async def read_child_sitemaps(fetcher: PageFetcher, scope: DomainScope, resources: TextResources) -> None:
    """Read the best few queued child sitemaps that are in ``scope`` (once the homepage settled its origin)."""
    in_scope_children = {url for url in resources.pending_sitemaps if scope.url_in_scope(url)}
    resources.pending_sitemaps = []
    if not resources.sitemaps_read and not in_scope_children:
        resources.notes.append("sitemap.xml not available")
    children_to_read = sorted(in_scope_children, key=_child_sitemap_rank)[:_MAX_CHILD_SITEMAPS]
    if children_to_read:
        child_results = await asyncio.gather(*(fetcher.fetch_text(url) for url in children_to_read))
        for child in child_results:
            if not child.ok:
                continue
            pages, _ = parse_sitemap(child.text)
            resources.sitemap_urls.extend(pages)
            resources.sitemaps_read.append(child.final_url)
    resources.sitemap_urls = list(dict.fromkeys(resources.sitemap_urls))[:_MAX_SITEMAP_URLS]


async def probe_high_signal_paths(
    fetcher: PageFetcher, scope: DomainScope, known_keys: set[str]
) -> dict[str, int | None]:
    """HTTP-probe the conventional paths that no other source mentioned (404s are dropped later)."""
    targets: list[str] = []
    for path in HIGH_SIGNAL_PATHS:
        decision = scope.check(path)
        if decision.allowed and canonical_key(decision.url) not in known_keys:
            targets.append(decision.url)
    if not targets:
        return {}
    semaphore = asyncio.Semaphore(_PROBE_CONCURRENCY)

    async def probe(url: str) -> tuple[str, int | None]:
        async with semaphore:
            return url, await fetcher.probe(url)

    return dict(await asyncio.gather(*(probe(url) for url in targets)))
