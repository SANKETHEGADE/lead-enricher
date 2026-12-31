"""URL canonicalisation and the per-domain scope guard (the pipeline's SSRF boundary).

Every URL the model asks for - and every redirect hop the fetchers follow - passes through here, so a
prompt-injected ``fetch_page_playwright("http://169.254.169.254/...")`` is rejected before any request is
made.
"""

from __future__ import annotations

import ipaddress
import posixpath
import re
from dataclasses import dataclass, field
from typing import Final, Literal
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

RejectionReason = Literal[
    "empty",
    "unsupported_scheme",
    "credentials_in_url",
    "non_standard_port",
    "private_or_ip_host",
    "out_of_scope_domain",
    "binary_file",
    "auth_or_account_page",
    "dated_blog_archive",
    "docs_low_priority",
    "robots_disallowed",
]

TRACKING_PARAM_PREFIXES: Final[tuple[str, ...]] = ("utm_", "hsa_", "pk_", "mtm_")
TRACKING_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "gclid",
        "gclsrc",
        "dclid",
        "gbraid",
        "wbraid",
        "fbclid",
        "msclkid",
        "twclid",
        "ttclid",
        "li_fat_id",
        "igshid",
        "mc_cid",
        "mc_eid",
        "_hsenc",
        "_hsmi",
        "__hstc",
        "__hssc",
        "__hsfp",
        "hsctatracking",
        "_ga",
        "_gl",
        "ref",
        "ref_src",
        "referrer",
        "source",
        "campaign",
        "trk",
        "yclid",
        "s_kwcid",
        "vero_id",
        "oly_enc_id",
        "oly_anon_id",
    }
)

BINARY_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".avif",
        ".svg",
        ".ico",
        ".bmp",
        ".tiff",
        ".zip",
        ".gz",
        ".tgz",
        ".tar",
        ".rar",
        ".7z",
        ".dmg",
        ".exe",
        ".msi",
        ".pkg",
        ".deb",
        ".rpm",
        ".apk",
        ".mp3",
        ".mp4",
        ".m4a",
        ".mov",
        ".avi",
        ".webm",
        ".wav",
        ".ogg",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".css",
        ".js",
        ".mjs",
        ".map",
        ".json",
        ".csv",
        ".xls",
        ".xlsx",
        ".doc",
        ".docx",
        ".ppt",
        ".pptx",
        ".rss",
        ".atom",
    }
)

# Plain-text / XML resources the discovery step is allowed to read despite their extensions.
TEXT_RESOURCE_SUFFIXES: Final[tuple[str, ...]] = (
    "/llms.txt",
    "/llms-full.txt",
    "/robots.txt",
    ".xml",
    ".xml.gz",
)

_AUTH_SINK_RE: Final[re.Pattern[str]] = re.compile(
    r"/(?:login|log-in|signin|sign-in|signup|sign-up|register|registration|auth|oauth|sso|logout|log-out|"
    r"account|accounts|dashboard|cart|checkout|password|reset-password|forgot-password|unsubscribe|"
    r"wp-admin|wp-login\.php)(?:/|$)",
    re.IGNORECASE,
)
_DATED_BLOG_RE: Final[re.Pattern[str]] = re.compile(
    r"/(?:blog|news|posts?|articles?|changelog)/\d{4}(?:/|$)", re.IGNORECASE
)
_DOCS_RE: Final[re.Pattern[str]] = re.compile(r"/(?:docs|documentation|api-reference|reference)(?:/|$)", re.IGNORECASE)
_DOCS_HOST_RE: Final[re.Pattern[str]] = re.compile(r"^(?:docs|developer|developers|api|learning)\.", re.IGNORECASE)
_AUTH_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:app|auth|login|accounts?|dashboard|id|identity|signin|sso|console)\.", re.IGNORECASE
)
_HOST_LABEL_RE: Final[re.Pattern[str]] = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")
# Extensions of bare page filenames ("about.html", "contact.php"); none of them is a real top-level domain.
_PAGE_FILE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {"html", "htm", "shtml", "xhtml", "php", "asp", "aspx", "jsp", "cfm"}
)
_PRIVATE_HOST_SUFFIXES: Final[tuple[str, ...]] = (
    ".local",
    ".localhost",
    ".internal",
    ".intranet",
    ".lan",
    ".home",
    ".corp",
    ".test",
    ".invalid",
    ".example",
)


def strip_www(host: str) -> str:
    return host[4:] if host.startswith("www.") else host


# Second-level labels that sit under a country code (``acme.co.uk``) - enough for brand comparison without
# shipping the full public-suffix list.
_SECOND_LEVEL_SUFFIX_LABELS: Final[frozenset[str]] = frozenset(
    {"co", "com", "org", "net", "ac", "gov", "edu", "ne", "or", "go"}
)


def brand_label(host: str) -> str:
    """The registrable label of a host: ``www.getpostman.io`` -> ``getpostman``, ``acme.co.uk`` -> ``acme``."""
    labels = strip_www(host.lower().rstrip(".")).split(".")
    if len(labels) >= 3 and labels[-2] in _SECOND_LEVEL_SUFFIX_LABELS and len(labels[-1]) == 2:
        return labels[-3]
    return labels[-2] if len(labels) >= 2 else labels[0]


def brands_related(host_a: str, host_b: str) -> bool:
    """True when two hosts plausibly belong to the same company (``postman.com`` / ``getpostman.io``)."""
    first, second = (brand_label(host).replace("-", "") for host in (host_a, host_b))
    if first == second:
        return True
    shorter, longer = sorted((first, second), key=len)
    return len(shorter) >= 4 and shorter in longer


def is_ip_literal(host: str) -> bool:
    candidate = host.strip("[]")
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        pass
    else:
        return True
    # Legacy numeric host forms (decimal, hex, short dotted) that resolvers accept as IPv4.
    return bool(re.fullmatch(r"(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+)){0,3}", candidate, re.IGNORECASE))


def is_public_hostname(host: str) -> bool:
    """True for a syntactically valid, public-looking DNS name (never an IP literal or intranet name)."""
    host = host.lower().rstrip(".")
    if not host or len(host) > 253 or is_ip_literal(host):
        return False
    if host == "localhost" or host.endswith(_PRIVATE_HOST_SUFFIXES):
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    return all(_HOST_LABEL_RE.match(label) for label in labels) and not labels[-1].isdigit()


def is_public_http_url(url: str) -> bool:
    """Scheme/host/port/userinfo check applied to every outgoing request and redirect hop."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    if parts.username is not None or parts.password is not None:
        return False
    if port not in (None, 80, 443):
        return False
    return is_public_hostname(parts.hostname)


def normalize_domain(raw: str) -> str:
    """Turn user input (``https://www.Postman.com/pricing``) into a bare registrable host (``postman.com``)."""
    value = raw.strip().lower()
    if not value:
        raise ValueError("empty domain")
    if "://" not in value:
        value = f"https://{value}"
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise ValueError(f"not a valid domain: {raw!r}") from exc
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"credentials are not allowed in a domain: {raw!r}")
    host = strip_www((parts.hostname or "").rstrip("."))
    if not is_public_hostname(host):
        raise ValueError(f"not a public domain name: {raw!r}")
    return host


def _is_tracking_param(name: str) -> bool:
    lowered = name.lower()
    return lowered in TRACKING_PARAMS or lowered.startswith(TRACKING_PARAM_PREFIXES)


_SCHEME_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^([a-z][a-z0-9+-]*):(?!\d{1,5}(?:[/?#]|$))", re.IGNORECASE)


def explicit_scheme(value: str) -> str | None:
    """The scheme a string spells out (``mailto:``, ``javascript:``, ``https://``), or None for paths/hosts.

    ``postman.com:443/x`` and ``localhost:8080`` are host:port pairs, not schemes, so they return None.
    """
    match = _SCHEME_PREFIX_RE.match(value.strip())
    return match.group(1).lower() if match else None


def canonicalize_url(url: str, base: str | None = None) -> str:
    """Resolve ``url`` against ``base`` and normalise it into a fetchable canonical form.

    Lower-cases scheme and host, drops fragments, default ports, tracking parameters and trailing slashes,
    collapses duplicate slashes and dot segments, and sorts the remaining query parameters. The host keeps
    its ``www.`` prefix (some sites only serve one of the two); use :func:`canonical_key` for deduplication.
    Raises ``ValueError`` when the result is not an absolute http(s) URL.
    """
    candidate = url.strip()
    if not candidate:
        raise ValueError("empty URL")
    scheme_given = explicit_scheme(candidate)
    if scheme_given is not None and scheme_given not in ("http", "https"):
        raise ValueError(f"unsupported scheme: {scheme_given}")
    if base:
        candidate = urljoin(base, candidate)
    elif "://" not in candidate and not candidate.startswith("//"):
        candidate = f"https://{candidate}"
    parts = urlsplit(candidate)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported scheme: {scheme or 'none'}")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise ValueError("URL has no host")
    port = parts.port
    netloc = host
    if parts.username is not None:
        credentials = parts.username + (f":{parts.password}" if parts.password is not None else "")
        netloc = f"{credentials}@{netloc}"
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{netloc}:{port}"
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    path = posixpath.normpath(path) if path != "/" else "/"
    if not path.startswith("/"):
        path = f"/{path}"
    query_pairs = [
        (key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True) if not _is_tracking_param(key)
    ]
    query = urlencode(sorted(query_pairs))
    return urlunsplit((scheme, netloc, path, query, ""))


def canonical_key(url: str, base: str | None = None) -> str:
    """Scheme-less, ``www``-less identity used to deduplicate visits: ``postman.com/about``."""
    parts = urlsplit(canonicalize_url(url, base))
    host = strip_www(parts.hostname or "")
    key = f"{host}{parts.path}"
    return f"{key}?{parts.query}" if parts.query else key


def url_path_extension(url: str) -> str:
    path = urlsplit(url).path.lower()
    return posixpath.splitext(path)[1]


def is_text_resource(url: str) -> bool:
    return urlsplit(url).path.lower().endswith(TEXT_RESOURCE_SUFFIXES)


@dataclass(frozen=True, slots=True)
class ScopeDecision:
    allowed: bool
    url: str
    reason: RejectionReason | None = None
    detail: str = ""

    def describe(self) -> str:
        if self.allowed:
            return "allowed"
        return f"{self.reason}: {self.detail}" if self.detail else str(self.reason)


@dataclass(slots=True)
class DomainScope:
    """Which hosts and paths a single domain's research run may touch."""

    domain: str
    preferred_origin: str = ""
    allowed_domains: set[str] = field(default_factory=set)
    robots: RobotFileParser | None = None
    respect_robots: bool = True
    # robots.txt groups are matched against this product token (falling back to the ``*`` group).
    robots_agent: str = "*"
    docs_unlocked: bool = False
    # Set when the homepage redirected to an unrelated registrable domain that was *not* adopted.
    foreign_redirect: str | None = None

    def __post_init__(self) -> None:
        self.domain = normalize_domain(self.domain)
        self.allowed_domains.add(self.domain)
        if not self.preferred_origin:
            self.preferred_origin = f"https://{self.domain}"

    # -- host scope ---------------------------------------------------------------------
    def host_in_scope(self, host: str) -> bool:
        host = host.lower().rstrip(".")
        return any(host == allowed or host.endswith(f".{allowed}") for allowed in self.allowed_domains)

    def url_in_scope(self, url: str) -> bool:
        try:
            host = urlsplit(url).hostname or ""
        except ValueError:
            return False
        return bool(host) and is_public_http_url(url) and self.host_in_scope(host)

    def adopt_origin(self, final_url: str) -> str | None:
        """Learn the site's preferred origin from where the homepage actually landed.

        ``postman.com`` -> ``https://www.postman.com`` just updates the origin. A redirect to a different
        registrable domain with a related brand label (``postman.com`` -> ``getpostman.io``, a rebrand or
        regional alias) adds that domain to the scope and returns it so the caller can log the event.

        A redirect to an *unrelated* domain (a parked domain, a link shortener, an attacker-controlled
        redirect) is not adopted: the scope is unchanged, :attr:`foreign_redirect` records the host, and the
        page itself is then rejected as out of scope. Non-public targets are ignored.
        """
        if not is_public_http_url(final_url):
            return None
        parts = urlsplit(final_url)
        host = (parts.hostname or "").lower()
        adopted: str | None = None
        if not self.host_in_scope(host):
            if not brands_related(self.domain, host):
                self.foreign_redirect = host
                return None
            adopted = strip_www(host)
            self.allowed_domains.add(adopted)
        self.preferred_origin = f"{parts.scheme}://{host}"
        return adopted

    def resolve(self, url_or_path: str) -> str:
        """Canonicalise a model-supplied URL or path against the preferred origin."""
        value = url_or_path.strip()
        if not value:
            raise ValueError("empty URL")
        looks_absolute = "://" in value or value.startswith("//") or explicit_scheme(value) is not None
        if not looks_absolute and not value.startswith("/"):
            first = value.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
            # "postman.com/about" is a schemeless URL; "about", "team/leadership" or "about.html" is a relative path.
            is_host = (
                "." in first
                and is_public_hostname(first)
                and first.rsplit(".", 1)[1].lower() not in _PAGE_FILE_EXTENSIONS
            )
            value = f"https://{value}" if is_host else f"/{value}"
        return canonicalize_url(value, base=f"{self.preferred_origin}/")

    # -- full guard -----------------------------------------------------------------------
    def check(self, url_or_path: str, *, allow_text_resources: bool = False) -> ScopeDecision:
        raw = url_or_path.strip()
        if not raw:
            return ScopeDecision(False, raw, "empty", "no URL given")
        try:
            url = self.resolve(raw)
            parts = urlsplit(url)
            port = parts.port
        except ValueError as exc:
            reason: RejectionReason = "unsupported_scheme" if "scheme" in str(exc) else "empty"
            return ScopeDecision(False, raw, reason, str(exc))
        host = parts.hostname or ""
        if parts.username is not None or parts.password is not None:
            return ScopeDecision(False, url, "credentials_in_url", "userinfo before the host is not allowed")
        if port not in (None, 80, 443):
            return ScopeDecision(False, url, "non_standard_port", f"port {port}")
        if not is_public_hostname(host):
            return ScopeDecision(False, url, "private_or_ip_host", host)
        if not self.host_in_scope(host):
            return ScopeDecision(
                False, url, "out_of_scope_domain", f"{host} is not {self.domain} or one of its subdomains"
            )
        path = parts.path
        text_resource = is_text_resource(url)
        if text_resource and not allow_text_resources:
            return ScopeDecision(False, url, "binary_file", "sitemaps/robots/llms.txt are read by discover_site_map")
        if not text_resource and url_path_extension(url) in BINARY_EXTENSIONS:
            return ScopeDecision(False, url, "binary_file", f"{url_path_extension(url)} is not an HTML page")
        if _AUTH_SINK_RE.search(path) or _AUTH_HOST_RE.match(strip_www(host)):
            return ScopeDecision(False, url, "auth_or_account_page", "login/signup/account pages hold no lead data")
        if _DATED_BLOG_RE.search(path):
            return ScopeDecision(False, url, "dated_blog_archive", "dated blog archives are a crawler sink")
        if (_DOCS_RE.search(path) or _DOCS_HOST_RE.match(strip_www(host))) and not self.docs_unlocked:
            return ScopeDecision(False, url, "docs_low_priority", "documentation is only unlocked as a last resort")
        if self.respect_robots and self.robots is not None and not self.robots.can_fetch(self.robots_agent, url):
            return ScopeDecision(False, url, "robots_disallowed", "robots.txt disallows this path")
        return ScopeDecision(True, url)
