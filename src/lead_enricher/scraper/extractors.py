"""Regex-level extraction shared by the DOM harvester and the anti-hallucination verifier.

Everything here is deterministic string work: e-mail addresses (with false-positive filtering), URLs, phone
numbers, social-profile classification, and the normalised "evidence key" used to compare a URL the model
wrote against the URLs that actually appeared in fetched or searched content.
"""

from __future__ import annotations

import html as html_lib
import re
import unicodedata
from typing import Final
from urllib.parse import unquote, urlsplit

EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9._%+\-])"
    r"([A-Za-z0-9][A-Za-z0-9._+\-]{0,63})@"
    r"((?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24})"
    r"(?![A-Za-z0-9\-])"
)

# "logo@2x.png" and friends: the "TLD" is really a file extension.
_ASSET_TLDS: Final[frozenset[str]] = frozenset(
    {
        "png", "jpg", "jpeg", "gif", "svg", "webp", "avif", "ico", "bmp", "tiff",
        "css", "js", "mjs", "cjs", "ts", "tsx", "jsx", "json", "map", "xml", "html", "htm", "php",
        "woff", "woff2", "ttf", "otf", "eot",
        "mp3", "mp4", "webm", "mov", "wav", "pdf", "zip", "gz", "md", "txt", "yml", "yaml", "lock",
    }
)  # fmt: skip
_PLACEHOLDER_DOMAINS: Final[frozenset[str]] = frozenset(
    {
        "example.com", "example.org", "example.net", "domain.com", "email.com", "mail.com",
        "yourdomain.com", "yourcompany.com", "company.com", "acme.com", "test.com", "sentry.io",
        "wixpress.com", "sentry-next.wixpress.com", "localhost.com", "your-domain.com",
        "mysite.com", "website.com", "site.com", "foo.com", "bar.com", "xyz.com",
    }
)  # fmt: skip
_PLACEHOLDER_LOCALS: Final[frozenset[str]] = frozenset(
    {
        "you", "your", "name", "yourname", "your-name", "your.name", "user", "username", "email",
        "youremail", "your-email", "your.email", "someone", "somebody", "firstname", "first.last",
        "firstname.lastname", "john.doe", "jane.doe", "johndoe", "janedoe", "john", "jane", "foo", "test",
        "example", "me", "noreply", "no-reply", "donotreply", "do-not-reply",
    }
)  # fmt: skip
_HEXISH_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{16,}$", re.IGNORECASE)
_VERSION_DOMAIN_RE: Final[re.Pattern[str]] = re.compile(r"^\d+(?:\.\d+)+")
_JS_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(r"\\u([0-9a-fA-F]{4})")

URL_RE: Final[re.Pattern[str]] = re.compile(r"https?://[^\s\"'<>\\^`{}|\[\]]+", re.IGNORECASE)
_BARE_LINKEDIN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9/.@\-])((?:[a-z]{2,3}\.)?linkedin\.com/(?:in|company|school|showcase)/[A-Za-z0-9\-_%.]+)",
    re.IGNORECASE,
)
_URL_TRAILING_JUNK: Final[str] = ".,;:!?)'\"*"

# A sentence-ending period may follow a number ("Call (415) 555-0100."); a dot-digit run (a version or an
# address such as 1.2.3.4) may not, so a prefix of a longer dotted string is never taken for a phone.
PHONE_RE: Final[re.Pattern[str]] = re.compile(r"(?<![\w.])\+?\(?\d[\d\s().\-]{6,18}\d(?![\w]|\.\d)")

_LINKEDIN_HOST_RE: Final[re.Pattern[str]] = re.compile(r"^(?:[a-z]{2,3}\.)?linkedin\.com$")
_GITHUB_RESERVED: Final[frozenset[str]] = frozenset(
    {
        "features", "pricing", "login", "join", "about", "sponsors", "topics", "marketplace",
        "enterprise", "security", "apps", "site", "customer-stories", "readme", "collections",
        "trending", "explore", "settings", "notifications", "team", "contact", "orgs", "search",
        "signup", "resources", "solutions", "open-source", "premium-support", "git-guides",
    }
)  # fmt: skip
_X_RESERVED: Final[frozenset[str]] = frozenset(
    {"intent", "share", "home", "hashtag", "search", "i", "login", "signup", "privacy", "tos", "explore"}
)
_FACEBOOK_RESERVED: Final[frozenset[str]] = frozenset(
    {"sharer", "sharer.php", "share.php", "tr", "dialog", "plugins", "login.php", "policy.php", "help"}
)
_INSTAGRAM_RESERVED: Final[frozenset[str]] = frozenset({"p", "reel", "reels", "explore", "accounts", "stories"})
# Single-segment YouTube paths that are pages or content, not a legacy vanity channel URL (youtube.com/acme).
_YOUTUBE_RESERVED: Final[frozenset[str]] = frozenset(
    {"watch", "shorts", "embed", "playlist", "results", "feed", "live", "redirect", "about", "premium", "t", "kids"}
)
# Hosts classify_social() knows (LinkedIn and *.slack.com are matched separately).
_SOCIAL_HOSTS: Final[frozenset[str]] = frozenset(
    {
        "github.com", "twitter.com", "x.com", "mobile.twitter.com", "discord.gg", "discord.com", "youtube.com",
        "m.youtube.com", "youtu.be", "facebook.com", "m.facebook.com", "fb.com", "instagram.com",
    }
)  # fmt: skip
_APOSTROPHES: Final[dict[int, str]] = str.maketrans({"\u2018": "'", "\u2019": "'"})


def unescape_markup(text: str) -> str:
    """Undo HTML entities and JavaScript string escapes so URLs/e-mails inside inline JSON become matchable."""
    text = html_lib.unescape(text)
    text = text.replace("\\/", "/")
    return _JS_ESCAPE_RE.sub(lambda match: chr(int(match.group(1), 16)), text)


def is_plausible_email(email: str) -> bool:
    """Reject asset names, placeholders, tracking hashes and version strings that only look like e-mails."""
    if email.count("@") != 1 or len(email) > 254:
        return False
    local, domain = email.lower().split("@")
    tld = domain.rsplit(".", 1)[-1]
    if tld in _ASSET_TLDS or domain in _PLACEHOLDER_DOMAINS:
        return False
    if local in _PLACEHOLDER_LOCALS or _HEXISH_RE.match(local):
        return False
    if _VERSION_DOMAIN_RE.match(domain) or ".." in local or local.endswith("."):
        return False
    # npm-style specifiers such as "react@18.2.0" or "pkg@latest.tgz" never have an alphabetic host label.
    return any(char.isalpha() for char in domain.split(".")[0])


def extract_emails(text: str) -> list[str]:
    """All plausible e-mail addresses in ``text``: lower-cased, de-duplicated, first-seen order."""
    seen: dict[str, None] = {}
    for match in EMAIL_RE.finditer(text):
        email = f"{match.group(1)}@{match.group(2)}".lower().rstrip(".")
        if is_plausible_email(email):
            seen.setdefault(email, None)
    return list(seen)


def decode_cfemail(encoded: str) -> str | None:
    """Decode Cloudflare's ``data-cfemail`` obfuscation (first byte is the XOR key)."""
    try:
        raw = bytes.fromhex(encoded.strip())
    except ValueError:
        return None
    if len(raw) < 4:
        return None
    key = raw[0]
    decoded = "".join(chr(byte ^ key) for byte in raw[1:]).lower()
    return decoded if EMAIL_RE.fullmatch(decoded) and is_plausible_email(decoded) else None


def clean_url_token(url: str) -> str:
    cleaned = url.strip().rstrip(_URL_TRAILING_JUNK)
    # A closing bracket only belongs to the URL when it balances an opening one inside it.
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1].rstrip(_URL_TRAILING_JUNK)
    return cleaned


def extract_urls(text: str) -> list[str]:
    """Absolute URLs plus scheme-less LinkedIn profile mentions, first-seen order."""
    seen: dict[str, None] = {}
    for match in URL_RE.finditer(text):
        url = clean_url_token(match.group(0))
        if len(url) > 10:
            seen.setdefault(url, None)
    for match in _BARE_LINKEDIN_RE.finditer(text):
        seen.setdefault(f"https://{clean_url_token(match.group(1))}", None)
    return list(seen)


def evidence_key(url: str) -> str | None:
    """Normalise a URL for verbatim-evidence comparison.

    Scheme, ``www.``, query string, fragment, trailing slash and letter case are ignored; LinkedIn country
    hosts (``uk.linkedin.com``) collapse to ``linkedin.com`` and profile paths keep only ``/in/<slug>``.
    Returns ``None`` for anything that is not an http(s) URL with a host.
    """
    candidate = url.strip()
    if not candidate:
        return None
    if "://" not in candidate:
        candidate = f"https://{candidate.lstrip('/')}"
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    host = parts.hostname.lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    path = unquote(parts.path).rstrip("/")
    if _LINKEDIN_HOST_RE.match(host):
        host = "linkedin.com"
        segments = [segment for segment in path.split("/") if segment]
        if len(segments) >= 2 and segments[0].lower() in ("in", "company", "school", "showcase"):
            path = f"/{segments[0]}/{segments[1]}"
    return f"{host}{path}".lower()


def classify_social(url: str) -> str | None:
    """Return ``linkedin_profile``, ``linkedin_company``, ``github``, ``x``, ... or ``None``."""
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    segments = [segment for segment in parts.path.split("/") if segment]
    first = segments[0].lower() if segments else ""
    if _LINKEDIN_HOST_RE.match(host):
        if first == "in" and len(segments) >= 2:
            return "linkedin_profile"
        if first in ("company", "school", "showcase") and len(segments) >= 2:
            return "linkedin_company"
        return None
    if host == "github.com":
        return "github" if first and first not in _GITHUB_RESERVED else None
    if host in ("twitter.com", "x.com", "mobile.twitter.com"):
        # A tweet (x.com/acme/status/123) is content, not the company's channel.
        tweet = len(segments) > 1 and segments[1].lower() in ("status", "statuses")
        return "x" if first and first not in _X_RESERVED and not tweet else None
    if host == "discord.gg" or (host == "discord.com" and first in ("invite", "servers")):
        return "discord" if segments else None
    if host in ("youtube.com", "m.youtube.com"):
        vanity = len(segments) == 1 and first not in _YOUTUBE_RESERVED  # legacy custom URL: youtube.com/acme
        return "youtube" if first.startswith("@") or first in ("c", "channel", "user") or vanity else None
    if host in ("facebook.com", "m.facebook.com", "fb.com"):
        return "facebook" if first and first not in _FACEBOOK_RESERVED else None
    if host == "instagram.com":
        return "instagram" if first and first not in _INSTAGRAM_RESERVED else None
    if host == "join.slack.com" or (host.endswith(".slack.com") and first in ("join", "signup")):
        return "slack"
    return None


def is_social_host(url: str) -> bool:
    """Whether ``url`` is on a social network :func:`classify_social` knows, whatever its path."""
    try:
        host = (urlsplit(url if "://" in url else f"https://{url}").hostname or "").lower().removeprefix("www.")
    except ValueError:
        return False
    return bool(_LINKEDIN_HOST_RE.match(host)) or host in _SOCIAL_HOSTS or host.endswith(".slack.com")


def phone_digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def extract_phones(text: str) -> list[str]:
    """Phone-shaped strings with 8-15 digits (dates, versions and long ids are filtered out)."""
    seen: dict[str, None] = {}
    for match in PHONE_RE.finditer(text):
        candidate = match.group(0).strip()
        digits = phone_digits(candidate)
        if not 8 <= len(digits) <= 15:
            continue
        if re.fullmatch(r"\d{4}[-./]\d{1,2}[-./]\d{1,2}", candidate) or re.fullmatch(r"[\d.]+", candidate):
            continue
        seen.setdefault(candidate, None)
    return list(seen)


def fold_text(text: str) -> str:
    """Lower-case, strip accents, straighten curly apostrophes (U+2018/U+2019) and collapse whitespace - the
    normal form for name/phrase matching."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_APOSTROPHES))
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", stripped).strip().lower()
