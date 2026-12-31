"""Headless Chromium access with a plain-HTTP fallback.

One Chromium process is shared by the whole run (:class:`BrowserManager`); every domain gets its own
isolated ``BrowserContext`` (:class:`DomainBrowserSession`). Navigation never waits for ``networkidle`` -
it gates on ``domcontentloaded``, inspects the HTTP status, then does a short bounded hydration wait.

Bot protection is respected, not fought: a 403/429/503 or a challenge page comes back as a structured
``blocked`` result so the agent can pivot to ``/llms.txt``, ``/sitemap.xml`` or external search.

SSRF defence is layered. :func:`route_action` refuses syntactically private URLs, but Playwright only shows
the route handler the *first* URL of a redirect chain and never sees DNS answers, so the real boundary is
:mod:`lead_enricher.scraper.netguard`: every guarded context and the shared HTTP client connect through a
loopback proxy that resolves each host, refuses non-public addresses and pins the connection to the
checked IP.
"""

from __future__ import annotations

import asyncio
import base64
import re
import time
import zlib
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Final, Literal, Protocol
from urllib.parse import urljoin, urlsplit

import httpx
from playwright.async_api import (
    Browser,
    BrowserContext,
    Dialog,
    Page,
    Playwright,
    Route,
    async_playwright,
)
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from lead_enricher.config import Settings
from lead_enricher.scraper.netguard import GUARD_HEADER, EgressGuard, EgressProxy
from lead_enricher.scraper.urls import is_public_http_url

FetchStatus = Literal["ok", "blocked", "not_found", "http_error", "timeout", "error"]
FetchMethod = Literal["playwright", "httpx", "none"]
RouteAction = Literal["abort", "stub_image", "continue"]

# 1x1 transparent GIF served for every image request: keeps React image error boundaries quiet
# while saving the bandwidth of real images.
TRANSPARENT_GIF: Final[bytes] = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")

BLOCKED_THIRD_PARTY_HOSTS: Final[tuple[str, ...]] = (
    "googletagmanager.com",
    "google-analytics.com",
    "doubleclick.net",
    "segment.io",
    "segment.com",
    "intercom.io",
    "intercomcdn.com",
    "hotjar.com",
    "hotjar.io",
    "sentry.io",
    "fullstory.com",
    "mixpanel.com",
    "amplitude.com",
    "clarity.ms",
    "drift.com",
    "driftt.com",
    "crisp.chat",
    "hs-analytics.net",
    "hs-scripts.com",
    "facebook.net",
    "linkedin-ei.com",
    "licdn.com",
    "datadoghq-browser-agent.com",
    "posthog.com",
    "heapanalytics.com",
    "optimizely.com",
)
# WebRTC may only use proxied connections, so a page cannot open UDP/STUN traffic that skips the egress proxy.
CHROMIUM_ARGS: Final[tuple[str, ...]] = ("--force-webrtc-ip-handling-policy=disable_non_proxied_udp",)
BLOCKED_STATUSES: Final[frozenset[int]] = frozenset({401, 403, 429, 503})
NOT_FOUND_STATUSES: Final[frozenset[int]] = frozenset({404, 410})
# Schemes a page may load; everything else (ws://, wss://, file://, ftp://, chrome:// ...) is aborted.
_ROUTABLE_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https", "data", "blob", "about"})
_MAX_HTML_BYTES: Final[int] = 3_000_000
_MAX_REDIRECTS: Final[int] = 5
_TITLE_SCAN_CHARS: Final[int] = 150_000  # <title> lives in <head>; never regex-scan a multi-MB body for it
_NOT_HTML: Final[str] = "not HTML"
_GZIP_MAGIC: Final[bytes] = b"\x1f\x8b"

_TITLE_RE: Final[re.Pattern[str]] = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_CHALLENGE_TITLE_RE: Final[re.Pattern[str]] = re.compile(
    r"just a moment|attention required|access denied|security check|verif(?:y|ying) you are (?:a )?human|"
    r"pardon our interruption|are you a robot|human verification|ddos protection|request blocked|"
    r"access to this page has been denied|bot verification",
    re.IGNORECASE,
)
_CHALLENGE_MARKERS: Final[tuple[str, ...]] = (
    "__cf_chl",
    "cf-challenge",
    "cf_chl_opt",
    "challenge-platform/h/",
    "cf-turnstile",
    "captcha-delivery.com",
    "px-captcha",
    "_incapsula_resource",
    "g-recaptcha",
    "h-captcha",
    "awswaf",
    "datadome",
)
_SOFT_404_TITLE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b404\b|page not found|not found|page (?:doesn.t|does not) exist", re.IGNORECASE
)
_TAG_STRIP_RE: Final[re.Pattern[str]] = re.compile(
    r"<(script|style|noscript|svg|template)\b.*?</\1\s*>|<[^>]+>", re.IGNORECASE | re.DOTALL
)

_COOKIE_ACCEPT_SELECTORS: Final[str] = ", ".join(
    (
        "#onetrust-accept-btn-handler",
        "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
        "#CybotCookiebotDialogBodyButtonAccept",
        "button[data-cky-tag='accept-button']",
        "[data-testid='uc-accept-all-button']",
        "#didomi-notice-agree-button",
        ".osano-cm-accept-all",
    )
)
_COOKIE_ACCEPT_TEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:accept all(?: cookies)?|allow all(?: cookies)?|accept cookies|accept (?:&|and) continue|i agree)\s*$",
    re.IGNORECASE,
)
_HYDRATION_PREDICATE: Final[str] = (
    "() => document.readyState === 'complete' && !!document.body && document.body.innerText.trim().length > 150"
)
_SCROLL_SWEEP: Final[str] = """
async () => {
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const height = () => Math.max(
    document.body ? document.body.scrollHeight : 0,
    document.documentElement ? document.documentElement.scrollHeight : 0,
  );
  const step = Math.max(600, window.innerHeight);
  let y = 0;
  for (let i = 0; i < 8 && y < height(); i += 1) {
    y += step;
    window.scrollTo(0, y);
    await sleep(120);
  }
  window.scrollTo(0, 0);
}
"""


@dataclass(slots=True)
class FetchResult:
    requested_url: str
    final_url: str
    status: FetchStatus
    http_status: int | None = None
    html: str = ""
    method: FetchMethod = "none"
    detail: str = ""
    elapsed_ms: int = 0
    fallback_used: bool = False

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass(slots=True)
class TextFetchResult:
    url: str
    final_url: str
    status_code: int | None
    text: str = ""
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status_code == 200 and bool(self.text.strip())


class PageFetcher(Protocol):
    """What the tool layer needs from a browser session (lets tests substitute an in-memory fake)."""

    async def fetch(self, url: str) -> FetchResult: ...

    async def fetch_text(self, url: str, max_bytes: int = 1_500_000) -> TextFetchResult: ...

    async def probe(self, url: str) -> int | None: ...

    async def close(self) -> None: ...


# --------------------------------------------------------------------------------------
# Pure decision helpers (unit-tested without a browser)
# --------------------------------------------------------------------------------------


def _host_matches(host: str, suffixes: tuple[str, ...]) -> bool:
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in suffixes)


def route_action(resource_type: str, url: str, *, allow_private_hosts: bool = False) -> RouteAction:
    """Decide what to do with one browser request.

    * schemes other than ``http(s)``, ``data``, ``blob`` and ``about`` (``ws://``, ``file://`` ...) are aborted;
    * requests to non-public hosts (IP literals, localhost, odd ports) are aborted - the SSRF guard for
      redirects and sub-resources;
    * ``media`` is aborted, ``image`` is answered with a 1x1 GIF;
    * analytics/chat hosts are aborted, except top-level or frame ``document`` requests;
    * ``document``, ``script``, ``stylesheet``, ``xhr`` and ``fetch`` from the site itself always continue.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return "abort"
    scheme = parts.scheme.lower()
    if scheme not in _ROUTABLE_SCHEMES:
        return "abort"
    if scheme in ("http", "https") and not allow_private_hosts and not is_public_http_url(url):
        return "abort"
    if resource_type == "media":
        return "abort"
    host = (parts.hostname or "").lower()
    if resource_type != "document" and _host_matches(host, BLOCKED_THIRD_PARTY_HOSTS):
        return "abort"
    if resource_type == "image":
        return "stub_image"
    return "continue"


def visible_text_length(html: str) -> int:
    return len(re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", html)).strip())


def _page_title(html: str) -> str:
    match = _TITLE_RE.search(html[:_TITLE_SCAN_CHARS])
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""


def detect_challenge(html: str) -> str | None:
    """Name the bot-protection interstitial this page is, or ``None`` for a real page.

    Marker strings alone are not enough - plenty of legitimate pages embed Turnstile or reCAPTCHA in a
    form - so markers only count when the page has almost no visible text.
    """
    title = _page_title(html)
    if title and _CHALLENGE_TITLE_RE.search(title):
        return f"challenge page (title: {title[:80]!r})"
    lowered = html.lower()
    marker = next((marker for marker in _CHALLENGE_MARKERS if marker in lowered), None)
    if marker is not None and visible_text_length(html) < 600:
        return f"challenge page (marker: {marker})"
    return None


def classify_response(http_status: int | None, html: str) -> tuple[FetchStatus, str]:
    """Map an HTTP status + body onto a structured fetch status."""
    if http_status in NOT_FOUND_STATUSES:
        return "not_found", f"HTTP {http_status}"
    if http_status in BLOCKED_STATUSES:
        return "blocked", f"HTTP {http_status} (bot protection or rate limit)"
    if http_status is not None and http_status >= 400:
        return "http_error", f"HTTP {http_status}"
    challenge = detect_challenge(html)
    if challenge:
        return "blocked", challenge
    if _SOFT_404_TITLE_RE.search(_page_title(html)) and visible_text_length(html) < 1_500:
        return "not_found", "soft 404 (not-found page served with HTTP 200)"
    return "ok", ""


def _first_line(error: BaseException) -> str:
    text = str(error).strip().splitlines()
    return text[0][:200] if text else type(error).__name__


def _gunzip_text(data: bytes, max_bytes: int) -> str:
    """Inflate a gzip body, producing at most ``max_bytes`` bytes (any further output is never materialised)."""
    if max_bytes <= 0:
        return ""
    inflater = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)  # gzip container only
    return inflater.decompress(data, max_bytes).decode("utf-8", errors="replace")


class EgressRefused(httpx.HTTPError):
    """The egress guard refused a hop (raised by the plain-HTTP path so it is never mistaken for a 403)."""


_HTTP_HEADERS: Final[dict[str, str]] = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
}


def build_http_client(settings: Settings, *, proxy: str | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(settings.http_timeout_s),
        headers={"User-Agent": settings.user_agent, **_HTTP_HEADERS},
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        proxy=proxy,
        # A guarded client must not be redirected around the egress proxy by HTTP(S)_PROXY variables.
        trust_env=proxy is None,
    )


# --------------------------------------------------------------------------------------
# Per-domain session
# --------------------------------------------------------------------------------------


class DomainBrowserSession:
    """An isolated browser context for one domain, plus the shared HTTP client for fallbacks."""

    def __init__(
        self,
        context: BrowserContext | None,
        http_client: httpx.AsyncClient,
        settings: Settings,
        *,
        allow_private_hosts: bool = False,
        guard: EgressGuard | None = None,
    ) -> None:
        self._context = context
        self._http = http_client
        self._settings = settings
        self._allow_private_hosts = allow_private_hosts
        self._guard = guard
        self._background: set[asyncio.Task[None]] = set()

    @property
    def has_browser(self) -> bool:
        return self._context is not None

    def _url_allowed(self, url: str) -> bool:
        if self._allow_private_hosts:
            return urlsplit(url).scheme in ("http", "https")
        return is_public_http_url(url)

    def _guard_mark(self) -> float:
        return self._guard.now() if self._guard is not None else 0.0

    def _guard_detail(self, since: float) -> str:
        """Explain a failure the egress guard caused ("" when the guard refused nothing since ``since``)."""
        if self._guard is None:
            return ""
        denials = self._guard.denials_since(since)
        return f"refused by egress guard: {'; '.join(denials[-3:])}" if denials else ""

    # -- routing --------------------------------------------------------------------------
    async def install_routes(self) -> None:
        if self._context is not None:
            await self._context.route("**/*", self._handle_route)

    async def _handle_route(self, route: Route) -> None:
        request = route.request
        action = route_action(request.resource_type, request.url, allow_private_hosts=self._allow_private_hosts)
        try:
            if action == "abort":
                await route.abort()
            elif action == "stub_image":
                await route.fulfill(status=200, content_type="image/gif", body=TRANSPARENT_GIF)
            else:
                await route.continue_()
        except PlaywrightError:
            # The page or context went away while the request was in flight - nothing to do.
            pass

    # -- dialogs ----------------------------------------------------------------------------
    def _on_dialog(self, dialog: Dialog) -> None:
        task = asyncio.ensure_future(self._dismiss_dialog(dialog))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    @staticmethod
    async def _dismiss_dialog(dialog: Dialog) -> None:
        try:
            await dialog.dismiss()
        except PlaywrightError:
            pass

    # -- page fetch -------------------------------------------------------------------------
    async def fetch(self, url: str) -> FetchResult:
        """Fetch a page with Chromium; fall back to plain HTTP when the browser times out or errors.

        A ``blocked`` or ``not_found`` browser result is final - retrying a refused request with another
        client would be working around the site's bot protection. So is a non-HTML response: plain HTTP
        would only download the same document again.
        """
        started = time.monotonic()
        if not self._url_allowed(url):
            return FetchResult(url, url, "error", detail="refused: not a public http(s) URL")
        browser_result: FetchResult | None = None
        if self._context is not None:
            browser_result = await self._fetch_with_browser(url)
            if browser_result.status not in ("timeout", "error") or browser_result.detail.startswith(_NOT_HTML):
                browser_result.elapsed_ms = int((time.monotonic() - started) * 1000)
                return browser_result
        fallback = await self._fetch_with_httpx(url)
        fallback.fallback_used = True
        fallback.elapsed_ms = int((time.monotonic() - started) * 1000)
        if browser_result is not None:
            if fallback.status in ("timeout", "error"):
                browser_result.detail = f"{browser_result.detail}; http fallback: {fallback.detail}"
                browser_result.fallback_used = True
                browser_result.elapsed_ms = fallback.elapsed_ms
                return browser_result
            fallback.detail = f"browser {browser_result.status} ({browser_result.detail}); used plain HTTP"
        elif not fallback.detail:
            fallback.detail = "browser unavailable; used plain HTTP"
        return fallback

    async def _fetch_with_browser(self, url: str) -> FetchResult:
        assert self._context is not None
        page: Page | None = None
        mark = self._guard_mark()
        try:
            page = await self._context.new_page()
            page.on("dialog", self._on_dialog)
            response = await page.goto(url, wait_until="domcontentloaded", timeout=self._settings.nav_timeout_ms)
            http_status = response.status if response is not None else None
            final_url = page.url
            if not self._url_allowed(final_url):
                return FetchResult(url, final_url, "error", http_status, method="playwright", detail="unsafe redirect")
            if self._guard is not None and response is not None and GUARD_HEADER.lower() in response.headers:
                detail = self._guard_detail(mark) or "refused by egress guard"
                return FetchResult(url, final_url, "error", http_status, method="playwright", detail=detail)
            if http_status in NOT_FOUND_STATUSES:
                return FetchResult(
                    url,
                    final_url,
                    "not_found",
                    http_status,
                    method="playwright",
                    detail=f"HTTP {http_status}",
                )
            content_type = response.headers.get("content-type", "").lower() if response is not None else ""
            if http_status is not None and http_status < 400 and content_type and "html" not in content_type:
                # Chromium wraps JSON/XML/text in a viewer page; that is not a page to clean and extract from.
                detail = f"{_NOT_HTML} ({content_type})"
                return FetchResult(url, final_url, "error", http_status, method="playwright", detail=detail)
            html = (await page.content())[:_MAX_HTML_BYTES]
            # Regex passes over multi-MB DOMs run off the event loop so other domains keep making progress.
            status, detail = await asyncio.to_thread(classify_response, http_status, html)
            if status != "ok":
                return FetchResult(url, final_url, status, http_status, method="playwright", detail=detail)
            await self._settle(page)
            final_url = page.url
            if not self._url_allowed(final_url):
                # A JS or meta-refresh redirect during hydration faces the same guard as the first navigation.
                return FetchResult(url, final_url, "error", http_status, method="playwright", detail="unsafe redirect")
            html = (await page.content())[:_MAX_HTML_BYTES]
            status, detail = await asyncio.to_thread(classify_response, http_status, html)
            return FetchResult(
                url,
                final_url,
                status,
                http_status,
                html=html if status == "ok" else "",
                method="playwright",
                detail=detail,
            )
        except PlaywrightTimeoutError:
            return FetchResult(
                url,
                url,
                "timeout",
                method="playwright",
                detail=f"navigation exceeded {self._settings.nav_timeout_ms}ms",
            )
        except PlaywrightError as exc:
            detail = self._guard_detail(mark) or _first_line(exc)
            return FetchResult(url, url, "error", method="playwright", detail=detail)
        finally:
            if page is not None:
                await self._close_quietly(page.close())

    async def _settle(self, page: Page) -> None:
        """Bounded post-load work: hydration wait, cookie banner, lazy-load scroll sweep. Never raises."""
        try:
            await page.wait_for_function(_HYDRATION_PREDICATE, timeout=self._settings.hydration_timeout_ms)
        except PlaywrightError:
            pass  # includes the timeout: a slow SPA still yields whatever has rendered so far
        await self._dismiss_cookie_banner(page)
        try:
            await asyncio.wait_for(page.evaluate(_SCROLL_SWEEP), timeout=3.0)
        except (PlaywrightError, TimeoutError):
            pass

    async def _dismiss_cookie_banner(self, page: Page) -> None:
        timeout_ms = self._settings.cookie_banner_timeout_ms
        try:
            button = (
                page.locator(_COOKIE_ACCEPT_SELECTORS)
                .or_(page.get_by_role("button", name=_COOKIE_ACCEPT_TEXT_RE))
                .first
            )

            async def click_if_present() -> None:
                if await button.is_visible():
                    await button.click(timeout=timeout_ms, no_wait_after=True)

            await asyncio.wait_for(click_if_present(), timeout=timeout_ms / 1000 + 0.3)
        except (PlaywrightError, TimeoutError):
            pass

    # -- plain HTTP -------------------------------------------------------------------------
    async def _request_following_redirects(self, url: str) -> httpx.Response:
        """GET with manual redirect handling so every hop is checked by the public-URL guard.

        When the client is routed through the egress proxy, each hop is additionally resolved and checked
        at connect time; a refusal surfaces as :class:`EgressRefused`, never as an HTTP 403.
        """
        current = url
        for _ in range(_MAX_REDIRECTS + 1):
            if not self._url_allowed(current):
                raise httpx.UnsupportedProtocol(f"refused non-public URL: {current}")
            mark = self._guard_mark()
            try:
                response = await self._http.get(current, follow_redirects=False)
            except httpx.ProxyError as exc:
                raise EgressRefused(self._guard_detail(mark) or _first_line(exc)) from exc
            if GUARD_HEADER.lower() in response.headers:
                raise EgressRefused(self._guard_detail(mark) or f"refused by egress guard: {current}")
            location = response.headers.get("location")
            if response.status_code in (301, 302, 303, 307, 308) and location:
                current = urljoin(current, location)
                continue
            return response
        raise httpx.TooManyRedirects(f"more than {_MAX_REDIRECTS} redirects")

    async def _fetch_with_httpx(self, url: str) -> FetchResult:
        try:
            response = await self._request_following_redirects(url)
        except httpx.TimeoutException:
            return FetchResult(url, url, "timeout", method="httpx", detail="HTTP request timed out")
        except httpx.HTTPError as exc:
            return FetchResult(url, url, "error", method="httpx", detail=_first_line(exc))
        final_url = str(response.url)
        content_type = response.headers.get("content-type", "").lower()
        if response.status_code < 400 and content_type and "html" not in content_type:
            return FetchResult(
                url,
                final_url,
                "error",
                response.status_code,
                method="httpx",
                detail=f"{_NOT_HTML} ({content_type})",
            )
        html = response.text[:_MAX_HTML_BYTES]
        status, detail = await asyncio.to_thread(classify_response, response.status_code, html)
        return FetchResult(
            url,
            final_url,
            status,
            response.status_code,
            html=html if status == "ok" else "",
            method="httpx",
            detail=detail,
        )

    async def fetch_text(self, url: str, max_bytes: int = 1_500_000) -> TextFetchResult:
        """Read a small text resource (robots.txt, sitemap.xml[.gz], llms.txt) over plain HTTP."""
        try:
            response = await self._request_following_redirects(url)
        except httpx.HTTPError as exc:
            return TextFetchResult(url, url, None, detail=_first_line(exc))
        final_url = str(response.url)
        text = ""
        if response.status_code == 200 and response.content.startswith(_GZIP_MAGIC):
            # A .xml.gz file served as-is (no Content-Encoding). The inflated size is capped at max_bytes, so a
            # small "gzip bomb" cannot expand into gigabytes of memory.
            try:
                text = _gunzip_text(response.content, max_bytes)
            except zlib.error:
                return TextFetchResult(url, final_url, response.status_code, detail="invalid gzip data")
        elif response.status_code == 200:
            text = response.text[:max_bytes]
        if text and "<html" in text[:2_000].lower() and not url.endswith((".xml", ".xml.gz")):
            # A catch-all SPA route answered with its HTML shell: the text resource does not exist.
            return TextFetchResult(url, final_url, 404, detail="HTML shell served instead of a text file")
        return TextFetchResult(url, final_url, response.status_code, text=text)

    async def probe(self, url: str) -> int | None:
        """Cheap existence check: the final HTTP status for ``url`` or ``None`` when unreachable.

        A 200 whose ``<title>`` reads "Page not found" / "404" (a catch-all route) is reported as 404.
        """
        try:
            response = await self._request_following_redirects(url)
        except httpx.HTTPError:
            return None
        if response.status_code == 200 and _SOFT_404_TITLE_RE.search(_page_title(response.text)):
            return 404
        return response.status_code

    # -- teardown ---------------------------------------------------------------------------
    async def _close_quietly(self, closing: Awaitable[None]) -> None:
        try:
            await asyncio.wait_for(closing, timeout=self._settings.teardown_timeout_s)
        except Exception:
            pass

    async def close(self) -> None:
        """Unroute first, then close the context - both bounded so a hung renderer cannot stall the batch."""
        context, self._context = self._context, None
        for task in list(self._background):
            task.cancel()
        if context is None:
            return
        try:
            await asyncio.wait_for(
                context.unroute_all(behavior="ignoreErrors"), timeout=self._settings.teardown_timeout_s
            )
        except Exception:
            pass
        finally:
            try:
                await asyncio.wait_for(context.close(), timeout=self._settings.teardown_timeout_s)
            except Exception:
                pass


# --------------------------------------------------------------------------------------
# Run-wide browser
# --------------------------------------------------------------------------------------


class BrowserManager:
    """Owns the single Chromium process, the egress proxy and the shared HTTP client for one pipeline run.

    With ``settings.network_guard`` (the default) every guarded session - Chromium context and plain-HTTP
    fallback alike - connects through one :class:`EgressProxy`. An injected ``http_client`` is used as-is
    (the caller owns its transport).
    """

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
        *,
        egress_guard: EgressGuard | None = None,
    ) -> None:
        self._settings = settings
        self._injected_http = http_client
        self._guard = egress_guard if egress_guard is not None else (EgressGuard() if settings.network_guard else None)
        self._proxy: EgressProxy | None = None
        self._guarded_http: httpx.AsyncClient | None = None
        self._direct_http: httpx.AsyncClient | None = None
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self.launch_error: str | None = None

    @property
    def available(self) -> bool:
        return self._browser is not None

    @property
    def guard(self) -> EgressGuard | None:
        return self._guard

    @property
    def http_client(self) -> httpx.AsyncClient:
        """The client guarded sessions (and search providers) use."""
        if self._injected_http is not None:
            return self._injected_http
        if self._proxy is not None:
            if self._guarded_http is None:
                self._guarded_http = build_http_client(self._settings, proxy=self._proxy.url)
            return self._guarded_http
        return self._unguarded_http()

    def _unguarded_http(self) -> httpx.AsyncClient:
        if self._injected_http is not None:
            return self._injected_http
        if self._direct_http is None:
            self._direct_http = build_http_client(self._settings)
        return self._direct_http

    async def start(self) -> None:
        """Start the egress proxy, then launch Chromium once.

        A Chromium launch failure is recorded, not raised: the run degrades to plain HTTP. The proxy only
        binds a loopback socket; if even that fails the run must not continue unguarded, so it raises.
        """
        if self._guard is not None and self._proxy is None:
            proxy = EgressProxy(self._guard, connect_timeout_s=self._settings.http_timeout_s)
            await proxy.start()
            self._proxy = proxy
        try:
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=self._settings.headless, args=list(CHROMIUM_ARGS)
            )
        except Exception as exc:
            self.launch_error = _first_line(exc)
            self._browser = None
            await self._stop_playwright()

    async def new_session(
        self, *, allow_private_hosts: bool = False, guarded: bool | None = None
    ) -> DomainBrowserSession:
        """Open an isolated context for one domain.

        ``guarded`` defaults to "on unless private hosts are allowed" (local integration tests point the
        browser at 127.0.0.1, which the default guard refuses by design).
        """
        use_guard = (not allow_private_hosts) if guarded is None else guarded
        proxy = self._proxy if use_guard else None
        if use_guard and self._guard is not None and proxy is None:
            raise RuntimeError("BrowserManager.start() must run before opening a guarded session")
        context: BrowserContext | None = None
        if self._browser is not None:
            try:
                context = await self._browser.new_context(
                    viewport={"width": 1440, "height": 900},
                    user_agent=self._settings.user_agent,
                    locale="en-US",
                    permissions=[],
                    service_workers="block",
                    accept_downloads=False,
                    # An explicit empty bypass list: no host, loopback included, may skip the egress proxy.
                    proxy={"server": proxy.url, "bypass": ""} if proxy is not None else None,
                )
            except PlaywrightError:
                context = None
        http = self.http_client if proxy is not None else self._unguarded_http()
        session = DomainBrowserSession(
            context,
            http,
            self._settings,
            allow_private_hosts=allow_private_hosts,
            guard=self._guard if proxy is not None else None,
        )
        try:
            await session.install_routes()
        except PlaywrightError:
            await session.close()
        return session

    async def _stop_playwright(self) -> None:
        playwright, self._playwright = self._playwright, None
        if playwright is None:
            return
        try:
            await asyncio.wait_for(playwright.stop(), timeout=self._settings.teardown_timeout_s)
        except Exception:
            pass

    async def stop(self) -> None:
        browser, self._browser = self._browser, None
        try:
            if browser is not None:
                await asyncio.wait_for(browser.close(), timeout=self._settings.teardown_timeout_s)
        except Exception:
            pass
        finally:
            await self._stop_playwright()
            for client in (self._guarded_http, self._direct_http):
                if client is None:
                    continue
                try:
                    await asyncio.wait_for(client.aclose(), timeout=self._settings.teardown_timeout_s)
                except Exception:
                    pass
            self._guarded_http = self._direct_http = None
            proxy, self._proxy = self._proxy, None
            if proxy is not None:
                try:
                    await asyncio.wait_for(proxy.close(), timeout=self._settings.teardown_timeout_s)
                except Exception:
                    pass

    async def __aenter__(self) -> BrowserManager:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()
