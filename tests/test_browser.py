"""Browser layer: request routing, bot-block classification, HTTP fallback, teardown order, real Chromium."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from conftest import make_settings
from lead_enricher.scraper.browser import (
    _MAX_HTML_BYTES,
    TRANSPARENT_GIF,
    BrowserManager,
    DomainBrowserSession,
    classify_response,
    detect_challenge,
    route_action,
    visible_text_length,
)
from lead_enricher.scraper.netguard import EgressGuard

REAL_PAGE = (
    "<html><head><title>Acme</title></head><body><main>" + "<p>Real page content.</p>" * 80 + "</main></body></html>"
)


# -- request routing --------------------------------------------------------------------------------


@pytest.mark.parametrize("resource_type", ["document", "script", "stylesheet", "xhr", "fetch"])
def test_first_party_core_resources_are_never_blocked(resource_type: str) -> None:
    assert route_action(resource_type, "https://www.postman.com/_next/static/app.js") == "continue"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.googletagmanager.com/gtm.js?id=GTM-1",
        "https://cdn.segment.io/analytics.js",
        "https://widget.intercom.io/widget/abc",
        "https://static.hotjar.com/c/hotjar.js",
        "https://o123.ingest.sentry.io/api/1/envelope/",
    ],
)
def test_analytics_and_chat_hosts_are_aborted(url: str) -> None:
    assert route_action("script", url) == "abort"
    assert route_action("xhr", url) == "abort"


def test_media_is_aborted_and_images_are_stubbed() -> None:
    assert route_action("media", "https://www.postman.com/hero.mp4") == "abort"
    assert route_action("image", "https://www.postman.com/logo.png") == "stub_image"
    assert route_action("font", "https://www.postman.com/inter.woff2") == "continue"
    assert TRANSPARENT_GIF.startswith(b"GIF89a") and len(TRANSPARENT_GIF) < 64


def test_lookalike_hosts_are_not_mistaken_for_analytics() -> None:
    assert route_action("script", "https://notsentry.io.example.com/app.js") == "continue"
    assert route_action("document", "https://www.intercom.io/") == "continue"  # a top-level visit is not a tracker


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1/admin", "http://169.254.169.254/latest/meta-data/", "http://localhost:8080/", "http://[::1]/"],
)
def test_requests_to_private_hosts_are_aborted_even_for_documents(url: str) -> None:
    assert route_action("document", url) == "abort"
    assert route_action("fetch", url) == "abort"


def test_private_hosts_can_be_allowed_for_local_integration_tests() -> None:
    assert route_action("document", "http://127.0.0.1:8123/", allow_private_hosts=True) == "continue"


@pytest.mark.parametrize(
    "url",
    [
        "wss://www.postman.com/realtime",
        "ws://www.postman.com/socket",
        "file:///etc/passwd",
        "ftp://www.postman.com/pub",
        "chrome-extension://abcdef/script.js",
        "http://[::1",  # unparseable
    ],
)
def test_non_web_schemes_are_aborted(url: str) -> None:
    assert route_action("document", url) == "abort"
    assert route_action("websocket", url, allow_private_hosts=True) == "abort"  # even in local test mode


def test_in_browser_schemes_still_load() -> None:
    assert route_action("document", "about:blank") == "continue"
    assert route_action("script", "blob:https://www.postman.com/0c9b0bd4-6f1e") == "continue"
    assert route_action("font", "data:font/woff2;base64,d09GMgABAAAA") == "continue"
    assert route_action("image", "data:image/png;base64,iVBORw0KGgo=") == "stub_image"


# -- bot-block classification -------------------------------------------------------------------------


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_block_statuses_become_a_structured_blocked_result(status: int) -> None:
    result, detail = classify_response(status, REAL_PAGE)

    assert result == "blocked"
    assert str(status) in detail


def test_other_statuses_are_classified() -> None:
    assert classify_response(404, "")[0] == "not_found"
    assert classify_response(410, "")[0] == "not_found"
    assert classify_response(500, REAL_PAGE)[0] == "http_error"
    assert classify_response(200, REAL_PAGE) == ("ok", "")
    assert classify_response(None, REAL_PAGE) == ("ok", "")


def test_challenge_pages_served_with_http_200_are_blocked() -> None:
    cloudflare = "<html><head><title>Just a moment...</title></head><body><div id='cf-challenge'></div></body></html>"
    turnstile = (
        "<html><head><title>acme</title></head><body><div class='cf-turnstile'></div><script>x</script></body></html>"
    )

    assert classify_response(200, cloudflare)[0] == "blocked"
    assert "Just a moment" in (detect_challenge(cloudflare) or "")
    assert classify_response(200, turnstile) == ("blocked", "challenge page (marker: cf-turnstile)")


def test_real_pages_that_embed_a_captcha_widget_are_not_blocked() -> None:
    contact_page = REAL_PAGE.replace("</main>", "<form><div class='g-recaptcha'></div></form></main>")

    assert visible_text_length(contact_page) > 600
    assert detect_challenge(contact_page) is None
    assert classify_response(200, contact_page)[0] == "ok"


def test_soft_404_is_detected() -> None:
    soft = "<html><head><title>404 - Page not found</title></head><body><h1>Oops</h1></body></html>"
    article = REAL_PAGE.replace("<title>Acme</title>", "<title>Why 404 pages matter</title>")

    assert classify_response(200, soft)[0] == "not_found"
    assert classify_response(200, article)[0] == "ok"  # long real page that merely mentions 404 in the title


def test_title_is_found_behind_a_large_head_but_never_searched_in_a_multi_mb_body() -> None:
    inline_css = "<style>" + ".c{color:red}" * 3_000 + "</style>"  # ~39KB of <head> before the <title>
    late_title = f"<html><head>{inline_css}<title>Page not found</title></head><body>Oops</body></html>"
    padding = "<style>" + "x" * 160_000 + "</style>"
    buried = (
        f"<html><head>{padding}<title>Just a moment...</title></head><body>{'<p>Real text.</p>' * 80}</body></html>"
    )

    assert classify_response(200, late_title)[0] == "not_found"
    assert classify_response(200, buried) == ("ok", "")  # a <title> past the 150KB scan window is not looked for


# -- plain-HTTP path ------------------------------------------------------------------------------------


def http_session(
    handler: Callable[[httpx.Request], httpx.Response], context: Any = None, **overrides: Any
) -> DomainBrowserSession:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return DomainBrowserSession(context, client, make_settings(**overrides))


def html_response(body: str = REAL_PAGE, status: int = 200) -> httpx.Response:
    return httpx.Response(status, text=body, headers={"content-type": "text/html; charset=utf-8"})


async def test_fetch_uses_plain_http_when_no_browser_is_available() -> None:
    session = http_session(lambda request: html_response())

    result = await session.fetch("https://www.acme-corp.com/about")

    assert result.ok and result.method == "httpx" and result.fallback_used is True
    assert result.http_status == 200 and "Real page content." in result.html
    assert result.detail == "browser unavailable; used plain HTTP"


async def test_http_403_is_reported_as_blocked_with_no_html() -> None:
    session = http_session(lambda request: html_response("<html><body>Forbidden</body></html>", 403))

    result = await session.fetch("https://www.acme-corp.com/")

    assert result.status == "blocked" and result.http_status == 403 and result.html == ""


async def test_redirect_hops_are_guarded_against_private_targets() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})

    session = http_session(handler)

    result = await session.fetch("https://www.acme-corp.com/go")

    assert result.status == "error" and "refused non-public URL" in result.detail
    assert seen == ["https://www.acme-corp.com/go"]  # the metadata address was never requested
    assert await session.probe("https://www.acme-corp.com/go") is None


async def test_redirects_are_followed_within_public_hosts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "acme-corp.com":
            return httpx.Response(301, headers={"location": "https://www.acme-corp.com/about"})
        return html_response()

    result = await http_session(handler).fetch("https://acme-corp.com/about")

    assert result.ok and result.final_url == "https://www.acme-corp.com/about"


async def test_redirect_loops_and_private_urls_are_refused() -> None:
    loop = http_session(lambda request: httpx.Response(302, headers={"location": str(request.url)}))

    assert (await loop.fetch("https://www.acme-corp.com/loop")).status == "error"
    refused = await loop.fetch("http://127.0.0.1/admin")
    assert refused.status == "error" and "not a public http(s) URL" in refused.detail


async def test_non_html_and_timeouts_are_structured_failures() -> None:
    pdf = http_session(
        lambda request: httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})
    )

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    assert "not HTML" in (await pdf.fetch("https://www.acme-corp.com/file")).detail
    assert (await http_session(slow).fetch("https://www.acme-corp.com/")).status == "timeout"


async def test_fetch_text_reads_text_resources_and_rejects_spa_shells() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/llms.txt":
            return httpx.Response(200, text="# Acme\n> API platform\n")
        if request.url.path == "/robots.txt":
            return html_response("<!doctype html><html><body>app shell</body></html>")
        return httpx.Response(404)

    session = http_session(handler)

    llms = await session.fetch_text("https://www.acme-corp.com/llms.txt")
    shell = await session.fetch_text("https://www.acme-corp.com/robots.txt")
    missing = await session.fetch_text("https://www.acme-corp.com/sitemap.xml")

    assert llms.ok and llms.text.startswith("# Acme")
    assert shell.ok is False and shell.status_code == 404
    assert missing.ok is False and missing.status_code == 404
    assert await session.probe("https://www.acme-corp.com/llms.txt") == 200


# -- browser path with a scripted context -----------------------------------------------------------------


class FakeResponse:
    def __init__(self, status: int, content_type: str = "text/html; charset=utf-8") -> None:
        self.status = status
        self.headers = {"content-type": content_type}


class FakePage:
    def __init__(
        self, status: int, html: str, goto_error: Exception | None = None, content_type: str = "text/html"
    ) -> None:
        self.url = "about:blank"
        self._status, self._html, self._goto_error = status, html, goto_error
        self._content_type = content_type
        self.goto_kwargs: dict[str, Any] = {}
        self.content_calls = 0
        self.closed = False

    def on(self, event: str, handler: Any) -> None:
        assert event == "dialog"

    async def goto(self, url: str, **kwargs: Any) -> FakeResponse:
        self.goto_kwargs = kwargs
        if self._goto_error is not None:
            raise self._goto_error
        self.url = url
        return FakeResponse(self._status, self._content_type)

    async def content(self) -> str:
        self.content_calls += 1
        return self._html

    async def close(self) -> None:
        self.closed = True


class FakeContext:
    def __init__(self, page: FakePage | None = None, *, hang_unroute: bool = False, fail_unroute: bool = False) -> None:
        self.page = page
        self.events: list[str] = []
        self.unroute_kwargs: dict[str, Any] = {}
        self._hang_unroute, self._fail_unroute = hang_unroute, fail_unroute

    async def route(self, pattern: str, handler: Any) -> None:
        self.events.append(f"route:{pattern}")

    async def new_page(self) -> FakePage:
        assert self.page is not None
        return self.page

    async def unroute_all(self, **kwargs: Any) -> None:
        self.unroute_kwargs = kwargs
        self.events.append("unroute_all")
        if self._hang_unroute:
            await asyncio.sleep(60)
        if self._fail_unroute:
            raise PlaywrightError("Target closed")

    async def close(self) -> None:
        self.events.append("close")


async def test_navigation_uses_domcontentloaded_and_never_networkidle() -> None:
    page = FakePage(403, "<html><body>Forbidden</body></html>")
    session = http_session(lambda request: html_response(), FakeContext(page))

    await session.fetch("https://www.acme-corp.com/")

    assert page.goto_kwargs == {"wait_until": "domcontentloaded", "timeout": 15_000}
    assert page.closed is True


async def test_a_blocked_browser_result_is_final_and_never_retried_over_http() -> None:
    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        return html_response()

    challenge = "<html><head><title>Just a moment...</title></head><body></body></html>"
    for page in (FakePage(403, "<html><body>Forbidden</body></html>"), FakePage(200, challenge), FakePage(429, "")):
        result = await http_session(handler, FakeContext(page)).fetch("https://www.acme-corp.com/")

        assert result.status == "blocked" and result.method == "playwright" and result.html == ""
        assert result.fallback_used is False

    assert http_calls == []  # no second attempt with another client: the refusal is respected


async def test_browser_timeout_falls_back_to_plain_http() -> None:
    page = FakePage(200, "", goto_error=PlaywrightTimeoutError("Timeout 15000ms exceeded."))
    session = http_session(lambda request: html_response(), FakeContext(page))

    result = await session.fetch("https://www.acme-corp.com/about")

    assert result.ok and result.method == "httpx" and result.fallback_used is True
    assert result.detail.startswith("browser timeout (navigation exceeded 15000ms)")
    assert page.closed is True


async def test_browser_error_with_failing_fallback_reports_both() -> None:
    page = FakePage(
        200, "", goto_error=PlaywrightError("net::ERR_NAME_NOT_RESOLVED at https://www.acme-corp.com/\ncall log")
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dns failure", request=request)

    result = await http_session(handler, FakeContext(page)).fetch("https://www.acme-corp.com/")

    assert result.status == "error" and result.method == "playwright" and result.fallback_used is True
    assert "ERR_NAME_NOT_RESOLVED" in result.detail and "http fallback: dns failure" in result.detail
    assert "call log" not in result.detail


async def test_a_non_html_browser_response_is_a_final_structured_failure() -> None:
    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        return html_response()

    page = FakePage(200, '<html><body><pre>{"plans": []}</pre></body></html>', content_type="application/json")
    result = await http_session(handler, FakeContext(page)).fetch("https://www.acme-corp.com/api/plans")

    assert result.status == "error" and result.method == "playwright" and result.http_status == 200
    assert result.detail == "not HTML (application/json)" and result.html == ""
    assert page.content_calls == 0  # Chromium's JSON viewer page is never read or parsed
    assert result.fallback_used is False and http_calls == []  # plain HTTP would only fetch the same JSON again


async def test_a_js_redirect_during_hydration_to_a_private_host_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        return html_response()

    page = FakePage(200, REAL_PAGE)
    session = http_session(handler, FakeContext(page))

    async def js_redirect(settling: Any) -> None:
        settling.url = "http://169.254.169.254/latest/meta-data/"  # e.g. location.href = ... or a meta refresh

    monkeypatch.setattr(session, "_settle", js_redirect)

    result = await session.fetch("https://www.acme-corp.com/about")

    assert result.detail.startswith("browser error (unsafe redirect)")
    assert page.content_calls == 1  # only the pre-hydration DOM was read; the redirected page never was
    assert http_calls == ["https://www.acme-corp.com/about"]  # the fallback refetched the original URL only
    assert result.final_url == "https://www.acme-corp.com/about"


async def test_browser_html_is_capped_and_classified_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    threads: list[str] = []

    def recording_classify(http_status: int | None, html: str) -> tuple[str, str]:
        threads.append(threading.current_thread().name)
        return classify_response(http_status, html)

    async def no_settle(page: Any) -> None:
        return None

    monkeypatch.setattr("lead_enricher.scraper.browser.classify_response", recording_classify)
    huge = REAL_PAGE.replace("</main>", "<p>" + "x" * 3_500_000 + "</p></main>")
    session = http_session(lambda request: html_response(), FakeContext(FakePage(200, huge)))
    monkeypatch.setattr(session, "_settle", no_settle)

    result = await session.fetch("https://www.acme-corp.com/")

    assert result.ok and result.method == "playwright"
    assert len(result.html) == _MAX_HTML_BYTES
    assert threads and threading.main_thread().name not in threads  # never on the event loop's thread


# -- teardown -----------------------------------------------------------------------------------------------


async def test_close_unroutes_before_closing_the_context() -> None:
    context = FakeContext()
    session = http_session(lambda request: html_response(), context)
    await session.install_routes()

    await session.close()
    await session.close()  # idempotent

    assert context.events == ["route:**/*", "unroute_all", "close"]
    assert context.unroute_kwargs == {"behavior": "ignoreErrors"}
    assert session.has_browser is False


async def test_close_still_closes_the_context_when_unroute_fails() -> None:
    context = FakeContext(fail_unroute=True)

    await http_session(lambda request: html_response(), context).close()

    assert context.events == ["unroute_all", "close"]


async def test_a_hung_teardown_is_bounded_and_cannot_stall_the_batch() -> None:
    context = FakeContext(hang_unroute=True)
    session = http_session(lambda request: html_response(), context, teardown_timeout_s=0.05)

    await asyncio.wait_for(session.close(), timeout=2.0)

    assert context.events == ["unroute_all", "close"]


async def test_launch_failure_degrades_to_plain_http(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_playwright() -> Any:
        raise RuntimeError("Executable doesn't exist at chromium-1234\nrun playwright install")

    monkeypatch.setattr("lead_enricher.scraper.browser.async_playwright", broken_playwright)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: html_response()))
    manager = BrowserManager(make_settings(), http_client=client)

    await manager.start()
    session = await manager.new_session()
    result = await session.fetch("https://www.acme-corp.com/")
    await session.close()
    await manager.stop()

    assert manager.available is False and manager.launch_error == "Executable doesn't exist at chromium-1234"
    assert session.has_browser is False and result.ok and result.method == "httpx"


async def test_chromium_is_launched_with_webrtc_confined_to_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    launches: list[dict[str, Any]] = []

    class FakeBrowser:
        async def close(self) -> None:
            return None

    class FakeChromium:
        async def launch(self, **kwargs: Any) -> FakeBrowser:
            launches.append(kwargs)
            return FakeBrowser()

    class FakePlaywright:
        chromium = FakeChromium()

        async def start(self) -> FakePlaywright:
            return self

        async def stop(self) -> None:
            return None

    monkeypatch.setattr("lead_enricher.scraper.browser.async_playwright", FakePlaywright)
    settings = make_settings()
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: html_response()))
    manager = BrowserManager(settings, http_client=client)

    await manager.start()
    await manager.stop()

    # Without the flag a page's WebRTC/STUN traffic could use UDP that never passes through the egress proxy.
    assert launches == [
        {"headless": settings.headless, "args": ["--force-webrtc-ip-handling-policy=disable_non_proxied_udp"]}
    ]


async def test_guarded_contexts_route_every_host_through_the_egress_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    contexts: list[dict[str, Any]] = []

    class FakeBrowser:
        async def new_context(self, **kwargs: Any) -> FakeContext:
            contexts.append(kwargs)
            return FakeContext()

        async def close(self) -> None:
            return None

    class FakeChromium:
        async def launch(self, **kwargs: Any) -> FakeBrowser:
            return FakeBrowser()

    class FakePlaywright:
        chromium = FakeChromium()

        async def start(self) -> FakePlaywright:
            return self

        async def stop(self) -> None:
            return None

    monkeypatch.setattr("lead_enricher.scraper.browser.async_playwright", FakePlaywright)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: html_response()))
    manager = BrowserManager(make_settings(), http_client=client)

    await manager.start()  # binds the loopback egress proxy (no network traffic)
    session = await manager.new_session()
    await session.close()
    await manager.stop()

    proxy = contexts[0]["proxy"]
    assert proxy["server"].startswith("http://127.0.0.1:")
    assert proxy["bypass"] == ""  # no bypass list: not even loopback skips the guard


# -- real Chromium against a local server ---------------------------------------------------------------------

HYDRATED_PAGE = """<!doctype html><html><head><title>Local SPA</title></head><body>
<div id="banner"><button id="onetrust-accept-btn-handler"
  onclick="document.getElementById('banner').remove(); document.body.dataset.consent = 'accepted';"
  >Accept All</button></div>
<div id="root"></div>
<img src="/pixel.png" alt="pixel">
<script>
  alert('blocking dialog');
  setTimeout(() => {
    document.getElementById('root').innerHTML =
      '<h1>Hydrated headline</h1>' + '<p>Client-rendered paragraph about the company. </p>'.repeat(12);
  }, 300);
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    requests_seen: list[str]

    def do_GET(self) -> None:
        self.requests_seen.append(self.path)
        if self.path == "/":
            self._send(200, HYDRATED_PAGE)
        elif self.path == "/blocked":
            self._send(403, "<html><body>Forbidden</body></html>")
        elif self.path == "/challenge":
            self._send(200, "<html><head><title>Just a moment...</title></head><body></body></html>")
        elif self.path == "/pixel.png":
            self._send(200, "not-a-real-image", "image/png")
        elif self.path == "/hop":
            # A public-looking page that redirects into a host resolving to a refused address.
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{self.server.server_address[1]}/secret")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/secret":
            self._send(200, "<html><body>internal metadata</body></html>")
        else:
            self._send(404, "<html><body>missing</body></html>")

    def _send(self, status: int, body: str, content_type: str = "text/html; charset=utf-8") -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        return None


@pytest.fixture
def local_site() -> Iterator[tuple[str, list[str]]]:
    seen: list[str] = []
    handler = type("Handler", (_Handler,), {"requests_seen": seen})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.browser
async def test_real_chromium_hydrates_stubs_images_and_reports_blocks(local_site: tuple[str, list[str]]) -> None:
    base, seen = local_site
    manager = BrowserManager(make_settings(hydration_timeout_ms=4000))
    await manager.start()
    if not manager.available:
        await manager.stop()
        pytest.skip(f"Chromium is not installed: {manager.launch_error}")
    session = await manager.new_session(allow_private_hosts=True)
    try:
        page = await session.fetch(f"{base}/")
        blocked = await session.fetch(f"{base}/blocked")
        challenge = await session.fetch(f"{base}/challenge")
        missing = await session.fetch(f"{base}/nope")
    finally:
        await session.close()
        await manager.stop()

    assert page.ok and page.method == "playwright" and page.http_status == 200
    assert "Hydrated headline" in page.html  # waited for client-side rendering, not just the HTML shell
    assert 'data-consent="accepted"' in page.html  # cookie banner dismissed; the alert() did not hang the page
    assert "/pixel.png" not in seen  # image answered with the 1x1 GIF, never requested from the server
    assert blocked.status == "blocked" and blocked.http_status == 403 and blocked.fallback_used is False
    assert challenge.status == "blocked" and "Just a moment" in challenge.detail
    assert missing.status == "not_found" and missing.http_status == 404
    assert seen.count("/blocked") == 1 and seen.count("/challenge") == 1  # no retries against a refusal
    assert manager.available is False


@pytest.mark.browser
async def test_real_chromium_refuses_private_hosts_by_default(local_site: tuple[str, list[str]]) -> None:
    base, seen = local_site
    manager = BrowserManager(make_settings())
    await manager.start()
    if not manager.available:
        await manager.stop()
        pytest.skip(f"Chromium is not installed: {manager.launch_error}")
    session = await manager.new_session()
    try:
        result = await session.fetch(f"{base}/")
    finally:
        await session.close()
        await manager.stop()

    assert result.status == "error" and "not a public http(s) URL" in result.detail
    assert seen == []


@pytest.mark.browser
async def test_real_chromium_redirect_into_a_private_address_is_refused_by_the_egress_guard(
    local_site: tuple[str, list[str]],
) -> None:
    """Playwright's route handler only sees the first URL of a redirect chain, so this used to reach /secret."""
    base, seen = local_site
    port = int(base.rsplit(":", 1)[1])

    async def resolver(host: str, _port: int) -> list[str]:
        return {"localhost": ["127.0.0.2"]}.get(host, ["127.0.0.1"])

    guard = EgressGuard(
        resolver=resolver,
        allowed_ports={port},
        ip_allowed=lambda address: address == "127.0.0.1",  # stands in for "public" in this test
        hostname_allowed=lambda host: True,
    )
    manager = BrowserManager(make_settings(), egress_guard=guard)
    await manager.start()
    if not manager.available:
        await manager.stop()
        pytest.skip(f"Chromium is not installed: {manager.launch_error}")
    session = await manager.new_session(allow_private_hosts=True, guarded=True)
    try:
        allowed = await session.fetch(f"{base}/")
        result = await session.fetch(f"{base}/hop")
    finally:
        await session.close()
        await manager.stop()

    assert allowed.ok and allowed.method == "playwright"  # the guarded context still browses normally
    assert result.status == "error" and "refused by egress guard" in result.detail
    assert "127.0.0.2" in result.detail
    assert "/secret" not in seen  # neither Chromium nor the HTTP fallback reached the redirect target
