"""Site discovery: existence probes, candidate scoring, sitemap reading (gzip, child-sitemap priority)."""

from __future__ import annotations

import gzip
from collections.abc import Callable

import httpx

from conftest import FakeFetcher, make_settings
from lead_enricher.scraper.browser import DomainBrowserSession
from lead_enricher.scraper.cleaner import LinkRef
from lead_enricher.scraper.discovery import build_candidates, probe_high_signal_paths, read_text_resources
from lead_enricher.scraper.urls import DomainScope, canonical_key

REAL_PAGE = "<html><head><title>{title}</title></head><body><main>" + "<p>Real content.</p>" * 40 + "</main></body>"


def http_session(handler: Callable[[httpx.Request], httpx.Response]) -> DomainBrowserSession:
    return DomainBrowserSession(None, httpx.AsyncClient(transport=httpx.MockTransport(handler)), make_settings())


def page(title: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, text=REAL_PAGE.format(title=title), headers={"content-type": "text/html"})


def urlset(*urls: str) -> str:
    entries = "".join(f"<url><loc>{url}</loc></url>" for url in urls)
    return f'<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</urlset>'


def sitemap_index(*urls: str) -> str:
    entries = "".join(f"<sitemap><loc>{url}</loc></sitemap>" for url in urls)
    return f'<?xml version="1.0"?><sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</sitemapindex>'


# -- existence probes ---------------------------------------------------------------------------------------


async def test_probe_treats_a_200_with_a_not_found_title_as_missing() -> None:
    responses = {
        "/about": page("Page Not Found | Acme"),
        "/pricing": page("404"),
        "/company": page("Sorry, this page doesn't exist"),
        "/team": page("Our team | Acme"),
        "/contact": page("Not found", status=404),
    }
    session = http_session(lambda request: responses.get(request.url.path, httpx.Response(404)))

    statuses = {path: await session.probe(f"https://acme-corp.com{path}") for path in responses}

    assert statuses == {"/about": 404, "/pricing": 404, "/company": 404, "/team": 200, "/contact": 404}


async def test_soft_404_probes_do_not_become_candidates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/team":
            return page("Meet the team")
        return page("Page not found")  # an SPA catch-all route answers every other path with HTTP 200

    scope = DomainScope("acme-corp.com")
    probes = await probe_high_signal_paths(http_session(handler), scope, set())
    candidates = build_candidates(
        scope,
        homepage_links=[],
        sitemap_urls=[],
        llms_links=[],
        probe_results=probes,
        exclude_keys=set(),
        limit=20,
    )

    assert [candidate.url for candidate in candidates] == ["https://acme-corp.com/team"]
    assert candidates[0].sources == ["probe"]


# -- candidate scoring --------------------------------------------------------------------------------------


def candidates_for(
    *,
    homepage_links: list[LinkRef] | None = None,
    sitemap_urls: list[str] | None = None,
    llms_links: list[tuple[str, str]] | None = None,
    probe_results: dict[str, int | None] | None = None,
) -> dict[str, tuple[float, str, list[str]]]:
    found = build_candidates(
        DomainScope("acme-corp.com"),
        homepage_links=homepage_links or [],
        sitemap_urls=sitemap_urls or [],
        llms_links=llms_links or [],
        probe_results=probe_results or {},
        exclude_keys=set(),
        limit=20,
    )
    return {candidate.url: (candidate.score, candidate.priority, candidate.sources) for candidate in found}


def test_guessed_paths_rank_below_the_same_pages_found_on_the_site() -> None:
    team = "https://acme-corp.com/team"
    guessed = candidates_for(probe_results={team: None, "https://acme-corp.com/contact": 403})
    in_sitemap = candidates_for(sitemap_urls=[team])
    linked = candidates_for(homepage_links=[LinkRef(team, "Team", "nav")])
    probed = candidates_for(probe_results={team: 200})

    assert guessed[team][0] < in_sitemap[team][0] < probed[team][0] < linked[team][0]
    assert guessed[team][1] == "medium"  # an unverified guess is never "high" priority
    assert guessed["https://acme-corp.com/contact"][2] == ["guess"]


def test_a_guess_never_adds_corroboration_to_a_discovered_candidate() -> None:
    team = "https://acme-corp.com/team"

    alone = candidates_for(llms_links=[(team, "Team")])
    with_guess = candidates_for(llms_links=[(team, "Team")], probe_results={team: None})

    assert with_guess[team] == alone[team]
    assert with_guess[team][2] == ["llms"]


# -- sitemaps -----------------------------------------------------------------------------------------------


def fetcher_with_index(origin: str, children: list[str]) -> FakeFetcher:
    fetcher = FakeFetcher()
    fetcher.texts[canonical_key(f"{origin}/sitemap.xml")] = sitemap_index(*children)
    for index, child in enumerate(children):
        fetcher.texts[canonical_key(child)] = urlset(f"{origin}/page-{index}")
    return fetcher


async def test_company_and_page_sitemaps_are_read_before_numbered_shards() -> None:
    # postman.com contains "post": the host must not mark every child sitemap as a low-value blog sitemap.
    origin = "https://postman.com"
    children = [
        f"{origin}/sitemap-1.xml",
        f"{origin}/sitemap_posts_12.xml",
        f"{origin}/sitemap-2.xml",
        f"{origin}/sitemaps/blog.xml",
        f"{origin}/sitemap-company.xml",
        f"{origin}/page-sitemap.xml",
        f"{origin}/sitemap-core.xml.gz",
    ]

    resources = await read_text_resources(fetcher_with_index(origin, children), DomainScope("postman.com"))

    assert resources.sitemaps_read == [
        f"{origin}/sitemap.xml",
        f"{origin}/page-sitemap.xml",
        f"{origin}/sitemap-company.xml",
        f"{origin}/sitemap-core.xml.gz",
    ]


async def test_numbered_shards_are_read_in_numeric_order_and_blog_sitemaps_last() -> None:
    origin = "https://acme-corp.com"
    children = [
        f"{origin}/post-sitemap.xml",
        f"{origin}/sitemap-12.xml",
        f"{origin}/sitemap-2.xml",
        f"{origin}/sitemap-1.xml",
        f"{origin}/sitemap-misc.xml",
    ]

    resources = await read_text_resources(fetcher_with_index(origin, children), DomainScope("acme-corp.com"))

    assert resources.sitemaps_read[1:] == [
        f"{origin}/sitemap-misc.xml",
        f"{origin}/sitemap-1.xml",
        f"{origin}/sitemap-2.xml",
    ]


async def test_fetch_text_inflates_gzipped_sitemaps() -> None:
    xml = urlset("https://acme-corp.com/about", "https://acme-corp.com/team")
    served = {
        "/sitemap.xml": httpx.Response(200, text=sitemap_index("https://acme-corp.com/sitemap-pages.xml.gz")),
        "/sitemap-pages.xml.gz": httpx.Response(
            200, content=gzip.compress(xml.encode()), headers={"content-type": "application/x-gzip"}
        ),
    }
    session = http_session(lambda request: served.get(request.url.path, httpx.Response(404)))

    direct = await session.fetch_text("https://acme-corp.com/sitemap-pages.xml.gz")
    resources = await read_text_resources(session, DomainScope("acme-corp.com"))

    assert direct.ok and direct.text == xml
    assert resources.sitemaps_read[-1] == "https://acme-corp.com/sitemap-pages.xml.gz"
    assert resources.sitemap_urls == ["https://acme-corp.com/about", "https://acme-corp.com/team"]


async def test_fetch_text_caps_the_inflated_size_of_a_gzip_bomb() -> None:
    bomb = gzip.compress(b"<url><loc>https://acme-corp.com/x</loc></url>" * 400_000)  # ~18MB inflated
    session = http_session(lambda request: httpx.Response(200, content=bomb))

    result = await session.fetch_text("https://acme-corp.com/sitemap-1.xml.gz", max_bytes=100_000)

    assert len(bomb) < 200_000
    assert result.ok and len(result.text) == 100_000  # inflation stopped at max_bytes


async def test_fetch_text_reports_corrupt_gzip_and_keeps_transport_compression_working() -> None:
    xml = urlset("https://acme-corp.com/pricing")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/broken.xml.gz":
            return httpx.Response(200, content=b"\x1f\x8b" + b"not really gzip")
        # Content-Encoding: gzip is undone by the HTTP client; the body is plain XML by the time it is read.
        return httpx.Response(200, content=gzip.compress(xml.encode()), headers={"content-encoding": "gzip"})

    session = http_session(handler)

    broken = await session.fetch_text("https://acme-corp.com/broken.xml.gz")
    encoded = await session.fetch_text("https://acme-corp.com/sitemap.xml")

    assert broken.ok is False and broken.detail == "invalid gzip data"
    assert encoded.ok and encoded.text == xml
