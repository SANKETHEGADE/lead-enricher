"""URL canonicalisation and the domain scope / SSRF guard."""

from __future__ import annotations

import pytest

from lead_enricher.scraper.discovery import parse_robots
from lead_enricher.scraper.urls import (
    DomainScope,
    brand_label,
    brands_related,
    canonical_key,
    canonicalize_url,
    is_public_http_url,
    normalize_domain,
)


def test_canonicalize_strips_tracking_fragments_and_normalises_shape() -> None:
    url = "HTTPS://WWW.Postman.com:443//company/./about/../about-postman/?utm_source=x&b=2&gclid=abc&a=1#team"

    assert canonicalize_url(url) == "https://www.postman.com/company/about-postman?a=1&b=2"
    assert canonicalize_url("postman.com") == "https://postman.com/"
    assert canonicalize_url("/pricing/", base="https://www.postman.com/") == "https://www.postman.com/pricing"
    assert canonicalize_url("http://postman.com:80/a?fbclid=1&utm_campaign=y") == "http://postman.com/a"


@pytest.mark.parametrize(
    "bad", ["", "   ", "mailto:a@b.com", "javascript:alert(1)", "ftp://postman.com/x", "file:///etc/passwd"]
)
def test_canonicalize_rejects_non_http_urls(bad: str) -> None:
    with pytest.raises(ValueError):
        canonicalize_url(bad)


def test_canonical_key_treats_www_scheme_and_tracking_as_the_same_page() -> None:
    assert canonical_key("https://www.postman.com/about/?utm_medium=cpc#x") == canonical_key("http://postman.com/about")
    assert canonical_key("https://postman.com") == "postman.com/"
    assert canonical_key("https://postman.com/a?x=1") != canonical_key("https://postman.com/a?x=2")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postman.com", "postman.com"),
        ("https://www.Postman.com/pricing?x=1", "postman.com"),
        ("  WWW.supabase.com. ", "supabase.com"),
        ("vapi.ai/", "vapi.ai"),
    ],
)
def test_normalize_domain_accepts_common_input_shapes(raw: str, expected: str) -> None:
    assert normalize_domain(raw) == expected


@pytest.mark.parametrize(
    "bad", ["", "localhost", "127.0.0.1", "http://169.254.169.254/latest", "intranet", "user:pw@postman.com", "a.local"]
)
def test_normalize_domain_rejects_non_public_targets(bad: str) -> None:
    with pytest.raises(ValueError):
        normalize_domain(bad)


@pytest.mark.parametrize(
    ("url", "public"),
    [
        ("https://www.postman.com/about", True),
        ("http://postman.com", True),
        ("https://127.0.0.1/admin", False),
        ("http://[::1]/", False),
        ("http://2130706433/", False),  # decimal form of 127.0.0.1
        ("http://0x7f.0.0.1/", False),
        ("https://localhost/", False),
        ("https://metadata.internal/", False),
        ("https://postman.com:8443/", False),
        ("https://user:pw@postman.com/", False),
        ("ftp://postman.com/", False),
        ("not a url", False),
    ],
)
def test_is_public_http_url(url: str, public: bool) -> None:
    assert is_public_http_url(url) is public


def test_scope_allows_the_domain_and_its_subdomains_only() -> None:
    scope = DomainScope("https://www.Postman.com/")

    assert scope.domain == "postman.com"
    assert scope.check("https://www.postman.com/company/about-postman/").allowed
    assert scope.check("https://blog.postman.com/engineering").allowed
    assert scope.check("/pricing").url == "https://postman.com/pricing"
    assert scope.check("about").url == "https://postman.com/about"
    assert scope.check("postman.com/contact").url == "https://postman.com/contact"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("about.html", "https://postman.com/about.html"),
        ("index.htm", "https://postman.com/index.htm"),
        ("contact.php?ref=nav", "https://postman.com/contact.php"),
        ("Default.ASPX", "https://postman.com/Default.ASPX"),
        ("page.jsp#team", "https://postman.com/page.jsp"),
        ("company/about.html", "https://postman.com/company/about.html"),
    ],
)
def test_bare_page_filenames_resolve_as_paths_not_hosts(raw: str, expected: str) -> None:
    scope = DomainScope("postman.com")

    assert scope.resolve(raw) == expected
    assert scope.check(raw).allowed  # previously "about.html" was read as a host and refused as out of scope


def test_schemeless_hosts_are_still_resolved_as_urls() -> None:
    scope = DomainScope("postman.com")

    assert scope.resolve("www.postman.com/about.html") == "https://www.postman.com/about.html"
    assert scope.check("evil.com/contact.php").reason == "out_of_scope_domain"


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("https://evil.com/about", "out_of_scope_domain"),
        ("https://postman.com.evil.com/about", "out_of_scope_domain"),
        ("https://evilpostman.com/", "out_of_scope_domain"),
        ("https://postman.com@evil.com/", "credentials_in_url"),
        ("https://user:pw@postman.com/", "credentials_in_url"),
        ("http://169.254.169.254/latest/meta-data/", "private_or_ip_host"),
        ("http://localhost/admin", "private_or_ip_host"),
        ("https://postman.com:8080/", "non_standard_port"),
        ("file:///etc/passwd", "unsupported_scheme"),
        ("javascript:alert(1)", "unsupported_scheme"),
        ("", "empty"),
    ],
)
def test_scope_rejects_ssrf_and_out_of_scope_targets(url: str, reason: str) -> None:
    decision = DomainScope("postman.com").check(url)

    assert decision.allowed is False
    assert decision.reason == reason


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("/brand/logo.png", "binary_file"),
        ("/whitepaper.pdf", "binary_file"),
        ("/downloads/app.zip", "binary_file"),
        ("/sitemap.xml", "binary_file"),
        ("/login", "auth_or_account_page"),
        ("/signup?plan=pro", "auth_or_account_page"),
        ("/account/settings", "auth_or_account_page"),
        ("https://app.postman.com/workspace", "auth_or_account_page"),
        ("/blog/2023/05/some-post", "dated_blog_archive"),
        ("/docs/getting-started", "docs_low_priority"),
        ("https://docs.postman.com/intro", "docs_low_priority"),
    ],
)
def test_scope_rejects_binaries_and_crawler_sinks(path: str, reason: str) -> None:
    decision = DomainScope("postman.com").check(path)

    assert decision.allowed is False
    assert decision.reason == reason


def test_scope_allows_useful_lookalikes_of_sink_paths() -> None:
    scope = DomainScope("postman.com")

    assert scope.check("/blog").allowed  # the blog index is fine; only dated archives are sinks
    assert scope.check("/accounting-software").allowed  # not /account
    assert scope.check("/legal/privacy").allowed
    assert scope.check("/sitemap.xml", allow_text_resources=True).allowed


def test_docs_are_unlocked_only_as_a_last_resort() -> None:
    scope = DomainScope("postman.com")
    assert scope.check("/docs/intro").allowed is False

    scope.docs_unlocked = True

    assert scope.check("/docs/intro").allowed is True
    assert scope.check("/login").allowed is False  # auth pages never unlock


def test_scope_honours_robots_txt_when_enabled() -> None:
    robots, sitemaps = parse_robots("User-agent: *\nDisallow: /private/\nSitemap: https://postman.com/sitemap.xml\n")
    scope = DomainScope("postman.com", robots=robots)

    assert sitemaps == ["https://postman.com/sitemap.xml"]
    assert scope.check("/private/roadmap").reason == "robots_disallowed"
    assert scope.check("/about").allowed

    scope.respect_robots = False
    assert scope.check("/private/roadmap").allowed


def test_adopt_origin_learns_www_and_cross_domain_homepage_redirects() -> None:
    scope = DomainScope("postman.com")

    assert scope.adopt_origin("https://www.postman.com/") is None  # same site: only the origin changes
    assert scope.preferred_origin == "https://www.postman.com"
    assert scope.check("/pricing").url == "https://www.postman.com/pricing"

    assert scope.adopt_origin("https://www.getpostman.io/home") == "getpostman.io"  # rebrand / alias
    assert scope.check("https://getpostman.io/about").allowed
    assert scope.adopt_origin("http://127.0.0.1/") is None  # never adopt a private target
    assert not scope.url_in_scope("http://127.0.0.1/")


def test_adopt_origin_refuses_redirects_to_unrelated_domains() -> None:
    scope = DomainScope("vapi.ai")

    assert scope.adopt_origin("https://parked-domains.example-registrar.com/vapi") is None
    assert scope.foreign_redirect == "parked-domains.example-registrar.com"
    assert scope.preferred_origin == "https://vapi.ai"  # origin unchanged
    assert scope.allowed_domains == {"vapi.ai"}
    assert scope.check("https://parked-domains.example-registrar.com/about").reason == "out_of_scope_domain"


@pytest.mark.parametrize(
    ("first", "second", "related"),
    [
        ("postman.com", "www.getpostman.io", True),
        ("supabase.com", "supabase.io", True),
        ("acme-corp.com", "acmecorp.co.uk", True),
        ("vapi.ai", "getvapi.com", True),  # get-/-hq-style aliases of 4+ letter brands
        ("vapi.ai", "bitly.com", False),
        ("box.com", "dropbox.com", False),  # 3-letter label: substring matches are too weak
    ],
)
def test_brand_relatedness(first: str, second: str, related: bool) -> None:
    assert brands_related(first, second) is related


def test_brand_label_handles_country_second_level_suffixes() -> None:
    assert brand_label("www.acme.co.uk") == "acme"
    assert brand_label("shop.acme.com") == "acme"
    assert brand_label("acme.io") == "acme"


def test_robots_groups_for_the_crawler_token_take_precedence() -> None:
    robots, _ = parse_robots("User-agent: LeadEnricher\nDisallow: /team\n\nUser-agent: *\nDisallow: /private/\n")
    scope = DomainScope("postman.com", robots=robots, robots_agent="LeadEnricher")
    generic = DomainScope("postman.com", robots=robots)

    assert scope.check("/team").reason == "robots_disallowed"  # our own group applies to us
    assert scope.check("/private/x").allowed  # ...and replaces the * group, per the robots.txt standard
    assert generic.check("/team").allowed and not generic.check("/private/x").allowed
