"""Two-pass DOM pipeline: Pass-1 harvesting, Pass-2 noise removal, de-duplication, budgeting, metrics."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from conftest import ACME_HOME, SAMPLE_HTML
from lead_enricher.scraper.cleaner import (
    _FORM_PROVIDER_RE,
    _MAX_LINKS,
    BlockDeduper,
    TokenEstimator,
    clean_to_markdown,
    content_fingerprint,
    fit_to_token_budget,
    format_compression,
    harvest_page,
    is_form_provider_url,
    process_page,
    reduction_pct,
)
from lead_enricher.scraper.extractors import decode_cfemail, extract_emails, extract_phones
from lead_enricher.scraper.urls import DomainScope


def scope() -> DomainScope:
    return DomainScope("acme-corp.com")


# -- Pass 1 ---------------------------------------------------------------------------------------


def test_pass1_harvests_contacts_that_live_in_nav_and_footer() -> None:
    harvest = harvest_page(SAMPLE_HTML, ACME_HOME, scope())
    by_email = {entry.email: entry for entry in harvest.emails}

    assert by_email["hello@acme-corp.com"].origin == "mailto"
    assert by_email["hello@acme-corp.com"].zone == "footer"
    assert by_email["security@acme-corp.com"].origin == "mailto"
    assert harvest.phones == ["+14155550100"]
    platforms = {link.platform: link for link in harvest.social_links}
    assert platforms["linkedin_company"].url == "https://www.linkedin.com/company/acme-corp"
    assert platforms["github"].url == "https://github.com/acme-corp"
    assert platforms["x"].url == "https://x.com/acmecorp"
    assert platforms["discord"].url == "https://discord.gg/acme"
    assert all(link.zone == "footer" for link in platforms.values())
    assert any("Acme Corporation, Inc." in snippet for snippet in harvest.footer_snippets)
    assert any("548 Market Street" in snippet for snippet in harvest.footer_snippets)


def test_pass1_reads_title_meta_and_json_ld() -> None:
    harvest = harvest_page(SAMPLE_HTML, ACME_HOME, scope())

    assert harvest.title == "Acme Corp | API testing platform for developers"
    assert harvest.meta_description.startswith("Acme builds an API testing platform")
    assert harvest.og_description == "Ship reliable APIs faster with Acme."
    organization = harvest.json_ld[0]
    assert organization["@type"] == "Organization"
    assert organization["legalName"] == "Acme Corporation, Inc."
    assert organization["contactPoint"]["email"] == "sales@acme-corp.com"
    assert organization["founder"] == {"@type": "Person", "name": "Jane Roe", "jobTitle": "Co-founder & CEO"}
    # The JSON-LD e-mail is harvested even though it never renders as visible text.
    assert {entry.email: entry.origin for entry in harvest.emails}["sales@acme-corp.com"] == "jsonld"


def test_pass1_filters_false_positive_emails() -> None:
    harvest = harvest_page(SAMPLE_HTML, ACME_HOME, scope())
    addresses = set(harvest.email_addresses())

    assert "support@acme-corp.com" in addresses  # only present inside an inline JSON payload
    assert not any(address.endswith(".png") for address in addresses)  # logo@2x.png, hero@2x.png
    assert "name@example.com" not in addresses
    assert extract_emails("icon@2x.png sprite@3x.webp react@18.2.0 0123456789abcdef0123@sentry.io") == []
    assert extract_emails("Write to Sales@Acme-Corp.com.") == ["sales@acme-corp.com"]


def test_a_phone_number_that_ends_a_sentence_is_extracted() -> None:
    assert extract_phones("Call us at (415) 555-0100.") == ["(415) 555-0100"]
    assert extract_phones("Sales: +1 415 555 0100. Support: 415-555-0199.") == ["+1 415 555 0100", "415-555-0199"]


def test_dotted_versions_and_addresses_are_not_phone_numbers() -> None:
    assert extract_phones("Upgrade to 1.2.3.4 or build 10.0.19041.1234.") == []
    assert extract_phones("The proxy listens on 192.168.100.200. Release 2.10.3.4567.89 ships today.") == []


def test_pass1_links_linkedin_profiles_to_their_card_context() -> None:
    harvest = harvest_page(SAMPLE_HTML, ACME_HOME, scope())
    profiles = {link.url: link for link in harvest.linkedin_profiles}

    jane = profiles["https://www.linkedin.com/in/jane-roe-acme/"]
    assert "Jane Roe" in jane.context and "CEO" in jane.context
    raj = profiles["https://www.linkedin.com/in/rajpatel?trk=team"]
    assert "Raj Patel" in raj.context and "CTO" in raj.context
    # A profile URL that exists only as an escaped string in inline JSON is still indexed as evidence.
    assert "linkedin.com/in/rajpatel" in harvest.url_index


def test_pass1_zone_tags_internal_links_resolved_against_final_url() -> None:
    # The page was requested as acme-corp.com but landed on www.acme-corp.com: links resolve against that.
    harvest = harvest_page(SAMPLE_HTML, ACME_HOME, scope())
    links = {link.url: link for link in harvest.internal_links}

    assert links["https://www.acme-corp.com/pricing"].zone == "nav"  # utm_source stripped
    assert links["https://www.acme-corp.com/about"].zone == "nav"  # #team fragment stripped
    assert links["https://www.acme-corp.com/contact"].zone == "main"
    assert links["https://www.acme-corp.com/security"].zone == "footer"
    assert "https://careers.acme-corp.com/" in links  # subdomain is in scope
    assert not any("partner.example.org" in url for url in links)  # external link is not "internal"


def test_pass1_decodes_cloudflare_obfuscated_email() -> None:
    key = 0x5A
    encoded = f"{key:02x}" + "".join(f"{ord(char) ^ key:02x}" for char in "press@acme-corp.com")
    link = f'<a class="__cf_email__" data-cfemail="{encoded}">[email protected]</a>'
    html = f"<html><body><footer>{link}</footer></body></html>"

    assert decode_cfemail(encoded) == "press@acme-corp.com"
    harvest = harvest_page(html, ACME_HOME, scope())
    assert {entry.email: entry.origin for entry in harvest.emails} == {"press@acme-corp.com": "cfemail"}


def test_pass1_detects_contact_forms() -> None:
    native = """<html><body><main><form action="/submit">
        <input type="text" name="first_name"><input type="email" name="email"><textarea name="message"></textarea>
      </form></main></body></html>"""
    newsletter = '<html><body><form><input type="email" name="email"><input type="submit"></form></body></html>'
    embedded = '<html><body><iframe src="https://meetings.hubspot.com/meetings/acme"></iframe></body></html>'

    assert harvest_page(native, ACME_HOME).contact_form == "native"
    assert harvest_page(newsletter, ACME_HOME).contact_form is None
    assert harvest_page(embedded, ACME_HOME).contact_form == "embedded:meetings.hubspot.com"


def test_pass1_detects_protocol_relative_embeds_only_at_a_host_boundary() -> None:
    def page(src: str) -> str:
        return f'<html><body><script src="{src}"></script></body></html>'

    assert harvest_page(page("//js.hsforms.net/forms/embed/v2.js"), ACME_HOME).contact_form == "embedded:hsforms.net"
    assert harvest_page(page("https://medicalcal.com/widget.js"), ACME_HOME).contact_form is None
    assert is_form_provider_url("https://meetings.hubspot.com/jane-roe")  # HubSpot's usual meetings host
    assert is_form_provider_url("calendly.com/acme/intro")  # scheme-less, as found in page text
    assert not is_form_provider_url("mailto:sales@calendly.com")


def test_pass1_keeps_nav_footer_and_key_path_links_on_link_heavy_pages() -> None:
    posts = "".join(f'<a href="/blog/post-{index}">Post {index}</a>' for index in range(_MAX_LINKS + 100))
    html = f"""<html><body>
      <nav><a href="/product">Product</a></nav>
      <main>{posts}<a href="/leadership">Our leadership</a></main>
      <footer><a href="/about">About</a><a href="/legal/privacy">Privacy</a><a href="/changelog">Changelog</a></footer>
    </body></html>"""

    links = {link.url: link for link in harvest_page(html, ACME_HOME, scope()).internal_links}

    assert len(links) == _MAX_LINKS
    for path in ("/product", "/leadership", "/about", "/legal/privacy", "/changelog"):
        assert f"https://www.acme-corp.com{path}" in links  # previously crowded out by the 500 post links
    assert links["https://www.acme-corp.com/about"].zone == "footer"
    assert "https://www.acme-corp.com/blog/post-0" in links  # ordinary links fill the remaining room in order
    assert "https://www.acme-corp.com/blog/post-499" not in links


def test_pass1_surfaces_off_site_booking_and_form_links() -> None:
    html = """<html><body>
      <nav><a href="https://share.hsforms.com/1AbCdEf?utm_source=nav#top">Contact sales</a></nav>
      <main>
        <p><a href="https://calendly.com/acme/demo">Book a demo</a> or
           <a href="https://www.typeform.com/">Typeform</a> or <a href="https://local.com/">our local partner</a>.</p>
        <a href="https://evil.example.org/calendly.com/x">Lookalike</a>
        <iframe src="https://form.typeform.com/to/xyz" title="Contact form"></iframe>
      </main>
    </body></html>"""

    harvest = harvest_page(html, ACME_HOME, scope())
    forms = {link.url: link for link in harvest.form_links}
    markdown = clean_to_markdown(html, ACME_HOME, scope())

    assert forms["https://share.hsforms.com/1AbCdEf?utm_source=nav"].zone == "nav"
    assert forms["https://calendly.com/acme/demo"].text == "Book a demo"
    assert forms["https://form.typeform.com/to/xyz"].text == "Contact form"  # embedded widget
    assert "https://local.com/" not in forms and not any("evil.example.org" in url for url in forms)
    assert "[Book a demo](https://calendly.com/acme/demo)" in markdown  # the booking URL survives Pass 2
    assert "our local partner" in markdown and "local.com" not in markdown  # cal.com/ needs a host boundary
    assert "Contact sales" not in markdown  # nav is stripped in Pass 2; the link lives on in harvest.form_links


def test_form_provider_matching_needs_a_host_boundary() -> None:
    assert is_form_provider_url("https://cal.com/jane/30min")
    assert is_form_provider_url("https://meetings.hubspot.com/meetings/acme")
    assert is_form_provider_url("https://docs.google.com/forms/d/e/abc/viewform")
    assert not is_form_provider_url("https://tropical.com/menu")
    assert not is_form_provider_url("https://example.org/redirect/calendly.com/acme")
    assert not is_form_provider_url("ftp://calendly.com/acme")
    assert _FORM_PROVIDER_RE.search("https://calendly.com/acme")  # the shared pattern keeps its name


# -- Pass 2 ---------------------------------------------------------------------------------------


def test_pass2_strips_scripts_styles_svg_hidden_nodes_and_consent_ui() -> None:
    markdown = clean_to_markdown(SAMPLE_HTML, ACME_HOME, scope())

    for noise in (
        "do-not-leak-this-script-body",
        ".hero { color",
        "svg-noise-text",
        "hidden-inline-style-text",
        "aria-hidden-decoration-text",
        "noscript-fallback-text",
        "We use cookies",
        "Accept All",
        "__NEXT_DATA__",
    ):
        assert noise not in markdown


def test_pass2_strips_nav_and_footer_but_keeps_the_header_holding_the_h1() -> None:
    markdown = clean_to_markdown(SAMPLE_HTML, ACME_HOME, scope())

    assert "Log in" not in markdown  # site-chrome <header> without an <h1> is removed with its nav
    assert "All rights reserved" not in markdown  # footer removed (its contacts were saved by Pass 1)
    assert markdown.startswith("# The API platform for fast-moving teams")  # hero <header> survives
    assert "**30,000 engineering teams**" in markdown


def test_pass2_keeps_pricing_tables_headings_and_nested_lists() -> None:
    markdown = clean_to_markdown(SAMPLE_HTML, ACME_HOME, scope())

    assert "| Plan | Price | Seats |\n| --- | --- | --- |" in markdown
    assert "| Team | $49 / month | 25 |" in markdown
    assert "| Enterprise | Custom | Unlimited |" in markdown
    assert "## Pricing" in markdown and "### Jane Roe" in markdown
    assert "- Contract testing\n- Monitoring\n  - Uptime checks" in markdown


def test_pass2_keeps_only_high_value_link_urls() -> None:
    markdown = clean_to_markdown(SAMPLE_HTML, ACME_HOME, scope())

    assert "[contact sales](https://www.acme-corp.com/contact)" in markdown  # key internal link
    assert "[Jane Roe on LinkedIn](https://www.linkedin.com/in/jane-roe-acme/)" in markdown  # aria-label text
    assert "[LinkedIn](https://www.linkedin.com/in/rajpatel)" in markdown  # tracking parameter dropped
    assert "independent review" in markdown and "partner.example.org" not in markdown  # text only


def test_pass2_renders_aria_role_tables() -> None:
    html = """<html><body><main><div role="table">
        <div role="row"><span role="columnheader">Plan</span><span role="columnheader">Price</span></div>
        <div role="row"><span role="cell">Pro</span><span role="cell">$25</span></div>
      </div></main></body></html>"""

    assert clean_to_markdown(html, ACME_HOME) == "| Plan | Price |\n| --- | --- |\n| Pro | $25 |"


def test_pass2_replaces_forms_with_a_compact_marker() -> None:
    html = """<html><body><main><h1>Contact</h1><form>
        <label>Work email</label><input type="email" name="email">
        <label>Message</label><textarea name="message"></textarea><button>Send</button>
      </form></main></body></html>"""
    markdown = clean_to_markdown(html, ACME_HOME)

    assert "[Form on this page - fields: Work email" in markdown
    assert "Send" not in markdown


def test_pass2_consent_markers_do_not_delete_content() -> None:
    html = """<html><body>
      <div class="truste_overlay">TrustArc overlay text</div>
      <div id="trustarc-banner">We value your privacy</div>
      <div class="sticky-cta">Book a demo today</div>
      <main>
        <section class="trusted-by"><h2>Trusted by</h2><p>Stripe, Shopify and Atlassian rely on Acme.</p></section>
        <div class="cookie-policy"><h2>Cookie policy</h2><p>We set a session cookie for login only.</p></div>
        <div class="cookie-banner" role="dialog"><p>Modal cookie banner text</p></div>
        <div role="dialog" aria-modal="true"><div class="consent-copy">Nested consent copy</div></div>
      </main>
      <div class="cookie-banner">Body-level cookie banner</div>
    </body></html>"""

    markdown = clean_to_markdown(html, ACME_HOME, scope())

    assert "Stripe, Shopify and Atlassian" in markdown  # "trusted-by" is not TrustArc's "truste"
    assert "session cookie for login only" in markdown  # cookie wording inside <main> is content
    assert "Book a demo today" in markdown  # "sticky-" is not CookieYes' "cky-"
    for banner in ("TrustArc overlay", "We value your privacy", "Modal cookie banner", "Nested consent", "Body-level"):
        assert banner not in markdown


def test_pass2_keeps_article_and_section_headers() -> None:
    html = """<html><body>
      <header class="site"><a href="/">Home</a> <span>Site chrome tagline</span></header>
      <main>
        <article><header><h2>Meet our new CEO</h2><p>By Jane Roe, Chief Executive Officer</p></header>
          <p>Jane joined Acme in 2026.</p></article>
        <section><header><h2>Leadership</h2><p>The people who run Acme.</p></header></section>
      </main>
    </body></html>"""

    markdown = clean_to_markdown(html, ACME_HOME, scope())

    assert "Site chrome tagline" not in markdown  # a top-level header without an <h1> is still chrome
    assert "By Jane Roe, Chief Executive Officer" in markdown
    assert "## Leadership\n\nThe people who run Acme." in markdown


# -- de-duplication ---------------------------------------------------------------------------------


def test_cross_page_dedup_drops_repeated_blocks_once_seen() -> None:
    banner = "Trusted by 30,000 engineering teams at companies of every size around the world."
    page_one = f"# Home\n\n{banner}\n\nHomepage-only paragraph that is long enough to be hashed properly."
    page_two = f"# Pricing\n\n{banner}\n\nPricing-only paragraph that is long enough to be hashed properly."
    deduper = BlockDeduper()

    first, dropped_first = deduper.filter(page_one)
    second, dropped_second = deduper.filter(page_two)

    assert dropped_first == 0 and banner in first
    assert dropped_second == 1 and banner not in second
    assert "Pricing-only paragraph" in second and second.startswith("# Pricing")
    assert deduper.dropped_blocks == 1 and deduper.dropped_chars == len(banner)


def test_dedup_keeps_short_blocks_and_removes_orphaned_headings() -> None:
    testimonial = "Acme cut our regression time in half and paid for itself within a single quarter."
    deduper = BlockDeduper()
    deduper.filter(f"## What customers say\n\n{testimonial}")

    result, dropped = deduper.filter(
        f"# About\n\nShort line\n\n## What customers say\n\n{testimonial}\n\n## Team\n\nJane"
    )

    assert dropped == 1
    assert "Short line" in result  # under 40 chars: never treated as boilerplate
    assert "What customers say" not in result  # heading left without content is removed
    assert "## Team\n\nJane" in result


def test_identical_page_under_another_url_is_flagged_duplicate() -> None:
    estimator = TokenEstimator("heuristic")
    first = process_page(SAMPLE_HTML, ACME_HOME, estimator, scope(), BlockDeduper())

    second = process_page(
        SAMPLE_HTML, "https://www.acme-corp.com/home", estimator, scope(), BlockDeduper(), {first.content_hash}
    )

    assert second.duplicate is True and second.content_hash == first.content_hash
    assert content_fingerprint("Hello   World") == content_fingerprint("hello world")


# -- budgeting and metrics ----------------------------------------------------------------------------


def test_budget_keeps_keyword_sections_instead_of_cutting_the_tail() -> None:
    filler = "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt. " * 6
    sections = ["# Acme\n\nAcme is the API platform for fast-moving teams."]
    sections += [f"## Feature {index}\n\n{filler}" for index in range(1, 9)]
    sections.append("## Leadership\n\nJane Roe, co-founder and CEO. Raj Patel, founder and CTO.")
    sections.append(f"## More filler\n\n{filler}")
    sections.append("## Contact\n\nEnterprise support and pricing questions: contact sales@acme-corp.com.")
    markdown = "\n\n".join(sections)
    estimator = TokenEstimator("heuristic")

    result = fit_to_token_budget(markdown, 260, estimator)

    assert result.truncated is True and result.kept_sections < result.total_sections
    assert estimator.count(result.text) <= 300
    assert result.text.startswith("# Acme")  # head is always kept
    assert "Jane Roe, co-founder and CEO" in result.text  # deep leadership section survives
    assert "sales@acme-corp.com" in result.text  # the very last section survives too
    assert "lower-signal section(s) omitted" in result.text
    assert result.text.index("## Leadership") < result.text.index("## Contact")  # document order preserved


def test_budget_returns_small_pages_untouched() -> None:
    result = fit_to_token_budget("# Title\n\nShort page.", 500, TokenEstimator("heuristic"))

    assert result.truncated is False and result.text == "# Title\n\nShort page."


def test_budget_lets_a_single_section_page_use_the_whole_budget() -> None:
    paragraphs = [f"Paragraph {index}: Acme builds API tooling for platform teams worldwide." for index in range(80)]
    markdown = "# Acme\n\n" + "\n\n".join(paragraphs)
    estimator = TokenEstimator("heuristic")

    result = fit_to_token_budget(markdown, 400, estimator)

    assert result.truncated is True and result.kept_sections == result.total_sections == 1
    assert 360 <= estimator.count(result.text) <= 400  # previously capped at the 35% head share (~140 tokens)
    assert result.text.endswith("[... section truncated ...]")


def test_budget_gives_a_sparse_page_head_the_unspent_budget() -> None:
    paragraphs = [f"Paragraph {index}: the long hero section keeps describing the product." for index in range(80)]
    sections = ["# Acme\n\n" + "\n\n".join(paragraphs), "## Contact\n\nWrite to sales@acme-corp.com."]
    estimator = TokenEstimator("heuristic")

    result = fit_to_token_budget("\n\n".join(sections), 400, estimator)

    assert "sales@acme-corp.com" in result.text  # the keyword section is still kept first
    assert "Paragraph 15:" in result.text  # ...and the head grew past its 35% share (~7 paragraphs)
    assert 360 <= estimator.count(result.text) <= 400


def test_budget_ranks_leadership_and_hq_sections_by_the_new_keywords() -> None:
    filler = "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt. " * 6
    head = "# Acme\n\nAcme is the API platform."
    leaders = "## Who runs Acme\n\nMaria Gomez is President and COO; Li Wei is CFO and Chief of Staff."
    tail = "Lorem ipsum dolor sit amet elit. " * 3
    cookies = f"## Cookies\n\nCookie notes: cookies, cooperation and cool coordination for visitors. {tail}"
    offices = f"## Offices\n\nAcme is headquartered in Lisbon, Portugal, with a second office in Austin. {tail}"
    sections = [head, *(f"## Feature {index}\n\n{filler}" for index in range(1, 7)), leaders, cookies, offices]
    estimator = TokenEstimator("heuristic")
    # Room for the head, the leadership section and exactly one of the two similar-sized trailing sections.
    budget = sum(estimator.count(section) + 2 for section in (head, leaders, offices)) + 1

    result = fit_to_token_budget("\n\n".join(sections), budget, estimator)

    assert "President and COO" in result.text
    assert "headquartered in Lisbon" in result.text
    assert "Cookie notes" not in result.text  # "coo" matches whole words only, so "cookie" scores nothing


def test_metrics_report_bytes_tokens_and_compression() -> None:
    estimator = TokenEstimator("heuristic")
    processed = process_page(SAMPLE_HTML, ACME_HOME, estimator, scope(), BlockDeduper())
    metrics = processed.metrics

    assert metrics.raw_html_bytes == len(SAMPLE_HTML.encode("utf-8"))
    assert metrics.clean_markdown_chars == len(processed.markdown)
    assert metrics.raw_tokens_est == estimator.count(SAMPLE_HTML) > metrics.clean_tokens_est > 0
    assert metrics.reduction_pct == reduction_pct(metrics.raw_html_bytes, metrics.clean_markdown_chars) > 75.0
    assert format_compression(419_840, 6_963) == "410.0KB -> 6.8KB (-98.3%)"
    assert reduction_pct(0, 10) == 0.0


def test_token_estimator_heuristic_is_ceil_chars_over_four() -> None:
    estimator = TokenEstimator("heuristic")

    assert estimator.name == "heuristic(chars/4)"
    assert estimator.count("") == 0 and estimator.count("abcde") == 2 and estimator.count("a" * 400) == 100


def fake_tiktoken(monkeypatch: pytest.MonkeyPatch, *, loads: bool = True) -> list[str]:
    """Install an offline stand-in for ``tiktoken`` (the real one may download its vocabulary)."""
    requested: list[str] = []

    class Encoding:
        def encode(self, text: str, disallowed_special: Any = ()) -> list[str]:
            return text.split()

    def get_encoding(name: str) -> Encoding:
        requested.append(name)
        if not loads:
            raise OSError("vocabulary download failed (offline)")
        return Encoding()

    module = types.ModuleType("tiktoken")
    module.get_encoding = get_encoding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", module)
    return requested


def test_token_estimator_auto_uses_tiktoken_when_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    requested = fake_tiktoken(monkeypatch)

    estimator = TokenEstimator("auto")

    assert requested == ["cl100k_base"]
    assert estimator.name == "tiktoken(cl100k_base)"
    assert estimator.count("one two three four five") == 5  # counted by the encoding, not chars/4 (=6)


def test_token_estimator_auto_degrades_when_tiktoken_cannot_load(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_tiktoken(monkeypatch, loads=False)

    assert TokenEstimator("auto").name == "heuristic(chars/4)"
    with pytest.raises(OSError):
        TokenEstimator("tiktoken")
