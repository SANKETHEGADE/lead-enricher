"""Two-pass DOM pipeline: Pass-1 harvesting, Pass-2 noise removal, de-duplication, budgeting, metrics."""

from __future__ import annotations

from conftest import ACME_HOME, SAMPLE_HTML
from lead_enricher.scraper.cleaner import (
    BlockDeduper,
    TokenEstimator,
    clean_to_markdown,
    content_fingerprint,
    fit_to_token_budget,
    format_compression,
    harvest_page,
    process_page,
    reduction_pct,
)
from lead_enricher.scraper.extractors import decode_cfemail, extract_emails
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
    assert harvest_page(embedded, ACME_HOME).contact_form == "embedded:hubspot.com"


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
