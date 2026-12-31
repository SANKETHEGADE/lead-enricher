"""Verifier hardening, second pass: LinkedIn slug boundaries, provenance and citation hygiene, share links and
off-scope forms, affiliated search hits, apostrophes and middle initials, numeric ranges and years, and synonyms in
the model's missing-field notes. Each "slip-through" case was accepted before this pass.
"""

from __future__ import annotations

from typing import Any

import pytest

from conftest import ABOUT_HTML, ABOUT_URL, ACME_HOME, CONTACT_HTML, CONTACT_URL, add_page, draft_payload, make_state
from lead_enricher.agent.state import PageRecord, ResearchState, SearchRecord
from lead_enricher.agent.verifier import EvidenceIndex, Verifier, company_terms, compute_missing_fields
from lead_enricher.observability.console import RunReporter
from lead_enricher.schemas import ContactPoints, EmailEntry, LeaderProfile, LeadExtractionDraft, LeadExtractionResult
from lead_enricher.scraper.cleaner import PageMetrics
from lead_enricher.scraper.extractors import classify_social, fold_text, is_social_host
from lead_enricher.text import count_sentences, extract_quantities, split_sentences
from lead_enricher.tools.search import SearchHit

TERMS = company_terms("Acme Corp", "acme-corp.com")
JANE_LINKEDIN = "https://www.linkedin.com/in/jane-roe-acme/"
TWO_SENTENCES = (
    "Acme builds an API testing platform for engineering teams. "
    "It is used by 30,000 engineering teams to design, test and monitor APIs."
)


def draft(**overrides: Any) -> LeadExtractionDraft:
    return LeadExtractionDraft.model_validate_json(draft_payload(**overrides))


def hit(title: str, url: str, snippet: str = "") -> SearchHit:
    return SearchHit(title, url, snippet, "fake")


def with_hits(state: ResearchState, *hits: SearchHit) -> ResearchState:
    state.searches.append(SearchRecord("q", "leadership_linkedin", "fake", list(hits)))
    return state


def content_page(state: ResearchState, url: str, body: str) -> None:
    add_page(
        state,
        url,
        f"<html><head><title>Acme page</title></head><body><main><h1>Acme</h1>{body}"
        + "<p>Acme page with enough text to count as a real page for the cleaner.</p>" * 5
        + "</main></body></html>",
    )


@pytest.fixture
def rich_state() -> ResearchState:
    state = make_state()
    add_page(state)
    add_page(state, ABOUT_URL, ABOUT_HTML)
    add_page(state, CONTACT_URL, CONTACT_HTML)
    return state


# -- LinkedIn ownership ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slug", "name", "title", "snippet", "owned"),
    [
        # Slip-throughs: the surname ran on into a longer word, or only its glued prefix matched.
        ("paullangley", "Paul Lang", "Paul Langley - Acme Corp", "", False),
        ("paul-langley", "Paul Lang", "Paul Langley - Acme Corp", "", False),
        ("jroebuck", "Jane Roe", "J. Roebuck - Acme Corp", "", False),
        # Still accepted: the surname ends the slug, a token, or runs into an id.
        ("paullangley", "Paul Langley", "Paul Langley - Acme Corp", "", True),
        ("paullang", "Paul Lang", "Paul Lang - Acme Corp", "", True),
        ("paul-lang-3a1b9c", "Paul Lang", "Paul Lang - Acme Corp", "", True),
        # Slip-through: the first name is a token and "Dearsley" is in the context, but "miller" contradicts it.
        ("jordan-miller", "Jordan Dearsley", "Jordan Miller - Acme Corp", "Works with CEO Jordan Dearsley.", False),
        # Still accepted: the other slug word is the company, an initial, or a shortening of the surname.
        ("jordan-acme", "Jordan Dearsley", "Jordan Dearsley - Acme Corp", "", True),
        ("jordan-d", "Jordan Dearsley", "Jordan Dearsley - Acme Corp", "", True),
        ("jordan-dears", "Jordan Dearsley", "Jordan Dearsley - Acme Corp", "", True),
        # Slip-through: surname + id with no first name anywhere in the link's own context.
        ("smith-9a2b3c", "Jane Smith", "Smith - CTO - Acme Corp", "", False),
        ("smith", "Jane Smith", "Smith - CTO - Acme Corp", "", False),
        # Still accepted: the context names the first name, or a 3+ letter shortening of it.
        ("smith-9a2b3c", "Jane Smith", "Jane Smith - CTO - Acme Corp", "", True),
        ("roe-8b1a2c", "Jonathan Roe", "Jon Roe - Acme Corp", "", True),
    ],
)
def test_slug_boundaries_contradicting_words_and_bare_surname_ids(
    slug: str, name: str, title: str, snippet: str, owned: bool
) -> None:
    url = f"https://www.linkedin.com/in/{slug}"
    state = with_hits(make_state(), hit(f"{title} | LinkedIn", url, snippet))

    assert EvidenceIndex.build(state).linkedin_belongs_to(url, name, search_terms=TERMS) is owned


def llms_page(url: str, text: str) -> PageRecord:
    return PageRecord(
        url=url,
        requested_url=url,
        kind="llms_txt",
        title="llms.txt",
        markdown=text,
        harvest=None,
        metrics=PageMetrics(url, len(text), len(text), 0, 0),
        content_hash="llms",
        fetch_method="http",
    )


def test_a_profile_listed_in_llms_txt_is_on_site_without_a_link_context() -> None:
    state = make_state()
    state.pages.append(
        llms_page(
            "https://www.acme-corp.com/llms.txt", "# Acme Corp\n- CEO: https://www.linkedin.com/in/jane-roe-acme\n"
        )
    )
    index = EvidenceIndex.build(state)
    url = "https://www.linkedin.com/in/jane-roe-acme"

    assert "linkedin.com/in/jane-roe-acme" not in index.link_contexts
    assert index.linkedin_belongs_to(url, "Jane Roe", search_terms=TERMS) is True
    assert index.linkedin_belongs_to(url, "Raj Patel", search_terms=TERMS) is False  # the slug rules still apply


# -- provenance and sources_used ------------------------------------------------------------------------------

MARIA_HIT = "https://www.linkedin.com/in/maria-gomez-acme"


async def test_a_backfilled_profile_carries_its_own_provenance_and_is_cited(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    with_hits(rich_state, hit("Maria Gomez - VP of Engineering - Acme Corp | LinkedIn", MARIA_HIT))
    maria = {"name": "Maria Gomez", "role": "VP of Engineering", "linkedin_url": None, "source_url": ABOUT_URL}

    verified = await Verifier(reporter).verify(draft(key_leadership=[maria]), rich_state)

    [leader] = verified.lead.key_leadership
    # Named on-site, profile found via search: provenance is the LinkedIn URL's (it used to stay on ABOUT_URL).
    assert (leader.linkedin_url, leader.source_type, leader.source_url) == (MARIA_HIT, "external_search", MARIA_HIT)
    assert [(source.url, source.source_type) for source in verified.lead.sources_used] == [
        (ACME_HOME, "on_site"),
        (MARIA_HIT, "external_search"),
    ]


async def test_a_citation_that_only_backed_a_stripped_leader_is_omitted(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    elena_hit = "https://www.linkedin.com/in/elena-fisher"
    with_hits(rich_state, hit("Elena Fisher - Globex | LinkedIn", elena_hit))
    leaders = [
        {"name": "Jane Roe", "role": "CEO", "linkedin_url": JANE_LINKEDIN, "source_url": ACME_HOME},
        {"name": "Elena Fisher", "role": "COO", "linkedin_url": elena_hit, "source_url": elena_hit},
    ]
    sources = [
        {"url": ACME_HOME, "used_for": "overview, contacts, leadership"},
        {"url": ABOUT_URL, "used_for": "key_leadership"},  # names Jane Roe, who survives: kept
        {"url": elena_hit, "used_for": "key_leadership, key_leadership.linkedin_url"},
    ]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders, sources_used=sources), rich_state)

    assert [person.name for person in verified.lead.key_leadership] == ["Jane Roe"]
    assert [source.url for source in verified.lead.sources_used] == [ACME_HOME, ABOUT_URL]  # no orphaned hit
    # Omitting the orphan is not another stripped value (the leader already counted).
    assert verified.stripped == ["leader: Elena Fisher (named only in search results that never mention the company)"]


async def test_a_search_only_email_is_attributed_to_the_hit_that_names_the_company(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    directory = "https://lists.example.com/vc-contacts"
    press = "https://news.example.com/acme-partner-program"
    with_hits(
        rich_state,
        hit("VC contacts list", directory, "Intros: partners@nwventures.com, +1 646 555 0123."),
        hit("Acme Corp partner program", press, "Acme Corp partnerships: partners@nwventures.com, +1 646 555 0123."),
    )
    emails = [{"email": "partners@nwventures.com", "category": "partnerships", "source_url": directory}]

    verified = await Verifier(reporter).verify(draft(emails=emails), rich_state)

    [entry] = verified.lead.contact_points.emails
    assert entry.source_url == press  # used to be the first hit carrying the address, which never names Acme
    assert press in [source.url for source in verified.lead.sources_used]
    assert directory not in [source.url for source in verified.lead.sources_used]
    index = EvidenceIndex.build(rich_state)
    assert index.phone_hit("+1 646 555 0123", TERMS) == press
    assert index.phone_hit("+1 646 555 0123", ("globex",)) is None


# -- social channels and contact forms ------------------------------------------------------------------------

SHARE_LINKS = (
    "<a href='https://x.com/intent/tweet?text=Acme'>Tweet this</a>"
    "<a href='https://www.youtube.com/watch?v=abc123'>Watch the demo</a>"
    "<a href='https://www.facebook.com/sharer.php?u=https://acme-corp.com'>Share</a>"
)


async def test_share_intent_and_content_links_on_social_hosts_are_not_company_channels(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    content_page(rich_state, "https://www.acme-corp.com/blog/launch", f"<p>Share our launch.</p>{SHARE_LINKS}")
    socials = [
        {"platform": "x", "url": "https://x.com/intent/tweet?text=Acme"},
        {"platform": "youtube", "url": "https://www.youtube.com/watch?v=abc123"},
        {"platform": "facebook", "url": "https://www.facebook.com/sharer.php?u=https://acme-corp.com"},
        {"platform": "x", "url": "https://x.com/acmecorp"},
    ]

    verified = await Verifier(reporter).verify(draft(social_channels=socials), rich_state)

    assert verified.lead.contact_points.social_channels == {"x": "https://x.com/acmecorp"}
    reason = "a share, intent or content link, not a company profile"
    assert verified.stripped == [f"social_url: {social['url']} ({reason})" for social in socials[:3]]


@pytest.mark.parametrize(
    ("url", "social"),
    [
        ("https://x.com/intent/tweet", True),
        ("https://www.youtube.com/watch?v=1", True),
        ("https://youtu.be/abc", True),
        ("https://uk.linkedin.com/feed/", True),
        ("https://acme.slack.com/archives/C01", True),
        ("https://medium.com/@acme", False),
        ("https://www.acme-corp.com/x", False),
    ],
)
def test_is_social_host(url: str, social: bool) -> None:
    assert is_social_host(url) is social


@pytest.mark.parametrize(
    ("url", "platform"),
    [
        ("https://x.com/acmecorp", "x"),
        ("https://x.com/acmecorp/status/1799999999", None),  # a tweet, not the channel
        ("https://www.youtube.com/acmecorp", "youtube"),  # legacy vanity URL
        ("https://www.youtube.com/@acmecorp", "youtube"),
        ("https://www.youtube.com/watch", None),
        ("https://www.youtube.com/live/abc123", None),
    ],
)
def test_classify_social_keeps_channels_and_drops_content_links(url: str, platform: str | None) -> None:
    assert classify_social(url) == platform


async def test_contact_forms_must_be_in_scope_or_on_a_known_form_provider(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    content_page(
        rich_state,
        "https://www.acme-corp.com/demo",
        "<p>Book a demo.</p><a href='https://calendly.com/acme-corp/demo'>Calendly</a>"
        "<a href='https://share.hsforms.com/1abcDEF'>Form</a><a href='https://notcalendly.com/acme'>Other</a>",
    )
    forms = [
        CONTACT_URL,
        "https://calendly.com/acme-corp/demo",
        "https://share.hsforms.com/1abcDEF",
        "https://partner.example.org/review",  # linked from the homepage, but a third-party review page
        "https://notcalendly.com/acme",  # only contains a provider name
    ]

    verified = await Verifier(reporter).verify(draft(contact_form_urls=forms), rich_state)

    assert verified.lead.contact_points.contact_form_urls == forms[:3]
    reason = "neither on the company's domain nor a known form provider"
    assert verified.stripped == [f"contact_form_url: {url} ({reason})" for url in forms[3:]]


# -- names and text -------------------------------------------------------------------------------------------


def test_fold_text_straightens_curly_apostrophes() -> None:
    assert fold_text("Conan O\u2019Brien \u2018Acme\u2019") == "conan o'brien 'acme'"
    state = with_hits(make_state(), hit("Conan O\u2019Brien - CEO - Acme Corp", "https://news.example.com/obrien"))

    assert EvidenceIndex.build(state).find_text("Conan O'Brien", search_terms=TERMS) is not None


@pytest.mark.parametrize(
    ("title", "found"),
    [
        ("Jane Q. Roe - CEO - Acme Corp", True),
        ("Jane Q Roe - CEO - Acme Corp", True),
        ("Jane Roe - CEO - Acme Corp", True),
        ("Jane Quincy Roe - CEO - Acme Corp", False),  # only a single-letter initial is tolerated
        ("Jane Q. Roebuck - CEO - Acme Corp", False),  # still whole-word
        ("Jane Q. Roe - CEO - Globex", False),  # still subject to company affiliation
    ],
)
def test_a_two_word_name_tolerates_a_middle_initial_in_the_evidence(title: str, found: bool) -> None:
    state = with_hits(make_state(), hit(title, "https://news.example.com/people"))

    assert (EvidenceIndex.build(state).find_text("Jane Roe", search_terms=TERMS) is not None) is found


@pytest.mark.parametrize(
    "text",
    [
        "Acme Corp. A platform for API teams.",
        "Acme Inc. Built for developers, it ships weekly.",
        "Acme Inc. Trusted by 500 teams.",
        "Acme LLC. Backed by Northwind Ventures.",
        "Acme Inc. Used by 30,000 teams.",
        "Acme Inc. Serving banks since 2016.",
        "Acme Inc. Pricing starts at $49.",
        "Acme Inc. Designed for platform teams.",
        "Acme Inc. Powered by Postgres.",
        "Acme closed its Series A. A new office opened.",
    ],
)
def test_more_overview_openers_end_a_sentence_after_a_company_suffix(text: str) -> None:
    assert count_sentences(text) == 2


def test_a_capital_a_after_an_initial_is_another_initial() -> None:
    assert split_sentences("Founded by J. A Smith in 2016.") == ["Founded by J. A Smith in 2016."]


# -- figures --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("10\u201350 employees", [10, 50]),
        ("10-50 employees", [10, 50]),
        ("5-10x faster", [5, 10]),
        ("$1M\u2013$5M ARR", [1e6, 5e6]),
        ("$1-5M ARR", [1e6, 5e6]),  # the lower end takes the upper end's magnitude
        ("10 - 50 million users", [1e7, 5e7]),
        # Not ranges: phone runs, dates and descending pairs.
        ("call 555-0100", [555]),
        ("+1-415-555-0100", [1]),
        ("on 2024-05-01", [2024]),
        ("FY 2024-25", [2024]),
    ],
)
def test_extract_quantities_reads_both_ends_of_a_range(text: str, values: list[float]) -> None:
    assert [value for _, value in extract_quantities(text)] == values


def test_a_figure_at_the_top_of_a_range_in_the_evidence_is_verified() -> None:
    state = with_hits(
        make_state(), hit("Acme Corp company profile", "https://data.example.com/acme", "120-250 employees")
    )

    assert EvidenceIndex.build(state).unverified_quantities("Acme employs 250 people.") == []


@pytest.mark.parametrize(
    ("claim", "known", "unverified"),
    [
        ("Founded in 2024.", {2025.0}, ["2024"]),
        ("Founded in 2000.", {2010.0}, ["2000"]),  # a year gets no rounding tolerance
        ("Founded in 2025.", {2025.0}, []),  # an exact year still matches
        ("Over 2,000 teams.", {2150.0}, []),  # counts are still allowed to be rounded down
        ("Over 2,000 teams.", {2024.0}, ["2,000"]),  # but a year in the evidence never stands in for one
    ],
)
def test_years_are_exact(claim: str, known: set[float], unverified: list[str]) -> None:
    index = EvidenceIndex()
    index.quantities = known

    assert index.unverified_quantities(claim) == unverified


# -- missing fields -------------------------------------------------------------------------------------------


def complete_lead(**overrides: Any) -> LeadExtractionResult:
    fields: dict[str, Any] = {
        "company_name": "Acme Corp",
        "domain": "acme-corp.com",
        "company_overview": TWO_SENTENCES,
        "target_audience_icp": "Developers and platform teams.",
        "icp_segments": ["Startups"],
        "contact_points": ContactPoints(
            emails=[EmailEntry(email="hello@acme-corp.com", category="general", source_url=ACME_HOME)],
            contact_form_urls=[CONTACT_URL],
            social_channels={"github": "https://github.com/acme-corp"},
        ),
        "key_leadership": [
            LeaderProfile(
                name="Jane Roe", role="CEO", linkedin_url=JANE_LINKEDIN, source_type="on_site", source_url=ACME_HOME
            )
        ],
        "data_confidence_score": 0.0,
        "confidence_rationale": "",
    }
    fields.update(overrides)
    return LeadExtractionResult(**fields)


def test_synonyms_of_structural_fields_are_not_reported_as_missing() -> None:
    proposed = [
        "ICP",
        "target audience",
        "Ideal customer profile",
        "company overview",
        "market segments",
        "social media handles",
        "founders",
        "contact form",
        "E-mail addresses",
        "funding stage",
    ]

    assert compute_missing_fields(complete_lead(), proposed, overview_valid=True) == ["funding stage"]


def test_phones_are_reported_only_when_the_model_missed_them_and_none_was_verified() -> None:
    no_phone = complete_lead()
    with_phone = complete_lead(contact_points=ContactPoints(phones=["+14155550100"], contact_form_urls=[CONTACT_URL]))

    assert compute_missing_fields(no_phone, [], overview_valid=True) == []
    assert compute_missing_fields(no_phone, ["contact_points.phones"], overview_valid=True) == ["contact_points.phones"]
    assert compute_missing_fields(no_phone, ["phone number", "phones"], overview_valid=True) == [
        "contact_points.phones"
    ]
    assert "contact_points.phones" not in compute_missing_fields(
        with_phone, ["contact_points.phones"], overview_valid=True
    )
