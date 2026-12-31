"""Verifier rules added after the audit: LinkedIn ownership, affiliation, phones, e-mail categories, figures in
prose, confidence ceilings, prompt-example leakage, the overview length cap, and sentence splitting edge cases.

Several fixtures reproduce failures observed on the real benchmark run (supabase.com, vapi.ai, postman.com).
"""

from __future__ import annotations

from typing import Any

import pytest

from conftest import ABOUT_HTML, ABOUT_URL, ACME_HOME, CONTACT_HTML, CONTACT_URL, add_page, draft_payload, make_state
from lead_enricher.agent.state import ResearchState, SearchRecord
from lead_enricher.agent.verifier import (
    EvidenceIndex,
    Verifier,
    _mentions_any,
    apply_confidence_ceilings,
    categorize_email,
    company_terms,
    normalize_phone,
)
from lead_enricher.observability.console import RunReporter
from lead_enricher.schemas import ContactPoints, EmailEntry, LeaderProfile, LeadExtractionDraft, LeadExtractionResult
from lead_enricher.text import count_sentences, count_words, extract_quantities, split_sentences
from lead_enricher.tools.search import SearchHit

TWO_SENTENCES = (
    "Acme builds an API testing platform for engineering teams. "
    "It is used by 30,000 engineering teams to design, test and monitor APIs."
)


def draft(**overrides: Any) -> LeadExtractionDraft:
    return LeadExtractionDraft.model_validate_json(draft_payload(**overrides))


def with_hits(state: ResearchState, *hits: SearchHit) -> ResearchState:
    state.searches.append(SearchRecord("q", "leadership_linkedin", "fake", list(hits)))
    return state


def hit(title: str, url: str, snippet: str = "") -> SearchHit:
    return SearchHit(title, url, snippet, "fake")


@pytest.fixture
def rich_state() -> ResearchState:
    state = make_state()
    add_page(state)
    add_page(state, ABOUT_URL, ABOUT_HTML)
    add_page(state, CONTACT_URL, CONTACT_HTML)
    return state


# -- LinkedIn ownership ---------------------------------------------------------------------------------------


def test_a_name_fragment_inside_another_word_is_not_ownership() -> None:
    # supabase.com run: "Ant" matched "important" in the snippet, so jsmith's profile "belonged to" Ant Wilson.
    state = with_hits(
        make_state("supabase.com"),
        hit(
            "John Smith - Staff Engineer - Supabase | LinkedIn",
            "https://www.linkedin.com/in/jsmith",
            "An important voice in the Postgres community, now at Supabase.",
        ),
    )
    index = EvidenceIndex.build(state)

    assert index.linkedin_belongs_to("https://www.linkedin.com/in/jsmith", "Ant Wilson") is False
    assert index.linkedin_belongs_to("https://www.linkedin.com/in/jsmith", "John Smith") is True


def test_a_merged_search_title_naming_several_people_is_not_ownership() -> None:
    # vapi.ai run: the engine glued two result titles together, so Jordan's profile "belonged to" Nikhil.
    state = with_hits(
        make_state("vapi.ai"),
        hit(
            "Jordan Dearsley - Vapi | LinkedInNikhil Gupta - Co-founder - Vapi | LinkedIn",
            "https://www.linkedin.com/in/jordandearsley",
        ),
        hit("Nikhil Gupta - Co-founder - Vapi | LinkedIn", "https://www.linkedin.com/in/nikhilro"),
    )
    index = EvidenceIndex.build(state)
    terms = company_terms("Vapi", "vapi.ai")

    assert (
        index.linkedin_belongs_to("https://www.linkedin.com/in/jordandearsley", "Nikhil Gupta", search_terms=terms)
        is False
    )
    assert index.linkedin_belongs_to(
        "https://www.linkedin.com/in/jordandearsley", "Jordan Dearsley", search_terms=terms
    )
    # First name in the slug, surname in the hit's own title: accepted; a different surname is not.
    assert index.linkedin_belongs_to("https://www.linkedin.com/in/nikhilro", "Nikhil Gupta", search_terms=terms)
    assert (
        index.linkedin_belongs_to("https://www.linkedin.com/in/nikhilro", "Nikhil Kumar", search_terms=terms) is False
    )


def test_a_shared_surname_does_not_transfer_a_profile_between_relatives() -> None:
    state = with_hits(
        make_state("stripe.com"),
        hit("Patrick Collison - CEO - Stripe | LinkedIn", "https://www.linkedin.com/in/patrickcollison"),
    )
    index = EvidenceIndex.build(state)

    assert index.linkedin_belongs_to("https://www.linkedin.com/in/patrickcollison", "Patrick Collison") is True
    assert index.linkedin_belongs_to("https://www.linkedin.com/in/patrickcollison", "John Collison") is False


@pytest.mark.parametrize(
    ("slug", "name", "owned"),
    [
        ("jane-roe", "Jane Roe", True),
        ("janeroe", "Jane Roe", True),
        ("jroe", "Jane Roe", True),
        ("roe-jane-8b1a2c", "Jane Roe", True),
        ("paulcopplestone", "Paul Copplestone", True),
        ("abhijitkane", "Abhijit Kane", True),
        ("abhinavasthana", "Dr. Abhinav Asthana", True),  # honorifics are ignored
        ("ankit-sobti", "Abhinav Asthana", False),
    ],
)
def test_slug_rules(slug: str, name: str, owned: bool) -> None:
    url = f"https://www.linkedin.com/in/{slug}"
    state = with_hits(make_state("acme-corp.com"), hit("Profile | LinkedIn", url, "Acme Corp"))

    assert EvidenceIndex.build(state).linkedin_belongs_to(url, name) is owned


@pytest.mark.parametrize(
    ("url", "name", "title", "owned"),
    [
        # A longer, different first name in the slug is another person.
        ("https://www.linkedin.com/in/mariano-gomez", "Maria Gomez", "Mariano Gomez - Sales - Acme Corp", False),
        ("https://www.linkedin.com/in/antonio-wilson", "Ant Wilson", "Antonio Wilson - Acme Corp", False),
        # A slug that starts with the surname must not carry a different first name after it.
        ("https://www.linkedin.com/in/wilson-mary", "Ant Wilson", "Mary Wilson - Acme Corp", False),
        ("https://www.linkedin.com/in/collison-patrick", "John Collison", "Patrick Collison - Acme Corp", False),
        # Still accepted: slugs from the live benchmark run and the legitimate short forms.
        ("https://www.linkedin.com/in/nikhilro", "Nikhil Gupta", "Nikhil Gupta - Co-founder - Acme Corp", True),
        ("https://uk.linkedin.com/in/ant-wilson-46179937", "Ant Wilson", "Ant Wilson - CTO - Acme Corp", True),
        ("https://www.linkedin.com/in/tracy-lane-5baa7023", "Tracy Lane", "Tracy Lane - Acme Corp", True),
        ("https://www.linkedin.com/in/maria-c-gomez", "Maria Gomez", "Maria C. Gomez - Acme Corp", True),
        ("https://www.linkedin.com/in/jon-roe", "Jonathan Roe", "Jon Roe - Acme Corp", True),
        ("https://www.linkedin.com/in/roe-8b1a2c", "Jane Roe", "Jane Roe - Acme Corp", True),
    ],
)
def test_the_slug_text_beside_the_surname_must_fit_the_first_name(url: str, name: str, title: str, owned: bool) -> None:
    state = with_hits(make_state("acme-corp.com"), hit(f"{title} | LinkedIn", url))
    terms = company_terms("Acme Corp", "acme-corp.com")

    assert EvidenceIndex.build(state).linkedin_belongs_to(url, name, search_terms=terms) is owned


async def test_backfill_does_not_hand_a_namesake_s_profile_to_a_leader(reporter: RunReporter) -> None:
    state = make_state()
    add_page(
        state,
        "https://www.acme-corp.com/team",
        "<html><head><title>Team</title></head><body><main><h1>Team</h1><h3>Maria Gomez</h3><p>VP of Engineering</p>"
        + "<p>Acme team page with enough text to be a real page for the cleaner.</p>" * 5
        + "</main></body></html>",
    )
    with_hits(state, hit("Mariano Gomez - Sales - Acme Corp | LinkedIn", "https://www.linkedin.com/in/mariano-gomez"))
    maria = {"name": "Maria Gomez", "role": "VP of Engineering", "linkedin_url": None, "source_url": ACME_HOME}

    verified = await Verifier(reporter).verify(draft(key_leadership=[maria]), state)

    [leader] = verified.lead.key_leadership
    assert leader.name == "Maria Gomez" and leader.linkedin_url is None
    assert not any("filled from evidence" in warning for warning in verified.warnings)


def test_an_opaque_slug_needs_an_on_site_link_labelled_with_the_full_name() -> None:
    state = make_state()
    add_page(
        state,
        "https://www.acme-corp.com/team",
        "<html><head><title>Team</title></head><body><main><h1>Team</h1><div class='card'><h3>Maria Gomez</h3>"
        "<p>VP of Engineering</p><a href='https://www.linkedin.com/in/x7f2k9'>Maria Gomez on LinkedIn</a></div>"
        + "<p>Acme team page with enough text to be a real page for the cleaner.</p>" * 5
        + "</main></body></html>",
    )
    index = EvidenceIndex.build(state)

    assert index.linkedin_belongs_to("https://www.linkedin.com/in/x7f2k9", "Maria Gomez") is True
    assert index.linkedin_belongs_to("https://www.linkedin.com/in/x7f2k9", "Jane Roe") is False


def test_search_only_profiles_and_names_must_mention_the_company(rich_state: ResearchState) -> None:
    with_hits(
        rich_state,
        hit("Raj Patel - Globex | LinkedIn", "https://www.linkedin.com/in/rajpatel-globex", "Raj Patel at Globex."),
        hit("Elena Fisher - Globex | LinkedIn", "https://www.linkedin.com/in/elena-fisher", "Sales at Globex."),
    )
    index = EvidenceIndex.build(rich_state)
    terms = company_terms("Acme Corp", "acme-corp.com")

    assert terms == ("acme corp",)
    assert (
        index.linkedin_belongs_to("https://linkedin.com/in/rajpatel-globex", "Raj Patel", search_terms=terms) is False
    )
    assert index.find_text("Elena Fisher", search_terms=terms) is None
    assert index.find_text("Elena Fisher") is not None


async def test_a_leader_named_only_by_an_unrelated_search_hit_is_dropped(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    with_hits(rich_state, hit("Elena Fisher - Globex | LinkedIn", "https://www.linkedin.com/in/elena-fisher"))
    leaders = [{"name": "Elena Fisher", "role": "CEO", "linkedin_url": None, "source_url": ACME_HOME}]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), rich_state)

    assert verified.lead.key_leadership == []
    assert verified.stripped == ["leader: Elena Fisher (named only in search results that never mention the company)"]


async def test_backfill_skips_ambiguous_candidates(reporter: RunReporter) -> None:
    state = make_state()
    add_page(state, ABOUT_URL, ABOUT_HTML.replace("https://www.linkedin.com/in/jane-roe-acme/", "#"))
    with_hits(
        state,
        hit("Jane Roe - Acme Corp | LinkedIn", "https://www.linkedin.com/in/jane-roe-acme"),
        hit("Jane Roe - Acme Corp alumni | LinkedIn", "https://www.linkedin.com/in/janeroe"),
    )
    leaders = [{"name": "Jane Roe", "role": "CEO", "linkedin_url": None, "source_url": ABOUT_URL}]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), state)

    assert verified.lead.key_leadership[0].linkedin_url is None  # two plausible profiles: leave it empty
    assert not any("filled from evidence" in warning for warning in verified.warnings)


# -- phones and e-mail categories -----------------------------------------------------------------------------


def test_a_seven_digit_fragment_no_longer_matches_a_longer_number() -> None:
    state = make_state("postman.com")
    add_page(
        state,
        "https://www.postman.com/company/contact-sales",
        "<html><head><title>Contact</title></head><body><main><h1>Contact sales</h1>"
        "<p>Call us at +1 888 616 1665 or write to sales.</p>"
        + "<p>Postman sales page with enough text to count as a real page for the cleaner.</p>" * 5
        + "</main></body></html>",
    )
    index = EvidenceIndex.build(state)

    assert index.find_phone("616-1665") is None  # postman.com run: verified against the toll-free number
    assert index.find_phone("888-616-1665") is not None
    assert index.find_phone("+1 (888) 616-1665") is not None


def phone_page(state: ResearchState, number: str) -> ResearchState:
    add_page(
        state,
        "https://www.acme-corp.com/contact-sales",
        "<html><head><title>Contact sales</title></head><body><main><h1>Contact sales</h1>"
        f"<p>Call our sales team at {number} on weekdays.</p>"
        + "<p>Acme sales page with enough text to count as a real page for the cleaner.</p>" * 5
        + "</main></body></html>",
    )
    return state


async def test_a_country_code_the_model_added_is_replaced_by_the_evidence_spelling(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    state = phone_page(rich_state, "(628) 555-0142")
    assert EvidenceIndex.build(state).find_phone("+44 628 555 0142").original == "(628) 555-0142"  # type: ignore[union-attr]

    verified = await Verifier(reporter).verify(draft(phones=["+44 628 555 0142", "+91 628 555 0142"]), state)

    # The site never wrote a country code, so neither invented one is published: the site's own spelling is, once.
    assert verified.lead.contact_points.phones == ["(628) 555-0142"]
    assert not any(item.startswith("phone:") for item in verified.stripped)


async def test_explicit_country_codes_must_agree(rich_state: ResearchState, reporter: RunReporter) -> None:
    state = phone_page(rich_state, "+1 628 555 0142")

    verified = await Verifier(reporter).verify(draft(phones=["+81 628 555 0142", "+1 (628) 555-0142"]), state)

    # "+81 628..." used to pass because its digits end with "1 628 555 0142".
    assert verified.lead.contact_points.phones == ["+16285550142"]
    assert [item.split(" (")[0] for item in verified.stripped] == ["phone: +81 628 555 0142"]


async def test_contacts_seen_only_in_unaffiliated_search_hits_are_stripped(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    with_hits(
        rich_state,
        hit("Globex Corporation - Contact", "https://globex.io/contact", "Reach Globex sales at sales@globex.io."),
        hit("Globex (@globex) - GitHub", "https://github.com/globex", "Globex open-source projects."),
        hit(
            "Acme Corp press kit", "https://news.example.com/acme", "Press enquiries for Acme Corp: press@acme-corp.com"
        ),
        hit("Acme Corp - YouTube", "https://www.youtube.com/@acmecorp", "Acme Corp product demos."),
    )
    emails = [
        {"email": "hello@acme-corp.com", "category": "general", "source_url": ACME_HOME},
        {"email": "sales@globex.io", "category": "sales", "source_url": "https://globex.io/contact"},
        {"email": "press@acme-corp.com", "category": "press", "source_url": "https://news.example.com/acme"},
    ]
    socials = [
        {"platform": "github", "url": "https://github.com/globex"},
        {"platform": "youtube", "url": "https://www.youtube.com/@acmecorp"},
    ]

    verified = await Verifier(reporter).verify(draft(emails=emails, social_channels=socials), rich_state)

    contacts = verified.lead.contact_points
    # On-site, or in a search hit that names the company: kept. Another company's hit: stripped.
    assert [entry.email for entry in contacts.emails] == ["hello@acme-corp.com", "press@acme-corp.com"]
    assert list(contacts.social_channels) == ["youtube"]
    reason = "seen only in search results that never mention the company"
    assert f"email: sales@globex.io ({reason})" in verified.stripped
    assert f"social_url: https://github.com/globex ({reason})" in verified.stripped


async def test_phones_seen_only_in_unaffiliated_search_hits_are_stripped(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    with_hits(
        rich_state,
        hit("Globex Corporation - Contact", "https://globex.io/contact", "Call Globex sales on +1 212 555 0199."),
        hit("Acme Corp press kit", "https://news.example.com/acme", "Acme Corp press line: +1 646 555 0123."),
    )

    verified = await Verifier(reporter).verify(draft(phones=["+1 212 555 0199", "+1 646 555 0123"]), rich_state)

    assert verified.lead.contact_points.phones == ["+16465550123"]
    assert verified.stripped == ["phone: +1 212 555 0199 (seen only in search results that never mention the company)"]


@pytest.mark.parametrize(
    ("text", "terms", "mentioned"),
    [
        ("rapid tooling for teams", ("api",), False),
        ("an important voice in the postgres community", ("ant",), False),
        ("evaporating vapid ideas", ("vapi",), False),
        ("jordan d. - founder, ceo @ vapi", ("vapi",), True),
        ("docs at https://vapi.ai and @vapi_ai", ("vapi",), True),
        ("ant wilson, cto", ("ant",), True),
        ("follow getpostman for updates", ("postman",), True),  # longer terms may still match glued
        ("supabase.com raises a series c", ("supa base",), True),
    ],
)
def test_short_company_terms_must_stand_as_whole_words(text: str, terms: tuple[str, ...], mentioned: bool) -> None:
    assert _mentions_any(text, terms) is mentioned


def test_a_namesake_hit_that_only_contains_a_short_brand_inside_a_word_is_not_affiliated() -> None:
    state = with_hits(
        make_state("vapi.ai"),
        hit("Jordan Dearsley - Rapid prototyping coach", "https://coach.example.com/jd", "Evaporating vapid ideas."),
    )

    terms = company_terms("Vapi", "vapi.ai")

    assert terms == ("vapi",)
    assert EvidenceIndex.build(state).find_text("Jordan Dearsley", search_terms=terms) is None


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("+1 (415) 555-0100", "+14155550100"),
        ("+81-3-6843-3777", "+81368433777"),
        ("0044 20 7946 0958", "+442079460958"),
        ("1-800-555-0199", "+18005550199"),
        ("(415) 555-0100", "(415) 555-0100"),  # no explicit country code: kept as written
    ],
)
def test_phones_are_normalised_to_e164_when_the_country_code_is_explicit(raw: str, normalized: str) -> None:
    assert normalize_phone(raw) == normalized


@pytest.mark.parametrize(
    ("email", "category"),
    [
        ("emea-sales@acme.com", "sales"),
        ("support.uk@acme.com", "support"),
        ("info-jp@acme.com", "general"),
        ("team-security@acme.com", "security"),
        ("help-events@acme.com", "other"),
        ("careersteam@acme.com", "careers"),
        ("supportteam@acme.com", "support"),
        ("community@acme.com", "other"),
        ("partners@acme.com", "partnerships"),
        ("hello+2024@acme.com", "general"),
        ("jane.roe@acme.com", "billing"),  # no rule matches: the model's label stands
    ],
)
def test_email_categories_are_read_token_by_token(email: str, category: str) -> None:
    assert categorize_email(email, "billing") == category


# -- figures, prompt examples and the overview length cap -----------------------------------------------------


def test_extract_quantities_reads_magnitudes_and_ignores_glued_digits() -> None:
    found = extract_quantities("50 million devs, 500,000 orgs, 30K+ teams, $85M, four million, B2B, W20, 3rd, 2.5x")

    assert [value for _, value in found] == [5e7, 5e5, 3e4, 8.5e7, 2.5, 4e6]


async def test_figures_missing_from_the_evidence_are_flagged_and_cap_confidence(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    invented = "Acme builds an API testing platform for engineering teams. It serves 45,000 teams and raised $120M."
    grounded = (
        "Acme builds an API testing platform for engineering teams. "
        "It has raised 85 million dollars and its runner was downloaded over 4 million times."
    )

    flagged = await Verifier(reporter).verify(draft(company_overview=invented), rich_state)
    clean = await Verifier(reporter).verify(draft(company_overview=grounded), rich_state)

    assert flagged.unverified_claims == ["45,000", "120M"]
    assert flagged.lead.data_confidence_score == 0.8
    assert "2 figure(s) in the overview/ICP do not appear in the evidence" in flagged.ceilings
    assert clean.unverified_claims == []  # "four million" on the About page grounds "4 million"
    assert clean.lead.data_confidence_score == 0.92


async def test_an_icp_segment_copied_from_a_prompt_example_is_dropped(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    payload = draft(icp_segments=["Seed-to-Series-B SaaS startups", "API developers", "API developers"])

    verified = await Verifier(reporter).verify(payload, rich_state)

    assert verified.lead.icp_segments == ["API developers"]
    assert verified.stripped == [
        "icp_segment: Seed-to-Series-B SaaS startups (copied from a prompt example, not from the evidence)"
    ]


class LengthRepair:
    def __init__(self, answer: str | None) -> None:
        self.answer = answer
        self.calls: list[tuple[str, int, int]] = []

    async def __call__(self, overview: str, sentence_count: int, word_count: int) -> str | None:
        self.calls.append((overview, sentence_count, word_count))
        return self.answer


LONG_OVERVIEW = (
    "Acme builds an API testing platform that engineering teams at startups, scale-ups and large enterprises use "
    "to design, mock, document, test and monitor their APIs across every stage of the lifecycle. It is used by "
    "30,000 engineering teams, offers a free tier alongside paid team and enterprise plans, and is headquartered "
    "in San Francisco with hubs in Lisbon and Bengaluru."
)


async def test_an_overlong_overview_gets_one_shortening_repair(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    repair = LengthRepair(TWO_SENTENCES)

    verified = await Verifier(reporter, overview_max_words=50).verify(
        draft(company_overview=LONG_OVERVIEW), rich_state, repair
    )

    assert repair.calls == [(LONG_OVERVIEW, 2, len(LONG_OVERVIEW.split()))]
    assert verified.lead.company_overview == TWO_SENTENCES
    assert verified.warnings == [
        f"company_overview had {len(LONG_OVERVIEW.split())} words; shortened by one repair call"
    ]


async def test_an_overlong_two_sentence_overview_is_kept_when_it_cannot_be_shortened(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    verified = await Verifier(reporter, overview_max_words=50).verify(draft(company_overview=LONG_OVERVIEW), rich_state)

    assert verified.lead.company_overview == LONG_OVERVIEW  # still in contract: two sentences
    assert verified.overview_valid is True
    assert verified.warnings[0].startswith(f"company_overview has {len(LONG_OVERVIEW.split())} words (limit 50)")


async def test_a_repaired_overview_still_over_the_cap_is_flagged(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    one_sentence = "Acme builds an API testing platform for engineering teams."

    verified = await Verifier(reporter, overview_max_words=50).verify(
        draft(company_overview=one_sentence), rich_state, LengthRepair(LONG_OVERVIEW)
    )

    assert verified.lead.company_overview == LONG_OVERVIEW  # two sentences: in contract, but over the cap
    assert (
        f"company_overview is {count_words(LONG_OVERVIEW)} words after the repair call (limit 50); "
        "published over the word cap"
    ) in verified.warnings


async def test_a_truncated_overview_still_over_the_cap_is_flagged(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    three_sentences = f"{LONG_OVERVIEW} It also runs a community forum."

    verified = await Verifier(reporter, overview_max_words=50).verify(
        draft(company_overview=three_sentences), rich_state
    )

    assert verified.lead.company_overview == LONG_OVERVIEW
    assert verified.warnings[:2] == [
        "company_overview had 3 sentences; truncated to the first two",
        f"company_overview is {count_words(LONG_OVERVIEW)} words after truncation (limit 50); "
        "published over the word cap",
    ]


# -- confidence ceilings --------------------------------------------------------------------------------------


def lead(**overrides: Any) -> LeadExtractionResult:
    fields: dict[str, Any] = {
        "company_name": "Acme Corp",
        "domain": "acme-corp.com",
        "company_overview": TWO_SENTENCES,
        "target_audience_icp": "Developers and platform teams.",
        "contact_points": ContactPoints(
            emails=[EmailEntry(email="hello@acme-corp.com", category="general", source_url=ACME_HOME)],
            contact_form_urls=[CONTACT_URL],
        ),
        "key_leadership": [
            LeaderProfile(
                name="Jane Roe",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/jane-roe-acme/",
                source_type="on_site",
                source_url=ACME_HOME,
            )
        ],
        "data_confidence_score": 0.0,
        "confidence_rationale": "",
    }
    fields.update(overrides)
    return LeadExtractionResult(**fields)


def person(name: str, linkedin: str | None = None) -> LeaderProfile:
    return LeaderProfile(
        name=name, role="Co-founder", linkedin_url=linkedin, source_type="on_site", source_url=ACME_HOME
    )


def test_new_ceilings(rich_state: ResearchState) -> None:
    def cap(record: LeadExtractionResult, **kwargs: Any) -> tuple[float, list[str]]:
        return apply_confidence_ceilings(0.95, record, rich_state, stripped=0, overview_valid=True, **kwargs)

    # postman.com run: 0.95 although research timed out and two of three founders had no LinkedIn profile.
    postman_like = lead(
        key_leadership=[
            person("Abhinav Asthana", "https://www.linkedin.com/in/abhinavasthana"),
            person("A"),
            person("B"),
        ]
    )
    assert cap(postman_like, research_complete=False) == (
        0.75,
        [
            "the research phase was cut short (time budget or API errors)",
            "only 1 of 3 leaders have a verified LinkedIn profile",
        ],
    )
    assert cap(lead(contact_points=ContactPoints(contact_form_urls=[CONTACT_URL]))) == (
        0.9,
        ["no verified e-mail address (contact form only)"],
    )
    assert cap(lead(), leadership_search_only=True) == (0.8, ["leadership is named only in third-party search results"])
    assert cap(lead(), unverified_claims=1) == (0.8, ["1 figure(s) in the overview/ICP do not appear in the evidence"])
    assert cap(lead()) == (0.95, [])  # the new rules are no-ops for a complete, fully grounded record


async def test_a_truncated_research_phase_caps_the_verified_score(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    verified = await Verifier(reporter).verify(draft(), rich_state, research_complete=False)

    assert verified.lead.data_confidence_score == 0.75
    assert verified.ceilings == ["the research phase was cut short (time budget or API errors)"]


# -- sentence splitting edge cases ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Acme closed its Series A. It hires.", ["Acme closed its Series A.", "It hires."]),
        ("Acme sells across the U.S. Its HQ is in Austin.", ["Acme sells across the U.S.", "Its HQ is in Austin."]),
        (
            "Acme is run by Acme Holdings Inc. The board meets.",
            ["Acme is run by Acme Holdings Inc.", "The board meets."],
        ),
        ("Founded by J. Smith and A. B. Jones.", ["Founded by J. Smith and A. B. Jones."]),
        ("It supports tools, e.g. The Postman app.", ["It supports tools, e.g. The Postman app."]),
        ("Dr. The is a fictional name.", ["Dr. The is a fictional name."]),  # "Dr." never ends a sentence
    ],
)
def test_terminal_abbreviations_and_initials_before_a_sentence_opener(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected
    assert count_sentences(text) == len(expected)
