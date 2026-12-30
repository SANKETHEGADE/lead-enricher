"""Sentence segmentation and the deterministic anti-hallucination verifier."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from conftest import (
    ABOUT_HTML,
    ABOUT_URL,
    ACME_HOME,
    CONTACT_HTML,
    CONTACT_URL,
    add_page,
    add_search,
    draft_payload,
    make_state,
)
from lead_enricher.agent.state import FetchFailure, ResearchState
from lead_enricher.agent.verifier import (
    EvidenceIndex,
    Verifier,
    apply_confidence_ceilings,
    categorize_email,
    compute_missing_fields,
)
from lead_enricher.observability.console import RunReporter
from lead_enricher.schemas import (
    ContactPoints,
    EmailEntry,
    LeaderProfile,
    LeadExtractionDraft,
    LeadExtractionResult,
)
from lead_enricher.text import count_sentences, split_sentences

JANE_LINKEDIN = "https://www.linkedin.com/in/jane-roe-acme/"
RAJ_LINKEDIN = "https://www.linkedin.com/in/rajpatel"
NEWS_URL = "https://technews.example.org/acme-series-b"
SEARCH_JANE_HIT = "https://www.linkedin.com/in/jane-roe-acme"  # the LinkedIn search hit itself
TWO_SENTENCES = (
    "Acme builds an API testing platform for engineering teams. "
    "It is used by 30,000 engineering teams to design, test and monitor APIs."
)
ONE_SENTENCE = "Acme builds an API testing platform for engineering teams."
THREE_SENTENCES = f"{TWO_SENTENCES} It was founded in 2016."


def draft(**overrides: Any) -> LeadExtractionDraft:
    return LeadExtractionDraft.model_validate_json(draft_payload(**overrides))


def leader(name: str, linkedin_url: str | None = None, role: str = "Co-founder", source_url: str = ACME_HOME) -> dict:
    return {"name": name, "role": role, "linkedin_url": linkedin_url, "source_url": source_url}


@pytest.fixture
def home_state() -> ResearchState:
    """Only the homepage was read."""
    state = make_state()
    add_page(state)
    return state


@pytest.fixture
def rich_state() -> ResearchState:
    """Homepage, about and contact pages: enough evidence that no confidence ceiling applies."""
    state = make_state()
    add_page(state)
    add_page(state, ABOUT_URL, ABOUT_HTML)
    add_page(state, CONTACT_URL, CONTACT_HTML)
    return state


@pytest.fixture
def search_state() -> ResearchState:
    """The contact page (no leadership on it) plus external search hits."""
    state = make_state()
    add_page(state, CONTACT_URL, CONTACT_HTML)
    add_search(state)
    return state


class RepairSpy:
    """A repair callback that replays scripted answers and records how often it was asked."""

    def __init__(self, *answers: str | None) -> None:
        self._answers = list(answers)
        self.calls: list[tuple[str, int]] = []
        self.word_counts: list[int] = []

    async def __call__(self, overview: str, sentence_count: int, word_count: int = 0) -> str | None:
        self.calls.append((overview, sentence_count))
        self.word_counts.append(word_count)
        return self._answers.pop(0)


# -- sentence segmentation ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Acme Corporation, Inc. builds API tools for U.S. teams. It runs on Node.js 3.5 and powers vapi.ai.",
            [
                "Acme Corporation, Inc. builds API tools for U.S. teams.",
                "It runs on Node.js 3.5 and powers vapi.ai.",
            ],
        ),
        (
            "Vapi.ai builds voice agents. Its SDK targets Node.js.",
            ["Vapi.ai builds voice agents.", "Its SDK targets Node.js."],
        ),
        ("Founded by J. Smith in 2016.", ["Founded by J. Smith in 2016."]),
        ("It is based in the U.S.", ["It is based in the U.S."]),
        (
            "It supports many tools, e.g. Postman and Insomnia. It is free.",
            ["It supports many tools, e.g. Postman and Insomnia.", "It is free."],
        ),
        ("Version 3.5 raised throughput by 2.5x. Teams upgrade weekly.", None),
        ("Is it fast? Yes! It ships.", ["Is it fast?", "Yes!", "It ships."]),
        ('He said "ship it." Then left.', ['He said "ship it."', "Then left."]),
        ("Wait... Then go.", ["Wait...", "Then go."]),
        ("Acme sells to Dr. Jones vs. the rest. It wins.", ["Acme sells to Dr. Jones vs. the rest.", "It wins."]),
    ],
)
def test_split_sentences_is_abbreviation_aware(text: str, expected: list[str] | None) -> None:
    sentences = split_sentences(text)

    if expected is None:
        assert len(sentences) == 2
    else:
        assert sentences == expected
    assert count_sentences(text) == len(sentences)


def test_split_sentences_normalises_whitespace_and_ignores_empty_input() -> None:
    assert split_sentences("  Acme builds\n\tAPIs.   It\nscales.  ") == ["Acme builds APIs.", "It scales."]
    assert split_sentences("") == []
    assert count_sentences("   ") == 0
    assert count_sentences("...") == 0  # punctuation alone is not a sentence
    assert count_sentences("No terminator at all") == 1


def test_a_lower_case_continuation_never_starts_a_new_sentence() -> None:
    assert count_sentences("Acme ships the acme.io. runtime for teams. It is fast.") == 2


def test_output_schema_rejects_an_overview_that_is_not_two_sentences() -> None:
    fields: dict[str, Any] = {
        "company_name": "Acme",
        "domain": "acme-corp.com",
        "target_audience_icp": "Developers.",
        "data_confidence_score": 0.5,
        "confidence_rationale": "ok",
    }

    assert LeadExtractionResult(company_overview="", **fields).company_overview == ""
    assert LeadExtractionResult(company_overview=f"  {TWO_SENTENCES}\n", **fields).company_overview == TWO_SENTENCES
    with pytest.raises(ValidationError, match="exactly 2 sentences"):
        LeadExtractionResult(company_overview=THREE_SENTENCES, **fields)
    with pytest.raises(ValidationError, match="exactly 2 sentences"):
        LeadExtractionResult(company_overview=ONE_SENTENCE, **fields)


# -- verifier: grounded records pass untouched ----------------------------------------------------------


async def test_fully_grounded_draft_is_kept_verbatim(rich_state: ResearchState, reporter: RunReporter) -> None:
    verified = await Verifier(reporter).verify(draft(), rich_state)
    lead = verified.lead

    assert verified.stripped == []
    assert verified.warnings == []
    assert verified.ceilings == []
    assert verified.overview_valid is True
    assert verified.repair_used is False
    assert lead.domain == "acme-corp.com"
    assert lead.company_overview == TWO_SENTENCES
    assert lead.data_confidence_score == 0.92
    assert lead.missing_fields == []
    assert [entry.email for entry in lead.contact_points.emails] == ["hello@acme-corp.com", "sales@acme-corp.com"]
    assert lead.contact_points.contact_form_urls == [CONTACT_URL]
    assert lead.contact_points.phones == ["+14155550100"]  # E.164: the country code is explicit
    assert lead.contact_points.social_channels == {
        "linkedin": "https://www.linkedin.com/company/acme-corp",
        "github": "https://github.com/acme-corp",
    }
    assert [(person.name, person.linkedin_url, person.source_type) for person in lead.key_leadership] == [
        ("Jane Roe", JANE_LINKEDIN, "on_site"),
        ("Raj Patel", RAJ_LINKEDIN, "on_site"),
    ]
    assert [(source.url, source.source_type) for source in lead.sources_used] == [(ACME_HOME, "on_site")]


# -- verifier: contacts ---------------------------------------------------------------------------------


async def test_hallucinated_emails_are_stripped_and_real_ones_normalised(
    home_state: ResearchState, reporter: RunReporter
) -> None:
    emails = [
        {"email": "Hello@Acme-Corp.com", "category": "other", "source_url": ACME_HOME},
        {"email": "hello@acme-corp.com", "category": "general", "source_url": ACME_HOME},
        {"email": "ceo@acme-corp.com", "category": "general", "source_url": ACME_HOME},
        {"email": "jane.roe@acme-corp.com", "category": "other", "source_url": ACME_HOME},
        {"email": "security@acme-corp.com", "category": "general", "source_url": "https://invented.example.org/"},
    ]

    verified = await Verifier(reporter).verify(draft(emails=emails), home_state)

    kept = verified.lead.contact_points.emails
    assert [(entry.email, entry.category, entry.source_url) for entry in kept] == [
        ("hello@acme-corp.com", "general", ACME_HOME),
        ("security@acme-corp.com", "security", ACME_HOME),
    ]
    assert [item for item in verified.stripped if item.startswith("email:")] == [
        "email: ceo@acme-corp.com (not found verbatim in fetched or search evidence)",
        "email: jane.roe@acme-corp.com (not found verbatim in fetched or search evidence)",
    ]


def test_email_category_comes_from_the_local_part_not_the_model() -> None:
    assert categorize_email("sales@acme-corp.com", "general") == "sales"
    assert categorize_email("press@acme-corp.com", "other") == "press"
    assert categorize_email("privacy@acme-corp.com", "legal") == "privacy"
    assert categorize_email("careers@acme-corp.com", "other") == "careers"  # not "support" via the "care" prefix
    assert categorize_email("care@acme-corp.com", "other") == "support"
    assert categorize_email("jane.roe@acme-corp.com", "other") == "other"  # no rule: the model's label stands


async def test_hallucinated_phones_are_stripped(home_state: ResearchState, reporter: RunReporter) -> None:
    phones = ["+1 (415) 555-0100", "415-555-0100", "+1 212 555 0199", "12345"]

    verified = await Verifier(reporter).verify(draft(phones=phones), home_state)

    # The national spelling of the same number is published once, in E.164.
    assert verified.lead.contact_points.phones == ["+14155550100"]
    assert [item.split(" (")[0] for item in verified.stripped] == ["phone: +1 212 555 0199", "phone: 12345"]


async def test_contact_forms_must_be_pages_or_links_seen_on_the_site(
    search_state: ResearchState, reporter: RunReporter
) -> None:
    add_page(search_state)
    forms = [
        "https://acme-corp.com/contact/?utm_source=llm#form",  # same page as CONTACT_URL once normalised
        CONTACT_URL,
        "https://www.acme-corp.com/request-demo",  # plausible, but never seen
        NEWS_URL,  # real evidence, but a search hit is not the company's contact form
    ]

    verified = await Verifier(reporter).verify(draft(contact_form_urls=forms), search_state)

    assert verified.lead.contact_points.contact_form_urls == [CONTACT_URL]
    assert [item.split(" (")[0] for item in verified.stripped] == [
        "contact_form_url: https://www.acme-corp.com/request-demo",
        f"contact_form_url: {NEWS_URL}",
    ]


async def test_social_channels_must_be_company_profiles_found_in_evidence(
    home_state: ResearchState, reporter: RunReporter
) -> None:
    socials = [
        {"platform": "linkedin", "url": JANE_LINKEDIN},  # real URL, but a person - not a company channel
        {"platform": "x", "url": "https://x.com/acme_official"},  # invented handle
        {"platform": "other", "url": "https://x.com/acmecorp"},  # real; platform is re-derived from the URL
        {"platform": "discord", "url": "https://discord.gg/acme"},
        {"platform": "linkedin", "url": "https://linkedin.com/company/acme-corp/"},
        {"platform": "youtube", "url": "https://www.youtube.com/@acmecorp"},  # invented
    ]

    verified = await Verifier(reporter).verify(draft(social_channels=socials), home_state)

    assert verified.lead.contact_points.social_channels == {
        "x": "https://x.com/acmecorp",
        "discord": "https://discord.gg/acme",
        "linkedin": "https://www.linkedin.com/company/acme-corp",
    }
    assert verified.stripped == [
        f"social_url: {JANE_LINKEDIN} (a personal LinkedIn profile is not a company channel)",
        "social_url: https://x.com/acme_official (not found verbatim in fetched or search evidence)",
        "social_url: https://www.youtube.com/@acmecorp (not found verbatim in fetched or search evidence)",
    ]


# -- verifier: leadership -------------------------------------------------------------------------------


async def test_ungrounded_leaders_are_dropped(home_state: ResearchState, reporter: RunReporter) -> None:
    leaders = [
        leader("Jane Roe", JANE_LINKEDIN),
        leader("Elena Fisher", "https://www.linkedin.com/in/elena-fisher"),
        leader("  jane   roe ", None, role="CEO"),  # duplicate of the first entry once folded
    ]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), home_state)

    assert [person.name for person in verified.lead.key_leadership] == ["Jane Roe"]
    assert verified.stripped == ["leader: Elena Fisher (name does not appear in fetched or search evidence)"]


async def test_unowned_or_invented_leader_linkedin_urls_are_replaced_by_the_evidence_copy(
    home_state: ResearchState, reporter: RunReporter
) -> None:
    leaders = [
        leader("Jane Roe", "https://www.linkedin.com/in/jane-roe-12345"),  # built from the name: not in evidence
        leader("Raj Patel", JANE_LINKEDIN),  # real URL, but it is Jane's profile
    ]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), home_state)

    # Both wrong URLs are stripped; the homepage links each person's real profile, so those are backfilled.
    assert verified.stripped == [
        "linkedin_url: https://www.linkedin.com/in/jane-roe-12345 (not found verbatim in evidence (leader: Jane Roe))",
        f"linkedin_url: {JANE_LINKEDIN} (no evidence it belongs to Raj Patel)",
    ]
    assert [
        (person.name, person.linkedin_url, person.source_type, person.source_url)
        for person in (verified.lead.key_leadership)
    ] == [("Jane Roe", JANE_LINKEDIN, "on_site", ACME_HOME), ("Raj Patel", RAJ_LINKEDIN, "on_site", ACME_HOME)]
    assert verified.warnings == [
        f"linkedin_url for Jane Roe filled from evidence: {JANE_LINKEDIN}",
        f"linkedin_url for Raj Patel filled from evidence: {RAJ_LINKEDIN}",
    ]


async def test_a_stripped_linkedin_url_stays_empty_when_the_evidence_has_no_profile_for_that_person(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    leaders = [leader("Maria Gomez", JANE_LINKEDIN, role="VP of Engineering", source_url=ABOUT_URL)]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), rich_state)

    assert verified.lead.key_leadership[0].linkedin_url is None
    assert verified.stripped == [f"linkedin_url: {JANE_LINKEDIN} (no evidence it belongs to Maria Gomez)"]
    assert "key_leadership.linkedin_url" in verified.lead.missing_fields


async def test_company_page_is_not_accepted_as_a_leader_profile(
    home_state: ResearchState, reporter: RunReporter
) -> None:
    leaders = [leader("Jane Roe", "https://www.linkedin.com/company/acme-corp")]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), home_state)

    assert verified.lead.key_leadership[0].linkedin_url == JANE_LINKEDIN  # backfilled from the homepage card
    assert verified.stripped == [
        "linkedin_url: https://www.linkedin.com/company/acme-corp (not a personal profile URL (leader: Jane Roe))"
    ]


async def test_verified_linkedin_url_is_the_evidence_copy_without_tracking(
    home_state: ResearchState, reporter: RunReporter
) -> None:
    leaders = [leader("Raj Patel", "http://linkedin.com/in/rajpatel/?utm_source=llm")]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), home_state)

    # The homepage links to ".../in/rajpatel?trk=team": the published URL is the site's, minus the query string.
    assert verified.lead.key_leadership[0].linkedin_url == RAJ_LINKEDIN
    assert verified.stripped == []


async def test_leader_named_without_a_profile_is_kept_with_a_null_url(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    leaders = [leader("Maria Gomez", None, role="VP of Engineering", source_url=ACME_HOME)]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), rich_state)

    person = verified.lead.key_leadership[0]
    assert (person.linkedin_url, person.source_type, person.source_url) == (None, "on_site", ABOUT_URL)
    assert verified.stripped == []
    assert verified.lead.data_confidence_score == 0.85
    assert verified.ceilings == ["no verified LinkedIn profile for any leader"]


# -- verifier: provenance -------------------------------------------------------------------------------


async def test_provenance_is_recomputed_from_where_the_evidence_is(
    search_state: ResearchState, reporter: RunReporter
) -> None:
    payload = draft(
        emails=[
            {"email": "sales@acme-corp.com", "category": "general", "source_url": NEWS_URL},
            {"email": "founders@acme-corp.com", "category": "other", "source_url": CONTACT_URL},
        ],
        phones=[],
        social_channels=[],
        key_leadership=[
            leader("Jane Roe", JANE_LINKEDIN, source_url=CONTACT_URL),  # the model claims an on-site source
            leader("Raj Patel", RAJ_LINKEDIN, source_url=CONTACT_URL),
        ],
        sources_used=[
            {"url": CONTACT_URL, "used_for": "contacts"},
            {"url": NEWS_URL, "used_for": "leadership"},
            {"url": "https://www.crunchbase.com/organization/acme", "used_for": "funding"},
        ],
    )

    verified = await Verifier(reporter).verify(payload, search_state)
    lead = verified.lead

    assert [(entry.email, entry.source_url) for entry in lead.contact_points.emails] == [
        ("sales@acme-corp.com", CONTACT_URL),
        ("founders@acme-corp.com", NEWS_URL),
    ]
    assert [
        (person.name, person.linkedin_url, person.source_type, person.source_url) for person in (lead.key_leadership)
    ] == [
        ("Jane Roe", "https://www.linkedin.com/in/jane-roe-acme", "external_search", SEARCH_JANE_HIT),
        ("Raj Patel", RAJ_LINKEDIN, "external_search", NEWS_URL),
    ]
    assert [(source.url, source.source_type, source.title) for source in lead.sources_used] == [
        (CONTACT_URL, "on_site", "Contact Acme"),
        (NEWS_URL, "external_search", "Acme Corp raises Series B to expand its API testing platform"),
        (SEARCH_JANE_HIT, "external_search", "Jane Roe - Co-founder & CEO - Acme Corp | LinkedIn"),
    ]
    assert verified.stripped == [
        "source: https://www.crunchbase.com/organization/acme (not a fetched page or search result)"
    ]


async def test_on_site_evidence_wins_over_search_evidence(search_state: ResearchState, reporter: RunReporter) -> None:
    add_page(search_state)  # the homepage carries both leaders and their profile links

    verified = await Verifier(reporter).verify(draft(), search_state)

    assert [(person.source_type, person.source_url) for person in verified.lead.key_leadership] == [
        ("on_site", ACME_HOME),
        ("on_site", ACME_HOME),
    ]


async def test_search_only_leader_name_is_marked_external(search_state: ResearchState, reporter: RunReporter) -> None:
    leaders = [leader("Raj Patel", None, role="CTO", source_url=CONTACT_URL)]

    verified = await Verifier(reporter).verify(draft(key_leadership=leaders), search_state)

    person = verified.lead.key_leadership[0]
    # The news hit names Raj, mentions Acme, and quotes his profile URL: it is attached from that evidence.
    assert (person.linkedin_url, person.source_type, person.source_url) == (RAJ_LINKEDIN, "external_search", NEWS_URL)
    assert "leadership is named only in third-party search results" in verified.ceilings


def test_evidence_index_separates_on_site_from_search(search_state: ResearchState) -> None:
    index = EvidenceIndex.build(search_state)

    assert index.find_email("SALES@acme-corp.com") is not None
    assert index.find_email("sales@acme-corp.com").source_type == "on_site"  # type: ignore[union-attr]
    assert index.find_email("founders@acme-corp.com").source_type == "external_search"  # type: ignore[union-attr]
    assert index.find_email("ceo@acme-corp.com") is None
    assert index.find_url("https://LinkedIn.com/in/rajpatel/").source_type == "external_search"  # type: ignore[union-attr]
    assert index.find_url("https://www.linkedin.com/in/someone-else") is None
    assert index.find_text("jane roe").source_type == "external_search"  # type: ignore[union-attr]
    assert index.find_text("Jan") is None  # whole-word matching: a prefix of a name is not the name
    assert index.linkedin_belongs_to(RAJ_LINKEDIN, "Raj Patel") is True
    assert index.linkedin_belongs_to(SEARCH_JANE_HIT, "Raj Patel") is False


# -- verifier: two-sentence overview --------------------------------------------------------------------


async def test_two_sentence_overview_never_triggers_a_repair(rich_state: ResearchState, reporter: RunReporter) -> None:
    repair = RepairSpy("should not be used")

    verified = await Verifier(reporter).verify(draft(), rich_state, repair)

    assert repair.calls == []
    assert verified.repair_used is False
    assert verified.lead.company_overview == TWO_SENTENCES


async def test_one_repair_call_fixes_a_three_sentence_overview(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    repair = RepairSpy(TWO_SENTENCES)

    verified = await Verifier(reporter).verify(draft(company_overview=THREE_SENTENCES), rich_state, repair)

    assert repair.calls == [(THREE_SENTENCES, 3)]
    assert verified.lead.company_overview == TWO_SENTENCES
    assert (verified.overview_valid, verified.repair_used) == (True, True)
    assert verified.warnings == ["company_overview had 3 sentence(s); fixed by one repair call"]
    assert verified.lead.data_confidence_score == 0.92


@pytest.mark.parametrize("answer", [None, ONE_SENTENCE, ""])
async def test_irreparable_overview_is_left_empty_after_exactly_one_repair_call(
    rich_state: ResearchState, reporter: RunReporter, answer: str | None
) -> None:
    repair = RepairSpy(answer)

    verified = await Verifier(reporter).verify(draft(company_overview=ONE_SENTENCE), rich_state, repair)

    assert repair.calls == [(ONE_SENTENCE, 1)]  # bounded: one call, never a loop
    assert verified.lead.company_overview == ""
    assert (verified.overview_valid, verified.repair_used) == (False, True)
    assert verified.lead.missing_fields[0] == "company_overview"
    assert verified.lead.data_confidence_score == 0.6
    assert "no valid two-sentence company overview could be produced" in verified.lead.confidence_rationale
    assert len(verified.warnings) == 1
    assert verified.warnings[0].startswith("company_overview left empty: the draft had 1 sentence(s)")
    assert ONE_SENTENCE in verified.warnings[0]  # the rejected text is kept for the operator, not published


async def test_long_overview_is_truncated_when_repair_is_unavailable_or_still_too_long(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    without_repair = await Verifier(reporter).verify(draft(company_overview=THREE_SENTENCES), rich_state)
    still_long = RepairSpy("Acme tests APIs. It serves 30,000 teams. It is based in San Francisco. It is growing.")
    with_repair = await Verifier(reporter).verify(draft(company_overview=THREE_SENTENCES), rich_state, still_long)

    assert without_repair.lead.company_overview == TWO_SENTENCES
    assert (without_repair.overview_valid, without_repair.repair_used) == (True, False)
    assert without_repair.warnings == ["company_overview had 3 sentences; truncated to the first two"]
    assert len(still_long.calls) == 1
    assert with_repair.lead.company_overview == "Acme tests APIs. It serves 30,000 teams."
    assert (with_repair.overview_valid, with_repair.repair_used) == (True, True)


async def test_missing_overview_is_reported_without_calling_repair(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    repair = RepairSpy(TWO_SENTENCES)

    verified = await Verifier(reporter).verify(draft(company_overview="   "), rich_state, repair)

    assert repair.calls == []
    assert verified.lead.company_overview == ""
    assert verified.overview_valid is False
    assert verified.warnings == ["company_overview left empty: the extractor returned no overview"]


async def test_abbreviations_in_the_overview_do_not_trigger_a_repair(
    rich_state: ResearchState, reporter: RunReporter
) -> None:
    overview = (
        "Acme Corporation, Inc. builds API testing tools for U.S. engineering teams. Its runner targets Node.js 3.5."
    )
    repair = RepairSpy(None)

    verified = await Verifier(reporter).verify(draft(company_overview=overview), rich_state, repair)

    assert repair.calls == []
    assert verified.lead.company_overview == overview


# -- confidence ceilings --------------------------------------------------------------------------------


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


def ceiling(lead: LeadExtractionResult, state: ResearchState, proposed: float = 0.95, **kwargs: Any) -> Any:
    options = {"stripped": 0, "overview_valid": True, **kwargs}
    return apply_confidence_ceilings(proposed, lead, state, **options)


def test_no_ceiling_applies_to_a_complete_record_from_a_readable_site(rich_state: ResearchState) -> None:
    assert ceiling(complete_lead(), rich_state) == (0.95, [])
    assert ceiling(complete_lead(), rich_state, proposed=1.7) == (1.0, [])  # clamped into [0, 1]
    assert ceiling(complete_lead(), rich_state, proposed=-0.2) == (0.0, [])


def test_ceilings_for_unreadable_or_thin_sites(rich_state: ResearchState, home_state: ResearchState) -> None:
    nothing = make_state()
    search_only = make_state()
    add_search(search_only)
    partly_blocked = rich_state
    partly_blocked.failures.append(FetchFailure("https://www.acme-corp.com/team", "blocked", 403, "HTTP 403"))

    assert ceiling(complete_lead(), nothing) == (0.35, ["no on-site page could be read and no search evidence"])
    assert ceiling(complete_lead(), search_only) == (
        0.5,
        ["no on-site page could be read (blocked or unreachable); search evidence only"],
    )
    assert ceiling(complete_lead(), partly_blocked) == (0.8, ["part of the site was blocked by bot protection"])
    # One short page: both the single-page and the thin-content ceilings apply, and the lowest wins.
    assert ceiling(complete_lead(), home_state) == (
        0.6,
        ["only one on-site page was read", "very little readable content was retrieved"],
    )


def test_ceilings_for_incomplete_records(rich_state: ResearchState) -> None:
    no_contact = complete_lead(contact_points=ContactPoints(social_channels={"github": "https://github.com/acme-corp"}))
    no_leaders = complete_lead(key_leadership=[])
    no_profiles = complete_lead(
        key_leadership=[LeaderProfile(name="Jane Roe", role="CEO", source_type="on_site", source_url=ACME_HOME)]
    )

    assert ceiling(no_contact, rich_state) == (0.75, ["no verified e-mail address or contact form"])
    assert ceiling(no_leaders, rich_state) == (0.7, ["no leadership identified"])
    assert ceiling(no_profiles, rich_state) == (0.85, ["no verified LinkedIn profile for any leader"])
    assert ceiling(complete_lead(company_overview=""), rich_state, overview_valid=False) == (
        0.6,
        ["no valid two-sentence company overview could be produced"],
    )


def test_each_stripped_value_lowers_the_ceiling_down_to_a_floor(rich_state: ResearchState) -> None:
    lead = complete_lead()

    assert ceiling(lead, rich_state, stripped=1) == (0.85, ["1 unverifiable value(s) were removed"])
    assert ceiling(lead, rich_state, stripped=4)[0] == 0.7
    assert ceiling(lead, rich_state, stripped=8)[0] == 0.5
    assert ceiling(lead, rich_state, stripped=40)[0] == 0.5


def test_a_ceiling_above_the_proposed_score_is_not_reported(rich_state: ResearchState) -> None:
    assert ceiling(complete_lead(key_leadership=[]), rich_state, proposed=0.4, stripped=2) == (0.4, [])


async def test_verifier_lowers_confidence_and_explains_why(home_state: ResearchState, reporter: RunReporter) -> None:
    payload = draft(
        emails=[{"email": "ceo@acme-corp.com", "category": "general", "source_url": ACME_HOME}],
        contact_form_urls=[],
        data_confidence_score=0.99,
    )

    verified = await Verifier(reporter).verify(payload, home_state)

    assert verified.lead.data_confidence_score == 0.6
    assert verified.ceilings == [
        "only one on-site page was read",
        "very little readable content was retrieved",
        "no verified e-mail address or contact form",
        "1 unverifiable value(s) were removed",
    ]
    expected_note = f"[Deterministic ceiling applied: {'; '.join(verified.ceilings)}.]"
    assert verified.lead.confidence_rationale.endswith(expected_note)
    assert verified.lead.missing_fields == ["contact_points.emails", "contact_points.contact_form_urls"]


# -- missing fields -------------------------------------------------------------------------------------


def test_missing_fields_are_derived_from_the_verified_record() -> None:
    empty = complete_lead(
        company_overview="",
        target_audience_icp=" ",
        icp_segments=[],
        contact_points=ContactPoints(),
        key_leadership=[],
    )

    assert compute_missing_fields(complete_lead(), [], overview_valid=True) == []
    assert compute_missing_fields(empty, [], overview_valid=False) == [
        "company_overview",
        "target_audience_icp",
        "icp_segments",
        "contact_points.emails",
        "contact_points.contact_form_urls",
        "contact_points.social_channels",
        "key_leadership",
    ]


def test_model_claims_about_structural_fields_are_ignored_but_other_gaps_are_kept() -> None:
    lead = complete_lead(
        key_leadership=[LeaderProfile(name="Jane Roe", role="CEO", source_type="on_site", source_url=ACME_HOME)]
    )
    proposed = [
        "contact_points.emails",  # wrong: an e-mail was verified
        "Founder LinkedIn URLs",  # structural: decided by the record, not the claim
        "  headquarters   address ",
        "funding stage",
        "funding stage",
        "",
    ]

    assert compute_missing_fields(lead, proposed, overview_valid=True) == [
        "key_leadership.linkedin_url",
        "headquarters address",
        "funding stage",
    ]
