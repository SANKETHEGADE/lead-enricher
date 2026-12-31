"""Pydantic v2 contracts.

Two families live here:

* **Output contracts** (``LeadExtractionResult``, ``EnrichedDomainReport``, ``BatchRunOutput``): what lands
  in ``output.json``. Every record is validated against these before it is written.
* **LLM-facing contracts** (``LeadExtractionDraft``, ``TriageResult``, ``OverviewRepair``): the schemas sent as
  ``output_config.format`` (via ``anthropic.transform_schema``). They deliberately avoid ``dict`` fields
  (structured outputs return free-form dictionaries as ``{}``) and numeric/string constraints (unsupported by
  the schema compiler), and forbid extra keys so every object compiles to ``additionalProperties: false``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from lead_enricher.text import count_sentences

SourceType = Literal["on_site", "external_search"]
RunStatus = Literal["success", "partial_success", "failed"]
EmailCategory = Literal[
    "general",
    "sales",
    "support",
    "security",
    "press",
    "legal",
    "privacy",
    "careers",
    "partnerships",
    "billing",
    "other",
]
SocialPlatform = Literal[
    "linkedin",
    "github",
    "x",
    "discord",
    "youtube",
    "facebook",
    "instagram",
    "slack",
    "other",
]
PageType = Literal[
    "about",
    "team",
    "leadership",
    "contact",
    "pricing",
    "security",
    "customers",
    "careers",
    "press",
    "legal",
    "product",
    "other",
]
Priority = Literal["high", "medium", "low"]


class _StrictModel(BaseModel):
    """Base for LLM-facing schemas: unknown keys are rejected, never silently dropped."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------
# Output contracts
# --------------------------------------------------------------------------------------


class EmailEntry(BaseModel):
    email: str = Field(description="Address copied verbatim from fetched or search evidence.")
    category: EmailCategory
    source_url: str = Field(description="Page (or search hit) where the address appears verbatim.")


class ContactPoints(BaseModel):
    emails: list[EmailEntry] = Field(default_factory=list)
    contact_form_urls: list[str] = Field(default_factory=list)
    social_channels: dict[str, str] = Field(default_factory=dict, description="Platform name -> official profile URL.")
    phones: list[str] = Field(default_factory=list)


class LeaderProfile(BaseModel):
    name: str
    role: str
    linkedin_url: str | None = None
    source_type: SourceType = Field(
        description=(
            "Provenance of the LinkedIn URL when one is present, otherwise of the name itself: "
            "'on_site' = found on the company's own pages, 'external_search' = found via web search."
        )
    )
    source_url: str = Field(description="The page or search hit carrying that evidence.")


class SourceCitation(BaseModel):
    url: str
    source_type: SourceType
    title: str | None = None
    used_for: str = ""


class LeadExtractionResult(BaseModel):
    company_name: str
    domain: str
    company_overview: str = Field(
        description=(
            "Exactly two sentences. Sentence 1: what the company builds and for whom. "
            "Sentence 2: differentiator, business model, or scale signal from verified sources."
        )
    )
    target_audience_icp: str
    icp_segments: list[str] = Field(default_factory=list)
    contact_points: ContactPoints = Field(default_factory=ContactPoints)
    key_leadership: list[LeaderProfile] = Field(default_factory=list)
    data_confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_rationale: str
    missing_fields: list[str] = Field(default_factory=list)
    sources_used: list[SourceCitation] = Field(default_factory=list)

    @field_validator("company_overview")
    @classmethod
    def _overview_is_two_sentences_or_empty(cls, value: str) -> str:
        """A published overview is exactly two sentences. Empty means "none could be produced" (see status)."""
        overview = " ".join(value.split())
        if overview and count_sentences(overview) != 2:
            raise ValueError(f"company_overview must be exactly 2 sentences, got {count_sentences(overview)}")
        return overview

    @field_validator("data_confidence_score")
    @classmethod
    def _round_score(cls, value: float) -> float:
        return round(value, 2)


class PageOptimization(BaseModel):
    url: str
    raw_html_bytes: int = Field(ge=0)
    clean_markdown_chars: int = Field(ge=0)
    raw_tokens_est: int = Field(ge=0)
    clean_tokens_est: int = Field(ge=0)
    reduction_pct: float


class TokenOptimizationMetrics(BaseModel):
    raw_html_bytes: int = Field(default=0, ge=0)
    clean_markdown_chars: int = Field(default=0, ge=0)
    reduction_pct: float = 0.0
    raw_tokens_est: int = Field(default=0, ge=0)
    clean_tokens_est: int = Field(default=0, ge=0)
    token_estimator: str = "heuristic"
    pages: list[PageOptimization] = Field(default_factory=list)


class DomainTelemetry(BaseModel):
    pages_visited: int = Field(default=0, ge=0, description="HTML pages fetched and kept as evidence.")
    text_resources_read: int = Field(
        default=0, ge=0, description="Text resources kept as evidence besides HTML pages (llms.txt)."
    )
    search_queries_run: int = Field(default=0, ge=0)
    steps_taken: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0, description="Uncached input tokens across all LLM calls.")
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_creation_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    errors_or_warnings: list[str] = Field(default_factory=list)
    visited_urls: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    verifier_stripped: list[str] = Field(
        default_factory=list,
        description="Every value the deterministic verifier removed because it had no verbatim evidence.",
    )
    unverified_claims: list[str] = Field(
        default_factory=list,
        description="Figures in the overview/ICP prose that occur nowhere in the evidence (confidence is capped).",
    )
    models: dict[str, str] = Field(default_factory=dict, description="Role -> model id used for this domain.")
    cost_by_stage_usd: dict[str, float] = Field(default_factory=dict)
    late_calls: int = Field(
        default=0, ge=0, description="Model calls that finished after their deadline; their usage is still costed."
    )
    abandoned_calls: int = Field(
        default=0, ge=0, description="Model calls cancelled while still running; the provider may bill them."
    )


class EnrichedDomainReport(BaseModel):
    status: RunStatus
    lead: LeadExtractionResult
    optimization_metrics: TokenOptimizationMetrics
    telemetry: DomainTelemetry


class BatchTotals(BaseModel):
    domains: int = 0
    succeeded: int = 0
    partial: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    search_queries_run: int = 0
    estimated_cost_usd: float = 0.0
    duration_seconds: float = Field(
        default=0.0, description="Wall-clock time of the batch (equals domain_seconds_total when run sequentially)."
    )
    domain_seconds_total: float = Field(default=0.0, description="Sum of the per-domain durations.")


class BatchRunOutput(BaseModel):
    generated_at: str
    pricing_snapshot: str
    high_precision: bool
    search_enabled: bool
    totals: BatchTotals
    results: list[EnrichedDomainReport]


# --------------------------------------------------------------------------------------
# LLM-facing contracts (structured outputs)
# --------------------------------------------------------------------------------------


class DraftEmail(_StrictModel):
    email: str = Field(description="Copied character-for-character from the evidence.")
    category: EmailCategory
    source_url: str = Field(description="URL of the evidence block the address appears in.")


class DraftSocialChannel(_StrictModel):
    platform: SocialPlatform
    url: str = Field(description="Official company profile URL, copied verbatim from the evidence.")


class DraftLeader(_StrictModel):
    name: str
    role: str = Field(description="Title as stated in the evidence.")
    linkedin_url: str | None = Field(
        description="Personal linkedin.com/in/ URL copied verbatim from the evidence, or null if none appears."
    )
    source_url: str = Field(description="URL of the evidence block naming this person.")


class DraftSource(_StrictModel):
    url: str
    used_for: str = Field(description="Which output fields this source supported.")


class LeadExtractionDraft(_StrictModel):
    company_name: str
    company_overview: str = Field(description="Two-sentence overview (see the field rules).")
    target_audience_icp: str = Field(description="Ideal customer profile (see the field rules).")
    icp_segments: list[str] = Field(description="Short buyer-segment labels (see the field rules).")
    emails: list[DraftEmail]
    contact_form_urls: list[str]
    phones: list[str]
    social_channels: list[DraftSocialChannel]
    key_leadership: list[DraftLeader]
    data_confidence_score: float = Field(description="Calibrated 0.0-1.0 confidence in this record.")
    confidence_rationale: str
    missing_fields: list[str]
    sources_used: list[DraftSource]


class OverviewRepair(_StrictModel):
    company_overview: str = Field(description="The overview rewritten as exactly two complete sentences.")


class TriagedUrl(_StrictModel):
    url: str = Field(description="One of the candidate URLs, copied exactly.")
    page_type: PageType
    priority: Priority
    reason: str = Field(description="Under 12 words: what lead-enrichment signal this page should hold.")


class TriageResult(_StrictModel):
    candidates: list[TriagedUrl]
