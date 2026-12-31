"""Runtime configuration: model defaults, loop budgets, and the explicit pricing table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]
TokenEstimatorMode = Literal["auto", "tiktoken", "heuristic"]
ProviderName = Literal["auto", "anthropic", "gemini"]
ResolvedProvider = Literal["anthropic", "gemini"]
ModelRole = Literal["navigator", "extractor", "high_precision", "triage"]

DEFAULT_DOMAINS: Final[tuple[str, ...]] = ("postman.com", "supabase.com", "vapi.ai")

# The crawler identifies itself: a browser-compatible prefix (so sites serve their normal markup) plus an
# explicit product token, which is also the token robots.txt rules are matched against.
CRAWLER_TOKEN: Final[str] = "LeadEnricher"
DEFAULT_USER_AGENT: Final[str] = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 "
    f"Safari/537.36 {CRAWLER_TOKEN}/1.0"
)

# Price snapshot date for PRICING_TABLE. Re-check https://platform.claude.com/docs/en/about-claude/pricing
# before relying on the estimates for billing decisions.
PRICING_SNAPSHOT: Final[str] = "2026-12-10"

_MTOK: Final[int] = 1_000_000


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD per million tokens for one model.

    ``long_context_threshold`` models tiered pricing: when a single request's prompt
    (uncached + cache-write + cache-read tokens) exceeds the threshold, the whole request
    is billed at ``long_context_multiplier`` times the base rates.
    """

    input_per_mtok: float
    output_per_mtok: float
    cache_write_5m_per_mtok: float
    cache_write_1h_per_mtok: float
    cache_read_per_mtok: float
    long_context_threshold: int | None = None
    long_context_multiplier: float = 1.0


def _pricing(
    input_usd: float,
    output_usd: float,
    cache_read_usd: float,
    *,
    long_context_threshold: int | None = None,
    long_context_multiplier: float = 1.0,
) -> ModelPricing:
    """Build a row from base rates: cache writes are 1.25x (5-minute TTL) and 2x (1-hour TTL) input."""
    return ModelPricing(
        input_per_mtok=input_usd,
        output_per_mtok=output_usd,
        cache_write_5m_per_mtok=round(input_usd * 1.25, 6),
        cache_write_1h_per_mtok=round(input_usd * 2.0, 6),
        cache_read_per_mtok=cache_read_usd,
        long_context_threshold=long_context_threshold,
        long_context_multiplier=long_context_multiplier,
    )


PRICING_TABLE: Final[dict[str, ModelPricing]] = {
    "claude-opus-5-6": _pricing(4.00, 20.00, 0.20),
    "claude-opus-5-5": _pricing(4.00, 20.00, 0.20),
    "claude-sonnet-5-6": _pricing(2.00, 10.00, 0.10),
    "claude-sonnet-5-5": _pricing(2.00, 10.00, 0.10),
    # Haiku 5.5: $0.10 / $0.50 up to a 100K-token prompt, $0.50 / $2.50 beyond it.
    "claude-haiku-5-5": _pricing(0.10, 0.50, 0.01, long_context_threshold=100_000, long_context_multiplier=5.0),
    # Gemini 3.x models (introductory/standard rates from Google AI Studio pricing).
    "gemini-3.5-flash-lite": _pricing(0.30, 2.50, 0.03),
    "gemini-3.8-flash": _pricing(0.75, 3.75, 0.075),
}


class Settings(BaseSettings):
    """Environment-driven settings. Values come from the process environment, then ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Credentials -----------------------------------------------------------------
    llm_provider: ProviderName = "auto"
    anthropic_api_key: SecretStr | None = None
    anthropic_auth_token: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    serpapi_api_key: SecretStr | None = None

    # Models ----------------------------------------------------------------------
    navigator_model: str = "claude-sonnet-5-6"
    extractor_model: str = "claude-sonnet-5-6"
    high_precision_model: str = "claude-opus-5-6"
    triage_model: str = "claude-haiku-5-5"
    gemini_navigator_model: str = "gemini-3.5-flash-lite"
    gemini_extractor_model: str = "gemini-3.5-flash-lite"
    # --high-precision must mean a stronger model, not the same one at a higher effort label.
    gemini_high_precision_model: str = "gemini-3.8-flash"
    gemini_triage_model: str = "gemini-3.5-flash-lite"
    navigator_effort: EffortLevel = "medium"
    extractor_effort: EffortLevel = "medium"
    triage_effort: EffortLevel = "low"
    # Thinking tokens count against max_tokens, so these leave generous headroom.
    navigator_max_tokens: int = Field(default=16_000, gt=0)
    extractor_max_tokens: int = Field(default=16_000, gt=0)
    triage_max_tokens: int = Field(default=4_096, gt=0)
    api_max_retries: int = Field(default=3, ge=0)
    api_request_timeout_s: float = Field(default=120.0, gt=0)

    # Bounded agent loop ------------------------------------------------------------
    max_steps: int = Field(default=8, gt=0)
    max_pages: int = Field(default=6, gt=0)
    max_fetch_attempts: int = Field(default=12, gt=0)
    max_searches: int = Field(default=3, ge=0)
    # 75s cut two of the three benchmark domains off mid-research; 120s fits the 8-step budget.
    domain_timeout_s: float = Field(default=120.0, gt=0)
    extraction_timeout_s: float = Field(default=150.0, gt=0)
    max_consecutive_errors: int = Field(default=3, gt=0)
    # Push back once on conclude_research while e-mail or leadership evidence is missing and budget remains.
    conclude_gate: bool = True
    concurrency: int = Field(default=1, gt=0)
    search_enabled: bool = True

    # Browser -------------------------------------------------------------------------
    headless: bool = True
    user_agent: str = DEFAULT_USER_AGENT
    nav_timeout_ms: int = Field(default=15_000, gt=0)
    hydration_timeout_ms: int = Field(default=4_000, gt=0)
    cookie_banner_timeout_ms: int = Field(default=1_200, gt=0)
    teardown_timeout_s: float = Field(default=5.0, gt=0)
    http_timeout_s: float = Field(default=10.0, gt=0)
    respect_robots_txt: bool = True
    robots_user_agent: str = CRAWLER_TOKEN
    # Route Chromium and the HTTP fallback through a loopback proxy that resolves every host and refuses
    # non-public addresses (catches DNS rebinding and redirect hops the URL check cannot see).
    network_guard: bool = True

    # Context budgets (estimated tokens) ----------------------------------------------
    navigator_page_token_budget: int = Field(default=1_500, gt=0)
    extractor_page_token_budget: int = Field(default=3_500, gt=0)
    extractor_total_token_budget: int = Field(default=20_000, gt=0)
    triage_candidate_limit: int = Field(default=40, gt=0)
    site_map_candidate_limit: int = Field(default=14, gt=0)
    token_estimator: TokenEstimatorMode = "auto"

    # Search -----------------------------------------------------------------------------
    search_max_results: int = Field(default=5, gt=0)
    search_timeout_s: float = Field(default=12.0, gt=0)
    search_cost_per_query_usd: float = Field(default=0.0, ge=0)
    # DuckDuckGo-package engines tried in order until one returns rows (single engines are flaky).
    ddgs_backends: str = "auto,google,mojeek,brave,bing"
    # Targeted "<name> <company> LinkedIn" lookups for leaders the research phase left without a profile.
    # Separate from max_searches (the navigator's budget); 0 disables the backfill.
    linkedin_backfill_searches: int = Field(default=2, ge=0)
    # Non-LinkedIn "<name> <company>" / "<company> founders CEO" lookups that let a leader whose surname the
    # evidence only abbreviates ("Jordan D.") be confirmed verbatim. Also outside max_searches; 0 disables them.
    leader_confirmation_searches: int = Field(default=2, ge=0)

    # Output quality ------------------------------------------------------------------------
    overview_max_words: int = Field(default=50, gt=10)

    def has_anthropic_credentials(self) -> bool:
        return bool(
            (self.anthropic_api_key and self.anthropic_api_key.get_secret_value().strip())
            or (self.anthropic_auth_token and self.anthropic_auth_token.get_secret_value().strip())
        )

    def has_gemini_credentials(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    def resolve_provider(self) -> ResolvedProvider:
        if self.llm_provider in ("anthropic", "gemini"):
            return self.llm_provider
        if self.has_anthropic_credentials():
            return "anthropic"
        if self.has_gemini_credentials():
            return "gemini"
        return "anthropic"

    def has_credentials_for(self, provider: ResolvedProvider | None = None) -> bool:
        target = provider or self.resolve_provider()
        return self.has_gemini_credentials() if target == "gemini" else self.has_anthropic_credentials()

    def effective_model(self, role: ModelRole) -> str:
        field_map: dict[ModelRole, tuple[str, str]] = {
            "navigator": ("navigator_model", "gemini_navigator_model"),
            "extractor": ("extractor_model", "gemini_extractor_model"),
            "high_precision": ("high_precision_model", "gemini_high_precision_model"),
            "triage": ("triage_model", "gemini_triage_model"),
        }
        primary, gemini_default = field_map[role]
        if primary in self.model_fields_set:
            explicit = str(getattr(self, primary))
            # A Claude id (say, NAVIGATOR_MODEL copied from .env.example) cannot run on Gemini; any other
            # explicit model id is honoured.
            if not (self.resolve_provider() == "gemini" and _is_anthropic_model(explicit)):
                return explicit
        if self.resolve_provider() == "gemini":
            return str(getattr(self, gemini_default))
        return str(getattr(self, primary))


def _is_anthropic_model(model: str) -> bool:
    lowered = model.strip().lower()
    return lowered.startswith("claude") or "anthropic." in lowered


def load_settings(**overrides: Any) -> Settings:
    """Load settings from the environment and ``.env``; keyword overrides win over both."""
    return Settings(**overrides)


def pricing_for(model: str) -> ModelPricing | None:
    """Look up a pricing row, tolerating prefixes such as ``us.anthropic.`` or ``models/``."""
    normalized = model.removeprefix("models/")
    if normalized in PRICING_TABLE:
        return PRICING_TABLE[normalized]
    bare = normalized.rsplit(".", 1)[-1]
    return PRICING_TABLE.get(bare)


def per_token(rate_per_mtok: float) -> float:
    return rate_per_mtok / _MTOK
