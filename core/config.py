"""Vendor-neutral environment configuration and model pricing helpers for studio99-lead-ops."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_BASE_URL = DEFAULT_OPENROUTER_BASE_URL
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-3.5-haiku"
DEFAULT_LLM_MODEL = DEFAULT_OPENROUTER_MODEL
DEFAULT_PROMPT_VERSION = "triage_system_v1"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_AIRTABLE_TABLE_NAME = "Leads"


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token USD pricing for an LLM model slug."""

    input_per_1m_usd: float
    output_per_1m_usd: float


# Approximate list prices (USD per 1M tokens) for observability cost estimation.
MODEL_PRICING_PER_1M_TOKENS: dict[str, ModelPricing] = {
    # Anthropic Claude
    "anthropic/claude-3.5-haiku": ModelPricing(input_per_1m_usd=0.80, output_per_1m_usd=4.00),
    "anthropic/claude-haiku-4.5": ModelPricing(input_per_1m_usd=1.00, output_per_1m_usd=5.00),
    "anthropic/claude-3.5-sonnet": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    "anthropic/claude-3.7-sonnet": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    "anthropic/claude-sonnet-4": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    "anthropic/claude-sonnet-4.5": ModelPricing(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    # OpenAI GPT
    "openai/gpt-4o-mini": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    "openai/gpt-4.1-nano": ModelPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
    "openai/gpt-4.1-mini": ModelPricing(input_per_1m_usd=0.40, output_per_1m_usd=1.60),
    "openai/gpt-4o": ModelPricing(input_per_1m_usd=2.50, output_per_1m_usd=10.00),
    "openai/gpt-4.1": ModelPricing(input_per_1m_usd=2.00, output_per_1m_usd=8.00),
    # Google Gemini (OpenRouter & Google AI Studio slugs)
    "google/gemini-2.0-flash-001": ModelPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
    "google/gemini-2.0-flash": ModelPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
    "google/gemini-2.5-flash": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=2.50),
    "google/gemini-2.5-flash-lite": ModelPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
    # Groq Llama models
    "llama-3.3-70b-versatile": ModelPricing(input_per_1m_usd=0.59, output_per_1m_usd=0.79),
    "llama-3.1-8b-instant": ModelPricing(input_per_1m_usd=0.05, output_per_1m_usd=0.08),
}


def load_dotenv_file(dotenv_path: Path | None = None) -> bool:
    """Load variables from a local .env file without overriding existing env vars."""
    target = dotenv_path or (REPO_ROOT / ".env")
    if not target.is_file():
        return False

    try:
        from dotenv import load_dotenv

        return bool(load_dotenv(dotenv_path=target, override=False))
    except ImportError:
        loaded = False
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
                loaded = True
        return loaded


def _first_non_empty_env(*names: str) -> str | None:
    """Return the first non-empty stripped environment variable value from `names`."""
    for name in names:
        raw = os.getenv(name)
        if raw is not None and raw.strip():
            return raw.strip()
    return None


def _parse_bool_env(raw: str | None, *, default: bool = False) -> bool:
    """Parse common boolean environment variable values cleanly."""
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean environment value: {raw!r}")


def _is_local_base_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class Settings(BaseModel):
    """Vendor-neutral runtime settings with backward-compatible OPENROUTER_* fallbacks."""

    model_config = ConfigDict(populate_by_name=True)

    llm_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("llm_api_key", "openrouter_api_key"),
    )
    llm_model: str = Field(
        default=DEFAULT_LLM_MODEL,
        min_length=1,
        validation_alias=AliasChoices("llm_model", "openrouter_model"),
    )
    llm_base_url: str = Field(
        default=DEFAULT_LLM_BASE_URL,
        min_length=1,
        validation_alias=AliasChoices("llm_base_url", "openrouter_base_url"),
    )
    prompt_version: str = Field(default=DEFAULT_PROMPT_VERSION, min_length=1)
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0.0)
    http_referer: str = Field(default="https://www.studio99.studio")
    app_title: str = Field(default="studio99-lead-ops")

    # Phase 4 webhook & downstream delivery settings
    webhook_secret: str | None = None
    airtable_api_key: str | None = None
    airtable_base_id: str | None = None
    airtable_table_name: str = Field(default=DEFAULT_AIRTABLE_TABLE_NAME, min_length=1)
    slack_webhook_url: str | None = None
    delivery_dry_run: bool = False

    # Backward-compatible read aliases for Phase 2 callers
    @property
    def openrouter_api_key(self) -> str | None:
        return self.llm_api_key

    @property
    def openrouter_model(self) -> str:
        return self.llm_model

    @property
    def openrouter_base_url(self) -> str:
        return self.llm_base_url

    @property
    def airtable_configured(self) -> bool:
        return bool(
            self.airtable_api_key
            and self.airtable_api_key.strip()
            and self.airtable_base_id
            and self.airtable_base_id.strip()
        )

    @property
    def slack_configured(self) -> bool:
        return bool(self.slack_webhook_url and self.slack_webhook_url.strip())

    def require_api_key(self) -> str:
        """Return the configured LLM API key, allowing a placeholder for local endpoints."""
        if self.llm_api_key and self.llm_api_key.strip():
            return self.llm_api_key.strip()
        if _is_local_base_url(self.llm_base_url):
            return "ollama"
        raise ValueError(
            "LLM_API_KEY is not set (checked LLM_API_KEY and OPENROUTER_API_KEY). "
            "Copy .env.example to .env and add your API key."
        )


def load_settings(
    *,
    model_override: str | None = None,
    prompt_version_override: str | None = None,
    dotenv_path: Path | None = None,
    load_env_file: bool = True,
) -> Settings:
    """Load Settings preferring `LLM_*` env vars with `OPENROUTER_*` fallbacks."""
    if load_env_file:
        load_dotenv_file(dotenv_path)

    raw_timeout = _first_non_empty_env("LLM_TIMEOUT_SECONDS", "OPENROUTER_TIMEOUT_SECONDS")
    timeout_seconds = float(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_SECONDS

    api_key = _first_non_empty_env("LLM_API_KEY", "OPENROUTER_API_KEY")
    model = (
        (model_override.strip() if model_override and model_override.strip() else None)
        or _first_non_empty_env("LLM_MODEL", "OPENROUTER_MODEL")
        or DEFAULT_LLM_MODEL
    )
    base_url = _first_non_empty_env("LLM_BASE_URL", "OPENROUTER_BASE_URL") or DEFAULT_LLM_BASE_URL
    prompt_version = (
        (
            prompt_version_override.strip()
            if prompt_version_override and prompt_version_override.strip()
            else None
        )
        or _first_non_empty_env("PROMPT_VERSION")
        or DEFAULT_PROMPT_VERSION
    )

    return Settings(
        llm_api_key=api_key,
        llm_model=model,
        llm_base_url=base_url,
        prompt_version=prompt_version,
        timeout_seconds=timeout_seconds,
        http_referer=_first_non_empty_env("LLM_SITE_URL", "OPENROUTER_SITE_URL")
        or "https://www.studio99.studio",
        app_title=_first_non_empty_env("LLM_APP_NAME", "OPENROUTER_APP_NAME")
        or "studio99-lead-ops",
        webhook_secret=_first_non_empty_env("WEBHOOK_SECRET"),
        airtable_api_key=_first_non_empty_env("AIRTABLE_API_KEY"),
        airtable_base_id=_first_non_empty_env("AIRTABLE_BASE_ID"),
        airtable_table_name=_first_non_empty_env("AIRTABLE_TABLE_NAME")
        or DEFAULT_AIRTABLE_TABLE_NAME,
        slack_webhook_url=_first_non_empty_env("SLACK_WEBHOOK_URL"),
        delivery_dry_run=_parse_bool_env(os.getenv("DELIVERY_DRY_RUN"), default=False),
    )


def get_model_pricing(model: str) -> ModelPricing | None:
    """Look up USD per-1M-token pricing for an OpenAI-compatible model slug."""
    normalized = model.strip().lower()
    if not normalized:
        return None
    if normalized.endswith(":free"):
        return ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0)
    if normalized in MODEL_PRICING_PER_1M_TOKENS:
        return MODEL_PRICING_PER_1M_TOKENS[normalized]

    base_slug = normalized.split(":", 1)[0]
    if base_slug in MODEL_PRICING_PER_1M_TOKENS:
        return MODEL_PRICING_PER_1M_TOKENS[base_slug]

    for slug, pricing in MODEL_PRICING_PER_1M_TOKENS.items():
        if slug.split("/", 1)[-1] == base_slug:
            return pricing

    return None


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    unknown_fallback: float = 0.0,
) -> float:
    """Estimate USD cost for a model call, falling back gracefully for unknown slugs."""
    pricing = get_model_pricing(model)
    if pricing is None:
        return unknown_fallback

    cost = (
        (max(input_tokens, 0) / 1_000_000.0) * pricing.input_per_1m_usd
        + (max(output_tokens, 0) / 1_000_000.0) * pricing.output_per_1m_usd
    )
    return round(cost, 8)
