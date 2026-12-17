"""Pydantic v2 data contracts for Studio 99 inbound lead triage and observability."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_WHITESPACE_RUN_RE = re.compile(r"\s+")


class InboundLead(BaseModel):
    """Validated Formspree contact-form submission from studio99.studio/contact.

    Field aliases match the exact HTML `name="..."` attributes in STUDIO_WEBSITE/contact.html
    (Formspree form ID `mppayzdn`): `name`, `email`, and `message`.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="ignore",
    )

    sender_name: str = Field(
        ...,
        alias="name",
        min_length=1,
        description="Sender name from the HTML `name=\"name\"` input.",
    )
    email: str = Field(
        ...,
        alias="email",
        min_length=3,
        description="Sender email from the HTML `name=\"email\"` input (normalized lowercase/stripped).",
    )
    message: str = Field(
        ...,
        alias="message",
        min_length=1,
        description="Inquiry body from the HTML `name=\"message\"` textarea (normalized).",
    )

    @field_validator("sender_name")
    @classmethod
    def _normalize_sender_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must not be empty or whitespace-only")
        return cleaned

    @field_validator("email")
    @classmethod
    def _normalize_and_validate_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _EMAIL_RE.match(cleaned):
            raise ValueError(f"invalid email address: {value!r}")
        return cleaned

    @field_validator("message")
    @classmethod
    def _normalize_message(cls, value: str) -> str:
        cleaned = value.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not cleaned:
            raise ValueError("message must not be empty or whitespace-only")
        return cleaned

    @property
    def name(self) -> str:
        """Convenience accessor matching the HTML form field name."""
        return self.sender_name

    @property
    def normalized_email(self) -> str:
        """Canonical lowercase, stripped email used for deduplication."""
        return self.email

    @property
    def normalized_message(self) -> str:
        """Canonical whitespace-normalized message used for deduplication."""
        return _WHITESPACE_RUN_RE.sub(" ", self.message).strip()

    @computed_field(return_type=str)
    @property
    def idempotency_key(self) -> str:
        """Deterministic SHA-256 hex digest computed from normalized_email + normalized_message."""
        canonical_payload = f"{self.normalized_email}\x1f{self.normalized_message}"
        return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


class LeadTriageResult(BaseModel):
    """Structured classification and voice-aligned reply draft produced by triage."""

    category: Literal["full_project", "clarity_review", "needs_clarification", "spam"]
    urgency: Literal["low", "medium", "high"]
    company_or_site: str | None = None
    core_problem: str = Field(..., min_length=1, max_length=240)
    missing_info: list[str] = Field(default_factory=list)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    needs_human_attention: bool
    reasoning: str = Field(..., min_length=1)
    draft_reply: str

    @field_validator("company_or_site")
    @classmethod
    def _clean_company_or_site(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("core_problem", "reasoning")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be blank")
        return cleaned

    @model_validator(mode="after")
    def _validate_draft_reply_presence(self) -> LeadTriageResult:
        """Enforce that empty draft_reply is allowed ONLY when category == 'spam'."""
        if self.category != "spam" and not self.draft_reply.strip():
            raise ValueError("draft_reply cannot be empty unless category is 'spam'")
        return self


class GuardrailReport(BaseModel):
    """Outcome of deterministic post-triage guardrail checks."""

    passed: bool
    violations: list[str] = Field(default_factory=list)
    soft_warnings: list[str] = Field(default_factory=list)
    retry_recommended: bool


class RunLogRecord(BaseModel):
    """Structured observability record for each triage pipeline execution."""

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    idempotency_key: str = Field(..., min_length=64, max_length=64)
    model: str = Field(..., min_length=1)
    prompt_version: str = Field(..., min_length=1)
    status: Literal["success", "flagged", "retry", "error", "duplicate_skipped"]
    latency_ms: int = Field(..., ge=0)
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    est_cost_usd: float = Field(..., ge=0.0)
    guardrail_flags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
