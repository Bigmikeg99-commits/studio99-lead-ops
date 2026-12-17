"""Airtable REST API persistence adapter with idempotency_key deduplication."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel

from core.config import DEFAULT_AIRTABLE_TABLE_NAME, Settings
from core.pipeline import PipelineOutput
from core.schemas import InboundLead

logger = logging.getLogger(__name__)

AIRTABLE_API_BASE_URL = "https://api.airtable.com/v0"
_URL_OR_DOMAIN_RE = re.compile(
    r"(?i)\b(?:https?://[^\s)\]]+|(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s)\]]*)?)"
)


class AirtableError(RuntimeError):
    """Raised when an Airtable REST API request fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AirtableDeliveryResult(BaseModel):
    """Outcome of an Airtable persistence call."""

    status: Literal["created", "duplicate", "dry_run", "skipped", "error"]
    duplicate: bool = False
    record_id: str | None = None
    detail: str | None = None


def escape_airtable_formula_string(value: str) -> str:
    """Escape backslashes and single quotes for safe inclusion in an Airtable formula literal."""
    return value.replace("\\", "\\\\").replace("'", "\\'")


def split_company_and_website(company_or_site: str | None) -> tuple[str, str]:
    """Split a combined `company_or_site` value cleanly into `(company, website)` strings."""
    if not company_or_site or not company_or_site.strip():
        return ("", "")

    raw = company_or_site.strip()
    match = _URL_OR_DOMAIN_RE.search(raw)
    if not match:
        return (raw, "")

    website = match.group(0).rstrip(".,;:")
    remainder = (raw[: match.start()] + raw[match.end() :]).strip(" ()-,|/")
    return (remainder, website)


def build_airtable_fields(lead: InboundLead, output: PipelineOutput) -> dict[str, Any]:
    """Map InboundLead, LeadTriageResult, and RunLogRecord into an Airtable record fields dict."""
    triage = output.triage_result
    run_log = output.run_log
    report = output.guardrail_report

    company, website = split_company_and_website(triage.company_or_site if triage else None)
    total_tokens = run_log.input_tokens + run_log.output_tokens

    return {
        "Idempotency Key": lead.idempotency_key,
        "Name": lead.sender_name,
        "Email": lead.email,
        "Company": company,
        "Website": website,
        "Message": lead.message,
        "Category": triage.category if triage else "",
        "Urgency": triage.urgency if triage else "",
        "Confidence": triage.confidence_score if triage else 0.0,
        "Human Attention": triage.needs_human_attention if triage else True,
        "Core Problem": triage.core_problem if triage else "",
        "Missing Info": ", ".join(triage.missing_info) if triage else "",
        "Draft Reply": triage.draft_reply if triage else "",
        "Run Status": run_log.status,
        "Violations": "; ".join(report.violations),
        "Model": run_log.model,
        "Prompt Version": run_log.prompt_version,
        "Attempts": output.attempts,
        "Latency ms": run_log.latency_ms,
        "Total Tokens": total_tokens,
    }


class AirtableClient:
    """Thin httpx client for idempotent lead persistence in Airtable."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_id: str | None = None,
        table_name: str = DEFAULT_AIRTABLE_TABLE_NAME,
        dry_run: bool = False,
        timeout_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.base_id = base_id.strip() if base_id and base_id.strip() else None
        self.table_name = table_name.strip() or DEFAULT_AIRTABLE_TABLE_NAME
        self.dry_run = dry_run
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
    ) -> AirtableClient:
        return cls(
            api_key=settings.airtable_api_key,
            base_id=settings.airtable_base_id,
            table_name=settings.airtable_table_name,
            dry_run=settings.delivery_dry_run,
            http_client=http_client,
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.base_id)

    @property
    def is_active(self) -> bool:
        """True when live Airtable calls are enabled (configured and not in dry-run mode)."""
        return self.is_configured and not self.dry_run

    @property
    def table_url(self) -> str:
        assert self.base_id is not None
        encoded_table = quote(self.table_name, safe="")
        return f"{AIRTABLE_API_BASE_URL}/{self.base_id}/{encoded_table}"

    def _headers(self) -> dict[str, str]:
        assert self.api_key is not None
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        try:
            if self._http_client is not None:
                response = self._http_client.request(
                    method,
                    url,
                    headers=self._headers(),
                    params=params,
                    json=json_body,
                    timeout=self.timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.request(
                        method,
                        url,
                        headers=self._headers(),
                        params=params,
                        json=json_body,
                    )
        except httpx.HTTPError as exc:
            raise AirtableError(f"Airtable network error: {exc}") from exc

        if response.status_code >= 400:
            snippet = response.text[:300]
            raise AirtableError(
                f"Airtable HTTP {response.status_code}: {snippet}",
                status_code=response.status_code,
            )
        return response

    def find_existing_record_id(self, idempotency_key: str) -> str | None:
        """Return an existing Airtable record ID for `idempotency_key`, or None if not found."""
        if not self.is_active:
            return None

        escaped = escape_airtable_formula_string(idempotency_key)
        formula = f"{{Idempotency Key}}='{escaped}'"
        response = self._request(
            "GET",
            self.table_url,
            params={"filterByFormula": formula, "maxRecords": 1},
        )
        data = response.json()
        records = data.get("records") or []
        if records:
            return str(records[0].get("id"))
        return None

    def save_lead(
        self,
        lead: InboundLead,
        output: PipelineOutput,
        *,
        skip_dedupe_check: bool = False,
    ) -> AirtableDeliveryResult:
        """Persist a triaged lead idempotently to Airtable (or log/skip in dry-run/unconfigured mode)."""
        fields = build_airtable_fields(lead, output)

        if self.dry_run:
            logger.info("DELIVERY_DRY_RUN=True: skipping Airtable POST; fields=%s", fields)
            return AirtableDeliveryResult(
                status="dry_run",
                duplicate=False,
                record_id=None,
                detail="Dry run enabled; logged Airtable payload without outbound HTTP request.",
            )

        if not self.is_configured:
            return AirtableDeliveryResult(
                status="skipped",
                duplicate=False,
                record_id=None,
                detail="Airtable credentials not configured.",
            )

        if not skip_dedupe_check:
            existing_id = self.find_existing_record_id(lead.idempotency_key)
            if existing_id is not None:
                return AirtableDeliveryResult(
                    status="duplicate",
                    duplicate=True,
                    record_id=existing_id,
                    detail="Matching Idempotency Key already exists in Airtable.",
                )

        response = self._request(
            "POST",
            self.table_url,
            json_body={"fields": fields},
        )
        created = response.json()
        record_id = created.get("id")
        return AirtableDeliveryResult(
            status="created",
            duplicate=False,
            record_id=str(record_id) if record_id else None,
        )
