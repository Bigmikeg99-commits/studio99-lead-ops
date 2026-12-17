"""FastAPI webhook service for Studio 99 inbound lead triage, Airtable persistence, and Slack alerts."""

from __future__ import annotations

import hmac
import logging
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel

from core.config import Settings, load_settings
from core.llm_client import OpenAICompatibleLLMClient
from core.pipeline import LeadTriagePipeline
from core.schemas import InboundLead
from integrations.airtable import AirtableClient, AirtableDeliveryResult
from integrations.slack import SlackDeliveryResult, SlackNotifier

logger = logging.getLogger(__name__)


class IntegrationsHealth(BaseModel):
    airtable_configured: bool
    slack_configured: bool
    dry_run: bool


class HealthResponse(BaseModel):
    status: str
    model: str
    prompt_version: str
    integrations: IntegrationsHealth


class TriageSummary(BaseModel):
    category: str
    urgency: str
    company_or_site: str | None
    core_problem: str
    missing_info: list[str]
    confidence_score: float
    needs_human_attention: bool
    draft_reply: str
    attempts: int
    violations: list[str]
    soft_warnings: list[str]
    model: str
    prompt_version: str
    latency_ms: int
    total_tokens: int
    est_cost_usd: float


class DeliverySummary(BaseModel):
    airtable: AirtableDeliveryResult
    slack: SlackDeliveryResult


class WebhookLeadResponse(BaseModel):
    idempotency_key: str
    duplicate: bool
    run_status: str
    category: str | None
    human_attention: bool
    triage: TriageSummary | None
    delivery: DeliverySummary


def get_settings() -> Settings:
    """Dependency providing current runtime Settings."""
    return load_settings()


def get_pipeline(settings: Settings = Depends(get_settings)) -> LeadTriagePipeline:
    """Dependency providing a configured LeadTriagePipeline."""
    client = OpenAICompatibleLLMClient(settings=settings)
    return LeadTriagePipeline(client=client, prompt_version=settings.prompt_version)


def get_airtable_client(settings: Settings = Depends(get_settings)) -> AirtableClient:
    """Dependency providing an AirtableClient wired from Settings."""
    return AirtableClient.from_settings(settings)


def get_slack_notifier(settings: Settings = Depends(get_settings)) -> SlackNotifier:
    """Dependency providing a SlackNotifier wired from Settings."""
    return SlackNotifier.from_settings(settings)


def verify_webhook_secret(
    settings: Settings = Depends(get_settings),
    x_webhook_secret: str | None = Header(default=None, alias="X-Webhook-Secret"),
) -> None:
    """Enforce constant-time X-Webhook-Secret verification when WEBHOOK_SECRET is configured."""
    expected = settings.webhook_secret
    if not expected:
        return
    if not x_webhook_secret or not hmac.compare_digest(x_webhook_secret, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Webhook-Secret header.",
        )


def create_app() -> FastAPI:
    """Create and configure the Studio 99 lead triage FastAPI application."""
    # HTTP clients log full request URLs at INFO; Slack URLs contain credentials.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    application = FastAPI(
        title="studio99-lead-ops",
        version="0.4.0",
        description="Automated inbound lead triage, voice-aligned reply drafting, and downstream delivery.",
    )

    @application.get("/health", response_model=HealthResponse)
    def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model=settings.llm_model,
            prompt_version=settings.prompt_version,
            integrations=IntegrationsHealth(
                airtable_configured=settings.airtable_configured,
                slack_configured=settings.slack_configured,
                dry_run=settings.delivery_dry_run,
            ),
        )

    @application.post("/webhooks/lead", response_model=WebhookLeadResponse)
    def ingest_lead(
        lead: InboundLead,
        _: None = Depends(verify_webhook_secret),
        pipeline: LeadTriagePipeline = Depends(get_pipeline),
        airtable: Any = Depends(get_airtable_client),
        slack: Any = Depends(get_slack_notifier),
    ) -> WebhookLeadResponse:
        # 1. Pre-triage Airtable idempotency check to avoid burning LLM tokens on duplicates
        dedupe_checked = False
        precheck_error: str | None = None
        if getattr(airtable, "is_active", False):
            try:
                existing_record_id = airtable.find_existing_record_id(lead.idempotency_key)
                dedupe_checked = True
                if existing_record_id is not None:
                    return WebhookLeadResponse(
                        idempotency_key=lead.idempotency_key,
                        duplicate=True,
                        run_status="duplicate_skipped",
                        category=None,
                        human_attention=False,
                        triage=None,
                        delivery=DeliverySummary(
                            airtable=AirtableDeliveryResult(
                                status="duplicate",
                                duplicate=True,
                                record_id=existing_record_id,
                                detail="Duplicate submission skipped before LLM triage.",
                            ),
                            slack=SlackDeliveryResult(
                                status="skipped",
                                detail="Duplicate submission suppressed.",
                            ),
                        ),
                    )
            except Exception as exc:
                logger.warning("Airtable pre-triage idempotency lookup failed: %s", exc)
                precheck_error = str(exc)

        # 2. Run triage & guardrails pipeline
        output = pipeline.run(lead)
        triage = output.triage_result
        run_log = output.run_log
        report = output.guardrail_report

        # 3. Persist to Airtable (resilient to partial failure)
        try:
            if isinstance(airtable, AirtableClient):
                airtable_delivery = airtable.save_lead(
                    lead,
                    output,
                    skip_dedupe_check=dedupe_checked,
                )
            else:
                airtable_delivery = airtable.save_lead(lead, output)
        except Exception as exc:
            logger.exception("Airtable delivery failed for key=%s", lead.idempotency_key[:12])
            detail = str(exc)
            if precheck_error:
                detail = f"{detail} (precheck error: {precheck_error})"
            airtable_delivery = AirtableDeliveryResult(
                status="error",
                duplicate=False,
                record_id=None,
                detail=detail,
            )

        # 4. Send Slack notification (resilient to partial failure)
        try:
            slack_delivery = slack.notify(lead, output)
        except Exception as exc:
            # Exception text and traceback chains can contain the webhook credential.
            error_class = type(exc).__name__
            status_code = getattr(exc, "status_code", None)
            if not isinstance(status_code, int):
                status_code = None
            logger.error(
                "Slack delivery failed for key=%s error=%s status=%s",
                lead.idempotency_key[:12],
                error_class,
                status_code,
            )
            slack_delivery = SlackDeliveryResult(
                status="error",
                detail=f"Slack delivery failed ({error_class}; status={status_code}).",
            )

        triage_summary: TriageSummary | None = None
        if triage is not None:
            triage_summary = TriageSummary(
                category=triage.category,
                urgency=triage.urgency,
                company_or_site=triage.company_or_site,
                core_problem=triage.core_problem,
                missing_info=triage.missing_info,
                confidence_score=triage.confidence_score,
                needs_human_attention=triage.needs_human_attention,
                draft_reply=triage.draft_reply,
                attempts=output.attempts,
                violations=report.violations,
                soft_warnings=report.soft_warnings,
                model=run_log.model,
                prompt_version=run_log.prompt_version,
                latency_ms=run_log.latency_ms,
                total_tokens=run_log.input_tokens + run_log.output_tokens,
                est_cost_usd=run_log.est_cost_usd,
            )

        return WebhookLeadResponse(
            idempotency_key=lead.idempotency_key,
            duplicate=airtable_delivery.duplicate,
            run_status=run_log.status,
            category=triage.category if triage is not None else None,
            human_attention=triage.needs_human_attention if triage is not None else True,
            triage=triage_summary,
            delivery=DeliverySummary(
                airtable=airtable_delivery,
                slack=slack_delivery,
            ),
        )

    return application


app = create_app()
