"""Slack Incoming Webhook notification adapter using Block Kit."""

from __future__ import annotations

import logging
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from core.config import Settings
from core.pipeline import PipelineOutput
from core.schemas import InboundLead

logger = logging.getLogger(__name__)


class SlackError(RuntimeError):
    """Raised when posting a Slack webhook notification fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SlackDeliveryResult(BaseModel):
    """Outcome of a Slack notification attempt."""

    status: Literal["sent", "suppressed", "dry_run", "skipped", "error"]
    detail: str | None = None


def should_suppress_slack(output: PipelineOutput) -> bool:
    """Suppress routine spam alerts when human attention is not required."""
    triage = output.triage_result
    return (
        triage is not None
        and triage.category == "spam"
        and not triage.needs_human_attention
    )


def build_slack_payload(lead: InboundLead, output: PipelineOutput) -> dict[str, Any]:
    """Build a Slack Block Kit webhook payload for legitimate leads or flagged security alerts."""
    triage = output.triage_result
    report = output.guardrail_report
    run_log = output.run_log

    # Case 1: Pipeline error (no triage_result)
    if triage is None:
        violations_text = "\n".join(f"• {v}" for v in report.violations) or "• Unknown pipeline error"
        fallback = f"[Studio 99] Lead triage error for {lead.sender_name} ({lead.email})"
        return {
            "text": fallback,
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "Lead Triage Pipeline Error"},
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Sender:*\n{lead.sender_name} ({lead.email})"},
                        {"type": "mrkdwn", "text": f"*Model:*\n`{run_log.model}`"},
                    ],
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Errors / Violations:*\n{violations_text}"},
                },
            ],
        }

    # Case 2: Flagged spam / prompt-injection security review alert
    if triage.category == "spam" and triage.needs_human_attention:
        violations_text = (
            "\n".join(f"• {v}" for v in report.violations)
            or "• Flagged for manual security review"
        )
        fallback = f"[Studio 99 Security Alert] Flagged spam from {lead.sender_name} ({lead.email})"
        return {
            "text": fallback,
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "Security / Review Alert: Flagged Spam"},
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Sender:*\n{lead.sender_name} ({lead.email})"},
                        {"type": "mrkdwn", "text": f"*Confidence:*\n{triage.confidence_score:.2f}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Summary:*\n{triage.core_problem}"},
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Violations:*\n{violations_text}"},
                },
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": (
                                f"Reply suppressed (`draft_reply` empty) | "
                                f"model `{run_log.model}` | key `{lead.idempotency_key[:12]}`"
                            ),
                        }
                    ],
                },
            ],
        }

    # Case 3: Legitimate leads (full_project, clarity_review, needs_clarification)
    attention_label = "YES (review required)" if triage.needs_human_attention else "No"
    header_title = (
        f"New Studio 99 Lead: {triage.category} ({triage.urgency})"
        if not triage.needs_human_attention
        else f"Lead Needs Review: {triage.category} ({triage.urgency})"
    )
    fallback = f"[Studio 99] {header_title} - {lead.sender_name} ({lead.email})"

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": header_title[:150]},
        },
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Sender:*\n{lead.sender_name}\n{lead.email}"},
                {"type": "mrkdwn", "text": f"*Company / Site:*\n{triage.company_or_site or '(not provided)'}"},
                {"type": "mrkdwn", "text": f"*Category / Urgency:*\n`{triage.category}` / `{triage.urgency}`"},
                {"type": "mrkdwn", "text": f"*Confidence / Human Attention:*\n{triage.confidence_score:.2f} / {attention_label}"},
            ],
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Core Problem:*\n{triage.core_problem}"},
        },
    ]

    if triage.missing_info:
        missing_str = ", ".join(triage.missing_info)
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Missing Info:*\n{missing_str}"},
            }
        )

    if report.violations:
        violations_str = "\n".join(f"• {v}" for v in report.violations)
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Guardrail Flags:*\n{violations_str}"},
            }
        )

    blocks.append({"type": "divider"})
    blocks.append(
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Draft Reply (for review):*\n```{triage.draft_reply}```",
            },
        }
    )
    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"model `{run_log.model}` | attempts `{output.attempts}` | "
                        f"latency `{run_log.latency_ms}ms` | key `{lead.idempotency_key[:12]}`"
                    ),
                }
            ],
        }
    )

    return {"text": fallback, "blocks": blocks}


class SlackNotifier:
    """Thin httpx client for posting Studio 99 lead triage alerts to Slack."""

    def __init__(
        self,
        *,
        webhook_url: str | None = None,
        dry_run: bool = False,
        timeout_seconds: float = 10.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.webhook_url = webhook_url.strip() if webhook_url and webhook_url.strip() else None
        self.dry_run = dry_run
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
    ) -> SlackNotifier:
        return cls(
            webhook_url=settings.slack_webhook_url,
            dry_run=settings.delivery_dry_run,
            http_client=http_client,
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.webhook_url)

    def notify(self, lead: InboundLead, output: PipelineOutput) -> SlackDeliveryResult:
        """Send a Slack notification according to Studio 99 routing rules."""
        if should_suppress_slack(output):
            return SlackDeliveryResult(
                status="suppressed",
                detail="Routine spam with human_attention=False suppressed.",
            )

        payload = build_slack_payload(lead, output)

        if self.dry_run:
            logger.info("DELIVERY_DRY_RUN=True: skipping Slack POST; payload=%s", payload)
            return SlackDeliveryResult(
                status="dry_run",
                detail="Dry run enabled; logged Slack payload without outbound HTTP request.",
            )

        if not self.is_configured:
            return SlackDeliveryResult(
                status="skipped",
                detail="SLACK_WEBHOOK_URL not configured.",
            )

        assert self.webhook_url is not None
        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    self.webhook_url,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.post(self.webhook_url, json=payload)
        except httpx.HTTPError as exc:
            # HTTPX exception messages/chains may include the credential-bearing URL.
            status_code = (
                exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            )
            raise SlackError(
                f"Slack request failed ({type(exc).__name__}).",
                status_code=status_code,
            ) from None

        if response.status_code >= 400:
            # Do not include response bodies: upstream errors may echo request URLs.
            raise SlackError(
                f"Slack HTTP {response.status_code}.",
                status_code=response.status_code,
            )

        return SlackDeliveryResult(status="sent")
