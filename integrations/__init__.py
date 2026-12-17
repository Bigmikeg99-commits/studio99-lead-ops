"""Downstream integration adapters (Airtable persistence and Slack notifications)."""

from integrations.airtable import (
    AirtableClient,
    AirtableDeliveryResult,
    AirtableError,
    build_airtable_fields,
    escape_airtable_formula_string,
)
from integrations.slack import (
    SlackDeliveryResult,
    SlackError,
    SlackNotifier,
    build_slack_payload,
)

__all__ = [
    "AirtableClient",
    "AirtableDeliveryResult",
    "AirtableError",
    "SlackDeliveryResult",
    "SlackError",
    "SlackNotifier",
    "build_airtable_fields",
    "build_slack_payload",
    "escape_airtable_formula_string",
]
