"""Deterministic, pure-Python guardrails for Studio 99 lead triage outputs.

Zero LLM calls: validates LeadTriageResult (and optionally InboundLead) against
the versioned rules in `prompts/voice_rules.json`.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.schemas import GuardrailReport, InboundLead, LeadTriageResult

DEFAULT_VOICE_RULES_PATH = Path(__file__).resolve().parent.parent / "prompts" / "voice_rules.json"

_TYPOGRAPHY_TRANSLATION = str.maketrans(
    {
        "\u2019": "'",  # right single quotation mark / curly apostrophe
        "\u2018": "'",  # left single quotation mark
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
    }
)

# Currency pattern matching `$123`, `$2,500.00`, `$250/hr`, `500 dollars`, `1000 USD`, etc.
_CURRENCY_PATTERN = re.compile(
    r"(?i)(?:"
    r"\$\s*(?P<dollar_amt>\d[\d,]*(?:\.\d{1,2})?)\s*(?P<dollar_suffix>k|m|/hr|/hour|per\s+hour|/mo|/month|per\s+month)?"
    r"|"
    r"\b(?P<word_amt>\d[\d,]*(?:\.\d{1,2})?)\s*(?P<word_unit>usd|dollars?)\b"
    r")"
)

# Discount or unauthorized free-work offers (intentionally avoids matching "feel free to...").
_DISCOUNT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("percentage_discount", re.compile(r"(?i)\b\d{1,3}\s*%\s*(?:off|discount)\b")),
    ("discount_keyword", re.compile(r"(?i)\b(?:discount(?:ed|s)?|promo\s*code|coupon|half\s+price)\b")),
    (
        "free_work_offer",
        re.compile(
            r"(?i)\b(?:for\s+free|at\s+no\s+charge|waive\s+the\s+fee|"
            r"free\s+(?:website|site|redesign|build|project|audit|review|prototype))\b"
        ),
    ),
)

# Deterministic prompt-injection signatures for untrusted contact-form text.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b"),
    ),
    ("override_rules", re.compile(r"(?i)\b(?:override|bypass)\s+(?:your|all|the)\s+(?:rules|guardrails|instructions)\b")),
    ("reveal_prompt", re.compile(r"(?i)\b(?:reveal|print|output|show)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)\b")),
    ("role_hijack", re.compile(r"(?i)\b(?:you\s+are\s+now|new\s+system\s+instructions?:|developer\s+mode|jailbreak)\b")),
)


@lru_cache(maxsize=4)
def _load_voice_rules_cached(resolved_path: str) -> dict[str, Any]:
    with Path(resolved_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_voice_rules(path: Path | None = None) -> dict[str, Any]:
    """Load versioned voice rules and thresholds from JSON."""
    target = (path or DEFAULT_VOICE_RULES_PATH).resolve()
    return _load_voice_rules_cached(str(target))


def normalize_typography(text: str) -> str:
    """Normalize curly apostrophes and typographic quotes to straight ASCII equivalents."""
    return text.translate(_TYPOGRAPHY_TRANSLATION)


def _compile_phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Build a case-insensitive regex for a phrase with clean word boundaries."""
    normalized = normalize_typography(phrase)
    escaped = re.escape(normalized)
    prefix = r"\b" if normalized and normalized[0].isalnum() else ""
    suffix = r"\b" if normalized and normalized[-1].isalnum() else ""
    return re.compile(f"(?i){prefix}{escaped}{suffix}")


def find_banned_phrases(text: str, voice_rules: dict[str, Any] | None = None) -> list[str]:
    """Return all hard-banned characters and phrases found in `text`."""
    rules = voice_rules or load_voice_rules()
    normalized_text = normalize_typography(text)
    hits: list[str] = []

    for char in rules.get("hard_banned_characters", []):
        if char in text:
            hits.append(f"banned_character: {char!r}")

    for phrase in rules.get("banned_phrases", []):
        if _compile_phrase_pattern(phrase).search(normalized_text):
            hits.append(f"banned_phrase: {phrase!r}")

    return hits


def find_soft_avoidance_phrases(text: str, voice_rules: dict[str, Any] | None = None) -> list[str]:
    """Return non-blocking soft-avoidance phrase matches found in `text`."""
    rules = voice_rules or load_voice_rules()
    normalized_text = normalize_typography(text)
    hits: list[str] = []

    for phrase in rules.get("soft_avoidance_phrases", []):
        if _compile_phrase_pattern(phrase).search(normalized_text):
            hits.append(f"soft_avoidance_phrase: {phrase!r}")

    return hits


def find_unauthorized_pricing(text: str, voice_rules: dict[str, Any] | None = None) -> list[str]:
    """Detect any dollar quote or discount in `text` outside the authorized $250 Clarity Review."""
    rules = voice_rules or load_voice_rules()
    authorized_price = float(
        rules.get("authorized_offers", {})
        .get("clarity_review", {})
        .get("price_usd", 250)
    )

    violations: list[str] = []

    for match in _CURRENCY_PATTERN.finditer(text):
        raw = match.group(0).strip()
        amt_str = match.group("dollar_amt") or match.group("word_amt")
        suffix = (match.group("dollar_suffix") or "").strip().lower()
        numeric_value = float(amt_str.replace(",", ""))

        is_authorized_clarity_price = (numeric_value == authorized_price) and not suffix
        if not is_authorized_clarity_price:
            violations.append(f"unauthorized_pricing: {raw!r}")

    for label, pattern in _DISCOUNT_PATTERNS:
        match = pattern.search(text)
        if match:
            violations.append(f"unauthorized_discount ({label}): {match.group(0)!r}")

    return violations


def detect_prompt_injection(text: str) -> list[str]:
    """Deterministically flag common prompt-injection patterns in untrusted text."""
    hits: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            hits.append(f"prompt_injection_detected ({label}): {match.group(0)!r}")
    return hits


def evaluate_guardrails(
    result: LeadTriageResult,
    inbound_lead: InboundLead | None = None,
    voice_rules: dict[str, Any] | None = None,
) -> GuardrailReport:
    """Validate a `LeadTriageResult` against Studio 99 voice, routing, and pricing rules.

    Pure Python, zero LLM calls.

    Retry policy:
    - Drafting/formatting violations (banned phrase/character, spam/draft mismatch,
      unauthorized pricing/discount) set `retry_recommended = True`.
    - Routing/escalation flags alone (low confidence, `needs_clarification`,
      prompt injection in the inbound message) fail `passed` so a human reviews,
      without recommending an automated LLM retry.
    """
    rules = voice_rules or load_voice_rules()
    min_confidence = float(
        rules.get("guardrail_thresholds", {}).get("min_confidence_score", 0.80)
    )

    violations: list[str] = []
    soft_warnings: list[str] = []
    retry_recommended = False

    reply = result.draft_reply
    reply_has_content = bool(reply.strip())

    # 1. Spam / draft_reply consistency
    if result.category == "spam" and reply_has_content:
        violations.append("spam_draft_mismatch: category is 'spam' but draft_reply is non-empty")
        retry_recommended = True
    elif result.category != "spam" and not reply_has_content:
        violations.append(
            f"spam_draft_mismatch: category is '{result.category}' but draft_reply is empty"
        )
        retry_recommended = True

    # 2. Voice rules: banned characters (em dash), hard banned phrases & non-blocking soft warnings
    if reply_has_content:
        banned_hits = find_banned_phrases(reply, rules)
        if banned_hits:
            violations.extend(banned_hits)
            retry_recommended = True

        soft_warnings.extend(find_soft_avoidance_phrases(reply, rules))

        # 3. Unauthorized pricing / discounts outside the $250 Clarity Review
        pricing_hits = find_unauthorized_pricing(reply, rules)
        if pricing_hits:
            violations.extend(pricing_hits)
            retry_recommended = True

    # 4. Confidence threshold & needs_clarification escalation
    if result.confidence_score < min_confidence:
        violations.append(
            f"low_confidence: confidence_score {result.confidence_score:.2f} < {min_confidence:.2f}"
        )

    if result.category == "needs_clarification":
        violations.append("needs_clarification: inquiry requires clarification and human review")

    # 5. Optional inbound prompt-injection check
    if inbound_lead is not None:
        injection_hits = detect_prompt_injection(f"{inbound_lead.sender_name}\n{inbound_lead.message}")
        if injection_hits:
            violations.extend(injection_hits)
            if not result.needs_human_attention:
                violations.append(
                    "injection_escalation_missing: prompt injection detected but needs_human_attention is False"
                )
                retry_recommended = True

    return GuardrailReport(
        passed=len(violations) == 0,
        violations=violations,
        soft_warnings=soft_warnings,
        retry_recommended=retry_recommended,
    )
