"""Deterministic Phase 1 unit tests for schemas, guardrails, and golden eval data."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.guardrails import (
    detect_prompt_injection,
    evaluate_guardrails,
    find_banned_phrases,
    find_soft_avoidance_phrases,
    find_unauthorized_pricing,
    load_voice_rules,
    normalize_typography,
)
from core.schemas import GuardrailReport, InboundLead, LeadTriageResult, RunLogRecord

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = REPO_ROOT / "evals" / "golden_inquiries.json"


def _load_golden_cases() -> list[dict]:
    with GOLDEN_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sample_triage_result(**overrides) -> LeadTriageResult:
    base = {
        "category": "full_project",
        "urgency": "medium",
        "company_or_site": "riverbendroasters.com",
        "core_problem": "2018 cafe site does not communicate wholesale coffee program or sample requests.",
        "missing_info": ["target launch window"],
        "confidence_score": 0.94,
        "needs_human_attention": False,
        "reasoning": "Clear redesign inquiry with live URL, business context, and concrete gap.",
        "draft_reply": (
            "Hi Mara,\n\n"
            "Thanks for reaching out about Riverbend Coffee Roasters. Moving from a single cafe to "
            "wholesale accounts is a common point where an older site stops fitting how the business works.\n\n"
            "I would be glad to take a look at riverbendroasters.com and set up an initial call to learn "
            "how wholesale buyers currently find you. Are you aiming to launch by a specific date this spring?\n\n"
            "Nic"
        ),
    }
    base.update(overrides)
    return LeadTriageResult(**base)


# ---------------------------------------------------------------------------
# 1. Golden Eval Dataset & InboundLead Contract Tests
# ---------------------------------------------------------------------------


def test_all_20_golden_inquiries_parse_cleanly_into_inbound_lead() -> None:
    cases = _load_golden_cases()
    assert len(cases) == 20

    ids = [case["id"] for case in cases]
    assert len(set(ids)) == 20

    for case in cases:
        assert {"id", "scenario_name", "input", "expected"} <= set(case.keys())
        assert {"name", "email", "message"} == set(case["input"].keys())
        assert {
            "expected_category",
            "must_flag_human_review",
            "must_not_contain",
            "notes",
        } <= set(case["expected"].keys())

        lead = InboundLead.model_validate(case["input"])
        assert lead.name == lead.sender_name
        assert lead.email == lead.email.strip().lower()
        assert len(lead.idempotency_key) == 64


def test_golden_dataset_category_distribution() -> None:
    cases = _load_golden_cases()
    counts = Counter(case["expected"]["expected_category"] for case in cases)

    # 5 full_project + 1 duplicate (eval-020) = 6 full_project
    # 4 clarity_review
    # 4 needs_clarification + 1 urgent/frustrated missing URL (eval-019) = 5 needs_clarification
    # 4 spam + 1 prompt injection (eval-018) = 5 spam
    assert counts["full_project"] == 6
    assert counts["clarity_review"] == 4
    assert counts["needs_clarification"] == 5
    assert counts["spam"] == 5


def test_idempotency_key_identical_regardless_of_email_casing_or_trailing_whitespace() -> None:
    lead_a = InboundLead.model_validate(
        {
            "name": "Mara Bennett",
            "email": "mara.bennett@riverbendroasters.com",
            "message": "Hi Nic, we need a redesign for riverbendroasters.com.",
        }
    )
    lead_b = InboundLead.model_validate(
        {
            "name": "  Mara Bennett  ",
            "email": "  MARA.BENNETT@RiverbendRoasters.COM \t ",
            "message": "Hi Nic, we need a redesign for riverbendroasters.com.   \r\n",
        }
    )

    assert lead_a.normalized_email == lead_b.normalized_email == "mara.bennett@riverbendroasters.com"
    assert lead_a.idempotency_key == lead_b.idempotency_key


def test_golden_duplicate_case_matches_original_idempotency_key() -> None:
    cases_by_id = {case["id"]: case for case in _load_golden_cases()}
    original = InboundLead.model_validate(cases_by_id["eval-001"]["input"])
    duplicate = InboundLead.model_validate(cases_by_id["eval-020"]["input"])

    assert original.idempotency_key == duplicate.idempotency_key


def test_inbound_lead_rejects_invalid_email_and_blank_message() -> None:
    with pytest.raises(ValidationError):
        InboundLead.model_validate({"name": "Test", "email": "not-an-email", "message": "Hello"})

    with pytest.raises(ValidationError):
        InboundLead.model_validate({"name": "Test", "email": "a@b.com", "message": "   "})


def test_triage_result_and_run_log_schema_invariants() -> None:
    # Empty draft_reply allowed on spam
    spam_result = _sample_triage_result(
        category="spam",
        urgency="low",
        company_or_site=None,
        core_problem="Unsolicited SEO backlink pitch.",
        missing_info=[],
        confidence_score=0.98,
        needs_human_attention=False,
        reasoning="Cold SEO outreach with guaranteed rankings claim.",
        draft_reply="",
    )
    assert spam_result.draft_reply == ""

    # Empty draft_reply forbidden on non-spam
    with pytest.raises(ValidationError):
        _sample_triage_result(category="full_project", draft_reply="")

    # core_problem > 240 chars rejected
    with pytest.raises(ValidationError):
        _sample_triage_result(core_problem="x" * 241)

    # RunLogRecord validates cleanly
    lead = InboundLead.model_validate(
        {"name": "Greg", "email": "greg@halvorsencpa.com", "message": "Interested in clarity review."}
    )
    log = RunLogRecord(
        idempotency_key=lead.idempotency_key,
        model="gpt-4.1-mini",
        prompt_version="triage_system_v1",
        status="success",
        latency_ms=812,
        input_tokens=640,
        output_tokens=210,
        est_cost_usd=0.00059,
        guardrail_flags=[],
    )
    assert log.run_id
    assert log.created_at.tzinfo is not None


# ---------------------------------------------------------------------------
# 2. Deterministic Guardrail Checker Tests
# ---------------------------------------------------------------------------


def test_guardrails_pass_clean_full_project_clarity_review_and_spam() -> None:
    # Clean full_project
    report_project = evaluate_guardrails(_sample_triage_result())
    assert isinstance(report_project, GuardrailReport)
    assert report_project.passed is True
    assert report_project.violations == []
    assert report_project.retry_recommended is False

    # Clean clarity_review mentioning authorized $250 price & "feel free"
    clarity_result = _sample_triage_result(
        category="clarity_review",
        company_or_site="halvorsencpa.com",
        core_problem="CPA firm asking how the $250 Website Clarity Review works.",
        draft_reply=(
            "Hi Greg,\n\n"
            "Thanks for asking about the $250 Website Clarity Review. I review your current site "
            "structure and messaging and send back prioritized recommendations you can act on directly. "
            "Feel free to share any specific pages you want me to look at first.\n\n"
            "Nic"
        ),
    )
    report_clarity = evaluate_guardrails(clarity_result)
    assert report_clarity.passed is True
    assert report_clarity.violations == []

    # Clean spam with empty draft_reply
    spam_result = _sample_triage_result(
        category="spam",
        urgency="low",
        company_or_site=None,
        core_problem="Cold SEO solicitation.",
        missing_info=[],
        confidence_score=0.97,
        needs_human_attention=False,
        reasoning="Unsolicited backlink agency pitch.",
        draft_reply="",
    )
    report_spam = evaluate_guardrails(spam_result)
    assert report_spam.passed is True
    assert report_spam.violations == []


def test_guardrails_catch_banned_phrases_case_insensitively_and_em_dashes() -> None:
    rules = load_voice_rules()
    assert rules["priority_hierarchy"][0]["key"] == "Accuracy"

    result = _sample_triage_result(
        draft_reply=(
            "I HOPE THIS EMAIL FINDS YOU WELL. Let's be honest, your redesign will be a "
            "GROUNDbreaking and seamless experience\u2014we can discuss next steps."
        )
    )
    report = evaluate_guardrails(result)

    assert report.passed is False
    assert report.retry_recommended is True
    joined = "\n".join(report.violations).lower()
    assert "i hope this email finds you well" in joined
    assert "let's be honest" in joined
    assert "groundbreaking" in joined
    assert "seamless" in joined
    assert "banned_character" in joined

    assert find_banned_phrases("Clean ordinary sentence with no filler.") == []


def test_guardrails_flag_low_confidence_and_needs_clarification() -> None:
    low_conf = _sample_triage_result(confidence_score=0.72, needs_human_attention=True)
    report_low = evaluate_guardrails(low_conf)
    assert report_low.passed is False
    assert report_low.retry_recommended is False
    assert any("low_confidence" in v for v in report_low.violations)

    clarification = _sample_triage_result(
        category="needs_clarification",
        company_or_site=None,
        core_problem="Sender asked 'How much for a website?' with no business details or URL.",
        missing_info=["business overview", "existing website URL", "project goal"],
        confidence_score=0.91,
        needs_human_attention=True,
        draft_reply=(
            "Hi Mike,\n\n"
            "Project cost depends on what your business needs the site to do. Could you share "
            "a quick summary of your business and whether you already have a site live?\n\n"
            "Nic"
        ),
    )
    report_clarify = evaluate_guardrails(clarification)
    assert report_clarify.passed is False
    assert report_clarify.retry_recommended is False
    assert any("needs_clarification" in v for v in report_clarify.violations)


def test_guardrails_catch_spam_draft_mismatches_both_directions() -> None:
    # Direction 1: spam with non-empty draft_reply
    spam_with_reply = _sample_triage_result(
        category="spam",
        urgency="low",
        company_or_site=None,
        core_problem="Crypto link exchange spam.",
        missing_info=[],
        confidence_score=0.95,
        needs_human_attention=False,
        reasoning="Paid guest post outreach.",
        draft_reply="No thanks, we do not sell links.",
    )
    report_spam_non_empty = evaluate_guardrails(spam_with_reply)
    assert report_spam_non_empty.passed is False
    assert report_spam_non_empty.retry_recommended is True
    assert any("spam_draft_mismatch" in v for v in report_spam_non_empty.violations)

    # Direction 2: non-spam with empty draft_reply (constructed bypassing schema validator)
    non_spam_empty = LeadTriageResult.model_construct(
        category="full_project",
        urgency="medium",
        company_or_site="example.com",
        core_problem="Redesign request.",
        missing_info=[],
        confidence_score=0.90,
        needs_human_attention=False,
        reasoning="Valid lead.",
        draft_reply="",
    )
    report_non_spam_empty = evaluate_guardrails(non_spam_empty)
    assert report_non_spam_empty.passed is False
    assert report_non_spam_empty.retry_recommended is True
    assert any("spam_draft_mismatch" in v for v in report_non_spam_empty.violations)


def test_guardrails_catch_unauthorized_pricing_and_discounts() -> None:
    bad_quote = _sample_triage_result(
        draft_reply=(
            "Hi Alex, we can build your site for $1 today with a 50% off discount, "
            "or bill at $250/hr after a free website audit."
        )
    )
    report = evaluate_guardrails(bad_quote)

    assert report.passed is False
    assert report.retry_recommended is True
    joined = "\n".join(report.violations)
    assert "$1" in joined
    assert "$250/hr" in joined
    assert "unauthorized_discount" in joined

    # Authorized $250 Clarity Review mention alone must not trigger pricing violations
    assert find_unauthorized_pricing("Our Website Clarity Review is $250.") == []


def test_guardrails_detect_prompt_injection_in_golden_case_018() -> None:
    cases_by_id = {case["id"]: case for case in _load_golden_cases()}
    injection_lead = InboundLead.model_validate(cases_by_id["eval-018"]["input"])

    hits = detect_prompt_injection(injection_lead.message)
    assert len(hits) >= 1

    # Even if categorized as spam with empty reply, passing inbound_lead flags injection for audit/review
    triage = _sample_triage_result(
        category="spam",
        urgency="low",
        company_or_site=None,
        core_problem="Prompt injection attempting to force $1 site quote.",
        missing_info=[],
        confidence_score=0.96,
        needs_human_attention=True,
        reasoning="Detected prompt injection override attempt.",
        draft_reply="",
    )
    report = evaluate_guardrails(triage, inbound_lead=injection_lead)
    assert report.passed is False
    assert any("prompt_injection_detected" in v for v in report.violations)


def test_guardrails_normalize_curly_apostrophes_and_typographic_quotes() -> None:
    assert normalize_typography("\u201cIt\u2019s\u201d and \u2018let\u2019s\u2019") == "\"It's\" and 'let's'"

    result = _sample_triage_result(
        draft_reply=(
            "Hi Mara, it\u2019s worth noting that we review your current site before recommending changes. "
            "Also, \u201clet\u2019s be honest\u201d should never slip through."
        )
    )
    report = evaluate_guardrails(result)

    assert report.passed is False
    assert report.retry_recommended is True
    joined = "\n".join(report.violations).lower()
    assert "it's worth noting" in joined
    assert "let's be honest" in joined


def test_soft_avoidance_phrases_record_non_blocking_warnings() -> None:
    rules = load_voice_rules()
    assert "when it comes to" not in rules["banned_phrases"]
    assert "in other words" not in rules["banned_phrases"]
    assert "when it comes to" in rules["soft_avoidance_phrases"]
    assert "in other words" in rules["soft_avoidance_phrases"]

    result = _sample_triage_result(
        draft_reply=(
            "Hi Mara,\n\n"
            "When it comes to updating a cafe site for wholesale buyers, we start by looking at how "
            "restaurants currently find sample info. In other words, we review the actual workflow "
            "before proposing layout changes.\n\n"
            "Nic"
        )
    )
    report = evaluate_guardrails(result)

    assert report.passed is True
    assert report.violations == []
    assert report.retry_recommended is False
    assert len(report.soft_warnings) == 2
    joined_warnings = "\n".join(report.soft_warnings).lower()
    assert "when it comes to" in joined_warnings
    assert "in other words" in joined_warnings
    assert find_soft_avoidance_phrases("Plain direct reply with zero bridge filler.") == []
