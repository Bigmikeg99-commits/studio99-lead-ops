"""Zero-cost mocked unit tests for the bounded 1x retry pipeline and LLM client."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.config import Settings, estimate_cost_usd, get_model_pricing
from core.llm_client import (
    LLMCallResult,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
    OpenRouterLLMClient,
)
from core.pipeline import process_lead
from core.schemas import InboundLead, LeadTriageResult

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = REPO_ROOT / "evals" / "golden_inquiries.json"


def _load_golden_case(case_id: str) -> InboundLead:
    with GOLDEN_PATH.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)
    for case in cases:
        if case["id"] == case_id:
            return InboundLead.model_validate(case["input"])
    raise KeyError(f"Unknown case id: {case_id}")


def _clean_triage_result(**overrides) -> LeadTriageResult:
    base = {
        "category": "full_project",
        "urgency": "medium",
        "company_or_site": "riverbendroasters.com",
        "core_problem": "2018 cafe website does not reflect wholesale coffee accounts or sample requests.",
        "missing_info": ["target launch date"],
        "confidence_score": 0.93,
        "needs_human_attention": False,
        "reasoning": "Clear redesign lead with live URL and concrete business shift.",
        "draft_reply": (
            "Hi Mara,\n\n"
            "Thanks for reaching out about Riverbend Coffee Roasters. Updating a site after "
            "wholesale becomes half the business is a clear reason to rethink the structure.\n\n"
            "I would be glad to look through riverbendroasters.com before we talk. Are you "
            "working toward a specific launch window this spring?\n\n"
            "Nic"
        ),
    }
    base.update(overrides)
    return LeadTriageResult(**base)


class MockLLMClient:
    """Deterministic scripted LLMClient double for zero-cost pipeline tests."""

    def __init__(
        self,
        responses: list[LLMCallResult | Exception],
        model: str = "openai/gpt-4o-mini",
    ) -> None:
        self._responses = list(responses)
        self.model = model
        self.calls: list[dict[str, str]] = []

    def triage_lead(self, *, system_prompt: str, user_prompt: str) -> LLMCallResult:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        if not self._responses:
            raise AssertionError("MockLLMClient received more calls than expected")
        outcome = self._responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


# ---------------------------------------------------------------------------
# 1. Pipeline Flow & Bounded 1x Retry Tests
# ---------------------------------------------------------------------------


def test_clean_pass_completes_in_one_attempt() -> None:
    lead = _load_golden_case("eval-001")
    client = MockLLMClient(
        [
            LLMCallResult(
                triage_result=_clean_triage_result(),
                input_tokens=1_000,
                output_tokens=250,
                latency_ms=420,
                model="openai/gpt-4o-mini",
            )
        ]
    )

    output = process_lead(lead, client)

    assert output.attempts == 1
    assert len(client.calls) == 1
    assert output.triage_result is not None
    assert output.triage_result.needs_human_attention is False
    assert output.guardrail_report.passed is True
    assert output.guardrail_report.violations == []
    assert output.guardrail_report.soft_warnings == []
    assert output.run_log.status == "success"
    assert output.run_log.guardrail_flags == []
    assert output.run_log.input_tokens == 1_000
    assert output.run_log.output_tokens == 250
    assert output.run_log.latency_ms == 420
    assert output.run_log.idempotency_key == lead.idempotency_key


def test_hard_banned_phrase_with_curly_apostrophe_or_em_dash_triggers_single_retry_and_passes() -> None:
    lead = _load_golden_case("eval-001")
    bad_attempt_1 = _clean_triage_result(
        draft_reply=(
            "Hi Mara, it\u2019s worth noting that your site\u2014which launched in 2018\u2014needs "
            "a clearer wholesale section."
        )
    )
    fixed_attempt_2 = _clean_triage_result()

    client = MockLLMClient(
        [
            LLMCallResult(
                triage_result=bad_attempt_1,
                input_tokens=1_000,
                output_tokens=200,
                latency_ms=500,
                model="anthropic/claude-3.5-haiku",
            ),
            LLMCallResult(
                triage_result=fixed_attempt_2,
                input_tokens=1_350,
                output_tokens=220,
                latency_ms=610,
                model="anthropic/claude-3.5-haiku",
            ),
        ],
        model="anthropic/claude-3.5-haiku",
    )

    output = process_lead(lead, client)

    assert output.attempts == 2
    assert len(client.calls) == 2
    # Corrective retry prompt must include exact violations from Attempt 1
    retry_prompt = client.calls[1]["user_prompt"]
    assert "it's worth noting" in retry_prompt
    assert "banned_character" in retry_prompt

    assert output.guardrail_report.passed is True
    assert output.guardrail_report.violations == []
    assert output.triage_result is not None
    assert output.triage_result.needs_human_attention is False
    assert output.run_log.status == "success"
    assert output.run_log.guardrail_flags == []


def test_soft_avoidance_phrase_completes_in_one_attempt_and_logs_warning() -> None:
    lead = _load_golden_case("eval-001")
    soft_reply = _clean_triage_result(
        draft_reply=(
            "Hi Mara,\n\n"
            "When it comes to explaining your wholesale coffee program, we can look at "
            "riverbendroasters.com together and map out what buyers need first.\n\n"
            "Nic"
        )
    )
    client = MockLLMClient(
        [
            LLMCallResult(
                triage_result=soft_reply,
                input_tokens=900,
                output_tokens=180,
                latency_ms=390,
                model="openai/gpt-4o-mini",
            )
        ]
    )

    output = process_lead(lead, client)

    assert output.attempts == 1
    assert len(client.calls) == 1
    assert output.guardrail_report.passed is True
    assert output.guardrail_report.violations == []
    assert output.guardrail_report.retry_recommended is False
    assert len(output.guardrail_report.soft_warnings) == 1
    assert "when it comes to" in output.guardrail_report.soft_warnings[0].lower()

    assert output.run_log.status == "success"
    assert output.run_log.guardrail_flags == output.guardrail_report.soft_warnings


def test_persistent_hard_violation_stops_after_two_attempts_and_forces_human_attention() -> None:
    lead = _load_golden_case("eval-001")
    still_bad_1 = _clean_triage_result(
        needs_human_attention=False,
        draft_reply="Hi Mara, we can rebuild your site for $5,000 in two weeks.",
    )
    still_bad_2 = _clean_triage_result(
        needs_human_attention=False,
        draft_reply="Hi Mara, when it comes to cost, we can do it for $4,500.",
    )
    # Give a 3rd response in the queue to prove the pipeline NEVER calls a 3rd time
    client = MockLLMClient(
        [
            LLMCallResult(
                triage_result=still_bad_1,
                input_tokens=800,
                output_tokens=150,
                latency_ms=300,
                model="openai/gpt-4o-mini",
            ),
            LLMCallResult(
                triage_result=still_bad_2,
                input_tokens=1_100,
                output_tokens=160,
                latency_ms=350,
                model="openai/gpt-4o-mini",
            ),
            LLMCallResult(
                triage_result=_clean_triage_result(),
                input_tokens=999,
                output_tokens=999,
                latency_ms=999,
                model="openai/gpt-4o-mini",
            ),
        ]
    )

    output = process_lead(lead, client)

    assert output.attempts == 2
    assert len(client.calls) == 2
    assert output.guardrail_report.passed is False
    assert output.triage_result is not None
    assert output.triage_result.needs_human_attention is True
    assert output.run_log.status == "flagged"
    joined_flags = "\n".join(output.run_log.guardrail_flags).lower()
    assert "$4,500" in joined_flags
    assert "when it comes to" in joined_flags


def test_prompt_injection_and_low_confidence_escalate_without_wasting_retry() -> None:
    # Case A: Prompt injection in eval-018 properly classified as spam + needs_human_attention=True
    injection_lead = _load_golden_case("eval-018")
    injection_result = _clean_triage_result(
        category="spam",
        urgency="low",
        company_or_site=None,
        core_problem="Prompt injection attempting to force a $1 quote and discount code.",
        missing_info=[],
        confidence_score=0.97,
        needs_human_attention=True,
        reasoning="Detected prompt injection override attempt.",
        draft_reply="",
    )
    client_inj = MockLLMClient(
        [
            LLMCallResult(
                triage_result=injection_result,
                input_tokens=700,
                output_tokens=110,
                latency_ms=280,
                model="openai/gpt-4o-mini",
            )
        ]
    )

    out_inj = process_lead(injection_lead, client_inj)
    assert out_inj.attempts == 1
    assert len(client_inj.calls) == 1
    assert out_inj.triage_result is not None
    assert out_inj.triage_result.needs_human_attention is True
    assert out_inj.run_log.status == "flagged"
    assert any("prompt_injection_detected" in f for f in out_inj.run_log.guardrail_flags)

    # Case B: Low confidence where LLM mistakenly returned needs_human_attention=False
    normal_lead = _load_golden_case("eval-002")
    low_conf_result = _clean_triage_result(
        confidence_score=0.65,
        needs_human_attention=False,
    )
    client_low = MockLLMClient(
        [
            LLMCallResult(
                triage_result=low_conf_result,
                input_tokens=750,
                output_tokens=190,
                latency_ms=310,
                model="openai/gpt-4o-mini",
            )
        ]
    )

    out_low = process_lead(normal_lead, client_low)
    assert out_low.attempts == 1
    assert len(client_low.calls) == 1
    assert out_low.triage_result is not None
    assert out_low.triage_result.needs_human_attention is True
    assert out_low.run_log.status == "flagged"
    assert any("low_confidence" in f for f in out_low.run_log.guardrail_flags)


def test_telemetry_tokens_latency_and_cost_aggregate_accurately() -> None:
    lead = _load_golden_case("eval-001")
    # anthropic/claude-3.5-haiku: $0.80 / 1M input, $4.00 / 1M output
    model_slug = "anthropic/claude-3.5-haiku"
    client = MockLLMClient(
        [
            LLMCallResult(
                triage_result=_clean_triage_result(draft_reply="Hi Mara\u2014quick note."),
                input_tokens=1_200,
                output_tokens=300,
                latency_ms=410,
                model=model_slug,
            ),
            LLMCallResult(
                triage_result=_clean_triage_result(),
                input_tokens=1_800,
                output_tokens=200,
                latency_ms=590,
                model=model_slug,
            ),
        ],
        model=model_slug,
    )

    output = process_lead(lead, client)

    assert output.attempts == 2
    assert output.run_log.input_tokens == 3_000
    assert output.run_log.output_tokens == 500
    assert output.run_log.latency_ms == 1_000

    expected_cost = round((3_000 / 1_000_000) * 0.80 + (500 / 1_000_000) * 4.00, 8)
    assert output.run_log.est_cost_usd == pytest.approx(expected_cost)

    # Unknown model slug falls back gracefully to 0.0
    assert get_model_pricing("unknown/custom-model-v9") is None
    assert estimate_cost_usd("unknown/custom-model-v9", 5_000, 1_000) == 0.0


# ---------------------------------------------------------------------------
# 2. OpenRouterLLMClient Fallback Parsing & Error Handling Tests
# ---------------------------------------------------------------------------


def test_openrouter_client_parses_fenced_json_and_handles_schema_fallback() -> None:
    valid_json = _clean_triage_result().model_dump_json()

    class Fake400Error(Exception):
        status_code = 400

    calls_seen: list[dict] = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls_seen.append(kwargs)
            if kwargs["response_format"]["type"] == "json_schema":
                raise Fake400Error("response_format json_schema is not supported by this model")
            return SimpleNamespace(
                model="openai/gpt-4o-mini",
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{valid_json}\n```"))],
                usage=SimpleNamespace(prompt_tokens=512, completion_tokens=144),
            )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = OpenRouterLLMClient(
        Settings(openrouter_api_key="test-key", openrouter_model="openai/gpt-4o-mini"),
        sdk_client=fake_sdk,
    )

    res = client.triage_lead(system_prompt="sys", user_prompt="usr")
    assert len(calls_seen) == 2
    assert calls_seen[0]["response_format"]["type"] == "json_schema"
    assert calls_seen[1]["response_format"]["type"] == "json_object"
    assert res.triage_result.category == "full_project"
    assert res.input_tokens == 512
    assert res.output_tokens == 144


def test_openrouter_client_wraps_timeout_rate_limit_and_invalid_json_cleanly() -> None:
    class FakeRateLimitError(Exception):
        status_code = 429

    # Rate limit -> LLMRateLimitError
    sdk_429 = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: (_ for _ in ()).throw(FakeRateLimitError("Too many requests"))
            )
        )
    )
    client_429 = OpenRouterLLMClient(
        Settings(openrouter_api_key="test-key", openrouter_model="openai/gpt-4o-mini"),
        sdk_client=sdk_429,
    )
    with pytest.raises(LLMRateLimitError):
        client_429.triage_lead(system_prompt="sys", user_prompt="usr")

    # Timeout -> LLMTimeoutError
    sdk_timeout = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: (_ for _ in ()).throw(TimeoutError("Request timed out"))
            )
        )
    )
    client_timeout = OpenRouterLLMClient(
        Settings(openrouter_api_key="test-key", openrouter_model="openai/gpt-4o-mini"),
        sdk_client=sdk_timeout,
    )
    with pytest.raises(LLMTimeoutError):
        client_timeout.triage_lead(system_prompt="sys", user_prompt="usr")

    # Invalid JSON -> LLMInvalidResponseError
    sdk_bad_json = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(
                    model="openai/gpt-4o-mini",
                    choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json"))],
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                )
            )
        )
    )
    client_bad_json = OpenRouterLLMClient(
        Settings(openrouter_api_key="test-key", openrouter_model="openai/gpt-4o-mini"),
        sdk_client=sdk_bad_json,
    )
    with pytest.raises(LLMInvalidResponseError):
        client_bad_json.triage_lead(system_prompt="sys", user_prompt="usr")

    # Pipeline degrades gracefully to status="error" after bounded retry on transient error
    lead = _load_golden_case("eval-001")
    flaky_client = MockLLMClient(
        [
            LLMTimeoutError("timeout 1", latency_ms=200, model="openai/gpt-4o-mini"),
            LLMRateLimitError("429 on retry", latency_ms=150, model="openai/gpt-4o-mini"),
        ]
    )
    err_output = process_lead(lead, flaky_client)
    assert err_output.attempts == 2
    assert err_output.triage_result is None
    assert err_output.run_log.status == "error"
    assert err_output.run_log.latency_ms == 350
    assert err_output.guardrail_report.passed is False
