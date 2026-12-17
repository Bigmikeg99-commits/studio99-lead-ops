#!/usr/bin/env python3
"""Manual CLI smoke test for running a single golden inquiry live via any configured LLM endpoint.

Usage:
    python scripts/smoke_test.py --case eval-001
    python scripts/smoke_test.py --case eval-006 --model openai/gpt-4.1-mini
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import load_settings
from core.llm_client import OpenAICompatibleLLMClient
from core.pipeline import LeadTriagePipeline
from core.schemas import InboundLead

GOLDEN_PATH = REPO_ROOT / "evals" / "golden_inquiries.json"


def _load_case(case_id: str) -> dict:
    with GOLDEN_PATH.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)
    for case in cases:
        if case["id"] == case_id:
            return case
    valid_ids = ", ".join(case["id"] for case in cases)
    raise KeyError(f"Case {case_id!r} not found in {GOLDEN_PATH}. Available: {valid_ids}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a single golden Studio 99 inquiry live through the Phase 2 triage pipeline."
    )
    parser.add_argument(
        "--case",
        default="eval-001",
        help="Golden inquiry ID from evals/golden_inquiries.json (default: eval-001).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model slug override (overrides LLM_MODEL / OPENROUTER_MODEL).",
    )
    parser.add_argument(
        "--prompt-version",
        default=None,
        help="Optional prompt version override (overrides PROMPT_VERSION).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        case = _load_case(args.case)
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    settings = load_settings(
        model_override=args.model,
        prompt_version_override=args.prompt_version,
    )
    try:
        settings.require_api_key()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    lead = InboundLead.model_validate(case["input"])
    client = OpenAICompatibleLLMClient(settings=settings)
    pipeline = LeadTriagePipeline(client=client, prompt_version=settings.prompt_version)

    print(f"Running {case['id']} ({case['scenario_name']}) via {client.model} ...")
    output = pipeline.run(lead)

    log = output.run_log
    report = output.guardrail_report
    result = output.triage_result

    print("\n" + "=" * 72)
    print(f"Case:            {case['id']} ({case['scenario_name']})")
    print(f"Expected Cat:    {case['expected']['expected_category']}")
    print(f"Model:           {log.model}")
    print(f"Prompt Version:  {log.prompt_version}")
    print(f"Run Status:      {log.status.upper()}  (attempts: {output.attempts})")
    print(f"Idempotency Key: {log.idempotency_key[:16]}...")

    if result is not None:
        print("-" * 72)
        print(f"Category:        {result.category}")
        print(f"Urgency:         {result.urgency}")
        print(f"Confidence:      {result.confidence_score:.2f}")
        print(f"Human Attention: {result.needs_human_attention}")
        print(f"Company / Site:  {result.company_or_site or '(none)'}")
        print(f"Core Problem:    {result.core_problem}")
        if result.missing_info:
            print(f"Missing Info:    {', '.join(result.missing_info)}")
        print(f"Reasoning:       {result.reasoning}")

    print("-" * 72)
    print(f"Guardrails:      {'PASSED' if report.passed else 'FAILED'}")
    if report.violations:
        print("Violations:")
        for v in report.violations:
            print(f"  - {v}")
    if report.soft_warnings:
        print("Soft Warnings (non-blocking):")
        for w in report.soft_warnings:
            print(f"  - {w}")

    print("-" * 72)
    print("Draft Reply:")
    if result is None:
        print("  (none - pipeline error)")
    elif not result.draft_reply:
        print("  (empty - spam)")
    else:
        print(result.draft_reply)

    print("-" * 72)
    total_tokens = log.input_tokens + log.output_tokens
    print(
        f"Telemetry:       latency={log.latency_ms}ms | "
        f"tokens={total_tokens} (in={log.input_tokens}, out={log.output_tokens}) | "
        f"est_cost=${log.est_cost_usd:.6f}"
    )
    print("=" * 72)

    return 0 if log.status != "error" else 2


if __name__ == "__main__":
    raise SystemExit(main())
