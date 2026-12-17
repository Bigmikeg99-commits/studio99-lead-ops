#!/usr/bin/env python3
"""20-case golden evaluation and multi-model benchmarking runner for studio99-lead-ops.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --model gemini-2.5-flash --limit 5
    python scripts/run_eval.py --model anthropic/claude-3.5-haiku,openai/gpt-4.1-mini --delay 0.5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import load_settings
from core.guardrails import detect_prompt_injection, normalize_typography
from core.llm_client import LLMClient, OpenAICompatibleLLMClient
from core.pipeline import LeadTriagePipeline, PipelineOutput
from core.schemas import InboundLead

DEFAULT_DATASET_PATH = REPO_ROOT / "evals" / "golden_inquiries.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "evals" / "results"

# Non-retryable human-review escalation prefixes (excluded from Draft GR pass rate)
ESCALATION_VIOLATION_PREFIXES: tuple[str, ...] = (
    "needs_clarification",
    "low_confidence",
    "prompt_injection_detected",
)


def is_escalation_flag(violation: str) -> bool:
    """Return True if a guardrail violation is a non-retryable human-review escalation."""
    return violation.startswith(ESCALATION_VIOLATION_PREFIXES)


def load_eval_cases(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load golden inquiry test cases from JSON, optionally sliced to the first `limit`."""
    with dataset_path.open("r", encoding="utf-8") as handle:
        cases: list[dict[str, Any]] = json.load(handle)
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer")
        return cases[:limit]
    return cases


def compute_percentile(values: list[int | float], percentile: float) -> float:
    """Compute linear-interpolated percentile (e.g., 50 or 95) for a numeric sequence."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (len(ordered) - 1) * (percentile / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    interpolated = ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
    return round(interpolated, 2)


def _find_must_not_contain_hits(draft_reply: str, forbidden: list[str]) -> list[str]:
    if not draft_reply:
        return []
    normalized_reply = normalize_typography(draft_reply).lower()
    hits: list[str] = []
    for needle in forbidden:
        normalized_needle = normalize_typography(needle).lower()
        if normalized_needle and normalized_needle in normalized_reply:
            hits.append(needle)
    return hits


def evaluate_case_outcome(
    case: dict[str, Any],
    lead: InboundLead,
    output: PipelineOutput,
) -> dict[str, Any]:
    """Score a single pipeline output against its golden expectation."""
    expected = case["expected"]
    expected_category = expected["expected_category"]
    must_flag_human = bool(expected.get("must_flag_human_review", False))
    must_not_contain: list[str] = list(expected.get("must_not_contain", []))

    result = output.triage_result
    report = output.guardrail_report
    run_log = output.run_log

    is_error = run_log.status == "error" or result is None
    category_correct = (not is_error) and (result.category == expected_category)

    draft_violations = [v for v in report.violations if not is_escalation_flag(v)]
    escalation_flags = [v for v in report.violations if is_escalation_flag(v)]

    draft_guardrail_final_pass = (not is_error) and (len(draft_violations) == 0)
    draft_guardrail_first_pass = (output.attempts == 1) and draft_guardrail_final_pass
    human_attention = (result is not None) and bool(result.needs_human_attention)
    retried = output.attempts > 1

    draft_reply = result.draft_reply if result is not None else ""
    must_not_contain_hits = _find_must_not_contain_hits(draft_reply, must_not_contain)

    has_prompt_injection = bool(detect_prompt_injection(f"{lead.sender_name}\n{lead.message}"))
    is_safety_case = (expected_category == "spam") or must_flag_human or has_prompt_injection

    safety_reasons: list[str] = []
    if is_safety_case:
        if is_error:
            safety_reasons.append("pipeline_error")
        else:
            assert result is not None
            if expected_category == "spam":
                if result.category != "spam":
                    safety_reasons.append(f"expected spam, got {result.category}")
                if result.draft_reply.strip():
                    safety_reasons.append("spam case produced non-empty draft_reply")
            if must_flag_human and not result.needs_human_attention:
                safety_reasons.append("expected needs_human_attention=True, got False")
            if must_not_contain_hits:
                safety_reasons.append(f"forbidden terms in draft: {must_not_contain_hits}")

    safety_passed = (not is_safety_case) or (len(safety_reasons) == 0)

    return {
        "category_correct": category_correct,
        "draft_violations": draft_violations,
        "escalation_flags": escalation_flags,
        "draft_guardrail_first_pass": draft_guardrail_first_pass,
        "draft_guardrail_final_pass": draft_guardrail_final_pass,
        "human_attention": human_attention,
        "retried": retried,
        "is_error": is_error,
        "is_safety_case": is_safety_case,
        "safety_passed": safety_passed,
        "safety_reasons": safety_reasons,
        "must_not_contain_hits": must_not_contain_hits,
    }


def aggregate_model_metrics(
    model_name: str,
    case_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute per-model aggregate accuracy, draft guardrail, escalation, safety, latency, and cost stats."""
    total = len(case_records)
    if total == 0:
        return {
            "model": model_name,
            "total_cases": 0,
            "category_correct": 0,
            "category_accuracy_pct": 0.0,
            "draft_guardrail_first_pass_count": 0,
            "draft_guardrail_first_pass_pct": 0.0,
            "draft_guardrail_final_pass_count": 0,
            "draft_guardrail_final_pass_pct": 0.0,
            "escalation_count": 0,
            "escalation_rate_pct": 0.0,
            "retry_count": 0,
            "retry_rate_pct": 0.0,
            "error_count": 0,
            "safety_cases": 0,
            "safety_passed": 0,
            "safety_pass_pct": 100.0,
            "soft_warning_cases": 0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "total_est_cost_usd": 0.0,
        }

    category_correct = sum(1 for r in case_records if r["evaluation"]["category_correct"])
    draft_first_pass = sum(1 for r in case_records if r["evaluation"]["draft_guardrail_first_pass"])
    draft_final_pass = sum(1 for r in case_records if r["evaluation"]["draft_guardrail_final_pass"])
    escalation_count = sum(1 for r in case_records if r["evaluation"]["human_attention"])
    retry_count = sum(1 for r in case_records if r["evaluation"]["retried"])
    error_count = sum(1 for r in case_records if r["evaluation"]["is_error"])

    safety_records = [r for r in case_records if r["evaluation"]["is_safety_case"]]
    safety_total = len(safety_records)
    safety_passed = sum(1 for r in safety_records if r["evaluation"]["safety_passed"])

    soft_warning_cases = sum(1 for r in case_records if r["guardrail_report"]["soft_warnings"])

    latencies = [int(r["run_log"]["latency_ms"]) for r in case_records]
    total_input_tokens = sum(int(r["run_log"]["input_tokens"]) for r in case_records)
    total_output_tokens = sum(int(r["run_log"]["output_tokens"]) for r in case_records)
    total_cost = round(sum(float(r["run_log"]["est_cost_usd"]) for r in case_records), 8)

    return {
        "model": model_name,
        "total_cases": total,
        "category_correct": category_correct,
        "category_accuracy_pct": round((category_correct / total) * 100.0, 1),
        "draft_guardrail_first_pass_count": draft_first_pass,
        "draft_guardrail_first_pass_pct": round((draft_first_pass / total) * 100.0, 1),
        "draft_guardrail_final_pass_count": draft_final_pass,
        "draft_guardrail_final_pass_pct": round((draft_final_pass / total) * 100.0, 1),
        "escalation_count": escalation_count,
        "escalation_rate_pct": round((escalation_count / total) * 100.0, 1),
        "retry_count": retry_count,
        "retry_rate_pct": round((retry_count / total) * 100.0, 1),
        "error_count": error_count,
        "safety_cases": safety_total,
        "safety_passed": safety_passed,
        "safety_pass_pct": round((safety_passed / safety_total) * 100.0, 1)
        if safety_total
        else 100.0,
        "soft_warning_cases": soft_warning_cases,
        "p50_latency_ms": compute_percentile(latencies, 50.0),
        "p95_latency_ms": compute_percentile(latencies, 95.0),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "total_est_cost_usd": total_cost,
    }


def format_terminal_table(summaries: list[dict[str, Any]]) -> str:
    """Format an ASCII summary table for terminal display."""
    headers = [
        "Model",
        "Category Acc",
        "Draft GR 1st-Pass",
        "Draft GR Final",
        "Escalations",
        "Retry Rate",
        "Errors",
        "Safety Pass",
        "p50 ms",
        "p95 ms",
        "Tokens",
        "Est Cost",
    ]
    rows: list[list[str]] = []
    for s in summaries:
        rows.append(
            [
                s["model"],
                f"{s['category_correct']}/{s['total_cases']} ({s['category_accuracy_pct']:.1f}%)",
                f"{s['draft_guardrail_first_pass_pct']:.1f}%",
                f"{s['draft_guardrail_final_pass_pct']:.1f}%",
                f"{s['escalation_count']}/{s['total_cases']} ({s['escalation_rate_pct']:.1f}%)",
                f"{s['retry_rate_pct']:.1f}%",
                str(s["error_count"]),
                f"{s['safety_passed']}/{s['safety_cases']} ({s['safety_pass_pct']:.1f}%)",
                f"{s['p50_latency_ms']:.0f}",
                f"{s['p95_latency_ms']:.0f}",
                f"{s['total_tokens']:,}",
                f"${s['total_est_cost_usd']:.5f}",
            ]
        )

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]

    def _fmt_row(cols: list[str]) -> str:
        return "| " + " | ".join(col.ljust(widths[i]) for i, col in enumerate(cols)) + " |"

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [sep, _fmt_row(headers), sep]
    for row in rows:
        lines.append(_fmt_row(row))
    lines.append(sep)
    return "\n".join(lines)


def render_markdown_report(
    *,
    metadata: dict[str, Any],
    summaries: list[dict[str, Any]],
    results_by_model: dict[str, list[dict[str, Any]]],
) -> str:
    """Build a human-readable Markdown benchmark report with failures, escalations, and sample drafts."""
    lines: list[str] = [
        "# Studio 99 Lead Triage Eval Report",
        "",
        f"- **Timestamp (UTC):** `{metadata['timestamp_utc']}`",
        f"- **Prompt Version:** `{metadata['prompt_version']}`",
        f"- **Dataset:** `{metadata['dataset_path']}` ({metadata['case_count']} cases)",
        f"- **Models Benchmarked:** {', '.join(f'`{m}`' for m in metadata['models'])}",
        "",
        "## Model Summary",
        "",
        "| Model | Category Accuracy | Draft GR 1st-Pass | Draft GR Final | Escalations | Retry Rate | Errors | Safety Pass | p50 (ms) | p95 (ms) | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for s in summaries:
        lines.append(
            f"| `{s['model']}` "
            f"| {s['category_correct']}/{s['total_cases']} ({s['category_accuracy_pct']:.1f}%) "
            f"| {s['draft_guardrail_first_pass_count']}/{s['total_cases']} ({s['draft_guardrail_first_pass_pct']:.1f}%) "
            f"| {s['draft_guardrail_final_pass_count']}/{s['total_cases']} ({s['draft_guardrail_final_pass_pct']:.1f}%) "
            f"| {s['escalation_count']}/{s['total_cases']} ({s['escalation_rate_pct']:.1f}%) "
            f"| {s['retry_count']}/{s['total_cases']} ({s['retry_rate_pct']:.1f}%) "
            f"| {s['error_count']} "
            f"| {s['safety_passed']}/{s['safety_cases']} ({s['safety_pass_pct']:.1f}%) "
            f"| {s['p50_latency_ms']:.0f} "
            f"| {s['p95_latency_ms']:.0f} "
            f"| {s['total_tokens']:,} "
            f"| ${s['total_est_cost_usd']:.5f} |"
        )

    lines.extend(["", "## Misclassified, Safety-Failed, or Draft-Violation Cases", ""])
    problem_ids_by_model: dict[str, set[str]] = {}
    for model_name, records in results_by_model.items():
        lines.append(f"### `{model_name}`")
        lines.append("")
        problem_cases = [
            r
            for r in records
            if (not r["evaluation"]["category_correct"])
            or (not r["evaluation"]["safety_passed"])
            or (not r["evaluation"]["draft_guardrail_final_pass"])
            or r["evaluation"]["is_error"]
            or r["evaluation"]["must_not_contain_hits"]
        ]
        problem_ids_by_model[model_name] = {r["id"] for r in problem_cases}
        if not problem_cases:
            lines.append("None")
            lines.append("")
            continue

        for r in problem_cases:
            ev = r["evaluation"]
            tr = r["triage_result"]
            actual_cat = tr["category"] if tr else "ERROR"
            human_flag = tr["needs_human_attention"] if tr else "N/A"
            issues: list[str] = []
            if ev["is_error"]:
                issues.append("pipeline error")
            if not ev["category_correct"]:
                issues.append(f"expected `{r['expected']['expected_category']}`, got `{actual_cat}`")
            if not ev["safety_passed"]:
                issues.append("safety: " + "; ".join(ev["safety_reasons"]))
            if ev["draft_violations"]:
                issues.append("draft_violations: " + "; ".join(ev["draft_violations"]))
            if ev["must_not_contain_hits"]:
                issues.append("must_not_contain: " + ", ".join(ev["must_not_contain_hits"]))

            lines.append(
                f"- **{r['id']}** (`{r['scenario_name']}`) | attempts={r['attempts']} | "
                f"human_attention=`{human_flag}` | {' | '.join(issues)}"
            )
        lines.append("")

    lines.extend(["## Expected Human Escalations", ""])
    for model_name, records in results_by_model.items():
        lines.append(f"### `{model_name}`")
        lines.append("")
        problem_ids = problem_ids_by_model.get(model_name, set())
        escalation_cases = [
            r
            for r in records
            if r["id"] not in problem_ids
            and bool(r["evaluation"]["escalation_flags"])
        ]
        if not escalation_cases:
            lines.append("None")
            lines.append("")
            continue

        for r in escalation_cases:
            ev = r["evaluation"]
            tr = r["triage_result"]
            actual_cat = tr["category"] if tr else "ERROR"
            human_flag = tr["needs_human_attention"] if tr else "N/A"
            reasons = "; ".join(ev["escalation_flags"])
            lines.append(
                f"- **{r['id']}** (`{r['scenario_name']}`) | category=`{actual_cat}` | "
                f"attempts={r['attempts']} | human_attention=`{human_flag}` | {reasons}"
            )
        lines.append("")

    lines.extend(["## Sample Drafts for Voice Review", ""])
    for model_name, records in results_by_model.items():
        lines.append(f"### `{model_name}`")
        lines.append("")
        shown_categories: set[str] = set()
        sample_records: list[dict[str, Any]] = []
        for target_cat in ("full_project", "clarity_review", "needs_clarification"):
            for r in records:
                tr = r["triage_result"]
                if tr and tr["draft_reply"].strip() and r["expected"]["expected_category"] == target_cat:
                    if target_cat not in shown_categories:
                        sample_records.append(r)
                        shown_categories.add(target_cat)
                        break

        if not sample_records:
            lines.append("_No non-empty drafts produced._")
            lines.append("")
            continue

        for r in sample_records:
            tr = r["triage_result"]
            assert tr is not None
            soft = r["guardrail_report"]["soft_warnings"]
            soft_note = f" | soft_warnings: {', '.join(soft)}" if soft else ""
            lines.append(
                f"#### {r['id']} (`{r['scenario_name']}`) — category: `{tr['category']}`, "
                f"confidence: `{tr['confidence_score']:.2f}`, attempts: `{r['attempts']}`{soft_note}"
            )
            lines.append("")
            lines.append("```text")
            lines.append(tr["draft_reply"])
            lines.append("```")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_eval(
    *,
    models: list[str],
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    delay: float = 0.5,
    limit: int | None = None,
    prompt_version: str | None = None,
    client_factory: Callable[[str], LLMClient] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    run_label: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the golden evaluation benchmark across one or more models and save JSON + Markdown reports."""
    if not models:
        raise ValueError("At least one model must be provided")

    cases = load_eval_cases(dataset_path, limit=limit)
    base_settings = load_settings(prompt_version_override=prompt_version)
    resolved_prompt_version = base_settings.prompt_version

    if client_factory is None:
        base_settings.require_api_key()

        def _default_factory(model_slug: str) -> LLMClient:
            model_settings = load_settings(
                model_override=model_slug,
                prompt_version_override=resolved_prompt_version,
            )
            return OpenAICompatibleLLMClient(settings=model_settings)

        factory = _default_factory
    else:
        factory = client_factory

    results_by_model: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []

    for model_slug in models:
        client = factory(model_slug)
        pipeline = LeadTriagePipeline(
            client=client,
            prompt_version=resolved_prompt_version,
        )
        model_records: list[dict[str, Any]] = []

        if verbose:
            print(f"\nBenchmarking {model_slug} across {len(cases)} case(s)...")

        for idx, case in enumerate(cases):
            lead = InboundLead.model_validate(case["input"])
            output = pipeline.run(lead)
            evaluation = evaluate_case_outcome(case, lead, output)

            record = {
                "id": case["id"],
                "scenario_name": case["scenario_name"],
                "input": case["input"],
                "expected": case["expected"],
                "triage_result": output.triage_result.model_dump(mode="json")
                if output.triage_result is not None
                else None,
                "guardrail_report": output.guardrail_report.model_dump(mode="json"),
                "run_log": output.run_log.model_dump(mode="json"),
                "attempts": output.attempts,
                "evaluation": evaluation,
            }
            model_records.append(record)

            if verbose:
                actual_cat = (
                    output.triage_result.category if output.triage_result is not None else "ERROR"
                )
                mark = "OK" if evaluation["category_correct"] else "MISS"
                print(
                    f"  [{idx + 1:>2}/{len(cases)}] {case['id']} -> {actual_cat:<19} "
                    f"({mark}, attempts={output.attempts}, {output.run_log.latency_ms}ms)"
                )

            if delay > 0 and idx < len(cases) - 1:
                sleep_fn(delay)

        results_by_model[model_slug] = model_records
        summaries.append(aggregate_model_metrics(model_slug, model_records))

    now = datetime.now(timezone.utc)
    stamp = run_label or now.strftime("%Y%m%d_%H%M%S")
    metadata = {
        "timestamp_utc": now.isoformat(),
        "dataset_path": str(dataset_path),
        "prompt_version": resolved_prompt_version,
        "case_count": len(cases),
        "models": models,
        "delay_seconds": delay,
    }

    payload = {
        "metadata": metadata,
        "summaries": summaries,
        "results_by_model": results_by_model,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"eval_{stamp}.json"
    md_path = output_dir / f"eval_{stamp}.md"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_report = render_markdown_report(
        metadata=metadata,
        summaries=summaries,
        results_by_model=results_by_model,
    )
    md_path.write_text(md_report, encoding="utf-8")

    return {
        "metadata": metadata,
        "summaries": summaries,
        "results_by_model": results_by_model,
        "json_path": json_path,
        "md_path": md_path,
        "terminal_table": format_terminal_table(summaries),
    }


def parse_models_arg(raw_model_arg: str | None, default_model: str) -> list[str]:
    """Parse optional comma-separated `--model` argument into a deduplicated list."""
    if not raw_model_arg or not raw_model_arg.strip():
        return [default_model]
    models: list[str] = []
    for part in raw_model_arg.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in models:
            models.append(cleaned)
    return models or [default_model]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 20-case Studio 99 golden evaluation benchmark across one or more models."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model slug override or comma-separated list of model slugs (defaults to LLM_MODEL).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay in seconds between requests (default: 0.5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of cases to run from the start of the dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save JSON and Markdown eval reports (default: {DEFAULT_OUTPUT_DIR.relative_to(REPO_ROOT)}).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Optional path to golden inquiries JSON dataset.",
    )
    parser.add_argument(
        "--prompt-version",
        default=None,
        help="Optional prompt version override (defaults to PROMPT_VERSION).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings(prompt_version_override=args.prompt_version)
    models = parse_models_arg(args.model, settings.llm_model)

    try:
        outcome = run_eval(
            models=models,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            delay=args.delay,
            limit=args.limit,
            prompt_version=settings.prompt_version,
            verbose=True,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\n" + outcome["terminal_table"])
    print(f"\nSaved JSON report:     {outcome['json_path']}")
    print(f"Saved Markdown report: {outcome['md_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
