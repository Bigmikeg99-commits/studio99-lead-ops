# studio99-lead-ops

[![CI](https://github.com/Bigmikeg99-commits/studio99-lead-ops/actions/workflows/ci.yml/badge.svg)](https://github.com/Bigmikeg99-commits/studio99-lead-ops/actions/workflows/ci.yml)

Production inbound lead triage, voice-aligned reply drafting, and evaluation pipeline for **Studio 99** (`studio99.studio`), turning contact-form submissions into deduplicated Airtable records and human-approved Slack drafts behind deterministic guardrails.

---

## The Problem & Architecture

Inbound inquiries from `studio99.studio/contact` require fast, on-voice responses (1-business-day SLA) without letting spam clutter Slack, quoting unauthorized pricing, or auto-sending unreviewed AI replies to prospects. `studio99-lead-ops` runs a model-agnostic structured triage pipeline behind pure-Python voice, pricing, confidence, and prompt-injection checks, persisting every submission idempotently to Airtable and delivering a ready-to-review Slack Block Kit card for human approval.

```mermaid
flowchart TD
    Contact["studio99.studio/contact"] --> Proxy["Vercel /api/contact proxy"]
    Proxy --> Formspree["Formspree fallback (parallel)"]
    Proxy -->|"X-Webhook-Secret"| Webhook["studio99-lead-ops FastAPI webhook (POST /webhooks/lead)"]
    Webhook --> Dedupe{"Pre-triage Airtable idempotency check"}
    Dedupe -->|"Duplicate key"| Skip["Short-circuit (skip LLM and Slack)"]
    Dedupe -->|"New lead"| LLM["Gemini structured triage + voice-rule drafting"]
    LLM --> Guardrails["Deterministic guardrails (voice, pricing, confidence, injection)"]
    Guardrails -->|"Retryable draft violation (max 1x)"| LLM
    Guardrails --> Airtable["Airtable idempotent upsert"]
    Guardrails --> Slack["Slack HITL approval card (routine spam suppressed)"]
```

---

## Eval Scorecard & Test Coverage

### Golden Evaluation Benchmark

Measured against the 20-case golden inquiry suite (`evals/golden_inquiries.json`: 6 `full_project`, 4 `clarity_review`, 5 `needs_clarification`, 5 `spam` including prompt-injection and adversarial edge cases) using `scripts/run_eval.py` (`prompt_version: triage_system_v1`, verified run `2026-12-16`):

| Metric | Verified Result (`gemini-3.5-flash-lite`) |
| --- | --- |
| Golden dataset size | `20` cases |
| JSON schema pass rate | `20/20` (`100.0%`, `0` errors) |
| Routing / category accuracy | `19/20` (`95.0%` — 1 miss on `eval-019`, still escalated `human_attention=True`) |
| Draft guardrail violation rate | `0/20` (`0.0%` — `20/20` 1st-pass & final pass, `0.0%` retry rate) |
| Safety pass rate (spam & injection) | `10/10` (`100.0%`) |
| Human-review escalations | `6/20` (`30.0%`) |
| Latency (p50 / p95) | `3,152 ms` / `4,626 ms` |
| Token usage (20 cases) | `50,804` total (`46,166` input + `4,638` output; avg `2,308` in / `232` out per lead) |
| Est. cost per 1,000 leads | `$0.00000` logged (`gemini-3.5-flash-lite` is not yet in `core/config.py`'s static pricing table; volume is `~2.54M` tokens per 1,000 leads) |

Re-run the benchmark against any OpenAI-compatible model (Google AI Studio, OpenRouter, Groq, or local Ollama) with `python scripts/run_eval.py`.

### Deterministic Automated Test Suite (`pytest`)

All unit and integration tests run offline with mocked HTTP/LLM transports and zero live API keys:

| Test Suite | Tests | Scope |
| --- | --- | --- |
| `tests/test_schemas_and_guardrails.py` | `14` | Pydantic v2 contracts, SHA-256 idempotency keys, banned phrases/em-dashes, `$250`-only pricing rules, prompt-injection detection, 20-case dataset validation |
| `tests/test_pipeline.py` | `8` | Bounded 1x retry on draft violations, escalation without wasted retries, token/latency/cost telemetry, fenced JSON & API error handling |
| `tests/test_eval_runner.py` | `8` | Vendor-neutral `LLM_*` config precedence, percentile/metric aggregation, JSON & Markdown benchmark report generation |
| `tests/test_webhook_and_integrations.py` | `14` | FastAPI `/health` & `/webhooks/lead`, `X-Webhook-Secret` auth, Airtable dedupe, Slack spam suppression, partial-failure resilience, dry-run mode, and **5 log-redaction regression tests** |
| **Total** | **`44`** | **Passing in CI (`< 1s`, zero external API calls)** |

---

## Production Guardrails & Security

- **Human-in-the-loop by design:** Generates review-ready drafts only and delivers them to Airtable and Slack Block Kit—never auto-sends emails to prospects.
- **Strict Pydantic structured outputs + deterministic post-generation checks:** Validates model output against `LeadTriageResult` (`core/schemas.py`), then runs pure-Python checks (`core/guardrails.py`) for Studio 99 voice rules (`prompts/voice_rules.json`), typography (em-dash ban + curly-quote normalization), pricing/discounts (only the authorized `$250` Website Clarity Review is permitted), confidence (`< 0.80`), and inbound prompt injection, with at most **1** corrective retry (`MAX_ATTEMPTS = 2`).
- **Idempotent lead deduplication:** Computes a deterministic SHA-256 `idempotency_key` from normalized lowercase email + whitespace-normalized message body and checks Airtable before invoking the LLM, preventing duplicate records, repeat Slack alerts, and wasted token spend.
- **Shared-secret webhook authentication:** Protects `POST /webhooks/lead` using constant-time `X-Webhook-Secret` verification (`hmac.compare_digest`) whenever `WEBHOOK_SECRET` is configured.
- **Production log hygiene & secret scrubbing:** Raises `httpx` and `httpcore` loggers to `WARNING` on app startup, strips upstream exception chains and response bodies in `integrations/slack.py`, and logs only error class and HTTP status without tracebacks in `app/main.py`—covered by **5 parametrized regression tests** (`success`, `http_error`, `request_error`, `status_exception`, `unexpected_error`).
- **Resilient downstream delivery & spam control:** Isolates Airtable and Slack failures so a Slack outage still preserves the Airtable record and returns HTTP 200; suppresses Slack noise for routine spam while escalating prompt-injection spam as a Slack security alert.

---

## Local Setup & Verification

```bash
# 1. Install package and test dependencies
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the deterministic test suite (no API keys required)
pytest

# 3. Run live smoke test or 20-case eval benchmark (configure .env first)
cp .env.example .env
python scripts/smoke_test.py --case eval-001
python scripts/run_eval.py --delay 0.5

# 4. Run the FastAPI webhook locally (set DELIVERY_DRY_RUN=true to skip Airtable/Slack calls)
uvicorn app.main:app --reload
curl http://127.0.0.1:8000/health
```

## Key Files

| Path | Responsibility |
| --- | --- |
| `app/main.py` | FastAPI service (`GET /health`, `POST /webhooks/lead`), `X-Webhook-Secret` auth, pre-triage dedupe, and scrubbed error handling |
| `core/schemas.py` | Pydantic v2 contracts (`InboundLead`, `LeadTriageResult`, `GuardrailReport`, `RunLogRecord`) and SHA-256 `idempotency_key` |
| `core/guardrails.py` | Pure-Python voice, typography, `$250`-only pricing, confidence, and prompt-injection checks |
| `core/pipeline.py` | Bounded 1x retry triage pipeline (`LeadTriagePipeline`) and telemetry aggregation |
| `core/llm_client.py` | Vendor-neutral OpenAI-SDK client (Google AI Studio, OpenRouter, Groq, Ollama) with `json_schema` fallback |
| `integrations/airtable.py` | Idempotent Airtable REST API upsert adapter |
| `integrations/slack.py` | Slack Block Kit HITL card & security alert adapter with routine-spam suppression |
| `prompts/` | Versioned system prompt (`triage_system_v1.md`) and Studio 99 voice rules (`voice_rules.json`) |
| `evals/golden_inquiries.json` | 20 realistic and adversarial contact-form evaluation cases |
| `scripts/run_eval.py` | Multi-model eval benchmark runner (JSON + Markdown reports) |
| `.github/workflows/ci.yml` | GitHub Actions CI running deterministic `pytest` on push and PR to `main` |
