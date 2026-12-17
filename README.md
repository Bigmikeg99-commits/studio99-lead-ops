# studio99-lead-ops

Automated, model-agnostic inbound lead triage, voice-aligned reply drafting, and evaluation pipeline for **Studio 99** (`studio99.studio/contact`).

> **Status:** Phase 4 complete (FastAPI webhook service, idempotent Airtable persistence adapter, Slack Block Kit notification adapter, and full mocked unit/integration test suite). Vercel deployment is not yet wired.

## Repository Structure

```text
studio99-lead-ops/
├── api/
│   └── __init__.py                    # Reserved for Vercel serverless entrypoint
├── app/
│   ├── __init__.py
│   └── main.py                        # FastAPI service (GET /health, POST /webhooks/lead)
├── core/
│   ├── __init__.py
│   ├── config.py                      # Vendor-neutral LLM_*, webhook, Airtable & Slack settings
│   ├── schemas.py                     # Pydantic v2 contracts (InboundLead, LeadTriageResult, GuardrailReport, RunLogRecord)
│   ├── guardrails.py                  # Pure-Python deterministic voice, typography, soft-warning, pricing & injection checks
│   ├── llm_client.py                  # Model-agnostic OpenAI-SDK client (AI Studio, OpenRouter, Groq, Ollama)
│   └── pipeline.py                    # LeadTriagePipeline + process_lead bounded 1x retry pipeline
├── integrations/
│   ├── __init__.py
│   ├── airtable.py                    # Idempotent Airtable REST API persistence adapter
│   └── slack.py                       # Slack Block Kit notification adapter with spam suppression
├── prompts/
│   ├── voice_rules.json               # Versioned Studio 99 voice rules (Writing Guidelines V2.1)
│   └── triage_system_v1.md            # System prompt v1 referencing voice rules & 1-business-day SLA
├── evals/
│   ├── golden_inquiries.json          # 20 realistic & adversarial Formspree inquiry test cases
│   └── results/                       # Generated JSON & Markdown benchmark reports (gitignored)
├── scripts/
│   ├── smoke_test.py                  # Manual single-case live CLI smoke test
│   └── run_eval.py                    # 20-case multi-model eval benchmarking harness
├── tests/
│   ├── test_schemas_and_guardrails.py # Deterministic schema & guardrail tests
│   ├── test_pipeline.py               # Zero-cost mocked pipeline & LLM client tests
│   ├── test_eval_runner.py            # Zero-cost mocked config & eval runner tests
│   └── test_webhook_and_integrations.py # Mocked FastAPI webhook, Airtable & Slack tests
├── .env.example
├── pyproject.toml
├── SPEC.md
└── README.md
```

## Running Tests

```bash
pytest
```

All unit tests run offline with mocked LLM clients and zero external API costs.

## Manual Live Smoke Test & 20-Case Eval Benchmark

```bash
cp .env.example .env
# Configure LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL in .env
pip install -e ".[dev]"

# Single-case smoke test
python scripts/smoke_test.py --case eval-001

# Full 20-case eval benchmark (single model or comma-separated multi-model comparison)
python scripts/run_eval.py
python scripts/run_eval.py --model gemini-2.5-flash,openai/gpt-4.1-mini --delay 0.5
python scripts/run_eval.py --limit 5 --output-dir evals/results
```

## Running the Webhook Locally

Start the FastAPI service with auto-reload (set `DELIVERY_DRY_RUN=true` in `.env` to test without hitting Airtable or Slack):

```bash
uvicorn app.main:app --reload
```

Check service health:

```bash
curl http://127.0.0.1:8000/health
```

Send a test lead submission (include `-H "X-Webhook-Secret: <your-secret>"` when `WEBHOOK_SECRET` is configured):

```bash
curl -X POST http://127.0.0.1:8000/webhooks/lead \
  -H "Content-Type: application/json" \
  -H "X-Webhook-Secret: your-webhook-secret" \
  -d '{
    "name": "Mara Bennett",
    "email": "mara.bennett@riverbendroasters.com",
    "message": "Hi Nic, we run Riverbend Coffee Roasters (riverbendroasters.com) and need a full website redesign to showcase our wholesale program."
  }'
```

## Form Contract & Voice Source

- **Inbound form fields:** Confirmed from `STUDIO_WEBSITE/contact.html` (Formspree form `mppayzdn`): `name`, `email`, and `message`.
- **Voice priority hierarchy:** `Accuracy > Voice > Style > Polish` (extracted from Studio 99's `Writing Guidelines V2.1`).
- **Authorized pricing in automated drafts:** Only the `$250` Website Clarity Review may be referenced; custom quotes and discounts are blocked deterministically by `core/guardrails.py`.
