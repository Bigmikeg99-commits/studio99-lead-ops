# `studio99-lead-ops` Technical Specification

## 1. Objective

`studio99-lead-ops` automates inbound lead triage, voice-aligned draft generation, and deterministic quality evaluation for Studio 99 (`https://www.studio99.studio/contact`).

Every legitimate contact-form submission is classified, checked against Studio 99's Writing Guidelines V2.1 and commercial guardrails, and prepared for Nic's human review within Studio 99's **1-business-day response SLA**.

---

## 2. Confirmed Upstream Contact Form Contract

Verified read-only from `STUDIO_WEBSITE/contact.html` and `STUDIO_WEBSITE/CONTACT_FORM_CONTRACT.md`:

- **Form Provider:** Formspree (Form ID: `mppayzdn`, `POST https://formspree.io/f/mppayzdn`)
- **HTML `name="..."` attributes:**
  - `name` — visible label: *"Your name"* (`type="text"`, required)
  - `email` — visible label: *"Your email"* (`type="email"`, required)
  - `message` — visible label: *"What's on your mind?"* (`<textarea>`, required)
- **Public Response SLA:** *"We respond to every message within one business day."* (`hello@studio99.studio`)

---

## 3. Voice Governance & Priority Hierarchy

Extracted read-only from `Studio99_Nic_Writing_Voice_Transfer_Package` (governing document: `Writing Guidelines V2.1`, SHA-256 `bf9fc592dda3bbb3822da137f1bfb092a1c475d10d2c7cfd719748a4beb453e6`) into `prompts/voice_rules.json`:

1. **Accuracy** — Accuracy and intended meaning
2. **Voice** — Preservation of voice, details, uncertainty, and perspective
3. **Style** — House style
4. **Polish** — Surface polish

Central studio principle: **"People deserve warmth. Problems deserve precision."**

---

## 4. Data Contracts (`core/schemas.py`)

| Model | Purpose | Key Invariants |
|---|---|---|
| `InboundLead` | Validates Formspree payloads via aliases (`name`, `email`, `message`) | Lowercases & strips `email`, normalizes `message`, computes deterministic SHA-256 `idempotency_key` from `normalized_email + normalized_message` |
| `LeadTriageResult` | Structured triage output | `category` in `{full_project, clarity_review, needs_clarification, spam}`, `urgency` in `{low, medium, high}`, `core_problem <= 240 chars`, `0.0 <= confidence_score <= 1.0`, empty `draft_reply` allowed **only** when `category == "spam"` |
| `GuardrailReport` | Deterministic validation report | `passed`, `violations: list[str]`, `soft_warnings: list[str]`, `retry_recommended` |
| `RunLogRecord` | Pipeline observability schema | `run_id`, `idempotency_key`, `model`, `prompt_version`, `status`, `latency_ms`, `input_tokens`, `output_tokens`, `est_cost_usd`, `guardrail_flags`, `created_at` |

---

## 5. Deterministic Guardrails (`core/guardrails.py`)

Pure-Python checks (zero LLM calls) evaluated against `prompts/voice_rules.json`:

1. **Spam / Draft Consistency** — flags non-empty `draft_reply` on `spam` and empty `draft_reply` on non-spam (`retry_recommended = True`).
2. **Voice & Hard Avoidances** — normalizes curly apostrophes and typographic quotes (`’`, `‘`, `“`, `”`) before scanning `banned_phrases` and hard-banned em dashes (`—`) (`retry_recommended = True`). Non-blocking `soft_avoidance_phrases` (`"when it comes to"`, `"in other words"`) are recorded in `soft_warnings` without failing `passed` or triggering a retry.
3. **Unauthorized Pricing / Discounts** — allows only the documented `$250` Website Clarity Review price; flags any other dollar amount, hourly/monthly quote, percentage discount, or free-work promise (`retry_recommended = True`).
4. **Confidence & Clarification Escalation** — flags `confidence_score < 0.80` or `category == "needs_clarification"` for human review.
5. **Prompt-Injection Detection** — deterministically flags common prompt-injection signatures in untrusted inbound payloads and verifies `needs_human_attention = True`.

---

## 6. Phased Delivery Plan

- **Phase 1 (Complete):** Repo skeleton, versioned voice-rule config (`prompts/voice_rules.json`), system prompt (`prompts/triage_system_v1.md`), Pydantic v2 data contracts, deterministic guardrails, 20-case golden eval dataset, and offline unit tests.
- **Phase 2 (Complete):** Typography-normalized guardrails + non-blocking `soft_warnings`, env config + model pricing table (`core/config.py`), model-agnostic LLM client (`core/llm_client.py`), bounded 1x retry pipeline with aggregated telemetry (`core/pipeline.py`), mocked pipeline tests (`tests/test_pipeline.py`), and manual CLI smoke test (`scripts/smoke_test.py`).
- **Phase 3 (Current):** Vendor-neutral `LLM_*` configuration with backward-compatible `OPENROUTER_*` fallbacks, `LeadTriagePipeline`, 20-case multi-model eval runner (`scripts/run_eval.py`) generating terminal tables + JSON/Markdown artifacts in `evals/results/`, and mocked eval/config unit tests (`tests/test_eval_runner.py`).
- **Phase 4 (Planned):** Production Vercel FastAPI webhook (`api/`), Formspree webhook verification, idempotency store, rolling soft-warning cooldown, Airtable CRM sync, and Slack human-review notifications.
