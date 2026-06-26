# QueueStorm Investigator

> **AI / API SupportOps Copilot for Digital Finance**
> Investigates customer complaints by combining complaint text with transaction
> history, then classifies, scores severity, routes the case, and drafts a safe
> customer reply — all in a single REST call.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Folder Structure](#3-folder-structure)
4. [Investigation Pipeline](#4-investigation-pipeline)
5. [Installation](#5-installation)
6. [Environment Variables](#6-environment-variables)
7. [Run Locally](#7-run-locally)
8. [Docker](#8-docker)
9. [Testing](#9-testing)
10. [API Examples](#10-api-examples)
11. [Deployment](#11-deployment)
12. [Limitations](#12-limitations)
13. [Future Improvements](#13-future-improvements)
14. [License](#14-license)

---

## 1. Project Overview

Digital-finance support teams receive thousands of tickets daily — *"I sent
1000 BDT to the wrong number"*, *"My cash-in failed but money was deducted"*,
*"An agent took my money"*. Most are repetitive, time-sensitive, and require
cross-referencing transaction logs.

**QueueStorm Investigator** is a Copilot that automatically:

- Reads the complaint and the customer's last N transactions.
- Extracts entities (amount, phone, merchant, type, keywords).
- Matches the complaint to the best transaction using fuzzy logic.
- Verifies whether the evidence **supports**, **contradicts**, or is
  **insufficient** vs. the complaint.
- Classifies the case, scores severity, and routes it to the right department.
- Generates a professional agent summary, a recommended next action, and a
  safe customer reply — without ever asking for PIN/OTP or promising refunds.

It is designed for **production FinTech**: type hints, Pydantic v2 validation,
structured JSON logs, error envelopes that never leak stack traces, and a
deterministic **rule-based fallback** if the OpenAI API is unavailable.

---

## 2. Architecture

Clean Architecture, dependency-inverted, single responsibility per module.

```
                ┌────────────────────────────────────────────────────┐
                │                  FastAPI Layer                    │
                │   app/main.py · app/routers/health.py · analyze.py │
                └───────────────────────┬────────────────────────────┘
                                        │
                ┌───────────────────────▼────────────────────────────┐
                │                Service Layer                       │
                │  investigator.py ── orchestrator                   │
                │   ├─ classifier.py                                 │
                │   ├─ transaction_matcher.py    (RapidFuzz)         │
                │   ├─ evidence.py                                  │
                │   ├─ severity.py                                  │
                │   ├─ department.py                                │
                │   ├─ safety.py                                    │
                │   ├─ reply_generator.py                           │
                │   └─ llm_service.py   (OpenAI + Rule-Engine FB)   │
                └───────────────────────┬────────────────────────────┘
                                        │
                ┌───────────────────────▼────────────────────────────┐
                │             Utilities / Models                     │
                │   utils/helpers.py (logging, timing, IDs)          │
                │   models/request.py · models/response.py          │
                └────────────────────────────────────────────────────┘
```

**Design principles**

- **Dependency Inversion** — routers depend on services via DI, never the reverse.
- **Single Responsibility** — one service per concern.
- **Reusability** — pure functions wherever possible; no hidden globals.
- **Fail-soft AI** — if `OPENAI_API_KEY` is missing or the call fails, the
  deterministic Rule Engine produces the same output shape.
- **Observability** — every request gets a `request_id`, execution time is
  logged, and errors are captured without leaking stack traces.

---

## 3. Folder Structure

```
queue-storm-investigator/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── analyze.py
│   │   └── health.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── request.py
│   │   └── response.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── investigator.py
│   │   ├── classifier.py
│   │   ├── transaction_matcher.py
│   │   ├── evidence.py
│   │   ├── severity.py
│   │   ├── department.py
│   │   ├── safety.py
│   │   ├── reply_generator.py
│   │   └── llm_service.py
│   └── utils/
│       ├── __init__.py
│       └── helpers.py
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py
│   ├── test_evidence.py
│   ├── test_transaction_matcher.py
│   ├── test_health.py
│   └── test_analyze.py
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

---

## 4. Investigation Pipeline

`POST /analyze-ticket` runs a deterministic 13-step pipeline:

| # | Step | Module |
|---|------|--------|
| 1 | Validate input (Pydantic v2) | `models/request.py` |
| 2 | Understand complaint (preprocess, language hint) | `services/investigator.py` |
| 3 | Extract amount / phone / merchant / type / keywords | `services/investigator.py` |
| 4 | Score all transactions with RapidFuzz | `services/transaction_matcher.py` |
| 5 | Pick best matching transaction | `services/transaction_matcher.py` |
| 6 | Verify evidence → `consistent` / `inconsistent` / `insufficient_data` | `services/evidence.py` |
| 7 | Classify case → enum | `services/classifier.py` |
| 8 | Compute severity → `low` / `medium` / `high` / `critical` | `services/severity.py` |
| 9 | Route department → enum | `services/department.py` |
| 10 | Generate agent summary | `services/reply_generator.py` (+ LLM) |
| 11 | Recommend next action | `services/reply_generator.py` (+ LLM) |
| 12 | Generate safe customer reply | `services/safety.py` + `reply_generator.py` |
| 13 | Decide `human_review_required` & return JSON | `services/investigator.py` |

**Human review is automatically required when** the case is
`wrong_transfer`, `refund_request`, `phishing_or_social_engineering`,
severity is `high`/`critical`, the amount exceeds thresholds, or evidence is
ambiguous.

---

## 5. Installation

### Prerequisites

- **Python 3.12+**
- `pip` (latest)
- (Optional) **Docker 24+** for container runs
- (Optional) An **OpenAI API key** for the LLM path. The Rule Engine fallback
  works without one.

### Steps

```bash
# 1. Clone & enter
git clone <your-repo-url> queue-storm-investigator
cd queue-storm-investigator

# 2. Create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env       # macOS / Linux
copy .env.example .env     # Windows
# then edit .env and set OPENAI_API_KEY (optional)
```

---

## 6. Environment Variables

See [`.env.example`](./.env.example). Highlights:

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `OPENAI_API_KEY` | optional | *(empty)* | If empty → Rule Engine only |
| `OPENAI_MODEL` | optional | `gpt-4.1` | Any OpenAI / OpenAI-compatible model |
| `OPENAI_BASE_URL` | optional | *(empty)* | Azure / proxy endpoint |
| `OPENAI_TIMEOUT_SECONDS` | optional | `20` | Per-call timeout |
| `OPENAI_MAX_RETRIES` | optional | `2` | Exponential-backoff retries |
| `MATCH_AMOUNT_TOLERANCE` | optional | `1.0` | Currency tolerance |
| `MATCH_SCORE_MIN` | optional | `55.0` | Min RapidFuzz score (0–100) |
| `MATCH_SCORE_STRONG` | optional | `80.0` | "Strong match" cutoff |
| `SEVERITY_HIGH_AMOUNT` | optional | `10000` | BDT amount → `high` |
| `SEVERITY_CRITICAL_AMOUNT` | optional | `50000` | BDT amount → `critical` |
| `LOG_LEVEL` | optional | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `LOG_JSON` | optional | `true` | Structured JSON logs |
| `APP_PORT` | optional | `8000` | Uvicorn port |
| `APP_DEBUG` | optional | `false` | Verbose error responses (NEVER in prod) |

> Secrets are **never** hardcoded. The app reads them via
> `pydantic-settings` (BaseSettings) at startup.

---

## 7. Run Locally

```bash
# Development (auto-reload)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Production-like
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2
```

OpenAPI / Swagger UI: <http://localhost:8000/docs>
ReDoc: <http://localhost:8000/redoc>

---

## 8. Docker

```bash
# Build
docker build -t queuestorm-investigator:latest .

# Run
docker run --rm -p 8000:8000 --env-file .env queuestorm-investigator:latest

# Or with docker compose (optional)
# docker compose up --build
```

The image is a hardened `python:3.12-slim` multi-stage build, runs as
non-root `appuser` (UID 1001), uses `tini` as PID 1, and exposes `/health`
via container `HEALTHCHECK`.

---

## 9. Testing

```bash
# All tests
pytest -v

# With coverage
pytest --cov=app --cov-report=term-missing

# Only unit tests (skip integration)
pytest -v -m "not integration"
```

Tests cover: classifier, evidence engine, transaction matcher,
`/health`, and `/analyze-ticket` (with mocked LLM).

---

## 10. API Examples

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{ "status": "ok" }
```

### `POST /analyze-ticket`

```bash
curl -X POST http://localhost:8000/analyze-ticket \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "TKT-2026-0001",
    "complaint": "I sent 1000 BDT to 01712345678 but the number was wrong, please refund.",
    "language": "en",
    "channel": "app",
    "user_type": "customer",
    "campaign_context": "ramadan-cashback-2026",
    "transaction_history": [
      {
        "transaction_id": "TXN-9001",
        "timestamp": "2026-06-25T14:32:10Z",
        "amount": 1000,
        "currency": "BDT",
        "type": "transfer",
        "status": "completed",
        "counterparty_phone": "01712345678",
        "merchant": null,
        "channel": "app"
      },
      {
        "transaction_id": "TXN-9002",
        "timestamp": "2026-06-25T18:02:55Z",
        "amount": 500,
        "currency": "BDT",
        "type": "cash_in",
        "status": "failed",
        "counterparty_phone": null,
        "merchant": "Agent-2271",
        "channel": "agent"
      }
    ]
  }'
```

### Successful response

```json
{
  "ticket_id": "TKT-2026-0001",
  "relevant_transaction_id": "TXN-9001",
  "evidence_verdict": "consistent",
  "case_type": "wrong_transfer",
  "severity": "medium",
  "department": "dispute_resolution",
  "agent_summary": "Customer reports sending 1000 BDT to 01712345678 and believes the number was wrong. Transaction TXN-9001 matches amount, phone, and type with a strong fuzzy score of 96 and status=completed.",
  "recommended_next_action": "Verify beneficiary ownership of 01712345678 with KYC records, then escalate to dispute resolution for reversal eligibility review.",
  "customer_reply": "Thank you for contacting us. We have located the transaction and our dispute team will review it within 24 business hours. For your security, please do not share your PIN, OTP, or password with anyone.",
  "human_review_required": true,
  "confidence": 0.92,
  "reason_codes": [
    "wrong_transfer",
    "amount_match",
    "phone_match",
    "completed_status",
    "transaction_match"
  ]
}
```

### Error envelopes

```json
// 400 — malformed JSON
{ "error": "bad_request", "message": "Invalid JSON payload.", "request_id": "..." }

// 422 — semantic validation error (Pydantic)
{ "error": "validation_error", "message": "...", "details": [...], "request_id": "..." }

// 500 — unexpected internal error (NO stack trace exposed)
{ "error": "internal_error", "message": "An unexpected error occurred.", "request_id": "..." }
```

---

## 11. Deployment

The Docker image is portable to:

- **AWS** — ECS Fargate / EKS / App Runner
- **GCP** — Cloud Run (`--port 8000`, allow unauthenticated)
- **Azure** — Container Apps / AKS
- **Kubernetes** — readiness probe `/health`, liveness probe `/health`
- **On-prem** — `docker run` behind nginx / Traefik

Recommended production flags:

```bash
uvicorn app.main:app \
  --host 0.0.0.0 --port 8000 \
  --workers 4 \
  --proxy-headers \
  --forwarded-allow-ips='*' \
  --log-level info \
  --no-server-header
```

Run behind **at least 2 replicas** behind a load balancer for HA.

---

## 12. Limitations

- The OpenAI integration is **optional**. When the key is missing or the call
  fails, output quality is limited to deterministic rule-based heuristics.
- The fuzzy matcher is **string-based**; cross-language transliteration
  (Bangla ↔ English numerals) is handled via simple normalization but is not
  a full NLP pipeline.
- No persistent storage — this service is **stateless**. Transactions are
  passed in the request payload by the upstream CRM.
- No authentication layer (out of scope for the hackathon). Add API keys /
  OAuth2 / mTLS at the gateway.
- The investigation pipeline does not fetch transactions from a real core
  banking system; it operates entirely on the JSON provided.

---

## 13. Future Improvements

- **Persistent evidence log** (Postgres + audit table) for every investigation.
- **Streaming SSE responses** for long investigations.
- **Multilingual embeddings** (BanglaBERT / IndicBERT) for higher-quality
  fuzzy matching on native-language complaints.
- **Active learning loop** — feed agent-corrected verdicts back into the
  classifier.
- **PII tokenization** at the gateway (Vault / AWS KMS) — never log raw
  phone numbers or amounts.
- **OAuth2 / JWT auth** with per-tenant rate limiting.
- **OpenTelemetry** traces across the pipeline (currently only logs).
- **A/B routing** between Rule Engine and LLM to compare precision/recall.

---

## 14. License

MIT © QueueStorm Contributors — for educational and hackathon use.
