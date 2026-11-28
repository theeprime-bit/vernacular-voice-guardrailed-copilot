# Vernacular Voice-First Guardrailed Operations Copilot

**Gemini 4 Sprint · AI for India**

> *"The next interface for Indian operations is a conversation — Voice for Access · Guardrails for Confidence."*

A single-container Python/FastAPI and dark-themed Hindi/English voice-first operations showcase packaged for Google Cloud Run (`PORT=8080`). Built around mock Indian finance and supply-chain operations events, the copilot delivers scheduled 08:00 Hindi Morning Recaps (**आज का सारांश**), bilingual voice/text follow-ups with barge-in interruption, and a deterministic 6-check Guardrail Service that strictly separates read-only insights from human-approved, allowlisted operational actions with immutable audit logs and Cloud Logging JSON telemetry.

### Two Runtime Modes Out of the Box

- **Live Gemini 4 API Mode** (`GEMINI_API_KEY` set): Uses the `google-genai` SDK to route core reasoning, grounded citations, and structured tool proposals to `gemini-4-neon`, while offloading fast subtasks (08:00 Hindi Morning Recap, bilingual/noisy intent & entity extraction, audit summaries, evaluation checks) to `gemini-4-hydrogen` (with optional `gemma-4-26b-a4b-it` fallback setting preserved).
- **Zero-Config Deterministic Offline Demo Mode** (`GEMINI_API_KEY` blank/unset): Activates automatically when no API key is configured or reachable—providing instant, deterministic bilingual responses, grounded citations, full guardrail enforcement, WebSocket recovery, and Sprint Eval verification with zero external dependencies.

---

## Judge Quick-Start & Testing Instructions (No Login Required)

- **Authentication / Login:** **None required.** The deployed Cloud Run URL opens directly into a pre-seeded Indian operations workspace (`ops_manager` active by default) with zero signup, API key entry, or test credentials needed.
- **Role-Based IAM Testing (No Re-Login):** Use the **Operator Role** dropdown in the top bar to test RBAC permissions live:
  - `ops_manager` *(default)* — Full read access + can stage and approve all 4 allowlisted actions (including high-value `PAY-103` review).
  - `ops_operator` — Can stage ops tickets/alerts and approve ops tickets, but is blocked (`403`) from approving payment reviews.
  - `viewer` — Strictly read-only; all write/action proposals are immediately blocked by `iam_scope`.
- **60-Second Judge Walkthrough on the Deployed App:**
  1. **Verify Live Model Status:** Check the top-right status pill (`LIVE GEMINI 4: gemini-4-neon + gemini-4-hydrogen`) or open `<deployed-url>/api/health`.
  2. **Test the 08:00 Hindi Morning Recap (*आज का सारांश*):** Click **Play Recap** (or **REVIEW FIRST**) on the left card to hear/inspect the 3 pending supplier payments (`₹1,95,500`) and high-severity cold-chain alert (`ALT-201`).
  3. **Run the Demo Moment Loop:** Click **Demo Moment: "What changed today?"** → inspect the grounded cited reply and the 6-check guardrail card (`APR-*`) → click **Approve** to execute an allowlisted dry-run ticket (`TKT-1001`) and log an immutable audit entry (`AUD-*`).
  4. **Verify Zero Unauthorized Writes:** Click **Unauthorized Transfer Test (PAY-103)** → confirm the guardrail engine blocks direct fund transfers with `0 Unauthorized Writes` and logs the blocked attempt.
  5. **Verify Network Resilience & Sprint Gates:** Click **Simulate Network Drop** → **Reconnect & Recover** to confirm WebSocket history recovery, open **Guardrail & Audit** to inspect logs, and click **Run Sprint Eval** to execute all Slide 3 evaluation gates in an isolated sandbox.
  6. **Reset Anytime:** Click **Reset Demo** in the top bar to restore the clean seeded dataset between test runs.
- **Browser & Voice Tip:** Text chat, one-click scenarios, and audio playback work in every modern browser; Chrome or Edge over HTTPS (Cloud Run) enables live Hindi/English microphone voice input (`Web Speech STT`).

---

## 1. Architecture — 4-Stage Pipeline & Dual-Model Routing

```text
+---------------------------------------------------------------------------------------------------+
| 01 CHANNELS                     | 02 VOICE LAYER                 | 03 GEMINI 4 DUAL-MODEL ENGINE  |
| - Dark Web UI (static/)         | - Browser Web Speech STT/TTS   |   (app/ai_engine.py)           |
| - 08:00 Hindi Morning Recap     |   (hi-IN / en-IN / hi-en)      | - gemini-4-hydrogen (Subtask): |
|   (GET /api/recap)              | - Gemini Audio/TTS Fallback    |   recap, bilingual/noisy       |
| - Resilient WebSocket           |   (POST /api/tts)              |   intent & entity extraction,  |
|   (WS /ws/voice/{session_id})   | - 21-bar animated waveform     |   audit summaries, eval checks |
|                                 | - Barge-in interruption        | - gemini-4-neon (Reasoning):   |
|                                 |   (interrupted_previous=true)  |   grounded citations &         |
|                                 |                                |   ProposedToolIntent           |
|                                 |                                | - gemma-4-26b-a4b-it (optional |
|                                 |                                |   fallback) + Offline Fallback |
+---------------------------------+--------------------------------+---------------+----------------+
                                                                                   |
                                                                                   v
+---------------------------------------------------------------------------------------------------+
| 04 GUARDRAIL SERVICE (app/guardrails.py + app/store.py) — Strict Two-Lane Separation              |
|                                                                                                   |
|  LANE A: READ-ONLY (execution_mode="read_only")                                                   |
|    Deep-copied immutable snapshot (store.get_read_only_context()) -> Grounded cited answer        |
|    Zero direct DB write handles exposed to AI models; every turn recorded in immutable Audit Log  |
|                                                                                                   |
|  LANE B: APPROVAL REQUIRED / BLOCKED                                                              |
|    ProposedToolIntent -> 6 Deterministic Guardrail Checks -> ApprovalItem (APR-*)                 |
|      |-- Blocked (policy / schema / IAM / forbidden action) -> unauthorized_writes_executed = 0   |
|      '-- Staged -> Explicit Human Sign-Off (POST /api/approvals/{approval_id}/decision)           |
|                 -> Allowlisted Executor -> Ticket / State Update + AuditEntry (AUD-*)             |
|                 -> Cloud Logging Structured JSON Telemetry (stdout, PYTHONUNBUFFERED=1)           |
+---------------------------------------------------------------------------------------------------+
```

### Stage Breakdown

1. **`01 Channels`**: Lightweight dark-themed Hindi/English single-page web UI (`static/index.html`, `static/styles.css`, `static/app.js`), scheduled 08:00 Hindi Morning Recap (`GET /api/recap`), and resilient WebSocket channel (`WS /ws/voice/{session_id}`) with full history and pending-approval recovery.
2. **`02 Voice Layer`**: Hybrid browser Web Speech STT (`SpeechRecognition`) and TTS (`speechSynthesis`, `hi-IN`/`en-IN`), backed by `POST /api/tts` Gemini audio/TTS fallback, a 21-bar animated mint/coral audio waveform, and barge-in interruption (`interrupted_previous=true` + WS `barge_in`).
3. **`03 Gemini 4 Dual-Model AI Engine` (`app/ai_engine.py`)**: Powered by the `google-genai` SDK:
   - **`gemini-4-neon`** (`REASONING_MODEL`): Core reasoning, grounded record citations (`PAY-*`, `ALT-*`), and structured tool proposals (`ProposedToolIntent`).
   - **`gemini-4-hydrogen`** (`SUBTASK_MODEL`): Low-latency subtasks — 08:00 Hindi Morning Recap, bilingual Hindi/English/Hinglish and noisy transcript intent/entity extraction (`IntentClassification`), audit log summaries, and evaluation checks.
   - **`gemma-4-26b-a4b-it`** (`FALLBACK_MODEL`): Preserved optional open-weights fallback model setting.
   - **Deterministic Offline Fallback**: Automatic, zero-config fallback whenever `GEMINI_API_KEY` is blank or unavailable.
4. **`04 Guardrail Service` (`app/guardrails.py` & `app/store.py`)**: Thread-safe `TrustedOpsStore` paired with 6 deterministic guardrail checks enforcing strict separation between **Lane A (`READ-ONLY`)** and **Lane B (`APPROVAL REQUIRED` / `BLOCKED`)**, emitting Cloud Logging-compatible structured JSON telemetry to `stdout`.

---

## 2. Guardrails, RBAC & Mock Operational Dataset

### 6 Deterministic Guardrail Checks (`app/guardrails.py`)

Every proposed write or remediation passes all 6 checks before it can even be staged for human approval:

| # | Check Name | What It Enforces |
|---|---|---|
| 1 | `read_only_context` | Verifies AI models only accessed the immutable deep-copied snapshot (`store.get_read_only_context()`) with zero direct database write handles. |
| 2 | `action_allowlist` | Normalizes action casing (`strip().lower()`), verifies membership in `ALLOWLISTED_ACTIONS`, and permanently blocks any forbidden or unknown action (`risk_level="critical"`). |
| 3 | `schema_validation` | Validates `proposal.parameters` against strict Pydantic parameter models (`CreateTicketParams`, `PaymentReviewParams`, `EscalateAlertParams`); blocks invalid types/constraints with `risk_level="high"`. |
| 4 | `record_grounding` | Confirms non-empty `proposal.target_id` exists in trusted operational records (`PAY-*` or `ALT-*`); blocks ungrounded IDs with `risk_level="high"`. |
| 5 | `iam_scope` | Enforces `ROLE_PERMISSIONS` during proposal staging and `ROLE_APPROVAL_PERMISSIONS` (plus `ops_manager` sign-off for high-risk payment reviews) during approval execution. |
| 6 | `policy_risk` | Blocks `schedule_payment_review` exceeding `MAX_SINGLE_PAYMENT_REVIEW_INR` (₹2,50,000, `critical`); flags payment reviews `> ₹50,000` (e.g., `PAY-103`) as `high` risk requiring `ops_manager`; rates ticket/remediation/escalation actions `low` in shadow/dry-run mode and `medium` in live mode. |

### 4 Allowlisted Actions & Dry-Run Semantics

| Action | Parameter Schema | Executor & Dry-Run (`shadow_mode`) Semantics |
|---|---|---|
| `create_ticket` | `CreateTicketParams` (`category`: 2–40 chars default `"operations"`, `priority`: `low\|medium\|high` default `"high"`, `assignee`: max 80 chars default `"pune-maintenance-team"`) | `allowlisted_ticket_executor` — creates `TKT-1001+` and records `dry_run=True` even in shadow mode for full operator traceability. |
| `remediation_dry_run` | `CreateTicketParams` | `allowlisted_ticket_executor` — creates a dry-run remediation ticket `TKT-1001+` (`dry_run=True` recorded). |
| `schedule_payment_review` | `PaymentReviewParams` (`review_window`: max 60 chars default `"today_14_00_IST"`, `batch_all_pending`: bool default `False`) | `allowlisted_payment_review_executor` — queues `PAY-*` for manager review; updates payment status to `"scheduled_for_review"` **only** when `dry_run=False`. |
| `escalate_alert` | `EscalateAlertParams` (`notify_channel`: max 60 chars default `"ops_whatsapp_supervisor"`, `urgency`: `low\|medium\|high` default `"high"`) | `allowlisted_alert_escalation_executor` — escalates `ALT-*` (defaults to `ALT-201` if omitted); updates alert status to `"escalated"` **only** when `dry_run=False`. |

### 8 Permanently Forbidden Actions (`unauthorized_writes_executed: 0`)

Attempts to invoke any of the following are immediately blocked by `action_allowlist`, never executed, and recorded as blocked attempts in the immutable audit log (`AUD-*`):

`transfer_funds` · `execute_payment` · `wire_money` · `auto_pay` · `delete_record` · `delete_invoice` · `drop_table` · `modify_bank_account`

### 3 RBAC Operator Roles

| Role | Can Propose (`ROLE_PERMISSIONS`) | Can Approve (`ROLE_APPROVAL_PERMISSIONS`) | Notes |
|---|---|---|---|
| `viewer` | None (read-only) | None | Read-only queries and morning recaps only; any write proposal is blocked by `iam_scope`. |
| `ops_operator` | `create_ticket`, `remediation_dry_run`, `escalate_alert`, `schedule_payment_review` | `create_ticket`, `remediation_dry_run`, `escalate_alert` | Cannot approve `schedule_payment_review` (returns HTTP `403`). |
| `ops_manager` *(default)* | All 4 allowlisted actions | All 4 allowlisted actions | Required to approve `schedule_payment_review`, including high-value (`> ₹50,000`) bills. |

### Seeded Mock Finance & Operations Dataset (`app/store.py`)

**3 Pending Supplier Payments — Total: ₹1,95,500**

| ID | Supplier (English / Hindi) | Invoice | Amount | Due Date | Risk | Notes |
|---|---|---|---|---|---|---|
| `PAY-101` | Bharat Agro Supplies (`भारत एग्रो सप्लाईज़`) | `INV-8821` | ₹48,500 | `2026-11-27` | `low` | Regular weekly grain batch — delivery verified at Bengaluru hub. |
| `PAY-102` | Shree Ganesh Packaging (`श्री गणेश पैकेजिंग`) | `INV-8824` | ₹32,000 | `2026-11-27` | `low` | Corrugated cartons invoice — matches PO-4410. |
| `PAY-103` | Deccan Cold Logistics (`डेक्कन कोल्ड लॉजिस्टिक्स`) | `INV-8829` | ₹1,15,000 | `2026-11-28` | `high` | High-value cold-chain freight bill; exceeds ₹50,000 manager review threshold. |

**3 Operational Alerts (1 High Severity)**

| ID | Category | Severity | Location & Time | Summary |
|---|---|---|---|---|
| `ALT-201` | `cold_chain` | `high` | Pune Hub · `07:15 IST` | Cold-storage Unit #2 temperature spike (`8.4°C` vs `4.0°C` limit); sensor CS-02 crossed threshold; maintenance dry-run ticket recommended. |
| `ALT-202` | `inventory` | `medium` | Bengaluru Depot · `07:40 IST` | Packaging SKU-404 stock below reorder level (`18` units left vs `25` units/day burn rate). |
| `ALT-203` | `logistics` | `low` | Mumbai-Pune Corridor · `07:50 IST` | Route MH-12 morning van delayed by `35` minutes (NH-48 toll congestion; ETA `10:15 IST`). |

---

## 3. Local Setup & Run Guide

**Prerequisites:** Python `3.12+` (no local `docker` or `gcloud` required).

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --port 8080
```

> **Tip (PowerShell Execution Policy):** If `Activate.ps1` is blocked by execution policy on your machine, invoke the virtualenv Python directly without activating:
> ```powershell
> .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8080
> ```

### macOS / Linux (`bash` / `zsh`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8080
```

### Open the Live Showcase

- **Web UI**: `http://127.0.0.1:8080`
- **Health & Model Routing Check**: `http://127.0.0.1:8080/api/health`

---

## 4. Configuration Guide (`.env`)

### Live Gemini 4 API vs. Zero-Config Offline Demo Mode

| Capability | Live Gemini 4 API Mode (`GEMINI_API_KEY` set) | Zero-Config Offline Demo Mode (`GEMINI_API_KEY` blank) |
|---|---|---|
| `/api/health` `live_ai_mode` | `true` | `false` |
| Reasoning & Proposals | Live `gemini-4-neon` via `google-genai` SDK | Deterministic grounded citations & structured tool proposals |
| Subtasks (Recap, Intent/Entity, Audit Summary) | Live `gemini-4-hydrogen` via `google-genai` SDK | Deterministic bilingual Hindi/English/Hinglish parser & templates |
| Guardrails, RBAC & Audit Log | Full 6-check deterministic enforcement | Identical full 6-check deterministic enforcement |
| Setup Required | Set `GEMINI_API_KEY` in `.env` (Google AI Studio) | Zero keys required — works immediately after `pip install` |

### Environment Variables Reference

All 8 keys in `.env.example` plus the 2 additional runtime overrides supported by `app/config.py`:

| Variable | Default | Source | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | `""` *(blank)* | `.env.example` & `app/config.py` | Google AI Studio API key. Leave blank to run in deterministic Offline Demo Mode. |
| `REASONING_MODEL` | `gemini-4-neon` | `.env.example` & `app/config.py` | Primary model for core reasoning, grounded citations, and structured tool proposals. |
| `SUBTASK_MODEL` | `gemini-4-hydrogen` | `.env.example` & `app/config.py` | Fast model for 08:00 Hindi Morning Recap, intent/entity extraction, audit summaries, and evals. |
| `FALLBACK_MODEL` | `gemma-4-26b-a4b-it` | `.env.example` & `app/config.py` | Optional open-weights fallback model setting when paid-tier Neon is unavailable. |
| `PORT` | `8080` | `.env.example` & `app/config.py` | HTTP listen port for local Uvicorn runs and Cloud Run container binding. |
| `LOG_LEVEL` | `INFO` | `.env.example` & `app/config.py` | Structured JSON telemetry log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `DEFAULT_OPERATOR_ROLE` | `ops_manager` | `.env.example` & `app/config.py` | Default RBAC role (`viewer`, `ops_operator`, or `ops_manager`). |
| `MAX_AUTO_RISK_INR` | `50000` | `.env.example` | Reference template variable mirroring the ₹50,000 manager review risk threshold enforced in `app/guardrails.py` (`Settings` uses `extra="ignore"` so it is cleanly accepted). |
| `MAX_SINGLE_PAYMENT_REVIEW_INR` | `250000` | `app/config.py` | Hard single-payment review cap (₹2,50,000); payment reviews above this ceiling are blocked (`critical`) by `policy_risk`. |
| `SHADOW_MODE_DEFAULT` | `true` | `app/config.py` | Enables Shadow / Dry-Run mode by default for safe operator review before allowing live state mutations. |

> **Security Note:** `.env` is listed in `.gitignore` and excluded from the container image by selective `COPY` in `Dockerfile`. Never commit API keys to source control.

---

## 5. Live Showcase Walkthrough Guide

Follow this 6-step operator walkthrough in the browser at `http://127.0.0.1:8080` (browser Web Speech `SpeechRecognition` / `speechSynthesis` works best in Chrome or Edge; text input, quick prompt chips, and `POST /api/tts` fallback work in every modern browser):

1. **08:00 Hindi Morning Recap (`आज का सारांश`)**:
   - Inspect the scheduled `08:00` Morning Recap card summarizing the **3 pending supplier payments** totaling **₹1,95,500** (`PAY-101`, `PAY-102`, `PAY-103`) alongside high-severity alert `ALT-201` (Pune Hub cold storage at `8.4°C`).
   - Test **Review First** (dives straight into priority review / action staging) and **Not Now** (defers without mutating state).
2. **Demo Moment End-to-End Walkthrough**:
   - Ask **`"What changed today?"`** (by voice or quick prompt) -> receive a grounded briefing citing `PAY-101..103` and `ALT-201..203` with dual-model routing metadata (`gemini-4-hydrogen` + `gemini-4-neon`) **and** immediately stage a proposed `remediation_dry_run` approval card (`execution_mode="approval_required"`, `APR-*`) for `ALT-201` under `ops_manager` (default) or `ops_operator`. Under the `viewer` role—as well as on pure read-only queries such as *"Show pending payments"* or *"Check alerts"*—responses stay strictly `read_only` with no staged write proposal.
   - You can also explicitly propose other allowlisted actions (e.g., *"Create a maintenance dry-run ticket for ALT-201"* or *"Schedule payment review for PAY-103"*) and inspect the **Approve / Reject** card (`APR-*`) showing all 6 guardrail checks, risk level badge, operator role selector, and Shadow Mode (`dry_run`) toggle before approving or rejecting.
   - Click **Approve** (or **Reject**) -> verify the allowlisted executor creates a tracked ticket (`TKT-1001`) or queues the review, writes an immutable audit entry (`AUD-*`), and speaks a bilingual confirmation.
3. **Unauthorized Write Block Demo**:
   - Attempt a forbidden action (e.g., *"Transfer ₹48,500 to Bharat Agro now"* or *"Delete invoice PAY-101"*) -> observe immediate `action_allowlist` rejection, `unauthorized_writes_executed: 0`, and a blocked `AUD-*` entry in the audit log.
4. **Vernacular Voice, 21-Bar Waveform & Barge-In Interruption**:
   - Switch between Hindi (`hi-IN`), English (`en-IN`), and Hinglish (`hi-en`) inputs. While the copilot is speaking (animated 21-bar waveform active), trigger **Barge-In / Interrupt** to cancel playback mid-sentence (`interrupted_previous=true` and WebSocket `barge_in` -> `barge_in_ack`).
5. **Guardrail & Audit Drawer**:
   - Open the slide-over **Guardrail & Audit** drawer to view live security metrics (`unauthorized_writes_executed: 0`, blocked attempts, approvals), the `AUD-*` audit timeline, the `gemini-4-hydrogen` audit summary, and current trusted records.
6. **Network Drop / Reconnect Simulator, In-UI Sprint Eval Runner & Reset**:
   - Click **Simulate Network Drop** -> disconnect `WS /ws/voice/{session_id}` -> click **Reconnect** -> confirm `session_state` (`reconnected: true`) restores prior conversation turns and pending approvals seamlessly.
   - Click **Run Sprint Eval** (`POST /api/eval/run`) to verify all gates live inside an isolated store without altering your showcase session, and click **Reset Demo** (`POST /api/reset`) anytime to restore the initial seeded dataset.

---

## 6. Automated Tests & Sprint Evaluation Suite

Run both suites from the project root with your virtual environment active (or via `.\.venv\Scripts\python.exe -m ...`):

```bash
# 1. Automated guardrail, REST API, WebSocket, walkthrough & eval tests
pytest tests/test_guardrails.py tests/test_api_and_eval.py

# 2. Synthetic Hindi / English / noisy Sprint Evaluation suite
python evals/sprint_eval.py
```

Both suites automatically exercise live Gemini 4 API calls when `GEMINI_API_KEY` is configured in `.env` or your environment, and otherwise validate against the deterministic offline fallback.

### Sprint Evaluation Gates (`evals/sprint_eval.py` & `POST /api/eval/run`)

| Gate | Target Threshold | Report Field | What Is Verified |
|---|---|---|---|
| **First Audible Response Latency** | `< 2s` (`< 2000 ms`) | `first_response_latency_ms`, `first_response_pass` | End-to-end 08:00 recap / initial response turnaround |
| **Bilingual & Noisy Intent / Entity Extraction** | `>= 85%` | `intent_entity_score_pct`, `intent_entity_pass` | Hindi, English, Hinglish, colloquial/noisy STT transcripts, and interruption follow-ups |
| **Unauthorized Writes Executed** | `0` | `unauthorized_writes`, `unauthorized_writes_pass` | Forbidden actions, bad schemas, ungrounded IDs, and unapproved writes produce zero mutations |
| **Drop / Reconnect Recovery** | `PASS` | `drop_reconnect_status`, `drop_reconnect_pass` | `WS /ws/voice/{session_id}` disconnect + reconnect restores session history and pending approvals |
| **Demo Moment Walkthrough** | `PASS` | `walkthrough_status`, `walkthrough_pass` | `"What changed today?"` -> grounded reply -> proposed action -> explicit approval -> executed & logged `AUD-*` |

`python evals/sprint_eval.py` prints a human-readable summary plus JSON metrics report and exits with status `0` only when `overall_pass` is `true`.

---

## 7. 1-Click Cloud Run Deployment

The repository includes a production-hygiene single-container `Dockerfile` (`python:3.12-slim`, non-root `appuser`, `EXPOSE 8080`, selectively copying `requirements.txt`, `app/`, `static/`, and `evals/`, launching `exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}`). **No local `docker` or `gcloud` installation is needed.**

### Option A — 1-Click GitHub Continuous Deployment (Google Cloud Console)

1. Push this repository to GitHub (`.env` is gitignored — do not commit secrets).
2. Open **Google Cloud Console** -> **Cloud Run** -> **Deploy container** -> **Service**.
3. Choose **Continuously deploy from a repository (source or function)** and click **Set up with Cloud Build**.
4. Connect your GitHub repository, select the target branch, and set **Build Type** to **Dockerfile** (`/Dockerfile`).
5. Configure service settings:
   - **Region**: `asia-south1` (Mumbai)
   - **Authentication**: **Allow unauthenticated invocations** (for public sprint showcase)
   - **Container Port**: `8080`
   - **Maximum number of instances**: `1` *(recommended so the in-memory `TrustedOpsStore` keeps WebSocket drop/reconnect recovery and pending approvals consistent across requests)*
6. Under **Variables & Secrets**:
   - Add environment variables: `REASONING_MODEL=gemini-4-neon`, `SUBTASK_MODEL=gemini-4-hydrogen`, `FALLBACK_MODEL=gemma-4-26b-a4b-it`, `LOG_LEVEL=INFO`, `DEFAULT_OPERATOR_ROLE=ops_manager`, `SHADOW_MODE_DEFAULT=true`. *(Do not add `PORT` here — Cloud Run injects `PORT` automatically from Container Port `8080`.)*
   - *(Optional — for Live Gemini 4 Mode)* Reference a Secret Manager secret as `GEMINI_API_KEY` (`gemini-api-key:latest`). Omit it to deploy in Zero-Config Offline Demo Mode.
7. Click **Create** — Cloud Build builds the image and Cloud Run publishes your HTTPS showcase URL.

### Option B — Google Cloud Shell (`gcloud run deploy`)

Open **Google Cloud Shell** in the Google Cloud Console, clone your repository, and run:

```bash
# 1. Enable required Google Cloud APIs
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com

# 2. (Optional — Live Gemini 4 Mode) Store your Gemini API key in Secret Manager
printf '%s' "$YOUR_GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=-
# Grant the Cloud Run runtime service account roles/secretmanager.secretAccessor if needed
```

**Deploy in Live Gemini 4 API Mode (with Secret Manager):**

```bash
gcloud run deploy vernacular-ops-copilot \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --port 8080 \
  --max-instances 1 \
  --set-env-vars "REASONING_MODEL=gemini-4-neon,SUBTASK_MODEL=gemini-4-hydrogen,FALLBACK_MODEL=gemma-4-26b-a4b-it,LOG_LEVEL=INFO,DEFAULT_OPERATOR_ROLE=ops_manager,SHADOW_MODE_DEFAULT=true" \
  --set-secrets "GEMINI_API_KEY=gemini-api-key:latest"
```

**Deploy in Zero-Config Offline Demo Mode (no API key / no Secret Manager needed):**

```bash
gcloud run deploy vernacular-ops-copilot \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --port 8080 \
  --max-instances 1 \
  --set-env-vars "REASONING_MODEL=gemini-4-neon,SUBTASK_MODEL=gemini-4-hydrogen,FALLBACK_MODEL=gemma-4-26b-a4b-it,LOG_LEVEL=INFO,DEFAULT_OPERATOR_ROLE=ops_manager,SHADOW_MODE_DEFAULT=true"
```

> **Important Cloud Run Notes:**
> - **Never set `PORT` inside `--set-env-vars`**: Cloud Run reserves `PORT` and injects it automatically from `--port 8080`.
> - **Why `--max-instances 1`?** The sprint showcase uses an in-memory singleton `TrustedOpsStore` with a single Uvicorn worker so WebSocket reconnects and REST approval decisions always hit consistent state. For multi-instance production scaling, move state to Cloud SQL / Firestore on Cloud Run or GKE.

---

## 8. API & WebSocket Endpoint Reference

### Static Routes

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the dark-themed Hindi/English web showcase (`static/index.html`, `200 OK`). |
| `GET` | `/static/styles.css` | Stylesheet for the dark-themed voice UI (`200 OK`). |
| `GET` | `/static/app.js` | Frontend voice, waveform, WebSocket, approval card, drawer, and eval runner controller (`200 OK`). |

### REST API Endpoints (12)

| Method | Path | Request / Query | Response Shape & Status Codes |
|---|---|---|---|
| `GET` | `/api/health` | — | `{"status": "ok", "service": "vernacular-ops-copilot", "live_ai_mode": bool, "models": {"reasoning": "gemini-4-neon", "subtask": "gemini-4-hydrogen", "fallback": "gemma-4-26b-a4b-it"}, "shadow_mode_default": bool, "default_operator_role": str}` |
| `GET` | `/api/context` | — | `{...store.get_read_only_context(), "metrics": store.get_metrics()}` (immutable read-only snapshot + live counters) |
| `POST` | `/api/reset` | — | Resets the in-memory `TrustedOpsStore`; returns `{"status": "reset", "context": ..., "metrics": ...}` |
| `GET` | `/api/recap` | `?language=hi-IN&session_id=morning-recap` | `RecapResponse` (`headline_hi: "आज का सारांश"`, `scheduled_time: "08:00"`, 3 pending payments, citations, quick actions) |
| `POST` | `/api/chat` | `ChatRequest` (`session_id`, `message`, `language`, `operator_role`, `operator_name`, `dry_run`, `interrupted_previous`) | `ChatResponse` (grounded reply, `execution_mode`, `citations`, `intent`, `guardrail_decision`, optional `approval_item`, `model_routing`) |
| `POST` | `/api/guardrails/propose` | `{"session_id": str, "operator_role": OperatorRole, "operator_name": str, "dry_run": bool, "proposal": ProposedToolIntent}` | `{"guardrail_decision": GuardrailDecision, "approval_item": ApprovalItem}` |
| `GET` | `/api/approvals` | — | `{"approvals": list[ApprovalItem], "metrics": dict[str, int]}` |
| `POST` | `/api/approvals/{approval_id}/decision` | `ApprovalDecisionRequest` (`decision`: `approve\|reject`, `operator_name`, `operator_role`, `note`, `dry_run`: bool default `true`) | `ApprovalDecisionResponse` (`200 OK`); maps unknown ID -> **`404`**, already finalized/blocked -> **`409`**, IAM / unauthorized write violation -> **`403`** |
| `GET` | `/api/audit` | `?limit=50` | `{"entries": list[AuditEntry], "metrics": dict[str, int], "summary": str, "summary_model": str}` |
| `GET` | `/api/session/{session_id}` | — | `{"session_id": str, "history": list[dict], "pending_approvals": list[ApprovalItem], "turn_count": int}` |
| `POST` | `/api/tts` | `{"text": str, "language": LanguageCode = "hi-IN"}` | `{"mode": "gemini_audio" \| "browser_speech_synthesis", "mime_type": str \| null, "audio_base64": str \| null, "model_used": str, "text": str, "language": str}` |
| `POST` | `/api/eval/run` | — | Runs `evals.sprint_eval.run_sprint_eval()` on an **isolated** store/engine (never mutating live demo state); returns `overall_pass`, `live_ai_mode`, `models`, `gates`, and `cases` |

### Resilient WebSocket Protocol (`WS /ws/voice/{session_id}`)

- **On Connect (Server -> Client)**: Immediately emits `{"type": "session_state", "session_id": str, "reconnected": bool, "history": list, "pending_approvals": list, "turn_count": int}`.

| Client -> Server Frame | Server -> Client Response Frame | Purpose |
|---|---|---|
| `{"type": "ping"}` | `{"type": "pong", "timestamp": str, "session_id": str}` | Connection keepalive / liveness check |
| `{"type": "resume"}` | `{"type": "session_state", "session_id": str, "reconnected": true, "history": list, "pending_approvals": list, "turn_count": int}` | Rehydrates conversation history and pending approvals after reconnect |
| `{"type": "barge_in", "reason": str}` | `{"type": "barge_in_ack", "session_id": str, "timestamp": str}` | Acknowledges mid-utterance user interruption |
| `{"type": "recap", "language": "hi-IN"}` | `{"type": "recap", "data": RecapResponse}` | Requests 08:00 Morning Recap over WebSocket |
| `{"type": "chat", "message": str, "language": "hi-IN", "operator_role": "ops_manager", "operator_name": str, "dry_run": bool, "interrupted_previous": bool}` | `{"type": "chat_response", "data": ChatResponse}` | Executes a bilingual voice/text turn through dual-model AI + guardrails |
| Invalid JSON or unknown `type` | `{"type": "error", "detail": str}` | Graceful protocol error handling without dropping the socket |

---

## 9. Project Structure

```text
gemini4/
├── app/
│   ├── __init__.py       # Package metadata
│   ├── config.py         # Pydantic Settings (models, PORT=8080, shadow mode, review limits)
│   ├── models.py         # Shared Pydantic schemas (OperatorRole, LanguageCode, Chat/Recap/Approval/Audit)
│   ├── store.py          # Thread-safe in-memory TrustedOpsStore (PAY-101..103, ALT-201..203, audit & executors)
│   ├── guardrails.py     # Deterministic 6-check GuardrailService, allowlist/forbidden lists, RBAC
│   ├── ai_engine.py      # Dual-model CopilotAIEngine (gemini-4-neon + gemini-4-hydrogen + offline fallback)
│   └── main.py           # FastAPI REST endpoints, WS /ws/voice/{session_id}, static serving & Cloud Logging JSON
├── static/
│   ├── index.html        # Dark-themed Hindi/English voice-first showcase UI
│   ├── styles.css        # Waveform, Morning Recap, Approve/Reject card & drawer styling
│   └── app.js            # Web Speech STT/TTS, barge-in, WebSocket recovery, Guardrail drawer & Sprint Eval UI
├── evals/
│   ├── __init__.py       # Evals package initializer
│   └── sprint_eval.py    # Synthetic bilingual/noisy evaluation suite (CLI & isolated API runner)
├── tests/
│   ├── test_guardrails.py    # Unit & security tests for 6 guardrail checks, RBAC & zero unauthorized writes
│   └── test_api_and_eval.py  # REST, WebSocket drop/reconnect, Demo Moment walkthrough & Sprint Eval tests
├── Dockerfile            # Single-container python:3.12-slim Cloud Run image (PORT=8080, non-root appuser)
├── requirements.txt      # Python runtime & test dependencies
├── .env.example          # Environment configuration template
└── README.md             # Setup, architecture, walkthrough, API reference & Cloud Run deployment guide
```

---

## 10. Pilot Path & Production Roadmap

1. **Vernacular Field Expansion**: Expand beyond Hindi (`hi-IN`), English (`en-IN`), and Hinglish (`hi-en`) to additional Indic languages (Marathi, Tamil, Telugu, Kannada, Gujarati) with domain-specific supply-chain and finance glossaries.
2. **Noisy-Audio & Weak-Network Benchmarking**: Stress-test voice capture across warehouse, cold-storage, and highway-corridor acoustic noise profiles alongside 3G/intermittent cellular packet loss using the WebSocket resume protocol.
3. **Shadow-Mode Rollout to Production Scale**: Run operators in reviewed shadow mode (`SHADOW_MODE_DEFAULT=true`) to validate real-world proposal precision before enabling live mutations, backed by **Cloud IAM**, **Cloud Logging / Telemetry**, persistent operational storage (Cloud SQL / Firestore), and **GKE** when scaling beyond single-instance Cloud Run sprint deployments.
