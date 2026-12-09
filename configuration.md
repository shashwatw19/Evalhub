# Agent Evaluation Platform — Configuration & Setup Guide

This guide covers installing, configuring, and running the consolidated **Agent Evaluation Platform** (`app/`, [main.py](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/main.py)) powered by **FastAPI**, a **single `asyncio.Queue` background worker**, **DeepEval `GEval`**, **BigQuery**, and **Cloud Storage** (with a local dev/test backend).

---

## 1. Prerequisites & Installation

- **Python:** `>= 3.10`
- **Core Dependencies:** `fastapi`, `uvicorn`, `python-multipart`, `pydantic`, `pyyaml`, `deepeval`, `httpx`, `google-cloud-bigquery`, `google-cloud-storage`, `google-genai`

Install from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Verify the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 2. Environment Variables & Secrets

Never store API keys or agent tokens in YAML configs, JSON files, uploaded skills, or BigQuery rows.

### 2.1 LLM Judge Credentials (Approved Providers)

Set credentials for the provider configured in `judge.provider` (`app/config/settings.yaml`):

| Provider | Environment Variables | Notes |
|---|---|---|
| `gemini` *(default)* | `GOOGLE_API_KEY` | Or set `GOOGLE_GENAI_USE_VERTEXAI=true`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` |
| `openai` | `OPENAI_API_KEY` | Uses `judge.model` (default `gpt-4o-mini`) |
| `groq` | `GROQ_API_KEY` | Uses `judge.model` (default `llama-3.3-70b-versatile`) |
| `grok` | `XAI_API_KEY` or `GROK_API_KEY` | Uses `judge.model` (default `grok-3`) |

PowerShell example:

```powershell
$env:GOOGLE_API_KEY = "<your-gemini-api-key>"
```

### 2.2 Storage & Config Overrides

| Variable | Purpose | Default |
|---|---|---|
| `EVALHUB_CONFIG` | Path to YAML/JSON platform config | `app/config/settings.yaml` |
| `EVALHUB_STORAGE_BACKEND` | `local` (in-memory + temp staging) or `gcp` (BigQuery + GCS) | `local` |
| `GCP_PROJECT_ID` | GCP project ID (required when `backend=gcp`) | Unset |
| `BIGQUERY_DATASET` | BigQuery dataset name | `agent_evaluation` |
| `GCS_BUCKET` | Cloud Storage bucket for skills, references, and ephemeral staging | Unset |

### 2.3 Agent Secret References (`secret_ref`)

Agent registrations accept a `secret_ref` rather than raw tokens:
- **Local / Dev:** `env://AGENT_API_TOKEN` (reads `os.environ["AGENT_API_TOKEN"]` at invocation time)
- **GCP Production:** `projects/<project>/secrets/<secret_name>/versions/latest` (resolved via Google Cloud Secret Manager; requires `google-cloud-secret-manager` and IAM Secret Accessor permission)

---

## 3. Platform Configuration (`app/config/settings.yaml`)

Default configuration in [app/config/settings.yaml](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/app/config/settings.yaml):

```yaml
storage:
  backend: "local"              # "local" | "gcp"
  gcp_project_id: null
  bigquery_dataset: "agent_evaluation"
  gcs_bucket: null
  staging_ttl_seconds: 3600

judge:
  enabled: true
  provider: "gemini"            # "gemini" | "openai" | "groq" | "grok" | "auto"
  approved_providers:
    - "gemini"
    - "openai"
    - "groq"
    - "grok"
  model: "gemini-2.0-flash"
  pass_threshold: 0.7           # Normalized 0.0 - 1.0 G-Eval threshold
  rubric_version: "geval_v1"

reference_selection:
  max_examples: 3               # Bounded historical examples per test case
  policy_version: "metadata_case_type_v1"

security:
  max_upload_bytes: 10485760    # 10 MB upload limit
  allowed_agent_hosts: []       # Populate with approved hostnames in production
  allow_private_network: true   # Set false in production to block localhost/private IPs
  default_timeout_seconds: 30.0
  max_retries: 1
```

### Switching to GCP Production Mode (BigQuery + Cloud Storage)

1. Provision a BigQuery dataset (`<project_id>.agent_evaluation`) and GCS bucket (`<bucket>`).
2. Configure a GCS lifecycle rule on prefix `staging/` (e.g., delete objects older than 1 day) as a TTL backstop.
3. Grant the service account BigQuery Data Editor / Job User on `agent_evaluation`, Storage Object Admin on the bucket, and Secret Manager Secret Accessor where needed.
4. Set environment variables:

```powershell
$env:EVALHUB_STORAGE_BACKEND = "gcp"
$env:GCP_PROJECT_ID = "your-gcp-project"
$env:BIGQUERY_DATASET = "agent_evaluation"
$env:GCS_BUCKET = "your-eval-artifacts-bucket"
```

On startup, `BigQueryMetadataStore.ensure_schema()` creates all 6 tables (`agent_versions`, `skill_versions`, `dataset_versions`, `reference_cases`, `evaluation_runs`, `evaluation_results`) with date partitioning and clustering—and **no** `test_cases` table.

---

## 4. Starting the Application

### 4.1 Start the Mock Agent Server (Local Testing)

For local testing of both the standard contract (`POST /investigate`) and the mock Fraud Copilot contract (`POST /api/copilot/investigate`, including `ERROR`, `BLOCKED`, and `CLARIFICATION_NEEDED`):

```powershell
.\.venv\Scripts\python.exe examples\v1_mock_agent_server.py
```

### 4.2 Start the FastAPI Platform + Single `asyncio.Queue` Worker

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

- **Web UI:** Open `http://127.0.0.1:8000/` in your browser.
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Check:** `GET http://127.0.0.1:8000/health`

---

## 5. Step-by-Step Setup Workflow

Follow steps 1–4 in order via the **Web UI** or **REST API**.

### Step 1: Register an Agent (`POST /api/v1/agents`)

Supported `adapter_type` values:
- `http`: Standard contract (`POST {"input": ...}` → `{"output": ...}`)
- `fraud_copilot`: Mock Fraud Copilot contract (`POST /api/copilot/investigate`), explicitly handling `ERROR`, `BLOCKED`, and `CLARIFICATION_NEEDED`
- `submitted`: Offline evaluation of pre-recorded `actual_output` values (no `endpoint` needed)

Example registration (`fraud_copilot`):

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/agents" `
  -ContentType "application/json" `
  -Body '{
    "agent_id": "fraud-copilot",
    "name": "Fraud Copilot",
    "adapter_type": "fraud_copilot",
    "endpoint": "http://127.0.0.1:8080/api/copilot/investigate",
    "secret_ref": null,
    "timeout_seconds": 30.0,
    "retries": 0
  }'
```

Each `POST /api/v1/agents` with the same `agent_id` appends an immutable `version` (`1, 2, ...`).

### Step 2: Upload an Agent Skill / Playbook (`POST /api/v1/skills`)

Skills are optional **Markdown (`.md`) or YAML (`.yaml` / `.yml`)** reference documents used solely as context for the `GEval` judge (never executed as code; the platform rubric always takes precedence).

Sample file: [data/fraud_skill.yaml](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/data/fraud_skill.yaml).

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/skills" `
  -F "skill_id=fraud-playbook" `
  -F "name=Fraud Investigation Playbook" `
  -F "file=@data/fraud_skill.yaml"
```

### Step 3: Upload Reviewed Historical Reference Cases (`POST /api/v1/reference-datasets`)

Upload **JSON or CSV** containing prior reviewed decisions. Full investigation contents are stored in Cloud Storage (or local blob root); BigQuery `reference_cases` stores only metadata, cutoff dates, and object/record locators.

Required columns/fields per record:
- `case_id` (unique string)
- `case_type` (string used for initial metadata matching)
- `case_date` (`YYYY-MM-DD`)
- `reviewed_at` (`YYYY-MM-DD`, must be strictly `< evaluation_cutoff` to be eligible)
- `evidence` (string or JSON)
- `reviewed_outcome` (string)
- `reviewed_reason` (string)
- `approved` (boolean, default `true`)

Sample file: [data/historical_cases.json](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/data/historical_cases.json).

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/reference-datasets" `
  -F "dataset_id=fraud-history" `
  -F "file=@data/historical_cases.json"
```

### Step 4: Prepare & Run Ephemeral Test Cases (`POST /api/v1/runs`)

Upload **JSON or CSV** test cases. Required fields per record:
- `test_id` (unique string)
- `case_type` (string)
- `evaluation_cutoff` (`YYYY-MM-DD`)
- `agent_input` (string or JSON object, e.g. `{"alert_id": "SYN-001"}`)
- `case_evidence` *(optional; missing/blank triggers `needs_review`)*
- `expected_output` *(optional; if omitted, G-Eval grades consistency against `case_evidence` and rules)*
- `expected_label` *(optional; used in-memory for `label_match` and `unsafe_CLEAR`, never persisted)*
- `actual_output` *(required when `mode=submitted`)*

Sample file: [data/synthetic_test_cases.json](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/data/synthetic_test_cases.json).

Start a **live** run:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/runs" `
  -F "mode=live" `
  -F "agent_id=fraud-copilot" `
  -F "skill_id=fraud-playbook" `
  -F "reference_dataset_id=fraud-history" `
  -F "test_dataset_id=synthetic-tests" `
  -F "file=@data/synthetic_test_cases.json"
```

Start a **submitted-output** run (evaluates `actual_output` without calling an endpoint):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/runs" `
  -F "mode=submitted" `
  -F "skill_id=fraud-playbook" `
  -F "reference_dataset_id=fraud-history" `
  -F "test_dataset_id=offline-tests" `
  -F "file=@your_submitted_tests.csv"
```

---

## 6. Inspecting Progress, Results, and Cancellation

- **Live progress & run summary:** `GET /api/v1/runs/{run_id}` (serves live worker counters while executing and finalized summary once complete)
- **Per-case results:** `GET /api/v1/runs/{run_id}/results` (returns `test_id`, `agent_output`, `score`, `reason`, `status`, `selected_reference_ids`, `label_match`, `unsafe_clear`, `duration_ms`, `error_message`, and pinned `versions`)
- **Cancel queued/running job:** `POST /api/v1/runs/{run_id}/cancel`

---

## 7. Security & Non-Retention Guarantees

1. **No Persistent Test Payloads:** `agent_input`, `case_evidence`, `expected_output`, and `expected_label` are never persisted to BigQuery or permanent Cloud Storage. Exact replay requires re-uploading the test file (verified against `test_dataset_hash`).
2. **Automatic Staging Cleanup:** Uploaded test files are staged temporarily under `staging/<run_id>/` and deleted in a `finally` block on completion, failure, or cancellation, with `staging_ttl_seconds` cleanup on startup.
3. **DeepEval Isolation:** During `GEval.measure()`, `DEEPEVAL_TELEMETRY_OPT_OUT=1`, `CONFIDENT_API_KEY=None`, and `DEEPEVAL_FILE_SYSTEM="READ_ONLY"` are enforced under `_DEEPEVAL_EVALUATION_LOCK`.
4. **Leakage & Prompt-Injection Guards:** Only `approved=true` historical cases with `reviewed_at < evaluation_cutoff` and `case_id != test_id` are selected, and uploaded skills, historical examples, and agent outputs are wrapped in explicit untrusted-data boundary markers.
