# EvalHub Configuration Guide

This guide explains how to install, configure, and run **EvalHub** — covering both the **Agent Evaluation Platform V1** (`main.py`, `app/`, `data/`) and the **EvalHub Core CLI & Dashboard** (`evalhub`, `src/evalhub/`).

---

## 1. Prerequisites & Installation

### Requirements

- **Python**: `>= 3.10`
- **OS**: Windows (PowerShell examples below), macOS, or Linux
- **Optional LLM Credentials**: `OPENAI_API_KEY` or `GOOGLE_API_KEY` (or Vertex AI ADC) only if running LLM-backed DeepEval metrics (`GEval`, `HallucinationMetric`, or Gemini judges). Deterministic metrics and offline heuristics run without external API keys.

### Setup Virtual Environment

From the `evalhub/` project root:

```powershell
# Using standard Python venv
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .

# Or using uv
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e .
```

Optional Gemini judge dependencies (for `GeminiModel` / Vertex AI):

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[gemini]"
```

Verify installation:

```powershell
.\.venv\Scripts\python.exe main.py --help
.\.venv\Scripts\evalhub.exe --help
.\.venv\Scripts\python.exe -m pytest tests/test_v1_platform.py -v
```

---

## 2. Environment Variables

Store secrets and environment-specific settings in environment variables—never hardcode API keys or tokens inside YAML, JSON configs, or datasets.

| Variable | Used By | Purpose | Default |
|---|---|---|---|
| `OPENAI_API_KEY` | V1 DeepEval (`GEval`, `Hallucination`) | Enables OpenAI-backed DeepEval judge when `judge.provider` is `auto` or `openai` | Unset (offline fallback) |
| `GOOGLE_API_KEY` | V1 DeepEval & Core CLI | Enables Gemini API judge (`GeminiModel`) | Unset |
| `GOOGLE_GENAI_USE_VERTEXAI` | V1 DeepEval & Core CLI | Set `"true"` to route Gemini judge calls through Vertex AI | `"false"` |
| `GOOGLE_CLOUD_PROJECT` | Vertex AI Judge | GCP project ID (required when `GOOGLE_GENAI_USE_VERTEXAI=true`) | Unset |
| `GOOGLE_CLOUD_LOCATION` | Vertex AI Judge | GCP location, e.g. `global` or `us-central1` | Unset |
| `EVALHUB_DB` | Core Dashboard (`dashboard.py`) | SQLite database path used by the Streamlit UI | `"evalhub.db"` |
| `<agent.auth_env>` | V1 & Core HTTP Agents | Bearer token (or custom header secret) sent to the agent endpoint | Unset |

PowerShell example:

```powershell
$env:OPENAI_API_KEY = "<your-openai-key>"
# Or for Gemini:
$env:GOOGLE_API_KEY = "<your-gemini-key>"
# Optional Agent API Bearer Token:
$env:AGENT_API_TOKEN = "<your-agent-token>"
```

---

## 3. Agent Evaluation Platform V1 Configuration

V1 supports both **YAML** (`app/config/settings.yaml`) and **JSON** (`data/evaluation_config.json`) configuration files validated by `PlatformConfig` (`app/config/loader.py`).

### 3.1 Required YAML Format (`app/config/settings.yaml`)

Minimal required format:

```yaml
agent:
  type: http
  endpoint: "http://localhost:8000/investigate"

metrics:
  - root_cause_accuracy
  - recommendation_quality
  - findings_accuracy
  - hallucination

reports:
  html: true
  pdf: true
```

Full YAML format with all supported options and defaults:

```yaml
agent:
  type: http
  endpoint: "http://localhost:8000/investigate"
  timeout_seconds: 30.0     # > 0 and <= 300
  retries: 0                # 0 to 3 (retries on 429, 5xx, or network errors)
  auth_env: null            # Optional env var name holding API token
  auth_header: "Authorization"
  auth_prefix: "Bearer "

metrics:
  - root_cause_accuracy
  - recommendation_quality
  - findings_accuracy
  - tool_accuracy
  - hallucination
  # Optional DeepEval GEval metrics:
  # - geval
  # - geval_root_cause
  # - geval_findings
  # - geval_recommendations

reports:
  html: true
  pdf: true

pass_threshold: 70.0        # Overall & default metric pass threshold (0.0 - 100.0)

metric_thresholds:          # Optional per-metric overrides (0.0 - 100.0)
  tool_accuracy: 80.0

judge:
  enabled: null             # null = auto-detect API keys; false = force offline heuristics
  provider: "auto"          # "auto" | "openai" | "gemini"
  model: null               # e.g. "gpt-4o-mini" or "gemini-2.0-flash"
```

### 3.2 Equivalent JSON Format (`data/evaluation_config.json`)

```json
{
  "agent": {
    "type": "http",
    "endpoint": "http://localhost:8000/investigate",
    "timeout_seconds": 30,
    "retries": 0
  },
  "metrics": [
    "root_cause_accuracy",
    "recommendation_quality",
    "findings_accuracy",
    "tool_accuracy",
    "hallucination"
  ],
  "reports": {
    "html": true,
    "pdf": true
  },
  "pass_threshold": 70.0
}
```

### 3.3 Supported V1 Metrics

| Metric Key | Category | Compares | Mode |
|---|---|---|---|
| `root_cause_accuracy` | Custom | `expected_output.root_cause` vs `actual.root_cause` | Deterministic (0–100) |
| `recommendation_quality` | Custom | `expected_output.recommendations` vs `actual.recommendations` | Deterministic (0–100) |
| `findings_accuracy` | Custom | `expected_output.findings` vs `actual.findings` | Deterministic (0–100) |
| `tool_accuracy` | Custom | `expected_output.tools` vs `actual.tool_calls` | Deterministic F1 (0–100) |
| `hallucination` | DeepEval | Claims vs `evidence_used` / context (`HallucinationMetric`) | LLM if configured, else offline grounding heuristic |
| `geval` | DeepEval | Overall `root_cause`, `findings`, `recommendations` (`GEval`) | LLM if configured, else offline heuristic |
| `geval_root_cause` | DeepEval | `root_cause` rubric (`GEval`) | LLM if configured, else offline heuristic |
| `geval_findings` | DeepEval | `findings` rubric (`GEval`) | LLM if configured, else offline heuristic |
| `geval_recommendations` | DeepEval | `recommendations` rubric (`GEval`) | LLM if configured, else offline heuristic |

---

## 4. Golden Dataset Contract (`data/golden_dataset.json`)

The Golden Dataset must be a **non-empty JSON array** of scenario objects validated by `GoldenScenario` (`app/models/scenario.py`):

```json
[
  {
    "scenario_id": "SCEN_01_SPEND_BARRIER",
    "input": {
      "alert_id": "ALT-123"
    },
    "expected_output": {
      "root_cause": "Spend threshold too high",
      "recommendations": [
        "Reduce threshold to ₹500"
      ],
      "findings": [
        "Average spend is below threshold"
      ],
      "tools": [
        "campaign_tool",
        "transaction_tool"
      ]
    }
  }
]
```

### Schema & Identifier Rules

- `scenario_id` *(string, required, unique)*: **Primary evaluation identifier**. Used to index golden records, store results, and report outcomes.
- `input.alert_id` *(string, required)*: Sent exclusively as the HTTP request body (`{"alert_id": "ALT-123"}`) to the agent. **Never used for evaluation lookups.**
- `expected_output.root_cause` *(string, required)*: Ground-truth root cause.
- `expected_output.recommendations` *(array of strings, optional)*: Ground-truth recommendations.
- `expected_output.findings` *(array of strings, optional)*: Ground-truth findings.
- `expected_output.tools` *(array of strings, optional)*: Expected tool names.
- Extra undocumented fields are rejected (`extra="forbid"`).

---

## 5. Black-Box HTTP Agent Contract

The client-owned agent endpoint must accept HTTP `POST` JSON requests and return a JSON object:

**Request (`POST <agent.endpoint>`):**

```json
{
  "alert_id": "ALT-123"
}
```

**Expected Response (`200 OK`, `application/json`):**

```json
{
  "summary": "Conversion drop traced to minimum spend barrier.",
  "findings": [
    "Average spend is below threshold"
  ],
  "root_cause": "Spend threshold too high",
  "recommendations": [
    "Reduce threshold to ₹500"
  ],
  "tool_calls": [
    "campaign_tool",
    "transaction_tool"
  ],
  "evidence_used": [
    "Average spend is ₹320 vs ₹1000 threshold."
  ]
}
```

> `tool_calls` accepts either tool name strings (`["campaign_tool"]`) or objects with a `name` key (`[{"name": "campaign_tool", "status": "success"}]`).

---

## 6. Running V1 Evaluations

Start your agent (or the bundled mock agent for local verification):

```powershell
.\.venv\Scripts\python.exe examples\v1_mock_agent_server.py
```

Run the V1 evaluation pipeline in another terminal:

```powershell
.\.venv\Scripts\python.exe main.py --dataset data\golden_dataset.json --config app\config\settings.yaml
```

CLI options for `main.py`:

| Flag | Default | Description |
|---|---|---|
| `--dataset` | `data/golden_dataset.json` | Path to Golden Dataset JSON file |
| `--config` | `app/config/settings.yaml` | Path to YAML or JSON config file |
| `--run-id` | Auto (`run_001`, `run_002`, ...) | Explicit run identifier |
| `--runs-dir` | `results/runs` | Output directory for `<run_id>.json` |
| `--reports-dir` | `results/reports` | Output directory for `<run_id>.html` and `<run_id>.pdf` |
| `--scenario-id` | All scenarios | Run only the specified `scenario_id` (repeatable) |

Example for a single scenario:

```powershell
.\.venv\Scripts\python.exe main.py --dataset data\golden_dataset.json --config app\config\settings.yaml --scenario-id SCEN_01_SPEND_BARRIER
```

Exit codes: `0` when all scenarios pass (`overall_score >= pass_threshold` and no errors); `1` if one or more scenarios fail.

---

## 7. Legacy / Core `evalhub` CLI & Dashboard Configuration

For JSONL saved-output evaluation, SQLite run comparison (`evalhub.db`), registered GET result APIs, or the Streamlit dashboard (`src/evalhub/`), use the JSON configuration format (`EvaluationConfig`):

### 7.1 Saved-Output Config (`examples/generic/config.json`)

```json
{
  "adapter": "generic",
  "metrics": [
    {"name": "exact_match", "threshold": 1.0, "required": true}
  ]
}
```

### 7.2 Live HTTP Agent Config (Core CLI)

```json
{
  "agent": {
    "type": "http",
    "method": "POST",
    "url": "https://agent.example.com/invoke",
    "input_field": "prompt",
    "response_path": "result.answer",
    "tool_calls_path": "result.tools",
    "retrieval_context_path": "result.context",
    "auth_env": "AGENT_API_TOKEN",
    "timeout_seconds": 30,
    "retries": 0
  },
  "judge_enabled": false,
  "metrics": [
    {"name": "exact_match", "threshold": 1.0, "required": true}
  ]
}
```

### 7.3 Core CLI & Dashboard Commands

```powershell
# Validate JSONL dataset
.\.venv\Scripts\evalhub.exe validate --dataset examples\generic\cases.jsonl

# Run evaluation and store in evalhub.db
.\.venv\Scripts\evalhub.exe run --dataset examples\generic\cases.jsonl --config examples\generic\config.json --label baseline

# List & compare runs
.\.venv\Scripts\evalhub.exe list-runs
.\.venv\Scripts\evalhub.exe compare --baseline <run-1> --candidate <run-2>

# Launch local Streamlit dashboard (bind to localhost only)
.\.venv\Scripts\streamlit.exe run src\evalhub\dashboard.py --server.address 127.0.0.1
```
