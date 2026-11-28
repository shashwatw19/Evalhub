# Architecture Gap Analysis & V1 Migration Plan

> **Scope**: Evolving the existing `evalhub` codebase (`src/evalhub/`) into **Agent Evaluation Platform V1** using a local Golden Dataset, black-box HTTP Agent integration, DeepEval + Custom Metrics, JSON result persistence, and HTML/PDF reporting—while preserving existing functionality.

---

## 1. Current Architecture

The existing repository (`evalhub/`) is a standalone local evaluation harness centered around JSONL datasets, JSON configs, SQLite persistence, and a Streamlit dashboard.

### 1.1 Modules (`src/evalhub/`)

| Module | Responsibility | Key Symbols |
|---|---|---|
| `models.py` | Canonical Pydantic domain contracts | `EvaluationCase`, `ToolCallRecord`, `EvidenceRecord`, `MetricResult`, `MetricStatus`, `HTTPAgentConfig`, `PythonAgentConfig`, `AgentRegistration`, `InvokableAgentRegistration`, `EvaluationConfig`, `RunSummary`, `ComparisonDiff` |
| `adapters.py` | Record normalization & adapter registry | `GenericAdapter`, `ADAPTER_REGISTRY`, `register_adapter`, `normalize_records` |
| `connectors.py` | Live HTTP (POST/GET) and Python callable invocation | `AgentResponse`, `create_agent`, `build_get_url`, `retrieve_registered_run`, `AgentExecutionError`, `AgentTimeoutError` |
| `metrics.py` | Deterministic and Gemini-backed DeepEval metrics | `EvalHubDeepEvalMetric`, `ExactMatchMetric`, `EvidenceReferenceValidityMetric`, `ToolCoverageMetric`, `ExplanationQualityMetric`, `GeminiJudgeMetric`, `METRIC_REGISTRY`, `get_metric_instance` |
| `runner.py` | End-to-end orchestration, SHA-256 provenance, DeepEval execution | `EvaluationRunner`, `compute_file_sha256`, `compute_comparison_fingerprint`, `_run_deepeval` |
| `storage.py` | SQLite persistence (schema v3), run retrieval, run comparison | `StorageEngine`, `save_run`, `compare_runs`, `save_agent`, `save_invokable_agent` |
| `cli.py` | `argparse` CLI entrypoint (`evalhub`) | `cmd_validate`, `cmd_run`, `cmd_compare`, `cmd_list_runs`, `cmd_agents`, `main` |
| `dashboard.py` | 4-tab Streamlit UI (`New evaluation`, `Agents`, `Runs`, `Compare`) | `render_run_list`, `render_run_detail` |

### 1.2 Services & APIs

- **Black-box HTTP Agent Invocation (`connectors.py`)**:
  - `POST` mode wraps input as `{config.input_field: input_value}` (defaults to `{"input": ...}`).
  - `GET` mode resolves `query_params` / `path_params` for read-only result retrieval (`AgentRegistration`).
  - Uses `urllib.request` with `_NoRedirect` handler, bounded timeouts, retry backoff on `429`/`5xx`, and `auth_env` bearer token lookup.
- **Trusted Python Callable (`connectors.py`)**: Dynamically imports `module:function` synchronously.
- **SQLite Storage Service (`storage.py`)**: Manages 4 tables (`runs`, `case_results`, `agent_revisions`, `invokable_agent_revisions`) in `evalhub.db`.
- **CLI & Dashboard**: Command-line (`evalhub`) and local Streamlit app (`127.0.0.1`).

### 1.3 Current Workflows

1. **Saved-Output Evaluation**: Load `.jsonl` -> normalize via `GenericAdapter` -> run DeepEval-wrapped metrics -> save to `evalhub.db`.
2. **Live Agent Evaluation**: Load `.jsonl` (`--input-only`) -> invoke `HTTPAgentConfig` or `PythonAgentConfig` per case -> evaluate metrics -> save to `evalhub.db`.
3. **Registered Results / Profiles**: Store agent configs in SQLite -> retrieve existing results via `GET` or run saved suites -> compare runs via `comparison_fingerprint`.

### 1.4 Dependencies (`pyproject.toml` / `requirements.txt`)

- `deepeval>=4.3.4` (locked `4.3.4` in `requirements-lock.txt`)
- `pydantic>=2.0.0`
- `streamlit>=1.30.0`
- `pytest>=7.0.0`
- Optional `[gemini]`: `google-genai>=1.0.0`
- **Missing for V1**: `pyyaml` (for `settings.yaml`), a lightweight PDF generator (`fpdf2` or `reportlab`), and `httpx`/`requests` (or stdlib `urllib`).

---

## 2. Gap Analysis

| Component | Current State | Target State (V1) | Gap | Required Change | Priority |
|---|---|---|---|---|---|
| **Dataset Format & Loader** | Loads `.jsonl` line-by-line via `EvaluationRunner.load_dataset()` using `case_id` | Loads JSON array (`data/golden_dataset.json`) with `scenario_id`, `input.alert_id`, `expected_output` (`root_cause`, `recommendations`, `findings`, `tools`) | No native JSON array loader; schema uses `case_id` and arbitrary `expected_output` instead of the Golden Dataset Contract | Add `app/datasets/loader.py`, `app/datasets/validator.py`, and `app/models/scenario.py` enforcing `scenario_id` as the sole evaluation identifier | **P0 (Critical)** |
| **Evaluation Identifier Rule** | Uses `case_id` across runner, storage, and comparison | Strictly uses `scenario_id` for lookup, evaluation, and reporting; `alert_id` is strictly agent input | No explicit separation/guard preventing `alert_id` from being used as an evaluation lookup key | Enforce `scenario_id` uniqueness and indexing in dataset loader/validator and runner; pass only `input` (`{"alert_id": ...}`) to the agent | **P0 (Critical)** |
| **Configuration Management** | JSON-only (`EvaluationConfig`), requiring `MetricConfig` objects | Simple YAML (`app/config/settings.yaml`) and JSON (`data/evaluation_config.json`) with `agent.endpoint`, `metrics` list, and `reports` flags | No YAML support; config schema coupled to `HTTPAgentConfig` (`url`, `input_field`, `MetricConfig` dicts) | Add YAML/JSON config loader supporting the simplified V1 `settings.yaml` schema while keeping `EvaluationConfig` intact | **P0 (Critical)** |
| **HTTP Agent Integration** | `HTTPAgentConfig` wraps body as `{input_field: value}` and extracts single `response_path` + `ToolCallRecord` list | `POST /investigate` with raw `{"alert_id": "..."}` body; parses structured response (`summary`, `findings`, `root_cause`, `recommendations`, `tool_calls`, `evidence_used`) | Payload wrapping breaks raw `{"alert_id": "..."}` endpoints; `tool_calls` may be string names rather than `ToolCallRecord` dicts | Add `app/agents/base.py` (`BaseAgent`) and `app/agents/http_agent.py` (`HTTPAgent`) posting `input` directly and returning `InvestigationResponse` | **P0 (Critical)** |
| **Custom Evaluation Metrics** | Generic `exact_match`, `tool_coverage`, `evidence_reference_validity`, `explanation_quality` (0.0–1.0 pass/fail) | Domain-aligned V1 metrics (0–100 scores): `root_cause_accuracy`, `recommendation_quality`, `findings_accuracy`, `tool_accuracy` | No structured field-level comparison for `root_cause`, `recommendations`, `findings`, or string-list `tools` | Implement 4 dedicated metric modules under `app/metrics/` returning normalized 0–100 scores and diagnostics | **P0 (Critical)** |
| **DeepEval Metrics** | `GeminiJudgeMetric` wraps `AnswerRelevancy`, `Faithfulness`, and `GEval` (requires `GOOGLE_API_KEY` / Vertex AI) | DeepEval `GEval` (root cause, findings, recommendations) and `HallucinationMetric` | `HallucinationMetric` is not integrated; DeepEval metrics crash without Gemini credentials | Implement `app/metrics/deepeval_metrics.py` supporting `GEval` & `HallucinationMetric` with LLM judge when configured and deterministic offline fallback when no API key is present | **P0 (Critical)** |
| **Score Aggregation** | Counts `passed`, `failed`, `error`, `not_applicable`, `safety_failures`; no 0–100 numeric score rollup | Numeric 0–100 scores per metric, per scenario, per metric breakdown, and run-level `Overall Score` + Pass/Fail | No numeric score aggregation or metric-level average breakdown | Implement `ScoreAggregator` inside `app/runner/evaluation_runner.py` | **P0 (Critical)** |
| **Result Storage** | Persists to SQLite `evalhub.db` (`runs` and `case_results` tables) | Persists run JSON files to `results/runs/run_001.json` (while optionally preserving SQLite compatibility) | No structured JSON run artifact export in `results/runs/` | Add deterministic JSON run writer (`results/runs/run_XXX.json`) in runner/storage | **P0 (Critical)** |
| **HTML & PDF Reporting** | Only terminal stdout (`cli.py`) and interactive Streamlit (`dashboard.py`) | Self-contained HTML (`results/reports/run_001.html`) and PDF (`results/reports/run_001.pdf`) reports with Summary, Scenario View, and Metric Breakdown | No static HTML or PDF report generation | Add `app/reports/report_generator.py`, `html_report.py`, and `pdf_report.py` | **P0 (Critical)** |
| **Project Entrypoint & Layout** | `src/evalhub/cli.py` (`evalhub run ...`) | Clean `main.py` entrypoint + flat `app/` module tree + `data/` + `results/` | Current layout mixes registry/dashboard/comparison with core runner | Add `app/`, `data/`, `results/`, `docs/`, and `main.py` alongside preserved `src/evalhub/` | **P1 (High)** |

---

## 3. Technical Debt Identified

1. **Tight Coupling in `runner.py` and `storage.py`**:
   - `EvaluationRunner` directly instantiates `StorageEngine(evalhub.db)`, computes comparison fingerprints, manages DeepEval settings locks, and performs agent invocation, dataset loading, and evaluation in a single 280-line `run_evaluation()` method.
   - Registry models (`AgentRegistration`, `InvokableAgentRegistration`) are embedded directly inside `models.py` and `storage.py` (schema v3), coupling simple evaluation runs to SQLite schema migrations.
2. **Hardcoded Logic**:
   - `EvaluationRunner.load_dataset` assumes `.jsonl` format only.
   - `HTTPAgentConfig` hardcodes `{config.input_field: input_value}` envelope wrapping and rejects `query_params`/`path_params` on `POST`.
   - `metrics.py` hardcodes Gemini (`GOOGLE_API_KEY` / Vertex AI) as the sole LLM judge provider in `_make_gemini_metric()`, preventing standard `OPENAI_API_KEY` or offline execution of DeepEval metrics without editing source code.
   - `runner.py` hardcodes `metric_versions = {m.name: "3.0.0"}`.
3. **Missing Abstractions**:
   - No `BaseAgent` / `AgentAdapter` interface separating agent transport from response normalization (needed for V4).
   - No `ReportGenerator` / exporter abstraction (currently only stdout and Streamlit).
   - No `ScoreAggregator` separating individual metric measurement from run/scenario scoring.
   - No dataset provider abstraction (`EvaluationDataProvider` planned for V3).
4. **Scalability & Operational Concerns**:
   - Sequential HTTP agent calls in `runner.py` without connection pooling (opens a new `urllib` connection per case).
   - DeepEval global `settings` mutation requires `_DEEPEVAL_EVALUATION_LOCK` in `runner.py`.
   - Windows/Python 3.14 environment lacks pre-installed `deepeval`/`streamlit` in the global interpreter unless a `.venv` is provisioned.

---

## 4. Refactoring Strategy

To honor the constraints (**preserve existing functionality**, **prefer incremental refactoring**, **do not rewrite the project**, **keep architecture flat and simple**):

1. **Preserve `src/evalhub/` & Existing Tests**: Keep all existing modules (`adapters.py`, `cli.py`, `connectors.py`, `dashboard.py`, `metrics.py`, `models.py`, `runner.py`, `storage.py`) and existing `tests/test_*.py` working without breaking changes.
2. **Introduce Clean V1 Application Layer (`app/`)**: Build the target V1 folder structure (`app/models/`, `app/datasets/`, `app/agents/`, `app/metrics/`, `app/runner/`, `app/reports/`, `app/config/`) and `main.py` at the project root (`evalhub/`).
3. **Zero Unnecessary Layers**:
   - Keep `BaseAgent` minimal (`invoke(input_payload) -> InvestigationResponse`) so V4 adapters plug in cleanly later without over-engineering today.
   - Keep dataset loading/validation focused strictly on the V1 Golden Dataset Contract (`scenario_id`, `input.alert_id`, `expected_output`), ready for a V3 `EvaluationDataProvider` interface later.
   - Keep `results/runs/*.json` schema self-contained so V2 benchmarking/comparison can diff two run JSONs directly without database lock-in.
4. **Telemetry & Offline Safety**: Reuse EvalHub's `DEEPEVAL_TELEMETRY_OPT_OUT=1` pattern and provide deterministic offline scoring + explicit fallback when LLM judge credentials are absent, while invoking real DeepEval `GEval` and `HallucinationMetric` when credentials/models are available.

---

## 5. Updated Folder Structure

```text
evalhub/
├── ARCHITECTURE_GAP_ANALYSIS.md
├── main.py
├── requirements.txt
├── pyproject.toml
├── README.md
├── app/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── settings.yaml
│   ├── models/
│   │   ├── __init__.py
│   │   ├── scenario.py
│   │   ├── agent_response.py
│   │   └── evaluation_result.py
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── validator.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── http_agent.py
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── deepeval_metrics.py
│   │   ├── root_cause_accuracy.py
│   │   ├── recommendation_quality.py
│   │   ├── findings_accuracy.py
│   │   └── tool_accuracy.py
│   ├── runner/
│   │   ├── __init__.py
│   │   └── evaluation_runner.py
│   └── reports/
│       ├── __init__.py
│       ├── report_generator.py
│       ├── html_report.py
│       └── pdf_report.py
├── data/
│   ├── golden_dataset.json
│   └── evaluation_config.json
├── results/
│   ├── runs/
│   │   └── run_001.json
│   └── reports/
│       ├── run_001.html
│       └── run_001.pdf
├── docs/
│   └── V1_ARCHITECTURE.md
├── src/evalhub/              # Preserved legacy/core EvalHub package
├── examples/                 # Preserved existing examples
└── tests/                    # Existing tests + new V1 platform tests
```

---

## 6. Evaluation Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    participant CLI as main.py / CLI
    participant CFG as Config Loader (settings.yaml)
    participant DS as Dataset Loader & Validator
    participant RUN as EvaluationRunner
    participant HTTP as HTTPAgent
    participant AGENT as Black-Box Agent API (/investigate)
    participant MET as Metrics Engine (Custom + DeepEval)
    participant AGG as Score Aggregator
    participant OUT as Result Storage & Report Generator

    CLI->>CFG: Load settings.yaml / evaluation_config.json
    CFG-->>CLI: PlatformConfig (endpoint, metrics, reports)
    CLI->>RUN: run(dataset_path, config)
    RUN->>DS: load_and_validate("data/golden_dataset.json")
    DS-->>RUN: scenarios keyed by scenario_id

    loop For each scenario (identified by scenario_id)
        Note over RUN,AGENT: alert_id is sent to Agent; scenario_id stays the eval key
        RUN->>HTTP: invoke({"alert_id": scenario.input.alert_id})
        HTTP->>AGENT: POST /investigate {"alert_id": "ALT-123"}
        AGENT-->>HTTP: JSON {summary, findings, root_cause, recommendations, tool_calls, evidence_used}
        HTTP-->>RUN: InvestigationResponse

        RUN->>DS: Lookup expected_output by scenario_id
        DS-->>RUN: ExpectedOutput (root_cause, recommendations, findings, tools)

        RUN->>MET: Evaluate custom metrics + DeepEval (GEval, Hallucination)
        MET-->>RUN: MetricScores (0-100) + Pass/Fail + Explanations
    end

    RUN->>AGG: Aggregate scenario scores, metric breakdown, overall_score
    AGG-->>RUN: EvaluationRunResult
    RUN->>OUT: Save results/runs/run_001.json
    RUN->>OUT: Generate results/reports/run_001.html & run_001.pdf
    OUT-->>CLI: Run Summary & Output Paths
```

---

## 7. Migration Plan

### Phase 1: Foundation & Contracts (V1 Core Data + Config + Agent Client)
- **Scope**:
  - Create `app/models/` (`scenario.py`, `agent_response.py`, `evaluation_result.py`).
  - Create `app/config/settings.yaml`, `data/evaluation_config.json`, and config loader.
  - Create `app/datasets/loader.py` and `validator.py` with strict `scenario_id` keying and `golden_dataset.json` schema validation.
  - Create `app/agents/base.py` and `app/agents/http_agent.py` supporting direct JSON `POST /investigate` payloads (`{"alert_id": "..."}`) and normalizing `InvestigationResponse`.
- **Effort**: ~0.5 day.
- **Dependencies**: `pydantic>=2.0`, `pyyaml>=6.0`.
- **Risks**: Agent API response variants (e.g., `tool_calls` returned as strings vs dicts, missing optional fields). Mitigated by Pydantic validators normalizing both shapes.

### Phase 2: Metrics Engine, Runner & Reporting (V1 Execution + Exports)
- **Scope**:
  - Implement custom metrics (`root_cause_accuracy`, `recommendation_quality`, `findings_accuracy`, `tool_accuracy`).
  - Implement DeepEval wrapper (`deepeval_metrics.py`) for `GEval` (root cause, findings, recommendations) and `HallucinationMetric`, with automatic LLM judge integration when API keys are set and deterministic offline fallback when running locally without keys.
  - Implement `app/runner/evaluation_runner.py` with `ScoreAggregator` and sequential `run_XXX.json` persistence in `results/runs/`.
  - Implement `app/reports/` (`html_report.py`, `pdf_report.py`, `report_generator.py`) and `main.py` (including an optional `--mock-agent` / local test server demo mode for verification).
- **Effort**: ~1 day.
- **Dependencies**: `deepeval>=4.3.4`, pure-Python PDF 1.4 generator (avoiding native/Cython DLL dependencies like `weasyprint` or `fontTools` that can be blocked by Windows Application Control).
- **Risks**:
  - DeepEval requires an LLM key (`OPENAI_API_KEY` or `GOOGLE_API_KEY`) for live LLM judging; running offline without keys would fail unless gracefully handled. Mitigated with dual-mode support (real DeepEval LLM judge when configured + deterministic offline mode with clear diagnostic tags).
  - Windows PDF library issues (`weasyprint` requires GTK DLLs). Mitigated by using pure-Python `fpdf2` (or `reportlab`).

### Phase 3: Verification, Example Run, Documentation & Legacy Preservation
- **Scope**:
  - Create realistic `data/golden_dataset.json` and `data/evaluation_config.json`.
  - Add comprehensive unit & integration tests in `tests/test_v1_*.py` (covering dataset validation, `scenario_id` lookup rule, HTTP agent mock server, all custom metrics, DeepEval metric integration, runner, JSON/HTML/PDF report outputs) while keeping all existing `tests/test_*.py` passing.
  - Execute an end-to-end V1 example evaluation run generating `results/runs/run_001.json`, `results/reports/run_001.html`, and `results/reports/run_001.pdf`.
  - Update `README.md` and create `docs/V1_ARCHITECTURE.md`.
- **Effort**: ~0.5 day.
- **Dependencies**: Phases 1 & 2 complete; `pytest`.
- **Risks**: Python environment differences across machines. Mitigated by pinning clean cross-platform dependencies in `requirements.txt` and `pyproject.toml`.
