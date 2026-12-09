# Agent Evaluation Platform

An independent platform for evaluating AI agent outputs using **DeepEval `GEval`** and an approved LLM judge, consolidated exclusively in `app/` and [main.py](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/main.py).

## Key Capabilities

- **Web UI & FastAPI API:** Agent registration, Markdown/YAML skill uploads, JSON/CSV reference dataset uploads, evaluation run dispatch, live progress, and per-case reporting (`app/api/`, `app/ui/`).
- **Single `asyncio.Queue` Worker:** Background execution (`app/worker/queue_worker.py`) passing only `run_id` and `staging_ref` in queue messages.
- **Agent Adapters (`app/agents/`):**
  - `http`: Standard contract (`POST {"input": ...}` → `{"output": ...}`)
  - `submitted`: Offline evaluation of pre-recorded `actual_output`
  - `fraud_copilot`: Mock `/api/copilot/investigate` adapter explicitly handling `ERROR`, `BLOCKED`, and `CLARIFICATION_NEEDED`
- **Leakage-Safe Reference Selection (`app/reference_selection/`):** Selects bounded `approved=true` historical cases matching `case_type` strictly before `evaluation_cutoff`.
- **DeepEval `GEval` Judge (`app/metrics/`):** Dual-mode rubrics (with `expected_output` vs. evidence-and-rules consistency), `needs_review` detection for insufficient evidence, in-flight `label_match` and fraud `unsafe_CLEAR` indicators, and DeepEval cache/upload lockout.
- **Storage (`app/storage/`):** BigQuery (`agent_versions`, `skill_versions`, `dataset_versions`, `reference_cases`, `evaluation_runs`, `evaluation_results`) + Cloud Storage (`skills/`, `references/`, ephemeral `staging/`), with a local in-memory/temp-dir backend for development and testing.

## Quickstart

See [configuration.md](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/configuration.md) for full setup, configuration, and API/UI walkthroughs, and [docs/V1_ARCHITECTURE.md](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/docs/V1_ARCHITECTURE.md) for the architecture overview.

```powershell
# 1. Start the mock agent server (optional, for local testing)
.\.venv\Scripts\python.exe examples\v1_mock_agent_server.py

# 2. Start the FastAPI platform + single asyncio.Queue worker
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

# 3. Run the test suite
.\.venv\Scripts\python.exe -m pytest -v
```
