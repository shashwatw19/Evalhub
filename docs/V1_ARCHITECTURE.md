# Agent Evaluation Platform Architecture (Consolidated v1)

## Overview

The consolidated platform lives exclusively in `app/` and [main.py](file:///c:/Users/shashwat.wawge/Desktop/Evalhub-eval-test/evalhub/main.py) (with `src/evalhub/` and legacy deterministic metrics removed). It evaluates AI agent outputs using DeepEval `GEval` and an approved LLM judge, versioned skills/playbooks, reviewed historical reference cases, and ephemeral test staging.

## Runtime & Storage Flow

```text
Web UI (app/ui/index.html) / FastAPI API (app/api/routes.py)
        │
        ├── Versioned Skills (Markdown/YAML) ──► BlobStore (GCS skills/) + Metadata (BigQuery skill_versions)
        ├── Historical Cases (JSON/CSV)      ──► BlobStore (GCS references/) + Metadata (BigQuery reference_cases)
        └── Test Cases (JSON/CSV)            ──► Ephemeral Staging (GCS staging/) [deleted in finally]
                                                       │
                                                       ▼ (run_id + staging_ref only)
                                         Single asyncio.Queue Worker (app/worker/queue_worker.py)
                                                       │
                                                       ▼
                                         EvaluationPipeline (app/runner/evaluation_runner.py)
                                           ├─ Agent Adapter (Standard HTTP / Submitted / Fraud Copilot)
                                           ├─ ReferenceSelector (case_type + reviewed_at < cutoff)
                                           └─ GEvalJudge (DeepEval GEval + label_match / unsafe_CLEAR)
                                                       │
                                                       ▼ (idempotent MERGE; zero test inputs/expected stored)
                                         BigQuery (evaluation_runs, evaluation_results)
```

## Non-Retention & Safety Rules

- No `test_cases` table: test `agent_input`, `case_evidence`, `expected_output`, and `expected_label` are never stored in BigQuery or permanent GCS.
- Temporary test staging is cleaned up in `finally` on completion, failure, or cancellation, backed by TTL sweeps.
- DeepEval `CONFIDENT_API_KEY` is cleared and `DEEPEVAL_FILE_SYSTEM` is set to `READ_ONLY` during `GEval.measure()` under `_DEEPEVAL_EVALUATION_LOCK`.
