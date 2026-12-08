# Agent Evaluation Platform V1 Architecture

## Overview

The V1 platform treats the client's AI Agent as a **black box** over HTTP. The client owns the agent, test environment, alerts, business data, tools, and playbooks. The platform owns only the Golden Dataset schema, evaluation execution, metric scoring, JSON result persistence, and HTML/PDF reporting.

## Data Flow

```text
Golden Dataset (data/golden_dataset.json)
        │
        ▼
Evaluation Runner (app/runner/evaluation_runner.py)
        │  - Keyed strictly by scenario_id (never alert_id)
        ▼
HTTP Agent Client (app/agents/http_agent.py)
        │  - POST /investigate {"alert_id": "..."}
        ▼
Agent API (Client-Owned Black Box)
        │
        ▼
InvestigationResponse (summary, findings, root_cause, recommendations, tool_calls, evidence_used)
        │
        ▼
Metrics Engine (app/metrics/)
        │  - Custom: root_cause_accuracy, recommendation_quality, findings_accuracy, tool_accuracy
        │  - DeepEval: geval*, hallucination
        ▼
Score Aggregator (0-100 scores + Pass/Fail)
        │
        ▼
Result Storage (results/runs/run_XXX.json)
        │
        ▼
Report Generator (results/reports/run_XXX.html, results/reports/run_XXX.pdf)
```

## Identifier Rule (`scenario_id` vs `alert_id`)

- `alert_id` is strictly an **input** passed to `POST /investigate`.
- `scenario_id` is strictly the **evaluation identifier** used to index golden records, store scenario results, and render reports.
- Lookups never key by `alert_id`.

## Extending Beyond V1

- **V2 (Benchmarking)**: Compare two `results/runs/run_XXX.json` artifacts directly.
- **V3 (Data Providers)**: Swap `app/datasets/loader.py` behind an `EvaluationDataProvider` interface (BigQuery, Snowflake, Databricks).
- **V4 (Agent Adapters)**: Implement `BaseAgent` (`app/agents/base.py`) for LangGraph, CrewAI, Vertex AI, or Copilot Studio.
