"""Evaluation score and run result models for Agent Evaluation Platform V1."""

from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field

from app.models.agent_response import InvestigationResponse
from app.models.scenario import ExpectedOutput, ScenarioInput


class MetricScore(BaseModel):
    """Score and diagnostic details for a single metric on one scenario."""

    name: str
    score: float = Field(..., ge=0.0, le=100.0, description="Metric score on a 0-100 scale")
    passed: bool
    threshold: float = Field(default=70.0, ge=0.0, le=100.0)
    status: Literal["passed", "failed", "error"] = "passed"
    explanation: str = ""
    mode: str = Field(
        default="deterministic",
        description="Evaluation execution mode (deterministic, deepeval_llm, offline_heuristic)",
    )
    details: Dict[str, Any] = Field(default_factory=dict)


class ScenarioEvaluationResult(BaseModel):
    """Evaluation outcome for one scenario, keyed by scenario_id."""

    scenario_id: str
    alert_id: str
    input: ScenarioInput
    expected_output: ExpectedOutput
    agent_response: InvestigationResponse
    metric_scores: Dict[str, MetricScore]
    overall_score: float = Field(..., ge=0.0, le=100.0)
    passed: bool


class EvaluationRunResult(BaseModel):
    """Top-level persisted evaluation run payload (results/runs/run_XXX.json)."""

    run_id: str
    timestamp: str
    dataset_path: str
    config_path: str
    agent_endpoint: str
    overall_score: float = Field(..., ge=0.0, le=100.0)
    pass_threshold: float = Field(default=70.0, ge=0.0, le=100.0)
    total_scenarios: int
    passed_scenarios: int
    failed_scenarios: int
    metric_breakdown: Dict[str, float] = Field(default_factory=dict)
    scenarios: List[ScenarioEvaluationResult] = Field(default_factory=list)
