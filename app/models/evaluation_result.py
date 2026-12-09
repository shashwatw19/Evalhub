"""Evaluation run, per-case result, and live worker progress contracts."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

CaseStatus = Literal["scored", "needs_review", "agent_error", "judge_error"]
RunStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class VersionManifest(BaseModel):
    """Immutable provenance versions pinned for an evaluation run."""

    agent_id: Optional[str] = None
    agent_version: Optional[int] = None
    adapter_type: str
    adapter_version: str = "v1"
    skill_id: Optional[str] = None
    skill_version: Optional[int] = None
    reference_dataset_id: Optional[str] = None
    reference_dataset_version: Optional[int] = None
    test_dataset_id: str
    test_dataset_hash: str
    selection_policy_version: str
    rubric_version: str
    deepeval_version: str
    judge_model: str


class EvaluationResultRecord(BaseModel):
    """
    Persisted per-case result (BigQuery `evaluation_results`).
    Never stores test input, case_evidence, expected_output, or expected_label.
    """

    run_id: str
    test_id: str
    metric_name: str = "geval"
    attempt_id: int = Field(default=1, ge=1)
    agent_id: Optional[str] = None
    agent_output: Optional[Any] = None
    predicted_label: Optional[str] = None
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    passed: Optional[bool] = None
    reason: str = ""
    status: CaseStatus
    selected_reference_ids: List[str] = Field(default_factory=list)
    label_match: Optional[bool] = None
    unsafe_clear: Optional[bool] = None
    had_expected_label: bool = False
    duration_ms: float = 0.0
    error_message: Optional[str] = None
    versions: Dict[str, Any] = Field(default_factory=dict)
    created_date: str


class RunSummaryMetrics(BaseModel):
    """Aggregated run-level reporting metrics per readme2.md."""

    mean_judge_score: Optional[float] = None
    judge_pass_rate: Optional[float] = None
    attempted_cases: int = 0
    scored_cases: int = 0
    needs_review_cases: int = 0
    agent_error_cases: int = 0
    judge_error_cases: int = 0
    exact_label_accuracy: Optional[float] = None
    label_accuracy_denominator: int = 0
    expected_label_cases: int = 0
    missing_prediction_count: int = 0
    unsafe_clear_count: int = 0


class EvaluationRunRecord(BaseModel):
    """Persisted run summary (BigQuery `evaluation_runs`)."""

    run_id: str
    mode: Literal["live", "submitted"]
    status: RunStatus
    versions: VersionManifest
    summary: RunSummaryMetrics = Field(default_factory=RunSummaryMetrics)
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    created_date: str
    error_message: Optional[str] = None


class RunProgress(BaseModel):
    """Ephemeral live run progress served from the single-worker execution layer."""

    run_id: str
    status: RunStatus
    total_cases: int = 0
    processed_cases: int = 0
    scored_cases: int = 0
    needs_review_cases: int = 0
    agent_error_cases: int = 0
    judge_error_cases: int = 0
    started_at: Optional[str] = None
    updated_at: str
    message: str = ""
