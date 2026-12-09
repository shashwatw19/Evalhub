"""Pydantic domain contracts for the Agent Evaluation Platform."""

from app.models.agent import AdapterType, AgentRegistrationRequest, AgentVersion
from app.models.agent_response import AdapterExecutionStatus, AgentAdapterResponse
from app.models.dataset import (
    DatasetValidationReport,
    DatasetVersion,
    EphemeralTestCase,
    HistoricalCaseRecord,
    ReferenceCaseMetadata,
    RowValidationError,
)
from app.models.evaluation_result import (
    CaseStatus,
    EvaluationResultRecord,
    EvaluationRunRecord,
    RunProgress,
    RunStatus,
    RunSummaryMetrics,
    VersionManifest,
)
from app.models.skill import SkillVersion

__all__ = [
    "AdapterExecutionStatus",
    "AdapterType",
    "AgentAdapterResponse",
    "AgentRegistrationRequest",
    "AgentVersion",
    "CaseStatus",
    "DatasetValidationReport",
    "DatasetVersion",
    "EphemeralTestCase",
    "EvaluationResultRecord",
    "EvaluationRunRecord",
    "HistoricalCaseRecord",
    "ReferenceCaseMetadata",
    "RowValidationError",
    "RunProgress",
    "RunStatus",
    "RunSummaryMetrics",
    "SkillVersion",
    "VersionManifest",
]
