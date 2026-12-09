"""Upload contracts for historical reference datasets and ephemeral test datasets."""

from __future__ import annotations

from datetime import date
from typing import Any, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HistoricalCaseRecord(BaseModel):
    """Normalized reviewed historical case (full content stored in GCS, not BigQuery)."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=1)
    case_type: str = Field(..., min_length=1)
    case_date: date
    reviewed_at: date
    evidence: Union[str, dict, list]
    reviewed_outcome: str = Field(..., min_length=1)
    reviewed_reason: str = Field(..., min_length=1)
    approved: bool = True

    @field_validator("case_id", "case_type", "reviewed_outcome", "reviewed_reason")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("evidence")
    @classmethod
    def evidence_must_not_be_empty(cls, value: Union[str, dict, list]) -> Union[str, dict, list]:
        if isinstance(value, str) and not value.strip():
            raise ValueError("evidence must not be blank.")
        if isinstance(value, (dict, list)) and not value:
            raise ValueError("evidence must not be empty.")
        return value


class ReferenceCaseMetadata(BaseModel):
    """BigQuery `reference_cases` row: metadata and GCS locator only, no contents."""

    case_id: str
    dataset_id: str
    dataset_version: int = Field(..., ge=1)
    case_type: str
    case_date: date
    reviewed_at: date
    approved: bool = True
    gcs_uri: str
    gcs_generation: str
    record_locator: str


class DatasetVersion(BaseModel):
    """BigQuery `dataset_versions` row."""

    dataset_id: str
    version: int = Field(..., ge=1)
    dataset_kind: Literal["reference", "test"]
    content_hash: str
    row_count: int = Field(..., ge=0)
    validation_status: Literal["valid", "invalid"]
    gcs_uri: Optional[str] = None
    gcs_generation: Optional[str] = None
    created_at: str


class EphemeralTestCase(BaseModel):
    """
    Normalized test case used strictly in-memory / ephemeral staging during an active run.
    Inputs, case_evidence, expected_output, and expected_label are NEVER persisted in BigQuery.
    """

    model_config = ConfigDict(extra="forbid")

    test_id: str = Field(..., min_length=1)
    case_type: str = Field(..., min_length=1)
    evaluation_cutoff: date
    agent_input: Any
    case_evidence: Optional[Union[str, dict, list]] = None
    expected_output: Optional[Any] = None
    expected_label: Optional[str] = None
    actual_output: Optional[Any] = None

    @field_validator("test_id", "case_type")
    @classmethod
    def non_blank_str(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("agent_input")
    @classmethod
    def non_null_input(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError("agent_input must not be null or blank.")
        return value

    @field_validator("expected_label")
    @classmethod
    def normalize_optional_label(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class RowValidationError(BaseModel):
    """Actionable row-level validation failure."""

    row_number: int = Field(..., ge=1)
    record_id: Optional[str] = None
    field: Optional[str] = None
    message: str


class DatasetValidationReport(BaseModel):
    """Result of validating an uploaded reference or test dataset."""

    valid: bool
    row_count: int
    content_hash: str
    errors: List[RowValidationError] = Field(default_factory=list)
