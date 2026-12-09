"""Storage interfaces for persistent artifacts, ephemeral staging, and metadata."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional, Protocol, Tuple

from app.models.agent import AgentRegistrationRequest, AgentVersion
from app.models.dataset import (
    DatasetVersion,
    HistoricalCaseRecord,
    ReferenceCaseMetadata,
)
from app.models.evaluation_result import EvaluationResultRecord, EvaluationRunRecord
from app.models.skill import SkillVersion


class BlobStore(Protocol):
    """Cloud Storage / local staging abstraction for skills, references, and ephemeral tests."""

    def upload_skill(
        self, skill_id: str, version: int, filename: str, raw_bytes: bytes
    ) -> Tuple[str, str]:
        """Persist versioned skill file and return (uri, generation)."""

    def upload_reference_dataset(
        self,
        dataset_id: str,
        version: int,
        records: List[HistoricalCaseRecord],
    ) -> Tuple[str, str]:
        """Persist normalized reviewed historical cases and return (uri, generation)."""

    def read_reference_records(
        self,
        gcs_uri: str,
        gcs_generation: str,
        locators: List[str],
    ) -> Dict[str, HistoricalCaseRecord]:
        """Load historical investigation records from versioned object by record locator."""

    def stage_test_file(self, run_id: str, filename: str, raw_bytes: bytes) -> str:
        """Stage uploaded test file temporarily and return an opaque staging reference."""

    def read_staged_tests(self, staging_ref: str) -> Tuple[str, bytes]:
        """Read (filename, raw_bytes) from temporary staging."""

    def delete_staging(self, staging_ref: str) -> None:
        """Delete staged test payload immediately after completion/failure/cancellation."""

    def purge_expired_staging(self, ttl_seconds: int) -> int:
        """Backstop cleanup for any staged files older than ttl_seconds."""


class EvaluationMetadataStore(Protocol):
    """BigQuery / in-memory metadata & results store (never stores test inputs or expected labels)."""

    def ensure_schema(self) -> None:
        """Create dataset and tables if they do not exist."""

    def save_agent_version(self, request: AgentRegistrationRequest) -> AgentVersion:
        """Append an immutable agent version."""

    def get_agent_version(
        self, agent_id: str, version: Optional[int] = None
    ) -> Optional[AgentVersion]:
        """Fetch latest or specific version of an agent."""

    def list_agents(self) -> List[AgentVersion]:
        """List latest version of each registered agent."""

    def save_skill_version(
        self,
        skill_id: str,
        name: str,
        fmt: str,
        skill_text: str,
        content_hash: str,
        blob_store: BlobStore,
        filename: str,
        raw_bytes: bytes,
    ) -> SkillVersion:
        """Upload skill blob and record immutable skill version."""

    def get_skill_version(
        self, skill_id: str, version: Optional[int] = None
    ) -> Optional[SkillVersion]:
        """Fetch latest or specific skill version."""

    def list_skills(self) -> List[SkillVersion]:
        """List latest version of each skill."""

    def save_reference_dataset(
        self,
        dataset_id: str,
        content_hash: str,
        records: List[HistoricalCaseRecord],
        blob_store: BlobStore,
    ) -> DatasetVersion:
        """Upload historical cases to blob store and persist metadata + locators."""

    def record_test_dataset_metadata(
        self,
        dataset_id: str,
        content_hash: str,
        row_count: int,
        validation_status: str,
    ) -> DatasetVersion:
        """Record test dataset hash/count/status only (no GCS URI, no payload)."""

    def get_dataset_version(
        self, dataset_id: str, version: Optional[int] = None
    ) -> Optional[DatasetVersion]:
        """Fetch latest or specific dataset version metadata."""

    def list_reference_datasets(self) -> List[DatasetVersion]:
        """List latest version of each reference dataset."""

    def query_reference_cases(
        self,
        dataset_id: str,
        dataset_version: int,
        case_type: str,
        evaluation_cutoff: date,
        exclude_case_id: str,
        limit: int,
    ) -> List[ReferenceCaseMetadata]:
        """Query eligible reviewed historical cases strictly before evaluation_cutoff."""

    def upsert_run(self, run: EvaluationRunRecord) -> None:
        """Idempotently persist or update an evaluation run record."""

    def get_run(self, run_id: str) -> Optional[EvaluationRunRecord]:
        """Fetch run record by run_id."""

    def list_runs(self, limit: int = 50) -> List[EvaluationRunRecord]:
        """List recent evaluation runs."""

    def upsert_result_idempotent(self, result: EvaluationResultRecord) -> None:
        """Idempotently write per-case result keyed by (run_id, test_id, metric_name, attempt_id)."""

    def get_run_results(self, run_id: str) -> List[EvaluationResultRecord]:
        """Fetch deduplicated per-case results for a run."""
