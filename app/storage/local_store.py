"""Local in-memory metadata store and temp-dir blob store for development and tests."""

from __future__ import annotations

import json
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.models.agent import AgentRegistrationRequest, AgentVersion
from app.models.dataset import (
    DatasetVersion,
    HistoricalCaseRecord,
    ReferenceCaseMetadata,
)
from app.models.evaluation_result import EvaluationResultRecord, EvaluationRunRecord
from app.models.skill import SkillVersion
from app.storage.interfaces import BlobStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalBlobStore:
    """Local filesystem mirror of Cloud Storage layout (`skills/`, `references/`, ephemeral `staging/`)."""

    def __init__(self, root_dir: Optional[Path] = None) -> None:
        self.root_dir = Path(root_dir) if root_dir else Path(tempfile.mkdtemp(prefix="evalhub_blobs_"))
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._gen_counter = 0

    def _next_gen(self) -> str:
        self._gen_counter += 1
        return str(self._gen_counter)

    def upload_skill(
        self, skill_id: str, version: int, filename: str, raw_bytes: bytes
    ) -> Tuple[str, str]:
        safe_name = Path(filename or f"skill_v{version}.md").name
        rel = Path("skills") / skill_id / f"v{version}" / safe_name
        dest = self.root_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
        return f"local://{rel.as_posix()}", self._next_gen()

    def upload_reference_dataset(
        self,
        dataset_id: str,
        version: int,
        records: List[HistoricalCaseRecord],
    ) -> Tuple[str, str]:
        rel = Path("references") / dataset_id / f"v{version}" / "records.json"
        dest = self.root_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {rec.case_id: rec.model_dump(mode="json") for rec in records}
        dest.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return f"local://{rel.as_posix()}", self._next_gen()

    def _resolve_local_uri(self, uri: str) -> Path:
        if not uri.startswith("local://"):
            raise ValueError(f"Unsupported local URI: '{uri}'.")
        rel = Path(uri[len("local://"):])
        resolved = (self.root_dir / rel).resolve()
        root_resolved = self.root_dir.resolve()
        if not str(resolved).startswith(str(root_resolved)):
            raise ValueError("Path traversal outside blob root is prohibited.")
        return resolved

    def read_reference_records(
        self,
        gcs_uri: str,
        gcs_generation: str,
        locators: List[str],
    ) -> Dict[str, HistoricalCaseRecord]:
        path = self._resolve_local_uri(gcs_uri)
        raw = json.loads(path.read_text(encoding="utf-8"))
        out: Dict[str, HistoricalCaseRecord] = {}
        for loc in locators:
            if loc in raw:
                out[loc] = HistoricalCaseRecord.model_validate(raw[loc])
        return out

    def stage_test_file(self, run_id: str, filename: str, raw_bytes: bytes) -> str:
        safe_name = Path(filename or "tests.json").name
        rel = Path("staging") / run_id / safe_name
        dest = self.root_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
        return f"local://{rel.as_posix()}"

    def read_staged_tests(self, staging_ref: str) -> Tuple[str, bytes]:
        path = self._resolve_local_uri(staging_ref)
        if not path.is_file():
            raise FileNotFoundError(f"Staged test file not found: {staging_ref}")
        return path.name, path.read_bytes()

    def delete_staging(self, staging_ref: str) -> None:
        if not staging_ref:
            return
        path = self._resolve_local_uri(staging_ref)
        if path.is_file():
            path.unlink()
        parent = path.parent
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()

    def purge_expired_staging(self, ttl_seconds: int) -> int:
        staging_dir = self.root_dir / "staging"
        if not staging_dir.is_dir():
            return 0
        now = time.time()
        deleted = 0
        for file_path in list(staging_dir.rglob("*")):
            if file_path.is_file() and (now - file_path.stat().st_mtime) > ttl_seconds:
                file_path.unlink()
                deleted += 1
        return deleted


class InMemoryMetadataStore:
    """
    In-memory mirror of BigQueryMetadataStore enforcing the exact same anti-retention,
    idempotency, and temporal-cutoff semantics for local development and pytest suites.
    """

    def __init__(self) -> None:
        self.agent_versions: Dict[str, List[AgentVersion]] = {}
        self.skill_versions: Dict[str, List[SkillVersion]] = {}
        self.dataset_versions: Dict[str, List[DatasetVersion]] = {}
        self.reference_cases: List[ReferenceCaseMetadata] = []
        self.evaluation_runs: Dict[str, EvaluationRunRecord] = {}
        # Keyed by (run_id, test_id, metric_name, attempt_id) to mirror BigQuery MERGE idempotency
        self.evaluation_results: Dict[Tuple[str, str, str, int], EvaluationResultRecord] = {}

    def ensure_schema(self) -> None:
        return None

    def save_agent_version(self, request: AgentRegistrationRequest) -> AgentVersion:
        existing = self.agent_versions.setdefault(request.agent_id, [])
        next_ver = (existing[-1].version + 1) if existing else 1
        agent = AgentVersion(
            agent_id=request.agent_id,
            version=next_ver,
            name=request.name,
            adapter_type=request.adapter_type,
            endpoint=request.endpoint,
            secret_ref=request.secret_ref,
            skill_id=request.skill_id,
            skill_version=request.skill_version,
            reference_dataset_id=request.reference_dataset_id,
            reference_dataset_version=request.reference_dataset_version,
            timeout_seconds=request.timeout_seconds,
            retries=request.retries,
            auth_header=request.auth_header,
            auth_prefix=request.auth_prefix,
            created_at=_utc_now_iso(),
        )
        existing.append(agent)
        return agent

    def get_agent_version(
        self, agent_id: str, version: Optional[int] = None
    ) -> Optional[AgentVersion]:
        versions = self.agent_versions.get(agent_id, [])
        if not versions:
            return None
        if version is None:
            return versions[-1]
        return next((v for v in versions if v.version == version), None)

    def list_agents(self) -> List[AgentVersion]:
        return [
            self.agent_versions[aid][-1]
            for aid in sorted(self.agent_versions)
            if self.agent_versions[aid]
        ]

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
        existing = self.skill_versions.setdefault(skill_id, [])
        next_ver = (existing[-1].version + 1) if existing else 1
        uri, gen = blob_store.upload_skill(skill_id, next_ver, filename, raw_bytes)
        skill = SkillVersion(
            skill_id=skill_id,
            version=next_ver,
            name=name,
            format=fmt,  # type: ignore[arg-type]
            skill_text=skill_text,
            content_hash=content_hash,
            gcs_uri=uri,
            gcs_generation=gen,
            created_at=_utc_now_iso(),
        )
        existing.append(skill)
        return skill

    def get_skill_version(
        self, skill_id: str, version: Optional[int] = None
    ) -> Optional[SkillVersion]:
        versions = self.skill_versions.get(skill_id, [])
        if not versions:
            return None
        if version is None:
            return versions[-1]
        return next((v for v in versions if v.version == version), None)

    def list_skills(self) -> List[SkillVersion]:
        return [
            self.skill_versions[sid][-1]
            for sid in sorted(self.skill_versions)
            if self.skill_versions[sid]
        ]

    def save_reference_dataset(
        self,
        dataset_id: str,
        content_hash: str,
        records: List[HistoricalCaseRecord],
        blob_store: BlobStore,
    ) -> DatasetVersion:
        existing = self.dataset_versions.setdefault(dataset_id, [])
        next_ver = (existing[-1].version + 1) if existing else 1
        uri, gen = blob_store.upload_reference_dataset(dataset_id, next_ver, records)
        ds = DatasetVersion(
            dataset_id=dataset_id,
            version=next_ver,
            dataset_kind="reference",
            content_hash=content_hash,
            row_count=len(records),
            validation_status="valid",
            gcs_uri=uri,
            gcs_generation=gen,
            created_at=_utc_now_iso(),
        )
        existing.append(ds)
        for rec in records:
            self.reference_cases.append(
                ReferenceCaseMetadata(
                    case_id=rec.case_id,
                    dataset_id=dataset_id,
                    dataset_version=next_ver,
                    case_type=rec.case_type,
                    case_date=rec.case_date,
                    reviewed_at=rec.reviewed_at,
                    approved=rec.approved,
                    gcs_uri=uri,
                    gcs_generation=gen,
                    record_locator=rec.case_id,
                )
            )
        return ds

    def record_test_dataset_metadata(
        self,
        dataset_id: str,
        content_hash: str,
        row_count: int,
        validation_status: str,
    ) -> DatasetVersion:
        existing = self.dataset_versions.setdefault(dataset_id, [])
        next_ver = (existing[-1].version + 1) if existing else 1
        ds = DatasetVersion(
            dataset_id=dataset_id,
            version=next_ver,
            dataset_kind="test",
            content_hash=content_hash,
            row_count=row_count,
            validation_status=validation_status,  # type: ignore[arg-type]
            gcs_uri=None,
            gcs_generation=None,
            created_at=_utc_now_iso(),
        )
        existing.append(ds)
        return ds

    def get_dataset_version(
        self, dataset_id: str, version: Optional[int] = None
    ) -> Optional[DatasetVersion]:
        versions = self.dataset_versions.get(dataset_id, [])
        if not versions:
            return None
        if version is None:
            return versions[-1]
        return next((v for v in versions if v.version == version), None)

    def list_reference_datasets(self) -> List[DatasetVersion]:
        out: List[DatasetVersion] = []
        for did in sorted(self.dataset_versions):
            refs = [d for d in self.dataset_versions[did] if d.dataset_kind == "reference"]
            if refs:
                out.append(refs[-1])
        return out

    def query_reference_cases(
        self,
        dataset_id: str,
        dataset_version: int,
        case_type: str,
        evaluation_cutoff: date,
        exclude_case_id: str,
        limit: int,
    ) -> List[ReferenceCaseMetadata]:
        matches = [
            rc
            for rc in self.reference_cases
            if rc.dataset_id == dataset_id
            and rc.dataset_version == dataset_version
            and rc.case_type == case_type
            and rc.approved
            and rc.reviewed_at < evaluation_cutoff
            and rc.case_date <= evaluation_cutoff
            and rc.case_id != exclude_case_id
        ]
        matches.sort(key=lambda r: (r.reviewed_at, r.case_id), reverse=True)
        return matches[:limit]

    def upsert_run(self, run: EvaluationRunRecord) -> None:
        self.evaluation_runs[run.run_id] = run.model_copy(deep=True)

    def get_run(self, run_id: str) -> Optional[EvaluationRunRecord]:
        run = self.evaluation_runs.get(run_id)
        return run.model_copy(deep=True) if run else None

    def list_runs(self, limit: int = 50) -> List[EvaluationRunRecord]:
        runs = sorted(
            self.evaluation_runs.values(),
            key=lambda r: (r.created_date, r.started_at or "", r.run_id),
            reverse=True,
        )
        return [r.model_copy(deep=True) for r in runs[:limit]]

    def upsert_result_idempotent(self, result: EvaluationResultRecord) -> None:
        key = (result.run_id, result.test_id, result.metric_name, result.attempt_id)
        self.evaluation_results[key] = result.model_copy(deep=True)

    def get_run_results(self, run_id: str) -> List[EvaluationResultRecord]:
        latest_by_test: Dict[Tuple[str, str], EvaluationResultRecord] = {}
        for (r_id, test_id, metric_name, _attempt), record in self.evaluation_results.items():
            if r_id != run_id:
                continue
            existing = latest_by_test.get((test_id, metric_name))
            if existing is None or record.attempt_id > existing.attempt_id:
                latest_by_test[(test_id, metric_name)] = record
        return [
            latest_by_test[k].model_copy(deep=True)
            for k in sorted(latest_by_test, key=lambda pair: (pair[0], pair[1]))
        ]
