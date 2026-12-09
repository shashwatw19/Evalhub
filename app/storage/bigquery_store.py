"""Google BigQuery metadata and evaluation results store."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from google.cloud import bigquery

from app.models.agent import AgentRegistrationRequest, AgentVersion
from app.models.dataset import (
    DatasetVersion,
    HistoricalCaseRecord,
    ReferenceCaseMetadata,
)
from app.models.evaluation_result import (
    EvaluationResultRecord,
    EvaluationRunRecord,
    RunSummaryMetrics,
    VersionManifest,
)
from app.models.skill import SkillVersion
from app.storage.interfaces import BlobStore

_SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_SAFE_PROJECT = re.compile(r"^[a-z][a-z0-9-]{4,61}[a-z0-9]$")

TABLE_NAMES = (
    "agent_versions",
    "skill_versions",
    "dataset_versions",
    "reference_cases",
    "evaluation_runs",
    "evaluation_results",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BigQueryMetadataStore:
    """BigQuery store implementing readme2.md schema, partitioning, clustering, and MERGE idempotency."""

    def __init__(
        self,
        project_id: str,
        dataset_id: str = "agent_evaluation",
        client: Optional[bigquery.Client] = None,
    ) -> None:
        if not _SAFE_PROJECT.match(project_id):
            raise ValueError(f"Invalid BigQuery project_id: '{project_id}'.")
        if not _SAFE_IDENT.match(dataset_id):
            raise ValueError(f"Invalid BigQuery dataset_id: '{dataset_id}'.")
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.client = client or bigquery.Client(project=project_id)

    def _table(self, name: str) -> str:
        if name not in TABLE_NAMES:
            raise ValueError(f"Unknown BigQuery table '{name}'.")
        return f"`{self.project_id}.{self.dataset_id}.{name}`"

    def ddl_statements(self) -> List[str]:
        """Return idempotent BigQuery DDL statements for all 6 tables."""
        return [
            f"""
            CREATE TABLE IF NOT EXISTS {self._table("agent_versions")} (
                agent_id STRING NOT NULL,
                version INT64 NOT NULL,
                name STRING NOT NULL,
                adapter_type STRING NOT NULL,
                endpoint STRING,
                secret_ref STRING,
                skill_id STRING,
                skill_version INT64,
                reference_dataset_id STRING,
                reference_dataset_version INT64,
                timeout_seconds FLOAT64,
                retries INT64,
                auth_header STRING,
                auth_prefix STRING,
                adapter_version STRING,
                created_at TIMESTAMP NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._table("skill_versions")} (
                skill_id STRING NOT NULL,
                version INT64 NOT NULL,
                name STRING NOT NULL,
                format STRING NOT NULL,
                skill_text STRING NOT NULL,
                content_hash STRING NOT NULL,
                gcs_uri STRING NOT NULL,
                gcs_generation STRING NOT NULL,
                created_at TIMESTAMP NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._table("dataset_versions")} (
                dataset_id STRING NOT NULL,
                version INT64 NOT NULL,
                dataset_kind STRING NOT NULL,
                content_hash STRING NOT NULL,
                row_count INT64 NOT NULL,
                validation_status STRING NOT NULL,
                gcs_uri STRING,
                gcs_generation STRING,
                created_at TIMESTAMP NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._table("reference_cases")} (
                case_id STRING NOT NULL,
                dataset_id STRING NOT NULL,
                dataset_version INT64 NOT NULL,
                case_type STRING NOT NULL,
                case_date DATE NOT NULL,
                reviewed_at DATE NOT NULL,
                approved BOOL NOT NULL,
                gcs_uri STRING NOT NULL,
                gcs_generation STRING NOT NULL,
                record_locator STRING NOT NULL
            )
            CLUSTER BY dataset_id, case_type
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._table("evaluation_runs")} (
                run_id STRING NOT NULL,
                mode STRING NOT NULL,
                status STRING NOT NULL,
                versions_json JSON NOT NULL,
                summary_json JSON NOT NULL,
                started_at TIMESTAMP,
                ended_at TIMESTAMP,
                created_date DATE NOT NULL,
                error_message STRING
            )
            PARTITION BY created_date
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._table("evaluation_results")} (
                run_id STRING NOT NULL,
                test_id STRING NOT NULL,
                metric_name STRING NOT NULL,
                attempt_id INT64 NOT NULL,
                agent_id STRING,
                agent_output_json JSON,
                predicted_label STRING,
                score FLOAT64,
                passed BOOL,
                reason STRING,
                status STRING NOT NULL,
                selected_reference_ids ARRAY<STRING>,
                label_match BOOL,
                unsafe_clear BOOL,
                had_expected_label BOOL NOT NULL,
                duration_ms FLOAT64,
                error_message STRING,
                versions_json JSON NOT NULL,
                created_date DATE NOT NULL
            )
            PARTITION BY created_date
            CLUSTER BY run_id, agent_id
            """,
        ]

    def ensure_schema(self) -> None:
        dataset_ref = bigquery.Dataset(f"{self.project_id}.{self.dataset_id}")
        self.client.create_dataset(dataset_ref, exists_ok=True)
        for ddl in self.ddl_statements():
            self.client.query(ddl).result()

    def _query(self, sql: str, params: List[bigquery.ArrayQueryParameter | bigquery.ScalarQueryParameter]) -> List[Any]:
        job_config = bigquery.QueryJobConfig(query_parameters=params)
        return list(self.client.query(sql, job_config=job_config).result())

    def save_agent_version(self, request: AgentRegistrationRequest) -> AgentVersion:
        rows = self._query(
            f"SELECT COALESCE(MAX(version), 0) AS max_ver FROM {self._table('agent_versions')} WHERE agent_id = @agent_id",
            [bigquery.ScalarQueryParameter("agent_id", "STRING", request.agent_id)],
        )
        next_version = int(rows[0]["max_ver"]) + 1
        created_at = _utc_now_iso()
        agent = AgentVersion(
            agent_id=request.agent_id,
            version=next_version,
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
            created_at=created_at,
        )
        self._query(
            f"""
            INSERT INTO {self._table("agent_versions")} (
                agent_id, version, name, adapter_type, endpoint, secret_ref,
                skill_id, skill_version, reference_dataset_id, reference_dataset_version,
                timeout_seconds, retries, auth_header, auth_prefix, adapter_version, created_at
            ) VALUES (
                @agent_id, @version, @name, @adapter_type, @endpoint, @secret_ref,
                @skill_id, @skill_version, @reference_dataset_id, @reference_dataset_version,
                @timeout_seconds, @retries, @auth_header, @auth_prefix, @adapter_version, TIMESTAMP(@created_at)
            )
            """,
            [
                bigquery.ScalarQueryParameter("agent_id", "STRING", agent.agent_id),
                bigquery.ScalarQueryParameter("version", "INT64", agent.version),
                bigquery.ScalarQueryParameter("name", "STRING", agent.name),
                bigquery.ScalarQueryParameter("adapter_type", "STRING", agent.adapter_type),
                bigquery.ScalarQueryParameter("endpoint", "STRING", agent.endpoint),
                bigquery.ScalarQueryParameter("secret_ref", "STRING", agent.secret_ref),
                bigquery.ScalarQueryParameter("skill_id", "STRING", agent.skill_id),
                bigquery.ScalarQueryParameter("skill_version", "INT64", agent.skill_version),
                bigquery.ScalarQueryParameter("reference_dataset_id", "STRING", agent.reference_dataset_id),
                bigquery.ScalarQueryParameter("reference_dataset_version", "INT64", agent.reference_dataset_version),
                bigquery.ScalarQueryParameter("timeout_seconds", "FLOAT64", agent.timeout_seconds),
                bigquery.ScalarQueryParameter("retries", "INT64", agent.retries),
                bigquery.ScalarQueryParameter("auth_header", "STRING", agent.auth_header),
                bigquery.ScalarQueryParameter("auth_prefix", "STRING", agent.auth_prefix),
                bigquery.ScalarQueryParameter("adapter_version", "STRING", agent.adapter_version),
                bigquery.ScalarQueryParameter("created_at", "STRING", agent.created_at),
            ],
        )
        return agent

    def get_agent_version(
        self, agent_id: str, version: Optional[int] = None
    ) -> Optional[AgentVersion]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("agent_versions")}
            WHERE agent_id = @agent_id AND (@version IS NULL OR version = @version)
            ORDER BY version DESC LIMIT 1
            """,
            [
                bigquery.ScalarQueryParameter("agent_id", "STRING", agent_id),
                bigquery.ScalarQueryParameter("version", "INT64", version),
            ],
        )
        if not rows:
            return None
        row = dict(rows[0])
        row["created_at"] = str(row["created_at"])
        return AgentVersion.model_validate(row)

    def list_agents(self) -> List[AgentVersion]:
        rows = self._query(
            f"""
            SELECT a.* FROM {self._table("agent_versions")} a
            QUALIFY ROW_NUMBER() OVER (PARTITION BY agent_id ORDER BY version DESC) = 1
            ORDER BY agent_id ASC
            """,
            [],
        )
        results: List[AgentVersion] = []
        for r in rows:
            d = dict(r)
            d["created_at"] = str(d["created_at"])
            results.append(AgentVersion.model_validate(d))
        return results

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
        rows = self._query(
            f"SELECT COALESCE(MAX(version), 0) AS max_ver FROM {self._table('skill_versions')} WHERE skill_id = @skill_id",
            [bigquery.ScalarQueryParameter("skill_id", "STRING", skill_id)],
        )
        next_version = int(rows[0]["max_ver"]) + 1
        gcs_uri, gcs_gen = blob_store.upload_skill(skill_id, next_version, filename, raw_bytes)
        skill = SkillVersion(
            skill_id=skill_id,
            version=next_version,
            name=name,
            format=fmt,  # type: ignore[arg-type]
            skill_text=skill_text,
            content_hash=content_hash,
            gcs_uri=gcs_uri,
            gcs_generation=gcs_gen,
            created_at=_utc_now_iso(),
        )
        self._query(
            f"""
            INSERT INTO {self._table("skill_versions")} (
                skill_id, version, name, format, skill_text, content_hash,
                gcs_uri, gcs_generation, created_at
            ) VALUES (
                @skill_id, @version, @name, @format, @skill_text, @content_hash,
                @gcs_uri, @gcs_generation, TIMESTAMP(@created_at)
            )
            """,
            [
                bigquery.ScalarQueryParameter("skill_id", "STRING", skill.skill_id),
                bigquery.ScalarQueryParameter("version", "INT64", skill.version),
                bigquery.ScalarQueryParameter("name", "STRING", skill.name),
                bigquery.ScalarQueryParameter("format", "STRING", skill.format),
                bigquery.ScalarQueryParameter("skill_text", "STRING", skill.skill_text),
                bigquery.ScalarQueryParameter("content_hash", "STRING", skill.content_hash),
                bigquery.ScalarQueryParameter("gcs_uri", "STRING", skill.gcs_uri),
                bigquery.ScalarQueryParameter("gcs_generation", "STRING", skill.gcs_generation),
                bigquery.ScalarQueryParameter("created_at", "STRING", skill.created_at),
            ],
        )
        return skill

    def get_skill_version(
        self, skill_id: str, version: Optional[int] = None
    ) -> Optional[SkillVersion]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("skill_versions")}
            WHERE skill_id = @skill_id AND (@version IS NULL OR version = @version)
            ORDER BY version DESC LIMIT 1
            """,
            [
                bigquery.ScalarQueryParameter("skill_id", "STRING", skill_id),
                bigquery.ScalarQueryParameter("version", "INT64", version),
            ],
        )
        if not rows:
            return None
        d = dict(rows[0])
        d["created_at"] = str(d["created_at"])
        return SkillVersion.model_validate(d)

    def list_skills(self) -> List[SkillVersion]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("skill_versions")}
            QUALIFY ROW_NUMBER() OVER (PARTITION BY skill_id ORDER BY version DESC) = 1
            ORDER BY skill_id ASC
            """,
            [],
        )
        results: List[SkillVersion] = []
        for r in rows:
            d = dict(r)
            d["created_at"] = str(d["created_at"])
            results.append(SkillVersion.model_validate(d))
        return results

    def _next_dataset_version(self, dataset_id: str) -> int:
        rows = self._query(
            f"SELECT COALESCE(MAX(version), 0) AS max_ver FROM {self._table('dataset_versions')} WHERE dataset_id = @dataset_id",
            [bigquery.ScalarQueryParameter("dataset_id", "STRING", dataset_id)],
        )
        return int(rows[0]["max_ver"]) + 1

    def save_reference_dataset(
        self,
        dataset_id: str,
        content_hash: str,
        records: List[HistoricalCaseRecord],
        blob_store: BlobStore,
    ) -> DatasetVersion:
        next_version = self._next_dataset_version(dataset_id)
        gcs_uri, gcs_gen = blob_store.upload_reference_dataset(dataset_id, next_version, records)
        ds = DatasetVersion(
            dataset_id=dataset_id,
            version=next_version,
            dataset_kind="reference",
            content_hash=content_hash,
            row_count=len(records),
            validation_status="valid",
            gcs_uri=gcs_uri,
            gcs_generation=gcs_gen,
            created_at=_utc_now_iso(),
        )
        self._query(
            f"""
            INSERT INTO {self._table("dataset_versions")} (
                dataset_id, version, dataset_kind, content_hash, row_count,
                validation_status, gcs_uri, gcs_generation, created_at
            ) VALUES (
                @dataset_id, @version, @dataset_kind, @content_hash, @row_count,
                @validation_status, @gcs_uri, @gcs_generation, TIMESTAMP(@created_at)
            )
            """,
            [
                bigquery.ScalarQueryParameter("dataset_id", "STRING", ds.dataset_id),
                bigquery.ScalarQueryParameter("version", "INT64", ds.version),
                bigquery.ScalarQueryParameter("dataset_kind", "STRING", ds.dataset_kind),
                bigquery.ScalarQueryParameter("content_hash", "STRING", ds.content_hash),
                bigquery.ScalarQueryParameter("row_count", "INT64", ds.row_count),
                bigquery.ScalarQueryParameter("validation_status", "STRING", ds.validation_status),
                bigquery.ScalarQueryParameter("gcs_uri", "STRING", ds.gcs_uri),
                bigquery.ScalarQueryParameter("gcs_generation", "STRING", ds.gcs_generation),
                bigquery.ScalarQueryParameter("created_at", "STRING", ds.created_at),
            ],
        )

        # Batch insert metadata-only rows into reference_cases (no evidence or outcome contents)
        ref_rows = [
            {
                "case_id": rec.case_id,
                "dataset_id": dataset_id,
                "dataset_version": next_version,
                "case_type": rec.case_type,
                "case_date": rec.case_date.isoformat(),
                "reviewed_at": rec.reviewed_at.isoformat(),
                "approved": rec.approved,
                "gcs_uri": gcs_uri,
                "gcs_generation": gcs_gen,
                "record_locator": rec.case_id,
            }
            for rec in records
        ]
        errors = self.client.insert_rows_json(
            f"{self.project_id}.{self.dataset_id}.reference_cases", ref_rows
        )
        if errors:
            raise RuntimeError(f"Failed inserting reference_cases rows into BigQuery: {errors}")
        return ds

    def record_test_dataset_metadata(
        self,
        dataset_id: str,
        content_hash: str,
        row_count: int,
        validation_status: str,
    ) -> DatasetVersion:
        next_version = self._next_dataset_version(dataset_id)
        ds = DatasetVersion(
            dataset_id=dataset_id,
            version=next_version,
            dataset_kind="test",
            content_hash=content_hash,
            row_count=row_count,
            validation_status=validation_status,  # type: ignore[arg-type]
            gcs_uri=None,
            gcs_generation=None,
            created_at=_utc_now_iso(),
        )
        self._query(
            f"""
            INSERT INTO {self._table("dataset_versions")} (
                dataset_id, version, dataset_kind, content_hash, row_count,
                validation_status, gcs_uri, gcs_generation, created_at
            ) VALUES (
                @dataset_id, @version, @dataset_kind, @content_hash, @row_count,
                @validation_status, NULL, NULL, TIMESTAMP(@created_at)
            )
            """,
            [
                bigquery.ScalarQueryParameter("dataset_id", "STRING", ds.dataset_id),
                bigquery.ScalarQueryParameter("version", "INT64", ds.version),
                bigquery.ScalarQueryParameter("dataset_kind", "STRING", "test"),
                bigquery.ScalarQueryParameter("content_hash", "STRING", ds.content_hash),
                bigquery.ScalarQueryParameter("row_count", "INT64", ds.row_count),
                bigquery.ScalarQueryParameter("validation_status", "STRING", ds.validation_status),
                bigquery.ScalarQueryParameter("created_at", "STRING", ds.created_at),
            ],
        )
        return ds

    def get_dataset_version(
        self, dataset_id: str, version: Optional[int] = None
    ) -> Optional[DatasetVersion]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("dataset_versions")}
            WHERE dataset_id = @dataset_id AND (@version IS NULL OR version = @version)
            ORDER BY version DESC LIMIT 1
            """,
            [
                bigquery.ScalarQueryParameter("dataset_id", "STRING", dataset_id),
                bigquery.ScalarQueryParameter("version", "INT64", version),
            ],
        )
        if not rows:
            return None
        d = dict(rows[0])
        d["created_at"] = str(d["created_at"])
        return DatasetVersion.model_validate(d)

    def list_reference_datasets(self) -> List[DatasetVersion]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("dataset_versions")}
            WHERE dataset_kind = 'reference'
            QUALIFY ROW_NUMBER() OVER (PARTITION BY dataset_id ORDER BY version DESC) = 1
            ORDER BY dataset_id ASC
            """,
            [],
        )
        results: List[DatasetVersion] = []
        for r in rows:
            d = dict(r)
            d["created_at"] = str(d["created_at"])
            results.append(DatasetVersion.model_validate(d))
        return results

    def query_reference_cases(
        self,
        dataset_id: str,
        dataset_version: int,
        case_type: str,
        evaluation_cutoff: date,
        exclude_case_id: str,
        limit: int,
    ) -> List[ReferenceCaseMetadata]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("reference_cases")}
            WHERE dataset_id = @dataset_id
              AND dataset_version = @dataset_version
              AND case_type = @case_type
              AND approved = TRUE
              AND reviewed_at < DATE(@cutoff)
              AND case_date <= DATE(@cutoff)
              AND case_id != @exclude_case_id
            ORDER BY reviewed_at DESC, case_id ASC
            LIMIT @limit
            """,
            [
                bigquery.ScalarQueryParameter("dataset_id", "STRING", dataset_id),
                bigquery.ScalarQueryParameter("dataset_version", "INT64", dataset_version),
                bigquery.ScalarQueryParameter("case_type", "STRING", case_type),
                bigquery.ScalarQueryParameter("cutoff", "STRING", evaluation_cutoff.isoformat()),
                bigquery.ScalarQueryParameter("exclude_case_id", "STRING", exclude_case_id),
                bigquery.ScalarQueryParameter("limit", "INT64", limit),
            ],
        )
        return [ReferenceCaseMetadata.model_validate(dict(r)) for r in rows]

    def upsert_run(self, run: EvaluationRunRecord) -> None:
        self._query(
            f"""
            MERGE {self._table("evaluation_runs")} T
            USING (SELECT @run_id AS run_id) S
            ON T.run_id = S.run_id
            WHEN MATCHED THEN
              UPDATE SET
                status = @status,
                summary_json = PARSE_JSON(@summary_json),
                started_at = TIMESTAMP(@started_at),
                ended_at = TIMESTAMP(@ended_at),
                error_message = @error_message
            WHEN NOT MATCHED THEN
              INSERT (run_id, mode, status, versions_json, summary_json, started_at, ended_at, created_date, error_message)
              VALUES (
                @run_id, @mode, @status, PARSE_JSON(@versions_json), PARSE_JSON(@summary_json),
                TIMESTAMP(@started_at), TIMESTAMP(@ended_at), DATE(@created_date), @error_message
              )
            """,
            [
                bigquery.ScalarQueryParameter("run_id", "STRING", run.run_id),
                bigquery.ScalarQueryParameter("mode", "STRING", run.mode),
                bigquery.ScalarQueryParameter("status", "STRING", run.status),
                bigquery.ScalarQueryParameter("versions_json", "STRING", run.versions.model_dump_json()),
                bigquery.ScalarQueryParameter("summary_json", "STRING", run.summary.model_dump_json()),
                bigquery.ScalarQueryParameter("started_at", "STRING", run.started_at),
                bigquery.ScalarQueryParameter("ended_at", "STRING", run.ended_at),
                bigquery.ScalarQueryParameter("created_date", "STRING", run.created_date),
                bigquery.ScalarQueryParameter("error_message", "STRING", run.error_message),
            ],
        )

    @staticmethod
    def _row_to_run(row: Dict[str, Any]) -> EvaluationRunRecord:
        versions_raw = row["versions_json"]
        summary_raw = row["summary_json"]
        if isinstance(versions_raw, str):
            versions_raw = json.loads(versions_raw)
        if isinstance(summary_raw, str):
            summary_raw = json.loads(summary_raw)
        return EvaluationRunRecord(
            run_id=row["run_id"],
            mode=row["mode"],
            status=row["status"],
            versions=VersionManifest.model_validate(versions_raw),
            summary=RunSummaryMetrics.model_validate(summary_raw),
            started_at=str(row["started_at"]) if row["started_at"] is not None else None,
            ended_at=str(row["ended_at"]) if row["ended_at"] is not None else None,
            created_date=str(row["created_date"]),
            error_message=row.get("error_message"),
        )

    def get_run(self, run_id: str) -> Optional[EvaluationRunRecord]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("evaluation_runs")}
            WHERE run_id = @run_id
              AND created_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 3650 DAY)
            LIMIT 1
            """,
            [bigquery.ScalarQueryParameter("run_id", "STRING", run_id)],
        )
        if not rows:
            return None
        return self._row_to_run(dict(rows[0]))

    def list_runs(self, limit: int = 50) -> List[EvaluationRunRecord]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("evaluation_runs")}
            WHERE created_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 365 DAY)
            ORDER BY created_date DESC, started_at DESC
            LIMIT @limit
            """,
            [bigquery.ScalarQueryParameter("limit", "INT64", limit)],
        )
        return [self._row_to_run(dict(r)) for r in rows]

    def upsert_result_idempotent(self, result: EvaluationResultRecord) -> None:
        output_json = json.dumps(result.agent_output, ensure_ascii=False) if result.agent_output is not None else None
        self._query(
            f"""
            MERGE {self._table("evaluation_results")} T
            USING (
              SELECT @run_id AS run_id, @test_id AS test_id, @metric_name AS metric_name, @attempt_id AS attempt_id
            ) S
            ON T.run_id = S.run_id
               AND T.test_id = S.test_id
               AND T.metric_name = S.metric_name
               AND T.attempt_id = S.attempt_id
            WHEN MATCHED THEN
              UPDATE SET
                agent_output_json = PARSE_JSON(@agent_output_json),
                predicted_label = @predicted_label,
                score = @score,
                passed = @passed,
                reason = @reason,
                status = @status,
                selected_reference_ids = @selected_reference_ids,
                label_match = @label_match,
                unsafe_clear = @unsafe_clear,
                had_expected_label = @had_expected_label,
                duration_ms = @duration_ms,
                error_message = @error_message,
                versions_json = PARSE_JSON(@versions_json)
            WHEN NOT MATCHED THEN
              INSERT (
                run_id, test_id, metric_name, attempt_id, agent_id, agent_output_json,
                predicted_label, score, passed, reason, status, selected_reference_ids,
                label_match, unsafe_clear, had_expected_label, duration_ms, error_message,
                versions_json, created_date
              ) VALUES (
                @run_id, @test_id, @metric_name, @attempt_id, @agent_id, PARSE_JSON(@agent_output_json),
                @predicted_label, @score, @passed, @reason, @status, @selected_reference_ids,
                @label_match, @unsafe_clear, @had_expected_label, @duration_ms, @error_message,
                PARSE_JSON(@versions_json), DATE(@created_date)
              )
            """,
            [
                bigquery.ScalarQueryParameter("run_id", "STRING", result.run_id),
                bigquery.ScalarQueryParameter("test_id", "STRING", result.test_id),
                bigquery.ScalarQueryParameter("metric_name", "STRING", result.metric_name),
                bigquery.ScalarQueryParameter("attempt_id", "INT64", result.attempt_id),
                bigquery.ScalarQueryParameter("agent_id", "STRING", result.agent_id),
                bigquery.ScalarQueryParameter("agent_output_json", "STRING", output_json),
                bigquery.ScalarQueryParameter("predicted_label", "STRING", result.predicted_label),
                bigquery.ScalarQueryParameter("score", "FLOAT64", result.score),
                bigquery.ScalarQueryParameter("passed", "BOOL", result.passed),
                bigquery.ScalarQueryParameter("reason", "STRING", result.reason),
                bigquery.ScalarQueryParameter("status", "STRING", result.status),
                bigquery.ArrayQueryParameter("selected_reference_ids", "STRING", result.selected_reference_ids),
                bigquery.ScalarQueryParameter("label_match", "BOOL", result.label_match),
                bigquery.ScalarQueryParameter("unsafe_clear", "BOOL", result.unsafe_clear),
                bigquery.ScalarQueryParameter("had_expected_label", "BOOL", result.had_expected_label),
                bigquery.ScalarQueryParameter("duration_ms", "FLOAT64", result.duration_ms),
                bigquery.ScalarQueryParameter("error_message", "STRING", result.error_message),
                bigquery.ScalarQueryParameter("versions_json", "STRING", json.dumps(result.versions)),
                bigquery.ScalarQueryParameter("created_date", "STRING", result.created_date),
            ],
        )

    def get_run_results(self, run_id: str) -> List[EvaluationResultRecord]:
        rows = self._query(
            f"""
            SELECT * FROM {self._table("evaluation_results")}
            WHERE run_id = @run_id
              AND created_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 3650 DAY)
            QUALIFY ROW_NUMBER() OVER (
              PARTITION BY run_id, test_id, metric_name ORDER BY attempt_id DESC
            ) = 1
            ORDER BY test_id ASC
            """,
            [bigquery.ScalarQueryParameter("run_id", "STRING", run_id)],
        )
        results: List[EvaluationResultRecord] = []
        for r in rows:
            d = dict(r)
            out_raw = d.pop("agent_output_json", None)
            if isinstance(out_raw, str):
                out_raw = json.loads(out_raw)
            vers_raw = d.pop("versions_json", {})
            if isinstance(vers_raw, str):
                vers_raw = json.loads(vers_raw)
            results.append(
                EvaluationResultRecord(
                    run_id=d["run_id"],
                    test_id=d["test_id"],
                    metric_name=d["metric_name"],
                    attempt_id=d["attempt_id"],
                    agent_id=d.get("agent_id"),
                    agent_output=out_raw,
                    predicted_label=d.get("predicted_label"),
                    score=d.get("score"),
                    passed=d.get("passed"),
                    reason=d.get("reason") or "",
                    status=d["status"],
                    selected_reference_ids=list(d.get("selected_reference_ids") or []),
                    label_match=d.get("label_match"),
                    unsafe_clear=d.get("unsafe_clear"),
                    had_expected_label=bool(d.get("had_expected_label", False)),
                    duration_ms=float(d.get("duration_ms") or 0.0),
                    error_message=d.get("error_message"),
                    versions=vers_raw,
                    created_date=str(d["created_date"]),
                )
            )
        return results
