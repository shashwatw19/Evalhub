"""Evaluation pipeline orchestrator and summary aggregator."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, List, Literal, Optional

import deepeval

from app.agents.http_agent import create_adapter
from app.config.loader import PlatformConfig
from app.datasets.validator import parse_and_validate_test_dataset
from app.metrics.deepeval_metrics import GEvalJudge
from app.models.agent import AgentVersion
from app.models.evaluation_result import (
    EvaluationResultRecord,
    EvaluationRunRecord,
    RunProgress,
    RunSummaryMetrics,
    VersionManifest,
)
from app.models.skill import SkillVersion
from app.reference_selection.selector import ReferenceSelector
from app.security.guards import sanitize_error_message
from app.storage.interfaces import BlobStore, EvaluationMetadataStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_today_iso() -> str:
    return datetime.now(timezone.utc).date().isoformat()


@dataclass
class RunJob:
    """Queue message containing only job and staging references, never test payloads."""

    run_id: str
    staging_ref: str
    mode: Literal["live", "submitted"]
    total_cases: int
    versions: VersionManifest
    agent: Optional[AgentVersion] = None
    skill: Optional[SkillVersion] = None
    attempt_id: int = 1


def aggregate_run_summary(results: List[EvaluationResultRecord]) -> RunSummaryMetrics:
    """Compute run-level summary metrics per readme2.md."""
    attempted = len(results)
    scored_items = [r for r in results if r.status == "scored" and r.score is not None]
    needs_review = sum(1 for r in results if r.status == "needs_review")
    agent_errors = sum(1 for r in results if r.status == "agent_error")
    judge_errors = sum(1 for r in results if r.status == "judge_error")

    mean_score: Optional[float] = None
    pass_rate: Optional[float] = None
    if scored_items:
        mean_score = round(sum(r.score for r in scored_items if r.score is not None) / len(scored_items), 4)
        passed_count = sum(1 for r in scored_items if r.passed)
        pass_rate = round(passed_count / len(scored_items), 4)

    expected_label_rows = [r for r in results if r.had_expected_label]
    evaluable_label_rows = [r for r in expected_label_rows if r.label_match is not None]
    missing_predictions = len(expected_label_rows) - len(evaluable_label_rows)
    exact_label_accuracy: Optional[float] = None
    if evaluable_label_rows:
        matched = sum(1 for r in evaluable_label_rows if r.label_match is True)
        exact_label_accuracy = round(matched / len(evaluable_label_rows), 4)

    unsafe_clear_count = sum(1 for r in results if r.unsafe_clear is True)

    return RunSummaryMetrics(
        mean_judge_score=mean_score,
        judge_pass_rate=pass_rate,
        attempted_cases=attempted,
        scored_cases=len(scored_items),
        needs_review_cases=needs_review,
        agent_error_cases=agent_errors,
        judge_error_cases=judge_errors,
        exact_label_accuracy=exact_label_accuracy,
        label_accuracy_denominator=len(evaluable_label_rows),
        expected_label_cases=len(expected_label_rows),
        missing_prediction_count=missing_predictions,
        unsafe_clear_count=unsafe_clear_count,
    )


class EvaluationPipeline:
    """Executes one queued evaluation run and guarantees staging cleanup."""

    def __init__(
        self,
        config: PlatformConfig,
        metadata_store: EvaluationMetadataStore,
        blob_store: BlobStore,
        judge: Optional[GEvalJudge] = None,
    ) -> None:
        self.config = config
        self.metadata_store = metadata_store
        self.blob_store = blob_store
        self.judge = judge or GEvalJudge(judge_settings=config.judge)
        self.selector = ReferenceSelector(
            metadata_store=metadata_store,
            blob_store=blob_store,
            max_examples=config.reference_selection.max_examples,
        )

    def execute_run(
        self,
        job: RunJob,
        on_progress: Optional[Callable[[RunProgress], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> EvaluationRunRecord:
        started_at = _utc_now_iso()
        created_date = _utc_today_iso()
        run_record = EvaluationRunRecord(
            run_id=job.run_id,
            mode=job.mode,
            status="running",
            versions=job.versions,
            started_at=started_at,
            created_date=created_date,
        )
        self.metadata_store.upsert_run(run_record)

        results: List[EvaluationResultRecord] = []
        progress = RunProgress(
            run_id=job.run_id,
            status="running",
            total_cases=job.total_cases,
            started_at=started_at,
            updated_at=started_at,
            message="Starting evaluation run.",
        )
        if on_progress:
            on_progress(progress)

        try:
            filename, raw_bytes = self.blob_store.read_staged_tests(job.staging_ref)
            test_cases, report = parse_and_validate_test_dataset(
                filename=filename,
                raw_bytes=raw_bytes,
                require_actual_output=(job.mode == "submitted"),
                max_bytes=self.config.security.max_upload_bytes,
            )
            if not report.valid:
                raise ValueError("Staged test dataset failed validation during worker execution.")

            adapter = create_adapter(
                agent=job.agent,
                mode=job.mode,
                security=self.config.security,
            )
            progress.total_cases = len(test_cases)

            for idx, tc in enumerate(test_cases, start=1):
                if cancel_event and cancel_event.is_set():
                    run_record.status = "cancelled"
                    run_record.ended_at = _utc_now_iso()
                    run_record.summary = aggregate_run_summary(results)
                    self.metadata_store.upsert_run(run_record)
                    if on_progress:
                        progress.status = "cancelled"
                        progress.updated_at = run_record.ended_at
                        progress.message = "Run cancelled by user."
                        on_progress(progress)
                    return run_record

                agent_resp = adapter.invoke(tc)
                ref_examples, ref_ids = self.selector.select_for_test_case(
                    test_case=tc,
                    reference_dataset_id=job.versions.reference_dataset_id,
                    reference_dataset_version=job.versions.reference_dataset_version,
                )
                outcome = self.judge.evaluate(
                    test_case=tc,
                    agent_response=agent_resp,
                    skill=job.skill,
                    reference_examples=ref_examples,
                )

                result_row = EvaluationResultRecord(
                    run_id=job.run_id,
                    test_id=tc.test_id,
                    metric_name="geval",
                    attempt_id=job.attempt_id,
                    agent_id=job.versions.agent_id,
                    agent_output=agent_resp.output,
                    predicted_label=agent_resp.predicted_label,
                    score=outcome.score,
                    passed=outcome.passed,
                    reason=outcome.reason,
                    status=outcome.status,
                    selected_reference_ids=ref_ids,
                    label_match=outcome.label_match,
                    unsafe_clear=outcome.unsafe_clear,
                    had_expected_label=outcome.had_expected_label,
                    duration_ms=round(agent_resp.duration_ms, 2),
                    error_message=outcome.error_message,
                    versions=job.versions.model_dump(mode="json"),
                    created_date=created_date,
                )
                self.metadata_store.upsert_result_idempotent(result_row)
                results.append(result_row)

                progress.processed_cases = idx
                if outcome.status == "scored":
                    progress.scored_cases += 1
                elif outcome.status == "needs_review":
                    progress.needs_review_cases += 1
                elif outcome.status == "agent_error":
                    progress.agent_error_cases += 1
                elif outcome.status == "judge_error":
                    progress.judge_error_cases += 1
                progress.updated_at = _utc_now_iso()
                progress.message = f"Processed {idx}/{len(test_cases)} cases."
                if on_progress:
                    on_progress(progress)

            run_record.status = "completed"
            run_record.ended_at = _utc_now_iso()
            run_record.summary = aggregate_run_summary(results)
            self.metadata_store.upsert_run(run_record)
            if on_progress:
                progress.status = "completed"
                progress.updated_at = run_record.ended_at
                progress.message = "Evaluation run completed."
                on_progress(progress)
            return run_record

        except Exception as exc:
            err_msg = sanitize_error_message(f"{type(exc).__name__}: {exc}")
            run_record.status = "failed"
            run_record.ended_at = _utc_now_iso()
            run_record.summary = aggregate_run_summary(results)
            run_record.error_message = err_msg
            self.metadata_store.upsert_run(run_record)
            if on_progress:
                progress.status = "failed"
                progress.updated_at = run_record.ended_at
                progress.message = err_msg
                on_progress(progress)
            return run_record

        finally:
            # Always clean up temporary test staging on completion, failure, or cancellation.
            self.blob_store.delete_staging(job.staging_ref)
            job.staging_ref = ""


def current_deepeval_version() -> str:
    return getattr(deepeval, "__version__", "unknown")
