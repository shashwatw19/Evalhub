"""Single background worker backed by asyncio.Queue."""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone
from typing import Dict, Optional

from app.models.evaluation_result import EvaluationRunRecord, RunProgress
from app.runner.evaluation_runner import EvaluationPipeline, RunJob


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SingleQueueWorker:
    """
    Single in-process background worker consuming RunJob items from asyncio.Queue.
    - Queue messages carry only run_id + staging_ref (never test payloads).
    - Live progress is served from execution memory rather than polling BigQuery.
    """

    def __init__(self, pipeline: EvaluationPipeline) -> None:
        self.pipeline = pipeline
        self._queue: Optional[asyncio.Queue[RunJob]] = None
        self._task: Optional[asyncio.Task[None]] = None
        self._progress: Dict[str, RunProgress] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._queued_jobs: Dict[str, RunJob] = {}
        self._running = False

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._queue = asyncio.Queue()
        self._running = True
        self._task = asyncio.create_task(self._consume_loop(), name="eval-single-worker")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        # Cleanup any unstarted staged files if shutting down
        for job in list(self._queued_jobs.values()):
            self.pipeline.blob_store.delete_staging(job.staging_ref)
        self._queued_jobs.clear()

    async def enqueue(self, job: RunJob) -> RunProgress:
        if self._queue is None:
            await self.start()
        assert self._queue is not None

        now = _utc_now_iso()
        progress = RunProgress(
            run_id=job.run_id,
            status="queued",
            total_cases=job.total_cases,
            updated_at=now,
            message="Queued for single-worker execution.",
        )
        self._progress[job.run_id] = progress
        self._cancel_events[job.run_id] = threading.Event()
        self._queued_jobs[job.run_id] = job

        initial_record = EvaluationRunRecord(
            run_id=job.run_id,
            mode=job.mode,
            status="queued",
            versions=job.versions,
            created_date=datetime.now(timezone.utc).date().isoformat(),
        )
        self.pipeline.metadata_store.upsert_run(initial_record)
        await self._queue.put(job)
        return progress

    def get_progress(self, run_id: str) -> Optional[RunProgress]:
        return self._progress.get(run_id)

    def cancel_run(self, run_id: str) -> bool:
        ev = self._cancel_events.get(run_id)
        if ev is None:
            return False
        ev.set()
        progress = self._progress.get(run_id)
        if progress and progress.status == "queued":
            job = self._queued_jobs.pop(run_id, None)
            if job:
                self.pipeline.blob_store.delete_staging(job.staging_ref)
                job.staging_ref = ""
                existing = self.pipeline.metadata_store.get_run(run_id)
                if existing:
                    existing.status = "cancelled"
                    existing.ended_at = _utc_now_iso()
                    self.pipeline.metadata_store.upsert_run(existing)
            progress.status = "cancelled"
            progress.updated_at = _utc_now_iso()
            progress.message = "Cancelled before execution started."
        return True

    async def wait_until_idle(self) -> None:
        if self._queue is not None:
            await self._queue.join()

    def _update_progress(self, progress: RunProgress) -> None:
        self._progress[progress.run_id] = progress.model_copy()

    async def _consume_loop(self) -> None:
        assert self._queue is not None
        while self._running:
            job = await self._queue.get()
            try:
                self._queued_jobs.pop(job.run_id, None)
                cancel_ev = self._cancel_events.get(job.run_id)
                if cancel_ev and cancel_ev.is_set():
                    if job.staging_ref:
                        self.pipeline.blob_store.delete_staging(job.staging_ref)
                        job.staging_ref = ""
                    continue
                await asyncio.to_thread(
                    self.pipeline.execute_run,
                    job,
                    self._update_progress,
                    cancel_ev,
                )
            finally:
                self._queue.task_done()
