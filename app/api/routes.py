"""FastAPI routes and application factory for the Agent Evaluation Platform."""

from __future__ import annotations
from pathlib import Path
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse

from app.config.loader import PlatformConfig, load_config
from app.datasets.validator import (
    parse_and_validate_reference_dataset,
    parse_and_validate_test_dataset,
    validate_skill_upload,
)
from app.metrics.deepeval_metrics import GEvalJudge
from app.models.agent import AgentRegistrationRequest, AgentVersion
from app.models.dataset import DatasetVersion
from app.models.evaluation_result import (
    EvaluationResultRecord,
    EvaluationRunRecord,
    VersionManifest,
)
from app.models.skill import SkillVersion
from app.runner.evaluation_runner import (
    EvaluationPipeline,
    RunJob,
    current_deepeval_version,
)
from app.security.guards import validate_outbound_endpoint
from app.storage import create_stores
from app.storage.interfaces import BlobStore, EvaluationMetadataStore
from app.worker.queue_worker import SingleQueueWorker


class PlatformContainer:
    """Holds shared platform services bound to the FastAPI application state."""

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
        self.pipeline = EvaluationPipeline(
            config=config,
            metadata_store=metadata_store,
            blob_store=blob_store,
            judge=judge,
        )
        self.worker = SingleQueueWorker(pipeline=self.pipeline)


def _get_container(request: Request) -> PlatformContainer:
    return request.app.state.container


def create_app(
    config: Optional[PlatformConfig] = None,
    metadata_store: Optional[EvaluationMetadataStore] = None,
    blob_store: Optional[BlobStore] = None,
    judge: Optional[GEvalJudge] = None,
) -> FastAPI:
    """Create configured FastAPI application with single asyncio.Queue worker lifespan."""
    cfg = config or load_config()
    if metadata_store is None or blob_store is None:
        default_meta, default_blobs = create_stores(cfg.storage)
        metadata_store = metadata_store or default_meta
        blob_store = blob_store or default_blobs

    container = PlatformContainer(
        config=cfg,
        metadata_store=metadata_store,
        blob_store=blob_store,
        judge=judge,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container.metadata_store.ensure_schema()
        app.state.container.blob_store.purge_expired_staging(cfg.storage.staging_ttl_seconds)
        await app.state.container.worker.start()
        try:
            yield
        finally:
            await app.state.container.worker.stop()

    app = FastAPI(
        title="Agent Evaluation Platform",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.container = container

    @app.get("/", response_class=HTMLResponse)
    def ui_home() -> str:
        html_path = Path(__file__).resolve().parent.parent / "ui" / "index.html"
        return html_path.read_text(encoding="utf-8")

    @app.get("/health")
    def health(request: Request) -> Dict[str, Any]:
        c = _get_container(request)
        return {
            "status": "ok",
            "storage_backend": c.config.storage.backend,
            "worker": "asyncio.Queue (single)",
        }

    @app.post("/api/v1/agents", response_model=AgentVersion)
    def register_agent(request: Request, body: AgentRegistrationRequest) -> AgentVersion:
        c = _get_container(request)
        if body.endpoint:
            try:
                validate_outbound_endpoint(
                    body.endpoint,
                    allowed_hosts=c.config.security.allowed_agent_hosts,
                    allow_private_network=c.config.security.allow_private_network,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return c.metadata_store.save_agent_version(body)

    @app.get("/api/v1/agents", response_model=List[AgentVersion])
    def list_agents(request: Request) -> List[AgentVersion]:
        return _get_container(request).metadata_store.list_agents()

    @app.get("/api/v1/agents/{agent_id}", response_model=AgentVersion)
    def get_agent(
        request: Request, agent_id: str, version: Optional[int] = None
    ) -> AgentVersion:
        agent = _get_container(request).metadata_store.get_agent_version(agent_id, version)
        if agent is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        return agent

    @app.post("/api/v1/skills", response_model=SkillVersion)
    async def upload_skill(
        request: Request,
        skill_id: str = Form(...),
        name: str = Form(...),
        file: UploadFile = File(...),
    ) -> SkillVersion:
        c = _get_container(request)
        raw_bytes = await file.read()
        try:
            fmt, skill_text, content_hash = validate_skill_upload(
                filename=file.filename or "skill.md",
                raw_bytes=raw_bytes,
                max_bytes=c.config.security.max_upload_bytes,
            )
            return c.metadata_store.save_skill_version(
                skill_id=skill_id,
                name=name,
                fmt=fmt,
                skill_text=skill_text,
                content_hash=content_hash,
                blob_store=c.blob_store,
                filename=file.filename or f"{skill_id}.{fmt}",
                raw_bytes=raw_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/skills", response_model=List[SkillVersion])
    def list_skills(request: Request) -> List[SkillVersion]:
        return _get_container(request).metadata_store.list_skills()

    @app.post("/api/v1/reference-datasets", response_model=DatasetVersion)
    async def upload_reference_dataset(
        request: Request,
        dataset_id: str = Form(...),
        file: UploadFile = File(...),
    ) -> DatasetVersion:
        c = _get_container(request)
        raw_bytes = await file.read()
        try:
            records, report = parse_and_validate_reference_dataset(
                filename=file.filename or "references.json",
                raw_bytes=raw_bytes,
                max_bytes=c.config.security.max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if not report.valid:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Reference dataset validation failed.",
                    "errors": [e.model_dump() for e in report.errors],
                },
            )
        return c.metadata_store.save_reference_dataset(
            dataset_id=dataset_id.strip(),
            content_hash=report.content_hash,
            records=records,
            blob_store=c.blob_store,
        )

    @app.get("/api/v1/reference-datasets", response_model=List[DatasetVersion])
    def list_reference_datasets(request: Request) -> List[DatasetVersion]:
        return _get_container(request).metadata_store.list_reference_datasets()

    @app.post("/api/v1/runs", status_code=202)
    async def start_evaluation_run(
        request: Request,
        mode: Literal["live", "submitted"] = Form("live"),
        agent_id: Optional[str] = Form(None),
        agent_version: Optional[int] = Form(None),
        skill_id: Optional[str] = Form(None),
        skill_version: Optional[int] = Form(None),
        reference_dataset_id: Optional[str] = Form(None),
        reference_dataset_version: Optional[int] = Form(None),
        test_dataset_id: str = Form("uploaded-tests"),
        file: UploadFile = File(...),
    ) -> Dict[str, Any]:
        c = _get_container(request)
        agent = None
        clean_agent_id = agent_id.strip() if agent_id and agent_id.strip() else None
        if clean_agent_id:
            agent = c.metadata_store.get_agent_version(clean_agent_id, agent_version)
            if agent is None:
                raise HTTPException(status_code=404, detail=f"Agent '{clean_agent_id}' not found.")
        elif mode == "live":
            raise HTTPException(status_code=400, detail="agent_id is required for live mode.")

        # Resolve optional skill & reference dataset (explicit params override agent defaults)
        eff_skill_id = (skill_id.strip() if skill_id and skill_id.strip() else None) or (
            agent.skill_id if agent else None
        )
        eff_skill_ver = skill_version or (agent.skill_version if agent else None)
        skill = None
        if eff_skill_id:
            skill = c.metadata_store.get_skill_version(eff_skill_id, eff_skill_ver)
            if skill is None:
                raise HTTPException(status_code=404, detail=f"Skill '{eff_skill_id}' not found.")

        eff_ref_id = (
            reference_dataset_id.strip() if reference_dataset_id and reference_dataset_id.strip() else None
        ) or (agent.reference_dataset_id if agent else None)
        eff_ref_ver = reference_dataset_version or (agent.reference_dataset_version if agent else None)
        ref_ds = None
        if eff_ref_id:
            ref_ds = c.metadata_store.get_dataset_version(eff_ref_id, eff_ref_ver)
            if ref_ds is None or ref_ds.dataset_kind != "reference":
                raise HTTPException(
                    status_code=404, detail=f"Reference dataset '{eff_ref_id}' not found."
                )

        raw_bytes = await file.read()
        try:
            test_cases, report = parse_and_validate_test_dataset(
                filename=file.filename or "tests.json",
                raw_bytes=raw_bytes,
                require_actual_output=(mode == "submitted"),
                max_bytes=c.config.security.max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if not report.valid:
            c.metadata_store.record_test_dataset_metadata(
                dataset_id=test_dataset_id.strip(),
                content_hash=report.content_hash,
                row_count=report.row_count,
                validation_status="invalid",
            )
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Test dataset validation failed.",
                    "errors": [e.model_dump() for e in report.errors],
                },
            )

        c.metadata_store.record_test_dataset_metadata(
            dataset_id=test_dataset_id.strip(),
            content_hash=report.content_hash,
            row_count=len(test_cases),
            validation_status="valid",
        )

        run_id = f"run_{uuid.uuid4().hex[:12]}"
        staging_ref = c.blob_store.stage_test_file(
            run_id=run_id,
            filename=file.filename or "tests.json",
            raw_bytes=raw_bytes,
        )

        versions = VersionManifest(
            agent_id=agent.agent_id if agent else None,
            agent_version=agent.version if agent else None,
            adapter_type=agent.adapter_type if agent else "submitted",
            adapter_version=agent.adapter_version if agent else "submitted_v1",
            skill_id=skill.skill_id if skill else None,
            skill_version=skill.version if skill else None,
            reference_dataset_id=ref_ds.dataset_id if ref_ds else None,
            reference_dataset_version=ref_ds.version if ref_ds else None,
            test_dataset_id=test_dataset_id.strip(),
            test_dataset_hash=report.content_hash,
            selection_policy_version=c.config.reference_selection.policy_version,
            rubric_version=c.config.judge.rubric_version,
            deepeval_version=current_deepeval_version(),
            judge_model=c.config.judge.model or c.config.judge.provider,
        )
        job = RunJob(
            run_id=run_id,
            staging_ref=staging_ref,
            mode=mode,
            total_cases=len(test_cases),
            versions=versions,
            agent=agent,
            skill=skill,
        )
        progress = await c.worker.enqueue(job)
        return {
            "run_id": run_id,
            "status": progress.status,
            "versions": versions.model_dump(),
        }

    @app.get("/api/v1/runs", response_model=List[EvaluationRunRecord])
    def list_runs(request: Request, limit: int = 50) -> List[EvaluationRunRecord]:
        return _get_container(request).metadata_store.list_runs(limit=limit)

    @app.get("/api/v1/runs/{run_id}")
    def get_run(request: Request, run_id: str) -> Dict[str, Any]:
        c = _get_container(request)
        run = c.metadata_store.get_run(run_id)
        live = c.worker.get_progress(run_id)
        if run is None and live is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return {
            "run": run.model_dump() if run else None,
            "progress": live.model_dump() if live else None,
        }

    @app.get("/api/v1/runs/{run_id}/results", response_model=List[EvaluationResultRecord])
    def get_run_results(request: Request, run_id: str) -> List[EvaluationResultRecord]:
        c = _get_container(request)
        run = c.metadata_store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return c.metadata_store.get_run_results(run_id)

    @app.post("/api/v1/runs/{run_id}/cancel")
    def cancel_run(request: Request, run_id: str) -> Dict[str, Any]:
        c = _get_container(request)
        if not c.worker.cancel_run(run_id):
            raise HTTPException(status_code=404, detail=f"Active or queued run '{run_id}' not found.")
        return {"run_id": run_id, "status": "cancelling"}

    return app
