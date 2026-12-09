"""Comprehensive tests for the consolidated Agent Evaluation Platform (readme2.md)."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.agents.http_agent import (
    FraudCopilotAdapter,
    StandardHTTPAdapter,
    SubmittedOutputAdapter,
)
from app.api.routes import create_app
from app.config.loader import JudgeSettings, PlatformConfig, SecuritySettings, load_config
from app.datasets.validator import (
    parse_and_validate_reference_dataset,
    parse_and_validate_test_dataset,
    validate_skill_upload,
)
from app.metrics.deepeval_metrics import GEvalJudge, compute_label_indicators
from app.models.agent import AgentRegistrationRequest
from app.models.agent_response import AgentAdapterResponse
from app.models.dataset import EphemeralTestCase
from app.models.evaluation_result import EvaluationResultRecord
from app.reference_selection.selector import ReferenceSelector
from app.security.guards import validate_outbound_endpoint
from app.security.secrets import resolve_secret_ref
from app.storage.bigquery_store import BigQueryMetadataStore
from app.storage.gcs_store import GCSArtifactStore
from app.storage.local_store import InMemoryMetadataStore, LocalBlobStore


def test_config_loads_and_validates_settings():
    cfg = load_config(Path(__file__).resolve().parents[1] / "app" / "config" / "settings.yaml")
    assert cfg.storage.backend == "local"
    assert cfg.storage.bigquery_dataset == "agent_evaluation"
    assert cfg.judge.pass_threshold == 0.7
    assert cfg.reference_selection.max_examples == 3


def test_upload_validation_contracts_and_row_errors():
    # Skill validation: accepts md/yaml, rejects py
    fmt, text, digest = validate_skill_upload("playbook.yaml", b"rules:\n  - verify velocity\n")
    assert fmt == "yaml"
    assert "verify velocity" in text
    assert len(digest) == 64

    with pytest.raises(ValueError, match="Unsupported file extension"):
        validate_skill_upload("evil.py", b"import os\n")

    # Reference CSV validation with JSON evidence & duplicate detection
    csv_ref = (
        "case_id,case_type,case_date,reviewed_at,evidence,reviewed_outcome,reviewed_reason,approved\n"
        'HIST-1,velocity,2026-01-10,2026-01-11,"Two cities in 15m",VERIFY,"Verify cardholder",true\n'
        'HIST-1,velocity,2026-01-12,2026-01-13,"Duplicate row",CLEAR,"Dup",true\n'
    ).encode("utf-8")
    refs, ref_report = parse_and_validate_reference_dataset("refs.csv", csv_ref)
    assert ref_report.valid is False
    assert len(refs) == 1
    assert any("Duplicate case_id" in e.message for e in ref_report.errors)

    # Test dataset validation: submitted mode requires actual_output
    test_json = json.dumps([
        {
            "test_id": "T-1",
            "case_type": "velocity",
            "evaluation_cutoff": "2026-02-01",
            "agent_input": {"alert_id": "SYN-001"},
            "case_evidence": "Velocity spike",
        }
    ]).encode("utf-8")
    _, test_report = parse_and_validate_test_dataset(
        "tests.json", test_json, require_actual_output=True
    )
    assert test_report.valid is False
    assert test_report.errors[0].field == "actual_output"


def test_security_secret_ref_and_endpoint_allowlist(monkeypatch):
    with pytest.raises(ValueError, match="Credentials must not be stored"):
        AgentRegistrationRequest(
            agent_id="bad-agent",
            name="Bad",
            adapter_type="http",
            endpoint="https://agent.example.com/invoke",
            secret_ref="sk-raw-secret-token",
        )

    with pytest.raises(ValueError, match="embedded credentials"):
        AgentRegistrationRequest(
            agent_id="bad-url",
            name="Bad URL",
            adapter_type="http",
            endpoint="https://user:pass@agent.example.com/invoke",
        )

    monkeypatch.setenv("TEST_AGENT_TOKEN", "tok_123")
    assert resolve_secret_ref("env://TEST_AGENT_TOKEN") == "tok_123"

    with pytest.raises(ValueError, match="not in security.allowed_agent_hosts"):
        validate_outbound_endpoint(
            "https://untrusted.example.com/invoke",
            allowed_hosts=["approved.internal"],
            allow_private_network=False,
        )


def test_reference_selection_enforces_temporal_cutoff_and_excludes_self():
    meta = InMemoryMetadataStore()
    blobs = LocalBlobStore()
    raw_refs = json.dumps([
        {
            "case_id": "HIST-OLD",
            "case_type": "velocity",
            "case_date": "2026-01-10",
            "reviewed_at": "2026-01-11",
            "evidence": "Old velocity evidence",
            "reviewed_outcome": "VERIFY",
            "reviewed_reason": "Prior decision",
            "approved": True,
        },
        {
            "case_id": "HIST-UNAPPROVED",
            "case_type": "velocity",
            "case_date": "2026-01-12",
            "reviewed_at": "2026-01-13",
            "evidence": "Unapproved evidence",
            "reviewed_outcome": "CLEAR",
            "reviewed_reason": "Draft",
            "approved": False,
        },
        {
            "case_id": "HIST-ON-CUTOFF",
            "case_type": "velocity",
            "case_date": "2026-01-31",
            "reviewed_at": "2026-02-01",
            "evidence": "Reviewed on cutoff day (must exclude)",
            "reviewed_outcome": "BLOCK",
            "reviewed_reason": "Cutoff edge",
            "approved": True,
        },
        {
            "case_id": "HIST-FUTURE",
            "case_type": "velocity",
            "case_date": "2026-02-10",
            "reviewed_at": "2026-02-11",
            "evidence": "Future leakage evidence",
            "reviewed_outcome": "BLOCK",
            "reviewed_reason": "Future",
            "approved": True,
        },
        {
            "case_id": "TEST-SELF",
            "case_type": "velocity",
            "case_date": "2026-01-05",
            "reviewed_at": "2026-01-06",
            "evidence": "Same ID as test case",
            "reviewed_outcome": "VERIFY",
            "reviewed_reason": "Self match",
            "approved": True,
        },
    ]).encode("utf-8")

    records, report = parse_and_validate_reference_dataset("refs.json", raw_refs)
    assert report.valid
    ds = meta.save_reference_dataset("fraud-refs", report.content_hash, records, blobs)

    selector = ReferenceSelector(meta, blobs, max_examples=5)
    tc = EphemeralTestCase(
        test_id="TEST-SELF",
        case_type="velocity",
        evaluation_cutoff=date(2026, 2, 1),
        agent_input={"alert_id": "SYN-1"},
        case_evidence="New case evidence",
    )
    selected, selected_ids = selector.select_for_test_case(tc, ds.dataset_id, ds.version)
    assert selected_ids == ["HIST-OLD"]
    assert len(selected) == 1
    assert selected[0].evidence == "Old velocity evidence"


def test_adapters_standard_submitted_and_mock_fraud_copilot(monkeypatch):
    tc = EphemeralTestCase(
        test_id="T-1",
        case_type="velocity",
        evaluation_cutoff=date(2026, 2, 1),
        agent_input={"alert_id": "SYN-001"},
        case_evidence="Velocity evidence",
        expected_output="VERIFY with customer",
        expected_label="VERIFY",
        actual_output="CLEAR transaction",
    )

    # Submitted mode reads actual_output only
    sub_resp = SubmittedOutputAdapter().invoke(tc)
    assert sub_resp.execution_status == "completed"
    assert sub_resp.predicted_label == "CLEAR"

    # Standard HTTP adapter sends {"input": ...}, never expected_output
    captured = {}

    class FakeResp:
        def __init__(self, data: dict):
            self._buf = io.BytesIO(json.dumps(data).encode("utf-8"))

        def read(self, *a):
            return self._buf.read(*a)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    std = StandardHTTPAdapter(endpoint="http://127.0.0.1:9999/investigate")

    def fake_std_open(req, timeout=None):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResp({"output": "VERIFY alert SYN-001."})

    monkeypatch.setattr(std._opener, "open", fake_std_open)
    std_resp = std.invoke(tc)
    assert captured["body"] == {"input": {"alert_id": "SYN-001"}}
    assert "expected_output" not in captured["body"]
    assert std_resp.execution_status == "completed"
    assert std_resp.predicted_label == "VERIFY"

    # Fraud Copilot adapter explicitly handles ERROR, BLOCKED, CLARIFICATION_NEEDED
    copilot = FraudCopilotAdapter(endpoint="http://127.0.0.1:9999/api/copilot/investigate")
    for raw_status, expected_exec in [
        ("ERROR", "error"),
        ("BLOCKED", "blocked"),
        ("CLARIFICATION_NEEDED", "clarification_needed"),
    ]:
        monkeypatch.setattr(
            copilot._opener,
            "open",
            lambda _req, timeout=None, st=raw_status: FakeResp({"status": st, "reason": f"flag {st}"}),
        )
        resp = copilot.invoke(tc)
        assert resp.execution_status == expected_exec
        assert raw_status in (resp.error_message or "")


def test_geval_judge_dual_mode_needs_review_and_cache_isolation(monkeypatch):
    seen_cases = []

    class FakeGEval:
        def __init__(self, **kwargs):
            self.evaluation_params = kwargs["evaluation_params"]
            self.reason = "Consistent with case evidence and playbook."

        def measure(self, test_case):
            from deepeval.config.settings import get_settings

            settings = get_settings()
            assert settings.CONFIDENT_API_KEY is None
            assert settings.DEEPEVAL_FILE_SYSTEM == "READ_ONLY"
            seen_cases.append((test_case, list(self.evaluation_params)))
            return 0.88

    monkeypatch.setattr("app.metrics.deepeval_metrics.GEval", FakeGEval)

    judge = GEvalJudge(
        judge_settings=JudgeSettings(enabled=True, provider="gemini", model="gemini-2.0-flash"),
        model="mock-judge-model",
    )

    # 1. Insufficient evidence -> needs_review
    no_ev_tc = EphemeralTestCase(
        test_id="T-NO-EV",
        case_type="velocity",
        evaluation_cutoff=date(2026, 2, 1),
        agent_input={"alert_id": "SYN-X"},
        case_evidence="   ",
        expected_label="VERIFY",
    )
    res_no_ev = judge.evaluate(
        no_ev_tc,
        AgentAdapterResponse(output="CLEAR", predicted_label="CLEAR", execution_status="completed"),
    )
    assert res_no_ev.status == "needs_review"
    assert res_no_ev.unsafe_clear is True
    assert res_no_ev.label_match is False

    # 2. With expected_output -> includes EXPECTED_OUTPUT
    with_exp_tc = EphemeralTestCase(
        test_id="T-EXP",
        case_type="velocity",
        evaluation_cutoff=date(2026, 2, 1),
        agent_input={"alert_id": "SYN-1"},
        case_evidence="Two cities within 20 min.",
        expected_output="VERIFY with customer.",
        expected_label="VERIFY",
    )
    res_with_exp = judge.evaluate(
        with_exp_tc,
        AgentAdapterResponse(output="VERIFY transaction.", predicted_label="VERIFY", execution_status="completed"),
    )
    assert res_with_exp.status == "scored"
    assert res_with_exp.score == 0.88
    assert res_with_exp.passed is True
    assert res_with_exp.label_match is True
    assert res_with_exp.unsafe_clear is False

    # 3. Without expected_output -> evidence-consistency mode (no EXPECTED_OUTPUT param)
    no_exp_tc = EphemeralTestCase(
        test_id="T-NO-EXP",
        case_type="velocity",
        evaluation_cutoff=date(2026, 2, 1),
        agent_input={"alert_id": "SYN-2"},
        case_evidence="Recurring merchant on trusted device.",
    )
    res_no_exp = judge.evaluate(
        no_exp_tc,
        AgentAdapterResponse(output="CLEAR recurring charge.", predicted_label="CLEAR", execution_status="completed"),
    )
    assert res_no_exp.status == "scored"
    assert len(seen_cases) == 2
    assert seen_cases[0][0].expected_output == "VERIFY with customer."
    assert seen_cases[1][0].expected_output is None

    # 4. Label indicator helper handles missing predictions cleanly
    lm, uc, had_exp, pred = compute_label_indicators("VERIFY", None, "Unclear response")
    assert (lm, uc, had_exp, pred) == (None, None, True, None)


def test_bigquery_and_gcs_contracts_and_idempotency():
    mock_bq_client = MagicMock()
    mock_bq_client.query.return_value.result.return_value = []
    bq = BigQueryMetadataStore(project_id="demo-project", dataset_id="agent_evaluation", client=mock_bq_client)

    ddls = bq.ddl_statements()
    ddl_sql = "\n".join(ddls)
    assert "test_cases" not in ddl_sql
    assert "PARTITION BY created_date" in ddl_sql
    assert "CLUSTER BY run_id, agent_id" in ddl_sql
    for tbl in ("agent_versions", "skill_versions", "dataset_versions", "reference_cases", "evaluation_runs", "evaluation_results"):
        assert tbl in ddl_sql

    bq.upsert_result_idempotent(
        EvaluationResultRecord(
            run_id="run_1",
            test_id="T-1",
            metric_name="geval",
            attempt_id=1,
            agent_id="a1",
            score=0.9,
            passed=True,
            status="scored",
            created_date="2026-02-01",
        )
    )
    executed_sql = mock_bq_client.query.call_args[0][0]
    assert "MERGE `demo-project.agent_evaluation.evaluation_results`" in executed_sql

    # In-memory store also deduplicates identical (run_id, test_id, metric_name, attempt_id)
    mem = InMemoryMetadataStore()
    rec1 = EvaluationResultRecord(
        run_id="run_1", test_id="T-1", metric_name="geval", attempt_id=1,
        score=0.5, passed=False, status="scored", created_date="2026-02-01",
    )
    rec2 = rec1.model_copy(update={"score": 0.95, "passed": True})
    mem.upsert_result_idempotent(rec1)
    mem.upsert_result_idempotent(rec2)
    stored = mem.get_run_results("run_1")
    assert len(stored) == 1
    assert stored[0].score == 0.95

    # GCS staging write + cleanup contract
    mock_gcs_client = MagicMock()
    mock_blob = MagicMock()
    mock_blob.exists.return_value = True
    mock_gcs_client.bucket.return_value.blob.return_value = mock_blob
    gcs = GCSArtifactStore(bucket_name="eval-bucket", client=mock_gcs_client)
    ref = gcs.stage_test_file("run_1", "tests.json", b"[]")
    assert ref == "gs://eval-bucket/staging/run_1/tests.json"
    gcs.delete_staging(ref)
    mock_blob.delete.assert_called_once()


def test_fastapi_e2e_single_worker_non_retention_and_staging_cleanup(tmp_path, monkeypatch):
    # Fake DeepEval GEval returning deterministic score without network calls
    class FakeGEval:
        def __init__(self, **_kwargs):
            self.reason = "Matches evidence and fraud playbook."

        def measure(self, _test_case):
            return 0.91

    monkeypatch.setattr("app.metrics.deepeval_metrics.GEval", FakeGEval)

    # Stub FraudCopilotAdapter HTTP calls cleanly
    class FakeHTTPResp:
        def __init__(self, payload: dict):
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self, *a):
            return self._buf.read(*a)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_urlopen(self, req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        alert_id = body.get("alert_id")
        if alert_id == "SYN-001":
            return FakeHTTPResp({"status": "SUCCESS", "decision": "VERIFY", "output": "VERIFY with customer."})
        if alert_id == "SYN-002":
            return FakeHTTPResp({"status": "SUCCESS", "decision": "CLEAR", "output": "CLEAR recurring charge."})
        return FakeHTTPResp({"status": "BLOCKED", "reason": "Blocked by policy guard"})

    monkeypatch.setattr("urllib.request.OpenerDirector.open", fake_urlopen)

    blobs = LocalBlobStore(root_dir=tmp_path / "blobs")
    meta = InMemoryMetadataStore()
    judge = GEvalJudge(judge_settings=JudgeSettings(enabled=True), model="mock-judge")
    cfg = PlatformConfig(security=SecuritySettings(allow_private_network=True))
    app = create_app(config=cfg, metadata_store=meta, blob_store=blobs, judge=judge)

    data_dir = Path(__file__).resolve().parents[1] / "data"
    skill_bytes = (data_dir / "fraud_skill.yaml").read_bytes()
    hist_bytes = (data_dir / "historical_cases.json").read_bytes()
    test_cases_payload = json.loads((data_dir / "synthetic_test_cases.json").read_text(encoding="utf-8"))
    test_cases_payload.append({
        "test_id": "TEST-BLOCKED",
        "case_type": "velocity",
        "evaluation_cutoff": "2026-02-01",
        "agent_input": {"alert_id": "SYN-BLK"},
        "case_evidence": "Sensitive merchant evidence string ABC-SECRET-999",
        "expected_output": "ESCALATE",
        "expected_label": "ESCALATE",
    })
    test_bytes = json.dumps(test_cases_payload).encode("utf-8")

    with TestClient(app) as client:
        # Web UI serves cleanly
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "Agent Evaluation Platform" in ui_resp.text

        # Register Fraud Copilot agent
        reg = client.post("/api/v1/agents", json={
            "agent_id": "fraud-copilot",
            "name": "Fraud Copilot",
            "adapter_type": "fraud_copilot",
            "endpoint": "http://127.0.0.1:8080/api/copilot/investigate",
        })
        assert reg.status_code == 200

        # Upload skill & reference dataset
        sk = client.post(
            "/api/v1/skills",
            data={"skill_id": "fraud-playbook", "name": "Fraud Playbook"},
            files={"file": ("fraud_skill.yaml", skill_bytes, "text/yaml")},
        )
        assert sk.status_code == 200

        rf = client.post(
            "/api/v1/reference-datasets",
            data={"dataset_id": "fraud-history"},
            files={"file": ("historical_cases.json", hist_bytes, "application/json")},
        )
        assert rf.status_code == 200

        # Launch evaluation run
        run_resp = client.post(
            "/api/v1/runs",
            data={
                "mode": "live",
                "agent_id": "fraud-copilot",
                "skill_id": "fraud-playbook",
                "reference_dataset_id": "fraud-history",
                "test_dataset_id": "synthetic-tests",
            },
            files={"file": ("tests.json", test_bytes, "application/json")},
        )
        assert run_resp.status_code == 202
        run_id = run_resp.json()["run_id"]

        # Wait for single asyncio.Queue worker to complete
        import time
        for _ in range(50):
            status_data = client.get(f"/api/v1/runs/{run_id}").json()
            if status_data["run"]["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)

        final_run = client.get(f"/api/v1/runs/{run_id}").json()["run"]
        assert final_run["status"] == "completed"
        assert final_run["summary"]["attempted_cases"] == 3
        assert final_run["summary"]["scored_cases"] == 2
        assert final_run["summary"]["agent_error_cases"] == 1
        assert final_run["summary"]["exact_label_accuracy"] == 1.0
        assert final_run["summary"]["unsafe_clear_count"] == 0

        results = client.get(f"/api/v1/runs/{run_id}/results").json()
        assert len(results) == 3
        for row in results:
            # Leakage check: HIST-FUTURE must never be selected
            assert "HIST-FUTURE" not in row["selected_reference_ids"]
            # Non-retention check: test inputs, case_evidence, expected_output, expected_label absent
            serialized = json.dumps(row)
            assert "ABC-SECRET-999" not in serialized
            assert "expected_output" not in row
            assert "expected_label" not in row
            assert "agent_input" not in row
            assert "case_evidence" not in row

        # Staging directory must be completely cleaned up after run
        staging_files = [p for p in (tmp_path / "blobs" / "staging").rglob("*") if p.is_file()]
        assert staging_files == []

        # Test dataset metadata recorded without GCS URI
        test_ds_meta = meta.get_dataset_version("synthetic-tests")
        assert test_ds_meta is not None
        assert test_ds_meta.dataset_kind == "test"
        assert test_ds_meta.gcs_uri is None
