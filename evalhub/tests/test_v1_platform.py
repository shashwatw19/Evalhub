"""Unit and integration tests for Agent Evaluation Platform V1."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from app.agents.base import BaseAgent
from app.agents.http_agent import HTTPAgent
from app.config.loader import PlatformConfig, load_config
from app.datasets.loader import (
    get_expected_output,
    index_by_scenario_id,
    load_golden_dataset,
)
from app.datasets.validator import validate_golden_dataset
from app.metrics import (
    FindingsAccuracyMetric,
    GEvalEvaluationMetric,
    HallucinationEvaluationMetric,
    RecommendationQualityMetric,
    RootCauseAccuracyMetric,
    ToolAccuracyMetric,
    get_metric,
)
from app.models.agent_response import InvestigationResponse
from app.models.scenario import ExpectedOutput, GoldenScenario, ScenarioInput
from app.reports.report_generator import ReportGenerator
from app.runner.evaluation_runner import EvaluationRunner
from main import main as v1_main


def _make_scenario(
    scenario_id: str = "SCEN_01_SPEND_BARRIER",
    alert_id: str = "ALT-123",
) -> GoldenScenario:
    return GoldenScenario(
        scenario_id=scenario_id,
        input=ScenarioInput(alert_id=alert_id),
        expected_output=ExpectedOutput(
            root_cause="Spend threshold too high",
            recommendations=["Reduce threshold to ₹500"],
            findings=["Average spend is below threshold"],
            tools=["campaign_tool", "transaction_tool"],
        ),
    )


def test_golden_dataset_validation_and_scenario_id_lookup(tmp_path):
    dataset_path = tmp_path / "golden.json"
    # Two distinct scenarios may even share or reuse an alert_id; lookups must use scenario_id.
    dataset_path.write_text(
        json.dumps([
            {
                "scenario_id": "SCEN_A",
                "input": {"alert_id": "ALT-SHARED"},
                "expected_output": {
                    "root_cause": "Root cause A",
                    "recommendations": ["Rec A"],
                    "findings": ["Finding A"],
                    "tools": ["tool_a"],
                },
            },
            {
                "scenario_id": "SCEN_B",
                "input": {"alert_id": "ALT-SHARED"},
                "expected_output": {
                    "root_cause": "Root cause B",
                    "recommendations": ["Rec B"],
                    "findings": ["Finding B"],
                    "tools": ["tool_b"],
                },
            },
        ]),
        encoding="utf-8",
    )

    scenarios = load_golden_dataset(dataset_path)
    idx = index_by_scenario_id(scenarios)

    assert len(scenarios) == 2
    assert get_expected_output(idx, "SCEN_A").root_cause == "Root cause A"
    assert get_expected_output(idx, "SCEN_B").root_cause == "Root cause B"
    with pytest.raises(KeyError):
        get_expected_output(idx, "ALT-SHARED")


def test_golden_dataset_rejects_duplicate_scenario_ids():
    with pytest.raises(ValueError, match="Duplicate scenario_id"):
        validate_golden_dataset([
            _make_scenario("SCEN_DUP", "ALT-1").model_dump(),
            _make_scenario("SCEN_DUP", "ALT-2").model_dump(),
        ])


def test_load_yaml_and_json_config():
    root = Path(__file__).resolve().parents[1]
    yaml_cfg = load_config(root / "app" / "config" / "settings.yaml")
    json_cfg = load_config(root / "data" / "evaluation_config.json")

    assert yaml_cfg.agent.type == "http"
    assert yaml_cfg.agent.endpoint.startswith(("http://", "https://"))
    assert json_cfg.reports.html is True
    assert json_cfg.reports.pdf is True


def test_http_agent_posts_raw_alert_id_and_normalizes_response(monkeypatch):
    captured = {}

    class FakeHTTPResponse:
        def __init__(self, payload: dict):
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self, *args):
            return self._buf.read(*args)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    agent = HTTPAgent(endpoint="http://localhost:8000/investigate")

    def fake_open(request, timeout=None):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return FakeHTTPResponse({
            "summary": "Spend threshold exceeds typical order size.",
            "findings": ["Average spend is below threshold"],
            "root_cause": "Spend threshold too high",
            "recommendations": ["Reduce threshold to ₹500"],
            "tool_calls": ["campaign_tool", {"name": "transaction_tool", "status": "success"}],
            "evidence_used": ["Avg spend = ₹320, threshold = ₹1000"],
        })

    monkeypatch.setattr(agent._opener, "open", fake_open)
    response = agent.invoke({"alert_id": "ALT-123"})

    assert captured["url"] == "http://localhost:8000/investigate"
    assert captured["method"] == "POST"
    assert captured["body"] == {"alert_id": "ALT-123"}
    assert response.execution_status == "completed"
    assert response.tool_names == ["campaign_tool", "transaction_tool"]
    assert response.evidence_texts == ["Avg spend = ₹320, threshold = ₹1000"]


def test_custom_metrics_scoring():
    scenario = _make_scenario()
    good_response = InvestigationResponse(
        summary="Spend threshold too high for segment.",
        findings=["Average spend is below threshold"],
        root_cause="Spend threshold too high",
        recommendations=["Reduce threshold to ₹500"],
        tool_calls=["campaign_tool", "transaction_tool"],
        evidence_used=["Average spend is ₹320 vs threshold ₹1000"],
    )
    poor_response = InvestigationResponse(
        summary="Payment gateway outage.",
        findings=["Gateway timeout spike"],
        root_cause="Card network outage",
        recommendations=["Restart gateway service"],
        tool_calls=["gateway_tool"],
        evidence_used=["Gateway error logs"],
    )

    assert RootCauseAccuracyMetric().evaluate(scenario, good_response).score == 100.0
    assert RecommendationQualityMetric().evaluate(scenario, good_response).score == 100.0
    assert FindingsAccuracyMetric().evaluate(scenario, good_response).score == 100.0
    assert ToolAccuracyMetric().evaluate(scenario, good_response).score == 100.0

    assert RootCauseAccuracyMetric().evaluate(scenario, poor_response).passed is False
    assert ToolAccuracyMetric().evaluate(scenario, poor_response).score == 0.0


def test_deepeval_metrics_offline_and_llm_mocked(monkeypatch):
    scenario = _make_scenario()
    response = InvestigationResponse(
        summary="Average spend is below threshold because spend threshold is too high.",
        findings=["Average spend is below threshold"],
        root_cause="Spend threshold too high",
        recommendations=["Reduce threshold to ₹500"],
        tool_calls=["campaign_tool", "transaction_tool"],
        evidence_used=[
            "Average spend is below threshold",
            "Spend threshold too high",
            "Reduce threshold to ₹500",
        ],
    )

    # Ensure offline heuristic works without API keys
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    hall_offline = HallucinationEvaluationMetric().evaluate(scenario, response)
    assert hall_offline.mode == "offline_heuristic"
    assert hall_offline.score == 100.0

    geval_offline = GEvalEvaluationMetric(aspect="root_cause").evaluate(scenario, response)
    assert geval_offline.mode == "offline_heuristic"
    assert geval_offline.score == 100.0

    # Verify real DeepEval wrapper path when a model + measure are supplied
    class FakeGEval:
        def __init__(self, **_kwargs):
            self.reason = "Matches expected root cause."

        def measure(self, test_case):
            assert test_case.expected_output == "Spend threshold too high"
            return 0.92

    class FakeHallucination:
        def __init__(self, **_kwargs):
            self.reason = "Fully grounded in evidence."

        def measure(self, test_case):
            assert len(test_case.context) == 3
            return 0.9  # DeepEval >= 4.x: 0.9 = 90% groundedness / 10% hallucination

    monkeypatch.setattr("app.metrics.deepeval_metrics.GEval", FakeGEval)
    monkeypatch.setattr("app.metrics.deepeval_metrics.HallucinationMetric", FakeHallucination)

    geval_llm = GEvalEvaluationMetric(aspect="root_cause", model="mock-model").evaluate(
        scenario, response
    )
    assert geval_llm.mode == "deepeval_llm"
    assert geval_llm.score == 92.0

    hall_llm = HallucinationEvaluationMetric(model="mock-model").evaluate(scenario, response)
    assert hall_llm.mode == "deepeval_llm"
    assert hall_llm.score == 90.0


def test_runner_and_reports_end_to_end(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    class StubAgent(BaseAgent):
        def invoke(self, payload):
            alert_id = payload["alert_id"]
            if alert_id == "ALT-123":
                return InvestigationResponse(
                    summary="Threshold barrier identified.",
                    findings=["Average spend is below threshold"],
                    root_cause="Spend threshold too high",
                    recommendations=["Reduce threshold to ₹500"],
                    tool_calls=["campaign_tool", "transaction_tool"],
                    evidence_used=[
                        "Average spend is below threshold",
                        "Spend threshold too high",
                        "Reduce threshold to ₹500",
                    ],
                )
            return InvestigationResponse(
                summary="Unrelated issue.",
                findings=["No anomalies detected"],
                root_cause="Unknown",
                recommendations=["Monitor next week"],
                tool_calls=[],
                evidence_used=["Baseline log"],
            )

    dataset_path = tmp_path / "golden_dataset.json"
    dataset_path.write_text(
        json.dumps([
            _make_scenario("SCEN_01_SPEND_BARRIER", "ALT-123").model_dump(),
            _make_scenario("SCEN_02_FAILURE_CASE", "ALT-999").model_dump(),
        ]),
        encoding="utf-8",
    )

    config = PlatformConfig(
        agent={"type": "http", "endpoint": "http://localhost:8000/investigate"},
        metrics=[
            "root_cause_accuracy",
            "recommendation_quality",
            "findings_accuracy",
            "tool_accuracy",
            "hallucination",
            "geval_root_cause",
        ],
        reports={"html": True, "pdf": True},
        pass_threshold=70.0,
    )
    runs_dir = tmp_path / "runs"
    reports_dir = tmp_path / "reports"

    runner = EvaluationRunner(config=config, agent=StubAgent(), runs_dir=runs_dir)
    result = runner.run(dataset_path)

    assert result.run_id == "run_001"
    assert result.total_scenarios == 2
    assert result.passed_scenarios == 1
    assert result.failed_scenarios == 1
    assert (runs_dir / "run_001.json").is_file()

    outputs = ReportGenerator(reports_dir=reports_dir).generate(result, config.reports)
    assert outputs["html"].is_file()
    assert outputs["pdf"].is_file()
    assert outputs["pdf"].stat().st_size > 500
    assert "SCEN_01_SPEND_BARRIER" in outputs["html"].read_text(encoding="utf-8")

    # Second run increments to run_002
    result2 = runner.run(dataset_path)
    assert result2.run_id == "run_002"


def test_main_cli_executes_with_stubbed_http(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    dataset_path = tmp_path / "golden_dataset.json"
    dataset_path.write_text(
        json.dumps([
            _make_scenario("SCEN_01_SPEND_BARRIER", "ALT-123").model_dump(),
            _make_scenario("SCEN_02_SPEND_BARRIER", "ALT-456").model_dump(),
        ]),
        encoding="utf-8",
    )
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(
        "agent:\n"
        "  type: http\n"
        "  endpoint: http://localhost:8000/investigate\n"
        "metrics:\n"
        "  - root_cause_accuracy\n"
        "  - recommendation_quality\n"
        "  - findings_accuracy\n"
        "  - tool_accuracy\n"
        "  - hallucination\n"
        "reports:\n"
        "  html: true\n"
        "  pdf: true\n",
        encoding="utf-8",
    )

    def fake_invoke(self, payload):
        return InvestigationResponse(
            summary="Automated stub investigation.",
            findings=["Average spend is below threshold"],
            root_cause="Spend threshold too high",
            recommendations=["Reduce threshold to ₹500"],
            tool_calls=["campaign_tool", "transaction_tool"],
            evidence_used=[
                "Average spend is below threshold",
                "Spend threshold too high",
                "Reduce threshold to ₹500",
            ],
        )

    monkeypatch.setattr(HTTPAgent, "invoke", fake_invoke)

    runs_dir = tmp_path / "runs"
    reports_dir = tmp_path / "reports"
    exit_code = v1_main([
        "--dataset", str(dataset_path),
        "--config", str(config_path),
        "--runs-dir", str(runs_dir),
        "--reports-dir", str(reports_dir),
    ])

    assert exit_code == 0
    assert (runs_dir / "run_001.json").is_file()
    assert (reports_dir / "run_001.html").is_file()
    assert (reports_dir / "run_001.pdf").is_file()


def test_main_cli_single_scenario_filter(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    dataset_path = tmp_path / "golden_dataset.json"
    dataset_path.write_text(
        json.dumps([
            _make_scenario("SCEN_01_SPEND_BARRIER", "ALT-123").model_dump(),
            _make_scenario("SCEN_02_OTHER", "ALT-456").model_dump(),
        ]),
        encoding="utf-8",
    )
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(
        "agent:\n"
        "  type: http\n"
        "  endpoint: http://localhost:8000/investigate\n"
        "metrics:\n"
        "  - root_cause_accuracy\n"
        "reports:\n"
        "  html: true\n"
        "  pdf: true\n",
        encoding="utf-8",
    )

    called_alerts = []

    def fake_invoke(self, payload):
        called_alerts.append(payload["alert_id"])
        return InvestigationResponse(
            summary="Threshold barrier identified.",
            findings=["Average spend is below threshold"],
            root_cause="Spend threshold too high",
            recommendations=["Reduce threshold to ₹500"],
            tool_calls=["campaign_tool", "transaction_tool"],
            evidence_used=[
                "Average spend is below threshold",
                "Spend threshold too high",
                "Reduce threshold to ₹500",
            ],
        )

    monkeypatch.setattr(HTTPAgent, "invoke", fake_invoke)

    runs_dir = tmp_path / "runs"
    reports_dir = tmp_path / "reports"
    exit_code = v1_main([
        "--dataset", str(dataset_path),
        "--config", str(config_path),
        "--runs-dir", str(runs_dir),
        "--reports-dir", str(reports_dir),
        "--scenario-id", "SCEN_01_SPEND_BARRIER",
    ])

    assert exit_code == 0
    assert called_alerts == ["ALT-123"]
    run_payload = json.loads((runs_dir / "run_001.json").read_text(encoding="utf-8"))
    assert run_payload["total_scenarios"] == 1
    assert [s["scenario_id"] for s in run_payload["scenarios"]] == ["SCEN_01_SPEND_BARRIER"]

    with pytest.raises(ValueError, match="Unknown scenario_id"):
        v1_main([
            "--dataset", str(dataset_path),
            "--config", str(config_path),
            "--runs-dir", str(runs_dir),
            "--reports-dir", str(reports_dir),
            "--scenario-id", "DOES_NOT_EXIST",
        ])


def test_hallucination_build_context_extracts_tool_results_and_skips_id_only_evidence(monkeypatch):
    scenario = _make_scenario("SCEN_01_CMP104", "ALT-caa3a0ed")
    response = InvestigationResponse(
        summary="75% out-of-city targeting and kitchen team resignation drove 4% redemption rate.",
        findings=["75% of targeted customers live outside Pune."],
        root_cause="Geographical targeting mismatch and merchant staffing shock.",
        recommendations=["Overhaul targeting to Pune residents."],
        tool_calls=[
            "string_only_tool_name",
            {"type": "call", "name": "get_delivery_metrics", "args": {"campaign_id": "CMP_104"}},
            {
                "name": "get_delivery_metrics",
                "status": "success",
                "result": {"city_mismatch_pct": 75.0, "out_of_city_customers": 75},
            },
            {
                "tool": "get_merchant_feedback",
                "status": "success",
                "output": {"feedback_text": "Executive chef resigned abruptly on Nov 16."},
            },
            {
                "type": "response",
                "name": "simulate_campaign_change",
                "response": "{'delta': {'additional_txns': 0}}",
            },
            {
                "name": "failed_tool",
                "status": "failed",
                "result": {"error": "should be ignored"},
            },
        ],
        evidence_used=[
            {"source": "offers_silver.offer_sends", "record_id": "CMP_104"},
            {"source": "offers_silver.campaigns", "record_id": "CMP_104", "fact": "min_spend is 2800"},
        ],
    )

    context = HallucinationEvaluationMetric._build_context(scenario, response)

    assert len(context) == 4
    assert '{"fact": "min_spend is 2800", "record_id": "CMP_104", "source": "offers_silver.campaigns"}' in context
    assert not any("offers_silver.offer_sends" in item for item in context)
    assert any("Tool get_delivery_metrics result:" in item and '"city_mismatch_pct": 75.0' in item for item in context)
    assert any("Tool get_merchant_feedback result:" in item and "Executive chef resigned" in item for item in context)
    assert any("Tool simulate_campaign_change result:" in item and "additional_txns" in item for item in context)
    assert not any("should be ignored" in item for item in context)

    class FakeHallucination:
        def __init__(self, **kwargs):
            assert kwargs["threshold"] == 0.7
            self.reason = "Grounded in tool call outputs."

        def measure(self, test_case):
            assert len(test_case.context) == 4
            return 1.0  # DeepEval >= 4.x: 1.0 = 100% groundedness

    monkeypatch.setattr("app.metrics.deepeval_metrics.HallucinationMetric", FakeHallucination)
    score = HallucinationEvaluationMetric(model="mock-model").evaluate(scenario, response)
    assert score.passed is True
    assert score.score == 100.0


def test_config_uses_geval_and_configured_groq_judge():
    root = Path(__file__).resolve().parents[1]
    yaml_cfg = load_config(root / "app" / "config" / "settings.yaml")
    json_cfg = load_config(root / "data" / "evaluation_config.json")

    expected_metrics = [
        "geval_root_cause",
        "geval_findings",
        "geval_recommendations",
        "tool_accuracy",
        "hallucination",
    ]
    for cfg in (yaml_cfg, json_cfg):
        assert cfg.metrics == expected_metrics
        assert cfg.judge.enabled is True
        assert cfg.judge.provider == "groq"
        assert cfg.judge.model == "llama-3.3-70b-versatile"


def test_resolve_deepeval_model_supports_grok_and_groq_api_keys(monkeypatch):
    from app.config.loader import JudgeSettings
    from app.metrics.deepeval_metrics import resolve_deepeval_model

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
    monkeypatch.setattr("app.metrics.deepeval_metrics.importlib.util.find_spec", lambda _name: None)

    grok_judge = JudgeSettings(enabled=True, provider="grok", model="grok-3")
    resolved_grok = resolve_deepeval_model(grok_judge)
    assert resolved_grok is not None
    assert resolved_grok.get_model_name() == "grok-3"
    assert getattr(resolved_grok, "base_url", None) == "https://api.x.ai/v1"

    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    groq_judge = JudgeSettings(enabled=True, provider="groq", model="llama-3.3-70b-versatile")
    resolved_groq = resolve_deepeval_model(groq_judge)
    assert resolved_groq is not None
    assert resolved_groq.get_model_name() == "llama-3.3-70b-versatile"
    assert getattr(resolved_groq, "base_url", None) == "https://api.groq.com/openai/v1"

    # Also routes gsk_ key stored in GROK_API_KEY cleanly to Groq
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROK_API_KEY", "gsk_legacy_key")
    resolved_groq_fallback = resolve_deepeval_model(groq_judge)
    assert resolved_groq_fallback is not None
    assert getattr(resolved_groq_fallback, "base_url", None) == "https://api.groq.com/openai/v1"
