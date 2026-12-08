"""DeepEval metrics integration (GEval and HallucinationMetric) with offline fallback."""

from __future__ import annotations

import importlib.util
import json
import os
from typing import Any, Dict, List, Optional

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"

from deepeval.metrics import GEval, HallucinationMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams

from app.config.loader import JudgeSettings
from app.metrics.base import (
    BaseEvaluationMetric,
    list_similarity,
    text_similarity,
    tokenize,
)
from app.models.agent_response import InvestigationResponse
from app.models.evaluation_result import MetricScore
from app.models.scenario import GoldenScenario

_GEVAL_CRITERIA: Dict[str, str] = {
    "root_cause": (
        "Assess whether the agent's root_cause accurately and clearly identifies "
        "the expected_output root_cause without contradicting it."
    ),
    "findings": (
        "Assess whether the agent's findings accurately capture all key facts "
        "in expected_output.findings with precision and completeness."
    ),
    "recommendations": (
        "Assess whether the agent's recommendations are actionable, relevant, "
        "and aligned with expected_output.recommendations."
    ),
    "overall": (
        "Assess overall alignment of the agent's root_cause, findings, and "
        "recommendations with expected_output."
    ),
}


def resolve_deepeval_model(judge: Optional[JudgeSettings] = None) -> Optional[Any]:
    """
    Resolve an LLM judge model for DeepEval if credentials are configured.
    Returns None when running offline without API keys or when judge.enabled is False.
    """
    if judge is not None and judge.enabled is False:
        return None

    provider = judge.provider if judge is not None else "auto"
    model_name = judge.model if judge is not None else None

    use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "false").strip().lower() == "true"
    google_key = os.environ.get("GOOGLE_API_KEY")
    raw_grok_key = os.environ.get("GROK_API_KEY")
    groq_key = os.environ.get("GROQ_API_KEY") or (
        raw_grok_key if raw_grok_key and raw_grok_key.startswith("gsk_") else None
    )
    grok_key = os.environ.get("XAI_API_KEY") or (
        raw_grok_key if raw_grok_key and not raw_grok_key.startswith("gsk_") else None
    )
    openai_key = os.environ.get("OPENAI_API_KEY")

    if provider in ("auto", "gemini") and (use_vertex or google_key):
        from deepeval.models import GeminiModel

        chosen = model_name or "gemini-2.0-flash"
        if use_vertex:
            project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
            location = os.environ.get("GOOGLE_CLOUD_LOCATION", "").strip()
            if project and location:
                return GeminiModel(
                    model=chosen, project=project, location=location, use_vertexai=True
                )
        if google_key:
            return GeminiModel(model=chosen, api_key=google_key, use_vertexai=False)

    if provider in ("auto", "groq") and groq_key:
        from deepeval.models import OpenAIModel

        chosen = model_name or os.environ.get("GROQ_MODEL_NAME") or "llama-3.3-70b-versatile"
        return OpenAIModel(
            model=chosen,
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
        )

    if provider in ("auto", "grok") and grok_key:
        chosen = model_name or os.environ.get("GROK_MODEL_NAME") or "grok-3"
        if importlib.util.find_spec("xai_sdk") is not None:
            from deepeval.models import GrokModel

            return GrokModel(model=chosen, api_key=grok_key)

        from deepeval.models import OpenAIModel

        return OpenAIModel(
            model=chosen,
            api_key=grok_key,
            base_url="https://api.x.ai/v1",
        )

    if provider in ("auto", "openai") and openai_key:
        return model_name or "gpt-4o-mini"

    return None


_ID_ONLY_EVIDENCE_KEYS = frozenset({"source", "record_id", "id", "evidence_ref", "table", "type"})
_SUCCESS_TOOL_STATUSES = frozenset({"success", "succeeded", "completed", "ok"})
_TOOL_PAYLOAD_KEYS = ("result", "output", "response", "data")


def _as_json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _is_reference_only_evidence(item: Any) -> bool:
    """Return True when an evidence item only contains identifier/source metadata with no factual content."""
    if isinstance(item, dict):
        return bool(item) and set(item.keys()).issubset(_ID_ONLY_EVIDENCE_KEYS)
    if isinstance(item, str):
        stripped = item.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return False
            return isinstance(parsed, dict) and bool(parsed) and set(parsed.keys()).issubset(_ID_ONLY_EVIDENCE_KEYS)
    return False


def _extract_evidence_contexts(response: InvestigationResponse) -> List[str]:
    """Extract factual evidence strings from response.evidence_used, skipping ID-only references."""
    if response.evidence_used:
        contexts: List[str] = []
        for item in response.evidence_used:
            if item is None or _is_reference_only_evidence(item):
                continue
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    contexts.append(stripped)
            else:
                contexts.append(_as_json_text(item))
        return contexts
    return [text for text in response.evidence_texts if not _is_reference_only_evidence(text)]


def _extract_tool_call_contexts(tool_calls: List[Any]) -> List[str]:
    """Extract serialized result/output payloads from successful structured tool_calls entries."""
    contexts: List[str] = []
    for entry in tool_calls:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("type") or "").strip().lower() == "call":
            continue
        status = entry.get("status")
        if isinstance(status, str) and status.strip():
            if status.strip().lower() not in _SUCCESS_TOOL_STATUSES:
                continue

        payload = None
        for key in _TOOL_PAYLOAD_KEYS:
            candidate = entry.get(key)
            if candidate is None:
                continue
            if isinstance(candidate, str) and not candidate.strip():
                continue
            payload = candidate
            break
        if payload is None:
            continue

        payload_text = payload.strip() if isinstance(payload, str) else _as_json_text(payload)
        tool_name = entry.get("name") or entry.get("tool") or entry.get("tool_name")
        if isinstance(tool_name, str) and tool_name.strip():
            contexts.append(f"Tool {tool_name.strip()} result: {payload_text}")
        else:
            contexts.append(payload_text)
    return contexts


class GEvalEvaluationMetric(BaseEvaluationMetric):
    """DeepEval GEval wrapper for Root Cause, Findings, and Recommendations."""

    def __init__(
        self,
        aspect: str = "overall",
        judge: Optional[JudgeSettings] = None,
        model: Optional[Any] = None,
    ) -> None:
        if aspect not in _GEVAL_CRITERIA:
            raise ValueError(f"Unsupported GEval aspect '{aspect}'.")
        self.aspect = aspect
        self.name = "geval" if aspect == "overall" else f"geval_{aspect}"
        self.judge = judge
        self._model = model

    def _build_texts(
        self, scenario: GoldenScenario, response: InvestigationResponse
    ) -> tuple[str, str]:
        if self.aspect == "root_cause":
            return scenario.expected_output.root_cause, response.root_cause
        if self.aspect == "findings":
            return (
                _as_json_text(scenario.expected_output.findings),
                _as_json_text(response.findings),
            )
        if self.aspect == "recommendations":
            return (
                _as_json_text(scenario.expected_output.recommendations),
                _as_json_text(response.recommendations),
            )
        return (
            _as_json_text(scenario.expected_output.model_dump()),
            _as_json_text({
                "root_cause": response.root_cause,
                "findings": response.findings,
                "recommendations": response.recommendations,
            }),
        )

    def _offline_fallback(
        self, scenario: GoldenScenario, response: InvestigationResponse
    ) -> tuple[float, str]:
        if self.aspect == "root_cause":
            score = text_similarity(scenario.expected_output.root_cause, response.root_cause)
            return score, f"Offline GEval root-cause rubric heuristic: {score:.1f}/100."
        if self.aspect == "findings":
            score, _ = list_similarity(scenario.expected_output.findings, response.findings)
            return score, f"Offline GEval findings rubric heuristic: {score:.1f}/100."
        if self.aspect == "recommendations":
            score, _ = list_similarity(
                scenario.expected_output.recommendations, response.recommendations
            )
            return score, f"Offline GEval recommendations rubric heuristic: {score:.1f}/100."

        rc = text_similarity(scenario.expected_output.root_cause, response.root_cause)
        fn, _ = list_similarity(scenario.expected_output.findings, response.findings)
        rec, _ = list_similarity(
            scenario.expected_output.recommendations, response.recommendations
        )
        score = round((rc + fn + rec) / 3.0, 2)
        return score, f"Offline GEval composite heuristic: {score:.1f}/100."

    def evaluate(
        self,
        scenario: GoldenScenario,
        response: InvestigationResponse,
        threshold: float = 70.0,
    ) -> MetricScore:
        if response.execution_status != "completed":
            return self.execution_error_score(self.name, response, threshold)

        model = self._model if self._model is not None else resolve_deepeval_model(self.judge)
        if model is None:
            score, reason = self._offline_fallback(scenario, response)
            passed = score >= threshold
            return MetricScore(
                name=self.name,
                score=score,
                passed=passed,
                threshold=threshold,
                status="passed" if passed else "failed",
                explanation=reason,
                mode="offline_heuristic",
                details={"aspect": self.aspect},
            )

        expected_text, actual_text = self._build_texts(scenario, response)
        test_case = LLMTestCase(
            input=_as_json_text(scenario.input.model_dump()),
            actual_output=actual_text,
            expected_output=expected_text,
        )
        metric = GEval(
            name=f"GEval {self.aspect.replace('_', ' ').title()}",
            criteria=_GEVAL_CRITERIA[self.aspect],
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=model,
            threshold=threshold / 100.0,
            async_mode=False,
        )
        try:
            raw_score = metric.measure(test_case)
        except Exception as exc:
            return MetricScore(
                name=self.name,
                score=0.0,
                passed=False,
                threshold=threshold,
                status="error",
                explanation=f"DeepEval GEval execution error ({type(exc).__name__}): {exc}",
                mode="deepeval_llm",
            )

        score = round(float(raw_score) * 100.0, 2)
        passed = score >= threshold
        return MetricScore(
            name=self.name,
            score=score,
            passed=passed,
            threshold=threshold,
            status="passed" if passed else "failed",
            explanation=metric.reason or f"DeepEval GEval scored {score:.1f}/100.",
            mode="deepeval_llm",
            details={"aspect": self.aspect, "raw_deepeval_score": raw_score},
        )


class HallucinationEvaluationMetric(BaseEvaluationMetric):
    """DeepEval HallucinationMetric wrapper returning groundedness score (0-100)."""

    name = "hallucination"

    def __init__(
        self,
        judge: Optional[JudgeSettings] = None,
        model: Optional[Any] = None,
    ) -> None:
        self.judge = judge
        self._model = model

    @staticmethod
    def _build_context(scenario: GoldenScenario, response: InvestigationResponse) -> List[str]:
        context = [
            *_extract_evidence_contexts(response),
            *_extract_tool_call_contexts(response.tool_calls),
        ]
        if not context:
            context = [
                f"Expected root cause: {scenario.expected_output.root_cause}",
                *[f"Expected finding: {item}" for item in scenario.expected_output.findings],
                *[f"Expected recommendation: {item}" for item in scenario.expected_output.recommendations],
            ]
        return context

    @staticmethod
    def _build_actual_output(response: InvestigationResponse) -> str:
        parts = []
        if response.summary:
            parts.append(response.summary)
        if response.root_cause:
            parts.append(response.root_cause)
        parts.extend(response.findings)
        parts.extend(response.recommendations)
        return " | ".join(parts)

    @staticmethod
    def _offline_grounding_score(
        context: List[str], actual_claims: List[str]
    ) -> tuple[float, Dict[str, Any]]:
        claims = [c.strip() for c in actual_claims if c and c.strip()]
        if not claims:
            return 0.0, {"supported_claims": 0, "total_claims": 0, "ungrounded": []}

        context_tokens = set()
        for ctx in context:
            context_tokens.update(tokenize(ctx))

        supported = 0
        ungrounded: List[str] = []
        for claim in claims:
            claim_tokens = set(tokenize(claim))
            if not claim_tokens:
                continue
            overlap_ratio = len(claim_tokens & context_tokens) / len(claim_tokens)
            best_sim = max((text_similarity(ctx, claim) for ctx in context), default=0.0)
            if overlap_ratio >= 0.40 or best_sim >= 55.0:
                supported += 1
            else:
                ungrounded.append(claim)

        score = round((supported / len(claims)) * 100.0, 2)
        return score, {
            "supported_claims": supported,
            "total_claims": len(claims),
            "ungrounded_claims": ungrounded,
        }

    def evaluate(
        self,
        scenario: GoldenScenario,
        response: InvestigationResponse,
        threshold: float = 70.0,
    ) -> MetricScore:
        if response.execution_status != "completed":
            return self.execution_error_score(self.name, response, threshold)

        context = self._build_context(scenario, response)
        actual_text = self._build_actual_output(response)
        model = self._model if self._model is not None else resolve_deepeval_model(self.judge)

        if model is None:
            claims = [response.root_cause, *response.findings, *response.recommendations]
            score, details = self._offline_grounding_score(context, claims)
            passed = score >= threshold
            return MetricScore(
                name=self.name,
                score=score,
                passed=passed,
                threshold=threshold,
                status="passed" if passed else "failed",
                explanation=(
                    f"Offline groundedness check: {details['supported_claims']}/"
                    f"{details['total_claims']} claims supported by evidence/context "
                    f"(non-hallucination score {score:.1f}/100)."
                ),
                mode="offline_heuristic",
                details={**details, "context_count": len(context)},
            )

        test_case = LLMTestCase(
            input=_as_json_text(scenario.input.model_dump()),
            actual_output=actual_text,
            context=context,
        )
        # In DeepEval >= 4.x, HallucinationMetric scores 1.0 when completely factual/grounded
        # and 0.0 when contradicted, with `threshold` as the minimum passing score.
        min_groundedness = max(0.0, min(1.0, threshold / 100.0))
        metric = HallucinationMetric(
            threshold=min_groundedness,
            model=model,
            async_mode=False,
        )
        try:
            raw_score = float(metric.measure(test_case))
        except Exception as exc:
            return MetricScore(
                name=self.name,
                score=0.0,
                passed=False,
                threshold=threshold,
                status="error",
                explanation=f"DeepEval HallucinationMetric error ({type(exc).__name__}): {exc}",
                mode="deepeval_llm",
            )

        non_hallucination_score = round(max(0.0, min(100.0, raw_score * 100.0)), 2)
        hallucination_rate = round(max(0.0, min(1.0, 1.0 - raw_score)), 4)
        passed = non_hallucination_score >= threshold
        return MetricScore(
            name=self.name,
            score=non_hallucination_score,
            passed=passed,
            threshold=threshold,
            status="passed" if passed else "failed",
            explanation=metric.reason
            or f"DeepEval non-hallucination score {non_hallucination_score:.1f}/100.",
            mode="deepeval_llm",
            details={
                "raw_deepeval_score": raw_score,
                "hallucination_rate": hallucination_rate,
                "context_count": len(context),
            },
        )
