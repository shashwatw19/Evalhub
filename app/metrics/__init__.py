"""Metric registry and factory for Agent Evaluation Platform V1."""

from __future__ import annotations

from typing import Dict, Optional

from app.config.loader import JudgeSettings
from app.metrics.base import BaseEvaluationMetric
from app.metrics.deepeval_metrics import (
    GEvalEvaluationMetric,
    HallucinationEvaluationMetric,
)
from app.metrics.findings_accuracy import FindingsAccuracyMetric
from app.metrics.recommendation_quality import RecommendationQualityMetric
from app.metrics.root_cause_accuracy import RootCauseAccuracyMetric
from app.metrics.tool_accuracy import ToolAccuracyMetric

CUSTOM_METRIC_CLASSES: Dict[str, type[BaseEvaluationMetric]] = {
    "root_cause_accuracy": RootCauseAccuracyMetric,
    "recommendation_quality": RecommendationQualityMetric,
    "findings_accuracy": FindingsAccuracyMetric,
    "tool_accuracy": ToolAccuracyMetric,
}

GEVAL_ASPECTS: Dict[str, str] = {
    "geval": "overall",
    "geval_root_cause": "root_cause",
    "geval_findings": "findings",
    "geval_recommendations": "recommendations",
}


def get_metric(
    name: str,
    judge: Optional[JudgeSettings] = None,
) -> BaseEvaluationMetric:
    """Instantiate a V1 custom or DeepEval metric by name."""
    normalized = name.strip().lower()
    if normalized in CUSTOM_METRIC_CLASSES:
        return CUSTOM_METRIC_CLASSES[normalized]()
    if normalized in GEVAL_ASPECTS:
        return GEvalEvaluationMetric(aspect=GEVAL_ASPECTS[normalized], judge=judge)
    if normalized == "hallucination":
        return HallucinationEvaluationMetric(judge=judge)
    supported = sorted([*CUSTOM_METRIC_CLASSES, *GEVAL_ASPECTS, "hallucination"])
    raise ValueError(f"Unknown metric '{name}'. Available metrics: {supported}")


__all__ = [
    "BaseEvaluationMetric",
    "RootCauseAccuracyMetric",
    "RecommendationQualityMetric",
    "FindingsAccuracyMetric",
    "ToolAccuracyMetric",
    "GEvalEvaluationMetric",
    "HallucinationEvaluationMetric",
    "get_metric",
]
