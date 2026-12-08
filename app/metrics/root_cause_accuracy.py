"""Custom metric: Root Cause Accuracy."""

from __future__ import annotations

from app.metrics.base import BaseEvaluationMetric, text_similarity
from app.models.agent_response import InvestigationResponse
from app.models.evaluation_result import MetricScore
from app.models.scenario import GoldenScenario


class RootCauseAccuracyMetric(BaseEvaluationMetric):
    """Compare expected_output.root_cause against actual agent root_cause."""

    name = "root_cause_accuracy"

    def evaluate(
        self,
        scenario: GoldenScenario,
        response: InvestigationResponse,
        threshold: float = 70.0,
    ) -> MetricScore:
        if response.execution_status != "completed":
            return self.execution_error_score(self.name, response, threshold)

        expected = scenario.expected_output.root_cause
        actual = response.root_cause
        score = text_similarity(expected, actual)
        passed = score >= threshold
        explanation = (
            f"Root cause similarity score {score:.1f}/100 "
            f"(expected: '{expected}'; actual: '{actual or '<empty>'}')."
        )
        return MetricScore(
            name=self.name,
            score=score,
            passed=passed,
            threshold=threshold,
            status="passed" if passed else "failed",
            explanation=explanation,
            mode="deterministic",
            details={"expected_root_cause": expected, "actual_root_cause": actual},
        )
