"""Custom metric: Findings Accuracy."""

from __future__ import annotations

from app.metrics.base import BaseEvaluationMetric, list_similarity
from app.models.agent_response import InvestigationResponse
from app.models.evaluation_result import MetricScore
from app.models.scenario import GoldenScenario


class FindingsAccuracyMetric(BaseEvaluationMetric):
    """Compare expected_output.findings against actual agent findings."""

    name = "findings_accuracy"

    def evaluate(
        self,
        scenario: GoldenScenario,
        response: InvestigationResponse,
        threshold: float = 70.0,
    ) -> MetricScore:
        if response.execution_status != "completed":
            return self.execution_error_score(self.name, response, threshold)

        expected = scenario.expected_output.findings
        actual = response.findings
        score, matches = list_similarity(expected, actual)
        passed = score >= threshold
        explanation = (
            f"Matched {len(expected)} expected finding(s) against "
            f"{len(actual)} actual finding(s) with score {score:.1f}/100."
        )
        return MetricScore(
            name=self.name,
            score=score,
            passed=passed,
            threshold=threshold,
            status="passed" if passed else "failed",
            explanation=explanation,
            mode="deterministic",
            details={"matches": matches, "actual_findings": actual},
        )
