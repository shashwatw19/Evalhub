"""Custom metric: Tool Usage Accuracy."""

from __future__ import annotations

from app.metrics.base import BaseEvaluationMetric
from app.models.agent_response import InvestigationResponse
from app.models.evaluation_result import MetricScore
from app.models.scenario import GoldenScenario


class ToolAccuracyMetric(BaseEvaluationMetric):
    """Compare expected_output.tools against actual agent tool_calls."""

    name = "tool_accuracy"

    def evaluate(
        self,
        scenario: GoldenScenario,
        response: InvestigationResponse,
        threshold: float = 70.0,
    ) -> MetricScore:
        if response.execution_status != "completed":
            return self.execution_error_score(self.name, response, threshold)

        expected_tools = [t.strip().lower() for t in scenario.expected_output.tools if t.strip()]
        actual_tools = [t.strip().lower() for t in response.tool_names if t.strip()]

        expected_set = set(expected_tools)
        actual_set = set(actual_tools)

        if not expected_set and not actual_set:
            score = 100.0
            matched = []
            missing = []
            extra = []
        elif not expected_set or not actual_set:
            score = 0.0
            matched = []
            missing = sorted(expected_set)
            extra = sorted(actual_set)
        else:
            matched = sorted(expected_set & actual_set)
            missing = sorted(expected_set - actual_set)
            extra = sorted(actual_set - expected_set)
            recall = len(matched) / len(expected_set)
            precision = len(matched) / len(actual_set)
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
            score = round(f1 * 100.0, 2)

        passed = score >= threshold
        explanation = (
            f"Called {len(matched)}/{len(expected_set)} expected tool(s) "
            f"(missing: {missing or 'none'}, extra: {extra or 'none'}); score {score:.1f}/100."
        )
        return MetricScore(
            name=self.name,
            score=score,
            passed=passed,
            threshold=threshold,
            status="passed" if passed else "failed",
            explanation=explanation,
            mode="deterministic",
            details={
                "expected_tools": sorted(expected_set),
                "actual_tools": sorted(actual_set),
                "matched_tools": matched,
                "missing_tools": missing,
                "extra_tools": extra,
            },
        )
