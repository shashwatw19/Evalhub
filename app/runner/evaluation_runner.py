"""V1 Evaluation Runner and Score Aggregator."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

from app.agents.base import BaseAgent
from app.agents.http_agent import HTTPAgent
from app.config.loader import PlatformConfig, load_config
from app.datasets.loader import (
    get_expected_output,
    index_by_scenario_id,
    load_golden_dataset,
)
from app.metrics import get_metric
from app.metrics.base import BaseEvaluationMetric
from app.models.evaluation_result import (
    EvaluationRunResult,
    MetricScore,
    ScenarioEvaluationResult,
)
from app.models.scenario import GoldenScenario


class ScoreAggregator:
    """Aggregate per-metric scores into scenario-level and run-level scores."""

    @staticmethod
    def aggregate_scenario(
        scenario: GoldenScenario,
        metric_scores: Dict[str, MetricScore],
        pass_threshold: float = 70.0,
    ) -> float:
        if not metric_scores:
            return 0.0
        values = [m.score for m in metric_scores.values()]
        return round(sum(values) / len(values), 2)

    @staticmethod
    def aggregate_run(
        scenarios: List[ScenarioEvaluationResult],
        metric_names: List[str],
    ) -> tuple[Dict[str, float], float]:
        breakdown: Dict[str, float] = {}
        for name in metric_names:
            scores = [
                sc.metric_scores[name].score
                for sc in scenarios
                if name in sc.metric_scores
            ]
            if scores:
                breakdown[name] = round(sum(scores) / len(scores), 2)

        if scenarios:
            overall = round(sum(sc.overall_score for sc in scenarios) / len(scenarios), 2)
        else:
            overall = 0.0
        return breakdown, overall


class EvaluationRunner:
    """
    Orchestrates the V1 evaluation pipeline:
    Golden Dataset -> HTTP Agent -> Metrics Engine -> Score Aggregator -> JSON Result.
    """

    def __init__(
        self,
        config: PlatformConfig,
        config_path: str = "app/config/settings.yaml",
        agent: Optional[BaseAgent] = None,
        metrics: Optional[List[BaseEvaluationMetric]] = None,
        runs_dir: Union[str, Path] = "results/runs",
    ) -> None:
        self.config = config
        self.config_path = str(config_path)
        self.agent = agent or HTTPAgent(
            endpoint=config.agent.endpoint,
            timeout_seconds=config.agent.timeout_seconds,
            retries=config.agent.retries,
            auth_env=config.agent.auth_env,
            auth_header=config.agent.auth_header,
            auth_prefix=config.agent.auth_prefix,
        )
        self.metrics = metrics or [
            get_metric(name, judge=config.judge) for name in config.metrics
        ]
        self.runs_dir = Path(runs_dir)

    @classmethod
    def from_config_path(
        cls,
        config_path: Union[str, Path],
        agent: Optional[BaseAgent] = None,
        runs_dir: Union[str, Path] = "results/runs",
    ) -> EvaluationRunner:
        config = load_config(config_path)
        return cls(
            config=config,
            config_path=str(config_path),
            agent=agent,
            runs_dir=runs_dir,
        )

    def _next_run_id(self) -> str:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        highest = 0
        for file in self.runs_dir.glob("run_*.json"):
            match = re.fullmatch(r"run_(\d+)", file.stem)
            if match:
                highest = max(highest, int(match.group(1)))
        return f"run_{highest + 1:03d}"

    def run(
        self,
        dataset_path: Union[str, Path],
        run_id: Optional[str] = None,
        save: bool = True,
        scenario_ids: Optional[List[str]] = None,
    ) -> EvaluationRunResult:
        """Execute end-to-end V1 evaluation for all or selected scenarios in the Golden Dataset."""
        scenarios = load_golden_dataset(dataset_path)
        # Critical rule: index and lookup strictly by scenario_id, never alert_id.
        scenario_index = index_by_scenario_id(scenarios)

        if scenario_ids:
            requested = list(dict.fromkeys(s.strip() for s in scenario_ids if s.strip()))
            missing = [sid for sid in requested if sid not in scenario_index]
            if missing:
                raise ValueError(
                    f"Unknown scenario_id(s): {missing}. "
                    f"Available: {list(scenario_index.keys())}"
                )
            scenarios = [scenario_index[sid] for sid in requested]

        scenario_results: List[ScenarioEvaluationResult] = []
        for scenario in scenarios:
            scenario_id = scenario.scenario_id
            # Step 3: Call Agent API with input (alert_id)
            response = self.agent.invoke(scenario.input.model_dump())

            # Step 5: Lookup expected_output strictly by scenario_id
            expected_output = get_expected_output(scenario_index, scenario_id)
            eval_scenario = scenario.model_copy(update={"expected_output": expected_output})

            # Step 6: Run Metrics
            metric_scores: Dict[str, MetricScore] = {}
            for metric in self.metrics:
                threshold = self.config.metric_thresholds.get(
                    metric.name, self.config.pass_threshold
                )
                metric_scores[metric.name] = metric.evaluate(
                    eval_scenario, response, threshold=threshold
                )

            # Step 7: Aggregate Scenario Score
            overall_score = ScoreAggregator.aggregate_scenario(
                eval_scenario, metric_scores, pass_threshold=self.config.pass_threshold
            )
            has_error = any(m.status == "error" for m in metric_scores.values())
            passed = (not has_error) and (overall_score >= self.config.pass_threshold)

            scenario_results.append(
                ScenarioEvaluationResult(
                    scenario_id=scenario_id,
                    alert_id=scenario.input.alert_id,
                    input=scenario.input,
                    expected_output=expected_output,
                    agent_response=response,
                    metric_scores=metric_scores,
                    overall_score=overall_score,
                    passed=passed,
                )
            )

        metric_names = [m.name for m in self.metrics]
        metric_breakdown, run_overall = ScoreAggregator.aggregate_run(
            scenario_results, metric_names
        )
        passed_count = sum(1 for sc in scenario_results if sc.passed)
        failed_count = len(scenario_results) - passed_count

        assigned_run_id = run_id or self._next_run_id()
        result = EvaluationRunResult(
            run_id=assigned_run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            dataset_path=str(dataset_path),
            config_path=self.config_path,
            agent_endpoint=self.config.agent.endpoint,
            overall_score=run_overall,
            pass_threshold=self.config.pass_threshold,
            total_scenarios=len(scenario_results),
            passed_scenarios=passed_count,
            failed_scenarios=failed_count,
            metric_breakdown=metric_breakdown,
            scenarios=scenario_results,
        )

        if save:
            self.save_result(result)
        return result

    def save_result(self, result: EvaluationRunResult) -> Path:
        """Persist evaluation run JSON to results/runs/<run_id>.json."""
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.runs_dir / f"{result.run_id}.json"
        out_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return out_path
