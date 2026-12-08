"""CLI entrypoint for Agent Evaluation Platform V1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from app.config.loader import load_config
from app.reports.report_generator import ReportGenerator
from app.runner.evaluation_runner import EvaluationRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-eval-v1",
        description="Agent Evaluation Platform V1: Run evaluations against a Golden Dataset and HTTP Agent.",
    )
    parser.add_argument(
        "--dataset",
        default="data/golden_dataset.json",
        help="Path to local Golden Dataset JSON file (default: data/golden_dataset.json)",
    )
    parser.add_argument(
        "--config",
        default="app/config/settings.yaml",
        help="Path to YAML or JSON config file (default: app/config/settings.yaml)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run ID (default: auto-increment run_001, run_002, ...)",
    )
    parser.add_argument(
        "--runs-dir",
        default="results/runs",
        help="Directory for persisted run JSON files (default: results/runs)",
    )
    parser.add_argument(
        "--reports-dir",
        default="results/reports",
        help="Directory for generated HTML and PDF reports (default: results/reports)",
    )
    parser.add_argument(
        "--scenario-id",
        action="append",
        dest="scenario_ids",
        default=None,
        help="Run only the specified scenario_id (can be passed multiple times)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    runner = EvaluationRunner(
        config=config,
        config_path=args.config,
        runs_dir=args.runs_dir,
    )
    result = runner.run(
        dataset_path=args.dataset,
        run_id=args.run_id,
        save=True,
        scenario_ids=args.scenario_ids,
    )
    run_json_path = Path(args.runs_dir) / f"{result.run_id}.json"

    report_gen = ReportGenerator(reports_dir=args.reports_dir)
    generated_reports = report_gen.generate(result, config.reports)

    print("=" * 60)
    print(f" EVALUATION SUMMARY: {result.run_id}")
    print("=" * 60)
    print(f" Timestamp:          {result.timestamp}")
    print(f" Overall Score:      {result.overall_score:.2f} / 100")
    print(f" Scenarios:          {result.total_scenarios} (Passed: {result.passed_scenarios}, Failed: {result.failed_scenarios})")
    print("-" * 60)
    print(" Metric Breakdown:")
    for metric_name, avg_score in result.metric_breakdown.items():
        print(f"   - {metric_name:<26} {avg_score:.2f}")
    print("-" * 60)
    print(f" JSON Run Output:    {run_json_path}")
    for fmt, path in generated_reports.items():
        print(f" {fmt.upper():<4} Report:        {path}")
    print("=" * 60)

    return 0 if result.failed_scenarios == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
