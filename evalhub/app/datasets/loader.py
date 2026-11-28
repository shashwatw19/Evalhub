"""Loader for local Golden Dataset files keyed strictly by scenario_id."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Union

from app.datasets.validator import validate_golden_dataset
from app.models.scenario import ExpectedOutput, GoldenScenario


def load_golden_dataset(dataset_path: Union[str, Path]) -> List[GoldenScenario]:
    """Load and validate a local golden_dataset.json file."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Golden dataset file not found: {dataset_path}")

    try:
        raw_records = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in golden dataset {dataset_path}: {exc}") from exc

    return validate_golden_dataset(raw_records)


def index_by_scenario_id(scenarios: List[GoldenScenario]) -> Dict[str, GoldenScenario]:
    """
    Index golden scenarios by scenario_id.
    Evaluation lookups must always resolve through scenario_id (never alert_id).
    """
    return {scenario.scenario_id: scenario for scenario in scenarios}


def get_expected_output(
    scenario_index: Dict[str, GoldenScenario],
    scenario_id: str,
) -> ExpectedOutput:
    """Retrieve expected output strictly by scenario_id."""
    if scenario_id not in scenario_index:
        raise KeyError(f"Scenario '{scenario_id}' not found in golden dataset index.")
    return scenario_index[scenario_id].expected_output
