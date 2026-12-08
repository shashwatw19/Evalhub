"""Validator for the V1 Golden Dataset schema."""

from __future__ import annotations

from typing import Any, Dict, List, Set

from app.models.scenario import GoldenScenario


def validate_golden_dataset(raw_records: Any) -> List[GoldenScenario]:
    """
    Validate raw JSON records against the Golden Dataset contract.
    Enforces non-empty list and unique scenario_id identifiers.
    """
    if not isinstance(raw_records, list):
        raise ValueError("Golden dataset must be a JSON array of scenario objects.")
    if not raw_records:
        raise ValueError("Golden dataset must not be empty.")

    scenarios: List[GoldenScenario] = []
    seen_ids: Set[str] = set()

    for idx, item in enumerate(raw_records, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Scenario at index {idx} must be a JSON object.")
        scenario = GoldenScenario.model_validate(item)
        if scenario.scenario_id in seen_ids:
            raise ValueError(
                f"Duplicate scenario_id '{scenario.scenario_id}' detected at index {idx}. "
                "Evaluation requires unique scenario_id values."
            )
        seen_ids.add(scenario.scenario_id)
        scenarios.append(scenario)

    return scenarios
