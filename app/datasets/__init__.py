"""Golden dataset loading and validation for Agent Evaluation Platform V1."""

from app.datasets.loader import (
    get_expected_output,
    index_by_scenario_id,
    load_golden_dataset,
)
from app.datasets.validator import validate_golden_dataset

__all__ = [
    "load_golden_dataset",
    "index_by_scenario_id",
    "get_expected_output",
    "validate_golden_dataset",
]
