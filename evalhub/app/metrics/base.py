"""Base metric interface and shared deterministic scoring utilities."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from difflib import SequenceMatcher
from typing import Any, Dict, List, Set, Tuple

from app.models.agent_response import InvestigationResponse
from app.models.evaluation_result import MetricScore
from app.models.scenario import GoldenScenario

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "with",
}


def normalize_text(text: str) -> str:
    """Lowercase, normalize currency/symbols, and collapse whitespace."""
    cleaned = text.strip().lower()
    cleaned = cleaned.replace("₹", " rs ").replace("$", " usd ")
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> List[str]:
    """Tokenize normalized text while removing trivial stopwords."""
    norm = normalize_text(text)
    if not norm:
        return []
    tokens = norm.split()
    meaningful = [tok for tok in tokens if tok not in _STOPWORDS]
    return meaningful if meaningful else tokens


def text_similarity(expected: str, actual: str) -> float:
    """Compute a deterministic similarity score in [0.0, 100.0] between two strings."""
    exp_norm = normalize_text(expected)
    act_norm = normalize_text(actual)
    if not exp_norm and not act_norm:
        return 100.0
    if not exp_norm or not act_norm:
        return 0.0
    if exp_norm == act_norm:
        return 100.0

    exp_tokens = set(tokenize(expected))
    act_tokens = set(tokenize(actual))
    if exp_tokens and act_tokens:
        overlap = len(exp_tokens & act_tokens)
        precision = overlap / len(act_tokens)
        recall = overlap / len(exp_tokens)
        token_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    else:
        token_f1 = 0.0

    seq_ratio = SequenceMatcher(None, exp_norm, act_norm).ratio()
    containment = 1.0 if (exp_norm in act_norm or act_norm in exp_norm) else 0.0

    raw = (0.60 * token_f1 + 0.25 * seq_ratio + 0.15 * containment) * 100.0
    if exp_norm in act_norm and token_f1 >= 0.5:
        raw = max(raw, 85.0)
    return round(min(100.0, max(0.0, raw)), 2)


def list_similarity(
    expected_items: List[str],
    actual_items: List[str],
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Compare expected vs actual string lists using greedy best-match recall & precision.
    Returns (score_0_100, per_expected_item_diagnostics).
    """
    if not expected_items and not actual_items:
        return 100.0, []
    if not expected_items or not actual_items:
        matches = [
            {"expected": item, "best_match": None, "score": 0.0}
            for item in expected_items
        ]
        return 0.0, matches

    expected_scores: List[float] = []
    matches: List[Dict[str, Any]] = []
    for exp in expected_items:
        best_act = None
        best_score = -1.0
        for act in actual_items:
            sim = text_similarity(exp, act)
            if sim > best_score:
                best_score = sim
                best_act = act
        expected_scores.append(best_score)
        matches.append({
            "expected": exp,
            "best_match": best_act,
            "score": round(best_score, 2),
        })

    actual_scores: List[float] = [
        max(text_similarity(exp, act) for exp in expected_items)
        for act in actual_items
    ]

    recall = sum(expected_scores) / len(expected_scores)
    precision = sum(actual_scores) / len(actual_scores)
    combined = 0.70 * recall + 0.30 * precision
    return round(min(100.0, max(0.0, combined)), 2), matches


class BaseEvaluationMetric(ABC):
    """Base class for V1 custom and DeepEval evaluation metrics."""

    name: str

    @abstractmethod
    def evaluate(
        self,
        scenario: GoldenScenario,
        response: InvestigationResponse,
        threshold: float = 70.0,
    ) -> MetricScore:
        """Evaluate a scenario response and return a 0-100 MetricScore."""

    @staticmethod
    def execution_error_score(
        metric_name: str,
        response: InvestigationResponse,
        threshold: float,
    ) -> MetricScore:
        return MetricScore(
            name=metric_name,
            score=0.0,
            passed=False,
            threshold=threshold,
            status="error",
            explanation=response.execution_error
            or f"Agent execution failed ({response.execution_status}).",
            mode="error",
        )
