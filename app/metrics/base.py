"""Base interface for LLM G-Eval evaluation judge."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from app.models.agent_response import AgentAdapterResponse
from app.models.dataset import EphemeralTestCase, HistoricalCaseRecord
from app.models.evaluation_result import CaseStatus
from app.models.skill import SkillVersion
from pydantic import BaseModel


class JudgeEvaluationOutcome(BaseModel):
    """Outcome produced by the judge for a single test case."""

    status: CaseStatus
    score: Optional[float] = None
    passed: Optional[bool] = None
    reason: str = ""
    error_message: Optional[str] = None
    label_match: Optional[bool] = None
    unsafe_clear: Optional[bool] = None
    had_expected_label: bool = False


class BaseJudgeMetric(ABC):
    """Abstract judge interface."""

    @abstractmethod
    def evaluate(
        self,
        test_case: EphemeralTestCase,
        agent_response: AgentAdapterResponse,
        skill: Optional[SkillVersion] = None,
        reference_examples: Optional[List[HistoricalCaseRecord]] = None,
    ) -> JudgeEvaluationOutcome:
        """Evaluate one test case and return score, status, reason, and derived indicators."""
