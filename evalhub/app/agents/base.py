"""Abstract base interface for black-box agents (future V4 AgentAdapter anchor)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from app.models.agent_response import InvestigationResponse


class BaseAgent(ABC):
    """Minimal agent contract treating the agent as a black box."""

    @abstractmethod
    def invoke(self, payload: Dict[str, Any]) -> InvestigationResponse:
        """Send an investigation input payload and return a normalized response."""
