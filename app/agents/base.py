"""Base agent adapter contract and label extraction utilities."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from app.models.agent_response import AgentAdapterResponse
from app.models.dataset import EphemeralTestCase

_KNOWN_LABELS = ("CLEAR", "VERIFY", "BLOCK", "ESCALATE", "APPROVE", "DECLINE", "FRAUD")
_LABEL_PATTERN = re.compile(r"\b(CLEAR|VERIFY|BLOCK|ESCALATE|APPROVE|DECLINE|FRAUD)\b", re.IGNORECASE)


def extract_decision_label(output: Any) -> Optional[str]:
    """Extract a normalized fraud/decision label from structured or text agent output."""
    if output is None:
        return None
    if isinstance(output, dict):
        for key in ("decision", "label", "outcome", "recommendation", "verdict", "action"):
            val = output.get(key)
            if isinstance(val, str) and val.strip():
                match = _LABEL_PATTERN.search(val)
                if match:
                    return match.group(1).upper()
        for key in ("output", "summary", "text"):
            val = output.get(key)
            if isinstance(val, str) and val.strip():
                match = _LABEL_PATTERN.search(val)
                if match:
                    return match.group(1).upper()
        return None
    if isinstance(output, str):
        stripped = output.strip()
        if not stripped:
            return None
        upper = stripped.upper()
        if upper in _KNOWN_LABELS:
            return upper
        match = _LABEL_PATTERN.search(stripped)
        if match:
            return match.group(1).upper()
    return None


class BaseAgentAdapter(ABC):
    """Abstract adapter translating platform test inputs into agent calls."""

    adapter_version: str = "v1"

    @abstractmethod
    def invoke(self, test_case: EphemeralTestCase) -> AgentAdapterResponse:
        """
        Invoke or read the agent output for a single test case.
        Must NEVER expose expected_output, expected_label, or reference cases to the agent.
        """
