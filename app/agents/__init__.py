"""Agent adapters for Standard HTTP, Submitted-Output, and Fraud Copilot contracts."""

from app.agents.base import BaseAgentAdapter, extract_decision_label
from app.agents.http_agent import (
    FraudCopilotAdapter,
    StandardHTTPAdapter,
    SubmittedOutputAdapter,
    create_adapter,
)

__all__ = [
    "BaseAgentAdapter",
    "FraudCopilotAdapter",
    "StandardHTTPAdapter",
    "SubmittedOutputAdapter",
    "create_adapter",
    "extract_decision_label",
]
