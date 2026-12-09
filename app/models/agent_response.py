"""Normalized agent adapter response contract."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

AdapterExecutionStatus = Literal[
    "completed",
    "error",
    "blocked",
    "clarification_needed",
    "timed_out",
]


class AgentAdapterResponse(BaseModel):
    """Normalized response returned by any agent adapter."""

    output: Optional[Any] = Field(
        default=None,
        description="Agent output text or structured JSON object.",
    )
    predicted_label: Optional[str] = Field(
        default=None,
        description="Extracted decision label (e.g. VERIFY, CLEAR, BLOCK, ESCALATE) if present.",
    )
    execution_status: AdapterExecutionStatus = "completed"
    error_message: Optional[str] = None
    duration_ms: float = 0.0
