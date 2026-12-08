"""Agent response contract for the black-box HTTP /investigate endpoint."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class InvestigationResponse(BaseModel):
    """Normalized response returned by the evaluated AI agent."""

    summary: str = Field(default="", description="High-level investigation summary")
    findings: List[str] = Field(default_factory=list, description="Key findings produced by the agent")
    root_cause: str = Field(default="", description="Identified root cause")
    recommendations: List[str] = Field(default_factory=list, description="Recommended actions")
    tool_calls: List[Any] = Field(
        default_factory=list,
        description="Tool names or structured tool call objects invoked by the agent",
    )
    evidence_used: List[Any] = Field(
        default_factory=list,
        description="Evidence items or context cited by the agent",
    )
    execution_status: Literal["completed", "failed", "timed_out"] = Field(
        default="completed",
        description="Transport/execution status of the agent call",
    )
    execution_error: Optional[str] = Field(
        default=None,
        description="Error details if the HTTP agent call failed or timed out",
    )
    raw_response: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Raw JSON payload returned by the agent endpoint",
    )

    @property
    def tool_names(self) -> List[str]:
        """Extract normalized tool names from string or object tool_calls entries."""
        names: List[str] = []
        for item in self.tool_calls:
            if isinstance(item, str) and item.strip():
                names.append(item.strip())
            elif isinstance(item, dict):
                name = item.get("name") or item.get("tool") or item.get("tool_name")
                if isinstance(name, str) and name.strip():
                    names.append(name.strip())
        return names

    @property
    def evidence_texts(self) -> List[str]:
        """Convert evidence_used items into plain text strings for grounding metrics."""
        texts: List[str] = []
        for item in self.evidence_used:
            if isinstance(item, str):
                if item.strip():
                    texts.append(item.strip())
            elif item is not None:
                texts.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
        return texts
