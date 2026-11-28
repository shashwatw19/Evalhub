"""Golden Dataset scenario contracts for Agent Evaluation Platform V1."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ScenarioInput(BaseModel):
    """Input payload forwarded to the black-box HTTP agent."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str = Field(..., min_length=1, description="Alert identifier sent to the agent API")

    @field_validator("alert_id")
    @classmethod
    def alert_id_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("input.alert_id must not be blank.")
        return stripped


class ExpectedOutput(BaseModel):
    """Ground-truth expectations owned by the Golden Dataset."""

    model_config = ConfigDict(extra="forbid")

    root_cause: str = Field(..., min_length=1, description="Expected root cause statement")
    recommendations: List[str] = Field(default_factory=list, description="Expected recommendations")
    findings: List[str] = Field(default_factory=list, description="Expected investigation findings")
    tools: List[str] = Field(default_factory=list, description="Expected tools used by the agent")


class GoldenScenario(BaseModel):
    """Single golden test scenario keyed strictly by scenario_id."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(..., min_length=1, description="Primary evaluation identifier")
    input: ScenarioInput
    expected_output: ExpectedOutput

    @field_validator("scenario_id")
    @classmethod
    def scenario_id_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("scenario_id must not be blank.")
        return stripped
