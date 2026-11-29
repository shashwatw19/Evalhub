"""Configuration models and YAML/JSON loader for V1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field


class AgentSettings(BaseModel):
    """HTTP agent endpoint configuration."""

    type: Literal["http"] = "http"
    endpoint: str = Field(..., min_length=1)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    retries: int = Field(default=0, ge=0, le=3)
    auth_env: Optional[str] = None
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "


class ReportSettings(BaseModel):
    """Report output toggles."""

    html: bool = True
    pdf: bool = True


class JudgeSettings(BaseModel):
    """Optional DeepEval LLM judge configuration."""

    enabled: Optional[bool] = None
    provider: Literal["auto", "openai", "gemini", "grok", "groq"] = "auto"
    model: Optional[str] = None


class PlatformConfig(BaseModel):
    """Top-level V1 evaluation configuration."""

    agent: AgentSettings
    metrics: List[str] = Field(
        default_factory=lambda: [
            "root_cause_accuracy",
            "recommendation_quality",
            "findings_accuracy",
            "tool_accuracy",
            "hallucination",
        ]
    )
    reports: ReportSettings = Field(default_factory=ReportSettings)
    pass_threshold: float = Field(default=70.0, ge=0.0, le=100.0)
    metric_thresholds: Dict[str, float] = Field(default_factory=dict)
    judge: JudgeSettings = Field(default_factory=JudgeSettings)


def load_config(config_path: Union[str, Path]) -> PlatformConfig:
    """Load V1 configuration from a YAML or JSON file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(raw_text)
    elif path.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        try:
            data = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Unsupported config format for {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a mapping/object: {config_path}")
    return PlatformConfig.model_validate(data)
