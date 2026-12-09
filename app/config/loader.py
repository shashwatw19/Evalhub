"""Configuration models and YAML/JSON loader for the consolidated Agent Evaluation Platform."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator

_SAFE_BQ_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_SAFE_PROJECT_ID = re.compile(r"^[a-z][a-z0-9-]{4,61}[a-z0-9]$")


class StorageSettings(BaseModel):
    """BigQuery and Cloud Storage configuration (plus local dev mode)."""

    backend: Literal["local", "gcp"] = "local"
    gcp_project_id: Optional[str] = None
    bigquery_dataset: str = "agent_evaluation"
    gcs_bucket: Optional[str] = None
    staging_ttl_seconds: int = Field(default=3600, ge=60, le=86400)

    @field_validator("bigquery_dataset")
    @classmethod
    def validate_dataset_identifier(cls, value: str) -> str:
        if not _SAFE_BQ_IDENT.match(value):
            raise ValueError(f"Invalid BigQuery dataset identifier: '{value}'.")
        return value

    @field_validator("gcp_project_id")
    @classmethod
    def validate_project_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not _SAFE_PROJECT_ID.match(stripped):
            raise ValueError(f"Invalid GCP project ID: '{stripped}'.")
        return stripped


class JudgeSettings(BaseModel):
    """Approved DeepEval G-Eval judge configuration."""

    enabled: bool = True
    provider: Literal["auto", "openai", "gemini", "grok", "groq"] = "gemini"
    approved_providers: List[str] = Field(
        default_factory=lambda: ["gemini", "openai", "groq", "grok"]
    )
    model: Optional[str] = "gemini-2.0-flash"
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    rubric_version: str = Field(default="geval_v1", min_length=1)


class ReferenceSelectionSettings(BaseModel):
    """Reference selection policy and bounds."""

    max_examples: int = Field(default=3, ge=0, le=20)
    policy_version: str = Field(default="metadata_case_type_v1", min_length=1)


class SecuritySettings(BaseModel):
    """Upload, outbound network, and timeout security bounds."""

    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    allowed_agent_hosts: List[str] = Field(default_factory=list)
    allow_private_network: bool = True
    default_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=1, ge=0, le=3)


class PlatformConfig(BaseModel):
    """Top-level configuration for the Agent Evaluation Platform."""

    storage: StorageSettings = Field(default_factory=StorageSettings)
    judge: JudgeSettings = Field(default_factory=JudgeSettings)
    reference_selection: ReferenceSelectionSettings = Field(
        default_factory=ReferenceSelectionSettings
    )
    security: SecuritySettings = Field(default_factory=SecuritySettings)


def load_config(config_path: Optional[Union[str, Path]] = None) -> PlatformConfig:
    """Load configuration from YAML/JSON, applying environment variable overrides."""
    if config_path is None:
        env_path = os.environ.get("EVALHUB_CONFIG")
        config_path = env_path if env_path else Path(__file__).with_name("settings.yaml")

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

    cfg = PlatformConfig.model_validate(data)

    # Apply explicit environment overrides for cloud deployment without altering config files
    if env_backend := os.environ.get("EVALHUB_STORAGE_BACKEND"):
        cfg.storage.backend = env_backend  # type: ignore[assignment]
    if env_project := os.environ.get("GCP_PROJECT_ID"):
        cfg.storage.gcp_project_id = StorageSettings.validate_project_id(env_project)
    if env_dataset := os.environ.get("BIGQUERY_DATASET"):
        cfg.storage.bigquery_dataset = StorageSettings.validate_dataset_identifier(env_dataset)
    if env_bucket := os.environ.get("GCS_BUCKET"):
        cfg.storage.gcs_bucket = env_bucket.strip() or None
    return cfg
