"""Agent registration and versioned adapter contracts."""

from __future__ import annotations

import re
from typing import Literal, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AdapterType = Literal["http", "submitted", "fraud_copilot", "adk"]

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_RAW_SECRET_PREFIXES = ("sk-", "gsk_", "xai-", "AIza")
_ALLOWED_SECRET_REF = re.compile(
    r"^(projects/[^/\s]+/secrets/[^/\s]+(/versions/[^/\s]+)?|env://[A-Za-z_][A-Za-z0-9_]*)$"
)


class AgentRegistrationRequest(BaseModel):
    """Request payload to register or update a versioned agent."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=128)
    adapter_type: AdapterType = "http"
    endpoint: Optional[str] = None
    secret_ref: Optional[str] = Field(
        default=None,
        description="Secret Manager resource path or env://VAR_NAME reference; never raw credentials.",
    )
    skill_id: Optional[str] = None
    skill_version: Optional[int] = Field(default=None, ge=1)
    reference_dataset_id: Optional[str] = None
    reference_dataset_version: Optional[int] = Field(default=None, ge=1)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    retries: int = Field(default=0, ge=0, le=3)
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "

    @field_validator("agent_id")
    @classmethod
    def validate_agent_id(cls, value: str) -> str:
        stripped = value.strip()
        if not _SAFE_ID.match(stripped):
            raise ValueError("agent_id must be alphanumeric with [_.-] (1-64 chars).")
        return stripped

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Agent name must not be blank.")
        return stripped

    @field_validator("secret_ref")
    @classmethod
    def validate_secret_ref(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.startswith(_RAW_SECRET_PREFIXES):
            raise ValueError("Credentials must not be stored directly; pass a secret_ref.")
        if not _ALLOWED_SECRET_REF.match(stripped):
            raise ValueError(
                "secret_ref must be a Secret Manager path (projects/<p>/secrets/<s>[/versions/<v>]) "
                "or an env://VAR_NAME reference."
            )
        return stripped

    @model_validator(mode="after")
    def validate_endpoint_for_adapter(self) -> AgentRegistrationRequest:
        if self.adapter_type == "submitted":
            return self
        if not self.endpoint or not self.endpoint.strip():
            raise ValueError(f"endpoint is required for adapter_type='{self.adapter_type}'.")
        parsed = urlsplit(self.endpoint.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("endpoint must be a valid HTTP or HTTPS URL.")
        if parsed.username or parsed.password or parsed.fragment:
            raise ValueError("endpoint URL must not contain embedded credentials or a fragment.")
        self.endpoint = self.endpoint.strip()
        return self


class AgentVersion(BaseModel):
    """Persisted versioned agent registration record (BigQuery `agent_versions`)."""

    agent_id: str
    version: int = Field(..., ge=1)
    name: str
    adapter_type: AdapterType
    endpoint: Optional[str] = None
    secret_ref: Optional[str] = None
    skill_id: Optional[str] = None
    skill_version: Optional[int] = None
    reference_dataset_id: Optional[str] = None
    reference_dataset_version: Optional[int] = None
    timeout_seconds: float = 30.0
    retries: int = 0
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    adapter_version: str = "v1"
    created_at: str
