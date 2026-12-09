"""Versioned agent skill/playbook contracts (reference context only)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class SkillVersion(BaseModel):
    """Versioned skill or playbook uploaded as non-executable judge context."""

    skill_id: str = Field(..., min_length=1, max_length=64)
    version: int = Field(..., ge=1)
    name: str = Field(..., min_length=1, max_length=128)
    format: Literal["md", "yaml"]
    skill_text: str = Field(..., min_length=1)
    content_hash: str
    gcs_uri: str
    gcs_generation: str
    created_at: str

    @field_validator("skill_id")
    @classmethod
    def validate_skill_id(cls, value: str) -> str:
        stripped = value.strip()
        if not _SAFE_ID.match(stripped):
            raise ValueError("skill_id must be alphanumeric with [_.-] (1-64 chars).")
        return stripped
