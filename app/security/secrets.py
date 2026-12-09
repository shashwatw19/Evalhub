"""Secret Manager and environment secret reference resolution."""

from __future__ import annotations

import os
from typing import Optional


class SecretResolutionError(RuntimeError):
    """Raised when a configured secret_ref cannot be resolved."""


def resolve_secret_ref(secret_ref: Optional[str]) -> Optional[str]:
    """
    Resolve a secret reference at invocation time.
    Supports:
    - None -> None
    - env://VAR_NAME -> os.environ[VAR_NAME]
    - projects/<p>/secrets/<s>[/versions/<v>] -> GCP Secret Manager
    """
    if not secret_ref:
        return None

    if secret_ref.startswith("env://"):
        var_name = secret_ref[len("env://"):]
        value = os.environ.get(var_name)
        if not value:
            raise SecretResolutionError(
                f"Secret environment variable '{var_name}' referenced by secret_ref is unset."
            )
        return value

    if secret_ref.startswith("projects/"):
        resource = secret_ref
        if "/versions/" not in resource:
            resource = f"{resource}/versions/latest"
        try:
            from google.cloud import secretmanager  # type: ignore
        except ImportError as exc:
            raise SecretResolutionError(
                "google-cloud-secret-manager is required to resolve Secret Manager paths."
            ) from exc
        try:
            client = secretmanager.SecretManagerServiceClient()
            response = client.access_secret_version(request={"name": resource})
            return response.payload.data.decode("utf-8")
        except Exception as exc:
            raise SecretResolutionError(
                f"Failed to access Secret Manager resource '{resource}' ({type(exc).__name__})."
            ) from exc

    raise SecretResolutionError(f"Unsupported secret_ref format: '{secret_ref}'.")
