"""HTTP, Submitted-Output, and Fraud Copilot agent adapters."""

from __future__ import annotations

import http.client
import json
import socket
import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from app.agents.base import BaseAgentAdapter, extract_decision_label
from app.config.loader import SecuritySettings
from app.models.agent import AgentVersion
from app.models.agent_response import AgentAdapterResponse
from app.models.dataset import EphemeralTestCase
from app.security.guards import sanitize_error_message, validate_outbound_endpoint
from app.security.secrets import SecretResolutionError, resolve_secret_ref


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, _req, _fp, _code, _msg, _headers, _newurl):
        return None


def _extract_path(payload: Any, path: Optional[str]) -> Any:
    if not path:
        return payload
    cur = payload
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


class _BaseHTTPMixin:
    def _setup_http(
        self,
        endpoint: str,
        secret_ref: Optional[str],
        timeout_seconds: float,
        retries: int,
        auth_header: str,
        auth_prefix: str,
        security: SecuritySettings,
    ) -> None:
        validate_outbound_endpoint(
            endpoint,
            allowed_hosts=security.allowed_agent_hosts,
            allow_private_network=security.allow_private_network,
        )
        self.endpoint = endpoint
        self.secret_ref = secret_ref
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.auth_header = auth_header
        self.auth_prefix = auth_prefix
        self._opener = build_opener(_NoRedirect())

    def _post_json(self, payload: Dict[str, Any]) -> tuple[Optional[Dict[str, Any]], Optional[str], str, float]:
        """Execute bounded POST JSON request. Returns (raw_dict, error_msg, status, duration_ms)."""
        start = time.perf_counter()
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        try:
            token = resolve_secret_ref(self.secret_ref)
        except SecretResolutionError as exc:
            return None, sanitize_error_message(str(exc)), "error", (time.perf_counter() - start) * 1000.0
        if token:
            headers[self.auth_header] = self.auth_prefix + token

        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = Request(self.endpoint, data=body, headers=headers, method="POST")

        for attempt in range(self.retries + 1):
            try:
                with self._opener.open(request, timeout=self.timeout_seconds) as resp:
                    raw = json.load(resp)
                elapsed = (time.perf_counter() - start) * 1000.0
                if not isinstance(raw, dict):
                    return None, "Agent HTTP response must be a JSON object.", "error", elapsed
                return raw, None, "completed", elapsed
            except HTTPError as exc:
                if attempt < self.retries and (exc.code == 429 or 500 <= exc.code <= 599):
                    time.sleep(min(2 ** attempt, 4))
                    continue
                elapsed = (time.perf_counter() - start) * 1000.0
                return None, f"Agent HTTP request failed (status {exc.code}).", "error", elapsed
            except (URLError, OSError, http.client.HTTPException) as exc:
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 4))
                    continue
                elapsed = (time.perf_counter() - start) * 1000.0
                reason = exc.reason if isinstance(exc, URLError) else exc
                if isinstance(reason, (TimeoutError, socket.timeout)):
                    return None, "Agent HTTP request timed out.", "timed_out", elapsed
                return None, sanitize_error_message(f"Agent HTTP request failed: {reason}"), "error", elapsed
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                elapsed = (time.perf_counter() - start) * 1000.0
                return None, f"Agent HTTP response was not valid JSON: {exc}", "error", elapsed

        return None, "HTTP retry loop exited unexpectedly.", "error", (time.perf_counter() - start) * 1000.0


class StandardHTTPAdapter(BaseAgentAdapter, _BaseHTTPMixin):
    """Standard HTTP contract adapter: POST {'input': ...} -> {'output': ...}."""

    adapter_version = "http_v1"

    def __init__(
        self,
        endpoint: str,
        secret_ref: Optional[str] = None,
        timeout_seconds: float = 30.0,
        retries: int = 0,
        auth_header: str = "Authorization",
        auth_prefix: str = "Bearer ",
        security: Optional[SecuritySettings] = None,
    ) -> None:
        self._setup_http(
            endpoint=endpoint,
            secret_ref=secret_ref,
            timeout_seconds=timeout_seconds,
            retries=retries,
            auth_header=auth_header,
            auth_prefix=auth_prefix,
            security=security or SecuritySettings(),
        )

    def invoke(self, test_case: EphemeralTestCase) -> AgentAdapterResponse:
        # Send only agent_input (never expected_output, expected_label, or reference cases)
        raw, err, status, duration_ms = self._post_json({"input": test_case.agent_input})
        if err or raw is None:
            return AgentAdapterResponse(
                execution_status=status,  # type: ignore[arg-type]
                error_message=err,
                duration_ms=duration_ms,
            )
        if "output" not in raw or raw["output"] is None:
            return AgentAdapterResponse(
                execution_status="error",
                error_message="Standard HTTP response missing non-null 'output' field.",
                duration_ms=duration_ms,
            )
        output = raw["output"]
        return AgentAdapterResponse(
            output=output,
            predicted_label=extract_decision_label(output),
            execution_status="completed",
            duration_ms=duration_ms,
        )


class SubmittedOutputAdapter(BaseAgentAdapter):
    """Offline evaluation adapter reading pre-submitted actual_output from the test row."""

    adapter_version = "submitted_v1"

    def invoke(self, test_case: EphemeralTestCase) -> AgentAdapterResponse:
        if test_case.actual_output is None or (
            isinstance(test_case.actual_output, str) and not test_case.actual_output.strip()
        ):
            return AgentAdapterResponse(
                execution_status="error",
                error_message="Submitted-output mode requires non-empty 'actual_output' on the test row.",
                duration_ms=0.0,
            )
        return AgentAdapterResponse(
            output=test_case.actual_output,
            predicted_label=extract_decision_label(test_case.actual_output),
            execution_status="completed",
            duration_ms=0.0,
        )


class FraudCopilotAdapter(BaseAgentAdapter, _BaseHTTPMixin):
    """
    Adapter targeting the mock /api/copilot/investigate contract.
    Explicitly handles ERROR, BLOCKED, and CLARIFICATION_NEEDED statuses rather than
    treating them as successful investigations.
    """

    adapter_version = "fraud_copilot_mock_v1"

    def __init__(
        self,
        endpoint: str,
        secret_ref: Optional[str] = None,
        timeout_seconds: float = 30.0,
        retries: int = 0,
        auth_header: str = "Authorization",
        auth_prefix: str = "Bearer ",
        security: Optional[SecuritySettings] = None,
        schema_context_path: Optional[Path] = None,
    ) -> None:
        self._setup_http(
            endpoint=endpoint,
            secret_ref=secret_ref,
            timeout_seconds=timeout_seconds,
            retries=retries,
            auth_header=auth_header,
            auth_prefix=auth_prefix,
            security=security or SecuritySettings(),
        )
        self.schema_context: Optional[str] = None
        if schema_context_path and schema_context_path.is_file():
            self.schema_context = schema_context_path.read_text(encoding="utf-8")

    def _translate_request(self, test_case: EphemeralTestCase) -> Dict[str, Any]:
        inp = test_case.agent_input
        if isinstance(inp, dict):
            payload = dict(inp)
        else:
            payload = {"query": str(inp)}
        if self.schema_context and "schema_context" not in payload:
            payload["schema_context"] = self.schema_context
        return payload

    def invoke(self, test_case: EphemeralTestCase) -> AgentAdapterResponse:
        req_payload = self._translate_request(test_case)
        raw, err, status, duration_ms = self._post_json(req_payload)
        if err or raw is None:
            return AgentAdapterResponse(
                execution_status=status,  # type: ignore[arg-type]
                error_message=err,
                duration_ms=duration_ms,
            )

        copilot_status = str(raw.get("status") or "SUCCESS").strip().upper()
        if copilot_status in {"ERROR", "BLOCKED", "CLARIFICATION_NEEDED"}:
            detail = raw.get("error") or raw.get("message") or raw.get("reason") or copilot_status
            mapped_status = {
                "ERROR": "error",
                "BLOCKED": "blocked",
                "CLARIFICATION_NEEDED": "clarification_needed",
            }[copilot_status]
            return AgentAdapterResponse(
                output=None,
                execution_status=mapped_status,  # type: ignore[arg-type]
                error_message=sanitize_error_message(f"[{copilot_status}] {detail}"),
                duration_ms=duration_ms,
            )

        output = (
            raw.get("output")
            or raw.get("response")
            or _extract_path(raw, "result.output")
            or raw
        )
        predicted = (
            raw.get("decision")
            or raw.get("label")
            or extract_decision_label(output)
        )
        if isinstance(predicted, str):
            predicted = predicted.strip().upper() or None
        return AgentAdapterResponse(
            output=output,
            predicted_label=predicted,
            execution_status="completed",
            duration_ms=duration_ms,
        )


def create_adapter(
    agent: Optional[AgentVersion],
    mode: Literal["live", "submitted"],
    security: Optional[SecuritySettings] = None,
) -> BaseAgentAdapter:
    """Instantiate the appropriate adapter for live or submitted-output mode."""
    sec = security or SecuritySettings()
    if mode == "submitted" or (agent is not None and agent.adapter_type == "submitted"):
        return SubmittedOutputAdapter()
    if agent is None or not agent.endpoint:
        raise ValueError("Live evaluation requires a registered agent with an HTTP endpoint.")

    if agent.adapter_type == "fraud_copilot":
        return FraudCopilotAdapter(
            endpoint=agent.endpoint,
            secret_ref=agent.secret_ref,
            timeout_seconds=agent.timeout_seconds,
            retries=agent.retries,
            auth_header=agent.auth_header,
            auth_prefix=agent.auth_prefix,
            security=sec,
        )
    return StandardHTTPAdapter(
        endpoint=agent.endpoint,
        secret_ref=agent.secret_ref,
        timeout_seconds=agent.timeout_seconds,
        retries=agent.retries,
        auth_header=agent.auth_header,
        auth_prefix=agent.auth_prefix,
        security=sec,
    )
