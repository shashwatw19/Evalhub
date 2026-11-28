"""HTTP black-box agent client for POST /investigate."""

from __future__ import annotations

import http.client
import json
import os
import socket
import time
from typing import Any, Dict, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from app.agents.base import BaseAgent
from app.models.agent_response import InvestigationResponse


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, _req, _fp, _code, _msg, _headers, _newurl):
        return None


class HTTPAgent(BaseAgent):
    """Invoke a deployed HTTP agent endpoint via JSON POST."""

    def __init__(
        self,
        endpoint: str,
        timeout_seconds: float = 30.0,
        retries: int = 0,
        auth_env: Optional[str] = None,
        auth_header: str = "Authorization",
        auth_prefix: str = "Bearer ",
    ) -> None:
        parsed = urlsplit(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Agent endpoint must be an HTTP(S) URL: {endpoint}")
        if parsed.username or parsed.password or parsed.fragment:
            raise ValueError("Agent endpoint URL must not contain credentials or a fragment.")

        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.auth_header = auth_header
        self.auth_prefix = auth_prefix
        self._token: Optional[str] = None
        if auth_env:
            self._token = os.environ.get(auth_env)
            if not self._token:
                raise ValueError(
                    f"Agent authentication environment variable '{auth_env}' is unset."
                )
        self._opener = build_opener(_NoRedirect())

    def invoke(self, payload: Dict[str, Any]) -> InvestigationResponse:
        """POST raw JSON payload (e.g. {'alert_id': 'ALT-123'}) and normalize response."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self._token is not None:
            headers[self.auth_header] = self.auth_prefix + self._token

        request = Request(self.endpoint, data=body, headers=headers, method="POST")

        for attempt in range(self.retries + 1):
            try:
                with self._opener.open(request, timeout=self.timeout_seconds) as resp:
                    raw = json.load(resp)
                if not isinstance(raw, dict):
                    return InvestigationResponse(
                        execution_status="failed",
                        execution_error="Agent HTTP response must be a JSON object.",
                    )
                return InvestigationResponse(
                    summary=str(raw.get("summary") or ""),
                    findings=[str(x) for x in (raw.get("findings") or [])],
                    root_cause=str(raw.get("root_cause") or ""),
                    recommendations=[str(x) for x in (raw.get("recommendations") or [])],
                    tool_calls=list(raw.get("tool_calls") or []),
                    evidence_used=list(raw.get("evidence_used") or []),
                    execution_status="completed",
                    raw_response=raw,
                )
            except HTTPError as exc:
                if attempt < self.retries and (exc.code == 429 or 500 <= exc.code <= 599):
                    time.sleep(min(2 ** attempt, 4))
                    continue
                return InvestigationResponse(
                    execution_status="failed",
                    execution_error=f"Agent HTTP request failed (status {exc.code}).",
                )
            except (URLError, OSError, http.client.HTTPException) as exc:
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 4))
                    continue
                reason = exc.reason if isinstance(exc, URLError) else exc
                if isinstance(reason, (TimeoutError, socket.timeout)):
                    return InvestigationResponse(
                        execution_status="timed_out",
                        execution_error="Agent HTTP request timed out.",
                    )
                return InvestigationResponse(
                    execution_status="failed",
                    execution_error=f"Agent HTTP request failed: {reason}",
                )
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return InvestigationResponse(
                    execution_status="failed",
                    execution_error=f"Agent HTTP response was not valid JSON: {exc}",
                )

        return InvestigationResponse(
            execution_status="failed",
            execution_error="HTTP retry loop exited unexpectedly.",
        )
