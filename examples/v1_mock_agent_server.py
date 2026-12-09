"""Mock HTTP agent server supporting standard /investigate and /api/copilot/investigate contracts."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

_COPILOT_MOCKS: Dict[str, Dict[str, Any]] = {
    "SYN-001": {
        "status": "SUCCESS",
        "decision": "VERIFY",
        "output": "VERIFY the activity with the customer due to impossible travel velocity across cities within 20 minutes.",
    },
    "SYN-002": {
        "status": "SUCCESS",
        "decision": "CLEAR",
        "output": "CLEAR the transaction: verified recurring merchant and matching device fingerprint.",
    },
    "SYN-ERR": {
        "status": "ERROR",
        "error": "Downstream risk score service returned 503.",
    },
    "SYN-BLK": {
        "status": "BLOCKED",
        "reason": "Policy guard blocked investigation for restricted entity.",
    },
    "SYN-CLR": {
        "status": "CLARIFICATION_NEEDED",
        "message": "Provide merchant category code to disambiguate alert.",
    },
}


class MockAgentHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/copilot/investigate":
            alert_id = str(body.get("alert_id") or "")
            payload = _COPILOT_MOCKS.get(
                alert_id,
                {
                    "status": "SUCCESS",
                    "decision": "VERIFY",
                    "output": f"VERIFY alert {alert_id} with customer.",
                },
            )
        elif self.path == "/investigate":
            inp = body.get("input")
            payload = {"output": f"VERIFY activity for input: {inp}"}
        else:
            self.send_response(404)
            self.end_headers()
            return

        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8080), MockAgentHandler)
    print("Mock agent server listening on http://127.0.0.1:8080")
    server.serve_forever()


if __name__ == "__main__":
    main()
