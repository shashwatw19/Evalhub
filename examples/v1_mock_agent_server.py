"""Minimal example black-box HTTP Agent server for local V1 evaluation testing."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

_RESPONSES: Dict[str, Dict[str, Any]] = {
    "ALT-123": {
        "summary": "Conversion drop traced to minimum spend barrier exceeding average order value.",
        "findings": [
            "Average spend is below threshold",
            "Cart abandonment spiked above ₹500 tier",
        ],
        "root_cause": "Spend threshold too high",
        "recommendations": [
            "Reduce threshold to ₹500",
        ],
        "tool_calls": ["campaign_tool", "transaction_tool"],
        "evidence_used": [
            "Average spend is below threshold for target segment.",
            "Spend threshold too high at ₹1000 vs ₹420 median order.",
            "Reduce threshold to ₹500 to recover conversion.",
        ],
    },
    "ALT-456": {
        "summary": "Push channel fatigue observed following daily promotional blasts.",
        "findings": [
            "Opt-out rate spiked after daily push campaign",
            "Email open rate remained stable",
        ],
        "root_cause": "Excessive push notification frequency caused user opt-outs",
        "recommendations": [
            "Cap push notifications to 2 per week",
            "Shift non-urgent reminders to email",
        ],
        "tool_calls": ["communication_tool", "customer_tool"],
        "evidence_used": [
            "Opt-out rate spiked after daily push campaign by 3.4x.",
            "Email open rate remained stable at 24%.",
            "Excessive push notification frequency caused user opt-outs.",
            "Cap push notifications to 2 per week and shift non-urgent reminders to email.",
        ],
    },
    "ALT-789": {
        "summary": "Eligibility filter excluded newly onboarded cardholders from reward campaign.",
        "findings": [
            "68% of targeted cohort has tenure under 90 days",
            "Eligible conversion rate matches historical baseline",
        ],
        "root_cause": "New cardholders excluded by 90-day tenure rule",
        "recommendations": [
            "Lower tenure requirement to 30 days",
        ],
        "tool_calls": ["customer_tool", "campaign_tool"],
        "evidence_used": [
            "68% of targeted cohort has tenure under 90 days.",
            "Eligible conversion rate matches historical baseline.",
            "New cardholders excluded by 90-day tenure rule.",
            "Lower tenure requirement to 30 days.",
        ],
    },
}


class InvestigateHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/investigate":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        alert_id = body.get("alert_id", "")
        payload = _RESPONSES.get(
            alert_id,
            {
                "summary": f"No investigation data found for {alert_id}.",
                "findings": [],
                "root_cause": "Unknown",
                "recommendations": [],
                "tool_calls": [],
                "evidence_used": [],
            },
        )
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), InvestigateHandler)
    print("Mock Agent API listening on http://127.0.0.1:8000/investigate")
    server.serve_forever()


if __name__ == "__main__":
    main()
