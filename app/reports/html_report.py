"""Self-contained HTML report generator for V1 evaluation runs."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, Union

from app.models.evaluation_result import EvaluationRunResult

_METRIC_LABELS: Dict[str, str] = {
    "root_cause_accuracy": "Root Cause Accuracy",
    "recommendation_quality": "Recommendation Quality",
    "findings_accuracy": "Findings Accuracy",
    "tool_accuracy": "Tool Accuracy",
    "hallucination": "Hallucination (Groundedness)",
    "geval": "GEval (Composite)",
    "geval_root_cause": "GEval (Root Cause)",
    "geval_findings": "GEval (Findings)",
    "geval_recommendations": "GEval (Recommendations)",
}


def metric_display_name(metric_key: str) -> str:
    return _METRIC_LABELS.get(metric_key, metric_key.replace("_", " ").title())


def _score_badge_class(score: float, threshold: float) -> str:
    if score >= threshold:
        return "badge-pass"
    if score >= threshold * 0.7:
        return "badge-warn"
    return "badge-fail"


def render_html_report(result: EvaluationRunResult) -> str:
    """Render an evaluation run into a clean, self-contained HTML document."""
    metric_rows = []
    for key, avg_score in result.metric_breakdown.items():
        badge_cls = _score_badge_class(avg_score, result.pass_threshold)
        metric_rows.append(
            f"<tr>"
            f"<td>{html.escape(metric_display_name(key))}</td>"
            f"<td><code>{html.escape(key)}</code></td>"
            f"<td><span class='badge {badge_cls}'>{avg_score:.2f}</span></td>"
            f"</tr>"
        )

    scenario_cards = []
    for sc in result.scenarios:
        status_cls = "badge-pass" if sc.passed else "badge-fail"
        status_txt = "PASS" if sc.passed else "FAIL"

        metric_cells = []
        for m_name, m_score in sc.metric_scores.items():
            m_cls = "badge-pass" if m_score.passed else "badge-fail"
            metric_cells.append(
                f"<tr>"
                f"<td>{html.escape(metric_display_name(m_name))}</td>"
                f"<td><span class='badge {m_cls}'>{m_score.score:.2f}</span></td>"
                f"<td>{'PASS' if m_score.passed else 'FAIL'}</td>"
                f"<td><code>{html.escape(m_score.mode)}</code></td>"
                f"<td>{html.escape(m_score.explanation)}</td>"
                f"</tr>"
            )

        scenario_cards.append(
            f"""
            <section class="card scenario-card">
              <div class="scenario-header">
                <div>
                  <h3>{html.escape(sc.scenario_id)}</h3>
                  <div class="meta">Alert Input ID: <code>{html.escape(sc.alert_id)}</code> &middot; Scenario Score: <strong>{sc.overall_score:.2f}</strong></div>
                </div>
                <span class="badge {status_cls}">{status_txt}</span>
              </div>
              <div class="comparison-grid">
                <div>
                  <h4>Expected Output</h4>
                  <p><strong>Root Cause:</strong> {html.escape(sc.expected_output.root_cause)}</p>
                  <p><strong>Findings:</strong> {html.escape(', '.join(sc.expected_output.findings) or 'None')}</p>
                  <p><strong>Recommendations:</strong> {html.escape(', '.join(sc.expected_output.recommendations) or 'None')}</p>
                  <p><strong>Tools:</strong> <code>{html.escape(', '.join(sc.expected_output.tools) or 'None')}</code></p>
                </div>
                <div>
                  <h4>Actual Agent Response</h4>
                  <p><strong>Root Cause:</strong> {html.escape(sc.agent_response.root_cause or '<empty>')}</p>
                  <p><strong>Findings:</strong> {html.escape(', '.join(sc.agent_response.findings) or 'None')}</p>
                  <p><strong>Recommendations:</strong> {html.escape(', '.join(sc.agent_response.recommendations) or 'None')}</p>
                  <p><strong>Tool Calls:</strong> <code>{html.escape(', '.join(sc.agent_response.tool_names) or 'None')}</code></p>
                </div>
              </div>
              <table>
                <thead>
                  <tr><th>Metric</th><th>Score</th><th>Status</th><th>Mode</th><th>Explanation</th></tr>
                </thead>
                <tbody>
                  {''.join(metric_cells)}
                </tbody>
              </table>
            </section>
            """
        )

    overall_cls = _score_badge_class(result.overall_score, result.pass_threshold)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Evaluation Report - {html.escape(result.run_id)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 32px; background: #f5f7fb; color: #1f2937; }}
    .container {{ max-width: 1100px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 26px; }}
    .subtitle {{ color: #6b7280; margin-bottom: 24px; font-size: 14px; }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .stat-box {{ background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 16px; }}
    .stat-label {{ font-size: 12px; text-transform: uppercase; color: #6b7280; letter-spacing: 0.04em; }}
    .stat-value {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
    .card {{ background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 20px; margin-bottom: 20px; }}
    .scenario-header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #e5e7eb; padding-bottom: 12px; margin-bottom: 14px; }}
    .scenario-header h3 {{ margin: 0; font-size: 18px; }}
    .meta {{ color: #6b7280; font-size: 13px; margin-top: 4px; }}
    .comparison-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; font-size: 13px; }}
    .comparison-grid h4 {{ margin: 0 0 8px; font-size: 14px; color: #374151; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #e5e7eb; vertical-align: top; }}
    th {{ background: #f9fafb; font-weight: 600; color: #374151; }}
    .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 12px; }}
    .badge-pass {{ background: #dcfce7; color: #166534; }}
    .badge-warn {{ background: #fef3c7; color: #92400e; }}
    .badge-fail {{ background: #fee2e2; color: #991b1b; }}
    code {{ background: #f3f4f6; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Agent Evaluation Report</h1>
    <div class="subtitle">
      Run ID: <code>{html.escape(result.run_id)}</code> &middot;
      Timestamp: <code>{html.escape(result.timestamp)}</code> &middot;
      Endpoint: <code>{html.escape(result.agent_endpoint)}</code>
    </div>

    <div class="summary-grid">
      <div class="stat-box">
        <div class="stat-label">Overall Score</div>
        <div class="stat-value"><span class="badge {overall_cls}" style="font-size:20px;">{result.overall_score:.2f}</span></div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Scenarios Evaluated</div>
        <div class="stat-value">{result.total_scenarios}</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Passed</div>
        <div class="stat-value" style="color:#166534;">{result.passed_scenarios}</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Failed</div>
        <div class="stat-value" style="color:#991b1b;">{result.failed_scenarios}</div>
      </div>
    </div>

    <section class="card">
      <h2>Metric Breakdown</h2>
      <table>
        <thead>
          <tr><th>Metric</th><th>Identifier</th><th>Average Score</th></tr>
        </thead>
        <tbody>
          {''.join(metric_rows)}
        </tbody>
      </table>
    </section>

    <h2>Scenario View</h2>
    {''.join(scenario_cards)}
  </div>
</body>
</html>
"""


def generate_html_report(result: EvaluationRunResult, output_path: Union[str, Path]) -> Path:
    """Write HTML evaluation report to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html_report(result), encoding="utf-8")
    return path
