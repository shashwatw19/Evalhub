"""Unified report generator orchestrating HTML and PDF exports."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

from app.config.loader import ReportSettings
from app.models.evaluation_result import EvaluationRunResult
from app.reports.html_report import generate_html_report
from app.reports.pdf_report import generate_pdf_report


class ReportGenerator:
    """Generate configured report artifacts (HTML, PDF) from an EvaluationRunResult."""

    def __init__(self, reports_dir: Union[str, Path] = "results/reports") -> None:
        self.reports_dir = Path(reports_dir)

    def generate(
        self,
        result: EvaluationRunResult,
        settings: ReportSettings,
    ) -> Dict[str, Path]:
        """Generate enabled report formats and return a mapping of format -> file path."""
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        generated: Dict[str, Path] = {}

        if settings.html:
            html_path = self.reports_dir / f"{result.run_id}.html"
            generated["html"] = generate_html_report(result, html_path)

        if settings.pdf:
            pdf_path = self.reports_dir / f"{result.run_id}.pdf"
            generated["pdf"] = generate_pdf_report(result, pdf_path)

        return generated
