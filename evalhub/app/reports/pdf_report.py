"""Pure-Python PDF 1.4 report generator for V1 evaluation runs (no native/Cython DLL dependencies)."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import List, Tuple, Union

from app.models.evaluation_result import EvaluationRunResult
from app.reports.html_report import metric_display_name

_PAGE_WIDTH = 612
_PAGE_HEIGHT = 792
_MARGIN_X = 46
_TOP_Y = 744
_BOTTOM_Y = 52


def _safe_latin1(text: str) -> str:
    """Normalize common Unicode symbols to Latin-1 for standard PDF Type1 fonts."""
    normalized = (
        text.replace("₹", "INR ")
        .replace("—", "-")
        .replace("–", "-")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    return normalized.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_escape(text: str) -> str:
    safe = _safe_latin1(text)
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _SimplePDFBuilder:
    """Minimal multi-page PDF 1.4 builder using built-in Helvetica Type1 fonts."""

    def __init__(self) -> None:
        self.pages: List[List[str]] = [[]]
        self.y = _TOP_Y

    def _ensure_space(self, needed_height: float) -> None:
        if self.y - needed_height < _BOTTOM_Y:
            self.pages.append([])
            self.y = _TOP_Y

    def _cmd(self, command: str) -> None:
        self.pages[-1].append(command)

    def add_heading(self, text: str, size: int = 15, space_after: float = 8.0) -> None:
        line_h = size * 1.35
        self._ensure_space(line_h + space_after)
        self._cmd(
            f"BT /F2 {size} Tf 0.07 0.09 0.15 rg {_MARGIN_X} {self.y:.2f} Td ({_pdf_escape(text)}) Tj ET"
        )
        self.y -= line_h + space_after

    def add_rule(self, space_after: float = 10.0) -> None:
        self._ensure_space(space_after + 2)
        self._cmd(
            f"0.85 0.87 0.90 RG 0.8 w {_MARGIN_X} {self.y:.2f} m {_PAGE_WIDTH - _MARGIN_X} {self.y:.2f} l S"
        )
        self.y -= space_after

    def add_paragraph(
        self,
        text: str,
        size: int = 10,
        bold: bool = False,
        indent: float = 0.0,
        wrap_chars: int = 92,
        color: Tuple[float, float, float] = (0.15, 0.18, 0.24),
        space_after: float = 4.0,
    ) -> None:
        font = "/F2" if bold else "/F1"
        line_h = size * 1.4
        raw_lines = text.splitlines() or [""]
        wrapped: List[str] = []
        for raw in raw_lines:
            chunks = textwrap.wrap(raw, width=max(20, wrap_chars - int(indent / 5)))
            wrapped.extend(chunks if chunks else [""])

        for line in wrapped:
            self._ensure_space(line_h)
            r, g, b = color
            self._cmd(
                f"BT {font} {size} Tf {r:.2f} {g:.2f} {b:.2f} rg "
                f"{_MARGIN_X + indent:.2f} {self.y:.2f} Td ({_pdf_escape(line)}) Tj ET"
            )
            self.y -= line_h
        self.y -= space_after

    def add_table_row(
        self,
        cols: List[Tuple[str, float]],
        header: bool = False,
    ) -> None:
        row_h = 19.0
        self._ensure_space(row_h + 2)
        x = float(_MARGIN_X)
        top = self.y + 4.0
        bottom = top - row_h

        if header:
            total_w = sum(w for _, w in cols)
            self._cmd(f"0.95 0.96 0.98 rg {x:.2f} {bottom:.2f} {total_w:.2f} {row_h:.2f} re f")

        font = "/F2" if header else "/F1"
        for text, width in cols:
            self._cmd(f"0.80 0.83 0.87 RG 0.5 w {x:.2f} {bottom:.2f} {width:.2f} {row_h:.2f} re S")
            clipped = text[: max(4, int(width / 5.5))]
            self._cmd(
                f"BT {font} 9.5 Tf 0.10 0.13 0.18 rg {x + 6:.2f} {self.y - 9:.2f} Td ({_pdf_escape(clipped)}) Tj ET"
            )
            x += width
        self.y -= row_h

    def build_bytes(self) -> bytes:
        objects: List[bytes] = []

        # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        page_obj_ids: List[int] = []
        next_obj_id = 5
        page_entries: List[Tuple[int, bytes]] = []

        total_pages = len(self.pages)
        for idx, cmds in enumerate(self.pages, start=1):
            footer = (
                f"BT /F1 8 Tf 0.45 0.48 0.53 rg {_MARGIN_X} 26 Td "
                f"(Agent Evaluation Platform V1  |  Page {idx} of {total_pages}) Tj ET"
            )
            stream_data = "\n".join([*cmds, footer]).encode("latin-1", errors="replace")
            content_id = next_obj_id
            page_id = next_obj_id + 1
            next_obj_id += 2
            page_obj_ids.append(page_id)
            page_entries.append((content_id, stream_data))

        kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
        objects.append(f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>".encode("ascii"))
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

        for idx, (content_id, stream_data) in enumerate(page_entries):
            page_id = page_obj_ids[idx]
            content_obj = (
                f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
                + stream_data
                + b"\nendstream"
            )
            page_obj = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_PAGE_WIDTH} {_PAGE_HEIGHT}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
            objects.append(content_obj)
            objects.append(page_obj)

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: List[int] = [0]
        for obj_num, obj_body in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
            out.extend(obj_body)
            out.extend(b"\nendobj\n")

        xref_offset = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

        out.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
        )
        return bytes(out)


def generate_pdf_report(result: EvaluationRunResult, output_path: Union[str, Path]) -> Path:
    """Generate a PDF report containing Summary, Metric Breakdown, and Scenario View."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pdf = _SimplePDFBuilder()
    pdf.add_heading("Agent Evaluation Platform V1 - Report", size=16, space_after=4)
    pdf.add_rule(space_after=10)

    # Evaluation Summary
    pdf.add_heading("Evaluation Summary", size=13, space_after=4)
    pdf.add_paragraph(
        f"Run ID: {result.run_id}\n"
        f"Timestamp: {result.timestamp}\n"
        f"Agent Endpoint: {result.agent_endpoint}\n"
        f"Overall Score: {result.overall_score:.2f} / 100.0 (Pass Threshold: {result.pass_threshold:.1f})\n"
        f"Scenarios: {result.total_scenarios} total | {result.passed_scenarios} passed | {result.failed_scenarios} failed",
        size=10,
        space_after=8,
    )

    # Metric Breakdown
    pdf.add_heading("Metric Breakdown", size=13, space_after=6)
    pdf.add_table_row(
        [("Metric", 230.0), ("Identifier", 190.0), ("Average Score", 100.0)],
        header=True,
    )
    for key, avg in result.metric_breakdown.items():
        pdf.add_table_row(
            [(metric_display_name(key), 230.0), (key, 190.0), (f"{avg:.2f}", 100.0)]
        )
    pdf.y -= 12

    # Scenario View
    pdf.add_heading("Scenario View", size=13, space_after=6)
    for sc in result.scenarios:
        status = "PASS" if sc.passed else "FAIL"
        color = (0.09, 0.40, 0.20) if sc.passed else (0.60, 0.11, 0.11)
        pdf.add_paragraph(
            f"{sc.scenario_id}  [{status}]  Overall Score: {sc.overall_score:.2f}  (alert_id: {sc.alert_id})",
            size=11,
            bold=True,
            color=color,
            space_after=2,
        )
        pdf.add_paragraph(
            f"Expected Root Cause: {sc.expected_output.root_cause}\n"
            f"Actual Root Cause:   {sc.agent_response.root_cause or '<empty>'}\n"
            f"Expected Tools: {', '.join(sc.expected_output.tools) or 'None'} | "
            f"Actual Tools: {', '.join(sc.agent_response.tool_names) or 'None'}",
            size=9,
            indent=8,
            space_after=2,
        )
        for m_name, m_score in sc.metric_scores.items():
            m_status = "PASS" if m_score.passed else "FAIL"
            pdf.add_paragraph(
                f"- {metric_display_name(m_name)}: {m_score.score:.2f} [{m_status}] - {m_score.explanation}",
                size=9,
                indent=12,
                space_after=1,
            )
        pdf.y -= 6

    path.write_bytes(pdf.build_bytes())
    return path
