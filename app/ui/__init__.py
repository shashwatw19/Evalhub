"""Web UI HTML page module."""

from pathlib import Path

HTML_PAGE = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
