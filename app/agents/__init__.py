"""Black-box agent adapters for Agent Evaluation Platform V1."""

from app.agents.base import BaseAgent
from app.agents.http_agent import HTTPAgent

__all__ = ["BaseAgent", "HTTPAgent"]
