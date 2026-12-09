"""ASGI entrypoint for the Agent Evaluation Platform (FastAPI + single asyncio.Queue worker)."""

from __future__ import annotations

import uvicorn

from app.api.routes import create_app

app = create_app()


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
