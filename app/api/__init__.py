"""FastAPI API package."""

from app.api.routes import PlatformContainer, create_app

__all__ = ["PlatformContainer", "create_app"]
