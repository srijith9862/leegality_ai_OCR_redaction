"""FastAPI service for the text recognition engine."""

from .app import ApiSettings, create_app

__all__ = ["ApiSettings", "create_app"]
