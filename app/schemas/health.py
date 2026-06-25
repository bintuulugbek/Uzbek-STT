"""Health endpoint schema (the HTTP-boundary contract)."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    ready: bool
    engines_loaded: list[str]
    version: str
