"""TranscriptionService — orchestrates decode -> engine -> Transcript (spec §3/§4).

The business-logic layer: it NEVER imports fastapi (the dependency rule). It owns engine
lifecycle — engines are built via the factory seam and cached, so the fast engine loads
once and the accurate engine loads lazily on first use, then stays resident (spec §7.2).

``transcribe`` is synchronous and CPU-bound (decode + inference); the router offloads it
to a worker thread to keep the event loop free.
"""

from __future__ import annotations

from app.audio import decode_audio
from app.core.settings import Settings
from app.engines.base import Engine, Transcript
from app.engines.factory import build_engine


class TranscriptionService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._engines: dict[str, Engine] = {}

    def warmup(self, role: str = "fast") -> None:
        """Build (and thereby load) an engine ahead of first request — for lifespan use."""
        self._engine(role)

    def loaded_roles(self) -> list[str]:
        """Roles whose weights are currently resident — powers honest /health readiness."""
        return sorted(self._engines)

    def transcribe(self, data: bytes, *, role: str = "fast") -> Transcript:
        audio = decode_audio(data, settings=self._settings)
        return self._engine(role).transcribe(audio)

    def _engine(self, role: str) -> Engine:
        engine = self._engines.get(role)
        if engine is None:
            engine = build_engine(self._settings, role)
            self._engines[role] = engine
        return engine
