"""Factory for ``Engine`` — the single place models are constructed (spec §5).

Mirrors studio-qiroat's ``build_alignment_provider`` (``alignment/factory.py``): the
impl is selected by role, with a LAZY import of the heavy concrete engine so the stub
path (tests / dev) never pulls ``torch`` or ``transformers``.

Roles map to model ids on ``Settings`` (single-source config, §7.6) — never hardcoded
here. ``"stub"`` exists for tests; ``"fast"`` / ``"accurate"`` are the deployed engines.
"""

from __future__ import annotations

import logging

from app.core.settings import Settings
from app.engines.base import Engine, StubEngine

log = logging.getLogger("engines")


def build_engine(settings: Settings, role: str) -> Engine:
    if role == "stub":
        log.info("engine.build role=stub")
        return StubEngine()

    model_id = {
        "fast": settings.fast_model_id,
        "accurate": settings.accurate_model_id,
    }.get(role)
    if model_id is None:
        raise RuntimeError(f"Unknown engine role: {role!r} (expected fast|accurate|stub)")

    # Lazy import so selecting the stub never imports the ML stack.
    from app.engines.whisper import WhisperEngine

    log.info("engine.build role=%s model_id=%s", role, model_id)
    return WhisperEngine(role=role, model_id=model_id)
