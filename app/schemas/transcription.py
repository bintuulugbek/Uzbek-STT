"""Transcription endpoint schemas — the HTTP-boundary contract (spec §6).

All times are integer MILLISECONDS, matching the engine seam (``engines/base.py``).
``words`` may be empty — a valid result for engines that emit no per-word timing (§5).
"""

from __future__ import annotations

from pydantic import BaseModel


class WordTiming(BaseModel):
    word: str
    start_ms: int
    end_ms: int


class TranscriptionResponse(BaseModel):
    text: str
    engine: str
    audio_ms: int
    inference_ms: int
    words: list[WordTiming]
