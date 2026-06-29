"""The engine seam — the project's architectural keystone (spec §5).

Both the live API and the offline benchmark depend on the ``Engine`` *abstraction*,
never on a concrete model. ML libraries (``torch`` / ``transformers``) are imported
ONLY inside concrete engine modules (e.g. ``app/engines/whisper.py``) — never in this
file and never in any layer above it (services / routers). This mirrors
studio-qiroat's "never import the SDK outside its provider module" rule.

UNIT CONVENTION: every time value is an integer MILLISECOND, at this seam and in the
public API JSON (spec §5 / §6). No seconds anywhere, no per-field ambiguity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, slots=True)
class AudioInput:
    """Decoded audio handed to an engine.

    Produced by ``app/audio.py`` (decode + resample to 16 kHz mono, spec §7.1), so
    engines never touch ffmpeg or container formats — they receive ready float32
    samples. ``sample_rate`` is carried rather than assumed, so an engine can assert
    the model's requirement instead of trusting a distant global constant.
    """

    samples: np.ndarray  # float32, mono
    sample_rate: int


@dataclass(frozen=True, slots=True)
class RecognizedWord:
    word: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    words: list[RecognizedWord]  # MAY be empty — see spec §5 "Word timings"
    engine: str  # e.g. "fast:whisper-small-uz"
    audio_ms: int  # decoded audio duration; the engine owns this value
    inference_ms: int  # wall-clock spent inside transcribe()


@runtime_checkable
class Engine(Protocol):
    """A swappable speech-to-text model.

    ``transcribe`` is intentionally synchronous: inference is CPU-bound and blocking,
    so honesty at the seam beats a fake ``async``. The caller (service / router) is
    responsible for offloading it to a worker thread to keep the event loop free.
    """

    name: str

    def transcribe(self, audio: AudioInput) -> Transcript: ...


class StubEngine:
    """A torch-free engine returning a fixed transcript. For tests / dev.

    Mirrors studio-qiroat's ``StubAlignmentProvider``: lets the API, ``/health`` and
    contract tests run without loading 244M weights or importing ``transformers``.
    """

    name = "stub"

    def __init__(self, *, text: str = "", words: list[RecognizedWord] | None = None) -> None:
        self._text = text
        self._words = words or []

    def transcribe(self, audio: AudioInput) -> Transcript:
        audio_ms = int(len(audio.samples) / audio.sample_rate * 1000) if audio.sample_rate else 0
        return Transcript(
            text=self._text,
            words=list(self._words),
            engine=f"stub:{self.name}",
            audio_ms=audio_ms,
            inference_ms=0,
        )
