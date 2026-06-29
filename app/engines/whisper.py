"""WhisperEngine — a concrete ``Engine`` over a Hugging Face ASR pipeline (spec §5).

This module is the ONLY place ``torch`` / ``transformers`` are imported for the live
service (the dependency-discipline rule from ``base.py``). The two deployed roles —
fast and accurate — differ ONLY by model id, so one class covers both.

Word timings come from the pipeline's ``return_timestamps="word"``. Not every model
ships the generation config needed for timestamps (e.g. ``whisper-small-uz`` lacks the
``no_timestamps_token_id`` / alignment heads); when that is the case the engine degrades
once to text-only and returns ``words=[]``, which the §5 contract explicitly permits.
"""

from __future__ import annotations

import logging
import time
from typing import Any, cast

from app.engines.base import AudioInput, RecognizedWord, Transcript

log = logging.getLogger("engines")


class WhisperEngine:
    """A Whisper-architecture ASR model loaded via the HF pipeline.

    ``__init__`` loads the weights — it is the slow, fail-prone step, so the caller
    decides *when* to pay it (fast engine at startup warmup; accurate lazily on first
    use, per spec §7.2). Construction failing IS the fail-fast signal (§7.5).
    """

    def __init__(self, *, role: str, model_id: str) -> None:
        # Local imports: torch/transformers stay out of any path that only needs the
        # seam (the stub engine, the schemas, the tests).
        import torch
        from transformers import pipeline

        self.name = f"{role}:{model_id.split('/')[-1]}"
        self._model_id = model_id
        device = 0 if torch.cuda.is_available() else -1
        # No chunk_length_s: Whisper's native window is 30s and v1 caps uploads at 30s
        # (§7.1), so the whole clip is one window — chunking would only add the
        # "experimental with seq2seq" caveat for no benefit.
        self._pipe = pipeline(
            task="automatic-speech-recognition",
            model=model_id,
            device=device,
        )
        # Word timings are attempted, then disabled for this engine's lifetime the first
        # time the model proves it cannot emit them (see _infer).
        self._timestamps: str | bool = "word"

    def transcribe(self, audio: AudioInput) -> Transcript:
        audio_ms = int(len(audio.samples) / audio.sample_rate * 1000) if audio.sample_rate else 0
        start = time.perf_counter()
        result = self._infer(audio.samples, audio.sample_rate)
        inference_ms = int((time.perf_counter() - start) * 1000)
        return Transcript(
            text=(result.get("text") or "").strip(),
            words=_extract_words(result.get("chunks") or []),
            engine=self.name,
            audio_ms=audio_ms,
            inference_ms=inference_ms,
        )

    def _infer(self, samples: Any, sample_rate: int) -> dict[str, Any]:
        """Run the pipeline, degrading to text-only if the model rejects timestamps.

        The HF ASR pipeline MUTATES its input dict (pops ``raw``/``sampling_rate``), so a
        fresh dict is built per call — never reuse one across the fallback retry. A single
        (non-batched) input yields a single dict, not a list — hence the cast.
        """
        if self._timestamps:
            try:
                return cast(
                    "dict[str, Any]",
                    self._pipe(
                        {"raw": samples, "sampling_rate": sample_rate},
                        return_timestamps=self._timestamps,
                    ),
                )
            except ValueError as exc:
                if "timestamp" not in str(exc).lower():
                    raise
                log.warning(
                    "engine %s cannot emit word timings (%s); falling back to text-only",
                    self.name,
                    type(exc).__name__,
                )
                self._timestamps = False
        return cast("dict[str, Any]", self._pipe({"raw": samples, "sampling_rate": sample_rate}))


def _extract_words(chunks: list[dict[str, Any]]) -> list[RecognizedWord]:
    """Map HF pipeline word chunks → ``RecognizedWord`` (seconds → integer ms)."""
    words: list[RecognizedWord] = []
    for chunk in chunks:
        timestamp = chunk.get("timestamp")
        if not isinstance(timestamp, tuple) or len(timestamp) != 2:
            continue
        start_s, end_s = timestamp
        if start_s is None or end_s is None:
            continue
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        words.append(
            RecognizedWord(
                word=text,
                start_ms=int(start_s * 1000),
                end_ms=int(end_s * 1000),
            )
        )
    return words
