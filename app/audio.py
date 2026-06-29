"""Audio decode + input guards (spec §7.1).

The decode path is the ffmpeg BINARY (a hard, non-pip deploy dependency installed in
the Dockerfile, §10): ``librosa``/``soundfile`` alone cannot reliably decode m4a/ogg.
ffmpeg decodes *and* resamples to the model requirement — 16 kHz mono float32 — in one
pass, reading the upload from stdin and writing raw samples to stdout (no temp files).

Two distinct caps, two distinct errors — never conflated (spec §7.1, error table §6):
  • byte-size cap -> 413 ``PayloadTooLargeError``, checked BEFORE decode (cheap).
  • duration cap  -> 400 ``AudioTooLongError``,    checked AFTER decode (needs samples).
"""

from __future__ import annotations

import subprocess

import numpy as np

from app.core.errors import (
    AudioTooLongError,
    PayloadTooLargeError,
    UnsupportedAudioError,
)
from app.core.settings import Settings
from app.engines.base import AudioInput

TARGET_SAMPLE_RATE = 16_000


def decode_audio(data: bytes, *, settings: Settings) -> AudioInput:
    """Decode raw upload bytes to 16 kHz mono float32, enforcing the §7.1 caps."""
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(size_bytes=len(data), limit_bytes=settings.max_upload_bytes)
    if not data:
        raise UnsupportedAudioError(detail="The uploaded file is empty.")

    samples = _ffmpeg_decode(data)
    if samples.size == 0:
        raise UnsupportedAudioError(detail="No decodable audio found in the upload.")

    seconds = samples.shape[0] / TARGET_SAMPLE_RATE
    if seconds > settings.max_audio_seconds:
        raise AudioTooLongError(seconds=seconds, limit=settings.max_audio_seconds)

    return AudioInput(samples=samples, sample_rate=TARGET_SAMPLE_RATE)


def _ffmpeg_decode(data: bytes) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "1",
        "-i",
        "pipe:0",
        "-f",
        "f32le",  # raw 32-bit float little-endian
        "-ac",
        "1",  # mono
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-loglevel",
        "error",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, input=data, capture_output=True, check=True)
    except FileNotFoundError as exc:
        # The binary is absent — a deploy misconfiguration, not a bad upload. Surface
        # it as a 500-class RuntimeError, not a client 4xx.
        raise RuntimeError(
            "ffmpeg binary not found on PATH; the Dockerfile must install it (spec §10)."
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = (
            exc.stderr.decode("utf-8", "replace").strip() or "ffmpeg could not decode the audio."
        )
        raise UnsupportedAudioError(detail=detail) from exc

    # frombuffer returns a read-only view over the subprocess bytes; copy so downstream
    # consumers (the HF pipeline) get a writable array.
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
