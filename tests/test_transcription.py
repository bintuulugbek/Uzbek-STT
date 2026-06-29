"""M2 contract tests: the /api/transcribe HTTP path and the §7.1 input guards.

These run WITHOUT torch or ffmpeg:
  • the router path uses a fake service (real engine/ffmpeg are covered by the
    end-to-end smoke test once `.[ml]` + ffmpeg are installed);
  • the size/empty guards are unit-tested on ``decode_audio`` directly — they fire
    before ffmpeg is ever invoked, so no binary is needed.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.audio import decode_audio
from app.core.errors import PayloadTooLargeError, UnsupportedAudioError
from app.core.settings import Settings
from app.engines.base import RecognizedWord, Transcript
from app.main import app


class _FakeService:
    """Stands in for TranscriptionService — no decode, no model."""

    def transcribe(self, data: bytes, *, role: str = "fast") -> Transcript:
        assert isinstance(data, bytes)
        return Transcript(
            text="salom dunyo",
            words=[RecognizedWord(word="salom", start_ms=0, end_ms=500)],
            engine=f"{role}:fake",
            audio_ms=1000,
            inference_ms=7,
        )


def test_transcribe_returns_contract_shape() -> None:
    app.state.transcription = _FakeService()
    client = TestClient(app)

    resp = client.post(
        "/api/transcribe",
        files={"audio": ("clip.wav", b"RIFFfakewavdata", "audio/wav")},
        data={"engine": "fast"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "salom dunyo"
    assert body["engine"] == "fast:fake"
    assert body["audio_ms"] == 1000
    assert body["words"] == [{"word": "salom", "start_ms": 0, "end_ms": 500}]
    assert resp.headers["x-request-id"]  # middleware is in the path


def test_transcribe_rejects_unknown_engine() -> None:
    app.state.transcription = _FakeService()
    client = TestClient(app)

    resp = client.post(
        "/api/transcribe",
        files={"audio": ("clip.wav", b"data", "audio/wav")},
        data={"engine": "turbo"},  # not in {fast, accurate}
    )

    assert resp.status_code == 422
    assert resp.json()["type"] == "urn:uzbekstt:error:validation"


def test_oversized_upload_is_413_before_decode() -> None:
    settings = Settings(max_upload_bytes=8)
    with pytest.raises(PayloadTooLargeError) as exc:
        decode_audio(b"x" * 9, settings=settings)
    assert exc.value.status_code == 413


def test_empty_upload_is_unsupported() -> None:
    with pytest.raises(UnsupportedAudioError) as exc:
        decode_audio(b"", settings=Settings())
    assert exc.value.status_code == 422
