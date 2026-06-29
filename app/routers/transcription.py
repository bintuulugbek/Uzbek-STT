"""POST /api/transcribe — the HTTP layer only (spec §6). No inference logic here.

The router parses the multipart upload, hands the bytes to the service, and maps the
resulting ``Transcript`` value object to the response schema. The service call is sync
and CPU-bound, so it is offloaded with ``run_in_threadpool`` to keep the event loop free.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.engines.base import Transcript
from app.schemas.transcription import TranscriptionResponse, WordTiming

router = APIRouter(prefix="/api", tags=["transcription"])


@router.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe(
    request: Request,
    audio: Annotated[UploadFile, File(description="Audio file (wav/mp3/m4a/ogg).")],
    engine: Annotated[Literal["fast", "accurate"], Form()] = "fast",
) -> TranscriptionResponse:
    data = await audio.read()
    service = request.app.state.transcription
    transcript: Transcript = await run_in_threadpool(service.transcribe, data, role=engine)
    return _to_response(transcript)


def _to_response(transcript: Transcript) -> TranscriptionResponse:
    return TranscriptionResponse(
        text=transcript.text,
        engine=transcript.engine,
        audio_ms=transcript.audio_ms,
        inference_ms=transcript.inference_ms,
        words=[
            WordTiming(word=w.word, start_ms=w.start_ms, end_ms=w.end_ms) for w in transcript.words
        ],
    )
