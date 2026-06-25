"""Structured errors as RFC 9457 ``application/problem+json``.

Domain code raises an ``AppError`` (or a subclass) with a stable ``type`` URI;
the registered handlers turn it into a problem+json body. Routers stay free of
ad-hoc ``HTTPException`` shapes, so every error the API emits looks the same.

Two correctness rules (see features/uzbek-stt.md §6):
1. Every body is serialized through ``jsonable_encoder`` — validation errors carry
   non-JSON-native objects that a raw ``JSONResponse`` cannot encode.
2. Per-error extras live under a nested ``params`` envelope, never merged at the
   top level where they could shadow a reserved member.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

PROBLEM_CONTENT_TYPE = "application/problem+json"
_TYPE_PREFIX = "urn:uzbekstt:error"
_RESERVED = {"type", "title", "status", "detail", "instance"}


class AppError(Exception):
    """A domain error carrying its HTTP status and a stable type URI."""

    def __init__(
        self,
        *,
        status_code: int,
        type_: str,
        title: str,
        detail: str | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail or title)
        self.status_code = status_code
        self.type_ = type_
        self.title = title
        self.detail = detail
        self.params = params or {}
        self.headers = headers or {}


class UnsupportedAudioError(AppError):
    def __init__(self, *, detail: str) -> None:
        super().__init__(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            type_=f"{_TYPE_PREFIX}:unsupported-audio",
            title="Unsupported or unreadable audio",
            detail=detail,
        )


class PayloadTooLargeError(AppError):
    def __init__(self, *, size_bytes: int, limit_bytes: int) -> None:
        super().__init__(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            type_=f"{_TYPE_PREFIX}:payload-too-large",
            title="Upload exceeds the size cap",
            detail=f"Upload is {size_bytes} bytes; the limit is {limit_bytes} bytes.",
            params={"size_bytes": size_bytes, "limit_bytes": limit_bytes},
        )


class AudioTooLongError(AppError):
    def __init__(self, *, seconds: float, limit: float) -> None:
        super().__init__(
            status_code=status.HTTP_400_BAD_REQUEST,
            type_=f"{_TYPE_PREFIX}:audio-too-long",
            title="Audio exceeds the duration cap",
            detail=f"Clip is {seconds:.1f}s; the limit is {limit:.0f}s.",
            params={"seconds": seconds, "limit": limit},
        )


class RateLimitedError(AppError):
    def __init__(self, *, retry_after: int) -> None:
        super().__init__(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            type_=f"{_TYPE_PREFIX}:rate-limited",
            title="Too many requests",
            detail="Rate limit exceeded; retry after a short wait.",
            params={"retry_after": retry_after},
            headers={"Retry-After": str(retry_after)},
        )


class EngineNotReadyError(AppError):
    def __init__(self, *, engine: str) -> None:
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            type_=f"{_TYPE_PREFIX}:engine-not-ready",
            title="Engine is still loading",
            detail=f"Engine '{engine}' is not ready yet; retry shortly.",
            params={"engine": engine},
        )


def _problem(
    *,
    request: Request,
    status_code: int,
    type_: str,
    title: str,
    detail: str | None,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "type": type_,
        "title": title,
        "status": status_code,
        "instance": str(request.url.path),
    }
    if detail:
        body["detail"] = detail
    if params:
        # Nested envelope — never shadow a reserved member.
        body["params"] = {k: v for k, v in params.items() if k not in _RESERVED}
    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder(body),
        media_type=PROBLEM_CONTENT_TYPE,
        headers=headers or None,
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        return _problem(
            request=request,
            status_code=exc.status_code,
            type_=exc.type_,
            title=exc.title,
            detail=exc.detail,
            params=exc.params,
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        title = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        return _problem(
            request=request,
            status_code=exc.status_code,
            type_=f"{_TYPE_PREFIX}:http-{exc.status_code}",
            title=title,
            detail=None,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _problem(
            request=request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            type_=f"{_TYPE_PREFIX}:validation",
            title="Validation error",
            detail="One or more fields did not validate.",
            params={"errors": exc.errors()},
        )
