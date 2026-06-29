"""Cross-cutting middleware: request ID + access log.

Mirrors studio-qiroat's ``RequestContextMiddleware``. Every request is given a
stable request id — honoured from an inbound ``x-request-id`` header if present,
otherwise freshly minted — the request is timed, one access line is logged, and
the id is echoed back on the response so a caller can correlate client- and
server-side logs.

The §7.3 rate limiter (slowapi) joins this file in M3; for now it owns only the
request-id + access-log concern.

NOTE (deliberate, not an oversight): the mentor binds ``request_id`` into a
``structlog`` context so it rides on every log line in the request. We are on
stdlib ``logging`` here, so the id is logged on the single access line only.
Adopting structlog is a tracked upgrade, not a silent one.
"""

from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

_REQUEST_ID_HEADER = "x-request-id"
log = logging.getLogger("http")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request id, times the request, logs one access line."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get(_REQUEST_ID_HEADER) or uuid.uuid4().hex
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            log.info(
                "request method=%s path=%s duration_ms=%s request_id=%s",
                request.method,
                request.url.path,
                duration_ms,
                request_id,
            )
        response.headers[_REQUEST_ID_HEADER] = request_id
        return response
