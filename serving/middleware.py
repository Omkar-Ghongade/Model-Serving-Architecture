from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from metrics.prometheus import metrics

logger = logging.getLogger(__name__)


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.time()
        response = await call_next(request)
        elapsed_ms = (time.time() - start) * 1000

        metrics.record_latency(
            "http_request_duration_ms",
            elapsed_ms,
            labels={
                "method": request.method,
                "path": request.url.path,
                "status": str(response.status_code),
            },
        )
        metrics.increment(
            "http_requests_total",
            labels={
                "method": request.method,
                "path": request.url.path,
                "status": str(response.status_code),
            },
        )

        response.headers["X-Processing-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.time()
        response = await call_next(request)
        elapsed_ms = (time.time() - start) * 1000

        logger.info(
            "%s %s -> %d (%.2fms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response
