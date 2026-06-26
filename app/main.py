"""FastAPI application entrypoint for QueueStorm Investigator.

This module wires together:

* Structured JSON logging (via :mod:`app.utils.helpers`).
* Global exception handlers — never leak stack traces to clients.
* Request-ID + execution-time middleware.
* CORS middleware (configurable, secure-by-default).
* The :mod:`app.routers.health` and :mod:`app.routers.analyze` routers.

Run locally with:

    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __app_name__, __version__
from app.routers import analyze as analyze_router
from app.routers import health as health_router
from app.utils.helpers import configure_logging, get_logger

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
configure_logging()
logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — replaces deprecated ``on_event("startup"/"shutdown")`` handlers
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup / shutdown hooks.

    * Logs a single line on startup with name + version.
    * Performs a graceful shutdown log on exit.
    """
    logger.info(
        "application.startup",
        extra={"extra_data": {"app": __app_name__, "version": __version__}},
    )
    yield
    logger.info(
        "application.shutdown",
        extra={"extra_data": {"app": __app_name__, "version": __version__}},
    )


# ---------------------------------------------------------------------------
# FastAPI app instance
# ---------------------------------------------------------------------------
app: FastAPI = FastAPI(
    title=__app_name__,
    version=__version__,
    description=(
        "AI / API SupportOps Copilot for Digital Finance. "
        "Investigates customer complaints by combining complaint text with "
        "transaction history, classifies the case, scores severity, routes to "
        "the right department, and drafts a safe customer reply."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
    # Default response model extras — disables the default 422 page on errors.
    responses={
        status.HTTP_400_BAD_REQUEST: {"description": "Malformed JSON payload"},
        status.HTTP_422_UNPROCESSABLE_ENTITY: {
            "description": "Semantic validation error",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected internal error",
        },
    },
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------
# Secure-by-default CORS — tighten ``allow_origins`` in production via env.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # noqa: S104 — override in production
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Execution-Time-Ms"],
    max_age=600,
)


@app.middleware("http")
async def request_context_middleware(
    request: Request, call_next: Any
) -> Any:
    """Attach a request_id and measure execution time for every request.

    * Generates / propagates ``X-Request-ID``.
    * Times the full request and logs method, path, status, duration.
    * Echoes both headers back to the client for traceability.
    """
    request_id: str = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = request_id

    start: float = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # pragma: no cover — defensive; handler catches first
        # Last-resort safety net. The exception handlers below should normally
        # produce the response, so this path is rarely hit.
        logger.exception(
            "request.unhandled_exception",
            extra={
                "extra_data": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                }
            },
        )
        response = JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_error",
                "message": "An unexpected error occurred.",
                "request_id": request_id,
            },
        )

    duration_ms: float = (time.perf_counter() - start) * 1000.0
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Execution-Time-Ms"] = f"{duration_ms:.2f}"

    logger.info(
        "request.completed",
        extra={
            "extra_data": {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(duration_ms, 2),
            }
        },
    )
    return response


# ---------------------------------------------------------------------------
# Exception handlers — never expose stack traces
# ---------------------------------------------------------------------------
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Translate HTTPException into a uniform JSON envelope."""
    request_id: str = getattr(request.state, "request_id", uuid.uuid4().hex)
    logger.warning(
        "request.http_exception",
        extra={
            "extra_data": {
                "request_id": request_id,
                "status_code": exc.status_code,
                "detail": str(exc.detail),
            }
        },
    )
    error_code: str = "http_error"
    if exc.status_code == status.HTTP_400_BAD_REQUEST:
        error_code = "bad_request"
    elif exc.status_code == status.HTTP_404_NOT_FOUND:
        error_code = "not_found"
    elif exc.status_code == status.HTTP_405_METHOD_NOT_ALLOWED:
        error_code = "method_not_allowed"

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": error_code,
            "message": exc.detail if isinstance(exc.detail, str) else "HTTP error.",
            "request_id": request_id,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """422 — Semantic validation errors from Pydantic.

    Returns a structured envelope; never includes raw Python tracebacks.
    """
    request_id: str = getattr(request.state, "request_id", uuid.uuid4().hex)
    logger.warning(
        "request.validation_error",
        extra={
            "extra_data": {
                "request_id": request_id,
                "errors": exc.errors(),
            }
        },
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "validation_error",
            "message": "Request payload failed semantic validation.",
            "details": exc.errors(),
            "request_id": request_id,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """500 — Catch-all for unexpected errors.

    Logs the full traceback server-side but returns only a safe envelope
    to the client.
    """
    request_id: str = getattr(request.state, "request_id", uuid.uuid4().hex)
    logger.exception(
        "request.unhandled_exception",
        extra={
            "extra_data": {
                "request_id": request_id,
                "path": request.url.path,
                "error_type": exc.__class__.__name__,
            }
        },
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_error",
            "message": "An unexpected error occurred.",
            "request_id": request_id,
        },
    )


# ---------------------------------------------------------------------------
# Router registration
# ---------------------------------------------------------------------------
app.include_router(health_router.router)
app.include_router(analyze_router.router)


# ---------------------------------------------------------------------------
# Root — tiny landing payload (handy for uptime probes)
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    """Return basic service metadata at the root URL."""
    return {
        "service": __app_name__,
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
    }


__all__: list[str] = ["app"]
