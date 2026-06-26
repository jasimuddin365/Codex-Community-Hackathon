"""Health-check router.

Exposes a single ``GET /health`` endpoint that returns the trivial payload::

    {"status": "ok"}

The endpoint is intentionally cheap — no I/O, no external calls. It is wired
into the Docker ``HEALTHCHECK`` directive and used by load balancers for
liveness/readiness probes.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from app import __version__

# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
router: APIRouter = APIRouter(
    tags=["health"],
    responses={
        status.HTTP_200_OK: {"description": "Service is healthy."},
    },
)


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    """Schema for the ``/health`` response payload.

    Attributes:
        status: Always ``"ok"`` when the service is responsive.
        version: The application version reported via ``app.__version__``.
        service: The application name reported via ``app.__app_name__``.
    """

    status: str = Field(
        default="ok",
        description="Service health indicator. Always 'ok' when responsive.",
        examples=["ok"],
    )
    version: str = Field(
        default=__version__,
        description="SemVer application version.",
        examples=[__version__],
    )
    service: str = Field(
        default="QueueStorm Investigator",
        description="Human-readable service name.",
    )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness / readiness probe",
    description=(
        "Lightweight health check. Returns `{\"status\": \"ok\"}` with the "
        "current service version. Does not perform any I/O."
    ),
)
async def health() -> dict[str, Any]:
    """Return the service health payload.

    Returns:
        dict[str, Any]: ``{"status": "ok", "version": "...", "service": "..."}``
    """
    return HealthResponse().model_dump()


__all__: list[str] = ["router", "HealthResponse"]
