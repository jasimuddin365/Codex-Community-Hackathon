"""``POST /analyze-ticket`` router.

Thin transport layer:

1. Validates the incoming JSON against :class:`AnalyzeTicketRequest`.
2. Delegates the 13-step investigation pipeline to
   :func:`app.services.investigator.investigate`.
3. Returns :class:`AnalyzeTicketResponse` on success.

Any exception is funneled into the global handlers registered in
:mod:`app.main` so that stack traces are never exposed to the client.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Path, Request, status
from fastapi.responses import JSONResponse

from app.models.request import AnalyzeTicketRequest
from app.models.response import AnalyzeTicketResponse
from app.services.investigator import Investigator, build_investigator
from app.utils.helpers import get_logger

# ---------------------------------------------------------------------------
# Router & logger
# ---------------------------------------------------------------------------
router: APIRouter = APIRouter(
    tags=["analysis"],
    responses={
        status.HTTP_200_OK: {"description": "Investigation completed."},
        status.HTTP_400_BAD_REQUEST: {"description": "Malformed JSON payload."},
        status.HTTP_422_UNPROCESSABLE_ENTITY: {
            "description": "Semantic validation error."
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": "Unexpected internal error."
        },
    },
)
logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Dependency — builds a singleton Investigator (FastAPI caches it per-app)
# ---------------------------------------------------------------------------
def get_investigator() -> Investigator:
    """FastAPI dependency that yields a configured :class:`Investigator`.

    The :func:`app.services.investigator.build_investigator` factory reads
    environment variables (OpenAI key, thresholds, etc.) once at app startup
    and reuses the same instance across requests.

    Returns:
        Investigator: a ready-to-use pipeline orchestrator.
    """
    return build_investigator()


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@router.post(
    "/analyze-ticket",
    response_model=AnalyzeTicketResponse,
    status_code=status.HTTP_200_OK,
    summary="Investigate a support ticket",
    description=(
        "Accepts a customer complaint + transaction history, runs the "
        "13-step investigation pipeline, and returns a structured verdict: "
        "case type, severity, department, agent summary, recommended next "
        "action, a safe customer reply, and a confidence score."
    ),
)
async def analyze_ticket(
    payload: AnalyzeTicketRequest,
    request: Request,
    investigator: Investigator = Depends(get_investigator),
) -> AnalyzeTicketResponse:
    """Run the investigation pipeline.

    Args:
        payload: Validated request body (see :class:`AnalyzeTicketRequest`).
        request: The underlying Starlette/FastAPI request (used for logs).
        investigator: DI-injected orchestrator (see :func:`get_investigator`).

    Returns:
        AnalyzeTicketResponse: the verdict envelope defined in
        :mod:`app.models.response`.

    Raises:
        Any unexpected exception is propagated to the global handler in
        :mod:`app.main`, which returns a safe 500 envelope.
    """
    request_id: str = getattr(request.state, "request_id", "-")
    logger.info(
        "analyze_ticket.received",
        extra={
            "extra_data": {
                "request_id": request_id,
                "ticket_id": payload.ticket_id,
                "language": payload.language,
                "channel": payload.channel,
                "txn_count": len(payload.transaction_history),
            }
        },
    )

    result: AnalyzeTicketResponse = investigator.investigate(payload)

    logger.info(
        "analyze_ticket.completed",
        extra={
            "extra_data": {
                "request_id": request_id,
                "ticket_id": result.ticket_id,
                "case_type": result.case_type,
                "severity": result.severity,
                "department": result.department,
                "confidence": result.confidence,
                "human_review_required": result.human_review_required,
            }
        },
    )
    return result


# ---------------------------------------------------------------------------
# Convenience path-param alias — useful for chatops integrations:
#     POST /analyze-ticket/{ticket_id}
# ---------------------------------------------------------------------------
@router.post(
    "/analyze-ticket/{ticket_id}",
    response_model=AnalyzeTicketResponse,
    status_code=status.HTTP_200_OK,
    summary="Investigate a support ticket (path-param variant)",
    description=(
        "Alternative entry-point for clients that prefer to pass the ticket "
        "id in the URL. The body's ``ticket_id`` (if provided) must match."
    ),
    include_in_schema=False,  # Keep the primary endpoint clean in /docs
)
async def analyze_ticket_by_path(
    ticket_id: str = Path(..., min_length=1, max_length=128),
    payload: AnalyzeTicketRequest = ...,  # type: ignore[assignment]
    request: Request = ...,  # type: ignore[assignment]
    investigator: Investigator = Depends(get_investigator),
) -> Any:
    """Same as :func:`analyze_ticket`, but takes ``ticket_id`` from the URL.

    If the body also contains a ``ticket_id``, it must match the path value
    or a 422 is returned by FastAPI's validation layer.
    """
    if payload.ticket_id and payload.ticket_id != ticket_id:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "validation_error",
                "message": (
                    "Path ticket_id does not match body.ticket_id."
                ),
                "request_id": getattr(request.state, "request_id", "-"),
            },
        )
    # Reuse the canonical handler.
    object.__setattr__(payload, "ticket_id", ticket_id)
    return await analyze_ticket(payload, request, investigator)


__all__: list[str] = ["router", "get_investigator"]
