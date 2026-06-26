"""Pydantic v2 schemas for QueueStorm Investigator.

Two sub-modules:

* :mod:`app.models.request`  — input schemas (``AnalyzeTicketRequest``).
* :mod:`app.models.response` — output schemas (``AnalyzeTicketResponse`` and
  all enums used in the API contract).

This ``__init__`` re-exports the public surface so callers can write::

    from app.models import AnalyzeTicketRequest, AnalyzeTicketResponse
"""

from __future__ import annotations

from app.models.request import (
    AnalyzeTicketRequest,
    Transaction,
)
from app.models.response import (
    AnalyzeTicketResponse,
    CaseType,
    Department,
    EvidenceVerdict,
    ReasonCode,
    Severity,
)

__all__: list[str] = [
    # Requests
    "AnalyzeTicketRequest",
    "Transaction",
    # Responses
    "AnalyzeTicketResponse",
    # Enums
    "CaseType",
    "Department",
    "EvidenceVerdict",
    "ReasonCode",
    "Severity",
]