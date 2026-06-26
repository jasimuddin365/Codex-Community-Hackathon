"""Shared dataclass types used across the service layer.

This module exists specifically to break circular imports between
``app.services.investigator`` and ``app.services.classifier`` (and any
future cross-service types). It must depend on *nothing* inside
``app.services``; both ``investigator`` and ``classifier`` are allowed
(and expected) to import from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExtractedEntities:
    """Structured entities lifted from the complaint text.

    Produced by :func:`app.services.investigator._extract_entities`
    and consumed by the classifier, evidence engine, and severity
    scorer. Living in a neutral module lets those collaborators share
    the type without forming a circular import.
    """

    amount: float | None = None
    phone: str | None = None
    merchant: str | None = None
    transaction_type: str | None = None
    keywords: tuple[str, ...] = field(default_factory=tuple)
    complaint_normalized: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "amount": self.amount,
            "phone": self.phone,
            "merchant": self.merchant,
            "transaction_type": self.transaction_type,
            "keywords": list(self.keywords),
            "complaint_normalized": self.complaint_normalized,
        }


__all__ = ["ExtractedEntities"]
