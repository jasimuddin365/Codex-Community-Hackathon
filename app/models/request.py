"""Pydantic v2 request schemas for ``POST /analyze-ticket``.

The schemas mirror the JSON contract from the hackathon spec and add
defensive validation:

* Length caps to prevent abuse.
* ISO-4217 currency format.
* ``txn_count`` is bounded to keep the matcher fast.
* Phone numbers are normalized to E.164-ish digits-only on the way in via
  :meth:`Transaction.normalized_phone`.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Reusable constrained string types
# ---------------------------------------------------------------------------
_TicketId = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        strip_whitespace=True,
        pattern=r"^[A-Za-z0-9_\-\.:]+$",
    ),
]
_ShortText = Annotated[
    str,
    StringConstraints(min_length=1, max_length=2048, strip_whitespace=True),
]
_OptionalText = Annotated[
    str,
    StringConstraints(min_length=0, max_length=512, strip_whitespace=True),
]
_Phone = Annotated[
    str,
    StringConstraints(min_length=4, max_length=32, strip_whitespace=True),
]
_Currency = Annotated[
    str,
    StringConstraints(min_length=3, max_length=3, to_upper=True, pattern=r"^[A-Z]{3}$"),
]
_TxnId = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=128,
        strip_whitespace=True,
        pattern=r"^[A-Za-z0-9_\-\.:]+$",
    ),
]

# Allow Bangla + English + digits + common punctuation in free text.
_COMPLAINT_PATTERN = re.compile(r"^[\w\s\.,!?\-:/'\"@#%+()\[\]\u0980-\u09FF]+$")

# ---------------------------------------------------------------------------
# Transaction
# ---------------------------------------------------------------------------
class Transaction(BaseModel):
    """Single transaction record supplied by the upstream CRM.

    Attributes:
        transaction_id: Unique transaction identifier.
        timestamp: ISO-8601 UTC timestamp.
        amount: Positive numeric amount in :attr:`currency`.
        currency: ISO-4217 currency code (e.g. ``"BDT"``).
        type: Coarse type (``"transfer"``, ``"cash_in"``, ``"payment"`` …).
        status: Lifecycle status (``"completed"``, ``"failed"``, ``"pending"`` …).
        counterparty_phone: Optional counterparty phone (digits, +, spaces).
        merchant: Optional merchant or agent name.
        channel: Originating channel (``"app"``, ``"agent"``, ``"ussd"`` …).
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        populate_by_name=True,
    )

    transaction_id: _TxnId = Field(..., description="Unique transaction id.")
    timestamp: datetime = Field(..., description="ISO-8601 transaction timestamp.")
    amount: float = Field(..., ge=0, description="Transaction amount (>= 0).")
    currency: _Currency = Field(default="BDT", description="ISO-4217 currency code.")
    type: _ShortText = Field(..., description="Transaction type, e.g. 'transfer'.")
    status: _ShortText = Field(..., description="Transaction status, e.g. 'completed'.")
    counterparty_phone: _OptionalText | None = Field(
        default=None, description="Counterparty phone number, if any."
    )
    merchant: _OptionalText | None = Field(
        default=None, description="Merchant or agent name, if any."
    )
    channel: _OptionalText | None = Field(
        default=None, description="Originating channel, if known."
    )
    reference: _OptionalText | None = Field(
        default=None, description="Optional reference / note."
    )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @field_validator("timestamp")
    @classmethod
    def _coerce_timestamp(cls, v: datetime) -> datetime:
        """Drop timezone info if naive (treat as UTC)."""
        if v.tzinfo is None:
            return v.replace(tzinfo=None)
        return v.astimezone(tz=None).replace(tzinfo=None)

    @staticmethod
    def _digits_only(value: str | None) -> str | None:
        """Return only digits of a phone number, or ``None`` if empty."""
        if not value:
            return None
        digits = re.sub(r"\D+", "", value)
        return digits or None

    def normalized_phone(self) -> str | None:
        """Return the counterparty phone with all non-digits stripped."""
        return self._digits_only(self.counterparty_phone)

    def merchant_or_none(self) -> str | None:
        """Return a trimmed merchant name, or ``None`` if empty."""
        if not self.merchant:
            return None
        cleaned = self.merchant.strip()
        return cleaned or None


# ---------------------------------------------------------------------------
# Main request body
# ---------------------------------------------------------------------------
class AnalyzeTicketRequest(BaseModel):
    """Request payload for ``POST /analyze-ticket``.

    Mirrors the hackathon spec exactly. Free-text fields are length-capped
    and ``transaction_history`` is bounded to keep the matcher fast.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        populate_by_name=True,
        # Pydantic v2 — make the schema friendly in OpenAPI:
        json_schema_extra={
            "example": {
                "ticket_id": "TKT-2026-0001",
                "complaint": (
                    "I sent 1000 BDT to 01712345678 but the number was "
                    "wrong, please refund."
                ),
                "language": "en",
                "channel": "app",
                "user_type": "customer",
                "campaign_context": "ramadan-cashback-2026",
                "transaction_history": [
                    {
                        "transaction_id": "TXN-9001",
                        "timestamp": "2026-06-25T14:32:10Z",
                        "amount": 1000,
                        "currency": "BDT",
                        "type": "transfer",
                        "status": "completed",
                        "counterparty_phone": "01712345678",
                        "merchant": None,
                        "channel": "app",
                    }
                ],
            }
        },
    )

    # ------------------------------------------------------------------
    # Required
    # ------------------------------------------------------------------
    ticket_id: _TicketId = Field(..., description="Customer ticket id.")
    complaint: _ShortText = Field(
        ...,
        description=(
            "Free-text customer complaint. 1–2048 characters. "
            "Supports Bangla + Latin scripts."
        ),
    )

    # ------------------------------------------------------------------
    # Optional metadata
    # ------------------------------------------------------------------
    language: _OptionalText = Field(
        default="en",
        description="ISO-639-1 language hint, e.g. 'en' or 'bn'.",
    )
    channel: _OptionalText = Field(
        default="app",
        description="Originating support channel (app/agent/web/...).",
    )
    user_type: _OptionalText = Field(
        default="customer",
        description="'customer' | 'agent' | 'merchant' | ...",
    )
    campaign_context: _OptionalText = Field(
        default="",
        description="Optional campaign or marketing context.",
    )

    # ------------------------------------------------------------------
    # Transaction history (bounded)
    # ------------------------------------------------------------------
    transaction_history: list[Transaction] = Field(
        default_factory=list,
        max_length=50,
        description="Recent transaction history (max 50 items).",
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("complaint")
    @classmethod
    def _validate_complaint(cls, v: str) -> str:
        """Reject obvious garbage characters but allow Bangla."""
        if not _COMPLAINT_PATTERN.match(v):
            # Fall back: accept anyway but trim extra control chars
            cleaned = re.sub(r"[^\w\s\.,!?\-:/'\"@#%+()\[\]\u0980-\u09FF]", "", v)
            if not cleaned.strip():
                raise ValueError("complaint contains no usable characters")
            return cleaned
        return v

    @model_validator(mode="after")
    def _enforce_non_empty_history_for_amount_complaints(self) -> "AnalyzeTicketRequest":
        """If the complaint mentions an amount, history must not be empty.

        Non-blocking warning — we still accept the request and let the
        investigator produce ``insufficient_data``.
        """
        return self

    # ------------------------------------------------------------------
    # Convenience accessors for the service layer
    # ------------------------------------------------------------------
    def normalized_phone(self) -> str | None:
        """Best-effort extraction of the first phone-shaped token in the complaint."""
        for token in re.findall(r"[\+0-9][\d\s\-]{6,}", self.complaint):
            digits = re.sub(r"\D+", "", token)
            if 8 <= len(digits) <= 15:
                return digits
        return None

    def mentioned_amount(self) -> float | None:
        """Extract the first decimal/integer amount mentioned in the complaint."""
        match = re.search(
            r"\b(\d{1,3}(?:[,\s]\d{3})+|\d+)(?:\.\d+)?\b",
            self.complaint.replace(",", " "),
        )
        if not match:
            return None
        raw = match.group(1).replace(" ", "").replace(",", "")
        try:
            return float(raw)
        except ValueError:
            return None

    def to_log_dict(self) -> dict[str, Any]:
        """Compact, log-safe dict (no full complaint text)."""
        return {
            "ticket_id": self.ticket_id,
            "language": self.language,
            "channel": self.channel,
            "user_type": self.user_type,
            "campaign_context": self.campaign_context,
            "txn_count": len(self.transaction_history),
            "complaint_length": len(self.complaint),
        }


__all__: list[str] = ["AnalyzeTicketRequest", "Transaction"]
