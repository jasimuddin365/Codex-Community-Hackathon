"""Pydantic v2 response schemas for ``POST /analyze-ticket``.

Defines the **public API contract**:

* Five enums matching the hackathon spec exactly.
* :class:`AnalyzeTicketResponse` with all fields, OpenAPI examples, and
  Pydantic v2 ``model_config`` tuned for JSON-first serialization.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


# ===========================================================================
# Enums — frozen string enums exported as the API contract
# ===========================================================================

class EvidenceVerdict(str, Enum):
    """Verdict on whether the transaction matches the complaint."""

    CONSISTENT = "consistent"
    INCONSISTENT = "inconsistent"
    INSUFFICIENT_DATA = "insufficient_data"


class CaseType(str, Enum):
    """Classification of the customer case."""

    WRONG_TRANSFER = "wrong_transfer"
    PAYMENT_FAILED = "payment_failed"
    REFUND_REQUEST = "refund_request"
    DUPLICATE_PAYMENT = "duplicate_payment"
    MERCHANT_SETTLEMENT_DELAY = "merchant_settlement_delay"
    AGENT_CASH_IN_ISSUE = "agent_cash_in_issue"
    PHISHING_OR_SOCIAL_ENGINEERING = "phishing_or_social_engineering"
    OTHER = "other"


class Severity(str, Enum):
    """Case urgency / business impact."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Department(str, Enum):
    """Internal team that should pick up the case."""

    CUSTOMER_SUPPORT = "customer_support"
    DISPUTE_RESOLUTION = "dispute_resolution"
    PAYMENTS_OPS = "payments_ops"
    MERCHANT_OPERATIONS = "merchant_operations"
    AGENT_OPERATIONS = "agent_operations"
    FRAUD_RISK = "fraud_risk"


class ReasonCode(str, Enum):
    """Reason tags explaining the verdict (audit-friendly)."""

    WRONG_TRANSFER = "wrong_transfer"
    TRANSACTION_MATCH = "transaction_match"
    AMOUNT_MATCH = "amount_match"
    PHONE_MATCH = "phone_match"
    MERCHANT_MATCH = "merchant_match"
    FAILED_STATUS = "failed_status"
    COMPLETED_STATUS = "completed_status"
    POSSIBLE_FRAUD = "possible_fraud"
    AMBIGUOUS_EVIDENCE = "ambiguous_evidence"
    HIGH_AMOUNT = "high_amount"
    REFUND_REQUESTED = "refund_requested"
    AGENT_INVOLVED = "agent_involved"
    MERCHANT_INVOLVED = "merchant_involved"
    PHISHING_SUSPECTED = "phishing_suspected"
    INSUFFICIENT_DATA = "insufficient_data"
    OTHER = "other"


# ===========================================================================
# Response model
# ===========================================================================
_ShortStr = Annotated[str, StringConstraints(min_length=1, max_length=512)]
_LongStr = Annotated[str, StringConstraints(min_length=1, max_length=4000)]
_Confidence = Annotated[
    float, Field(ge=0.0, le=1.0, description="Confidence score 0..1.")
]


class AnalyzeTicketResponse(BaseModel):
    """Final response envelope for ``POST /analyze-ticket``.

    Mirrors the spec exactly. All fields are **required** so clients can
    rely on the schema, but free-text fields carry safe defaults to keep the
    API usable when the LLM fallback is in effect.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        populate_by_name=True,
        use_enum_values=True,            # serialize enums to their .value
        json_schema_extra={
            "example": {
                "ticket_id": "TKT-2026-0001",
                "relevant_transaction_id": "TXN-9001",
                "evidence_verdict": "consistent",
                "case_type": "wrong_transfer",
                "severity": "medium",
                "department": "dispute_resolution",
                "agent_summary": (
                    "Customer reports sending 1000 BDT to 01712345678 and "
                    "believes the number was wrong. Transaction TXN-9001 "
                    "matches amount, phone, and type with a strong fuzzy "
                    "score of 96 and status=completed."
                ),
                "recommended_next_action": (
                    "Verify beneficiary ownership of 01712345678 with KYC "
                    "records, then escalate to dispute resolution for "
                    "reversal eligibility review."
                ),
                "customer_reply": (
                    "Thank you for contacting us. We have located the "
                    "transaction and our dispute team will review it within "
                    "24 business hours. For your security, please do not "
                    "share your PIN, OTP, or password with anyone."
                ),
                "human_review_required": True,
                "confidence": 0.92,
                "reason_codes": [
                    "wrong_transfer",
                    "amount_match",
                    "phone_match",
                    "completed_status",
                    "transaction_match",
                ],
            }
        },
    )

    # ------------------------------------------------------------------
    # Identification
    # ------------------------------------------------------------------
    ticket_id: _ShortStr = Field(..., description="Echoed ticket id.")
    relevant_transaction_id: str = Field(
        default="",
        description=(
            "Best-matching transaction id, or empty string when no "
            "transaction history was provided."
        ),
    )

    # ------------------------------------------------------------------
    # Verdict / classification
    # ------------------------------------------------------------------
    evidence_verdict: EvidenceVerdict = Field(
        ..., description="consistent | inconsistent | insufficient_data."
    )
    case_type: CaseType = Field(..., description="Classification enum.")
    severity: Severity = Field(..., description="low | medium | high | critical.")
    department: Department = Field(..., description="Routing enum.")

    # ------------------------------------------------------------------
    # Narrative outputs
    # ------------------------------------------------------------------
    agent_summary: _LongStr = Field(
        ..., description="Concise summary for the human agent."
    )
    recommended_next_action: _LongStr = Field(
        ..., description="One recommended next step for the agent."
    )
    customer_reply: _LongStr = Field(
        ...,
        description=(
            "Polite, professional reply to the customer. Guaranteed to be "
            "filtered through the safety layer (no PIN/OTP/refund promises)."
        ),
    )

    # ------------------------------------------------------------------
    # Meta
    # ------------------------------------------------------------------
    human_review_required: bool = Field(
        ...,
        description=(
            "True if a human agent must review before action is taken."
        ),
    )
    confidence: _Confidence = Field(
        ..., description="Model confidence in the verdict (0..1)."
    )
    reason_codes: list[ReasonCode] = Field(
        default_factory=list,
        description="Audit-friendly reason tags.",
    )

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    def is_actionable(self) -> bool:
        """``True`` if the verdict is consistent and confidence is high enough."""
        return (
            self.evidence_verdict == EvidenceVerdict.CONSISTENT
            and self.confidence >= 0.6
            and not self.human_review_required
        )


__all__: list[str] = [
    "AnalyzeTicketResponse",
    "CaseType",
    "Department",
    "EvidenceVerdict",
    "ReasonCode",
    "Severity",
]
