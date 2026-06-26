"""Evidence verdict.

Given the best transaction match (or ``None``) plus the entities extracted
from the complaint, decide whether the evidence **supports**, **contradicts**,
or is **insufficient** to confirm the customer's claim.

The verdict is a Pydantic enum (:class:`EvidenceVerdict`) but internally we
operate on three booleans:

* ``aligned``   — every signal we expected to match did match.
* ``conflict``  — at least one expected signal contradicts the txn.
* ``no_signal`` — we couldn't find any matches, period.

The mapping back to the enum:

* ``aligned == True`` & ``conflict == False`` → ``CONSISTENT``
* ``aligned == False`` & ``conflict == True``  → ``INCONSISTENT``
* everything else                                  → ``INSUFFICIENT_DATA``

The "why" is captured in a list of :class:`ReasonCode` values + a small
``meta`` dict the investigator turns into log fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from app.models.response import EvidenceVerdict, ReasonCode
from app.services.transaction_matcher import MatchResult


# ---------------------------------------------------------------------------
# Verdict result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VerdictResult:
    """Concrete evaluation result — bound to a verdict + reasons + meta."""

    verdict: EvidenceVerdict
    reasons: tuple[ReasonCode, ...]
    meta: dict[str, object]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _digits_only(phone: str | None) -> str:
    if not phone:
        return ""
    return "".join(ch for ch in phone if ch.isdigit())


def _phone_equal(a: str | None, b: str | None) -> bool:
    """True if the two phone numbers share at least 8 trailing digits."""
    da, db = _digits_only(a), _digits_only(b)
    if len(da) < 6 or len(db) < 6:
        return False
    for n in (11, 10, 9, 8, 7, 6):
        if len(da) >= n and len(db) >= n and da[-n:] == db[-n:]:
            return True
    return False


def _txn_phone(t) -> str | None:
    return (
        getattr(t, "recipient_phone", None)
        or getattr(t, "sender_phone", None)
        or getattr(t, "phone", None)
    )


def _type_matches(extracted_type: str | None, txn_type: str) -> bool:
    if not extracted_type:
        return False
    e = extracted_type.strip().lower().replace(" ", "_")
    t = (txn_type or "").strip().lower().replace(" ", "_")
    if not e or not t:
        return False
    if e == t:
        return True
    synonyms: dict[str, tuple[str, ...]] = {
        "transfer": ("send", "sent", "remit"),
        "cash_in": ("deposit", "topup", "top_up"),
        "cash_out": ("withdraw", "withdrawal"),
        "payment": ("pay", "bill"),
        "refund": ("return", "reversal"),
    }
    if e in synonyms and t in synonyms[e]:
        return True
    if t in synonyms and e in synonyms[t]:
        return True
    return False


def _amount_matches(
    mentioned: float | None, actual: float, *, tolerance: float = 1.0
) -> bool:
    if mentioned is None:
        return False
    return abs(mentioned - actual) <= tolerance


def _status_suggests_completed(status: str) -> bool:
    s = (status or "").strip().lower()
    return s in {"completed", "success", "successful", "settled", "posted"}


def _status_suggests_failed(status: str) -> bool:
    s = (status or "").strip().lower()
    return s in {"failed", "failure", "reversed", "cancelled", "canceled", "declined"}


# ---------------------------------------------------------------------------
# Evidence engine
# ---------------------------------------------------------------------------
class EvidenceEngine:
    """Decide if the chosen transaction supports or contradicts the complaint."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def evaluate(
        self,
        *,
        match: MatchResult | None,
        complaint: str,
        complaint_normalized: str,
        extracted_amount: float | None,
        extracted_phone: str | None,
        extracted_merchant: str | None,
        extracted_type: str | None,
    ) -> tuple[EvidenceVerdict, list[ReasonCode], dict[str, object]]:
        """Return ``(verdict, reason_codes, meta)``.

        ``meta`` is a JSON-safe dict for logging & downstream rendering.
        """
        if match is None:
            verdict, reasons = self._no_match(
                extracted_amount=extracted_amount,
                extracted_phone=extracted_phone,
            )
            meta: dict[str, object] = {
                "had_match": False,
                "score": 0.0,
                "explanations": list(reasons),
            }
            return verdict, list(reasons), meta

        return self._with_match(
            match=match,
            extracted_amount=extracted_amount,
            extracted_phone=extracted_phone,
            extracted_merchant=extracted_merchant,
            extracted_type=extracted_type,
        )

    # ------------------------------------------------------------------
    # Internal: no match
    # ------------------------------------------------------------------
    @staticmethod
    def _no_match(
        *,
        extracted_amount: float | None,
        extracted_phone: str | None,
    ) -> tuple[EvidenceVerdict, tuple[ReasonCode, ...]]:
        reasons: list[ReasonCode] = []
        if extracted_amount is not None:
            reasons.append(ReasonCode.AMOUNT_NOT_FOUND)
        if extracted_phone:
            reasons.append(ReasonCode.PHONE_NOT_FOUND)
        reasons.append(ReasonCode.INSUFFICIENT_DATA)
        return EvidenceVerdict.INSUFFICIENT_DATA, tuple(reasons)

    # ------------------------------------------------------------------
    # Internal: with match
    # ------------------------------------------------------------------
    def _with_match(
        self,
        *,
        match: MatchResult,
        extracted_amount: float | None,
        extracted_phone: str | None,
        extracted_merchant: str | None,
        extracted_type: str | None,
    ) -> tuple[EvidenceVerdict, list[ReasonCode], dict[str, object]]:
        txn = match.transaction

        # Alignment flags -------------------------------------------------
        amount_ok: bool = _amount_matches(extracted_amount, float(txn.amount))
        phone_ok: bool = _phone_equal(extracted_phone, _txn_phone(txn))
        type_ok: bool = _type_matches(extracted_type, txn.type or "")
        merchant_ok: bool = bool(
            extracted_merchant
            and txn.merchant
            and extracted_merchant.strip().lower() == (txn.merchant or "").strip().lower()
        )

        # Conflict flags --------------------------------------------------
        # Conflict means the customer said "I sent 1000 to 017XX" but the
        # transaction actually has a *different* amount and a *different*
        # recipient — they don't add up.
        amount_conflict: bool = (
            extracted_amount is not None
            and float(txn.amount) > 0
            and max(extracted_amount, float(txn.amount))
            / max(min(extracted_amount, float(txn.amount)), 1e-9)
            >= 1.5
        )
        phone_conflict: bool = (
            bool(extracted_phone)
            and bool(_txn_phone(txn))
            and not phone_ok
        )

        # What did the customer say happened? ---------------------------
        user_says_money_deducted: bool = bool(
            extracted_amount is not None
        )

        # What does the tx say happened? --------------------------------
        txn_completed: bool = _status_suggests_completed(txn.status or "")
        txn_failed: bool = _status_suggests_failed(txn.status or "")

        # Reason codes ----------------------------------------------------
        reasons: list[ReasonCode] = []

        # ---- (1) No signals at all ----
        no_signals: bool = (
            extracted_amount is None
            and not extracted_phone
            and not extracted_merchant
            and not extracted_type
        )
        if no_signals:
            reasons.append(ReasonCode.INSUFFICIENT_DATA)
            return EvidenceVerdict.INSUFFICIENT_DATA, reasons, {
                "had_match": True,
                "score": match.score,
                "explanations": ["no_extracted_signals"],
            }

        # ---- (2) Hard contradictions ----
        if amount_conflict and phone_conflict:
            reasons.append(ReasonCode.AMOUNT_MISMATCH)
            reasons.append(ReasonCode.PHONE_MISMATCH)
            reasons.append(ReasonCode.EVIDENCE_CONFLICT)
            return (
                EvidenceVerdict.INCONSISTENT,
                reasons,
                {
                    "had_match": True,
                    "score": match.score,
                    "explanations": [
                        "amount_mismatch",
                        "phone_mismatch",
                        "transaction_id=" + str(txn.transaction_id),
                    ],
                    "transaction_id": txn.transaction_id,
                },
            )

        if phone_conflict:
            reasons.append(ReasonCode.PHONE_MISMATCH)
            reasons.append(ReasonCode.EVIDENCE_CONFLICT)
            return (
                EvidenceVerdict.INCONSISTENT,
                reasons,
                {
                    "had_match": True,
                    "score": match.score,
                    "explanations": ["phone_mismatch"],
                    "transaction_id": txn.transaction_id,
                },
            )

        if amount_conflict:
            reasons.append(ReasonCode.AMOUNT_MISMATCH)
            reasons.append(ReasonCode.EVIDENCE_CONFLICT)
            return (
                EvidenceVerdict.INCONSISTENT,
                reasons,
                {
                    "had_match": True,
                    "score": match.score,
                    "explanations": ["amount_mismatch"],
                    "transaction_id": txn.transaction_id,
                },
            )

        # ---- (3) Customer says money was taken but tx shows failed ----
        if user_says_money_deducted and txn_failed and amount_ok:
            reasons.append(ReasonCode.TRANSACTION_FAILED)
            reasons.append(ReasonCode.MONEY_DEDUCTED_NOT_DELIVERED)
            return (
                EvidenceVerdict.CONSISTENT,  # claim is supported: yes, money left
                reasons,
                {
                    "had_match": True,
                    "score": match.score,
                    "explanations": ["money_deducted_tx_failed"],
                    "transaction_id": txn.transaction_id,
                },
            )

        # ---- (4) Customer says money was taken but we have no clue -----
        if user_says_money_deducted and not txn_failed and not txn_completed:
            reasons.append(ReasonCode.TRANSACTION_PENDING)
            reasons.append(ReasonCode.MONEY_DEDUCTED_NOT_DELIVERED)
            return (
                EvidenceVerdict.INSUFFICIENT_DATA,
                reasons,
                {
                    "had_match": True,
                    "score": match.score,
                    "explanations": ["tx_status_unknown"],
                    "transaction_id": txn.transaction_id,
                },
            )

        # ---- (5) All aligned → consistent ----
        if amount_ok and (phone_ok or extracted_phone is None):
            reasons.append(ReasonCode.AMOUNT_MATCHES)
            if phone_ok:
                reasons.append(ReasonCode.PHONE_MATCHES)
            if type_ok:
                reasons.append(ReasonCode.TYPE_MATCHES)
            if merchant_ok:
                reasons.append(ReasonCode.MERCHANT_MATCHES)
            if txn_completed:
                reasons.append(ReasonCode.TRANSACTION_CONFIRMED)
            return (
                EvidenceVerdict.CONSISTENT,
                reasons,
                {
                    "had_match": True,
                    "score": match.score,
                    "explanations": ["all_signals_aligned"],
                    "transaction_id": txn.transaction_id,
                },
            )

        # ---- (6) Partial info — be conservative ----
        if amount_ok and not extracted_phone and not extracted_merchant:
            reasons.append(ReasonCode.AMOUNT_MATCHES)
            reasons.append(ReasonCode.INSUFFICIENT_DATA)
            return (
                EvidenceVerdict.INSUFFICIENT_DATA,
                reasons,
                {
                    "had_match": True,
                    "score": match.score,
                    "explanations": ["only_amount_matched"],
                    "transaction_id": txn.transaction_id,
                },
            )

        # Fall-through — partial match, not contradicting either
        reasons.append(ReasonCode.INSUFFICIENT_DATA)
        return (
            EvidenceVerdict.INSUFFICIENT_DATA,
            reasons,
            {
                "had_match": True,
                "score": match.score,
                "explanations": ["partial_match"],
                "transaction_id": txn.transaction_id,
            },
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_default_evidence_engine() -> EvidenceEngine:
    """Return a production :class:`EvidenceEngine`."""
    return EvidenceEngine()


__all__: list[str] = [
    "EvidenceEngine",
    "VerdictResult",
    "build_default_evidence_engine",
]
