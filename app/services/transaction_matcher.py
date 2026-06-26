"""Fuzzy transaction matching.

The complaint usually contains a handful of the same signals that appear
in the customer's transaction log — a phone number, an amount, a merchant
name, a date phrase, a transaction type. We score every transaction in the
last-N history and pick the best.

Scoring strategy (deterministic, explainable):

* **Base score** = RapidFuzz ``WRatio`` between the complaint and the
  transaction's ``description`` field (catches similar wording).
* **+ bonus** if the transaction ``amount`` is within ``tolerance`` of the
  amount the user mentioned.
* **+ bonus** if the recipient phone in the complaint equals the
  transaction phone.
* **+ bonus** if the merchant name matches the complaint.
* **+ bonus** if the transaction type matches the type inferred from the
  complaint.
* **− penalty** if the transaction happened more than ``max_age_days``
  days before "now" (a complaint is rarely about a 2-year-old transfer).

The ``MatchResult`` returned by :meth:`TransactionMatcher.best_match`
captures the chosen transaction, the final score (0..100), and the
component-wise bonuses so downstream code can produce a clear explanation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Iterable

from rapidfuzz import fuzz  # WRatio lives here
from rapidfuzz.utils import default_process

from app.models.request import Transaction


# ---------------------------------------------------------------------------
# Match result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MatchResult:
    """A successful match between a complaint and a transaction."""

    transaction: Transaction
    score: float
    amount_score: float
    phone_score: float
    merchant_score: float
    type_score: float
    description_score: float
    recency_score: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def as_meta(self) -> dict[str, object]:
        """Return a JSON-safe summary for logs / API responses."""
        return {
            "transaction_id": self.transaction.transaction_id,
            "score": round(self.score, 2),
            "components": {
                "description": round(self.description_score, 2),
                "amount": round(self.amount_score, 2),
                "phone": round(self.phone_score, 2),
                "merchant": round(self.merchant_score, 2),
                "type": round(self.type_score, 2),
                "recency": round(self.recency_score, 2),
            },
            "reasons": list(self.reasons),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_DIGIT_RE = re.compile(r"\D+")
_BANGLA_DIGIT_MAP: dict[str, str] = {
    "০": "0", "১": "1", "২": "2", "৩": "3", "৪": "4",
    "৫": "5", "৬": "6", "৭": "7", "৮": "8", "৯": "9",
}


def _digits_only(phone: str | None) -> str:
    """Strip everything that isn't a digit, including Bangla digits."""
    if not phone:
        return ""
    s = "".join(_BANGLA_DIGIT_MAP.get(ch, ch) for ch in phone)
    return _DIGIT_RE.sub("", s)


def _normalize_text(text: str) -> str:
    """NFKC + lower + whitespace-collapse — used for fuzzy comparison."""
    if not text:
        return ""
    nfkc = unicodedata.normalize("NFKC", text)
    lowered = nfkc.lower()
    return default_process(lowered)


def _amount_score(mentioned: float | None, actual: float) -> float:
    """100 if exact, drops to 0 when off by >=5x."""
    if mentioned is None or mentioned <= 0:
        return 0.0
    if actual <= 0:
        return 0.0
    if mentioned == actual:
        return 100.0
    ratio = max(mentioned, actual) / min(mentioned, actual)
    # 1.0x = 100, 1.5x = ~50, 2x = 33, 3x = 20, 5x = 0
    if ratio >= 5.0:
        return 0.0
    # Map ratio 1.0 → 1.5 linearly onto 100 → 50, then taper to 0 at 5.
    if ratio <= 1.5:
        return max(0.0, 100.0 - (ratio - 1.0) * 100.0)
    return max(0.0, 50.0 - ((ratio - 1.5) / 3.5) * 50.0)


def _within_tolerance(mentioned: float | None, actual: float, tol: float) -> bool:
    """True if *mentioned* is within ``tol`` of *actual* (absolute)."""
    if mentioned is None:
        return False
    return abs(mentioned - actual) <= tol


def _phone_score(mentioned: str | None, candidate: str | None) -> float:
    """Strong match if the last 8-11 digits of the two phones agree."""
    a = _digits_only(mentioned)
    b = _digits_only(candidate)
    if not a or not b:
        return 0.0
    # Suffix match — longest run of equal trailing digits
    for n in (11, 10, 9, 8, 7, 6):
        if len(a) >= n and len(b) >= n and a[-n:] == b[-n:]:
            return 100.0 if n >= 8 else 70.0
    # Substring match (any digit run)
    return 30.0 if (a in b or b in a) else 0.0


def _merchant_score(mentioned: str | None, txn_merchant: str | None) -> float:
    if not mentioned or not txn_merchant:
        return 0.0
    a = _normalize_text(mentioned)
    b = _normalize_text(txn_merchant)
    if not a or not b:
        return 0.0
    if a == b:
        return 100.0
    return float(fuzz.WRatio(a, b))


def _type_score(mentioned: str | None, txn_type: str) -> float:
    if not mentioned:
        return 0.0
    m = _normalize_text(mentioned)
    t = _normalize_text(txn_type)
    if not m or not t:
        return 0.0
    if m == t:
        return 100.0
    if m in t or t in m:
        return 80.0
    # Synonyms
    synonyms: dict[str, tuple[str, ...]] = {
        "transfer": ("send", "sent", "remit"),
        "cash_in": ("deposit", "add money", "topup", "top up"),
        "cash_out": ("withdraw", "withdrawal"),
        "payment": ("pay", "bill"),
        "refund": ("return", "reversal"),
    }
    for canonical, alts in synonyms.items():
        if (m == canonical and t in alts) or (t == canonical and m in alts):
            return 80.0
    return float(fuzz.WRatio(m, t) * 0.6)


def _parse_dt(value: str) -> datetime | None:
    """Parse an ISO-8601 / RFC-3339 timestamp into a UTC datetime."""
    if not value:
        return None
    try:
        # Accept trailing Z
        v = value.replace("Z", "+00:00") if value.endswith("Z") else value
        dt = datetime.fromisoformat(v)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _recency_score(
    txn_timestamp: datetime | str | None,
    *,
    now: datetime,
    max_age_days: int,
) -> float:
    """100 for today, drops linearly to 0 at max_age_days."""
    if isinstance(txn_timestamp, datetime):
        dt: datetime | None = txn_timestamp
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
    else:
        dt = _parse_dt(txn_timestamp or "")
    if dt is None:
        # If we can't parse the timestamp, don't penalise the score
        return 60.0
    age = now - dt
    if age.total_seconds() < 0:
        # Future-dated tx — still valid, neutral score
        return 80.0
    days = age.total_seconds() / 86400.0
    if days >= max_age_days:
        return 0.0
    return max(0.0, 100.0 * (1.0 - (days / max_age_days)))


def _coalesce_txn_phone(t: Transaction) -> str | None:
    """Return whichever phone field is populated on the transaction."""
    return (
        getattr(t, "recipient_phone", None)
        or getattr(t, "sender_phone", None)
        or getattr(t, "phone", None)
    )


# ---------------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------------
class TransactionMatcher:
    """Score transactions against a complaint and pick the best."""

    # Weights — sum to 1.0
    _WEIGHT_DESCRIPTION: float = 0.35
    _WEIGHT_AMOUNT: float = 0.25
    _WEIGHT_PHONE: float = 0.20
    _WEIGHT_MERCHANT: float = 0.10
    _WEIGHT_TYPE: float = 0.05
    _WEIGHT_RECENCY: float = 0.05

    DEFAULT_MAX_AGE_DAYS: int = 30

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def best_match(
        self,
        history: Iterable[Transaction],
        *,
        complaint: str,
        extracted_amount: float | None,
        extracted_phone: str | None,
        extracted_merchant: str | None,
        extracted_type: str | None,
        tolerance: float = 1.0,
        min_score: float = 55.0,
        strong_score: float = 80.0,
        max_age_days: int | None = None,
        now: datetime | None = None,
    ) -> MatchResult | None:
        """Return the highest-scoring :class:`MatchResult` or ``None``.

        Returns ``None`` when:

        * the history is empty, or
        * the best score is below ``min_score``.

        A *strong* match has total score ≥ ``strong_score``.
        """
        if max_age_days is None:
            max_age_days = self.DEFAULT_MAX_AGE_DAYS
        if now is None:
            now = datetime.now(timezone.utc)

        best: MatchResult | None = None
        best_score: float = float("-inf")

        norm_complaint: str = _normalize_text(complaint or "")
        for txn in history:
            result = self._score_one(
                txn,
                norm_complaint=norm_complaint,
                mentioned_amount=extracted_amount,
                mentioned_phone=extracted_phone,
                mentioned_merchant=extracted_merchant,
                mentioned_type=extracted_type,
                tolerance=tolerance,
                max_age_days=max_age_days,
                now=now,
                strong_score=strong_score,
            )
            if result is None:
                continue
            if result.score > best_score:
                best = result
                best_score = result.score

        if best is None or best.score < min_score:
            return None
        return best

    def score_all(
        self,
        history: Iterable[Transaction],
        *,
        complaint: str,
        extracted_amount: float | None,
        extracted_phone: str | None,
        extracted_merchant: str | None,
        extracted_type: str | None,
        tolerance: float = 1.0,
        max_age_days: int | None = None,
        now: datetime | None = None,
    ) -> list[MatchResult]:
        """Return *every* match above the rejection threshold.

        Used by tests and by the audit endpoint (future improvement).
        """
        if max_age_days is None:
            max_age_days = self.DEFAULT_MAX_AGE_DAYS
        if now is None:
            now = datetime.now(timezone.utc)

        norm_complaint: str = _normalize_text(complaint or "")
        out: list[MatchResult] = []
        for txn in history:
            result = self._score_one(
                txn,
                norm_complaint=norm_complaint,
                mentioned_amount=extracted_amount,
                mentioned_phone=extracted_phone,
                mentioned_merchant=extracted_merchant,
                mentioned_type=extracted_type,
                tolerance=tolerance,
                max_age_days=max_age_days,
                now=now,
                strong_score=0.0,
            )
            if result is not None:
                out.append(result)
        out.sort(key=lambda r: r.score, reverse=True)
        return out

    # ------------------------------------------------------------------
    # Internal scoring
    # ------------------------------------------------------------------
    def _score_one(
        self,
        txn: Transaction,
        *,
        norm_complaint: str,
        mentioned_amount: float | None,
        mentioned_phone: str | None,
        mentioned_merchant: str | None,
        mentioned_type: str | None,
        tolerance: float,
        max_age_days: int,
        now: datetime,
        strong_score: float,
    ) -> MatchResult | None:
        # Description (fuzzy text) — Transaction model has no `description`
        # field, so compose one from the fields that do exist.
        _desc_parts = [
            txn.type or "",
            txn.merchant or "",
            txn.channel or "",
            txn.reference or "",
        ]
        norm_desc: str = _normalize_text(" ".join(p for p in _desc_parts if p))
        description_score: float = (
            float(fuzz.WRatio(norm_complaint, norm_desc)) if norm_desc else 0.0
        )
        # Lower-bound: don't reject too early, but cap below weights.
        if description_score < 5.0 and not mentioned_amount and not mentioned_phone:
            return None

        # Amount
        amount_score: float = _amount_score(mentioned_amount, float(txn.amount))
        if (
            mentioned_amount is not None
            and not _within_tolerance(mentioned_amount, float(txn.amount), tolerance)
            and amount_score < 25.0
        ):
            # user mentioned an amount and this tx is wildly off — skip
            return None

        # Phone
        phone_score: float = _phone_score(mentioned_phone, _coalesce_txn_phone(txn))

        # Merchant
        merchant_score: float = _merchant_score(
            mentioned_merchant, txn.merchant or ""
        )

        # Type
        type_score: float = _type_score(mentioned_type, txn.type or "")

        # Recency
        recency_score: float = _recency_score(
            txn.timestamp,
            now=now,
            max_age_days=max_age_days,
        )

        total: float = (
            description_score * self._WEIGHT_DESCRIPTION
            + amount_score * self._WEIGHT_AMOUNT
            + phone_score * self._WEIGHT_PHONE
            + merchant_score * self._WEIGHT_MERCHANT
            + type_score * self._WEIGHT_TYPE
            + recency_score * self._WEIGHT_RECENCY
        )
        total = max(0.0, min(100.0, total))

        if not isfinite(total):
            return None

        reasons: list[str] = []
        if amount_score >= 90.0:
            reasons.append("amount_match")
        elif amount_score >= 50.0:
            reasons.append("amount_close")
        if phone_score >= 80.0:
            reasons.append("phone_match")
        if merchant_score >= 80.0:
            reasons.append("merchant_match")
        if type_score >= 80.0:
            reasons.append("type_match")
        if description_score >= 80.0:
            reasons.append("description_similar")
        if recency_score >= 90.0:
            reasons.append("recent")
        if total >= strong_score:
            reasons.append("strong")

        return MatchResult(
            transaction=txn,
            score=round(total, 2),
            amount_score=round(amount_score, 2),
            phone_score=round(phone_score, 2),
            merchant_score=round(merchant_score, 2),
            type_score=round(type_score, 2),
            description_score=round(description_score, 2),
            recency_score=round(recency_score, 2),
            reasons=tuple(reasons),
        )


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------
def build_default_matcher() -> TransactionMatcher:
    """Return a production :class:`TransactionMatcher`."""
    return TransactionMatcher()


__all__: list[str] = ["MatchResult", "TransactionMatcher", "build_default_matcher"]
