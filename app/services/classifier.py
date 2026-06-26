"""Case classification.

Given the (pre-extracted) complaint + the best matching transaction, decide
*what kind of problem the customer is having*. The output drives downstream
severity, department routing, and the agent narrative template.

Five mutually-exclusive categories — see :class:`CaseType` in
:mod:`app.models.response`:

* ``WRONG_TRANSFER``          — money sent to the wrong person
* ``FAILED_TRANSACTION``      — cash-in / transfer / payment failed but money deducted
* ``UNAUTHORIZED_TRANSACTION``— customer did not authorize the txn
* ``REFUND_REQUEST``          — refund/return request
* ``PHISHING_OR_SOCIAL_ENGINEERING`` — caller was tricked by a scammer
* ``OTHER``                   — anything else

The classifier is **deterministic** — no LLM call. This is intentional: it
must work even when the OpenAI API is unavailable. Heuristics combine
keyword presence, transaction direction, amount disparity and the strongest
match from the matcher.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from app.models.response import CaseType
from app.services.transaction_matcher import MatchResult
from app.services.types import ExtractedEntities


# ---------------------------------------------------------------------------
# Keyword dictionaries (English + Bangla)
# ---------------------------------------------------------------------------
_WRONG_KEYWORDS: tuple[str, ...] = (
    "wrong number", "wrong person", "wrong recipient", "sent to wrong",
    "wrong account", "incorrect number", "incorrect account",
    "ভুল নম্বর", "ভুল নাম্বার", "ভুল একাউন্ট", "ভুল অ্যাকাউন্ট",
    "ভুল ব্যক্তি", "ভুল লোক", "ভুল জায়গায়",
)

_FAILED_KEYWORDS: tuple[str, ...] = (
    "failed", "didn't go through", "did not go through", "didnt go through",
    "not received", "not credited", "not deposited",
    "money deducted", "amount deducted", "deducted but not",
    "but money was", "but no money", "didn't receive", "did not receive",
    "transaction failed", "transfer failed", "payment failed",
    "ব্যর্থ", "ব্যাক্ত হয়নি", "বাক্ত হয়নি", "পাইনি", "পাইছি না", "পাইনি",
    "টাকা কেটে নেওয়া হয়েছে", "কাটা হয়েছে", "কেটে নিয়েছে",
)

_UNAUTH_KEYWORDS: tuple[str, ...] = (
    "unauthorized", "unauthorised", "un-authorized",
    "i did not", "i didn't", "i never", "without my permission",
    "not me", "not my transaction", "fraud", "fraudulent", "stolen",
    "hacked", "compromised",
    "অননুমোদিত", "আমি করিনি", "আমি করি নাই", "আমি করিনি",
)

_REFUND_KEYWORDS: tuple[str, ...] = (
    "refund", "money back", "return my money", "get my money back",
    "reimburse", "reversal", "reverse the transaction", "cancel transaction",
    "ফেরত", "ফেরত দিন", "টাকা ফেরত", "টাকা ফেরত দিন", "ফেরত আনুন",
)

_PHISHING_KEYWORDS: tuple[str, ...] = (
    "scam", "scammer", "fake agent", "fake call", "fake message",
    "fake support", "impersonator", "asked for otp", "asked for pin",
    "shared otp", "shared pin", "shared password",
    "lost money in lottery", "lottery scam", "prize", "won a prize",
    "fake link", "phishing", "clicked a link", "clicked the link",
    "কেলেঙ্কারি", "প্রতারণা", "ভুয়া এজেন্ট", "ভুয়া কল", "ভুয়া লিংক",
    "ওটিপি দিয়েছিলাম", "পিন দিয়েছিলাম", "পাসওয়ার্ড দিয়েছিলাম",
)

_OTHER_KEYWORDS: tuple[str, ...] = (
    "help", "support", "issue", "problem", "question",
    "সাহায্য", "সমস্যা", "জিজ্ঞাসা",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _has_any(text: str, needles: Iterable[str]) -> bool:
    """Return ``True`` if any needle appears in *text* (case-insensitive)."""
    lowered = text.lower()
    return any(n in lowered for n in needles)


def _status_failed(text: str) -> bool:
    """True if the *transaction status* (from matcher) suggests failure."""
    return text.lower() in {"failed", "failure", "reversed", "cancelled"}


def _amount_mismatch(
    mentioned: float | None, match_amount: float | None
) -> bool:
    """True if the customer says 1000 but the tx was 1500 — money evaporated."""
    if mentioned is None or match_amount is None:
        return False
    if mentioned <= 0 or match_amount <= 0:
        return False
    ratio = max(mentioned, match_amount) / min(mentioned, match_amount)
    return ratio >= 1.5  # 50%+ difference


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Signals:
    """Internal pre-computed features used by the rule engine."""

    wrong: bool
    failed: bool
    unauth: bool
    refund: bool
    phishing: bool
    other: bool
    failed_status: bool
    amount_mismatch: bool
    has_match: bool


def _signals(
    complaint: str,
    complaint_normalized: str,
    match: MatchResult | None,
    entities: ExtractedEntities,
) -> _Signals:
    return _Signals(
        wrong=_has_any(complaint, _WRONG_KEYWORDS)
        or _has_any(complaint_normalized, _WRONG_KEYWORDS),
        failed=_has_any(complaint, _FAILED_KEYWORDS)
        or _has_any(complaint_normalized, _FAILED_KEYWORDS),
        unauth=_has_any(complaint, _UNAUTH_KEYWORDS)
        or _has_any(complaint_normalized, _UNAUTH_KEYWORDS),
        refund=_has_any(complaint, _REFUND_KEYWORDS)
        or _has_any(complaint_normalized, _REFUND_KEYWORDS),
        phishing=_has_any(complaint, _PHISHING_KEYWORDS)
        or _has_any(complaint_normalized, _PHISHING_KEYWORDS),
        other=_has_any(complaint, _OTHER_KEYWORDS)
        or _has_any(complaint_normalized, _OTHER_KEYWORDS),
        failed_status=bool(match) and _status_failed(match.transaction.status),
        amount_mismatch=_amount_mismatch(
            entities.amount,
            match.transaction.amount if match else None,
        ),
        has_match=match is not None,
    )


class Classifier:
    """Deterministic complaint → :class:`CaseType` mapping.

    The decision tree is intentionally small and explainable — see the
    README's "Classification rules" section for the human-readable
    version of the same logic.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def classify(
        self,
        *,
        complaint: str,
        complaint_normalized: str,
        match: MatchResult | None,
        entities: ExtractedEntities,
    ) -> CaseType:
        """Return the best-guess :class:`CaseType` for *complaint*."""
        s = _signals(complaint, complaint_normalized, match, entities)

        # 1. Phishing / social engineering always wins — safety-critical
        if s.phishing:
            return CaseType.PHISHING_OR_SOCIAL_ENGINEERING

        # 2. Wrong transfer — money went to the wrong person/number
        if s.wrong:
            return CaseType.WRONG_TRANSFER

        # 3. Refund request — explicit ask for money back
        if s.refund and not s.failed:
            return CaseType.REFUND_REQUEST

        # 4. Unauthorized / fraud
        if s.unauth:
            return CaseType.UNAUTHORIZED_TRANSACTION

        # 5. Failed transaction — money deducted, didn't arrive
        if s.failed and (s.failed_status or s.amount_mismatch or s.has_match):
            return CaseType.FAILED_TRANSACTION

        # 6. Combination: "didn't receive" + failed status
        if s.failed_status and s.amount_mismatch:
            return CaseType.FAILED_TRANSACTION

        # 7. Refund after failure (combine keywords)
        if s.refund and (s.failed_status or s.failed):
            return CaseType.FAILED_TRANSACTION

        # 8. Catch-all
        return CaseType.OTHER

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    @staticmethod
    def explain(complaint: str, complaint_normalized: str) -> dict[str, bool]:
        """Return the raw signal map — handy for debugging & tests."""
        s = _signals(
            complaint=complaint,
            complaint_normalized=complaint_normalized,
            match=None,
            entities=ExtractedEntities(),
        )
        return {
            "wrong": s.wrong,
            "failed": s.failed,
            "unauth": s.unauth,
            "refund": s.refund,
            "phishing": s.phishing,
            "other": s.other,
        }


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------
def build_default_classifier() -> Classifier:
    """Construct the production :class:`Classifier`.

    Exists for symmetry with the other ``build_default_*`` factories —
    allows the pipeline to be reconfigured without touching call sites.
    """
    return Classifier()


__all__: list[str] = ["Classifier", "build_default_classifier"]
