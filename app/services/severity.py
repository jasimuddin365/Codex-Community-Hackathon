"""Severity scoring.

Decide how *urgent* the ticket is — drives the priority queue the agent
team will use. We start from a baseline per :class:`CaseType`, then bump
the score upward based on the evidence, the amount, and the case content.

Final scores are bucketed into one of four enums:

* ``LOW``       — 0-29  (informational, can wait)
* ``MEDIUM``    — 30-59 (standard queue)
* ``HIGH``      — 60-84 (priority, needs attention within the hour)
* ``CRITICAL``  — 85+   (immediate, possibly regulatory)

The exact cut-offs are tunables via constructor arguments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

from app.models.response import CaseType, EvidenceVerdict, Severity
from app.services.transaction_matcher import MatchResult


# ---------------------------------------------------------------------------
# Keyword dictionaries (English + Bangla)
# ---------------------------------------------------------------------------
_LEGAL_KEYWORDS: tuple[str, ...] = (
    "police", "court", "lawyer", "legal", "law suit", "lawsuit",
    "consumer rights", "থানা", "আদালত", "আইনজীবী", "আইনি", "আইন",
)

_REGULATORY_KEYWORDS: tuple[str, ...] = (
    "regulator", "central bank", "bangladesh bank", "bb", "bnen",
    "regulatory", "ombudsman", "media", "news channel",
    "নিয়ন্ত্রক", "বাংলাদেশ ব্যাংক", "মিডিয়া", "সংবাদ",
)

_POLICE_KEYWORDS: tuple[str, ...] = (
    "police", "থানা", "থানায়", "report to police", "fir",
)

_URGENT_KEYWORDS: tuple[str, ...] = (
    "urgent", "asap", "immediately", "right now", "emergency",
    "can't wait", "cant wait", "this is critical", "serious",
    "জরুরি", "এক্ষুনি", "এখনই", "অতিরিক্ত",
)

_VULNERABLE_KEYWORDS: tuple[str, ...] = (
    "elderly", "old", "senior", "disabled", "blind",
    "pregnant", "student", "minor",
    "বয়স্ক", "অন্ধ", "প্রতিবন্ধী", "ছাত্র", "শিশু",
)


def _has_any(text: str, needles: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(n.lower() in lowered for n in needles)


def _has_phone_pattern(text: str) -> bool:
    """Detect explicit phone numbers in the complaint."""
    return bool(re.search(r"\+?\d[\d\s\-]{7,}", text))


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SeverityTunables:
    """All numeric thresholds in one place for easy override."""

    # Per-case-type baseline
    base_wrong_transfer: int = 70
    base_failed_transaction: int = 60
    base_unauthorized: int = 80
    base_refund: int = 50
    base_phishing: int = 85
    base_other: int = 30

    # Amount bumps
    bump_high_amount: int = 15
    bump_critical_amount: int = 30

    # Verdict bumps
    bump_inconsistent: int = 15
    bump_insufficient: int = -5  # can be negative

    # Modifier bumps
    bump_legal: int = 25
    bump_regulatory: int = 30
    bump_police: int = 20
    bump_urgent: int = 10
    bump_vulnerable: int = 10
    bump_phone_in_complaint: int = 5

    # Cut-offs (inclusive lower bound)
    cutoff_medium: int = 30
    cutoff_high: int = 60
    cutoff_critical: int = 85


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------
class SeverityScorer:
    """Compute a numeric severity and bucket it into :class:`Severity`."""

    def __init__(self, tunables: SeverityTunables | None = None) -> None:
        self.t = tunables or SeverityTunables()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def score(
        self,
        *,
        case_type: CaseType,
        verdict: EvidenceVerdict,
        match: MatchResult | None,
        complaint: str,
        complaint_normalized: str,
        high_amount: float = 10_000.0,
        critical_amount: float = 50_000.0,
    ) -> Severity:
        """Return the :class:`Severity` for the given context."""
        score: int = self._baseline(case_type)
        score += self._amount_bump(match, high_amount, critical_amount)
        score += self._verdict_bump(verdict)
        score += self._modifier_bump(complaint, complaint_normalized)
        return self._bucket(score)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _baseline(self, case_type: CaseType) -> int:
        return {
            CaseType.WRONG_TRANSFER: self.t.base_wrong_transfer,
            CaseType.FAILED_TRANSACTION: self.t.base_failed_transaction,
            CaseType.UNAUTHORIZED_TRANSACTION: self.t.base_unauthorized,
            CaseType.REFUND_REQUEST: self.t.base_refund,
            CaseType.PHISHING_OR_SOCIAL_ENGINEERING: self.t.base_phishing,
            CaseType.OTHER: self.t.base_other,
        }.get(case_type, self.t.base_other)

    def _amount_bump(
        self,
        match: MatchResult | None,
        high_amount: float,
        critical_amount: float,
    ) -> int:
        if match is None:
            return 0
        amount = float(match.transaction.amount)
        if amount >= critical_amount:
            return self.t.bump_critical_amount
        if amount >= high_amount:
            return self.t.bump_high_amount
        return 0

    def _verdict_bump(self, verdict: EvidenceVerdict) -> int:
        return {
            EvidenceVerdict.INCONSISTENT: self.t.bump_inconsistent,
            EvidenceVerdict.INSUFFICIENT_DATA: self.t.bump_insufficient,
            EvidenceVerdict.CONSISTENT: 0,
        }.get(verdict, 0)

    def _modifier_bump(self, complaint: str, complaint_normalized: str) -> int:
        bump: int = 0
        if _has_any(complaint, _LEGAL_KEYWORDS) or _has_any(complaint_normalized, _LEGAL_KEYWORDS):
            bump += self.t.bump_legal
        if _has_any(complaint, _REGULATORY_KEYWORDS) or _has_any(complaint_normalized, _REGULATORY_KEYWORDS):
            bump += self.t.bump_regulatory
        if _has_any(complaint, _POLICE_KEYWORDS) or _has_any(complaint_normalized, _POLICE_KEYWORDS):
            bump += self.t.bump_police
        if _has_any(complaint, _URGENT_KEYWORDS) or _has_any(complaint_normalized, _URGENT_KEYWORDS):
            bump += self.t.bump_urgent
        if _has_any(complaint, _VULNERABLE_KEYWORDS) or _has_any(complaint_normalized, _VULNERABLE_KEYWORDS):
            bump += self.t.bump_vulnerable
        if _has_phone_pattern(complaint):
            bump += self.t.bump_phone_in_complaint
        return bump

    def _bucket(self, score: int) -> Severity:
        # Clamp into 0..100
        s = max(0, min(100, score))
        if s >= self.t.cutoff_critical:
            return Severity.CRITICAL
        if s >= self.t.cutoff_high:
            return Severity.HIGH
        if s >= self.t.cutoff_medium:
            return Severity.MEDIUM
        return Severity.LOW


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_default_severity_scorer() -> SeverityScorer:
    """Return a production :class:`SeverityScorer`."""
    return SeverityScorer()


__all__: list[str] = [
    "SeverityScorer",
    "SeverityTunables",
    "build_default_severity_scorer",
]
