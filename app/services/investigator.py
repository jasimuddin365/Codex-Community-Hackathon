"""Investigation pipeline orchestrator.

Runs the 13-step pipeline specified in the hackathon brief:

    1.  Validate input                  (Pydantic — done upstream)
    2.  Understand complaint            (preprocess, extract keywords)
    3.  Extract entities                (amount, phone, merchant, type, kw)
    4.  Search transaction history      (score every transaction)
    5.  Pick best matching transaction  (RapidFuzz top-1)
    6.  Verify evidence                 (consistent / inconsistent / insufficient)
    7.  Classify case type              (enum)
    8.  Calculate severity              (enum)
    9.  Route to a department           (enum)
    10. Generate agent summary          (LLM or template)
    11. Recommend next action           (LLM or template)
    12. Generate safe customer reply    (LLM -> safety filter)
    13. Return JSON envelope

The orchestrator follows Dependency Inversion — every collaborator is a
constructor argument, making the class trivial to unit-test with stubs.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from app.models.request import AnalyzeTicketRequest, Transaction
from app.models.response import (
    AnalyzeTicketResponse,
    CaseType,
    Department,
    EvidenceVerdict,
    ReasonCode,
    Severity,
)
from app.services.classifier import Classifier
from app.services.department import DepartmentRouter
from app.services.evidence import EvidenceEngine
from app.services.llm_service import LLMService
from app.services.reply_generator import ReplyGenerator
from app.services.severity import SeverityScorer
from app.services.safety import SafetyFilter
from app.services.transaction_matcher import (
    MatchResult,
    TransactionMatcher,
)
from app.utils.helpers import get_logger

# ---------------------------------------------------------------------------
# Tunables read from environment (override via .env)
# ---------------------------------------------------------------------------
DEFAULT_AMOUNT_TOLERANCE: float = float(os.getenv("MATCH_AMOUNT_TOLERANCE", "1.0"))
DEFAULT_MIN_SCORE: float = float(os.getenv("MATCH_SCORE_MIN", "55.0"))
DEFAULT_STRONG_SCORE: float = float(os.getenv("MATCH_SCORE_STRONG", "80.0"))
DEFAULT_HIGH_AMOUNT: float = float(os.getenv("SEVERITY_HIGH_AMOUNT", "10000"))
DEFAULT_CRITICAL_AMOUNT: float = float(os.getenv("SEVERITY_CRITICAL_AMOUNT", "50000"))

logger: logging.Logger = get_logger(__name__)


# ===========================================================================
# Entity extraction
# ===========================================================================
# ``ExtractedEntities`` lives in :mod:`app.services.types` so that both this
# module and :mod:`app.services.classifier` can import it without forming a
# cycle. We re-export it here for backward compatibility.
from app.services.types import ExtractedEntities  # noqa: E402,F401


# Bangla/English keyword → normalized type hint
_TYPE_HINTS: dict[str, str] = {
    "transfer": "transfer", "sent": "transfer", "send": "transfer",
    "转账": "transfer", "পাঠাইছি": "transfer", "পাঠিয়েছি": "transfer",
    "cash in": "cash_in", "cash-in": "cash_in", "deposit": "cash_in",
    "ক্যাশ ইন": "cash_in", "জমা": "cash_in",
    "payment": "payment", "pay": "payment", "bill": "payment",
    "বিল": "payment", "পেমেন্ট": "payment",
    "refund": "refund", "return": "refund", "ফেরত": "refund",
    "withdraw": "withdraw", "cash out": "withdraw",
}

# Bangla/English keywords that indicate social-engineering / phishing
_PHISHING_KEYWORDS: tuple[str, ...] = (
    "otp", "pin", "password", "cvv", "one time password",
    "ওটিপি", "পিন", "পাসওয়ার্ড",
    "verify your account", "verify account", "kyc update",
    "click this link", "click the link", "send money to receive",
    "lottery", "won a prize", "won prize", "prize",
    "block your account", "account blocked", "suspended",
    "update kyc", "kyc expire", "kyc expired",
)


def _normalize(text: str) -> str:
    """Lowercase + collapse whitespace + remove most punctuation."""
    lowered = text.lower()
    # keep digits, latin letters, bangla, spaces
    cleaned = re.sub(r"[^\w\s\u0980-\u09FF]", " ", lowered, flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_keywords(normalized: str) -> tuple[str, ...]:
    """Pick the top descriptive keywords from the normalized complaint."""
    stopwords: set[str] = {
        "i", "me", "my", "we", "you", "your", "he", "she", "it",
        "the", "a", "an", "and", "or", "but", "is", "was", "are", "be",
        "to", "of", "in", "on", "at", "for", "with", "from", "by",
        "this", "that", "these", "those", "as", "so", "if", "then",
        "do", "did", "done", "have", "has", "had", "am", "please",
        "thanks", "thank", "hello", "hi", "dear", "sir", "madam",
        "করেছি", "করেছে", "করেন", "করবেন", "আমি", "আমার", "আপনি",
        "এই", "ওই", "একটা", "একটি", "জন্য", "থেকে", "কিন্তু", "এবং",
    }
    words: list[str] = [
        w for w in re.findall(r"\w+", normalized, flags=re.UNICODE)
        if len(w) >= 3 and w not in stopwords
    ]
    # keep first 12 to keep LLM prompt small
    return tuple(dict.fromkeys(words[:12]))


def _detect_type(normalized: str) -> str | None:
    """Return the transaction-type hint implied by the complaint."""
    for needle, hint in _TYPE_HINTS.items():
        if needle in normalized:
            return hint
    return None


def _extract_entities(complaint: str) -> ExtractedEntities:
    """Pull amount / phone / merchant / type / keywords from raw text."""
    norm = _normalize(complaint)

    amount: float | None = None
    # Prefer amounts written with currency markers
    money_match = re.search(
        r"(?:tk|bdt|টাকা|৳|taka)?\s*([0-9][0-9,\.]*)\s*(?:tk|bdt|টাকা|৳|taka)?",
        norm,
        flags=re.IGNORECASE,
    )
    if money_match:
        raw = money_match.group(1).replace(",", "")
        try:
            val = float(raw)
            if 1 <= val <= 10_000_000:
                amount = val
        except ValueError:
            amount = None
    if amount is None:
        # Fall back to a plain number
        plain = re.search(r"\b(\d{2,7})\b", norm)
        if plain:
            try:
                amount = float(plain.group(1))
            except ValueError:
                amount = None

    # Phone: first phone-shaped token (8-15 digits after stripping)
    phone: str | None = None
    for token in re.findall(r"[\+0-9][\d\s\-]{6,}", complaint):
        digits = re.sub(r"\D+", "", token)
        if 8 <= len(digits) <= 15:
            phone = digits
            break

    # Merchant / agent name: quoted strings, "agent <name>", or after "to"
    merchant: str | None = None
    quoted = re.search(r"[\"']([^\"']{2,40})[\"']", complaint)
    if quoted:
        merchant = quoted.group(1).strip()
    if merchant is None:
        m = re.search(
            r"(?:agent|merchant|to|to the number|towards)\s+([A-Za-z][\w\-]{1,40})",
            complaint,
            flags=re.IGNORECASE,
        )
        if m:
            merchant = m.group(1).strip()

    return ExtractedEntities(
        amount=amount,
        phone=phone,
        merchant=merchant,
        transaction_type=_detect_type(norm),
        keywords=_extract_keywords(norm),
        complaint_normalized=norm,
    )


def _looks_like_phishing(normalized: str) -> bool:
    """Return ``True`` if the complaint mentions common phishing patterns."""
    return any(kw in normalized for kw in _PHISHING_KEYWORDS)


# ===========================================================================
# Orchestrator
# ===========================================================================
class Investigator:
    """Pipeline orchestrator.

    Holds all collaborators as constructor-injected dependencies. Use
    :func:`build_investigator` for production wiring.
    """

    def __init__(
        self,
        *,
        matcher: TransactionMatcher,
        evidence: EvidenceEngine,
        classifier: Classifier,
        severity: SeverityScorer,
        department: DepartmentRouter,
        reply: ReplyGenerator,
        llm: LLMService,
        amount_tolerance: float = DEFAULT_AMOUNT_TOLERANCE,
        min_score: float = DEFAULT_MIN_SCORE,
        strong_score: float = DEFAULT_STRONG_SCORE,
        high_amount: float = DEFAULT_HIGH_AMOUNT,
        critical_amount: float = DEFAULT_CRITICAL_AMOUNT,
    ) -> None:
        self.matcher = matcher
        self.evidence = evidence
        self.classifier = classifier
        self.severity = severity
        self.department = department
        self.reply = reply
        self.llm = llm

        self.amount_tolerance = amount_tolerance
        self.min_score = min_score
        self.strong_score = strong_score
        self.high_amount = high_amount
        self.critical_amount = critical_amount

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def investigate(self, request: AnalyzeTicketRequest) -> AnalyzeTicketResponse:
        """Run the full investigation pipeline on a validated request."""
        started: float = time.perf_counter()
        ticket_id: str = request.ticket_id

        try:
            return self._run_pipeline(request, started)
        except Exception:  # pragma: no cover - belt-and-braces
            logger.exception(
                "investigator.unhandled_error",
                extra={"extra_data": {"ticket_id": ticket_id}},
            )
            # Fail-safe response — always a valid envelope.
            return AnalyzeTicketResponse(
                ticket_id=ticket_id,
                relevant_transaction_id="",
                evidence_verdict=EvidenceVerdict.INSUFFICIENT_DATA,
                case_type=CaseType.OTHER,
                severity=Severity.MEDIUM,
                department=Department.CUSTOMER_SUPPORT,
                agent_summary=(
                    "Investigation could not be completed automatically; "
                    "manual review required."
                ),
                recommended_next_action=(
                    "Escalate this ticket to a human agent for manual review."
                ),
                customer_reply=(
                    "Thank you for contacting us. A specialist will review "
                    "your case and respond shortly. Please do not share your "
                    "PIN, OTP, or password with anyone."
                ),
                human_review_required=True,
                confidence=0.0,
                reason_codes=[ReasonCode.INSUFFICIENT_DATA],
            )

    # ------------------------------------------------------------------
    # Pipeline steps (private)
    # ------------------------------------------------------------------
    def _run_pipeline(
        self, request: AnalyzeTicketRequest, started: float
    ) -> AnalyzeTicketResponse:
        ticket_id: str = request.ticket_id

        # ---- Step 2-3: Understand complaint + extract entities ----------
        entities: ExtractedEntities = _extract_entities(request.complaint)
        logger.debug(
            "investigator.entities_extracted",
            extra={"extra_data": {"ticket_id": ticket_id, **entities.as_dict()}},
        )

        # ---- Step 4-5: Search history & pick best match -----------------
        match: MatchResult | None = self.matcher.best_match(
            request.transaction_history,
            complaint=request.complaint,
            extracted_amount=entities.amount,
            extracted_phone=entities.phone,
            extracted_merchant=entities.merchant,
            extracted_type=entities.transaction_type,
            tolerance=self.amount_tolerance,
            min_score=self.min_score,
            strong_score=self.strong_score,
        )

        # ---- Step 6: Verify evidence ------------------------------------
        verdict, reason_codes, evidence_meta = self.evidence.evaluate(
            match=match,
            complaint=request.complaint,
            complaint_normalized=entities.complaint_normalized,
            extracted_amount=entities.amount,
            extracted_phone=entities.phone,
            extracted_merchant=entities.merchant,
            extracted_type=entities.transaction_type,
        )

        # ---- Step 7: Case classification -------------------------------
        case_type: CaseType = self.classifier.classify(
            complaint=request.complaint,
            complaint_normalized=entities.complaint_normalized,
            match=match,
            entities=entities,
        )

        # Augment reason codes from the classifier
        reason_codes = self._merge_reason_codes(reason_codes, case_type, match)

        # ---- Step 8: Severity ------------------------------------------
        sev: Severity = self.severity.score(
            case_type=case_type,
            verdict=verdict,
            match=match,
            complaint=request.complaint,
            complaint_normalized=entities.complaint_normalized,
            high_amount=self.high_amount,
            critical_amount=self.critical_amount,
        )

        # ---- Step 9: Department routing --------------------------------
        dept: Department = self.department.route(
            case_type=case_type, severity=sev, match=match
        )

        # ---- Step 10-12: Narrative outputs (LLM -> safety filter) -------
        safe_input = {
            "ticket_id": ticket_id,
            "complaint": request.complaint,
            "language": request.language,
            "channel": request.channel,
            "user_type": request.user_type,
            "campaign_context": request.campaign_context,
            "case_type": case_type.value,
            "severity": sev.value,
            "department": dept.value,
            "verdict": verdict.value,
            "match": evidence_meta,
            "entities": entities.as_dict(),
        }
        agent_summary, next_action, customer_reply = self.reply.generate(
            payload=safe_input,
            llm=self.llm,
        )

        # ---- Step 13: Human review + confidence ------------------------
        human_review: bool = self._needs_human_review(
            case_type=case_type,
            severity=sev,
            verdict=verdict,
            match=match,
            extracted_amount=entities.amount,
            phishing=_looks_like_phishing(entities.complaint_normalized),
        )
        confidence: float = self._compute_confidence(
            match=match, verdict=verdict, human_review=human_review
        )

        response = AnalyzeTicketResponse(
            ticket_id=ticket_id,
            relevant_transaction_id=match.transaction.transaction_id if match else "",
            evidence_verdict=verdict,
            case_type=case_type,
            severity=sev,
            department=dept,
            agent_summary=agent_summary,
            recommended_next_action=next_action,
            customer_reply=customer_reply,
            human_review_required=human_review,
            confidence=confidence,
            reason_codes=reason_codes,
        )

        elapsed_ms: float = (time.perf_counter() - started) * 1000.0
        logger.info(
            "investigator.completed",
            extra={
                "extra_data": {
                    "ticket_id": ticket_id,
                    "duration_ms": round(elapsed_ms, 2),
                    "case_type": case_type.value,
                    "severity": sev.value,
                    "department": dept.value,
                    "verdict": verdict.value,
                    "match_score": getattr(match, "score", None),
                    "human_review_required": human_review,
                    "confidence": confidence,
                }
            },
        )
        return response

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _merge_reason_codes(
        codes: Iterable[ReasonCode],
        case_type: CaseType,
        match: MatchResult | None,
    ) -> list[ReasonCode]:
        """Deduplicate while preserving order; fold in case-type code."""
        out: list[ReasonCode] = []
        seen: set[ReasonCode] = set()
        for c in codes:
            if c not in seen:
                out.append(c)
                seen.add(c)
        if case_type == CaseType.WRONG_TRANSFER and ReasonCode.WRONG_TRANSFER not in seen:
            out.append(ReasonCode.WRONG_TRANSFER)
        if case_type == CaseType.REFUND_REQUEST and ReasonCode.REFUND_REQUESTED not in seen:
            out.append(ReasonCode.REFUND_REQUESTED)
        if (
            case_type == CaseType.PHISHING_OR_SOCIAL_ENGINEERING
            and ReasonCode.PHISHING_SUSPECTED not in seen
        ):
            out.append(ReasonCode.PHISHING_SUSPECTED)
        if match and match.transaction.merchant:
            if ReasonCode.MERCHANT_INVOLVED not in seen:
                out.append(ReasonCode.MERCHANT_INVOLVED)
        if match and match.transaction.type.lower() in {"cash_in", "cash-out"}:
            if ReasonCode.AGENT_INVOLVED not in seen:
                out.append(ReasonCode.AGENT_INVOLVED)
        return out

    @staticmethod
    def _needs_human_review(
        *,
        case_type: CaseType,
        severity: Severity,
        verdict: EvidenceVerdict,
        match: MatchResult | None,
        extracted_amount: float | None,
        phishing: bool,
    ) -> bool:
        """Apply the human-review rules from the spec."""
        if phishing:
            return True
        if case_type == CaseType.WRONG_TRANSFER:
            return True
        if case_type == CaseType.REFUND_REQUEST:
            return True
        if case_type == CaseType.PHISHING_OR_SOCIAL_ENGINEERING:
            return True
        if severity in (Severity.HIGH, Severity.CRITICAL):
            return True
        if extracted_amount is not None and extracted_amount >= 10_000:
            return True
        if verdict == EvidenceVerdict.INCONSISTENT:
            return True
        if verdict == EvidenceVerdict.INSUFFICIENT_DATA:
            # only review if amount is non-trivial
            return extracted_amount is not None and extracted_amount >= 1000
        return False

    @staticmethod
    def _compute_confidence(
        *,
        match: MatchResult | None,
        verdict: EvidenceVerdict,
        human_review: bool,
    ) -> float:
        """Confidence 0..1 based on match strength and review flag."""
        if match is None:
            base: float = 0.30
        else:
            # map score (0..100) -> confidence (0..1) with mild floor
            base = max(0.10, min(0.99, match.score / 100.0))
        if verdict == EvidenceVerdict.INCONSISTENT:
            base *= 0.85
        if verdict == EvidenceVerdict.INSUFFICIENT_DATA:
            base *= 0.65
        if human_review:
            base = min(base, 0.90)
        return round(min(1.0, max(0.0, base)), 2)


# ===========================================================================
# Factory — wires real collaborators
# ===========================================================================
def build_investigator() -> Investigator:
    """Construct a fully-wired :class:`Investigator` from the environment.

    Reads tunable thresholds from environment variables so deployment
    configs can override them without code changes.
    """
    # Local imports avoid a circular import: matcher depends on helpers,
    # helpers depends on nothing in services.
    from app.services.llm_service import build_default_llm_service
    from app.services.reply_generator import build_default_reply_generator

    matcher = TransactionMatcher()
    evidence = EvidenceEngine()
    classifier = Classifier()
    severity = SeverityScorer()
    department = DepartmentRouter()
    safety = SafetyFilter()
    llm = build_default_llm_service()
    reply = build_default_reply_generator(safety=safety, llm=llm)

    return Investigator(
        matcher=matcher,
        evidence=evidence,
        classifier=classifier,
        severity=severity,
        department=department,
        reply=reply,
        llm=llm,
    )


__all__: list[str] = [
    "Investigator",
    "build_investigator",
    "ExtractedEntities",
]
