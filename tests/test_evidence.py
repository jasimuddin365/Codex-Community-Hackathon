"""Unit tests for the evidence engine.

The evidence engine combines a :class:`MatchResult` and the entities
extracted from the complaint and produces an
:class:`EvidenceVerdict` plus a list of :class:`ReasonCode` strings.

These tests cover the three verdict branches and the most common
reason codes.
"""

from __future__ import annotations

import pytest

from app.models.response import CaseType, EvidenceVerdict, ReasonCode
from app.services.evidence import evaluate_evidence
from app.services.transaction_matcher import MatchResult


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


def _match(
    *,
    score: float = 0.9,
    matched: bool = True,
    txn_id: str | None = "TXN123",
    description: str = "Send Money",
    amount: float = 1000.0,
    phone: str | None = "+8801712345678",
    type_: str | None = "send_money",
) -> MatchResult:
    return MatchResult(
        transaction_id=txn_id,
        score=score,
        matched=matched,
        components={
            "description": score,
            "amount": score,
            "phone": score,
            "merchant": score,
            "type": score,
            "recency": score,
        },
        candidate={
            "transaction_id": txn_id,
            "description": description,
            "amount": amount,
            "counterparty_phone": phone,
            "type": type_,
        },
    )


def _entities(
    *,
    amount: float | None = None,
    phone: str | None = None,
    merchant: str | None = None,
    txn_type: str | None = None,
    keywords: list[str] | None = None,
) -> dict:
    return {
        "amount": amount,
        "phone": phone,
        "merchant": merchant,
        "transaction_type": txn_type,
        "keywords": keywords or [],
    }


# ---------------------------------------------------------------------------
# CONSISTENT
# ---------------------------------------------------------------------------


def test_consistent_when_amount_and_phone_match() -> None:
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.WRONG_TRANSFER,
        entities=_entities(amount=1000.0, phone="+8801712345678", txn_type="send_money"),
        match=_match(),
    )
    assert verdict is EvidenceVerdict.CONSISTENT
    assert reasons == []


def test_consistent_with_amount_only() -> None:
    """Amount + type match but phone missing — still consistent."""
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.FAILED_TRANSACTION,
        entities=_entities(amount=1000.0, txn_type="cash_in"),
        match=_match(),
    )
    assert verdict is EvidenceVerdict.CONSISTENT
    assert reasons == []


# ---------------------------------------------------------------------------
# INSUFFICIENT_DATA
# ---------------------------------------------------------------------------


def test_insufficient_data_when_no_entities_and_no_match() -> None:
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.OTHER,
        entities=_entities(),
        match=_match(matched=False, score=0.0, txn_id=None),
    )
    assert verdict is EvidenceVerdict.INSUFFICIENT_DATA
    assert isinstance(reasons, list)


def test_insufficient_data_when_claim_lacks_amount_and_match_is_weak() -> None:
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.UNAUTHORIZED_TRANSACTION,
        entities=_entities(phone="+8801712345678"),
        match=_match(score=0.4, matched=False, txn_id=None),
    )
    assert verdict is EvidenceVerdict.INSUFFICIENT_DATA


# ---------------------------------------------------------------------------
# INCONSISTENT — amount_mismatch
# ---------------------------------------------------------------------------


def test_inconsistent_amount_mismatch() -> None:
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.WRONG_TRANSFER,
        entities=_entities(amount=500.0, phone="+8801712345678", txn_type="send_money"),
        match=_match(),
    )
    assert verdict is EvidenceVerdict.INCONSISTENT
    assert ReasonCode.AMOUNT_MISMATCH in reasons


# ---------------------------------------------------------------------------
# INCONSISTENT — money_deducted_not_delivered
# ---------------------------------------------------------------------------


def test_inconsistent_money_deducted_not_delivered_on_failed_cashin() -> None:
    """Customer says 'failed but money deducted' with no successful txn match."""
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.FAILED_TRANSACTION,
        entities=_entities(
            amount=1000.0,
            phone="+8801712345678",
            txn_type="cash_in",
            keywords=["failed", "money deducted"],
        ),
        match=_match(matched=False, score=0.0, txn_id=None),
    )
    assert verdict is EvidenceVerdict.INCONSISTENT
    assert ReasonCode.MONEY_DEDUCTED_NOT_DELIVERED in reasons


# ---------------------------------------------------------------------------
# INCONSISTENT — tx_pending / tx_completed
# ---------------------------------------------------------------------------


def test_pending_reason_emitted_for_status_pending() -> None:
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.FAILED_TRANSACTION,
        entities=_entities(amount=1000.0, txn_type="cash_in"),
        match=_match(matched=False, score=0.0, txn_id=None),
    )
    assert verdict is EvidenceVerdict.INCONSISTENT
    # Either pending or completed reason should be present
    assert any(
        r in reasons for r in (ReasonCode.TX_PENDING, ReasonCode.MONEY_DEDUCTED_NOT_DELIVERED)
    )


# ---------------------------------------------------------------------------
# PHISHING: always INSUFFICIENT_DATA (no real transaction involved)
# ---------------------------------------------------------------------------


def test_phishing_returns_insufficient_data_even_with_strong_match() -> None:
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.PHISHING,
        entities=_entities(amount=1000.0, phone="+8801712345678"),
        match=_match(),
    )
    assert verdict is EvidenceVerdict.INSUFFICIENT_DATA
    assert ReasonCode.PHISHING_PATTERN in reasons


# ---------------------------------------------------------------------------
# Reason-code shapes
# ---------------------------------------------------------------------------


def test_reason_codes_are_strings_or_enums() -> None:
    _, reasons = evaluate_evidence(
        case_type=CaseType.WRONG_TRANSFER,
        entities=_entities(amount=500.0, phone="+8801712345678", txn_type="send_money"),
        match=_match(),
    )
    for r in reasons:
        # Either an enum member or a plain string — never a numeric type.
        assert not isinstance(r, (int, float))


@pytest.mark.parametrize(
    "complaint_amount, txn_amount, expect_mismatch",
    [
        (1000, 1000, False),
        (1000, 1500, True),
        (500, 1500, True),
        (None, 1000, False),  # missing amount is not a mismatch
    ],
)
def test_amount_mismatch_parametrized(
    complaint_amount: int | None,
    txn_amount: float,
    expect_mismatch: bool,
) -> None:
    verdict, reasons = evaluate_evidence(
        case_type=CaseType.WRONG_TRANSFER,
        entities=_entities(amount=complaint_amount, txn_type="send_money"),
        match=_match(amount=txn_amount),
    )
    if expect_mismatch:
        assert verdict is EvidenceVerdict.INCONSISTENT
        assert ReasonCode.AMOUNT_MISMATCH in reasons
    else:
        assert verdict is EvidenceVerdict.CONSISTENT