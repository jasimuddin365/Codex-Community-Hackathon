"""Unit tests for the deterministic rule-based classifier.

The classifier assigns a :class:`CaseType` to a complaint based on
keyword and entity signals in English and Bangla. These tests pin the
priority order (phishing > wrong_transfer > refund > unauthorized >
failed > other) and exercise both languages.
"""

from __future__ import annotations

import pytest

from app.models.response import CaseType
from app.services.classifier import classify, extract_keywords


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def empty_entities() -> dict:
    return {
        "amount": None,
        "phone": None,
        "merchant": None,
        "transaction_type": None,
        "keywords": [],
    }


# ---------------------------------------------------------------------------
# English classification
# ---------------------------------------------------------------------------


def test_classifies_phishing_in_english(empty_entities: dict) -> None:
    case, conf, _ = classify(
        "I got a call asking for my OTP and PIN to verify my account",
        empty_entities,
    )
    assert case is CaseType.PHISHING
    assert conf >= 0.6


def test_classifies_wrong_transfer_in_english(empty_entities: dict) -> None:
    case, conf, _ = classify(
        "I sent 1000 BDT to the wrong number by mistake",
        empty_entities,
    )
    assert case is CaseType.WRONG_TRANSFER
    assert conf >= 0.6


def test_classifies_refund_in_english(empty_entities: dict) -> None:
    case, conf, _ = classify(
        "I was charged twice for the same order, please refund me",
        empty_entities,
    )
    assert case is CaseType.REFUND_REQUEST
    assert conf >= 0.5


def test_classifies_unauthorized_in_english(empty_entities: dict) -> None:
    case, conf, _ = classify(
        "Someone used my card without my permission, an agent took my money",
        empty_entities,
    )
    assert case is CaseType.UNAUTHORIZED_TRANSACTION
    assert conf >= 0.6


def test_classifies_failed_cashin_in_english(empty_entities: dict) -> None:
    case, conf, _ = classify(
        "My cash-in failed but money was deducted from my bank",
        empty_entities,
    )
    assert case is CaseType.FAILED_TRANSACTION
    assert conf >= 0.6


def test_falls_back_to_other(empty_entities: dict) -> None:
    case, conf, reasons = classify(
        "Hello, I would like to know my account balance.",
        empty_entities,
    )
    assert case is CaseType.OTHER
    assert 0.0 <= conf <= 1.0
    assert isinstance(reasons, list)


# ---------------------------------------------------------------------------
# Bangla classification
# ---------------------------------------------------------------------------


def test_classifies_wrong_transfer_in_bangla(empty_entities: dict) -> None:
    case, _, _ = classify(
        "আমি ভুল নম্বরে ১০০০ টাকা পাঠিয়ে ফেলেছি",
        empty_entities,
    )
    assert case is CaseType.WRONG_TRANSFER


def test_classifies_unauthorized_in_bangla(empty_entities: dict) -> None:
    case, _, _ = classify(
        "একজন এজেন্ট আমার কাছ থেকে টাকা নিয়ে নিয়েছে",
        empty_entities,
    )
    assert case is CaseType.UNAUTHORIZED_TRANSACTION


def test_classifies_failed_cashin_in_bangla(empty_entities: dict) -> None:
    case, _, _ = classify(
        "ক্যাশ ইন ব্যর্থ হয়েছে কিন্তু টাকা কেটে নেওয়া হয়েছে",
        empty_entities,
    )
    assert case is CaseType.FAILED_TRANSACTION


def test_classifies_phishing_in_bangla(empty_entities: dict) -> None:
    case, _, _ = classify(
        "একজন আমাকে ফোন করে ওটিপি এবং পিন চেয়েছে",
        empty_entities,
    )
    assert case is CaseType.PHISHING


# ---------------------------------------------------------------------------
# Priority / interaction tests
# ---------------------------------------------------------------------------


def test_phishing_beats_wrong_transfer(empty_entities: dict) -> None:
    """Phishing signal must win over a weaker wrong-transfer hint."""
    case, _, _ = classify(
        "I typed my PIN into a phishing page and then tried to send money",
        empty_entities,
    )
    assert case is CaseType.PHISHING


def test_unauthorized_beats_failed_when_both_signals(empty_entities: dict) -> None:
    case, _, _ = classify(
        "Money was deducted but an agent in a fake call took my money",
        empty_entities,
    )
    assert case is CaseType.UNAUTHORIZED_TRANSACTION


def test_extract_keywords_returns_lowercase_tokens() -> None:
    kws = extract_keywords("OTP, Otp, Refund, refund")
    assert "otp" in kws
    assert "refund" in kws
    # duplicates collapsed
    assert kws.count("otp") == 1


def test_classifier_returns_reasons_list(empty_entities: dict) -> None:
    _, _, reasons = classify(
        "I sent 1000 to the wrong number by mistake",
        empty_entities,
    )
    assert isinstance(reasons, list)
    assert reasons, "expected at least one human-readable reason"


@pytest.mark.parametrize(
    "complaint, expected",
    [
        ("send money to wrong number", CaseType.WRONG_TRANSFER),
        ("cash in failed but money deducted", CaseType.FAILED_TRANSACTION),
        ("I want a refund for duplicate charge", CaseType.REFUND_REQUEST),
    ],
)
def test_classifier_parametrized(
    complaint: str, expected: CaseType, empty_entities: dict
) -> None:
    case, _, _ = classify(complaint, empty_entities)
    assert case is expected