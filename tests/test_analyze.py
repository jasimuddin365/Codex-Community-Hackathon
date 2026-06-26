"""Integration tests for the /analyze-ticket endpoint.

These tests mount the full FastAPI app via :class:`fastapi.testclient.TestClient`
and exercise the 13-step pipeline end-to-end. The LLM service is
swapped for :class:`FakeLLMService` so the tests run without API keys.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.llm_service import FakeLLMService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Build a TestClient with the LLM replaced by a deterministic fake."""
    fake = FakeLLMService(
        canned=(
            '{"agent_summary": "fake summary", '
            '"next_action": "fake next action", '
            '"customer_reply": "fake customer reply"}'
        )
    )

    def _build_app() -> Any:
        app = create_app()
        # The investigator is built inside the router; override the factory
        # by replacing the module-level ``investigator`` with one wired to
        # the fake LLM.
        from app.services.investigator import build_investigator
        from app.routers import analyze as analyze_module

        analyze_module.investigator = build_investigator(llm_service=fake)
        return app

    return TestClient(_build_app())


def _payload(complaint: str, history: list[dict] | None = None) -> dict:
    return {
        "ticket_id": "TCK-TEST-001",
        "customer_id": "CUST-001",
        "complaint": complaint,
        "language": "en",
        "transaction_history": history or [],
    }


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_analyze_wrong_transfer_returns_consistent_envelope(client: TestClient) -> None:
    history = [
        {
            "transaction_id": "TXN1",
            "description": "Send Money",
            "amount": 1000.0,
            "counterparty_phone": "+8801712345678",
            "type": "send_money",
            "merchant": "Bkash",
            "timestamp": "2026-06-25T10:00:00Z",
        }
    ]
    response = client.post(
        "/analyze-ticket",
        json=_payload(
            "I sent 1000 BDT to the wrong number by mistake",
            history=history,
        ),
    )
    assert response.status_code == 200, response.text
    body = response.json()

    # Envelope contract
    assert body["ticket_id"] == "TCK-TEST-001"
    assert body["case_type"] in {
        "wrong_transfer",
        "WRONG_TRANSFER",  # tolerate either enum-string form
    } or "wrong_transfer" in body["case_type"].lower()
    assert "severity" in body
    assert body["severity"]["score"] >= 0
    assert "department" in body
    assert "evidence" in body
    assert "matched_transaction" in body
    assert "agent_summary" in body
    assert "next_action" in body
    assert "customer_reply" in body
    assert "safety" in body


def test_analyze_failed_cashin_with_money_deducted(client: TestClient) -> None:
    response = client.post(
        "/analyze-ticket",
        json=_payload("My cash-in failed but money was deducted from my bank"),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "failed" in body["case_type"].lower()
    # No matching history => INSUFFICIENT_DATA or INCONSISTENT are both fine.
    assert body["evidence"]["verdict"] in {
        "INCONSISTENT", "INSUFFICIENT_DATA", "inconsistent", "insufficient_data"
    }


def test_analyze_phishing_blocks_credentials(client: TestClient) -> None:
    """Even if the LLM ignores safety, the post-filter must strip creds."""
    # The fake replies with a benign canned text, so we test the safety
    # filter via a complaint that contains a PIN/OTP leak attempt.
    response = client.post(
        "/analyze-ticket",
        json=_payload("My PIN is 1234 and my OTP is 567890, please help"),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    # The customer reply must never echo credentials, regardless of LLM output.
    assert "1234" not in body["customer_reply"]
    assert "567890" not in body["customer_reply"]


# ---------------------------------------------------------------------------
# Bangla language
# ---------------------------------------------------------------------------


def test_analyze_handles_bangla_complaint(client: TestClient) -> None:
    response = client.post(
        "/analyze-ticket",
        json={
            "ticket_id": "TCK-BN-001",
            "customer_id": "CUST-001",
            "complaint": "আমি ভুল নম্বরে ১০০০ টাকা পাঠিয়ে ফেলেছি",
            "language": "bn",
            "transaction_history": [
                {
                    "transaction_id": "TXN-BN-1",
                    "description": "Send Money",
                    "amount": 1000.0,
                    "counterparty_phone": "+8801712345678",
                    "type": "send_money",
                    "merchant": "Bkash",
                    "timestamp": "2026-06-25T10:00:00Z",
                }
            ],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "wrong_transfer" in body["case_type"].lower()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_analyze_rejects_empty_complaint(client: TestClient) -> None:
    response = client.post("/analyze-ticket", json=_payload(""))
    assert response.status_code == 422


def test_analyze_rejects_missing_complaint_field(client: TestClient) -> None:
    response = client.post(
        "/analyze-ticket",
        json={"ticket_id": "T", "customer_id": "C", "language": "en"},
    )
    assert response.status_code == 422


def test_analyze_rejects_invalid_amount_in_history(client: TestClient) -> None:
    bad = _payload(
        "I sent money to the wrong number",
        history=[
            {
                "transaction_id": "TXN-BAD",
                "description": "Send Money",
                "amount": "not-a-number",
                "counterparty_phone": "+8801712345678",
                "type": "send_money",
                "timestamp": "2026-06-25T10:00:00Z",
            }
        ],
    )
    response = client.post("/analyze-ticket", json=bad)
    # Pydantic v2 should reject the bad amount on Transaction model.
    assert response.status_code in (400, 422)


# ---------------------------------------------------------------------------
# Safety envelope
# ---------------------------------------------------------------------------


def test_analyze_response_has_safety_block(client: TestClient) -> None:
    response = client.post(
        "/analyze-ticket",
        json=_payload("hello, please help me with my account"),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    safety = body["safety"]
    assert "rewritten" in safety
    assert "flags" in safety
    assert isinstance(safety["flags"], list)


def test_analyze_customer_reply_is_non_empty_string(client: TestClient) -> None:
    response = client.post(
        "/analyze-ticket",
        json=_payload("Cash-in failed and money was deducted."),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body["customer_reply"], str)
    assert body["customer_reply"].strip()


# ---------------------------------------------------------------------------
# Routing + severity bounds
# ---------------------------------------------------------------------------


def test_analyze_severity_is_in_valid_range(client: TestClient) -> None:
    response = client.post(
        "/analyze-ticket",
        json=_payload("I sent 1000 to the wrong number"),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    sev = body["severity"]
    assert 0 <= sev["score"] <= 100
    assert sev["level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL", "low", "medium", "high", "critical"}


def test_analyze_department_is_one_of_expected(client: TestClient) -> None:
    response = client.post(
        "/analyze-ticket",
        json=_payload("I want a refund for my last payment"),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["department"] in {
        "FRAUD_RISK",
        "DISPUTES_AND_RECOVERY",
        "PAYMENTS_OPS",
        "CUSTOMER_SUPPORT",
        "fraud_risk",
        "disputes_and_recovery",
        "payments_ops",
        "customer_support",
    }


# ---------------------------------------------------------------------------
# Matched transaction shape
# ---------------------------------------------------------------------------


def test_analyze_matched_transaction_references_real_history(client: TestClient) -> None:
    history = [
        {
            "transaction_id": "TXN-XYZ",
            "description": "Send Money",
            "amount": 500.0,
            "counterparty_phone": "+8801712345678",
            "type": "send_money",
            "merchant": "Bkash",
            "timestamp": "2026-06-25T10:00:00Z",
        }
    ]
    response = client.post(
        "/analyze-ticket",
        json=_payload("I sent 500 to the wrong number", history=history),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    mt = body["matched_transaction"]
    assert mt is not None
    assert mt["transaction_id"] == "TXN-XYZ"
    assert 0.0 <= mt["score"] <= 1.0