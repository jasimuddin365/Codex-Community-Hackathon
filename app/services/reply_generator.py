"""Reply generator.

Three pieces of text come out of every investigation:

* ``agent_summary``       — professional internal note for the agent UI.
* ``recommended_next_action`` — short imperative, e.g. "Escalate to fraud desk".
* ``customer_reply``      — the *only* piece the customer will read.

Generation strategy:

1.  If the configured :class:`LLMService` is available (OpenAI key set,
    circuit breaker closed, latency budget remaining) we let it draft
    all three fields from the structured payload.
2.  Otherwise we fall back to a deterministic template engine
    (the *Rule Engine*). The templates are designed to be safe by
    construction — they never invent numbers, never promise a refund.
3.  ``customer_reply`` is *always* passed through :class:`SafetyFilter`
    before being returned to the caller.

The split between LLM and templates is by design: even with GPT-quality
generation, the templates are what the customer actually receives in the
default mode. They are deliberately formulaic to be auditable.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping

from app.services.safety import SafetyFilter, SafetyReport
from app.services.llm_service import LLMService
from app.utils.helpers import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
DEFAULT_AGENT_NOTE_MAX: int = 600
DEFAULT_NEXT_ACTION_MAX: int = 220
DEFAULT_CUSTOMER_REPLY_MAX: int = 500


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
class ReplyGenerator:
    """Generate the three narrative fields and route them through safety."""

    def __init__(
        self,
        *,
        safety: SafetyFilter,
        llm: LLMService,
        agent_note_max: int = DEFAULT_AGENT_NOTE_MAX,
        next_action_max: int = DEFAULT_NEXT_ACTION_MAX,
        customer_reply_max: int = DEFAULT_CUSTOMER_REPLY_MAX,
    ) -> None:
        self.safety = safety
        self.llm = llm
        self.agent_note_max = agent_note_max
        self.next_action_max = next_action_max
        self.customer_reply_max = customer_reply_max

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate(
        self,
        *,
        payload: Mapping[str, Any],
        llm: LLMService | None = None,
    ) -> tuple[str, str, str]:
        """Return ``(agent_summary, next_action, customer_reply)``.

        *payload* is the structured context assembled by the investigator.
        ``llm`` defaults to ``self.llm``; passing it explicitly makes
        the function easier to stub in tests.
        """
        chosen_llm: LLMService = llm if llm is not None else self.llm

        try:
            draft: tuple[str, str, str] | None = chosen_llm.generate_narrative(
                dict(payload)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "reply.llm_failed",
                extra={"extra_data": {"ticket_id": payload.get("ticket_id"),
                                       "error": str(exc)}},
            )
            draft = None

        if draft is None or any(not d for d in draft):
            draft = _template_narrative(payload)

        summary, next_action, customer_reply = draft

        summary = _truncate(summary, self.agent_note_max)
        next_action = _truncate(next_action, self.next_action_max)

        report: SafetyReport = self.safety.filter(customer_reply or "")
        return (
            summary.strip(),
            next_action.strip(),
            report.text.strip(),
        )

    def describe_safety(self, text: str) -> dict[str, Any]:
        """Re-run the safety filter on arbitrary text and report findings."""
        return self.safety.filter(text).as_dict()


# ---------------------------------------------------------------------------
# Templates — used by the rule-engine fallback
# ---------------------------------------------------------------------------
def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rstrip()
    return cut + "…"


def _money(value: Any) -> str:
    """Format a numeric amount as ``BDT 1,000.00`` (or empty if unknown)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    return f"BDT {v:,.2f}"


def _case_type_label(case_type: Any) -> str:
    return str(case_type).replace("_", " ").strip().title()


def _template_agent_summary(p: Mapping[str, Any]) -> str:
    case = _case_type_label(p.get("case_type", "other"))
    severity = str(p.get("severity", "")).title()
    verdict = str(p.get("verdict", "")).replace("_", " ").title()
    department = str(p.get("department", "")).replace("_", " ").title()

    entities: dict[str, Any] = dict(p.get("entities") or {})
    mention = _money(entities.get("amount")) or "no amount"
    phone = entities.get("phone") or "no phone"
    merchant = entities.get("merchant") or "no merchant"
    type_hint = entities.get("transaction_type") or "unknown type"

    match = dict(p.get("match") or {})
    txn_id = match.get("transaction_id") or "no matched transaction"
    score = match.get("score")
    score_str = (
        f"{float(score):.1f}/100" if isinstance(score, (int, float)) else "n/a"
    )

    return (
        f"Case type: {case} ({severity}). "
        f"Evidence verdict: {verdict}. "
        f"Routed to: {department}. "
        f"Customer mentioned: {mention}, phone {phone}, merchant {merchant}, "
        f"type {type_hint}. "
        f"Best-matching transaction: {txn_id} (score {score_str}). "
        f"Complaint language: {p.get('language', 'unspecified')}; "
        f"channel: {p.get('channel', 'unspecified')}."
    )


def _template_next_action(p: Mapping[str, Any]) -> str:
    case = str(p.get("case_type", "other"))
    severity = str(p.get("severity", "medium"))
    verdict = str(p.get("verdict", "insufficient_data"))
    department = str(p.get("department", "customer_support")).replace("_", " ")
    entities = dict(p.get("entities") or {})
    amount = entities.get("amount")

    # Phishing / unauthorized — never read the message content to the agent.
    if case == "phishing_or_social_engineering":
        return (
            "Do NOT contact the customer using any link, OTP, or PIN they sent. "
            "Mark this account for fraud-desk review and add a watch-flag for "
            "24 hours. Do not transfer or refund until verified."
        )
    if case == "unauthorized_transaction":
        return (
            "Freeze any further outbound transfers from this account pending "
            "fraud-desk verification. Pull the last 7 days of login IPs and "
            "device fingerprints; prepare a chargeback packet."
        )
    if case == "wrong_transfer":
        return (
            "Open a wrong-transfer recovery case. Send the recipient a recovery "
            "request; if they decline within 48h escalate to disputes. "
            "Do not promise the customer any timeline."
        )
    if case == "refund_request":
        if verdict == "consistent":
            return (
                "Verify the matching transaction and the merchant refund policy, "
                "then escalate to disputes for processing. Do not commit to the "
                "customer on a specific amount until approved."
            )
        return (
            "Confirm the requested transaction against the customer's history; "
            "if it cannot be located, escalate to disputes for further checks."
        )
    if case == "failed_transaction":
        if verdict == "inconsistent":
            return (
                "Escalate to payments-ops for settlement investigation. Pull the "
                "gateway logs for the matched transaction; do not refund until "
                "the gateway confirms the original failure."
            )
        return (
            "Verify the transaction status with the upstream gateway and "
            "respond to the customer once confirmed."
        )

    # Fallback
    if severity in ("high", "critical"):
        return (
            f"Review within the hour. Route to {department} after gathering "
            "any missing transaction identifiers."
        )
    if amount and amount >= 10_000:
        return f"Route to {department}; verify the matched transaction before responding."
    return f"Route to {department} for normal handling."


def _template_customer_reply(p: Mapping[str, Any]) -> str:
    case = str(p.get("case_type", "other"))
    verdict = str(p.get("verdict", "insufficient_data"))
    entities = dict(p.get("entities") or {})
    amount = _money(entities.get("amount"))
    phone = entities.get("phone")
    match = dict(p.get("match") or {})
    txn_id = match.get("transaction_id")

    # 1. Phishing — short, no details, push to in-app/branch.
    if case == "phishing_or_social_engineering":
        return (
            "We have flagged your account for review. A fraud specialist "
            "will contact you through the in-app inbox — never share your "
            "PIN, OTP, or password with anyone. Please do not click any "
            "links or call numbers received via SMS or messaging apps."
        )

    # 2. Unauthorized — reassure + safety reminder.
    if case == "unauthorized_transaction":
        return (
            "We have received your report and our fraud team will review "
            "your account. No further action is required from your side "
            "right now. Please do not share your PIN, OTP, or password "
            "with anyone — we will never ask for them."
        )

    # 3. Wrong transfer.
    if case == "wrong_transfer":
        suffix = (
            f" for the {amount} you mentioned" if amount else ""
        )
        return (
            f"Thank you for letting us know{suffix}. We have opened a "
            "recovery case. Please note that the outcome depends on the "
            "recipient's cooperation and our terms of service, so we are "
            "unable to promise a timeline. We will keep you updated."
        )

    # 4. Refund request.
    if case == "refund_request":
        if verdict == "consistent" and txn_id:
            return (
                f"Thank you for your patience. We are reviewing the "
                f"transaction ({txn_id}) and the merchant's refund "
                "policy. We will contact you with the outcome once the "
                "review is complete. We are not able to commit to a "
                "specific amount or timeline at this stage."
            )
        return (
            "Thank you for your patience. We could not immediately locate "
            "the transaction you mentioned. A specialist will follow up "
            "to verify the details and assist you further."
        )

    # 5. Failed transaction.
    if case == "failed_transaction":
        return (
            "Thank you for reaching out. We are checking the transaction "
            "with our payments team and will get back to you as soon as "
            "we have confirmation. Please do not retry the transaction "
            "until you hear from us."
        )

    # 6. Generic.
    if phone and txn_id:
        return (
            f"Thank you for contacting us. We are reviewing your recent "
            f"transaction ({txn_id}) and will respond shortly."
        )
    return (
        "Thank you for contacting us. We are reviewing your case and "
        "will get back to you shortly. Please do not share your PIN, "
        "OTP, or password with anyone."
    )


def _template_narrative(
    payload: Mapping[str, Any],
) -> tuple[str, str, str]:
    """Build all three pieces via templates — the rule-engine fallback."""
    return (
        _template_agent_summary(payload),
        _template_next_action(payload),
        _template_customer_reply(payload),
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_default_reply_generator(
    *, safety: SafetyFilter, llm: LLMService
) -> ReplyGenerator:
    """Return a production :class:`ReplyGenerator`.

    Honours env vars:

    * ``REPLY_AGENT_MAX``        — max agent-note length
    * ``REPLY_NEXT_ACTION_MAX``  — max next-action length
    * ``REPLY_CUSTOMER_MAX``     — max customer-reply length
    """
    try:
        agent_max: int = int(os.getenv("REPLY_AGENT_MAX", str(DEFAULT_AGENT_NOTE_MAX)))
    except ValueError:
        agent_max = DEFAULT_AGENT_NOTE_MAX
    try:
        next_max: int = int(os.getenv("REPLY_NEXT_ACTION_MAX", str(DEFAULT_NEXT_ACTION_MAX)))
    except ValueError:
        next_max = DEFAULT_NEXT_ACTION_MAX
    try:
        cust_max: int = int(os.getenv("REPLY_CUSTOMER_MAX", str(DEFAULT_CUSTOMER_REPLY_MAX)))
    except ValueError:
        cust_max = DEFAULT_CUSTOMER_REPLY_MAX

    return ReplyGenerator(
        safety=safety,
        llm=llm,
        agent_note_max=agent_max,
        next_action_max=next_max,
        customer_reply_max=cust_max,
    )


__all__: list[str] = ["ReplyGenerator", "build_default_reply_generator"]
