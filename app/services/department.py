"""Internal routing.

Pick the back-office department that should pick up the ticket. The
mapping is intentionally simple and explained in the README; in a real
FinTech, you'd plug in a rules engine or a routing service.

Routing matrix (first match wins):

* ``CRITICAL`` + phishing      → ``FRAUD_RISK``
* ``PHISHING_OR_SOCIAL_ENG.``  → ``FRAUD_RISK``
* ``UNAUTHORIZED_TRANSACTION`` → ``FRAUD_RISK``
* ``WRONG_TRANSFER``           → ``DISPUTES_AND_RECOVERY``
* ``REFUND_REQUEST``           → ``DISPUTES_AND_RECOVERY``
* ``FAILED_TRANSACTION``       → ``PAYMENTS_OPS``
* large amount (≥ 100,000)     → ``DISPUTES_AND_RECOVERY``
* everything else              → ``CUSTOMER_SUPPORT``
"""

from __future__ import annotations

from dataclasses import dataclass

from app.models.response import CaseType, Department, Severity
from app.services.transaction_matcher import MatchResult


# Tunables
DEFAULT_LARGE_AMOUNT: float = 100_000.0


@dataclass(frozen=True)
class DepartmentTunables:
    """All threshold knobs in one place."""

    large_amount: float = DEFAULT_LARGE_AMOUNT


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class DepartmentRouter:
    """Map a (case_type, severity, match) tuple to a :class:`Department`."""

    def __init__(self, tunables: DepartmentTunables | None = None) -> None:
        self.t = tunables or DepartmentTunables()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def route(
        self,
        *,
        case_type: CaseType,
        severity: Severity,
        match: MatchResult | None,
    ) -> Department:
        """Return the department that should pick up the ticket."""
        # 1. Phishing / social engineering / unauthorized → fraud desk
        if case_type in (
            CaseType.PHISHING_OR_SOCIAL_ENGINEERING,
            CaseType.UNAUTHORIZED_TRANSACTION,
        ):
            return Department.FRAUD_RISK

        # 2. Critical or High severity + fraud-adjacent case → fraud desk
        if severity == Severity.CRITICAL and case_type in (
            CaseType.WRONG_TRANSFER,
            CaseType.REFUND_REQUEST,
            CaseType.FAILED_TRANSACTION,
        ):
            return Department.FRAUD_RISK

        # 3. Wrong transfer / refund → disputes & recovery
        if case_type in (
            CaseType.WRONG_TRANSFER,
            CaseType.REFUND_REQUEST,
        ):
            return Department.DISPUTES_AND_RECOVERY

        # 4. Failed transactions → payments ops
        if case_type == CaseType.FAILED_TRANSACTION:
            # But large-amount failures escalate to disputes
            if match is not None and float(match.transaction.amount) >= self.t.large_amount:
                return Department.DISPUTES_AND_RECOVERY
            return Department.PAYMENTS_OPS

        # 5. Other → customer support
        return Department.CUSTOMER_SUPPORT

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def describe(department: Department) -> str:
        """Human-readable description for logs / debug UI."""
        return {
            Department.FRAUD_RISK: "Fraud & Risk team (phishing, unauthorized, fraud-adjacent critical cases)",
            Department.DISPUTES_AND_RECOVERY: "Disputes & Recovery (wrong-transfer / refund / high-value failure)",
            Department.PAYMENTS_OPS: "Payments Ops (failed transactions, settlement issues)",
            Department.CUSTOMER_SUPPORT: "Customer Support (general inquiries)",
        }.get(department, department.value)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_default_department_router() -> DepartmentRouter:
    """Return a production :class:`DepartmentRouter`."""
    return DepartmentRouter()


__all__: list[str] = [
    "DepartmentRouter",
    "DepartmentTunables",
    "build_default_department_router",
]
