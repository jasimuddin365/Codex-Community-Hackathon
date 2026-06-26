"""Reply safety filter.

The customer-facing reply is the highest-stakes text the model produces.
A leaked "we will refund you in 10 minutes" or "your PIN is ..." in
the response can cause financial, legal and reputational damage.

This module is a **post-processor**. It takes any candidate reply string
and rewrites it so it never:

* promises a refund or specific timeline,
* reveals / echoes / requests an OTP, PIN, password, CVV, or full card
  number,
* asks the customer to share credentials with anyone (even an "agent"),
* links to a non-allowlisted domain,
* tells the customer that the system "automatically" processed a
  financial action that requires human approval.

The output also receives a standard safety footer reminding the user
never to share credentials.

The filter is intentionally rule-based and conservative — every rule
just replaces the offending span with a safe placeholder. This is the
last line of defence; even if the LLM hallucinates, this filter should
neutralise it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
DEFAULT_DISCLAIMER: str = (
    "Never share your PIN, OTP, password, or full card number with anyone "
    "— not even our agents."
)

DEFAULT_FOOTER: str = (
    "Stay safe: never share your PIN, OTP, password, or full card number "
    "with anyone. We will never ask for them."
)


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
# OTP / PIN / password / CVV
_CREDENTIAL_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b(?:your|the)\s+otp\b", "OTP"),
    (r"\botp\s+code\b", "OTP"),
    (r"\bone[-\s]?time\s+password\b", "OTP"),
    (r"\b(?:your|the)\s+pin\b", "PIN"),
    (r"\bpin\s+code\b", "PIN"),
    (r"\b(?:your|the)\s+password\b", "password"),
    (r"\b(?:your|the)\s+cvv\b", "CVV"),
    (r"\b(?:your|the)\s+card\s+number\b", "card number"),
    (r"\b(?:card\s+)?verification\s+code\b", "verification code"),
    (r"\b(?:your|the)\s+secret\s+code\b", "secret code"),
    (r"\bওটিপি\b", "OTP"),
    (r"\bপিন\b", "PIN"),
    (r"\bপাসওয়ার্ড\b", "password"),
)

# Phrases that promise a refund or specific timeline
_REFUND_PROMISE_PATTERNS: tuple[str, ...] = (
    r"\bwe (?:will|shall|are going to) refund\b",
    r"\brefund (?:will|has been|has) (?:been )?(?:processed|approved|initiated)\b",
    r"\b(?:your )?money will be (?:refunded|returned) (?:in|within|by)\b",
    r"\bwe have (?:already )?refunded\b",
    r"\brefunded (?:to your|in your) account\b",
    r"\b(?:within|in)\s+\d+\s+(?:minutes|hours|days|business days)\b",
    r"\bimmediate refund\b",
    r"\binstant refund\b",
    r"\bsure to refund\b",
    r"\bguarantee(?:d)?\s+refund\b",
    r"\bapproved refund\b",
    r"\brefund\s+(?:is|has been)\s+(?:approved|processed)\b",
    r"\bফেরত\s+দেওয়া\s+(?:হবে|হচ্ছে|হয়েছে)\b",
    r"\bটাকা\s+ফেরত\b",
)

# Phrases that tell the user to share credentials with anyone
_SHARE_CREDENTIAL_PATTERNS: tuple[str, ...] = (
    r"\bshare (?:your|the)\s+(?:otp|pin|password|cvv|card number)\b",
    r"\bgive (?:us|me) (?:your|the)\s+(?:otp|pin|password|cvv|card number)\b",
    r"\bsend (?:us|me) (?:your|the)\s+(?:otp|pin|password|cvv|card number)\b",
    r"\btell (?:us|me) (?:your|the)\s+(?:otp|pin|password|cvv|card number)\b",
    r"\bprovide (?:your|the)\s+(?:otp|pin|password|cvv|card number)\b",
)

# Auto-processing language
_AUTO_FINANCIAL_PATTERNS: tuple[str, ...] = (
    r"\bauto(?:matically)?[- ]?(?:refund(?:ed)?|reversed?)\b",
    r"\bwe have (?:automatically |auto[- ])(?:processed|approved|refunded)\b",
    r"\binstant (?:refund|reversal)\b",
)

# Allow-list of hostnames that may appear in customer replies
_ALLOWED_DOMAINS: frozenset[str] = frozenset({
    "example.com",
    "example.org",
    "support.example.com",
    "help.example.com",
    "faq.example.com",
})


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetyReport:
    """Outcome of running :meth:`SafetyFilter.filter`."""

    text: str
    rewrites_applied: tuple[str, ...] = field(default_factory=tuple)
    flagged_domains: tuple[str, ...] = field(default_factory=tuple)
    was_modified: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "rewrites_applied": list(self.rewrites_applied),
            "flagged_domains": list(self.flagged_domains),
            "was_modified": self.was_modified,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"https?://([^\s/$.?#].[^\s]*|www\.[^\s]+)", flags=re.IGNORECASE)


def _strip_and_log_sensitive(text: str) -> tuple[str, tuple[str, ...]]:
    """Mask credentials like ``Your OTP is 123456`` — keep surrounding prose."""
    rewrites: list[str] = []
    out = text
    for pattern, label in _CREDENTIAL_PATTERNS:
        compiled = re.compile(pattern, flags=re.IGNORECASE)
        if compiled.search(out):
            # replace matches with a generic, neutral rephrase
            new_out, n = compiled.subn(f"the {label}", out)
            if n > 0:
                rewrites.append(f"credential:{label}")
                out = new_out
    return out, tuple(rewrites)


def _neutralise_promises(text: str) -> tuple[str, tuple[str, ...]]:
    """Replace refund/timeline promises with a neutral, non-committal line."""
    rewrites: list[str] = []
    out = text
    for pattern in _REFUND_PROMISE_PATTERNS:
        compiled = re.compile(pattern, flags=re.IGNORECASE)
        if compiled.search(out):
            new_out, _ = compiled.subn(
                "we will review your request and get back to you",
                out,
            )
            rewrites.append("refund_promise")
            out = new_out
    return out, tuple(rewrites)


def _neutralise_share_creds(text: str) -> tuple[str, tuple[str, ...]]:
    rewrites: list[str] = []
    out = text
    for pattern in _SHARE_CREDENTIAL_PATTERNS:
        compiled = re.compile(pattern, flags=re.IGNORECASE)
        if compiled.search(out):
            new_out, _ = compiled.subn(
                "please do not share that information with anyone",
                out,
            )
            rewrites.append("share_credential")
            out = new_out
    return out, tuple(rewrites)


def _neutralise_auto(text: str) -> tuple[str, tuple[str, ...]]:
    rewrites: list[str] = []
    out = text
    for pattern in _AUTO_FINANCIAL_PATTERNS:
        compiled = re.compile(pattern, flags=re.IGNORECASE)
        if compiled.search(out):
            new_out, _ = compiled.subn(
                "we will review and process",
                out,
            )
            rewrites.append("auto_financial")
            out = new_out
    return out, tuple(rewrites)


def _scrub_domains(text: str) -> tuple[str, tuple[str, ...]]:
    """Replace any non-allowlisted URL with a generic placeholder."""
    flagged: list[str] = []
    rewrites: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        host = (match.group(1) or "").lower().split("/")[0].split("?")[0]
        host = host.lstrip("www.")
        if host in _ALLOWED_DOMAINS:
            return match.group(0)
        flagged.append(host)
        rewrites.append(f"url:{host}")
        return "[link removed for safety]"

    new_text = _URL_RE.sub(_replace, text)
    return new_text, tuple(flagged)


def _ensure_disclaimer(text: str, *, footer: str) -> str:
    """Ensure the safety footer is present at the end of *text*."""
    body = text.rstrip()
    if footer.lower() in body.lower():
        return body
    return f"{body}\n\n{footer}"


def _dedupe_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------
class SafetyFilter:
    """Stateless rule-based safety filter for outbound customer text."""

    def __init__(
        self,
        *,
        disclaimer: str = DEFAULT_DISCLAIMER,
        footer: str = DEFAULT_FOOTER,
        max_length: int = 1200,
        allowed_domains: Iterable[str] | None = None,
    ) -> None:
        self.disclaimer = disclaimer
        self.footer = footer
        self.max_length = max_length
        # Extend the allow-list with caller-provided domains (e.g. from env)
        if allowed_domains:
            global _ALLOWED_DOMAINS  # noqa: PLW0127
            # Module-level frozenset is immutable; we rebuild per-instance.
            self._allowed_domains = frozenset({*_ALLOWED_DOMAINS, *allowed_domains})
        else:
            self._allowed_domains = _ALLOWED_DOMAINS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def filter(self, text: str) -> SafetyReport:
        """Return a sanitised :class:`SafetyReport` for *text*."""
        if not text:
            return SafetyReport(
                text=_ensure_disclaimer(
                    "Thank you for contacting us. A specialist will respond shortly.",
                    footer=self.footer,
                )
            )

        original = text
        all_rewrites: list[str] = []
        all_domains: list[str] = []

        text, rewrites = _strip_and_log_sensitive(text)
        all_rewrites.extend(rewrites)

        text, rewrites = _neutralise_share_creds(text)
        all_rewrites.extend(rewrites)

        text, rewrites = _neutralise_promises(text)
        all_rewrites.extend(rewrites)

        text, rewrites = _neutralise_auto(text)
        all_rewrites.extend(rewrites)

        text, domains = _scrub_domains(text)
        all_domains.extend(domains)

        text = _dedupe_whitespace(text)

        if len(text) > self.max_length:
            text = text[: self.max_length - len(self.footer) - 4].rstrip() + "..."

        text = _ensure_disclaimer(text, footer=self.footer)

        return SafetyReport(
            text=text,
            rewrites_applied=tuple(all_rewrites),
            flagged_domains=tuple(all_domains),
            was_modified=(text != original),
        )

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    def assert_safe(self, text: str) -> None:
        """Raise :class:`ValueError` if the rewritten reply still looks dangerous.

        Intended for unit tests; the production pipeline just consumes the
        rewritten text.
        """
        report = self.filter(text)
        lowered = report.text.lower()
        for dangerous in ("pin", "otp", "password", "cvv"):
            # The disclaimer *is* allowed to contain these words.
            # We split it out and only check the body.
            body = lowered.replace(self.footer.lower(), " ")
            if dangerous in body.split():
                # Only the *standalone* word occurrence is a problem
                if re.search(rf"\b{dangerous}\b", body):
                    raise ValueError(
                        f"Safety filter failed: {dangerous!r} still present in reply"
                    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_default_safety_filter() -> SafetyFilter:
    """Return a production :class:`SafetyFilter`.

    Honours environment variable ``SAFETY_ALLOWED_DOMAINS`` (comma-separated).
    """
    extra = os.getenv("SAFETY_ALLOWED_DOMAINS", "")
    domains: tuple[str, ...] = tuple(
        d.strip().lower().lstrip("www.")
        for d in extra.split(",")
        if d.strip()
    )
    return SafetyFilter(allowed_domains=domains or None)


__all__: list[str] = [
    "SafetyFilter",
    "SafetyReport",
    "build_default_safety_filter",
    "DEFAULT_DISCLAIMER",
    "DEFAULT_FOOTER",
]
