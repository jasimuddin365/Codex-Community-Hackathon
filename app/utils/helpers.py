"""Small cross-cutting helpers used across the investigator.

The functions in this module are intentionally tiny and dependency-free
so any service or router can import them safely. They cover:

- structured logging (``configure_logging``, ``get_logger``)
- request-id generation and propagation via ``contextvars``
- a context-manager ``Timer`` for cheap stage timing
- safe numeric parsing (``safe_int``)
- light redaction (``redact_phone``) for logs

Nothing here talks to FastAPI directly on purpose: FastAPI integration
happens in ``app.main`` where the request-id middleware reads and writes
the same contextvar.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import random
import re
import string
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

# ---------------------------------------------------------------------------
# Request-id context
# ---------------------------------------------------------------------------

_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "queue_storm_request_id", default=None
)


def new_request_id() -> str:
    """Generate a short, sortable, opaque request id.

    Format: ``qsi_<epoch>_<6 random base36 chars>`` — sortable by time and
    short enough to embed in logs without dominating a line.
    """
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    return f"qsi_{int(time.time())}_{suffix}"


def get_request_id() -> str | None:
    """Return the current request id or ``None`` outside a request context."""
    return _request_id_var.get()


def bind_request_context(request_id: str) -> contextvars.Token[str | None]:
    """Bind a request id into the current context, returning its token.

    Use the token with :func:`contextvars.Token.reset` to restore the
    previous value, typically inside a ``finally`` block in middleware.
    """
    return _request_id_var.set(request_id)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
_CONFIGURED = False


class _RequestIdFilter(logging.Filter):
    """Inject the current request id (if any) onto every log record."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D401
        record.request_id = _request_id_var.get() or "-"
        return True


def configure_logging(level: str | int | None = None) -> None:
    """Configure root logging once.

    Idempotent: safe to call multiple times. Honours the ``LOG_LEVEL``
    environment variable when ``level`` is not provided.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    resolved: str | int
    if level is None:
        resolved = os.getenv("LOG_LEVEL", "INFO").upper()
    else:
        resolved = level

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(_RequestIdFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(resolved)

    # Tame chatty third-party loggers.
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger, configuring the root logger on first use."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


class Timer:
    """Tiny monotonic timer used by the investigator to measure stages.

    Usage::

        with Timer("match") as t:
            ...
        logger.info("match took %.1fms", t.elapsed_ms)
    """

    __slots__ = ("label", "_start", "elapsed_ms")

    def __init__(self, label: str = "") -> None:
        self.label = label
        self._start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"Timer(label={self.label!r}, elapsed_ms={self.elapsed_ms:.1f})"


@contextmanager
def time_block(logger: logging.Logger, label: str, **fields: Any) -> Iterator[None]:
    """Context manager that logs the wall-clock duration of a block.

    Extra ``fields`` are serialised into the structured log payload so
    downstream log shippers can index them.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        duration_ms = (time.perf_counter() - start) * 1000.0
        payload: dict[str, Any] = {"stage": label, "duration_ms": round(duration_ms, 2)}
        payload.update(fields)
        logger.info("stage_complete %s", json.dumps(payload, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Numeric and string helpers
# ---------------------------------------------------------------------------

_DIGITS = re.compile(r"-?\d+")


def safe_int(value: Any, default: int = 0) -> int:
    """Parse ``value`` as ``int``; return ``default`` on any failure.

    Accepts strings, floats, and ints. Strips whitespace and ignores
    surrounding currency markers.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        # Allow values like "BDT 1,000" -> keep the first int sequence.
        match = _DIGITS.search(cleaned)
        if not match:
            return default
        try:
            return int(match.group(0))
        except ValueError:
            return default
    return default


_PHONE_RE = re.compile(r"(\+?\d[\d\s\-]{6,}\d)")


def redact_phone(text: str | None) -> str:
    """Mask phone numbers inside free-form text for log safety.

    ``+8801712345678`` becomes ``+880****5678``. Non-string input is
    returned unchanged so callers can pass raw values without checks.
    """
    if not isinstance(text, str) or not text:
        return text if isinstance(text, str) else ""

    def _mask(match: re.Match[str]) -> str:
        raw = match.group(1)
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 6:
            return raw
        tail = digits[-4:]
        return f"***{tail}"

    return _PHONE_RE.sub(_mask, text)


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string (seconds, Z)."""
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def truncate(text: str | None, limit: int = 280) -> str:
    """Trim ``text`` to ``limit`` characters with an ellipsis if needed."""
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "\u2026"


__all__ = [
    "Timer",
    "bind_request_context",
    "configure_logging",
    "get_logger",
    "get_request_id",
    "new_request_id",
    "redact_phone",
    "safe_int",
    "time_block",
    "truncate",
    "utcnow_iso",
]
