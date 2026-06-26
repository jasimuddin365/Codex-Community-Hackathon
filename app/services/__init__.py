"""Business-logic services for QueueStorm Investigator.

This package contains the entire investigation pipeline, decomposed into
single-responsibility modules:

* :mod:`app.services.investigator`         — orchestrator (the 13-step pipeline)
* :mod:`app.services.classifier`           — case classification
* :mod:`app.services.transaction_matcher` — RapidFuzz-based scoring
* :mod:`app.services.evidence`             — consistent / inconsistent verdict
* :mod:`app.services.severity`             — low / medium / high / critical
* :mod:`app.services.department`           — internal routing
* :mod:`app.services.safety`               — PIN/OTP/refund safety filter
* :mod:`app.services.reply_generator`      — agent summary + customer reply
* :mod:`app.services.llm_service`          — OpenAI client + Rule-Engine fallback

The package marker is intentionally *empty* of eager imports. Importing
:mod:`app.services` must not trigger any cross-module work; only the
specific submodule you need should be imported. This keeps the import
graph acyclic and lets the investigator + classifier modules reference
each other without circular-import issues.
"""

from __future__ import annotations

__all__: list[str] = []