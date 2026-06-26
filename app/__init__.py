"""QueueStorm Investigator — AI / API SupportOps Copilot for Digital Finance.

This package implements the application layer of the QueueStorm
Investigator service. It is structured using Clean Architecture:

    app/
    ├── main.py                  # FastAPI entrypoint
    ├── routers/                 # HTTP transport layer
    ├── models/                  # Pydantic request / response schemas
    ├── services/                # Business logic (pipeline orchestrator + engines)
    └── utils/                   # Cross-cutting helpers (logging, IDs, timing)
"""

from __future__ import annotations

__all__: list[str] = [
    "__version__",
    "__author__",
    "__app_name__",
]

__version__: str = "1.0.0"
__author__: str = "QueueStorm Contributors"
__app_name__: str = "QueueStorm Investigator"