"""HTTP routers for QueueStorm Investigator.

This package exposes the API surface as small, focused modules:

* :mod:`app.routers.health`  — ``GET  /health``
* :mod:`app.routers.analyze` — ``POST /analyze-ticket``

Each router module defines its own ``router`` (``APIRouter``) instance and is
mounted by :mod:`app.main`.
"""

from __future__ import annotations

import importlib as _importlib

__all__: list[str] = ["health", "analyze"]

# Cache lazily-loaded submodules on the package object so subsequent
# attribute access is cheap and doesn't re-run __getattr__.
_submodules = {"health": "app.routers.health", "analyze": "app.routers.analyze"}


def __getattr__(name: str):  # pragma: no cover - import side-effects only
    """Lazy submodule loader.

    Importing :mod:`app.routers` does not eagerly pull in router modules;
    accessing an attribute name here triggers the actual import. This keeps
    cold-start fast and avoids circular-import surprises during testing.
    """
    module_path = _submodules.get(name)
    if module_path is None:
        raise AttributeError(f"module 'app.routers' has no attribute {name!r}")
    module = _importlib.import_module(module_path)
    globals()[name] = module
    return module


def __dir__() -> list[str]:  # pragma: no cover - tooling aid
    return sorted(set(globals().keys()) | set(__all__))
