"""Put the TabDiff implementation under test on ``sys.path``."""

from __future__ import annotations

import sys
from pathlib import Path


TABDIFF_DIR = Path(__file__).resolve().parents[4] / "src" / "midst_toolkit" / "models" / "tabdiff"


def load_implementation() -> Path:
    """Make ``tabdiff`` / ``src`` / ``utils_train`` importable from the toolkit tree.

    If a non-vendored ``tabdiff`` is already in ``sys.modules`` (pytest can bind the
    test package name when parent dirs lack ``__init__.py``), drop it so imports
    resolve to ``TABDIFF_DIR/tabdiff``.
    """
    path = str(TABDIFF_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)

    vendored_pkg = (TABDIFF_DIR / "tabdiff").resolve()
    existing = sys.modules.get("tabdiff")
    if existing is not None:
        existing_paths = [Path(p).resolve() for p in getattr(existing, "__path__", [])]
        if vendored_pkg not in existing_paths:
            for key in list(sys.modules):
                if key == "tabdiff" or key.startswith("tabdiff."):
                    del sys.modules[key]
    return TABDIFF_DIR
