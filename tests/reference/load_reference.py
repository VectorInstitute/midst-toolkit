"""Load the original, vendored TabDiff code from ``tests/reference/tabdiff_original``.

The reference tree is a byte-for-byte copy of the upstream code (minus ``eval/``) that the
characterization and golden tests can compare the implementation under test against.

Its ``src/__init__.py`` calls ``icecream.install()``. ``icecream`` is a debugging helper that is
not a project dependency, so it is replaced by a no-op stub when it is not installed.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent / "tabdiff_original"


def _ensure_icecream_available() -> None:
    try:
        import icecream  # noqa: F401
    except ImportError:
        stub = types.ModuleType("icecream")
        stub.install = lambda: None  # type: ignore[attr-defined]
        sys.modules["icecream"] = stub


def load_reference() -> Path:
    """Make the original TabDiff modules importable and return the reference directory."""
    _ensure_icecream_available()
    reference_path = str(REFERENCE_DIR)
    if reference_path not in sys.path:
        sys.path.insert(0, reference_path)
    return REFERENCE_DIR
