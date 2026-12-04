"""Pins for TabDiff optional / stdlib dependency boundaries (TD-PR-DEPS)."""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from pathlib import Path

from midst_toolkit.models.tabdiff.workflow import PACKAGE_DIR


def test_fresh_process_imports_dataset_without_icecream() -> None:
    """The dataset module imports without icecream installed or stubbed."""
    script = textwrap.dedent(
        """
        import builtins
        import sys
        real_import = builtins.__import__

        def blocked(name, globals=None, locals=None, fromlist=(), level=0):
            root = name.split(".", 1)[0]
            if root == "icecream":
                raise ModuleNotFoundError("icecream blocked for TD-PR-DEPS")
            return real_import(name, globals, locals, fromlist, level)

        builtins.__import__ = blocked
        assert "icecream" not in sys.modules
        from midst_toolkit.models.tabdiff import dataset
        assert dataset.__file__
        print("ok")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert "ok" in completed.stdout


def test_no_production_icecream_imports() -> None:
    root = PACKAGE_DIR
    pattern = re.compile(r"\bicecream\b|\bic\s*\(")
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(str(path.relative_to(root)))
    assert offenders == []


def test_pyproject_declares_tomli_w_not_tomli_icecream_wandb() -> None:
    text = Path("pyproject.toml").read_text(encoding="utf-8")
    assert '"tomli-w' in text or "'tomli-w" in text
    # Direct runtime deps must not pin these.
    deps_block = text.split("[project]", 1)[1].split("[dependency-groups]", 1)[0]
    assert 'tomli"' not in deps_block and "tomli'" not in deps_block
    assert "icecream" not in deps_block
    assert "wandb" not in deps_block
