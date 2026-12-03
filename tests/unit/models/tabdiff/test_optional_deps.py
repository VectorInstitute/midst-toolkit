"""Pins for TabDiff optional / stdlib dependency boundaries (TD-PR-DEPS)."""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from midst_toolkit.models.tabdiff.workflow import PACKAGE_DIR, activate_package_imports


def test_fresh_process_imports_src_without_icecream() -> None:
    """Canonical TabDiff ``src`` package imports without icecream installed or stubbed."""
    script = textwrap.dedent(
        f"""
        import builtins
        import sys
        real_import = builtins.__import__

        def blocked(name, globals=None, locals=None, fromlist=(), level=0):
            root = name.split(".", 1)[0]
            if root == "icecream":
                raise ModuleNotFoundError("icecream blocked for TD-PR-DEPS")
            return real_import(name, globals, locals, fromlist, level)

        builtins.__import__ = blocked
        sys.path.insert(0, {str(PACKAGE_DIR)!r})
        assert "icecream" not in sys.modules
        import src
        assert src.__file__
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


def test_tabdiff_main_imports_without_wandb(tabdiff_dir: Path) -> None:
    """Importing tabdiff.main must not require wandb at module import time."""
    activate_package_imports()
    script = textwrap.dedent(
        f"""
        import builtins
        import sys
        import types
        real_import = builtins.__import__

        def blocked(name, globals=None, locals=None, fromlist=(), level=0):
            root = name.split(".", 1)[0]
            if root == "wandb":
                raise ModuleNotFoundError("wandb blocked for TD-PR-DEPS")
            return real_import(name, globals, locals, fromlist, level)

        builtins.__import__ = blocked
        sys.path.insert(0, {str(tabdiff_dir)!r})
        # Optional eval stack may be absent; keep metrics stub isolation for import.
        metrics_stub = types.ModuleType("tabdiff.metrics")
        metrics_stub.TabMetrics = object
        sys.modules["tabdiff.metrics"] = metrics_stub
        import tabdiff.main as main_mod
        assert not hasattr(main_mod, "wandb")
        assert main_mod._build_run_logger is not None
        print("ok")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(tabdiff_dir),
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert "ok" in completed.stdout


def test_no_wandb_logger_does_not_import_wandb(tabdiff_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    activate_package_imports()
    # Ensure a previously imported wandb cannot satisfy a lazy import accidentally.
    monkeypatch.delitem(sys.modules, "wandb", raising=False)

    import builtins

    real_import = builtins.__import__

    def blocked(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".", 1)[0]
        if root == "wandb":
            raise ModuleNotFoundError("wandb must not be imported on --no_wandb")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked)

    # Import after installing the blocker so module body cannot pull wandb.
    for key in list(sys.modules):
        if key == "tabdiff.main" or key.startswith("tabdiff.main."):
            del sys.modules[key]
    if "tabdiff.metrics" not in sys.modules:
        metrics_stub = types.ModuleType("tabdiff.metrics")
        metrics_stub.TabMetrics = object  # type: ignore[attr-defined]
        sys.modules["tabdiff.metrics"] = metrics_stub

    from tabdiff.main import _build_run_logger, _NoOpWandbLogger

    logger = _build_run_logger(
        project_name="tabdiff_test",
        exp_name="exp",
        raw_config={"a": 1},
        debug=False,
        no_wandb=True,
    )
    assert isinstance(logger, _NoOpWandbLogger)
    logger.define_metric("epoch")
    logger.define_metric("*", step_metric="epoch")
    logger.log({"loss": 1.0})
    assert "wandb" not in sys.modules


def test_online_logger_forwards_wandb_init_args(tabdiff_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    activate_package_imports()
    for key in list(sys.modules):
        if key == "tabdiff.main" or key.startswith("tabdiff.main."):
            del sys.modules[key]
    if "tabdiff.metrics" not in sys.modules:
        metrics_stub = types.ModuleType("tabdiff.metrics")
        metrics_stub.TabMetrics = object  # type: ignore[attr-defined]
        sys.modules["tabdiff.metrics"] = metrics_stub

    from tabdiff import main as main_mod

    captured: dict = {}

    fake = types.ModuleType("wandb")

    def fake_init(*, project, name, config, mode):
        captured["project"] = project
        captured["name"] = name
        captured["config"] = config
        captured["mode"] = mode
        return types.SimpleNamespace(project=project, name=name)

    fake.init = fake_init  # type: ignore[attr-defined]
    # Insert only when the online helper runs — after tabdiff.main is imported.
    monkeypatch.setitem(sys.modules, "wandb", fake)

    raw = {"train": {"main": {"steps": 1}}, "project_name": "ignored"}
    logger = main_mod._build_run_logger(
        project_name="tabdiff_adult",
        exp_name="learnable_schedule",
        raw_config=raw,
        debug=False,
        no_wandb=False,
    )
    assert captured == {
        "project": "tabdiff_adult",
        "name": "learnable_schedule",
        "config": raw,
        "mode": "online",
    }
    assert logger.project == "tabdiff_adult"


def test_online_mode_missing_wandb_raises_actionable_error(tabdiff_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    activate_package_imports()
    for key in list(sys.modules):
        if key == "tabdiff.main" or key.startswith("tabdiff.main."):
            del sys.modules[key]
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    if "tabdiff.metrics" not in sys.modules:
        metrics_stub = types.ModuleType("tabdiff.metrics")
        metrics_stub.TabMetrics = object  # type: ignore[attr-defined]
        sys.modules["tabdiff.metrics"] = metrics_stub

    import builtins

    real_import = builtins.__import__

    def blocked(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".", 1)[0]
        if root == "wandb":
            raise ModuleNotFoundError("No module named 'wandb'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked)

    from tabdiff.main import _build_run_logger

    with pytest.raises(ImportError, match="--no_wandb") as excinfo:
        _build_run_logger(
            project_name="tabdiff_adult",
            exp_name="exp",
            raw_config={},
            debug=False,
            no_wandb=False,
        )
    assert "Install the wandb package" in str(excinfo.value)


def test_pyproject_declares_tomli_w_not_tomli_icecream_wandb() -> None:
    text = Path("pyproject.toml").read_text(encoding="utf-8")
    assert '"tomli-w' in text or "'tomli-w" in text
    # Direct runtime deps must not pin these.
    deps_block = text.split("[project]", 1)[1].split("[dependency-groups]", 1)[0]
    assert 'tomli"' not in deps_block and "tomli'" not in deps_block
    assert "icecream" not in deps_block
    assert "wandb" not in deps_block
