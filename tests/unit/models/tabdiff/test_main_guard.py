"""Unit tests for guards in tabdiff.main."""

from __future__ import annotations

import types
from pathlib import Path

import pytest


def test_main_rejects_dcr_dataname(tabdiff_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataname containing 'dcr' raises before training starts."""
    import sys

    inserted_wandb = False
    try:
        import wandb  # noqa: F401
    except ImportError:
        wandb_stub = types.ModuleType("wandb")
        wandb_stub.init = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        sys.modules["wandb"] = wandb_stub
        inserted_wandb = True

    # main() rejects dcr before it uses TabMetrics. Stub that import so the guard
    # can run without the optional eval stack (prdc, sdmetrics), then drop the stub
    # so later tests still import the real module.
    inserted_metrics = "tabdiff.metrics" not in sys.modules
    if inserted_metrics:
        metrics_stub = types.ModuleType("tabdiff.metrics")
        metrics_stub.TabMetrics = object  # type: ignore[attr-defined]
        sys.modules["tabdiff.metrics"] = metrics_stub

    from tabdiff.main import main

    if inserted_metrics:
        sys.modules.pop("tabdiff.metrics", None)
    if inserted_wandb:
        sys.modules.pop("wandb", None)

    info_dir = tmp_path / "data" / "adult_dcr"
    info_dir.mkdir(parents=True)
    (info_dir / "info.json").write_text("{}")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="TabDiff-native"):
        main(types.SimpleNamespace(device="cpu", dataname="adult_dcr"))
