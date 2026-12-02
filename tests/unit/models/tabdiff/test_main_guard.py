"""Unit tests for guards in tabdiff.main."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


def test_main_rejects_dcr_dataname(tabdiff_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataname containing 'dcr' raises before training starts."""
    # main() rejects dcr before it uses TabMetrics. Stub that import so the guard
    # can run without the optional eval stack (prdc, sdmetrics), then drop the stub
    # so later tests still import the real module.
    inserted_metrics = "tabdiff.metrics" not in sys.modules
    if inserted_metrics:
        metrics_stub = types.ModuleType("tabdiff.metrics")
        metrics_stub.TabMetrics = object  # type: ignore[attr-defined]
        sys.modules["tabdiff.metrics"] = metrics_stub

    # Drop a cached tabdiff.main so the import below does not require wandb.
    for key in list(sys.modules):
        if key == "tabdiff.main" or key.startswith("tabdiff.main."):
            del sys.modules[key]

    from tabdiff.main import main

    if inserted_metrics:
        sys.modules.pop("tabdiff.metrics", None)

    info_dir = tmp_path / "data" / "adult_dcr"
    info_dir.mkdir(parents=True)
    (info_dir / "info.json").write_text("{}")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="TabDiff-native"):
        main(types.SimpleNamespace(device="cpu", dataname="adult_dcr"))
