"""Pin that model symbols come from the public package, not vendored shim paths."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def test_public_model_symbols_live_in_public_package(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff.model import (
        Model,
        PowerMeanNoise,
        UniModMLP,
        UnifiedCtimeDiffusion,
    )

    for cls in (Model, UniModMLP, UnifiedCtimeDiffusion, PowerMeanNoise):
        assert cls.__module__.startswith("midst_toolkit.models.tabdiff.model"), cls.__module__


@pytest.mark.parametrize(
    "module_name",
    [
        "tabdiff.modules.main_modules",
        "tabdiff.modules.transformer",
        "tabdiff.models.unified_ctime_diffusion",
        "tabdiff.models.noise_schedule",
    ],
)
def test_vendored_model_shim_modules_are_gone(tabdiff_dir: Path, module_name: str) -> None:
    """path_helper still exposes tabdiff.*; these model shims must no longer exist."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)
