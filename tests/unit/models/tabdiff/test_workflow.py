"""Test the shared TabDiff workflow used by the Magic and golden integration tests."""

from __future__ import annotations

import types
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from midst_toolkit.models.tabdiff import workflow
from midst_toolkit.models.tabdiff.config import load_config


def test_shared_magic_constants_match_the_uci_table() -> None:
    assert workflow.MAGIC_URL == "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip"
    assert workflow.MAGIC_MEMBER == "magic04.data"
    assert workflow.COLUMN_NAMES == [
        "Length",
        "Width",
        "Size",
        "Conc",
        "Conc1",
        "Asym",
        "M3Long",
        "M3Trans",
        "Alpha",
        "Dist",
        "class",
    ]
    assert list(range(10)) == workflow.NUM_COL_IDX
    assert workflow.TARGET_COL_IDX == [10]
    assert {"g", "h"} == workflow.ALLOWED_CLASSES
    assert workflow.SEED == 0
    assert workflow.MAGIC_ROWS == 19020


def test_magic_info_has_null_header_and_the_table_fields(tmp_path: Path) -> None:
    info = workflow.magic_info(tmp_path / "magic04.data")
    assert info["name"] == "magic"
    assert info["task_type"] == "binclass"
    assert info["header"] is None
    assert info["column_names"] == workflow.COLUMN_NAMES
    assert info["num_col_idx"] == workflow.NUM_COL_IDX
    assert info["cat_col_idx"] == []
    assert info["target_col_idx"] == workflow.TARGET_COL_IDX
    assert info["file_type"] == "csv"
    assert info["data_path"] == str(tmp_path / "magic04.data")
    assert info["val_path"] is None
    assert info["test_path"] is None


def test_seed_everything_enables_strict_deterministic_algorithms() -> None:
    algorithms = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic
    try:
        workflow.seed_everything(0)
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic
    finally:
        torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)
        torch.backends.cudnn.deterministic = cudnn


def _toy_diffusion() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        _denoise_fn=torch.nn.Linear(3, 2),
        num_schedule=torch.nn.Linear(2, 2),
        cat_schedule=torch.nn.Linear(2, 2),
    )


def _capture(diffusion: types.SimpleNamespace) -> dict:
    return workflow.capture_bundle(diffusion._denoise_fn, diffusion.num_schedule, diffusion.cat_schedule)


def test_bundle_round_trip_restores_denoiser_and_both_schedules(tmp_path: Path) -> None:
    source = _toy_diffusion()
    path = tmp_path / "bundle.pt"
    workflow.save_bundle(path, _capture(source))

    target = _toy_diffusion()
    assert not torch.equal(target._denoise_fn.weight, source._denoise_fn.weight)
    workflow.load_bundle(target, path, torch.device("cpu"))
    pairs = (
        (target._denoise_fn, source._denoise_fn),
        (target.num_schedule, source.num_schedule),
        (target.cat_schedule, source.cat_schedule),
    )
    for live, reference in pairs:
        for key, value in reference.state_dict().items():
            assert torch.equal(live.state_dict()[key], value)


def test_non_finite_bundle_is_refused_before_writing(tmp_path: Path) -> None:
    bundle = _capture(_toy_diffusion())
    bundle["num_schedule"]["weight"][0, 0] = float("nan")
    path = tmp_path / "bad.pt"
    with pytest.raises(RuntimeError, match="non-finite"):
        workflow.save_bundle(path, bundle)
    assert not path.exists()


def test_bundle_must_have_all_three_parts() -> None:
    with pytest.raises(RuntimeError, match="do not match"):
        workflow.assert_finite_bundle({"denoise_fn": {}})


class _FakeDiffusion:
    def __init__(self, sample: torch.Tensor) -> None:
        self._sample = sample

    def sample_all(self, num_samples: int, batch_size: int, keep_nan_samples: bool = True) -> torch.Tensor:
        return self._sample.clone()


class _FakeTrainer:
    def __init__(self, diffusion: _FakeDiffusion) -> None:
        self.diffusion = diffusion
        self.inverse_called = False

    def sample_synthetic(self, num_samples: int, keep_nan_samples: bool = True, ema: bool = False) -> pd.DataFrame:
        latents = self.diffusion.sample_all(num_samples, 8, keep_nan_samples=keep_nan_samples)
        self.inverse_called = True  # stands in for the inverse transform
        return pd.DataFrame(latents.numpy())


def test_reject_invalid_latents_flags_nonfinite_rows_only() -> None:
    workflow.reject_invalid_latents(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))  # all-zero row is valid
    with pytest.raises(workflow.InvalidLatentSamplesError, match=r"\[1\]"):
        workflow.reject_invalid_latents(torch.tensor([[1.0, 0.0], [float("nan"), 0.0]]))


def test_sampling_rejects_invalid_latents_before_inverse_transform() -> None:
    trainer = _FakeTrainer(_FakeDiffusion(torch.tensor([[0.5, 0.5], [float("nan"), 1.0]])))
    with pytest.raises(workflow.InvalidLatentSamplesError):
        workflow.sample_rejecting_invalid(trainer, 2)
    assert trainer.inverse_called is False


def test_sampling_passes_finite_latents_to_inverse_transform() -> None:
    trainer = _FakeTrainer(_FakeDiffusion(torch.tensor([[0.5, 0.5], [0.1, 1.0]])))
    out = workflow.sample_rejecting_invalid(trainer, 2)
    assert trainer.inverse_called is True
    assert len(out) == 2


def test_sample_frame_checks_columns_rows_nan_and_classes() -> None:
    frame = pd.DataFrame(np.zeros((2, 11)), columns=workflow.COLUMN_NAMES)
    frame["class"] = ["g", "h"]
    workflow.assert_sample_frame(frame, 2)

    with pytest.raises(RuntimeError, match="expected 3 sample rows"):
        workflow.assert_sample_frame(frame, 3)
    bad_class = frame.copy()
    bad_class.loc[0, "class"] = "x"
    with pytest.raises(RuntimeError, match="unexpected class"):
        workflow.assert_sample_frame(bad_class, 2)


def test_fetch_reuses_existing_extract_without_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "magic04.data").write_text("1,2\n")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(urllib.request, "urlretrieve", no_network)
    assert workflow.fetch_magic(tmp_path).resolve() == (tmp_path / "magic04.data").resolve()


def test_align_tables_takes_the_seeded_real_subset_and_leading_synthetic_rows() -> None:
    real = pd.DataFrame({"row": list(range(6))})
    synthetic = pd.DataFrame({"row": [100, 101]})
    aligned_real, aligned_synthetic = workflow.align_tables(real, synthetic)
    # count = min(6, 2) = 2. Pandas sample(n=2, random_state=0) selects rows 5 and 2 (seed 1 selects 2 and 1).
    assert aligned_real["row"].tolist() == [5, 2]
    assert aligned_synthetic["row"].tolist() == [100, 101]


def test_model_overrides_set_dimensions_and_per_column_schedules() -> None:
    dataset = types.SimpleNamespace(d_numerical=10, categories=np.array([2]))
    config = workflow.configure_model(load_config(str(workflow.SHIPPED_CONFIG)), dataset)
    assert config["unimodmlp_params"]["d_numerical"] == 10
    assert config["unimodmlp_params"]["categories"] == [3]
    assert config["diffusion_params"]["scheduler"] == "power_mean_per_column"
    assert config["diffusion_params"]["cat_scheduler"] == "log_linear_per_column"
