"""Integration golden tests for TabDiff preprocess / short train / sample."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.integration.models.tabdiff import golden_runner


FIXTURE_KEYS = tuple(golden_runner.FIXTURES)

LOSS_KEYS = ("loss/c_loss", "loss/d_loss", "loss/total_loss")
LOSS_REL = 1e-3
LOSS_ABS = 1e-4
NOISE_REL = 1e-5
NOISE_ABS = 1e-6
# With portable CPU dispatch and atol=1e-4, the Diabetes fixture needs rtol just over 1e-4.
SAMPLE_RTOL = 2e-4
SAMPLE_ATOL = 1e-4
# Berka's width-1024 denoiser scales its inputs with a float32 square root. A one-ULP
# Intel/AMD difference during training changes fitted weights and the final decoded samples.
# The historical implementation (8a20c61) and PR head produced identical samples on AMD.
# At SAMPLE_ATOL, the largest required relative tolerances against the Intel CSV were
# 0.6334%, 3.3300%, 0.4489%, and 1.8708%, respectively. Round up per column so the
# larger drift in amount does not weaken the other comparisons.
# Measurements: https://github.com/VectorInstitute/midst-toolkit/actions/runs/47419397764
# Square-root isolation: https://github.com/VectorInstitute/midst-toolkit/actions/runs/47431770959
BERKA_SAMPLE_RTOL = {"trans_date": 0.007, "amount": 0.035, "balance": 0.005, "account": 0.020}
CLASSIFICATION_TASK_TYPES = ("binclass", "multiclass")


@pytest.fixture
def scratch_dir(tmp_path: Path) -> Path:
    work = tmp_path / "tabdiff_golden"
    work.mkdir()
    yield work
    shutil.rmtree(work, ignore_errors=True)


def _compare_preprocess(actual: dict, expected_dir: Path) -> None:
    for name in golden_runner.PREPROCESS_FILES:
        expected_path = expected_dir / name
        if name.endswith(".npy"):
            expected = np.load(expected_path, allow_pickle=True)
            np.testing.assert_allclose(actual[name], expected, rtol=1e-6, atol=1e-6, equal_nan=True)
        elif name.endswith(".csv"):
            expected = pd.read_csv(expected_path)
            pd.testing.assert_frame_equal(actual[name], expected, check_dtype=False)
        else:
            with open(expected_path) as file:
                expected = json.load(file)
            assert actual[name] == expected


def _compare_losses(actual: list[dict], expected_path: Path) -> None:
    with open(expected_path) as file:
        expected = json.load(file)
    expected_epochs = [record for record in expected if "epoch" in record]
    actual_epochs = [record for record in actual if "epoch" in record]
    assert len(actual_epochs) == len(expected_epochs)
    for got, want in zip(actual_epochs, expected_epochs, strict=True):
        assert got["epoch"] == want["epoch"]
        for key in ("closs_weight", "dloss_weight", "lr"):
            assert got[key] == pytest.approx(want[key], rel=0, abs=0)
        # Losses may drift slightly across CPU instruction sets (AVX-512 vs AVX2 in ATen/MKL).
        # Same-node bitwise determinism is pinned by test_train_and_sample_deterministic_across_runs.
        for key in LOSS_KEYS:
            assert got[key] == pytest.approx(want[key], rel=LOSS_REL, abs=LOSS_ABS)
        # Measured cross-ISA noise drift is ~1e-7, so the original tight tolerance is kept.
        for key, value in want.items():
            if key.startswith("num_noise/") or key.startswith("cat_noise/"):
                assert got[key] == pytest.approx(value, rel=NOISE_REL, abs=NOISE_ABS)


def _semantic_categorical_indices(info: dict) -> set[int]:
    """Column positions that hold categorical codes, from the fixture's preprocess ``info.json``.

    Categorical codes are stored with numeric dtypes, so dtype cannot identify them. A classification
    target is categorical; a regression target stays on the numeric-tolerance path.
    """
    indices = {int(index) for index in info["cat_col_idx"]}
    if info.get("task_type") in CLASSIFICATION_TASK_TYPES:
        indices.update(int(index) for index in info["target_col_idx"])
    return indices


def _compare_samples(
    actual: pd.DataFrame, expected_path: Path, info_path: Path, *, fixture_key: str | None = None
) -> None:
    expected = pd.read_csv(expected_path)
    with open(info_path) as file:
        info = json.load(file)
    assert list(actual.columns) == list(expected.columns)
    assert list(actual.columns) == list(info["column_names"])
    assert len(actual) == len(expected)
    assert not actual.isna().any().any()
    categorical = _semantic_categorical_indices(info)
    column_rtols = BERKA_SAMPLE_RTOL if fixture_key == "berka" else {}
    for position, column in enumerate(actual.columns):
        if position in categorical:
            # Category codes must match exactly; a one-code change is a different category.
            np.testing.assert_array_equal(actual[column].to_numpy(), expected[column].to_numpy())
        else:
            # Allow small cross-ISA drift after 50 sampling steps and the inverse transform.
            np.testing.assert_allclose(
                actual[column].to_numpy(dtype=float),
                expected[column].to_numpy(dtype=float),
                rtol=column_rtols.get(column, SAMPLE_RTOL),
                err_msg=column,
                atol=SAMPLE_ATOL,
                equal_nan=True,
            )


@pytest.mark.integration_test()
@pytest.mark.parametrize("fixture_key", FIXTURE_KEYS)
def test_preprocess_matches_golden(scratch_dir: Path, fixture_key: str) -> None:
    fixture = golden_runner.FIXTURES[fixture_key]
    processed_dir = golden_runner.run_preprocess(scratch_dir, fixture)
    outputs = golden_runner.run_preprocess_outputs(processed_dir, fixture)
    _compare_preprocess(outputs, fixture.golden_dir / "preprocess")


def _check_train_and_sample_golden(scratch_dir: Path, fixture_key: str) -> None:
    fixture = golden_runner.FIXTURES[fixture_key]
    processed_dir = golden_runner.run_preprocess(scratch_dir, fixture)
    records, samples = golden_runner.run_train_and_sample(processed_dir, scratch_dir / "train", fixture)
    _compare_losses(records, fixture.golden_dir / "training" / "losses.json")
    _compare_samples(
        samples,
        fixture.golden_dir / "sampling" / "samples.csv",
        fixture.golden_dir / "preprocess" / "info.json",
        fixture_key=fixture_key,
    )


def _check_golden_in_subprocess(scratch_dir: Path, fixture_key: str, caller_threads: int) -> None:
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        from unittest.mock import patch
        import torch

        caller_threads = int(sys.argv[3])
        torch.set_num_threads(caller_threads)
        assert torch.get_num_threads() == caller_threads
        from tests.integration.models.tabdiff.test_golden import _check_train_and_sample_golden
        assert torch.get_num_threads() == caller_threads
        with patch.object(torch, "set_num_threads", wraps=torch.set_num_threads) as set_num_threads:
            _check_train_and_sample_golden(Path(sys.argv[1]), sys.argv[2])
        if caller_threads > 1:
            set_num_threads.assert_any_call(1)
        assert torch.get_num_threads() == caller_threads
        """
    )
    env = {
        **os.environ,
        **golden_runner.GOLDEN_CPU_ENV,
        "OMP_NUM_THREADS": str(caller_threads),
        "MKL_NUM_THREADS": str(caller_threads),
        "OPENBLAS_NUM_THREADS": str(caller_threads),
    }
    subprocess.run(
        [sys.executable, "-c", script, str(scratch_dir), fixture_key, str(caller_threads)],
        cwd=Path(__file__).resolve().parents[4],
        env=env,
        check=True,
    )


@pytest.mark.integration_test()
@pytest.mark.parametrize("fixture_key", FIXTURE_KEYS)
def test_train_and_sample_match_golden(scratch_dir: Path, fixture_key: str) -> None:
    _check_golden_in_subprocess(scratch_dir, fixture_key, caller_threads=1)


@pytest.mark.integration_test()
def test_berka_golden_with_four_caller_threads(tmp_path: Path) -> None:
    """Match the frozen training and sampling protocol when a fresh caller starts with four CPU threads."""
    _check_golden_in_subprocess(tmp_path, "berka", caller_threads=4)


@pytest.mark.integration_test()
@pytest.mark.parametrize("fixture_key", FIXTURE_KEYS)
def test_train_and_sample_deterministic_across_runs(scratch_dir: Path, fixture_key: str) -> None:
    fixture = golden_runner.FIXTURES[fixture_key]
    processed_dir = golden_runner.run_preprocess(scratch_dir, fixture)
    records_a, samples_a = golden_runner.run_train_and_sample(processed_dir, scratch_dir / "run_a", fixture)
    records_b, samples_b = golden_runner.run_train_and_sample(processed_dir, scratch_dir / "run_b", fixture)

    epochs_a = [record for record in records_a if "epoch" in record]
    epochs_b = [record for record in records_b if "epoch" in record]
    assert epochs_a == epochs_b
    # Repeated seeded runs on one host share the same kernels and should agree exactly.
    pd.testing.assert_frame_equal(samples_a, samples_b, check_exact=True)


# Comparator pins: synthetic inputs only (no training, network, or golden files). They check that the
# comparison helpers above enforce the calibrated policy instead of passing everything.


def _write_samples_and_info(
    tmp_path: Path,
    expected: pd.DataFrame,
    *,
    cat_col_idx: list[int],
    target_col_idx: list[int],
    task_type: str = "regression",
) -> tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    samples_path = tmp_path / "samples.csv"
    info_path = tmp_path / "info.json"
    expected.to_csv(samples_path, index=False)
    info = {
        "task_type": task_type,
        "column_names": list(expected.columns),
        "cat_col_idx": cat_col_idx,
        "target_col_idx": target_col_idx,
    }
    info_path.write_text(json.dumps(info))
    return samples_path, info_path


def test_compare_samples_rejects_one_code_change_in_numeric_typed_categorical(tmp_path: Path) -> None:
    """A category code stored as a number is compared exactly, not with a float tolerance."""
    expected = pd.DataFrame({"cat": [10000, 12], "num": [1000.0, 5.0]})
    samples_path, info_path = _write_samples_and_info(tmp_path, expected, cat_col_idx=[0], target_col_idx=[1])

    _compare_samples(expected.copy(), samples_path, info_path)

    changed = expected.copy()
    changed.loc[0, "cat"] = 10001
    # A float tolerance would accept this change, so only the metadata-driven exact path rejects it.
    np.testing.assert_allclose(
        changed["cat"].to_numpy(dtype=float), expected["cat"].to_numpy(dtype=float), rtol=SAMPLE_RTOL
    )
    with pytest.raises(AssertionError):
        _compare_samples(changed, samples_path, info_path)


@pytest.mark.parametrize(
    ("reference", "within", "beyond"),
    [
        (1000.0, 1000.19, 1000.21),  # Relative tolerance dominates at this scale.
        (0.0, 0.00009, 0.00011),  # At zero only the absolute tolerance applies.
    ],
)
def test_compare_samples_numeric_tolerance_is_calibrated(
    tmp_path: Path, reference: float, within: float, beyond: float
) -> None:
    expected = pd.DataFrame({"num": [reference]})
    samples_path, info_path = _write_samples_and_info(tmp_path, expected, cat_col_idx=[], target_col_idx=[0])

    _compare_samples(pd.DataFrame({"num": [within]}), samples_path, info_path)
    with pytest.raises(AssertionError):
        _compare_samples(pd.DataFrame({"num": [beyond]}), samples_path, info_path)


def test_berka_amount_tolerance_is_limited_to_that_fixture_and_column(tmp_path: Path) -> None:
    expected = pd.DataFrame({"amount": [100.0], "balance": [100.0]})
    paths = _write_samples_and_info(tmp_path, expected, cat_col_idx=[], target_col_idx=[0])
    changed = expected.assign(amount=103.33)
    _compare_samples(changed, *paths, fixture_key="berka")
    with pytest.raises(AssertionError):
        _compare_samples(changed, *paths, fixture_key="diabetes")
    with pytest.raises(AssertionError):
        _compare_samples(expected.assign(balance=103.33), *paths, fixture_key="berka")
    with pytest.raises(AssertionError):
        _compare_samples(expected.assign(amount=104.0), *paths, fixture_key="berka")


def test_compare_samples_classification_target_is_exact(tmp_path: Path) -> None:
    """A classification target is categorical; a regression target stays numeric."""
    expected = pd.DataFrame({"cat": [3, 4], "target": [329.0, 12.0]})
    changed = expected.copy()
    changed.loc[0, "target"] = 329.01  # A numeric target at this scale allows a difference of about 0.066.

    samples_path, info_path = _write_samples_and_info(
        tmp_path, expected, cat_col_idx=[0], target_col_idx=[1], task_type="binclass"
    )
    with pytest.raises(AssertionError):
        _compare_samples(changed, samples_path, info_path)

    samples_path, info_path = _write_samples_and_info(
        tmp_path, expected, cat_col_idx=[0], target_col_idx=[1], task_type="regression"
    )
    _compare_samples(changed, samples_path, info_path)


def test_compare_samples_keeps_schema_row_count_and_nan_checks(tmp_path: Path) -> None:
    expected = pd.DataFrame({"cat": [3, 4], "num": [1.0, 2.0]})
    samples_path, info_path = _write_samples_and_info(tmp_path, expected, cat_col_idx=[0], target_col_idx=[1])

    with pytest.raises(AssertionError):
        _compare_samples(expected.rename(columns={"num": "other"}), samples_path, info_path)
    with pytest.raises(AssertionError):
        _compare_samples(expected.iloc[:1], samples_path, info_path)
    with_nan = expected.copy()
    with_nan.loc[0, "num"] = float("nan")
    with pytest.raises(AssertionError):
        _compare_samples(with_nan, samples_path, info_path)

    # NaN on both sides would pass assert_allclose(equal_nan=True); only the explicit no-NaN check rejects it.
    nan_expected = pd.DataFrame({"cat": [3, 4], "num": [float("nan"), 2.0]})
    nan_samples_path, nan_info_path = _write_samples_and_info(
        tmp_path / "nan", nan_expected, cat_col_idx=[0], target_col_idx=[1]
    )
    with pytest.raises(AssertionError):
        _compare_samples(nan_expected.copy(), nan_samples_path, nan_info_path)


def _loss_record(**overrides: float) -> dict:
    record = {
        "epoch": 1,
        "lr": 0.001,
        "closs_weight": 1.0,
        "dloss_weight": 1.0,
        "loss/c_loss": 11.0629,
        "loss/d_loss": 1.2138,
        "loss/total_loss": 12.2767,
        "num_noise/k_col_0": 1.0,
        "cat_noise/k_col_24": 1.0,
    }
    record.update(overrides)
    return record


def _write_losses(tmp_path: Path) -> Path:
    path = tmp_path / "losses.json"
    path.write_text(json.dumps([_loss_record()]))
    return path


def test_compare_losses_accepts_cross_isa_drift(tmp_path: Path) -> None:
    path = _write_losses(tmp_path)
    # Measured Diabetes AVX2 drift: c_loss 11.0629 -> 11.0674 (about 4e-4 relative); noise about 1e-7.
    drifted = _loss_record(**{"loss/c_loss": 11.0674, "loss/total_loss": 12.2812, "cat_noise/k_col_24": 1.0 + 1.2e-7})
    _compare_losses([drifted], path)


@pytest.mark.parametrize(
    "override",
    [
        {"loss/c_loss": 11.0629 * 1.002},  # 2e-3 relative: beyond the loss tolerance
        {"num_noise/k_col_0": 1.0 + 5e-4},  # passes rel=1e-3 but must fail the tight noise tolerance
        {"cat_noise/k_col_24": 1.0 + 5e-4},
        {"lr": 0.001 + 1e-12},
        {"closs_weight": 0.5},
        {"dloss_weight": 0.5},
        {"epoch": 2},
    ],
)
def test_compare_losses_rejects_out_of_policy_drift(tmp_path: Path, override: dict) -> None:
    path = _write_losses(tmp_path)
    with pytest.raises(AssertionError):
        _compare_losses([_loss_record(**override)], path)


def test_compare_losses_rejects_missing_epoch_records(tmp_path: Path) -> None:
    path = _write_losses(tmp_path)
    with pytest.raises(AssertionError):
        _compare_losses([], path)
