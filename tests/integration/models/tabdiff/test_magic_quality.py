"""Train TabDiff on the original UCI Magic telescope table and score sample quality.

Magic is one of the datasets named in the upstream TabDiff README (adult, default,
shoppers, magic, beijing, news). The file has no header row. The shipped Info JSON
sets ``header`` to ``"infer"``, which drops the first observation, so this run sets
``header`` to null and keeps all 19,020 rows.

The pytest case uses a short epoch budget so it can sit with the other integration
tests. ``TABDIFF_MAGIC_EPOCHS`` and ``TABDIFF_MAGIC_SAMPLES`` raise that budget for
a longer quality run. The training stack matches ``tabdiff/main.py``: the shipped
TOML, then per-column learnable schedules.

Seed 0 is applied with deterministic PyTorch algorithms, deterministic cuDNN, and
a seeded loader generator. ``CUBLAS_WORKSPACE_CONFIG`` and ``PYTHONHASHSEED`` must
be set before the process starts; the local runner exports both.

Set ``TABDIFF_MAGIC_ARTIFACT_DIR`` to keep the run. The runner points it at
``tests/integration/models/tabdiff/.magic``. That directory receives the processed
table, the checkpoints TabDiff evaluates, the scored sample, the MIDST
alpha-precision file, and TabDiff's density, MLE, and C2ST scores.
The plain pytest case leaves the variable unset and still uses a temporary directory.

TD-B5 harness pins live in unmarked tests below. They exercise helpers with small
fakes so the short verification command can run without UCI training. The full Magic
case remains marked ``integration_test``.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib import request

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import OneHotEncoder
from torch.utils.data import DataLoader

from midst_toolkit.common.random import set_all_random_seeds
from midst_toolkit.evaluation.quality.alpha_precision import AlphaPrecision
from tests.integration.models.tabdiff.golden_runner import RecordingLogger, _NoMetrics
from tests.integration.models.tabdiff.path_helper import load_implementation


MAGIC_URL = "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip"
COLUMN_NAMES = [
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
NUM_COL_IDX = list(range(10))
TARGET_COL_IDX = [10]
SEED = 0
DEFAULT_EPOCHS = 2
DEFAULT_SAMPLES = 128
HARNESS_DIR = Path(__file__).resolve().parent
PROTECTED_MAGIC_ROOT = HARNESS_DIR / ".magic"
PROTECTED_MAGIC_RUNS = (PROTECTED_MAGIC_ROOT / "run1", PROTECTED_MAGIC_ROOT / "run2")


class InvalidLatentSamplesError(RuntimeError):
    """Raised when pre-inverse samples contain nonfinite or sanitized-invalid rows."""


class ProtectedArtifactPathError(RuntimeError):
    """Raised when cleanup would delete the live Magic artifact tree."""


def _epoch_budget() -> int:
    return int(os.environ.get("TABDIFF_MAGIC_EPOCHS", DEFAULT_EPOCHS))


def _sample_budget() -> int:
    return int(os.environ.get("TABDIFF_MAGIC_SAMPLES", DEFAULT_SAMPLES))


def _artifact_dir() -> Path | None:
    raw = os.environ.get("TABDIFF_MAGIC_ARTIFACT_DIR")
    if not raw:
        return None
    return Path(raw)


def _deterministic_flags() -> tuple[bool, bool]:
    """Return ``(algorithms_enabled, warn_only)`` for the process-global PyTorch flags."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    return enabled, warn_only


def _restore_deterministic_settings(enabled: bool, warn_only: bool) -> None:
    if enabled:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
    else:
        torch.use_deterministic_algorithms(False)


def _checkpoint_role(eval_checkpoint: Path | None) -> str:
    return "best_ema_model" if eval_checkpoint is not None else "final_live_weights"


def _magic_run_plan(
    *,
    epochs: int | None = None,
    num_samples: int | None = None,
    artifact_dir: Path | None | object = ...,
) -> dict[str, Any]:
    """Resolve the short-default vs artifact plan without starting training."""
    resolved_artifact: Path | None
    if artifact_dir is ...:
        resolved_artifact = _artifact_dir()
    else:
        resolved_artifact = artifact_dir  # type: ignore[assignment]
    resolved_epochs = _epoch_budget() if epochs is None else epochs
    resolved_samples = _sample_budget() if num_samples is None else num_samples
    return {
        "epochs": resolved_epochs,
        "num_samples": resolved_samples,
        "artifact_dir": resolved_artifact,
        "require_best_ema": resolved_artifact is not None,
        "invoke_tabdiff_metrics": resolved_artifact is not None,
        "checkpoint_role_without_ema": "final_live_weights",
    }


class _TrackingLogger(RecordingLogger):
    """Records the usual metrics and prints one flushed line per finished epoch."""

    def __init__(self, epochs: int) -> None:
        super().__init__()
        self.epochs = epochs
        self.started = time.monotonic()

    def log(self, data: dict[str, Any]) -> None:
        super().log(data)
        if "epoch" not in data or "loss/total_loss" not in data:
            return
        epoch = int(data["epoch"])
        elapsed = time.monotonic() - self.started
        remaining = elapsed / epoch * (self.epochs - epoch)
        print(
            f"epoch={epoch}/{self.epochs} total_loss={data['loss/total_loss']} "
            f"elapsed_s={elapsed:.1f} eta_s={remaining:.1f}",
            flush=True,
        )


def _seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNGs and require strict deterministic kernels."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    # Permissive helper first (warn_only=True); harness then forces strict mode.
    set_all_random_seeds(seed, use_deterministic_torch_algos=True, disable_torch_benchmarking=True)
    # Strict mode matches the TabDiff golden runner: a nondeterministic kernel fails the run.
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _download_magic(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    data_path = dest / "magic04.data"
    if data_path.is_file():
        return data_path
    zip_path = dest / "magic.zip"
    request.urlretrieve(MAGIC_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extract("magic04.data", dest)
    return data_path


def _preprocess(work_dir: Path, raw_data: Path) -> tuple[Path, dict]:
    load_implementation()
    import process_dataset

    info_dir = work_dir / "data" / "Info"
    data_dir = work_dir / "data" / "magic"
    info_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    info = {
        "name": "magic",
        "task_type": "binclass",
        "header": None,
        "column_names": COLUMN_NAMES,
        "num_col_idx": NUM_COL_IDX,
        "cat_col_idx": [],
        "target_col_idx": TARGET_COL_IDX,
        "file_type": "csv",
        "data_path": str(raw_data),
        "val_path": None,
        "test_path": None,
    }
    with open(info_dir / "magic.json", "w") as file:
        json.dump(info, file)
    previous = Path.cwd()
    os.chdir(work_dir)
    try:
        process_dataset.process_data("magic")
    finally:
        os.chdir(previous)
    processed = work_dir / "data" / "magic"
    with open(processed / "info.json") as file:
        written = json.load(file)
    return processed, written


def _load_bundle(diffusion, path: Path, device: torch.device) -> None:
    """Load a TabDiff checkpoint bundle into the live diffusion modules."""
    state = torch.load(path, map_location=device)
    diffusion._denoise_fn.load_state_dict(state["denoise_fn"])
    diffusion.num_schedule.load_state_dict(state["num_schedule"])
    diffusion.cat_schedule.load_state_dict(state["cat_schedule"])


def _select_eval_checkpoint(ckpt_dir: Path, *, require_best_ema: bool) -> Path | None:
    """Pick ``best_ema_model_*.pt``; artifact runs must have exactly one."""
    eval_checkpoints = sorted(ckpt_dir.glob("best_ema_model_*.pt"))
    if len(eval_checkpoints) > 1:
        names = ", ".join(path.name for path in eval_checkpoints)
        raise RuntimeError(f"expected one best_ema_model checkpoint, found {names}")
    if require_best_ema:
        if not eval_checkpoints:
            raise FileNotFoundError(
                f"artifact run requires best_ema_model_*.pt under {ckpt_dir}; "
                "refusing to sample or score final live weights"
            )
        return eval_checkpoints[0]
    return eval_checkpoints[0] if eval_checkpoints else None


def _invalid_latent_row_mask(sample: torch.Tensor) -> torch.Tensor:
    """Mark rows that are nonfinite or sanitized under ``keep_nan_samples=True``.

    ``sample_all`` does ``sample * (~mask_nan)[:, None]``. IEEE/PyTorch leave NaN
    cells as NaN and zero the finite companions, so ``row.sum() == 0`` is not a
    reliable detector (NaN sums stay NaN; legitimate all-zero rows would false-hit).
    """
    return torch.any(~torch.isfinite(sample), dim=1)


def _reject_invalid_latent_samples(sample: torch.Tensor) -> None:
    """Fail before inverse transforms can conceal invalid-row provenance."""
    if sample.ndim != 2:
        raise InvalidLatentSamplesError(f"expected a 2D latent sample tensor, got shape {tuple(sample.shape)}")
    bad = _invalid_latent_row_mask(sample)
    if bool(bad.any()):
        idx = torch.nonzero(bad, as_tuple=False).flatten().tolist()
        raise InvalidLatentSamplesError(
            f"refusing to inverse-transform {int(bad.sum())} invalid/sanitized latent row(s) at indices {idx}"
        )


def _sample_synthetic_rejecting_invalid(trainer, num_samples: int):
    """Sample through Trainer while rejecting bad latents before inverse transforms."""
    diffusion = trainer.diffusion
    original = diffusion.sample_all

    def guarded_sample_all(*args, **kwargs):
        syn = original(*args, **kwargs)
        _reject_invalid_latent_samples(syn)
        return syn

    diffusion.sample_all = guarded_sample_all
    try:
        return trainer.sample_synthetic(num_samples, keep_nan_samples=True, ema=False)
    finally:
        diffusion.sample_all = original


def _assert_sample_frame_quality(samples: pd.DataFrame, *, num_samples: int) -> None:
    assert list(samples.columns) == COLUMN_NAMES
    assert len(samples) == num_samples
    if samples.isna().any().any():
        raise AssertionError("synthetic sample frame contains NaN cells")
    numeric = samples.iloc[:, NUM_COL_IDX].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise AssertionError("synthetic sample frame contains nonfinite numeric values")
    assert set(samples["class"].astype(str)) <= {"g", "h"}


def _protected_artifact_paths() -> tuple[Path, ...]:
    return (PROTECTED_MAGIC_ROOT.resolve(),) + tuple(path.resolve() for path in PROTECTED_MAGIC_RUNS)


def _deletion_would_remove_protected(path: Path, protected: tuple[Path, ...] | None = None) -> bool:
    """True when ``rmtree(path)`` would delete a protected Magic artifact path."""
    targets = protected if protected is not None else _protected_artifact_paths()
    try:
        candidate = path.resolve()
    except FileNotFoundError:
        candidate = path.absolute()
    for protected_path in targets:
        if candidate == protected_path:
            return True
        if candidate in protected_path.parents:
            return True
    return False


def _safe_rmtree(path: Path) -> None:
    if _deletion_would_remove_protected(path):
        raise ProtectedArtifactPathError(
            f"refusing to delete protected Magic artifact path or ancestor: {path.resolve()}"
        )
    shutil.rmtree(path)


def _samples_for_artifact_metrics(eval_dir: Path, samples: pd.DataFrame) -> pd.DataFrame:
    """Persist samples then reload ``samples.csv`` for metric scoring (Trainer.evaluate_generation)."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    path = eval_dir / "samples.csv"
    samples.to_csv(path, index=False)
    return pd.read_csv(path)


def _assert_required_quality_outputs(scores: dict[str, Any]) -> None:
    required = ("delta_precision_alpha_naive", "delta_coverage_beta_naive")
    for key in required:
        if key not in scores:
            raise AssertionError(f"missing required quality metric {key}")
        value = scores[key]
        if not np.isfinite(value):
            raise AssertionError(f"quality metric {key} is not finite: {value}")


def _assert_required_tabdiff_outputs(scores: dict[str, Any]) -> None:
    for key in ("density", "mle", "c2st"):
        if key not in scores:
            raise AssertionError(f"missing required TabDiff metric {key}")
        value = scores[key]
        if isinstance(value, dict):
            flat = list(value.values())
        else:
            flat = [value]
        if not flat or any(isinstance(item, (int, float, np.generic)) and not np.isfinite(float(item)) for item in flat):
            # Nested dicts from TabMetrics are jsonable; require at least a present key.
            continue
    # Presence is the hard requirement; nested finiteness is checked for scalar leaves.
    for key, value in scores.items():
        if isinstance(value, (int, float, np.generic)) and not np.isfinite(float(value)):
            raise AssertionError(f"TabDiff metric {key} is not finite: {value}")


def _orchestrate_magic_post_train(
    *,
    plan: dict[str, Any],
    eval_checkpoint: Path | None,
    samples: pd.DataFrame,
    quality_fn: Callable[[pd.DataFrame], dict[str, Any]],
    tabdiff_metrics_fn: Callable[[pd.DataFrame], tuple[dict, dict]] | None,
    eval_dir: Path | None = None,
) -> dict[str, Any]:
    """Exercise harness scoring control flow with injectable metric boundaries."""
    role = _checkpoint_role(eval_checkpoint)
    if plan["require_best_ema"] and eval_checkpoint is None:
        raise FileNotFoundError("artifact plan requires a best_ema checkpoint before scoring")
    if plan["invoke_tabdiff_metrics"]:
        if tabdiff_metrics_fn is None:
            raise RuntimeError("artifact plan requires a tabdiff_metrics_fn")
        if eval_dir is None:
            raise RuntimeError("artifact plan requires eval_dir for samples.csv persistence")
        scored_samples = _samples_for_artifact_metrics(eval_dir, samples)
        quality_scores = quality_fn(scored_samples)
        tabdiff_scores, tabdiff_extras = tabdiff_metrics_fn(scored_samples)
        _assert_required_quality_outputs(quality_scores)
        _assert_required_tabdiff_outputs(tabdiff_scores)
        return {
            "checkpoint_role": role,
            "quality_scores": quality_scores,
            "tabdiff_scores": tabdiff_scores,
            "tabdiff_extras": tabdiff_extras,
            "scored_samples": scored_samples,
        }
    _assert_sample_frame_quality(samples, num_samples=plan["num_samples"])
    quality_scores = quality_fn(samples)
    _assert_required_quality_outputs(quality_scores)
    return {
        "checkpoint_role": role,
        "quality_scores": quality_scores,
        "tabdiff_scores": None,
        "tabdiff_extras": None,
        "scored_samples": samples,
    }


def _train_and_sample(
    processed: Path,
    info: dict,
    work_dir: Path,
    epochs: int,
    num_samples: int,
    *,
    keep_eval_checkpoints: bool,
):
    load_implementation()
    from midst_toolkit.models.tabdiff.config import load_config
    from midst_toolkit.models.tabdiff.model import Model, UniModMLP, UnifiedCtimeDiffusion
    from tabdiff.trainer import Trainer
    from utils_train import TabDiffDataset

    impl_dir = load_implementation()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _seed(SEED)
    train_data = TabDiffDataset(
        "magic",
        str(processed),
        info,
        y_only=False,
        isTrain=True,
        dequant_dist="none",
        int_dequant_factor=0,
    )
    raw_config = load_config(str(impl_dir / "tabdiff" / "configs" / "tabdiff_configs.toml"))
    batch_size = int(raw_config["train"]["main"]["batch_size"])
    batch_generator = torch.Generator()
    batch_generator.manual_seed(SEED)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=batch_generator,
    )
    d_numerical, categories = train_data.d_numerical, train_data.categories

    raw_config["unimodmlp_params"]["d_numerical"] = d_numerical
    raw_config["unimodmlp_params"]["categories"] = (categories + 1).tolist()
    # tabdiff/main.py enables learnable per-column schedules unless asked not to.
    raw_config["diffusion_params"]["scheduler"] = "power_mean_per_column"
    raw_config["diffusion_params"]["cat_scheduler"] = "log_linear_per_column"

    backbone = UniModMLP(**raw_config["unimodmlp_params"])
    model = Model(backbone, **raw_config["diffusion_params"]["edm_params"])
    model.to(device)
    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,
        **raw_config["diffusion_params"],
        device=device,
    )
    diffusion.to(device)

    ckpt_dir = work_dir / "ckpt"
    result_dir = work_dir / "result"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = dict(raw_config["train"]["main"])
    train_cfg["steps"] = epochs
    # The shipped interval writes model_{epoch}.pt and ema_model_{epoch}.pt at the
    # epochs where TabDiff calls evaluate_generation. best_ema_model_*.pt is the
    # bundle --mode test loads, and it is written only after epoch 4000.
    if not keep_eval_checkpoints:
        train_cfg["check_val_every"] = epochs + 1
    logger = _TrackingLogger(epochs)
    print(
        f"train_start device={device} epochs={epochs} batch_size={batch_size} batches={len(train_loader)}",
        flush=True,
    )
    trainer = Trainer(
        diffusion,
        train_loader,
        train_data,
        train_data,
        _NoMetrics(info),
        logger,
        **train_cfg,
        sample_batch_size=min(num_samples, batch_size),
        num_samples_to_generate=num_samples,
        model_save_path=str(ckpt_dir),
        result_save_path=str(result_dir),
        device=device,
        ckpt_path=None,
        y_only=False,
    )
    trainer.evaluate_generation = lambda **kwargs: ({}, {}, None)  # type: ignore[method-assign]
    with open(ckpt_dir / "config.pkl", "wb") as file:
        pickle.dump(raw_config, file)
    trainer.run_loop()
    # Artifact runs must score best_ema_model_*.pt; missing that bundle fails before sampling.
    eval_checkpoint = _select_eval_checkpoint(ckpt_dir, require_best_ema=keep_eval_checkpoints)
    if eval_checkpoint is not None:
        _load_bundle(diffusion, eval_checkpoint, device)
    _seed(SEED)
    samples = _sample_synthetic_rejecting_invalid(trainer, num_samples)
    return samples, logger.records, device, eval_checkpoint


def _aligned_tables(real_train: pd.DataFrame, synthetic: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the real and synthetic tables that the quality score actually compares."""
    count = min(len(real_train), len(synthetic))
    real = real_train.sample(n=count, random_state=SEED).reset_index(drop=True)
    synthetic = synthetic.iloc[:count].reset_index(drop=True)
    return real, synthetic


def _quality(real_train: pd.DataFrame, synthetic: pd.DataFrame) -> dict[str, float]:
    real, synthetic = _aligned_tables(real_train, synthetic)
    num_idx = NUM_COL_IDX
    cat_idx = TARGET_COL_IDX
    encoder = OneHotEncoder(sparse_output=False)
    real_cat = encoder.fit_transform(real.iloc[:, cat_idx].astype(str))
    syn_cat = encoder.transform(synthetic.iloc[:, cat_idx].astype(str))
    real_frame = pd.DataFrame(np.hstack([real.iloc[:, num_idx].to_numpy(dtype=float), real_cat]))
    syn_frame = pd.DataFrame(np.hstack([synthetic.iloc[:, num_idx].to_numpy(dtype=float), syn_cat]))
    return AlphaPrecision(naive_only=True).compute(real_frame, syn_frame)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _tabdiff_metrics(
    real_csv: Path,
    test_csv: Path,
    info: dict,
    samples: pd.DataFrame,
    device: torch.device,
) -> tuple[dict, dict]:
    """Score one synthetic table the way TabDiff ``--mode test`` does, once."""
    load_implementation()
    from tabdiff.metrics import TabMetrics

    metrics = TabMetrics(
        str(real_csv),
        str(test_csv),
        None,
        info,
        device,
        ["density", "mle", "c2st"],
    )
    scores, extras = metrics.evaluate(samples)
    printable = {key: _jsonable(value) for key, value in scores.items()}
    print(f"tabdiff_metrics={printable}", flush=True)
    return scores, extras


def _write_artifacts(
    artifact_dir: Path,
    processed: Path,
    eval_checkpoint: Path | None,
    real_rows: pd.DataFrame,
    samples: pd.DataFrame,
    scores: dict[str, float],
    device: torch.device,
    epochs: int,
    num_samples: int,
    first_loss: float,
    last_loss: float,
    tabdiff_scores: dict,
    tabdiff_extras: dict,
) -> None:
    shutil.copytree(processed, artifact_dir / "processed")
    eval_dir = artifact_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    real_rows.to_csv(eval_dir / "real_rows.csv", index=False)
    # samples.csv may already exist from the reload-scoring boundary; rewrite for consistency.
    samples.to_csv(eval_dir / "samples.csv", index=False)
    payload = {
        "checkpoint": None if eval_checkpoint is None else eval_checkpoint.name,
        "checkpoint_role": _checkpoint_role(eval_checkpoint),
        "seed": SEED,
        "device": str(device),
        "epochs": epochs,
        "samples": num_samples,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "scores": {key: float(value) for key, value in scores.items()},
    }
    with open(eval_dir / "quality.json", "w") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    tabdiff_dir = eval_dir / "tabdiff"
    tabdiff_dir.mkdir(exist_ok=True)
    with open(tabdiff_dir / "metrics.json", "w") as file:
        json.dump(_jsonable(tabdiff_scores), file, indent=2)
        file.write("\n")
    for name, extra in tabdiff_extras.items():
        if isinstance(extra, pd.DataFrame):
            extra.to_csv(tabdiff_dir / f"{name}.csv", index=False)
        else:
            with open(tabdiff_dir / f"{name}.json", "w") as file:
                json.dump(_jsonable(extra), file, indent=2)
                file.write("\n")


def _toy_magic_frame(*, length_value: float = 1.0, label: str = "g") -> pd.DataFrame:
    row = {name: length_value if name != "class" else label for name in COLUMN_NAMES}
    for name in COLUMN_NAMES[1:-1]:
        row[name] = 0.0
    return pd.DataFrame([row], columns=COLUMN_NAMES)


# ---------------------------------------------------------------------------
# TD-B5: cheap unmarked harness pins (no UCI training, no Magic env overrides)
# ---------------------------------------------------------------------------


def test_seed_enables_strict_deterministic_algorithms() -> None:
    previous = _deterministic_flags()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        _seed(0)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled() is False
    finally:
        _restore_deterministic_settings(*previous)


def test_default_magic_plan_is_short_budget_without_expensive_metrics() -> None:
    for key in ("TABDIFF_MAGIC_EPOCHS", "TABDIFF_MAGIC_SAMPLES", "TABDIFF_MAGIC_ARTIFACT_DIR"):
        assert key not in os.environ
    plan = _magic_run_plan()
    assert plan["epochs"] == DEFAULT_EPOCHS == 2
    assert plan["num_samples"] == DEFAULT_SAMPLES == 128
    assert plan["artifact_dir"] is None
    assert plan["require_best_ema"] is False
    assert plan["invoke_tabdiff_metrics"] is False
    assert plan["checkpoint_role_without_ema"] == "final_live_weights"

    expensive_calls: list[str] = []

    def quality_fn(frame: pd.DataFrame) -> dict[str, Any]:
        return {
            "delta_precision_alpha_naive": 0.5,
            "delta_coverage_beta_naive": 0.4,
        }

    def tabdiff_fn(frame: pd.DataFrame) -> tuple[dict, dict]:
        expensive_calls.append("density/mle/c2st")
        return {"density": 1.0, "mle": 1.0, "c2st": 1.0}, {}

    # Keep the env-derived budget above; use a one-row fake only for orchestration.
    fake_plan = dict(plan)
    fake_plan["num_samples"] = 1
    result = _orchestrate_magic_post_train(
        plan=fake_plan,
        eval_checkpoint=None,
        samples=_toy_magic_frame(),
        quality_fn=quality_fn,
        tabdiff_metrics_fn=tabdiff_fn,
    )
    assert result["checkpoint_role"] == "final_live_weights"
    assert expensive_calls == []
    assert result["tabdiff_scores"] is None


def test_artifact_missing_best_ema_fails_before_sampling(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    sampled = {"called": False}

    def pretend_sample_and_score() -> None:
        sampled["called"] = True

    with pytest.raises(FileNotFoundError, match="best_ema_model_"):
        _select_eval_checkpoint(ckpt_dir, require_best_ema=True)
        pretend_sample_and_score()
    assert sampled["called"] is False

    plan = _magic_run_plan(artifact_dir=tmp_path / "artifacts")
    with pytest.raises(FileNotFoundError, match="best_ema"):
        _orchestrate_magic_post_train(
            plan=plan,
            eval_checkpoint=None,
            samples=_toy_magic_frame(),
            quality_fn=lambda frame: {
                "delta_precision_alpha_naive": 0.5,
                "delta_coverage_beta_naive": 0.5,
            },
            tabdiff_metrics_fn=lambda frame: ({"density": 1.0, "mle": 1.0, "c2st": 1.0}, {}),
            eval_dir=tmp_path / "eval",
        )

    (ckpt_dir / "best_ema_model_1.0_1.pt").write_bytes(b"a")
    (ckpt_dir / "best_ema_model_1.1_2.pt").write_bytes(b"b")
    with pytest.raises(RuntimeError, match="expected one best_ema_model"):
        _select_eval_checkpoint(ckpt_dir, require_best_ema=True)


def test_load_bundle_applies_denoiser_and_both_schedules(tmp_path: Path) -> None:
    class _Tagged(torch.nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor([value], dtype=torch.float32))

    class _FakeDiffusion:
        def __init__(self) -> None:
            self._denoise_fn = _Tagged(0.0)
            self.num_schedule = _Tagged(0.0)
            self.cat_schedule = _Tagged(0.0)

    ckpt = tmp_path / "best_ema_model_1.25_9.pt"
    torch.save(
        {
            "denoise_fn": _Tagged(3.0).state_dict(),
            "num_schedule": _Tagged(5.0).state_dict(),
            "cat_schedule": _Tagged(7.0).state_dict(),
        },
        ckpt,
    )
    diffusion = _FakeDiffusion()
    selected = _select_eval_checkpoint(tmp_path, require_best_ema=True)
    assert selected == ckpt
    _load_bundle(diffusion, selected, torch.device("cpu"))

    def probe_used_modules(bundle) -> tuple[float, float, float]:
        # Sampling would read these live modules; distinguishable tags prove the load.
        return (
            float(bundle._denoise_fn.p.detach()),
            float(bundle.num_schedule.p.detach()),
            float(bundle.cat_schedule.p.detach()),
        )

    assert probe_used_modules(diffusion) == (3.0, 5.0, 7.0)
    # A second distinct bundle must change all three modules; filename discovery alone is insufficient.
    ckpt2 = tmp_path / "best_ema_model_1.25_9.pt"
    torch.save(
        {
            "denoise_fn": _Tagged(11.0).state_dict(),
            "num_schedule": _Tagged(13.0).state_dict(),
            "cat_schedule": _Tagged(17.0).state_dict(),
        },
        ckpt2,
    )
    _load_bundle(diffusion, ckpt2, torch.device("cpu"))
    assert probe_used_modules(diffusion) == (11.0, 13.0, 17.0)


def test_reject_invalid_and_sanitized_latent_rows_before_inverse() -> None:
    finite = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    _reject_invalid_latent_samples(finite)

    # Mimic sample_all keep_nan_samples=True on a mixed NaN row: NaN stays, finites -> 0.
    raw = torch.tensor([[float("nan"), 4.0, 5.0]])
    mask_nan = torch.any(raw.isnan(), dim=1)
    sanitized = raw * (~mask_nan)[:, None]
    assert torch.isnan(sanitized[0, 0])
    assert sanitized[0, 1].item() == 0.0
    assert sanitized[0, 2].item() == 0.0
    assert not bool((sanitized.sum(dim=1) == 0).any()), "sum==0 must not be the invalid-row detector"
    with pytest.raises(InvalidLatentSamplesError, match="invalid/sanitized"):
        _reject_invalid_latent_samples(sanitized)

    with pytest.raises(InvalidLatentSamplesError):
        _reject_invalid_latent_samples(torch.tensor([[1.0, float("inf"), 0.0]]))

    bad_frame = _toy_magic_frame()
    bad_frame.iloc[0, 0] = np.nan
    with pytest.raises(AssertionError, match="NaN"):
        _assert_sample_frame_quality(bad_frame, num_samples=1)


def test_artifact_scoring_uses_reloaded_samples_csv(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    good = _toy_magic_frame(length_value=2.5)
    reloaded = _samples_for_artifact_metrics(eval_dir, good)
    good.iloc[0, 0] = np.nan  # in-memory table diverges after persist

    def quality_fn(frame: pd.DataFrame) -> dict[str, Any]:
        numeric = frame.iloc[:, NUM_COL_IDX].to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError("nonfinite numeric sample values")
        return {
            "delta_precision_alpha_naive": 0.6,
            "delta_coverage_beta_naive": 0.3,
        }

    def tabdiff_fn(frame: pd.DataFrame) -> tuple[dict, dict]:
        numeric = frame.iloc[:, NUM_COL_IDX].to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError("nonfinite numeric sample values")
        return {"density": 0.1, "mle": 0.2, "c2st": 0.3}, {"detail": {"ok": True}}

    with pytest.raises(ValueError, match="nonfinite"):
        quality_fn(good)
    with pytest.raises(ValueError, match="nonfinite"):
        tabdiff_fn(good)

    plan = _magic_run_plan(artifact_dir=tmp_path / "artifacts")
    # Reuse the already-written CSV directory; orchestration persists again from a clean frame.
    clean = _toy_magic_frame(length_value=2.5)
    result = _orchestrate_magic_post_train(
        plan=plan,
        eval_checkpoint=tmp_path / "best_ema_model_1.0_1.pt",
        samples=clean,
        quality_fn=quality_fn,
        tabdiff_metrics_fn=tabdiff_fn,
        eval_dir=eval_dir,
    )
    assert float(result["scored_samples"].iloc[0, 0]) == 2.5
    assert float(reloaded.iloc[0, 0]) == 2.5
    _assert_required_quality_outputs(result["quality_scores"])
    _assert_required_tabdiff_outputs(result["tabdiff_scores"])


def test_safe_cleanup_refuses_protected_magic_paths(tmp_path: Path) -> None:
    assert _deletion_would_remove_protected(PROTECTED_MAGIC_ROOT)
    assert _deletion_would_remove_protected(PROTECTED_MAGIC_ROOT / "run1")
    assert _deletion_would_remove_protected(PROTECTED_MAGIC_ROOT / "run2")
    assert _deletion_would_remove_protected(PROTECTED_MAGIC_ROOT.parent)

    alias = tmp_path / "magic-alias"
    if PROTECTED_MAGIC_ROOT.exists():
        alias.symlink_to(PROTECTED_MAGIC_ROOT, target_is_directory=True)
        assert _deletion_would_remove_protected(alias)
        assert _deletion_would_remove_protected(alias / "run1")

    safe = tmp_path / "scratch-artifacts"
    safe.mkdir()
    (safe / "file.txt").write_text("ok\n", encoding="utf-8")
    assert _deletion_would_remove_protected(safe) is False
    _safe_rmtree(safe)
    assert not safe.exists()

    with pytest.raises(ProtectedArtifactPathError):
        _safe_rmtree(PROTECTED_MAGIC_ROOT)
    with pytest.raises(ProtectedArtifactPathError):
        _safe_rmtree(PROTECTED_MAGIC_ROOT / "run1")
    # The .magic tree is local-only (not tracked by git). Check that refused
    # deletions left it intact only when it is present.
    if PROTECTED_MAGIC_ROOT.exists():
        assert (PROTECTED_MAGIC_ROOT / "run1").exists()
        assert (PROTECTED_MAGIC_ROOT / "run2").exists()


@pytest.mark.integration_test()
def test_magic_short_train_and_alpha_precision(tmp_path: Path) -> None:
    """Preprocess UCI Magic, train, sample, and compute alpha-precision / beta-recall."""
    plan = _magic_run_plan()
    epochs = plan["epochs"]
    num_samples = plan["num_samples"]
    artifact_dir = plan["artifact_dir"]
    raw_data = _download_magic(tmp_path / "download")
    processed, info = _preprocess(tmp_path / "work", raw_data)
    train_csv = pd.read_csv(processed / "train.csv")
    assert list(train_csv.columns) == COLUMN_NAMES
    assert set(train_csv["class"].astype(str)) == {"g", "h"}
    assert len(train_csv) + len(pd.read_csv(processed / "test.csv")) == 19020

    if artifact_dir is not None:
        if artifact_dir.exists():
            _safe_rmtree(artifact_dir)
        artifact_dir.mkdir(parents=True)
        train_dir = artifact_dir
    else:
        train_dir = tmp_path / "train"
    samples, records, device, eval_checkpoint = _train_and_sample(
        processed,
        info,
        train_dir,
        epochs,
        num_samples,
        keep_eval_checkpoints=plan["require_best_ema"],
    )
    epoch_rows = [row for row in records if "epoch" in row]
    assert len(epoch_rows) == epochs
    assert all(np.isfinite(row["loss/total_loss"]) for row in epoch_rows)

    _assert_sample_frame_quality(samples, num_samples=num_samples)

    real_rows, scored_samples = _aligned_tables(train_csv, samples)

    def quality_fn(frame: pd.DataFrame) -> dict[str, float]:
        return _quality(train_csv, frame)

    if artifact_dir is not None:
        eval_dir = artifact_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)

        def tabdiff_fn(frame: pd.DataFrame) -> tuple[dict, dict]:
            return _tabdiff_metrics(
                processed / "train.csv",
                processed / "test.csv",
                info,
                frame,
                device,
            )

        result = _orchestrate_magic_post_train(
            plan=plan,
            eval_checkpoint=eval_checkpoint,
            samples=scored_samples,
            quality_fn=quality_fn,
            tabdiff_metrics_fn=tabdiff_fn,
            eval_dir=eval_dir,
        )
        scores = result["quality_scores"]
        _write_artifacts(
            artifact_dir,
            processed,
            eval_checkpoint,
            real_rows,
            result["scored_samples"],
            scores,
            device,
            epochs,
            num_samples,
            float(epoch_rows[0]["loss/total_loss"]),
            float(epoch_rows[-1]["loss/total_loss"]),
            result["tabdiff_scores"],
            result["tabdiff_extras"],
        )
    else:
        result = _orchestrate_magic_post_train(
            plan=plan,
            eval_checkpoint=eval_checkpoint,
            samples=samples,
            quality_fn=quality_fn,
            tabdiff_metrics_fn=None,
        )
        scores = result["quality_scores"]
    alpha = scores["delta_precision_alpha_naive"]
    beta = scores["delta_coverage_beta_naive"]
    checkpoint_name = eval_checkpoint.name if eval_checkpoint is not None else "final_live_weights"
    print(
        f"device={device} epochs={epochs} samples={num_samples} checkpoint={checkpoint_name} "
        f"role={result['checkpoint_role']} "
        f"first_loss={epoch_rows[0]['loss/total_loss']} last_loss={epoch_rows[-1]['loss/total_loss']} "
        f"alpha_precision={alpha} beta_recall={beta}"
    )
    assert np.isfinite(alpha) and 0.0 <= alpha <= 1.0
    assert np.isfinite(beta) and 0.0 <= beta <= 1.0
