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
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any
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


def _epoch_budget() -> int:
    return int(os.environ.get("TABDIFF_MAGIC_EPOCHS", DEFAULT_EPOCHS))


def _sample_budget() -> int:
    return int(os.environ.get("TABDIFF_MAGIC_SAMPLES", DEFAULT_SAMPLES))


def _artifact_dir() -> Path | None:
    raw = os.environ.get("TABDIFF_MAGIC_ARTIFACT_DIR")
    if not raw:
        return None
    return Path(raw)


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
    """Fix Python, NumPy, and PyTorch RNGs and require deterministic kernels."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    set_all_random_seeds(seed, use_deterministic_torch_algos=True, disable_torch_benchmarking=True)
    # Strict mode matches the TabDiff golden runner: a nondeterministic kernel fails the run.
    torch.use_deterministic_algorithms(True)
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
    from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion
    from tabdiff.modules.main_modules import Model, UniModMLP
    from tabdiff.trainer import Trainer
    from utils_train import TabDiffDataset

    import src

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
    raw_config = src.load_config(str(impl_dir / "tabdiff" / "configs" / "tabdiff_configs.toml"))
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
    # TabDiff --mode test scores best_ema_model_*.pt. Load that bundle when this
    # run produced one, then draw the samples the quality file records.
    eval_checkpoints = sorted(ckpt_dir.glob("best_ema_model_*.pt"))
    if len(eval_checkpoints) > 1:
        names = ", ".join(path.name for path in eval_checkpoints)
        raise RuntimeError(f"expected one best_ema_model checkpoint, found {names}")
    eval_checkpoint = eval_checkpoints[0] if eval_checkpoints else None
    if eval_checkpoint is not None:
        _load_bundle(diffusion, eval_checkpoint, device)
    _seed(SEED)
    samples = trainer.sample_synthetic(num_samples, keep_nan_samples=True, ema=False)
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
    eval_dir.mkdir()
    real_rows.to_csv(eval_dir / "real_rows.csv", index=False)
    samples.to_csv(eval_dir / "samples.csv", index=False)
    payload = {
        "checkpoint": None if eval_checkpoint is None else eval_checkpoint.name,
        "checkpoint_role": "best_ema_model" if eval_checkpoint is not None else "final_live_weights",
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
    tabdiff_dir.mkdir()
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


@pytest.mark.integration_test()
def test_magic_short_train_and_alpha_precision(tmp_path: Path) -> None:
    """Preprocess UCI Magic, train, sample, and compute alpha-precision / beta-recall."""
    epochs = _epoch_budget()
    num_samples = _sample_budget()
    artifact_dir = _artifact_dir()
    raw_data = _download_magic(tmp_path / "download")
    processed, info = _preprocess(tmp_path / "work", raw_data)
    train_csv = pd.read_csv(processed / "train.csv")
    assert list(train_csv.columns) == COLUMN_NAMES
    assert set(train_csv["class"].astype(str)) == {"g", "h"}
    assert len(train_csv) + len(pd.read_csv(processed / "test.csv")) == 19020

    if artifact_dir is not None:
        if artifact_dir.exists():
            shutil.rmtree(artifact_dir)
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
        keep_eval_checkpoints=artifact_dir is not None,
    )
    epoch_rows = [row for row in records if "epoch" in row]
    assert len(epoch_rows) == epochs
    assert all(np.isfinite(row["loss/total_loss"]) for row in epoch_rows)

    assert list(samples.columns) == COLUMN_NAMES
    assert len(samples) == num_samples
    assert not samples.isna().any().any()
    assert set(samples["class"].astype(str)) <= {"g", "h"}

    real_rows, scored_samples = _aligned_tables(train_csv, samples)
    scores = _quality(train_csv, samples)
    alpha = scores["delta_precision_alpha_naive"]
    beta = scores["delta_coverage_beta_naive"]
    if artifact_dir is not None:
        tabdiff_scores, tabdiff_extras = _tabdiff_metrics(
            processed / "train.csv",
            processed / "test.csv",
            info,
            samples,
            device,
        )
        _write_artifacts(
            artifact_dir,
            processed,
            eval_checkpoint,
            real_rows,
            scored_samples,
            scores,
            device,
            epochs,
            num_samples,
            float(epoch_rows[0]["loss/total_loss"]),
            float(epoch_rows[-1]["loss/total_loss"]),
            tabdiff_scores,
            tabdiff_extras,
        )
    checkpoint_name = eval_checkpoint.name if eval_checkpoint is not None else "final_live_weights"
    print(
        f"device={device} epochs={epochs} samples={num_samples} checkpoint={checkpoint_name} "
        f"first_loss={epoch_rows[0]['loss/total_loss']} last_loss={epoch_rows[-1]['loss/total_loss']} "
        f"alpha_precision={alpha} beta_recall={beta}"
    )
    assert np.isfinite(alpha) and 0.0 <= alpha <= 1.0
    assert np.isfinite(beta) and 0.0 <= beta <= 1.0
