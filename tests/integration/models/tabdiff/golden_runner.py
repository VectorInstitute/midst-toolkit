"""Run TabDiff preprocessing, training and sampling on tiny fixtures, for golden comparisons.

The training and sampling path is the shared workflow in ``midst_toolkit.models.tabdiff.workflow``.
Only the fixture policy (paths, budgets, and the deterministic sampler settings) is defined here.
Golden files are written with:

    python -m tests.integration.models.tabdiff.golden_runner
    python -m tests.integration.models.tabdiff.golden_runner --dataset berka
    python -m tests.integration.models.tabdiff.golden_runner --dataset diabetes
    python -m tests.integration.models.tabdiff.golden_runner --dataset all
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from midst_toolkit.models.tabdiff.workflow import (
    SEED,
    build_diffusion,
    build_trainer,
    configure_model,
    load_shipped_config,
    load_train_data,
    make_loader,
    process_table,
    sample_rejecting_invalid,
    seed_everything,
    to_jsonable,
)


# Native ATen and MKL dispatch can change the fitted weights enough to flip a sampled category.
# Apply these settings at process startup for both fixture generation and golden comparisons.
GOLDEN_CPU_ENV = {"ATEN_CPU_CAPABILITY": "default", "MKL_CBWR": "COMPATIBLE"}
ASSETS_ROOT = Path(__file__).resolve().parents[2] / "assets"
BATCH_SIZE = 32
NUM_TRAIN_EPOCHS = 2
NUM_SAMPLES = 20
PREPROCESS_FILES = (
    "X_num_train.npy",
    "X_cat_train.npy",
    "y_train.npy",
    "X_num_test.npy",
    "X_cat_test.npy",
    "y_test.npy",
    "train.csv",
    "test.csv",
    "info.json",
)
ABSOLUTE_PATH_KEYS = ("data_path", "test_path", "val_path", "label_encoders_path")


@dataclass(frozen=True)
class Fixture:
    """One TabDiff golden fixture (Berka or Diabetes)."""

    key: str
    asset_dir: Path
    dataset_name: str

    @property
    def golden_dir(self) -> Path:
        return self.asset_dir / "golden"


FIXTURES: dict[str, Fixture] = {
    "berka": Fixture(
        key="berka",
        asset_dir=ASSETS_ROOT / "tabdiff",
        dataset_name="trans",
    ),
    "diabetes": Fixture(
        key="diabetes",
        asset_dir=ASSETS_ROOT / "tabdiff_diabetes",
        dataset_name="diabetes",
    ),
}


class RecordingLogger:
    """Stand-in for the wandb logger that records every logged dictionary."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def define_metric(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log(self, data: dict[str, Any]) -> None:
        self.records.append({key: to_jsonable(value) for key, value in data.items()})


def run_preprocess(work_dir: Path, fixture: Fixture | None = None) -> Path:
    """Run preprocessing on a fixture inside ``work_dir`` and return the processed data directory."""
    fixture = fixture or FIXTURES["berka"]
    with open(fixture.asset_dir / "Info" / f"{fixture.dataset_name}.json") as file:
        info = json.load(file)
    info["data_path"] = str(fixture.asset_dir / info["data_path"])
    info["test_path"] = str(fixture.asset_dir / info["test_path"])
    encoders = info.get("label_encoders_path")
    if encoders and not Path(encoders).is_absolute():
        info["label_encoders_path"] = str(fixture.asset_dir / encoders)
    return process_table(work_dir, fixture.dataset_name, info)


def normalize_info(info: dict[str, Any], asset_dir: Path) -> dict[str, Any]:
    """Make the info file comparable across machines by replacing absolute fixture paths."""
    normalized = dict(info)
    for key in ABSOLUTE_PATH_KEYS:
        value = normalized.get(key)
        if not value:
            continue
        path = Path(str(value))
        try:
            normalized[key] = str(path.relative_to(asset_dir))
        except ValueError:
            for prefix in ("raw_data/", "data/", "diabetes_test.pkl", "trans_label_encoders.pkl"):
                text = str(value)
                idx = text.find(prefix)
                if idx >= 0:
                    normalized[key] = text[idx:]
                    break
    return normalized


def run_preprocess_outputs(processed_dir: Path, fixture: Fixture | None = None) -> dict[str, Any]:
    """Load the files written by preprocessing, in the form the golden files store them."""
    fixture = fixture or FIXTURES["berka"]
    outputs: dict[str, Any] = {}
    for name in PREPROCESS_FILES:
        path = processed_dir / name
        if name.endswith(".npy"):
            outputs[name] = np.load(path, allow_pickle=True)
        elif name.endswith(".csv"):
            outputs[name] = pd.read_csv(path)
        else:
            with open(path) as file:
                outputs[name] = normalize_info(json.load(file), fixture.asset_dir)
    return outputs


def run_train_and_sample(
    processed_dir: Path,
    output_dir: Path,
    fixture: Fixture | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Train TabDiff for ``NUM_TRAIN_EPOCHS`` epochs and draw ``NUM_SAMPLES`` samples."""
    fixture = fixture or FIXTURES["berka"]
    device = torch.device("cpu")
    with open(processed_dir / "info.json") as file:
        info = json.load(file)

    seed_everything(SEED)
    train_data = load_train_data(fixture.dataset_name, processed_dir, info)
    config = configure_model(load_shipped_config(), train_data)
    # Golden fixtures use the deterministic sampler settings.
    config["diffusion_params"]["sampler_params"]["stochastic_sampler"] = False
    config["diffusion_params"]["sampler_params"]["second_order_correction"] = False
    diffusion = build_diffusion(config, train_data, device)

    ckpt_dir = output_dir / "ckpt"
    result_dir = output_dir / "result"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = dict(config["train"]["main"])
    train_cfg["steps"] = NUM_TRAIN_EPOCHS
    train_cfg["batch_size"] = BATCH_SIZE
    train_cfg["check_val_every"] = NUM_TRAIN_EPOCHS + 1
    logger = RecordingLogger()
    trainer = build_trainer(
        diffusion,
        make_loader(train_data, BATCH_SIZE, SEED),
        train_data,
        info,
        logger,
        train_cfg,
        device=device,
        ckpt_dir=ckpt_dir,
        result_dir=result_dir,
        num_samples=NUM_SAMPLES,
        sample_batch_size=NUM_SAMPLES,
    )
    trainer.run_loop()
    seed_everything(SEED)
    samples = sample_rejecting_invalid(trainer, NUM_SAMPLES)
    return logger.records, samples


def write_golden(fixture: Fixture, output_dir: Path | None = None) -> Path:
    """Generate every golden file for one fixture."""
    target = fixture.golden_dir if output_dir is None else output_dir
    scratch = fixture.asset_dir / "_scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    processed_dir = run_preprocess(scratch, fixture)
    preprocess_dir = target / "preprocess"
    training_dir = target / "training"
    sampling_dir = target / "sampling"
    for directory in (preprocess_dir, training_dir, sampling_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for name in PREPROCESS_FILES:
        src_path = processed_dir / name
        if name == "info.json":
            with open(src_path) as file:
                info = normalize_info(json.load(file), fixture.asset_dir)
            with open(preprocess_dir / name, "w") as file:
                json.dump(info, file, indent=4)
                file.write("\n")
        else:
            shutil.copy(src_path, preprocess_dir / name)

    records, samples = run_train_and_sample(processed_dir, scratch / "train", fixture)
    epoch_records = [record for record in records if "epoch" in record]
    with open(training_dir / "losses.json", "w") as file:
        json.dump(epoch_records, file, indent=2)
        file.write("\n")
    samples.to_csv(sampling_dir / "samples.csv", index=False)
    return target


def write_goldens(dataset: str = "all") -> list[Path]:
    """Write goldens for one fixture key or all."""
    if dataset == "all":
        keys = list(FIXTURES)
    else:
        if dataset not in FIXTURES:
            raise SystemExit(f"Unknown dataset {dataset!r}; choose from {sorted(FIXTURES)} or 'all'")
        keys = [dataset]
    written: list[Path] = []
    for key in keys:
        path = write_golden(FIXTURES[key])
        print(f"Golden files written to {path}")
        written.append(path)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="all",
        choices=[*FIXTURES, "all"],
        help="Which fixture goldens to regenerate (default: all).",
    )
    args = parser.parse_args()
    if any(os.environ.get(key) != value for key, value in GOLDEN_CPU_ENV.items()):
        os.execve(
            sys.executable,
            [sys.executable, "-m", "tests.integration.models.tabdiff.golden_runner", *sys.argv[1:]],
            {**os.environ, **GOLDEN_CPU_ENV},
        )
    write_goldens(args.dataset)
