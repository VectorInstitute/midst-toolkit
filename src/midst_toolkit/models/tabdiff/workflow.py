"""Shared TabDiff workflow for the Magic example, the integration harnesses, and the golden runner.

Every path builds and runs TabDiff through the same functions: one seed procedure, one batch
loader, one model and trainer construction, one invalid-latent guard, one bundle format, and one
definition of the UCI Magic table. Path-specific policy (budgets, logging, checkpoint selection,
and test stubs) stays with its caller.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from midst_toolkit.common.random import set_all_random_seeds


SEED = 0
PACKAGE_DIR = Path(__file__).resolve().parent
SHIPPED_CONFIG = PACKAGE_DIR / "tabdiff" / "configs" / "tabdiff_configs.toml"
# Top-level names that come from PACKAGE_DIR, not from the repository root.
VENDORED_MODULES = ("tabdiff", "src", "utils_train", "process_dataset")

MAGIC_URL = "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip"
MAGIC_MEMBER = "magic04.data"
MAGIC_ROWS = 19020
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
ALLOWED_CLASSES = frozenset({"g", "h"})
BUNDLE_PARTS = ("denoise_fn", "num_schedule", "cat_schedule")


class InvalidLatentSamplesError(RuntimeError):
    """Raised when sampled latents contain nonfinite rows before the inverse transform."""


class NoMetrics:
    """Stand-in for the evaluation object. Sampling only needs the table info from it."""

    def __init__(self, info: dict) -> None:
        """Store the Info record that sampling reads."""
        self.info = info


def seed_everything(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch, and require strict deterministic kernels."""
    # cuBLAS reads this variable at its first call on CUDA. It is set here so the requirement
    # sits next to the deterministic-kernel setting it supports.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_all_random_seeds(seed, use_deterministic_torch_algos=True, disable_torch_benchmarking=True)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(dataset: Dataset, batch_size: int, seed: int = SEED) -> DataLoader:
    """Return a shuffled loader whose batch order is fixed by ``seed``."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)


def _module_locations(module: Any) -> list[Path]:
    file = getattr(module, "__file__", None)
    if file:
        return [Path(file).resolve()]
    return [Path(entry).resolve() for entry in getattr(module, "__path__", [])]


def _is_under_package(module: Any) -> bool:
    locations = _module_locations(module)
    return bool(locations) and all(PACKAGE_DIR in location.parents for location in locations)


def activate_package_imports() -> None:
    """Import the vendored TabDiff modules from ``PACKAGE_DIR`` and verify where they came from.

    ``sys.path`` changes do not replace a module that is already cached. If a vendored name is
    already loaded from another location, this raises ``RuntimeError``. Run in a fresh process.
    """
    for name in VENDORED_MODULES:
        loaded = sys.modules.get(name)
        if loaded is not None and not _is_under_package(loaded):
            raise RuntimeError(
                f"module {name!r} is already loaded from {_module_locations(loaded)}; run in a fresh process"
            )
    package = str(PACKAGE_DIR)
    if package not in sys.path:
        sys.path.insert(0, package)
    import process_dataset  # noqa: F401, PLC0415
    import tabdiff.trainer  # noqa: F401, PLC0415
    import utils_train  # noqa: F401, PLC0415

    import src  # noqa: F401, PLC0415

    for name in VENDORED_MODULES:
        module = sys.modules[name]
        if not _is_under_package(module):
            raise RuntimeError(f"module {name!r} resolved to {_module_locations(module)}, not under {PACKAGE_DIR}")


def fetch_magic(dest_dir: Path) -> Path:
    """Download and extract ``magic04.data`` into ``dest_dir`` and return its path.

    An existing extracted file is reused without a network request.
    """
    import zipfile  # noqa: PLC0415
    from urllib import request  # noqa: PLC0415

    dest_dir = dest_dir.expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    data_path = dest_dir / MAGIC_MEMBER
    if data_path.is_file():
        return data_path
    zip_path = dest_dir / "magic.zip"
    request.urlretrieve(MAGIC_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extract(MAGIC_MEMBER, dest_dir)
    return data_path


def magic_info(raw_path: Path) -> dict:
    """Return the Info record that ``process_dataset`` reads for the Magic table (no header row)."""
    return {
        "name": "magic",
        "task_type": "binclass",
        "header": None,
        "column_names": COLUMN_NAMES,
        "num_col_idx": NUM_COL_IDX,
        "cat_col_idx": [],
        "target_col_idx": TARGET_COL_IDX,
        "file_type": "csv",
        "data_path": str(raw_path),
        "val_path": None,
        "test_path": None,
    }


def process_table(work_dir: Path, dataset_name: str, info: dict) -> Path:
    """Write ``data/Info/<dataset_name>.json`` and run ``process_data``. Return the processed directory.

    ``process_data`` resolves ``data/Info`` relative to the working directory, so the working
    directory is changed only for that call and restored afterwards.
    """
    activate_package_imports()
    import process_dataset  # noqa: PLC0415

    (work_dir / "data" / "Info").mkdir(parents=True, exist_ok=True)
    # process_data writes its .npy and .csv outputs into data/<name> without creating it.
    (work_dir / "data" / dataset_name).mkdir(parents=True, exist_ok=True)
    (work_dir / "data" / "Info" / f"{dataset_name}.json").write_text(json.dumps(info, indent=4))
    previous = os.getcwd()
    os.chdir(work_dir)
    try:
        process_dataset.process_data(dataset_name)
    finally:
        os.chdir(previous)
    return work_dir / "data" / dataset_name


def load_train_data(dataset_name: str, processed_dir: Path, info: dict) -> Any:
    """Return the TabDiff training dataset for a processed table, without dequantization."""
    activate_package_imports()
    from utils_train import TabDiffDataset  # noqa: PLC0415

    return TabDiffDataset(
        dataset_name,
        str(processed_dir),
        info,
        y_only=False,
        isTrain=True,
        dequant_dist="none",
        int_dequant_factor=0,
    )


def load_shipped_config() -> dict:
    """Load the shipped TabDiff configuration. Callers modify the returned dictionary."""
    from midst_toolkit.models.tabdiff.config import load_config  # noqa: PLC0415

    return load_config(str(SHIPPED_CONFIG))


def configure_model(config: dict, train_data: Any) -> dict:
    """Set the data-dependent dimensions and the learnable per-column schedules.

    ``tabdiff/main.py`` enables learnable per-column schedules unless asked not to.
    """
    config["unimodmlp_params"]["d_numerical"] = train_data.d_numerical
    config["unimodmlp_params"]["categories"] = (train_data.categories + 1).tolist()
    config["diffusion_params"]["scheduler"] = "power_mean_per_column"
    config["diffusion_params"]["cat_scheduler"] = "log_linear_per_column"
    return config


def build_diffusion(config: dict, train_data: Any, device: torch.device) -> Any:
    """Build the denoiser and the unified diffusion process on ``device``."""
    from midst_toolkit.models.tabdiff.model import Model, UnifiedCtimeDiffusion, UniModMLP  # noqa: PLC0415

    backbone = UniModMLP(**config["unimodmlp_params"])
    model = Model(backbone, **config["diffusion_params"]["edm_params"])
    model.to(device)
    diffusion = UnifiedCtimeDiffusion(
        num_classes=train_data.categories,
        num_numerical_features=train_data.d_numerical,
        denoise_fn=model,
        y_only_model=None,
        **config["diffusion_params"],
        device=device,
    )
    diffusion.to(device)
    return diffusion


def build_trainer(
    diffusion: Any,
    train_loader: DataLoader,
    train_data: Any,
    info: dict,
    logger: Any,
    train_cfg: dict,
    *,
    device: torch.device,
    ckpt_dir: Path,
    result_dir: Path,
    num_samples: int,
    sample_batch_size: int,
    ckpt_path: str | None = None,
) -> Any:
    """Build the vendored ``Trainer``. ``train_cfg`` holds the ``train.main`` settings for this run."""
    activate_package_imports()
    from tabdiff.trainer import Trainer  # noqa: PLC0415

    return Trainer(
        diffusion,
        train_loader,
        train_data,
        train_data,
        NoMetrics(info),
        logger,
        **train_cfg,
        sample_batch_size=sample_batch_size,
        num_samples_to_generate=num_samples,
        model_save_path=str(ckpt_dir),
        result_save_path=str(result_dir),
        device=device,
        ckpt_path=ckpt_path,
        y_only=False,
    )


def reject_invalid_latents(sample: torch.Tensor) -> None:
    """Fail before the inverse transform if any latent row has a nonfinite value."""
    if sample.ndim != 2:
        raise InvalidLatentSamplesError(f"expected a 2D latent sample tensor, got shape {tuple(sample.shape)}")
    bad = torch.any(~torch.isfinite(sample), dim=1)
    if bool(bad.any()):
        indices = torch.nonzero(bad, as_tuple=False).flatten().tolist()
        raise InvalidLatentSamplesError(
            f"refusing to inverse-transform {len(indices)} invalid latent row(s) at indices {indices}"
        )


def sample_rejecting_invalid(trainer: Any, num_samples: int) -> pd.DataFrame:
    """Sample through the trainer, checking each latent batch before the inverse transform."""
    diffusion = trainer.diffusion
    original = diffusion.sample_all

    def guarded_sample_all(*args: Any, **kwargs: Any) -> torch.Tensor:
        sample = original(*args, **kwargs)
        reject_invalid_latents(sample)
        return sample

    diffusion.sample_all = guarded_sample_all
    try:
        return trainer.sample_synthetic(num_samples, keep_nan_samples=True, ema=False)
    finally:
        diffusion.sample_all = original


def capture_bundle(denoise_fn: Any, num_schedule: Any, cat_schedule: Any) -> dict:
    """Copy the denoiser and both noise schedules to CPU and require finite tensors."""
    modules = {"denoise_fn": denoise_fn, "num_schedule": num_schedule, "cat_schedule": cat_schedule}
    bundle = {
        name: {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        for name, module in modules.items()
    }
    assert_finite_bundle(bundle)
    return bundle


def assert_finite_bundle(bundle: dict) -> None:
    """Require all three parts and finite tensors in each."""
    if set(bundle) != set(BUNDLE_PARTS):
        raise RuntimeError(f"bundle parts {sorted(bundle)} do not match {sorted(BUNDLE_PARTS)}")
    for part, state in bundle.items():
        for key, value in state.items():
            if not bool(torch.isfinite(value).all()):
                raise RuntimeError(f"non-finite tensor {part}.{key}")


def save_bundle(path: Path, bundle: dict) -> None:
    """Write a finite bundle to ``path``."""
    assert_finite_bundle(bundle)
    torch.save(bundle, path)


def load_bundle(diffusion: Any, path: Path, device: torch.device) -> None:
    """Load a bundle into the live denoiser and both noise schedules, after checking its tensors."""
    bundle = torch.load(path, map_location=device, weights_only=True)
    assert_finite_bundle(bundle)
    diffusion._denoise_fn.load_state_dict(bundle["denoise_fn"])
    diffusion.num_schedule.load_state_dict(bundle["num_schedule"])
    diffusion.cat_schedule.load_state_dict(bundle["cat_schedule"])


def assert_sample_frame(samples: pd.DataFrame, num_samples: int) -> None:
    """Require the expected columns, row count, finite numeric values, and valid class labels."""
    if list(samples.columns) != COLUMN_NAMES:
        raise RuntimeError(f"sample columns {list(samples.columns)} do not match {COLUMN_NAMES}")
    if len(samples) != num_samples:
        raise RuntimeError(f"expected {num_samples} sample rows, got {len(samples)}")
    if samples.isna().any().any():
        raise RuntimeError("synthetic sample frame contains NaN cells")
    numeric = samples.iloc[:, NUM_COL_IDX].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise RuntimeError("synthetic sample frame contains non-finite numeric values")
    classes = set(samples["class"].astype(str))
    if not classes <= ALLOWED_CLASSES:
        raise RuntimeError(f"unexpected class labels {sorted(classes - ALLOWED_CLASSES)}")


def assert_magic_rows(processed_dir: Path) -> None:
    """Require all 19,020 Magic rows across the train and test splits."""
    rows = len(pd.read_csv(processed_dir / "train.csv")) + len(pd.read_csv(processed_dir / "test.csv"))
    if rows != MAGIC_ROWS:
        raise RuntimeError(f"expected {MAGIC_ROWS} Magic rows, found {rows}")


def align_tables(
    real_train: pd.DataFrame, synthetic: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return equal-length real and synthetic tables for the quality score.

    The real rows are a seeded random subset of the training table. The synthetic rows are its first rows.
    """
    count = min(len(real_train), len(synthetic))
    real = real_train.sample(n=count, random_state=seed).reset_index(drop=True)
    return real, synthetic.iloc[:count].reset_index(drop=True)


def score_alpha_naive(real_train: pd.DataFrame, synthetic: pd.DataFrame, seed: int = SEED) -> dict[str, float]:
    """Naive alpha precision, beta coverage, and authenticity on aligned tables.

    ``AlphaPrecision(naive_only=True)`` runs the full underlying evaluator and filters the
    returned metrics. It does not skip the representation-model computation.
    """
    from sklearn.preprocessing import OneHotEncoder  # noqa: PLC0415

    from midst_toolkit.evaluation.quality.alpha_precision import AlphaPrecision  # noqa: PLC0415

    real, synth = align_tables(real_train, synthetic, seed)
    encoder = OneHotEncoder(sparse_output=False)
    real_cat = encoder.fit_transform(real.iloc[:, TARGET_COL_IDX].astype(str))
    synth_cat = encoder.transform(synth.iloc[:, TARGET_COL_IDX].astype(str))
    real_frame = pd.DataFrame(np.hstack([real.iloc[:, NUM_COL_IDX].to_numpy(dtype=float), real_cat]))
    synth_frame = pd.DataFrame(np.hstack([synth.iloc[:, NUM_COL_IDX].to_numpy(dtype=float), synth_cat]))
    scores = AlphaPrecision(naive_only=True).compute(real_frame, synth_frame)
    return {str(key): float(value) for key, value in scores.items()}


def to_jsonable(value: Any) -> Any:
    """Convert NumPy, torch, and Path values to plain JSON types."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (Path, torch.device)):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    """Write ``value`` as JSON. NaN and infinity are rejected."""
    path.write_text(json.dumps(to_jsonable(value), indent=2, allow_nan=False) + "\n")
