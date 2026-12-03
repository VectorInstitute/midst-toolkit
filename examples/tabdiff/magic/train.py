"""Train TabDiff on the UCI Magic gamma telescope table and write synthetic samples.

Run from the repository root (``-m`` is required so the ``examples`` package resolves):

    python -m examples.tabdiff.magic.train                     # smoke profile: 2 epochs, 128 samples
    python -m examples.tabdiff.magic.train --epochs 200 --checkpoint-every 50 \\
        --run-name magic-200 --work-dir <scratch> --output-dir <scratch>   # verification profile

See ``examples/tabdiff/magic/README.md`` for profiles, outputs, and limits.

Checkpoint selection uses training loss only. It is not held-out validation.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import pickle
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# CUBLAS needs this before the first cuBLAS call, so it is set before torch is imported.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from midst_toolkit.models.tabdiff.workflow import (  # noqa: E402
    MAGIC_ROWS,
    SEED,
    SHIPPED_CONFIG,
    assert_magic_rows,
    assert_sample_frame,
    build_diffusion,
    build_trainer,
    capture_bundle,
    configure_model,
    fetch_magic,
    load_bundle,
    load_shipped_config,
    load_train_data,
    magic_info,
    make_loader,
    process_table,
    sample_rejecting_invalid,
    save_bundle,
    score_alpha_naive,
    seed_everything,
    to_jsonable,
    write_json,
)


EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parents[2]
PROTECTED_ROOT = REPO_ROOT / "tests" / "integration" / "models" / "tabdiff" / ".magic"
SMOKE_EPOCHS = 2
SMOKE_SAMPLES = 128
VERIFICATION_EPOCHS = 200
VERIFICATION_CHECKPOINT_EVERY = 50
SCORE_CHOICES = ("none", "alpha")
LOSS_KEYS = (
    "loss/d_loss",
    "loss/c_loss",
    "loss/total_loss",
    "ema_loss/d_loss",
    "ema_loss/c_loss",
    "ema_loss/total_loss",
)


class ProtectedPathError(ValueError):
    """Raised when a run directory would sit inside the protected Magic artifact tree."""


@dataclass(frozen=True)
class RunPlan:
    """Budget and options for one run. Validated on construction."""

    epochs: int = SMOKE_EPOCHS
    samples: int = SMOKE_SAMPLES
    checkpoint_every: int | None = None
    score: str = "none"
    seed: int = SEED

    def __post_init__(self) -> None:
        """Reject budgets and options that cannot produce a valid run."""
        if self.epochs < 1:
            raise ValueError("--epochs must be at least 1")
        if self.samples < 1:
            raise ValueError("--samples must be at least 1")
        if self.checkpoint_every is not None and self.checkpoint_every < 1:
            raise ValueError("--checkpoint-every must be at least 1")
        if self.score not in SCORE_CHOICES:
            raise ValueError(f"--score must be one of {SCORE_CHOICES}")

    @property
    def label(self) -> str:
        """Name the profile: ``smoke``, ``verification``, or ``custom``."""
        shape = (self.epochs, self.checkpoint_every, self.samples)
        if shape == (SMOKE_EPOCHS, None, SMOKE_SAMPLES):
            return "smoke"
        if shape == (VERIFICATION_EPOCHS, VERIFICATION_CHECKPOINT_EVERY, SMOKE_SAMPLES):
            return "verification"
        return "custom"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser. Defaults are the smoke profile."""
    parser = argparse.ArgumentParser(
        prog="python -m examples.tabdiff.magic.train",
        description=(
            "Train TabDiff on UCI Magic and write synthetic samples. Default: smoke profile "
            "(2 epochs, 128 samples, live weights). Verification profile: --epochs 200 --checkpoint-every 50."
        ),
    )
    parser.add_argument("--epochs", type=int, default=SMOKE_EPOCHS, help="Training epochs (default: 2).")
    parser.add_argument(
        "--samples", type=int, default=SMOKE_SAMPLES, help="Synthetic rows to generate (default: 128)."
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help=(
            "Save the lowest-training-loss raw and EMA states per block of this many epochs. "
            "Sampling then loads the EMA state with the lowest EMA training loss. Off by default."
        ),
    )
    parser.add_argument(
        "--score",
        choices=SCORE_CHOICES,
        default="none",
        help="'alpha' adds naive alpha precision, beta coverage, and authenticity (default: none).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Subdirectory name under data/ and results/ (default: timestamp).",
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Work directory (default: data/<run-name>).")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Output directory (default: results/<run-name>)."
    )
    return parser


def resolve_run_dirs(run_name: str | None, work_dir: Path | None, output_dir: Path | None) -> tuple[Path, Path]:
    """Return absolute work and output directories. Refuse the protected Magic artifact tree."""
    name = run_name or dt.datetime.now().strftime("magic-%Y%m%d-%H%M%S")
    if Path(name).name != name:
        raise ValueError("--run-name must be a plain directory name")
    work = _absolute(work_dir or EXAMPLE_DIR / "data" / name)
    output = _absolute(output_dir or EXAMPLE_DIR / "results" / name)
    if work == output:
        raise ValueError("--work-dir and --output-dir must differ")
    for path in (work, output):
        if path == PROTECTED_ROOT or PROTECTED_ROOT in path.parents:
            raise ProtectedPathError(f"{path} is inside the protected Magic artifact tree {PROTECTED_ROOT}")
    return work, output


def _absolute(path: Path) -> Path:
    return Path(path).expanduser().resolve()


def claim_empty_dir(path: Path) -> Path:
    """Create ``path``. Refuse an existing non-empty directory. Never deletes anything."""
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(
            f"{path} exists and is not empty. Choose another --run-name, --work-dir, or --output-dir. "
            "This example never deletes existing content."
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


def apply_run_overrides(raw_config: dict, plan: RunPlan) -> dict:
    """Return a copy of the shipped config with this run's real budget.

    ``steps`` (8000 in the shipped TOML) becomes the requested epochs. ``check_val_every`` is set
    past the last epoch so the trainer's routine ``evaluate_generation`` never runs.
    """
    config = copy.deepcopy(raw_config)
    config["train"]["main"]["steps"] = plan.epochs
    config["train"]["main"]["check_val_every"] = plan.epochs + 1
    return config


def check_epoch_records(records: list[dict], total_epochs: int) -> list[dict]:
    """Require one finite record for each epoch 1..total_epochs, in order."""
    rows = [record for record in records if "epoch" in record]
    epochs = [int(record["epoch"]) for record in rows]
    if epochs != list(range(1, total_epochs + 1)):
        raise RuntimeError(f"expected epoch records 1..{total_epochs}, got {epochs}")
    for row in rows:
        for key in LOSS_KEYS:
            if key not in row:
                raise RuntimeError(f"epoch {row['epoch']} is missing {key}")
            if not math.isfinite(float(row[key])):
                raise RuntimeError(f"epoch {row['epoch']} has non-finite {key}: {row[key]}")
    return rows


class BlockBestSelector:
    """Keep the lowest-loss raw and EMA candidate within fixed-length epoch blocks.

    A block closes at each epoch that is a multiple of ``interval`` and at the final epoch,
    so a trailing partial block is also saved. Ties keep the earlier epoch. The state is
    captured only when a candidate improves on the current best.
    """

    ROLES = ("raw", "ema")

    def __init__(self, interval: int, total_epochs: int) -> None:
        """Create a selector for blocks of ``interval`` epochs out of ``total_epochs``."""
        if interval < 1 or total_epochs < 1:
            raise ValueError("interval and total_epochs must be at least 1")
        self.interval = interval
        self.total_epochs = total_epochs
        self._best: dict[str, tuple[int, float, Any]] = {}
        self._block_start = 1

    def observe(self, epoch: int, losses: Mapping[str, float], capture: Callable[[str], Any]) -> list[BlockSelection]:
        """Record one epoch. Return the selections for any block this epoch closes."""
        for role in self.ROLES:
            loss = float(losses[role])
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite {role} loss at epoch {epoch}: {loss}")
            best = self._best.get(role)
            if best is None or loss < best[1]:
                self._best[role] = (epoch, loss, capture(role))
        if epoch % self.interval == 0 or epoch == self.total_epochs:
            return self._close(epoch)
        return []

    def _close(self, end: int) -> list[BlockSelection]:
        selections = [
            BlockSelection(role, self._block_start, end, selected, loss, state)
            for role, (selected, loss, state) in self._best.items()
        ]
        self._best = {}
        self._block_start = end + 1
        return selections


@dataclass(frozen=True)
class BlockSelection:
    """The selected candidate for one role in one block."""

    role: str
    block_start: int
    block_end: int
    selected_epoch: int
    loss: float
    state: Any


def expected_selections(
    epoch_rows: list[dict], interval: int, total_epochs: int
) -> list[tuple[str, int, int, int, float]]:
    """Recompute block-best selections directly from the epoch records (reference for checks)."""
    expected = []
    for start in range(1, total_epochs + 1, interval):
        end = min(start + interval - 1, total_epochs)
        block = [row for row in epoch_rows if start <= int(row["epoch"]) <= end]
        for role, key in (("raw", "loss/total_loss"), ("ema", "ema_loss/total_loss")):
            best = min(block, key=lambda row: float(row[key]))
            expected.append((role, start, end, int(best["epoch"]), float(best[key])))
    return expected


def verify_checkpoints(epoch_rows: list[dict], entries: list[dict], interval: int, total_epochs: int) -> None:
    """Require the saved checkpoint index to match the block-best selections from the records."""
    actual = [
        (entry["role"], entry["block_start"], entry["block_end"], entry["selected_epoch"], float(entry["loss"]))
        for entry in entries
    ]
    if actual != expected_selections(epoch_rows, interval, total_epochs):
        raise RuntimeError("checkpoint index does not match block-best selections from the epoch records")


class RunLogger:
    """Trainer logger. Keeps every record and writes block-best checkpoints when enabled."""

    def __init__(
        self,
        *,
        total_epochs: int,
        checkpoint_every: int | None,
        ckpt_dir: Path,
        result_dir: Path,
        output_dir: Path,
    ) -> None:
        """Create a logger for a run of ``total_epochs`` epochs."""
        self.total_epochs = total_epochs
        self.records: list[dict] = []
        self.checkpoints: list[dict] = []
        self.trainer: Any = None
        self._ckpt_dir = ckpt_dir
        self._result_dir = result_dir
        self._output_dir = output_dir
        self._selector = BlockBestSelector(checkpoint_every, total_epochs) if checkpoint_every else None
        self._started = time.monotonic()

    def define_metric(self, *args: Any, **kwargs: Any) -> None:
        """Accept and ignore metric definitions. Required by the trainer."""
        return

    def log(self, data: dict[str, Any]) -> None:
        """Store one trainer record and, for epoch records, update checkpoint selection."""
        record = {key: to_jsonable(value) for key, value in data.items()}
        if "epoch" not in record:
            self.records.append(record)
            return
        epoch = int(record["epoch"])
        ema_d, ema_c = self.trainer.last_ema_losses
        record.update(
            {
                "ema_loss/d_loss": float(ema_d),
                "ema_loss/c_loss": float(ema_c),
                "ema_loss/total_loss": float(ema_d) + float(ema_c),
            }
        )
        for key in LOSS_KEYS:
            if key in record and not math.isfinite(float(record[key])):
                raise RuntimeError(f"epoch {epoch} has non-finite {key}")
        self.records.append(record)
        self._print_progress(epoch, record)
        if self._selector is None:
            return
        losses = {"raw": record["loss/total_loss"], "ema": record["ema_loss/total_loss"]}
        for selection in self._selector.observe(epoch, losses, self._capture):
            self._write_selection(selection)
        write_json(self._result_dir / "losses.json", self.records)

    def _print_progress(self, epoch: int, record: dict) -> None:
        elapsed = time.monotonic() - self._started
        remaining = elapsed / epoch * (self.total_epochs - epoch)
        print(
            f"epoch={epoch}/{self.total_epochs} total_loss={record['loss/total_loss']} "
            f"ema_total_loss={record['ema_loss/total_loss']} elapsed_s={elapsed:.1f} eta_s={remaining:.1f}",
            flush=True,
        )

    def _capture(self, role: str) -> dict:
        trainer = self.trainer
        if role == "ema":
            return capture_bundle(trainer.ema_model, trainer.ema_num_schedule, trainer.ema_cat_schedule)
        return capture_bundle(
            trainer.diffusion._denoise_fn, trainer.diffusion.num_schedule, trainer.diffusion.cat_schedule
        )

    def _write_selection(self, selection: BlockSelection) -> None:
        is_ema = selection.role == "ema"
        stem = "best_ema_model" if is_ema else "best_model"
        name = (
            f"{stem}_block_{selection.block_start:03d}_{selection.block_end:03d}"
            f"_epoch_{selection.selected_epoch:03d}.pt"
        )
        path = self._ckpt_dir / name
        save_bundle(path, selection.state)
        self.checkpoints.append(
            {
                "role": selection.role,
                "block_start": selection.block_start,
                "block_end": selection.block_end,
                "selected_epoch": selection.selected_epoch,
                "loss": selection.loss,
                "criterion": "ema_training_total_loss" if is_ema else "training_total_loss",
                "path": str(path.relative_to(self._output_dir)),
            }
        )
        write_json(self._result_dir / "checkpoint_index.json", self.checkpoints)


def _record_ema_losses(trainer: Any) -> None:
    """Keep the EMA losses that ``run_loop`` computes, so the logger can read them."""
    original = trainer.compute_loss

    def capture() -> tuple[float, float]:
        values = original()
        trainer.last_ema_losses = values
        return values

    trainer.compute_loss = capture


def build_effective_config(
    plan: RunPlan,
    config: dict,
    *,
    shipped_steps: int,
    device: torch.device,
    processed: Path,
    work_dir: Path,
    output_dir: Path,
    d_numerical: int,
    categories: Any,
) -> dict:
    """Describe the run that will occur, including the overridden budget and checkpoint policy."""
    return {
        "profile": plan.label,
        "epochs": plan.epochs,
        "samples": plan.samples,
        "seed": plan.seed,
        "checkpoint_every": plan.checkpoint_every,
        "checkpoint_selection": (
            "lowest training loss within each block (EMA: lowest EMA training loss); not held-out validation"
            if plan.checkpoint_every
            else None
        ),
        "score": plan.score,
        "shipped_steps_replaced": shipped_steps,
        "train_main": config["train"]["main"],
        "unimodmlp_params": config["unimodmlp_params"],
        "diffusion_params": config["diffusion_params"],
        "dataset": {
            "name": "magic",
            "processed_dir": processed,
            "rows_expected": MAGIC_ROWS,
            "d_numerical": d_numerical,
            "categories": categories,
        },
        "paths": {"work_dir": work_dir, "output_dir": output_dir, "shipped_config": SHIPPED_CONFIG},
        "device": device,
        "torch": torch.__version__,
    }


def _train(
    plan: RunPlan, work: Path, output: Path
) -> tuple[Any, Any, pd.DataFrame, RunLogger, torch.device, dict, Path]:
    """Prepare data, build the model, and run the training loop. Return the live objects for sampling."""
    ckpt_dir = claim_empty_dir(output / "ckpt")
    result_dir = claim_empty_dir(output / "result")
    raw_path = fetch_magic(work / "download")
    processed = process_table(work, "magic", magic_info(raw_path))
    info = json.loads((processed / "info.json").read_text())
    assert_magic_rows(processed)
    real_train = pd.read_csv(processed / "train.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(plan.seed)
    dataset = load_train_data("magic", processed, info)
    shipped = load_shipped_config()
    shipped_steps = int(shipped["train"]["main"]["steps"])
    config = configure_model(apply_run_overrides(shipped, plan), dataset)
    batch_size = int(config["train"]["main"]["batch_size"])
    loader = make_loader(dataset, batch_size, plan.seed)
    diffusion = build_diffusion(config, dataset, device)

    write_json(
        result_dir / "effective_config.json",
        build_effective_config(
            plan,
            config,
            shipped_steps=shipped_steps,
            device=device,
            processed=processed,
            work_dir=work,
            output_dir=output,
            d_numerical=dataset.d_numerical,
            categories=dataset.categories.tolist(),
        ),
    )
    with (ckpt_dir / "config.pkl").open("wb") as handle:
        pickle.dump(config, handle)

    logger = RunLogger(
        total_epochs=plan.epochs,
        checkpoint_every=plan.checkpoint_every,
        ckpt_dir=ckpt_dir,
        result_dir=result_dir,
        output_dir=output,
    )
    trainer = build_trainer(
        diffusion,
        loader,
        dataset,
        info,
        logger,
        config["train"]["main"],
        device=device,
        ckpt_dir=ckpt_dir,
        result_dir=result_dir,
        num_samples=plan.samples,
        sample_batch_size=min(plan.samples, batch_size),
    )
    logger.trainer = trainer
    _record_ema_losses(trainer)
    trainer.evaluate_generation = lambda **kwargs: ({}, {}, None)  # type: ignore[method-assign]
    print(
        f"train_start profile={plan.label} device={device} epochs={plan.epochs} "
        f"checkpoint_every={plan.checkpoint_every} batch_size={batch_size}",
        flush=True,
    )
    trainer.run_loop()
    return trainer, diffusion, real_train, logger, device, config, processed


def run(plan: RunPlan, *, run_name: str | None, work_dir: Path | None, output_dir: Path | None) -> dict:
    """Run one training and sampling job and return its summary. Writes files under the output directory."""
    started = time.monotonic()
    work, output = resolve_run_dirs(run_name, work_dir, output_dir)
    claim_empty_dir(work)
    claim_empty_dir(output)
    trainer, diffusion, real_train, logger, device, config, processed = _train(plan, work, output)
    result_dir = output / "result"

    epoch_rows = check_epoch_records(logger.records, plan.epochs)
    write_json(result_dir / "losses.json", logger.records)
    selected: dict | None = None
    if plan.checkpoint_every:
        verify_checkpoints(epoch_rows, logger.checkpoints, plan.checkpoint_every, plan.epochs)
        ema_entries = [entry for entry in logger.checkpoints if entry["role"] == "ema"]
        selected = min(ema_entries, key=lambda entry: entry["loss"])
        load_bundle(diffusion, output / selected["path"], device)

    seed_everything(plan.seed)
    samples = sample_rejecting_invalid(trainer, plan.samples)
    assert_sample_frame(samples, plan.samples)
    samples_path = result_dir / "samples.csv"
    samples.to_csv(samples_path, index=False)
    reloaded = pd.read_csv(samples_path)
    assert_sample_frame(reloaded, plan.samples)
    scores = score_alpha_naive(real_train, reloaded) if plan.score == "alpha" else None
    if "wandb" in sys.modules:
        raise RuntimeError("wandb was imported; the example must not load it")

    summary = {
        "status": "passed",
        "profile": plan.label,
        "epochs": plan.epochs,
        "samples": plan.samples,
        "checkpoint_every": plan.checkpoint_every,
        "seed": plan.seed,
        "device": str(device),
        "strict_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "first_total_loss": float(epoch_rows[0]["loss/total_loss"]),
        "last_total_loss": float(epoch_rows[-1]["loss/total_loss"]),
        "first_ema_total_loss": float(epoch_rows[0]["ema_loss/total_loss"]),
        "last_ema_total_loss": float(epoch_rows[-1]["ema_loss/total_loss"]),
        "selected_checkpoint": selected,
        "checkpoints": logger.checkpoints,
        "sample_shape": list(samples.shape),
        "class_counts": {str(key): int(value) for key, value in samples["class"].value_counts().items()},
        "scores": scores,
        "wandb_loaded": "wandb" in sys.modules,
        "work_dir": work,
        "output_dir": output,
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(result_dir / "summary.json", summary)
    print(
        "SUCCESS " + json.dumps(to_jsonable({k: summary[k] for k in ("profile", "epochs", "samples", "output_dir")})),
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns 0 on success."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = RunPlan(
            epochs=args.epochs,
            samples=args.samples,
            checkpoint_every=args.checkpoint_every,
            score=args.score,
        )
    except ValueError as error:
        parser.error(str(error))
    run(plan, run_name=args.run_name, work_dir=args.work_dir, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
