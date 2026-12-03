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
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from midst_toolkit.models.tabdiff.workflow import (
    COLUMN_NAMES,
    NUM_COL_IDX,
    SEED,
    InvalidLatentSamplesError,
    activate_package_imports,
    align_tables,
    assert_magic_rows,
    assert_sample_frame,
    build_diffusion,
    build_trainer,
    configure_model,
    fetch_magic,
    load_bundle,
    load_shipped_config,
    load_train_data,
    magic_info,
    make_loader,
    process_table,
    reject_invalid_latents,
    sample_rejecting_invalid,
    score_alpha_naive,
    seed_everything,
    to_jsonable,
    write_json,
)
from tests.integration.models.tabdiff.golden_runner import RecordingLogger


DEFAULT_EPOCHS = 2
DEFAULT_SAMPLES = 128
HARNESS_DIR = Path(__file__).resolve().parent
PROTECTED_MAGIC_ROOT = HARNESS_DIR / ".magic"
PROTECTED_MAGIC_RUNS = (PROTECTED_MAGIC_ROOT / "run1", PROTECTED_MAGIC_ROOT / "run2")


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
    resolved_artifact = _artifact_dir() if artifact_dir is ... else artifact_dir  # type: ignore[assignment]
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
    assert_sample_frame(samples, num_samples=plan["num_samples"])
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
) -> tuple[pd.DataFrame, list[dict], torch.device, Path | None]:
    """Train through the shared workflow and sample. Test-only policy: a short budget and stubbed evaluation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(SEED)
    train_data = load_train_data("magic", processed, info)
    config = configure_model(load_shipped_config(), train_data)
    batch_size = int(config["train"]["main"]["batch_size"])
    train_loader = make_loader(train_data, batch_size, SEED)
    diffusion = build_diffusion(config, train_data, device)

    ckpt_dir = work_dir / "ckpt"
    result_dir = work_dir / "result"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = dict(config["train"]["main"])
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
    trainer = build_trainer(
        diffusion,
        train_loader,
        train_data,
        info,
        logger,
        train_cfg,
        device=device,
        ckpt_dir=ckpt_dir,
        result_dir=result_dir,
        num_samples=num_samples,
        sample_batch_size=min(num_samples, batch_size),
    )
    trainer.evaluate_generation = lambda **kwargs: ({}, {}, None)  # type: ignore[method-assign]
    with open(ckpt_dir / "config.pkl", "wb") as file:
        pickle.dump(config, file)
    trainer.run_loop()
    # Artifact runs must score best_ema_model_*.pt; missing that bundle fails before sampling.
    eval_checkpoint = _select_eval_checkpoint(ckpt_dir, require_best_ema=keep_eval_checkpoints)
    if eval_checkpoint is not None:
        load_bundle(diffusion, eval_checkpoint, device)
    seed_everything(SEED)
    samples = sample_rejecting_invalid(trainer, num_samples)
    return samples, logger.records, device, eval_checkpoint


def _tabdiff_metrics(
    real_csv: Path,
    test_csv: Path,
    info: dict,
    samples: pd.DataFrame,
    device: torch.device,
) -> tuple[dict, dict]:
    """Score one synthetic table the way TabDiff ``--mode test`` does, once."""
    activate_package_imports()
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
    printable = {key: to_jsonable(value) for key, value in scores.items()}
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
    write_json(
        eval_dir / "quality.json",
        {
            "checkpoint": None if eval_checkpoint is None else eval_checkpoint.name,
            "checkpoint_role": _checkpoint_role(eval_checkpoint),
            "seed": SEED,
            "device": str(device),
            "epochs": epochs,
            "samples": num_samples,
            "first_loss": first_loss,
            "last_loss": last_loss,
            "scores": {key: float(value) for key, value in scores.items()},
        },
    )
    tabdiff_dir = eval_dir / "tabdiff"
    tabdiff_dir.mkdir(exist_ok=True)
    write_json(tabdiff_dir / "metrics.json", tabdiff_scores)
    for name, extra in tabdiff_extras.items():
        if isinstance(extra, pd.DataFrame):
            extra.to_csv(tabdiff_dir / f"{name}.csv", index=False)
        else:
            write_json(tabdiff_dir / f"{name}.json", extra)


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
        seed_everything(0)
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
    load_bundle(diffusion, selected, torch.device("cpu"))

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
    load_bundle(diffusion, ckpt2, torch.device("cpu"))
    assert probe_used_modules(diffusion) == (11.0, 13.0, 17.0)


def test_reject_invalid_and_sanitized_latent_rows_before_inverse() -> None:
    finite = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    reject_invalid_latents(finite)

    # Mimic sample_all keep_nan_samples=True on a mixed NaN row: NaN stays, finites -> 0.
    raw = torch.tensor([[float("nan"), 4.0, 5.0]])
    mask_nan = torch.any(raw.isnan(), dim=1)
    sanitized = raw * (~mask_nan)[:, None]
    assert torch.isnan(sanitized[0, 0])
    assert sanitized[0, 1].item() == 0.0
    assert sanitized[0, 2].item() == 0.0
    assert not bool((sanitized.sum(dim=1) == 0).any()), "sum==0 must not be the invalid-row detector"
    with pytest.raises(InvalidLatentSamplesError, match="invalid latent row"):
        reject_invalid_latents(sanitized)

    with pytest.raises(InvalidLatentSamplesError):
        reject_invalid_latents(torch.tensor([[1.0, float("inf"), 0.0]]))

    bad_frame = _toy_magic_frame()
    bad_frame.iloc[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="NaN"):
        assert_sample_frame(bad_frame, num_samples=1)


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
    raw_data = fetch_magic(tmp_path / "download")
    processed = process_table(tmp_path / "work", "magic", magic_info(raw_data))
    info = json.loads((processed / "info.json").read_text())
    train_csv = pd.read_csv(processed / "train.csv")
    assert list(train_csv.columns) == COLUMN_NAMES
    assert set(train_csv["class"].astype(str)) == {"g", "h"}
    assert_magic_rows(processed)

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

    assert_sample_frame(samples, num_samples=num_samples)

    real_rows, scored_samples = align_tables(train_csv, samples)

    def quality_fn(frame: pd.DataFrame) -> dict[str, float]:
        return score_alpha_naive(train_csv, frame)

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
