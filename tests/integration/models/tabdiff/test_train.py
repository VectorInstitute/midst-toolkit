"""TabSyn-style public path: preprocess → train → reload checkpoint → sample CSV.

Unlike the golden suite (in-process train+sample), this locks Trainer(ckpt_path=...)
reload then sample_synthetic → CSV, matching tabsyn's test_train_load_and_synthesize.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from midst_toolkit.models.tabdiff.workflow import (
    SEED,
    build_diffusion,
    build_trainer,
    configure_model,
    load_shipped_config,
    load_train_data,
    make_loader,
    seed_everything,
)
from tests.integration.models.tabdiff import golden_runner


FIXTURE_KEYS = tuple(golden_runner.FIXTURES)
NUM_SAMPLES = 8


@pytest.fixture
def scratch_dir(tmp_path: Path) -> Path:
    work = tmp_path / "tabdiff_train_reload"
    work.mkdir()
    yield work
    shutil.rmtree(work, ignore_errors=True)


def _build_stack(
    processed_dir: Path,
    fixture: golden_runner.Fixture,
    *,
    ckpt_dir: Path,
    result_dir: Path,
    epochs: int,
    check_val_every: int,
    ckpt_path: str | None,
) -> tuple[Any, dict]:
    """Build diffusion and Trainer through the shared workflow (CPU, golden protocol flags)."""
    device = torch.device("cpu")
    info = json.loads((processed_dir / "info.json").read_text())
    seed_everything(SEED)
    train_data = load_train_data(fixture.dataset_name, processed_dir, info)
    config = configure_model(load_shipped_config(), train_data)
    config["diffusion_params"]["sampler_params"]["stochastic_sampler"] = False
    config["diffusion_params"]["sampler_params"]["second_order_correction"] = False
    diffusion = build_diffusion(config, train_data, device)

    train_cfg = dict(config["train"]["main"])
    train_cfg["steps"] = epochs
    train_cfg["batch_size"] = golden_runner.BATCH_SIZE
    train_cfg["check_val_every"] = check_val_every
    trainer = build_trainer(
        diffusion,
        make_loader(train_data, golden_runner.BATCH_SIZE, SEED),
        train_data,
        info,
        golden_runner.RecordingLogger(),
        train_cfg,
        device=device,
        ckpt_dir=ckpt_dir,
        result_dir=result_dir,
        num_samples=NUM_SAMPLES,
        sample_batch_size=NUM_SAMPLES,
        ckpt_path=ckpt_path,
    )
    return trainer, info


@pytest.mark.integration_test()
@pytest.mark.parametrize("fixture_key", FIXTURE_KEYS)
def test_train_reload_checkpoint_and_synthesize(scratch_dir: Path, fixture_key: str) -> None:
    """Mirrors tabsyn test_train_load_and_synthesize: train, reload ckpt, sample CSV."""
    fixture = golden_runner.FIXTURES[fixture_key]
    processed_dir = golden_runner.run_preprocess(scratch_dir, fixture)

    train_ckpt = scratch_dir / "train_ckpt"
    train_result = scratch_dir / "train_result"
    train_ckpt.mkdir()
    train_result.mkdir()
    trainer, info = _build_stack(
        processed_dir,
        fixture,
        ckpt_dir=train_ckpt,
        result_dir=train_result,
        epochs=golden_runner.NUM_TRAIN_EPOCHS,
        # Fire once on the last epoch so model_{epoch}.pt is written.
        check_val_every=golden_runner.NUM_TRAIN_EPOCHS,
        ckpt_path=None,
    )
    # evaluate_generation needs full metrics; stub so check_val_every only exercises save.
    trainer.evaluate_generation = lambda **kwargs: ({}, {}, None)  # type: ignore[method-assign]
    trainer.run_loop()

    model_ckpts = sorted(train_ckpt.glob("model_*.pt"))
    assert model_ckpts, "short train with check_val_every=steps must write model_{epoch}.pt"
    ckpt_path = model_ckpts[-1]

    # Fresh stack + Trainer(ckpt_path=...) — the reload path TabSyn exercises.
    reload_ckpt_dir = scratch_dir / "reload_ckpt"
    reload_result = scratch_dir / "reload_result"
    reload_ckpt_dir.mkdir()
    reload_result.mkdir()
    reloaded, _ = _build_stack(
        processed_dir,
        fixture,
        ckpt_dir=reload_ckpt_dir,
        result_dir=reload_result,
        epochs=1,
        check_val_every=999,
        ckpt_path=str(ckpt_path),
    )

    # The reloaded denoiser must hold the saved weights, not a fresh initialization.
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)["denoise_fn"]
    live = reloaded.diffusion._denoise_fn.state_dict()
    assert live.keys() == saved.keys()
    for key, value in saved.items():
        assert torch.equal(live[key].cpu(), value), key

    seed_everything(SEED)
    samples = reloaded.sample_synthetic(NUM_SAMPLES, keep_nan_samples=True, ema=False)
    assert isinstance(samples, pd.DataFrame)

    out_csv = reload_result / f"{fixture.dataset_name}_synthetic.csv"
    samples.to_csv(out_csv, index=False)

    assert out_csv.is_file()
    loaded = pd.read_csv(out_csv)
    assert len(loaded) == NUM_SAMPLES
    assert list(loaded.columns) == list(samples.columns)
    assert not loaded.isna().any().any()
    # Decoded columns should match info column_names when present.
    expected_cols = info.get("column_names")
    if expected_cols:
        assert list(loaded.columns) == list(expected_cols)
