"""Checkpoint key contract, short-run and best-loss artifact writes, resume, and sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def _tiny_diffusion(device: torch.device):
    from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion
    from tabdiff.modules.main_modules import Model, UniModMLP

    categories = np.array([3, 4], dtype=np.int64)
    d_numerical = 2
    backbone = UniModMLP(
        num_layers=2,
        d_token=4,
        n_head=1,
        factor=32,
        bias=True,
        dim_t=64,
        use_mlp=True,
        d_numerical=d_numerical,
        categories=(categories + 1).tolist(),
    )
    model = Model(backbone, precond=True, sigma_data=1.0, net_conditioning="sigma")
    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,
        num_timesteps=4,
        scheduler="power_mean_per_column",
        cat_scheduler="log_linear_per_column",
        noise_dist="uniform_t",
        edm_params={"precond": True, "sigma_data": 1.0, "net_conditioning": "sigma"},
        noise_dist_params={"P_mean": -1.2, "P_std": 1.2},
        noise_schedule_params={
            "sigma_min": 0.002,
            "sigma_max": 80,
            "rho": 7,
            "eps_max": 1e-3,
            "eps_min": 1e-5,
            "rho_init": 7.0,
            "rho_offset": 5.0,
            "k_init": -6.0,
            "k_offset": 1.0,
        },
        sampler_params={"stochastic_sampler": False, "second_order_correction": False},
        device=device,
    )
    diffusion.to(device)
    return diffusion, categories, d_numerical


REQUIRED_CKPT_KEYS = ("denoise_fn", "num_schedule", "cat_schedule")


def _same_state(left: dict, right: dict) -> bool:
    if left.keys() != right.keys():
        return False
    for key, a in left.items():
        b = right[key]
        if torch.is_tensor(a):
            if not torch.equal(a.detach().cpu(), b.detach().cpu()):
                return False
        elif a != b:
            return False
    return True


class _BatchDataset:
    def __init__(self, cats: np.ndarray, features: torch.Tensor, d_num: int) -> None:
        self.categories = cats
        self.X = features
        self.d_numerical = d_num


class _NoMetrics:
    info: dict = {}


class _RecordingLogger:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def define_metric(self, *args, **kwargs) -> None:
        return None

    def log(self, data: dict) -> None:
        self.events.append(dict(data))


def _make_trainer(diffusion, categories, d_numerical, tmp_path: Path, **overrides):
    from tabdiff.trainer import Trainer

    device = torch.device("cpu")
    x = torch.randn(4, d_numerical + len(categories), device=device)
    x[:, d_numerical] = torch.randint(0, int(categories[0]), (4,), device=device).float()
    x[:, d_numerical + 1] = torch.randint(0, int(categories[1]), (4,), device=device).float()
    ckpt_dir = tmp_path / "ckpt"
    result_dir = tmp_path / "result"
    ckpt_dir.mkdir(parents=True)
    result_dir.mkdir(parents=True)
    logger = _RecordingLogger()
    kwargs = {
        "lr": 1e-3,
        "weight_decay": 0.0,
        "steps": 1,
        "batch_size": 4,
        "check_val_every": 10**9,
        "sample_batch_size": 4,
        "model_save_path": str(ckpt_dir),
        "result_save_path": str(result_dir),
        "num_samples_to_generate": 4,
        "device": device,
        "ckpt_path": None,
        "y_only": False,
    }
    kwargs.update(overrides)
    trainer = Trainer(
        diffusion,
        [x],
        dataset=_BatchDataset(categories, x, d_numerical),
        test_dataset=_BatchDataset(categories, x, d_numerical),
        metrics=_NoMetrics(),
        logger=logger,
        **kwargs,
    )
    trainer.evaluate_generation = lambda **kwargs: ({}, {}, None)  # type: ignore[method-assign]
    return trainer, logger, ckpt_dir


def test_checkpoint_bundle_requires_denoiser_and_schedules(tabdiff_dir: Path, tmp_path: Path) -> None:
    """Trainer artifacts must carry denoise_fn + both schedule state_dicts (DESIGN.md)."""
    device = torch.device("cpu")
    diffusion, _, _ = _tiny_diffusion(device)
    path = tmp_path / "bundle.pt"
    state_dicts = {
        "denoise_fn": diffusion._denoise_fn.state_dict(),
        "num_schedule": diffusion.num_schedule.state_dict(),
        "cat_schedule": diffusion.cat_schedule.state_dict(),
    }
    torch.save(state_dicts, path)
    loaded = torch.load(path, map_location=device, weights_only=False)
    assert set(REQUIRED_CKPT_KEYS) <= set(loaded.keys())

    fresh, _, _ = _tiny_diffusion(device)
    fresh._denoise_fn.load_state_dict(loaded["denoise_fn"])
    fresh.num_schedule.load_state_dict(loaded["num_schedule"])
    fresh.cat_schedule.load_state_dict(loaded["cat_schedule"])
    for a, b in zip(diffusion._denoise_fn.parameters(), fresh._denoise_fn.parameters(), strict=True):
        assert torch.equal(a.cpu(), b.cpu())
    assert torch.equal(diffusion.num_schedule.rho().cpu(), fresh.num_schedule.rho().cpu())
    assert torch.equal(diffusion.cat_schedule.k().cpu(), fresh.cat_schedule.k().cpu())


def test_short_train_writes_model_ckpt_when_check_val_every_fires(tabdiff_dir: Path, tmp_path: Path) -> None:
    """best_* requires epoch>4000; short runs only get model_{epoch}.pt on check_val_every."""
    from tabdiff.trainer import Trainer

    device = torch.device("cpu")
    diffusion, categories, d_numerical = _tiny_diffusion(device)
    # One tiny batch so one epoch completes.
    x = torch.randn(4, d_numerical + len(categories), device=device)
    x[:, d_numerical] = torch.randint(0, int(categories[0]), (4,), device=device).float()
    x[:, d_numerical + 1] = torch.randint(0, int(categories[1]), (4,), device=device).float()
    train_iter = [x]

    class _Dataset:
        def __init__(self, cats: np.ndarray, features: torch.Tensor, d_num: int) -> None:
            self.categories = cats
            self.X = features
            self.d_numerical = d_num

    class _NoMetrics:
        info: dict = {}

    class _Logger:
        def define_metric(self, *args, **kwargs) -> None:
            return None

        def log(self, data: dict) -> None:
            return None

    ckpt_dir = tmp_path / "ckpt"
    result_dir = tmp_path / "result"
    ckpt_dir.mkdir()
    result_dir.mkdir()
    dataset = _Dataset(categories, x, d_numerical)
    trainer = Trainer(
        diffusion,
        train_iter,
        dataset=dataset,
        test_dataset=dataset,
        metrics=_NoMetrics(),
        logger=_Logger(),
        lr=1e-3,
        weight_decay=0.0,
        steps=1,
        batch_size=4,
        check_val_every=1,
        sample_batch_size=4,
        model_save_path=str(ckpt_dir),
        result_save_path=str(result_dir),
        num_samples_to_generate=4,
        device=device,
        ckpt_path=None,
        y_only=False,
    )
    # evaluate_generation is heavy/requires metrics; stub it for the save path.
    trainer.evaluate_generation = lambda **kwargs: ({}, {}, None)  # type: ignore[method-assign]
    trainer.run_loop()

    model_ckpts = list(ckpt_dir.glob("model_*.pt"))
    assert model_ckpts, "short run with check_val_every=1 must write model_{epoch}.pt"
    assert not list(ckpt_dir.glob("best_model_*.pt")), "best_model_* must not write before epoch 4000"
    loaded = torch.load(model_ckpts[0], map_location=device, weights_only=False)
    assert set(REQUIRED_CKPT_KEYS) <= set(loaded.keys())


def test_sample_all_honors_count_smaller_than_batch(tabdiff_dir: Path) -> None:
    device = torch.device("cpu")
    diffusion, _, _ = _tiny_diffusion(device)
    diffusion.eval()
    torch.manual_seed(0)
    samples = diffusion.sample_all(num_samples=3, batch_size=8, keep_nan_samples=True)
    assert samples.shape[0] == 3
    assert samples.shape[1] == 2 + 2  # d_numerical + n_cat


def test_sample_all_keeps_valid_rows_from_mixed_nan_batch(tabdiff_dir: Path) -> None:
    """keep_nan_samples=False retains non-NaN rows in order and tops up only the shortfall.

    Distinct nonzero sentinels detect an incorrect implementation that drops the whole
    first batch and fills solely from later batches. A hard cap on ``sample()`` calls
    fails fast if a broken filter yields empty batches and ``sample_all`` would hang.
    """
    device = torch.device("cpu")
    diffusion, _, _ = _tiny_diffusion(device)
    produced: list[torch.Tensor] = []
    # Correct path: one mixed batch (3 valid) + one top-up batch. A third call means
    # the filter made no progress (e.g. inverted/empty mask) and would loop forever.
    max_sample_calls = 2

    def fake_sample(num_samples: int) -> torch.Tensor:
        if len(produced) >= max_sample_calls:
            raise AssertionError(
                f"sample_all called sample() more than {max_sample_calls} times "
                f"({len(produced) + 1}); likely empty-batch non-progress under "
                "keep_nan_samples=False"
            )
        if not produced:
            rows = torch.tensor(
                [
                    [1.0, 2.0, 3.0, 4.0],
                    [torch.nan, 0.0, 0.0, 0.0],
                    [5.0, 6.0, 7.0, 8.0],
                    [9.0, 10.0, 11.0, 12.0],
                ]
            )
        else:
            rows = torch.tensor(
                [
                    [13.0, 14.0, 15.0, 16.0],
                    [17.0, 18.0, 19.0, 20.0],
                    [21.0, 22.0, 23.0, 24.0],
                    [25.0, 26.0, 27.0, 28.0],
                ]
            )
        produced.append(rows.clone())
        return rows

    diffusion.sample = fake_sample  # type: ignore[method-assign]
    samples = diffusion.sample_all(num_samples=4, batch_size=4, keep_nan_samples=False)
    assert len(produced) == 2
    expected = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]
    )
    assert torch.equal(samples, expected)
    # Dropping the entire first batch would yield only second-batch rows.
    assert not torch.equal(
        samples,
        torch.tensor(
            [
                [13.0, 14.0, 15.0, 16.0],
                [17.0, 18.0, 19.0, 20.0],
                [21.0, 22.0, 23.0, 24.0],
                [25.0, 26.0, 27.0, 28.0],
            ]
        ),
    )


def test_best_checkpoints_not_written_when_loop_ends_at_epoch_4000(
    tabdiff_dir: Path, tmp_path: Path
) -> None:
    """curr_epoch == 4000 is not past the gate; neither best_model_* nor best_ema_model_* write."""
    device = torch.device("cpu")
    torch.manual_seed(0)
    diffusion, categories, d_numerical = _tiny_diffusion(device)
    trainer, _, ckpt_dir = _make_trainer(diffusion, categories, d_numerical, tmp_path, steps=4000)
    trainer.curr_epoch = 3999
    trainer.run_loop()

    assert trainer.curr_epoch == 4000
    assert not list(ckpt_dir.glob("best_model_*.pt"))
    assert not list(ckpt_dir.glob("best_ema_model_*.pt"))


def test_best_checkpoints_write_live_and_ema_weights_after_epoch_4000(tabdiff_dir: Path, tmp_path: Path) -> None:
    """curr_epoch > 4000 and a new best loss write best_model_* and best_ema_model_*."""
    device = torch.device("cpu")
    torch.manual_seed(0)
    diffusion, categories, d_numerical = _tiny_diffusion(device)
    trainer, _, ckpt_dir = _make_trainer(diffusion, categories, d_numerical, tmp_path, steps=4001)
    trainer.curr_epoch = 4000
    trainer.run_loop()

    best = list(ckpt_dir.glob("best_model_*.pt"))
    best_ema = list(ckpt_dir.glob("best_ema_model_*.pt"))
    assert len(best) == 1
    assert len(best_ema) == 1
    assert best[0].name.endswith("_4001.pt")
    assert best_ema[0].name.endswith("_4001.pt")

    live = torch.load(best[0], map_location=device, weights_only=False)
    ema = torch.load(best_ema[0], map_location=device, weights_only=False)
    assert set(REQUIRED_CKPT_KEYS) <= set(live.keys())
    assert set(REQUIRED_CKPT_KEYS) <= set(ema.keys())
    assert _same_state(live["denoise_fn"], trainer.diffusion._denoise_fn.state_dict())
    assert _same_state(live["num_schedule"], trainer.diffusion.num_schedule.state_dict())
    assert _same_state(live["cat_schedule"], trainer.diffusion.cat_schedule.state_dict())
    assert _same_state(ema["denoise_fn"], trainer.ema_model.state_dict())
    assert _same_state(ema["num_schedule"], trainer.ema_num_schedule.state_dict())
    assert _same_state(ema["cat_schedule"], trainer.ema_cat_schedule.state_dict())
    assert not _same_state(live["denoise_fn"], ema["denoise_fn"])


def test_trainer_ckpt_path_resumes_at_epoch_encoded_in_filename(tabdiff_dir: Path, tmp_path: Path) -> None:
    """model_7.pt and best_ema_model_*_7.pt parse epoch 7 and load live denoise + schedules.

    Claim is limited to filename epoch parsing and loading into the live diffusion
    bundle fields. Does not claim exact training resumption or repaired EMA init.
    """
    device = torch.device("cpu")
    torch.manual_seed(0)
    source, categories, d_numerical = _tiny_diffusion(device)
    bundle = {
        "denoise_fn": source._denoise_fn.state_dict(),
        "num_schedule": source.num_schedule.state_dict(),
        "cat_schedule": source.cat_schedule.state_dict(),
    }

    for ckpt_name in ("model_7.pt", "best_ema_model_1.2500_7.pt"):
        ckpt = tmp_path / ckpt_name
        torch.save(bundle, ckpt)
        fresh, _, _ = _tiny_diffusion(device)
        trainer, logger, _ = _make_trainer(
            fresh,
            categories,
            d_numerical,
            tmp_path / f"resume_{ckpt_name}",
            steps=8,
            ckpt_path=str(ckpt),
        )
        assert trainer.curr_epoch == 7, ckpt_name
        loaded = torch.load(ckpt, map_location=device, weights_only=False)
        assert _same_state(trainer.diffusion._denoise_fn.state_dict(), loaded["denoise_fn"]), ckpt_name
        assert _same_state(trainer.diffusion.num_schedule.state_dict(), loaded["num_schedule"]), ckpt_name
        assert _same_state(trainer.diffusion.cat_schedule.state_dict(), loaded["cat_schedule"]), ckpt_name

        if ckpt_name == "model_7.pt":
            trainer.run_loop()
            epochs = [event["epoch"] for event in logger.events if "epoch" in event]
            assert epochs == [8]
            assert trainer.curr_epoch == 8
