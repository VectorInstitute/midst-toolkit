"""Train or sample a single TabSyn model on a supplied diabetes split."""

import argparse
import hashlib
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from examples.tabsyn.diabetes_data import (
    CATEGORICAL,
    NUMERIC,
    ROOT,
    digest,
    read_split,
    read_table,
    transform,
    vocabulary,
)
from midst_toolkit.common.variables import DEVICE
from midst_toolkit.models.tabsyn.config import load_config
from midst_toolkit.models.tabsyn.dataset import TabularDataset
from midst_toolkit.models.tabsyn.pipeline import TabSyn


def check_update(model: torch.nn.Module, initial: torch.Tensor) -> None:
    """Reject nonfinite parameters and training runs that failed to update weights."""
    final = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    if not torch.isfinite(final).all() or torch.equal(initial, final):
        raise RuntimeError("Invalid or unchanged parameters")


def training_config(
    task_type: str,
    max_beta: float | None,
    smoke: bool,
    batch_test: bool,
    *,
    no_early_stop: bool = False,
    d_token: int = 4,
) -> dict:
    """Resolve the configuration independently for each job."""
    config = load_config(Path(__file__).with_name("tabsyn_config.toml"))
    config["task_type"] = task_type
    if d_token not in (4, 8, 64):
        raise ValueError("Supported token dimensions are 4, 8 and 64")
    config["model_params"].update(d_token=d_token, factor=128 // d_token)
    settings = config["train"]
    if no_early_stop:
        settings["diffusion"]["early_stopping"] = False
    if max_beta is not None:
        if not config["loss_params"]["min_beta"] <= max_beta < float("inf"):
            raise ValueError("Expected a finite max_beta at least as large as min_beta")
        config["loss_params"]["max_beta"] = max_beta
    if batch_test:
        for stage in ("vae", "diffusion"):
            settings[stage]["num_epochs"] = 2
    if smoke:
        for stage in ("vae", "diffusion"):
            settings[stage].update(num_epochs=2, batch_size=512, num_dataset_workers=0)
    return config


def check_vae(model: TabSyn, d_token: int = 4) -> None:
    """Verify the chosen architecture against the constructed VAE."""
    core = model.vae_model.vae
    layers = [core.encoder_mu.layers, core.encoder_logvar.layers, core.decoder.layers]
    if any(len(stack) != 2 or any(block["linear0"].out_features != 128 for block in stack) for stack in layers):
        raise ValueError("Unexpected TabSyn transformer architecture")
    if core.hid_dim != d_token:
        raise ValueError(f"Expected {d_token}-dimensional feature tokens")


def train(
    output: Path,
    split: int,
    seed: int,
    smoke: bool,
    max_beta: float | None = None,
    batch_test: bool = False,
    *,
    no_early_stop: bool = False,
    d_token: int = 4,
) -> None:
    """Train both TabSyn stages on the fixed split and save a self-contained checkpoint."""
    info, train_rows, validation = read_split(ROOT / "data", split)
    encoder = vocabulary(ROOT / "data", info["column_names"])
    numerical, categorical, scaler = transform(train_rows, validation, encoder, seed)
    categories = list(map(len, encoder.categories_))
    config = training_config(
        info["task_type"], max_beta, smoke, batch_test, no_early_stop=no_early_stop, d_token=d_token
    )
    settings = config["train"]
    print("Device", DEVICE, "seed", seed, "config", config)
    x_num = torch.from_numpy(numerical["train"]).float()
    x_cat = torch.from_numpy(categorical["train"]).long()
    loader = DataLoader(
        TabularDataset(x_num, x_cat),
        batch_size=settings["vae"]["batch_size"],
        shuffle=True,
        num_workers=settings["vae"]["num_dataset_workers"],
        persistent_workers=settings["vae"]["num_dataset_workers"] > 0,
        generator=torch.Generator().manual_seed(seed),
    )
    model = TabSyn(
        loader,
        torch.from_numpy(numerical["test"]).float().to(DEVICE),
        torch.from_numpy(categorical["test"]).long().to(DEVICE),
        len(NUMERIC),
        categories,
    )
    model.instantiate_vae(**config["model_params"], optim_params=settings["optim"]["vae"])
    output.mkdir(parents=True, exist_ok=False)
    vae = output / "vae"
    vae.mkdir()
    initial = torch.nn.utils.parameters_to_vector(model.vae_model.parameters()).detach()
    check_vae(model, d_token)
    initial_hash = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
    (output / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False))
    print(f"Verified VAE token={d_token} encoder=2 decoder=2 FFN=128 initial_sha256", initial_hash)
    model.train_vae(**config["loss_params"], num_epochs=settings["vae"]["num_epochs"], save_path=vae)
    check_update(model.vae_model, initial)
    # The stock pipeline exports the final epoch. Keep all exported weights aligned with the selected VAE.
    model.vae_model.load_state_dict(torch.load(vae / "model.pt", map_location=DEVICE, weights_only=True))
    model.pre_encoder.load_weights(model.vae_model)
    model.pre_decoder.load_weights(model.vae_model)
    torch.save(model.pre_encoder.state_dict(), vae / "encoder.pt")
    torch.save(model.pre_decoder.state_dict(), vae / "decoder.pt")
    model.save_vae_embeddings(x_num, x_cat, vae)
    model.save_embeddings_attributes(vae)
    z, token_dim = model.load_latent_embeddings(vae)
    if (
        token_dim != d_token
        or z.shape != (len(train_rows), len(info["column_names"]) * d_token)
        or not torch.isfinite(z).all()
    ):
        raise ValueError("Invalid latent training matrix")
    print("VAE updated. Latent shape", tuple(z.shape))
    latent_loader = DataLoader(
        (z - z.mean(0)) / 2,
        batch_size=settings["diffusion"]["batch_size"],
        shuffle=True,
        num_workers=settings["diffusion"]["num_dataset_workers"],
        persistent_workers=settings["diffusion"]["num_dataset_workers"] > 0,
        generator=torch.Generator().manual_seed(seed),
    )
    model.instantiate_diffusion(z.shape[1], settings["optim"]["diffusion"])
    denoiser = model.diffusion_model.preconditioner.denoise_model
    if denoiser.dim_t != 1024 or denoiser.proj.out_features != 1024:
        raise ValueError("Expected TabSyn diffusion width 1024")
    initial = torch.nn.utils.parameters_to_vector(model.diffusion_model.parameters()).detach()
    diffusion_hash = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
    print("Verified diffusion width 1024 initial_sha256", diffusion_hash)
    model.train_diffusion(
        latent_loader,
        num_epochs=settings["diffusion"]["num_epochs"],
        ckpt_path=output,
        early_stopping=not no_early_stop,
    )
    check_update(model.diffusion_model, initial)
    print("Diffusion updated. Best training loss", model.dif_scheduler.best)
    with (output / "transforms.pkl").open("wb") as stream:
        pickle.dump((scaler, encoder), stream)
    manifest = {
        "info": info,
        "config": config,
        "seed": seed,
        "vae_initial_sha256": initial_hash,
        "diffusion_initial_sha256": diffusion_hash,
        "vae_selected_epoch": model.vae_selected_epoch,
        "diffusion_best_epoch": model.diffusion_selected_epoch,
        "diffusion_selected_epoch": model.dif_scheduler.last_epoch
        if no_early_stop
        else model.diffusion_selected_epoch,
        "sampling_checkpoint": "model_final.pt" if no_early_stop else "model.pt",
        "diffusion_epochs": model.dif_scheduler.last_epoch,
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else None,
        "device": str(DEVICE),
        "slurm": os.getenv("SLURM_JOB_ID"),
        "train_sha256": digest(ROOT / "data" / info["name"] / "train.csv"),
        "validation_sha256": digest(ROOT / "data" / info["name"] / "test.csv"),
        "vocab_sha256": digest(ROOT / "data" / "diabetes_vocab/train.csv"),
        "latent_shape": list(z.shape),
        "best_validation_ce": model.vae_scheduler.best,
        "best_diffusion_loss": model.dif_scheduler.best,
        "files": {str(p.relative_to(output)): digest(p) for p in output.rglob("*") if p.is_file()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print("Training complete", output)


def sample(output: Path, destination: Path, count: int) -> None:
    """Verify the saved state, generate a table and validate the decoded CSV."""
    manifest = json.loads((output / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        path = output / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or mismatched artifact: {name}")
    with (output / "transforms.pkl").open("rb") as stream:
        scaler, encoder = pickle.load(stream)
    info = manifest["info"]
    categories = list(map(len, encoder.categories_))
    model = TabSyn(None, None, None, len(NUMERIC), categories, device=DEVICE)  # type: ignore[arg-type]
    model.instantiate_vae(**manifest["config"]["model_params"])
    attributes = model.load_embeddings_attributes(output / "vae")
    model.instantiate_diffusion(attributes["in_dim"], optim_params=None)
    checkpoint_name = manifest.get("sampling_checkpoint", "model.pt")
    print("Sampling from", checkpoint_name, "epoch", manifest.get("diffusion_selected_epoch"))
    model.load_model_state(output, dif_ckpt_name=checkpoint_name)
    model.diffusion_model.eval()
    model.vae_model.eval()
    for part in (model.pre_encoder, model.pre_decoder):
        saved = {key: tensor.clone() for key, tensor in part.state_dict().items()}
        part.load_weights(model.vae_model)
        for key, tensor in part.state_dict().items():
            torch.testing.assert_close(saved[key], tensor, rtol=0, atol=0)
    info["token_dim"] = attributes["token_dim"]
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.sample(
        count,
        attributes["in_dim"],
        attributes["mean_input_emb"],
        info,
        num_inverse=lambda values: np.rint(scaler.inverse_transform(values)),
        cat_inverse=encoder.inverse_transform,
        save_path=destination,
    )
    values = read_table(destination, info["column_names"])
    if values.shape != (count, 48):
        raise ValueError("Invalid synthetic shape")
    encoder.transform(values[:, CATEGORICAL])
    print("Verified selected VAE, synthetic schema and domains", values.shape, digest(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "sample"])
    parser.add_argument("--split", required=True, type=int, choices=range(1, 11))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--d-token",
        type=int,
        choices=(4, 8, 64),
        default=4,
        help="VAE token width for training, keeping FFN width at 128.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no_early_stop",
        action="store_true",
        help="Train every diffusion epoch and sample from the final weights. Keep the best weights in model.pt.",
    )
    parser.add_argument("--max-beta", type=float, help="Override the initial KL weight for this run.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--batch-test", action="store_true", help="Run two epochs per stage at full batch size.")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--count", type=int, default=10000)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    checkpoint = args.run / f"diabetes_{args.split}"
    if args.action == "train":
        if checkpoint.exists():
            parser.error(f"Run already exists: {checkpoint}")
        train(
            checkpoint,
            args.split,
            args.seed,
            args.smoke,
            args.max_beta,
            args.batch_test,
            no_early_stop=args.no_early_stop,
            d_token=args.d_token,
        )
    else:
        if args.csv is None:
            parser.error("Sampling requires --csv")
        sample(checkpoint, args.csv, args.count)
