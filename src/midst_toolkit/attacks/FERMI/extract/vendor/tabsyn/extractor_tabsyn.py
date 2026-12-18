# extractor_tabsyn.py
"""
Black-box feature extractor for TabSyn (latent-space diffusion).

Re-parameterised version of the TabSyn white-box extractor: the diffusion/VAE
checkpoint roots and probing sigmas are injected via ``configure()``.  For the
black-box attack these point at *surrogate* checkpoints trained on released
synthetic data; the records passed in are the real member / challenge records.

Feature dim = len(sigma_values) * noise_num_sample = 7 * 500 = 3500.
TabSyn is treated as a negative control (expected near-chance).

Usage:
    configure(tabsyn_root, data_root, diff_ckpt_root, vae_ckpt_root,
              sigma_values, noise_num_sample)
    feats = get_loss_features(prefix, model_num, df_records)
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from typing import Dict

_CFG = {
    "TABSYN_ROOT": None,
    "DATA_DIR": None,
    "DIFFUSION_CKPT_DIR": None,
    "VAE_CKPT_DIR": None,
    "SIGMA_VALUES": [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
    "NOISE_NUM_SAMPLE": 500,
}

_imported = False
MLPDiffusion = Model = Encoder_model = None
preprocess = make_dataset = tabsyn_src = None


def configure(tabsyn_root, data_root, diff_ckpt_root, vae_ckpt_root,
              sigma_values=None, noise_num_sample=None):
    _CFG["TABSYN_ROOT"] = tabsyn_root
    _CFG["DATA_DIR"] = data_root
    _CFG["DIFFUSION_CKPT_DIR"] = diff_ckpt_root
    _CFG["VAE_CKPT_DIR"] = vae_ckpt_root
    if sigma_values is not None:
        _CFG["SIGMA_VALUES"] = sigma_values
    if noise_num_sample is not None:
        _CFG["NOISE_NUM_SAMPLE"] = noise_num_sample
    if tabsyn_root not in sys.path:
        sys.path.append(tabsyn_root)
    _lazy_import()


def _lazy_import():
    global _imported
    global MLPDiffusion, Model, Encoder_model
    global preprocess, make_dataset, tabsyn_src
    if _imported:
        return
    from tabsyn.model import MLPDiffusion as _MLPDiffusion, Model as _Model
    from tabsyn.vae.model import Encoder_model as _Encoder_model
    from utils_train import preprocess as _preprocess, make_dataset as _make_dataset
    import src as _tabsyn_src

    MLPDiffusion = _MLPDiffusion
    Model = _Model
    Encoder_model = _Encoder_model
    preprocess = _preprocess
    make_dataset = _make_dataset
    tabsyn_src = _tabsyn_src
    _imported = True


_model_cache: Dict[str, dict] = {}
_noise_cache: Dict[tuple, torch.Tensor] = {}


def reset_caches():
    global _model_cache, _noise_cache
    _model_cache = {}
    _noise_cache = {}


def _get_noise_tensor(noise_dim, num_samples, device, seed=0):
    key = (noise_dim, num_samples, seed)
    if key not in _noise_cache:
        rng = np.random.RandomState(seed)
        arr = rng.normal(size=(num_samples, noise_dim)).astype(np.float32)
        _noise_cache[key] = torch.tensor(arr)
    return _noise_cache[key].to(device)


def load_tabsyn_model(prefix, model_num, device="cuda"):
    _lazy_import()
    cache_key = f"{prefix}{model_num}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    data_dir = os.path.join(_CFG["DATA_DIR"], f"{prefix}{model_num}")
    diff_ckpt_path = os.path.join(
        _CFG["DIFFUSION_CKPT_DIR"], f"{prefix}{model_num}", "model.pt"
    )
    vae_ckpt_dir = os.path.join(_CFG["VAE_CKPT_DIR"], f"{prefix}{model_num}")
    train_z_path = os.path.join(vae_ckpt_dir, "train_z.npy")

    with open(os.path.join(data_dir, "info.json"), "r") as f:
        info = json.load(f)

    train_z = np.load(train_z_path)
    train_z = train_z[:, 1:, :]
    B, num_tokens, token_dim = train_z.shape
    latent_dim = num_tokens * token_dim
    train_z_flat = train_z.reshape(B, latent_dim)
    mean = train_z_flat.mean(0)
    std = train_z_flat.std(0)

    T_dict = {
        "normalization": "quantile", "num_nan_policy": "mean",
        "cat_nan_policy": None, "cat_min_frequency": None,
        "cat_encoding": None, "y_policy": "default",
    }
    T = tabsyn_src.Transformations(**T_dict)
    dataset = make_dataset(
        data_path=data_dir, T=T, task_type=info["task_type"],
        change_val=False, concat=True,
    )
    X_num_raw, X_cat_raw, categories, d_numerical = preprocess(
        data_dir, task_type=info["task_type"]
    )

    denoise_fn = MLPDiffusion(latent_dim, 1024)
    model = Model(denoise_fn=denoise_fn, hid_dim=latent_dim)
    model.load_state_dict(torch.load(diff_ckpt_path, map_location="cpu"))
    model = model.to(device)
    model.eval()

    encoder = Encoder_model(
        num_layers=2, d_numerical=d_numerical, categories=categories,
        d_token=token_dim, n_head=1, factor=32,
    ).to(device)
    encoder.load_state_dict(
        torch.load(os.path.join(vae_ckpt_dir, "encoder.pt"), map_location="cpu")
    )
    encoder.eval()

    result = {
        "diffusion_model": model, "precond": model.denoise_fn_D,
        "encoder": encoder, "info": info, "dataset": dataset,
        "latent_dim": latent_dim, "token_dim": token_dim,
        "num_tokens": num_tokens, "d_numerical": d_numerical,
        "categories": categories, "mean": mean, "std": std,
        "train_z_flat": train_z_flat,
    }
    _model_cache[cache_key] = result
    return result


def encode_records_to_latent(df_records, model_info, device="cuda"):
    info = model_info["info"]
    encoder = model_info["encoder"]
    dataset = model_info["dataset"]
    mean = model_info["mean"]

    column_names = info["column_names"]
    num_col_idx = info["num_col_idx"]
    cat_col_idx = info["cat_col_idx"]
    target_col_idx = info["target_col_idx"]
    task_type = info["task_type"]

    num_cols = [column_names[i] for i in num_col_idx]
    cat_cols = [column_names[i] for i in cat_col_idx]
    target_cols = [column_names[i] for i in target_col_idx]

    X_num_raw = df_records[num_cols].values.astype(np.float64)
    y_raw = df_records[target_cols].values.astype(np.float64).flatten()

    if task_type == "regression":
        X_num_raw = np.concatenate([y_raw.reshape(-1, 1), X_num_raw], axis=1)

    X_cat_raw = df_records[cat_cols].values if cat_cols else None
    if task_type != "regression":
        if X_cat_raw is not None:
            X_cat_raw = np.concatenate([y_raw.reshape(-1, 1), X_cat_raw], axis=1)
        else:
            X_cat_raw = y_raw.reshape(-1, 1)

    num_transform = dataset.num_transform
    cat_transform = dataset.cat_transform

    if num_transform is not None and X_num_raw is not None:
        X_num_transformed = num_transform.transform(X_num_raw).astype(np.float32)
    else:
        X_num_transformed = X_num_raw.astype(np.float32) if X_num_raw is not None else None

    if cat_transform is not None and X_cat_raw is not None:
        X_cat_transformed = cat_transform.transform(X_cat_raw.astype(object)).astype(np.int64)
    else:
        X_cat_transformed = X_cat_raw.astype(np.int64) if X_cat_raw is not None else None

    X_num_t = torch.tensor(X_num_transformed, dtype=torch.float32).to(device)
    X_cat_t = (torch.tensor(X_cat_transformed, dtype=torch.long).to(device)
               if X_cat_transformed is not None else None)

    with torch.no_grad():
        z_encoded = encoder(X_num_t, X_cat_t)
        z_no_cls = z_encoded[:, 1:, :]
        z_flat = z_no_cls.reshape(z_no_cls.shape[0], -1)

    mean_t = torch.tensor(mean, dtype=torch.float32).to(device)
    z_normalized = (z_flat - mean_t) / 2.0
    return z_normalized


def compute_edm_loss_batch(precond, z_batch, noise_batch, sigma_values):
    device = z_batch.device
    B = z_batch.shape[0]
    N_noise = noise_batch.shape[0]
    sigma_data = precond.sigma_data

    all_losses = []
    for sigma_val in sigma_values:
        sigma = torch.tensor([sigma_val], dtype=torch.float32, device=device)
        z_repeated = z_batch.repeat_interleave(N_noise, dim=0)
        noise_repeated = noise_batch.repeat(B, 1)
        x_noisy = z_repeated + noise_repeated * sigma
        sigma_batch = sigma.expand(B * N_noise)
        D_x = precond(x_noisy, sigma_batch)
        weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
        per_sample_loss = weight * ((D_x - z_repeated) ** 2).mean(dim=1)
        all_losses.append(per_sample_loss.reshape(B, N_noise))
    return torch.cat(all_losses, dim=1)


def get_loss_features_from_latent(model_info, z_latent, device="cuda", noise_seed=0):
    sigma_values = _CFG["SIGMA_VALUES"]
    noise_num_sample = _CFG["NOISE_NUM_SAMPLE"]
    precond = model_info["precond"]
    latent_dim = model_info["latent_dim"]
    precond.eval()

    noise_tensor = _get_noise_tensor(latent_dim, noise_num_sample, device, seed=noise_seed)
    z_latent = z_latent.to(device)
    with torch.no_grad():
        features = compute_edm_loss_batch(precond, z_latent, noise_tensor, sigma_values)
    return features.detach().cpu().numpy()


def get_loss_features(prefix, model_num, df_records, device="cuda", noise_seed=0):
    model_info = load_tabsyn_model(prefix, model_num, device=device)
    z_latent = encode_records_to_latent(df_records, model_info, device=device)
    return get_loss_features_from_latent(model_info, z_latent, device=device, noise_seed=noise_seed)
