# extractor_tabdiff.py
"""
Black-box feature extractor for TabDiff.

This is the TabDiff white-box loss-feature extractor, re-parameterised so the
checkpoint/data roots and probing hyper-parameters are injected explicitly
(rather than read from a sibling ``config`` module).  For the black-box attack
we point it at *surrogate* checkpoints trained on released synthetic data, while
the records passed in are the real member / challenge records.

Feature dim = len(t_values) * noise_num_sample * (2 if categorical else 1)
            = 7 * 500 * 2 = 7000  (numerical EDM loss + categorical ELBO loss).

Usage:
    configure(tabdiff_root, data_root, ckpt_root, t_values,
              noise_num_sample, use_categorical_loss, batch_size)
    feats = get_loss_features(prefix, model_num, df_records)
"""

import os
import sys
import json
import glob
import pickle
import torch
import numpy as np
import pandas as pd
from typing import Dict

# ---------------------------------------------------------------------------
# Injected configuration (set via configure())
# ---------------------------------------------------------------------------
_CFG = {
    "TABDIFF_ROOT": None,
    "DATA_DIR": None,
    "CKPT_DIR": None,
    "T_VALUES": [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.9],
    "NOISE_NUM_SAMPLE": 500,
    "USE_CATEGORICAL_LOSS": True,
    "FEATURE_EXTRACTION_BATCH_SIZE": 200,
}

_imported = False


def configure(tabdiff_root, data_root, ckpt_root, t_values=None,
              noise_num_sample=None, use_categorical_loss=None, batch_size=None):
    """Point the extractor at a TabDiff repo + (surrogate) data/ckpt roots."""
    global _imported
    _CFG["TABDIFF_ROOT"] = tabdiff_root
    _CFG["DATA_DIR"] = data_root
    _CFG["CKPT_DIR"] = ckpt_root
    if t_values is not None:
        _CFG["T_VALUES"] = t_values
    if noise_num_sample is not None:
        _CFG["NOISE_NUM_SAMPLE"] = noise_num_sample
    if use_categorical_loss is not None:
        _CFG["USE_CATEGORICAL_LOSS"] = use_categorical_loss
    if batch_size is not None:
        _CFG["FEATURE_EXTRACTION_BATCH_SIZE"] = batch_size

    if tabdiff_root not in sys.path:
        sys.path.append(tabdiff_root)
    _lazy_import()


# TabDiff repo symbols (imported lazily after sys.path is set)
UniModMLP = Model = UnifiedCtimeDiffusion = None
make_dataset = TabDiffDataset = tabdiff_src = None


def _lazy_import():
    global _imported
    global UniModMLP, Model, UnifiedCtimeDiffusion
    global make_dataset, TabDiffDataset, tabdiff_src
    if _imported:
        return
    from tabdiff.modules.main_modules import UniModMLP as _UniModMLP, Model as _Model
    from tabdiff.models.unified_ctime_diffusion import (
        UnifiedCtimeDiffusion as _UnifiedCtimeDiffusion,
    )
    from utils_train import make_dataset as _make_dataset, TabDiffDataset as _TabDiffDataset
    import src as _tabdiff_src

    UniModMLP = _UniModMLP
    Model = _Model
    UnifiedCtimeDiffusion = _UnifiedCtimeDiffusion
    make_dataset = _make_dataset
    TabDiffDataset = _TabDiffDataset
    tabdiff_src = _tabdiff_src
    _imported = True


# ---------------------------------------------------------------------------
# Caches
# ---------------------------------------------------------------------------
_model_cache: Dict[str, dict] = {}
_noise_cache: Dict[tuple, torch.Tensor] = {}
_mask_cache: Dict[tuple, torch.Tensor] = {}


def reset_caches():
    global _model_cache, _noise_cache, _mask_cache
    _model_cache = {}
    _noise_cache = {}
    _mask_cache = {}


def _get_noise_tensor(noise_dim, num_samples, device, seed=0):
    key = (noise_dim, num_samples, seed)
    if key not in _noise_cache:
        rng = np.random.RandomState(seed)
        arr = rng.normal(size=(num_samples, noise_dim)).astype(np.float32)
        _noise_cache[key] = torch.tensor(arr)
    return _noise_cache[key].to(device)


def _get_mask_tensor(num_cat_cols, num_samples, device, seed=0):
    key = (num_cat_cols, num_samples, seed)
    if key not in _mask_cache:
        rng = np.random.RandomState(seed + 9999)
        arr = rng.uniform(size=(num_samples, num_cat_cols)).astype(np.float32)
        _mask_cache[key] = torch.tensor(arr)
    return _mask_cache[key].to(device)


def _find_best_ckpt(ckpt_dir):
    for pat in ("best_ema_model_*.pt", "best_model_*.pt"):
        matches = glob.glob(os.path.join(ckpt_dir, pat))
        if matches:
            return matches[0]
    all_pt = glob.glob(os.path.join(ckpt_dir, "*.pt"))
    if all_pt:
        return sorted(all_pt)[-1]
    raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")


def load_tabdiff_model(prefix, model_num, device="cuda"):
    _lazy_import()
    cache_key = f"{prefix}{model_num}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    data_dir = os.path.join(_CFG["DATA_DIR"], f"{prefix}{model_num}")
    with open(os.path.join(data_dir, "info.json"), "r") as f:
        info = json.load(f)

    ckpt_base = os.path.join(_CFG["CKPT_DIR"], f"{prefix}{model_num}")
    exp_dirs = []
    if os.path.isdir(ckpt_base):
        for entry in os.listdir(ckpt_base):
            full = os.path.join(ckpt_base, entry)
            if os.path.isdir(full) and not entry.startswith("."):
                exp_dirs.append(full)

    ckpt_path = None
    raw_config = None
    for exp_dir in exp_dirs:
        config_pkl = os.path.join(exp_dir, "config.pkl")
        if os.path.exists(config_pkl):
            with open(config_pkl, "rb") as f:
                raw_config = pickle.load(f)
            try:
                ckpt_path = _find_best_ckpt(exp_dir)
            except FileNotFoundError:
                continue
            break

    if ckpt_path is None:
        try:
            ckpt_path = _find_best_ckpt(ckpt_base)
            config_pkl = os.path.join(ckpt_base, "config.pkl")
            if os.path.exists(config_pkl):
                with open(config_pkl, "rb") as f:
                    raw_config = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"No TabDiff checkpoint found under {ckpt_base}")

    if raw_config is None:
        tabdiff_config_path = os.path.join(
            _CFG["TABDIFF_ROOT"], "tabdiff", "configs", "tabdiff_configs.toml"
        )
        raw_config = tabdiff_src.load_config(tabdiff_config_path)

    dataset = TabDiffDataset(
        f"{prefix}{model_num}", data_dir, info, isTrain=True,
        dequant_dist=raw_config.get("data", {}).get("dequant_dist", "none"),
        int_dequant_factor=raw_config.get("data", {}).get("int_dequant_factor", 0),
    )
    d_numerical = dataset.d_numerical
    categories = dataset.categories

    unimod_params = raw_config.get("unimodmlp_params", {}).copy()
    unimod_params["d_numerical"] = d_numerical
    unimod_params["categories"] = (categories + 1).tolist()

    backbone = UniModMLP(**unimod_params)
    edm_params = raw_config.get("diffusion_params", {}).get("edm_params", {})
    model = Model(backbone, **edm_params)
    model.to(device)

    diff_params = raw_config.get("diffusion_params", {}).copy()
    diff_params.pop("edm_params", None)
    diff_params.pop("noise_dist_params", None)

    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,
        **diff_params,
        device=torch.device(device),
    )
    diffusion.to(device)

    state_dicts = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dicts["denoise_fn"])
    diffusion.num_schedule.load_state_dict(state_dicts["num_schedule"])
    diffusion.cat_schedule.load_state_dict(state_dicts["cat_schedule"])
    diffusion.eval()

    result = {
        "diffusion": diffusion, "dataset": dataset, "info": info,
        "d_numerical": d_numerical, "categories": categories,
        "raw_config": raw_config,
    }
    _model_cache[cache_key] = result
    return result


def encode_records(df_records, model_info, device="cuda"):
    info = model_info["info"]
    dataset = model_info["dataset"]

    column_names = info["column_names"]
    num_col_idx = info["num_col_idx"]
    cat_col_idx = info["cat_col_idx"]
    target_col_idx = info["target_col_idx"]
    task_type = info["task_type"]

    num_cols = [column_names[i] for i in num_col_idx]
    cat_cols = [column_names[i] for i in cat_col_idx]
    target_cols = [column_names[i] for i in target_col_idx]

    X_num_raw = df_records[num_cols].values.astype(np.float64) if num_cols else None
    y_raw = df_records[target_cols].values.astype(np.float64).flatten() if target_cols else None
    X_cat_raw = df_records[cat_cols].values if cat_cols else None

    if task_type == "regression":
        if X_num_raw is not None and y_raw is not None:
            X_num_raw = np.concatenate([y_raw.reshape(-1, 1), X_num_raw], axis=1)
        elif y_raw is not None:
            X_num_raw = y_raw.reshape(-1, 1)
    else:
        if X_cat_raw is not None and y_raw is not None:
            X_cat_raw = np.concatenate([y_raw.reshape(-1, 1), X_cat_raw], axis=1)
        elif y_raw is not None:
            X_cat_raw = y_raw.reshape(-1, 1)

    data_dir = os.path.join(_CFG["DATA_DIR"], f"{dataset.dataname}")
    T_dict = {
        "normalization": "quantile", "num_nan_policy": "mean",
        "cat_nan_policy": None, "cat_min_frequency": None, "cat_encoding": None,
        "y_policy": "default", "dequant_dist": "none", "int_dequant_factor": 0,
    }
    T = tabdiff_src.Transformations(**T_dict)
    ref_dataset = make_dataset(
        data_path=data_dir, T=T, task_type=task_type, change_val=False, concat=True,
    )

    if X_num_raw is not None and ref_dataset.num_transform is not None:
        nan_mask = np.isnan(X_num_raw)
        if nan_mask.any():
            col_means = np.nanmean(X_num_raw, axis=0)
            for c in range(X_num_raw.shape[1]):
                X_num_raw[nan_mask[:, c], c] = col_means[c]
        X_num_transformed = ref_dataset.num_transform.transform(X_num_raw).astype(np.float32)
    else:
        X_num_transformed = X_num_raw.astype(np.float32) if X_num_raw is not None else None

    if X_cat_raw is not None and ref_dataset.cat_transform is not None:
        X_cat_transformed = ref_dataset.cat_transform.transform(
            X_cat_raw.astype(object)
        ).astype(np.int64)
    elif X_cat_raw is not None:
        X_cat_transformed = X_cat_raw.astype(np.int64)
    else:
        X_cat_transformed = None

    if X_cat_transformed is not None:
        categories = model_info["categories"]
        for col_idx in range(X_cat_transformed.shape[1]):
            max_valid = int(categories[col_idx])
            X_cat_transformed[:, col_idx] = np.clip(
                X_cat_transformed[:, col_idx], 0, max_valid,
            )

    if X_num_transformed is not None:
        x_num = torch.tensor(X_num_transformed, dtype=torch.float32).to(device)
    else:
        x_num = torch.zeros(len(df_records), 0, dtype=torch.float32).to(device)

    if X_cat_transformed is not None:
        x_cat = torch.tensor(X_cat_transformed, dtype=torch.long).to(device)
    else:
        x_cat = torch.zeros(len(df_records), 0, dtype=torch.long).to(device)

    return x_num, x_cat


def compute_combined_loss_batch(diffusion, x_num, x_cat, noise_batch,
                                mask_rand_batch, t_val, device):
    B_num = x_num.shape[0]
    has_num = x_num.shape[1] > 0
    has_cat = x_cat.shape[1] > 0
    N_samples = noise_batch.shape[0] if has_num else mask_rand_batch.shape[0]

    t_tensor = torch.tensor([[t_val]], dtype=torch.float32, device=device)
    sigma_num = diffusion.num_schedule.total_noise(t_tensor)
    sigma_cat = diffusion.cat_schedule.total_noise(t_tensor)

    x_num_repeated = x_num.repeat_interleave(N_samples, dim=0)
    x_cat_repeated = x_cat.repeat_interleave(N_samples, dim=0)

    if has_num:
        noise_repeated = noise_batch.repeat(B_num, 1)
        x_num_noisy = x_num_repeated + noise_repeated * sigma_num
    else:
        x_num_noisy = x_num_repeated

    if has_cat:
        move_chance = -torch.expm1(-sigma_cat)
        mask_rand_repeated = mask_rand_batch.repeat(B_num, 1)
        mask_indices = mask_rand_repeated < move_chance
        x_cat_masked = torch.where(mask_indices, diffusion.mask_index, x_cat_repeated)
        x_cat_input = diffusion.to_one_hot(x_cat_masked).to(torch.float32)
    else:
        x_cat_masked = x_cat_repeated
        x_cat_input = x_cat_repeated.float()

    sigma_batch = sigma_num.expand(B_num * N_samples, -1)
    t_batch = torch.full((B_num * N_samples,), t_val, dtype=torch.float32, device=device)

    with torch.no_grad():
        D_x, raw_logits = diffusion._denoise_fn(
            x_num_noisy, x_cat_input, t_batch, sigma=sigma_batch
        )

    num_losses = None
    if has_num:
        sigma_data_sq = diffusion.edm_params.get("sigma_data", 1.0) ** 2
        weight = (sigma_num ** 2 + sigma_data_sq) / (sigma_num ** 2 * sigma_data_sq)
        num_losses = (weight * (D_x - x_num_repeated) ** 2).mean(dim=1)
        num_losses = num_losses.reshape(B_num, N_samples)

    cat_losses = None
    if has_cat:
        dsigma_cat = diffusion.cat_schedule.rate_noise(t_tensor)
        elbo_weight = -dsigma_cat / torch.expm1(sigma_cat)
        logits = diffusion._subs_parameterization(raw_logits, x_cat_masked)
        log_p_theta = torch.gather(logits, -1, x_cat_repeated[:, :, None]).squeeze(-1)
        cat_losses = (elbo_weight * log_p_theta).mean(dim=1)
        cat_losses = cat_losses.reshape(B_num, N_samples)

    return num_losses, cat_losses


def compute_numerical_loss_batch(diffusion, x_num, noise_batch, t_val, device):
    B = x_num.shape[0]
    N_noise = noise_batch.shape[0]
    t_tensor = torch.tensor([[t_val]], dtype=torch.float32, device=device)
    sigma_num = diffusion.num_schedule.total_noise(t_tensor)
    sigma_data_sq = diffusion.edm_params.get("sigma_data", 1.0) ** 2
    weight = (sigma_num ** 2 + sigma_data_sq) / (sigma_num ** 2 * sigma_data_sq)

    x_repeated = x_num.repeat_interleave(N_noise, dim=0)
    noise_repeated = noise_batch.repeat(B, 1)
    x_noisy = x_repeated + noise_repeated * sigma_num
    sigma_batch = sigma_num.expand(B * N_noise, -1)
    t_batch = torch.full((B * N_noise,), t_val, dtype=torch.float32, device=device)
    x_cat_dummy = torch.zeros(B * N_noise, 0, dtype=torch.float32, device=device)

    with torch.no_grad():
        D_x, _ = diffusion._denoise_fn(x_noisy, x_cat_dummy, t_batch, sigma=sigma_batch)

    per_sample_loss = (weight * (D_x - x_repeated) ** 2).mean(dim=1)
    return per_sample_loss.reshape(B, N_noise)


def compute_categorical_loss_batch(diffusion, x_cat, mask_rand_batch, t_val, device):
    B = x_cat.shape[0]
    N_mask = mask_rand_batch.shape[0]
    t_tensor = torch.tensor([[t_val]], dtype=torch.float32, device=device)
    sigma_cat = diffusion.cat_schedule.total_noise(t_tensor)
    dsigma_cat = diffusion.cat_schedule.rate_noise(t_tensor)
    move_chance = -torch.expm1(-sigma_cat)
    elbo_weight = -dsigma_cat / torch.expm1(sigma_cat)

    x_repeated = x_cat.repeat_interleave(N_mask, dim=0)
    mask_rand_repeated = mask_rand_batch.repeat(B, 1)
    mask_indices = mask_rand_repeated < move_chance
    x_cat_masked = torch.where(mask_indices, diffusion.mask_index, x_repeated)
    x_cat_oh = diffusion.to_one_hot(x_cat_masked).to(torch.float32)

    x_num_dummy = torch.zeros(B * N_mask, diffusion.num_numerical_features,
                              dtype=torch.float32, device=device)
    sigma_batch = diffusion.num_schedule.total_noise(t_tensor).expand(B * N_mask, -1)
    t_batch = torch.full((B * N_mask,), t_val, dtype=torch.float32, device=device)

    with torch.no_grad():
        _, raw_logits = diffusion._denoise_fn(x_num_dummy, x_cat_oh, t_batch, sigma=sigma_batch)

    logits = diffusion._subs_parameterization(raw_logits, x_cat_masked)
    log_p_theta = torch.gather(logits, -1, x_repeated[:, :, None]).squeeze(-1)
    per_sample_loss = (elbo_weight * log_p_theta).mean(dim=1)
    return per_sample_loss.reshape(B, N_mask)


def get_loss_features(prefix, model_num, df_records, device="cuda", noise_seed=0):
    t_values = _CFG["T_VALUES"]
    noise_num_sample = _CFG["NOISE_NUM_SAMPLE"]
    use_categorical_loss = _CFG["USE_CATEGORICAL_LOSS"]
    batch_size = _CFG["FEATURE_EXTRACTION_BATCH_SIZE"]

    model_info = load_tabdiff_model(prefix, model_num, device=device)
    diffusion = model_info["diffusion"]
    diffusion.eval()

    x_num, x_cat = encode_records(df_records, model_info, device=device)
    has_num = x_num.shape[1] > 0
    has_cat = x_cat.shape[1] > 0 and use_categorical_loss

    noise_tensor = None
    if has_num:
        noise_tensor = _get_noise_tensor(x_num.shape[1], noise_num_sample, device, seed=noise_seed)
    mask_rand_tensor = None
    if has_cat:
        mask_rand_tensor = _get_mask_tensor(x_cat.shape[1], noise_num_sample, device, seed=noise_seed)

    all_num_features = []
    all_cat_features = []
    N = x_num.shape[0] if has_num else x_cat.shape[0]

    with torch.no_grad():
        for t_val in t_values:
            t_num_parts, t_cat_parts = [], []
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                x_num_batch = x_num[start:end]
                x_cat_batch = x_cat[start:end]
                if has_num and has_cat:
                    num_loss, cat_loss = compute_combined_loss_batch(
                        diffusion, x_num_batch, x_cat_batch,
                        noise_tensor, mask_rand_tensor, t_val, device,
                    )
                    t_num_parts.append(num_loss.cpu())
                    t_cat_parts.append(cat_loss.cpu())
                elif has_num:
                    num_loss = compute_numerical_loss_batch(
                        diffusion, x_num_batch, noise_tensor, t_val, device,
                    )
                    t_num_parts.append(num_loss.cpu())
                elif has_cat:
                    cat_loss = compute_categorical_loss_batch(
                        diffusion, x_cat_batch, mask_rand_tensor, t_val, device,
                    )
                    t_cat_parts.append(cat_loss.cpu())
            if t_num_parts:
                all_num_features.append(torch.cat(t_num_parts, dim=0))
            if t_cat_parts:
                all_cat_features.append(torch.cat(t_cat_parts, dim=0))

    parts = []
    if all_num_features:
        parts.append(torch.cat(all_num_features, dim=1))
    if all_cat_features:
        parts.append(torch.cat(all_cat_features, dim=1))
    if not parts:
        raise ValueError("No features extracted: dataset has no columns?")

    final_features = torch.cat(parts, dim=1)
    return final_features.detach().numpy()
