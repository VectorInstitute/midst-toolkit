# feature_extractor.py
"""
Feature extraction from TabDiff diffusion models for MIA attack.

TabDiff uses continuous-time diffusion directly on tabular data:
  - Numerical columns: EDM-style Gaussian diffusion (predict denoised x)
  - Categorical columns: Absorbing-state masked diffusion (predict unmasked class)

For the MIA attack we:
  1. Load the trained TabDiff model (denoiser + noise schedules)
  2. Preprocess target records using the same pipeline as training
  3. For each record, compute losses at multiple t values with multiple
     noise/mask samples:
     - Numerical: EDM loss = weight * ||D(x_noisy, sigma) - x||^2
     - Categorical: ELBO loss = elbo_weight * log_p(x0 | x_masked)
  4. Concatenate per-(t, sample) losses into a feature vector

The key insight: training members have lower loss than non-members.
"""

import os
import sys
import json
import glob
import pickle
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from types import SimpleNamespace

_tabdiff_root = os.path.dirname(__file__)
config = SimpleNamespace(T_VALUES=[0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.9],
                         NOISE_NUM_SAMPLE=500, USE_CATEGORICAL_LOSS=True,
                         FEATURE_EXTRACTION_BATCH_SIZE=200)

from tabdiff.modules.main_modules import UniModMLP, Model
from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion
from tabdiff.models.noise_schedule import (
    PowerMeanNoise, PowerMeanNoise_PerColumn,
    LogLinearNoise, LogLinearNoise_PerColumn,
)
from utils_train import preprocess, make_dataset, TabDiffDataset
import src as tabdiff_src


# --- Module-level caches ---
_model_cache: Dict[str, dict] = {}
_noise_cache: Dict[tuple, torch.Tensor] = {}
_mask_cache: Dict[tuple, torch.Tensor] = {}


def reset_caches():
    global _model_cache, _noise_cache, _mask_cache
    _model_cache = {}
    _noise_cache = {}
    _mask_cache = {}


# =========================================================================
# Deterministic noise / mask generation
# =========================================================================

def _get_noise_tensor(noise_dim: int, num_samples: int, device, seed: int = 0):
    cache_key = (noise_dim, num_samples, seed)
    if cache_key not in _noise_cache:
        rng = np.random.RandomState(seed)
        noise_np = rng.normal(size=(num_samples, noise_dim)).astype(np.float32)
        _noise_cache[cache_key] = torch.tensor(noise_np)
    return _noise_cache[cache_key].to(device)


def _get_mask_tensor(num_cat_cols: int, num_samples: int, device, seed: int = 0):
    """Pre-generate uniform random values for masking decisions."""
    cache_key = (num_cat_cols, num_samples, seed)
    if cache_key not in _mask_cache:
        rng = np.random.RandomState(seed + 9999)
        mask_np = rng.uniform(size=(num_samples, num_cat_cols)).astype(np.float32)
        _mask_cache[cache_key] = torch.tensor(mask_np)
    return _mask_cache[cache_key].to(device)


# =========================================================================
# Model loading
# =========================================================================

def _find_best_ckpt(ckpt_dir: str) -> str:
    """Find the best EMA checkpoint in a directory."""
    patterns = [
        os.path.join(ckpt_dir, "best_ema_model_*.pt"),
        os.path.join(ckpt_dir, "best_model_*.pt"),
    ]
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            return matches[0]
    all_pt = glob.glob(os.path.join(ckpt_dir, "*.pt"))
    if all_pt:
        return sorted(all_pt)[-1]
    raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")


def load_tabdiff_model(prefix, model_num, device="cuda"):
    """
    Load a TabDiff diffusion model and its preprocessing pipeline.

    Returns a dict with:
        'diffusion': the UnifiedCtimeDiffusion module
        'dataset': the TabDiffDataset (holds transforms)
        'info': the dataset info dict
        'd_numerical': number of numerical features
        'categories': category sizes array
        'raw_config': the saved training config
    """
    cache_key = f"{prefix}{model_num}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    data_dir = os.path.join(config.DATA_DIR, f"{prefix}{model_num}")
    info_path = os.path.join(data_dir, "info.json")
    with open(info_path, "r") as f:
        info = json.load(f)

    # Determine experiment name and find checkpoint
    ckpt_base = os.path.join(config.CKPT_DIR, f"{prefix}{model_num}")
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
            raise FileNotFoundError(
                f"No TabDiff checkpoint found under {ckpt_base}"
            )

    if raw_config is None:
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        tabdiff_config_path = os.path.join(
            _tabdiff_root, "tabdiff", "configs", "tabdiff_configs.toml"
        )
        raw_config = tabdiff_src.load_config(tabdiff_config_path)

    # Load dataset for preprocessing transforms
    dataset = TabDiffDataset(
        f"{prefix}{model_num}", data_dir, info, isTrain=True,
        dequant_dist=raw_config.get("data", {}).get("dequant_dist", "none"),
        int_dequant_factor=raw_config.get("data", {}).get("int_dequant_factor", 0),
    )
    d_numerical = dataset.d_numerical
    categories = dataset.categories

    # Build model architecture from config
    unimod_params = raw_config.get("unimodmlp_params", {}).copy()
    unimod_params["d_numerical"] = d_numerical
    unimod_params["categories"] = (categories + 1).tolist()

    backbone = UniModMLP(**unimod_params)
    edm_params = raw_config.get("diffusion_params", {}).get("edm_params", {})
    model = Model(backbone, **edm_params)
    model.to(device)

    # Build diffusion wrapper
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

    # Load checkpoint weights
    state_dicts = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dicts["denoise_fn"])
    diffusion.num_schedule.load_state_dict(state_dicts["num_schedule"])
    diffusion.cat_schedule.load_state_dict(state_dicts["cat_schedule"])
    diffusion.eval()

    result = {
        "diffusion": diffusion,
        "dataset": dataset,
        "info": info,
        "d_numerical": d_numerical,
        "categories": categories,
        "raw_config": raw_config,
    }
    _model_cache[cache_key] = result
    return result


# =========================================================================
# Data encoding: tabular records → model input tensors
# =========================================================================

def encode_records(df_records, model_info, device="cuda"):
    """
    Preprocess tabular records into the format expected by TabDiff.

    Applies the same quantile normalization + ordinal encoding used
    during training, then concatenates [x_num | x_cat] as a single tensor.

    Returns
    -------
    x_num : torch.Tensor  (N, d_numerical)
    x_cat : torch.Tensor  (N, num_cat_cols)  dtype=long
    """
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

    # Extract raw arrays
    X_num_raw = df_records[num_cols].values.astype(np.float64) if num_cols else None
    y_raw = df_records[target_cols].values.astype(np.float64).flatten() if target_cols else None
    X_cat_raw = df_records[cat_cols].values if cat_cols else None

    # Replicate the concat_y_to_X logic from TabDiff's make_dataset:
    # regression: target prepended to numerics
    # classification: target prepended to categoricals
    if task_type == "regression":
        if X_num_raw is not None and y_raw is not None:
            X_num_raw = np.concatenate([y_raw.reshape(-1, 1), X_num_raw], axis=1)
        elif y_raw is not None:
            X_num_raw = y_raw.reshape(-1, 1)
    else:
        if X_cat_raw is not None and y_raw is not None:
            X_cat_raw = np.concatenate(
                [y_raw.reshape(-1, 1), X_cat_raw], axis=1
            )
        elif y_raw is not None:
            X_cat_raw = y_raw.reshape(-1, 1)

    # Apply the same transforms
    num_transform = getattr(dataset, "_num_transform", None)
    cat_transform = getattr(dataset, "_cat_transform", None)

    # The TabDiffDataset stores transforms via the src.Dataset returned by
    # make_dataset. We need to re-run preprocess to get the fitted transforms.
    # Instead, we get them from the dataset's underlying src.Dataset.
    data_dir = os.path.join(config.DATA_DIR, f"{dataset.dataname}")
    T_dict = {
        "normalization": "quantile",
        "num_nan_policy": "mean",
        "cat_nan_policy": None,
        "cat_min_frequency": None,
        "cat_encoding": None,
        "y_policy": "default",
        "dequant_dist": "none",
        "int_dequant_factor": 0,
    }
    T = tabdiff_src.Transformations(**T_dict)
    ref_dataset = make_dataset(
        data_path=data_dir,
        T=T,
        task_type=task_type,
        change_val=False,
        concat=True,
    )

    # Apply numerical transform
    if X_num_raw is not None and ref_dataset.num_transform is not None:
        nan_mask = np.isnan(X_num_raw)
        if nan_mask.any():
            col_means = np.nanmean(X_num_raw, axis=0)
            for c in range(X_num_raw.shape[1]):
                X_num_raw[nan_mask[:, c], c] = col_means[c]
        X_num_transformed = ref_dataset.num_transform.transform(
            X_num_raw
        ).astype(np.float32)
    else:
        X_num_transformed = (
            X_num_raw.astype(np.float32) if X_num_raw is not None else None
        )

    # Apply categorical transform
    if X_cat_raw is not None and ref_dataset.cat_transform is not None:
        X_cat_transformed = ref_dataset.cat_transform.transform(
            X_cat_raw.astype(object)
        ).astype(np.int64)
    elif X_cat_raw is not None:
        X_cat_transformed = X_cat_raw.astype(np.int64)
    else:
        X_cat_transformed = None

    # Clamp categorical indices to valid embedding range so that cross-model
    # records with unseen categories don't cause out-of-bounds GPU asserts.
    if X_cat_transformed is not None:
        categories = model_info["categories"]
        for col_idx in range(X_cat_transformed.shape[1]):
            max_valid = int(categories[col_idx])
            X_cat_transformed[:, col_idx] = np.clip(
                X_cat_transformed[:, col_idx], 0, max_valid,
            )

    # Convert to tensors
    if X_num_transformed is not None:
        x_num = torch.tensor(X_num_transformed, dtype=torch.float32).to(device)
    else:
        x_num = torch.zeros(len(df_records), 0, dtype=torch.float32).to(device)

    if X_cat_transformed is not None:
        x_cat = torch.tensor(X_cat_transformed, dtype=torch.long).to(device)
    else:
        x_cat = torch.zeros(len(df_records), 0, dtype=torch.long).to(device)

    return x_num, x_cat


# =========================================================================
# Core: loss computation
# =========================================================================

def compute_numerical_loss_batch(diffusion, x_num, noise_batch, t_val, device):
    """
    Compute the EDM denoising loss for numerical columns.

    For each noise sample:
      x_noisy = x_num + noise * sigma_num(t)
      D_x = Precond(x_noisy, x_cat_placeholder, t, sigma_num)
      loss = weight * mean((D_x - x_num)^2)

    Returns: (B, N_noise)
    """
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
    """
    Compute the absorbing-state ELBO loss for categorical columns.

    For each mask sample:
      Determine move_chance from sigma_cat(t)
      Apply masking based on pre-generated random values
      Get model predictions and compute log_p(true_class | masked_input)
      loss = elbo_weight * log_p_theta

    Returns: (B, N_mask)
    """
    B = x_cat.shape[0]
    N_mask = mask_rand_batch.shape[0]
    num_cat_cols = x_cat.shape[1]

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

    sigma_num_dummy = diffusion.num_schedule.total_noise(t_tensor)
    x_num_dummy = torch.zeros(B * N_mask, diffusion.num_numerical_features,
                              dtype=torch.float32, device=device)
    sigma_batch = sigma_num_dummy.expand(B * N_mask, -1)
    t_batch = torch.full((B * N_mask,), t_val, dtype=torch.float32, device=device)

    with torch.no_grad():
        _, raw_logits = diffusion._denoise_fn(x_num_dummy, x_cat_oh, t_batch, sigma=sigma_batch)

    logits = diffusion._subs_parameterization(raw_logits, x_cat_masked)

    log_p_theta = torch.gather(logits, -1, x_repeated[:, :, None]).squeeze(-1)
    per_sample_loss = (elbo_weight * log_p_theta).mean(dim=1)

    return per_sample_loss.reshape(B, N_mask)


def compute_combined_loss_batch(diffusion, x_num, x_cat, noise_batch,
                                mask_rand_batch, t_val, device):
    """
    Compute both numerical and categorical losses together using one forward
    pass through the denoiser for efficiency.

    Returns: (B, N_samples) for numerical, (B, N_samples) for categorical
    """
    B_num = x_num.shape[0]
    has_num = x_num.shape[1] > 0
    has_cat = x_cat.shape[1] > 0
    N_samples = noise_batch.shape[0] if has_num else mask_rand_batch.shape[0]

    t_tensor = torch.tensor([[t_val]], dtype=torch.float32, device=device)
    sigma_num = diffusion.num_schedule.total_noise(t_tensor)
    sigma_cat = diffusion.cat_schedule.total_noise(t_tensor)

    x_num_repeated = x_num.repeat_interleave(N_samples, dim=0)
    x_cat_repeated = x_cat.repeat_interleave(N_samples, dim=0)

    # Numerical: add Gaussian noise
    if has_num:
        noise_repeated = noise_batch.repeat(B_num, 1)
        x_num_noisy = x_num_repeated + noise_repeated * sigma_num
    else:
        x_num_noisy = x_num_repeated

    # Categorical: apply masking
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
    t_batch = torch.full((B_num * N_samples,), t_val,
                         dtype=torch.float32, device=device)

    with torch.no_grad():
        D_x, raw_logits = diffusion._denoise_fn(
            x_num_noisy, x_cat_input, t_batch, sigma=sigma_batch
        )

    # Numerical loss
    num_losses = None
    if has_num:
        sigma_data_sq = diffusion.edm_params.get("sigma_data", 1.0) ** 2
        weight = (sigma_num ** 2 + sigma_data_sq) / (sigma_num ** 2 * sigma_data_sq)
        num_losses = (weight * (D_x - x_num_repeated) ** 2).mean(dim=1)
        num_losses = num_losses.reshape(B_num, N_samples)

    # Categorical loss
    cat_losses = None
    if has_cat:
        dsigma_cat = diffusion.cat_schedule.rate_noise(t_tensor)
        elbo_weight = -dsigma_cat / torch.expm1(sigma_cat)
        logits = diffusion._subs_parameterization(raw_logits, x_cat_masked)
        log_p_theta = torch.gather(logits, -1, x_cat_repeated[:, :, None]).squeeze(-1)
        cat_losses = (elbo_weight * log_p_theta).mean(dim=1)
        cat_losses = cat_losses.reshape(B_num, N_samples)

    return num_losses, cat_losses


# =========================================================================
# Public API: feature extraction
# =========================================================================

def get_loss_features(prefix, model_num, df_records, device="cuda",
                      t_values=None, noise_num_sample=None,
                      use_categorical_loss=None, noise_seed=0):
    """
    Extract loss features for a set of tabular records.

    Full pipeline: records → preprocess → diffusion loss features.

    Parameters
    ----------
    prefix : str
        Table prefix (e.g., "insta_" or "insta_merged_").
    model_num : int
        Model number (1-indexed).
    df_records : pd.DataFrame
        Records to evaluate.
    device : str
    t_values : list of float
        Continuous time values in [0,1] at which to probe.
    noise_num_sample : int
        Number of noise/mask samples per record per t value.
    use_categorical_loss : bool
        Whether to include categorical loss features.
    noise_seed : int
        Random seed for deterministic noise generation.

    Returns
    -------
    features : np.ndarray
        If use_categorical_loss and both types present:
            shape (N, len(t_values) * noise_num_sample * 2)
        Otherwise:
            shape (N, len(t_values) * noise_num_sample)
    """
    if t_values is None:
        t_values = config.T_VALUES
    if noise_num_sample is None:
        noise_num_sample = config.NOISE_NUM_SAMPLE
    if use_categorical_loss is None:
        use_categorical_loss = config.USE_CATEGORICAL_LOSS

    model_info = load_tabdiff_model(prefix, model_num, device=device)
    diffusion = model_info["diffusion"]
    diffusion.eval()

    x_num, x_cat = encode_records(df_records, model_info, device=device)

    has_num = x_num.shape[1] > 0
    has_cat = x_cat.shape[1] > 0 and use_categorical_loss

    noise_tensor = None
    if has_num:
        noise_tensor = _get_noise_tensor(
            x_num.shape[1], noise_num_sample, device, seed=noise_seed
        )

    mask_rand_tensor = None
    if has_cat:
        mask_rand_tensor = _get_mask_tensor(
            x_cat.shape[1], noise_num_sample, device, seed=noise_seed
        )

    all_num_features = []
    all_cat_features = []

    batch_size = config.FEATURE_EXTRACTION_BATCH_SIZE
    N = x_num.shape[0]

    with torch.no_grad():
        for t_val in t_values:
            t_num_parts = []
            t_cat_parts = []

            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                x_num_batch = x_num[start:end]
                x_cat_batch = x_cat[start:end]

                if has_num and has_cat:
                    num_loss, cat_loss = compute_combined_loss_batch(
                        diffusion, x_num_batch, x_cat_batch,
                        noise_tensor, mask_rand_tensor,
                        t_val, device,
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
