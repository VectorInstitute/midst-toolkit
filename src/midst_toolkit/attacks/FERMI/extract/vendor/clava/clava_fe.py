# feature_extractor.py
"""
Generic feature extraction from ClavaDDPM diffusion models.

Handles loading the target diffusion model and extracting loss features
for any parent-child table relationship.  All dataset-specific parameters
(table names, column names, model checkpoint names) are passed in rather
than hardcoded, making this module reusable across datasets.
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import pickle
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, cast

from midst_models.multi_table_ClavaDDPM.pipeline_modules import pair_clustering_keep_id
from midst_models.multi_table_ClavaDDPM.complex_pipeline import (
    load_configs,
    pipeline_process_data,
)
from midst_models.single_table_TabDDPM.lib import Dataset, TaskType, Transformations
from midst_models.single_table_TabDDPM.lib.data import FastTensorDataLoader

from cunpickle import CustomUnpickler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --- Type Aliases ---
CAT_MISSING_VALUE = "__nan__"
CAT_RARE_VALUE = "__rare__"
Normalization = Literal["standard", "quantile", "minmax"]
NumNanPolicy = Literal["drop-rows", "mean", "zero"]
CatNanPolicy = Literal["most_frequent"]
CatEncoding = Literal["one-hot", "counter"]
YPolicy = Literal["default"]
ArrayDict = Dict[str, np.ndarray]


# --- Module-level caches ---
cluster_info_cache: Dict[str, Any] = {}
_noise_cache: Dict[tuple, torch.Tensor] = {}


def reset_cluster_cache():
    """Reset the cluster info cache (call between phases)."""
    global cluster_info_cache
    cluster_info_cache = {}


def reset_noise_cache():
    """Reset the noise cache."""
    global _noise_cache
    _noise_cache = {}


# =========================================================================
# Helper functions (dataset-agnostic)
# =========================================================================

def build_target(y: ArrayDict, policy: Optional[YPolicy],
                 task_type: TaskType) -> Tuple[ArrayDict, Dict[str, Any]]:
    info: Dict[str, Any] = {"policy": policy}
    if policy is None:
        pass
    elif policy == "default":
        if task_type == TaskType.REGRESSION:
            mean, std = float(y["train"].mean()), float(y["train"].std())
            y = {k: (v - mean) / std for k, v in y.items()}
            info["mean"] = mean
            info["std"] = std
    else:
        raise ValueError(f"Unknown policy: {policy}")
    return y, info


def get_info_from_domain(data_df, domain_dict):
    info = {}
    info["num_col_idx"] = []
    info["cat_col_idx"] = []
    columns = data_df.columns.tolist()
    for i in range(len(columns)):
        if domain_dict[columns[i]]["type"] == "discrete":
            info["cat_col_idx"].append(i)
        else:
            info["num_col_idx"].append(i)
    info["target_col_idx"] = []
    info["task_type"] = "None"
    info["column_names"] = columns
    return info


def get_T_dict():
    return {
        "seed": 0, "normalization": "quantile", "num_nan_policy": None,
        "cat_nan_policy": None, "cat_min_frequency": None,
        "cat_encoding": None, "y_policy": "default",
    }


def get_table_info(df, domain_dict, y_col):
    cat_cols, num_cols = [], []
    for col in df.columns:
        if col in domain_dict and col != y_col:
            if domain_dict[col]["type"] == "discrete":
                cat_cols.append(col)
            else:
                num_cols.append(col)
    return {
        "cat_cols": cat_cols, "num_cols": num_cols, "y_col": y_col,
        "n_classes": 0, "task_type": "multiclass",
    }


def get_model_params(rtdl_params=None):
    return {
        "num_classes": 0,
        "is_y_cond": "none",
        "rtdl_params": rtdl_params if rtdl_params else {
            "d_layers": [512, 1024, 1024, 1024, 1024, 512],
            "dropout": 0.0,
        },
    }


# =========================================================================
# Data loading (generic)
# =========================================================================

def load_multi_table(data_dir, dataset_meta_path=None, verbose=False,
                     train_name=None, trigger_type="individual"):
    """
    Load multi-table data following the ClavaDDPM pipeline format.

    Parameters
    ----------
    data_dir : str
        Path to the model folder (e.g., california_1/).
    dataset_meta_path : str
        Path to the dataset_meta.json defining table relationships.
    train_name : str
        Filename to load for the trigger table (e.g., "data_temp.csv").
    trigger_type : str
        Name of the table being attacked (child table).
    """
    dataset_meta = json.load(open(dataset_meta_path, "r"))
    relation_order = dataset_meta["relation_order"]
    tables = {}

    is_challenge_file = os.path.exists(os.path.join(data_dir, train_name))

    for table, meta in dataset_meta["tables"].items():
        if table == trigger_type and is_challenge_file:
            train_df = pd.read_csv(os.path.join(data_dir, train_name))
        else:
            csv_path = os.path.join(data_dir, f"{table}.csv")
            if not os.path.exists(csv_path):
                raise FileNotFoundError(
                    f"Table CSV not found: {csv_path}. "
                    f"Make sure all tables defined in dataset_meta.json "
                    f"have corresponding CSV files."
                )
            train_df = pd.read_csv(csv_path)

        tables[table] = {
            "df": train_df,
            "domain": json.load(
                open(os.path.join(data_dir, f"{table}_domain.json"))
            ),
            "children": meta["children"],
            "parents": meta["parents"],
        }
        tables[table]["original_cols"] = list(tables[table]["df"].columns)
        tables[table]["original_df"] = tables[table]["df"].copy()

        id_cols = [col for col in tables[table]["df"].columns if "_id" in col]
        df_no_id = tables[table]["df"].drop(columns=id_cols)

        info = get_info_from_domain(df_no_id, tables[table]["domain"])
        data, info = pipeline_process_data(
            name=table, data_df=df_no_id, info=info,
            ratio=1, save=False, verbose=verbose,
        )
        tables[table]["info"] = info

    return tables, relation_order, dataset_meta


def clava_clustering_force_load(tables, relation_order, save_dir, configs):
    """Load cluster checkpoint and apply cluster labels."""
    all_group_lengths_prob_dicts = {}
    cluster_ckpt_path = os.path.join(save_dir, "cluster_ckpt.pkl")

    if os.path.exists(cluster_ckpt_path):
        with open(cluster_ckpt_path, "rb") as f:
            cluster_ckpt = pickle.load(f)
        tables = cluster_ckpt["tables"]
        all_group_lengths_prob_dicts = cluster_ckpt["all_group_lengths_prob_dicts"]
    else:
        raise FileNotFoundError(
            f"Clustering checkpoint not found at: {cluster_ckpt_path}"
        )

    for parent, child in relation_order:
        if parent is None:
            tables[child]["df"]["placeholder"] = list(
                range(len(tables[child]["df"]))
            )

    return tables, all_group_lengths_prob_dicts


# =========================================================================
# Dataset / DataLoader construction
# =========================================================================

def transform_dataset(dataset: Dataset, transformations: Transformations,
                      cache_dir: Optional[str], transform_cols_num: int = 0,
                      num_transform=None) -> Dataset:
    cat_transform = None
    X_num = dataset.X_num
    X_num = {k: num_transform.transform(v) for k, v in X_num.items()}

    if dataset.X_cat is None:
        X_cat = None
    else:
        if cat_transform is None:
            pass
        else:
            X_cat = {
                k: cat_transform.transform(v).astype("float32")
                for k, v in X_cat.items()
            }
            X_num = (
                X_cat if X_num is None
                else {x: np.hstack([X_num[x], X_cat[x]]) for x in X_num}
            )
            X_cat = None

    y, y_info = build_target(dataset.y, transformations.y_policy, dataset.task_type)
    dataset = replace(dataset, X_num=X_num, X_cat=X_cat, y=y, y_info=y_info)
    dataset.num_transform = num_transform
    dataset.cat_transform = cat_transform
    return dataset


def make_dataset_from_df(df, T, is_y_cond, df_info=None, std=0,
                         label_encoders=None, num_transform=None):
    X_cat = {} if df_info["cat_cols"] else None
    X_num = {} if df_info["num_cols"] else None
    y = {}

    num_cols_with_y = df_info["num_cols"][:]
    if is_y_cond == "concat":
        num_cols_with_y = [df_info["y_col"]] + num_cols_with_y

    if num_cols_with_y:
        num_data = df[num_cols_with_y].copy()
        nan_count = num_data.isna().sum().sum()
        if nan_count > 0:
            print(f"[make_dataset_from_df] NaN values detected in numeric columns ({nan_count} total). Filling with 0.")
            num_data = num_data.fillna(0)
        X_num["train"] = num_data.values.astype(np.float32)

    y["train"] = df[df_info["y_col"]].values.astype(np.float32)

    if X_cat is not None:
        X_cat["train"] = df[df_info["cat_cols"]].to_numpy(dtype=np.str_)

    if X_cat is not None and len(df_info["cat_cols"]) > 0:
        X_cat_all = X_cat["train"]  # string array from .to_numpy(dtype=np.str_)
        X_cat_converted = []
        for col_index in range(X_cat_all.shape[1]):
            if label_encoders is None:
                raise ValueError("Label encoders must be loaded from checkpoint")

            encoder = label_encoders[col_index]
            col_values = X_cat_all[:, col_index]

            # Match the string format used by this encoder's classes.
            # Some models were trained with float-like strings ('2.0')
            # while others used int-like strings ('2').  Detect which
            # format the encoder expects and convert accordingly.
            sample_class = encoder.classes_[0]
            if '.' in sample_class:
                # Encoder expects float-formatted strings like '2.0'
                col_values = np.array([str(float(v)) for v in col_values])
            else:
                # Encoder expects integer-formatted strings like '2'
                col_values = np.array([str(int(float(v))) for v in col_values])

            # Handle unseen labels (e.g. challenge records with product IDs
            # not present in the training split) WITHOUT mutating the original
            # encoder — which is shared/cached across dataset runs.
            known_classes = set(encoder.classes_)
            unseen = sorted(set(v for v in col_values if v not in known_classes))
            if unseen:
                import copy
                encoder = copy.copy(encoder)  # shallow copy — does not affect the cached original
                encoder.classes_ = np.concatenate(
                    [encoder.classes_, np.array(unseen)]
                )

            X_cat_converted.append(
                encoder.transform(col_values).astype(float)
            )
        X_cat_converted = np.vstack(X_cat_converted).T
        X_cat["train"] = X_cat_converted

        if X_num:
            X_num["train"] = np.concatenate(
                (X_num["train"], X_cat["train"]), axis=1
            )
        else:
            X_num = X_cat
            X_cat = None

    D = Dataset(
        X_num, None, y, y_info={},
        task_type=TaskType(df_info["task_type"]),
        n_classes=df_info["n_classes"],
    )
    D1 = transform_dataset(D, T, None, num_transform=num_transform)
    return D1


def prepare_fast_dataloader(D: Dataset, split: str, batch_size: int,
                            y_type: str = "float"):
    X = torch.from_numpy(D.X_num[split]).float()
    y = torch.from_numpy(D.y[split]).float()
    dataloader = FastTensorDataLoader(X, y, batch_size=batch_size, shuffle=False)
    while True:
        yield from dataloader


# =========================================================================
# Noise generation (deterministic, cached)
# =========================================================================

def _get_noise_tensor(noise_dim: int, num_samples: int, device, seed: int = 0):
    """
    Generate (or retrieve from cache) a deterministic noise tensor.

    The noise tensor is generated once per (dim, num_samples, seed) combination
    to ensure consistency across calls.
    """
    cache_key = (noise_dim, num_samples, seed)
    if cache_key not in _noise_cache:
        rng = np.random.RandomState(seed)
        noise_list = [
            rng.normal(size=noise_dim).tolist() for _ in range(num_samples)
        ]
        _noise_cache[cache_key] = torch.tensor(noise_list, dtype=torch.float32)
    return _noise_cache[cache_key].to(device)


# =========================================================================
# Core: model + data loading (generic)
# =========================================================================

def load_model_and_data(model_dir, data_filename, dataset_meta_path,
                        parent_name, child_name, child_id_column,
                        phase, batch_size):
    """
    Load a ClavaDDPM diffusion model and prepare a data loader.

    This is the generic version that works for any parent-child table pair.

    Parameters
    ----------
    model_dir : str
        Path to the model folder (e.g., .../california_1).
    data_filename : str
        CSV file to load for the child table (e.g., "data_temp.csv").
    dataset_meta_path : str
        Path to dataset_meta.json.
    parent_name : str
        Parent table name (e.g., "household") or "None" for root tables.
    child_name : str
        Child table name (e.g., "individual").
    child_id_column : str
        Primary ID column of the child table (e.g., "individual_id").
    phase : str
        Training phase ("src_train", "train", "dev", "final").
    batch_size : int
        Batch size for the data loader.

    Returns
    -------
    data_loader : generator
        Infinite data loader yielding (X, y) batches.
    diffusion : nn.Module
        The loaded diffusion model (on GPU).
    """
    global cluster_info_cache

    tables, relation_order, _ = load_multi_table(
        model_dir, dataset_meta_path=dataset_meta_path,
        train_name=data_filename, trigger_type=child_name,
    )

    num_rows = len(tables[child_name]["df"])
    cluster_col_name = f"{parent_name}_{child_name}_cluster"

    # --- Cluster label assignment ---
    cache_key = f"{parent_name}_{child_name}"
    if cache_key not in cluster_info_cache:
        tables_new, _ = clava_clustering_force_load(
            tables, relation_order, model_dir, configs=None
        )

        if parent_name == "None" or parent_name is None:
            # Root table: cluster is a sequential placeholder
            cluster_info_cache[cache_key] = {
                "type": "placeholder",
                "length": len(tables_new[child_name]["df"]),
            }
        elif cluster_col_name in tables_new[child_name]["df"].columns:
            cluster_info_cache[cache_key] = {
                "type": "positional",
                "values": tables_new[child_name]["df"][cluster_col_name]
                          .head(2000).values,
            }
        else:
            # Fallback: sequential placeholder
            cluster_info_cache[cache_key] = {
                "type": "placeholder",
                "length": len(tables_new[child_name]["df"]),
            }

    cluster_info = cluster_info_cache[cache_key]

    if cluster_info["type"] == "placeholder":
        tables[child_name]["df"][cluster_col_name] = list(range(num_rows))
    elif cluster_info["type"] == "positional":
        cached_values = cluster_info["values"]
        tables[child_name]["df"][cluster_col_name] = cached_values[:num_rows].tolist()


    # --- Load model checkpoint ---
    model_ckpt_path = os.path.join(
        model_dir,
        f"workspace/train_1/models/{parent_name}_{child_name}_ckpt.pkl",
    )
    if not os.path.exists(model_ckpt_path):
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_ckpt_path}"
        )

    with open(model_ckpt_path, "rb") as f:
        input_models = CustomUnpickler(f, device=DEVICE).load()

    # --- Prepare dataset ---
    df_with_cluster = tables[child_name]["df"]
    id_cols = [col for col in df_with_cluster.columns if "_id" in col]
    df_without_id = df_with_cluster.drop(columns=id_cols)
    child_domain_dict = tables[child_name]["domain"]

    y_col = cluster_col_name
    child_info = get_table_info(df_without_id, child_domain_dict, y_col)
    child_model_params = get_model_params()
    child_T_dict = get_T_dict()

    diffusion = input_models["diffusion"].to(DEVICE)
    label_encoders = input_models["label_encoders"]

    if phase in ("src_train", "train"):
        num_transform = input_models["dataset"].num_transform
    elif phase in ("dev", "final"):
        num_transform = input_models["inverse_transform"].__self__
    else:
        raise ValueError(f"Unknown Phase: {phase}")

    T = Transformations(**child_T_dict)
    dataset = make_dataset_from_df(
        df_without_id, T,
        is_y_cond=child_model_params["is_y_cond"],
        df_info=child_info, std=0,
        label_encoders=label_encoders,
        num_transform=num_transform,
    )

    data_loader = prepare_fast_dataloader(
        dataset, split="train", batch_size=batch_size
    )
    return data_loader, diffusion


# =========================================================================
# Core: loss computation
# =========================================================================

def calculate_loss_batch(diffusion, x_num, x_cat, out_dict,
                         noise_batch, t_value, addt_value):
    """
    Calculate the diffusion loss for a batch of data against a batch of noises.
    """
    device = x_num.device
    num_noises = noise_batch.shape[0]
    batch_size = x_num.shape[0]

    x_num_repeated = x_num.repeat_interleave(num_noises, dim=0)
    x_cat_repeated = x_cat.repeat_interleave(num_noises, dim=0)
    noise_batch_repeated = noise_batch.repeat(batch_size, 1)
    out_dict_repeated = {
        k: v.repeat_interleave(num_noises, dim=0) for k, v in out_dict.items()
    }

    b = x_num_repeated.shape[0]
    t = (torch.ones(b, dtype=torch.long) * t_value).to(device)
    additional_t = (torch.ones(b, dtype=torch.long) * addt_value).to(device)

    x_num_t = diffusion.gaussian_q_sample(
        x_num_repeated, t + additional_t, noise=noise_batch_repeated
    )
    predicted_noise = diffusion._denoise_fn(x_num_t, t, **out_dict_repeated)
    current_loss = diffusion._gaussian_loss(
        predicted_noise, noise_batch_repeated,
        noise_batch_repeated, t, noise_batch_repeated,
    )

    loss_reshaped = current_loss.reshape(batch_size, num_noises)
    return loss_reshaped


# =========================================================================
# Public API: feature extraction
# =========================================================================

def get_loss_features(model_dir, data_filename, dataset_meta_path,
                      parent_name, child_name, child_id_column,
                      phase, batch_size, t_values, add_t_values,
                      noise_num_sample, noise_seed=0):
    """
    Extract loss features from a ClavaDDPM diffusion model.

    The noise dimension is automatically determined from the loaded model,
    ensuring compatibility with any dataset.

    Parameters
    ----------
    model_dir : str
        Path to the model folder.
    data_filename : str
        CSV filename for the child (trigger) table.
    dataset_meta_path : str
        Path to dataset_meta.json.
    parent_name : str
        Parent table name or "None".
    child_name : str
        Child (trigger) table name.
    child_id_column : str
        Primary ID column of the child table.
    phase : str
        Training phase.
    batch_size : int
        Batch size.
    t_values : list
        Timestep values.
    add_t_values : list
        Additional timestep values.
    noise_num_sample : int
        Number of noise samples per record.
    noise_seed : int
        Random seed for noise generation (ensures reproducibility).

    Returns
    -------
    features : np.ndarray
        Loss features with shape (batch_size, len(t_values)*len(add_t_values)*noise_num_sample).
    """
    device = torch.device(DEVICE)

    data_loader, diffusion = load_model_and_data(
        model_dir, data_filename, dataset_meta_path,
        parent_name, child_name, child_id_column,
        phase, batch_size,
    )

    x, out_dict_y = next(data_loader)
    out_dict = {"y": out_dict_y}

    x = x.to(device)
    for k in out_dict:
        out_dict[k] = out_dict[k].long().to(device)

    x_num = x[:, :diffusion.num_numerical_features]
    x_cat = x[:, diffusion.num_numerical_features:]

    # Auto-detect noise dimension from the model
    noise_dim = x_num.shape[1]
    noise_tensor = _get_noise_tensor(
        noise_dim, noise_num_sample, device, seed=noise_seed
    )

    all_loss_features = []

    with torch.no_grad():
        for t_val in t_values:
            for add_t_val in add_t_values:
                loss_batch = calculate_loss_batch(
                    diffusion, x_num, x_cat, out_dict,
                    noise_tensor, t_val, add_t_val,
                )
                all_loss_features.append(loss_batch)

    final_features = torch.cat(all_loss_features, dim=1)
    return final_features.detach().cpu().numpy()
