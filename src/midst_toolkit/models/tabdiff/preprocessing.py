"""Turn a raw table and an Info record into the arrays TabDiff trains on."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def get_column_name_mapping(
    data_df: pd.DataFrame,
    num_col_idx: list[int],
    cat_col_idx: list[int],
    target_col_idx: list[int],
    column_names: list[str] | None = None,
) -> tuple[dict[int, int], dict[int, int], dict[int, str]]:
    """Map original column positions to numerical, categorical, then target order."""
    if not column_names:
        column_names = np.array(data_df.columns.tolist())

    idx_mapping: dict[int, int] = {}

    curr_num_idx = 0
    curr_cat_idx = len(num_col_idx)
    curr_target_idx = curr_cat_idx + len(cat_col_idx)

    for idx in range(len(column_names)):
        if idx in num_col_idx:
            idx_mapping[int(idx)] = curr_num_idx
            curr_num_idx += 1
        elif idx in cat_col_idx:
            idx_mapping[int(idx)] = curr_cat_idx
            curr_cat_idx += 1
        else:
            idx_mapping[int(idx)] = curr_target_idx
            curr_target_idx += 1

    inverse_idx_mapping = {int(value): key for key, value in idx_mapping.items()}

    idx_name_mapping = {int(i): column_names[i] for i in range(len(column_names))}

    return idx_mapping, inverse_idx_mapping, idx_name_mapping


def train_val_test_split(
    data_df: pd.DataFrame,
    cat_columns: list[str],
    num_train: int = 0,
    num_test: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Split rows 90/10, advancing the seed until every category appears in train."""
    total_num = data_df.shape[0]
    idx = np.arange(total_num)

    seed = 1234

    while True:
        np.random.seed(seed)
        np.random.shuffle(idx)

        train_idx = idx[:num_train]
        test_idx = idx[-num_test:]

        train_df = data_df.loc[train_idx]
        test_df = data_df.loc[test_idx]

        flag = 0
        for column in cat_columns:
            if len(set(train_df[column])) != len(set(data_df[column])):
                flag = 1
                break

        if flag == 0:
            break
        seed += 1

    return train_df, test_df, seed


def _under_root(root: Path, path: str | None) -> str | None:
    """Resolve a path from the Info record against ``root`` when it is relative."""
    if not path:
        return path
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str(root / candidate)


def process_data(name: str, info_path: Path, data_dir: Path) -> None:  # noqa: PLR0912, PLR0915
    """Read ``info_path/<name>.json`` and write processed arrays under ``data_dir``.

    A relative ``info_path`` is interpreted from the caller's current working directory.
    Relative ``data_path``, ``test_path``, and ``val_path`` entries in the Info record
    are interpreted from ``data_dir``. A supplied ``val_path`` requires a non-empty
    ``test_path``. When automatic splitting is allowed and ``test_path`` is absent,
    a supplied ``val_path`` results in an empty validation split.
    Outputs go under ``data_dir/data/<name>`` and ``data_dir/synthetic/<name>``.

    Args:
        name: Dataset name. Selects ``<name>.json`` and the output directory.
        info_path: Directory containing ``<name>.json``.
        data_dir: Root for relative input paths and for ``data/`` and ``synthetic/`` outputs.
    """
    # Competition/MIDST diabetes fixtures use encoded train/test CSVs as raw inputs (no clinical re-prep).
    # Upstream CDTD clinical Info renamed to diabetes_cdtd_legacy.json to avoid name collision.
    # No TabDiff *_dcr 50/50 resplit path: DCR is computed via the MIDST evaluation toolkit.

    info_path = Path(info_path)
    data_dir = Path(data_dir)
    with open(info_path / f"{name}.json") as file:
        info = json.load(file)

    data_path = _under_root(data_dir, info["data_path"])
    if info["file_type"] == "csv":
        data_df = pd.read_csv(data_path, header=info["header"])
    elif info["file_type"] == "xls":
        data_df = pd.read_excel(data_path, sheet_name="Data", header=1)
        data_df = data_df.drop("ID", axis=1)
    else:
        raise ValueError(f"Unsupported file_type: {info['file_type']}")

    num_data = data_df.shape[0]

    column_names = info["column_names"] if info["column_names"] else data_df.columns.tolist()

    num_col_idx = info["num_col_idx"]
    cat_col_idx = info["cat_col_idx"]
    target_col_idx = info["target_col_idx"]

    num_columns = [column_names[i] for i in num_col_idx]
    cat_columns = [column_names[i] for i in cat_col_idx]
    target_columns = [column_names[i] for i in target_col_idx]

    idx_mapping, inverse_idx_mapping, idx_name_mapping = get_column_name_mapping(
        data_df, num_col_idx, cat_col_idx, target_col_idx, column_names
    )

    has_val = bool(info["val_path"])
    val_df = pd.DataFrame(columns=data_df.columns).astype(data_df.dtypes)
    if info.get("require_supplied_splits") and not info.get("test_path"):
        raise ValueError(
            "info.require_supplied_splits=True requires a non-empty test_path "
            "so train and held-out membership stay separate (no silent resplit)."
        )
    if info["test_path"]:
        test_path = _under_root(data_dir, info["test_path"])
        test_df = pd.read_csv(test_path, header=info["header"])

        if has_val:
            val_path = _under_root(data_dir, info["val_path"])
            val_df = pd.read_csv(val_path, header=info["header"])

        train_df = data_df
    else:
        num_train = int(num_data * 0.9)
        num_test = num_data - num_train
        train_df, test_df, _seed = train_val_test_split(data_df, cat_columns, num_train, num_test)

    complete_df = pd.concat([train_df, test_df, val_df], axis=0)
    name_idx_mapping = {val: key for key, val in idx_name_mapping.items()}
    int_columns = []
    int_col_idx = []
    int_col_idx_wrt_num = []
    for i, col_idx in enumerate(num_col_idx):
        col = column_names[col_idx]
        col_data = complete_df.iloc[:, col_idx]
        is_int = (col_data % 1 == 0).all()
        if is_int:
            int_columns.append(col)
            int_col_idx.append(name_idx_mapping[col])
            int_col_idx_wrt_num.append(i)
    info["int_col_idx"] = int_col_idx
    info["int_columns"] = int_columns
    info["int_col_idx_wrt_num"] = int_col_idx_wrt_num

    train_df.columns = range(len(train_df.columns))
    test_df.columns = range(len(test_df.columns))
    val_df.columns = range(len(val_df.columns))

    print(name, train_df.shape, val_df.shape, test_df.shape, data_df.shape)

    col_info: dict = {}

    for col_idx in num_col_idx:
        col_info[col_idx] = {}
        col_info["type"] = "numerical"
        col_info["max"] = float(train_df[col_idx].max())
        col_info["min"] = float(train_df[col_idx].min())

    for col_idx in cat_col_idx:
        col_info[col_idx] = {}
        col_info["type"] = "categorical"
        col_info["categorizes"] = list(set(train_df[col_idx]))

    for col_idx in target_col_idx:
        if info["task_type"] == "regression":
            col_info[col_idx] = {}
            col_info["type"] = "numerical"
            col_info["max"] = float(train_df[col_idx].max())
            col_info["min"] = float(train_df[col_idx].min())
        else:
            col_info[col_idx] = {}
            col_info["type"] = "categorical"
            col_info["categorizes"] = list(set(train_df[col_idx]))

    info["column_info"] = col_info

    train_df.rename(columns=idx_name_mapping, inplace=True)
    test_df.rename(columns=idx_name_mapping, inplace=True)
    val_df.rename(columns=idx_name_mapping, inplace=True)

    for col in num_columns:
        train_df.loc[train_df[col] == "?", col] = np.nan
    for col in cat_columns:
        # pandas 3 rejects assigning 'nan' into non-string categorical columns
        if pd.api.types.is_string_dtype(train_df[col]) or pd.api.types.is_object_dtype(train_df[col]):
            train_df.loc[train_df[col] == "?", col] = "nan"
    for col in num_columns:
        test_df.loc[test_df[col] == "?", col] = np.nan
    for col in cat_columns:
        if pd.api.types.is_string_dtype(test_df[col]) or pd.api.types.is_object_dtype(test_df[col]):
            test_df.loc[test_df[col] == "?", col] = "nan"
    for col in num_columns:
        val_df.loc[val_df[col] == "?", col] = np.nan
    for col in cat_columns:
        if pd.api.types.is_string_dtype(val_df[col]) or pd.api.types.is_object_dtype(val_df[col]):
            val_df.loc[val_df[col] == "?", col] = "nan"

    x_num_train = train_df[num_columns].to_numpy().astype(np.float32)
    x_cat_train = train_df[cat_columns].to_numpy()
    y_train = train_df[target_columns].to_numpy()

    x_num_test = test_df[num_columns].to_numpy().astype(np.float32)
    x_cat_test = test_df[cat_columns].to_numpy()
    y_test = test_df[target_columns].to_numpy()

    x_num_val = val_df[num_columns].to_numpy().astype(np.float32)
    x_cat_val = val_df[cat_columns].to_numpy()
    y_val = val_df[target_columns].to_numpy()

    save_dir = data_dir / "data" / name
    np.save(save_dir / "X_num_train.npy", x_num_train)
    np.save(save_dir / "X_cat_train.npy", x_cat_train)
    np.save(save_dir / "y_train.npy", y_train)

    np.save(save_dir / "X_num_test.npy", x_num_test)
    np.save(save_dir / "X_cat_test.npy", x_cat_test)
    np.save(save_dir / "y_test.npy", y_test)

    if has_val:
        np.save(save_dir / "X_num_val.npy", x_num_val)
        np.save(save_dir / "X_cat_val.npy", x_cat_val)
        np.save(save_dir / "y_val.npy", y_val)

    train_df[num_columns] = train_df[num_columns].astype(np.float32)
    test_df[num_columns] = test_df[num_columns].astype(np.float32)
    val_df[num_columns] = val_df[num_columns].astype(np.float32)

    train_df.to_csv(save_dir / "train.csv", index=False)
    test_df.to_csv(save_dir / "test.csv", index=False)
    if has_val:
        val_df.to_csv(save_dir / "val.csv", index=False)

    synthetic_dir = data_dir / "synthetic" / name
    if not os.path.exists(synthetic_dir):
        os.makedirs(synthetic_dir)

    train_df.to_csv(synthetic_dir / "real.csv", index=False)
    test_df.to_csv(synthetic_dir / "test.csv", index=False)

    if has_val:
        val_df.to_csv(synthetic_dir / "val.csv", index=False)

    print("Numerical", x_num_train.shape)
    print("Categorical", x_cat_train.shape)

    info["column_names"] = column_names
    info["train_num"] = train_df.shape[0]
    info["test_num"] = test_df.shape[0]
    info["val_num"] = val_df.shape[0]

    info["idx_mapping"] = idx_mapping
    info["inverse_idx_mapping"] = inverse_idx_mapping
    info["idx_name_mapping"] = idx_name_mapping

    metadata: dict = {"columns": {}}
    task_type = info["task_type"]
    num_col_idx = info["num_col_idx"]
    cat_col_idx = info["cat_col_idx"]
    target_col_idx = info["target_col_idx"]

    for i in num_col_idx:
        metadata["columns"][i] = {}
        metadata["columns"][i]["sdtype"] = "numerical"
        metadata["columns"][i]["computer_representation"] = "Float"

    for i in cat_col_idx:
        metadata["columns"][i] = {}
        metadata["columns"][i]["sdtype"] = "categorical"

    if task_type == "regression":
        for i in target_col_idx:
            metadata["columns"][i] = {}
            metadata["columns"][i]["sdtype"] = "numerical"
            metadata["columns"][i]["computer_representation"] = "Float"
    else:
        for i in target_col_idx:
            metadata["columns"][i] = {}
            metadata["columns"][i]["sdtype"] = "categorical"

    info["metadata"] = metadata

    with open(save_dir / "info.json", "w") as file:
        json.dump(info, file, indent=4)

    print(f"Processing and Saving {name} Successfully!")

    print(name)
    print("Total", info["train_num"] + info["test_num"])
    print("Train", info["train_num"])
    print("Val", info["val_num"])
    print("Test", info["test_num"])
    if info["task_type"] == "regression":
        num = len(info["num_col_idx"] + info["target_col_idx"])
        cat = len(info["cat_col_idx"])
    else:
        cat = len(info["cat_col_idx"] + info["target_col_idx"])
        num = len(info["num_col_idx"])
    print("Num", num)
    print("Int", len(info["int_col_idx"]))
    print("Cat", cat)
