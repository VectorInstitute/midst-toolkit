"""TabDiff training tables and the transforms that map them to model inputs."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from dataclasses import astuple, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import sklearn.preprocessing
import torch
from category_encoders import LeaveOneOutEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from torch.utils.data import Dataset as TorchDataset


ArrayDict = dict[str, np.ndarray]

CAT_MISSING_VALUE = "nan"
CAT_RARE_VALUE = "__rare__"
Normalization = Literal["standard", "quantile", "minmax"]
NumNanPolicy = Literal["drop-rows", "mean"]
CatNanPolicy = Literal["most_frequent"]
CatEncoding = Literal["one-hot", "counter"]
YPolicy = Literal["default"]
DEQUANT_DIST = Literal["uniform", "beta", "round", "none"]


class TaskType(Enum):
    """Task recorded on a processed table."""

    BINCLASS = "binclass"
    MULTICLASS = "multiclass"
    REGRESSION = "regression"


def load_json(path: Path | str, **kwargs: Any) -> Any:
    """Read a JSON file."""
    return json.loads(Path(path).read_text(), **kwargs)


def get_categories(x_train_cat: np.ndarray | None) -> list[int] | None:
    """Count distinct values in each categorical column."""
    return None if x_train_cat is None else [len(set(x_train_cat[:, i])) for i in range(x_train_cat.shape[1])]


def _raise_unknown(unknown_what: str, unknown_value: Any) -> None:
    raise ValueError(f"Unknown {unknown_what}: {unknown_value}")


def _load_pickle(path: Path | str) -> Any:
    return pickle.loads(Path(path).read_bytes())


def _dump_pickle(value: Any, path: Path | str) -> None:
    Path(path).write_bytes(pickle.dumps(value))


@dataclass(frozen=False)
class Dataset:
    """Numerical, categorical, and target arrays for one processed table."""

    X_num: ArrayDict | None
    X_cat: ArrayDict | None
    y: ArrayDict
    int_col_idx_wrt_num: list
    y_info: dict[str, Any]
    task_type: TaskType
    n_classes: int | None

    @property
    def is_binclass(self) -> bool:
        """Whether the target is binary classification."""
        return self.task_type == TaskType.BINCLASS

    @property
    def is_multiclass(self) -> bool:
        """Whether the target is multiclass classification."""
        return self.task_type == TaskType.MULTICLASS

    @property
    def is_regression(self) -> bool:
        """Whether the target is regression."""
        return self.task_type == TaskType.REGRESSION


def change_val(dataset: Dataset, val_size: float = 0.2) -> Dataset:
    """Resplit train and val before transformations. Requires a ``val`` split."""
    y = np.concatenate([dataset.y["train"], dataset.y["val"]], axis=0)

    ixs = np.arange(y.shape[0])
    if dataset.is_regression:
        train_ixs, val_ixs = train_test_split(ixs, test_size=val_size, random_state=777)
    else:
        train_ixs, val_ixs = train_test_split(ixs, test_size=val_size, random_state=777, stratify=y)

    dataset.y["train"] = y[train_ixs]
    dataset.y["val"] = y[val_ixs]

    if dataset.X_num is not None:
        x_num = np.concatenate([dataset.X_num["train"], dataset.X_num["val"]], axis=0)
        dataset.X_num["train"] = x_num[train_ixs]
        dataset.X_num["val"] = x_num[val_ixs]

    if dataset.X_cat is not None:
        x_cat = np.concatenate([dataset.X_cat["train"], dataset.X_cat["val"]], axis=0)
        dataset.X_cat["train"] = x_cat[train_ixs]
        dataset.X_cat["val"] = x_cat[val_ixs]

    return dataset


def num_process_nans(dataset: Dataset, policy: NumNanPolicy | None) -> Dataset:
    """Apply the numerical NaN policy. Mean imputation is fit on the train split."""
    assert dataset.X_num is not None
    nan_masks = {key: np.isnan(value) for key, value in dataset.X_num.items()}
    if not any(mask.any() for mask in nan_masks.values()):
        print("No NaNs in numerical features, skipping")
        return dataset

    assert policy is not None
    if policy == "drop-rows":
        valid_masks = {key: ~value.any(1) for key, value in nan_masks.items()}
        assert valid_masks["test"].all(), "Cannot drop test rows, since this will affect the final metrics."
        new_data = {}
        for data_name in ["X_num", "X_cat", "y"]:
            data_dict = getattr(dataset, data_name)
            if data_dict is not None:
                new_data[data_name] = {key: value[valid_masks[key]] for key, value in data_dict.items()}
        dataset = replace(dataset, **new_data)
    elif policy == "mean":
        new_values = np.nanmean(dataset.X_num["train"], axis=0)
        x_num = deepcopy(dataset.X_num)
        for key, value in x_num.items():
            num_nan_indices = np.where(nan_masks[key])
            value[num_nan_indices] = np.take(new_values, num_nan_indices[1])
        dataset = replace(dataset, X_num=x_num)
    else:
        _raise_unknown("policy", policy)
    return dataset


def normalize(
    x: ArrayDict,
    normalization: Normalization,
    seed: int | None,
    return_normalizer: bool = False,
) -> ArrayDict | tuple[ArrayDict, Any]:
    """Fit a normalizer on the train split and transform every split."""
    x_train = x["train"]
    if normalization == "standard":
        normalizer = sklearn.preprocessing.StandardScaler()
    elif normalization == "minmax":
        normalizer = sklearn.preprocessing.MinMaxScaler()
    elif normalization == "quantile":
        normalizer = sklearn.preprocessing.QuantileTransformer(
            output_distribution="normal",
            n_quantiles=max(min(x["train"].shape[0] // 30, 1000), 10),
            subsample=int(1e9),
            random_state=seed,
        )
    else:
        _raise_unknown("normalization", normalization)
        return x

    normalizer.fit(x_train)
    transformed = {key: normalizer.transform(value) for key, value in x.items()}
    if return_normalizer:
        return transformed, normalizer
    return transformed


class dequantizer:  # noqa: N801
    """Add or remove integer dequantization noise. ``none`` and ``round`` leave values unchanged on transform."""

    def __init__(
        self,
        dequant_dist: DEQUANT_DIST,
        int_col_idx_wrt_num: list,
        int_dequant_factor: float,
    ) -> None:
        """Store the integer columns and the noise distribution applied to them."""
        self.dequant_dist = dequant_dist
        self.int_col_idx_wrt_num = int_col_idx_wrt_num
        self.int_dequant_factor = int_dequant_factor

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Add dequantization noise to the integer columns."""
        x_int = x[:, self.int_col_idx_wrt_num]
        if self.dequant_dist == "uniform":
            x[:, self.int_col_idx_wrt_num] = x_int + np.random.uniform(size=x_int.shape) * self.int_dequant_factor
        elif self.dequant_dist == "beta":
            x[:, self.int_col_idx_wrt_num] = (
                x_int + np.random.beta(self.int_dequant_factor, self.int_dequant_factor, size=x_int.shape) - 0.5
            )
        elif self.dequant_dist in ["round", "none"]:
            pass
        return x

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Map dequantized integer columns back to discrete values."""
        x_int = x[:, self.int_col_idx_wrt_num]
        if self.dequant_dist == "uniform":
            x[:, self.int_col_idx_wrt_num] = np.floor(x_int)
        elif self.dequant_dist in {"beta", "round"}:
            x[:, self.int_col_idx_wrt_num] = np.rint(x_int)
        elif self.dequant_dist == "none":
            pass
        return x


def cat_process_nans(x: ArrayDict, policy: CatNanPolicy | None) -> ArrayDict:
    """Impute the categorical missing token, or leave the columns unchanged when there are none."""
    nan_masks = {key: value == CAT_MISSING_VALUE for key, value in x.items()}
    if any(mask.any() for mask in nan_masks.values()):
        if policy is None:
            x_new = x
        elif policy == "most_frequent":
            imputer = SimpleImputer(missing_values=CAT_MISSING_VALUE, strategy=policy)
            imputer.fit(x["train"])
            x_new = {key: imputer.transform(value) for key, value in x.items()}
        else:
            _raise_unknown("categorical NaN policy", policy)
            x_new = x
    else:
        assert policy is None
        x_new = x
    return x_new


def cat_drop_rare(x: ArrayDict, min_frequency: float) -> ArrayDict:
    """Replace categories rarer than ``min_frequency`` on the train split."""
    assert 0.0 < min_frequency < 1.0
    min_count = round(len(x["train"]) * min_frequency)
    x_new: dict[str, list] = {part: [] for part in x}
    for column_idx in range(x["train"].shape[1]):
        counter = Counter(x["train"][:, column_idx].tolist())
        popular_categories = {key for key, count in counter.items() if count >= min_count}
        for part, columns in x_new.items():
            columns.append(
                [
                    (value if value in popular_categories else CAT_RARE_VALUE)
                    for value in x[part][:, column_idx].tolist()
                ]
            )
    return {key: np.array(value).T for key, value in x_new.items()}


def load_label_encoders_pickle(
    label_encoders_path: str,
    categorical_column_names: list[str],
) -> dict[str, Any]:
    """Load a prefitted ``dict[column_name, LabelEncoder]`` pickle. Keys must match column names."""
    path = Path(label_encoders_path)
    if not path.exists():
        raise FileNotFoundError(f"label_encoders_path does not exist: {path}")
    with path.open("rb") as handle:
        encoders = pickle.load(handle)
    if not isinstance(encoders, dict):
        raise ValueError(f"label_encoders_path must unpickle to a dict, got {type(encoders)}")
    missing = [name for name in categorical_column_names if name not in encoders]
    if missing:
        raise ValueError(
            f"label_encoders_path is missing encoders for columns: {missing}. Available keys: {sorted(encoders)}"
        )
    return {name: encoders[name] for name in categorical_column_names}


def apply_prefitted_label_encoders(
    x: ArrayDict,
    label_encoders: dict[str, Any],
    categorical_column_names: list[str],
) -> ArrayDict:
    """Apply prefitted LabelEncoders column-wise via ``transform`` (no refit)."""
    out: ArrayDict = {}
    for split, values in x.items():
        arr = np.asarray(values)
        if arr.size == 0:
            out[split] = np.zeros((arr.shape[0], len(categorical_column_names)), dtype=np.int64)
            continue
        cols = []
        for column_idx, name in enumerate(categorical_column_names):
            encoder = label_encoders[name]
            coded = encoder.transform(arr[:, column_idx]).astype(np.int64)
            cols.append(coded)
        out[split] = np.stack(cols, axis=1)
    return out


def cat_encode(
    x: ArrayDict,
    encoding: CatEncoding | None,
    y_train: np.ndarray | None,
    seed: int | None,
    return_encoder: bool = False,
) -> tuple[ArrayDict, bool] | tuple[ArrayDict, bool, Any]:
    """Encode categorical strings. ``None`` uses an ordinal encoder fit on train."""
    if encoding != "counter":
        y_train = None

    if encoding is None:
        unknown_value = np.iinfo("int64").max - 3
        ordinal = sklearn.preprocessing.OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=unknown_value,
            dtype="int64",
        ).fit(x["train"])
        encoder = make_pipeline(ordinal)
        encoder.fit(x["train"])
        x = {key: encoder.transform(value) for key, value in x.items()}
        max_values = x["train"].max(axis=0)
        for part in x:
            if part == "train":
                continue
            for column_idx in range(x[part].shape[1]):
                x[part][x[part][:, column_idx] == unknown_value, column_idx] = max_values[column_idx] + 1
        if return_encoder:
            return (x, False, encoder)
        return (x, False)

    if encoding == "one-hot":
        one_hot = sklearn.preprocessing.OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float32,
        )
        encoder = make_pipeline(one_hot)
        encoder.fit(x["train"])
        x = {key: encoder.transform(value) for key, value in x.items()}
    elif encoding == "counter":
        assert y_train is not None
        assert seed is not None
        leave_one_out = LeaveOneOutEncoder(sigma=0.1, random_state=seed, return_df=False)
        encoder.steps.append(("loe", leave_one_out))  # noqa: F821
        encoder.fit(x["train"], y_train)  # noqa: F821
        x = {key: encoder.transform(value).astype("float32") for key, value in x.items()}  # noqa: F821
        if not isinstance(x["train"], pd.DataFrame):
            x = {key: value.values for key, value in x.items()}
    else:
        _raise_unknown("encoding", encoding)

    if return_encoder:
        return x, True, encoder
    return (x, True)


def build_target(y: ArrayDict, policy: YPolicy | None, task_type: TaskType) -> tuple[ArrayDict, dict[str, Any]]:
    """Standardize a regression target when the policy is ``default``."""
    info: dict[str, Any] = {"policy": policy}
    if policy is None:
        pass
    elif policy == "default":
        if task_type == TaskType.REGRESSION:
            mean, std = float(y["train"].mean()), float(y["train"].std())
            y = {key: (value - mean) / std for key, value in y.items()}
            info["mean"] = mean
            info["std"] = std
    else:
        _raise_unknown("policy", policy)
    return y, info


@dataclass(frozen=True)
class Transformations:
    """Transform settings applied by ``transform_dataset``. Order inside that function matters."""

    seed: int = 0
    normalization: Normalization | None = None
    num_nan_policy: NumNanPolicy | None = None
    cat_nan_policy: CatNanPolicy | None = None
    cat_min_frequency: float | None = None
    cat_encoding: CatEncoding | None = None
    y_policy: YPolicy | None = "default"
    dequant_dist: DEQUANT_DIST | None = None
    int_dequant_factor: float | None = 0.0
    label_encoders_path: str | None = None
    categorical_column_names: tuple[str, ...] | None = None


def transform_dataset(  # noqa: PLR0912, PLR0915
    dataset: Dataset,
    transformations: Transformations,
    cache_dir: Path | None,
    return_transforms: bool = False,
) -> Dataset:
    """Apply NaN handling, dequantization, normalization, and categorical encoding."""
    if cache_dir is not None:
        transformations_md5 = hashlib.md5(str(transformations).encode("utf-8")).hexdigest()
        transformations_str = "__".join(map(str, astuple(transformations)))
        # Pre-layout pickles refer to src.data classes. Rebuild alongside them on the first use.
        cache_path = cache_dir / f"cache_v2__{transformations_str}__{transformations_md5}.pickle"
        if cache_path.exists():
            cache_transformations, value = _load_pickle(cache_path)
            if transformations == cache_transformations:
                print(f"Using cached features: {cache_dir.name + '/' + cache_path.name}")
                return value
            raise RuntimeError(f"Hash collision for {cache_path}")
    else:
        cache_path = None

    if dataset.X_num is not None:
        dataset = num_process_nans(dataset, transformations.num_nan_policy)

    num_transform = None
    int_transform = None
    cat_transform = None
    x_num = dataset.X_num

    int_col_idx_wrt_num = dataset.int_col_idx_wrt_num
    if x_num is not None and int_col_idx_wrt_num and transformations.dequant_dist is not None:
        int_transform = dequantizer(
            transformations.dequant_dist,
            int_col_idx_wrt_num,
            transformations.int_dequant_factor,
        )
        x_num = {key: int_transform.transform(value) for key, value in x_num.items()}

    if x_num is not None and transformations.normalization is not None:
        has_num = all(column.shape[1] > 0 for column in dataset.X_num.values())
        if has_num:
            x_num, num_transform = normalize(
                x_num, transformations.normalization, transformations.seed, return_normalizer=True
            )

    if dataset.X_cat is None:
        assert transformations.cat_nan_policy is None
        assert transformations.cat_min_frequency is None
        x_cat = None
    else:
        has_cat = all(column.shape[1] > 0 for column in dataset.X_cat.values())
        if not has_cat:
            assert transformations.cat_nan_policy is None
            assert transformations.cat_min_frequency is None
            x_cat = dataset.X_cat
            for split in x_cat:
                x_cat[split] = x_cat[split].astype(np.int64)
        else:
            x_cat = cat_process_nans(dataset.X_cat, transformations.cat_nan_policy)

            if transformations.cat_min_frequency is not None:
                x_cat = cat_drop_rare(x_cat, transformations.cat_min_frequency)

            if transformations.label_encoders_path:
                if not transformations.categorical_column_names:
                    raise ValueError("label_encoders_path requires categorical_column_names.")
                cat_names = list(transformations.categorical_column_names)
                label_encoders = load_label_encoders_pickle(transformations.label_encoders_path, cat_names)
                x_cat = apply_prefitted_label_encoders(x_cat, label_encoders, cat_names)
                is_num = False
                cat_transform = label_encoders
            else:
                x_cat, is_num, cat_transform = cat_encode(
                    x_cat,
                    transformations.cat_encoding,
                    dataset.y["train"],
                    transformations.seed,
                    return_encoder=True,
                )

            if is_num:
                x_num = x_cat if x_num is None else {part: np.hstack([x_num[part], x_cat[part]]) for part in x_num}
                x_cat = None

    y, y_info = build_target(dataset.y, transformations.y_policy, dataset.task_type)

    dataset = replace(dataset, X_num=x_num, X_cat=x_cat, y=y, y_info=y_info)
    dataset.num_transform = num_transform
    dataset.int_transform = int_transform
    dataset.cat_transform = cat_transform

    if cache_path is not None:
        _dump_pickle((transformations, dataset), cache_path)
    return dataset


def dataset_from_csv(
    paths: dict[str, str],
    cat_features: list[str],
    target: str,
    transformations: Transformations,
) -> Dataset:
    """Build a dataset from CSV splits. The constructor call omits ``n_classes``."""
    assert "train" in paths
    y: ArrayDict = {}
    x_num: ArrayDict = {}
    x_cat: ArrayDict | None = {} if len(cat_features) else None
    for split, path in paths.items():
        frame = pd.read_csv(path)
        y[split] = frame[target].to_numpy().astype(float)
        if x_cat is not None:
            x_cat[split] = frame[cat_features].to_numpy().astype(str)
        x_num[split] = frame.drop(cat_features + [target], axis=1).to_numpy().astype(float)

    dataset = Dataset(x_num, x_cat, y, {}, None, len(np.unique(y["train"])))
    return transform_dataset(dataset, transformations, None)


def read_pure_data(path: str, split: str = "train") -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Load one split's numerical, categorical, and target arrays."""
    y = np.load(os.path.join(path, f"y_{split}.npy"), allow_pickle=True)
    x_num = None
    x_cat = None
    if os.path.exists(os.path.join(path, f"X_num_{split}.npy")):
        x_num = np.load(os.path.join(path, f"X_num_{split}.npy"), allow_pickle=True)
    if os.path.exists(os.path.join(path, f"X_cat_{split}.npy")):
        x_cat = np.load(os.path.join(path, f"X_cat_{split}.npy"), allow_pickle=True)
    return x_num, x_cat, y


def concat_y_to_x(x: np.ndarray | None, y: np.ndarray) -> np.ndarray:
    """Prepend the target column. A missing feature block becomes a single target column."""
    if x is None:
        return y.reshape(-1, 1)
    return np.concatenate([y.reshape(-1, 1), x], axis=1)


def make_dataset(  # noqa: PLR0912
    data_path: str,
    transformations: Transformations,
    task_type: str,
    change_val_split: bool,
    concat: bool = True,
    y_only: bool = False,
) -> Dataset:
    """Load processed ``.npy`` splits and apply ``transformations``."""
    if task_type in {"binclass", "multiclass"}:
        x_cat = {} if os.path.exists(os.path.join(data_path, "X_cat_train.npy")) else None
        x_num = {} if os.path.exists(os.path.join(data_path, "X_num_train.npy")) else None
        y = {} if os.path.exists(os.path.join(data_path, "y_train.npy")) else None

        for split in ["train", "test"]:
            x_num_t, x_cat_t, y_t = read_pure_data(data_path, split)
            if y_only:
                x_num_t = x_num_t[:, :0]
                x_cat_t = x_cat_t[:, :0]
            if x_num is not None:
                x_num[split] = x_num_t
            if x_cat is not None:
                if concat:
                    x_cat_t = concat_y_to_x(x_cat_t, y_t)
                x_cat[split] = x_cat_t
            if y is not None:
                y[split] = y_t
    else:
        x_cat = {} if os.path.exists(os.path.join(data_path, "X_cat_train.npy")) else None
        x_num = {} if os.path.exists(os.path.join(data_path, "X_num_train.npy")) else None
        y = {} if os.path.exists(os.path.join(data_path, "y_train.npy")) else None

        for split in ["train", "test"]:
            x_num_t, x_cat_t, y_t = read_pure_data(data_path, split)
            if y_only:
                x_num_t = x_num_t[:, :0]
                x_cat_t = x_cat_t[:, :0]
            if x_num is not None:
                if concat:
                    x_num_t = concat_y_to_x(x_num_t, y_t)
                x_num[split] = x_num_t
            if x_cat is not None:
                x_cat[split] = x_cat_t
            if y is not None:
                y[split] = y_t

    info = load_json(os.path.join(data_path, "info.json"))
    int_col_idx_wrt_num = info["int_col_idx_wrt_num"]

    if y_only:
        int_col_idx_wrt_num = []
    loaded = Dataset(
        x_num,
        x_cat,
        y,
        int_col_idx_wrt_num,
        y_info={},
        task_type=TaskType(info["task_type"]),
        n_classes=info.get("n_classes"),
    )

    if change_val_split:
        loaded = change_val(loaded)

    return transform_dataset(loaded, transformations, None)


def _category_encoder_kwargs_from_info(info: dict | None, dataset_path: str) -> dict:
    """Resolve an optional prefitted LabelEncoder pickle path from an Info record."""
    if not info or not info.get("label_encoders_path"):
        return {}
    path = info["label_encoders_path"]
    if not os.path.isabs(path):
        candidates = [
            os.path.join(dataset_path, path),
            os.path.join(os.path.dirname(dataset_path.rstrip(os.sep)), path),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                path = candidate
                break
        else:
            path = candidates[0]
    cat_names = info.get("categorical_column_names")
    if cat_names is None:
        column_names = info["column_names"]
        cat_names = [column_names[i] for i in info["cat_col_idx"]]
    return {
        "label_encoders_path": path,
        "categorical_column_names": tuple(cat_names),
    }


class TabularDataset(TorchDataset):
    """Pairs of numerical and categorical tensors."""

    def __init__(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> None:
        """Store the numerical and categorical tensors."""
        self.X_num = x_num
        self.X_cat = x_cat

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one numerical and categorical pair."""
        return (self.X_num[index], self.X_cat[index])

    def __len__(self) -> int:
        """Return the number of rows."""
        return self.X_num.shape[0]


class TabDiffDataset(TorchDataset):
    """One processed table, with the inverse transforms sampling needs."""

    def __init__(
        self,
        dataname: str,
        data_dir: str,
        info: dict,
        isTrain: bool = True,  # noqa: N803
        y_only: bool = False,
        dequant_dist: str = "none",
        int_dequant_factor: float = 0.0,
    ) -> None:
        """Load one split and keep the inverse transforms used at sampling time."""
        self.dataname = dataname
        self.data_dir = data_dir
        self.info = info
        self.isTrain = isTrain

        x_num, x_cat, categories, d_numerical, num_inverse, int_inverse, cat_inverse = preprocess(
            data_dir,
            y_only,
            dequant_dist,
            int_dequant_factor,
            task_type=info["task_type"],
            inverse=True,
            info=info,
        )
        categories = np.array(categories)

        x_train_num, _x_test_num = x_num
        _x_train_cat, _x_test_cat = x_cat

        x_train_num, x_test_num = x_num
        x_train_cat, x_test_cat = x_cat

        x_train_num, x_test_num = torch.tensor(x_train_num).float(), torch.tensor(x_test_num).float()
        x_train_cat, x_test_cat = torch.tensor(x_train_cat), torch.tensor(x_test_cat)

        self.X = (
            torch.cat((x_train_num, x_train_cat), dim=1) if isTrain else torch.cat((x_test_num, x_test_cat), dim=1)
        )
        self.num_inverse = num_inverse
        self.int_inverse = int_inverse
        self.cat_inverse = cat_inverse
        self.d_numerical = d_numerical
        self.categories = categories

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return one concatenated row."""
        return self.X[index]

    def __len__(self) -> int:
        """Return the number of rows."""
        return self.X.shape[0]


def preprocess(
    dataset_path: str,
    y_only: bool = False,
    dequant_dist: str = "none",
    int_dequant_factor: float = 0.0,
    task_type: str = "binclass",
    inverse: bool = False,
    cat_encoding: str | None = None,
    concat: bool = True,
    info: dict | None = None,
) -> Dataset | tuple:
    """Quantile-normalize a processed table and, when requested, return inverse transforms."""
    settings: dict[str, Any] = {
        "normalization": "quantile",
        "num_nan_policy": "mean",
        "cat_nan_policy": None,
        "cat_min_frequency": None,
        "cat_encoding": cat_encoding,
        "y_policy": "default",
        "dequant_dist": dequant_dist,
        "int_dequant_factor": int_dequant_factor,
    }
    settings.update(_category_encoder_kwargs_from_info(info, dataset_path))

    transformations = Transformations(**settings)

    dataset = make_dataset(
        data_path=dataset_path,
        transformations=transformations,
        task_type=task_type,
        change_val_split=False,
        concat=concat,
        y_only=y_only,
    )

    if cat_encoding is None:
        x_num = dataset.X_num
        x_cat = dataset.X_cat

        x_train_num, x_test_num = x_num["train"], x_num["test"]
        x_train_cat, x_test_cat = x_cat["train"], x_cat["test"]

        if isinstance(dataset.cat_transform, dict):
            cat_names = list(transformations.categorical_column_names or [])
            categories = [len(dataset.cat_transform[name].classes_) for name in cat_names]
            encoders = dataset.cat_transform

            def cat_inverse(
                values: np.ndarray,
                _encoders: dict = encoders,
                _names: list[str] = cat_names,
            ) -> np.ndarray:
                cols = [
                    _encoders[name].inverse_transform(np.asarray(values)[:, i].astype(int))
                    for i, name in enumerate(_names)
                ]
                return np.stack(cols, axis=1)
        else:
            categories = get_categories(x_train_cat)
            cat_inverse = (
                dataset.cat_transform.inverse_transform
                if dataset.cat_transform is not None
                else (lambda values: values)
            )
        d_numerical = x_train_num.shape[1]

        x_num_pair = (x_train_num, x_test_num)
        x_cat_pair = (x_train_cat, x_test_cat)

        if inverse:
            num_inverse: Callable = (
                dataset.num_transform.inverse_transform if dataset.num_transform is not None else lambda values: values
            )
            int_inverse: Callable = (
                dataset.int_transform.inverse_transform if dataset.int_transform is not None else lambda values: values
            )
            return x_num_pair, x_cat_pair, categories, d_numerical, num_inverse, int_inverse, cat_inverse
        return x_num_pair, x_cat_pair, categories, d_numerical
    return dataset
