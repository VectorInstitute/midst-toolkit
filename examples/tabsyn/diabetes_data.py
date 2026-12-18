"""Prepare the supplied MIDST diabetes splits without changing training membership."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from midst_toolkit.common.dataset_transformations import normalize
from midst_toolkit.common.enumerations import Normalization


ROOT = Path("/projects/midst-experiments/tabsyn_diabets")
NUMERIC = [7, 10, 11, 12, 13, 14, 15, 19]
TARGET = 47
# TabSyn prepends a classification target to the categorical feature block.
CATEGORICAL = [TARGET] + [i for i in range(TARGET) if i not in NUMERIC]


def digest(path: Path) -> str:
    """Compute the SHA-256 checksum of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_table(path: Path, columns: list[str]) -> np.ndarray:
    """Read the ordered diabetes schema and canonicalize integer and decimal CSV representations."""
    frame = pd.read_csv(path)
    if frame.columns.tolist() != columns:
        raise ValueError(f"Unexpected schema in {path}")
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not np.array_equal(values, np.rint(values)):
        raise ValueError(f"Expected finite integer codes in {path}")
    return values.astype(np.int64)


def read_split(data: Path, split: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Load the supplied training and validation tables and check the two schema descriptions."""
    folder = data / f"diabetes_{split}"
    info = json.loads((folder / "info.json").read_text())
    source = json.loads((data / "Info" / f"{folder.name}.json").read_text())
    schema = {
        "name": folder.name,
        "task_type": "multiclass",
        "num_col_idx": NUMERIC,
        "cat_col_idx": CATEGORICAL[1:],
        "target_col_idx": [TARGET],
        "column_names": source["column_names"],
    }
    for key, value in schema.items():
        if info[key] != value or source[key] != value:
            raise ValueError(f"Invalid {key} for {folder.name}")
    columns = schema["column_names"]
    if len(columns) != 48 or columns[TARGET] != "readmitted_categorical":
        raise ValueError("Invalid diabetes columns")
    train = read_table(folder / "train.csv", columns)
    validation = read_table(folder / "test.csv", columns)
    if len(train) != 10_000 or len(validation) != 2_000:
        raise ValueError("Unexpected split size")
    # Rebuild the mappings for TabSyn recovery without inheriting legacy absolute paths.
    schema["idx_mapping"] = {col: i for i, col in enumerate(NUMERIC + CATEGORICAL[1:] + [TARGET])}
    schema["idx_name_mapping"] = dict(enumerate(columns))
    return schema, train, validation


def audit(data: Path, split: int) -> dict:
    """Verify split membership against the challenge labels without exposing records."""
    schema, train, validation = read_split(data, split)
    folder = data / schema["name"]
    columns = schema["column_names"]
    np.testing.assert_array_equal(train, read_table(folder / f"{folder.name}.csv", columns))
    np.testing.assert_array_equal(validation, read_table(folder / "raw_test.csv", columns))
    challenge = read_table(folder / "challenge.csv", columns)
    labels = read_table(folder / "challenge_label.csv", ["label"]).ravel()
    members = set(map(tuple, train))
    held_out = set(map(tuple, validation))
    candidates = list(map(tuple, challenge))
    if (len(members), len(held_out), len(set(candidates)), len(candidates)) != (10000, 2000, 200, 200):
        raise ValueError("Unexpected duplicate rows or challenge size")
    if held_out.intersection(members) or held_out.intersection(candidates):
        raise ValueError("Validation overlap")
    actual = np.array([row in members for row in candidates], dtype=int)
    if actual.sum() != 100 or not np.array_equal(actual, labels):
        raise ValueError("Challenge membership mismatch")
    files = [*folder.glob("*.csv"), folder / "info.json", data / "Info" / f"{folder.name}.json"]
    return {
        "split": split,
        "training": len(train),
        "validation": len(validation),
        "members": int(actual.sum()),
        "nonmembers": int((1 - actual).sum()),
        "validation_overlap": 0,
        "input_sha256": {str(path.relative_to(data)): digest(path) for path in files},
    }


def vocabulary(data: Path, columns: list[str]) -> OrdinalEncoder:
    """Fit the categorical mapping on the supplied public vocabulary."""
    reference = read_table(data / "diabetes_vocab/train.csv", columns)
    encoder = OrdinalEncoder(dtype=np.int64).fit(reference[:, CATEGORICAL])
    np.testing.assert_array_equal(encoder.categories_[0], [0, 1, 2])
    return encoder


def transform(train: np.ndarray, validation: np.ndarray, encoder: OrdinalEncoder, seed: int) -> tuple:
    """Apply fixed categorical codes and a numerical transform fitted on training rows."""
    rows = {"train": train, "test": validation}
    numerical, scaler = normalize(
        {name: values[:, NUMERIC].astype(np.float32) for name, values in rows.items()},
        Normalization.QUANTILE,
        seed,
    )
    categorical = {}
    for name, values in rows.items():
        codes = encoder.transform(values[:, CATEGORICAL])
        np.testing.assert_array_equal(encoder.inverse_transform(codes), values[:, CATEGORICAL])
        if (
            not np.isfinite(numerical[name]).all()
            or (codes < 0).any()
            or (codes >= list(map(len, encoder.categories_))).any()
        ):
            raise ValueError("Invalid model inputs")
        categorical[name] = codes
    return numerical, categorical, scaler
