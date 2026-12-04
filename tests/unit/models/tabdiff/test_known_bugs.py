"""Pins for known TabDiff bugs that are still open.

xfail(strict=True) tests assert the corrected behavior. Removing the bug
without removing the mark fails the run. The debugger pin is a normal test:
preprocessing.py must not call pdb.
See `.notes/tabdiff-DESIGN.md` section "Known bugs".
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def process_dataset(tabdiff_dir: Path):
    from midst_toolkit.models.tabdiff import preprocessing as process_dataset

    return process_dataset


@pytest.mark.xfail(
    reason="process_data writes type/max/min on column_info itself; per-column dicts stay empty",
    strict=True,
    raises=KeyError,
)
def test_column_info_stores_stats_on_each_column(process_dataset, tmp_path: Path) -> None:
    name = "tiny_colinfo"
    work_dir = tmp_path / "work"
    info_dir = work_dir / "data" / "Info"
    info_dir.mkdir(parents=True)
    train_csv = work_dir / "train.csv"
    pd.DataFrame(
        {
            "n0": np.arange(20, dtype=np.float64),
            "c0": ["a"] * 20,
            "t0": np.linspace(0.0, 1.0, 20),
        }
    ).to_csv(train_csv, index=False)
    info = {
        "data_path": str(train_csv),
        "test_path": "",
        "val_path": "",
        "file_type": "csv",
        "header": 0,
        "column_names": ["n0", "c0", "t0"],
        "num_col_idx": [0],
        "cat_col_idx": [1],
        "target_col_idx": [2],
        "task_type": "regression",
    }
    with open(info_dir / f"{name}.json", "w") as file:
        json.dump(info, file)

    (work_dir / "data" / name).mkdir(parents=True, exist_ok=True)
    process_dataset.process_data(name, info_dir, work_dir)

    with open(work_dir / "data" / name / "info.json") as file:
        written = json.load(file)
    column_info = written["column_info"]
    assert column_info["0"]["type"] == "numerical"
    assert "max" in column_info["0"]
    assert "min" in column_info["0"]
    assert column_info["1"]["type"] == "categorical"
    assert column_info["2"]["type"] == "numerical"
    assert "type" not in column_info


def test_process_dataset_has_no_debugger_breakpoints(process_dataset) -> None:
    source = inspect.getsource(process_dataset)
    assert "set_trace" not in source
    assert "import pdb" not in source


@pytest.mark.xfail(
    reason="dataset_from_csv passes n_classes as task_type and omits the n_classes argument",
    strict=True,
    raises=TypeError,
)
def test_dataset_from_csv_separates_features_and_records_task_type(tabdiff_dir: Path, tmp_path: Path) -> None:
    from midst_toolkit.models.tabdiff import dataset as tabdiff_data

    frame = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0],
            "cat": ["a", "b", "a"],
            "y": [0.0, 1.0, 0.0],
        }
    )
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    frame.to_csv(train_csv, index=False)
    frame.to_csv(test_csv, index=False)

    dataset = tabdiff_data.dataset_from_csv(
        {"train": str(train_csv), "test": str(test_csv)},
        ["cat"],
        "y",
        tabdiff_data.Transformations(),
    )
    assert isinstance(dataset.int_col_idx_wrt_num, list)
    assert isinstance(dataset.task_type, tabdiff_data.TaskType)
    assert dataset.n_classes == 2
    assert dataset.X_num["train"].shape == (3, 1)
    assert dataset.X_cat is not None
    assert dataset.X_cat["train"].shape == (3, 1)


@pytest.mark.xfail(
    reason="cat_encode(encoding='counter') uses encoder before it is assigned, then calls .values on an array",
    strict=True,
    raises=UnboundLocalError,
)
def test_cat_encode_counter_returns_numeric_codes(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff import dataset as tabdiff_data

    encoded, converted_to_numeric = tabdiff_data.cat_encode(
        {
            "train": np.array([["a"], ["b"], ["a"], ["b"]], dtype=object),
            "test": np.array([["a"], ["b"]], dtype=object),
        },
        "counter",
        np.array([0.0, 1.0, 0.0, 1.0]),
        seed=0,
    )
    assert converted_to_numeric is True
    train = np.asarray(encoded["train"], dtype=np.float32)
    test = np.asarray(encoded["test"], dtype=np.float32)
    assert train.shape == (4, 1)
    assert test.shape == (2, 1)
    assert np.isfinite(train).all()
    assert np.isfinite(test).all()
