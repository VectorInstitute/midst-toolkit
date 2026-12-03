import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.preprocessing import LabelEncoder

from midst_toolkit.common.dataset_utils import get_category_sizes
from midst_toolkit.common.enumerations import DataSplit
from midst_toolkit.common.random import set_all_random_seeds, unset_all_random_seeds
from midst_toolkit.models.clavaddpm.dataset_utils import encode_and_merge_features


def test_get_category_sizes() -> None:
    data = [[1, 0, 0], [1, 0, 0], [2, 1, 0], [3, 0, 0]]
    tensor_to_process = torch.Tensor(data)
    array_to_process = np.array(data)

    assert get_category_sizes(tensor_to_process) == [3, 2, 1]
    assert get_category_sizes(array_to_process) == [3, 2, 1]


def test_encode_and_merge_features() -> None:
    set_all_random_seeds(42)

    numerical_features = {
        DataSplit.TRAIN.value: np.random.randn(3, 3),
        DataSplit.VALIDATION.value: np.random.randn(3, 3),
        DataSplit.TEST.value: np.random.randn(3, 3),
    }

    categorical_features = {
        DataSplit.TRAIN.value: np.array([["cat", "dog"], ["lion", "wolf"], ["panther", "wolf"]]),
        DataSplit.VALIDATION.value: np.array([["lion", "wolf"], ["lion", "wolf"], ["panther", "wolf"]]),
        DataSplit.TEST.value: np.array([["panther", "dog"], ["panther", "dingo"], ["panther", "coyote"]]),
    }

    merged_data, encoders = encode_and_merge_features(
        categorical_features=categorical_features, numerical_features=numerical_features, noise_scale=0.1
    )

    assert np.all(merged_data[DataSplit.TRAIN.value][:, 0:3] == numerical_features[DataSplit.TRAIN.value])
    assert np.all(merged_data[DataSplit.VALIDATION.value][:, 0:3] == numerical_features[DataSplit.VALIDATION.value])
    assert np.all(merged_data[DataSplit.TEST.value][:, 0:3] == numerical_features[DataSplit.TEST.value])

    assert np.allclose(
        merged_data[DataSplit.TRAIN.value][:, 3:5],
        np.array([[0.0375698, 2.02088636], [0.93993613, 2.80403299], [1.97083063, 2.8671814]]),
        atol=1e-5,
    )
    assert np.allclose(
        merged_data[DataSplit.VALIDATION.value][:, 3:5],
        np.array([[0.93982934, 3.01968612], [1.18522782, 3.07384666], [1.99865028, 3.01713683]]),
        atol=1e-5,
    )
    assert np.allclose(
        merged_data[DataSplit.TEST.value][:, 3:5],
        np.array([[1.89422891, 1.98843517], [2.08225449, 0.96988963], [1.87791564, -0.1478522]]),
        atol=1e-5,
    )

    assert len(encoders) == 2
    assert encoders[0].classes_.tolist() == ["cat", "lion", "panther"]
    assert encoders[1].classes_.tolist() == ["coyote", "dingo", "dog", "wolf"]

    unset_all_random_seeds()


def _save_prefitted_encoders(tmp_path: Path, encoders: dict[str, LabelEncoder]) -> Path:
    path = tmp_path / "encoders.pkl"
    with path.open("wb") as handle:
        pickle.dump(encoders, handle)
    return path


def _forbid_encoder_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A supplied prefitted encoder must not be fitted on the current data")

    monkeypatch.setattr(LabelEncoder, "fit", forbidden)
    monkeypatch.setattr(LabelEncoder, "fit_transform", forbidden)


def test_encoded_prefit_preserves_codes_and_full_category_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codes >= 10 expose accidental lexical re-encoding of already encoded strings.
    path = _save_prefitted_encoders(
        tmp_path,
        {
            "bank": LabelEncoder().fit([f"bank_{i:02d}" for i in range(14)]),
            "type": LabelEncoder().fit(["credit", "debit", "withdrawal"]),
        },
    )
    original_pickle = path.read_bytes()
    categorical = {
        DataSplit.TRAIN.value: np.array([["10", "2"], ["2", "0"]]),
        DataSplit.VALIDATION.value: np.array([["13", "1"]]),
        DataSplit.TEST.value: np.array([["0", "2"]]),
    }
    numerical = {split: np.arange(len(values), dtype=float).reshape(-1, 1) for split, values in categorical.items()}
    expected_codes = {split: values.astype(float) for split, values in categorical.items()}
    _forbid_encoder_refit(monkeypatch)

    merged, encoders = encode_and_merge_features(
        categorical,
        numerical,
        noise_scale=0,
        categorical_column_names=["bank", "trans_type"],
        label_encoders_path=str(path),
        categorical_values_are_encoded=True,
        label_encoder_column_mapping={"trans_type": "type"},
    )

    for split, expected in expected_codes.items():
        np.testing.assert_array_equal(merged[split][:, :1], numerical[split])
        np.testing.assert_array_equal(merged[split][:, 1:], expected)
    # Preserve the supplied vocabulary, including codes absent from all splits.
    np.testing.assert_array_equal(encoders[0].classes_, np.arange(14))
    np.testing.assert_array_equal(encoders[1].classes_, np.arange(3))
    np.testing.assert_array_equal(encoders[0].transform([2, 10, 12, 13]), [2, 10, 12, 13])
    np.testing.assert_array_equal(encoders[0].inverse_transform([2, 10, 12, 13]), [2, 10, 12, 13])
    # Synthetic CSVs serialize the numeric code-space adapter output as decimal strings.
    np.testing.assert_array_equal(encoders[0].transform(["2.0", "10.0", "13.0"]), [2, 10, 13])
    synthetic_strings = encoders[0].inverse_transform([2, 10, 13]).astype(str)
    np.testing.assert_array_equal(encoders[0].transform(synthetic_strings), [2, 10, 13])
    assert path.read_bytes() == original_pickle


@pytest.mark.parametrize("invalid_code", ["-1", "14", "1.5", "nan", "inf", "-inf", "not-a-code"])
@pytest.mark.parametrize("invalid_split", [split.value for split in DataSplit])
def test_encoded_prefit_rejects_invalid_codes_in_every_split(
    tmp_path: Path, invalid_code: str, invalid_split: str
) -> None:
    path = _save_prefitted_encoders(tmp_path, {"bank": LabelEncoder().fit([f"bank_{i:02d}" for i in range(14)])})
    categorical = {split.value: np.array([["0"]]) for split in DataSplit}
    categorical[invalid_split] = np.array([[invalid_code]])

    with pytest.raises(ValueError):
        encode_and_merge_features(
            categorical,
            None,
            noise_scale=0,
            categorical_column_names=["bank"],
            label_encoders_path=str(path),
            categorical_values_are_encoded=True,
        )


def test_encoded_categories_require_prefitted_encoder_path() -> None:
    categorical = {split.value: np.array([["0"]]) for split in DataSplit}

    with pytest.raises(ValueError):
        encode_and_merge_features(
            categorical,
            None,
            noise_scale=0,
            categorical_column_names=["bank"],
            categorical_values_are_encoded=True,
        )


def test_encoded_categories_reject_missing_encoder_file(tmp_path: Path) -> None:
    categorical = {split.value: np.array([["0"]]) for split in DataSplit}

    with pytest.raises(FileNotFoundError):
        encode_and_merge_features(
            categorical,
            None,
            noise_scale=0,
            categorical_column_names=["bank"],
            label_encoders_path=str(tmp_path / "missing.pkl"),
            categorical_values_are_encoded=True,
        )


def test_encoded_categories_require_explicit_renamed_column_mapping(tmp_path: Path) -> None:
    path = _save_prefitted_encoders(tmp_path, {"type": LabelEncoder().fit(["credit", "debit"])})
    categorical = {split.value: np.array([["0"]]) for split in DataSplit}

    with pytest.raises(ValueError):
        encode_and_merge_features(
            categorical,
            None,
            noise_scale=0,
            categorical_column_names=["trans_type"],
            label_encoders_path=str(path),
            categorical_values_are_encoded=True,
        )


def test_raw_prefitted_categories_keep_original_label_mapping_without_refitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _save_prefitted_encoders(tmp_path, {"bank": LabelEncoder().fit(["AB", "CD", "EF", "GH"])})
    categorical = {
        DataSplit.TRAIN.value: np.array([["GH"], ["CD"]]),
        DataSplit.VALIDATION.value: np.array([["AB"]]),
        DataSplit.TEST.value: np.array([["GH"]]),
    }
    _forbid_encoder_refit(monkeypatch)

    merged, encoders = encode_and_merge_features(
        categorical,
        None,
        noise_scale=0,
        categorical_column_names=["bank"],
        label_encoders_path=str(path),
    )

    np.testing.assert_array_equal(merged[DataSplit.TRAIN.value], [[3], [1]])
    np.testing.assert_array_equal(merged[DataSplit.VALIDATION.value], [[0]])
    np.testing.assert_array_equal(merged[DataSplit.TEST.value], [[3]])
    np.testing.assert_array_equal(encoders[0].classes_, ["AB", "CD", "EF", "GH"])
    np.testing.assert_array_equal(encoders[0].inverse_transform([0, 2, 3]), ["AB", "EF", "GH"])
