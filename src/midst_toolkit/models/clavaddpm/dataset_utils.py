import pickle
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

from midst_toolkit.common.enumerations import ArrayDict, DataSplit


def _preserve_preencoded_column(
    values: np.ndarray, source_encoder: LabelEncoder, column_name: str
) -> tuple[np.ndarray, LabelEncoder]:
    """Validate saved categorical codes and derive an identity adapter from the loaded vocabulary."""
    encoded_labels = values.astype(float)
    category_count = len(source_encoder.classes_)
    if not np.all(
        np.isfinite(encoded_labels)
        & (encoded_labels == np.floor(encoded_labels))
        & (encoded_labels >= 0)
        & (encoded_labels < category_count)
    ):
        raise ValueError(
            f"Invalid pre-encoded values for {column_name}; expected integer codes in [0, {category_count})."
        )
    # Float classes accept both CSV integer strings and synthesized decimal strings.
    # Full vocabulary comes from the loaded encoder, never from fitting current data.
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.arange(category_count, dtype=float)
    return encoded_labels, label_encoder


def _load_label_encoders(
    path: str | None,
    categorical_column_names: list[str] | None,
    column_mapping: dict[str, str] | None,
) -> dict[str, LabelEncoder] | None:
    """Load the requested vocabulary and validate explicit column-to-encoder names."""
    if path is None:
        return None
    encoder_path = Path(path)
    if not encoder_path.exists():
        raise FileNotFoundError(f"label_encoders_path does not exist: {encoder_path}")
    with encoder_path.open("rb") as handle:
        encoders = pickle.load(handle)
    if categorical_column_names is None:
        raise ValueError("categorical_column_names must be provided when using label_encoders_path.")
    mapping = column_mapping or {}
    missing_columns = {mapping.get(name, name) for name in categorical_column_names} - set(encoders)
    if missing_columns:
        raise ValueError(
            f"label_encoders_path is missing encoders for categorical columns: {sorted(missing_columns)}. "
        )
    return encoders


def encode_and_merge_features(
    categorical_features: ArrayDict | None,
    numerical_features: ArrayDict | None,
    noise_scale: float,
    categorical_column_names: list[str] | None = None,
    label_encoders_path: str | None = None,
    categorical_values_are_encoded: bool = False,
    label_encoder_column_mapping: dict[str, str] | None = None,
) -> tuple[ArrayDict, dict[int, LabelEncoder]]:
    """
    Merge the categorical with the numerical features for train, validation, and test datasets. Numerical features
    are first, followed by categorical features.

    The categorical features are encoded and then merged with the numerical features. The label encoders used to do
    that are also returned.

    If ``noise_scale`` is greater than 0, noise from a normal distribution with a standard deviation of
    ``noise_scale`` is added to the categorical features.

    Args:
        categorical_features: A dictionary with the categorical features data for train, validation, and test datasets.
            keys are "train", "val", "test" from the DataSplit enumeration
        numerical_features: A dictionary with the numerical features data for train, validation, and test datasets.
            keys are "train", "val", "test" from the DataSplit enumeration
        noise_scale: The scale of the noise to add to the categorical features. Noise is drawn from a normal
            distribution with standard deviation of ``noise_scale``.
        categorical_column_names: The names of the categorical columns.
        label_encoders_path: The path to the label encoders pkl file fitted on the entire dataset. If provided,
                             an already fitted label encoder dictionary will be loaded from the pkl file, otherwise
                             they will be fitted on the current data. This helps handle categories that may appear in
                             challenge data but not in the training set, preventing unseen-category errors.
        categorical_values_are_encoded: Whether inputs already contain integer codes from the pre-fitted encoders.
            Validates their range and preserves codes. Requires label_encoders_path; no encoder is fitted on data.
        label_encoder_column_mapping: Optional mapping of dataframe column names to saved encoder keys, for example
            {"trans_type": "type"}. Used only with a pre-fitted encoder file.

    Returns:
        The merged features for train, validation, and test datasets and the label encoders used to do so. The label
        encoders are returned as a dictionary mapping column INDEX within the categorical columns to a label encoder
        for that column.
    """
    if categorical_values_are_encoded and label_encoders_path is None:
        raise ValueError("Already encoded categorical values require a pre-fitted label_encoders_path.")

    # if no categorical features, just return the numerical features
    if categorical_features is None:
        assert numerical_features is not None, "Both categorical and numerical features is empty."
        return numerical_features, {}

    # Otherwise, encode the categorical features
    all_categorical_data = np.vstack(
        (
            categorical_features[DataSplit.TRAIN.value],
            categorical_features[DataSplit.VALIDATION.value],
            categorical_features[DataSplit.TEST.value],
        )
    )

    # Load pre-fitted label encoders from pkl if provided, otherwise fit on current data
    # It is expected that the label encoder that is fitted externally on the entire dataset is a dictionary
    # mapping column INDEX within the categorical columns to a label encoder for that column.
    # This is unlike the label encoders that are fitted on the current data if a preloaded label encoder is not
    # provided which is a dictionary mapping column column index within the categorical columns to a label encoder
    # for that column.
    preloaded_encoders = _load_label_encoders(
        label_encoders_path, categorical_column_names, label_encoder_column_mapping
    )
    categorical_data_encoded = []
    label_encoders = {}
    for column in range(all_categorical_data.shape[1]):
        if preloaded_encoders is not None:
            assert categorical_column_names is not None
            source_name = (label_encoder_column_mapping or {}).get(
                categorical_column_names[column], categorical_column_names[column]
            )
            label_encoder = preloaded_encoders[source_name]
            if categorical_values_are_encoded:
                encoded_labels, label_encoder = _preserve_preencoded_column(
                    all_categorical_data[:, column], label_encoder, categorical_column_names[column]
                )
            else:
                encoded_labels = label_encoder.transform(all_categorical_data[:, column]).astype(float)
        else:
            label_encoder = LabelEncoder()
            encoded_labels = label_encoder.fit_transform(all_categorical_data[:, column]).astype(float)

        if noise_scale > 0:
            encoded_labels += np.random.normal(0, noise_scale, encoded_labels.shape)

        categorical_data_encoded.append(encoded_labels)
        label_encoders[column] = label_encoder

    categorical_data_transposed = np.vstack(categorical_data_encoded).T

    # Split the encoded data back into the train, validation, and test splits.
    num_train_samples = categorical_features[DataSplit.TRAIN.value].shape[0]
    num_validation_samples = categorical_features[DataSplit.VALIDATION.value].shape[0]

    categorical_features[DataSplit.TRAIN.value] = categorical_data_transposed[:num_train_samples, :]
    categorical_features[DataSplit.VALIDATION.value] = categorical_data_transposed[
        num_train_samples : num_train_samples + num_validation_samples, :
    ]
    categorical_features[DataSplit.TEST.value] = categorical_data_transposed[
        num_train_samples + num_validation_samples :, :
    ]

    # if no numerical features then no need to merge, just return the categorical features
    if numerical_features is None:
        return categorical_features, label_encoders

    # Otherwise, merge the categorical and numerical features
    merged_features = {
        DataSplit.TRAIN.value: np.concatenate(
            (numerical_features[DataSplit.TRAIN.value], categorical_features[DataSplit.TRAIN.value]), axis=1
        ),
        DataSplit.VALIDATION.value: np.concatenate(
            (numerical_features[DataSplit.VALIDATION.value], categorical_features[DataSplit.VALIDATION.value]),
            axis=1,
        ),
        DataSplit.TEST.value: np.concatenate(
            (numerical_features[DataSplit.TEST.value], categorical_features[DataSplit.TEST.value]), axis=1
        ),
    }

    return merged_features, label_encoders
