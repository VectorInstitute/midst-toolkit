"""Unit tests for integer dequantization round trips."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def test_dequant_none_is_identity(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff import dataset as tabdiff_data

    X = np.array([[1.0, 2.5, 3.0], [4.0, 5.5, 6.0]], dtype=np.float64)
    dq = tabdiff_data.dequantizer("none", int_col_idx_wrt_num=[0, 2], int_dequant_factor=0.0)
    out = dq.transform(X.copy())
    back = dq.inverse_transform(out.copy())
    np.testing.assert_allclose(out, X)
    np.testing.assert_allclose(back, X)


def test_dequant_uniform_round_trip_restores_ints(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff import dataset as tabdiff_data

    X = np.array([[1.0, 2.5, 3.0], [4.0, 5.5, 6.0]], dtype=np.float64)
    dq = tabdiff_data.dequantizer("uniform", int_col_idx_wrt_num=[0, 2], int_dequant_factor=1.0)
    np.random.seed(0)
    noised = dq.transform(X.copy())
    # Non-integer column untouched; int cols shifted into [n, n+factor).
    np.testing.assert_allclose(noised[:, 1], X[:, 1])
    assert np.all(noised[:, 0] >= X[:, 0]) and np.all(noised[:, 0] < X[:, 0] + 1.0)
    assert np.all(noised[:, 2] >= X[:, 2]) and np.all(noised[:, 2] < X[:, 2] + 1.0)
    restored = dq.inverse_transform(noised.copy())
    np.testing.assert_allclose(restored[:, [0, 2]], X[:, [0, 2]])
    np.testing.assert_allclose(restored[:, 1], X[:, 1])


def test_dequant_beta_round_trip_restores_ints(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff import dataset as tabdiff_data

    X = np.array([[1.0, 2.5, 3.0], [4.0, 5.5, 6.0]], dtype=np.float64)
    dq = tabdiff_data.dequantizer("beta", int_col_idx_wrt_num=[0, 2], int_dequant_factor=1.0)
    np.random.seed(0)
    noised = dq.transform(X.copy())
    np.testing.assert_allclose(noised[:, 1], X[:, 1])
    delta = noised[:, [0, 2]] - X[:, [0, 2]]
    # beta(1, 1) - 0.5 lands in [-0.5, 0.5).
    assert np.all(delta >= -0.5)
    assert np.all(delta < 0.5)
    restored = dq.inverse_transform(noised.copy())
    # Compare to the original integers, not np.rint(noised).
    np.testing.assert_allclose(restored[:, [0, 2]], X[:, [0, 2]])
    np.testing.assert_allclose(restored[:, 1], X[:, 1])


def test_dequant_round_inverse_rounds_integer_columns(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff import dataset as tabdiff_data

    X = np.array([[1.2, 2.5, 3.6], [4.4, 5.5, 6.0]], dtype=np.float64)
    dq = tabdiff_data.dequantizer("round", int_col_idx_wrt_num=[0, 2], int_dequant_factor=0.0)
    out = dq.transform(X.copy())
    np.testing.assert_allclose(out, X)
    restored = dq.inverse_transform(out.copy())
    np.testing.assert_allclose(restored[:, 0], np.array([1.0, 4.0]))
    np.testing.assert_allclose(restored[:, 2], np.array([4.0, 6.0]))
    np.testing.assert_allclose(restored[:, 1], X[:, 1])
