"""Regression pins for AlphaPrecision(naive_only=True) result filtering."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd

from midst_toolkit.evaluation.quality.alpha_precision import AlphaPrecision


def test_naive_only_filters_after_iteration_without_mutating_during_loop() -> None:
    """naive_only must not ``del`` from the results dict while iterating it.

    Deleting during ``.items()`` raises ``RuntimeError: dictionary changed size
    during iteration`` and breaks Magic scoring, which uses ``naive_only=True``.
    """
    mixed_results = {
        "delta_precision_alpha_naive": 0.9,
        "delta_coverage_beta_naive": 0.4,
        "authenticity_naive": 0.7,
        "delta_precision_alpha_OC": 0.95,
        "delta_coverage_beta_OC": 0.5,
        "authenticity_OC": 0.6,
    }
    real = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 0.0, 1.0]})
    syn = pd.DataFrame({"a": [0.1, 1.1, 1.9], "b": [1.0, 0.0, 0.0]})

    with (
        patch(
            "midst_toolkit.evaluation.quality.alpha_precision.GenericDataLoader",
            side_effect=lambda frame: frame,
        ),
        patch(
            "midst_toolkit.evaluation.quality.alpha_precision.SynthcityAlphaPrecision"
        ) as synthcity_cls,
    ):
        synthcity_cls.return_value.evaluate.return_value = dict(mixed_results)
        scores = AlphaPrecision(naive_only=True).compute(real, syn)

    assert set(scores) == {
        "delta_precision_alpha_naive",
        "delta_coverage_beta_naive",
        "authenticity_naive",
    }
    assert scores["delta_precision_alpha_naive"] == 0.9
    assert scores["delta_coverage_beta_naive"] == 0.4
    assert scores["authenticity_naive"] == 0.7


def test_naive_only_false_keeps_all_reported_keys() -> None:
    mixed_results = {
        "delta_precision_alpha_naive": 0.9,
        "delta_precision_alpha_OC": 0.95,
    }
    frame = pd.DataFrame({"a": [0.0, 1.0], "b": [1.0, 0.0]})

    with (
        patch(
            "midst_toolkit.evaluation.quality.alpha_precision.GenericDataLoader",
            side_effect=lambda frame: frame,
        ),
        patch(
            "midst_toolkit.evaluation.quality.alpha_precision.SynthcityAlphaPrecision"
        ) as synthcity_cls,
    ):
        synthcity_cls.return_value.evaluate.return_value = dict(mixed_results)
        scores = AlphaPrecision(naive_only=False).compute(frame, frame)

    assert scores == mixed_results
