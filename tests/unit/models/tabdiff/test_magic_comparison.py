"""Independent saved-report cases for the completed 8000-epoch Magic comparison gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration.models.tabdiff.check_magic_comparison import validate_report


@pytest.fixture
def report() -> dict:
    # A worked 8000-epoch run saves at each 2000-epoch evaluation, plus both best bundles.
    names = [
        "best_ema_model_1.5_5001.pt",
        "best_model_1.4_6001.pt",
        "ema_model_2000.pt",
        "ema_model_4000.pt",
        "ema_model_6000.pt",
        "ema_model_8000.pt",
        "model_2000.pt",
        "model_4000.pt",
        "model_6000.pt",
        "model_8000.pt",
    ]
    return {
        "checkpoint_names_equal": True,
        "left_checkpoints": names.copy(),
        "right_checkpoints": names.copy(),
        "weights_equal": True,
        "samples_equal": True,
        "checkpoints": [
            {"file": name, "matched": 3, "mismatches": [], "only_left": [], "only_right": [], "max_abs": 0.0}
            for name in names
        ],
        "files": [
            {"file": name, "exists": [True, True], "sha256": ["01" * 32, "01" * 32]}
            for name in (
                "processed/train.csv",
                "processed/test.csv",
                "eval/samples.csv",
                "eval/real_rows.csv",
                "eval/quality.json",
                "eval/tabdiff/metrics.json",
            )
        ],
        "quality_diffs": [],
        "metrics_diffs": [],
    }


def test_accepts_complete_nonempty_report(report: dict) -> None:
    assert validate_report(report) == 10


def test_rejects_vacuous_weight_equality(report: dict) -> None:
    # Reproduce all([]) with two empty inventories, despite every summary flag being true.
    report.update(left_checkpoints=[], right_checkpoints=[], checkpoints=[])
    with pytest.raises(ValueError, match="nonempty"):
        validate_report(report)


@pytest.mark.parametrize("name", ["best_ema_model_1.5_5001.pt", "best_model_1.4_6001.pt", "model_8000.pt"])
def test_rejects_required_checkpoint_missing_from_both_runs(report: dict, name: str) -> None:
    for field in ("left_checkpoints", "right_checkpoints"):
        report[field].remove(name)
    report["checkpoints"] = [row for row in report["checkpoints"] if row["file"] != name]
    with pytest.raises(ValueError):
        validate_report(report)


@pytest.mark.parametrize("epoch", ["4000", "8001", "not-an-epoch"])
def test_rejects_best_checkpoint_outside_the_long_run(report: dict, epoch: str) -> None:
    name = f"best_ema_model_1.5_{epoch}.pt"
    report["left_checkpoints"][0] = name
    report["right_checkpoints"][0] = name
    report["checkpoints"][0]["file"] = name
    with pytest.raises(ValueError, match="best_ema_model"):
        validate_report(report)


@pytest.mark.parametrize("mutation", ["different_names", "duplicate_names", "missing_row", "duplicate_row"])
def test_rejects_inconsistent_checkpoint_coverage(report: dict, mutation: str) -> None:
    if mutation == "different_names":
        report["right_checkpoints"][0] = "best_ema_model_1.6_5002.pt"
    elif mutation == "duplicate_names":
        report["left_checkpoints"].append(report["left_checkpoints"][0])
        report["right_checkpoints"].append(report["right_checkpoints"][0])
    elif mutation == "missing_row":
        report["checkpoints"].pop()
    else:
        report["checkpoints"][-1] = report["checkpoints"][0].copy()
    with pytest.raises(ValueError):
        validate_report(report)


@pytest.mark.parametrize("count", [0, -1, True, "164"])
def test_rejects_invalid_match_counts(report: dict, count: object) -> None:
    report["checkpoints"][0]["matched"] = count
    with pytest.raises(ValueError, match="positive integer"):
        validate_report(report)


@pytest.mark.parametrize("field", ["mismatches", "only_left", "only_right"])
def test_rejects_mismatches_even_when_summary_says_equal(report: dict, field: str) -> None:
    report["checkpoints"][0][field] = ["denoise_fn.weight"]
    with pytest.raises(ValueError, match=field):
        validate_report(report)


@pytest.mark.parametrize("difference", [0.01, float("nan"), float("inf"), False])
def test_rejects_nonzero_or_invalid_max_difference(report: dict, difference: object) -> None:
    report["checkpoints"][0]["max_abs"] = difference
    with pytest.raises(ValueError, match="max_abs"):
        validate_report(report)


@pytest.mark.parametrize("flag", ["checkpoint_names_equal", "weights_equal", "samples_equal"])
@pytest.mark.parametrize("value", [False, 1, "true"])
def test_rejects_false_or_nonboolean_summary_flags(report: dict, flag: str, value: object) -> None:
    report[flag] = value
    with pytest.raises(ValueError, match=flag):
        validate_report(report)


@pytest.mark.parametrize("field", ["quality_diffs", "metrics_diffs"])
@pytest.mark.parametrize("value", [[{"key": "score", "left": 0.9, "right": 0.8}], None, {}])
def test_rejects_nonempty_or_malformed_score_differences(report: dict, field: str, value: object) -> None:
    report[field] = value
    with pytest.raises(ValueError, match=field):
        validate_report(report)


@pytest.mark.parametrize("field", ["weights_equal", "quality_diffs", "checkpoints", "files"])
def test_rejects_missing_evidence_fields(report: dict, field: str) -> None:
    del report[field]
    with pytest.raises(ValueError):
        validate_report(report)


@pytest.mark.parametrize(
    "mutation", ["missing_row", "duplicate_row", "absent_files", "null_hashes", "different_hashes"]
)
def test_rejects_missing_or_different_artifact_evidence(report: dict, mutation: str) -> None:
    if mutation == "missing_row":
        report["files"].pop()
    elif mutation == "duplicate_row":
        report["files"][-1] = report["files"][0].copy()
    elif mutation == "absent_files":
        report["files"][0]["exists"] = [False, False]
    elif mutation == "null_hashes":
        report["files"][0]["sha256"] = [None, None]
    else:
        report["files"][0]["sha256"][1] = "02" * 32
    with pytest.raises(ValueError):
        validate_report(report)


@pytest.mark.parametrize("valid", [True, False])
def test_cli_exit_status_and_report_preservation(report: dict, tmp_path: Path, valid: bool) -> None:
    report["weights_equal"] = valid
    path = tmp_path / "compare.json"
    original = json.dumps(report).encode()
    path.write_bytes(original)
    result = subprocess.run(
        [sys.executable, "-O", "-m", "tests.integration.models.tabdiff.check_magic_comparison", str(path)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == (0 if valid else 1)
    assert ("PASS:" in result.stdout) if valid else ("FAIL:" in result.stderr)
    assert path.read_bytes() == original
