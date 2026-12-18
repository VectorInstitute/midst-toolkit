"""Validate saved comparison evidence for the 8000-epoch Magic pair, without writing artifacts."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path


PERIODIC_CHECKPOINTS = {
    f"{prefix}_{epoch}.pt" for prefix in ("model", "ema_model") for epoch in (2000, 4000, 6000, 8000)
}
ARTIFACT_FILES = {
    "processed/train.csv",
    "processed/test.csv",
    "eval/samples.csv",
    "eval/real_rows.csv",
    "eval/quality.json",
    "eval/tabdiff/metrics.json",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _checkpoint_names(report: dict) -> list[str]:
    for side in ("left_checkpoints", "right_checkpoints"):
        names = report.get(side)
        _require(isinstance(names, list) and bool(names), f"{side} must be a nonempty list")
        _require(all(isinstance(name, str) for name in names), f"{side} must contain filenames")
        _require(len(names) == len(set(names)), f"{side} contains duplicate filenames")
    names = report["left_checkpoints"]
    _require(names == report["right_checkpoints"], "checkpoint inventories differ")
    _require(set(names) >= PERIODIC_CHECKPOINTS, "required periodic checkpoints are missing")
    best_names = set()
    for prefix in ("best_model", "best_ema_model"):
        matches = [name for name in names if name.startswith(f"{prefix}_")]
        _require(len(matches) == 1, f"expected exactly one {prefix} checkpoint")
        match = re.fullmatch(rf"{prefix}_[^/]+_(\d+)\.pt", matches[0])
        _require(match is not None, f"invalid {prefix} filename")
        _require(4000 < int(match[1]) <= 8000, f"{prefix} epoch must be between 4001 and 8000")
        best_names.add(matches[0])
    _require(set(names) == PERIODIC_CHECKPOINTS | best_names, "unexpected checkpoint inventory")
    return names


def _check_checkpoint_rows(report: dict, names: list[str]) -> None:
    rows = report.get("checkpoints")
    _require(isinstance(rows, list) and len(rows) == len(names), "checkpoint comparison rows are incomplete")
    seen = set()
    for row in rows:
        _require(isinstance(row, dict), "checkpoint comparison row must be an object")
        name = row.get("file")
        _require(isinstance(name, str) and name in names and name not in seen, "invalid or duplicate checkpoint row")
        seen.add(name)
        count = row.get("matched")
        _require(type(count) is int and count > 0, f"{name}: matched count must be a positive integer")
        for field in ("mismatches", "only_left", "only_right"):
            _require(row.get(field) == [], f"{name}: {field} must be an explicitly empty list")
        difference = row.get("max_abs")
        _require(
            type(difference) in (int, float) and math.isfinite(difference) and difference == 0,
            f"{name}: max_abs must be finite and zero",
        )


def _check_artifact_rows(report: dict) -> None:
    rows = report.get("files")
    _require(isinstance(rows, list) and len(rows) == len(ARTIFACT_FILES), "artifact comparison rows are incomplete")
    seen = set()
    for row in rows:
        _require(isinstance(row, dict), "artifact comparison row must be an object")
        name = row.get("file")
        _require(
            isinstance(name, str) and name in ARTIFACT_FILES and name not in seen, "invalid or duplicate artifact row"
        )
        seen.add(name)
        exists = row.get("exists")
        _require(
            isinstance(exists, list) and len(exists) == 2 and all(value is True for value in exists),
            f"{name}: both artifacts must exist",
        )
        hashes = row.get("sha256")
        _require(
            isinstance(hashes, list)
            and len(hashes) == 2
            and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes)
            and hashes[0] == hashes[1],
            f"{name}: SHA-256 digests must be valid and identical",
        )


def validate_report(report: object) -> int:
    """Reject incomplete or contradictory evidence; return the number of checkpoint pairs.

    Match counts and hashes are checked as recorded. This does not reload weights,
    recompute hashes, or independently verify individual checkpoint components.
    """
    _require(isinstance(report, dict), "comparison report must be an object")
    names = _checkpoint_names(report)
    _check_checkpoint_rows(report, names)
    _check_artifact_rows(report)
    for flag in ("checkpoint_names_equal", "weights_equal", "samples_equal"):
        _require(report.get(flag) is True, f"{flag} must be true")
    for field in ("quality_diffs", "metrics_diffs"):
        _require(report.get(field) == [], f"{field} must be an explicitly empty list")
    return len(names)


def main(argv: list[str] | None = None) -> int:
    """Read a comparison report and return a failing exit status for invalid evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="path to the saved compare.json")
    args = parser.parse_args(argv)
    try:
        count = validate_report(json.loads(args.report.read_text()))
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: {count} checkpoint pairs; samples, quality, metrics, and artifact hashes match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
