"""Run the MIDST diabetes membership and encoding smoke checks."""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from examples.tabsyn.diabetes_data import CATEGORICAL, NUMERIC, ROOT, audit, digest, read_split, transform, vocabulary


def preflight(run: Path) -> None:
    """Check all splits, including unseen codes, validation isolation and a corrupted-label case."""
    data = ROOT / "data"
    info, _, _ = read_split(data, 1)
    encoder = vocabulary(data, info["column_names"])
    results = []
    destinations = set()
    for split in range(1, 11):
        report = audit(data, split)
        schema, train, validation = read_split(data, split)
        assert schema["column_names"] == info["column_names"]
        num, cat, scaler = transform(train, validation, encoder, 0)
        assert num["train"].shape == (10000, 8) and cat["train"].shape == (10000, 40)
        unseen = sum(len(set(validation[:, k]) - set(train[:, k])) for k in CATEGORICAL)
        assert unseen > 0
        if split == 1:
            changed = validation.copy()
            changed[:, NUMERIC] += 1000
            new_num, _, new_scaler = transform(train, changed, encoder, 0)
            np.testing.assert_array_equal(scaler.quantiles_, new_scaler.quantiles_)
            np.testing.assert_array_equal(num["train"], new_num["train"])
            assert not np.array_equal(num["test"], new_num["test"])
        destination = run / schema["name"]
        destinations.add(destination)
        report.update(unseen_codes=unseen, destination=str(destination))
        print(schema["name"], "membership and encoding PASS", unseen, "unseen codes")
        results.append(report)
    assert len(destinations) == 10
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        scratch = Path(tmp)
        shutil.copytree(data / "diabetes_1", scratch / "diabetes_1")
        shutil.copytree(data / "Info", scratch / "Info")
        label_file = scratch / "diabetes_1/challenge_label.csv"
        labels = pd.read_csv(label_file)
        labels.loc[0, "label"] = 1 - labels.loc[0, "label"]
        labels.to_csv(label_file, index=False)
        try:
            audit(scratch, 1)
        except ValueError as error:
            if str(error) != "Challenge membership mismatch":
                raise
            print("Flipped label rejected:", error)
        else:
            raise AssertionError("Flipped label accepted")
    result = {"vocabulary_sha256": digest(data / "diabetes_vocab/train.csv"), "splits": results}
    (run / "audit.json").write_text(json.dumps(result, indent=2))
    print("S1 and S2 PASS")


if __name__ == "__main__":
    preflight(Path(sys.argv[1]))
