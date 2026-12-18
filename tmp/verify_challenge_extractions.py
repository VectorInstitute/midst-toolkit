#!/usr/bin/env python3
"""Independent checker for MIDST challenge extractions (read-only on /projects)."""

from __future__ import annotations

import filecmp
import json
import sys
from pathlib import Path

DATA_ROOT = Path("/projects/aieng/midst_competition/data")
HOME = Path("~/midsct_competition_challenge_data").expanduser()

FAMILIES = {
    "tabddpm": ("tabddpm", "tabddpm_round2", "tabddpm_round3", "tabddpm_wb"),
    "tabsyn": ("tabsyn", "tabsyn_round2", "tabsyn_wb"),
    "clavaddpm": ("clavaddpm", "clavaddpm_round2", "clavaddpm_wb"),
}
SAMPLES_SOURCES = ("challenge_with_id.csv", "challenge.csv")
LABEL = "challenge_label.csv"
OUT_SAMPLES = "challenge_with_id.csv"

BUNDLES = [
    ("tabddpm_white_box_mapping.json", "tabddpm_white_box_challenge_only", "tabddpm"),
    ("tabddpm_black_box_mapping.json", "tabddpm_black_box_challenge_only", "tabddpm"),
    ("tabsyn_white_box_mapping.json", "tabsyn_white_box_challenge_only", "tabsyn"),
    ("tabsyn_black_box_mapping.json", "tabsyn_black_box_challenge_only", "tabsyn"),
    ("clavaddpm_white_box_mapping.json", "clavaddpm_white_box_challenge_only", "clavaddpm"),
    ("clavaddpm_black_box_mapping.json", "clavaddpm_black_box_challenge_only", "clavaddpm"),
]


def resolve_source(data_root: Path, family: str, model_id: str) -> tuple[Path | None, Path | None]:
    fallback_dir: Path | None = None
    fallback_samples: Path | None = None
    for name in FAMILIES[family]:
        model_dir = data_root / name / model_id
        if not model_dir.is_dir():
            continue
        samples = next((model_dir / s for s in SAMPLES_SOURCES if (model_dir / s).is_file()), None)
        label = model_dir / LABEL
        if samples and label.is_file():
            return model_dir, samples
        if fallback_dir is None:
            fallback_dir, fallback_samples = model_dir, samples
    return fallback_dir, fallback_samples


def count_data_rows(csv_path: Path) -> int:
    with csv_path.open() as f:
        return sum(1 for _ in f) - 1


def check_bundle(mapping_path: Path, out_root: Path, family: str) -> list[str]:
    failures: list[str] = []
    if not mapping_path.is_file():
        return [f"mapping missing: {mapping_path}"]
    if not out_root.is_dir():
        return [f"output tree missing: {out_root}"]

    mapping = json.loads(mapping_path.read_text())
    box = "white_box" if mapping_path.name.endswith("_white_box_mapping.json") else "black_box"
    dev, test = f"dev_{box}", f"eval_{box}"
    if set(mapping) != {dev, test}:
        return [f"expected splits {dev} and {test}, found {list(mapping)}"]
    for key in (dev, test):
        ids = mapping[key]
        if len(ids) != 20 or len(set(ids)) != 20:
            failures.append(f"{key}: expected 20 distinct models, found {len(set(ids))}")
    if set(mapping[dev]) & set(mapping[test]):
        failures.append("dev and eval model IDs overlap")

    for split_key, model_ids in mapping.items():
        out_split = out_root / split_key
        if not out_split.is_dir():
            failures.append(f"missing split dir: {out_split}")
            continue
        for model_id in model_ids:
            if not model_id.startswith(f"{family}_"):
                failures.append(f"{split_key}/{model_id}: bad prefix for {family}")
                continue
            dest_dir = out_split / model_id
            dest_samples, dest_label = dest_dir / OUT_SAMPLES, dest_dir / LABEL
            if not dest_samples.is_file() or not dest_label.is_file():
                failures.append(f"{split_key}/{model_id}: missing output csv pair")
                continue
            src_dir, src_samples = resolve_source(DATA_ROOT, family, model_id)
            if src_dir is None or src_samples is None:
                failures.append(f"{split_key}/{model_id}: no competition source")
                continue
            if not filecmp.cmp(src_samples, dest_samples, shallow=False):
                failures.append(f"{split_key}/{model_id}: samples mismatch vs {src_samples}")
            if not filecmp.cmp(src_dir / LABEL, dest_label, shallow=False):
                failures.append(f"{split_key}/{model_id}: label mismatch")
            if count_data_rows(dest_samples) != count_data_rows(dest_label):
                failures.append(f"{split_key}/{model_id}: row count mismatch")

    expected = sum(len(v) for v in mapping.values())
    found = len(list(out_root.glob("*/*/challenge_label.csv")))
    if found != expected:
        failures.append(f"model count: expected {expected}, found {found}")
    return failures


def main() -> int:
    print(f"HOME={HOME}\nDATA_ROOT={DATA_ROOT}")
    if not DATA_ROOT.is_dir():
        print("FAIL: data root missing", file=sys.stderr)
        return 2
    all_fail: list[str] = []
    for mapping_name, out_name, family in BUNDLES:
        print(f"\n## {out_name}")
        fails = check_bundle(HOME / mapping_name, HOME / out_name, family)
        if fails:
            print("FAIL")
            for x in fails:
                print(f"  - {x}")
            all_fail.extend(fails)
        else:
            mapping = json.loads((HOME / mapping_name).read_text())
            print(f"PASS ({sum(len(v) for v in mapping.values())} models)")
    print("\n=== SUMMARY ===")
    if all_fail:
        print(f"FAILED: {len(all_fail)} issues")
        return 1
    print("ALL BUNDLES PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())