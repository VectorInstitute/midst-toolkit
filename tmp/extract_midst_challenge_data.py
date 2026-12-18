#!/usr/bin/env python3
"""
Build mapping-shaped folders of challenge rows (with ids) and membership labels.

Reads a MIDST mapping JSON and, for each model id, locates the model directory under
the competition data tree, then copies:

  challenge_with_id.csv   (from challenge_with_id.csv or challenge.csv on disk)
  challenge_label.csv

into:

  <output_dir>/<mapping_key>/<model_id>/

Supports TabDDPM, TabSyn, and ClavaDDPM via --family (or auto-detect from model id prefix).

Never modifies competition source trees. Skips existing destination files (no overwrites).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

LABEL_FILE = "challenge_label.csv"
OUTPUT_SAMPLES_FILE = "challenge_with_id.csv"
OUTPUT_FILES = (OUTPUT_SAMPLES_FILE, LABEL_FILE)

FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    "tabddpm": {
        "search_dirs": (
            "tabddpm",
            "tabddpm_round2",
            "tabddpm_round3",
            "tabddpm_wb",
        ),
        "samples_sources": ("challenge_with_id.csv", "challenge.csv"),
    },
    "clavaddpm": {
        "search_dirs": (
            "clavaddpm",
            "clavaddpm_round2",
            "clavaddpm_wb",
        ),
        "samples_sources": ("challenge_with_id.csv", "challenge.csv"),
    },
    "tabsyn": {
        "search_dirs": (
            "tabsyn",
            "tabsyn_round2",
            "tabsyn_wb",
        ),
        "samples_sources": ("challenge_with_id.csv", "challenge.csv"),
    },
}

DEFAULT_DATA_ROOT = Path("/projects/aieng/midst_competition/data")
CHALLENGE_DATA_HOME = Path("~/midsct_competition_challenge_data")
DEFAULT_OUTPUT = CHALLENGE_DATA_HOME / "midst_challenge_only"


def normalize_path(path: Path) -> Path:
    p = path.expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    return p


def display_path(path: Path) -> str:
    return str(normalize_path(path))


def detect_family(mapping: dict[str, list[str]]) -> str | None:
    for ids in mapping.values():
        for model_id in ids:
            if model_id.startswith("tabddpm_"):
                return "tabddpm"
            if model_id.startswith("tabsyn_"):
                return "tabsyn"
            if model_id.startswith("clavaddpm_"):
                return "clavaddpm"
    return None


def default_mapping_for_family(family: str) -> Path:
    if family == "clavaddpm":
        return normalize_path(CHALLENGE_DATA_HOME / "clavaddpm_black_box_mapping.json")
    if family == "tabsyn":
        return normalize_path(CHALLENGE_DATA_HOME / "tabsyn_black_box_mapping.json")
    return DEFAULT_DATA_ROOT / "tabddpm_wb_mapping.json"


@dataclass
class ModelResult:
    mapping_key: str
    model_id: str
    status: str
    source_dir: str | None = None
    output_dir: str | None = None
    missing_files: list[str] | None = None
    message: str | None = None


def load_mapping(path: Path) -> dict[str, list[str]]:
    with path.open() as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    out: dict[str, list[str]] = {}
    for key, ids in raw.items():
        if not isinstance(ids, list):
            raise ValueError(f"Mapping key {key!r} must be a list of model folder names")
        out[key] = [str(x) for x in ids]
    return out


def resolve_samples_source(
    model_dir: Path, samples_sources: tuple[str, ...]
) -> Path | None:
    for name in samples_sources:
        path = model_dir / name
        if path.is_file():
            return path
    return None


def resolve_model_dir(
    data_root: Path,
    model_id: str,
    search_dirs: tuple[str, ...],
    samples_sources: tuple[str, ...],
) -> tuple[Path | None, str | None, Path | None]:
    """Returns (model_dir, search_root_name, resolved_samples_source_path)."""
    fallback: tuple[Path, str] | None = None
    for search_name in search_dirs:
        candidate = data_root / search_name / model_id
        if not candidate.is_dir():
            continue
        samples = resolve_samples_source(candidate, samples_sources)
        label = candidate / LABEL_FILE
        if samples is not None and label.is_file():
            return candidate, search_name, samples
        if fallback is None:
            fallback = (candidate, search_name)
    if fallback is not None:
        candidate, search_name = fallback
        return candidate, search_name, resolve_samples_source(candidate, samples_sources)
    return None, None, None


def existing_outputs(dest_dir: Path) -> list[str]:
    return [name for name in OUTPUT_FILES if (dest_dir / name).is_file()]


def copy_challenge_files(
    source_dir: Path,
    samples_src: Path | None,
    dest_dir: Path,
    dry_run: bool,
) -> tuple[list[str], list[str]]:
    missing: list[str] = []
    skipped: list[str] = []

    label_src = source_dir / LABEL_FILE
    label_dst = dest_dir / LABEL_FILE
    if not label_src.is_file():
        missing.append(LABEL_FILE)
    elif label_dst.is_file():
        skipped.append(LABEL_FILE)
    elif not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(label_src, label_dst)

    samples_dst = dest_dir / OUTPUT_SAMPLES_FILE
    if samples_src is None or not samples_src.is_file():
        missing.append(OUTPUT_SAMPLES_FILE)
    elif samples_dst.is_file():
        skipped.append(OUTPUT_SAMPLES_FILE)
    elif not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(samples_src, samples_dst)

    return missing, skipped


def build_layout(
    mapping_path: Path,
    data_root: Path,
    output_dir: Path,
    family: str,
    *,
    dry_run: bool,
) -> list[ModelResult]:
    spec = FAMILIES[family]
    search_dirs: tuple[str, ...] = spec["search_dirs"]
    samples_sources: tuple[str, ...] = spec["samples_sources"]

    mapping = load_mapping(mapping_path)
    results: list[ModelResult] = []

    for mapping_key, model_ids in mapping.items():
        for model_id in model_ids:
            source_dir, search_root, samples_src = resolve_model_dir(
                data_root, model_id, search_dirs, samples_sources
            )
            dest_dir = output_dir / mapping_key / model_id

            if source_dir is None:
                results.append(
                    ModelResult(
                        mapping_key=mapping_key,
                        model_id=model_id,
                        status="not_found",
                        message=f"No folder under {', '.join(search_dirs)} in {data_root}",
                    )
                )
                continue

            already = existing_outputs(dest_dir)
            if len(already) == len(OUTPUT_FILES):
                results.append(
                    ModelResult(
                        mapping_key=mapping_key,
                        model_id=model_id,
                        status="skipped_exists",
                        source_dir=str(source_dir),
                        output_dir=str(dest_dir),
                        message="Destination challenge files already present (not overwritten)",
                    )
                )
                continue

            missing, skipped = copy_challenge_files(
                source_dir, samples_src, dest_dir, dry_run=dry_run
            )
            if missing:
                results.append(
                    ModelResult(
                        mapping_key=mapping_key,
                        model_id=model_id,
                        status="missing_files",
                        source_dir=str(source_dir),
                        output_dir=str(dest_dir),
                        missing_files=missing,
                        message=f"Under {search_root}; missing: {', '.join(missing)}",
                    )
                )
                continue

            src_name = samples_src.name if samples_src else "?"
            if skipped and not dry_run and len(skipped) < len(OUTPUT_FILES):
                status = "copied_partial"
                message = (
                    f"From {search_root}/{model_id} "
                    f"(samples source: {src_name}); left existing: {', '.join(skipped)}"
                )
            elif skipped and dry_run:
                status = "dry_run"
                message = f"Would skip existing: {', '.join(skipped)}"
            else:
                status = "dry_run" if dry_run else "copied"
                message = f"From {search_root}/{model_id} (samples source: {src_name})"

            results.append(
                ModelResult(
                    mapping_key=mapping_key,
                    model_id=model_id,
                    status=status,
                    source_dir=str(source_dir),
                    output_dir=str(dest_dir),
                    message=message,
                )
            )

    return results


def write_manifest(
    output_dir: Path,
    mapping_path: Path,
    family: str,
    results: list[ModelResult],
    dry_run: bool,
) -> tuple[Path, bool]:
    spec = FAMILIES[family]
    manifest = {
        "family": family,
        "mapping_file": display_path(mapping_path),
        "search_dirs": list(spec["search_dirs"]),
        "samples_sources": list(spec["samples_sources"]),
        "output_files": list(OUTPUT_FILES),
        "dry_run": dry_run,
        "models": [asdict(r) for r in results],
    }
    path = output_dir / "manifest.json"
    wrote = False
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_text(json.dumps(manifest, indent=2) + "\n")
            wrote = True
    return path, wrote


def print_summary(results: list[ModelResult]) -> int:
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    for status in sorted(counts):
        print(f"{status}: {counts[status]}")

    problems = [r for r in results if r.status in {"not_found", "missing_files"}]
    if problems:
        print("\nProblems:", file=sys.stderr)
        for r in problems:
            print(f"  {r.mapping_key}/{r.model_id}: {r.message}", file=sys.stderr)
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=sorted(FAMILIES), help="Model family (else auto-detect)")
    p.add_argument("--mapping", type=Path, help="Mapping JSON")
    p.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"Competition data root (default: {DEFAULT_DATA_ROOT})",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        help="Output tree root (default: ~/midsct_competition_challenge_data/...)",
    )
    p.add_argument("--dry-run", action="store_true", help="Report only; do not copy")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = normalize_path(args.data_root)

    mapping_path = (
        normalize_path(args.mapping)
        if args.mapping is not None
        else None
    )

    if mapping_path is None:
        if args.family is None:
            print("Pass --mapping or --family to pick a default mapping file.", file=sys.stderr)
            return 2
        mapping_path = default_mapping_for_family(args.family)

    for label, p in (("mapping", mapping_path), ("data-root", data_root)):
        if str(p).startswith("/fs02/"):
            print(f"Use /projects/... or ~/... for --{label}, not /fs02: {p}", file=sys.stderr)
            return 2

    if not mapping_path.is_file():
        print(f"Mapping file not found: {display_path(mapping_path)}", file=sys.stderr)
        return 2
    if not data_root.is_dir():
        print(f"Data root not found: {display_path(data_root)}", file=sys.stderr)
        return 2

    mapping = load_mapping(mapping_path)
    family = args.family or detect_family(mapping)
    if family is None:
        print("Could not detect family from model ids; pass --family.", file=sys.stderr)
        return 2
    if family not in FAMILIES:
        print(f"Unsupported family: {family}", file=sys.stderr)
        return 2

    if args.output_dir is not None:
        output_dir = normalize_path(args.output_dir)
    else:
        output_dir = normalize_path(CHALLENGE_DATA_HOME / f"{family}_black_box_challenge_only")

    results = build_layout(
        mapping_path, data_root, output_dir, family, dry_run=args.dry_run
    )
    manifest_path, manifest_wrote = write_manifest(
        output_dir, mapping_path, family, results, dry_run=args.dry_run
    )
    if not args.dry_run:
        if manifest_wrote:
            print(f"Wrote manifest: {display_path(manifest_path)}")
        elif manifest_path.is_file():
            print(f"Manifest left unchanged: {display_path(manifest_path)}")
    else:
        print(f"Dry run — no files written under {display_path(output_dir)}")

    return print_summary(results)


if __name__ == "__main__":
    raise SystemExit(main())