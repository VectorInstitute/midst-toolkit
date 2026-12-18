"""Read-only cross-check of the December TabSyn tables against the model list."""

import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROJECT = Path("/projects/midst-experiments/tabsyn_diabets")
INDEX = ROOT / ".worklog/2026-12-18-models.tsv"
METRICS = (
    "avg ks",
    "avg tvd",
    "corr_mat_diff",
    "mutual_inf_diff",
    "delta_precision_alpha_OC",
    "delta_coverage_beta_OC",
    "authenticity_OC",
)
BETAS = {"0.01", "0.001"}


def read_table(path):
    """Read a tab-separated table with column names."""
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def require(condition, context):
    """Identify the offending artifact when a consistency check fails."""
    if not condition:
        raise ValueError(str(context))


def check(mode, folder, models):
    """Reconcile one stopping mode and return whether all results are available."""
    group = [m for m in models if m["mode"] == mode]
    expected = {(str(n), beta) for n in range(1, 11) for beta in BETAS}
    require(len(group) == 20 and {(m["split"], m["max_beta"]) for m in group} == expected, mode)
    reports = {}
    for model in group:
        path = PROJECT / model["expected_quality_report"]
        if not path.is_file():
            continue
        r = json.loads(path.read_text())
        for key in ("training_task", "split", "max_beta"):
            require(str(r[key]) == model[key], (path, key))
        require(str(r["epoch"]) == model["diffusion_selected_epoch"], path)
        require((PROJECT / model["checkpoint"]).samefile(r["checkpoint"]), path)
        require((PROJECT / model["synthetic_csv"]).samefile(r["synth"]), path)
        require(r["n_real_train"] == r["n_synth"] == 10000, path)
        require(all(math.isfinite(r["metrics"][k]) for k in METRICS), path)
        reports[r["training_task"]] = r
    print(f"{mode}  {len(reports)}/20 valid reports")
    if len(reports) < 20:
        return False
    if any(not (folder / name).is_file() for name in ("per_checkpoint.tsv", "summary.tsv", "std.tsv")):
        print(f"Waiting for tables in {folder}")
        return False
    detail = read_table(folder / "per_checkpoint.tsv")
    require(len(detail) == 20 and {d["training_task"] for d in detail} == set(reports), folder)
    for row in detail:
        r = reports[row["training_task"]]
        for key in ("split", "max_beta", "epoch", "n_synth", "n_real_train"):
            require(row[key] == str(r[key]), (row["training_task"], key))
        require(int(row["oc_replacements"]) == sum(r["oc_replacements"].values()), row["training_task"])
        for key in METRICS:
            require(float(row[key.replace(" ", "_")]) == r["metrics"][key], (key, r["training_task"]))
    for name, stat in (("summary.tsv", statistics.mean), ("std.tsv", statistics.stdev)):
        table = read_table(folder / name)
        require(len(table) == 2 and {r["max_beta"] for r in table} == BETAS, name)
        for row in table:
            subset = [r for r in reports.values() if str(r["max_beta"]) == row["max_beta"]]
            require(len(subset) == int(row["n"]) == 10, name)
            for key in METRICS:
                expected_value = stat(r["metrics"][key] for r in subset)
                actual = float(row[key.replace(" ", "_")])
                require(math.isclose(actual, expected_value, abs_tol=5.1e-9, rel_tol=0), (name, key))
    print(f"PASS  {folder}  20 rows, seven metrics, both beta means and sample deviations")
    return True


if __name__ == "__main__":
    models = read_table(INDEX)
    require(len(models) == 40 and len({m["training_task"] for m in models}) == 40, INDEX)
    quality = PROJECT / "quality"
    full = check("no_early_stop", quality, models)
    early = check("early_stopping", quality / "early_stopping", models)
    raise SystemExit(0 if full and early else 2)
