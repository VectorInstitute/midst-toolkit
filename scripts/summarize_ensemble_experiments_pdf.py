#!/usr/bin/env python3
"""Mean ± SE from Ensemble Experiments.pdf (n=3 seeds unless noted)."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def se_stats(values: Iterable[float]) -> tuple[float, float, int]:
    arr = np.array(list(values), dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return mean, float("nan"), n
    se = float(arr.std(ddof=1) / math.sqrt(n))
    return mean, se, n


def row(setting: str, vals: list[float], pdf_se: float | None = None) -> str:
    mean, se, n = se_stats(vals)
    pdf = f" (PDF SE={pdf_se:.4g})" if pdf_se is not None else ""
    return f"| {setting} | {vals[0]:.6g} | {vals[1]:.6g} | {vals[2]:.6g} | {mean:.6g} ± {se:.6g} (n={n}){pdf} |"


def main() -> None:
    lines = [
        "# Ensemble Experiments — mean ± SE",
        "",
        "SE = sample SD (ddof=1) / √n over seeds **42, 43, 44** unless noted.",
        "Values transcribed from `Ensemble Experiments.pdf`.",
        "",
    ]

    sections = [
        (
            "Batch size — Berka (MIA success rate)",
            [
                ("2048", [0.14, 0.185, 0.176], 0.013),
                ("4096", [0.1795, 0.19, 0.2145], 0.010),
                ("8192", [0.1515, 0.203, 0.164], 0.016),
            ],
        ),
        (
            "Batch size — Diabetes",
            [
                ("2048", [0.28266, 0.2786666666666667, 0.2726666666666667], 0.0029041664239),
                ("4096", [0.281, 0.282, 0.2613333333333333], 0.0067),
                ("8192", [0.28666, 0.244, 0.2786666666666667], 0.013092717984),
            ],
        ),
        (
            "Training size — Berka",
            [
                ("10k", [0.2265, 0.2485, 0.2455], 0.0056003),
                ("20k", [0.215, 0.181, 0.2073], 0.00840045),
            ],
        ),
        (
            "Training size — Diabetes",
            [
                ("1k", [0.3226666666666666, 0.4033333333333333, 0.37066666666666664], 0.02342626994),
                ("5k", [0.346, 0.30133333333333334, 0.356], 0.01680534894),
                ("10k", [0.281, 0.282, 0.2613333333333333], 0.0067),
                ("15k", [0.194, 0.1733333333333333, 0.202], 0.0085403906),
                ("20k", [0.18133333333333335, 0.15933333333333333, 0.17266666666666666], 0.006398302244),
            ],
        ),
    ]

    for title, rows in sections:
        lines += [f"## {title}", "", "| Setting | s42 | s43 | s44 | Mean ± SE |", "| --- | ---: | ---: | ---: | --- |"]
        for setting, vals, pdf_se in rows:
            lines.append(row(setting, vals, pdf_se))
        lines.append("")

    # Berka distribution knowledge: 3 runs ≈ seeds 42, 43, 44
    lines += ["## Distribution knowledge — Berka (3 runs)", ""]
    conditions = [
        "Disjoint Accounts",
        "Disjoint Time Windows",
        "Noisy adversary (uniform)",
        "Same marginal (statistics synthesis)",
    ]
    non_iid = {
        "Disjoint Accounts": [18.9, 20.3, 19.9],
        "Disjoint Time Windows": [12.0, 10.8, 15.0],
        "Noisy adversary (uniform)": [14.5, 11.2, 10.8],
        "Same marginal (statistics synthesis)": [17.7, 15.8, 18.7],  # run2: 0.158 → 15.8%
    }
    iid = {
        "Disjoint Accounts": [20.2, 20.9, 21.9],
        "Disjoint Time Windows": [17.9, 19.3, 21.2],
        "Noisy adversary (uniform)": [17.0, 20.2, 21.8],
        "Same marginal (statistics synthesis)": [17.4, 19.2, 18.5],
    }
    pdf_non = [0.4163, 1.249, 1.1724, 0.8505]
    pdf_iid = [0.4933, 0.9563, 1.4111, 0.5239]
    pdf_mean_non = [19.7, 12.6, 12.1667, 17.4]
    pdf_mean_iid = [21.0, 19.4667, 19.6667, 18.3667]

    lines += [
        "| Condition | Non-IID mean ± SE | IID mean ± SE |",
        "| --- | --- | --- |",
    ]
    for i, cond in enumerate(conditions):
        mn, sen, _ = se_stats(non_iid[cond])
        mi, sei, _ = se_stats(iid[cond])
        lines.append(
            f"| {cond} | {mn:.4f} ± {sen:.4f} (PDF {pdf_mean_non[i]:.4g}±{pdf_non[i]:.4g}) | "
            f"{mi:.4f} ± {sei:.4f} (PDF {pdf_mean_iid[i]:.4g}±{pdf_iid[i]:.4g}) |"
        )
    lines.append("")

    # Diabetes distribution — 3 runs (PDF reports %)
    lines += ["## Distribution knowledge — Diabetes (3 runs, %)", ""]
    di_non_stats = [27.66, 29.0, 26.53]
    di_iid_stats = [27.53, 26.26, 26.13]
    di_non_noisy = [12.06, 18.06, 14.53]
    di_iid_noisy = [27.0, 27.0, 26.93]
    for label, vals, pdf_m, pdf_se in [
        ("Statistics-based synthesis (Non-IID)", di_non_stats, 27.73, 0.7139),
        ("Statistics-based synthesis (IID)", di_iid_stats, 26.64, 0.4466),
        ("Noisy adversary (Non-IID)", di_non_noisy, 14.88, 1.741),
        ("Noisy adversary (IID)", di_iid_noisy, 26.97, 0.0233),
    ]:
        mean, se, n = se_stats(vals)
        lines.append(f"- **{label}:** {mean:.4f} ± {se:.4f} (PDF {pdf_m} ± {pdf_se})")
    lines.append("")

    # global max SE
    all_se: list[tuple[float, str]] = []
    for title, rows in sections:
        for setting, vals, _ in rows:
            _, se, _ = se_stats(vals)
            all_se.append((se, f"{title} / {setting}"))
    for cond in conditions:
        _, se, _ = se_stats(non_iid[cond])
        all_se.append((se, f"Berka Non-IID / {cond}"))
        _, se, _ = se_stats(iid[cond])
        all_se.append((se, f"Berka IID / {cond}"))
    for label, vals in [
        ("Diabetes stats Non-IID", di_non_stats),
        ("Diabetes stats IID", di_iid_stats),
        ("Diabetes noisy Non-IID", di_non_noisy),
        ("Diabetes noisy IID", di_iid_noisy),
    ]:
        _, se, _ = se_stats(vals)
        all_se.append((se, label))

    all_se.sort(reverse=True)
    lines += [
        "## Max SE (recalculated)",
        "",
        f"1. **{all_se[0][1]}** — SE = {all_se[0][0]:.6g}",
        f"2. **{all_se[1][1]}** — SE = {all_se[1][0]:.6g}",
        "",
    ]

    path = "/h/behnzaman/midst-toolkit/ensemble_experiments_summary.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {path}")
    print(f"Max SE: {all_se[0][0]:.6g} at {all_se[0][1]}")


if __name__ == "__main__":
    main()
