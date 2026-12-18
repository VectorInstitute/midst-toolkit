#!/usr/bin/env python3
"""Summarize MIDST ICLR Rebuttal PDF tables: mean ± SE across seeds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Table:
    title: str
    metric: str
    setting_names: list[str]
  # rows: list of (seed_label, values); None = missing
    rows: list[tuple[str, list[float | None]]]


def stats(values: Iterable[float | None]) -> tuple[float, float, float, int]:
    v = [x for x in values if x is not None and not math.isnan(x)]
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    arr = np.array(v, dtype=float)
    mean = float(arr.mean())
    if n == 1:
        return mean, float("nan"), float("nan"), n
    std = float(arr.std(ddof=1))
    se = std / math.sqrt(n)
    return mean, std, se, n


def format_mean_se(mean: float, se: float, n: int) -> str:
    if n == 0 or math.isnan(mean):
        return "—"
    if n == 1 or math.isnan(se):
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {se:.4f} (n={n})"


def render_table(table: Table) -> str:
    lines = [
        f"### {table.title}",
        f"**Metric:** {table.metric}",
        "",
        "| Setting | Mean ± SE |",
        "| --- | --- |",
    ]
    for setting, name in enumerate(table.setting_names):
        col = [row[1][setting] if setting < len(row[1]) else None for row in table.rows]
        mean, _, se, n = stats(col)
        lines.append(f"| {name} | {format_mean_se(mean, se, n)} |")
    lines.append("")
    lines.append("<details><summary>Per-seed values</summary>")
    lines.append("")
    header = "| Seed | " + " | ".join(table.setting_names) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join(["---:"] * len(table.setting_names)) + " |")
    for seed, vals in table.rows:
        cells = []
        for i, name in enumerate(table.setting_names):
            v = vals[i] if i < len(vals) else None
            cells.append("—" if v is None else f"{v:.4f}")
        lines.append(f"| {seed} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("</details>")
    lines.append("")
    return "\n".join(lines)


def dcr_row(label: str, mean: float, std_reported: float, n: int = 4) -> str:
    se = std_reported / math.sqrt(n) if n > 1 else float("nan")
    return f"| {label} | {mean:.4f} | {std_reported:.4f} | {se:.4f} |"


def latex_cell(mean: float, se: float, n: int) -> str:
    if n == 0 or math.isnan(mean):
        return "---"
    if n == 1 or math.isnan(se):
        return f"${mean:.4f}$ (n={n})"
    return f"${mean:.4f} \\pm {se:.4f}$ (n={n})"


def latex_setting(name: str) -> str:
    if name.startswith("|S|="):
        size = name.split("=", 1)[1]
        size = size.replace("K", r"\text{K}").replace("*", r"$^{*}$")
        return rf"$|S| = {size}$"
    escaped = name.replace("_", r"\_")
    escaped = escaped.replace("K", r"\text{K}")
    escaped = escaped.replace("*", r"$^{*}$")
    return escaped


def latex_single_column_table(
    setting_header: str,
    metric_header: str,
    caption: str,
    setting_names: list[str],
    rows: list[tuple[str, list[float | None]]],
) -> str:
    ncol = 1 + 1
    colspec = " ".join(["c"] * ncol)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\color{blue}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\hline",
        f"{setting_header} & {metric_header} \\\\",
        r"\hline",
    ]
    for i, name in enumerate(setting_names):
        col = [row[1][i] if i < len(row[1]) else None for row in rows]
        mean, _, se, n = stats(col)
        lines.append(f"{latex_setting(name)} & {latex_cell(mean, se, n)} \\\\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def latex_two_column_table(
    setting_header: str,
    col2_header: str,
    col3_header: str,
    caption: str,
    setting_names: list[str],
    rows2: list[tuple[str, list[float | None]]],
    rows3: list[tuple[str, list[float | None]]],
) -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\color{blue}",
        r"\begin{tabular}{c c c}",
        r"\hline",
        f"{setting_header} & {col2_header} & {col3_header} \\\\",
        r"\hline",
    ]
    for i, name in enumerate(setting_names):
        col2 = [row[1][i] if i < len(row[1]) else None for row in rows2]
        col3 = [row[1][i] if i < len(row[1]) else None for row in rows3]
        m2, _, se2, n2 = stats(col2)
        m3, _, se3, n3 = stats(col3)
        lines.append(
            f"{latex_setting(name)} & {latex_cell(m2, se2, n2)} & {latex_cell(m3, se3, n3)} \\\\"
        )
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    timestep_cols = ["10", "20", "50", "80", "100", "500", "1K", "2K*", "3K", "4K"]

    tables: list[Table] = [
        Table(
            "TabDDPM · Diabetes · Timestep sweep",
            "WB TPR @ 10% FPR",
            timestep_cols,
            [
                ("1", [0.543, 0.560, 0.533, 0.537, 0.533, 0.527, 0.547, 0.560, 0.563, 0.177]),
                ("2", [0.533, 0.533, 0.547, 0.410, 0.553, 0.537, 0.537, 0.533, 0.403, 0.217]),
                ("3", [0.543, 0.573, 0.560, 0.543, 0.557, 0.533, 0.540, 0.527, 0.453, 0.167]),
                ("4", [0.527, 0.553, 0.550, 0.563, 0.397, 0.560, 0.563, 0.363, 0.433, 0.210]),
            ],
        ),
        Table(
            "TabDDPM · Diabetes · Timestep sweep",
            "BB TPR @ 10% FPR",
            timestep_cols,
            [
                ("1", [0.310, 0.230, 0.307, 0.243, 0.247, 0.257, 0.247, 0.260, 0.123, 0.103]),
                ("2", [0.237, 0.270, 0.243, 0.263, 0.267, 0.323, 0.277, 0.247, 0.183, 0.080]),
                ("3", [0.263, 0.297, 0.267, 0.283, 0.277, 0.517, 0.293, 0.250, 0.160, 0.110]),
                ("4", [0.217, 0.280, 0.260, 0.283, 0.250, 0.240, 0.283, 0.227, 0.153, 0.123]),
            ],
        ),
        Table(
            "TabDDPM · Diabetes · Unlabeled 6-setting block (page 2)",
            "WB TPR @ 10% FPR",
            ["Col A", "Col B", "Col C", "Col D", "Col E", "Col F"],
            [
                ("1", [0.123, 0.110, 0.123, 0.557, 0.7441, None]),
                ("2", [0.150, 0.100, 0.143, 0.557, 0.7453, None]),
                ("3", [0.103, None, 0.107, 0.547, 0.7439, None]),
                ("4", [0.093, 0.103, 0.127, None, None, None]),
            ],
        ),
        Table(
            "TabDDPM · Diabetes · Unlabeled 6-setting block (page 2)",
            "BB TPR @ 10% FPR",
            ["Col A", "Col B", "Col C", "Col D", "Col E", "Col F"],
            [
                ("1", [0.110, 0.110, None, 0.220, 0.5804, None]),
                ("2", [0.117, 0.113, 0.097, 0.233, None, None]),
                ("3", [0.117, None, 0.103, 0.243, None, None]),
                ("4", [0.123, 0.107, 0.093, 0.263, None, None]),
            ],
        ),
        Table(
            "TabDDPM · Diabetes · Training iterations",
            "WB TPR @ 10% FPR",
            ["5K", "10K", "15K", "25K", "50K", "100K", "200K*", "300K", "400K", "500K"],
            [
                ("1", [0.13, 0.1466, 0.1133, 0.13, 0.1933, 0.5533, 0.4266, 0.54, 0.5466, 0.5566]),
                ("2", [0.12, 0.1333, 0.15, 0.2033, 0.1733, 0.55, 0.5533, 0.5866, 0.5733, 0.5166]),
                ("3", [0.1166, 0.17, 0.1566, 0.1733, 0.19, 0.54, 0.57, 0.5533, 0.5266, 0.5433]),
            ],
        ),
        Table(
            "TabDDPM · Diabetes · Training iterations",
            "BB TPR @ 10% FPR",
            ["5K", "10K", "15K", "25K", "50K", "100K", "200K*", "300K", "400K", "500K"],
            [
                ("1", [0.11, 0.12, 0.0866, 0.0933, 0.0866, 0.1666, 0.26, 0.28, 0.2866, 0.3866]),
                ("2", [0.11, 0.1066, 0.1233, 0.1133, 0.1366, 0.19, 0.2366, 0.2766, 0.3033, 0.31]),
                ("3", [0.08, 0.1466, 0.1, 0.1, 0.1133, 0.2266, 0.28, 0.2833, 0.3233, 0.29]),
                ("4", [0.09, 0.1133, 0.1666, 0.13, 0.1533, 0.1866, 0.2766, 0.2733, 0.3233, 0.3166]),
            ],
        ),
        Table(
            "TabDDPM · Diabetes · Training dataset size",
            "WB TPR @ 10% FPR",
            ["1K", "5K", "10K*", "15K", "20K"],
            [
                ("1", [0.960, 0.747, None, 0.345, 0.165]),
                ("2", [0.960, 0.757, None, 0.375, 0.165]),
                ("3", [0.953, 0.740, None, 0.310, 0.070]),
                ("4", [0.957, 0.780, None, 0.375, 0.105]),
            ],
        ),
        Table(
            "TabDDPM · Diabetes · Training dataset size",
            "BB TPR @ 10% FPR",
            ["1K", "5K", "15K", "20K"],
            [
                ("1", [0.573, 0.343, 0.200, 0.145]),
                ("2", [0.537, 0.357, 0.140, 0.130]),
                ("3", [0.540, 0.397, 0.195, 0.085]),
                ("4", [0.593, 0.313, 0.170, 0.070]),
            ],
        ),
        Table(
            "TabDDPM · Diabetes · Input/output ratio (|R|=10K fixed)",
            "BB TPR @ 10% FPR",
            ["|S|=1K", "|S|=5K", "|S|=20K", "|S|=50K", "|S|=100K"],
            [
                ("1", [0.123, 0.233, 0.337, 0.443, 0.257]),
                ("2", [0.120, 0.213, 0.233, 0.443, 0.160]),
                ("3", [0.093, 0.207, 0.253, 0.417, 0.237]),
                ("4", [0.093, 0.220, 0.383, 0.457, 0.107]),
            ],
        ),
    ]

    tabdiff_steps: list[tuple[str, list[float]]] = [
        ("1000", [0.117]),
        ("2000", [0.203]),
        ("4000", [0.433, 0.410]),
        ("5000", [0.283]),
        ("6000", [0.243, 0.197]),
        ("7000", [0.273]),
        ("8000*", [0.380, 0.303, 0.300]),
        ("9000", [0.213]),
    ]

    dcr_reported = [
        ("Steps 1000", 0.5118, 0.0044),
        ("Steps 2000", 0.5083, 0.0039),
        ("Steps 4000", 0.5079, 0.0080),
        ("Steps 6000", 0.5113, 0.0067),
        ("Steps 8000", 0.5254, 0.0083),
        ("synth_R05", 0.5217, 0.0089),
        ("synth_R1", 0.5254, 0.0083),
        ("synth_R2", 0.5229, 0.0089),
        ("Modelsize (1,512)", 0.5105, 0.0043),
        ("Modelsize (1,1024)", 0.5132, 0.0062),
        ("Modelsize (1,2048)", 0.5066, 0.0058),
        ("Modelsize (2,512)", 0.5113, 0.0032),
        ("Modelsize (2,1024)", 0.5254, 0.0083),
        ("Modelsize (2,2048)", 0.5027, 0.0059),
        ("Modelsize (3,512)", 0.5117, 0.0063),
        ("Modelsize (3,1024)", 0.5132, 0.0059),
        ("Modelsize (3,2048)", 0.5076, 0.0064),
        ("Train_datasetsize_1K", 0.5210, 0.0112),
        ("Train_datasetsize_5K", 0.5140, 0.0131),
        ("Train_datasetsize_10K", 0.5254, 0.0083),
        ("Timestep_5", 0.5026, 0.0058),
        ("Timestep_50", 0.5254, 0.0083),
        ("Timestep_300", 0.5241, 0.0091),
    ]

    out: list[str] = [
        "# MIDST ICLR Rebuttal — aggregated results",
        "",
        "Values transcribed from `MIDST ICLR Rebuttal.pdf`. ",
        "For seed sweeps: **mean ± SE** uses sample SD (ddof=1) over available seeds; ",
        "**SE = SD / √n**. Missing cells (`—`, pending) are omitted from n.",
        "",
        "---",
        "",
    ]

    for table in tables:
        out.append(render_table(table))

    out.extend(
        [
            "### TabDiff · Diabetes · Training steps (WB TPR @ 10% FPR)",
            "",
            "Cells list multiple values where the PDF reported more than one run in a single box.",
            "",
            "| Steps | Mean ± SE | n |",
            "| --- | --- | ---: |",
        ]
    )
    for step, vals in tabdiff_steps:
        mean, _, se, n = stats(vals)
        out.append(f"| {step} | {format_mean_se(mean, se, n)} | {n} |")

    out.extend(
        [
            "",
            "### TabDiff · Diabetes · DCR (PDF reports mean / SD across seeds)",
            "",
            "Assuming **n = 4** seeds (as elsewhere in the document); **SE = SD/2**.",
            "",
            "| Setting | Mean | SD (PDF) | SE (n=4) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for label, mean, sd in dcr_reported:
        out.append(dcr_row(label, mean, sd))

    path = "/h/behnzaman/midst-toolkit/rebuttal_results_summary.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"Wrote {path}")

    tpr_header = r"max\_tpr (mean $\pm$ SE)"
    auc_header = r"roc\_auc (mean $\pm$ SE)"

    wb_ts = tables[0]
    bb_ts = tables[1]
    wb_iter = tables[4]
    bb_iter = tables[5]
    wb_dsz = tables[6]
    bb_dsz = tables[7]
    ratio = tables[8]

    tabdiff_auc: list[tuple[str, float]] = [
        ("1000", 0.520),
        ("2000", 0.569),
        ("4000", 0.753),
        ("5000", 0.696),
        ("6000", 0.619),
        ("7000", 0.682),
        ("8000*", 0.716),
        ("9000", 0.642),
    ]
    tpr_by_step = {k: v for k, v in tabdiff_steps}

    tex: list[str] = [
        "% Auto-generated from MIDST ICLR Rebuttal.pdf",
        "% Requires \\usepackage{float,xcolor} for [H] and \\color{blue}",
        "",
    ]

    wb_p2 = tables[2]
    bb_p2 = tables[3]
    tex.append(
        latex_two_column_table(
            r"Setting (col.\ A--F)",
            r"max\_tpr WB (mean $\pm$ SE)",
            r"max\_tpr BB (mean $\pm$ SE)",
            r"TabDDPM Diabetes: unlabeled 6-column block in rebuttal PDF "
            r"(page 2); column semantics not printed in source.",
            wb_p2.setting_names,
            wb_p2.rows,
            bb_p2.rows,
        )
    )

    tex.append(
        latex_two_column_table(
            r"$n_{\text{timestep}}$",
            r"max\_tpr WB (mean $\pm$ SE)",
            r"max\_tpr BB (mean $\pm$ SE)",
            "TabDDPM Diabetes: TPR @10\\% FPR across diffusion timesteps (4 seeds).",
            timestep_cols,
            wb_ts.rows,
            bb_ts.rows,
        )
    )

    tex.append(
        latex_two_column_table(
            r"$n_{\text{train\_iter}}$",
            r"max\_tpr WB (mean $\pm$ SE)",
            r"max\_tpr BB (mean $\pm$ SE)",
            "TabDDPM Diabetes: TPR @10\\% FPR vs.\\ training iterations "
            "(WB $n{=}3$ seeds; BB $n{=}4$ seeds).",
            wb_iter.setting_names,
            wb_iter.rows,
            bb_iter.rows,
        )
    )

    # Dataset size: align BB columns (no 10K* in BB table)
    wb_sizes = ["1K", "5K", "10K*", "15K", "20K"]
    bb_sizes = ["1K", "5K", "15K", "20K"]
    tex.append(
        latex_single_column_table(
            r"$n_{\text{train}}$",
            r"max\_tpr WB (mean $\pm$ SE)",
            "TabDDPM Diabetes (white-box): TPR @10\\% FPR vs.\\ training set size.",
            wb_sizes,
            wb_dsz.rows,
        )
    )
    tex.append(
        latex_single_column_table(
            r"$n_{\text{train}}$",
            r"max\_tpr BB (mean $\pm$ SE)",
            "TabDDPM Diabetes (black-box): TPR @10\\% FPR vs.\\ training set size.",
            bb_sizes,
            bb_dsz.rows,
        )
    )

    tex.append(
        latex_single_column_table(
            r"$|S|$",
            r"max\_tpr BB (mean $\pm$ SE)",
            r"TabDDPM Diabetes: black-box TPR @10\% FPR vs.\ synthetic set size $|S|$ "
            r"(fixed $|R|{=}10\text{K}$).",
            ratio.setting_names,
            ratio.rows,
        )
    )

    tabdiff_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\color{blue}",
        r"\begin{tabular}{c c c}",
        r"\hline",
        r"$n_{\text{steps}}$ & " + tpr_header + r" & " + auc_header + r" \\",
        r"\hline",
    ]
    for step, auc in tabdiff_auc:
        vals = tpr_by_step.get(step, [float("nan")])
        mean, _, se, n = stats(vals)
        tabdiff_lines.append(
            f"{latex_setting(step)} & {latex_cell(mean, se, n)} & ${auc:.4f}$ (n=1) \\\\"
        )
    tabdiff_lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\caption{TabDiff Diabetes (white-box): TPR @10\% FPR vs.\ training steps. "
            r"ROC AUC is a single reported value per step in the PDF (no seed SD).}",
            r"\end{table}",
            "",
        ]
    )
    tex.append("\n".join(tabdiff_lines))

    dcr_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\color{blue}",
        r"\begin{tabular}{c c}",
        r"\hline",
        r"Setting & DCR (mean $\pm$ SE, $n{=}4$) \\",
        r"\hline",
    ]
    for label, mean, sd in dcr_reported:
        se = sd / 2.0
        safe = label.replace("_", r"\_")
        dcr_lines.append(f"{safe} & {latex_cell(mean, se, 4)} \\\\")
    dcr_lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\caption{TabDiff Diabetes: distance to closest record (DCR); "
            r"SE computed as $\mathrm{SD}/\sqrt{4}$ from reported seed SD.}",
            r"\end{table}",
            "",
        ]
    )
    tex.append("\n".join(dcr_lines))

    tex_path = "/h/behnzaman/midst-toolkit/rebuttal_results_tables.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
