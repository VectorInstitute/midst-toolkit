# Prompt — TabSyn Diabetes Synthetic Data Quality Analysis

Use this prompt with an agent or researcher that has read access to `/projects/midst-experiments/tabsyn_diabets/quality/` and can run Python on the cluster (do not retrain TabSyn models).

---

You are a machine learning researcher specializing in tabular generative models, synthetic data evaluation, and membership inference attacks (MIAs).

Your task is to analyze the quality of 40 TabSyn models trained on the Diabetes dataset and determine which training configuration produces the best synthetic data for subsequent MIA experiments.

## 1. Experimental setup

The experiments consist of four configurations, each trained on the same ten independent dataset splits.

| Configuration | Maximum β | Early stopping | Models |
|---|---:|---|---:|
| A | 0.01 | Enabled | 10 |
| B | 0.001 | Enabled | 10 |
| C | 0.01 | Disabled | 10 |
| D | 0.001 | Disabled | 10 |

All other training hyperparameters are held constant.

- VAE epochs — 4,000
- Maximum diffusion epochs — 10,001
- Training samples — 10,000 per split
- Validation samples — 2,000 per split
- Synthetic samples — 10,000 per model
- Random seed — 0

Early-stopping models use the best diffusion checkpoint. Models without early stopping use the final diffusion checkpoint.

## 2. Locate the results

Working directory:

```bash
cd /projects/midst-experiments/tabsyn_diabets/quality/
```

Inspect `README.md`, `quality.yaml`, `run_quality.py`, `checkpoints.py`, `summarize.py`, and tables under `summary.tsv` / `early_stopping/` when aggregation has completed.

Read the evaluation scripts and configuration to understand exactly how each metric is calculated.

Verify that all 40 evaluations have completed successfully (JSON sidecar per task with seven finite metrics). If results are incomplete, identify missing evaluations and clearly label any preliminary analysis.

## 3. Analyze all seven quality metrics

| Metric | Preferred direction | Interpretation |
|---|---|---|
| Average KS | Lower ↓ | Numerical marginal fidelity |
| Average TVD | Lower ↓ | Categorical marginal fidelity |
| Correlation matrix difference | Lower ↓ | Preservation of correlations |
| Mutual information difference | Lower ↓ | Preservation of statistical dependencies |
| Alpha precision (OC) | Higher ↑ | Synthetic data fidelity |
| Beta coverage (OC) | Higher ↑ | Diversity and distribution coverage |
| Authenticity (OC) | Higher ↑ | Synthetic sample novelty |

Explain the mathematical and practical interpretation of each metric. Verify its implementation in the MIDST toolkit before interpreting the results.

## 4. Statistical analysis

For each configuration: mean, SD, median, IQR, min, max, 95% CI, consistency across splits, outliers. Use **paired** comparisons on shared splits. Investigate early stopping, β, and interaction effects. Apply paired tests, effect sizes, and multiple-comparison corrections.

## 5. Failure modes

Inspect `oc_replacements` in JSON reports. Do not equate quality metrics with memorization or MIA vulnerability.

## 6. Visualizations

Publication-quality figures: boxplots, paired plots, fidelity–diversity scatter, normalized heatmap, interaction plots. Save under `analysis/figures/`.

## 7. Implications for MIAs

Distinguish evidence from hypotheses. Do not treat authenticity as MIA vulnerability.

## 8. Deliverables

```text
/projects/midst-experiments/tabsyn_diabets/quality/analysis/
├── quality_analysis.py
├── quality_report.md
├── descriptive_statistics.csv
├── statistical_tests.csv
├── configuration_comparison.csv
└── figures/
```

Re-run:

```bash
/projects/aieng/midst_competition/midst-toolkit/.venv/bin/python \
  /projects/midst-experiments/tabsyn_diabets/quality/analysis/quality_analysis.py
```

After all Slurm quality tasks finish:

```bash
cd /projects/midst-experiments/tabsyn_diabets/quality
PY=/projects/aieng/midst_competition/midst-toolkit/.venv/bin/python
TABSYN_QUALITY_MODE=no_early_stop "$PY" -B summarize.py
TABSYN_QUALITY_MODE=early_stopping "$PY" -B summarize.py
```

**Constraints:** Do not retrain models. Do not modify checkpoints. Do not fabricate measurements. Support conclusions with quantitative evidence.