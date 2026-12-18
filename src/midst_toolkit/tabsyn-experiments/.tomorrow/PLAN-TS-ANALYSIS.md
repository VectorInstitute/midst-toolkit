# TS-ANALYSIS · Compare four TabSyn settings

## Experiment names

Use the [project naming table](../DEFAULT_PARAMETERS.md#experiment-names) in tables and plots. The named data in `experiments/per_checkpoint.tsv` and the corresponding `summary.tsv` and `std.tsv` cover all 40 models. The original letter-coded analysis at `quality/analysis/quality_report.md` was preliminary.

## Inputs and checks

Use [the 40-model list](../.worklog/2026-12-18-models.tsv) and `quality/{per_checkpoint,summary,std}.tsv` plus the corresponding files under `quality/early_stopping/`. Run the quality checker first. Require matching splits 1–10 at β maxima 0.01 and 0.001 in both modes for the full comparison. Describe incomplete evidence explicitly.

Compare 10,000 synthetic rows with 10,000 training rows per model. The 2,000 validation rows were used in VAE selection. Inspect the one-class category replacements and the effect of mapping unseen categories to the training mode. Verify metric definitions from the evaluator.

## Comparisons

- Report mean, sample deviation, median, quartiles, range, sample count and uncertainty for each metric. Inspect outliers and show individual splits.
- Pair by split. Estimate full minus early stopping at each β, then β 0.001 minus 0.01 within each stopping mode. Compute the difference of the two paired stopping effects to assess interaction.
- Check whether records overlap across splits before interpreting intervals or tests. Discuss the ten splits and single seed. Report paired effect sizes, justify any inferential test and address multiple comparisons.
- Interpret lower KS, TVD, correlation and mutual information differences as closer agreement. Examine one-class precision and coverage together. Treat authenticity as novelty. Avoid a composite score across unrelated units.
- Show trade-offs and sensitivity to individual splits. Training duration and checkpoint selection both differ between modes. Separate observed associations from proposed explanations.

## Deliverables when requested

Under the project’s `quality/analysis/` save the reproducible script, descriptive statistics, paired comparisons, effect sizes, figures and a short report. Include paired plots, β interactions, precision versus coverage and authenticity versus fidelity. Explain which settings merit further evaluation. Membership inference requires separate evidence.
