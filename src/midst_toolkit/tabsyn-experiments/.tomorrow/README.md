# Resume TabSyn diabetes

[Restart prompt](PROMPT.md) · [Tracker](../.agent/tasks/tasks.json) · [Latest diary](../.worklog/2026-12-18.md) · [Analysis plan](PLAN-TS-ANALYSIS.md)

## Saturday, December 19, 2026 · Review all 29 configurations

Start with **TS-QUALITY-ALL**. Report training completion, sample integrity and quality for every TabSyn diabetes configuration, including the four baselines. Each has ten splits, for 290 models in total. Keep configurations with missing results visible. Exclude the cancelled `midst_default` repeat, smoke tests and unrelated jobs.

### 1. Morning · Check completion and investigate gaps

**December 18 at 17:28 EST** is the starting point. Refresh the counts before reporting December 19 results. All 40 baseline evaluations passed. Of the 250 new runs, 111 were running and 139 were queued. All 250 new quality tasks and three summaries were waiting.

| Batch | Running | Queued | Finished |
|---|---:|---:|---:|
| A40 · token 4 and 8 | 80 | 20 | 0 |
| A40 · token 64 | 0 | 50 | 0 |
| RTX 6000 · M1–M10 | 31 | 69 | 0 |

- [ ] Check whether the token-64 array started. For any unfinished training, record its stage, latest epoch and time limit. Investigate timeouts, failed tasks and blocked evaluations first.
- [ ] Confirm that the five RTX 6000 retries ran away from `bn018` and that the corresponding `498626` evaluations ran successfully. All five were pending at the last check. Compare the latest attempts with the archived ECC failures under `result/tabsyn_m1_m10_20261218/ecc_attempt/`.

Use Toronto time. Project paths below are relative to `/projects/midst-experiments/tabsyn_diabets/`.

| Source | Training | Quality | Summary | Models |
|---|---|---|---|---:|
| [Baseline index](../.worklog/2026-12-18-models.tsv) · early stopping | 497680, 497685 | 497865 | 497866 | 20 |
| Same index · full training | 497714 | 497826, 497827 | 497828 | 20 |
| `result/tabsyn_t4_t8_20261218/model_jobs.csv` | 498474 | 498475 | 498536 | 100 |
| `result/tabsyn_t64_20261218/model_jobs.csv` | 498580 | 498581 | 498592 | 50 |
| `result/tabsyn_m1_m10_20261218/model_jobs.csv` | 498625 | 498626 | 498627 | 100 |

```bash
cd ~/midst-toolkit-tabsyn-diabetes
git status --short --branch
python3 .agent/tasks/validate_tasks.py
python3 .agent/tasks/check_quality.py
jobs=497680,497685,497714,497826,497827,497828,497865,497866,498474,498475,498536,498580,498581,498592,498625,498626,498627
sacct -X -j "$jobs" --format=JobID%32,State%30,ExitCode,Elapsed
squeue -r -u behnzaman -h -o '%i|%T|%r|%N|%M|%l' | grep -E '^(498474|498475|498536|498580|498581|498592|498625|498626|498627)(_|[|])'
```

- [ ] Match the exact indexed task IDs to scheduler records. The baseline TSV uses `training_task` and the newer CSVs use `array_task`. All use `quality_task`. Expand pending ranges and check exit codes and the five summaries. Separate running, pending, blocked, failed and missing results. Inspect logs for gaps. Preserve outputs and avoid resubmissions.
- [ ] Check the latest attempts for 498625 tasks 17, 28, 29, 30 and 31. Each was requeued after a GPU memory error. Count each configuration and split only once.
### 2. Check samples and reports for each configuration across splits 1–10

Tick a row once its completion and quality have been reviewed. In the report show separate counts out of ten for successful training, verified samples and valid quality reports. List the affected splits and job IDs for each gap.

| Reviewed | Configuration | Token width | Maximum β | Early stopping |
|---|---|---:|---:|---|
| [ ] | `default_early_stopping` | 4 | 0.01 | Yes |
| [ ] | `default_beta_0p001_early_stopping` | 4 | 0.001 | Yes |
| [ ] | `default` | 4 | 0.01 | No |
| [ ] | `default_beta_0p001` | 4 | 0.001 | No |
| [ ] | `default_beta_0p0005` | 4 | 0.0005 | No |
| [ ] | `default_beta_0p0002` | 4 | 0.0002 | No |
| [ ] | `default_beta_0p0001` | 4 | 0.0001 | No |
| [ ] | `default_beta_0p00005` | 4 | 0.00005 | No |
| [ ] | `default_beta_0p00001` | 4 | 0.00001 | No |
| [ ] | `token8_beta_0p0005` | 8 | 0.0005 | No |
| [ ] | `token8_beta_0p0002` | 8 | 0.0002 | No |
| [ ] | `token8_beta_0p0001` | 8 | 0.0001 | No |
| [ ] | `token8_beta_0p00005` | 8 | 0.00005 | No |
| [ ] | `token8_beta_0p00001` | 8 | 0.00001 | No |
| [ ] | `token64_beta_0p0005` | 64 | 0.0005 | No |
| [ ] | `token64_beta_0p0002` | 64 | 0.0002 | No |
| [ ] | `token64_beta_0p0001` | 64 | 0.0001 | No |
| [ ] | `token64_beta_0p00005` | 64 | 0.00005 | No |
| [ ] | `token64_beta_0p00001` | 64 | 0.00001 | No |
| [ ] | `m1_zero_kl` | 8 | 0.000000 | No |
| [ ] | `m2_tiny_kl` | 8 | 0.000001 | No |
| [ ] | `m3_deep_vae` | 8 | 0.000010 | No |
| [ ] | `m4_multihead_vae` | 8 | 0.000010 | No |
| [ ] | `m5_wide_vae` | 8 | 0.000010 | No |
| [ ] | `m6_long_vae` | 8 | 0.000010 | No |
| [ ] | `m7_long_diffusion` | 8 | 0.000010 | No |
| [ ] | `m8_wide_diffusion` | 8 | 0.000010 | No |
| [ ] | `m9_small_batch_vae` | 8 | 0.000010 | No |
| [ ] | `m10_small_batch_diffusion` | 8 | 0.000010 | No |

- [ ] Verify paths, hashes, seed 0, split, token width, β and checkpoint. Use the selected `model.pt` epoch for early stopping and `model_final.pt` at diffusion epoch 10,001 for full training except M7, which uses epoch 20,001.
- [ ] Check each synthetic CSV for 10,000 rows, 48 ordered columns, finite values, valid category codes and readmission labels. Report duplicates, unusual concentrations and category replacements in the one-class evaluation.

### 3. Report all seven metrics for every configuration

- [ ] The checker above covers the 40 baseline models. Reconcile their JSON reports with `experiments/{per_checkpoint,summary,std}.tsv`. For the 250 new models use the indexed reports and `quality/<run>/{per_checkpoint,summary,std}.tsv`. Check that each score belongs to the right sample and split. Expect 70 finite scores per complete configuration and 2,030 overall.
- [ ] Provide a 29-row quality table with the valid split count and mean ± sample standard deviation for KS, TVD, correlation difference, mutual information difference, alpha precision, beta coverage and authenticity. Include per-split results and flag outliers. Mark missing values explicitly. Label partial comparisons and report which splits were paired.
- [ ] Compare token widths at fixed β, β within each width, and early stopping versus full training for the two baseline β values. Identify the best-supported settings and trade-offs. Lower values on the first four metrics indicate closer agreement. Assess precision and coverage together. Authenticity measures novelty and cannot establish privacy.
- [ ] Compare M1–M10 against `token8_beta_0p00001` by split. Check the archived parameter changes in `result/tabsyn_m1_m10_20261218/variants.json`. Record that the reference ran on A40 and the variants on RTX 6000. M9 and M10 increase the number of updates per epoch. Keep membership inference separate.

### 4. End of review · Refresh outstanding runs and save the report

- [ ] Refresh unfinished IDs and dependent evaluations. Include newly verified results, list remaining blockers and record the next check for any incomplete configuration.
- [ ] Save the tables, findings and outstanding issues in `.worklog/2026-12-19.md`. Update TS-QUALITY-ALL and the relevant subset tasks (TS-T4-T8, TS-T64-FULL, TS-QUALITY-150, TS-M1-M10 and TS-ANALYSIS). Validate the tracker.
