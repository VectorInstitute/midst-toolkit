# Prompt for the next session

Continue my TabSyn diabetes experiments in `~/midst-toolkit-tabsyn-diabetes` on branch `bz-tabsyn-diabetes`. Read `AGENTS.md`, `.agent/change_tracking.md`, `.agent/AGENT.md`, `.agent/tasks/tasks.json`, the latest `.worklog/` note and `.tomorrow/README.md`. Check Git state and reconcile the recorded evidence with the actual files.

For Saturday, December 19, start with TS-QUALITY-ALL in `.tomorrow/README.md`. Refresh Slurm and output counts first. Check token-64 startup and the five ECC retries in 498625 (17, 28, 29, 30 and 31), including their matching quality jobs. Review all 29 TabSyn diabetes configurations across all ten splits, including four baselines, 15 width and β settings and ten M1–M10 variants. Use the four indexes to check training, checkpoints, synthetic CSVs, quality reports and summaries. Exclude smoke tests, the cancelled repeat and unrelated jobs.

Show every configuration, even if incomplete. Report training, verified samples and quality counts separately out of ten, plus missing split IDs, failures and job IDs. Show all seven metrics with mean, sample SD and valid counts. Compare matched splits across widths, β and stopping modes. Compare M1–M10 against token8_beta_0p00001 on matched splits. Check M7 at epoch 20,001. Highlight anomalies and trade-offs. Label partial results.

Recheck outstanding IDs before recording the final counts. Record the report in `.worklog/2026-12-19.md`, update TS-QUALITY-ALL and applicable subset tasks, and run `python3 .agent/tasks/validate_tasks.py`. Preserve outputs and avoid resubmitting jobs during the review.
