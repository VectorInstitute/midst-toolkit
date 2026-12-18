# TabSyn diabetes experiments

[Default parameters](DEFAULT_PARAMETERS.md) · [Current tasks](.agent/tasks/tasks.json) · [Daily worklog](.worklog/README.md) · [Next session](.tomorrow/README.md) · [Copy the restart prompt](.tomorrow/PROMPT.md)

This is the home of the TabSyn workflow. The training checkout at `~/midst-toolkit-tabsyn-diabetes` uses local links to the same task file, daily notes, handoff, agent instructions and Cursor rules. Open that checkout for training code. Keep the two checkouts next to one another so the relative links resolve.

| Need | File |
|---|---|
| Scope, dependencies, verification, blockers and next action | [tasks.json](.agent/tasks/tasks.json) |
| How to update a task | [Change tracking](.agent/change_tracking.md) |
| Scientific and engineering checks | [Verification policy](.agent/AGENT.md) · [Audit prompt](.agent/agent_verification_prompt.md) |
| Edits, decisions and evidence by date | [December 18](.worklog/2026-12-18.md) · [Daily template](.worklog/TEMPLATE.md) |
| Training tasks, selected epochs, checkpoints and quality reports | [40 model records](.worklog/2026-12-18-models.tsv) |
| Analysis plan | [Paired quality comparisons](.tomorrow/PLAN-TS-ANALYSIS.md) |

## Experiment names

| Experiment | Former group | Maximum β | Early stopping | Sampling checkpoint |
|---|---|---:|---|---|
| `default` | C | 0.01 | Disabled | `model_final.pt` |
| `default_early_stopping` | A | 0.01 | Enabled | `model.pt` |
| `default_beta_0p001` | D | 0.001 | Disabled | `model_final.pt` |
| `default_beta_0p001_early_stopping` | B | 0.001 | Enabled | `model.pt` |

Open `/projects/midst-experiments/tabsyn_diabets/experiments/` for the four named folders. Each contains links to the original checkpoints, samples, reports and configuration. The combined `summary.tsv`, `std.tsv` and `per_checkpoint.tsv` cover the 40 completed models.

## Check the current state

From this directory or the TabSyn training checkout run the following.

```bash
python3 .agent/tasks/validate_tasks.py
python3 .agent/tasks/check_quality.py
```

The first command checks the structure of the task tracker. The second reads the December model list and experiment files. It exits with 0 when both sets of tables agree with their reports, 2 while results are incomplete and 1 on an error. Neither command changes project artifacts.

## Experiment paths

Paths in the model list are relative to `/projects/midst-experiments/tabsyn_diabets/`. The spelling matches the filesystem. Use `result/<run>/model_jobs.csv`, the verified JSON files and the archived `code/` and `snapshot.sha256` to identify what ran. The working tree can change after a run.

The workflow is local. Agents update it during sessions. It has no background writer, automatic commit or job submission.
