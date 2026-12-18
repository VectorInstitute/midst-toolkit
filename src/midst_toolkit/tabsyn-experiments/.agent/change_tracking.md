# TabSyn change tracking

Use [tasks.json](tasks/tasks.json) for current project status. It follows the same version 1 schema and validator as the local `bz-tabdiff` workflow. The two projects have separate task IDs and histories.

## At the start of a session

1. Read [the handoff](../.tomorrow/README.md), the latest [daily note](../.worklog/README.md), the task and its dependencies.
2. Check `git -C ~/midst-toolkit-tabsyn-diabetes status --short --branch` and the current revision. Confirm which working files or archived run snapshot the evidence covers.
3. Record one owner, scope, acceptance criteria, invariants, a likely failure mode and the planned checks. Keep related edits and tests together.

## While working

Use a stable `TS-` ID per meaningful change. Update the record when an implementation or check finishes, fails, changes scope or needs a handoff. Keep the evidence from previous attempts and explain when it becomes stale.

| Phase | Meaning |
|---|---|
| planned | Scope and acceptance are defined. |
| in_progress | The owner is working on the task or the jobs are running. |
| implemented | The change exists and verification remains incomplete. |
| verified | Current evidence supports every applicable criterion. |
| cancelled | The notes record the reason or replacement. |

Attach blockers to the phase reached. For each check record the command, result, code state, environment and evidence path. Include the Slurm array and task where relevant. Use `not_run`, `failed`, `blocked` or `skipped` with a reason when appropriate. Record the evidence supporting a parent task separately if its children only test individual parts.

Follow the [verification policy](AGENT.md). Preserve the supplied splits, challenge labels, seed, preprocessing ownership and checkpoint selection. Use the archived configuration for comparisons. If the implementation changes, identify which evidence still applies.

## At handoff

1. Update `next_action` and run `python3 .agent/tasks/validate_tasks.py` from the workflow directory or the training checkout.
2. Append decisions, edits, test outcomes, unresolved problems and evidence paths to `.worklog/YYYY-MM-DD.md` using Toronto time. Refresh the end state and add new dates to the worklog index.
3. Update [the restart instructions](../.tomorrow/PROMPT.md) and the next steps when priorities change. Reference the task IDs. Keep historical checks in the diary.
4. Leave model artifacts in the project folder. Commit or publish changes only when requested.

The instructions guide work during a session. The validator runs on demand. No scheduled process edits the notes or submits jobs.
