# TabSyn diabetes work

For multi-step TabSyn diabetes work, follow [.agent/change_tracking.md](.agent/change_tracking.md) and [.agent/AGENT.md](.agent/AGENT.md). Start with [.agent/tasks/tasks.json](.agent/tasks/tasks.json), [.worklog/README.md](.worklog/README.md) and [.tomorrow/README.md](.tomorrow/README.md).

Use the TabSyn tracker in this directory for experiment tasks. Keep the parent toolkit's TabDiff tracker separate. Training code lives in `~/midst-toolkit-tabsyn-diabetes` on `bz-tabsyn-diabetes`. Project data and artifacts live in `/projects/midst-experiments/tabsyn_diabets/`.

After each meaningful change, update the relevant task and daily note. On handoff refresh the next action and run `python3 .agent/tasks/validate_tasks.py` from this directory. A successful tracker check only verifies its structure.
