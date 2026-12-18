# TabSyn tasks

[Open the tracker](tasks.json) · [Change tracking](../change_tracking.md) · [Verification](../AGENT.md)

Use one stable ID per task. Each record links acceptance criteria to observed evidence and identifies the next action. Keep dependencies acyclic and retain cancelled items with their reasons.

From either workflow root run `python3 .agent/tasks/validate_tasks.py`. This checks required keys, status and result vocabulary, unfinished checks on verified tasks, unique IDs and dependencies. Review supporting artifacts separately.

Run `python3 .agent/tasks/check_quality.py` to reconcile the December model list with individual reports and both sets of tables. This reads project files without editing the tracker. A missing report or summary leaves the corresponding group incomplete.
