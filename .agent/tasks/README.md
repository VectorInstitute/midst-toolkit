# Task tracker

Live structured state for multi-increment agent work.

- **File:** [`tasks.json`](tasks.json)
- **Validate:** `python .agent/tasks/validate_tasks.py`
- **Policy:** [../change_tracking.md](../change_tracking.md)

Statuses: `planned` | `in_progress` | `implemented` | `verified` | `cancelled`.

Update after each meaningful increment. Keep `.worklog/` / `.tomorrow/` as narrative;
do not duplicate competing status tables there.
