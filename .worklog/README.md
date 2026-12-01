# Worklog

Day-by-day **narrative** of what landed and why (agent/human diary).

| Need | Where |
| --- | --- |
| Status, acceptance, evidence, next action | [`.agent/tasks/tasks.json`](../.agent/tasks/tasks.json) |
| What to do next session | [`.tomorrow/README.md`](../.tomorrow/README.md) |
| What happened / decisions | `.worklog/YYYY-MM-DD.md` (this folder) |

Policy: [`.agent/change_tracking.md`](../.agent/change_tracking.md). Point day notes at task IDs; do **not** duplicate a second status table here.

## Convention

- One file per calendar day: `YYYY-MM-DD.md`
- Update after meaningful landings (not every tool call): decisions, rejected approaches, end-of-day state
- Keep short; no secrets or large dumps
- Start each day file with a brief “End state” so a later agent can skim
