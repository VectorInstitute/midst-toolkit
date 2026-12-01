# Agent change tracking

Durable workflow for multi-increment agent work in this repository.
Complements [AGENT.md](AGENT.md) (verification) and narrative notes in
`.worklog/` (done) / `.tomorrow/` (forward plans).

Cursor also loads a concise always-apply copy under `.cursor/rules/`
(that path is gitignored; keep this file as the committed source of truth).

## Canonical locations

| Kind | Location | Cadence |
| --- | --- | --- |
| Structured tasks | [`.agent/tasks/tasks.json`](tasks/tasks.json) | After each meaningful increment, failure, scope change, or handoff |
| Validator | [`.agent/tasks/validate_tasks.py`](tasks/validate_tasks.py) | Before treating the tracker as healthy |
| Verification policy | [`.agent/AGENT.md`](AGENT.md) | When acceptance/evidence rules change |
| Day notes (narrative) | `.worklog/YYYY-MM-DD.md` | End of day / after landings |
| Forward gates / plans | `.tomorrow/` | When next-session order changes |

**Single source of truth for status:** `.agent/tasks/tasks.json`.
Do not invent parallel trackers. Point notes at task IDs; do not copy
full acceptance matrices into multiple competing files.

## Policy (must follow)

### Track agentic changes

For work spanning multiple increments or sessions, maintain one canonical task
record with stable IDs, scope, acceptance criteria, dependencies, ownership,
implementation state, verification evidence, blockers, and the next action.
Use the repository's existing tracker where possible.

Choose increments that can be understood, checked, and recovered independently.
Include related implementation, tests, configuration, and documentation together.
Keep routine small edits lightweight; do not create a task for every tool call.

Before an increment, read the current record, reconcile it with the actual code
and Git state, and check dependencies. Keep one integration owner. Record what
must stay true and how the increment will be checked before substantial edits.

Distinguish planned, in-progress, implemented, and verified work. Record blockers
explicitly. Mark work verified only when its acceptance criteria have current,
observed evidence. A worker's completion message is not integration evidence.

Record actual check commands, outcomes, relevant environment, code state, and
evidence locations. Identify relevant uncommitted changes as well as the commit.
Keep failed, skipped, blocked, and unrun checks visible.

Update the record after meaningful increments, failures, scope/dependency changes,
and before handoff. Reconsider affected verification when code or dependencies
change; preserve previous evidence as history rather than presenting it as current.

Keep short progress notes for decisions, failed approaches, limitations, and the
next concrete action. Record justified scope changes and retired tasks explicitly.
Follow existing Git policy and authorization for checkpoints and publication.

## Lifecycle

| Status | Meaning |
| --- | --- |
| `planned` | Scope and acceptance recorded; work not started |
| `in_progress` | An owner is actively working the increment |
| `implemented` | Intended changes exist; required verification incomplete or unsuccessful |
| `verified` | Applicable acceptance criteria have **current** supporting evidence |
| `cancelled` | Retired or superseded; record `blocker` or `notes` with reason/replacement |

A **blocker** is attached to unfinished work without clearing the phase already
reached. Parent items need their own integration evidence when child checks do
not establish combined behavior.

When relevant code, fixtures, dependencies, or config change, mark affected
claims unfinished and say why. Do not treat stale evidence as current.

## Operating loop

1. Read `tasks.json` and relevant `.worklog` / `.tomorrow` notes. Reconcile with
   the branch and working tree before trusting recorded status.
2. Pick one ready increment (dependencies satisfied, not blocked). Record owner,
   acceptance, and intended checks.
3. Implement; run checks; record outcomes against the code state actually tested.
4. Update the item (status, evidence, next_action). Checkpoint under Git policy
   only when authorized.
5. On handoff: unresolved issues, rejected approaches, artifact paths, and a
   concrete restart action.

## Enforcement

- **Convention (guidance):** this document + the Cursor rule.
- **Exercised validation:** `python .agent/tasks/validate_tasks.py` (schema,
  unique IDs, resolvable deps, no cycles).
- **Not configured:** automatic commits/pushes, blanket expensive suites on
  every status change, or CI hooks that mutate the tracker.

Git authorization (no commit/push unless asked) remains authoritative.
