#!/usr/bin/env python3
"""Validate .agent/tasks/tasks.json structure, IDs, and dependencies."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ALLOWED_STATUS = frozenset(
    {"planned", "in_progress", "implemented", "verified", "cancelled"}
)
ALLOWED_RESULT = frozenset(
    {"passed", "failed", "skipped", "blocked", "not_run"}
)
REQUIRED_TASK_KEYS = frozenset(
    {
        "id",
        "goal",
        "scope",
        "depends_on",
        "owner",
        "status",
        "acceptance",
        "verification",
        "blocker",
        "next_action",
    }
)

ROOT = Path(__file__).resolve().parent
TASKS_PATH = ROOT / "tasks.json"


def fail(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    if not TASKS_PATH.is_file():
        fail(f"missing {TASKS_PATH}")

    data = json.loads(TASKS_PATH.read_text())
    if not isinstance(data, dict) or "tasks" not in data:
        fail("root must be an object with a 'tasks' array")

    tasks = data["tasks"]
    if not isinstance(tasks, list) or not tasks:
        fail("'tasks' must be a non-empty array")

    ids: list[str] = []
    by_id: dict[str, dict] = {}
    for i, task in enumerate(tasks):
        if not isinstance(task, dict):
            fail(f"tasks[{i}] must be an object")
        missing = REQUIRED_TASK_KEYS - task.keys()
        if missing:
            fail(f"tasks[{i}] missing keys: {sorted(missing)}")
        tid = task["id"]
        if not isinstance(tid, str) or not tid:
            fail(f"tasks[{i}].id must be a non-empty string")
        if tid in by_id:
            fail(f"duplicate id: {tid}")
        if task["status"] not in ALLOWED_STATUS:
            fail(f"{tid}: invalid status {task['status']!r}")
        if not isinstance(task["depends_on"], list):
            fail(f"{tid}: depends_on must be a list")
        if not isinstance(task["acceptance"], list) or not task["acceptance"]:
            fail(f"{tid}: acceptance must be a non-empty list")
        if not isinstance(task["verification"], list):
            fail(f"{tid}: verification must be a list")
        for j, ver in enumerate(task["verification"]):
            if not isinstance(ver, dict) or "criterion" not in ver or "result" not in ver:
                fail(f"{tid}: verification[{j}] needs criterion and result")
            if ver["result"] not in ALLOWED_RESULT:
                fail(f"{tid}: verification[{j}] invalid result {ver['result']!r}")
        if task["status"] == "verified":
            unfinished = [
                v for v in task["verification"] if v.get("result") not in {"passed", "skipped"}
            ]
            # Allow verified with empty verification only for cancelled-style docs tasks;
            # otherwise require all listed checks passed/skipped.
            if task["verification"] and unfinished:
                fail(
                    f"{tid}: status verified but unfinished checks: "
                    f"{[v['criterion'] for v in unfinished]}"
                )
        ids.append(tid)
        by_id[tid] = task

    for tid, task in by_id.items():
        for dep in task["depends_on"]:
            if dep not in by_id:
                fail(f"{tid}: depends_on unknown id {dep!r}")
            if dep == tid:
                fail(f"{tid}: self-dependency")

    # Cycle detection (DFS).
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {tid: WHITE for tid in by_id}

    def visit(node: str) -> None:
        color[node] = GRAY
        for dep in by_id[node]["depends_on"]:
            if color[dep] == GRAY:
                fail(f"dependency cycle involving {node} -> {dep}")
            if color[dep] == WHITE:
                visit(dep)
        color[node] = BLACK

    for tid in by_id:
        if color[tid] == WHITE:
            visit(tid)

    print(f"OK: {len(by_id)} tasks in {TASKS_PATH}")
    for tid in ids:
        t = by_id[tid]
        print(f"  {tid}: {t['status']} — {t['goal']}")


if __name__ == "__main__":
    main()
