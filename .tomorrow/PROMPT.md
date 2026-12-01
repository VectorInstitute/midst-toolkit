# Session start prompt (copy everything below the line)

---

```text
Continue TabDiff on branch bz-tabdiff @ d9b13ec (origin; TD-C model/ + public imports + re-export removal + utils and config extracts verified; unused tests/reference removed by TD-REF-DEL; package demo media removed by TD-PR-MEDIA).

Read in order:
1. .tomorrow/README.md (entire file — this is the forward plan)
2. .agent/tasks/tasks.json (TD-A, TD-B, TD-B2, TD-B3, TD-B4, TD-B5, TD-MUT, TD-C, TD-C-UTILS, TD-C-CONFIG, TD-REF-DEL, TD-PR-MEDIA)
3. .agent/AGENT.md
4. Skim .worklog/2026-12-01.md for decisions only (not a second status table)

Reconcile the tracker with `git status` and the actual tree before acting. Do not trust stale notes over code.
Current pushed HEAD is d9b13ec (includes Gate C model/ extract + public import bind + vendored model re-export removal + utils extract + config extract + TD-REF-DEL). TD-PR-MEDIA media/README/handoff edits may still be uncommitted working-tree changes.

Current status (as of 2026-12-01 after TD-PR-MEDIA):
- TD-A/B/B2/B3/B4/B5/MUT = verified.
- TD-C = verified: saved-report predicate + model/ extract + public imports + re-export removal.
- TD-C-UTILS = verified: public midst_toolkit.models.tabdiff.utils with recover/EMA helpers; trainer/utils_train compatibility aliases.
  Canonical utils: src/midst_toolkit/models/tabdiff/utils.py
  Verify: focused 9 passed; unit+B5 118 passed / 1 deselected / 4 xfailed; integration 16 passed.
  Logs: .worklog/logs/2026-12-01-tabdiff-tdc-utils-{focused,unit,integration}.txt
- TD-C-CONFIG = verified at 56da7b5: focused 9 passed; unit+B5 125 passed / 1 deselected / 4 xfailed; integration 16 passed.
  Canonical config: src/midst_toolkit/models/tabdiff/config.py
  Logs: .worklog/logs/2026-12-01-tabdiff-tdc-config-{focused,unit,integration}.txt
- TD-REF-DEL = verified at d9b13ec: unused tests/reference/tabdiff_original + load_reference removed (zero live Python consumers).
- TD-PR-MEDIA = verified (working tree): deleted package images/tabdiff_demo.{gif,mp4} + tabdiff_flowchart.jpg (~4.75 MB); README relative embeds replaced with upstream MinkaiXu/TabDiff @ 5ecdb33; LICENSE unchanged.

Required work this session (only if asked):
1. Do not redo TD-C-CONFIG, TD-REF-DEL, or TD-PR-MEDIA.
2. Before any later dataset implementation, audit the boundary between utils_train.py orchestration and src/data.py transforms and record a child task with concrete invariants and consumers.
3. Stop after that plan review; do not move dataset.py unless separately requested.

Hard rules:
- Do not amend pushed commits 2877428 / 5db8870 / 2d06636 / bbbdd96 / e4423c4 / 7a27ce3 / b920ef7 / 4217249 / 59ba1bb / 5e1f13f / 16024b9 / 2b5f785 / 632d30b / 0ef3b8d / 052069b / acc366b / bf696d5 / 13db5b9 / 56da7b5 / 1dab5b3 / c721901 / d9b13ec.
- Do not commit or push unless I ask.
- Stage only TabDiff-related paths; ignore dirty clavaddpm, tartan_federer, rebuttal/ensemble PDFs, scripts.
- Shell: reuse/create cursor-agent SLURM job; run checks with srun --jobid="$CURSOR_SLURM_JOBID" --overlap -c 4 bash -lc '...'. Never heavy work on the login node.
- Never regenerate goldens just to go green. Do not mix bug fixes into a layout move.
- Do not delete .magic/run1 or .magic/run2. Do not invoke .run_magic_quality.sh.
- Keep one integration owner; update .agent/tasks/tasks.json after each meaningful increment.
```
