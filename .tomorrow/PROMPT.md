# Session start prompt (copy everything below the line)

---

```text
Continue TabDiff on branch bz-tabdiff @ e4423c4 (synced with origin).

Read in order:
1. .tomorrow/README.md (entire file — this is the forward plan)
2. .agent/tasks/tasks.json (TD-A, TD-B, TD-B2, TD-B3, TD-B4, TD-B5, TD-C)
3. .agent/AGENT.md
4. Skim .worklog/2026-11-30.md and .worklog/2026-12-01.md for decisions only (not a second status table)

Reconcile the tracker with `git status` and the actual tree before acting. Do not trust stale notes over code.

Current status (as of 2026-12-01 after short-budget re-pin):
- TD-A (Gate A non-TabDiff baseline) = verified at bbbdd96. Comparison: .tomorrow/gate-a-rerun-2026-11-30.md. Do not redo unless non-TabDiff code in that gate changes.
- TD-B (Gate B characterization) = verified; 2026-12-01 re-pin recorded (unit 54/4 xfailed; integration 9/7 deselected).
- TD-B2 unit pins are in e4423c4. Later B4 added a 4th xfail. The 2026-11-30 review scored ship-with-fixes.
- TD-B3 Magic quality = verified. SLURM 448424 COMPLETED 0:0. Sequential GPU pair matched. Artifacts under tests/integration/models/tabdiff/.magic/. Do not cancel, resubmit, or delete those artifacts. Do not start another Magic GPU job.
- TD-B4 (verified 2026-12-01) unit pins hardened: 54 passed, 4 xfailed on cursor-agent 448748. Test-only; no production fixes.
- TD-B5 (verified 2026-12-01) Magic harness hardened: 7 unmarked pins collected/passed on cursor-agent 448748; combined unit+harness 61 passed, 1 deselected, 4 xfailed. The completed two-command re-pin deselected those 7 unmarked tests; include test_magic_quality.py in the next non-integration command so they execute.
- Short-budget re-pin (2026-12-01, cursor-agent 448748, Magic env unset) = passed. Logs under .worklog/logs/.
- TD-C (in_progress): saved-report comparison predicate verified and recorded. The real report passed with 10 checkpoint pairs on 448748; final combined verification passed 110 tests, 1 deselected, 4 xfailed in 14.76s (49 predicate cases plus 7 B5 checks included). Ruff lint and format checks passed. The re-pin gate is green. The model/ extract has not started; it is the next separate increment.

Required work this session, in order:
1. ~~Re-pin TabDiff unit + integration~~ (done 2026-12-01). Do not start an 8000-epoch run. Do not delete .magic/run1 or .magic/run2.
2. ~~TD-C saved-report comparison predicate~~ (verified and recorded); stop the predicate increment here. To check the saved report again, through active cursor-agent allocation 448748 (or the current allocation if it has ended), run `uv run python -m tests.integration.models.tabdiff.check_magic_comparison tests/integration/models/tabdiff/.magic/compare.json` with srun. This validates the saved 8000-epoch report's 10 checkpoint pairs and artifact-hash facts; it does not reload weights or recompute hashes.
3. The next separate increment is ONE model/ extract per README (modules, diffusion, noise_schedule); it remains unstarted. No model/ move in the predicate increment. After a future move, run `uv run pytest tests/unit/models/tabdiff tests/integration/models/tabdiff/test_magic_quality.py -m "not integration_test" -q` so the 7 B5 harness checks execute, then `uv run pytest tests/integration/models/tabdiff -m integration_test -q`, with Magic env overrides unset. Update TD-C and stop; do not continue into dataset.py, preprocessing.py, or bug fixes.

Hard rules:
- Do not amend pushed commits 2877428 / 5db8870 / 2d06636 / bbbdd96 / e4423c4.
- Do not commit or push unless I ask.
- Stage only TabDiff-related paths; ignore dirty clavaddpm, tartan_federer, rebuttal/ensemble PDFs, scripts.
- Shell: reuse/create cursor-agent SLURM job; run checks with srun --jobid="$CURSOR_SLURM_JOBID" --overlap -c 4 bash -lc '...'. Never heavy work on the login node.
- Never regenerate goldens just to go green. Do not mix bug fixes into a layout move.
- Keep one integration owner; update .agent/tasks/tasks.json after each meaningful increment.
```
