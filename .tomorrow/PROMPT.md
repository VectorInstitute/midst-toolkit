# Session start prompt (copy everything below the line)

---

```text
Continue TabDiff on branch bz-tabdiff @ SHIM_DROP_TIP (TD-C model/ + public imports + shim drop verified).

Read in order:
1. .tomorrow/README.md (entire file — this is the forward plan)
2. .agent/tasks/tasks.json (TD-A, TD-B, TD-B2, TD-B3, TD-B4, TD-B5, TD-MUT, TD-C)
3. .agent/AGENT.md
4. Skim .worklog/2026-12-01.md for decisions only (not a second status table)

Reconcile the tracker with `git status` and the actual tree before acting. Do not trust stale notes over code.
Current HEAD is SHIM_DROP_TIP (includes Gate C model/ extract + public import bind + vendored model shim drop).

Current status (as of 2026-12-01 after shim drop):
- TD-A/B/B2/B3/B4/B5/MUT = verified.
- TD-C = verified: saved-report predicate + model/ extract + public imports + shim drop.
  Canonical: src/midst_toolkit/models/tabdiff/model/{modules,diffusion,noise_schedule}.py
  Vendored tabdiff.modules/models model re-exports removed (empty dirs untracked).
  Step-3 verify: 116 passed / 1 deselected / 4 xfailed (unit+B5); 16 passed (integration).
  Logs: .worklog/logs/2026-12-01-tabdiff-step3-drop-shims-{unit,integration}.txt

Required work this session (only if asked):
1. Later layout moves one at a time: utils → dataset → preprocessing → pipeline → config.
2. Do not start those moves unless explicitly requested.

Hard rules:
- Do not amend pushed commits 2877428 / 5db8870 / 2d06636 / bbbdd96 / e4423c4 / 7a27ce3 / b920ef7 / 4217249 / 59ba1bb / 5e1f13f / 16024b9 / SHIM_DROP_TIP.
- Do not commit or push unless I ask.
- Stage only TabDiff-related paths; ignore dirty clavaddpm, tartan_federer, rebuttal/ensemble PDFs, scripts.
- Shell: reuse/create cursor-agent SLURM job; run checks with srun --jobid="$CURSOR_SLURM_JOBID" --overlap -c 4 bash -lc '...'. Never heavy work on the login node.
- Never regenerate goldens just to go green. Do not mix bug fixes into a layout move.
- Do not delete .magic/run1 or .magic/run2. Do not invoke .run_magic_quality.sh.
- Keep one integration owner; update .agent/tasks/tasks.json after each meaningful increment.
```
