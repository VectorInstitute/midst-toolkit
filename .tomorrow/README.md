# TabDiff refactor — agent handoff (start here)

**Updated:** 2026-12-01
**Branch:** `bz-tabdiff` @ `d9b13ec` on `origin/bz-tabdiff`
**Upstream pin:** MinkaiXu/TabDiff `@ 5ecdb33`
**Do not amend (pushed):** `2877428` (vendored source), `5db8870` (restored `eval/`), `2d06636`, `bbbdd96`, `e4423c4`, `7a27ce3`, `b920ef7`, `4217249`, `59ba1bb`, `5e1f13f`, `16024b9`, `2b5f785`, `632d30b`, `0ef3b8d`, `052069b`, `acc366b`, `bf696d5`, `13db5b9`, `56da7b5`, `1dab5b3`, `c721901`, `d9b13ec`
Local tree may still have unrelated dirty files. Reconcile with `git status`. Older notes that say current HEAD is `e4423c4` or `c721901` are stale relative to tip `d9b13ec`.

This folder is the **forward plan** for continuing the TabDiff → TabSyn-layout refactor.
Structured status lives in [`.agent/tasks/tasks.json`](../.agent/tasks/tasks.json) (`TD-A`, `TD-B`, `TD-B2`, `TD-B3`, `TD-B4`, `TD-B5`, `TD-MUT`, `TD-C`, `TD-C-UTILS`, `TD-C-CONFIG`, `TD-REF-DEL`, `TD-PR-MEDIA`).
Done-work narrative: [`.worklog/2026-11-30.md`](../.worklog/2026-11-30.md), [`.worklog/2026-12-01.md`](../.worklog/2026-12-01.md).  
Verification rubric: [`.agent/AGENT.md`](../.agent/AGENT.md).  
Change-tracking policy: [`.agent/change_tracking.md`](../.agent/change_tracking.md).

---

## Paste this to start a new session

Copy from [PROMPT.md](PROMPT.md) (canonical paste block). Short form:

```text
Continue TabDiff on branch bz-tabdiff @ d9b13ec (origin).
Read .tomorrow/README.md (entire), then .agent/tasks/tasks.json and .agent/AGENT.md.
Reconcile tracker with git status before acting.

Status: TD-A/B/B2/B3/B4/B5/MUT/C/C-UTILS/C-CONFIG/REF-DEL verified; TD-PR-MEDIA implemented in working tree (demo media removed). Gate C model/ extract at 4217249; public import bind at 59ba1bb; shim drop at 2b5f785; utils extract at 052069b; config extract at 56da7b5; unused tests/reference removed by TD-REF-DEL at d9b13ec.
Canonical model/: src/midst_toolkit/models/tabdiff/model/{modules,diffusion,noise_schedule}.py; public utils: midst_toolkit.models.tabdiff.utils; public config: midst_toolkit.models.tabdiff.config.
Next, only when requested: review and record the dataset/preprocessing boundary; do not move dataset.py yet.
Do not amend pushed commits. Stage only TabDiff-related paths. Ignore clavaddpm / tartan_federer / rebuttal noise.
Use cursor-agent SLURM job for shell. Never regenerate goldens just to go green.
Do not delete .magic/run1 or .magic/run2.
```

---

## What this refactor is (and is not)

**Is:** Behavior-preserving **layout** refactor of vendored TabDiff into the same package shape as `midst_toolkit.models.tabsyn`, with goldens/characterization as the oracle.

**Is not:** A research experiment, a silent algorithm change, a golden refresh, or fixing unrelated toolkit failures (tartan, ClavaDDPM). The AlphaPrecision `naive_only` dict-iteration fix in `b920ef7` was a separate non-layout follow-up from TD-MUT, not a Gate C move.

**Why:** One responsibility per module (`config` / `dataset` / `preprocessing` / `pipeline` / `utils` / `model/`) so imports, import-linter, and later reuse of tabsyn/`common` are possible without depending on the upstream dump layout.

**Target layout:**

```text
src/midst_toolkit/models/tabdiff/
  config.py
  dataset.py
  preprocessing.py
  pipeline.py          # TabDiff / Trainer-facing API
  utils.py
  model/
    modules.py
    diffusion.py
    noise_schedule.py
```

Design notes (personal, gitignored): `.notes/tabdiff-DESIGN.md` — docs test skips if absent.  
Evaluation: eventually drop TabDiff `eval/` + `tabdiff/metrics.py`; use `midst_toolkit.evaluation`.  
**Keep:** imputation, integer dequantization, `X_*` npy names, Berka/diabetes fixture contracts.

Mirror for style: `src/midst_toolkit/models/tabsyn/`.

---

## Current gate status (reconcile before acting)

| Task | Gate | Status | Meaning |
| --- | --- | --- | --- |
| `TD-A` | Gate A | **verified** (2026-11-30) | Comparison in [gate-a-rerun-2026-11-30.md](gate-a-rerun-2026-11-30.md), taken at `bbbdd96`. Not repeated after later TabDiff-only commits |
| `TD-B` | Gate B | **verified** (recorded 2026-11-27) | Import boundary fixed; berka + diabetes goldens. Counts below are from that day |
| `TD-B2` | Unit pins | **verified** (landed in `e4423c4`) | 50 passed, 3 xfailed on that commit. Review: ship-with-fixes. Later B4 added a 4th xfail |
| `TD-B3` | Magic quality | **verified** (recorded 2026-12-01) | SLURM `448424` COMPLETED. GPU pair matched. Leave `.magic` artifacts in place |
| `TD-B4` | Unit pin hardening | **verified** (2026-12-01) | 54 passed, 4 xfailed on cursor-agent 448748. Numeric `"?"` TypeError characterized + 4th strict xfail; categorical `"nan"` pass; resume/4000/beta pins |
| `TD-B5` | Magic harness | **verified** (2026-12-01) | 7 unmarked harness pins collected/passed on cursor-agent 448748; full Magic case still `integration_test`. `.magic/run1`/`run2` intact |
| `TD-MUT` | Mutation audit | **verified** (2026-12-01) | Audit at `7a27ce3`; follow-up pins + AlphaPrecision naive_only fix in `b920ef7`. Report: `.worklog/logs/2026-12-01-tabdiff-mutation-report.md` |
| `TD-C` | Gate C | **verified** (2026-12-01) | Predicate + `model/` extract (`4217249`) + public import bind (`59ba1bb`) + shim drop (`2b5f785`) + utils extract (`052069b`). |
| `TD-C-UTILS` | Utils extract | **verified** (2026-12-01) | Public `utils.py` with recover/EMA helpers; trainer/utils_train compatibility aliases; tip `052069b`. |
| `TD-C-CONFIG` | Config extract | **verified** (2026-12-01) | Public config leaf + legacy alias identity; focused 9, unit/B5 125 passed + 4 xfailed, integration 16 passed; tip `56da7b5`. |
| `TD-REF-DEL` | Reference cleanup | **verified** (2026-12-01) | Unused `tests/reference/tabdiff_original` + `load_reference` removed; zero live consumers; unit/B5 + integration re-pin with Magic unset; committed/pushed tip `d9b13ec`. |
| `TD-PR-MEDIA` | Package demo media | **verified** (2026-12-01) | Deleted `images/tabdiff_demo.{gif,mp4}` + `tabdiff_flowchart.jpg` (~4.75 MB); README embeds replaced with upstream `MinkaiXu/TabDiff` @ `5ecdb33`; LICENSE unchanged. Working-tree increment on tip `d9b13ec`. |

```mermaid
flowchart LR
  B3[TD-B3 GPU pair done]
  B4[TD-B4 unit pins]
  B5[TD-B5 harness]
  MUT[TD-MUT audit]
  C[TD-C model move]
  B3 --> C
  B4 --> C
  B5 --> C
  MUT -.-> C
```

### Evidence already on record for TD-B (do not redo Gate B from scratch)

Recorded under phase0 notes (since removed from `.tomorrow`; summary kept here):

| Check | Result | Where it was recorded |
| --- | --- | --- |
| `pytest tests/unit/models/tabdiff -m "not integration_test"` | 38 → **39** passed | Phase 0 / 0b @ `2d06636` + Phase 0b tests |
| `pytest tests/integration/models/tabdiff -m integration_test` | 6 → **8** passed | goldens × berka/diabetes + checkpoint reload smoke |
| Import `tabdiff.models` under pytest | Fixed via `path_helper.load_implementation()` | No longer the open failure |

Historical: `e4423c4` added more unit tests and `tests/integration/models/tabdiff/test_magic_quality.py`. The old 39/8 counts are historical. After B4/B5, the 2026-12-01 re-pin passed with 54 unit tests, 4 xfails, and 9 integration tests; its integration selector deselected the 7 unmarked B5 harness checks, whose separate verification remains on `TD-B5`. Include `test_magic_quality.py` explicitly in non-integration runs so those checks execute. With Magic env overrides unset, the integration Magic case stays at 2 epochs and 128 samples. Current branch tip is `b920ef7` (mutation-audit follow-ups + AlphaPrecision naive_only fix on top of `7a27ce3`).


### Gate A

Recorded 2026-11-30 in [gate-a-rerun-2026-11-30.md](gate-a-rerun-2026-11-30.md), compared with [pre-change-check-baseline.md](pre-change-check-baseline.md). Re-run only if non-TabDiff code that this gate covers changes again.

---

## Operating rules (every session)

1. **Read** `.tomorrow/README.md`, `.agent/tasks/tasks.json`, then reconcile with `git status` and the tree.
2. **One primary increment** at a time. Update the tracker after it (`planned` → `in_progress` → `implemented` → `verified`).
3. **Mark `verified` only with observed commands/outcomes** for the code state you actually tested (commit **and** relevant dirty paths).
4. **SLURM:** reuse/create `cursor-agent` job; run checks with `srun --jobid="$CURSOR_SLURM_JOBID" --overlap -c 4 bash -lc '...'`.
5. **Git:** no commit unless asked; no amend of pushed commits; stage **only** TabDiff-related paths; leave clavaddpm/tartan/rebuttal/ensemble noise alone.
6. **Goldens:** never silent-refresh. Regenerate only if you prove a protocol mismatch and document it.
7. **Do not mix** layout moves with intentional bug fixes or dependency upgrades in the same increment.

---

## Invariants that must survive (ML / MIDST)

Check these against [`.agent/AGENT.md`](../.agent/AGENT.md) §4 whenever preprocess/train/sample/checkpoint code moves:

| Invariant | How it is locked today |
| --- | --- |
| Supplied train/test splits (`require_supplied_splits`); no silent resplit | Unit preprocess / membership tests |
| No TabDiff-native `*_dcr` 50/50 resplit path | Removed; DCR via MIDST evaluation; `main.py` raises on `dcr` in dataname |
| Prefitted encoders: Berka **identity** vs diabetes fixture **densify + inverse** | `test_preprocess.py`; do not “fix” densify |
| Column order / roles / recover ↔ split | Unit recover/dataset tests |
| `X_*` npy names + info.json contracts | Preprocess goldens |
| Golden protocol: seed `0`, CPU, batch `32`, 2 epochs, 20 samples, per-column schedulers (`power_mean_per_column` / `log_linear_per_column`) | `golden_runner.py` constants + `test_golden.py` |
| Checkpoint reload → sample | `tests/integration/models/tabdiff/test_train.py` |
| Sole test import site for implementation under test | `tests/integration/models/tabdiff/golden_runner.py` (+ `path_helper.py`) |

**Known defects — pin, do not “fix while moving”** (separate later tasks, test-first):

- `column_info` top-level overwrite in `process_data` (strict xfail)
- `dataset_from_csv` argument order / missing `n_classes` (strict xfail)
- categorical counter encoding hits `UnboundLocalError` (strict xfail)
- Non-ordinal cat encodings can blow up (want explicit `NotImplementedError` later)

`pdb.set_trace` is gone from vendored `process_dataset.py`. Historical note: the former shadow copy under `tests/reference/tabdiff_original` had the upstream calls; that unused tree was removed by `TD-REF-DEL`. A passing unit test writes `best_model_*` at epoch 4001. `TD-B4` adds the check that epoch 4000 writes nothing. Changing that gate is a behavior change, not a layout move. Raw numeric `"?"` and `" ?"` currently `TypeError` in integer detection (`col_data % 1 == 0`) before replacement; pin the desired numeric NaN retention as a strict xfail, and keep categorical `"?"` → `"nan"` as a passing check.

Env patches already expected on the working tree (pandas 3 / recent torch): dtype guard for `'nan'` assignment; no `ReduceLROnPlateau(verbose=...)`.

**Name collision:** package CDTD Info is `diabetes_cdtd_legacy.json` — not the competition/test fixture name `"diabetes"`. Fixture: `tests/integration/assets/tabdiff_diabetes/`.

---

## `TD-C` — verified (predicate + model/ extract + public imports + shim drop)

`TD-B4` / `TD-B5` verified and short-budget re-pin passed on cursor-agent `448748` (2026-12-01). Leave `.magic/run1` and `.magic/run2` alone. Do not export `TABDIFF_MAGIC_*`.

1. ~~Short-budget unit + integration re-pin~~ (done).
2. ~~`TD-C` saved-report comparison predicate~~ (verified).
3. ~~`model/` extract~~ (landed in `4217249`).
4. ~~Public model imports~~ (production + tests/golden_runner at `59ba1bb`).
5. ~~Drop vendored model re-export shims~~ (step 3 at `2b5f785`).
6. ~~Extract leaf utilities to public `utils.py`~~ (`TD-C-UTILS` at `052069b`).

The predicate is `tests.integration.models.tabdiff.check_magic_comparison`. It validates the saved report's 8000-epoch profile, 10 checkpoint pairs, and saved artifact-hash facts. It does not reload checkpoint weights or recompute artifact hashes. Run through the active cursor-agent allocation (`448748` if still active):

```bash
srun --jobid=448748 --overlap -c 4 env -u TABDIFF_MAGIC_EPOCHS -u TABDIFF_MAGIC_SAMPLES -u TABDIFF_MAGIC_ARTIFACT_DIR uv run python -m tests.integration.models.tabdiff.check_magic_comparison tests/integration/models/tabdiff/.magic/compare.json
```

The real saved report passed with 10 checkpoint pairs on `448748`. Final combined verification passed: **110 passed, 1 deselected, 4 xfailed in 14.76s**, including 49 predicate cases and the 7 B5 harness checks; Ruff lint and format checks passed. Evidence is recorded on `TD-C`. This check starts no training and preserves `.magic/run1` and `.magic/run2`.

## `TD-B3` GPU pair — done (verified 2026-12-01)

SLURM job `448424` finished on 2026-11-30 (`COMPLETED`, exit `0:0`, `01:43:34` on `bn004`, `rtx6000_b2`). The comparison was inspected and written into the tracker on 2026-12-01.

Evidence (gitignored under `tests/integration/models/tabdiff/.magic/`):

- `compare.json`: `weights_equal=true`, `samples_equal=true`, 10 checkpoint pairs with positive matched counts, empty mismatch lists, `quality_diffs=[]`, `metrics_diffs=[]`
- Best EMA: `best_ema_model_1.2392_6017.pt` (`matched=164`)
- Both runs: CUDA, seed 0, 8000 epochs, 17118 samples; alpha `0.9927733527791542`; beta `0.48651322194960467`
- Logs: `.magic/slurm-448424.out`, `.magic/run1.log`, `.magic/run2.log`

Do not submit another Magic GPU job unless Behnoosh asks. Job `448405` remains an older non-deterministic 2048-sample run and is not a weight match. The 1-epoch CPU probe remains a probe only. The comparator’s general empty-inventory weakness does **not** mean this completed 448424 comparison was empty.

## Gate A (`TD-A`) — done

Prove the rest of the toolkit still matches the known baseline **before** rearranging TabDiff files. This was done 2026-11-30 at `bbbdd96`. Repeat it only if non-TabDiff code covered by the gate changes again.

### Commands (TabDiff excluded from ruff/unit by design; mypy already skips tabdiff)

```bash
uv run ruff check src/midst_toolkit --extend-exclude "src/midst_toolkit/models/tabdiff/**"
uv run ruff format --check --force-exclude --exclude "src/midst_toolkit/models/tabdiff/**" --exclude "mypy_disallow_legacy_types.py" --exclude "*.ipynb" src/midst_toolkit
uv run sh ./run_mypy.sh
uv run pytest tests/unit -q --ignore=tests/unit/models/tabdiff
uv run pytest tests/integration/models/tabsyn -q
uv run pytest tests/integration/models/clavaddpm -q
```

### Compare against (2026-11-26)

Full table: [pre-change-check-baseline.md](pre-change-check-baseline.md).

Known issues — **do not fix as TabDiff work**:

- `ruff format`: `tartan_federer_attack.py` would be reformatted
- Unit: `test_mlp_classifier` (CUDA/CPU device mismatch on GPU nodes; passed on CPU)
- Unit: `test_alpha_precision_evaluation` float drift on `delta_precision_alpha_OC`
- ClavaDDPM integration: 3 failures (weights atol, cluster reload, synthetic `trans` shape)

The 2026-11-30 comparison is [gate-a-rerun-2026-11-30.md](gate-a-rerun-2026-11-30.md). `TD-C` stays behind verified `TD-B4` and `TD-B5` (Magic comparison already verified under `TD-B3`), not behind another Gate A run.

---

## Next after Gate C model/ (only when asked)

The Magic pair, B4/B5, MUT, predicate, **`model/` extract**, **public import bind**, **vendored model re-export removal**, and **`utils` extract** are **verified** (`4217249` / `59ba1bb` / `2b5f785` / `052069b`). Prefer these verify commands after any later layout move (explicitly include `test_magic_quality.py`). Historical re-pin after `e4423c4` + B4/B5 used:


```bash
uv run pytest tests/unit/models/tabdiff tests/integration/models/tabdiff/test_magic_quality.py -m "not integration_test" -q
uv run pytest tests/integration/models/tabdiff -q
```

Do not export `TABDIFF_MAGIC_EPOCHS`, `TABDIFF_MAGIC_SAMPLES`, or `TABDIFF_MAGIC_ARTIFACT_DIR` for this re-pin. The Magic test then stays on 2 epochs and 128 samples and does not keep artifacts. Update `TD-B` / `TD-B2` evidence with the counts you actually see. If anything fails: **diagnose; do not move modules; do not refresh goldens** unless a protocol mismatch is proven.

---

## Gate C first move only (`TD-C`)

### Preconditions (completion gate)

1. `TD-B3`, `TD-B4`, and `TD-B5` are **verified** (not merely recorded).
2. Short-budget unit + integration re-pin with Magic env vars unset is green.
3. Final verification of the executable saved-report comparison predicate is recorded, including rejection of empty checkpoint inventories, zero matched counts, missing required checkpoints, mismatches, and false equality. This validates saved report facts and preserves the nonempty job `448424` record; it does not reload weights or recompute hashes.

### Goal (one increment)

Extract **`model/`** from the vendored tree without changing numerical/train/sample behavior:

| New path | From (approx.) |
| --- | --- |
| `model/modules.py` | `tabdiff/modules/main_modules.py` (+ transformer pieces as needed) |
| `model/diffusion.py` | `tabdiff/models/unified_ctime_diffusion.py` |
| `model/noise_schedule.py` | `tabdiff/models/noise_schedule.py` |

Update imports so the package and `golden_runner` / unit imports still hit the real implementation. Prefer thin re-exports at old paths temporarily if that keeps the increment small — but do not leave the tree half-broken.

### Verify after the move

```bash
uv run pytest tests/unit/models/tabdiff tests/integration/models/tabdiff/test_magic_quality.py -m "not integration_test" -q
uv run pytest tests/integration/models/tabdiff -m integration_test -q
```

### Stop

When those pass: update `TD-C` → `verified` for **this** increment (or split child tasks if you only partially moved). **Do not** continue into `dataset.py` / `preprocessing.py` / bug fixes in the same session unless Behnoosh explicitly asks.

### Later Gate C sessions (not tomorrow unless asked)

Revised order after the verified `model/` and `utils.py` increments:

1. `TD-C-CONFIG` is verified at `56da7b5`. `TD-REF-DEL` removed the unused `tests/reference` shadow tree at `d9b13ec`. `TD-PR-MEDIA` removed package demo media and pointed README at upstream.
2. **Next, only when requested: perform a dataset-boundary review before implementation.** Map `utils_train.py` dataset orchestration separately from the transforms in `src/data.py`; decide the exact `dataset.py` / `preprocessing.py` split from the real dependency graph. Do not treat this as a mechanical rename.
3. Move `dataset.py`, `preprocessing.py`, and `pipeline.py` one increment at a time only after that review records scope, invariants, consumers, and acceptance criteria. The graph review may adjust their order.
4. Point each production and `golden_runner` consumer at its new public path in the same increment that establishes that path; do not defer all public binding until the end.
5. Activate import-linter for the completed public TabDiff package boundaries (`uv run lint-imports`).
6. `dedupe` — share tabsyn/`common` only where tests prove identical behavior; **keep** TabDiff transform stack local (dequant + sentinels differ).
7. `fix-bugs` — separate test-first commits; update goldens only when behavior change is intentional.
8. `verify` — seeded golden diff; timing; suite budget.
9. `review` — fresh independent review on the diff.
10. `cleanup` — old top-level scripts; refresh design notes to final layout; examples under `examples/tabdiff/` later. (`tests/reference/` already removed by `TD-REF-DEL`.)

Dataset-specific cleaners (beijing, news, …) and top-level scripts eventually move to `examples/tabdiff/`. `process_data` should take directory args instead of cwd-relative paths when that increment is reached.

---

## Key paths

| Role | Path |
| --- | --- |
| Vendored package (still upstream-shaped) | `src/midst_toolkit/models/tabdiff/` |
| Unit tests | `tests/unit/models/tabdiff/` |
| Integration + runner | `tests/integration/models/tabdiff/` |
| Magic quality runner (8000 epochs; not the default pytest budget) | `tests/integration/models/tabdiff/.run_magic_quality.sh` |
| Berka assets / goldens | `tests/integration/assets/tabdiff/` |
| Diabetes assets / goldens | `tests/integration/assets/tabdiff_diabetes/` |
| Shadow reference | **removed** by `TD-REF-DEL` (was `tests/reference/`; unused; no live consumers) |
| Package demo media | **removed** by `TD-PR-MEDIA` (was `src/midst_toolkit/models/tabdiff/images/`; docs-only; upstream link retained) |
| Tabsyn layout mirror | `src/midst_toolkit/models/tabsyn/` |
| Task tracker | `.agent/tasks/tasks.json` |
| Gate A baseline numbers | `.tomorrow/pre-change-check-baseline.md` |

---

## Dirty tree noise (ignore while on TabDiff)

Do **not** stage with TabDiff work unless asked:

- `src/midst_toolkit/models/clavaddpm/**`, related tests
- `src/midst_toolkit/attacks/tartan_federer/**`, examples
- Rebuttal / ensemble PDFs and summary markdown
- Unrelated `pyproject.toml` / `uv.lock` churn

---

## After you finish a session

1. Keep the recorded `TD-C` / `TD-C-UTILS` / `TD-C-CONFIG` / `TD-REF-DEL` / `TD-PR-MEDIA` / `TD-MUT` evidence; tip is `d9b13ec` (reference tree removed; package demo media cleanup in working tree via `TD-PR-MEDIA`).
2. Append a short entry to `.worklog/YYYY-MM-DD.md`.
3. Leave the next concrete `next_action` in the tracker: after `TD-PR-MEDIA`, review the dataset/preprocessing boundary before authorizing another move.

---

## Files in this folder

| File | Role |
| --- | --- |
| **README.md** (this file) | Forward plan |
| **PROMPT.md** | Paste block for a new session |
| **pre-change-check-baseline.md** | Frozen 2026-11-26 Gate A numbers |
| **gate-a-rerun-2026-11-30.md** | Gate A comparison at `bbbdd96` |

Older duplicate Gate-B procedure notes were removed so agents do not restart characterization.
