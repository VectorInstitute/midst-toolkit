# TabDiff mutation audit report (2026-12-01)

**Verdict:** Audit COMPLETE. Required M1–M10 executed and restored; blind B1–B5 executed. **No survivors** among conclusive mutants. TD-C remains `in_progress` (model/ unstarted).

## Candidate / environment

- Candidate: `7a27ce3efa7c8559f18047d46182f8d46720fab8` on `bz-tabdiff` (= `origin/bz-tabdiff`)
- Stale handoff ref `e4423c4` noted in `.tomorrow/` / older worklog text; **not** used
- Allocation: SLURM **448749** (`bash`) on **bn104** (user-requested; 448748 also RUNNING but unused after switch)
- Isolation: `.worklog/logs/tabdiff-mut-iso-202612011153/{pristine,work}` (shared FS; `/tmp` is node-local and was abandoned)
- Interpreter: live `.venv` Python 3.12.3 + `PYTHONPATH=work/src:audit_plugin` (`uv run` from work/ would create a venv; avoided)
- Versions: pytest 9.1.1, torch 2.13.0+cu130, coverage 7.14.3; mutmut/cosmic_ray/mutatest/mutpy **missing** → manual path
- Magic env vars explicitly unset for every command
- Work-only overlays (pristine stays pure 7a27ce3): dirty `alpha_precision.py` (dict-iteration fix), `.notes/tabdiff-DESIGN.md`
- Live TabDiff paths `git diff --quiet 7a27ce3` → clean; `alpha_precision.py` dirty in live unrelated tree

## Baselines

| Suite | Live | Isolated (with overlays) |
| --- | --- | --- |
| Nonintegration | 110 passed, 1 deselected, 4 xfailed (13.22s) | 110 passed, 1 deselected, 4 xfailed (13.25s / final 14.47s) |
| Integration | 9 passed, 7 deselected (52.83s) | 9 passed, 7 deselected (52.27s) |

Without overlays, isolated Magic failed (`RuntimeError: dictionary changed size during iteration` in clean `alpha_precision`) and `test_design_doc` skipped.

## Scores

- **Manual M1–M10:** killed=9, survived=0, excluded_inconclusive=1 → score **9/(9+0) = 100%** (excluded 1)
- **Blind B1–B5:** killed=5, survived=0, excluded=0 → score **5/(5+0) = 100%** (excluded 0)
- **Combined (M1–M10 + B1–B5):** killed=14, survived=0, excluded=1 → score **14/(14+0) = 100%** (excluded 1)
- Supplemental: M7b inconclusive (hang); M7c killed (sanitize-instead-of-drop)
- killed by strict XPASS: 0; equivalent: 0; invalid: 0

## Mutant table

| ID | kind | file | function | mutation | hash | targeted | broader/int | proof | outcome | killing failure / gap | restored |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | manual | `tests/integration/models/tabdiff/test_magic_quality.py` | _deletion_would_remove_protected | always return True | `a33345d693ca` | tests/integration/models/tabdiff/test_ma | narrow | True | **killed** | E   AssertionError: assert True is False | True |
| M2 | manual | `tests/integration/models/tabdiff/check_magic_comparison.py` | validate_report | early return 10 | `732e66871055` | tests/unit/models/tabdiff/test_magic_com | narrow | True | **killed** | FAILED tests/unit/models/tabdiff/test_magic_comparison.py::test_rejects_mismatches_even_when_summary_says_equal[mismatch | True |
| M3 | manual | `tests/integration/models/tabdiff/test_magic_quality.py` | _select_eval_checkpoint | require_best_ema returns None | `76abc86eca99` | tests/integration/models/tabdiff/test_ma | narrow | True | **killed** | E   Failed: DID NOT RAISE FileNotFoundError | True |
| M4 | manual | `tests/integration/models/tabdiff/test_magic_quality.py` | _load_bundle | omit cat_schedule.load_state_dict | `d5e9f34285ce` | tests/integration/models/tabdiff/test_ma | narrow | True | **killed** | FAILED tests/integration/models/tabdiff/test_magic_quality.py::test_load_bundle_applies_denoiser_and_both_schedules | True |
| M5 | manual | `tests/integration/models/tabdiff/test_magic_quality.py` | _reject_invalid_latent_samples | early return from rejection | `0877b6ca8906` | tests/integration/models/tabdiff/test_ma | narrow | True | **killed** | E   Failed: DID NOT RAISE InvalidLatentSamplesError | True |
| M6 | manual | `tests/integration/models/tabdiff/test_magic_quality.py` | _samples_for_artifact_metrics | return in-memory DataFrame | `4dcb88d42864` | tests/integration/models/tabdiff/test_ma | narrow | True | **killed** | FAILED tests/integration/models/tabdiff/test_magic_quality.py::test_artifact_scoring_uses_reloaded_samples_csv | True |
| M7 | manual | `src/midst_toolkit/models/tabdiff/tabdiff/models/unified_ctime_diffusion.py` | UnifiedCtimeDiffusion.sample_all | invert NaN mask when keep_nan_samples=False | `40eb13c4cec8` | tests/unit/models/tabdiff/test_checkpoin | narrow | False | **inconclusive** | timeout/hang in sample_all empty-progress loop; no fail-fast assertion | True |
| M7b | manual | `src/midst_toolkit/models/tabdiff/tabdiff/models/unified_ctime_diffusion.py` | UnifiedCtimeDiffusion.sample_all | discard entire mixed batch | `28f13a8d52b6` | tests/unit/models/tabdiff/test_checkpoin | narrow | False | **inconclusive** | timeout/hang in sample_all empty-progress loop; no fail-fast assertion | True |
| M7c | manual | `src/midst_toolkit/models/tabdiff/tabdiff/models/unified_ctime_diffusion.py` | UnifiedCtimeDiffusion.sample_all | sanitize instead of drop when keep_nan_samples=False | `27c25c29e795` | tests/unit/models/tabdiff/test_checkpoin | narrow | True | **killed** | FAILED tests/unit/models/tabdiff/test_checkpoint.py::test_sample_all_keeps_valid_rows_from_mixed_nan_batch | True |
| M8 | manual | `src/midst_toolkit/models/tabdiff/tabdiff/trainer.py` | Trainer.run_loop | curr_epoch > 4000 -> >= | `950f9fe18108` | tests/unit/models/tabdiff/test_checkpoin | narrow | True | **killed** | E   AssertionError: assert not [PosixPath('/tmp/pytest-of-behnzaman/pytest-14/test_best_checkpoints_not_writ0/ckpt/best_ | True |
| M9 | manual | `src/midst_toolkit/models/tabdiff/tabdiff/trainer.py` | Trainer.__init__ | penultimate token as epoch | `c89463fd44a7` | tests/unit/models/tabdiff/test_checkpoin | narrow | True | **killed** | E   ValueError: invalid literal for int() with base 10: 'model' | True |
| M10 | manual | `src/midst_toolkit/models/tabdiff/process_dataset.py` | process_data | ignore test_path; force resplit | `88d64510448b` | tests/unit/models/tabdiff/test_preproces | narrow | True | **killed** | FAILED test_process_data_with_test_path_does_not_resplit[berka]: assert 115 == 128 (silent resplit) | True |
| B1 | blind | `src/midst_toolkit/models/tabdiff/tabdiff/trainer.py` | Trainer._anneal_lr | anneal ignores frac_done | `f60af5b46ded` | tests/unit/models/tabdiff/test_trainer_h | narrow | True | **killed** | FAILED tests/unit/models/tabdiff/test_trainer_helpers.py::test_anneal_lr_scales_with_step_fraction | True |
| B2 | blind | `src/midst_toolkit/models/tabdiff/tabdiff/models/unified_ctime_diffusion.py` | UnifiedCtimeDiffusion.q_xt | flip move_chance comparison | `a1508edec3e6` | tests/unit/models/tabdiff/test_diffusion | narrow | True | **killed** | FAILED tests/unit/models/tabdiff/test_diffusion_helpers.py::test_q_xt_identity_at_move_chance_zero | True |
| B3 | blind | `tests/integration/models/tabdiff/check_magic_comparison.py` | _check_artifact_rows | drop hash equality check | `f9a4429b3c9b` | tests/unit/models/tabdiff/test_magic_com | narrow | True | **killed** | E   Failed: DID NOT RAISE ValueError | True |
| B4 | blind | `src/midst_toolkit/models/tabdiff/utils_train.py` | update_ema | update_ema no-op | `0dc81146e3c5` | tests/unit/models/tabdiff | narrow | True | **killed** | FAILED tests/unit/models/tabdiff/test_noise_ema.py::test_update_ema_rate_extremes | True |
| B5 | blind | `src/midst_toolkit/models/tabdiff/tabdiff/models/noise_schedule.py` | PowerMeanNoise_PerColumn.inverse_to_t | swap inverse_to_t subtraction operands | `4ffa3ee332be` | tests/unit/models/tabdiff | narrow; broader rc=0; int rc=1 | True | **killed** | /fs02/home/behnzaman/midst-toolkit/.worklog/logs/tabdiff-mut-iso-202612011153/work/tests/integration/models/tabdiff/test | True |

## Highest-risk findings (proposals only; not fixed)

1. **sample_all empty-batch hang (M7/M7b):** inverting or discarding the keep_nan_samples=False filter can zero `num_generated` growth and loop forever. Unit pins catch wrong retained values (M7c) but do not fail-fast on non-progress. Proposal: assert `sample.shape[0] > 0` or bound loop iterations in tests / production guard.
2. **PowerMeanNoise_PerColumn.inverse_to_t (B5):** unit/nonintegration stayed green; only Magic integration failed via InvalidLatentSamplesError. Proposal: direct unit pin on inverse_to_t round-trip / monotonic mapping.
3. Clean **alpha_precision** at 7a27ce3 deletes during iteration under `naive_only` — live dirty fix required for Magic scoring on the clean candidate.

## Exclusions / tool limits

- No automated mutation tool available; manual 10 + 5 blind (+ M7b/M7c).
- Uncovered TabDiff scripts (`download_dataset`, `eval_impute`, `main.py`, large parts of `eval/`) excluded.
- Alternates A–E not executed (primary M/B list completed).

## Restoration / safety proof

- work/ mutation targets hash-match pristine/ (pure 7a27ce3)
- Final isolated nonintegration baseline: 110 passed, 1 deselected, 4 xfailed
- Live TabDiff paths unchanged vs 7a27ce3; pyproject/uv.lock unchanged
- `.magic/run1`, `run2`, `compare.json` untouched (compare.json size 4047)
- No goldens regenerated; no model/ extraction; no commit/push
- Unrelated dirty files left as listed in the task prompt

## Artifact index

- Manifest: `.worklog/logs/2026-12-01-tabdiff-mutation-manifest.json`
- Results JSONL: `.worklog/logs/2026-12-01-tabdiff-mutation-results.jsonl`
- Isolation + per-mutant diffs/outputs: `.worklog/logs/tabdiff-mut-iso-202612011153/`
- Coverage: `.worklog/logs/tabdiff-mut-iso-202612011153/coverage/`
