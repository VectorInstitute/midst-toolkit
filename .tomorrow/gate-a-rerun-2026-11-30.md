# Gate A re-run (TD-A)

Recorded 2026-11-30. Compared with [pre-change-check-baseline.md](pre-change-check-baseline.md) (2026-11-26).

Later the same day, TabDiff-only commit `e4423c4` moved HEAD. This comparison was not repeated.

## Code state

- Branch `bz-tabdiff` @ `bbbdd96`, even with `origin/bz-tabdiff`.
- TabDiff sources under `src/midst_toolkit/models/tabdiff/` match HEAD.
- Dirty and included in this run (not fixed): `src/midst_toolkit/common/config.py`, `src/midst_toolkit/models/clavaddpm/{dataset.py,dataset_utils.py,train.py}`, `tests/unit/models/clavaddpm/test_dataset_utils.py`, `src/midst_toolkit/attacks/tartan_federer/tartan_federer_attack.py`, tartan example files.
- Those ClavaDDPM edits add an optional pre-encoded categorical path. Defaults stay `label_encoders_path=None`, `categorical_values_are_encoded=False`, `data_split_random_state=42` (the previous function default). They do not change the integration default path.

## Environment

SLURM job `448273` (`cursor-agent`), CPU partition, node `bn104`, 4 CPUs, 128G. Commands via `srun --jobid=448273 --overlap -c 4`.

The 2026-11-26 full table was A40 job `445646`. The CPU follow-up for the two unit failures was job `445711` on `bn104`.

## Commands

```bash
uv run ruff check src/midst_toolkit --extend-exclude "src/midst_toolkit/models/tabdiff/**"
uv run ruff format --check --force-exclude --exclude "src/midst_toolkit/models/tabdiff/**" --exclude "mypy_disallow_legacy_types.py" --exclude "*.ipynb" src/midst_toolkit
uv run sh ./run_mypy.sh
uv run pytest tests/unit -q --ignore=tests/unit/models/tabdiff
uv run pytest tests/integration/models/tabsyn -q
uv run pytest tests/integration/models/clavaddpm -q
```

## Comparison

| Check | 2026-11-26 (A40 `445646`) | 2026-11-30 (CPU `bn104`, job `448273`) |
| --- | --- | --- |
| `ruff check` | Passed | Passed |
| `ruff format --check` | Failed: `tartan_federer_attack.py` would be reformatted (93 files already formatted) | Failed: same file, 93 files already formatted |
| `mypy` | Passed, 132 files | Passed, 132 files |
| `pytest tests/unit` (ignore tabdiff) | 2 failed, 189 passed (11m 22s) | 1 failed, 190 passed (260.24s) |
| `pytest tests/integration/models/tabsyn` | 1 passed (17s) | 1 passed (25.27s) |
| `pytest tests/integration/models/clavaddpm` | 3 failed, 3 passed (2m 42s) | 2 failed, 4 passed (387.52s) |

## Failures and diagnosed differences

Known issues. Not TabDiff work.

- `ruff format`: same single file as the baseline.
- `test_alpha_precision_evaluation`: `delta_precision_alpha_OC` was `0.9730001702852278`, expected `0.9732668369518944`. Same obtained value as CPU job `445711`. The A40 run had a different obtained value (`0.9725876543209877`).
- `test_mlp_classifier`: passed. The baseline records this failure only on the A40 (CUDA weights vs CPU input) and a pass on CPU job `445711`.
- `test_clustering_reload`: same failure. `account_trans_cluster` starts with `1.0`, expected `0.0`.
- `test_clava_synthesize_multi_table`: same assertion, different observed shape. Synthetic `trans` was `(142, 8)`, expected `(145, 8)`. The A40 record was `(139, 8)`.
- `test_train_multi_table`: passed. On the A40 it failed the diffusion-weight `atol=0.1` check. No new assertion failed.

No previously passing check failed. ClavaDDPM weight and synthetic-shape drift stays the known non-CI instability; today's numbers are the CPU observation, not a new test.
