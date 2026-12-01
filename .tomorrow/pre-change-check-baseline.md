# Pre-change check baseline

Recorded 2026-11-26. Re-run these before changing anything, and compare against the numbers below.

TabDiff was left out of ruff and the unit tests. Mypy already skips `src/midst_toolkit/models/tabdiff` via `mypy.ini`.

Mypy installed stub packages into the venv (`pandas-stubs` and several `types-*` packages) because `install_types` is on in `mypy.ini`.

## Job 445646 (A40, `bn082`)

```bash
uv run ruff check src/midst_toolkit --extend-exclude "src/midst_toolkit/models/tabdiff/**"
uv run ruff format --check --force-exclude --exclude "src/midst_toolkit/models/tabdiff/**" --exclude "mypy_disallow_legacy_types.py" --exclude "*.ipynb" src/midst_toolkit
uv run sh ./run_mypy.sh
uv run pytest tests/unit -q --ignore=tests/unit/models/tabdiff
uv run pytest tests/integration/models/tabsyn -q
uv run pytest tests/integration/models/clavaddpm -q
```

| Check | Result |
| --- | --- |
| `ruff check` | Passed |
| `ruff format --check` | Failed: `src/midst_toolkit/attacks/tartan_federer/tartan_federer_attack.py` would be reformatted (93 files already formatted) |
| `mypy` | Passed, 132 files |
| `pytest tests/unit` | 2 failed, 189 passed (11m 22s) |
| `pytest tests/integration/models/tabsyn` | 1 passed (17s) |
| `pytest tests/integration/models/clavaddpm` | 3 failed, 3 passed (2m 42s) |

### Unit failures on the A40

- `tests/unit/attacks/ept_attack/test_classification.py::test_mlp_classifier` — model weights on `cuda:0`, input on CPU.
- `tests/unit/evaluation/quality/test_alpha_precision.py::test_alpha_precision_evaluation` — `delta_precision_alpha_OC` was `0.9725876543209877`, expected `0.9732668369518944`.

### ClavaDDPM failures (non-CI path)

- `test_train_multi_table` — diffusion weights not within `atol=0.1` of the saved parameters.
- `test_clustering_reload` — `account_trans_cluster` starts with `1.0`, expected `0.0`.
- `test_clava_synthesize_multi_table` — synthetic `trans` shape `(139, 8)`, expected `(145, 8)`.

## Job 445711 (CPU, `bn104`)

Only the two unit failures from the A40 run:

```bash
uv run pytest tests/unit/attacks/ept_attack/test_classification.py::test_mlp_classifier tests/unit/evaluation/quality/test_alpha_precision.py::test_alpha_precision_evaluation -q
uv run pytest tests/unit/evaluation/quality/test_alpha_precision.py::test_alpha_precision_evaluation -q
```

- `test_mlp_classifier` passed.
- `test_alpha_precision_evaluation` failed twice with the same value: `delta_precision_alpha_OC` was `0.9730001702852278`, expected `0.9732668369518944`.
