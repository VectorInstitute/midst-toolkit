# TabDiff on UCI Magic

End-to-end example: download the UCI Magic gamma telescope table (19,020 rows, 10 numeric columns, binary class `g`/`h`), train TabDiff with the shipped configuration, and write synthetic samples with recorded provenance.

Run from the repository root. `-m` is required so the `examples` package resolves:

```bash
python -m examples.tabdiff.magic.train          # smoke profile (default)
```

## Profiles

| Profile | Command | Epochs | Samples | Checkpoints | Purpose |
| --- | --- | --- | --- | --- | --- |
| Smoke (default) | `python -m examples.tabdiff.magic.train` | 2 | 128 | final live weights | Check that the pipeline runs end to end. |
| Verification | `python -m examples.tabdiff.magic.train --epochs 200 --checkpoint-every 50 --score alpha` | 200 | 128 | raw and EMA block-best every 50 epochs | Check the training flow, checkpoint selection, and sampling from a saved state. |

The verification profile is a flow check. It does not show that 200 epochs gives a converged or high-quality model. Recorded result (seed 0, one NVIDIA A40, 2026-12-03): training ran to 200 epoch records; raw total loss fell from 2.1372 to 1.4603 and EMA total loss from 2.0325 to 1.6954; the selected EMA checkpoint was epoch 182 (EMA loss 1.6688); the 128 samples had 102 `g` and 26 `h`. Naive alpha precision was 0.885, beta coverage 0.019, and authenticity 0.906. The low beta coverage shows limited coverage at this budget.

The example selects CUDA when available and CPU otherwise. CPU model execution uses one PyTorch intra-op thread for reproducible training and sampling, then restores the caller’s thread count.

The shipped configuration sets 8000 epochs. The example never runs that budget by default.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--epochs N` | 2 | Training epochs. |
| `--samples N` | 128 | Synthetic rows to generate. |
| `--checkpoint-every N` | off | Save the best raw and best EMA state for each block of `N` epochs. The final partial block is also saved. |
| `--score alpha` | `none` | Add naive alpha precision, beta coverage, and authenticity from `midst_toolkit.evaluation`. Sanity checks always run. |
| `--run-name NAME` | timestamp | Subdirectory name under `data/` and `results/`. |
| `--work-dir DIR` | `data/<run>` | Download, Info file, and processed tables. |
| `--output-dir DIR` | `results/<run>` | Checkpoints, configuration, losses, samples, and summary. |

Example for a run outside the repository (recommended for the verification profile):

```bash
python -m examples.tabdiff.magic.train --epochs 200 --checkpoint-every 50 --score alpha \
    --run-name magic-200 --work-dir <scratch>/magic-200/work --output-dir <scratch>/magic-200/out
```

## Outputs

Under the output directory:

- `ckpt/config.pkl`: the configuration the run used, with `steps` set to the requested epochs.
- `ckpt/best_model_block_*.pt` and `ckpt/best_ema_model_block_*.pt` (verification profile only): one bundle per block and role.
- `result/effective_config.json`: the actual budget, shipped value replaced, schedules, dataset dimensions, paths, device, and checkpoint policy.
- `result/losses.json`: every epoch record.
- `result/checkpoint_index.json`: block, selected epoch, loss, and file for each saved bundle.
- `result/samples.csv`: the synthetic table, reloaded and checked before the run ends.
- `result/summary.json`: status, losses, selected checkpoint, class counts, scores, and determinism flags.

Each bundle holds the denoiser and both noise schedules. Bundles are generation weights only. They do not contain optimizer, scheduler, or RNG state, so they cannot resume training.

## Checkpoint selection

Selection uses training loss, not held-out validation. For each block, the raw state with the lowest raw total training loss and the EMA state with the lowest EMA total training loss are saved. With `--checkpoint-every`, sampling loads the EMA state with the lowest EMA training loss across blocks. Ties keep the earlier epoch. The categorical loss weight changes during training under the shipped annealing schedule, so losses are comparable only within a run.

## Determinism

The run seeds Python, NumPy, and PyTorch with seed 0, enables strict deterministic algorithms, and uses a seeded data loader. Three smoke runs on one Intel Xeon Gold 6248 node (two in one checkout, one in a fresh clone) wrote byte-identical `samples.csv` files. Results on a different CPU instruction set are not bitwise identical. Training with forced AVX2 reaches slightly different weights than the AVX-512 node that produced the stored goldens. The golden tests in `tests/integration/models/tabdiff` allow for this: losses within 0.1% (plus 1e-4), and sample columns within 2.5% (plus 0.1). Category codes must match exactly. With forced AVX2, the largest sample difference measured on the Berka fixture needs a relative tolerance of about 2.1%.

## Scoring

`--score alpha` reports naive alpha precision, beta coverage, and authenticity. The synthetic table is compared with the same number of random real training rows. `AlphaPrecision(naive_only=True)` runs the full underlying evaluator and filters the returned metrics. It does not skip the representation-model computation. TabMetrics (density, C2ST) are not part of this example.

## Working directories and safety

- Default work and output directories are under `examples/tabdiff/magic/data/` and `results/`. Both are ignored by the repository `.gitignore`.
- A run refuses to write into an existing non-empty directory. It never deletes existing content.
- A run refuses directories inside the protected Magic artifact tree at `tests/integration/models/tabdiff/.magic`.

## Imports

The example imports `midst_toolkit.models.tabdiff.workflow`. That module loads the dataset, the diffusion model, and the trainer through the package's public modules.

## Tests

```bash
pytest tests/unit/models/tabdiff/test_magic_example.py
```

These tests are network-free. They check the shared constants and the Info record directly, budget defaults, deterministic settings, epoch records, block-best selection, bundle round trips, invalid-latent rejection, output refusal, configuration overrides, and that importing the example does not change `sys.path`.

## Limits

- No held-out validation and no optimizer or RNG state in saved bundles.
- The verification profile is a flow check, not a quality result.
- The download, Info record, dataset preparation, model and trainer construction, seeding, bundle format, invalid-latent guard, sample-frame checks, and alpha-precision scoring come from `midst_toolkit.models.tabdiff.workflow`. The integration harnesses call the same functions. The example adds its run budget, block-best checkpoint selection, logging, and output layout.
