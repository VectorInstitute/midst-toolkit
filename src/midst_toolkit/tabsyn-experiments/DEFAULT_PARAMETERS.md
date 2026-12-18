# TabSyn default parameters for diabetes

**`default` is the diabetes project baseline** (formerly C). It uses β = 0.01 and runs all 10,001 diffusion epochs. The toolkit enables early stopping by default. Its diabetes counterpart is `default_early_stopping` (formerly A). The cancelled `midst_default` repeat duplicated C and is excluded.

The generic example sets `task_type = "regression"`. The diabetes runner reads `multiclass` from the split metadata because `readmitted_categorical` has three classes.

## Experiment names

| Experiment | Former group | Maximum β | Early stopping | Sampling checkpoint |
|---|---|---:|---|---|
| `default` | C | 0.01 | Disabled | `model_final.pt` |
| `default_early_stopping` | A | 0.01 | Enabled | `model.pt` |
| `default_beta_0p001` | D | 0.001 | Disabled | `model_final.pt` |
| `default_beta_0p001_early_stopping` | B | 0.001 | Enabled | `model.pt` |

Open `/projects/midst-experiments/tabsyn_diabets/experiments/<name>/` for the configuration, checkpoints, synthetic samples and quality reports. Arrays 497680 and 497685 trained the early-stopping groups. Array 497714 trained both full-length groups.

Each group uses the same splits 1–10 and seed 0. Each model trains on 10,000 rows, uses 2,000 rows from `test.csv` for VAE validation and generates 10,000 synthetic rows. See the [individual model records](.worklog/2026-12-18-models.tsv) for exact epochs, task IDs and paths.

## Architecture and regularization

| Setting | Default | What it controls |
|---|---:|---|
| `d_token` | 4 | Latent values per column. With 48 columns the diffusion input has 192 values per row. |
| `n_head` | 1 | Attention heads per Transformer block. More heads divide the available token width among more attention patterns. |
| `num_layers` | 2 | Depth of each encoder branch and the decoder. More layers increase capacity and computation. |
| `model_params.factor` | 32 | Feed-forward width multiplier. The hidden width is 4 × 32 = 128. |
| Diffusion base width | 1,024 | Width of the input projection and noise embedding. The denoiser expands to 2,048 internally. |
| `max_beta` | 0.01 | Initial weight of the KL penalty. Larger values favor stronger latent regularization. |
| `min_beta` | 0.00001 | Threshold checked before reducing β. A final multiplication can take β slightly below it. |
| `lambd` | 0.7 | Multiplier applied when the count of consecutive epochs without a new best validation score reaches 10. A smaller value causes a larger reduction. |

The VAE minimizes numerical reconstruction MSE + categorical reconstruction cross-entropy + β × KL divergence. Starting at 0.01 gives the KL term ten times the initial weight of 0.001. The actual weight changes during training. The quality scores alone cannot establish membership leakage.

## Training and checkpoint selection

| Setting | VAE | Diffusion | Role |
|---|---:|---:|---|
| `num_epochs` | 4,000 | 10,001 | Training budget. Diffusion can finish earlier with default stopping. |
| `batch_size` | 4,096 | 4,096 | Rows per optimizer step. These splits yield three batches per epoch. |
| `num_dataset_workers` | 4 | 4 | Data loading workers. |
| Optimizer | Adam | Adam | Updates weights using gradient estimates. |
| `lr` | 0.001 | 0.001 | Initial learning rate. |
| `weight_decay` | 0 | 0 | Weight penalty, disabled at zero. |
| `train.optim.*.factor` | 0.95 | 0.9 | Multiply the current learning rate by this value when progress stalls. |
| `train.optim.*.patience` | 10 | 20 | Scheduler patience in epochs. This is separate from the stopping rule. |
| Checkpoint criterion | Lowest validation categorical cross-entropy | Lowest diffusion training loss | Determines the best weights saved for each stage. |

The VAE runs all 4,000 epochs. Numerical MSE contributes to training but has zero weight in the VAE checkpoint criterion. The selected VAE supplies the encoder, decoder and training embeddings.

Diffusion stops by default after 500 consecutive epochs without a lower training loss. The diabetes flag `--no_early_stop` runs the full budget, preserves the best weights and selects the final weights for sampling. Comparing `default_early_stopping` with `default` therefore changes both training duration and checkpoint selection.

## Data and generation

- Numerical columns use a quantile transform fitted on the training split. The supplied public vocabulary provides categorical codes for the 39 categorical predictors and the target. The diabetes loader rejects missing or nonfinite values before transformation.
- The short transform keys from the supplied configuration `num_nan_policy`, `cat_nan_policy`, `cat_min_frequency`, `cat_encoding` and `y_policy` correspond to the longer toolkit names in the TOML below. The loader converts `"__none__"` to Python `None`.
- Diffusion trains on centered latent values divided by 2. Its log noise distribution uses `p_mean = -1.2` and `p_std = 1.2`. The denoiser and loss use `sigma_data = 0.5`.
- The sampler uses 50 steps, noise limits 0.002 and 80, and `rho = 7` for the spacing of those steps. The diabetes command defaults to `--seed 0` and `--count 10000`.

## Exact toolkit example configuration

The following is a snapshot of `~/midst-toolkit-tabsyn-diabetes/examples/tabsyn/tabsyn_config.toml`. The diabetes runner resolves the task type and stopping mode as described above.

```toml
task_type = "regression"

[model_params]
n_head = 1
factor = 32
num_layers = 2
d_token = 4

[transforms]
normalization = "quantile"
numerical_nan_policy = "mean"
categorical_nan_policy = "__none__"
category_minimum_frequency = "__none__"
categorical_encoding = "__none__"
target_policy = "default"

[train.vae]
num_epochs = 4000
batch_size = 4096
num_dataset_workers = 4

[train.diffusion]
num_epochs = 10001
batch_size = 4096
num_dataset_workers = 4

[train.optim.vae]
lr = 1e-3
weight_decay = 0
factor = 0.95
patience = 10

[train.optim.diffusion]
lr = 1e-3
weight_decay = 0
factor = 0.9
patience = 20

[loss_params]
max_beta = 1e-2
min_beta = 1e-5
lambd = 0.7
```

## Reproduce the settings from the saved files

Under `/projects/midst-experiments/tabsyn_diabets/`, use `experiments/<name>/config.json` for the resolved configuration. The original run directories remain available.

- `default_early_stopping` and `default_beta_0p001_early_stopping` use `diabetes1_beta_20261218_1438`.
- `default` and `default_beta_0p001` use `diabetes_no_early_stop_20261218_1447`.

The resolved per-model settings are in `ckpt/<run>/<beta>/diabetes_<split>/manifest.json`. For implementation details, inspect the archived `result/<run>/code/` files. The diabetes entry point is `examples/tabsyn/diabetes.py`. Checkpoint selection is in `src/midst_toolkit/models/tabsyn/pipeline.py`, and the diffusion settings are in `model/modules.py` and `model/utils.py` under that package.
