# FERMI

FERMI scores whether a record was in the training set of a tabular diffusion generator.

1. **Shadow models** are generators you train yourself, so you know which records they saw. Each shadow record has two aligned loss vectors: `single` (from the table you will attack) and `pcsi` (from a view of the same record enriched with attributes from a related table).
2. FERMI trains a **mapper** that predicts the `pcsi` features from the `single` features, then a **classifier** on the mapped features to predict membership.
3. A **target** record is scored from its `single` features only. The target never needs the enriched view.

Reported metrics are AUC, TPR at 10% FPR and TPR at 1% FPR, as mean ± sample SD (ddof=1) over 5 targets. `run.py` prints measured results.

**White-box** (`wb`) features come from the target's own checkpoint. **Black-box** (`bb`) trains FERMI on features from shadow models, and scores each target with a surrogate trained only on that target's synthetic release.

Pick your path:

| You have | Go to |
|---|---|
| Cached loss features from the study | [Run a study setting](#1-run-a-study-setting) |
| Study tables and checkpoints, no features | [Extract features (California)](#2-extract-features-worked-example-california) |
| Your own data and diffusion model | [Use your own data and model](#3-use-your-own-data-and-model) |

## Setup

Install PyTorch for your CPU or CUDA, then:

```bash
python -m pip install numpy scipy scikit-learn pandas matplotlib
```

Run everything from the folder containing this README.

## 1. Run a study setting

`configs.json` lists 18 settings named `<wb|bb>_<clavaddpm|tabdiff|tabsyn>_<berka|instacart|california>`. Each entry has the hyperparameters (`c`), the target split, and the views (`streams`). Features are read from the locations in `paths.json`:

| `paths.json` key | Layout under it |
|---|---|
| `wb.<cache>` | `meta.npz`, plus `single.npy` and `pcsi.npy` (and `frsi.npy` for some settings). The entry's `feats` field in `configs.json` names the cache, e.g. `feats_cal`. |
| `bb` | `<model>/<dataset>/meta.npz`, `train/folder_NN/<view>.npy` (shadows), `surrogate/folder_NN/<view>.npy` (targets). |
| `ts` | White-box TabSyn: `plans/<dataset>.json`, `features/<dataset>/folder_NN/<view>.npy`. |

Paths are relative to the JSON file. To use another location, copy `paths.json` and set `FERMI_PATHS=<copy>`.

```bash
python run.py wb_clavaddpm_california
python run.py bb_clavaddpm_berka --modes single fermi_pcsi
```

Modes: `single` (classifier on single features only), `fermi_pcsi` (FERMI), `merged_pcsi` (baseline that needs the enriched view at test time), plus `fermi_frsi` / `merged_frsi` where an `frsi` view exists.


## 2. Extract features: example (California)

This is the white-box ClavaDDPM setting. It shows what extraction does so you can extend it. The extractor reads existing checkpoints; it does not train generators.

### Inputs

For each partition `k = 1..15` there are two ClavaDDPM models: one of `individual` given `household` (`single`), and one of `individual` with household columns merged in (`pcsi`).

```text
/path/to/MIA/
├── cal/train/california_k/                     # single view
│   ├── individual.csv, individual_domain.json
│   ├── household.csv, household_domain.json
│   ├── dataset_meta.json, cluster_ckpt.pkl
│   ├── challenge_with_id.csv, challenge_label.csv
│   └── workspace/train_1/models/household_individual_ckpt.pkl
└── cal_merged/train/california_k/              # merged view
    ├── individual.csv, individual_domain.json
    ├── dataset_meta.json, cluster_ckpt.pkl
    └── workspace/train_1/models/None_individual_ckpt.pkl
```

Point extraction at them with a small `paths.california.json`:

```json
{
  "raw": {"mia": "/path/to/MIA"},
  "wb": {"feats_cal": "regenerated/california"}
}
```

### Run

```bash
# 1. Check which rows will be scored (no GPU, no checkpoints)
FERMI_PATHS=paths.california.json python -m extract.run \
  --cell wb_clavaddpm_california --plan-only --out regenerated/california_plan

# 2. Extract losses (GPU)
FERMI_PATHS=paths.california.json python -m extract.run \
  --cell wb_clavaddpm_california --out regenerated/california

# 3. Run FERMI on the result
FERMI_PATHS=paths.california.json python run.py wb_clavaddpm_california
```

The output directory must not exist yet. Full extraction also needs `sdv`, `category_encoders`, `joblib`, `tomli`, `tomli_w`, `zero==0.9.2` and `icecream`; set `TMPDIR` to scratch space for temporary probe CSVs.

### What it does

| Step | Code |
|---|---|
| Choose rows for each model: 1000 members, 100 challenge rows, 300 non-members from each other folder | `extract/layout.py` |
| Shuffle rows per model, load the checkpoint with its training-time preprocessing, compute losses | `extract/probe.py` (`clava`) → `extract/vendor/clava/clava_fe.py` (`get_loss_features`) |
| Loss definition: diffusion timesteps `5, 10, 20, 30, 40, 50, 100`, 500 fixed-seed noise draws each → 7 × 500 = 3500 features per record | `clava_fe.py` |
| Restore plan order and write `meta.npz`, `single.npy`, `pcsi.npy` | `extract/run.py` |

Other settings follow the same pattern with a different adapter in `extract/probe.py`: `clava_bb`, `tabdiff_wb`, `native_bb`, `tabsyn_wb`. `extract/vendor/` holds only model code, no weights.

## 3. Use your own data and model

FERMI needs four matrices and two label vectors.

### What to build

1. **Split your data by entity.** Make disjoint shadow and target partitions. If rows belong to a parent entity (household, account), split by the entity, not by row.
2. **Make two views of each record.** `single` is the table you will attack. `pcsi` is the same records with attributes from a related table added. FERMI needs this second view for training; it is not needed to score targets.
3. **Train generators.** Train several shadow generators (the study uses 10) on shadow partitions, and the target generator(s) on target partitions. Train a `single` and a `pcsi` model for each shadow.
4. **Probe each model.** For every record to be scored, compute the denoising loss at a fixed set of noise levels, with a fixed set of noise draws, and keep one value per (level, draw). The result is one row of length `levels × draws` per record. Use the same levels, draws and noise seed for every model so columns line up, and use the model's own training-time preprocessing.
5. **Label.** `1` if the record was in that model's training set, `0` otherwise. Use equal numbers of members and non-members per shadow; the study draws non-members from the other shadow partitions.

A probe has this shape:

```python
import numpy as np
import torch

def probe(model, x, levels, draws, seed=0):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(draws, x.shape[1], generator=g)
    out = np.empty((len(x), len(levels) * draws), np.float32)
    for j, t in enumerate(levels):
        for d in range(draws):
            out[:, j * draws + d] = model.loss(x, t, noise[d]).numpy()
    return out
```

`model.loss` is whatever your diffusion model uses to compute a per-record loss at noise level `t`. Everything inside it is model-specific; compare `extract/vendor/clava/clava_fe.py` (`calculate_loss_batch`) for ClavaDDPM.

### Reuse `run.py` and the CLI (optional)

To run a new setting through `run.py`:

1. Add the cache to `paths.json` under `wb`, e.g. `"feats_mine": "data/wb/feats_mine"`.
2. Add an entry to `configs.json`, copying `wb_clavaddpm_california` and changing `model`, `dataset`, `split`, `feats` (`feats_mine`), and `c`.
3. Run `python run.py <your_entry>`.

To also extract with `extract.run`, add a layout in `extract/layout.py`, a probe adapter in `extract/probe.py`, and a branch in `extract/run.py`.


## Files

| File | Purpose |
|---|---|
| `fermi.py` | Library: attacker, mapper, CORAL, training, metrics, data splits |
| `run.py` | One study setting |
| `configs.json` | Hyperparameters, split and views for the 18 settings |
| `paths.json` | Where caches and raw inputs live |
| `extract/` | Feature extraction (`layout.py` rows, `probe.py` adapters, `run.py` CLI, `vendor/` model code) |
