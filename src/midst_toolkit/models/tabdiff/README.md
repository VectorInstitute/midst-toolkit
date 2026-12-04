# TabDiff

TabDiff trains a mixed-type diffusion model and samples synthetic tables. The implementation follows the [upstream TabDiff repository](https://github.com/MinkaiXu/TabDiff) at revision [`5ecdb33`](https://github.com/MinkaiXu/TabDiff/tree/5ecdb33). The paper is [arXiv:2410.20626](https://arxiv.org/abs/2410.20626).

A runnable training and sampling example for the UCI Magic table is [`examples/tabdiff/magic`](../../../../examples/tabdiff/magic/README.md). From the repository root:

```bash
python -m examples.tabdiff.magic.train
```

## Package layout

| Module | Role |
| --- | --- |
| `preprocessing.py` | Reads an Info record and writes the processed train and test arrays |
| `dataset.py` | Loads those arrays and applies the quantile, dequantization, and categorical transforms |
| `pipeline.py` | `Trainer`: training loop and `sample_synthetic` |
| `model/` | Denoiser, diffusion process, and noise schedules |
| `config.py` | TOML load and save |
| `configs/tabdiff_configs.toml` | Shipped hyperparameters |
| `utils.py` | EMA update and the inverse mapping from latents back to a table |
| `workflow.py` | Shared Magic runner used by the example and the integration tests |

`sample_impute` remains on the diffusion module. The original command-line trainer, density and C2ST reports, MLE evaluation, and the dataset download kit are not part of this package.

Direct callers of `transform_dataset` can keep their existing cache directory. The first call builds a versioned cache alongside the pre-layout pickles, and later calls reuse it. The Magic workflow keeps its fitted transforms in memory.

## License

This work is licensed under the MIT License. See `LICENSE`.

## Citation

```
@inproceedings{
shi2025tabdiff,
title={TabDiff: a Mixed-type Diffusion Model for Tabular Data Generation},
author={Juntong Shi and Minkai Xu and Harper Hua and Hengrui Zhang and Stefano Ermon and Jure Leskovec},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=swvURjrt8z}
}
```
