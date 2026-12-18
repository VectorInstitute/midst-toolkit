# Agent prompt for documenting single-table FERMI in MIDST Toolkit

Work in `~/midst-toolkit` on the shared cluster. Write a repository-specific implementation guide for the next engineer who will evaluate membership inference on authorized, locally trained TabDiff and TabSyn models. The engineer should be able to start with a checkpoint directory and determine which experiment is feasible, which artifacts are missing, what code to reuse or write, and how to validate it.

Create `docs/fermi_single_table.md` as the entry point, with linked `docs/fermi_tabdiff.md` and `docs/fermi_tabsyn.md` for model-specific instructions. Follow the repository's existing Markdown and example conventions. This task is documentation only. Preserve existing work, including untracked files. Do not change training or attack code, launch jobs, train models, or overwrite caches. Use small read-only inspections or in-memory checks where helpful. Never print private records.

## 1. Establish what is available

Start with `pwd`, `git rev-parse --short HEAD`, `git status --short`, and applicable AGENTS.md files. Inspect the working tree directly, including untracked `src/midst_toolkit/attacks/FERMI/`. If that directory is missing, report the missing local dependency. Record the revision and how the FERMI sources were identified. Use repo-relative links, function names and line ranges for important claims. Distinguish behavior verified in code, behavior verified by running a check, and proposed changes.

Begin the guide with a decision table covering both models and these cases.

- Only a target checkpoint exists. Explain what else is required for feature extraction, supervised attack training, scoring with a prefit attacker, and evaluation with ground truth.
- Only single-table shadows exist. Trace `single`, the direct classifier baseline.
- Aligned single and enriched shadow views exist. Trace `fermi_pcsi`, including mapper training and single-view target inference. Explain why duplicating the single features is not a valid enriched view. Distinguish `merged_pcsi` and any applicable FRSI variants.
- Only a synthetic release is available. Briefly explain the separate black-box surrogate path, its inputs and access limits. Prioritize white-box use with this repository's checkpoints.

## 2. Trace FERMI end to end

Read FERMI's README.md, run.py, fermi.py, configs.json, paths.json, extract/layout.py, extract/probe.py, extract/run.py and the relevant vendor modules. Trace one actual TabDiff and one TabSyn white-box setting from configuration to scores. Include a compact call graph, file tree, and a table of inputs, outputs, shapes, dtypes, identifiers, ordering and seeds. Explain how FERMI_PATHS and the working directory affect paths.

Compare the TabDiff Data/meta.npz path with TabSyn's ts_data plans and per-folder features. Check the 15-folder split, row offsets, sampling, stream loading, and assumptions about folder numbering. Inspect Data.tensors, ts_data, run_modes, train_eval and fermi_fit. Does selecting --modes single avoid loading other streams? Does run_modes index an enriched evaluation stream even when the scorer uses only single features? Show the smallest correct way around each verified issue for custom model counts and single-only targets. Include pseudocode with the real function signatures. Do not require fake enriched target data.

Explain feature preprocessing, mapper and classifier fitting, CORAL, optional joint training, and differences such as TabSyn's dual setting. Separate the published study settings from what the algorithm actually requires. Identify any dependency, import, or path conflicts between vendor code and the toolkit.

## 3. Write one adapter walkthrough per model

For each model, compare the native artifact producer with FERMI's expected inputs in a table. Include file or key, producer, consumer, compatibility, conversion or recovery step, and a validation check. Show a concrete example directory tree based on the actual repository. Identify what can be recovered from existing artifacts and what would require the original training data or a new training run. Do not assume matching filenames imply compatible checkpoints.

### TabDiff

Read `src/midst_toolkit/models/tabdiff/`, especially workflow.py, pipeline.py, preprocessing.py, dataset.py, model/diffusion.py and model/noise_schedule.py. Cross-check `tests/integration/models/tabdiff/` and its fixtures. Compare build_diffusion, capture_bundle, load_bundle and Trainer save sites with FERMI's tabdiff_wb and extract/vendor/tabdiff/whitebox_fe.py.

- Distinguish regular, best and EMA checkpoint formats. Verify denoise_fn, num_schedule and cat_schedule keys and explain what to do if a schedule is missing.
- Trace training-time numeric transforms, categorical encoding, target-column placement, unknowns, masks and dimensions. Identify which fitted state persists.
- Derive per-record numerical and categorical losses, continuous times, draws, seed, column order and feature width from the actual extractor. Check the active categorical setting and single-type edge cases. Explain where native training reduces losses across rows and how to preserve individual losses.

### TabSyn

Read `examples/tabsyn/{train.py,synthesize.py,config.yaml,tabsyn_config.toml}`, `src/midst_toolkit/models/tabsyn/` and `tests/integration/models/tabsyn/test_train.py`. Compare with FERMI's tabsyn_wb, extract/vendor/tabsyn_wb/{data.py,generator.py,extraction.py,config.json,reference_protocol.json}. Distinguish the separate vendor/tabsyn black-box implementation.

- Trace the diffusion model.pt, vae/model.pt, vae/encoder.pt, vae/decoder.pt, train_z.npy and train_z_attributes.pkl. Identify which are needed to probe versus sample and how to recover the training latent mean.
- Verify preprocessing, deterministic encoding, token removal, flattening, centering and division by two against the native training path. Derive the weighted denoising loss, sigma grid, noise draws, seed, feature width and order. Check manifest and protocol validation before recommending any existing CLI.

## 4. Give the next engineer an executable plan

Provide a minimal proposed adapter design that reuses native model loading and FERMI's scoring code wherever compatible. List exact proposed files, functions, signatures, inputs and return values. Include one small worked example per model with explicit placeholder paths for missing artifacts. Walk through loading, encoding, probing, caching, fitting, scoring and evaluation. Show how to handle one target and an arbitrary number of shadows without forcing the study split. Document how to persist the fitted attacker, preprocessing state, mapper when used, feature specification and row-to-score mapping.

Define a manifest with model ID, role, view, stable row ID, entity ID where applicable, split, checkpoint, preprocessing reference, seed and membership provenance. Keep membership labels and identifiers out of model inputs. Explain disjoint shadow/target entities, duplicate handling, matched shadow views, known members and independent nonmembers, training-only fitting, and holding target labels out of tuning. Explain what cannot be measured without labels.

Give shell commands with working directories and prerequisites. Clearly label existing commands, commands requiring study assets, and proposed commands that only work after implementation. Include expected outputs and failure diagnostics. Do not claim a study CLI works directly with native checkpoints without evidence.

## 5. Define acceptance tests and finish the handoff

Include a small CPU-friendly test plan using existing fixtures or synthetic toy rows. Check strict checkpoint loading, restored transforms, row alignment, finite values, feature dimensions, fixed-seed repeatability, invariance to batching, and agreement with a reference loss on identical inputs and noise. Test missing artifacts, unseen categories and a single-only target with no enriched files. Include shuffled-label and leakage checks.

Report ROC AUC and TPR at 10% and 1% FPR per target. Explain empirical versus interpolated TPR, limited negative counts, and when sample SD across targets is undefined. Never invent results. End with a prioritized implementation checklist, blockers, and the smallest useful first experiment for each model.

Verify all relative links and cited symbols against this checkout. In your final response, link the three documents, summarize feasibility by model, and list checks actually run and remaining uncertainties.
