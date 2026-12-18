# MIDST Challenge Extraction — Independent Verification Report

**Overall status:** PASS  
**Slurm job:** `497380`  
**Compute node:** `bn100`  
**Date:** 2026-12-18  
**Automated verifier:** `verify_challenge_extractions.py` → exit `0`

## Summary

- **6** bundles × **40** models = **240** model directories  
- **480** CSV files (`challenge_with_id.csv` + `challenge_label.csv` per model)  
- **200** challenge rows and **200** `is_train` labels per model (48,000 per side total)  
- All outputs byte-match resolved sources under `/projects/aieng/midst_competition/data`

## Locations

| Resource | Path |
| --- | --- |
| Extracted data | `~/midsct_competition_challenge_data/` |
| Mapping copies | `~/midst-toolkit/tmp/` |
| Competition sources (read-only) | `/projects/aieng/midst_competition/data/` |

## ClavaDDPM white box correction

An earlier mapping draft listed only **11** `dev_white_box` models. That version is **obsolete**.

**Current rule:** every bundle has **20 dev + 20 eval** models.  
`clavaddpm_white_box_mapping.json` matches `clavaddpm_wb_mapping.json` ID sets; dev list order follows the user-confirmed permutation (see mapping file).  
`manifest.json` model order may differ; use the mapping JSON for experiment ordering.

## Downstream use

- Read model IDs in **mapping JSON order**
- `eval_white_box` / `eval_black_box` = test splits
- Preserve row alignment between samples and labels
- Do not modify competition sources; no rebuild required if verifier passes

See `VERIFICATION_RUBRIC.md` for repeatable checks.