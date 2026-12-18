# MIDST challenge extraction — independent verification rubric

Use this to have **another model or human** verify the extraction work in one pass, without trusting prior summaries.

## Paths

| Role | Path |
| --- | --- |
| **Home bundle root** | `~/midsct_competition_challenge_data` (`/h/behnzaman/midsct_competition_challenge_data`) |
| **Competition sources (read-only)** | `/projects/aieng/midst_competition/data` |
| **Extractor** | `~/midsct_competition_challenge_data/extract_midst_challenge_data.py` |
| **Automated checker** | `~/midsct_competition_challenge_data/verify_challenge_extractions.py` |

Repo copies of mappings / script: `~/midst-toolkit/tmp/`.

## Intended bundles (expected on a complete machine)

| Mapping file | Output directory | Family | Expected models |
| --- | --- | --- | --- |
| `tabddpm_white_box_mapping.json` | `tabddpm_white_box_challenge_only/` | tabddpm | **40** (20 dev + 20 eval) |
| `tabddpm_black_box_mapping.json` | `tabddpm_black_box_challenge_only/` | tabddpm | **40** |
| `tabsyn_white_box_mapping.json` | `tabsyn_white_box_challenge_only/` | tabsyn | **40** |
| `tabsyn_black_box_mapping.json` | `tabsyn_black_box_challenge_only/` | tabsyn | **40** |
| `clavaddpm_white_box_mapping.json` | `clavaddpm_white_box_challenge_only/` | clavaddpm | **40** (20 dev + 20 eval) |
| `clavaddpm_black_box_mapping.json` | `clavaddpm_black_box_challenge_only/` | clavaddpm | **40** |

Optional duplicate: `tabddpm_wb_challenge_only/` from official `tabddpm_wb_mapping.json` (same 40 ids as standard WB, different order than `tabddpm_white_box_mapping.json`).

## Extraction logic (must match implementation)

For each `(mapping_key, model_id)` in the mapping JSON:

1. **Output layout:**  
   `OUTPUT_ROOT / mapping_key / model_id / {challenge_with_id.csv, challenge_label.csv}`

2. **Search order** under `DATA_ROOT` (first hit with **both** artifacts wins):
   - **tabddpm:** `tabddpm` → `tabddpm_round2` → `tabddpm_round3` → `tabddpm_wb`
   - **tabsyn:** `tabsyn` → `tabsyn_round2` → `tabsyn_wb`
   - **clavaddpm:** `clavaddpm` → `clavaddpm_round2` → `clavaddpm_wb`

3. **Resolution rule (critical):** A directory that exists but lacks files must **not** win over a later round. Prefer the first tree where:
   - `challenge_label.csv` exists, and
   - `challenge_with_id.csv` **or** `challenge.csv` exists.

4. **Samples file naming:** Copy samples to **`challenge_with_id.csv`** always. If only `challenge.csv` exists on disk (common in **round2** ClavaDDPM), copy that file to `challenge_with_id.csv` in the destination.

5. **No overwrites:** Re-running the extractor must report `skipped_exists` for complete models; competition trees must be unchanged.

6. **Id prefix:** Every `model_id` in a TabSyn mapping must start with `tabsyn_` (not `tabddpm_`). Same for `clavaddpm_` / `tabddpm_`.

## Rubric (score each item PASS / FAIL)

### A. Inventory

- [ ] **A1** Home root exists and contains all six mapping JSON files listed above.
- [ ] **A2** Each output directory exists **or** failure is explained (partial host).
- [ ] **A3** Each bundle has 20 distinct dev models and 20 distinct eval (test) models with no overlap.

### B. Structure

- [ ] **B1** Only two CSVs per model folder: `challenge_with_id.csv`, `challenge_label.csv` (no required `challenge.csv` in output).
- [ ] **B2** Split folder names match mapping keys exactly (`dev_white_box`, `eval_white_box`, or `dev_black_box`, `eval_black_box`).
- [ ] **B3** Each `manifest.json` (if present) lists the same `mapping_file` path and 0 `not_found` / `missing_files` entries for a complete run.

### C. Source fidelity (spot-check + full script)

For **every** model in each bundle (script does all):

- [ ] **C1** Resolved competition source directory matches extractor search rules.
- [ ] **C2** Destination `challenge_label.csv` is **byte-identical** to source `challenge_label.csv`.
- [ ] **C3** Destination `challenge_with_id.csv` is **byte-identical** to source `challenge_with_id.csv` **or** to source `challenge.csv` when `with_id` was absent.
- [ ] **C4** Data row counts match: `rows(challenge_with_id) == rows(challenge_label)` (exclude header; label file header is `is_train`).

### D. Safety

- [ ] **D1** Extractor does not modify `/projects/aieng/midst_competition/data` (re-run `stat` / checksum on a sample source file before/after if paranoid).
- [ ] **D2** No `/fs02/` paths required in config; home uses `/h/behnzaman/...`.

### E. Split and family checks

- [ ] **E1** **ClavaDDPM white box** has 20 dev and 20 eval (test) models. The ID sets match `DATA_ROOT/clavaddpm_wb_mapping.json` for each split.
- [ ] **E2** **TabSyn / TabDDPM black box** lists use the same **numeric** slots but different **prefixes** (`tabsyn_52` vs `tabddpm_52`).

## One-shot commands for the verifier

```bash
# 1) Inventory
ls -la ~/midsct_competition_challenge_data
for d in ~/midsct_competition_challenge_data/*challenge_only; do
  echo "$(basename "$d"): $(find "$d" -name challenge_label.csv | wc -l) models"
done

# 2) Automated rubric (byte compare + row counts + resolution)
python3 ~/midsct_competition_challenge_data/verify_challenge_extractions.py
echo "exit=$?"

# 3) Manual spot-check (example)
M=tabddpm_37
SRC=/projects/aieng/midst_competition/data/tabddpm/$M
DST=~/midsct_competition_challenge_data/tabddpm_white_box_challenge_only/dev_white_box/$M
cmp "$SRC/challenge_with_id.csv" "$DST/challenge_with_id.csv"
cmp "$SRC/challenge_label.csv" "$DST/challenge_label.csv"
wc -l "$DST/challenge_with_id.csv" "$DST/challenge_label.csv"
```

If bundles are missing on this host, restore mappings from `~/midst-toolkit/tmp/` and re-run:

```bash
python3 ~/midsct_competition_challenge_data/extract_midst_challenge_data.py \
  --family <tabddpm|tabsyn|clavaddpm> \
  --mapping ~/midsct_competition_challenge_data/<mapping>.json \
  --output-dir ~/midsct_competition_challenge_data/<output>_challenge_only
```

## Paste this to another AI (verification session)

```text
You are an independent verifier. Do not assume prior chat summaries are true.

Goal: Verify MIDST challenge extractions under ~/midsct_competition_challenge_data against
/projects/aieng/midst_competition/data using VERIFICATION_RUBRIC.md in that directory.

Steps:
1. Read ~/midsct_competition_challenge_data/VERIFICATION_RUBRIC.md (logic + expected counts).
2. Read extract_midst_challenge_data.py (FAMILIES, search order, samples_sources, no-overwrite).
3. Run: python3 ~/midsct_competition_challenge_data/verify_challenge_extractions.py
4. If any bundle is missing, list gaps vs the six-bundle table; check ~/midst-toolkit/tmp for mappings;
   re-run extract_midst_challenge_data.py per rubric; re-run verifier.
5. Report a table: Bundle | Models expected | Models found | PASS/FAIL | First failure detail.
6. Confirm 20 dev and 20 eval models for ClavaDDPM white box and the tabsyn_ prefix for TabSyn IDs.

Success criterion: verify_challenge_extractions.py exit 0 AND all rubric sections A–D pass.
Do not modify competition source data. Do not overwrite existing home outputs unless the user asks.
```