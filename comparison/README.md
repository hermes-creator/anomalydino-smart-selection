# comparison/

Tools for comparing finished experiment runs — either against each other numerically, or against the original baseline, to answer questions like "which category regressed?" or "did the fix actually help?"

All scripts are run from the **repository root** using `python -m comparison.<script_name>`.

---

## Scripts

### `compare_results_final.py`

Compares a baseline run against a smart-selection run (or any two tagged runs) across all shots and objects. Reports per-object and mean AUROC/AP/F1, with delta columns and per-category breakdowns.

**Usage:**

```bash
python -m comparison.compare_results_final \
    --dataset MVTec \
    --shots 1 2 4 8 16 \
    --baseline_tag baseline \
    --baseline_seeds 0 1 2 \
    --smart_tag smart_grid_screw_fast \
    --smart_seeds 0
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--dataset` | MVTec | Dataset name |
| `--shots` | 1 2 4 8 16 | Shot budgets to compare |
| `--baseline_tag` | baseline | Results-directory suffix for the baseline run |
| `--baseline_seeds` | 0 1 2 | Which baseline seeds to average |
| `--smart_tag` | required | Results-directory suffix for the smart/experimental run |
| `--smart_seeds` | 0 | Which smart seeds to average (usually just 0, since smart selection is deterministic) |
| `--out_csv` | comparison.csv | Output CSV path |
| `--out_txt` | comparison_report.txt | Human-readable report path |

Output: a CSV with per-object AUROC/AP/F1 for both runs plus delta columns, and a txt report with the same data formatted for quick reading.

---

### `diagnose_low_shot_regressions_txt.py`

Per-category diagnostic for low-shot regressions. For each shot count, loads the baseline metrics (averaged across seeds) and the smart-selection metrics, then ranks objects by how much they regressed. Also lists the actual smart-selected reference filenames per object, so you can inspect the images directly.

**Usage:**

```bash
python -m comparison.diagnose_low_shot_regressions_txt \
    --dataset MVTec \
    --shots 1 2 4 8 16 \
    --baseline_tag baseline \
    --baseline_seeds 0 1 2 \
    --smart_tag smart_grid_screw_fast \
    --out_csv per_category_diagnosis_smart_screw_grid.csv \
    --out_txt per_category_diagnosis_smart_screw_grid.txt
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--shots` | 1 2 | Shot budgets to diagnose |
| `--metric` | classification_AUROC | Metric to rank by (also try `classification_AP`, `classification_F1`) |
| `--out_csv` | per_category_diagnosis.csv | Output CSV |
| `--out_txt` | per_category_diagnosis.txt | Output txt report |
| `--regression_threshold` | 0.01 | Delta below `-threshold` is flagged as a regression |

Output: per-shot tables ranking objects worst-regression-first, plus a "Top 5 worst regressions" summary pointing at specific reference images to inspect visually.

---

### `test_rotation_border_scheme.py`

Tests every combination of rotation-angle scheme and OpenCV border-fill mode for a **fixed** reference set on a single object. Answers: "which rotation augmentation border mode should we use for this object class?" Useful for periodic textures (e.g., `grid`) where `BORDER_REFLECT_101` creates visible seam artifacts.

**Usage:**

```bash
python -m comparison.test_rotation_border_scheme \
    --object screw \
    --refs 234.png 235.png \
    --label smart_pick \
    --out_txt screw_rotation_border_test.txt
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--object` | grid | Object category to test |
| `--refs` | required | Explicit reference filenames to hold fixed across all combinations |
| `--label` | refs | Label suffix for output directory naming |
| `--angle_schemes` | cardinal_4way full_8way_default | Which angle sets to test |
| `--border_modes` | all 5 modes | Which cv2 border modes to test |
| `--out_txt` | rotation_border_test_report.txt | Output txt report |

Output: a table of AUROC/AP/F1 for every (angle_scheme × border_mode) combination, the best combo, and whether it beats the current pipeline default (`full_8way_default + reflect_101`).

---

## Notes

- All comparison scripts assume the referenced results directories (`results_{dataset}/...`) already exist from prior runs.
- The `--baseline_seeds` averaging means baseline runs with multiple seeds (e.g., `--num_seeds 3`) are handled correctly — pass the same seed list here.
- `test_rotation_border_scheme.py` monkey-patches the augmentation function at runtime; it does not permanently modify any source files.
