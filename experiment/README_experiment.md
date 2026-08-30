# experiment/

Per-category rotation-augmentation fix drivers. These scripts apply the validated shot-dependent selection rule (coverage-only for k=1, full model for k≥2) together with category-specific rotation-scheme overrides for objects where the default 8-way rotation causes visual artifacts.

All scripts are run from the **repository root** using `python -m experiment.<script_name>`.

---

## Scripts

### `run_anomalydino_smart_grid_rotation_fix.py`

Applies **cardinal 4-way rotation** (`[0°, 90°, 180°, 270°]`) to the `grid` object only, instead of the default 8-way scheme (`[0°, 45°, 90°, ..., 315°]`). All other objects use the default rotation unchanged.

**Why:** `grid` is a periodic texture where diagonal rotation angles (45°, 135°, etc.) create visible interpolation/border artifacts that corrupt the periodic pattern. Cardinal angles avoid this entirely. This fix was validated independently in `comparison/test_rotation_border_scheme.py`.

**Selection rule:** k=1 → coverage-only (α=0, λ=0); k≥2 → full model (α=1, λ=1, β=20, K=5). Applied to the whole selection, no per-step override.

**Usage:**

```bash
python -m experiment.run_anomalydino_smart_grid_rotation_fix \
    --dataset MVTec \
    --data_root data/mvtec_anomaly_detection \
    --shots 8 16 \
    --tag smart_final_fast_grid
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--cardinal_objects` | grid | Objects that get cardinal 4-way rotation |
| `--shots` | 1 2 4 8 16 | Shot budgets to evaluate |
| `--tag` | smart_final_fast | Results-directory suffix |

---

### `run_anomalydino_smart_grid_screw_rotation_fix.py`

Same as above but applies cardinal 4-way rotation to **both `grid` and `screw`**.

**Why include `screw`:** `screw` was also diagnosed as rotation-sensitive (see the per-category diagnosis results). However, its root cause is different from `grid`'s — `screw`'s problem was primarily a *reference-selection* issue (atypical images being picked), not a rotation-angle artifact. The cardinal-rotation override for `screw` was tested and found to coincide with regressions at higher shot counts (k=8, k=16), so it is **excluded by default** in this script. You can re-enable it with `--cardinal_objects grid screw` if you want to test it.

**Selection rule:** same as above — k=1 → coverage-only; k≥2 → full model.

**Usage:**

```bash
python -m experiment.run_anomalydino_smart_grid_screw_rotation_fix \
    --dataset MVTec \
    --data_root data/mvtec_anomaly_detection \
    --shots 1 2 4 8 16 \
    --tag smart_grid_screw_fast
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--cardinal_objects` | grid | Objects that get cardinal 4-way rotation (default: grid only) |
| `--shots` | 1 2 4 8 16 | Shot budgets to evaluate |
| `--tag` | smart_grid_screw_fast | Results-directory suffix |

---

## Relationship to Other Scripts

| Script | What it adds | When to use |
|---|---|---|
| `run_anomalydino.py` (root) | Original baseline, no smart selection | Establish baseline numbers |
| `run_anomalydino_smart_selection.py` (root) | Smart selection, no rotation fix | Evaluate smart selection alone |
| `experiment/run_anomalydino_smart_grid_rotation_fix.py` | Smart selection + grid-only rotation fix | Evaluate the validated grid fix |
| `experiment/run_anomalydino_smart_grid_screw_rotation_fix.py` | Smart selection + grid+screw rotation fix | Evaluate both fixes together |

---

## Notes

- Both scripts use the batched feature extraction and test-feature caching from `src/detection_smart_fast.py` and `src/backbones_batched_patch.py` for speed.
- Results land in `results_{dataset}/{model_name}_{resolution}/{shot}-shot_preprocess={preprocess}_{tag}/` with the same structure as the main scripts.
- Compare results with `comparison/compare_results_final.py` using the appropriate `--baseline_tag` and `--smart_tag`.
