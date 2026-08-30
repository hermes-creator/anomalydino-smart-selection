# ablation/

Controlled ablation experiments that isolate which component of the smart-selection scoring rule is responsible for performance changes. Each script runs a grid of configurations and writes results to separate tagged directories so nothing overwrites existing runs.

All scripts are run from the **repository root** using `python -m ablation.<script_name>`.

---

## Scripts

### `ablation_smart_selection.py`

Runs a controlled ablation over the three selection signals (typicality, coverage, tail gain) and their hyperparameters, at specified shot counts. For each configuration, it runs the full smart-selection pipeline and evaluation, then collects everything into one summary CSV.

**Configurations tested by default:**

| Config name | alpha | lam | beta | K | What it isolates |
|---|---|---|---|---|---|
| `coverage_only` | 0.0 | 0.0 | 20 | 5 | Pure coverage gain |
| `cov_typicality` | 1.0 | 0.0 | 20 | 5 | Coverage + typicality |
| `cov_typ_tail_default` | 1.0 | 1.0 | 20 | 5 | Full model (best from sweep) |
| `cov_typ_tail_lowlambda` | 1.0 | 0.3 | 20 | 5 | Full model, weaker tail |
| `cov_typ_tail_highbeta` | 1.0 | 1.0 | 40 | 5 | Full model, larger tail set |
| `cov_typ_tail_lowK` | 1.0 | 1.0 | 20 | 3 | Full model, fewer typicality neighbors |

**Usage:**

```bash
python -m ablation.ablation_smart_selection \
    --dataset MVTec \
    --data_root data/mvtec_anomaly_detection \
    --shots 1 2 \
    --baseline_tag baseline \
    --baseline_seeds 0 1 2
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--shots` | 1 2 | Shot budgets to ablate (focus on where regressions were observed) |
| `--configs` | all 6 | Subset of config names to run (e.g., `coverage_only cov_typ_tail_default`) |
| `--baseline_tag` | baseline | Tag of the existing baseline run to compare against |
| `--baseline_seeds` | 0 1 2 | Baseline seeds to average |
| `--summary_csv` | ablation_summary.csv | Output summary CSV |

Output: one `ablation_summary.csv` with smart vs. baseline AUROC/AP/F1 per (shot, config), plus individual result directories per config for detailed inspection.

---

### `run_view_filter_ablation.py`

Tests whether **filtering the augmented views** (keeping only the top-k most useful ones) helps or hurts, independently of which reference images were selected. Uses `detection_smart_topk.py` to apply view filtering with the number of kept views held fixed across all modes, so any metric difference is attributable to *which* views were kept, not how many.

**Modes tested:**

| Mode | What it does |
|---|---|
| `none` | No view filtering (all augmented views used) |
| `coverage` | Keep views that maximize patch coverage |
| `typicality` | Keep views from the most typical images |
| `both` | Combine coverage + typicality scoring |

**Usage:**

```bash
python -m ablation.run_view_filter_ablation \
    --dataset MVTec \
    --data_root data/mvtec_anomaly_detection \
    --objects screw grid \
    --shots 1 2 4 8 16 \
    --view_top_k 8 \
    --tag_prefix ablation_8 \
    --seed 0
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--objects` | required | Object categories to run (e.g., `screw grid`) |
| `--shots` | required | Shot budgets |
| `--view_top_k` | required | Number of augmented views to keep per reference (fixed across all modes) |
| `--tag_prefix` | ablation | Prefix for results-directory tags |
| `--seed` | 0 | Random seed |

Output: four result directories per shot (one per mode), each with `metrics_seed={N}.json`, so any pair can be compared with `comparison.compare_results_final`.

---

## Notes

- Ablation runs are deterministic (seed=0 by default), so a single run per configuration is sufficient.
- `ablation_smart_selection.py` requires an existing baseline run to compare against — run the main `run_anomalydino.py` with `--tag baseline` first if you haven't already.
- Both scripts write to `results_{dataset}/` with descriptive tags, so you can chain them: run ablation → compare with `comparison/compare_results_final.py`.
