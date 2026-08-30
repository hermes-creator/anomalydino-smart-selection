# AnomalyDINO Research Workspace

Research extensions to the AnomalyDINO anomaly-detection framework — smart reference selection, shot-dependent selection rules, rotation-augmentation fixes, and view-filtering ablations.

This workspace builds on the original AnomalyDINO implementation:
https://github.com/dammsi/AnomalyDINO

---

## What This Project Does

The original AnomalyDINO paper achieves strong few-shot anomaly detection on MVTec-AD and VisA by comparing test patches against a small, randomly-sampled set of reference images from the normal training set. This workspace extends it by **choosing which reference images to use** intelligently rather than randomly, and by **fixing category-specific rotation-augmentation artifacts** that cause regressions on certain object types (notably `grid` and `screw` on MVTec).

The core idea is a three-signal scoring rule for greedy reference selection:

1. **Typicality** — prefer representative images
2. **Coverage** — prefer images that add new normal patch information
3. **Tail gain** — prefer images that help the hardest (least-covered) normal patches

Different combinations of these signals are ablated across shot counts (1, 2, 4, 8, 16) to find which rule works best at each budget.

---

## Repository Layout

```
anomalydino-workspace/
├── run_anomalydino.py                 # original upstream AnomalyDINO driver (untouched)
├── run_anomalydino_smart_selection.py # smart-selection variant (main research driver)
├── src/                               # shared libraries: backbones, utils, detection, smart_selection, ...
├── ablation/                          # ablation experiment drivers
├── experiment/                        # per-category rotation-fix drivers
├── comparison/                        # result comparison and diagnosis tools
├── data/                              # datasets (download separately, NOT committed)
├── results_*/                         # experiment outputs (NOT committed)
├── requirements.txt                   # pip-installable dependencies
├── requirements-conda.txt             # conda-forge dependencies (faiss-gpu, etc.)
└── README.md                          # this file
```

---

## Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended) — CPU works with `--faiss_on_cpu`
- ~8GB disk space for datasets

---

## Setup

### Option A: pip (CPU or pre-built faiss)

```bash
python -m venv .venvAnomalyDINO
source .venvAnomalyDINO/bin/activate
pip install -r requirements.txt
```

### Option B: conda (recommended for GPU-accelerated faiss)

```bash
conda create -n anomalydino python=3.10
conda activate anomalydino
conda install --file requirements-conda.txt
```

**Note on faiss:** GPU-accelerated faiss is only reliably installable via conda. If you used `pip` and get faiss-GPU errors, either switch to conda or pass `--faiss_on_cpu` to every command.

---

## Datasets

This workspace expects MVTec-AD and VisA under `data/`, using the standard directory layout from the original AnomalyDINO repository.

### MVTec-AD

Download from: https://www.mvtec.com/research-teaching/datasets/mvtec-ad

Expected structure:

```
data/mvtec_anomaly_detection/
├── bottle/
│   ├── train/good/
│   └── test/{good,anomaly_type_1,...}/
├── grid/
├── screw/
└── ... (15 object categories total)
```

### VisA

VisA is hosted as part of the SPot-the-Difference project:
https://github.com/amazon-science/spot-diff

Expected structure (same layout as MVTec):

```
data/VisA_pytorch/
├── candle/
├── capsules/
├── cashew/
└── ... (12 object categories total)
```

---

## Running the Main Scripts

Both main drivers accept the same argument structure. Run from the repository root.

### 1. Original AnomalyDINO (baseline)

```bash
python -m run_anomalydino \
    --dataset MVTec \
    --data_root data/mvtec_anomaly_detection \
    --shots 1 2 4 8 16 \
    --num_seeds 3 \
    --tag baseline
```

### 2. Smart-Selection Variant

```bash
python -m run_anomalydino_smart_selection \
    --dataset MVTec \
    --data_root data/mvtec_anomaly_detection \
    --shots 1 2 4 8 16 \
    --tag smart_shotrule_fast
```

Both forms (`python run_anomalydino_smart_selection.py ...` and `python -m run_anomalydino_smart_selection ...`) work identically from the repo root.

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--dataset` | MVTec | Dataset name (`MVTec` or `VisA`) |
| `--data_root` | data/mvtec_anomaly_detection | Path to dataset root |
| `--shots` | 1 | Few-shot budgets to evaluate (space-separated) |
| `--tag` | smart | Results-directory suffix (use descriptive names) |
| `--model_name` | dinov2_vits14 | DINOv2 backbone size |
| `--resolution` | 448 | Input image resolution |
| `--faiss_on_cpu` | False (flag) | Use CPU FAISS instead of GPU |
| `--num_seeds` | 1 | Random seeds for baseline (smart selection is deterministic) |

For VisA:

```bash
python -m run_anomalydino_smart_selection \
    --dataset VisA \
    --data_root data/VisA_pytorch \
    --shots 1 2 4 8 16 \
    --tag smart_shotrule_fast_VISA
```

---

## Results

Results are written to `results_{dataset}/{model_name}_{resolution}/{shot}-shot_preprocess={preprocess}_{tag}/` and contain:

- `metrics_seed={N}.json` — per-object AUROC/AP/F1
- `smart_references.yaml` — which reference images were selected
- `measurements_seed={N}.csv` — per-sample anomaly scores and timings
- `args.yaml` — full run configuration

`data/` and `results_*` are gitignored and must be regenerated locally.

---

## Sub-Package Documentation

| Folder | Purpose |
|---|---|
| `comparison/` | Compare finished runs: per-category diagnosis, two-reference-list comparison, rotation-border testing |
| `ablation/` | Controlled ablations: which selection signal (typicality/coverage/tail) drives improvement |
| `experiment/` | Per-category rotation-fix drivers (`grid` cardinal-4way, `grid`+`screw`) |

See each folder's own `README.md` for script-specific usage.

---

## Citation

If you use this workspace, cite the original AnomalyDINO paper:

```bibtex
@inproceedings{damm2025anomalydino,
  title={AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2},
  author={Damm, Simon and Laszkiewicz, Mike and Lederer, Johannes and Fischer, Asja},
  booktitle={WACV},
  year={2025}
}
```
