"""
ablation_smart_selection.py

Directly implements the reviewer's second request: a controlled ablation on
the typicality and tail-aware terms, plus a small hyperparameter sweep,
focused on the shots where the regression was observed (1-shot, 2-shot by
default). This follows the exact ablation sequence your own proposal
specifies (Section IV-B):

    1) coverage only              (alpha=0, lambda=0)
    2) coverage + typicality      (alpha=1, lambda=0)
    3) coverage + typicality + tail (alpha=1, lambda>0)   <- current default

For each config, this script:
  - runs smart reference selection with those hyperparameters for every
    object at the given shot(s),
  - runs full AnomalyDINO inference + evaluation on the selected references,
  - writes results to a separate tagged results directory so nothing
    overwrites your existing baseline/smart runs,
  - collects everything into one summary CSV so you can see which
    configuration (if any) recovers a stable improvement at low shots.

This is deliberately a "budget" driver: it does NOT re-run --num_seeds for
the baseline (that's assumed to already exist from your prior runs) -- it
only regenerates the smart-selection side under different ablation configs.

Usage
-----
    python ablation_smart_selection.py --dataset MVTec \\
        --data_root data/mvtec_anomaly_detection --shots 1 2 \\
        --baseline_tag baseline --baseline_seeds 0 1 2

This will run configs:
    coverage_only          (alpha=0.0, lambda=0.0)
    cov_typicality          (alpha=1.0, lambda=0.0)
    cov_typ_tail_default     (alpha=1.0, lambda=1.0, beta=20)   # current default
    cov_typ_tail_lowlambda   (alpha=1.0, lambda=0.3, beta=20)
    cov_typ_tail_highbeta    (alpha=1.0, lambda=1.0, beta=40)
    cov_typ_tail_lowK        (alpha=1.0, lambda=1.0, beta=20, K=3)

and report mean classification AUROC/AP/F1 (macro-averaged across objects)
for each, next to the existing baseline mean, for a direct "did anything
recover the regression" comparison.
"""

import argparse
import os
import json
import csv
import yaml
from tqdm import trange

from src.utils import get_dataset_info
from src.post_eval import eval_finished_run
from src.backbones import get_model

from src.detection_samrt_with_vewo_filter import run_anomaly_detection_smart
from src.smart_selection import select_smart_references


ABLATION_CONFIGS = {
    "coverage_only":            dict(alpha=0.0, lam=0.0, beta=20.0, K=5, gamma=0.1, tau=1.0),
    "cov_typicality":           dict(alpha=1.0, lam=0.0, beta=20.0, K=5, gamma=0.1, tau=1.0),
    "cov_typ_tail_default":     dict(alpha=1.0, lam=1.0, beta=20.0, K=5, gamma=0.1, tau=1.0),
    "cov_typ_tail_lowlambda":   dict(alpha=1.0, lam=0.3, beta=20.0, K=5, gamma=0.1, tau=1.0),
    "cov_typ_tail_highbeta":    dict(alpha=1.0, lam=1.0, beta=40.0, K=5, gamma=0.1, tau=1.0),
    "cov_typ_tail_lowK":        dict(alpha=1.0, lam=1.0, beta=20.0, K=3, gamma=0.1, tau=1.0),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="MVTec")
    p.add_argument("--model_name", default="dinov2_vits14")
    p.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    p.add_argument("--preprocess", default="agnostic")
    p.add_argument("--resolution", type=int, default=448)
    p.add_argument("--knn_metric", default="L2_normalized")
    p.add_argument("--k_neighbors", type=int, default=1)
    p.add_argument("--faiss_on_cpu", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--shots", nargs="+", type=int, default=[1, 2],
                    help="Focus on the shots where the regression was observed.")
    p.add_argument("--mask_ref_images", type=bool, default=False)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--warmup_iters", type=int, default=10)
    p.add_argument("--configs", nargs="+", default=list(ABLATION_CONFIGS.keys()),
                    help="Subset of ablation config names to run (default: all).")
    p.add_argument("--baseline_tag", default="baseline")
    p.add_argument("--baseline_seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--summary_csv", default="ablation_summary.csv")
    return p.parse_args()


def load_baseline_mean(results_root, dataset, model_name, resolution, preprocess, shot, tag, seeds):
    values = {"classification_AUROC": [], "classification_AP": [], "classification_F1": []}
    d = f"{results_root}results_{dataset}/{model_name}_{resolution}/{shot}-shot_preprocess={preprocess}_{tag}"
    for seed in seeds:
        path = os.path.join(d, f"metrics_seed={seed}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            m = json.load(f)
        if "mean_classification_au_roc" in m:
            values["classification_AUROC"].append(m["mean_classification_au_roc"])
            values["classification_AP"].append(m["mean_classification_ap"])
            values["classification_F1"].append(m["mean_classification_f1"])
    return {k: (sum(v) / len(v) if v else None) for k, v in values.items()}


def main():
    args = parse_args()

    objects, object_anomalies, masking_default, rotation_default = get_dataset_info(
        args.dataset, args.preprocess, data_path=args.data_root)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device[-1])
    model = get_model(args.model_name, "cuda", smaller_edge_size=args.resolution)

    summary_rows = []

    for shot in args.shots:
        baseline_mean = load_baseline_mean(
            "", args.dataset, args.model_name, args.resolution, args.preprocess,
            shot, args.baseline_tag, args.baseline_seeds)

        for config_name in args.configs:
            cfg = ABLATION_CONFIGS[config_name]
            tag = f"ablation_{config_name}"
            print(f"\n=========== Shot={shot} | Config={config_name} | {cfg} ===========")

            results_dir = f"results_{args.dataset}/{args.model_name}_{args.resolution}/{shot}-shot_preprocess={args.preprocess}_{tag}"
            os.makedirs(results_dir, exist_ok=True)

            with open(f"{results_dir}/ablation_config.yaml", "w") as f:
                yaml.dump(cfg, f)

            smart_refs = {}
            for object_name in objects:
                img_ref_folder = f"{args.data_root}/{object_name}/train/good/"
                selected = select_smart_references(
                    model, img_ref_folder, k=shot,
                    masking=masking_default[object_name],
                    mask_ref_images=args.mask_ref_images,
                    tau=cfg["tau"], K=cfg["K"], gamma=cfg["gamma"],
                    alpha=cfg["alpha"], lam=cfg["lam"], beta=cfg["beta"],
                    max_candidates=None, max_patches_per_image=None,
                    use_gpu=not args.faiss_on_cpu, seed=0, verbose=False)
                smart_refs[object_name] = selected

            with open(f"{results_dir}/smart_references.yaml", "w") as f:
                yaml.dump(smart_refs, f)

            measurements_file = results_dir + "/measurements_seed=0.csv"
            with open(measurements_file, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Object", "Sample", "Anomaly_Score", "MemoryBank_Time", "Inference_Time"])

                for object_name in objects:
                    for _ in trange(args.warmup_iters, desc="CUDA warmup", leave=False):
                        first_image = os.listdir(f"{args.data_root}/{object_name}/train/good")[0]
                        img_tensor, grid_size = model.prepare_image(
                            f"{args.data_root}/{object_name}/train/good/{first_image}")
                        model.extract_features(img_tensor)

                    anomaly_scores, time_memorybank, time_inference, _ = run_anomaly_detection_smart(
                        model, object_name, data_root=args.data_root, n_ref_samples=shot,
                        object_anomalies=object_anomalies, plots_dir=results_dir,
                        explicit_ref_samples=smart_refs[object_name],
                        save_examples=False, knn_metric=args.knn_metric,
                        knn_neighbors=args.k_neighbors, faiss_on_cpu=args.faiss_on_cpu,
                        masking=masking_default[object_name], mask_ref_images=args.mask_ref_images,
                        rotation=rotation_default[object_name], seed=0,
                        save_patch_dists=True, save_tiffs=False)

                    for sample in anomaly_scores.keys():
                        writer.writerow([object_name, sample, f"{anomaly_scores[sample]:.5f}",
                                          f"{time_memorybank:.5f}", f"{time_inference[sample]:.5f}"])

            eval_finished_run(
                args.dataset, args.data_root,
                anomaly_maps_dir=results_dir + "/anomaly_maps/seed=0",
                output_dir=results_dir, seed=0, pro_integration_limit=0.3,
                eval_clf=True, eval_segm=False)

            with open(f"{results_dir}/metrics_seed=0.json") as f:
                metrics = json.load(f)

            row = {
                "shot": shot, "config": config_name, **cfg,
                "smart_AUROC": metrics.get("mean_classification_au_roc"),
                "smart_AP": metrics.get("mean_classification_ap"),
                "smart_F1": metrics.get("mean_classification_f1"),
                "baseline_AUROC": baseline_mean["classification_AUROC"],
                "baseline_AP": baseline_mean["classification_AP"],
                "baseline_F1": baseline_mean["classification_F1"],
            }
            row["delta_AUROC"] = (row["smart_AUROC"] - row["baseline_AUROC"]
                                   if row["baseline_AUROC"] is not None else None)
            row["delta_AP"] = (row["smart_AP"] - row["baseline_AP"]
                                if row["baseline_AP"] is not None else None)
            row["delta_F1"] = (row["smart_F1"] - row["baseline_F1"]
                                if row["baseline_F1"] is not None else None)
            summary_rows.append(row)

            print(f"  -> AUROC {row['smart_AUROC']:.4f} (baseline {row['baseline_AUROC']:.4f}, "
                  f"delta {row['delta_AUROC']:+.4f})")

    if summary_rows:
        with open(args.summary_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nWrote ablation summary to {args.summary_csv}")

        print("\n=== Decision-relevant view: does ANY config beat baseline at each shot? ===")
        for shot in args.shots:
            shot_rows = [r for r in summary_rows if r["shot"] == shot]
            best = max(shot_rows, key=lambda r: r["delta_AUROC"] if r["delta_AUROC"] is not None else -999)
            status = "IMPROVEMENT FOUND" if (best["delta_AUROC"] or -1) > 0 else "NO IMPROVEMENT -- consider negative result"
            print(f"  shot={shot}: best config = {best['config']} (delta_AUROC={best['delta_AUROC']:+.4f}) -> {status}")
    else:
        print("No results produced.")


if __name__ == "__main__":
    main()
