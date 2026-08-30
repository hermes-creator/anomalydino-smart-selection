"""
run_view_filter_ablation.py

Controlled ablation: coverage-only vs. typicality-only vs. both vs. none,
with the NUMBER OF KEPT VIEWS HELD FIXED across all four conditions (via
select_topk_views / detection_smart_topk.py), so any metric difference can
only be attributed to WHICH views were picked -- not how many.

Both the reference set AND top_k are fixed identically across all four
modes for a given (object, shot): the smart reference selection
(select_smart_references) runs ONCE per (object, shot) and its output is
reused for every mode, so reference-selection variance can't confound the
view-filter ablation either.

Usage
-----
python run_view_filter_ablation.py --dataset MVTec --data_root data/mvtec_anomaly_detection \\
    --objects screw grid --shots 1 2 4 8 16 --view_top_k 4 --tag_prefix ablation

This produces four result directories per shot, e.g. for shot=8:
    results_MVTec/dinov2_vits14_448/8-shot_preprocess=agnostic_ablation_none
    results_MVTec/dinov2_vits14_448/8-shot_preprocess=agnostic_ablation_coverage
    results_MVTec/dinov2_vits14_448/8-shot_preprocess=agnostic_ablation_typicality
    results_MVTec/dinov2_vits14_448/8-shot_preprocess=agnostic_ablation_both

Each with metrics_seed=0.json in the same schema as your other runs, so
compare_results.py can be pointed at any pair of these tags directly, e.g.:

python compare_results.py --dataset MVTec --shots 1 2 4 8 16 \\
    --baseline_tag ablation_none --baseline_seeds 0 --baseline_objects screw grid \\
    --smart_tag ablation_both --smart_seeds 0 --smart_objects screw grid
"""

import argparse
import os
import json
import yaml
import csv
from tqdm import trange

from src.utils import get_dataset_info
from src.post_eval import parse_dataset_files, eval_classification
from src.backbones import get_model
from src.smart_selection import select_smart_references
from src.detection_smart_topk import run_anomaly_detection_smart_topk

MODES = ["none", "coverage", "typicality", "both"]


def eval_scoped(dataset, data_root, anomaly_maps_dir, output_dir, objects, seed):
    evaluation_dict = {}
    auroc_ls, ap_ls, f1_ls = [], [], []
    for obj in objects:
        print(f"=== Evaluate {obj} ===")
        gt_filenames, prediction_filenames = parse_dataset_files(
            object_name=obj, dataset_base_dir=data_root, anomaly_maps_dir=anomaly_maps_dir, dataset=dataset)
        auroc, ap, f1 = eval_classification(gt_filenames, prediction_filenames)
        evaluation_dict[obj] = {"classification_AUROC": auroc, "classification_AP": ap, "classification_F1": f1}
        auroc_ls.append(auroc); ap_ls.append(ap); f1_ls.append(f1)

    evaluation_dict["mean_classification_au_roc"] = sum(auroc_ls) / len(auroc_ls)
    evaluation_dict["mean_classification_ap"] = sum(ap_ls) / len(ap_ls)
    evaluation_dict["mean_classification_f1"] = sum(f1_ls) / len(f1_ls)

    os.makedirs(output_dir, exist_ok=True)
    metric_file = f"metrics_seed={seed}.json"
    with open(os.path.join(output_dir, metric_file), "w") as f:
        json.dump(evaluation_dict, f, indent=4)
    print(f"Wrote metrics to {os.path.join(output_dir, metric_file)}")
    return evaluation_dict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="MVTec")
    p.add_argument("--model_name", type=str, default="dinov2_vits14")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--preprocess", type=str, default="agnostic")
    p.add_argument("--resolution", type=int, default=448)
    p.add_argument("--knn_metric", type=str, default="L2_normalized")
    p.add_argument("--k_neighbors", type=int, default=1)
    p.add_argument("--faiss_on_cpu", action="store_true")
    p.add_argument("--shots", nargs="+", type=int, required=True)
    p.add_argument("--objects", nargs="+", required=True)
    p.add_argument("--view_top_k", type=int, required=True,
                    help="Fixed number of augmented views kept per reference, identical across all 4 modes.")
    p.add_argument("--mask_ref_images", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag_prefix", type=str, default="ablation")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--warmup_iters", type=int, default=25)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--K_typicality", type=int, default=5)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=20.0)
    p.add_argument("--max_candidates", type=int, default=None)
    p.add_argument("--max_patches_per_image", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    all_objects, object_anomalies, masking_default, rotation_default = get_dataset_info(
        args.dataset, args.preprocess, data_path=args.data_root)
    unknown = set(args.objects) - set(all_objects)
    if unknown:
        raise ValueError(f"Unknown objects: {sorted(unknown)}. Available: {sorted(all_objects)}")
    objects = [o for o in all_objects if o in set(args.objects)]

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device[-1])
    model = get_model(args.model_name, "cuda", smaller_edge_size=args.resolution)

    for shot in args.shots:
        print(f"\n=========== Shot = {shot} ===========")

        print(f"--- Selecting references ONCE for shot={shot} (shared across all 4 view-filter modes) ---")
        refs_per_object = {}
        for object_name in objects:
            img_ref_folder = f"{args.data_root}/{object_name}/train/good/"
            selected = select_smart_references(
                model, img_ref_folder, k=shot, masking=masking_default[object_name],
                mask_ref_images=args.mask_ref_images, tau=args.tau, K=args.K_typicality,
                gamma=args.gamma, alpha=args.alpha, lam=args.lam, beta=args.beta,
                max_candidates=args.max_candidates, max_patches_per_image=args.max_patches_per_image,
                use_gpu=not args.faiss_on_cpu, seed=0, verbose=False)
            refs_per_object[object_name] = selected
            print(f"  [{object_name}] refs: {selected}")

        for mode in MODES:
            tag = f"{args.tag_prefix}_{mode}"
            results_dir = f"results_{args.dataset}/{args.model_name}_{args.resolution}/{shot}-shot_preprocess={args.preprocess}_{tag}"
            plots_dir = results_dir
            os.makedirs(results_dir, exist_ok=True)

            with open(f"{results_dir}/args.yaml", "w") as f:
                yaml.dump(vars(args) | {"view_filter_mode": mode}, f)

            metrics_path = f"{results_dir}/metrics_seed={args.seed}.json"
            if os.path.exists(metrics_path):
                print(f"[{mode}] Results already exist at {metrics_path}. Skipping.")
                continue

            print(f"\n--- Mode = {mode} (view_top_k={args.view_top_k}) ---")
            measurements_file = results_dir + f"/measurements_seed={args.seed}.csv"
            with open(measurements_file, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Object", "Sample", "Anomaly_Score", "MemoryBank_Time", "Inference_Time"])

                for object_name in objects:
                    for _ in trange(args.warmup_iters, desc="CUDA warmup", leave=False):
                        first_image = os.listdir(f"{args.data_root}/{object_name}/train/good")[0]
                        img_tensor, _ = model.prepare_image(f"{args.data_root}/{object_name}/train/good/{first_image}")
                        model.extract_features(img_tensor)

                    anomaly_scores, time_memorybank, time_inference = run_anomaly_detection_smart_topk(
                        model, object_name, data_root=args.data_root, n_ref_samples=shot,
                        object_anomalies=object_anomalies, plots_dir=plots_dir,
                        explicit_ref_samples=refs_per_object[object_name],
                        view_filter_mode=mode, view_top_k=args.view_top_k,
                        knn_metric=args.knn_metric, knn_neighbors=args.k_neighbors,
                        faiss_on_cpu=args.faiss_on_cpu, masking=masking_default[object_name],
                        mask_ref_images=args.mask_ref_images, rotation=rotation_default[object_name],
                        seed=args.seed, save_patch_dists=True, save_tiffs=False,
                        typicality_K=args.K_typicality, typicality_gamma=args.gamma, view_tau=args.tau,
                        verbose=False)

                    for sample in anomaly_scores.keys():
                        writer.writerow([object_name, sample, f"{anomaly_scores[sample]:.5f}",
                                          f"{time_memorybank:.5f}", f"{time_inference[sample]:.5f}"])

            print(f"=== Evaluating mode={mode}, shot={shot} ===")
            eval_scoped(args.dataset, args.data_root,
                        anomaly_maps_dir=results_dir + f"/anomaly_maps/seed={args.seed}",
                        output_dir=results_dir, objects=objects, seed=args.seed)

    print("\nFinished view-filter ablation (none / coverage / typicality / both).")
