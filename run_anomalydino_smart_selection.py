"""
run_anomalydino_smart_shotrule_fast.py

Speed-optimized version of run_anomalydino_smart_shotrule.py. Same
selection rule (k=1 -> alpha=0, lambda=0; k>=2 -> alpha=1, lambda=1), same
outputs/metrics -- only the runtime plumbing changed:

  1. add_batched_extraction(model) -- lets detection_smart_fast batch all 8
     rotated reference views through DINOv2 in one forward pass instead of
     8 separate calls.
  2. CUDA warmup moved OUTSIDE the (shot x object) loop -- runs ONCE per
     model load instead of 25 iterations x num_objects x num_shots times.
  3. test_feature_cache created ONCE before the shot loop and reused across
     every shot -- test images/features never change when you sweep shots,
     only the reference-built memory bank does, so this avoids re-running
     the backbone on the entire test set for every shot count.

Everything else (selection rule, hyperparameters, output directory naming,
evaluation call) is identical to run_anomalydino_smart_shotrule.py.

Usage
-----
    python run_anomalydino_smart_shotrule_fast.py --dataset MVTec \\
        --data_root data/mvtec_anomaly_detection --shots 1 2 4 8 16 \\
        --tag smart_shotrule_fast
"""

import argparse
import csv
import os

import yaml
from tqdm import trange

from src.backbones import get_model
from src.backbones_batched_patch import add_batched_extraction
from src.detection_smart_fast import run_anomaly_detection_smart_fast
from src.post_eval import eval_finished_run
from src.smart_selection import select_smart_references
from src.utils import get_dataset_info


def resolve_hyperparams(shot, alpha_high, lam_high, beta, K, gamma, tau):
    if shot == 1:
        return dict(alpha=0.0, lam=0.0, beta=beta, K=K, gamma=gamma, tau=tau)
    return dict(alpha=alpha_high, lam=lam_high, beta=beta, K=K, gamma=gamma, tau=tau)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="MVTec")
    parser.add_argument("--model_name", type=str, default="dinov2_vits14")
    parser.add_argument("--data_root", type=str, default="data/mvtec_anomaly_detection")
    parser.add_argument("--preprocess", type=str, default="agnostic")
    parser.add_argument("--resolution", type=int, default=448)
    parser.add_argument("--knn_metric", type=str, default="L2_normalized")
    parser.add_argument("--k_neighbors", type=int, default=1)
    parser.add_argument("--faiss_on_cpu", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--shots", nargs='+', type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--objects", nargs="+", default=None,
                         help="Optional object subset (e.g. screw grid). Default: all.")
    parser.add_argument("--mask_ref_images", type=bool, default=False)
    parser.add_argument('--save_examples', default=False, action=argparse.BooleanOptionalAction,
                         help="Fast path's example-plot support is best-effort; off by default.")
    parser.add_argument("--eval_clf", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--eval_segm", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--device", default='cuda:0')
    parser.add_argument("--warmup_iters", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16,
                         help="Max images per batched backbone forward pass.")
    parser.add_argument("--tag", default="smart_shotrule_fast")

    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--K_typicality", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--alpha_high", type=float, default=1.0)
    parser.add_argument("--lam_high", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=20.0)
    parser.add_argument("--max_candidates", type=int, default=None)
    parser.add_argument("--max_patches_per_image", type=int, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("[shotrule-fast] k=1  -> alpha=0.0, lambda=0.0 (coverage-only)")
    print(f"[shotrule-fast] k>=2 -> alpha={args.alpha_high}, lambda={args.lam_high}, "
          f"beta={args.beta}, K={args.K_typicality} (full model)")

    all_objects, object_anomalies, masking_default, rotation_default = get_dataset_info(
        args.dataset, args.preprocess, data_path=args.data_root)
    objects = [o for o in all_objects if o in set(args.objects)] if args.objects else all_objects

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device[-1])
    model = get_model(args.model_name, 'cuda', smaller_edge_size=args.resolution)
    add_batched_extraction(model, batch_size=args.batch_size)

    # --- FIX: warmup ONCE, outside every loop, not per (shot, object) ---
    print(f"[shotrule-fast] Running {args.warmup_iters} CUDA warmup iterations (once)...")
    warmup_object = objects[0]
    warmup_image = os.listdir(f"{args.data_root}/{warmup_object}/train/good")[0]
    for _ in trange(args.warmup_iters, desc="CUDA warmup", leave=False):
        img_tensor, _ = model.prepare_image(f"{args.data_root}/{warmup_object}/train/good/{warmup_image}")
        model.extract_features(img_tensor)

    # --- FIX: persistent cache across the ENTIRE shot loop, not per-shot ---
    test_feature_cache = {}

    for shot in args.shots:
        if shot == -1:
            raise ValueError("Shot-rule selection targets the few-shot budget; use run_anomalydino.py for full-shot.")

        cfg = resolve_hyperparams(shot, args.alpha_high, args.lam_high, args.beta,
                                   args.K_typicality, args.gamma, args.tau)

        results_dir = f"results_{args.dataset}/{args.model_name}_{args.resolution}/{shot}-shot_preprocess={args.preprocess}_{args.tag}"
        plots_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

        with open(f"{results_dir}/args.yaml", "w") as f:
            yaml.dump(vars(args), f)
        with open(f"{results_dir}/shotrule_config.yaml", "w") as f:
            yaml.dump({"shot": shot, **cfg}, f)

        print(f"\n=========== Selecting references (shot={shot}, alpha={cfg['alpha']}, "
              f"lam={cfg['lam']}) ===========")
        smart_refs = {}
        for object_name in objects:
            img_ref_folder = f"{args.data_root}/{object_name}/train/good/"
            selected = select_smart_references(
                model, img_ref_folder, k=shot,
                masking=masking_default[object_name],
                mask_ref_images=args.mask_ref_images,
                tau=cfg["tau"], K=cfg["K"], gamma=cfg["gamma"],
                alpha=cfg["alpha"], lam=cfg["lam"], beta=cfg["beta"],
                max_candidates=args.max_candidates,
                max_patches_per_image=args.max_patches_per_image,
                use_gpu=not args.faiss_on_cpu, seed=0, verbose=False)
            smart_refs[object_name] = selected
            print(f"[shotrule-fast]   {object_name} -> {selected}")

        with open(f"{results_dir}/smart_references.yaml", "w") as f:
            yaml.dump(smart_refs, f)

        seed = 0
        if os.path.exists(f"{results_dir}/metrics_seed={seed}.json"):
            print(f"Results for shot {shot} already exist. Skipping.")
            continue

        measurements_file = results_dir + f"/measurements_seed={seed}.csv"
        with open(measurements_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Object", "Sample", "Anomaly_Score", "MemoryBank_Time", "Inference_Time"])

            for object_name in objects:
                anomaly_scores, time_memorybank, time_inference, used_refs = run_anomaly_detection_smart_fast(
                    model, object_name, data_root=args.data_root, n_ref_samples=shot,
                    object_anomalies=object_anomalies, plots_dir=plots_dir,
                    explicit_ref_samples=smart_refs[object_name],
                    test_feature_cache=test_feature_cache,   # <-- persists across the whole shot loop
                    save_examples=args.save_examples, knn_metric=args.knn_metric,
                    knn_neighbors=args.k_neighbors, faiss_on_cpu=args.faiss_on_cpu,
                    masking=masking_default[object_name], mask_ref_images=args.mask_ref_images,
                    rotation=rotation_default[object_name], seed=seed,
                    save_patch_dists=args.eval_clf, save_tiffs=args.eval_segm)

                for sample in anomaly_scores.keys():
                    writer.writerow([object_name, sample, f"{anomaly_scores[sample]:.5f}",
                                      f"{time_memorybank:.5f}", f"{time_inference[sample]:.5f}"])

        eval_finished_run(
            args.dataset, args.data_root,
            anomaly_maps_dir=results_dir + f"/anomaly_maps/seed={seed}",
            output_dir=results_dir, seed=seed, pro_integration_limit=0.3,
            eval_clf=args.eval_clf, eval_segm=args.eval_segm)

    print("\nFinished all shot-rule runs (fast path).")
    print("NOTE: only validated at k=1,2 -- confirm the k>=2 rule still wins at k=4,8,16 "
          "by inspecting each shot's metrics_seed=0.json against your baseline.")
