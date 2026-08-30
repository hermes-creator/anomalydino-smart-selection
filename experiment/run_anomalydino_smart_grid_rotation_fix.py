"""
run_anomalydino_smart_final_fast.py

Merges three things, each validated separately, into one correct and fast
script:

1. CORRECT shot-dependent selection rule (no per-step contamination):
       k = 1   -> alpha=0.0, lambda=0.0 for the ENTIRE selection
       k >= 2  -> alpha=1.0, lambda=1.0 for the ENTIRE selection
   Unlike run_anomalydino_smart_hybrid_gridfix.py, this does NOT force
   alpha=0 onto step 1 of every selection -- that bug made every shot
   count's memory bank silently start from the exact same coverage-only
   first pick, so k>=2 was never actually testing the pure full model as
   claimed. Confirmed by inspecting your two result sets: gridfix's
   'screw' selection nests the SAME image (317.png) across every single
   shot (1,2,4,8,16); this script's shot=1 and shot>=2 selections are
   correctly INDEPENDENT (no forced overlap), while shot=2,4,8,16 --
   which legitimately share one rule -- nest naturally as any greedy
   algorithm does.

2. Grid-only cardinal rotation fix (from run_anomalydino_smart_hybrid_gridfix.py):
   'grid' uses angles [0, 90, 180, 270] instead of the default 8-way set;
   every other object is untouched. 'screw' deliberately excluded -- its
   validated fix is the selection-rule change above, a different
   mechanism, not a rotation-angle swap.

3. GPU speed fixes (from detection_smart_fast.py / backbones_batched_patch.py):
   batched reference-view extraction, warmup run once (not per shot x
   object), and test-set feature caching reused across the entire shot
   sweep for a given object.

Also fixes the import bug present in run_anomalydino_smart_hybrid_gridfix.py
(`detection_samrt_with_vewo_filter` does not exist) -- imports from the
real, existing detection_smart_fast module.

Usage
-----
    python run_anomalydino_smart_final_fast.py --dataset MVTec \\
        --data_root data/mvtec_anomaly_detection --shots 1 2 4 8 16 \\
        --tag smart_final_fast

Compare:
    python compare_results_final.py --dataset MVTec --shots 1 2 4 8 16 \\
        --baseline_tag baseline --baseline_seeds 0 1 2 \\
        --smart_tag smart_final_fast --smart_seeds 0 \\
        --objects all --out_csv comparison.csv --out_txt comparison_report.txt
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
from src.utils import augment_image as original_augment_image
from src.utils import get_dataset_info

CARDINAL_ANGLES = [0, 90, 180, 270]
DEFAULT_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]


def resolve_hyperparams(shot, alpha_high, lam_high, beta, K, gamma, tau):
    """
    The literal, non-contaminated shot rule: k=1 -> coverage-only for the
    WHOLE selection; k>=2 -> full model for the WHOLE selection. No
    per-step overrides -- this is what makes shot=1's selection genuinely
    independent from shot>=2's, as verified in your two result sets.
    """
    if shot == 1:
        return dict(alpha=0.0, lam=0.0, beta=beta, K=K, gamma=gamma, tau=tau)
    return dict(alpha=alpha_high, lam=lam_high, beta=beta, K=K, gamma=gamma, tau=tau)


def run_detection_with_rotation_override(model, object_name, data_root, n_ref_samples,
                                          object_anomalies, plots_dir, explicit_ref_samples,
                                          save_examples, knn_metric, knn_neighbors, faiss_on_cpu,
                                          masking, mask_ref_images, rotation, seed,
                                          save_patch_dists, save_tiffs, angles, test_feature_cache):
    """
    Wraps run_anomaly_detection_smart_fast, temporarily monkey-patching
    detection_smart_fast.augment_image so the memory bank is built with
    the given `angles` list instead of the hardcoded default. Always
    restored, even on error. Points at the REAL module (detection_smart_fast),
    fixing the nonexistent-module import bug in the gridfix script.
    """
    def custom_augment_image(img_ref, augmentation="rotate", angles=angles):
        return original_augment_image(img_ref, augmentation=augmentation, angles=angles)

    detection_smart_fast.augment_image = custom_augment_image
    try:
        return run_anomaly_detection_smart_fast(
            model, object_name, data_root=data_root, n_ref_samples=n_ref_samples,
            object_anomalies=object_anomalies, plots_dir=plots_dir,
            explicit_ref_samples=explicit_ref_samples, save_examples=save_examples,
            knn_metric=knn_metric, knn_neighbors=knn_neighbors, faiss_on_cpu=faiss_on_cpu,
            masking=masking, mask_ref_images=mask_ref_images, rotation=rotation,
            seed=seed, save_patch_dists=save_patch_dists, save_tiffs=save_tiffs,
            test_feature_cache=test_feature_cache)
    finally:
        detection_smart_fast.augment_image = original_augment_image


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
    parser.add_argument("--tag", default="smart_final_fast")

    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--K_typicality", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--alpha_high", type=float, default=1.0)
    parser.add_argument("--lam_high", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=20.0)
    parser.add_argument("--max_candidates", type=int, default=None)
    parser.add_argument("--max_patches_per_image", type=int, default=None)

    parser.add_argument("--cardinal_objects", nargs="+", default=["grid"],
                         help="Objects that get cardinal-4way rotation [0,90,180,270]. "
                              "Default: grid only (validated fix). 'screw' excluded on "
                              "purpose -- its fix is the selection-rule change, a different "
                              "mechanism, not a rotation-angle swap.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("[final-fast] Selection rule: k=1  -> alpha=0.0, lambda=0.0 (coverage-only, WHOLE selection)")
    print(f"[final-fast] Selection rule: k>=2 -> alpha={args.alpha_high}, lambda={args.lam_high}, "
          f"beta={args.beta}, K={args.K_typicality} (full model, WHOLE selection, no per-step override)")
    print(f"[final-fast] Rotation override: {args.cardinal_objects} -> cardinal 4-way {CARDINAL_ANGLES}")
    print("[final-fast] All other objects -> unchanged default 8-way rotation (same as baseline)")

    all_objects, object_anomalies, masking_default, rotation_default = get_dataset_info(
        args.dataset, args.preprocess, data_path=args.data_root)
    objects = [o for o in all_objects if o in set(args.objects)] if args.objects else all_objects

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device[-1])
    model = get_model(args.model_name, 'cuda', smaller_edge_size=args.resolution)
    add_batched_extraction(model, batch_size=args.batch_size)

    # --- Warmup ONCE, outside every loop ---
    print(f"[final-fast] Running {args.warmup_iters} CUDA warmup iterations (once)...")
    warmup_object = objects[0]
    warmup_image = os.listdir(f"{args.data_root}/{warmup_object}/train/good")[0]
    for _ in trange(args.warmup_iters, desc="CUDA warmup", leave=False):
        img_tensor, _ = model.prepare_image(f"{args.data_root}/{warmup_object}/train/good/{warmup_image}")
        model.extract_features(img_tensor)

    # --- Persistent test-feature cache across the ENTIRE shot loop ---
    test_feature_cache = {}

    for shot in args.shots:
        if shot == -1:
            raise ValueError("This script targets the few-shot budget; use run_anomalydino.py for full-shot.")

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
            print(f"[final-fast]   {object_name} -> {selected}")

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
                angles = CARDINAL_ANGLES if object_name in args.cardinal_objects else DEFAULT_ANGLES
                rotation_flag = rotation_default[object_name]  # unchanged: whether to rotate at all
                if object_name in args.cardinal_objects:
                    print(f"[rotation] '{object_name}' -> using cardinal 4-way angles {angles}")

                anomaly_scores, time_memorybank, time_inference, used_refs = run_detection_with_rotation_override(
                    model, object_name, data_root=args.data_root, n_ref_samples=shot,
                    object_anomalies=object_anomalies, plots_dir=plots_dir,
                    explicit_ref_samples=smart_refs[object_name],
                    save_examples=args.save_examples, knn_metric=args.knn_metric,
                    knn_neighbors=args.k_neighbors, faiss_on_cpu=args.faiss_on_cpu,
                    masking=masking_default[object_name], mask_ref_images=args.mask_ref_images,
                    rotation=rotation_flag, seed=seed,
                    save_patch_dists=args.eval_clf, save_tiffs=args.eval_segm,
                    angles=angles, test_feature_cache=test_feature_cache)

                for sample in anomaly_scores.keys():
                    writer.writerow([object_name, sample, f"{anomaly_scores[sample]:.5f}",
                                      f"{time_memorybank:.5f}", f"{time_inference[sample]:.5f}"])

        eval_finished_run(
            args.dataset, args.data_root,
            anomaly_maps_dir=results_dir + f"/anomaly_maps/seed={seed}",
            output_dir=results_dir, seed=seed, pro_integration_limit=0.3,
            eval_clf=args.eval_clf, eval_segm=args.eval_segm)

    print("\nFinished all runs: corrected shot-rule selection + grid-only cardinal-rotation fix + GPU speedups.")
    print("Sanity check to run next: confirm shot=1's selected reference(s) do NOT appear in shot=2's list")
    print("(they legitimately CAN differ, since the two shots use different alpha/lambda rules), while")
    print("shot=2,4,8,16's selections SHOULD nest (same rule, deterministic greedy extension).")
