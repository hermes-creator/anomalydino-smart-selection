"""
run_anomalydino_smart_grid_screw_fast.py

Fixed, fast rewrite of run_anomalydino_smart_grid_screw.py. Three real bugs
fixed, matching the audit already done on run_anomalydino_smart_hybrid_gridfix.py:

1. CORRECTNESS BUG (the one you asked me to specifically verify): the
   original forced alpha=0/lambda=0 onto step 1 of EVERY selection call,
   regardless of the target shot count k:

       if t == 1:
           scores = cov_tilde   # <- ran even when k=4, 8, 16

   That means even "full model" (k>=2) selections always started from a
   coverage-only first pick, contaminating every k>=2 run and making
   'screw' and 'grid' selections silently nest a fixed first image across
   every shot count (the exact bug diagnosed earlier for 'screw' in the
   gridfix script). FIXED here: the rule is applied to the WHOLE selection
   for a given k, not per-step -- k=1 uses alpha=0/lambda=0 end-to-end,
   k>=2 uses alpha=1/lambda=1/beta=20/K=5 end-to-end, via
   smart_selection.select_smart_references(), with no per-step override.

2. Import bug: replaced the non-existent `detection_samrt_with_vewo_filter`
   with the real, fast `detection_smart_fast` module.

3. Speed: batched reference-feature extraction, warmup run ONCE (not once
   per object per shot), and a persistent test-feature cache reused across
   the whole shot sweep -- same speedups already validated in
   run_anomalydino_smart_final_fast.py.

4. Added a TXT report (in addition to the usual results/metrics files)
   summarizing, per shot: the selection rule actually used, the rotation
   scheme per object, and the exact reference filenames selected -- so you
   can verify point 1 above by eye (shot=1's picks should NOT necessarily
   overlap shot=2's; shot=2,4,8,16 SHOULD nest with each other, since they
   share one rule).

Per-category rotation override is preserved as-is: 'screw' and 'grid' (by
default) get cardinal 4-way rotation [0,90,180,270] instead of the default
8-way scheme; every other object is untouched.

Usage
-----
    python run_anomalydino_smart_grid_screw_fast.py --dataset MVTec \\
        --data_root data/mvtec_anomaly_detection --shots 1 2 4 8 16 \\
        --tag smart_grid_screw_fast --out_txt smart_grid_screw_fast_report.txt
"""

import argparse
import csv
import os
from datetime import datetime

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


def resolve_hyperparams(shot, alpha_full, lam_full, beta_full, K, gamma, tau):
    """
    The literal, non-contaminated rule: k=1 -> coverage-only for the WHOLE
    selection; k>=2 -> full model for the WHOLE selection. No per-step
    overrides -- this is what makes shot=1's selection genuinely
    independent from shot>=2's, fixing the bug described in the docstring.
    """
    if shot == 1:
        return dict(alpha=0.0, lam=0.0, beta=beta_full, K=K, gamma=gamma, tau=tau)
    return dict(alpha=alpha_full, lam=lam_full, beta=beta_full, K=K, gamma=gamma, tau=tau)


def run_detection_with_rotation_override(model, object_name, data_root, n_ref_samples,
                                          object_anomalies, plots_dir, explicit_ref_samples,
                                          save_examples, knn_metric, knn_neighbors, faiss_on_cpu,
                                          masking, mask_ref_images, rotation, seed,
                                          save_patch_dists, save_tiffs, angles, test_feature_cache):
    """
    Wraps run_anomaly_detection_smart_fast, temporarily monkey-patching
    detection_smart_fast.augment_image so the memory bank is built with the
    given `angles` list. Points at the real, existing detection_smart_fast
    module (fixing the nonexistent-module import bug).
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
    parser.add_argument("--mask_ref_images", type=bool, default=False)
    parser.add_argument('--save_examples', default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--eval_clf", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--eval_segm", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--device", default='cuda:0')
    parser.add_argument("--warmup_iters", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16,
                         help="Max images per batched backbone forward pass.")
    parser.add_argument("--tag", default="smart_grid_screw_fast")

    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--K_typicality", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--alpha_full", type=float, default=1.0)
    parser.add_argument("--lam_full", type=float, default=1.0)
    parser.add_argument("--beta_full", type=float, default=20.0)
    parser.add_argument("--max_candidates", type=int, default=None)
    parser.add_argument("--max_patches_per_image", type=int, default=None)

    parser.add_argument("--cardinal_objects", nargs="+", default=["screw", "grid"],
                         help="Objects that get cardinal-4way rotation [0,90,180,270] "
                              "instead of the default 8-way scheme.")
    parser.add_argument("--out_txt", default=None,
                         help="Defaults to <results_dir_root>/<tag>_report.txt")
    return parser.parse_args()


def emit(line, log):
    print(line)
    log.append(line)


if __name__ == "__main__":
    args = parse_args()
    log = []

    emit("[grid-screw-fast] Selection rule: k=1  -> alpha=0.0, lambda=0.0 (coverage-only, WHOLE selection)", log)
    emit(f"[grid-screw-fast] Selection rule: k>=2 -> alpha={args.alpha_full}, lambda={args.lam_full}, "
         f"beta={args.beta_full}, K={args.K_typicality} (full model, WHOLE selection, no per-step override)", log)
    emit(f"[grid-screw-fast] Rotation override: {args.cardinal_objects} -> cardinal 4-way {CARDINAL_ANGLES}", log)
    emit("[grid-screw-fast] All other objects -> unchanged default 8-way rotation", log)

    objects, object_anomalies, masking_default, rotation_default = get_dataset_info(
        args.dataset, args.preprocess, data_path=args.data_root)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device[-1])
    model = get_model(args.model_name, 'cuda', smaller_edge_size=args.resolution)
    add_batched_extraction(model, batch_size=args.batch_size)

    emit(f"[grid-screw-fast] Running {args.warmup_iters} CUDA warmup iterations (once)...", log)
    warmup_object = objects[0]
    warmup_image = os.listdir(f"{args.data_root}/{warmup_object}/train/good")[0]
    for _ in trange(args.warmup_iters, desc="CUDA warmup", leave=False):
        img_tensor, _ = model.prepare_image(f"{args.data_root}/{warmup_object}/train/good/{warmup_image}")
        model.extract_features(img_tensor)

    test_feature_cache = {}
    results_root = f"results_{args.dataset}/{args.model_name}_{args.resolution}"
    out_txt = args.out_txt or f"{results_root}/{args.tag}_report.txt"

    for shot in args.shots:
        if shot == -1:
            raise ValueError("This script targets the few-shot budget; use run_anomalydino.py for full-shot.")

        cfg = resolve_hyperparams(shot, args.alpha_full, args.lam_full, args.beta_full,
                                   args.K_typicality, args.gamma, args.tau)

        results_dir = f"{results_root}/{shot}-shot_preprocess={args.preprocess}_{args.tag}"
        plots_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

        with open(f"{results_dir}/args.yaml", "w") as f:
            yaml.dump(vars(args), f)
        with open(f"{results_dir}/shotrule_config.yaml", "w") as f:
            yaml.dump({"shot": shot, **cfg}, f)

        emit(f"\n=========== Selecting references (shot={shot}, alpha={cfg['alpha']}, "
             f"lam={cfg['lam']}) ===========", log)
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
            emit(f"[grid-screw-fast]   {object_name} -> {selected}", log)

        with open(f"{results_dir}/smart_references.yaml", "w") as f:
            yaml.dump(smart_refs, f)

        seed = 0
        if os.path.exists(f"{results_dir}/metrics_seed={seed}.json"):
            emit(f"Results for shot {shot} already exist. Skipping.", log)
            continue

        measurements_file = results_dir + f"/measurements_seed={seed}.csv"
        with open(measurements_file, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Object", "Sample", "Anomaly_Score", "MemoryBank_Time", "Inference_Time"])

            for object_name in objects:
                angles = CARDINAL_ANGLES if object_name in args.cardinal_objects else DEFAULT_ANGLES
                rotation_flag = rotation_default[object_name]
                if object_name in args.cardinal_objects:
                    emit(f"[rotation] '{object_name}' -> using cardinal 4-way angles {angles}", log)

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

    emit("\nFinished all runs: corrected shot-rule selection (no per-step contamination) "
         "+ screw/grid cardinal-rotation override + GPU speedups.", log)
    emit("Sanity check: shot=1's selected reference(s) may legitimately differ from shot=2's "
         "(different rule); shot=2,4,8,16's selections SHOULD nest (same rule, deterministic greedy).", log)

    os.makedirs(os.path.dirname(out_txt) or ".", exist_ok=True)
    with open(out_txt, "w") as f:
        f.write(f"run_anomalydino_smart_grid_screw_fast.py report generated {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"Args: {vars(args)}\n\n")
        f.write("\n".join(log))
        f.write("\n")
    print(f"\nWrote human-readable report to {out_txt}")
