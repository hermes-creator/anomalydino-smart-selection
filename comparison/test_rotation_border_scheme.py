"""
test_rotation_border_scheme.py

Tests every combination of rotation-angle scheme and cv2 border-fill mode
for a FIXED reference set on ONE object, and reports which combination
gives the best AUROC/AP/F1. Answers: "which rotation augmentation border
mode should we actually use for this class?"

FIXES applied vs. the original draft:
1. Import bug: the original imported a non-existent module
   `detection_samrt_with_vewo_filter`. The real module is `detection_smart`
   (function `run_anomaly_detection_smart`). Fixed.
2. Added TXT report output (in addition to console printing), same
   emit()-based pattern used in diagnose_low_shot_regressions_txt.py.
3. Fairness: every combination in the sweep uses the IDENTICAL reference
   set, object, masking setting, and test split -- only angles/border_mode
   change. This was already correct in the original design; preserved
   as-is (no change needed here, verified explicitly).

Usage
-----
    python test_rotation_border_scheme.py --object grid \\
        --refs 234.png 235.png --label smart_pick --out_txt grid_rotation_test.txt
"""

import argparse
import os
import numpy as np
import cv2
from datetime import datetime
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

from src.utils import get_dataset_info
from src.backbones import get_model
from  src  import detection_smart
from src.detection_smart import run_anomaly_detection_smart

ANGLE_SCHEMES = {
    "cardinal_4way": [0, 90, 180, 270],
    "full_8way_default": [0, 45, 90, 135, 180, 225, 270, 315],
}

BORDER_MODES = {
    "constant": cv2.BORDER_CONSTANT,        # 0
    "replicate": cv2.BORDER_REPLICATE,      # 1
    "reflect": cv2.BORDER_REFLECT,          # 2
    "wrap": cv2.BORDER_WRAP,                # 3 <- hypothesized fix for periodic textures
    "reflect_101": cv2.BORDER_REFLECT_101,  # 4 (= cv2.BORDER_DEFAULT, current pipeline default)
}


def rotate_image_custom(image, angle, border_mode):
    """Same as src.utils.rotate_image, but with a configurable border mode."""
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    result = cv2.warpAffine(image, rot_mat, image.shape[1::-1],
                             flags=cv2.INTER_LINEAR, borderMode=border_mode)
    return result


def augment_image_custom(img_ref, angles, border_mode):
    return [rotate_image_custom(img_ref, angle, border_mode) for angle in angles]


def evaluate_with_scheme(model, object_name, data_root, object_anomalies, masking,
                          refs, angles, border_mode, plots_dir):
    def custom_augment_image(img_ref, augmentation="rotate", angles=angles, border_mode=border_mode):
        return augment_image_custom(img_ref, angles, border_mode)

    detection_smart.augment_image = custom_augment_image
    try:
        anomaly_scores, _, _, _ = run_anomaly_detection_smart(
            model, object_name, data_root=data_root, n_ref_samples=len(refs),
            object_anomalies=object_anomalies, plots_dir=plots_dir,
            explicit_ref_samples=refs, save_examples=False,
            masking=masking, mask_ref_images=False, rotation=True,
            seed=0, save_patch_dists=False, save_tiffs=False)
    finally:
        from src.utils import augment_image as original_augment_image
        detection_smart.augment_image = original_augment_image

    gt_labels, preds = [], []
    for key, score in anomaly_scores.items():
        anomaly_type = key.split("/")[0]
        gt_labels.append(0 if anomaly_type == "good" else 1)
        preds.append(score)

    auroc = roc_auc_score(gt_labels, preds)
    ap = average_precision_score(gt_labels, preds)
    precisions, recalls, _ = precision_recall_curve(gt_labels, preds)
    f1s = (2 * precisions * recalls) / (precisions + recalls + 1e-12)
    f1 = np.max(f1s[np.isfinite(f1s)])
    return auroc, ap, f1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="MVTec")
    p.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    p.add_argument("--preprocess", default="agnostic")
    p.add_argument("--object", default="grid")
    p.add_argument("--refs", nargs="+", required=True,
                   help="Explicit reference filenames to hold fixed across all combinations.")
    p.add_argument("--label", default="refs")
    p.add_argument("--model_name", default="dinov2_vits14")
    p.add_argument("--resolution", type=int, default=448)
    p.add_argument("--angle_schemes", nargs="+", default=list(ANGLE_SCHEMES.keys()))
    p.add_argument("--border_modes", nargs="+", default=list(BORDER_MODES.keys()))
    p.add_argument("--out_txt", default="rotation_border_test_report.txt")
    return p.parse_args()


def emit(line, log):
    print(line)
    log.append(line)


def main():
    args = parse_args()
    log = []

    objects, object_anomalies, masking_default, rotation_default = get_dataset_info(
        args.dataset, args.preprocess, data_path=args.data_root)
    masking = masking_default[args.object]

    model = get_model(args.model_name, "cuda", smaller_edge_size=args.resolution)
    plots_dir = f"results_{args.dataset}/{args.model_name}_{args.resolution}/rotation_border_test_{args.object}_{args.label}"
    os.makedirs(plots_dir, exist_ok=True)

    emit(f"Object='{args.object}' refs={args.refs} label='{args.label}'", log)
    emit(f"{'Angle scheme':<20} | {'Border mode':<14} | {'AUROC':>7} | {'AP':>7} | {'F1':>7}", log)
    emit("-" * 75, log)

    results = {}
    for angle_name in args.angle_schemes:
        angles = ANGLE_SCHEMES[angle_name]
        for border_name in args.border_modes:
            border_mode = BORDER_MODES[border_name]
            auroc, ap, f1 = evaluate_with_scheme(
                model, args.object, args.data_root, object_anomalies, masking,
                args.refs, angles, border_mode, plots_dir)
            results[(angle_name, border_name)] = (auroc, ap, f1)
            emit(f"{angle_name:<20} | {border_name:<14} | {auroc:>7.4f} | {ap:>7.4f} | {f1:>7.4f}", log)

    best_combo = max(results, key=lambda k: results[k][0])
    baseline_combo = ("full_8way_default", "reflect_101")  # current pipeline default
    baseline_auroc = results.get(baseline_combo, (None,))[0]

    emit(f"\nBest combination: angle='{best_combo[0]}', border='{best_combo[1]}' "
         f"(AUROC={results[best_combo][0]:.4f})", log)

    if baseline_auroc is not None:
        improvement = results[best_combo][0] - baseline_auroc
        emit(f"Current pipeline default (full_8way_default + reflect_101): AUROC={baseline_auroc:.4f}", log)
        if improvement > 0.005:
            emit(f">>> Best combination improves AUROC by {improvement:+.4f} over the current default. "
                 f"Both angle scheme and/or border mode contribute -- see table above to see which.", log)
        else:
            emit(">>> No meaningful improvement found over the current default combination.", log)

    with open(args.out_txt, "w") as f:
        f.write(f"Rotation/border-mode sweep generated {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"Args: {vars(args)}\n\n")
        f.write("\n".join(log))
        f.write("\n")
    print(f"\nWrote report to {args.out_txt}")


if __name__ == "__main__":
    main()
