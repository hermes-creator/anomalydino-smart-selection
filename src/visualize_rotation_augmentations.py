"""
visualize_rotation_augmentations.py

Takes a handful of source images and saves every rotation-augmentation
variant tested so far, so you can visually inspect what each scheme actually
produces (merged/blurred holes, border-reflection artifacts, cropped safe
regions, etc.) instead of only judging schemes by downstream AUROC numbers.

No DINOv2 model is needed here -- this is pure image processing, so it runs
fast and works on CPU.

Schemes covered
----------------
  full_8way_reflect101   : current pipeline default (angles 0,45,...,315,
                            cv2.BORDER_REFLECT_101)
  cardinal_4way_reflect101 : angles 0,90,180,270, same border mode
  full_8way_constant     : angles 0,45,...,315, cv2.BORDER_CONSTANT (black fill)
  full_8way_replicate    : angles 0,45,...,315, cv2.BORDER_REPLICATE
  full_8way_reflect      : angles 0,45,...,315, cv2.BORDER_REFLECT
  full_8way_wrap         : angles 0,45,...,315, cv2.BORDER_WRAP
  safe_crop_8way         : angles 0,45,...,315, PyTorch pad->rotate->crop->
                            resize (only if --include_safe_crop and torch is
                            available)

Output layout
-------------
    <output_dir>/<object>/<image_stem>/<scheme_name>/angle_<NNN>.jpg

Usage
-----
    python visualize_rotation_augmentations.py \\
        --data_root data/mvtec_anomaly_detection --object grid \\
        --num_images 2 --output_dir output/rotation_previews

    python visualize_rotation_augmentations.py \\
        --data_root data/mvtec_anomaly_detection --object screw \\
        --num_images 2 --output_dir output/rotation_previews --include_safe_crop
"""

import argparse
import os
import math
import cv2
import numpy as np


FULL_8WAY_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
CARDINAL_4WAY_ANGLES = [0, 90, 180, 270]

BORDER_MODES = {
    "constant": cv2.BORDER_CONSTANT,
    "replicate": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT,
    "wrap": cv2.BORDER_WRAP,
    "reflect_101": cv2.BORDER_REFLECT_101,  # = cv2.BORDER_DEFAULT
}


def rotate_opencv(image, angle, border_mode):
    center = tuple(np.array(image.shape[1::-1]) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, image.shape[1::-1],
                          flags=cv2.INTER_LINEAR, borderMode=border_mode,
                          borderValue=(0, 0, 0))


def save_variant(image_bgr, out_dir, angle):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"angle_{angle:03d}.jpg")
    cv2.imwrite(out_path, image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path


def run_opencv_scheme(image_bgr, angles, border_mode, out_dir):
    for angle in angles:
        rotated = rotate_opencv(image_bgr, angle, border_mode)
        save_variant(rotated, out_dir, angle)


def try_build_safe_rotator(crop_fraction, device):
    """Lazily import torch; return a rotate(angle) function, or None if unavailable."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("  [safe_crop_8way] torch not available -- skipping this scheme.")
        return None

    def rotate_safe(image_bgr, angle_deg):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]

        tensor = torch.from_numpy(image_rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)
        pad_y, pad_x = h, w
        tensor = F.pad(tensor, (pad_x, pad_x, pad_y, pad_y), mode="constant", value=0.0)
        hp, wp = tensor.shape[-2:]

        theta_rad = math.radians(angle_deg)
        c, s = math.cos(theta_rad), math.sin(theta_rad)
        theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=torch.float32, device=device).unsqueeze(0)
        grid = F.affine_grid(theta, tensor.size(), align_corners=False)
        rotated = F.grid_sample(tensor, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        cy, cx = hp // 2, wp // 2
        core = rotated[:, :, cy - h // 2:cy - h // 2 + h, cx - w // 2:cx - w // 2 + w]

        crop_h = max(2, int(round(h * crop_fraction)))
        crop_w = max(2, int(round(w * crop_fraction)))
        y0, x0 = (h - crop_h) // 2, (w - crop_w) // 2
        valid = core[:, :, y0:y0 + crop_h, x0:x0 + crop_w]
        restored = F.interpolate(valid, size=(h, w), mode="bilinear", align_corners=False)

        restored = restored.squeeze(0).detach().cpu().clamp(0.0, 1.0)
        rgb_out = (restored.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR)

    return rotate_safe


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/mvtec_anomaly_detection")
    p.add_argument("--object", default="grid")
    p.add_argument("--split", default="train/good", help="Subfolder under <data_root>/<object>/ to sample images from.")
    p.add_argument("--num_images", type=int, default=2)
    p.add_argument("--output_dir", default="output/rotation_previews")
    p.add_argument("--include_safe_crop", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--safe_crop_fraction", type=float, default=0.70)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()

    source_dir = f"{args.data_root}/{args.object}/{args.split}"
    filenames = sorted(os.listdir(source_dir))[:args.num_images]
    if not filenames:
        raise ValueError(f"No images found in {source_dir}")

    print(f"Object='{args.object}'  source='{source_dir}'  images={filenames}")
    print(f"Writing previews to: {args.output_dir}")

    safe_rotator = try_build_safe_rotator(args.safe_crop_fraction, args.device) if args.include_safe_crop else None

    for fname in filenames:
        image_bgr = cv2.imread(os.path.join(source_dir, fname), cv2.IMREAD_COLOR)
        if image_bgr is None:
            print(f"  Warning: could not read {fname}, skipping.")
            continue

        stem = os.path.splitext(fname)[0]
        image_out_root = os.path.join(args.output_dir, args.object, stem)

        # Always save the untouched original for side-by-side comparison
        save_variant(image_bgr, os.path.join(image_out_root, "original"), 0)

        schemes = {
            "full_8way_reflect101": (FULL_8WAY_ANGLES, BORDER_MODES["reflect_101"]),
            "cardinal_4way_reflect101": (CARDINAL_4WAY_ANGLES, BORDER_MODES["reflect_101"]),
            "full_8way_constant": (FULL_8WAY_ANGLES, BORDER_MODES["constant"]),
            "full_8way_replicate": (FULL_8WAY_ANGLES, BORDER_MODES["replicate"]),
            "full_8way_reflect": (FULL_8WAY_ANGLES, BORDER_MODES["reflect"]),
            "full_8way_wrap": (FULL_8WAY_ANGLES, BORDER_MODES["wrap"]),
        }

        for scheme_name, (angles, border_mode) in schemes.items():
            out_dir = os.path.join(image_out_root, scheme_name)
            run_opencv_scheme(image_bgr, angles, border_mode, out_dir)
            print(f"  [{fname}] {scheme_name}: saved {len(angles)} variants -> {out_dir}")

        if safe_rotator is not None:
            out_dir = os.path.join(image_out_root, "safe_crop_8way")
            os.makedirs(out_dir, exist_ok=True)
            for angle in FULL_8WAY_ANGLES:
                rotated = safe_rotator(image_bgr, angle)
                save_variant(rotated, out_dir, angle)
            print(f"  [{fname}] safe_crop_8way: saved {len(FULL_8WAY_ANGLES)} variants -> {out_dir}")

    print("\nDone. Browse the output_dir folder structure to inspect each scheme's results.")


if __name__ == "__main__":
    main()
