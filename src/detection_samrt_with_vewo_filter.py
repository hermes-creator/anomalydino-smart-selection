"""
detection_smart.py

Drop-in variant of `src/detection.py::run_anomaly_detection` that:

  1. Accepts an explicit, pre-selected list of reference filenames
     (`explicit_ref_samples`) instead of the original's deterministic
     sorted-slice selection.

  2. After generating each selected reference's augmented views, filters
     those views using view_filtering.py's COVERAGE + TYPICALITY criteria
     (reusing the same Eq. 7-13 building blocks as reference selection)
     before they enter the memory bank.

FIX vs. previous version: `plot_ref_images_jpg` no longer assumes every
reference produces the same number of kept views. Since the view filter can
keep a DIFFERENT number of views per reference (e.g. 6/8 for one image, 7/8
for another), the old `n_aug = len(img_list) // len(img_names)` +
`i // n_aug` mapping was wrong and could raise IndexError once the counts
diverged. `run_anomaly_detection_smart` now tracks an explicit
`view_owner_indices` list (which reference each kept view belongs to) and
passes it through to the plotting function, which uses it directly instead
of assuming a uniform per-reference view count.

The `.npy` patch-distance files and `.tiff` anomaly maps used by
post_eval.py remain lossless and unaffected; the reference-image preview
plot is saved as .jpg.

IMPORTANT: this file must be paired with the matching view_filtering.py
(the one whose `filter_augmented_views` takes `min_coverage_gain` /
`min_typicality`, not the earlier `min_novelty` / `max_abnormality` version).
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import faiss
import tifffile as tiff
import time
import torch
import matplotlib.pyplot as plt

from src.utils import augment_image, dists2map, resize_mask_img
from src.post_eval import mean_top1p
from src.view_filtering import filter_augmented_views


def plot_ref_images_jpg(img_list, mask_list, vis_background_list, grid_size, save_path,
                         view_owner_indices, title="Reference Images", img_names=None,
                         quality=85, dpi=100):
    """
    Same visualization as src.utils.plot_ref_images, saved as .jpg (debug
    artifact only), but robust to a VARIABLE number of kept views per
    reference image.

    view_owner_indices : list[int], same length as img_list.
        view_owner_indices[i] is the index into `img_names` that view i
        belongs to. Replaces the old `i // n_aug` assumption, which required
        every reference to contribute the same number of views.
    """
    k = min(len(img_list), 48)  # raised cap slightly since counts are now variable
    if k == 0:
        return None

    fig, axs = plt.subplots(k, 3, figsize=(10, 3 * k + 1.0))
    if k == 1:
        axs = axs.reshape(1, -1)

    seen_owners = set()
    for i in range(k):
        owner_idx = view_owner_indices[i]
        axs[i, 0].imshow(img_list[i])
        axs[i, 1].imshow(vis_background_list[i])
        axs[i, 2].imshow(img_list[i])
        axs[i, 2].imshow(resize_mask_img(mask_list[i], img_list[i].shape, grid_size), alpha=0.5)
        axs[i, 0].axis('off')
        axs[i, 1].axis('off')
        axs[i, 2].axis('off')

        if owner_idx not in seen_owners:
            axs[i, 0].title.set_text(f"Image: {img_names[owner_idx]}")
            seen_owners.add(owner_idx)
        else:
            axs[i, 0].title.set_text(f"Augmentation of Image {img_names[owner_idx]}")
        axs[i, 1].title.set_text("PCA + Mask")
        axs[i, 2].title.set_text("Mask")
    plt.tight_layout()

    out_path = save_path + "reference_samples.jpg"
    plt.savefig(out_path, format="jpg", dpi=dpi, pil_kwargs={"quality": quality})
    plt.close()
    return out_path


def run_anomaly_detection_smart(
        model,
        object_name,
        data_root,
        n_ref_samples,
        object_anomalies,
        plots_dir,
        explicit_ref_samples=None,
        save_examples=False,
        masking=None,
        mask_ref_images=False,
        rotation=False,
        knn_metric='L2_normalized',
        knn_neighbors=1,
        faiss_on_cpu=False,
        seed=0,
        save_patch_dists=True,
        save_tiffs=False,
        enable_view_filter=True,
        min_coverage_gain=0.05,
        min_typicality=0.15,
        view_typicality_K=3,
        view_typicality_gamma=0.1,
        view_tau=1.0,
        verbose_view_filter=False):
    """
    Same signature/behavior as `run_anomaly_detection`, plus the explicit
    reference list and view-filter parameters. See module docstring.

    Returns
    -------
    anomaly_scores, time_memorybank, inference_times, img_ref_samples
    """

    assert knn_metric in ["L2", "L2_normalized"]

    type_anomalies = object_anomalies[object_name]
    good_folder = f"{data_root}/{object_name}/test/good/"
    if os.path.exists(good_folder):
        type_anomalies.append('good')
    else:
        print(f"Warning: no 'good' test folder for {object_name}! Just running inference, no evaluation.")

    type_anomalies = list(set(type_anomalies))

    features_ref = []
    images_ref = []
    masks_ref = []
    vis_backgroud = []
    view_owner_indices = []  # NEW: which reference (index into img_ref_samples) each kept view belongs to

    img_ref_folder = f"{data_root}/{object_name}/train/good/"

    if explicit_ref_samples is not None:
        img_ref_samples = list(explicit_ref_samples)
    elif n_ref_samples == -1:
        img_ref_samples = sorted(os.listdir(img_ref_folder))
    else:
        img_ref_samples = sorted(os.listdir(img_ref_folder))[seed * n_ref_samples:(seed + 1) * n_ref_samples]

    if n_ref_samples != -1 and len(img_ref_samples) < n_ref_samples:
        print(f"Warning: Not enough reference samples for {object_name}! Only {len(img_ref_samples)} available.")

    view_filter_stats = {"total_generated": 0, "total_kept": 0}

    grid_size1 = None
    with torch.inference_mode():
        start_time = time.time()
        for ref_index, img_ref_n in enumerate(tqdm(img_ref_samples, desc="Building memory bank (smart refs)", leave=False)):
            img_ref = f"{img_ref_folder}{img_ref_n}"
            image_ref = cv2.cvtColor(cv2.imread(img_ref, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

            if rotation:
                img_augmented = augment_image(image_ref)
                default_angles = [0, 45, 90, 135, 180, 225, 270, 315]
                view_labels = [f"angle_{a}" for a in default_angles[:len(img_augmented)]]
            else:
                img_augmented = [image_ref]
                view_labels = ["angle_0"]

            # --- Extract patch features ONCE per view (full, unmasked; masked
            # variant kept separately) so nothing is recomputed for the view
            # filter or the reference-preview visualization. ---
            per_view_full_features = []
            per_view_masked_features = []
            per_view_masks = []
            per_view_grid_sizes = []
            for view_image in img_augmented:
                view_tensor, grid_size1 = model.prepare_image(view_image)
                view_features_full = model.extract_features(view_tensor)
                view_mask = model.compute_background_mask(
                    view_features_full, grid_size1, threshold=10,
                    masking_type=(mask_ref_images and masking))
                per_view_full_features.append(view_features_full)
                per_view_masked_features.append(view_features_full[view_mask])
                per_view_masks.append(view_mask)
                per_view_grid_sizes.append(grid_size1)

            # --- Filter views: keep only sufficiently novel (coverage) and
            # sufficiently typical (not an artifact) views ---
            if enable_view_filter and len(img_augmented) > 1:
                original_features = per_view_masked_features[0]
                candidate_features = per_view_masked_features[1:]
                candidate_labels = view_labels[1:]

                kept_relative_indices, decisions = filter_augmented_views(
                    original_features, candidate_features,
                    min_coverage_gain=min_coverage_gain, min_typicality=min_typicality,
                    typicality_K=view_typicality_K, typicality_gamma=view_typicality_gamma,
                    tau=view_tau, always_keep_original=True, verbose=verbose_view_filter,
                    view_labels=candidate_labels)

                view_filter_stats["total_generated"] += len(img_augmented)
                view_filter_stats["total_kept"] += 1 + len(kept_relative_indices)

                kept_view_indices = [0] + [1 + i for i in kept_relative_indices]

                if verbose_view_filter:
                    print(f"  [{object_name}/{img_ref_n}] kept {len(kept_view_indices)}/{len(img_augmented)} views")
            else:
                kept_view_indices = list(range(len(img_augmented)))
                view_filter_stats["total_generated"] += len(img_augmented)
                view_filter_stats["total_kept"] += len(img_augmented)

            for i in kept_view_indices:
                features_ref.append(per_view_masked_features[i])
                if save_examples:
                    images_ref.append(img_augmented[i])
                    vis_image_background = model.get_embedding_visualization(
                        per_view_full_features[i], per_view_grid_sizes[i], per_view_masks[i])
                    masks_ref.append(per_view_masks[i])
                    vis_backgroud.append(vis_image_background)
                    view_owner_indices.append(ref_index)  # NEW: record which reference this view came from

        features_ref = np.concatenate(features_ref, axis=0).astype('float32')

        if faiss_on_cpu:
            knn_index = faiss.IndexFlatL2(features_ref.shape[1])
        else:
            res = faiss.StandardGpuResources()
            knn_index = faiss.GpuIndexFlatL2(res, features_ref.shape[1])

        if knn_metric == "L2_normalized":
            faiss.normalize_L2(features_ref)
        knn_index.add(features_ref)

        time_memorybank = time.time() - start_time

        if enable_view_filter and view_filter_stats["total_generated"] > 0:
            kept, total = view_filter_stats["total_kept"], view_filter_stats["total_generated"]
            print(f"  [view-filter] {object_name}: kept {kept}/{total} augmented views "
                  f"({100.0 * kept / total:.1f}%)")

        if save_examples and grid_size1 is not None:
            plots_dir_ = f"{plots_dir}/{object_name}/"
            plot_ref_images_jpg(images_ref, masks_ref, vis_backgroud, grid_size1, plots_dir_,
                                 view_owner_indices=view_owner_indices,
                                 title="Reference Images (Smart Selection)", img_names=img_ref_samples)

    inference_times = {}
    anomaly_scores = {}

    for type_anomaly in tqdm(type_anomalies, desc=f"processing test samples ({object_name})"):
        data_dir = f"{data_root}/{object_name}/test/{type_anomaly}"

        if save_patch_dists or save_tiffs:
            os.makedirs(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}", exist_ok=True)

        for idx, img_test_nr in tqdm(enumerate(sorted(os.listdir(data_dir))),
                                      desc=f"Evaluating '{type_anomaly}'", leave=False,
                                      total=len(os.listdir(data_dir))):
            start_time = time.time()
            image_test_path = f"{data_dir}/{img_test_nr}"

            image_test = cv2.cvtColor(cv2.imread(image_test_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            image_tensor2, grid_size2 = model.prepare_image(image_test)
            features2 = model.extract_features(image_tensor2)

            if masking:
                mask2 = model.compute_background_mask(features2, grid_size2, threshold=10, masking_type=masking)
            else:
                mask2 = np.ones(features2.shape[0], dtype=bool)

            features2 = features2[mask2]

            if knn_metric == "L2":
                distances, _ = knn_index.search(features2, k=knn_neighbors)
                if knn_neighbors > 1:
                    distances = distances.mean(axis=1)
                distances = np.sqrt(distances)
            elif knn_metric == "L2_normalized":
                faiss.normalize_L2(features2)
                distances, _ = knn_index.search(features2, k=knn_neighbors)
                if knn_neighbors > 1:
                    distances = distances.mean(axis=1)
                distances = distances / 2

            output_distances = np.zeros_like(mask2, dtype=float)
            output_distances[mask2] = distances.squeeze()
            d_masked = output_distances.reshape(grid_size2)

            torch.cuda.synchronize()
            inf_time = time.time() - start_time
            inference_times[f"{type_anomaly}/{img_test_nr}"] = inf_time
            anomaly_scores[f"{type_anomaly}/{img_test_nr}"] = mean_top1p(output_distances.flatten())

            img_test_nr_stem = img_test_nr.split(".")[0]
            if save_tiffs:
                anomaly_map = dists2map(d_masked, image_test.shape)
                tiff.imwrite(
                    f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{img_test_nr_stem}.tiff",
                    anomaly_map)
            if save_patch_dists:
                np.save(
                    f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{img_test_nr_stem}.npy",
                    d_masked)

    return anomaly_scores, time_memorybank, inference_times, img_ref_samples
