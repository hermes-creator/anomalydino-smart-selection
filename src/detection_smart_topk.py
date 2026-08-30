"""
detection_smart_topk.py

Same as detection_smart.py, except view selection uses select_topk_views
(view_filtering_topk.py) instead of the threshold-based filter_augmented_views.
This fixes the number of kept views per reference to exactly `view_top_k`
(or all candidates if fewer exist), regardless of `view_filter_mode` --
so a controlled ablation can isolate whether performance differences come
from WHICH views are picked, not how many end up in the memory bank.

view_filter_mode:
  "none"        -- control condition: keep the first `view_top_k` candidates
                   in angle order, no quality-based selection at all.
  "coverage"    -- greedy marginal-coverage-gain selection only.
  "typicality"  -- static typicality ranking only.
  "both"        -- greedy selection weighted by typicality * coverage gain.
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import faiss
import tifffile as tiff
import time
import torch

from src.utils import augment_image, dists2map
from src.post_eval import mean_top1p
from src.view_filtering_topk import select_topk_views


def run_anomaly_detection_smart_topk(
        model, object_name, data_root, n_ref_samples, object_anomalies, plots_dir,
        explicit_ref_samples, view_filter_mode, view_top_k,
        masking=None, mask_ref_images=False, rotation=False,
        knn_metric='L2_normalized', knn_neighbors=1, faiss_on_cpu=False, seed=0,
        save_patch_dists=True, save_tiffs=False,
        typicality_K=3, typicality_gamma=0.1, view_tau=1.0, verbose=False):

    assert knn_metric in ["L2", "L2_normalized"]
    assert view_filter_mode in ("none", "coverage", "typicality", "both")

    type_anomalies = object_anomalies[object_name]
    good_folder = f"{data_root}/{object_name}/test/good/"
    if os.path.exists(good_folder):
        type_anomalies.append('good')
    type_anomalies = list(set(type_anomalies))

    features_ref = []
    img_ref_folder = f"{data_root}/{object_name}/train/good/"
    img_ref_samples = list(explicit_ref_samples)

    kept_total, generated_total = 0, 0

    with torch.inference_mode():
        start_time = time.time()
        for img_ref_n in tqdm(img_ref_samples, desc=f"Memory bank ({object_name}, mode={view_filter_mode})", leave=False):
            img_ref = f"{img_ref_folder}{img_ref_n}"
            image_ref = cv2.cvtColor(cv2.imread(img_ref, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

            if rotation:
                img_augmented = augment_image(image_ref)
                default_angles = [0, 45, 90, 135, 180, 225, 270, 315]
                view_labels = [f"angle_{a}" for a in default_angles[:len(img_augmented)]]
            else:
                img_augmented = [image_ref]
                view_labels = ["angle_0"]

            per_view_masked_features = []
            for view_image in img_augmented:
                view_tensor, grid_size1 = model.prepare_image(view_image)
                view_features_full = model.extract_features(view_tensor)
                view_mask = model.compute_background_mask(
                    view_features_full, grid_size1, threshold=10,
                    masking_type=(mask_ref_images and masking))
                per_view_masked_features.append(view_features_full[view_mask])

            if len(img_augmented) > 1:
                original_features = per_view_masked_features[0]
                candidate_features = per_view_masked_features[1:]
                candidate_labels = view_labels[1:]

                selected_relative, _ = select_topk_views(
                    original_features, candidate_features, top_k=view_top_k,
                    mode=view_filter_mode, typicality_K=typicality_K,
                    typicality_gamma=typicality_gamma, tau=view_tau,
                    view_labels=candidate_labels, verbose=verbose)

                kept_view_indices = [0] + [1 + i for i in selected_relative]
                generated_total += len(img_augmented)
                kept_total += len(kept_view_indices)
            else:
                kept_view_indices = [0]
                generated_total += 1
                kept_total += 1

            for i in kept_view_indices:
                features_ref.append(per_view_masked_features[i])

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
        print(f"  [topk-filter mode={view_filter_mode}] {object_name}: kept {kept_total}/{generated_total} "
              f"views ({100.0*kept_total/max(generated_total,1):.1f}%), memory bank size={features_ref.shape[0]} patches")

    inference_times, anomaly_scores = {}, {}

    for type_anomaly in tqdm(type_anomalies, desc=f"Eval ({object_name})", leave=False):
        data_dir = f"{data_root}/{object_name}/test/{type_anomaly}"
        if save_patch_dists or save_tiffs:
            os.makedirs(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}", exist_ok=True)

        for img_test_nr in sorted(os.listdir(data_dir)):
            start_time = time.time()
            image_test = cv2.cvtColor(cv2.imread(f"{data_dir}/{img_test_nr}", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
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
            else:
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
            key = f"{type_anomaly}/{img_test_nr}"
            inference_times[key] = inf_time
            anomaly_scores[key] = mean_top1p(output_distances.flatten())

            stem = img_test_nr.split(".")[0]
            if save_tiffs:
                tiff.imwrite(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{stem}.tiff",
                             dists2map(d_masked, image_test.shape))
            if save_patch_dists:
                np.save(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{stem}.npy", d_masked)

    return anomaly_scores, time_memorybank, inference_times
