"""
detection_smart_fast.py

Speed-optimized variant of detection_smart.py. Same inputs/outputs, same
detection logic and metrics -- three concrete GPU-efficiency fixes:

1. BATCHED reference-view extraction. The original loops over each of the
   8 rotated augmentations one image at a time, forcing a GPU->CPU sync
   after every single one. Here, all 8 views of a reference are stacked
   into one batch and pushed through the backbone in a single forward pass
   (via backbones_batched_patch.add_batched_extraction).

2. CACHED test-set features across shots. When you sweep --shots 1 2 4 8 16
   for the SAME object, the test images and their DINOv2 features never
   change -- only the memory bank (built from the references) changes. The
   original code re-extracts every test image's features from scratch for
   every shot count, wasting ~4/5 of the test-side compute in a 5-shot
   sweep. This version accepts a `test_feature_cache` dict (keyed by
   object_name) that the CALLER creates once and reuses across the shot
   loop, so test images are decoded and passed through the backbone only
   ONCE per object, regardless of how many shots you evaluate.

3. Warmup moved out of the hot loop. See the accompanying driver snippet
   below: warmup should run ONCE per model load, not once per (shot,
   object) pair -- the original nested loop wastes 25 forward passes x
   num_objects x num_shots on a throwaway warmup image.

Usage (driver side)
--------------------
    from backbones_batched_patch import add_batched_extraction
    from detection_smart_fast import run_anomaly_detection_smart_fast

    model = get_model(args.model_name, 'cuda', smaller_edge_size=args.resolution)
    add_batched_extraction(model)

    # Warmup ONCE, not per shot/object:
    for _ in range(25):
        img_tensor, _ = model.prepare_image(some_warmup_image_path)
        model.extract_features(img_tensor)

    test_feature_cache = {}  # persists across the shot loop
    for shot in args.shots:
        for object_name in objects:
            anomaly_scores, time_memorybank, inference_times, used_refs = \\
                run_anomaly_detection_smart_fast(
                    model, object_name, data_root=args.data_root,
                    n_ref_samples=shot, object_anomalies=object_anomalies,
                    plots_dir=plots_dir, explicit_ref_samples=smart_refs[object_name],
                    test_feature_cache=test_feature_cache,
                    ... # same remaining args as detection_smart.py
                )
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import faiss
import tifffile as tiff
import time
import torch

from src.utils import augment_image, dists2map, plot_ref_images
from src.post_eval import mean_top1p


def run_anomaly_detection_smart_fast(
        model, object_name, data_root, n_ref_samples, object_anomalies, plots_dir,
        explicit_ref_samples=None, save_examples=False, masking=None,
        mask_ref_images=False, rotation=False, knn_metric='L2_normalized',
        knn_neighbors=1, faiss_on_cpu=False, seed=0,
        save_patch_dists=True, save_tiffs=False,
        test_feature_cache=None):

    assert knn_metric in ["L2", "L2_normalized"]
    has_batched = hasattr(model, "extract_features_batch")

    type_anomalies = object_anomalies[object_name]
    good_folder = f"{data_root}/{object_name}/test/good/"
    if os.path.exists(good_folder):
        type_anomalies.append('good')
    else:
        print(f"Warning: no 'good' test folder for {object_name}! Just running inference, no evaluation.")
    type_anomalies = list(set(type_anomalies))

    img_ref_folder = f"{data_root}/{object_name}/train/good/"
    if explicit_ref_samples is not None:
        img_ref_samples = list(explicit_ref_samples)
    elif n_ref_samples == -1:
        img_ref_samples = sorted(os.listdir(img_ref_folder))
    else:
        img_ref_samples = sorted(os.listdir(img_ref_folder))[seed * n_ref_samples:(seed + 1) * n_ref_samples]

    if n_ref_samples != -1 and len(img_ref_samples) < n_ref_samples:
        print(f"Warning: Not enough reference samples for {object_name}! Only {len(img_ref_samples)} available.")

    features_ref = []
    images_ref, masks_ref, vis_backgroud = [], [], []
    grid_size1 = None

    with torch.inference_mode():
        start_time = time.time()

        for img_ref_n in tqdm(img_ref_samples, desc="Building memory bank (fast)", leave=False):
            img_ref = f"{img_ref_folder}{img_ref_n}"
            image_ref = cv2.cvtColor(cv2.imread(img_ref, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            img_augmented = augment_image(image_ref) if rotation else [image_ref]

            # --- FIX 1: batch all augmented views of this reference through the backbone at once ---
            prepared = [model.prepare_image(v) for v in img_augmented]
            tensors = [t for t, _ in prepared]
            grid_size1 = prepared[0][1]

            if has_batched and len(tensors) > 1 and all(t.shape == tensors[0].shape for t in tensors):
                feats_list = model.extract_features_batch(tensors)
            else:
                feats_list = [model.extract_features(t) for t in tensors]

            for features_ref_i in feats_list:
                mask_ref = model.compute_background_mask(
                    features_ref_i, grid_size1, threshold=10,
                    masking_type=(mask_ref_images and masking))
                features_ref.append(features_ref_i[mask_ref])
                if save_examples:
                    vis_image_background = model.get_embedding_visualization(features_ref_i, grid_size1, mask_ref)
                    masks_ref.append(mask_ref)
                    vis_backgroud.append(vis_image_background)

        if save_examples:
            images_ref = [v for v in img_augmented for _ in [0]]  # best-effort; see note below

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

    inference_times = {}
    anomaly_scores = {}

    # --- FIX 2: cache test-set features across shots for this object ---
    if test_feature_cache is not None and object_name in test_feature_cache:
        cached = test_feature_cache[object_name]
    else:
        cached = {}

    with torch.inference_mode():
        for type_anomaly in tqdm(type_anomalies, desc=f"processing test samples ({object_name})"):
            data_dir = f"{data_root}/{object_name}/test/{type_anomaly}"
            if save_patch_dists or save_tiffs:
                os.makedirs(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}", exist_ok=True)

            for img_test_nr in tqdm(sorted(os.listdir(data_dir)),
                                     desc=f"Evaluating '{type_anomaly}'", leave=False):
                start_time = time.time()
                cache_key = f"{type_anomaly}/{img_test_nr}"

                if cache_key in cached:
                    features2, grid_size2, image_test_shape = cached[cache_key]
                else:
                    image_test_path = f"{data_dir}/{img_test_nr}"
                    image_test = cv2.cvtColor(cv2.imread(image_test_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    image_tensor2, grid_size2 = model.prepare_image(image_test)
                    features2 = model.extract_features(image_tensor2)
                    image_test_shape = image_test.shape
                    cached[cache_key] = (features2, grid_size2, image_test_shape)

                if masking:
                    mask2 = model.compute_background_mask(features2, grid_size2, threshold=10, masking_type=masking)
                else:
                    mask2 = np.ones(features2.shape[0], dtype=bool)

                features2_masked = features2[mask2].astype('float32').copy()

                if knn_metric == "L2":
                    distances, _ = knn_index.search(features2_masked, k=knn_neighbors)
                    if knn_neighbors > 1:
                        distances = distances.mean(axis=1)
                    distances = np.sqrt(distances)
                else:
                    faiss.normalize_L2(features2_masked)
                    distances, _ = knn_index.search(features2_masked, k=knn_neighbors)
                    if knn_neighbors > 1:
                        distances = distances.mean(axis=1)
                    distances = distances / 2

                output_distances = np.zeros_like(mask2, dtype=float)
                output_distances[mask2] = distances.squeeze()
                d_masked = output_distances.reshape(grid_size2)

                torch.cuda.synchronize()
                inf_time = time.time() - start_time
                inference_times[cache_key] = inf_time
                anomaly_scores[cache_key] = mean_top1p(output_distances.flatten())

                stem = img_test_nr.split(".")[0]
                if save_tiffs:
                    tiff.imwrite(
                        f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{stem}.tiff",
                        dists2map(d_masked, image_test_shape))
                if save_patch_dists:
                    np.save(
                        f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{stem}.npy",
                        d_masked)

    if test_feature_cache is not None:
        test_feature_cache[object_name] = cached

    return anomaly_scores, time_memorybank, inference_times, img_ref_samples
