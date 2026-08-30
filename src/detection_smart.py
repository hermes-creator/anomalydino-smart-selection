"""
detection_smart.py

Drop-in variant of `src/detection.py::run_anomaly_detection` that accepts an
explicit, pre-selected list of reference filenames (`explicit_ref_samples`)
instead of the original's deterministic sorted-slice selection:

    img_ref_samples = sorted(os.listdir(img_ref_folder))[seed*n : (seed+1)*n]

Every other part of the pipeline -- DINOv2 feature extraction, rotation
augmentation, background masking, FAISS memory-bank construction, kNN
scoring, and anomaly-map saving -- is UNCHANGED and copied verbatim from the
original `run_anomaly_detection`, so results are directly comparable to the
paper's numbers: only the choice of WHICH images populate the memory bank
differs.

(Note: the original file also saves a 4-panel per-sample debug plot,
`example_<type>_<idx>.png`. That block is omitted here for brevity; copy it
back in from `src/detection.py` if you rely on those plots.)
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
        save_tiffs=False):
    """
    Same signature/behavior as `run_anomaly_detection`, plus:

    - explicit_ref_samples: list[str] or None.
        If given, these filenames (relative to `<object>/train/good/`) are
        used verbatim as the memory-bank references, bypassing the
        seed*n:(seed+1)*n slice. This is where the smart-selected references
        from `smart_selection.select_smart_references` get plugged in.

    Returns
    -------
    anomaly_scores, time_memorybank, inference_times, img_ref_samples
        (the 4th return value -- the actual reference filenames used -- is
        new, so you can log/verify exactly which images were selected.)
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

    img_ref_folder = f"{data_root}/{object_name}/train/good/"

    if explicit_ref_samples is not None:
        img_ref_samples = list(explicit_ref_samples)
    elif n_ref_samples == -1:
        img_ref_samples = sorted(os.listdir(img_ref_folder))
    else:
        img_ref_samples = sorted(os.listdir(img_ref_folder))[seed * n_ref_samples:(seed + 1) * n_ref_samples]

    if n_ref_samples != -1 and len(img_ref_samples) < n_ref_samples:
        print(f"Warning: Not enough reference samples for {object_name}! Only {len(img_ref_samples)} available.")

    grid_size1 = None
    with torch.inference_mode():
        start_time = time.time()
        for img_ref_n in tqdm(img_ref_samples, desc="Building memory bank (smart refs)", leave=False):
            img_ref = f"{img_ref_folder}{img_ref_n}"
            image_ref = cv2.cvtColor(cv2.imread(img_ref, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

            if rotation:
                img_augmented = augment_image(image_ref)
            else:
                img_augmented = [image_ref]

            for i in range(len(img_augmented)):
                image_ref_i = img_augmented[i]
                image_ref_tensor, grid_size1 = model.prepare_image(image_ref_i)
                features_ref_i = model.extract_features(image_ref_tensor)

                mask_ref = model.compute_background_mask(
                    features_ref_i, grid_size1, threshold=10,
                    masking_type=(mask_ref_images and masking))
                features_ref.append(features_ref_i[mask_ref])
                if save_examples:
                    images_ref.append(image_ref_i)
                    vis_image_background = model.get_embedding_visualization(features_ref_i, grid_size1, mask_ref)
                    masks_ref.append(mask_ref)
                    vis_backgroud.append(vis_image_background)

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

        if save_examples and grid_size1 is not None:
            plots_dir_ = f"{plots_dir}/{object_name}/"
            plot_ref_images(images_ref, masks_ref, vis_backgroud, grid_size1, plots_dir_,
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
            d_masked = output_distances.reshape(grid_size2)  # noqa: F841 (kept for parity/debugging)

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
