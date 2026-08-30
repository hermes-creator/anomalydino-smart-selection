"""
backbones_batched_patch.py

Adds a BATCHED feature-extraction method to DINOv2Wrapper, without touching
or breaking the existing single-image extract_features() API used
everywhere else in the codebase (detection.py, smart_selection.py, etc.).

WHY THIS MATTERS FOR SPEED
---------------------------
The original extract_features() does:
    image_batch = image_tensor.unsqueeze(0).to(self.device)   # batch size 1
    tokens = self.model.get_intermediate_layers(image_batch)[0].squeeze()
    return tokens.cpu().numpy()                                # GPU->CPU sync

Called once per image, this means the GPU processes ONE image per forward
pass (severely under-utilizing a modern GPU's parallel throughput) AND
forces a blocking GPU->CPU synchronization after every single image. For a
reference image with 8 rotation views, or a test set with hundreds of
images, this turns into hundreds of tiny serialized GPU calls instead of a
few large, efficient ones.

HOW TO USE
----------
Import `extract_features_batch` and monkey-patch it onto your existing
model instance (no need to modify backbones.py itself):

    from backbones_batched_patch import add_batched_extraction
    model = get_model(args.model_name, 'cuda', smaller_edge_size=args.resolution)
    add_batched_extraction(model)

    # then, wherever you have a list of image tensors of the SAME shape
    # (same H, W after prepare_image's cropping):
    features_list = model.extract_features_batch(list_of_image_tensors)
    # features_list[i] is the same np.ndarray shape/dtype extract_features()
    # would have returned for image i -- drop-in equivalent, just batched.
"""

import torch
import numpy as np


def add_batched_extraction(model, batch_size=16):
    """
    Attaches `extract_features_batch` to a DINOv2Wrapper instance.
    `batch_size` caps how many images go through the backbone in one
    forward pass (tune down if you hit GPU OOM at your resolution).
    """
    if not hasattr(model, "model") or not hasattr(model.model, "get_intermediate_layers"):
        raise ValueError("add_batched_extraction currently only supports DINOv2Wrapper instances "
                          "(model.model must expose get_intermediate_layers).")

    def extract_features_batch(self, image_tensors):
        """
        image_tensors: list[torch.Tensor], each of shape (C, H, W), ALL THE
        SAME (H, W) -- e.g. all outputs of prepare_image() for images of the
        same crop size. Returns: list[np.ndarray], one per input image, each
        identical in shape/dtype to what extract_features() would return.
        """
        results = []
        with torch.inference_mode():
            for start in range(0, len(image_tensors), batch_size):
                chunk = image_tensors[start:start + batch_size]
                stacked = torch.stack(chunk, dim=0)  # (B, C, H, W)
                if self.half_precision:
                    stacked = stacked.half()
                stacked = stacked.to(self.device, non_blocking=True)

                tokens = self.model.get_intermediate_layers(stacked)[0]  # (B, N, D)
                tokens = tokens.cpu().numpy()  # single sync for the whole chunk, not per-image

                for i in range(tokens.shape[0]):
                    results.append(tokens[i])
        return results

    model.extract_features_batch = extract_features_batch.__get__(model)
    return model
