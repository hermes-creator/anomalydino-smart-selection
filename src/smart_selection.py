"""
smart_selection.py

Implements the greedy "Smart Normal-Reference Selection" algorithm for
AnomalyDINO: quality gate + patch-level typicality + leave-one-out marginal
patch coverage + tail-aware hard-normal gain (Eqs. 1-19 of the proposal
"Smart Normal Reference Selection for AnomalyDINO", Niyayi & Zeinabi, 2026).

Design goal: replace ONLY the reference-selection step of AnomalyDINO
(`sorted(os.listdir(train/good))[seed*k:(seed+1)*k]` in the original
`run_anomaly_detection`) with a principled, quality-gated, coverage-driven
greedy selector -- while reusing the exact same DINOv2 feature-extraction and
masking code path (`src/backbones.py`), so the selected references remain
100% drop-in compatible with the unmodified AnomalyDINO inference pipeline.

Key implementation notes / faithful-but-tractable choices
----------------------------------------------------------
1. Candidate pool U = all images in `<object>/train/good/` (the same pool the
   original method draws its "first k" slice from). All are treated as
   quality-gate-valid (Q(x)=1) by default; pass a custom `quality_gate`
   callable to `greedy_select` if you want to exclude specific files.

2. Selection uses NON-augmented (no rotation), (optionally) masked patches,
   exactly as specified in the proposal ("The default selector will use
   non-augmented patches").

3. cx(p) = sim(p, nearest patch of candidate x), for every pool patch p, is
   INDEPENDENT of the current selection S (it only depends on x's own
   patches). We therefore precompute it ONCE for all candidates via FAISS
   inner-product search (patches are L2-normalized, so inner product =
   cosine similarity). This collapses the cost of both the coverage term AND
   the typicality term (which reuses the same matrix) from O(N * k) or O(N^2)
   re-computations down to O(N) FAISS searches total.

4. c_S(p) = max_{q in M(S)} sim(p,q) is tracked incrementally: after picking
   x_t, c_S(p) <- max(c_S(p), cx_t(p)). Because sim(p,q) = exp(-d_cos(p,q)/tau)
   is invertible, the "current minimum cosine distance to the memory bank"
   needed for the tail-aware term is recovered in closed form as
   d_min(p) = -tau * ln(c_S(p)), with NO extra nearest-neighbor search.

5. H_beta(S) (the hardest-normal set for the tail term) is recomputed each
   iteration over the *currently unselected* candidates (matches the fuller
   proposal text: "the beta fraction of currently unselected normal images").

6. `max_candidates` / `max_patches_per_image` let you subsample the pool /
   patches per image for runtime control on large categories -- exact by
   default (both None), approximate but much faster if set.
"""

import os
import numpy as np
import cv2
import faiss
from tqdm import tqdm


def _load_image(path):
    return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def extract_pool_features(model, img_ref_folder, masking, mask_ref_images=True,
                           max_candidates=None, max_patches_per_image=None,
                           seed=0):
    """
    Extract non-augmented, (optionally) masked DINOv2 patch features for every
    image in the candidate pool U = train/good/*.

    Returns
    -------
    filenames    : list[str]                length N
    patches      : np.ndarray [P, D] float32  L2-normalized, all patches stacked
    owner        : np.ndarray [P] int32       owner[i] = index into `filenames`
    patch_ranges : list[(start, end)]         patch index range per candidate
    """
    filenames = sorted(os.listdir(img_ref_folder))
    if max_candidates is not None and len(filenames) > max_candidates:
        rng = np.random.RandomState(seed)
        filenames = sorted(rng.choice(filenames, size=max_candidates, replace=False).tolist())

    all_patches = []
    owner = []
    patch_ranges = []
    cursor = 0

    for idx, fname in enumerate(tqdm(filenames, desc="Extracting candidate pool features")):
        img = _load_image(os.path.join(img_ref_folder, fname))
        img_tensor, grid_size = model.prepare_image(img)
        feats = model.extract_features(img_tensor)  # [n_patches, D]

        mask = model.compute_background_mask(
            feats, grid_size, threshold=10,
            masking_type=(mask_ref_images and masking))
        feats = feats[mask].astype("float32")

        if max_patches_per_image is not None and feats.shape[0] > max_patches_per_image:
            rng = np.random.RandomState(seed + idx)
            sel = rng.choice(feats.shape[0], size=max_patches_per_image, replace=False)
            feats = feats[sel]

        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        feats = feats / norms

        all_patches.append(feats)
        owner.extend([idx] * feats.shape[0])
        patch_ranges.append((cursor, cursor + feats.shape[0]))
        cursor += feats.shape[0]

    patches = np.concatenate(all_patches, axis=0).astype("float32")
    owner = np.array(owner, dtype="int32")
    return filenames, patches, owner, patch_ranges


def compute_cx_matrix(patches, patch_ranges, tau=1.0, use_gpu=True):
    """
    For every candidate image i, compute cx_i(p) = sim(p, nearest patch in P_i)
    for EVERY pool patch p (reused for both the coverage term, Eq. 6/11-13,
    and the typicality term, Eqs. 7-10).

    Returns
    -------
    cx : np.ndarray [N, P] float32   cx[i, p] = sim(pool_patch_p, P_i)
    """
    N = len(patch_ranges)
    P, D = patches.shape
    cx = np.zeros((N, P), dtype="float32")

    res = faiss.StandardGpuResources() if use_gpu else None

    for i in tqdm(range(N), desc="Building per-candidate NN index (cx matrix)"):
        start, end = patch_ranges[i]
        xi = patches[start:end]
        if xi.shape[0] == 0:
            continue
        index = faiss.IndexFlatIP(D)
        if use_gpu:
            index = faiss.index_cpu_to_gpu(res, 0, index)
        index.add(xi)
        sims, _ = index.search(patches, 1)  # cosine similarity (unit-norm patches)
        s_cos = np.clip(sims[:, 0], -1.0, 1.0)
        dcos = 1.0 - s_cos
        cx[i] = np.exp(-dcos / tau)

    return cx


def compute_typicality(cx, patch_ranges, tau=1.0, K=5, gamma=0.1,
                        eps_inv=1e-6, eps_norm=1e-8):
    """
    Patch-based typicality g(x), Eqs. 7-10, reusing the cx matrix:

        d_forward(i, j) = mean_{p in P_i} [-tau * ln(cx[j, p])]
                        = mean_{p in P_i} min_{q in P_j} d_cos(p, q)   (Eq. 7)
    """
    N = len(patch_ranges)
    d_forward = np.zeros((N, N), dtype="float64")

    cx_safe = np.clip(cx, 1e-12, 1.0)
    neg_log_cx = -tau * np.log(cx_safe)  # [N, P], recovered min cosine distances

    for i in range(N):
        start, end = patch_ranges[i]
        if end == start:
            continue
        d_forward[i, :] = neg_log_cx[:, start:end].mean(axis=1)

    d_img = 0.5 * (d_forward + d_forward.T)  # Eq. 8
    np.fill_diagonal(d_img, np.inf)

    T = np.zeros(N)
    for i in range(N):
        k = min(K, N - 1)
        knn_idx = np.argsort(d_img[i])[:k]
        T[i] = 1.0 / (d_img[i, knn_idx].mean() + eps_inv)  # Eq. 9

    Tmin, Tmax = T.min(), T.max()
    g = (T - Tmin) / (Tmax - Tmin + eps_norm)
    g = np.clip(g, gamma, 1.0)  # Eq. 10
    return g


def _minmax_normalize(values, eps=1e-8):
    values = np.asarray(values, dtype="float64")
    vmin, vmax = values.min(), values.max()
    return (values - vmin) / (vmax - vmin + eps)  # Eq. 16


def _top1p_mean(values):
    """mean of the top 1% highest values (AnomalyDINO's own statistic q, Eq. 4)."""
    n = max(1, int(np.ceil(0.01 * len(values))))
    part = np.partition(values, -n)[-n:]
    return part.mean()


def greedy_select(filenames, patches, owner, patch_ranges, cx, g,
                   k, tau=1.0, alpha=1.0, lam=1.0, beta=20.0,
                   quality_gate=None, eps=1e-8, verbose=True):
    """
    Greedy reference selection (Eqs. 11-19).

    Returns
    -------
    list[str] : selected filenames, length k (or len(filenames) if smaller).
    """
    N = len(filenames)
    P = patches.shape[0]
    k = min(k, N)

    if quality_gate is None:
        Q = np.ones(N, dtype=bool)
    else:
        Q = np.array([quality_gate(f) for f in filenames], dtype=bool)

    w = g / (g.sum() + eps)  # normalized typicality weight w_u
    patch_counts = np.array([e - s for s, e in patch_ranges], dtype="float64")
    patch_counts[patch_counts == 0] = 1.0
    patch_weight_per_owner = w / patch_counts       # per-image scalar
    patch_weight = patch_weight_per_owner[owner]     # broadcast to per-patch weight

    cS = np.zeros(P, dtype="float32")  # c_S(p), c_empty(p) = 0
    selected = []
    remaining = set(np.where(Q)[0].tolist())

    for t in range(1, k + 1):
        cand_list = sorted(remaining)

        # ---- Marginal coverage gain, Delta_coverage(x|S), Eqs. 11-13 ----
        delta_c = np.maximum(0.0, cx[cand_list] - cS[None, :])   # [n_cand, P]
        weighted = delta_c * patch_weight[None, :]
        delta_cov = weighted.sum(axis=1)                          # [n_cand]

        if len(selected) == 0:
            # ---- First reference, Eq. 17 ----
            cov_tilde = _minmax_normalize(delta_cov)
            scores = g[cand_list] ** alpha * cov_tilde
        else:
            # ---- Tail-aware gain, Delta_tail(x|S), Eqs. 14-15 ----
            dmin_p = -tau * np.log(np.clip(cS, 1e-12, 1.0))

            A_S = {}
            for u in cand_list:
                s, e = patch_ranges[u]
                A_S[u] = _top1p_mean(dmin_p[s:e])

            beta_count = max(1, int(np.ceil(beta / 100.0 * len(cand_list))))
            H_beta = sorted(A_S, key=A_S.get, reverse=True)[:beta_count]

            delta_tail = np.zeros(len(cand_list))
            for ci, x_idx in enumerate(cand_list):
                cx_row = cx[x_idx]
                cS_new = np.maximum(cS, cx_row)
                dmin_new = -tau * np.log(np.clip(cS_new, 1e-12, 1.0))
                gains = []
                for u in H_beta:
                    if u == x_idx:
                        continue
                    s, e = patch_ranges[u]
                    A_new = _top1p_mean(dmin_new[s:e])
                    gains.append(A_S[u] - A_new)
                delta_tail[ci] = np.mean(gains) if gains else 0.0

            cov_tilde = _minmax_normalize(delta_cov)
            tail_tilde = _minmax_normalize(delta_tail)
            scores = g[cand_list] ** alpha * (cov_tilde + lam * tail_tilde)

        best_i = int(np.argmax(scores))
        best_idx = cand_list[best_i]
        selected.append(filenames[best_idx])
        remaining.discard(best_idx)
        cS = np.maximum(cS, cx[best_idx])

        if verbose:
            print(f"  [smart-select] step {t}/{k}: picked '{filenames[best_idx]}' "
                  f"(score={scores[best_i]:.4f})")

    return selected


def select_smart_references(model, img_ref_folder, k, masking, mask_ref_images=True,
                             tau=1.0, K=5, gamma=0.1, alpha=1.0, lam=1.0, beta=20.0,
                             max_candidates=None, max_patches_per_image=None,
                             use_gpu=True, seed=0, verbose=True):
    """
    End-to-end convenience wrapper: extract candidate-pool features, build the
    cx matrix, compute typicality, and run greedy selection.

    Returns the list of selected filenames (length k), ready to pass into
    `run_anomaly_detection_smart(..., explicit_ref_samples=selected)`.
    """
    filenames, patches, owner, patch_ranges = extract_pool_features(
        model, img_ref_folder, masking, mask_ref_images,
        max_candidates=max_candidates, max_patches_per_image=max_patches_per_image,
        seed=seed)

    if len(filenames) <= k:
        if verbose:
            print(f"  [smart-select] pool size ({len(filenames)}) <= k ({k}); using entire pool.")
        return filenames

    cx = compute_cx_matrix(patches, patch_ranges, tau=tau, use_gpu=use_gpu)
    g = compute_typicality(cx, patch_ranges, tau=tau, K=K, gamma=gamma)
    selected = greedy_select(filenames, patches, owner, patch_ranges, cx, g,
                              k=k, tau=tau, alpha=alpha, lam=lam, beta=beta, verbose=verbose)
    return selected
