"""
view_filtering.py

Filters an object's augmented reference views using the SAME two building
blocks already used for reference SELECTION in smart_selection.py, instead
of ad hoc pairwise distances:

  - Typicality (Eq. 7-10 style): a view's typicality is computed against its
    SIBLING views -- the other augmented views generated from the SAME
    reference image (including the original, unaugmented one). A view whose
    patches don't resemble its siblings well (e.g. a 45-degree rotation of a
    periodic 'grid' pattern whose interpolation/merging artifacts make its
    features drift) gets a LOW typicality score and is rejected.

  - Coverage gain (Eq. 11-13 style): a view's marginal coverage gain is
    computed against the views ALREADY accepted into the memory bank for
    this reference. A view whose patches are already well matched by
    accepted patches (i.e. it adds nothing new) gets a LOW coverage gain and
    is rejected as redundant.

A candidate view is admitted only if it passes BOTH checks:

    typicality(view)    >= min_typicality
    coverage_gain(view) >= min_coverage_gain

This directly reuses the mathematical machinery from the proposal instead of
introducing a separate, unrelated notion of "distance" just for view
filtering.

IMPORTANT: this file must be paired with the matching detection_smart.py
(the one whose run_anomaly_detection_smart signature includes
enable_view_filter, min_coverage_gain, min_typicality, view_typicality_K,
view_typicality_gamma, view_tau, verbose_view_filter).
"""

import numpy as np


def _normalize_patches(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (features / norms).astype("float32")


def _directed_patch_distance(features_a, features_b):
    """mean_{p in a} min_{q in b} (1 - cos_sim(p,q))  -- Eq. 7 building block."""
    a = _normalize_patches(features_a)
    b = _normalize_patches(features_b)
    sim = a @ b.T
    return float((1.0 - sim.max(axis=1)).mean())


def symmetric_patch_distance(features_a, features_b):
    """d_img(a,b) = 0.5 * (d_forward(a,b) + d_forward(b,a))  -- Eq. 8."""
    return 0.5 * (_directed_patch_distance(features_a, features_b)
                  + _directed_patch_distance(features_b, features_a))


def compute_view_typicality(all_view_features, K=3, gamma=0.1,
                            eps_inv=1e-6, eps_norm=1e-8):
    """
    Typicality of each view relative to its SIBLING views (the other
    augmented views generated from the SAME reference image), following the
    same KNN-based construction as smart_selection.compute_typicality
    (Eq. 7-10), applied at the "views of one image" scale instead of
    "images of one candidate pool" scale.

    Parameters
    ----------
    all_view_features : list[np.ndarray]
        Patch features for EVERY generated view of one reference image,
        including the original (angle=0) view.
    K : int
        Number of nearest sibling views averaged over (Eq. 9's KNN_K).

    Returns
    -------
    np.ndarray [n_views] : typicality score in [gamma, 1] for each view,
    in the same order as `all_view_features`.
    """
    n = len(all_view_features)
    if n <= 1:
        return np.ones(n)

    d_img = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                d_img[i, j] = np.inf
            else:
                d_img[i, j] = symmetric_patch_distance(all_view_features[i], all_view_features[j])

    T = np.zeros(n)
    for i in range(n):
        k = min(K, n - 1)
        nearest = np.argsort(d_img[i])[:k]
        T[i] = 1.0 / (d_img[i, nearest].mean() + eps_inv)

    T_min, T_max = T.min(), T.max()
    g = (T - T_min) / (T_max - T_min + eps_norm)
    return np.clip(g, gamma, 1.0)


def compute_view_coverage_gain(candidate_features, accepted_features_list, tau=1.0):
    """
    Marginal coverage gain of `candidate_features` given the patches already
    accepted for this reference (Eq. 11-13 building block, collapsed to a
    single image-level score):

        sim(p,q)      = exp(-d_cos(p,q) / tau)                      (Eq. 6)
        coverage_gain = mean_{p in candidate} max(0, 1 - max_{q in accepted} sim(p,q))

    A candidate whose patches are ALREADY well matched by accepted patches
    (high sim(p,q) for most p) gets a LOW coverage gain (it is redundant).
    A candidate with patches unlike anything accepted so far gets a HIGH
    coverage gain (it adds genuinely new coverage to the memory bank).
    """
    if not accepted_features_list:
        return 1.0  # nothing accepted yet for this reference -> maximal gain by definition

    candidate = _normalize_patches(candidate_features)
    accepted_all = _normalize_patches(np.concatenate(accepted_features_list, axis=0))

    sim_cos = candidate @ accepted_all.T
    max_sim_per_patch = sim_cos.max(axis=1)
    d_cos = 1.0 - max_sim_per_patch
    sim_score = np.exp(-d_cos / tau)  # Eq. 6
    coverage_gain = float(np.maximum(0.0, 1.0 - sim_score).mean())
    return coverage_gain


def filter_augmented_views(original_features, view_features_list,
                           min_coverage_gain=0.05, min_typicality=0.15,
                           typicality_K=3, typicality_gamma=0.1, tau=1.0,
                           always_keep_original=True, verbose=False,
                           view_labels=None):
    """
    Decide which augmented views of ONE reference image to admit into the
    memory bank, requiring BOTH sufficient coverage gain AND sufficient
    typicality.

    Parameters
    ----------
    original_features : np.ndarray [n_patches, dim]
        Patch features of the reference's own unaugmented (angle=0) view.
    view_features_list : list[np.ndarray]
        Patch features for each CANDIDATE augmented view (should NOT include
        the original view itself -- it is always implicitly accepted first
        if `always_keep_original=True`).
    min_coverage_gain : float
        Minimum required coverage_gain (Eq. 11-13 style) for a view to be
        kept -- rejects views too redundant with what is already accepted.
    min_typicality : float
        Minimum required typicality score (Eq. 7-10 style, computed against
        ALL generated views of this same reference, original included) for a
        view to be kept -- rejects views that look like outliers/artifacts
        relative to their siblings.
    typicality_K, typicality_gamma, tau :
        Passed through to compute_view_typicality / compute_view_coverage_gain.
    always_keep_original : bool
        If True, the original view is unconditionally the first accepted
        member of the memory bank for this reference before any candidate is
        evaluated.
    verbose : bool
        Print accept/reject decisions with their scores.
    view_labels : list[str] or None
        Optional human-readable labels (e.g. angle values) for logging.

    Returns
    -------
    kept_indices : list[int]
        Indices into `view_features_list` that were accepted.
    decisions : list[dict]
        Per-candidate decision details (index, label, coverage_gain,
        typicality, kept, reason).
    """
    all_views_for_typicality = [original_features] + list(view_features_list)
    typicality_scores = compute_view_typicality(
        all_views_for_typicality, K=typicality_K, gamma=typicality_gamma)
    candidate_typicality = typicality_scores[1:]  # index 0 is the original

    accepted_feature_sets = [original_features] if always_keep_original else []
    kept_indices = []
    decisions = []

    if view_labels is None:
        view_labels = [str(i) for i in range(len(view_features_list))]

    for i, candidate_features in enumerate(view_features_list):
        coverage_gain = compute_view_coverage_gain(candidate_features, accepted_feature_sets, tau=tau)
        typicality = float(candidate_typicality[i])

        too_redundant = coverage_gain < min_coverage_gain
        too_atypical = typicality < min_typicality

        if too_atypical:
            reason = f"too atypical (typicality {typicality:.4f} < {min_typicality:.4f})"
            keep = False
        elif too_redundant:
            reason = f"too redundant (coverage_gain {coverage_gain:.4f} < {min_coverage_gain:.4f})"
            keep = False
        else:
            reason = "accepted"
            keep = True

        if keep:
            kept_indices.append(i)
            accepted_feature_sets.append(candidate_features)

        decisions.append({
            "index": i, "label": view_labels[i],
            "coverage_gain": coverage_gain, "typicality": typicality,
            "kept": keep, "reason": reason,
        })

        if verbose:
            status = "KEEP" if keep else "REJECT"
            print(f"    [view-filter] view '{view_labels[i]}': coverage_gain={coverage_gain:.4f}, "
                  f"typicality={typicality:.4f} -> {status} ({reason})")

    return kept_indices, decisions
