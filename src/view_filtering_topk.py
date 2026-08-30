"""
view_filtering_topk.py

Controlled ablation variant of view_filtering.py.

PROBLEM WITH THE ORIGINAL FILTER: `filter_augmented_views` uses hard
thresholds (`min_typicality`, `min_coverage_gain`), so the NUMBER of views
kept per reference varies uncontrollably (you saw 5/8, 6/8, 7/8, 8/8 in the
same run). That means any AUROC delta you measure is confounded: you can't
tell whether it came from picking BETTER views, or simply from having
MORE/FEWER views in the memory bank (you already found evidence that more
views helps screw).

FIX: instead of thresholding, RANK candidate views by a score and always
keep exactly top_k of them (plus the original view), for every condition.
This holds memory-bank size constant across:

  - "none"        : no ranking, keep the first `top_k` candidates in
                    generation order (angle order) -- the true control
                    condition, isolating the effect of bank SIZE alone.
  - "coverage"     : greedy submodular-style selection -- at each step,
                    pick the remaining candidate with the highest marginal
                    coverage gain (Eq. 11-13) against the views already
                    accepted so far (original + previously picked).
  - "typicality"   : rank all candidates ONCE by static typicality (Eq. 7-10,
                    computed against ALL sibling views up front) and keep
                    the top_k highest-typicality candidates.
  - "both"         : greedy selection identical in structure to "coverage",
                    but the per-step score is typicality_i * coverage_gain_i
                    (both re-usable Eq. 7-13 building blocks), so a view
                    must be BOTH typical and non-redundant to be picked early.

All four modes return exactly `min(top_k, n_candidates)` selected views, so
bank size is identical across modes for a fixed top_k -- any metric
difference must come from WHICH views were chosen, not how many.
"""

import numpy as np
from .view_filtering import (
    compute_view_typicality,
    compute_view_coverage_gain,
    _normalize_patches,
)


def _greedy_select(candidate_features, accepted_features_list, top_k,
                    typicality_weights=None, tau=1.0):
    """
    Shared greedy loop for 'coverage' and 'both' modes.

    At each of `top_k` rounds, scores every not-yet-selected candidate by
    its marginal coverage gain against the CURRENT accepted set (which
    grows every round -- this is what makes it a proper greedy submodular
    selection, not a static ranking). If `typicality_weights` is given,
    the per-round score is typicality_i * coverage_gain_i instead of
    coverage_gain_i alone.
    """
    n = len(candidate_features)
    remaining = list(range(n))
    selected = []
    accepted = list(accepted_features_list)

    for _ in range(min(top_k, n)):
        best_idx, best_score = None, -np.inf
        for idx in remaining:
            gain = compute_view_coverage_gain(candidate_features[idx], accepted, tau=tau)
            score = gain * typicality_weights[idx] if typicality_weights is not None else gain
            if score > best_score:
                best_score, best_idx = score, idx
        selected.append(best_idx)
        accepted.append(candidate_features[best_idx])
        remaining.remove(best_idx)

    return selected


def select_topk_views(original_features, candidate_features, top_k, mode,
                       typicality_K=3, typicality_gamma=0.1, tau=1.0,
                       view_labels=None, verbose=False):
    """
    Select exactly `min(top_k, len(candidate_features))` candidate views
    under one of four controlled modes, so bank size is fixed across modes.

    Parameters
    ----------
    original_features : np.ndarray [n_patches, dim]
        The reference's own unaugmented view (always implicitly accepted
        first, exactly as in the threshold-based filter).
    candidate_features : list[np.ndarray]
        Patch features of each candidate augmented view (NOT including the
        original).
    top_k : int
        Fixed number of candidates to keep, identical across all modes for
        a controlled comparison.
    mode : str
        One of 'none', 'coverage', 'typicality', 'both'.

    Returns
    -------
    selected_indices : list[int]
        Indices into `candidate_features`, length == min(top_k, n_candidates).
    scores : dict
        Per-candidate diagnostic scores (typicality, and for greedy modes,
        the order/step at which each was picked) for logging/inspection.
    """
    n = len(candidate_features)
    if view_labels is None:
        view_labels = [str(i) for i in range(n)]

    all_views_for_typicality = [original_features] + list(candidate_features)
    typicality_scores = compute_view_typicality(
        all_views_for_typicality, K=typicality_K, gamma=typicality_gamma)
    candidate_typicality = typicality_scores[1:]

    if mode == "none":
        selected = list(range(min(top_k, n)))

    elif mode == "typicality":
        order = np.argsort(-candidate_typicality)
        selected = list(order[:min(top_k, n)])

    elif mode == "coverage":
        selected = _greedy_select(candidate_features, [original_features], top_k, tau=tau)

    elif mode == "both":
        selected = _greedy_select(candidate_features, [original_features], top_k,
                                   typicality_weights=candidate_typicality, tau=tau)

    else:
        raise ValueError(f"Unknown mode '{mode}'. Expected one of: none, coverage, typicality, both.")

    if verbose:
        chosen_labels = [view_labels[i] for i in selected]
        print(f"    [topk-filter mode={mode}] kept {len(selected)}/{n} candidates: {chosen_labels}")

    scores = {"typicality": {view_labels[i]: float(candidate_typicality[i]) for i in range(n)},
              "selected_order": [view_labels[i] for i in selected]}
    return selected, scores
