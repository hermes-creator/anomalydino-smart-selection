"""
compare_results_final.py

Comprehensive, sanity-checked comparison script consolidating every fix
made over the course of this project's ablations:

  - Never trusts the raw JSON's precomputed mean_* fields (those are
    ALWAYS averaged over eval_finished_run's hardcoded 15-category list,
    regardless of what you actually ran) -- means are re-derived here from
    per-object entries, restricted to exactly the object set you request.
  - --objects sets the SAME object set for both sides at once (the common
    case); --baseline_objects / --smart_objects override it independently
    if you specifically need asymmetric sides (rare, and always flagged).
  - Averages over seeds automatically when multiple seeds are given and
    have real (non-empty) result files; reports mean +/- sample std.
  - Warns loudly, every time, if: a metrics file is missing, a requested
    object isn't present in a run, the two sides' resolved object sets
    differ, or a seed group ends up with fewer valid runs than requested.
  - Writes BOTH a CSV (for plotting/spreadsheets) and a human-readable TXT
    report (for pasting into a paper draft or issue comment).

Usage
-----
    python compare_results_final.py \\
        --dataset MVTec --model_name dinov2_vits14 --resolution 448 --preprocess agnostic \\
        --shots 1 2 4 8 16 \\
        --baseline_tag baseline_screw_grid --baseline_seeds 0 1 2 \\
        --smart_tag smart_shotrule_fast --smart_seeds 0 \\
        --objects screw grid \\
        --out_csv comparison.csv --out_txt comparison_report.txt

--objects all            (or omit --objects)  -> use whatever objects are
                                                  present in EACH side's own
                                                  JSON (may differ per side --
                                                  will be flagged if so).
--objects screw grid                          -> use exactly this set on
                                                  BOTH sides (recommended;
                                                  this is what makes deltas
                                                  a fair comparison).
--baseline_objects / --smart_objects          -> override --objects for one
                                                  side only. Use sparingly --
                                                  every use is printed and
                                                  written to the report as a
                                                  WARNING, not silently.
"""

import argparse
import json
import os
import csv
from datetime import datetime

METRIC_KEYS = [
    ("classification_AUROC", "Detection AUROC"),
    ("classification_AP", "Detection AP"),
    ("classification_F1", "Detection F1"),
    ("seg_AUPRO", "Segmentation AU-PRO"),
    ("seg_AUROC", "Segmentation AUROC"),
    ("seg_F1", "Segmentation F1"),
]


# --------------------------------------------------------------------------
# Low-level helpers
# --------------------------------------------------------------------------

def load_metrics(results_dir, seed):
    path = os.path.join(results_dir, f"metrics_seed={seed}.json")
    if not os.path.exists(path):
        return None, path
    with open(path, "r") as f:
        return json.load(f), path


def mean_std(values):
    n = len(values)
    if n == 0:
        return None, None
    m = sum(values) / n
    if n == 1:
        return m, 0.0
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    return m, var ** 0.5


def build_results_dir(dataset, model_name, resolution, preprocess, shot, tag):
    suffix = f"_{tag}" if tag else ""
    return f"results_{dataset}/{model_name}_{resolution}/{shot}-shot_preprocess={preprocess}{suffix}"


def object_keys_in_run(raw_json):
    """Per-object entries are dict-valued; 'mean_*' keys are scalar-valued."""
    return sorted(k for k, v in raw_json.items() if isinstance(v, dict))


def resolve_objects(requested, available_objects, side_label, shot, seed, log):
    available_set = set(available_objects)
    if requested is None or (len(requested) == 1 and requested[0].lower() == "all"):
        return sorted(available_set)

    requested_set = set(requested)
    missing = requested_set - available_set
    if missing:
        msg = (f"[warn] {side_label} shot={shot} seed={seed}: requested objects {sorted(missing)} "
               f"not present in this run's JSON (available: {sorted(available_set)}). Excluding them.")
        print(msg); log.append(msg)
    resolved = sorted(requested_set & available_set)
    if not resolved:
        msg = f"[warn] {side_label} shot={shot} seed={seed}: no requested objects available; skipping this seed."
        print(msg); log.append(msg)
    return resolved


def recompute_scoped_metrics(raw_json, objects):
    out = {}
    for key, _label in METRIC_KEYS:
        vals = [raw_json[o][key] for o in objects if o in raw_json and key in raw_json[o]]
        out[key] = (sum(vals) / len(vals)) if vals else None
    return out


def collect_side(dataset, model_name, resolution, preprocess, tag, seeds, requested_objects,
                  side_label, shots, log):
    per_shot_metric_values = {}
    per_shot_objects_used = {}
    per_shot_n_seeds_requested = {}

    for shot in shots:
        results_dir = build_results_dir(dataset, model_name, resolution, preprocess, shot, tag)
        metric_lists = {key: [] for key, _ in METRIC_KEYS}
        objects_used_per_seed = []
        per_shot_n_seeds_requested[shot] = len(seeds)

        for seed in seeds:
            raw, path = load_metrics(results_dir, seed)
            if raw is None:
                msg = f"[warn] No {side_label} metrics found at {path} for shot={shot}, seed={seed}; skipping."
                print(msg); log.append(msg)
                continue

            available = object_keys_in_run(raw)
            resolved = resolve_objects(requested_objects, available, side_label, shot, seed, log)
            if not resolved:
                continue

            objects_used_per_seed.append(resolved)
            scoped = recompute_scoped_metrics(raw, resolved)
            for key, _ in METRIC_KEYS:
                if scoped[key] is not None:
                    metric_lists[key].append(scoped[key])

        per_shot_metric_values[shot] = metric_lists
        per_shot_objects_used[shot] = objects_used_per_seed

        n_valid = len(objects_used_per_seed)
        if 0 < n_valid < len(seeds):
            msg = (f"[warn] {side_label} shot={shot}: only {n_valid}/{len(seeds)} requested seeds "
                   f"produced valid results; mean/std below are computed from those {n_valid} only.")
            print(msg); log.append(msg)

    return per_shot_metric_values, per_shot_objects_used, per_shot_n_seeds_requested


def check_object_set_consistency(objects_used_per_seed, side_label, shot, log):
    unique_sets = {tuple(sorted(s)) for s in objects_used_per_seed}
    if len(unique_sets) > 1:
        msg = f"[warn] {side_label} shot={shot}: resolved object set differs across seeds: {unique_sets}."
        print(msg); log.append(msg)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="MVTec")
    p.add_argument("--model_name", type=str, default="dinov2_vits14")
    p.add_argument("--resolution", type=int, default=448)
    p.add_argument("--preprocess", type=str, default="agnostic")
    p.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8, 16])

    p.add_argument("--baseline_tag", type=str, required=True)
    p.add_argument("--baseline_seeds", nargs="+", type=int, default=[0])
    p.add_argument("--smart_tag", type=str, required=True)
    p.add_argument("--smart_seeds", nargs="+", type=int, default=[0])

    p.add_argument("--objects", type=str, nargs="+", default=["all"],
                    help="Object set applied to BOTH sides. 'all' = whatever is present in each "
                         "side's own JSON (sides may then differ -- will be flagged).")
    p.add_argument("--baseline_objects", type=str, nargs="+", default=None,
                    help="Override --objects for the baseline side only.")
    p.add_argument("--smart_objects", type=str, nargs="+", default=None,
                    help="Override --objects for the smart side only.")

    p.add_argument("--out_csv", type=str, default="comparison.csv")
    p.add_argument("--out_txt", type=str, default="comparison_report.txt")
    return p.parse_args()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    args = parse_args()
    log = []

    baseline_objects_req = args.baseline_objects if args.baseline_objects is not None else args.objects
    smart_objects_req = args.smart_objects if args.smart_objects is not None else args.objects

    if args.baseline_objects is not None or args.smart_objects is not None:
        msg = ("[warn] Asymmetric object sets requested via --baseline_objects/--smart_objects. "
               "This is unusual -- double-check this is intentional before trusting any resulting deltas.")
        print(msg); log.append(msg)

    baseline_values, baseline_objects_used, baseline_n_req = collect_side(
        args.dataset, args.model_name, args.resolution, args.preprocess,
        args.baseline_tag, args.baseline_seeds, baseline_objects_req, "baseline", args.shots, log)

    smart_values, smart_objects_used, smart_n_req = collect_side(
        args.dataset, args.model_name, args.resolution, args.preprocess,
        args.smart_tag, args.smart_seeds, smart_objects_req, "smart", args.shots, log)

    header = f"{'Shot':>5} | {'Metric':<22} | {'Baseline (mean+/-std, n)':>28} | {'Smart (mean+/-std, n)':>26} | {'Delta':>9}"
    sep = "-" * len(header)
    print(header); print(sep)
    log.append(header); log.append(sep)

    rows = []
    n_improved, n_total = 0, 0

    for shot in args.shots:
        check_object_set_consistency(baseline_objects_used[shot], "baseline", shot, log)
        check_object_set_consistency(smart_objects_used[shot], "smart", shot, log)

        b_objs = baseline_objects_used[shot][0] if baseline_objects_used[shot] else []
        s_objs = smart_objects_used[shot][0] if smart_objects_used[shot] else []

        info_line = f"[info] shot={shot}: baseline objects = {b_objs} | smart objects = {s_objs}"
        print(info_line); log.append(info_line)

        if b_objs and s_objs and set(b_objs) != set(s_objs):
            warn_line = (f"[warn] shot={shot}: baseline and smart object sets DIFFER -- this delta is "
                         f"NOT a clean apples-to-apples comparison. Use --objects to align them.")
            print(warn_line); log.append(warn_line)

        for key, label in METRIC_KEYS:
            b_vals = baseline_values[shot][key]
            s_vals = smart_values[shot][key]
            if not b_vals or not s_vals:
                continue

            b_mean, b_std = mean_std(b_vals)
            s_mean, s_std = mean_std(s_vals)
            delta = s_mean - b_mean

            b_str = f"{b_mean:.4f} +/- {b_std:.4f} (n={len(b_vals)})"
            s_str = f"{s_mean:.4f} +/- {s_std:.4f} (n={len(s_vals)})"
            row_line = f"{shot:>5} | {label:<22} | {b_str:>28} | {s_str:>26} | {delta:>+9.4f}"
            print(row_line); log.append(row_line)

            n_total += 1
            if delta > 0:
                n_improved += 1

            rows.append({
                "shot": shot, "metric": label,
                "baseline_mean": b_mean, "baseline_std": b_std, "baseline_n_seeds": len(b_vals),
                "smart_mean": s_mean, "smart_std": s_std, "smart_n_seeds": len(s_vals),
                "delta": delta, "improved": delta > 0,
                "baseline_objects": ";".join(b_objs), "smart_objects": ";".join(s_objs),
                "objects_match": set(b_objs) == set(s_objs) if (b_objs and s_objs) else None,
            })
        print(sep); log.append(sep)

    if rows:
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        summary_line = f"\nWrote {len(rows)} rows to {args.out_csv}"
        result_line = f"Top-level metrics improved by smart selection: {n_improved}/{n_total}"
        print(summary_line); print(result_line)
        log.append(summary_line); log.append(result_line)

        unmatched = sum(1 for r in rows if r["objects_match"] is False)
        if unmatched:
            caveat = (f"\n[CAVEAT] {unmatched}/{len(rows)} rows have MISMATCHED object sets between "
                      f"baseline and smart. Those deltas are not valid apples-to-apples comparisons -- "
                      f"treat them as informational only, and re-run with a shared --objects list to fix.")
            print(caveat); log.append(caveat)
    else:
        no_rows_msg = "No comparable rows found -- check --*_tag / --*_seeds / --objects arguments."
        print(no_rows_msg); log.append(no_rows_msg)

    with open(args.out_txt, "w") as f:
        f.write(f"Comparison report generated {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"Command-line args: {vars(args)}\n\n")
        f.write("\n".join(log))
        f.write("\n")
    print(f"\nWrote human-readable report to {args.out_txt}")


if __name__ == "__main__":
    main()
