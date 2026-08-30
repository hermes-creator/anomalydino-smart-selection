"""
diagnose_low_shot_regressions_txt.py

Same per-category diagnostic as diagnose_low_shot_regressions.py, with one
addition: every line printed to the console is also collected and written
to a human-readable TXT report at the end (in addition to the existing
CSV), the same pattern used in compare_results_final.py -- a timestamped,
paste-ready report for a paper draft or issue comment.

Usage
-----
    python diagnose_low_shot_regressions_txt.py --dataset MVTec --shots 1 2 \\
        --baseline_tag baseline --baseline_seeds 0 1 2 --smart_tag smart \\
        --out_csv per_category_diagnosis.csv --out_txt per_category_diagnosis.txt
"""

import argparse
import json
import os
import yaml
import csv
from datetime import datetime


def load_metrics(results_dir, seed):
    path = os.path.join(results_dir, f"metrics_seed={seed}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def mean(values):
    return sum(values) / len(values) if values else None


def build_dir(root, dataset, model_name, resolution, preprocess, shot, tag):
    suffix = f"_{tag}" if tag else ""
    return f"{root}results_{dataset}/{model_name}_{resolution}/{shot}-shot_preprocess={preprocess}{suffix}"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="MVTec")
    p.add_argument("--model_name", default="dinov2_vits14")
    p.add_argument("--resolution", type=int, default=448)
    p.add_argument("--preprocess", default="agnostic")
    p.add_argument("--shots", nargs="+", type=int, default=[1, 2])
    p.add_argument("--baseline_tag", default="baseline")
    p.add_argument("--baseline_seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--smart_tag", default="smart")
    p.add_argument("--smart_seed", type=int, default=0)
    p.add_argument("--results_root", default="")
    p.add_argument("--metric", default="classification_AUROC",
                    help="Also try classification_AP / classification_F1.")
    p.add_argument("--out_csv", default="per_category_diagnosis.csv")
    p.add_argument("--out_txt", default="per_category_diagnosis.txt")
    p.add_argument("--regression_threshold", type=float, default=0.01,
                    help="Flag deltas below -threshold as a regression to highlight.")
    return p.parse_args()


def emit(line, log):
    """Print to console AND append to the in-memory log for the txt report."""
    print(line)
    log.append(line)


def main():
    args = parse_args()
    rows = []
    log = []

    for shot in args.shots:
        baseline_dir = build_dir(args.results_root, args.dataset, args.model_name,
                                  args.resolution, args.preprocess, shot, args.baseline_tag)
        smart_dir = build_dir(args.results_root, args.dataset, args.model_name,
                               args.resolution, args.preprocess, shot, args.smart_tag)

        baseline_runs = [load_metrics(baseline_dir, s) for s in args.baseline_seeds]
        baseline_runs = [r for r in baseline_runs if r is not None]
        smart_run = load_metrics(smart_dir, args.smart_seed)

        if not baseline_runs or smart_run is None:
            emit(f"[shot={shot}] Missing metrics in '{baseline_dir}' or '{smart_dir}', skipping.", log)
            continue

        smart_refs_path = os.path.join(smart_dir, "smart_references.yaml")
        smart_refs = {}
        if os.path.exists(smart_refs_path):
            with open(smart_refs_path) as f:
                smart_refs = yaml.safe_load(f) or {}

        objects = sorted(set(baseline_runs[0].keys()) & set(smart_run.keys()))
        objects = [o for o in objects if isinstance(baseline_runs[0].get(o), dict)]

        emit(f"\n=== Shot = {shot} | metric = {args.metric} ===", log)
        header = f"{'Object':<14} | {'Baseline mean':>13} | {'Smart':>8} | {'Delta':>8} | Smart reference(s)"
        emit(header, log)
        emit("-" * 100, log)

        entries = []
        for obj in objects:
            b_vals = [r[obj][args.metric] for r in baseline_runs if args.metric in r.get(obj, {})]
            if not b_vals or args.metric not in smart_run.get(obj, {}):
                continue
            s_val = smart_run[obj][args.metric]
            b_mean = mean(b_vals)
            delta = s_val - b_mean
            refs = smart_refs.get(obj, [])
            entries.append((obj, b_mean, s_val, delta, refs))

        entries.sort(key=lambda e: e[3])  # worst regressions first

        for obj, b_mean, s_val, delta, refs in entries:
            ref_str = ", ".join(refs) if refs else "?"
            flag = " <-- REGRESSION" if delta < -args.regression_threshold else ""
            emit(f"{obj:<14} | {b_mean:>13.4f} | {s_val:>8.4f} | {delta:>+8.4f} | {ref_str}{flag}", log)
            rows.append({"shot": shot, "object": obj, "baseline_mean": b_mean,
                         "smart": s_val, "delta": delta, "smart_references": ref_str})

    if rows:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        emit(f"\nWrote {len(rows)} rows to {args.out_csv}", log)

        worst = sorted(rows, key=lambda r: r["delta"])[:5]
        emit("\nTop 5 worst regressions overall (inspect these reference images first):", log)
        for r in worst:
            emit(f"  shot={r['shot']:<2} {r['object']:<14} delta={r['delta']:+.4f} ref(s)={r['smart_references']}", log)
    else:
        emit("No comparable rows found -- check your --*_tag / --*_seeds / --results_root arguments.", log)

    with open(args.out_txt, "w") as f:
        f.write(f"Per-category regression diagnosis generated {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"Command-line args: {vars(args)}\n\n")
        f.write("\n".join(log))
        f.write("\n")
    print(f"\nWrote human-readable report to {args.out_txt}")


if __name__ == "__main__":
    main()
