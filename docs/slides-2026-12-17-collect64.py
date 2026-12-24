"""Every 64x64 image-arm row (and, with --npisam, NPI-SAM's rows) of the large corpora as CSV on stdout."""
import csv, glob, json, re, sys
METRICS = ["solving_ratio", "false_plans_ratio", "unsolvable_ratio", "planning_timed_out_ratio", "planning_error_ratio",
           "planning_syntax_error_ratio", "planning_dropped_operators",
           "pred_app_precision", "pred_app_recall", "pred_eff_precision", "pred_eff_recall", "pred_undefined_reason",
           "precision_overall", "recall_overall", "precision_precs_pos", "recall_precs_pos", "precision_precs_neg", "recall_precs_neg",
           "precision_eff_pos", "recall_eff_pos", "precision_eff_neg", "recall_eff_neg",
           "learning_time_seconds", "problems_count", "total_transitions"]
HEAD = ["domain", "train_traces", "fold", "arm", "input", "budget", "epochs"] + METRICS + ["row_label"]
NPI = "PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4"
EXP = "large-corpora__image__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"

def where(f):
    return int(re.search(r"numtrajs(\d+)", f).group(1)), int(re.search(r"fold(\d)_", f).group(1))

def image_rows():
    for f in glob.glob("benchmark/running_results_large_px64_*_rosame_i*_26/*/*/testing/fold*_numtrajs*_gtrate0/fold_result.json"):
        n, fold = where(f)
        for r in json.load(open(f)):
            a = r["algorithm"]
            budget = "5000 epochs" if a.endswith("__budget=none") else ("3600 s snapshot" if a.endswith("__to=3600") else None)
            if budget is None:
                continue
            s = r.get("algorithm_specific", {})
            yield {"domain": f.split("/")[2], "train_traces": n, "fold": fold, "arm": "ROSAME-I+MILP 26" if "MILP" in a else "ROSAME-I 26",
                   "input": "pixels 64x64", "budget": budget, "epochs": len(s.get("loss_history", [])) or s.get("ran_epochs"),
                   **{k: r.get(k) for k in METRICS}, "row_label": a}

def npisam_rows():
    for f in glob.glob(f"benchmark/running_results/*/{EXP}/testing/fold*_numtrajs*_gtrate0/fold_result.json"):
        n, fold = where(f)
        for r in json.load(open(f)):
            if r["algorithm"] == NPI:
                yield {"domain": f.split("/")[2], "train_traces": n, "fold": fold, "arm": "NPI-SAM", "input": "qwen VLM trajectories",
                       "budget": "", "epochs": "", **{k: r.get(k) for k in METRICS}, "row_label": NPI}

rows = list(npisam_rows() if "--npisam" in sys.argv else image_rows())
w = csv.DictWriter(sys.stdout, fieldnames=HEAD, lineterminator="\n")
if "--no-header" not in sys.argv:
    w.writeheader()
w.writerows(sorted(rows, key=lambda r: (r["domain"], r["arm"], r["budget"], r["train_traces"], r["fold"])))
