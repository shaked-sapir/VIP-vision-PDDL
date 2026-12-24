import csv, glob, json, re, sys
FIELDS = ["solving_ratio", "false_plans_ratio", "unsolvable_ratio", "pred_app_precision", "pred_app_recall", "pred_eff_precision", "pred_eff_recall",
          "precision_overall", "recall_overall", "learning_time_seconds"]
rows = []
for f in glob.glob("benchmark/running_results_large_px64_*_rosame_i*_26/*/*/testing/fold*_numtrajs*_gtrate0/fold_result.json"):
    d = f.split("/")[2]; n = int(re.search(r"numtrajs(\d+)", f).group(1)); fold = int(re.search(r"fold(\d)_", f).group(1))
    for r in json.load(open(f)):
        a = r["algorithm"]
        kind = "5000ep" if a.endswith("__budget=none") else ("3600s" if a.endswith("__to=3600") else None)
        if kind is None: continue
        s = r.get("algorithm_specific", {})
        rows.append({"domain": d, "train_traces": n, "fold": fold, "arm": "ROSAME-I+MILP 26" if "MILP" in a else "ROSAME-I 26",
                     "image": "64x64", "budget": kind, "epochs": len(s.get("loss_history", [])) or s.get("ran_epochs"),
                     "training_seconds": s.get("training_seconds"), **{k: r.get(k) for k in FIELDS}, "row_label": a})
w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(sorted(rows, key=lambda r: (r["domain"], r["arm"], r["budget"], r["train_traces"], r["fold"])))
