"""Dashboard-style result strips (dark panels, dotted mean, fold min-max band) for the combined deck."""
import collections
import glob
import json
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
E = "large-corpora__image__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"
ARMS = {"npi-sam": ("PISAM_MILP_LOOP__gt=all_gt_states__schema=pre_and_add__m=4", "#8E7CC3"),
        "pisam": ("PISAM", "#F1C232"), "rosame": ("ROSAME_24", "#1155CC"), "rosame+MILP": ("ROSAME_MILP_24", "#FF9900")}
SIZES = [10, 50, 100, 500, 2000]
DOMS = ["blocksworld", "depot", "gripper", "hanoi", "npuzzle"]

values = collections.defaultdict(list)
for f in glob.glob(f"benchmark/running_results/*/{E}/testing/fold*_numtrajs*_gtrate0/fold_result.json"):
    d = f.split("/")[2]
    n = int(re.search(r"numtrajs(\d+)", f).group(1))
    rows = {r["algorithm"]: r for r in json.load(open(f))}
    for k, (a, _) in ARMS.items():
        if a in rows and rows[a].get("solving_ratio") is not None:
            values[(d, k, n)].append(rows[a]["solving_ratio"])


def strip(arms, fname):
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 2.45), facecolor="#111217")
    for ax, d in zip(axes, DOMS):
        ax.set_facecolor("#181b1f")
        for s in ax.spines.values():
            s.set_color("#2c3235")
        xs = list(range(len(SIZES)))
        for k in arms:
            col = ARMS[k][1]
            vals = [values[(d, k, n)] for n in SIZES]
            mean = [sum(x) / len(x) for x in vals]
            ax.fill_between(xs, [min(x) for x in vals], [max(x) for x in vals], color=col, alpha=0.18, linewidth=0)
            ax.plot(xs, mean, linestyle=":", marker="o", markersize=3.5, color=col, linewidth=1.6)
        ax.set_title(d, color="#c7d0d9", fontsize=10, pad=4)
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(["0.0", "0.5", "1.0"])
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{n:,}" for n in SIZES])
        ax.tick_params(colors="#8e9aa6", labelsize=8, length=0)
        ax.grid(axis="y", color="#2c3235", linewidth=0.6)
    fig.subplots_adjust(left=0.025, right=0.995, top=0.88, bottom=0.12, wspace=0.12)
    fig.savefig(OUT + fname, dpi=160, facecolor=fig.get_facecolor())
    print("saved", fname)


# npi-sam last, so it is drawn on top
strip(["pisam", "rosame", "rosame+MILP", "npi-sam"], "strip_large_vlm.png")
strip(["pisam", "npi-sam"], "strip_large_pisam.png")
