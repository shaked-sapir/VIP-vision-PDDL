import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = sys.argv[1]
summ = json.load(open(f"{S}/px64_summary.json"))
SIZES = [10, 50, 100, 500, 2000]; DOMS = ["blocksworld", "depot", "gripper", "hanoi", "npuzzle"]
ARMS = [("ROSAME-I 26", "#FF9900"), ("ROSAME-I+MILP 26", "#E06666"), ("NPI-SAM", "#8E7CC3")]
def strip(metric, fname, title=None):
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 2.45), facecolor="#111217")
    for ax, d in zip(axes, DOMS):
        ax.set_facecolor("#181b1f")
        for s in ax.spines.values(): s.set_color("#2c3235")
        xs = list(range(len(SIZES)))
        for arm, col in ARMS:
            vals = [summ.get(f"{d}|{arm}|5000ep|{n}", {}).get(metric) for n in SIZES]
            if not any(vals): continue
            mean = [v[0] if v else None for v in vals]; lo = [v[1] if v else None for v in vals]; hi = [v[2] if v else None for v in vals]
            ax.fill_between(xs, lo, hi, color=col, alpha=0.18, linewidth=0)
            ax.plot(xs, mean, linestyle=":", marker="o", markersize=3.5, color=col, linewidth=1.6)
        ax.set_title(d, color="#c7d0d9", fontsize=10, pad=4)
        ax.set_ylim(-0.03, 1.05); ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0.0", "0.5", "1.0"])
        ax.set_xticks(xs); ax.set_xticklabels([f"{n:,}" for n in SIZES])
        ax.tick_params(colors="#8e9aa6", labelsize=8, length=0)
        ax.grid(axis="y", color="#2c3235", linewidth=0.6)
    fig.subplots_adjust(left=0.025, right=0.995, top=0.88, bottom=0.12, wspace=0.12)
    fig.savefig(f"{S}/{fname}", dpi=160, facecolor=fig.get_facecolor())
    print("saved", fname)
strip("solving_ratio", "px64_solving.png")
strip("pred_app_precision", "px64_app_precision.png")
strip("pred_app_recall", "px64_app_recall.png")
strip("pred_eff_precision", "px64_eff_precision.png")
strip("pred_eff_recall", "px64_eff_recall.png")
