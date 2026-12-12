"""Markdown tables of one image experiment: per-arm scores and the pixel arms' epochs.

    python -m benchmark.image_experiment_report --experiment <experiment name> \\
        [--domains blocksworld depot ...] [--results-root benchmark/running_results] \\
        [--rescored-root <rescore_predictive_metrics out root>]

Per domain and arm, over every cell (fold x training size) of the experiment:
the share of test problems solved, overall precision and recall, and the
number of cells. For the ICAPS-26 pixel arms also the epochs each run
completed (min, median, max) and its stop reasons. The predictive table gives
the mean of each predictive field over the rows that define it; with
``--rescored-root`` a second one is read from that mirrored tree.
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.utils.atomic_json import read_json_or_none

DEFAULT_DOMAINS = ("blocksworld", "depot", "gripper", "hanoi", "npuzzle")
PIXEL_26_PREFIXES = ("ROSAME-I_26", "ROSAME-I_MILP_26")
PREDICTIVE_FIELDS = ("pred_app_precision", "pred_app_recall", "pred_eff_precision", "pred_eff_recall")


def experiment_rows(results_root: Path, domain: str, experiment: str) -> List[dict]:
    """Every row of every cell's ``fold_result.json`` of one domain's experiment."""
    rows: List[dict] = []
    for result in sorted((results_root / domain / experiment).glob("testing/*/fold_result.json")):
        rows.extend(read_json_or_none(result) or [])
    return rows


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    kept = [float(v) for v in values if v not in (None, "")]
    return statistics.fmean(kept) if kept else None


def _fmt(value: Optional[float], percent: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.0f}%" if percent else f"{value:.2f}"


def scores_table(rows: Sequence[dict]) -> List[str]:
    """One markdown row per arm: cells, solved share, precision, recall, predictive coverage."""
    by_arm: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        by_arm[row["algorithm"]].append(row)
    lines = ["| Arm | Cells | Solved | Solved at the largest size | Precision | Recall | Rows with predictive metrics |",
             "|---|---|---|---|---|---|---|"]
    for arm in sorted(by_arm):
        arm_rows = by_arm[arm]
        largest = max(r["num_trajectories"] for r in arm_rows)
        scored = sum(1 for r in arm_rows
                     if any(r.get(f) not in (None, "") for f in PREDICTIVE_FIELDS)
                     or r.get("pred_undefined_reason"))
        lines.append(
            f"| `{arm}` | {len(arm_rows)} | {_fmt(_mean([r.get('solving_ratio') for r in arm_rows]), True)} "
            f"| {_fmt(_mean([r.get('solving_ratio') for r in arm_rows if r['num_trajectories'] == largest]), True)} "
            f"| {_fmt(_mean([r.get('precision_overall') for r in arm_rows]))} "
            f"| {_fmt(_mean([r.get('recall_overall') for r in arm_rows]))} | {scored} |")
    return lines


def epochs_table(rows: Sequence[dict]) -> List[str]:
    """One markdown row per ICAPS-26 pixel arm: completed epochs and stop reasons."""
    by_arm: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        if row["algorithm"].startswith(PIXEL_26_PREFIXES):
            by_arm[row["algorithm"]].append(row.get("algorithm_specific") or {})
    lines = ["| Arm | Runs | Epochs completed: min | median | max | Stop reasons | Degenerate models |",
             "|---|---|---|---|---|---|---|"]
    for arm in sorted(by_arm):
        specifics = by_arm[arm]
        epochs = [len(s.get("loss_history") or []) for s in specifics]
        reasons = Counter(str(s.get("stop_reason")) for s in specifics)
        reason_text = ", ".join(f"{reason} x{count}" for reason, count in sorted(reasons.items()))
        degenerate = sum(1 for s in specifics if s.get("degenerate"))
        lines.append(f"| `{arm}` | {len(specifics)} | {min(epochs)} | {statistics.median(epochs):.0f} "
                     f"| {max(epochs)} | {reason_text} | {degenerate} |")
    return lines


def predictive_table(rows: Sequence[dict]) -> List[str]:
    """One markdown row per arm: rows that define the predictive fields, and their means."""
    by_arm: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        by_arm[row["algorithm"]].append(row)
    lines = ["| Arm | Rows defined | Applicability precision | Applicability recall "
             "| Effects precision | Effects recall |", "|---|---|---|---|---|---|"]
    for arm in sorted(by_arm):
        defined = [r for r in by_arm[arm] if r.get(PREDICTIVE_FIELDS[0]) not in (None, "")]
        means = " | ".join(_fmt(_mean([r.get(f) for r in defined])) for f in PREDICTIVE_FIELDS)
        lines.append(f"| `{arm}` | {len(defined)} of {len(by_arm[arm])} | {means} |")
    return lines


def report(results_root: Path, experiment: str, domains: Sequence[str],
           rescored_root: Optional[Path] = None) -> str:
    """The experiment's tables, one section per domain."""
    parts: List[str] = []
    for domain in domains:
        rows = experiment_rows(results_root, domain, experiment)
        parts.append(f"### {domain}\n")
        if not rows:
            parts.append("No rows.\n")
            continue
        parts.append("\n".join(scores_table(rows)) + "\n")
        if any(row["algorithm"].startswith(PIXEL_26_PREFIXES) for row in rows):
            parts.append("\n".join(epochs_table(rows)) + "\n")
        parts.append("Predictive metrics as scored with the run:\n")
        parts.append("\n".join(predictive_table(rows)) + "\n")
        if rescored_root is not None:
            parts.append(f"Predictive metrics re-scored ({rescored_root.name}):\n")
            parts.append("\n".join(predictive_table(
                experiment_rows(rescored_root, domain, experiment))) + "\n")
    return "\n".join(parts)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--domains", nargs="*", default=list(DEFAULT_DOMAINS))
    parser.add_argument("--results-root", type=Path, default=Path("benchmark/running_results"))
    parser.add_argument("--rescored-root", type=Path, default=None)
    args = parser.parse_args()
    print(report(args.results_root, args.experiment, args.domains, args.rescored_root))


if __name__ == "__main__":
    main()
