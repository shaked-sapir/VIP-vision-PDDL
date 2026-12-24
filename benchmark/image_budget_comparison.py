"""Compare an image experiment's pixel rows run under the wall clock with their no-limit reruns.

    python -m benchmark.image_budget_comparison --experiment <experiment name> \\
        --hardware-prefix native=<prefix> [native=<prefix> ...] 420=<prefix>

A no-limit row carries the label of its clocked twin plus ``__budget=none``.
Three tables are printed: the two versions side by side per domain and arm;
the time of one no-limit run from the unshared runs only; and which no-limit
rows shared a card. Whether a run shared its card is read from
``<prefix>_<domain>_<arm>/hardware/<cell>.json`` (``shared_processes``; absent
means the run was alone), under the first prefix given for the row's image
size (its ``res=`` label part) that holds the file.
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from benchmark.image_experiment_report import DEFAULT_DOMAINS, experiment_rows
from src.utils.atomic_json import read_json_or_none

NO_LIMIT_TAG = "__budget=none"
ARM_KEYS = {"ROSAME-I_26": "rosame_i_26", "ROSAME-I_MILP_26": "rosame_i_milp_26"}
ARM_NAMES = {"ROSAME-I_26": "ROSAME-I 26", "ROSAME-I_MILP_26": "ROSAME-I 26+MILP"}
FIELDS = ("solving_ratio", "false_plans_ratio", "precision_overall", "recall_overall",
          "pred_app_precision", "pred_app_recall", "pred_eff_precision", "pred_eff_recall")


def _mean(rows: Sequence[dict], field: str) -> Optional[float]:
    values = [float(r[field]) for r in rows if r.get(field) not in (None, "")]
    return statistics.fmean(values) if values else None


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def _num(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _epochs(row: dict) -> int:
    return len((row.get("algorithm_specific") or {}).get("loss_history") or [])


def version_cells(rows: Sequence[dict]) -> str:
    """One version's cells of the side-by-side table."""
    epochs = [_epochs(r) for r in rows]
    means = {field: _mean(rows, field) for field in FIELDS}
    return (f"{len(rows)} | {_pct(means['solving_ratio'])} | {_pct(means['false_plans_ratio'])} "
            f"| {_num(means['precision_overall'])} / {_num(means['recall_overall'])} "
            f"| {_num(means['pred_app_precision'])} / {_num(means['pred_app_recall'])} "
            f"| {_num(means['pred_eff_precision'])} / {_num(means['pred_eff_recall'])} "
            f"| {min(epochs)} / {statistics.median(epochs):.0f} / {max(epochs)}")


def paired_labels(rows: Sequence[dict]) -> List[Tuple[str, str]]:
    """``(clocked label, no-limit label)`` for every no-limit label among ``rows``."""
    labels = {r["algorithm"] for r in rows}
    return sorted((label[: -len(NO_LIMIT_TAG)], label) for label in labels
                  if label.endswith(NO_LIMIT_TAG) and label[: -len(NO_LIMIT_TAG)] in labels)


def image_size(label: str) -> str:
    """The ``res=`` part of a row label; ``default`` when it has none."""
    return next((part.split("=", 1)[1] for part in label.split("__") if part.startswith("res=")),
                "default")


def arm_name(label: str) -> str:
    """The arm and image size a row label names."""
    size = image_size(label)
    text = {"native": "original size", "default": "default size"}.get(size, f"resized to {size}")
    return f"{ARM_NAMES[label.split('__')[0]]}, {text}"


def hardware(prefixes: Dict[str, List[Path]], domain: str, arm_key: str, row: dict) -> dict:
    """The hardware record of one no-limit row; empty when there is none."""
    cell = f"fold{row['fold']}_numtrajs{row['num_trajectories']}_gtrate{row['gt_rate']}"
    for prefix in prefixes.get(image_size(row["algorithm"]), []):
        record = read_json_or_none(Path(f"{prefix}_{domain}_{arm_key}") / "hardware" / f"{cell}.json")
        if record:
            return record
    return {}


def side_by_side(by_domain: Dict[str, List[dict]]) -> List[str]:
    """The two versions of every paired arm, one line each."""
    lines = ["| Domain | Arm | Version | Cells | Solved | False plans | Precision / recall "
             "| Applicability P / R | Effects P / R | Epochs min / median / max |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for domain, rows in by_domain.items():
        for clocked, unlimited in paired_labels(rows):
            arm = arm_name(clocked)
            for version, label in (("600 s", clocked), ("5,000 epochs", unlimited)):
                chosen = [r for r in rows if r["algorithm"] == label]
                lines.append(f"| {domain} | {arm} | {version} | {version_cells(chosen)} |")
    return lines


def timing(by_domain: Dict[str, List[dict]],
           prefix: Dict[str, List[Path]]) -> Tuple[List[str], List[str], List[str]]:
    """The per-arm timing table, the by-size table and the card-sharing table."""
    per_arm = ["| Domain | Arm | Card | Unshared runs | Minutes per run: min / median / max "
               "| Peak GPU memory (GB) | MILP solves per run: min / median / max "
               "| Solve seconds per run: min / median / max |", "|---|---|---|---|---|---|---|---|"]
    by_size = ["| Domain | Arm | 3 | 4 | 5 | 6 | 7 | 8 |", "|---|---|---|---|---|---|---|---|"]
    sharing = ["| Domain | Arm | Alone on the card | Shared (processes on the card: runs) | Cards |",
               "|---|---|---|---|---|"]
    for domain, rows in by_domain.items():
        for _clocked, unlimited in paired_labels(rows):
            base = unlimited.split("__")[0]
            arm, arm_key = arm_name(unlimited), ARM_KEYS[base]
            chosen = [(r, hardware(prefix, domain, arm_key, r)) for r in rows if r["algorithm"] == unlimited]
            alone = [(r, h) for r, h in chosen if h and int(h.get("shared_processes", 1)) == 1]
            timed = [(r, h) for r, h in alone if r["fold"] == 0]
            minutes = [r["algorithm_specific"]["training_seconds"] / 60 for r, _ in timed]
            peaks = [h["peak_gpu_memory_mib"] / 1024 for _, h in timed if "peak_gpu_memory_mib" in h]
            rounds = [[s for seed in (r["algorithm_specific"].get("milp_rounds") or {}).values() for s in seed]
                      for r, _ in timed]
            solves = [len(x) for x in rounds]
            solve_seconds = [sum(float(s.get("solve_time_seconds") or 0) for s in x) for x in rounds]
            cards = Counter(h["card"].split(",")[0].replace("NVIDIA ", "") for _, h in timed)
            triple = lambda v, f: f"{f(min(v))} / {f(statistics.median(v))} / {f(max(v))}"  # noqa: E731
            per_arm.append(
                f"| {domain} | {arm} | {', '.join(cards)} | {len(timed)} | {triple(minutes, lambda x: f'{x:.0f}')} "
                f"| {min(peaks):.1f} to {max(peaks):.1f} "
                f"| {triple(solves, lambda x: f'{x:.0f}') if any(solves) else 'none'} "
                f"| {triple(solve_seconds, lambda x: f'{x:.0f}') if any(solves) else 'none'} |")
            size_minutes = {r["num_trajectories"]: r["algorithm_specific"]["training_seconds"] / 60 for r, _ in timed}
            by_size.append(f"| {domain} | {arm} | " + " | ".join(
                f"{size_minutes[size]:.0f}" if size in size_minutes else "n/a" for size in range(3, 9)) + " |")
            shared = Counter(int(h.get("shared_processes", 1)) for _, h in chosen if h)
            all_cards = Counter(h["card"].split(",")[0].replace("NVIDIA ", "") for _, h in chosen if h)
            shared_text = ", ".join(f"{n}: {count}" for n, count in sorted(shared.items()) if n > 1) or "none"
            sharing.append(f"| {domain} | {arm} | {shared.get(1, 0)} | {shared_text} "
                           f"| {', '.join(f'{card} x{count}' for card, count in all_cards.most_common())} |")
    return per_arm, by_size, sharing


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--hardware-prefix", required=True, nargs="+", metavar="RES=PREFIX")
    parser.add_argument("--domains", nargs="*", default=list(DEFAULT_DOMAINS))
    parser.add_argument("--results-root", type=Path, default=Path("benchmark/running_results"))
    args = parser.parse_args()
    by_domain = {d: experiment_rows(args.results_root, d, args.experiment) for d in args.domains}
    prefixes: Dict[str, List[Path]] = {}
    for item in args.hardware_prefix:
        size, prefix = item.split("=", 1)
        prefixes.setdefault(size, []).append(Path(prefix))
    per_arm, by_size, sharing = timing(by_domain, prefixes)
    print("\n".join(side_by_side(by_domain)))
    print("\nTime of one 5,000-epoch run, unshared fold-0 runs only:\n")
    print("\n".join(per_arm))
    print("\nMinutes per run by number of training trajectories (unshared fold-0 runs):\n")
    print("\n".join(by_size))
    print("\nCard sharing of the 5,000-epoch rows:\n")
    print("\n".join(sharing))


if __name__ == "__main__":
    main()
