"""A/B of an anchored PI-SAM+MILP arm with and without the true values of masked fluents.

A ``.masking_info`` entry carries the masked fluent's true polarity, and PI-SAM's
precondition rule reads it. For each source cell this copies the frozen
observations twice — verbatim (``signed``) and with every entry written positive
(``hidden``) — and runs the same anchored arm on both, under the same code and on
the same machine. States are not otherwise touched.

Rows and artifacts go under ``--out-root``, mirroring the source tree; nothing is
written into the source experiment. ``--report`` aggregates what is there.

Usage:
    python -m benchmark.masked_value_leak_check \
        --experiment-dir "benchmark/running_results/hanoi/simulation-final-run__mask=0.4__noise=0.2" \
        --milp-config benchmark/run_config.yaml --workers 4
    python -m benchmark.masked_value_leak_check --report
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Set, Tuple

from pddl_plus_parser.lisp_parsers import DomainParser

from benchmark.algorithms import (
    PISAM_MILP_LOOP,
    PISAM_MILP_SINGLE_ROUND,
    milp_config_for,
    milp_work_subdir,
    pisam_milp_algorithm_name,
)
from benchmark.backfill_cdps import AlgorithmSpec, ExperimentSettings, resolve_experiment
from benchmark.backfill_common import (
    NULL_METRIC_KEYS,
    existing_algorithms,
    find_problem_pddl,
    find_test_states,
    is_cell_dir,
    merge_row,
    parse_cell_name,
    worker_init,
)
from benchmark.backfill_nogt_s0 import (
    frozen_observations_dir,
    output_cell,
    read_unanchored_config,
)
from benchmark.experiment_running_helpers.resume import FOLD_RESULT_FILENAME
from benchmark.experiment_running_helpers.run_fold import run_cdps_phase
from benchmark.experiment_running_helpers.statistics import count_total_transitions_and_gt
from benchmark.simulated_version.leading_state_corruption import hide_masked_values
from src.milp.converter import GtAnchoring

DEFAULT_OUT_ROOT = Path("benchmark/running_results_nogt_s0/_masked_value_leak_check")
REPORT_FILENAME = "LEAK_CHECK_REPORT.md"
VARIANTS = ("signed", "hidden")
_METRICS = (
    "solving_ratio", "false_plans_ratio", "pred_app_precision", "pred_app_recall",
    "precision_overall", "recall_overall",
)

PreparedTrajectory = Tuple[Path, Path, Path, Set[int]]


def variant_arm(key: str, milp_config_path: Optional[Path], variant: str) -> AlgorithmSpec:
    """The anchored arm ``key`` names, labelled with the masking variant it reads."""
    config = milp_config_for(
        key, replace(read_unanchored_config(milp_config_path), gt_anchoring=GtAnchoring.INIT_ONLY)
    )
    tag = f"__masks={variant}"
    return AlgorithmSpec(
        key, pisam_milp_algorithm_name(config) + tag, milp_work_subdir(key, config) + tag, config,
    )


def copy_cell_observations(
    cell: Path, out_cell: Path, settings: ExperimentSettings, fold_info: dict, variant: str,
) -> List[PreparedTrajectory]:
    """Copy a cell's frozen observations, hiding masked values for the ``hidden`` variant."""
    target = out_cell / f"observations_{variant}"
    target.mkdir(parents=True, exist_ok=True)
    prepared: List[PreparedTrajectory] = []
    with frozen_observations_dir(cell) as frozen_dir:
        if frozen_dir is None:
            raise FileNotFoundError(f"{cell} has no frozen observations")
        for entry in fold_info.get("trajectories", []):
            problem_pddl = find_problem_pddl(settings.problem_dir, entry["problem"])
            if problem_pddl is None:
                raise FileNotFoundError(f"no problem PDDL for {entry['problem']}")
            trajectory = target / entry["trajectory_file"]
            masking = target / entry["masking_file"]
            shutil.copy2(frozen_dir / entry["trajectory_file"], trajectory)
            text = (frozen_dir / entry["masking_file"]).read_text()
            if variant == "hidden":
                text = "".join(f"{hide_masked_values(line)}\n" for line in text.split("\n")[:-1])
            masking.write_text(text)
            prepared.append((trajectory, masking, problem_pddl.resolve(), {0}))
    return prepared


def run_cell(
    cell: Path, settings: ExperimentSettings, key: str, milp_config_path: Optional[Path],
    out_root: Path, force: bool,
) -> str:
    """Run both variants of one cell. Returns done | skip | invalid."""
    parsed = parse_cell_name(cell.name)
    if parsed is None:
        return "invalid"
    fold, num_trajs, gt_rate = parsed
    fold_info = json.loads((cell / "fold_info.json").read_text())
    out_cell = output_cell(out_root, cell).resolve()
    out_cell.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cell / "domain_reference.pddl", out_cell / "domain_reference.pddl")
    fold_result_path = out_cell / FOLD_RESULT_FILENAME

    test_problem_paths = [
        str(p.resolve()) for p in (
            find_problem_pddl(settings.problem_dir, name)
            for name in fold_info.get("test_problems", [])
        ) if p is not None
    ]
    test_states = find_test_states(cell)
    ran = False
    for variant in VARIANTS:
        arm = variant_arm(key, milp_config_path, variant)
        if not force and arm.row_name in existing_algorithms(fold_result_path):
            continue
        trajectories = copy_cell_observations(cell, out_cell, settings, fold_info, variant)
        total_transitions, total_gt = count_total_transitions_and_gt(trajectories)
        original_cwd = os.getcwd()
        os.chdir(out_cell)
        try:
            row = run_cdps_phase(
                anchor_endpoints=False,
                algo_name=arm.row_name,
                cdps_work_dir=out_cell / arm.work_subdir,
                trajectories=trajectories,
                gt_source_indices=None,
                pre_built_observations=None,
                domain_ref_path=out_cell / "domain_reference.pddl",
                testing_dir=out_cell.parent,
                bench_name=settings.bench_name,
                fold=fold,
                num_trajectories=num_trajs,
                gt_rate=gt_rate,
                test_problem_paths=test_problem_paths,
                null_metrics={k: None for k in NULL_METRIC_KEYS},
                total_transitions=total_transitions,
                total_gt_transitions=total_gt,
                conflict_search_timeout=settings.learn_timeout,
                planning_timeout=settings.planning_timeout,
                events_tracing=False,
                test_states_path=str(test_states.resolve()) if test_states is not None else None,
                milp_config=arm.milp_config,
                **settings.cdps_search_params,
            )
        finally:
            os.chdir(original_cwd)
        if row is not None:
            merge_row(fold_result_path, row)
            ran = True
    return "done" if ran else "skip"


def _run_cell_worker(
    cell: Path, settings: ExperimentSettings, key: str, milp_config_path: Optional[Path],
    out_root: Path, force: bool,
) -> Tuple[str, str]:
    try:
        return str(cell), run_cell(cell, settings, key, milp_config_path, out_root, force)
    except Exception as error:
        return str(cell), f"error: {error}"


def _action_signature(domain_path: Path) -> Dict[str, Tuple[frozenset, frozenset]]:
    """action -> (preconditions, effects) of a learned domain, as string sets."""
    domain = DomainParser(domain_path, partial_parsing=False).parse_domain()
    return {
        name: (
            frozenset(str(p) for p in action.preconditions.root.operands),
            frozenset(str(e) for e in action.discrete_effects),
        )
        for name, action in domain.actions.items()
    }


def _model_difference(cell_dir: Path, rows: Dict[str, dict]) -> Optional[Tuple[int, int]]:
    """(preconditions only in ``hidden``, only in ``signed``), or None if a model is missing."""
    signatures = {}
    for variant, row in rows.items():
        matches = list(cell_dir.glob(f"*__masks={variant}/learned_domain_*.pddl"))
        if not matches:
            return None
        try:
            signatures[variant] = _action_signature(matches[0])
        except Exception as error:
            print(f"[WARN] could not parse {matches[0]}: {error}")
            return None
    only_hidden = only_signed = 0
    for action in set(signatures["hidden"]) | set(signatures["signed"]):
        hidden_pre = signatures["hidden"].get(action, (frozenset(), frozenset()))[0]
        signed_pre = signatures["signed"].get(action, (frozenset(), frozenset()))[0]
        only_hidden += len(hidden_pre - signed_pre)
        only_signed += len(signed_pre - hidden_pre)
    return only_hidden, only_signed


def write_report(out_root: Path) -> Path:
    """Aggregate every cell under ``out_root`` into a markdown report."""
    groups: Dict[Tuple[str, str, str], List[Tuple[Dict[str, dict], Optional[Tuple[int, int]]]]] = defaultdict(list)
    for result_path in sorted(out_root.glob(f"*/*/testing/*/{FOLD_RESULT_FILENAME}")):
        rows = {}
        for row in json.loads(result_path.read_text()):
            match = re.search(r"__masks=(\w+)$", row["algorithm"])
            if match:
                rows[match.group(1)] = row
        if set(rows) != set(VARIANTS):
            continue
        experiment = result_path.parents[2].name
        rates = re.search(r"mask=([\d.]+)__noise=([\d.]+)", experiment)
        corpus = experiment.split("__mask=")[0]
        key = (corpus, rates.group(1), rates.group(2))
        groups[key].append((rows, _model_difference(result_path.parent, rows)))

    lines = [
        "# Masked-value leak check",
        "",
        "Same anchored arm, same frozen observations, same machine and code. `signed` reads the",
        "`.masking_info` files as frozen (each masked fluent carries its true polarity); `hidden`",
        "reads them with every entry written positive. Means over the cells listed.",
        "",
        "| corpus | mask | noise | cells | models differ | extra preconditions in hidden (mean) | "
        + " | ".join(f"{m} signed / hidden" for m in _METRICS) + " |",
        "|---|---|---|---|---|---|" + "---|" * len(_METRICS),
    ]
    for (corpus, mask, noise), cells in sorted(groups.items()):
        diffs = [d for _rows, d in cells if d is not None]
        differ = sum(1 for d in diffs if d != (0, 0))
        extra = mean(d[0] - d[1] for d in diffs) if diffs else float("nan")
        metric_cells = []
        for metric in _METRICS:
            values = {
                v: [r[v][metric] for r, _d in cells if r[v].get(metric) is not None]
                for v in VARIANTS
            }
            metric_cells.append(" / ".join(
                f"{mean(values[v]):.3f}" if values[v] else "n/a" for v in VARIANTS
            ))
        lines.append(
            f"| {corpus} | {mask} | {noise} | {len(cells)} | {differ} of {len(diffs)} | "
            f"{extra:+.2f} | " + " | ".join(metric_cells) + " |"
        )
    report = out_root / REPORT_FILENAME
    report.write_text("\n".join(lines) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment-dir", type=Path, nargs="*", default=[])
    ap.add_argument("--algorithm", default=PISAM_MILP_LOOP,
                    choices=sorted((PISAM_MILP_LOOP, PISAM_MILP_SINGLE_ROUND)))
    ap.add_argument("--milp-config", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--domain", default=None)
    ap.add_argument("--learn-timeout", type=int, default=None)
    ap.add_argument("--planning-timeout", type=int, default=None)
    ap.add_argument("--cells", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--report", action="store_true",
                    help="Only aggregate the rows already under --out-root.")
    ap.set_defaults(frame_axiom_mode=None)
    args = ap.parse_args()
    out_root = args.out_root.resolve()

    if not args.report:
        override = args.data_dir.resolve() if args.data_dir else None
        tasks: List[Tuple[Path, ExperimentSettings]] = []
        for exp_dir in args.experiment_dir:
            exp_dir = exp_dir.resolve()
            settings = resolve_experiment(exp_dir, override, args)
            if settings is None:
                continue
            cells = sorted(d for d in (exp_dir / "testing").iterdir() if is_cell_dir(d))
            if args.cells:
                cells = [c for c in cells if args.cells in c.name]
            tasks.extend((cell, settings) for cell in cells)
        print(f"{len(tasks)} cells, {args.workers} workers → {out_root}")
        with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=worker_init) as pool:
            futures = [
                pool.submit(_run_cell_worker, cell, settings, args.algorithm,
                            args.milp_config, out_root, args.force)
                for cell, settings in tasks
            ]
            for i, future in enumerate(as_completed(futures), start=1):
                cell_str, status = future.result()
                print(f"[{i}/{len(futures)}] {Path(cell_str).parent.parent.name}/{Path(cell_str).name}: {status}")

    if out_root.is_dir():
        print(f"report: {write_report(out_root)}")


if __name__ == "__main__":
    main()
