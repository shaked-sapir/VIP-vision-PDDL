"""Count how often the minimum-cost repair of a sampled subset is not unique.

For every sampled subset of a cell's frozen observations this solves the repair
MILP with no reference model, as round 1 of ``pisam_milp_loop`` does. When the
solve is proved optimal it solves again with the repair cost held at the optimum
and at least one observed state value required to differ. A feasible second
solve is a tie: two repairs of minimal cost that hand PI-SAM different
trajectories. The PI-SAM models of both repairs are compared by ``model_hash``.

Only reads the source experiment. One JSON row per subset is appended to ``--out``.

Usage:
    python -m benchmark.milp_tie_count \
        --experiment-dir "benchmark/running_results/hanoi/large-corpora__L-sweep__v4__mask=0.2__noise=0.2" \
        --data-dir benchmark/data/hanoi/large_corpus_n2500 \
        --milp-config benchmark/milp_configs/npisam_schema_nonempty_large.yaml \
        --num-trajs 100 --samples 20 --out benchmark/running_results_tie_count/ties.jsonl
    python -m benchmark.milp_tie_count --summary --out benchmark/running_results_tie_count/ties.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cpmpy as cp
from pddl_plus_parser.models import Domain, Observation
from utilities import NegativePreconditionPolicy

from benchmark.backfill_anchored_solve_cap import frozen_fold_trajectories, read_anchored_config
from benchmark.backfill_common import is_cell_dir, parse_cell_name, resolve_data_dir, resolve_problem_dir
from benchmark.backfill_nogt_s0 import frozen_observations_dir
from benchmark.experiment_running_helpers.learning_helpers import _prepare_milp_driver_inputs
from src.milp.converter import build_ps_domain
from src.plan_denoising.milp_denoiser.config import PisamMilpConfig
from src.plan_denoising.milp_denoiser.loop import _solve_subset, _subset_gt, _TraceCache, model_hash
from src.plan_denoising.milp_denoiser.single_round import _learn_with_pisam
from src.plan_denoising.milp_denoiser.trajectory_extraction import extract_repaired_observations

UNOBSERVED_PROB = 0.5
OPTIMAL_STATUS = "ExitStatus.OPTIMAL"
UNSATISFIABLE_STATUS = "ExitStatus.UNSATISFIABLE"

STATUS_TIED = "tied"
STATUS_UNIQUE = "unique"
STATUS_NOT_OPTIMAL = "not_optimal"
STATUS_UNDETERMINED = "undetermined"
STATUS_UNSOLVED = "unsolved"

_RATES_PATTERN = re.compile(r"mask=([\d.]+)__noise=([\d.]+)")


@dataclass(frozen=True)
class TieSample:
    """The outcome of the tie test on one sampled subset."""

    domain: str
    experiment: str
    cell: str
    mask: Optional[float]
    noise: Optional[float]
    subset: Tuple[int, ...]
    status: str
    repair_cost: Optional[int] = None
    solve_seconds: Optional[float] = None
    second_solve_seconds: Optional[float] = None
    observed_values: Optional[int] = None
    values_differing: Optional[int] = None
    model_changed: Optional[bool] = None


@dataclass(frozen=True)
class CellInputs:
    """What one cell contributes to every subset solved from it."""

    partial_domain: Domain
    observations: Sequence[Observation]
    gt_states_by_obs: Optional[Dict[int, Set[int]]]
    negative_preconditions_policy: NegativePreconditionPolicy
    object_types_by_obs: Optional[Dict[int, Dict[str, str]]]


def observed_literals(encoder: Any) -> List[Tuple[Any, bool]]:
    """Every observed state variable of a solved encoder with its solved value."""
    literals: List[Tuple[Any, bool]] = []
    for position, trace in enumerate(encoder.traces.obs_t):
        for time_index in range(1, trace.step + 2):
            for observed in trace.obs_p.get(time_index, []):
                if observed.prob == UNOBSERVED_PROB:
                    continue
                variable = encoder.hol[(position + 1, time_index, observed.proposition)]
                literals.append((variable, bool(variable.value())))
    return literals


def require_other_optimum(encoder: Any, literals: Sequence[Tuple[Any, bool]]) -> None:
    """Constrain a solved encoder to its optimal objective and a different observed assignment."""
    optimum = int(round(encoder.solve_stats["objective_value"]))
    encoder.model += encoder.model.objective_ >= optimum
    encoder.model += cp.any([~variable if value else variable for variable, value in literals])


def learned_model_hash(encoder: Any, subset: Sequence[int], inputs: CellInputs, seed: int) -> Tuple[str, int]:
    """PI-SAM's model hash for the encoder's current solution, and that solution's repair cost."""
    extraction = extract_repaired_observations(encoder, [inputs.observations[i] for i in subset])
    domain, _conflicts, _report = _learn_with_pisam(
        inputs.partial_domain,
        list(extraction.observations),
        _subset_gt(inputs.gt_states_by_obs, subset),
        inputs.negative_preconditions_policy,
        seed,
    )
    return model_hash(domain), extraction.repair_cost


def tie_test(
    subset: Sequence[int], inputs: CellInputs, cache: _TraceCache, ps_domain: Any,
    config: PisamMilpConfig, time_limit: int,
) -> Dict[str, Any]:
    """Solve one subset, then look for a second repair of the same cost."""
    gt_states = inputs.gt_states_by_obs or {}
    traces = [cache.trace(i, inputs.observations[i], gt_states.get(i)) for i in subset]
    encoder, solved = _solve_subset(ps_domain, traces, None, None, config, time_limit)
    outcome: Dict[str, Any] = {"solve_seconds": encoder.solve_stats.get("solve_time_seconds")}
    if not solved:
        return {**outcome, "status": STATUS_UNSOLVED}
    first_hash, repair_cost = learned_model_hash(encoder, subset, inputs, config.seed)
    outcome["repair_cost"] = repair_cost
    if encoder.solve_stats["exit_status"] != OPTIMAL_STATUS:
        return {**outcome, "status": STATUS_NOT_OPTIMAL}

    literals = observed_literals(encoder)
    outcome["observed_values"] = len(literals)
    require_other_optimum(encoder, literals)
    found = encoder.solve(time_limit=time_limit)
    outcome["second_solve_seconds"] = encoder.solve_stats.get("solve_time_seconds")
    if not found:
        unsatisfiable = encoder.solve_stats["exit_status"] == UNSATISFIABLE_STATUS
        return {**outcome, "status": STATUS_UNIQUE if unsatisfiable else STATUS_UNDETERMINED}

    second_hash, _cost = learned_model_hash(encoder, subset, inputs, config.seed)
    return {
        **outcome,
        "status": STATUS_TIED,
        "values_differing": sum(bool(variable.value()) != value for variable, value in literals),
        "model_changed": second_hash != first_hash,
    }


def load_cell_inputs(cell: Path, frozen_dir: Path, problem_dir: Path) -> CellInputs:
    """The cell's frozen observations as the loop's driver would receive them."""
    fold_info = json.loads((cell / "fold_info.json").read_text())
    trajectories = frozen_fold_trajectories(frozen_dir.resolve(), problem_dir, fold_info, cell.name)
    prepared = _prepare_milp_driver_inputs(
        cell / "domain_reference.pddl", trajectories, None, None, None, tag="TIE-COUNT",
    )
    return CellInputs(
        partial_domain=prepared["partial_domain"],
        observations=prepared["observations"],
        gt_states_by_obs=prepared["gt_states_by_obs"],
        negative_preconditions_policy=prepared["negative_preconditions_policy"],
        object_types_by_obs=prepared["object_types_by_obs"],
    )


def sample_cell(
    cell: Path, problem_dir: Path, config: PisamMilpConfig,
    n_samples: int, time_limit: int, seed: int,
) -> List[TieSample]:
    """Run the tie test on ``n_samples`` random subsets of one cell."""
    experiment = cell.parent.parent
    rates = _RATES_PATTERN.search(experiment.name)
    with frozen_observations_dir(cell) as frozen_dir:
        if frozen_dir is None:
            raise FileNotFoundError(f"{cell} has no original_observations/ and no tarball of it")
        inputs = load_cell_inputs(cell, frozen_dir, problem_dir)

    gt_states = config.resolve_gt_states(inputs.gt_states_by_obs)
    inputs = replace(inputs, gt_states_by_obs=gt_states)
    ps_domain = build_ps_domain(inputs.partial_domain)
    cache = _TraceCache(ps_domain, inputs.partial_domain, config.gt_anchoring, inputs.object_types_by_obs)
    subset_size = config.subset_size.resolve(len(inputs.observations))
    rng = random.Random(seed)

    samples: List[TieSample] = []
    for _ in range(n_samples):
        subset = tuple(sorted(rng.sample(range(len(inputs.observations)), subset_size)))
        outcome = tie_test(subset, inputs, cache, ps_domain, config, time_limit)
        samples.append(TieSample(
            domain=experiment.parent.name,
            experiment=experiment.name,
            cell=cell.name,
            mask=float(rates.group(1)) if rates else None,
            noise=float(rates.group(2)) if rates else None,
            subset=subset,
            **outcome,
        ))
        print(f"  {cell.name} {subset}: {outcome['status']} "
              f"cost={outcome.get('repair_cost')} solve={outcome.get('solve_seconds')}s")
    return samples


def select_cells(experiment_dirs: Iterable[Path], num_trajs: int, folds: Optional[Set[int]]) -> List[Path]:
    """The cells of the given experiments at one training-set size."""
    cells: List[Path] = []
    for experiment in experiment_dirs:
        for cell in sorted((experiment / "testing").iterdir()):
            parsed = parse_cell_name(cell.name) if is_cell_dir(cell) else None
            if parsed is None:
                continue
            fold, size, gt_rate = parsed
            if size == num_trajs and gt_rate == 0 and (folds is None or fold in folds):
                cells.append(cell)
    return cells


def append_rows(out_path: Path, samples: Sequence[TieSample]) -> None:
    """Append one JSON line per sample."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as handle:
        for sample in samples:
            handle.write(json.dumps(asdict(sample)) + "\n")


def summarise(out_path: Path) -> None:
    """Print tie shares by domain and noise rate from a results file."""
    groups: Dict[Tuple[str, Optional[float]], List[dict]] = defaultdict(list)
    for line in out_path.read_text().splitlines():
        row = json.loads(line)
        groups[(row["domain"], row["noise"])].append(row)
    print(f"{'domain':12s} {'noise':>5s} {'n':>5s} {'decided':>8s} {'tied':>6s} {'unique':>7s} "
          f"{'undeterm.':>9s} {'tied%':>6s} {'model changed% of tied':>23s} {'median values differing':>24s}")
    for (domain, noise), rows in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] or 0.0)):
        tied = [r for r in rows if r["status"] == STATUS_TIED]
        unique = [r for r in rows if r["status"] == STATUS_UNIQUE]
        undetermined = [r for r in rows if r["status"] == STATUS_UNDETERMINED]
        decided = len(tied) + len(unique)
        tied_share = f"{100 * len(tied) / decided:.0f}" if decided else "n/a"
        changed = f"{100 * sum(r['model_changed'] for r in tied) / len(tied):.0f}" if tied else "n/a"
        differing = sorted(r["values_differing"] for r in tied)
        median = str(differing[len(differing) // 2]) if differing else "n/a"
        print(f"{domain:12s} {noise!s:>5s} {len(rows):5d} {decided + len(undetermined):8d} {len(tied):6d} "
              f"{len(unique):7d} {len(undetermined):9d} {tied_share:>6s} {changed:>23s} {median:>24s}")


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment-dir", nargs="+", default=[], help="Experiment directories or globs.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Corpus root, when run_params.json names another machine's path.")
    parser.add_argument("--milp-config", type=Path, default=None, help="YAML holding the pisam_milp block.")
    parser.add_argument("--num-trajs", type=int, default=100, help="Training-set size of the cells to sample from.")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="Folds to include; all when omitted.")
    parser.add_argument("--samples", type=int, default=20, help="Subsets per cell.")
    parser.add_argument("--solve-time-limit", type=int, default=60, help="Cap of one solve, in seconds.")
    parser.add_argument("--seed", type=int, default=42, help="Seed of the subset sampler.")
    parser.add_argument("--out", type=Path, required=True, help="JSONL results file (appended to).")
    parser.add_argument("--summary", action="store_true", help="Print the summary of --out and exit.")
    return parser


def main() -> None:
    """Run the tie test on the selected cells, or summarise a results file."""
    args = build_parser().parse_args()
    if args.summary:
        summarise(args.out)
        return

    config = read_anchored_config(args.milp_config)
    experiments = [Path(match) for pattern in args.experiment_dir for match in sorted(glob.glob(pattern))]
    for experiment in experiments:
        data_dir, source = resolve_data_dir(experiment, args.data_dir)
        if data_dir is None or not data_dir.is_dir():
            raise FileNotFoundError(f"{experiment}: data_dir ({source}) not found: {data_dir}; pass --data-dir")
        problem_dir = resolve_problem_dir(experiment, data_dir)
        folds = set(args.folds) if args.folds else None
        for cell in select_cells([experiment], args.num_trajs, folds):
            print(f"[{experiment.parent.name}] {experiment.name} / {cell.name}")
            samples = sample_cell(cell, problem_dir, config, args.samples, args.solve_time_limit, args.seed)
            append_rows(args.out, samples)
    summarise(args.out)


if __name__ == "__main__":
    main()
