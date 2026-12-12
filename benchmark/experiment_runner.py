"""Single-experiment runner for PDDL action model learning.

Runs cross-validation experiments on generated trajectory data, evaluating
learned models against a reference domain file. Drives one experiment
(one domain, one data source) per invocation. For config-driven batch runs
over multiple domains / noise configs, see benchmark/benchmark_runner.py.

Usage:
    python -m benchmark.experiment_runner \\
        --domain blocks \\
        --data-dir benchmark/data/blocksworld/multi_problem_...

    The --domain arg is a key from config.yaml (blocks, hanoi, npuzzle, etc.).
    The --data-dir arg is the experiment directory output by data_generator.py.
"""

import argparse
import json
import sys
import time
from concurrent.futures import as_completed, ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from amlgym.metrics import print_metrics

from benchmark.algorithms import (
    available_algorithms,
    cdps_family_names,
    resolve_algorithms,
)
from benchmark.baselines.regime import DegradationRegime, gate_baselines
from benchmark.evaluation.correlation_analysis import aggregate_correlation_tables
from benchmark.experiment_running_helpers.data_source import DataSource, ImageDataSource, SimulatedDataSource
from benchmark.experiment_running_helpers.normalize import normalize_experiment_data
from benchmark.experiment_running_helpers.run_fold import run_single_fold
from benchmark.evaluation.test_states_generator import TestStatesRule
from benchmark.experiment_running_helpers.resume import (
    fold_instance_dir,
    run_params_conflicts,
    try_load_fold_result,
)
from src.observation_degradation.masking import MaskingType
from src.utils.corpus_layout import IMAGE_POOL_SUBPATH, POOL_SUBPATH, pool_problem_dirs
from src.utils.corpus_variant import write_experiment_variant
from src.utils.gt_setup import GtSetup
from src.observation_degradation.noising import NoisingType
from src.milp.converter import GtAnchoring
from src.plan_denoising.milp_denoiser.config import PisamMilpConfig
from src.utils.atomic_json import read_json_or_none, write_json_atomic
from src.utils.config import load_config


# ── Paths (derived, not hardcoded) ──────────────────────────────────────
benchmark_path = Path(__file__).resolve().parent
project_root = benchmark_path.parent


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def _resolve_experiment_paths(
    data_dir: Path,
    experiment_name: Optional[str],
    domain_name: str,
    default_evaluation_results_dir: Optional[Path],
    pool_subpath: Path,
) -> tuple[Path, Path, Path, Optional[Path]]:
    """Return (data_dir, trajectories_dir, testing_dir, evaluation_results_dir).

    ``pool_subpath`` is the pool the data source reads: ``IMAGE_POOL_SUBPATH``
    for an image run, ``POOL_SUBPATH`` for a simulated one.
    """
    trajectories_dir = data_dir / pool_subpath

    if experiment_name:
        experiment_root = benchmark_path / 'running_results' / domain_name / experiment_name
        return data_dir, trajectories_dir, experiment_root / 'testing', experiment_root / 'evaluation_results'

    return data_dir, trajectories_dir, data_dir / 'testing', default_evaluation_results_dir


def _save_run_params(path: Path, run_params: dict, *, skip_if_exists: bool = False) -> None:
    """Write run_params.json, optionally skipping if the file already exists."""
    if skip_if_exists and read_json_or_none(path) is not None:
        return
    write_json_atomic(path, run_params)
    print(f"Saved run params to: {path}")


def _resolve_domain_config(domain_key: str) -> dict:
    """Load domain configuration from config.yaml.

    Returns dict with:
        display_name: str  — benchmark display name (e.g. "blocksworld")
        domain_ref_path: Path — reference domain file for evaluation metrics
    """
    config = load_config()
    domain_config = config["domains"].get(domain_key)
    if domain_config is None:
        available = list(config["domains"].keys())
        raise ValueError(f"Unknown domain '{domain_key}'. Available: {available}")

    # eval_domain_file is the reference domain for evaluation (may differ from
    # the source domain file used for data generation).
    eval_domain_file = domain_config.get("eval_domain_file")
    if eval_domain_file:
        domain_ref_path = project_root / eval_domain_file
    else:
        # Fall back to the source domain file
        domain_ref_path = project_root / domain_config["domain_file"]

    return {
        "display_name": domain_config.get("display_name", domain_key),
        "domain_ref_path": domain_ref_path,
        "domain_file": project_root / domain_config["domain_file"],
    }


# =============================================================================
# MAIN EXPERIMENT LOOP
# =============================================================================
#: The MILP anchoring modes that fix exactly the states a setup gives.
MILP_ANCHORING_BY_SETUP = {
    GtSetup.NONE: (GtAnchoring.NONE,),
    GtSetup.INIT: (GtAnchoring.INIT_ONLY,),
    GtSetup.FINAL: (GtAnchoring.GT_STATES_ONLY,),
    GtSetup.INIT_FINAL: (GtAnchoring.ALL_GT_STATES, GtAnchoring.GT_STATES_ONLY),
}


def _gt_setup_params(
    data_source: DataSource, pisam_milp_configs: Optional[List[PisamMilpConfig]]
) -> Dict[str, str]:
    """The ``gt_setup`` run parameter of a non-default setup; empty under ``init``.

    Raises:
        ValueError: if a MILP arm's ``gt_anchoring`` fixes other states than
            the setup gives.
    """
    gt_setup = getattr(data_source, "gt_setup", GtSetup.INIT)
    if gt_setup is GtSetup.INIT:
        return {}
    allowed = MILP_ANCHORING_BY_SETUP[gt_setup]
    for config in pisam_milp_configs or []:
        if config.gt_anchoring not in allowed:
            raise ValueError(
                f"gt_setup '{gt_setup.value}' needs pisam_milp.gt_anchoring in "
                f"{[a.value for a in allowed]}; got '{config.gt_anchoring.value}'"
            )
    return {"gt_setup": gt_setup.value}


def main(
    domain_key: str,
    data_dir: Path,
    data_source: DataSource,
    n_folds: int = 5,
    cv_scheme: str = "montecarlo",
    folds: Optional[List[int]] = None,
    num_trajectories_list: List[int] = None,
    gt_rate_percentages: List[int] = None,
    frame_axiom_mode: str = "after_gt_only",
    learning_timeout_seconds: int = 180,
    planning_timeout_seconds: int = 60,
    fluent_patch_cost: float = 1.0,
    fluent_patch_weight: float = 1.0,
    model_patch_cost: float = 1.0,
    model_constraint_weight: float = 0.0,
    max_search_nodes: int = None,
    search_mode: str = "dfs",
    node_choosing_strategy: str = "model_patch_first",
    conflict_group_strategy: str = "most_observations",
    fluent_branch_mode: str = "group",
    experiment_name: str = None,
    normalize: bool = True,
    force_normalize: bool = False,
    baselines: list = None,
    run_cdps: bool = True,
    run_cdps_anchored: bool = False,
    run_pisam_milp: bool = False,
    run_pisam_milp_loop: bool = False,
    pisam_milp_configs: Optional[List[PisamMilpConfig]] = None,
    events_tracing: bool = False,
    resume: bool = False,
    skipped_baselines: Optional[dict] = None,
    test_states_rule: Optional[str] = None,
):
    """Run benchmark experiments on a single domain.

    Args:
        domain_key: Config key from config.yaml (e.g. "blocksworld", "hanoi").
        data_dir: Path to the experiment data directory (output of data_generator.py).
        data_source: DataSource instance controlling where observations come from.
            Use ImageDataSource() for real image-pipeline data (pre-generated files)
            or SimulatedDataSource(...) for synthetic in-memory noise injection.
        n_folds: Number of cross-validation folds (defines the CV split).
        cv_scheme: How each fold's train/test split is drawn —
            'montecarlo' (an independent 80/20 split per fold, test sets
            overlap) or 'kfold' (disjoint test stripes, each problem
            tested exactly once). See run_fold.cv_split.
        folds: Optional subset of fold indices to run (e.g. [2]). None runs
            all folds 0..n_folds-1. The CV split itself is still defined by
            n_folds, so results are identical to a full run restricted to
            these folds — this is what lets a SLURM array run each fold as
            an independent job against the same experiment directory.
        num_trajectories_list: List of trajectory counts to evaluate.
        gt_rate_percentages: List of GT injection rates (0 = baseline).
        frame_axiom_mode: "after_gt_only" or "all_states".
        normalize: Run normalization pre-processing before evaluation.
        force_normalize: Re-normalize even if normalized data exists.
        resume: Skip fold instances that already completed (a fold_result.json
            marker exists), reloading their rows so reports stay complete.
            Strictly aborts if the current config conflicts with the saved
            run_params.json of the experiment being resumed.
        skipped_baselines: ``{baseline name: reason}`` for the arms the
            regime gate kept out of this cell; recorded in run_params.json so
            the manifest says which arms were absent on purpose.
        test_states_rule: The S_test rule (``TestStatesRule`` value) for folds
            whose test states are not on disk yet; ``None`` is the generator's default.
    """
    if num_trajectories_list is None:
        num_trajectories_list = [3, 4, 5, 6, 7, 8]
    if gt_rate_percentages is None:
        gt_rate_percentages = [0]

    # Resolve which folds to run (None → all folds of the CV split).
    fold_list = list(range(n_folds)) if folds is None else sorted(set(folds))
    out_of_range = [f for f in fold_list if f < 0 or f >= n_folds]
    if out_of_range:
        raise ValueError(
            f"folds {out_of_range} out of range for n_folds={n_folds} "
            f"(valid: 0..{n_folds - 1})"
        )

    # Print metrics banner (was previously a module-level side effect)
    print_metrics()

    # Load domain configuration from config.yaml
    domain_info = _resolve_domain_config(domain_key)
    display_domain_name = domain_info["display_name"]
    domain_ref_path = domain_info["domain_ref_path"]
    domain_file = domain_info["domain_file"]

    # Validate data dir exists
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # ── Normalization (image pipeline only) ─────────────────────────────
    if normalize and isinstance(data_source, ImageDataSource):
        print("\n" + "=" * 80)
        print("NORMALIZATION PRE-PROCESSING")
        print("=" * 80)
        try:
            norm_trajs_dir, norm_domain_file = normalize_experiment_data(
                data_dir, domain_file, force=force_normalize,
            )
            # Use normalized data for evaluation
            domain_ref_path = norm_domain_file
        except ValueError as e:
            print(f"\n  ⚠ Normalization failed: {e}")
            print("  Continuing with unnormalized data...")
            norm_trajs_dir = None
    else:
        norm_trajs_dir = None

    all_results = []

    # ── Resolve paths ────────────────────────────────────────────────────
    if experiment_name:
        evaluation_results_dir = None  # set inside the loop
    else:
        evaluation_results_dir = benchmark_path / 'data' / 'evaluation_results'
        evaluation_results_dir.mkdir(parents=True, exist_ok=True)

    pool_subpath = IMAGE_POOL_SUBPATH if isinstance(data_source, ImageDataSource) else POOL_SUBPATH
    data_dir_resolved, trajectories_dir, testing_dir, evaluation_results_dir = \
        _resolve_experiment_paths(data_dir, experiment_name, display_domain_name,
                                  evaluation_results_dir, pool_subpath)

    # Use normalized trajectories dir if available
    if norm_trajs_dir is not None:
        trajectories_dir = norm_trajs_dir

    if experiment_name:
        evaluation_results_dir = evaluation_results_dir  # already set by _resolve

    # ── Persist run params ───────────────────────────────────────────────
    run_params = {
        "timestamp": datetime.now().isoformat(),
        "domain_key": domain_key,
        "display_domain_name": display_domain_name,
        "data_dir": str(data_dir),
        "experiment_name": experiment_name,
        "n_folds": n_folds,
        "cv_scheme": cv_scheme,
        "folds": fold_list,
        "num_trajectories_list": num_trajectories_list,
        "gt_rate_percentages": gt_rate_percentages,
        "frame_axiom_mode": frame_axiom_mode,
        "learning_timeout_seconds": learning_timeout_seconds,
        "planning_timeout_seconds": planning_timeout_seconds,
        "fluent_patch_cost": fluent_patch_cost,
        "fluent_patch_weight": fluent_patch_weight,
        "model_patch_cost": model_patch_cost,
        "model_constraint_weight": model_constraint_weight,
        "max_search_nodes": max_search_nodes,
        "search_mode": search_mode,
        "node_choosing_strategy": node_choosing_strategy,
        "conflict_group_strategy": conflict_group_strategy,
        "fluent_branch_mode": fluent_branch_mode,
        "run_cdps": run_cdps,
        "run_cdps_anchored": run_cdps_anchored,
        "run_pisam_milp": run_pisam_milp,
        "run_pisam_milp_loop": run_pisam_milp_loop,
        "algorithms": cdps_family_names(
            run_cdps, run_cdps_anchored, run_pisam_milp, run_pisam_milp_loop,
            pisam_milp_configs,
        ) + [r.row_name(domain_ref_path) for r in (baselines or [])],
        "normalized": norm_trajs_dir is not None,
        "test_states_rule": TestStatesRule.parse(test_states_rule).value,
        "data_source_type": type(data_source).__name__,
        **_gt_setup_params(data_source, pisam_milp_configs),
        "baseline_params": {
            r.row_name(domain_ref_path): r.run_params() for r in (baselines or [])
        },
        "skipped_baselines": dict(skipped_baselines or {}),
    }
    # Simulated-only run context (image runs leave these absent).
    if isinstance(data_source, SimulatedDataSource):
        run_params["p_mask"] = data_source.masking_p
        run_params["p_noise"] = data_source.noising_p
        run_params["masking_strategy"] = data_source.masking_strategy.value
        run_params["noising_strategy"] = data_source.noising_strategy.value
        run_params["simulation_seed"] = data_source.seed
    if evaluation_results_dir is not None:
        run_params_path = evaluation_results_dir / "run_params.json"
        existing_params = read_json_or_none(run_params_path) if resume else None
        if existing_params is not None:
            conflicts = run_params_conflicts(existing_params, run_params)
            if conflicts:
                details = "\n".join(
                    f"    {k}: saved={existing_params.get(k)!r} current={run_params.get(k)!r}"
                    for k in conflicts
                )
                raise ValueError(
                    f"Cannot resume experiment {experiment_name!r}: current config "
                    f"conflicts with the saved run_params.json:\n{details}\n"
                    f"  Revert the config or use a fresh experiment name."
                )
            _save_run_params(run_params_path, run_params, skip_if_exists=True)
        else:
            _save_run_params(run_params_path, run_params)
        if isinstance(data_source, ImageDataSource):
            write_experiment_variant(evaluation_results_dir, data_dir, data_source.gt_setup)

    # ── Validate problem directories ─────────────────────────────────────
    testing_dir.mkdir(parents=True, exist_ok=True)

    problem_dirs = pool_problem_dirs(trajectories_dir)
    n_problems = len(problem_dirs)

    if n_problems < 2:
        raise ValueError(
            f"Domain {display_domain_name} has too few problems ({n_problems}) "
            f"for 80/20 CV in {trajectories_dir}."
        )

    print(f"\nValidating {n_problems} problem directories...")
    invalid_dirs = []
    for prob_dir in problem_dirs:
        problem_pddl_path = prob_dir / f"{prob_dir.name}.pddl"
        if not problem_pddl_path.exists():
            pddl_files = list(prob_dir.glob("*.pddl"))
            if not pddl_files:
                invalid_dirs.append(prob_dir.name)

    if invalid_dirs:
        raise ValueError(
            f"Domain {display_domain_name} has {len(invalid_dirs)} problem directories "
            f"without PDDL files:\n  {invalid_dirs}\n"
            f"Expected naming: {{problem_dir_name}}/{{problem_dir_name}}.pddl"
        )

    print(f"✓ All {n_problems} problem directories validated")

    # ── Print experiment info ────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print(f"Domain: {display_domain_name} (config key: {domain_key})")
    print(f"Data dir: {data_dir}")
    print(f"Total problems: {n_problems}")
    print(f"Number of trajectories: {num_trajectories_list}")
    print(f"GT rates: {gt_rate_percentages}")
    print(f"Frame axiom mode: {frame_axiom_mode}")
    print(f"Learning timeout: {learning_timeout_seconds}s")
    print(f"Planning timeout: {planning_timeout_seconds}s")
    print(
        f"Denoising params: fluent_cost={fluent_patch_cost}, "
        f"fluent_weight={fluent_patch_weight}, "
        f"model_cost={model_patch_cost}, "
        f"model_constraint_weight={model_constraint_weight}, "
        f"max_search_nodes={max_search_nodes if max_search_nodes is not None else 'unlimited'}, "
        f"search_mode={search_mode}, "
        f"node_choosing_strategy={node_choosing_strategy}, "
        f"conflict_group_strategy={conflict_group_strategy}, "
        f"fluent_branch_mode={fluent_branch_mode}"
    )
    print(f"CV folds: {n_folds} (running: {fold_list})")
    if skipped_baselines:
        gated = ", ".join(f"{name} ({why})" for name, why in skipped_baselines.items())
        print(f"Baselines gated out of this cell: {gated}")
    print(f"{'=' * 80}\n")

    # One-time data source setup (pre-generates files for ImageDataSource; no-op for SimulatedDataSource)
    data_source.setup(problem_dirs, domain_ref_path, gt_rate_percentages, frame_axiom_mode)

    # ── Experiment loop ──────────────────────────────────────────────────
    for num_trajectories in num_trajectories_list:
        print(f"\n{'='*60}\nNUMBER OF TRAJECTORIES = {num_trajectories}\n{'='*60}")

        for gt_rate in gt_rate_percentages:
            gt_info = f"GT rate: {gt_rate}%" if gt_rate > 0 else "Baseline (GT only at t=0)"
            print(f"\n{'-'*60}\n{gt_info}\n{'-'*60}")

            with ProcessPoolExecutor(max_workers=len(fold_list)) as executor:
                futures = []
                for fold in fold_list:
                    if resume:
                        cached = try_load_fold_result(
                            fold_instance_dir(testing_dir, fold, num_trajectories, gt_rate)
                        )
                        if cached is not None:
                            all_results.extend(cached)
                            print(f"  [RESUME] fold {fold} already complete — skipping")
                            continue
                    fold_kwargs = dict(
                        fold=fold,
                        problem_dirs=problem_dirs,
                        n_problems=n_problems,
                        num_trajectories=num_trajectories,
                        gt_rate=gt_rate,
                        domain_ref_path=domain_ref_path,
                        testing_dir=testing_dir,
                        bench_name=display_domain_name,
                        data_source=data_source,
                        conflict_search_timeout=learning_timeout_seconds,
                        planning_timeout=planning_timeout_seconds,
                        fluent_patch_cost=fluent_patch_cost,
                        fluent_patch_weight=fluent_patch_weight,
                        model_patch_cost=model_patch_cost,
                        model_constraint_weight=model_constraint_weight,
                        max_search_nodes=max_search_nodes,
                        search_mode=search_mode,
                        node_choosing_strategy=node_choosing_strategy,
                        conflict_group_strategy=conflict_group_strategy,
                        fluent_branch_mode=fluent_branch_mode,
                        n_folds=n_folds,
                        cv_scheme=cv_scheme,
                        frame_axiom_mode=frame_axiom_mode,
                        baselines=baselines,
                        run_cdps=run_cdps,
                        run_cdps_anchored=run_cdps_anchored,
                        run_pisam_milp=run_pisam_milp,
                        run_pisam_milp_loop=run_pisam_milp_loop,
                        pisam_milp_configs=pisam_milp_configs,
                        events_tracing=events_tracing,
                        test_states_rule=test_states_rule,
                    )
                    future = executor.submit(run_single_fold, **fold_kwargs)
                    futures.append(future)

                n_total_jobs = len(futures)
                print(f"  [MAIN] {n_total_jobs} fold tasks submitted, waiting for completion...")

                completed_count = 0
                start_time = time.time()
                per_job_timeout = learning_timeout_seconds * 2
                batch_timeout = n_total_jobs * per_job_timeout

                try:
                    for future in as_completed(futures, timeout=batch_timeout):
                        try:
                            results_list = future.result(timeout=per_job_timeout)
                            completed_count += 1
                            elapsed = time.time() - start_time

                            fold_num = results_list[0]['fold'] if results_list else '?'
                            all_results.extend(results_list)

                            print(f"  [MAIN] Job {completed_count}/{n_total_jobs} completed "
                                  f"(fold {fold_num}) after {elapsed:.1f}s")
                        except TimeoutError:
                            print(f"TIMEOUT: a job exceeded the per-job limit ({per_job_timeout}s); "
                                  f"completed so far: {completed_count}/{n_total_jobs}")
                        except Exception as e:
                            print(f"ERROR in a job: {e}")
                            import traceback
                            traceback.print_exc()
                except TimeoutError:
                    # Batch-level timeout raised at the for-statement by as_completed:
                    # keep whatever already completed instead of discarding all results.
                    print(f"BATCH TIMEOUT after {batch_timeout}s: "
                          f"{completed_count}/{n_total_jobs} jobs completed; keeping their results")

            print(f"✓ All {n_total_jobs} jobs for num_trajectories={num_trajectories}, gt_rate={gt_rate}% completed")

        completed_numtrajs = sorted(set(r['num_trajectories'] for r in all_results))
        print(f"\n✓ All folds for num_trajectories={num_trajectories} completed "
              f"(num_trajectories so far: {completed_numtrajs})")

    # ── Cross-fold correlation analysis ──────────────────────────────────
    print("\n" + "=" * 80)
    print("CROSS-FOLD CORRELATION ANALYSIS")
    print("=" * 80)

    if testing_dir.exists():
        fold_dirs = sorted(
            d for d in testing_dir.iterdir()
            if d.is_dir() and d.name.startswith("fold")
            and (d / "correlation_analysis.json").exists()
        )

        if fold_dirs:
            corr_output = evaluation_results_dir / f"correlation_{display_domain_name}"
            corr_result = aggregate_correlation_tables(fold_dirs, corr_output)
            print(f"  {display_domain_name}: {corr_result['n']} data points, output → {corr_output.name}/")
        else:
            print(f"  {display_domain_name}: no per-fold correlation tables found, skipping.")
    else:
        print(f"  {display_domain_name}: testing dir not found, skipping correlation.")

    # ── Final summary ────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 80)
    print(f"\nTotal result rows: {len(all_results)}")
    if evaluation_results_dir is not None:
        print(f"\nAll evaluation results saved to: {evaluation_results_dir}")
        print("Generate the report with: "
              "python -m benchmark.evaluation.experiment_report <experiment_dir>")


# =============================================================================
# CLI
# =============================================================================

def _parse_int_list(value: str) -> List[int]:
    """Parse a comma-separated list of ints, e.g. '3,4,5,6,7,8'."""
    return [int(x.strip()) for x in value.split(',')]


if __name__ == "__main__":
    # Load config for domain validation
    _config = load_config()
    _available_domains = list(_config["domains"].keys())

    parser = argparse.ArgumentParser(
        description='Run PDDL action model learning benchmark',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python -m benchmark.experiment_runner \\\n"
            "    --domain blocks \\\n"
            "    --data-dir benchmark/data/blocksworld/multi_problem_...\n"
        ),
    )

    # ── Required arguments ───────────────────────────────────────────────
    parser.add_argument(
        '--domain', type=str, required=True,
        choices=_available_domains,
        help=f'Domain config key ({", ".join(_available_domains)})',
    )
    parser.add_argument(
        '--data-dir', type=str, required=True,
        help='Path to the experiment data directory (output of data_generator.py)',
    )

    # ── Experiment parameters ────────────────────────────────────────────
    parser.add_argument('--n-folds', type=int, default=5,
                        help='Number of cross-validation folds (default: 5)')
    parser.add_argument('--folds', type=str, default=None,
                        help='Comma-separated subset of fold indices to run (e.g. "2" or "0,3"). '
                             'Default: all folds 0..n_folds-1. The CV split is still defined by '
                             '--n-folds; use this to run folds as independent cluster jobs.')
    parser.add_argument('--num-trajectories', type=str, default='3,4,5,6,7,8',
                        help='Comma-separated trajectory counts to evaluate (default: 3,4,5,6,7,8)')
    parser.add_argument('--gt-rates', type=str, default='0',
                        help='Comma-separated GT injection rates in %% (default: 0)')
    parser.add_argument('--frame-axiom-mode', type=str, default='after_gt_only',
                        choices=['after_gt_only', 'all_states'],
                        help='Frame axiom propagation mode (default: after_gt_only)')
    parser.add_argument('--learning-timeout-seconds', type=int, default=180,
                        help='Timeout in seconds for denoising conflict search (default: 180)')
    parser.add_argument('--planning-timeout-seconds', type=int, default=60,
                        help='Timeout in seconds for planning during evaluation (default: 60)')

    # ── Conflict search parameters ───────────────────────────────────────
    parser.add_argument('--fluent-patch-cost', type=float, default=1.0,
                        help='Per-patch cost for fluent patches (default: 1.0)')
    parser.add_argument('--fluent-patch-weight', type=float, default=1.0,
                        help='Weight multiplier for fluent patch cost (default: 1.0)')
    parser.add_argument('--model-patch-cost', type=float, default=1.0,
                        help='Per-patch cost for model patches/constraints (default: 1.0)')
    parser.add_argument('--model-constraint-weight', type=float, default=0.0,
                        help='Weight multiplier for model constraint cost (default: 0.0)')
    parser.add_argument('--max-search-nodes', type=int, default=0,
                        help='Max conflict-search nodes; <=0 means unlimited')
    parser.add_argument('--search-mode', type=str, default='dfs', choices=['dfs', 'ucs'],
                        help='Conflict-search strategy (default: dfs)')
    parser.add_argument(
        '--node-choosing-strategy', type=str, default='model_patch_first',
        choices=['model_patch_first', 'fluent_patch_first', 'fluent_patch_first_then_model', 'randomized'],
        help='Order strategy for denoising branch children (default: model_patch_first)',
    )
    parser.add_argument(
        '--conflict-group-strategy', type=str, default='most_observations',
        choices=['first', 'largest', 'largest_model_patchable', 'most_observations', 'smallest'],
        help='Which conflict group to resolve first (default: most_observations)',
    )
    parser.add_argument(
        '--fluent-branch-mode', type=str, default='group', choices=['group', 'single'],
        help='Fluent patches per data-fix branch (default: group)',
    )

    # ── Experiment naming ────────────────────────────────────────────────
    parser.add_argument(
        '--experiment-name', type=str, default=None,
        help='Self-contained experiment folder name under benchmark/running_results/{domain}/{name}/',
    )

    # ── Normalization ────────────────────────────────────────────────────
    parser.add_argument('--no-normalize', action='store_true', default=False,
                        help='Skip normalization pre-processing')
    parser.add_argument('--force-normalize', action='store_true', default=False,
                        help='Re-normalize even if normalized data already exists')

    # ── Simulated data source (alternative to image-pipeline files) ──────
    parser.add_argument(
        '--simulated-gt-trajectories', type=str, nargs='+', default=None,
        help='GT trajectory files for SimulatedDataSource (synthetic masking + noise). '
             'Omit to use ImageDataSource (pre-generated image-pipeline files).',
    )
    parser.add_argument('--simulated-masking-p', type=float, default=0.4,
                        help='Masking probability for SimulatedDataSource (default: 0.4)')
    parser.add_argument('--simulated-masking-strategy', type=str, default='percentage',
                        choices=['percentage', 'random'],
                        help='Masking strategy for SimulatedDataSource (default: percentage)')
    parser.add_argument('--simulated-noising-p', type=float, default=0.15,
                        help='Noising probability for SimulatedDataSource (default: 0.15)')
    parser.add_argument('--simulated-noising-strategy', type=str, default='percentage',
                        choices=['percentage', 'random'],
                        help='Noising strategy for SimulatedDataSource (default: percentage)')
    parser.add_argument('--simulated-seed', type=int, default=42,
                        help='Random seed for SimulatedDataSource noise injection (default: 42)')

    # ── Tracing & baselines ──────────────────────────────────────────────
    parser.add_argument('--events-tracing', action='store_true', default=False,
                        help='Enable per-node event tracing during denoising')
    parser.add_argument('--test-states-rule', type=str, default=None,
                        choices=[rule.value for rule in TestStatesRule],
                        help='How S_test treats a walk that reaches the goal early '
                             '(default: plan_only)')
    parser.add_argument('--resume', action='store_true', default=False,
                        help='Skip fold instances that already completed (fold_result.json present)')
    parser.add_argument(
        '--algorithms', type=str, nargs='*', default=['cdps', 'rosame_24'],
        help=f'Algorithms to run (any subset, standalone allowed). '
             f'Available: {", ".join(available_algorithms())}. Default: cdps rosame_24.',
    )
    parser.add_argument(
        '--train-per-trajectory', action=argparse.BooleanOptionalAction, default=True,
        help='Symbolic ROSAME training schedule: per-trajectory (default, matches '
             'the vendored learn_rosame) vs pooled (--no-train-per-trajectory). '
             'Ignored by baselines that do not accept it, ROSAME-I included — it '
             'trains pooled unconditionally, as ICAPS-24 train.py does.',
    )

    args = parser.parse_args()

    # ── Validation ───────────────────────────────────────────────────────
    if args.learning_timeout_seconds <= 0:
        parser.error("--learning-timeout-seconds must be > 0")
    if args.planning_timeout_seconds <= 0:
        parser.error("--planning-timeout-seconds must be > 0")
    if args.fluent_patch_cost < 0:
        parser.error("--fluent-patch-cost must be >= 0")
    if args.fluent_patch_weight < 0:
        parser.error("--fluent-patch-weight must be >= 0")
    if args.model_patch_cost < 0:
        parser.error("--model-patch-cost must be >= 0")
    if args.model_constraint_weight < 0:
        parser.error("--model-constraint-weight must be >= 0")

    max_search_nodes = None if args.max_search_nodes <= 0 else args.max_search_nodes

    # Parse list arguments
    num_trajectories_list = _parse_int_list(args.num_trajectories)
    gt_rate_percentages = _parse_int_list(args.gt_rates)
    folds = _parse_int_list(args.folds) if args.folds else None

    # Resolve data dir (allow relative paths)
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir

    # Algorithms (our CDPS and/or baselines)
    if not args.algorithms:
        parser.error(f"--algorithms requires a value (available: {', '.join(available_algorithms())})")
    try:
        (run_cdps, run_cdps_anchored, run_pisam_milp, run_pisam_milp_loop,
         baseline_runners) = resolve_algorithms(
            args.algorithms, train_per_trajectory=args.train_per_trajectory)
    except ValueError as err:
        parser.error(str(err))
    # The CLI has no `pisam_milp` surface, so the MILP arms run on defaults here;
    # `benchmark_runner` is the path that can configure them.
    selected = cdps_family_names(
        run_cdps, run_cdps_anchored, run_pisam_milp, run_pisam_milp_loop,
    ) + [r.display_name for r in baseline_runners]
    print(f"Algorithms: {', '.join(selected)}")

    # ── Construct data source ─────────────────────────────────────────────
    if args.simulated_gt_trajectories:
        simulated_gt_paths = []
        for p in args.simulated_gt_trajectories:
            path = Path(p).expanduser()
            if not path.is_absolute():
                path = project_root / path
            simulated_gt_paths.append(path.resolve())
        missing = [p for p in simulated_gt_paths if not p.exists()]
        if missing:
            parser.error(
                "Simulated GT trajectory file(s) not found:\n"
                + "\n".join(f"  - {p}" for p in missing)
            )
        data_source = SimulatedDataSource(
            gt_trajectory_paths=simulated_gt_paths,
            masking_strategy=MaskingType(args.simulated_masking_strategy),
            masking_p=args.simulated_masking_p,
            noising_strategy=NoisingType(args.simulated_noising_strategy),
            noising_p=args.simulated_noising_p,
            seed=args.simulated_seed,
        )
        print(f"Data source: SimulatedDataSource ({len(simulated_gt_paths)} GT trajectories)")
        regime = DegradationRegime.simulated(
            args.simulated_masking_p, args.simulated_noising_p, data_dir
        )
    else:
        data_source = ImageDataSource()
        print("Data source: ImageDataSource (pre-generated image-pipeline files)")
        regime = DegradationRegime.image(data_dir)

    baseline_runners, skipped_baselines = gate_baselines(baseline_runners, regime)
    for name, why in skipped_baselines.items():
        print(f"  [GATE] {name} skipped in {regime.describe()}: {why}")

    main(
        domain_key=args.domain,
        data_dir=data_dir,
        data_source=data_source,
        n_folds=args.n_folds,
        folds=folds,
        num_trajectories_list=num_trajectories_list,
        gt_rate_percentages=gt_rate_percentages,
        frame_axiom_mode=args.frame_axiom_mode,
        learning_timeout_seconds=args.learning_timeout_seconds,
        planning_timeout_seconds=args.planning_timeout_seconds,
        fluent_patch_cost=args.fluent_patch_cost,
        fluent_patch_weight=args.fluent_patch_weight,
        model_patch_cost=args.model_patch_cost,
        model_constraint_weight=args.model_constraint_weight,
        max_search_nodes=max_search_nodes,
        search_mode=args.search_mode,
        node_choosing_strategy=args.node_choosing_strategy,
        conflict_group_strategy=args.conflict_group_strategy,
        fluent_branch_mode=args.fluent_branch_mode,
        experiment_name=args.experiment_name,
        normalize=not args.no_normalize,
        force_normalize=args.force_normalize,
        baselines=baseline_runners,
        run_cdps=run_cdps,
        run_cdps_anchored=run_cdps_anchored,
        run_pisam_milp=run_pisam_milp,
        run_pisam_milp_loop=run_pisam_milp_loop,
        events_tracing=args.events_tracing,
        resume=args.resume,
        skipped_baselines=skipped_baselines,
        test_states_rule=args.test_states_rule,
    )
