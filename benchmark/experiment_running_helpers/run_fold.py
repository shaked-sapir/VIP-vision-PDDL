"""
Helper functions for running benchmark experiments.

This module contains the main fold execution logic for the experiment_runner experiments.
"""

import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pddl_plus_parser.lisp_parsers import DomainParser, TrajectoryParser

from benchmark.algorithms import (
    CDPS_ALGORITHM_NAME,
    CDPS_ANCHORED_ALGORITHM_NAME,
    PISAM_MILP_LOOP,
    PISAM_MILP_SINGLE_ROUND,
    pisam_milp_algorithm_name,
    milp_configs_for,
    milp_work_subdir,
)
from benchmark.experiment_running_helpers.cleaned_trajectories import save_patched_observations
from benchmark.experiment_running_helpers.data_source import DataSource
from benchmark.experiment_running_helpers.fold_corruption import record_fold_corruption
from benchmark.experiment_running_helpers.post_process_gt_metrics import run_post_process_gt_metrics
from benchmark.experiment_running_helpers.learning_helpers import (
    learn_cdps,
    learn_pisam_milp_loop,
    learn_pisam_milp_single_round,
)
from benchmark.experiment_running_helpers.result_builders import evaluate_and_build_result
from benchmark.experiment_running_helpers.resume import (
    fold_instance_dir,
    fold_shared_dir,
    save_fold_result,
)
from benchmark.experiment_running_helpers.evaluation import save_learning_metrics
from benchmark.experiment_running_helpers.statistics import count_total_transitions_and_gt
from benchmark.experiment_running_helpers.trajectory_utils import (
    prepare_anchored_fold_trajectories,
    save_fold_metadata,
    update_fold_metadata,
)
from benchmark.evaluation.test_states_generator import generate_predictive_power_test_states
from benchmark.evaluation.multi_solution_evaluator import evaluate_all_solutions
from benchmark.evaluation.correlation_analysis import build_correlation_table
from src.plan_denoising.milp_denoiser.config import PisamMilpConfig, MilpVariant
from src.utils.pddl import ground_observation_completely, observations_equal


def check_trajectories_equal(
    prepared_trajectories: List[Tuple[Path, Path, Path]],
    patched_observations,
    domain_ref_path: Path,
):
    """
    Check whether CDPS's patched observations equal the original input trajectories.

    Args:
        prepared_trajectories: List of (trajectory_path, masking_path, problem_pddl_path).
        patched_observations: List of patched Observation objects from CDPS.
        domain_ref_path: Path to domain file.

    Returns:
        True if all patched observations equal their input, False if any differ,
        None if the check cannot be performed.
    """
    if patched_observations is None or len(patched_observations) != len(prepared_trajectories):
        return None

    domain = DomainParser(domain_ref_path).parse_domain()
    parser = TrajectoryParser(domain)

    for idx, (traj_path, *_) in enumerate(prepared_trajectories):
        original_obs = parser.parse_trajectory(traj_path)
        fully_grounded_original_obs = ground_observation_completely(domain, original_obs)
        if not observations_equal(fully_grounded_original_obs, patched_observations[idx]):
            return False
    return True


def _run_baselines(
    baselines,
    domain_ref_path: Path,
    trajectories: List[Tuple[Path, Path, Path]],
    fold_work_dir: Path,
    bench_name: str,
    fold: int,
    num_trajectories: int,
    gt_rate: int,
    test_problem_paths: List[str],
    null_metrics: dict,
    testing_dir: Path,
    total_transitions: int,
    total_gt_transitions: int,
    conflict_search_timeout: int,
    planning_timeout: int,
    test_states_path_str: str,
) -> List[dict]:
    """Run each baseline runner once on the (degraded) trajectories → result rows."""
    results = []
    if not baselines:
        return results

    for runner in baselines:
        algo_name = runner.row_name(domain_ref_path)
        print(f"  [{algo_name}] Starting {runner.display_name} learning...")

        learn_start = time.perf_counter()
        model, extra_info = runner.learn(
            domain_path=domain_ref_path,
            prepared_trajectories=trajectories,
            work_dir=fold_work_dir,
            timeout_seconds=conflict_search_timeout or 60,
        )
        learn_time = time.perf_counter() - learn_start

        # Persist the learned model so algorithm outputs can be compared directly
        # (mirrors CDPS's conflict_free_models/ artifacts).
        if model:
            baseline_model_dir = fold_work_dir / "baseline_models" / algo_name
            baseline_model_dir.mkdir(parents=True, exist_ok=True)
            (baseline_model_dir / "model.pddl").write_text(model)

        print(f"  [{algo_name}] Evaluating {runner.display_name} model...")
        result = evaluate_and_build_result(
            model, algo_name, bench_name, fold, num_trajectories, gt_rate,
            test_problem_paths, domain_ref_path, testing_dir,
            null_metrics, fold_work_dir,
            total_transitions=total_transitions,
            total_gt_transitions=total_gt_transitions,
            learning_time_seconds=learn_time,
            algorithm_specific={**(extra_info or {}), **runner.factors()},
            planning_timeout=planning_timeout,
            test_states_path=test_states_path_str,
        )
        results.append(result)

    return results


def _milp_specific(report: dict) -> dict:
    """A MILP arm's own diagnostics, flattened for ``algorithm_specific``.

    ``save_learning_metrics`` only knows the search's vocabulary, so the two
    numbers that decide whether a MILP row is trustworthy — did the solver
    prove optimality, and did PI-SAM really see no conflict on T′ (design
    §4.1) — would otherwise be buried in ``learning_metrics.json``.

    Both MILP variants go through here and get the same keys: the loop-only
    ones stay present-but-``None`` for the single round, exactly as the
    search-only keys do for the MILP arms, so every row shares one schema. The
    loop's per-round detail is too large for a result row and lives in
    ``milp_loop_rounds.json`` instead.

    ``milp_repair_cost`` is fold-wide and therefore single-round-only; the loop
    reports ``None`` there and fills ``milp_loop_best_round_repair_cost`` +
    ``..._subset_size`` instead, because its cost covers a subset (see
    ``LoopResult.as_report``). Putting a subset cost in the fold-wide column
    would read as "the loop repaired more cheaply" when it only repaired less.
    """
    milp = report.get("milp") or {}
    extraction = report.get("extraction") or {}
    return {
        "milp_solved": report.get("milp_solved"),
        "milp_exit_status": milp.get("exit_status"),
        "milp_solve_time_seconds": milp.get("solve_time_seconds"),
        "milp_repair_cost": report.get("repair_cost"),
        "pisam_conflicts_on_feasible": report.get("pisam_conflicts_on_feasible"),
        "n_traces_dropped": report.get("n_traces_dropped"),
        "n_unmapped_fluents": extraction.get("n_unmapped_fluents"),
        "milp_loop_rounds": report.get("n_rounds"),
        "milp_loop_rounds_solved": report.get("n_rounds_solved"),
        "milp_loop_rounds_improved": report.get("n_rounds_improved"),
        "milp_loop_rounds_tied": report.get("n_rounds_tied"),
        "milp_loop_mixed_set_conflicts": report.get("n_mixed_set_conflicts"),
        "milp_loop_best_v": report.get("best_v"),
        "milp_loop_best_round": report.get("best_round"),
        "milp_loop_best_round_repair_cost": report.get("best_round_repair_cost"),
        "milp_loop_best_round_subset_size": report.get("best_round_subset_size"),
        "milp_loop_stop_reason": report.get("stop_reason"),
    }


def run_cdps_phase(
    *,
    anchor_endpoints: bool,
    algo_name: str,
    cdps_work_dir: Path,
    trajectories: List[Tuple[Path, Path, Path]],
    gt_source_indices,
    pre_built_observations,
    domain_ref_path: Path,
    testing_dir: Path,
    bench_name: str,
    fold: int,
    num_trajectories: int,
    gt_rate: int,
    test_problem_paths: List[str],
    null_metrics: dict,
    total_transitions: int,
    total_gt_transitions: int,
    conflict_search_timeout: int,
    planning_timeout: int,
    fluent_patch_cost: float,
    fluent_patch_weight: float,
    model_patch_cost: float,
    model_constraint_weight: float,
    max_search_nodes: int,
    search_mode: str,
    node_choosing_strategy: str,
    conflict_group_strategy: str,
    fluent_branch_mode: str,
    events_tracing: bool,
    test_states_path,
    milp_config: Optional[PisamMilpConfig] = None,
) -> Optional[dict]:
    """Run one CDPS-family denoiser → its result row.

    All heavy per-run artifacts (original/final observations, conflict-free
    models, search trace, multi-eval, correlation) are written under
    ``cdps_work_dir``; the non-plain variants pass a nested subdir so they never
    collide with the plain-CDPS artifacts. ``anchor_endpoints`` only labels
    the variant: GT protection is always on in the search, and the anchored
    variant differs upstream (its trajectories embed the final state as GT).

    ``milp_config`` swaps the *denoiser only*: the repairs come from CP-SAT
    solves instead of the conflict search, but the learner (PI-SAM) and every
    downstream step are the same, and ``milp_config.variant`` picks which MILP
    driver runs. Keeping all of them in one function is the point — a row from
    any denoiser is directly comparable, and none can drift into a different
    evaluation path.
    """
    cdps_work_dir.mkdir(parents=True, exist_ok=True)
    test_states_path_str = str(test_states_path)
    use_milp = milp_config is not None
    is_loop = use_milp and milp_config.variant is MilpVariant.LOOP
    try:
        denoiser = "conflict-directed patch search"
        if use_milp:
            denoiser = "multi-round MILP loop" if is_loop else "single-round MILP solve"
        print(f"  [{algo_name}] Starting {denoiser}...")
        if conflict_search_timeout is not None:
            print(f"  [{algo_name}] Using denoising timeout: {conflict_search_timeout}s")
        if use_milp:
            learn_milp = learn_pisam_milp_loop if is_loop else learn_pisam_milp_single_round
            cleaned_model, denoising_report, patched_observations = learn_milp(
                domain_ref_path, trajectories, testing_dir,
                conflict_search_timeout=conflict_search_timeout,
                fold_work_dir=cdps_work_dir,
                milp_config=milp_config,
                pre_built_observations=pre_built_observations,
                gt_source_indices_override=gt_source_indices,
            )
        else:
            cleaned_model, denoising_report, patched_observations = learn_cdps(
                domain_ref_path, trajectories, testing_dir,
                conflict_search_timeout=conflict_search_timeout,
                fold_work_dir=cdps_work_dir,
                fluent_patch_cost=fluent_patch_cost,
                fluent_patch_weight=fluent_patch_weight,
                model_patch_cost=model_patch_cost,
                model_constraint_weight=model_constraint_weight,
                max_search_nodes=max_search_nodes,
                search_mode=search_mode,
                node_choosing_strategy=node_choosing_strategy,
                conflict_group_strategy=conflict_group_strategy,
                fluent_branch_mode=fluent_branch_mode,
                pre_built_observations=pre_built_observations,
                gt_source_indices_override=gt_source_indices,
                anchor_endpoints=anchor_endpoints,
                events_tracing=events_tracing,
            )
        print(f"  [{algo_name}] Denoising complete, saving metrics...")
        lm = save_learning_metrics(cdps_work_dir, denoising_report) or {}

        # CDPS-family extras (nested under algorithm_specific). The search-only
        # keys stay present-but-None for the MILP arm so every row shares one
        # schema; the MILP's own diagnostics are appended below.
        cdps_specific = {
            "nodes_in_cleaning_tree": lm.get("nodes_expanded"),
            "conflict_free_model_count": lm.get("conflict_free_model_count"),
            "terminated_by": lm.get("terminated_by"),
            "conflict_search_timeout_seconds": conflict_search_timeout,
            "learning_timeout_seconds": (
                lm.get("actual_timeout_seconds")
                if lm.get("actual_timeout_seconds") is not None else conflict_search_timeout
            ),
            "timeout_during_cleaning": (lm.get("terminated_by") == "timeout_exceeded") if lm.get("terminated_by") else None,
        }
        if use_milp:
            cdps_specific.update(_milp_specific(denoising_report))

        print(f"  [{algo_name}] Evaluating learned model...")
        cdps_result = evaluate_and_build_result(
            cleaned_model, algo_name, bench_name, fold, num_trajectories, gt_rate,
            test_problem_paths, domain_ref_path, testing_dir,
            null_metrics, cdps_work_dir,
            total_transitions=total_transitions,
            total_gt_transitions=total_gt_transitions,
            learning_time_seconds=lm.get("learning_time_seconds"),
            algorithm_specific=cdps_specific,
            planning_timeout=planning_timeout,
            test_states_path=test_states_path_str,
        )

        # Did the search change the data? (kept for fold metadata)
        patched_equals_input = check_trajectories_equal(
            trajectories, patched_observations, domain_ref_path
        )
        if patched_equals_input is not None:
            print(f"  [{algo_name}] Patched vs input trajectories are "
                  f"{'EQUAL' if patched_equals_input else 'DIFFERENT'}")

        # Save patched observations + evaluate all conflict-free models
        if patched_observations is not None:
            print(f"  [{algo_name}] Saving {len(patched_observations)} patched observations...")
            final_observations_dir = cdps_work_dir / "final_observations"
            # The loop returns the winning round's subset, so its files are
            # named by pool index; the other arms return the whole fold in order.
            observation_indices = (
                denoising_report.get("observation_indices") if is_loop else None
            )
            save_patched_observations(
                patched_observations, trajectories, final_observations_dir, domain_ref_path,
                observation_indices=observation_indices,
            )
            run_post_process_gt_metrics(cdps_work_dir, trajectories, domain_ref_path, gt_rate)
            update_fold_metadata(
                cdps_work_dir, patched_equals_input=patched_equals_input,
            )

            conflict_free_models_dir = cdps_work_dir / "conflict_free_models"
            if conflict_free_models_dir.exists():
                print(f"  [MULTI-EVAL] Evaluating all conflict-free models...")
                all_solutions_results = evaluate_all_solutions(
                    conflict_free_models_dir=conflict_free_models_dir,
                    ref_domain_path=domain_ref_path,
                    test_problem_paths=test_problem_paths,
                    test_states_path=test_states_path,
                    planning_timeout=planning_timeout,
                    output_dir=cdps_work_dir,
                )
                print(f"  [MULTI-EVAL] Evaluated {len(all_solutions_results)} solutions")
                build_correlation_table(cdps_work_dir)

        return cdps_result

    except Exception as e:
        print(f"  ERROR in {algo_name} phase: {e}")
        import traceback
        traceback.print_exc()
        return evaluate_and_build_result(
            None, algo_name, bench_name, fold, num_trajectories, gt_rate,
            test_problem_paths, domain_ref_path, testing_dir,
            null_metrics, cdps_work_dir,
            total_transitions=total_transitions,
            total_gt_transitions=total_gt_transitions,
            learning_time_seconds=None,
            algorithm_specific={"conflict_search_timeout_seconds": conflict_search_timeout,
                                "error": str(e)},
            planning_timeout=planning_timeout,
            test_states_path=test_states_path_str,
        )


def select_training_pool(
    train_problem_dirs: List[Path],
    fold: int,
    num_trajectories: int,
    trajectory_seed: Optional[int] = None,
) -> List[Path]:
    """The fold's training problems in the order a cell takes its prefix from.

    Args:
        train_problem_dirs: The fold's training pool, as ``cv_split`` orders it.
        fold: 0-based fold number; seeds the order as ``42 + fold`` when no
            ``trajectory_seed`` is given.
        num_trajectories: Sample size under an explicit ``trajectory_seed``.
        trajectory_seed: An explicit seed; the sample is then exactly
            ``num_trajectories`` problems rather than the whole pool.

    Returns:
        The whole pool in seeded order, or the seeded sample.
    """
    random.seed(trajectory_seed if trajectory_seed is not None else 42 + fold)
    if trajectory_seed is not None:
        return random.sample(
            train_problem_dirs, min(num_trajectories, len(train_problem_dirs))
        )
    return random.sample(train_problem_dirs, len(train_problem_dirs))


def cv_split(
    n_problems: int,
    fold: int,
    n_folds: int = 5,
    scheme: str = "montecarlo",
) -> Tuple[List[int], List[int]]:
    """Train/test problem indices for one fold.

    Args:
        n_problems: Size of the problem pool.
        fold: 0-based fold number.
        n_folds: Total folds; only read under ``kfold``.
        scheme: ``"montecarlo"`` — an independent 80/20 split per fold, seeded
            ``42 + fold``. Test sets overlap across folds. ``"kfold"`` — one
            shuffle seeded ``42`` for every fold, then disjoint stripes, so each
            problem is tested exactly once across the run.

    Returns:
        ``(train_idx, test_idx)``.

    Raises:
        ValueError: on an unknown scheme, or a fold outside ``0..n_folds-1``
            under ``kfold``.
    """
    indices = list(range(n_problems))
    if scheme == "montecarlo":
        random.seed(42 + fold)
        random.shuffle(indices)
        n_train = max(1, min(int(0.8 * n_problems), n_problems - 1))
        return indices[:n_train], indices[n_train:]
    if scheme == "kfold":
        if not 0 <= fold < n_folds:
            raise ValueError(
                f"fold {fold} out of range for n_folds={n_folds}"
            )
        # One seed for every fold: the folds must stripe the SAME order, or the
        # test sets do not partition.
        random.seed(42)
        random.shuffle(indices)
        test_idx = indices[fold::n_folds]
        held_out = set(test_idx)
        return [i for i in indices if i not in held_out], test_idx
    raise ValueError(
        f"unknown cv_scheme {scheme!r}; expected 'montecarlo' or 'kfold'"
    )


def run_single_fold(
    fold: int,
    problem_dirs: List[Path],
    n_problems: int,
    num_trajectories: int,
    gt_rate: int,
    domain_ref_path: Path,
    testing_dir: Path,
    bench_name: str,
    data_source: DataSource,
    conflict_search_timeout: int = None,
    planning_timeout: int = 60,
    fluent_patch_cost: float = 1.0,
    fluent_patch_weight: float = 1.0,
    model_patch_cost: float = 1.0,
    model_constraint_weight: float = 0.0,
    max_search_nodes: int = None,
    search_mode: str = "dfs",
    node_choosing_strategy: str = "model_patch_first",
    conflict_group_strategy: str = "most_observations",
    fluent_branch_mode: str = "group",
    n_folds: int = 5,
    cv_scheme: str = "montecarlo",
    trajectory_seed: Optional[int] = None,
    output_subdir: Optional[str] = None,
    baselines: Optional[list] = None,
    run_cdps: bool = True,
    run_cdps_anchored: bool = False,
    run_pisam_milp: bool = False,
    run_pisam_milp_loop: bool = False,
    pisam_milp_configs: Optional[List[PisamMilpConfig]] = None,
    frame_axiom_mode: str = "after_gt_only",
    events_tracing: bool = False,
    test_states_rule: Optional[str] = None,
) -> List[dict]:
    """
    Run a single fold experiment with specified number of trajectories and GT rate.

    Args:
        fold: Fold number
        problem_dirs: List of all problem directories
        n_problems: Total number of problems
        num_trajectories: Number of trajectories to use for learning (1-8)
        gt_rate: Percentage of states to inject as GT (0, 10, 25, 50, 75, 100)
        domain_ref_path: Path to reference domain PDDL file
        testing_dir: Directory for test results
        bench_name: Benchmark domain name
        data_source: DataSource instance that supplies observations for this fold.
        conflict_search_timeout: Optional timeout in seconds for conflict search (cleaning phase)
        planning_timeout: Timeout in seconds for planning during evaluation (default: 60)
        fluent_patch_cost: Per-patch cost for fluent patches in denoising conflict search.
        fluent_patch_weight: Weight multiplier for fluent patch cost in denoising conflict search.
        model_patch_cost: Per-patch cost for model patches in denoising conflict search.
        model_constraint_weight: Weight multiplier for model constraint cost in denoising conflict search.
        max_search_nodes: Max conflict-search nodes in denoising phase (None = unlimited).
        search_mode: Conflict-search strategy for denoising ("dfs" or "ucs").
        node_choosing_strategy: Conflict-search branch insertion ordering strategy.
        conflict_group_strategy: Which conflict group to resolve first at each node.
        fluent_branch_mode: How many fluent patches per data-fix branch.
        n_folds: Total folds in the run; read only under ``cv_scheme='kfold'``.
        cv_scheme: ``'montecarlo'`` (default, an independent 80/20 split per
            fold) or ``'kfold'`` (disjoint test stripes). See :func:`cv_split`.
        trajectory_seed: Optional override for trajectory-pool sampling seed.
        output_subdir: Optional subdirectory under the fold work dir.
        baselines: Optional list of BaselineRunner instances to run alongside
            CDPS. When None or empty, only CDPS runs (subject to run_cdps).
        run_cdps: Whether to run the plain (init-anchored) CDPS variant.
        run_cdps_anchored: Whether to also run the init+final-anchored CDPS
            variant. Its artifacts live under ``<fold>/cdps_anchored`` and its
            result row is labelled ``CDPS_ANCHORED``. Not supported for the
            simulated data source (raises NotImplementedError).
        run_pisam_milp: Whether to also run the single-round MILP denoiser on
            the *same* trajectories as plain CDPS. Artifacts live under
            ``<fold>/pisam_milp_single_round``; the row label is arm-suffixed
            by ``pisam_milp_algorithm_name``.
        run_pisam_milp_loop: Whether to also run the multi-round MILP loop, again
            on the *same* trajectories. Artifacts live under
            ``<fold>/pisam_milp_loop``, so the two MILP arms can run side by side
            in one fold without overwriting each other.
        pisam_milp_configs: The ``pisam_milp:`` block's expansion — one config
            without an ``ablations:`` sub-block, several with one. Defaults to a
            single ``PisamMilpConfig()`` (eq16 off, init-only GT anchoring) when
            either arm is on. The ``variant`` field is ignored — each arm pins
            its own via ``milp_configs_for``, which is what lets one config block
            serve both arms in a single run, and which drops the combinations an
            arm cannot tell apart.
        frame_axiom_mode: Frame-axiom propagation mode used when preparing the
            anchored variant's trajectories (default "after_gt_only").
        test_states_rule: The S_test rule (``TestStatesRule`` value) used when
            the fold's test states are not on disk yet; ``None`` is the default rule.

    Returns:
        List of result dicts: the baseline rows plus the CDPS row(s) (when run).
    """
    if baselines is None:
        baselines = []

    print(f"[PID {os.getpid()}] Fold {fold}, num_trajs={num_trajectories}, gt_rate={gt_rate}%")
    if baselines:
        baseline_names = [r.display_name for r in baselines]
        print(f"  Baselines: {', '.join(baseline_names) if baseline_names else '(none)'}")

    # Setup
    fold_work_dir = fold_instance_dir(testing_dir, fold, num_trajectories, gt_rate)
    if output_subdir is not None:
        fold_work_dir = fold_work_dir / output_subdir
    fold_work_dir.mkdir(parents=True, exist_ok=True)
    # AMLGym's problem_solving writes a plan file named ./tmp to the *cwd*
    # (amlgym/metrics/_solving.py); chdir into the per-fold dir so parallel
    # fold processes don't race on it. Restored in the finally below.
    original_cwd = os.getcwd()
    os.chdir(fold_work_dir)

    # Copy domain reference file to fold directory to avoid race conditions
    local_domain_ref = fold_work_dir / "domain_reference.pddl"
    shutil.copy2(domain_ref_path, local_domain_ref)
    domain_ref_path = local_domain_ref

    null_metrics = {k: None for k in ['precision_precs_pos', 'precision_precs_neg',
                    'precision_eff_pos', 'precision_eff_neg', 'precision_overall',
                    'recall_precs_pos', 'recall_precs_neg', 'recall_eff_pos',
                    'recall_eff_neg', 'recall_overall', 'solving_ratio',
                    'false_plans_ratio', 'unsolvable_ratio', 'planning_timed_out_ratio',
                    'planning_syntax_error_ratio', 'planning_error_ratio', 'planning_dropped_operators',
                    'pred_app_precision', 'pred_app_recall',
                    'pred_eff_precision', 'pred_eff_recall']}

    try:
        # ==================================================
        # Setup: CV split and trajectory preparation
        # ==================================================
        train_idx, test_idx = cv_split(
            n_problems, fold, n_folds=n_folds, scheme=cv_scheme
        )
        n_train = len(train_idx)

        train_problem_dirs = [problem_dirs[i] for i in train_idx]
        test_problem_dirs = [problem_dirs[i] for i in test_idx]

        # Both the sampler and prepare_fold_trajectories cap silently -- a
        # prefix longer than the pool is the whole pool -- so without this the
        # row is labelled with a training size it never had.
        if num_trajectories > len(train_problem_dirs):
            raise ValueError(
                f"num_trajectories={num_trajectories} exceeds fold {fold}'s "
                f"training pool of {len(train_problem_dirs)} problems "
                f"(corpus={n_problems}, n_folds={n_folds}). Lower "
                f"num_trajectories or generate a larger corpus."
            )

        selected_pool = select_training_pool(
            train_problem_dirs, fold, num_trajectories, trajectory_seed
        )

        # Prepare observations via the data source (file-based or simulated)
        prepared_trajectories, pre_built_observations, gt_source_indices = \
            data_source.prepare(selected_pool, num_trajectories, gt_rate, fold, fold_work_dir)

        if not prepared_trajectories:
            print(f"  ERROR: No trajectories prepared for fold {fold}")
            return []

        print(f"  ✓ Prepared {len(prepared_trajectories)} trajectories")

        # Build test problem paths
        test_problem_paths = []
        for d in test_problem_dirs:
            problem_pddl_path = d / f"{d.name}.pddl"
            if problem_pddl_path.exists():
                test_problem_paths.append(str(problem_pddl_path))
            else:
                pddl_files = list(d.glob("*.pddl"))
                if pddl_files:
                    test_problem_paths.append(str(pddl_files[0]))
                    print(f"  Warning: Used glob fallback for {d.name}, found {pddl_files[0].name}")
                else:
                    print(f"  Warning: No PDDL file found in test directory {d.name}")

        if not test_problem_paths:
            print(f"  ERROR: No test problems found for fold {fold}")
            print(f"  Test directories: {[d.name for d in test_problem_dirs]}")
            return []

        if len(test_problem_paths) < len(test_problem_dirs):
            print(f"  Warning: Only found {len(test_problem_paths)} test problems out of {len(test_problem_dirs)} directories")

        # ==================================================
        # Generate S_test (predictive power test states)
        # ==================================================
        print(f"  [S_TEST] Generating predictive power test states...")
        # Shared across this fold's training sizes -- see fold_shared_dir.
        test_states_dir = (
            fold_shared_dir(testing_dir, fold, gt_rate)
            / "predictive_power_test_states"
        )
        test_states_path = generate_predictive_power_test_states(
            domain_ref_path=domain_ref_path,
            test_problem_paths=test_problem_paths,
            output_dir=test_states_dir,
            seed=42 + fold,
            rule=test_states_rule,
        )
        test_states_path_str = str(test_states_path)
        print(f"  [S_TEST] Test states ready at {test_states_path.name}")

        # Save fold metadata with test problem names
        save_fold_metadata(fold_work_dir, prepared_trajectories, fold, num_trajectories, gt_rate, test_problem_paths)

        # Measure the fold's realised mask/noise rate against the corpus GT (an
        # image fold has no nominal one) and record it beside the fold's metadata.
        if data_source.gt_lookup is not None:
            record_fold_corruption(
                fold_work_dir, prepared_trajectories, domain_ref_path,
                data_source.gt_lookup, gt_root=data_source.gt_root, tag=f"fold {fold}",
            )

        # Count total transitions and GT transitions
        total_transitions, total_gt_transitions = count_total_transitions_and_gt(
            prepared_trajectories
        )
        print(f"  [STATS] {total_transitions} transitions, {total_gt_transitions} GT states")

        # Common kwargs for _run_baselines
        baseline_common = dict(
            baselines=baselines,
            domain_ref_path=domain_ref_path,
            fold_work_dir=fold_work_dir,
            bench_name=bench_name,
            fold=fold,
            num_trajectories=num_trajectories,
            gt_rate=gt_rate,
            test_problem_paths=test_problem_paths,
            null_metrics=null_metrics,
            testing_dir=testing_dir,
            conflict_search_timeout=conflict_search_timeout,
            planning_timeout=planning_timeout,
            test_states_path_str=test_states_path_str,
        )

        # ==================================================
        # BASELINES — each learns once from the degraded trajectories
        # ==================================================
        baseline_results = _run_baselines(
            trajectories=prepared_trajectories,
            total_transitions=total_transitions,
            total_gt_transitions=total_gt_transitions,
            **baseline_common,
        )

        # ==================================================
        # CDPS — Conflict-Directed Patch Search (our algorithm)
        # ==================================================
        # Shared kwargs for every CDPS variant. Each variant supplies its own
        # anchor flag, algorithm label, work dir, and (possibly re-prepared)
        # trajectories so its heavy artifacts never collide with the others.
        # NOTE: gt_source_indices and the transition counts are deliberately
        # NOT shared — each variant must use the GT map and counts of ITS OWN
        # trajectories (the anchored ones embed the final state as GT).
        cdps_common = dict(
            pre_built_observations=pre_built_observations,
            domain_ref_path=domain_ref_path,
            testing_dir=testing_dir,
            bench_name=bench_name,
            fold=fold,
            num_trajectories=num_trajectories,
            gt_rate=gt_rate,
            test_problem_paths=test_problem_paths,
            null_metrics=null_metrics,
            conflict_search_timeout=conflict_search_timeout,
            planning_timeout=planning_timeout,
            fluent_patch_cost=fluent_patch_cost,
            fluent_patch_weight=fluent_patch_weight,
            model_patch_cost=model_patch_cost,
            model_constraint_weight=model_constraint_weight,
            max_search_nodes=max_search_nodes,
            search_mode=search_mode,
            node_choosing_strategy=node_choosing_strategy,
            conflict_group_strategy=conflict_group_strategy,
            fluent_branch_mode=fluent_branch_mode,
            events_tracing=events_tracing,
            test_states_path=test_states_path,
        )

        cdps_results: List[dict] = []

        # Plain CDPS: init-anchored only, writes to the fold root work dir.
        if run_cdps:
            plain = run_cdps_phase(
                anchor_endpoints=False,
                algo_name=CDPS_ALGORITHM_NAME,
                cdps_work_dir=fold_work_dir,
                trajectories=prepared_trajectories,
                gt_source_indices=gt_source_indices,
                total_transitions=total_transitions,
                total_gt_transitions=total_gt_transitions,
                **cdps_common,
            )
            if plain is not None:
                cdps_results.append(plain)

        # Anchored CDPS: init+final-anchored, isolated under cdps_anchored/.
        if run_cdps_anchored:
            if pre_built_observations is not None:
                raise NotImplementedError(
                    "cdps_anchored is not supported for the simulated data source; "
                    "it requires on-disk trajectories to re-inject the final GT state."
                )
            anchored_work_dir = fold_work_dir / "cdps_anchored"
            anchored_trajectories = prepare_anchored_fold_trajectories(
                prepared_trajectories,
                domain_ref_path,
                gt_rate,
                anchored_work_dir,
                frame_axiom_mode=frame_axiom_mode,
            )
            anchored_transitions, anchored_gt = count_total_transitions_and_gt(
                anchored_trajectories
            )
            anchored = run_cdps_phase(
                anchor_endpoints=True,
                algo_name=CDPS_ANCHORED_ALGORITHM_NAME,
                cdps_work_dir=anchored_work_dir,
                trajectories=anchored_trajectories,
                # None -> learn_cdps derives the GT map from the anchored
                # tuples' own gt_state_indices (which include the final state).
                gt_source_indices=None,
                total_transitions=anchored_transitions,
                total_gt_transitions=anchored_gt,
                **cdps_common,
            )
            if anchored is not None:
                cdps_results.append(anchored)

        # MILP denoisers: same trajectories and same GT map as plain CDPS (that
        # is what makes cost(MILP) <= cost(CDPS) checkable). Each arm writes to
        # its own subdir, so both can run in the same fold without one
        # overwriting the other's artifacts.
        selected_milp_keys = [
            key
            for key, selected in (
                (PISAM_MILP_SINGLE_ROUND, run_pisam_milp),
                (PISAM_MILP_LOOP, run_pisam_milp_loop),
            )
            if selected
        ]
        # An ablation turns one selected key into several arms; without one the
        # expansion is the single config it always was.
        expansion = pisam_milp_configs or [PisamMilpConfig()]
        for milp_key in selected_milp_keys:
            # The selected key — not the config's own ``variant`` — decides which
            # driver runs, so one ``pisam_milp`` config block serves both arms.
            for milp_config in milp_configs_for(milp_key, expansion):
                milp = run_cdps_phase(
                    anchor_endpoints=False,
                    algo_name=pisam_milp_algorithm_name(milp_config),
                    cdps_work_dir=fold_work_dir / milp_work_subdir(milp_key, milp_config),
                    trajectories=prepared_trajectories,
                    gt_source_indices=gt_source_indices,
                    total_transitions=total_transitions,
                    total_gt_transitions=total_gt_transitions,
                    milp_config=milp_config,
                    **cdps_common,
                )
                if milp is not None:
                    cdps_results.append(milp)

        # Build results: baselines + our CDPS row(s) (when run)
        fold_results = baseline_results + cdps_results

        # Write the resume marker last: its presence means this fold is fully done.
        save_fold_result(fold_work_dir, fold_results)
        print(f"  [FOLD COMPLETE] Returning {len(fold_results)} results for fold {fold}")
        return fold_results

    finally:
        os.chdir(original_cwd)
