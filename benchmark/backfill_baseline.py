"""Backfill baseline algorithm results into existing experiment cells.

Runs one or more baseline runners (e.g. ROSAME) on the *frozen* degraded
trajectories saved inside each ``testing/fold*_numtrajs*_gtrate*`` cell of an
already-executed experiment, evaluates them with the same harness as a live
run, and merges the resulting rows into each cell's ``fold_result.json``.

Because the baselines consume the exact ``original_observations/`` files that
CDPS/PISAM already learned from, the resulting rows are perfectly paired with
the existing ones — no data regeneration, no re-running of CDPS.

Behavior per cell:
  - Reads identity from the directory name and ``fold_info.json``.
  - Rebuilds ``prepared_trajectories`` from ``original_observations/``
    (trajectory + optional ``.masking_info``) and the problem PDDLs in the
    experiment's ``data_dir`` (read from its ``run_params.json``, or overridden
    by ``--data-dir``).
  - Runs each requested baseline, saves its model to
    ``baseline_models/<name>/model.pddl``, evaluates it against the cell's
    saved test problems and predictive-power test states.
  - Merges the row into ``fold_result.json``: existing rows are preserved,
    a previous row of the same algorithm is replaced (idempotent). A one-time
    ``fold_result.json.bak`` backup is written before the first modification.
    Cells with no ``fold_result.json`` (old-format experiments) get a fresh
    file containing only the baseline rows.

Usage:
    # data_dir is read automatically from the experiment's run_params.json:
    python -m benchmark.backfill_baseline \
        --experiment-dir benchmark/running_results/hanoi/TO=600__hanoi_generated_problem1__final-version \
        --baselines rosame_i_24

    # Whole grid at once (shell glob) — each experiment uses its own data_dir:
    python -m benchmark.backfill_baseline \
        --experiment-dir benchmark/running_results/hanoi/TO=600__* \
        --baselines rosame_i_24

Options:
    --data-dir  Override the per-experiment data_dir (only needed for old
                experiments without a run_params.json).
    --dry-run   List what would run without learning/writing anything.
    --force     Re-run and replace rows even if the algorithm already has one.
    --cells     Restrict to cell dirs whose name contains this substring.
    --gt-setup  The GT setup the runners anchor under (none | init | final |
                init_final), or ``legacy`` for each arm's own anchors as before
                setups. Default: the experiment's ``run_params.json`` value; an
                image experiment that records none is ``init``, a simulated one
                is ``legacy``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

from benchmark.backfill_common import (
    NULL_METRIC_KEYS,
    existing_algorithms,
    find_problem_pddl,
    find_test_states,
    is_cell_dir,
    merge_row,
    parse_cell_name,
    read_run_params,
    resolve_data_dir,
    resolve_problem_dir,
    worker_init,
)
from benchmark.backfill_nogt_s0 import (
    PROVENANCE_FILENAME,
    ROW_TAG,
    frozen_observations_dir,
    output_cell,
    staged_observations_dir,
)
from benchmark.algorithm_adapters.rosame_i_runner import AuthorResize
from benchmark.baselines import RESIZE_FROM_TABLE, ResizeSpec, resolve_baselines
from benchmark.baselines.regime import DegradationRegime, gate_baselines, is_simulated_run
from benchmark.baselines.rosame_milp_runner import FREE_GOAL_MODE, GT_GOAL_MODE
from benchmark.experiment_running_helpers.result_builders import evaluate_and_build_result
from benchmark.experiment_running_helpers.resume import FOLD_RESULT_FILENAME
from benchmark.experiment_running_helpers.statistics import count_total_transitions_and_gt
from src.milp.converter import GtAnchoring
from src.utils.atomic_json import read_json_or_none, write_json_atomic
from src.utils.gt_setup import GtSetup

#: ``--gt-setup`` value that hands the runners no setup.
LEGACY_GT_SETUP = "legacy"


def _build_prepared_trajectories(
    obs_dir: Path, problem_dir: Path, fold_info: dict,
) -> List[Tuple[Path, Optional[Path], Path, set]]:
    """Rebuild run_fold-style prepared trajectory tuples from a cell's frozen observations."""
    prepared: List[Tuple[Path, Optional[Path], Path, set]] = []

    for entry in fold_info.get("trajectories", []):
        problem = entry["problem"]
        traj = obs_dir / f"original_observation_{problem}.trajectory"
        if not traj.exists():  # older naming fallback
            traj = obs_dir / f"{problem}.trajectory"
        if not traj.exists():
            print(f"    Warning: no saved trajectory for {problem}, skipping")
            continue

        masking = traj.with_suffix(".masking_info")
        masking_path = masking if masking.exists() else None

        problem_pddl = find_problem_pddl(problem_dir, problem)
        if problem_pddl is None:
            print(f"    Warning: no problem PDDL for {problem} under {problem_dir}, skipping")
            continue

        # gt_indices unknown for saved cells; baselines don't consume it.
        prepared.append((traj, masking_path, problem_pddl, set()))

    return prepared


def _experiment_regime(exp_dir: Path, data_dir: Path) -> Optional[DegradationRegime]:
    """The regime an experiment's ``run_params.json`` records, or ``None`` if it can't say.

    Without a regime no gating happens, so a runner that only belongs in one
    regime would run everywhere; the warning is what tells the operator.
    """
    params = read_run_params(exp_dir)
    if params is None:
        print(f"[WARN] {exp_dir.name}: no run_params.json; baselines are not regime-gated")
        return None
    try:
        return DegradationRegime.from_run_params(params, data_dir)
    except KeyError as err:
        print(f"[WARN] {exp_dir.name}: run_params.json lacks {err}; baselines are not regime-gated")
        return None


def experiment_gt_setup(
    run_params: Optional[dict], override: Optional[str] = None
) -> Optional[GtSetup]:
    """The GT setup an experiment's baselines run under; ``None`` hands them none.

    Args:
        run_params: The experiment's parsed ``run_params.json``, or ``None``.
        override: A ``--gt-setup`` value; ``legacy`` forces ``None``.

    Returns:
        The override when given; else the recorded ``gt_setup``; else ``init``
        for an image experiment and ``None`` for a simulated one or one with no
        ``run_params.json``.

    Raises:
        ValueError: on an unknown setup value.
    """
    if override == LEGACY_GT_SETUP:
        return None
    if override is not None:
        return GtSetup.parse(override)
    if run_params is None:
        return None
    recorded = run_params.get("gt_setup")
    if recorded is None and is_simulated_run(run_params):
        return None
    return GtSetup.parse(recorded)


def explicit_endpoint_flags(args: argparse.Namespace) -> List[str]:
    """The flags the operator passed that a GT setup decides by itself."""
    flags = {"--goal-mode": "goal_mode", "--milp-gt-anchoring": "milp_gt_anchoring"}
    return [flag for flag, dest in flags.items() if getattr(args, dest, None) is not None]


def with_gt_setup(runner_kwargs: dict, gt_setup: Optional[GtSetup]) -> dict:
    """``runner_kwargs`` plus the setup; unchanged when there is none."""
    if gt_setup is None:
        return dict(runner_kwargs)
    return {**runner_kwargs, "gt_setup": gt_setup}


def _copy_shared_fields(fold_result_path: Path) -> dict:
    """Copy shared data-context fields from an existing row (if any)."""
    if not fold_result_path.exists():
        return {}
    try:
        rows = json.loads(fold_result_path.read_text())
    except json.JSONDecodeError:
        return {}
    for r in rows:
        if r.get("total_transitions") is not None:
            return {
                "total_transitions": r.get("total_transitions"),
                "total_gt_transitions": r.get("total_gt_transitions"),
            }
    return {}


#: Entries a ``--defer-evaluation`` run learned and a later pass scores.
PENDING_ROWS_FILENAME = "pending_rows.json"


def same_scores_row(row: dict, algorithm: str, algorithm_specific: dict) -> dict:
    """A copy of a scored row under another label, marked as holding the same model."""
    return {
        **row,
        "algorithm": algorithm,
        "algorithm_specific": {**algorithm_specific, "same_model_as": row["algorithm"]},
    }


def row_label_suffix(staged_root: Optional[Path], row_tag: Optional[str]) -> str:
    """What every row label of a run gains: the staged-observations tag, then ``row_tag``."""
    staged = "" if staged_root is None else f"__{ROW_TAG}"
    return staged + (f"__{row_tag}" if row_tag else "")


def backfill_cell(
    cell: Path,
    problem_dir: Path,
    bench_name: str,
    baselines: list,
    planning_timeout: int,
    learn_timeout: int,
    force: bool,
    dry_run: bool,
    regime: Optional[DegradationRegime] = None,
    out_root: Optional[Path] = None,
    staged_root: Optional[Path] = None,
    row_tag: Optional[str] = None,
    defer_evaluation: bool = False,
    evaluate_pending: bool = False,
) -> str:
    """Backfill one cell. Returns a status string: done | dry | skip | gated | invalid.

    ``regime`` is the cell's degradation regime; when given, runners that do
    not support it are dropped (``gated`` if none remain) and the rest are
    bound to it, exactly as a live run does per cell.

    ``out_root``, when given, is the root of a mirrored results tree: the rows,
    models and work files go to ``<out_root>/<domain>/<experiment>/testing/<cell>/``
    and the source cell is only read.

    ``staged_root``, when given, is a ``backfill_nogt_s0`` tree: the runners learn
    from that tree's no-clean-state observations of the cell instead of the frozen
    ones, and every row label gains ``__s0=noisy``.

    ``row_tag``, when given, is appended to every row label as ``__<row_tag>``.

    ``defer_evaluation`` learns and leaves the rows unscored in the output
    cell's ``pending_rows.json``; ``evaluate_pending`` learns nothing and scores
    what such a run left there.
    """
    parsed = parse_cell_name(cell.name)
    if parsed is None:
        return "invalid"
    fold, num_trajs, gt_rate = parsed

    fold_info_path = cell / "fold_info.json"
    if not fold_info_path.exists() or not (cell / "domain_reference.pddl").exists():
        print(f"  [SKIP] {cell.name}: missing fold_info.json or domain_reference.pddl")
        return "skip"
    fold_info = json.loads(fold_info_path.read_text())

    if regime is not None:
        baselines, gated = gate_baselines(baselines, regime)
        for name, why in gated.items():
            print(f"  [GATE] {cell.name}: {name} skipped in {regime.describe()}: {why}")
        if not baselines:
            return "gated"

    out_cell = cell if out_root is None else output_cell(out_root, cell).resolve()
    domain_ref = out_cell / "domain_reference.pddl"
    fold_result_path = out_cell / FOLD_RESULT_FILENAME
    pending = read_pending_rows(out_cell)
    existing = existing_algorithms(fold_result_path) + [e["algorithm"] for e in pending]
    label_suffix = row_label_suffix(staged_root, row_tag)
    extra_row_suffix = row_label_suffix(staged_root, None)
    labels = {id(r): r.row_name(cell / "domain_reference.pddl") + label_suffix for r in baselines}
    todo = [r for r in baselines if force or labels[id(r)] not in existing]
    if evaluate_pending and not pending:
        print(f"  [SKIP] {cell.name}: nothing pending evaluation")
        return "skip"
    if not todo and not evaluate_pending:
        print(f"  [SKIP] {cell.name}: all requested baselines already present")
        return "skip"

    test_problem_paths: List[str] = []
    for problem in fold_info.get("test_problems", []):
        p = find_problem_pddl(problem_dir, problem)
        if p is not None:
            test_problem_paths.append(str(p.resolve()))
        else:
            print(f"    Warning: test problem PDDL not found for {problem}")
    if not test_problem_paths:
        print(f"  [SKIP] {cell.name}: no test problem PDDLs found")
        return "skip"

    test_states = find_test_states(cell)
    test_states_str = str(test_states.resolve()) if test_states is not None else None

    if evaluate_pending:
        shared = _copy_shared_fields(cell / FOLD_RESULT_FILENAME) or _copy_shared_fields(fold_result_path)
        _score_entries(pending, out_cell, domain_ref, bench_name, fold, num_trajs, gt_rate,
                       test_problem_paths, test_states_str, shared, fold_result_path,
                       planning_timeout)
        (out_cell / PENDING_ROWS_FILENAME).unlink()
        return "done"

    staged_cell = None if staged_root is None else output_cell(staged_root, cell)
    observations = (
        frozen_observations_dir(cell) if staged_cell is None
        else staged_observations_dir(staged_cell)
    )
    with observations as obs_dir:
        prepared = [] if obs_dir is None else _build_prepared_trajectories(
            obs_dir.resolve(), problem_dir, fold_info,
        )
        if not prepared:
            print(f"  [SKIP] {cell.name}: no usable trajectories")
            return "skip"

        if dry_run:
            names = ", ".join(labels[id(r)] for r in todo)
            source = "" if staged_cell is None else f" staged under {staged_root}"
            print(f"  [DRY] {cell.name}: would run [{names}] on "
                  f"{len(prepared)} trajectories{source}, {len(test_problem_paths)} test problems"
                  f"{'' if test_states_str else ' (no test states!)'}"
                  f"{'' if out_root is None else f' into {out_cell}'}")
            return "dry"

        shared = _copy_shared_fields(cell / FOLD_RESULT_FILENAME)
        if not shared:
            total_transitions, total_gt = count_total_transitions_and_gt(prepared)
            shared = {"total_transitions": total_transitions, "total_gt_transitions": total_gt}

        if out_root is not None:
            out_cell.mkdir(parents=True, exist_ok=True)
            for name in ("fold_info.json", "domain_reference.pddl"):
                shutil.copy2(cell / name, out_cell / name)
            if staged_cell is not None and (staged_cell / PROVENANCE_FILENAME).is_file():
                shutil.copy2(staged_cell / PROVENANCE_FILENAME, out_cell / PROVENANCE_FILENAME)

        _learn_and_score(
            todo, prepared, out_cell, domain_ref, bench_name, fold, num_trajs, gt_rate,
            test_problem_paths, test_states_str, shared, fold_result_path,
            planning_timeout, learn_timeout, label_suffix, extra_row_suffix,
            defer_evaluation,
        )
    return "done"


def read_pending_rows(cell: Path) -> List[dict]:
    """The learned-but-unscored entries of a cell; empty when there are none."""
    return read_json_or_none(cell / PENDING_ROWS_FILENAME) or []


def _learn_entries(
    runner,
    prepared: List[Tuple[Path, Optional[Path], Path, set]],
    work_cell: Path,
    domain_ref: Path,
    learn_timeout: int,
    label_suffix: str,
    extra_row_suffix: str,
) -> List[dict]:
    """Run one runner and return its rows-to-be: the run's own, then its ``extra_rows``.

    An entry holds ``algorithm``, ``model``, ``learning_time_seconds`` and
    ``algorithm_specific``; an extra row marked ``same_as_final`` holds
    ``same_scores_as`` (the run's own label) and no model.
    """
    algo_name = runner.row_name(domain_ref) + label_suffix
    print(f"  [{algo_name}] {work_cell.name}: learning...")
    learn_start = time.perf_counter()
    model, extra_info = runner.learn(
        domain_path=domain_ref,
        prepared_trajectories=prepared,
        work_dir=work_cell,
        timeout_seconds=learn_timeout,
    )
    extra_info = extra_info or {}
    learn_time = (time.perf_counter() - learn_start
                  + float(extra_info.get("elapsed_before_resume_seconds", 0.0)))
    extra_rows = extra_info.pop("extra_rows", [])

    entries = [{"algorithm": algo_name, "model": model, "learning_time_seconds": learn_time,
                "algorithm_specific": extra_info}]
    for extra in extra_rows:
        entry = {
            "algorithm": f"{runner.row_name(domain_ref)}{extra_row_suffix}__{extra['label_tag']}",
            "model": extra["model"],
            "learning_time_seconds": extra.get("learning_time_seconds", learn_time),
            "algorithm_specific": extra["algorithm_specific"],
        }
        if extra.get("same_as_final"):
            entry["same_scores_as"] = algo_name
        entries.append(entry)
    for entry in entries:
        if entry["model"]:
            model_dir = work_cell / "baseline_models" / entry["algorithm"]
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "model.pddl").write_text(entry["model"])
    return entries


def _score_entries(
    entries: List[dict],
    work_cell: Path,
    domain_ref: Path,
    bench_name: str,
    fold: int,
    num_trajs: int,
    gt_rate: int,
    test_problem_paths: List[str],
    test_states_str: Optional[str],
    shared: dict,
    fold_result_path: Path,
    planning_timeout: int,
) -> None:
    """Evaluate each entry and merge its row; a ``same_scores_as`` entry repeats that row's scores."""
    null_metrics = {k: None for k in NULL_METRIC_KEYS}
    scored: dict = {}

    # AMLGym's problem_solving writes ./tmp to the cwd — work inside the cell
    # (same protection as run_fold).
    original_cwd = os.getcwd()
    os.chdir(work_cell)
    try:
        for entry in entries:
            name = entry["algorithm"]
            if entry.get("same_scores_as"):
                row = same_scores_row(scored[entry["same_scores_as"]], name,
                                      entry["algorithm_specific"])
            else:
                print(f"  [{name}] {work_cell.name}: evaluating...")
                row = evaluate_and_build_result(
                    entry["model"], name, bench_name, fold, num_trajs, gt_rate,
                    test_problem_paths, domain_ref, work_cell.parent,
                    null_metrics, work_cell,
                    total_transitions=shared.get("total_transitions"),
                    total_gt_transitions=shared.get("total_gt_transitions"),
                    learning_time_seconds=entry["learning_time_seconds"],
                    algorithm_specific=entry["algorithm_specific"],
                    planning_timeout=planning_timeout,
                    test_states_path=test_states_str,
                )
            scored[name] = row
            merge_row(fold_result_path, row)
            print(f"  [{name}] {work_cell.name}: row merged into {fold_result_path}")
    finally:
        os.chdir(original_cwd)


def _learn_and_score(
    runners: list,
    prepared: List[Tuple[Path, Optional[Path], Path, set]],
    work_cell: Path,
    domain_ref: Path,
    bench_name: str,
    fold: int,
    num_trajs: int,
    gt_rate: int,
    test_problem_paths: List[str],
    test_states_str: Optional[str],
    shared: dict,
    fold_result_path: Path,
    planning_timeout: int,
    learn_timeout: int,
    label_suffix: str = "",
    extra_row_suffix: str = "",
    defer_evaluation: bool = False,
) -> None:
    """Run each runner on ``prepared`` inside ``work_cell`` and merge its rows.

    ``label_suffix`` is appended to every runner's row label. A runner's report
    may hold ``extra_rows``: further models of the same run, each scored as its
    own row labelled ``<row name><extra_row_suffix>__<label_tag>``; an entry
    marked ``same_as_final`` repeats the run's own scores. With
    ``defer_evaluation`` nothing is scored: the entries are appended to the
    cell's ``pending_rows.json`` for a later ``--evaluate-pending`` pass.
    """
    for runner in runners:
        entries = _learn_entries(runner, prepared, work_cell, domain_ref, learn_timeout,
                                 label_suffix, extra_row_suffix)
        if defer_evaluation:
            pending = read_pending_rows(work_cell)
            names = {entry["algorithm"] for entry in entries}
            write_json_atomic(work_cell / PENDING_ROWS_FILENAME,
                              [e for e in pending if e["algorithm"] not in names] + entries)
            print(f"  [{entries[0]['algorithm']}] {work_cell.name}: "
                  f"{len(entries)} row(s) left for --evaluate-pending")
            continue
        _score_entries(entries, work_cell, domain_ref, bench_name, fold, num_trajs, gt_rate,
                       test_problem_paths, test_states_str, shared, fold_result_path,
                       planning_timeout)


# ── Parallel execution (one process per cell) ──────────────────────────────

def _parse_resize(value: str) -> ResizeSpec:
    """``--resize`` argument -> ``int`` | ``[h, w]`` | ``None`` (native) | :class:`AuthorResize`."""
    text = value.strip().lower()
    if text in ("native", "none", "null"):
        return None
    if text in {form.value for form in AuthorResize}:
        return AuthorResize(text)
    if "," in text:
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f"--resize expects N, H,W, 'native', 'icaps24' or 'icaps26'; got {value!r}"
            )
        try:
            return [int(p) for p in parts]
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"--resize H,W must be integers; got {value!r}"
            ) from None
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--resize expects N, H,W, 'native', 'icaps24' or 'icaps26'; got {value!r}"
        ) from None


def _backfill_cell_worker(
    cell_str: str,
    problem_dir_str: str,
    bench_name: str,
    baseline_keys: List[str],
    planning_timeout: int,
    learn_timeout: int,
    force: bool,
    train_per_trajectory: bool = True,
    resize: ResizeSpec = RESIZE_FROM_TABLE,
    runner_kwargs: Optional[dict] = None,
    regime: Optional[DegradationRegime] = None,
    out_root: Optional[Path] = None,
    staged_root: Optional[Path] = None,
    row_tag: Optional[str] = None,
    defer_evaluation: bool = False,
    evaluate_pending: bool = False,
) -> Tuple[str, str]:
    """Process-pool entry point: resolve runners locally (no pickling of torch
    objects across processes) and backfill one cell.

    Returns:
        (cell_name, status) where status is backfill_cell's status or
        ``error: <message>``.
    """
    try:
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:
            pass
        baselines = resolve_baselines(
            baseline_keys,
            train_per_trajectory=train_per_trajectory,
            resize=resize,
            **(runner_kwargs or {}),
        )
        status = backfill_cell(
            Path(cell_str), Path(problem_dir_str), bench_name, baselines,
            planning_timeout=planning_timeout, learn_timeout=learn_timeout,
            force=force, dry_run=False, regime=regime, out_root=out_root,
            staged_root=staged_root, row_tag=row_tag,
            defer_evaluation=defer_evaluation, evaluate_pending=evaluate_pending,
        )
        return cell_str, status
    except Exception as e:  # keep one failing cell from killing the whole run
        return cell_str, f"error: {e}"


def _runner_kwargs(args: argparse.Namespace) -> dict:
    """Runner options that only some baselines accept.

    ``resolve_baselines`` forwards each key only to the runners whose
    ``__init__`` takes it, so an option meant for one arm cannot reach another.
    Omitted keys leave that runner's own default in place, which is why only
    values the operator actually passed are included.
    """
    kwargs: dict = {}
    if args.epochs is not None:
        kwargs["epochs"] = args.epochs
    if getattr(args, "device", None) is not None:
        kwargs["device"] = args.device
    if args.n_seeds is not None:
        kwargs["n_seeds"] = args.n_seeds
    if getattr(args, "batch_size", None) is not None:
        kwargs["batch_size"] = args.batch_size
    if getattr(args, "normalize_base_loss", None) is not None:
        kwargs["normalize_base_loss"] = args.normalize_base_loss
    if getattr(args, "rosame_seed", None) is not None:
        kwargs["rosame_seed"] = args.rosame_seed
    if getattr(args, "rosame_convergence", None) is not None:
        kwargs["rosame_convergence"] = json.loads(args.rosame_convergence)
    if getattr(args, "agreement_stop", None) is not None:
        text = str(args.agreement_stop).strip().lower()
        kwargs["agreement_stop"] = None if text in ("none", "null", "off") else float(text)
    if getattr(args, "goal_mode", None) is not None:
        kwargs["goal_mode"] = args.goal_mode
    if getattr(args, "mip_traces", None) is not None:
        kwargs["mip_traces"] = args.mip_traces
    if getattr(args, "milp_gt_anchoring", None) is not None:
        kwargs["gt_anchoring"] = GtAnchoring(args.milp_gt_anchoring)
    if getattr(args, "mip_time_limit", None) is not None:
        kwargs["mip_time_limit"] = args.mip_time_limit
    if getattr(args, "nolam_noise", None) is not None:
        kwargs["nolam_noise"] = args.nolam_noise
    if getattr(args, "nolam_allow_neg_precs", None) is not None:
        kwargs["nolam_allow_neg_precs"] = args.nolam_allow_neg_precs
    if getattr(args, "nolam_seed", None) is not None:
        kwargs["nolam_seed"] = args.nolam_seed
    if getattr(args, "nolam_log_space", None) is not None:
        kwargs["nolam_log_space"] = args.nolam_log_space
    if getattr(args, "norm_cache_dir", None) is not None:
        kwargs["norm_cache_dir"] = args.norm_cache_dir
    if getattr(args, "snapshot_seconds", None) is not None:
        kwargs["snapshot_seconds"] = args.snapshot_seconds
    if getattr(args, "checkpoint_seconds", None) is not None:
        kwargs["checkpoint_seconds"] = args.checkpoint_seconds
    if args.budget_mode is not None:
        kwargs["budget_mode"] = args.budget_mode
    elif args.ignore_budget:
        # Retained spelling of --budget-mode fixed.
        kwargs["budget_mode"] = "fixed"
    return kwargs


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Backfill baseline results into existing experiment cells.")
    ap.add_argument("--experiment-dir", type=Path, nargs="+", required=True,
                    help="Experiment director(y/ies) containing testing/ "
                         "(shell globs expand to multiple dirs).")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="Override the data_dir problem PDDLs/images are "
                         "resolved against. By default each experiment's "
                         "data_dir is read from its evaluation_results/"
                         "run_params.json; pass this only to override that "
                         "(e.g. for old experiments without run_params.json).")
    ap.add_argument("--baselines", nargs="+", default=["rosame_24"],
                    help="Baseline registry keys to backfill (default: rosame_24).")
    ap.add_argument("--domain", default=None,
                    help="Domain/bench name for the result rows "
                         "(default: inferred from the experiment path).")
    ap.add_argument("--planning-timeout", type=int, default=60)
    ap.add_argument("--learn-timeout", type=int, default=300,
                    help="Timeout passed to the baseline's learn() (seconds).")
    ap.add_argument("--defer-evaluation", action="store_true",
                    help="Learn and save the models, score nothing: the rows wait in "
                         "the output cell's pending_rows.json (for a GPU job that "
                         "should not hold its card during evaluation).")
    ap.add_argument("--evaluate-pending", action="store_true",
                    help="Learn nothing: score the rows an earlier --defer-evaluation "
                         "run left in each output cell.")
    ap.add_argument("--norm-cache-dir", type=Path, default=None,
                    help="ICAPS-26 pixel arms: cache the corpus image statistic "
                         "under this folder instead of beside the corpus.")
    ap.add_argument("--checkpoint-seconds", type=float, default=None,
                    help="ICAPS-26 pixel arms: save the run's state at most this often "
                         "and resume from a saved state in the output cell.")
    ap.add_argument("--snapshot-seconds", type=float, default=None,
                    help="ICAPS-26 pixel arms: also score the model a run stopped at "
                         "this many seconds would have emitted, as a second row "
                         "tagged __to=<seconds> in place of --row-tag.")
    ap.add_argument("--row-tag", default=None, metavar="TAG",
                    help="Append __TAG to every row label of this run, e.g. "
                         "budget=none for runs whose --learn-timeout is not binding.")
    ap.add_argument("--cells", default=None,
                    help="Only process cell dirs whose name contains this substring.")
    ap.add_argument("--force", action="store_true",
                    help="Re-run baselines even when their row already exists.")
    ap.add_argument("--train-per-trajectory", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Symbolic ROSAME training schedule: per-trajectory "
                         "(default, matches the vendored learn_rosame) vs pooled "
                         "(--no-train-per-trajectory). Ignored by baselines that "
                         "don't accept it, ROSAME-I included — it trains pooled "
                         "unconditionally, as ICAPS-24 train.py does.")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Symbolic ROSAME arms: transitions per pooled optimizer "
                         "step; 0 = one step per trace. Default: the runner's own "
                         "(128, as ICAPS-24's DataLoader).")
    ap.add_argument("--normalize-base-loss", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="ROSAME+MILP arms: divide the base loss terms by the "
                         "step's transition count before adding the pseudo-label "
                         "CE. Default: the runner's own (on).")
    ap.add_argument("--rosame-seed", type=int, default=None,
                    help="Seed for the symbolic ROSAME arms' RNGs. Default: the "
                         "runner's own (8800, upstream ICAPS-24's default).")
    ap.add_argument("--rosame-convergence", default=None, metavar="JSON",
                    help="Symbolic ROSAME arms: the training-loss plateau rule as a "
                         "JSON mapping, e.g. '{\"window\": 10, \"min_improvement\": "
                         "0.002, \"patience\": 3, \"min_epochs\": 50}'. Omitted = "
                         "off (fixed epochs). Pair it with --no-train-per-trajectory "
                         "for rosame_24: the per-trajectory schedule has no single "
                         "loss curve, so the rule does not apply to it.")
    ap.add_argument("--agreement-stop", default=None, metavar="FLOAT|none",
                    help="ROSAME+MILP arms: stop once network/MILP agreement "
                         "reaches this level; 'none' records agreement without "
                         "stopping on it. Default: the runner's own (1.0).")
    ap.add_argument("--goal-mode", choices=[GT_GOAL_MODE, FREE_GOAL_MODE], default=None,
                    help="ROSAME+MILP arms: 'gt' fixes each trace's final state "
                         "in the MILP to its ground truth, 'none' leaves it "
                         "free and labels the row <arm>__goal=none. Default: "
                         "the runner's own (gt).")
    ap.add_argument("--milp-gt-anchoring", default=None,
                    choices=[GtAnchoring.INIT_ONLY.value, GtAnchoring.NONE.value],
                    help="ROSAME+MILP arms: 'init_only' fixes each trace's "
                         "initial state in the MILP, 'none' leaves it free. "
                         "With --goal-mode none as well the row is labelled "
                         "<arm>__gt=none. Default: the runner's own (init_only).")
    ap.add_argument("--gt-setup", default=None,
                    choices=[setup.value for setup in GtSetup] + [LEGACY_GT_SETUP],
                    help="The GT setup the runners anchor under: which endpoint "
                         "states their CV loss anchors and their MILP fixes. "
                         "Row labels do not carry it. Default: the gt_setup in "
                         "each experiment's run_params.json; an image experiment "
                         "that records none is 'init', a simulated one is "
                         "'legacy'. 'legacy' hands the runners no setup (the 24 "
                         "pixel arm anchors the GT final state, the MILP arms "
                         "fix both ends unless --goal-mode / "
                         "--milp-gt-anchoring say otherwise). A setup cannot "
                         "be combined with those two flags. Forwarded only to "
                         "baselines that accept it; the ICAPS-26 arms are "
                         "gated out of every setup but init_final.")
    ap.add_argument("--mip-time-limit", type=int, default=None,
                    help="ROSAME+MILP arms: seconds one MILP solve may take "
                         "(always also bounded by the fold's remaining learning "
                         "budget). Other than the default 60 labels the row "
                         "<arm>__solve=<n>.")
    ap.add_argument("--mip-traces", type=int, default=None,
                    help="ROSAME+MILP arms: traces sampled per MILP solve. "
                         "Default: the runner's own (all traces).")
    ap.add_argument("--nolam-noise", default=None,
                    help="NOLAM: the flip probability it is given. 'oracle' "
                         "(the runner's default) measures the fold's realised "
                         "flip rate against the GT trajectories; a float pins "
                         "one e for every cell and suffixes the row name "
                         "(NOLAM__e=0.1) so it is never averaged with oracle rows.")
    ap.add_argument("--nolam-allow-neg-precs", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="NOLAM: learn negative preconditions (the paper's MAP "
                         "variant, row name NOLAM__negprecs). Default: the "
                         "runner's own (off, MAP_pre+).")
    ap.add_argument("--nolam-log-space", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="NOLAM: evaluate the posterior in log space; the "
                         "library's own arithmetic overflows past a few "
                         "hundred transitions per operator. Labels the row "
                         "NOLAM__logspace. Default: the runner's own (off).")
    ap.add_argument("--nolam-seed", type=int, default=None,
                    help="NOLAM: NumPy seed for MAP tie-breaking. Default: the "
                         "runner's own (0).")
    ap.add_argument("--epochs", type=int, default=None,
                    help="Override the per-domain epoch budget of the ICAPS-26 "
                         "arm (rosame_i_26). The configured value is a ceiling "
                         "the pre-flight budget check lowers to fit the cell "
                         "timeout; whenever the effective value differs from "
                         "the default the row name carries an __ep= suffix, so "
                         "two budgets can never be averaged under one label. "
                         "Ignored by baselines that don't accept it.")
    ap.add_argument("--n-seeds", type=int, default=None,
                    help="Override the number of independent models trained "
                         "per fold (the lowest-final-training-loss one is "
                         "kept). It multiplies the pre-flight projection. "
                         "Ignored by baselines that don't accept it.")
    ap.add_argument("--budget-mode", choices=["preflight", "fixed", "converge"],
                    default=None,
                    help="How the ICAPS-26 arm decides when to stop. "
                         "'preflight' (default) lets the budget check lower "
                         "--epochs to fit the cell timeout, which is what the "
                         "grid runs. 'fixed' runs --epochs whatever the "
                         "projection says (gate 7's control; run it outside the "
                         "timeout). 'converge' early-stops on a training-loss "
                         "plateau with --epochs as a ceiling, and is the only "
                         "mode that emits the best-loss model rather than the "
                         "final epoch's. Non-default modes suffix the row name "
                         "so two modes are never averaged together.")
    ap.add_argument("--ignore-budget", action="store_true",
                    help="Let the ICAPS-26 arm run its configured epoch count "
                         "whatever the pre-flight projects. This is gate 7's "
                         "budget-control setting: one cell per domain at "
                         "--epochs 5000 outside the timeout, so 'underperforms "
                         "at the grid budget' and 'undertrained at it' stay "
                         "distinguishable. Not for grid cells. Superseded by "
                         "--budget-mode fixed, which it is now an alias for.")
    ap.add_argument("--device", type=str, default=None,
                    help="Torch device for the pixel arms (ROSAME-I 24/26 and "
                         "their MILP arms), e.g. cuda, cuda:0, cpu. Omitted = "
                         "cuda when available, else cpu. A device that is not "
                         "available on this host fails at start-up.")
    ap.add_argument("--resize", type=_parse_resize, default=RESIZE_FROM_TABLE,
                    metavar="N|H,W|native|icaps24|icaps26",
                    help="Override the per-domain image resize for the pixel "
                         "arms (ROSAME-I, ROSAME-I+MILP). 'N' resizes the "
                         "shorter edge to N and preserves aspect (upstream's "
                         "form); 'H,W' forces that size and distorts (note the "
                         "order is height,width); 'native' skips the resize; "
                         "'icaps24' / 'icaps26' prepare frames as that paper's "
                         "code does (shorter edge 64 / a 64x64 square, resized "
                         "on the [0,1] tensor). "
                         "Omit to use the per-domain table. Whenever the "
                         "effective value differs from the default, the row "
                         "name carries a suffix (e.g. ROSAME-I_24__res=64x64) so "
                         "two resolutions can never be averaged under one "
                         "label. Ignored by baselines that don't accept it.")
    ap.add_argument("--out-root", type=Path, default=None,
                    help="Write rows, models and work files to a mirrored tree under "
                         "this root (<out-root>/<domain>/<experiment>/testing/<cell>/) "
                         "and only read the source experiment. Default: merge into "
                         "the source cell.")
    ap.add_argument("--staged-root", type=Path, default=None,
                    help="Learn from the no-clean-state observations a "
                         "backfill_nogt_s0 run staged under this root (states 0 "
                         "and 1 redrawn under the cell's own masking and noise) "
                         "instead of the frozen ones; row labels gain "
                         "__s0=noisy. Requires --out-root.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=1,
                    help="Number of cells to backfill in parallel (one process "
                         "per cell, like the experiment runner's per-fold "
                         "processes). Default 1 = sequential. Dry runs are "
                         "always sequential.")
    args = ap.parse_args()

    out_root = args.out_root.resolve() if args.out_root else None
    staged_root = args.staged_root.resolve() if args.staged_root else None
    if staged_root is not None and out_root is None:
        raise SystemExit("--staged-root requires --out-root")
    if staged_root is not None and not staged_root.is_dir():
        raise SystemExit(f"--staged-root does not exist: {staged_root}")
    override_data_dir = args.data_dir.resolve() if args.data_dir else None
    if override_data_dir and not override_data_dir.is_dir():
        raise SystemExit(f"--data-dir does not exist: {override_data_dir}")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")

    # Gather (bench_name, cell, problem_dir) work items across all experiment
    # dirs. Each experiment's data_dir is read from its own run_params.json so the
    # operator can't accidentally point at a regenerated/sibling dir (e.g.
    # *_fixed); --data-dir, when given, overrides this for every experiment. The
    # problem_dir is then resolved from it so the problem PDDLs match the cells'
    # predicate dialect.
    tasks: List[Tuple[str, Path, Path, Optional[DegradationRegime], Optional[GtSetup]]] = []
    for exp_dir in args.experiment_dir:
        exp_dir = exp_dir.resolve()
        testing = exp_dir / "testing"
        if not testing.is_dir():
            print(f"[SKIP] {exp_dir}: no testing/ directory")
            continue

        data_dir, src = resolve_data_dir(exp_dir, override_data_dir)
        if data_dir is None:
            print(f"[SKIP] {exp_dir}: no data_dir in run_params.json; "
                  f"pass --data-dir explicitly")
            continue
        if not data_dir.is_dir():
            print(f"[SKIP] {exp_dir}: resolved data_dir does not exist: {data_dir}")
            continue

        # running_results/<domain>/<experiment_name> → domain
        bench_name = args.domain or exp_dir.parent.name
        cells = sorted(d for d in testing.iterdir() if is_cell_dir(d))
        if args.cells:
            cells = [c for c in cells if args.cells in c.name]

        problem_dir = resolve_problem_dir(exp_dir, data_dir)
        regime = _experiment_regime(exp_dir, data_dir)
        gt_setup = experiment_gt_setup(read_run_params(exp_dir), args.gt_setup)
        if gt_setup is not None and explicit_endpoint_flags(args):
            raise SystemExit(
                f"{exp_dir.name}: gt_setup '{gt_setup.value}' decides the endpoint states; "
                f"drop {' / '.join(explicit_endpoint_flags(args))} or pass "
                f"--gt-setup {LEGACY_GT_SETUP}"
            )
        dialect_note = "" if problem_dir == data_dir else f", problems from {problem_dir.name}/"
        regime_note = f", {regime.describe()}" if regime is not None else ""
        setup_note = f", gt_setup={LEGACY_GT_SETUP if gt_setup is None else gt_setup.value}"
        print(f"[{bench_name}] {exp_dir.name}: {len(cells)} cells "
              f"(data_dir from {src}: {data_dir}{dialect_note}{regime_note}{setup_note})")
        tasks.extend((bench_name, cell, problem_dir, regime, gt_setup) for cell in cells)

    if not tasks:
        print("Nothing to do.")
        return

    workers = 1 if args.dry_run else min(args.workers, len(tasks))

    if workers == 1:
        # Sequential; the runners are built once per GT setup among the experiments.
        runners_by_setup: dict = {}
        for bench_name, cell, problem_dir, regime, gt_setup in tasks:
            if gt_setup not in runners_by_setup:
                runners_by_setup[gt_setup] = resolve_baselines(
                    args.baselines, train_per_trajectory=args.train_per_trajectory,
                    resize=args.resize, **with_gt_setup(_runner_kwargs(args), gt_setup),
                )
            backfill_cell(
                cell, problem_dir, bench_name, runners_by_setup[gt_setup],
                planning_timeout=args.planning_timeout,
                learn_timeout=args.learn_timeout,
                force=args.force, dry_run=args.dry_run, regime=regime,
                out_root=out_root, staged_root=staged_root, row_tag=args.row_tag,
                defer_evaluation=args.defer_evaluation, evaluate_pending=args.evaluate_pending,
            )
        return

    # Parallel — one process per cell; runners are resolved inside each worker
    # (nothing torch-adjacent is pickled across processes).
    print(f"\nRunning {len(tasks)} cells with {workers} workers...")
    statuses: dict = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as executor:
        futures = {
            executor.submit(
                _backfill_cell_worker,
                str(cell), str(problem_dir), bench_name, args.baselines,
                args.planning_timeout, args.learn_timeout, args.force,
                args.train_per_trajectory, args.resize,
                with_gt_setup(_runner_kwargs(args), gt_setup),
                regime, out_root, staged_root, args.row_tag,
                args.defer_evaluation, args.evaluate_pending,
            ): cell
            for bench_name, cell, problem_dir, regime, gt_setup in tasks
        }
        for i, future in enumerate(as_completed(futures), start=1):
            try:
                cell_str, status = future.result()
            except Exception as e:  # worker process died before/outside the task
                cell_str, status = str(futures[future]), f"error: {e}"
            statuses[cell_str] = status
            print(f"[{i}/{len(futures)}] {Path(cell_str).name}: {status}")

    done = sum(1 for s in statuses.values() if s == "done")
    skipped = sum(1 for s in statuses.values() if s in ("skip", "gated", "invalid"))
    errors = {c: s for c, s in statuses.items() if s.startswith("error")}
    print(f"\nSummary: {done} done, {skipped} skipped, {len(errors)} errors")
    for cell_str, err in errors.items():
        print(f"  ERROR {cell_str}: {err}")


if __name__ == "__main__":
    main()
