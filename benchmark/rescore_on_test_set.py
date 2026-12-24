"""Score the solving metrics of saved models on another experiment's test problems.

Each selected cell of ``--experiment`` under ``--models-root`` holds a model
``learned_domain_<label>.pddl``. The model is planned on the test problems that
``--test-cell`` (a cell of another experiment under ``--results-root``) lists in
its ``fold_info.json``, with the problem files taken from ``--test-config``'s
data dir for the domain. No learning is repeated and no source file is written:
every output and work file lands under ``--out-root``, mirroring
``<domain>/<experiment>/testing/<cell>/<label>/``.

A model's problems are split into ``--chunks`` parts planned in parallel; a
finished part is kept, so an interrupted run resumes.

Usage:
    python -m benchmark.rescore_on_test_set \
        --models-root benchmark/running_results_anchored_solve60_schema_small \
        --experiment 'simulation-final-run__mask=0.2__noise=0.2' \
        --label 'PISAM_MILP_LOOP__schema=pre_and_add__solve=60' \
        --test-cell 'large-corpora__L-sweep__v4__mask=0.2__noise=0.2/testing/fold0_numtrajs100_gtrate0' \
        --domains depot --num-trajectories 8 --folds 0 --chunks 8 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

from benchmark.backfill_common import (
    cell_test_problems,
    find_row_model,
    is_cell_dir,
    parse_cell_name,
    worker_init,
)
from benchmark.experiment_running_helpers.planning_copy import solving_metrics
from benchmark.experiment_running_helpers.resume import FOLD_RESULT_FILENAME
from src.utils.atomic_json import read_json_or_none, write_json_atomic
from src.utils.corpus_layout import POOL_SUBPATH

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_ROOT = Path("benchmark/running_results_small_models_large_tests")
DEFAULT_TEST_CONFIG = Path("benchmark/run_config_large.yaml")
REFERENCE_DOMAIN_FILENAME = "domain_reference.pddl"
RESULT_FILENAME = "rescored.json"
_COUNT_FIELDS = (
    "solving_ratio", "false_plans_ratio", "unsolvable_ratio",
    "planning_timed_out_ratio", "planning_syntax_error_ratio", "planning_error_ratio",
)


@dataclass(frozen=True)
class ChunkTask:
    """One part of one model's test problems."""

    model_path: Path
    ref_domain_path: Path
    problems: Sequence[str]
    work_dir: Path
    result_path: Path
    timeout: int


def run_chunk(task: ChunkTask) -> Path:
    """Plan one chunk inside its own work dir and write its counts."""
    task.work_dir.mkdir(parents=True, exist_ok=True)
    model_copy = task.work_dir / task.model_path.name
    shutil.copyfile(task.model_path, model_copy)
    original_cwd = os.getcwd()
    os.chdir(task.work_dir)
    started = time.monotonic()
    try:
        metrics = solving_metrics(
            model_copy, task.ref_domain_path, list(task.problems), timeout=task.timeout
        )
    finally:
        os.chdir(original_cwd)
    count = len(task.problems)
    payload = {
        "problems": count,
        "wall_seconds": round(time.monotonic() - started, 3),
        "counts": {field: round((metrics.get(field) or 0.0) * count) for field in _COUNT_FIELDS},
        "planning_dropped_operators": metrics.get("planning_dropped_operators"),
    }
    write_json_atomic(task.result_path, payload)
    return task.result_path


def quiet_worker_init() -> None:
    """Pool-worker initializer: cap thread pools and discard the worker's stdout."""
    worker_init()
    sys.stdout = open(os.devnull, "w")


def split_chunks(items: Sequence[str], parts: int) -> List[List[str]]:
    """``items`` in at most ``parts`` contiguous, near-equal, non-empty lists."""
    parts = max(1, min(parts, len(items)))
    size, extra = divmod(len(items), parts)
    chunks, start = [], 0
    for index in range(parts):
        end = start + size + (1 if index < extra else 0)
        chunks.append(list(items[start:end]))
        start = end
    return chunks


def test_data_dirs(config_path: Path) -> Dict[str, Path]:
    """Domain key → data dir, from a run config's ``domains`` list."""
    config = yaml.safe_load(config_path.read_text())
    return {
        entry["domain_key"]: (PROJECT_ROOT / entry["data_dir"]).resolve()
        for entry in config["domains"]
    }


def select_cells(
    experiment_dir: Path, num_trajectories: Optional[Sequence[int]], folds: Optional[Sequence[int]]
) -> List[Path]:
    """The experiment's fold-instance dirs matching the size and fold filters."""
    cells = []
    for cell in sorted((experiment_dir / "testing").iterdir()):
        if not is_cell_dir(cell):
            continue
        fold, size, _ = parse_cell_name(cell.name)
        if num_trajectories and size not in num_trajectories:
            continue
        if folds and fold not in folds:
            continue
        cells.append(cell)
    return cells


def original_row(cell: Path, label: str) -> Optional[dict]:
    """The cell's own ``fold_result.json`` row for ``label``, if recorded."""
    rows = read_json_or_none(cell / FOLD_RESULT_FILENAME) or []
    return next((row for row in rows if row.get("algorithm") == label), None)


def cell_tasks(
    cell: Path, label: str, problems: Sequence[str], out_dir: Path, chunks: int, timeout: int
) -> List[ChunkTask]:
    """The chunk tasks of one cell's model; empty when the cell has no model."""
    model_path = find_row_model(cell, label)
    if model_path is None:
        print(f"[SKIP] {cell}: no learned_domain_{label}.pddl")
        return []
    parts = split_chunks(problems, chunks)
    return [
        ChunkTask(
            model_path=model_path.resolve(),
            ref_domain_path=(cell / REFERENCE_DOMAIN_FILENAME).resolve(),
            problems=part,
            work_dir=(out_dir / "work" / f"chunk_{index}").resolve(),
            result_path=(out_dir / f"chunk_{index}of{len(parts)}.json").resolve(),
            timeout=timeout,
        )
        for index, part in enumerate(parts)
    ]


def aggregate(out_dir: Path, tasks: Sequence[ChunkTask], context: dict) -> Optional[dict]:
    """Sum a cell's chunk counts into ``rescored.json``; None while a chunk is missing."""
    parts = [read_json_or_none(task.result_path) for task in tasks]
    if any(part is None for part in parts):
        return None
    total = sum(part["problems"] for part in parts)
    result = dict(context)
    result["problems_count"] = total
    for field in _COUNT_FIELDS:
        result[field] = sum(part["counts"][field] for part in parts) / total
    result["planning_dropped_operators"] = parts[0]["planning_dropped_operators"]
    result["planner_cpu_seconds"] = round(sum(part["wall_seconds"] for part in parts), 3)
    result["seconds_per_problem"] = round(result["planner_cpu_seconds"] / total, 3)
    write_json_atomic(out_dir / RESULT_FILENAME, result)
    return result


def run_tasks(tasks: Sequence[ChunkTask], workers: int) -> None:
    """Run every chunk that has no result yet."""
    pending = [task for task in tasks if not task.result_path.exists()]
    print(f"{len(pending)} chunks to plan, {len(tasks) - len(pending)} already done")
    with ProcessPoolExecutor(max_workers=workers, initializer=quiet_worker_init) as pool:
        futures = [pool.submit(run_chunk, task) for task in pending]
        for done, future in enumerate(as_completed(futures), start=1):
            print(f"[{done}/{len(pending)}] {future.result()}", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--test-cell", required=True,
                        help="<experiment>/testing/<cell> under --results-root, per domain")
    parser.add_argument("--results-root", type=Path, default=Path("benchmark/running_results"))
    parser.add_argument("--test-config", type=Path, default=DEFAULT_TEST_CONFIG)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--domains", nargs="+", required=True)
    parser.add_argument("--num-trajectories", nargs="+", type=int)
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--limit", type=int, help="plan only the first N test problems")
    parser.add_argument("--chunks", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=60, help="planner seconds per problem")
    return parser.parse_args()


def main() -> None:
    """Plan the selected models on the test cell's problems and print one line per cell."""
    args = parse_args()
    data_dirs = test_data_dirs(args.test_config)
    plan: List[tuple] = []
    for domain in args.domains:
        test_cell = args.results_root / domain / args.test_cell
        problems = cell_test_problems(test_cell, data_dirs[domain] / POOL_SUBPATH)
        problems = problems[: args.limit] if args.limit else problems
        experiment_dir = args.models_root / domain / args.experiment
        for cell in select_cells(experiment_dir, args.num_trajectories, args.folds):
            out_dir = args.out_root / domain / args.experiment / "testing" / cell.name / args.label
            tasks = cell_tasks(cell, args.label, problems, out_dir, args.chunks, args.timeout)
            if tasks:
                context = {
                    "domain": domain, "algorithm": args.label, "cell": cell.name,
                    "model_path": str(tasks[0].model_path), "test_cell": str(test_cell),
                    "planning_timeout_seconds": args.timeout,
                    "original_row": original_row(cell, args.label),
                }
                plan.append((out_dir, tasks, context))
    run_tasks([task for _, tasks, _ in plan for task in tasks], args.workers)
    for out_dir, tasks, context in plan:
        result = aggregate(out_dir, tasks, context)
        original = (context["original_row"] or {}).get("solving_ratio")
        print(json.dumps({
            "domain": context["domain"], "cell": context["cell"],
            "original_solving_ratio": original,
            **{k: result[k] for k in ("problems_count", *_COUNT_FIELDS, "seconds_per_problem")},
        }))


if __name__ == "__main__":
    main()
