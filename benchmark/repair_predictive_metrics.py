"""Score the predictive metrics of rows that were never scored.

A row evaluated without its fold's test states holds ``None`` in every
predictive field and no ``pred_undefined_reason``. This tool scores such rows
from the models already on disk, against the cell's own test states and
reference domain. No learning is repeated and no other field changes. A row
that was scored, or that records why it is undefined, is left alone.

The model is ``learned_domain_<algorithm>.pddl`` somewhere under the cell. A
row merged in without its model can take it from the same cell of another
experiment (``--models-from``), and only when that experiment's row is the same
run (equal ``learning_time_seconds``).

Usage:
    python -m benchmark.repair_predictive_metrics \
        --experiment-dir benchmark/running_results/hanoi/TO=600__image-small__fs=shared \
        --data-dir benchmark/data/hanoi/<corpus> --dry-run
    python -m benchmark.repair_predictive_metrics --experiment-dir ... --workers 5

Do not run it while a backfill is writing into the same experiments: a row merged
into a cell after this tool has passed that cell is not scored.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from benchmark.backfill_common import (
    cell_test_problems,
    find_row_model,
    find_test_states,
    is_cell_dir,
    merge_row,
    resolve_data_dir,
    resolve_problem_dir,
    worker_init,
)
from benchmark.evaluation.predictive_metrics import (
    NULL_PREDICTIVE_RESULT,
    evaluate_predictive_power,
)
from benchmark.experiment_running_helpers.resume import FOLD_RESULT_FILENAME

_VALUE_FIELDS = tuple(key for key in NULL_PREDICTIVE_RESULT if key != "pred_undefined_reason")
_SAME_RUN_FIELD = "learning_time_seconds"
_COUNT_KEYS = ("rows", "rows_scored", "no_model", "no_test_states")


def is_unscored(row: dict) -> bool:
    """True when the row holds no predictive value and no reason for lacking one."""
    return (
        all(row.get(field) is None for field in _VALUE_FIELDS)
        and not row.get("pred_undefined_reason")
    )


def _same_run_row(sibling_cell: Path, row: dict) -> bool:
    """True when the sibling cell holds this algorithm's row from the same run."""
    fold_result = sibling_cell / FOLD_RESULT_FILENAME
    if not fold_result.exists() or row.get(_SAME_RUN_FIELD) is None:
        return False
    return any(
        other.get("algorithm") == row["algorithm"]
        and other.get(_SAME_RUN_FIELD) == row[_SAME_RUN_FIELD]
        for other in json.loads(fold_result.read_text())
    )


def find_model(cell: Path, row: dict, models_from: Optional[Path]) -> Optional[Path]:
    """The row's saved model: under the cell, else the same run's in ``models_from``."""
    model = find_row_model(cell, row["algorithm"])
    if model is not None or models_from is None:
        return model
    sibling_cell = models_from / "testing" / cell.name
    if not _same_run_row(sibling_cell, row):
        return None
    return find_row_model(sibling_cell, row["algorithm"])


def repair_cell(
    cell: Path, problem_dir: Path, models_from: Optional[Path], dry_run: bool,
) -> Dict[str, int]:
    """Score one fold instance's unscored rows. Returns counts of what was found and scored."""
    counts = dict.fromkeys(_COUNT_KEYS, 0)
    fold_result = cell / FOLD_RESULT_FILENAME
    if not fold_result.exists():
        return counts
    unscored = [row for row in json.loads(fold_result.read_text()) if is_unscored(row)]
    counts["rows"] = len(unscored)
    if not unscored:
        return counts
    test_states = find_test_states(cell)
    problems = cell_test_problems(cell, problem_dir)
    if test_states is None or not problems:
        counts["no_test_states"] = len(unscored)
        return counts

    for row in unscored:
        model = find_model(cell, row, models_from)
        if model is None:
            counts["no_model"] += 1
            continue
        if dry_run:
            continue
        scores = evaluate_predictive_power(
            str(model), str(cell / "domain_reference.pddl"), str(test_states), problems,
        )
        merge_row(fold_result, {**row, **scores})
        counts["rows_scored"] += 1
    return counts


def _worker(
    cell: str, problem_dir: str, models_from: Optional[str], dry_run: bool,
) -> Tuple[str, Dict[str, int]]:
    sibling = Path(models_from) if models_from else None
    return cell, repair_cell(Path(cell), Path(problem_dir), sibling, dry_run)


def _collect_tasks(
    experiment_dirs: List[Path], data_dir: Optional[Path],
) -> List[Tuple[Path, Path]]:
    """Every (fold instance, problem root) pair of the given experiments."""
    tasks: List[Tuple[Path, Path]] = []
    for exp_dir in experiment_dirs:
        exp_dir = exp_dir.resolve()
        testing = exp_dir / "testing"
        if not testing.is_dir():
            continue
        resolved, _ = resolve_data_dir(exp_dir, data_dir.resolve() if data_dir else None)
        if resolved is None or not resolved.is_dir():
            print(f"[SKIP] {exp_dir.name}: data_dir unresolved")
            continue
        problem_dir = resolve_problem_dir(exp_dir, resolved)
        tasks.extend((cell, problem_dir) for cell in sorted(testing.iterdir()) if is_cell_dir(cell))
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="Override the data_dir each experiment's run_params.json records.")
    ap.add_argument("--models-from", type=Path, default=None,
                    help="Experiment whose same-named cells supply a model a cell lacks.")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true",
                    help="Count what would be scored; write nothing.")
    args = ap.parse_args()

    tasks = _collect_tasks(args.experiment_dir, args.data_dir)
    models_from = str(args.models_from.resolve()) if args.models_from else None
    totals = dict.fromkeys(_COUNT_KEYS, 0)
    workers = max(1, min(args.workers, len(tasks) or 1))
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        futures = [
            pool.submit(_worker, str(cell), str(problem_dir), models_from, args.dry_run)
            for cell, problem_dir in tasks
        ]
        for future in as_completed(futures):
            cell, counts = future.result()
            if counts["rows"]:
                print(f"  {Path(cell).parent.parent.name}/{Path(cell).name}: {counts}", flush=True)
            for key, value in counts.items():
                totals[key] += value

    verb = "would score" if args.dry_run else "scored"
    print(f"\n{len(tasks)} fold instances scanned; {verb}: {totals}")


if __name__ == "__main__":
    main()
