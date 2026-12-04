"""Score existing experiments' models on test states generated under another rule.

For every fold of an experiment this tool generates S_test afresh under
``--test-states-rule`` and recomputes the predictive fields of every
``fold_result.json`` row from the model on disk. No learning is repeated and no
other field changes. The source experiment is only read; the output is a
mirrored tree under ``--out-root``:

    <out-root>/<domain>/<experiment>/
        rescore_info.json                      source, rule, counts
        evaluation_results/*.json              copied
        testing/fold<F>_gtrate<G>_shared/predictive_power_test_states/
        testing/fold<F>_numtrajs<N>_gtrate<G>/
            fold_info.json, domain_reference.pddl   copied
            fold_result.json                        rows with the new predictive fields

A row merged in without its model can take it from the same cell of another
experiment (``--models-from``), and only when that experiment's row is the same
run (equal ``learning_time_seconds``). ``--sibling-label-suffix`` names a suffix
the row's label carries here and not there (``__reasoning=off``). A row whose
model is found nowhere keeps its other fields and holds no predictive value and
no reason, which is what "never scored" looks like.

Usage:
    python -m benchmark.rescore_predictive_metrics \
        --experiment-dir benchmark/running_results/npuzzle/TO=600__image-small__fs=shared \
        --data-dir benchmark/data/npuzzle/<corpus> \
        --out-root benchmark/running_results_teststates_min_distinct --workers 5
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from benchmark.backfill_common import (
    TEST_STATES_DIRNAME,
    cell_test_problems,
    find_row_model,
    is_cell_dir,
    parse_cell_name,
    resolve_data_dir,
    resolve_problem_dir,
    worker_init,
)
from benchmark.evaluation.predictive_metrics import (
    NULL_PREDICTIVE_RESULT,
    evaluate_predictive_power,
)
from benchmark.evaluation.test_states_generator import (
    TestStatesRule,
    generate_predictive_power_test_states,
)
from benchmark.experiment_running_helpers.resume import (
    FOLD_RESULT_FILENAME,
    fold_shared_dir,
)
from src.utils.atomic_json import write_json_atomic

RESCORE_INFO_FILENAME = "rescore_info.json"
_SAME_RUN_FIELD = "learning_time_seconds"
_COPIED_CELL_FILES = ("fold_info.json", "domain_reference.pddl")
_COUNT_KEYS = ("cells", "rows", "rows_scored", "rows_undefined", "no_model",
               "models_from_sibling")

FoldKey = Tuple[int, int]


def fold_groups(testing_dir: Path) -> Dict[FoldKey, List[Path]]:
    """The fold instances of an experiment, grouped by ``(fold, gt_rate)``."""
    groups: Dict[FoldKey, List[Path]] = defaultdict(list)
    for cell in sorted(testing_dir.iterdir()):
        if not is_cell_dir(cell) or not (cell / FOLD_RESULT_FILENAME).exists():
            continue
        fold, _num_trajs, gt_rate = parse_cell_name(cell.name)
        groups[(fold, gt_rate)].append(cell)
    return dict(groups)


@dataclass(frozen=True)
class SiblingModels:
    """Another experiment whose same-named cells supply the models a cell lacks.

    Attributes:
        experiment: The sibling experiment directory.
        label_suffix: A suffix a row's label carries in the re-scored
            experiment and not in the sibling.
    """

    experiment: Path
    label_suffix: str = ""

    def find_model(self, cell_name: str, row: dict) -> Optional[Path]:
        """The sibling's model of this row, when the sibling's row is the same run."""
        label = row["algorithm"]
        if self.label_suffix and label.endswith(self.label_suffix):
            label = label[: -len(self.label_suffix)]
        sibling_cell = self.experiment / "testing" / cell_name
        fold_result = sibling_cell / FOLD_RESULT_FILENAME
        if not fold_result.exists() or row.get(_SAME_RUN_FIELD) is None:
            return None
        same_run = any(
            other.get("algorithm") == label and other.get(_SAME_RUN_FIELD) == row[_SAME_RUN_FIELD]
            for other in json.loads(fold_result.read_text())
        )
        return find_row_model(sibling_cell, label) if same_run else None


def rescored_rows(
    cell: Path, test_states: Path, problems: List[str],
    sibling: Optional[SiblingModels] = None,
) -> Tuple[List[dict], Dict[str, int]]:
    """A cell's rows with their predictive fields recomputed on ``test_states``."""
    counts = dict.fromkeys(_COUNT_KEYS, 0)
    counts["cells"] = 1
    rows: List[dict] = []
    for row in json.loads((cell / FOLD_RESULT_FILENAME).read_text()):
        counts["rows"] += 1
        model = find_row_model(cell, row["algorithm"])
        if model is None and sibling is not None:
            model = sibling.find_model(cell.name, row)
            counts["models_from_sibling"] += model is not None
        if model is None:
            counts["no_model"] += 1
            rows.append({**row, **NULL_PREDICTIVE_RESULT})
            continue
        scores = evaluate_predictive_power(
            str(model), str(cell / "domain_reference.pddl"), str(test_states), problems,
        )
        counts["rows_undefined" if scores["pred_undefined_reason"] else "rows_scored"] += 1
        rows.append({**row, **scores})
    return rows, counts


def write_rescored_cell(cell: Path, out_cell: Path, rows: List[dict]) -> None:
    """Write a cell's mirrored folder: the copied metadata and the new rows."""
    out_cell.mkdir(parents=True, exist_ok=True)
    for name in _COPIED_CELL_FILES:
        if (cell / name).exists():
            shutil.copy2(cell / name, out_cell / name)
    write_json_atomic(out_cell / FOLD_RESULT_FILENAME, rows)


def rescore_fold(
    cells: List[Path], problem_dir: Path, out_testing: Path, fold: int, gt_rate: int,
    rule: TestStatesRule, sibling: Optional[SiblingModels] = None,
) -> Dict[str, int]:
    """Generate one fold's S_test under ``rule`` and re-score every cell of the fold."""
    totals = dict.fromkeys(_COUNT_KEYS, 0)
    problems = [str(Path(p).resolve()) for p in cell_test_problems(cells[0], problem_dir)]
    shared = fold_shared_dir(out_testing, fold, gt_rate).resolve()
    shared.mkdir(parents=True, exist_ok=True)
    with contextlib.chdir(shared):
        test_states = generate_predictive_power_test_states(
            domain_ref_path=(cells[0] / "domain_reference.pddl").resolve(),
            test_problem_paths=problems,
            output_dir=shared / TEST_STATES_DIRNAME,
            seed=42 + fold,
            rule=rule,
        )
        for cell in cells:
            rows, counts = rescored_rows(cell.resolve(), test_states, problems, sibling)
            write_rescored_cell(cell, out_testing / cell.name, rows)
            for key, value in counts.items():
                totals[key] += value
    return totals


def copy_experiment_records(exp_dir: Path, out_exp: Path) -> None:
    """Copy the experiment's top-level JSON records (run_params, variant)."""
    source = exp_dir / "evaluation_results"
    if not source.is_dir():
        return
    target = out_exp / "evaluation_results"
    target.mkdir(parents=True, exist_ok=True)
    for record in source.glob("*.json"):
        shutil.copy2(record, target / record.name)


def _worker(
    cells: List[str], problem_dir: str, out_testing: str, fold: int, gt_rate: int, rule: str,
    sibling: Optional[SiblingModels],
) -> Dict[str, int]:
    return rescore_fold(
        [Path(c) for c in cells], Path(problem_dir), Path(out_testing), fold, gt_rate,
        TestStatesRule(rule), sibling,
    )


def rescore_experiment(
    exp_dir: Path, data_dir: Optional[Path], out_root: Path, rule: TestStatesRule, workers: int,
    sibling: Optional[SiblingModels] = None,
) -> Optional[Dict[str, int]]:
    """Re-score one experiment into its mirror under ``out_root``; ``None`` when skipped."""
    exp_dir = exp_dir.resolve()
    resolved, _ = resolve_data_dir(exp_dir, data_dir.resolve() if data_dir else None)
    if resolved is None or not resolved.is_dir():
        print(f"[SKIP] {exp_dir.name}: data_dir unresolved (pass --data-dir)")
        return None
    problem_dir = resolve_problem_dir(exp_dir, resolved)
    out_exp = (out_root / exp_dir.parent.name / exp_dir.name).resolve()
    out_testing = out_exp / "testing"
    groups = fold_groups(exp_dir / "testing")

    totals = dict.fromkeys(_COUNT_KEYS, 0)
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(groups) or 1)),
                             initializer=worker_init) as pool:
        futures = {
            pool.submit(_worker, [str(c) for c in cells], str(problem_dir), str(out_testing),
                        fold, gt_rate, rule.value, sibling): (fold, gt_rate)
            for (fold, gt_rate), cells in groups.items()
        }
        for future in as_completed(futures):
            counts = future.result()
            print(f"  {exp_dir.parent.name}/{exp_dir.name} fold {futures[future][0]}: {counts}",
                  flush=True)
            for key, value in counts.items():
                totals[key] += value

    copy_experiment_records(exp_dir, out_exp)
    write_json_atomic(out_exp / RESCORE_INFO_FILENAME, {
        "source_experiment": str(exp_dir),
        "problem_dir": str(problem_dir),
        "test_states_rule": rule.value,
        "models_from": str(sibling.experiment) if sibling else None,
        "counts": totals,
    })
    return totals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="Override the data_dir each experiment's run_params.json records.")
    ap.add_argument("--out-root", type=Path, required=True,
                    help="Root of the mirrored tree; the source experiments are only read.")
    ap.add_argument("--test-states-rule", default=TestStatesRule.MIN_DISTINCT.value,
                    choices=[rule.value for rule in TestStatesRule])
    ap.add_argument("--models-from", type=Path, default=None,
                    help="Experiment whose same-named cells supply a model a cell lacks.")
    ap.add_argument("--sibling-label-suffix", default="",
                    help="A label suffix rows carry here and not in --models-from.")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    rule = TestStatesRule(args.test_states_rule)
    sibling = (SiblingModels(args.models_from.resolve(), args.sibling_label_suffix)
               if args.models_from else None)
    for exp_dir in args.experiment_dir:
        totals = rescore_experiment(exp_dir, args.data_dir, args.out_root, rule, args.workers,
                                    sibling)
        if totals is not None:
            print(f"{exp_dir.parent.name}/{exp_dir.name}: {totals}")


if __name__ == "__main__":
    main()
