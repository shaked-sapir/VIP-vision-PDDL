"""Compare an image experiment with its simulated counterparts, per domain.

    python -m benchmark.evaluation.vlm_vs_simulated_report --spec <spec.yaml> --out <tables.md> [--json <out.json>]

The spec names, per domain, the image experiment (its result folder and its
corpus) and the simulated columns (a label, the result folders of the column's
noise seeds, and the simulated corpus). For every column the report gives

  * per arm, the mean over the column's cells of the solving, syntactic and
    predictive metrics of ``fold_result.json``;
  * the mask and flip rates of the observations the arms learned from, on
    interior frames (frames 1..T-1), pooled over the column's cells;
  * how the flips are distributed: per predicate, false positives against
    false negatives, and flip persistence into the next frame.

The image column's observations are the corpus's inferred trajectories after
fold preparation (endpoint states from the GT, frame-axiom repair), prepared
here in a temporary copy. A simulated column's are each cell's
``original_observations/``.

A predictive value that is undefined because the fold has no test state is
left out of its mean; any other undefined value counts as 0.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from benchmark.algorithm_adapters.lamanna.realised_rates import (
    gt_trajectory_lookup,
    realised_corruption,
)
from benchmark.experiment_running_helpers.trajectory_utils import (
    pregenerate_all_gt_frame_axiom_files,
)
from benchmark.image_interior_rates import INTERIOR, PredicateTally, tally_trajectories
from src.utils.config import load_config
from src.utils.corpus_layout import GT_SUBPATH, IMAGE_POOL_SUBPATH, POOL_SUBPATH, pool_problem_dirs
from src.utils.file_hash import file_sha256
from src.utils.gt_setup import GtSetup

METRICS: Tuple[Tuple[str, str], ...] = (
    ("solving_ratio", "solved"),
    ("false_plans_ratio", "false plans"),
    ("precision_overall", "precision"),
    ("recall_overall", "recall"),
    ("pred_app_precision", "app. precision"),
    ("pred_app_recall", "app. recall"),
    ("pred_eff_precision", "eff. precision"),
    ("pred_eff_recall", "eff. recall"),
)
NO_TEST_STATES = "no_test_states"
PREPARED_SUFFIX = "gtrate0_frame_axioms"
ORIGINAL_OBSERVATIONS = "original_observations"

Trajectory = Tuple[Path, Path, Path]


@dataclass
class Structure:
    """Interior-frame error counts of a set of observations."""

    per_predicate: Dict[str, PredicateTally] = field(
        default_factory=lambda: defaultdict(PredicateTally))
    n_flipped_with_next: int = 0
    n_flip_persisted: int = 0
    n_trajectories: int = 0

    def add(self, other: "Structure") -> None:
        """Add another set's counts to this one."""
        for name, tally in other.per_predicate.items():
            mine = self.per_predicate[name]
            for key, value in asdict(tally).items():
                setattr(mine, key, getattr(mine, key) + value)
        self.n_flipped_with_next += other.n_flipped_with_next
        self.n_flip_persisted += other.n_flip_persisted
        self.n_trajectories += other.n_trajectories

    def summary(self) -> Dict[str, object]:
        """Totals, rates and the distribution figures of the report."""
        tallies = self.per_predicate
        atoms = sum(t.atoms for t in tallies.values())
        masked = sum(t.masked for t in tallies.values())
        false_positive = sum(t.false_positive for t in tallies.values())
        false_negative = sum(t.false_negative for t in tallies.values())
        flipped = false_positive + false_negative
        worst = max(tallies, key=lambda name: tallies[name].flipped, default=None)
        worst_flips = tallies[worst].flipped if worst else 0
        return {
            "trajectories": self.n_trajectories,
            "atoms": atoms,
            "mask_rate": masked / atoms if atoms else None,
            "flip_rate": flipped / atoms if atoms else None,
            "flipped": flipped,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "worst_predicate": worst if worst_flips else None,
            "worst_predicate_share": worst_flips / flipped if flipped else None,
            "worst_predicate_flip_rate": (
                worst_flips / tallies[worst].atoms if worst_flips else None),
            "worst_predicate_atom_share": tallies[worst].atoms / atoms if worst_flips else None,
            "predicates_with_flips": sum(1 for t in tallies.values() if t.flipped),
            "predicates": len(tallies),
            "flip_persistence": (
                self.n_flip_persisted / self.n_flipped_with_next
                if self.n_flipped_with_next else None),
            "n_flipped_with_next": self.n_flipped_with_next,
            "per_predicate": {name: tallies[name].rates() for name in sorted(tallies)},
        }


class StructureMeter:
    """Measures observations against a corpus's GT, once per distinct file content."""

    def __init__(self, domain_file: Path, gt_lookup: Mapping[str, Path]) -> None:
        self._domain_file = domain_file
        self._gt_lookup = gt_lookup
        self._cache: Dict[Tuple[str, str, str], Structure] = {}

    def measure(self, trajectory: Trajectory) -> Structure:
        """The interior-frame counts of one observation."""
        key = (trajectory[2].stem, file_sha256(trajectory[0]), file_sha256(trajectory[1]))
        if key not in self._cache:
            self._cache[key] = self._measure(trajectory)
        return self._cache[key]

    def _measure(self, trajectory: Trajectory) -> Structure:
        with contextlib.redirect_stdout(io.StringIO()):
            tallies = tally_trajectories([trajectory], self._domain_file, self._gt_lookup)
            corruption = realised_corruption(
                [trajectory], self._domain_file, self._gt_lookup,
                uncounted_setup=GtSetup.INIT_FINAL)
        structure = Structure(n_trajectories=1)
        structure.per_predicate.update(tallies[INTERIOR])
        structure.n_flipped_with_next = corruption.n_flipped_with_next
        structure.n_flip_persisted = corruption.n_flip_persisted
        return structure


def cell_dirs(experiment_dir: Path) -> List[Path]:
    """The finished cells of an experiment, sorted."""
    return sorted(
        cell for cell in (experiment_dir / "testing").glob("fold*_numtrajs*_gtrate*")
        if (cell / "fold_result.json").exists()
    )


def cell_rows(cells: Iterable[Path]) -> List[dict]:
    """Every ``fold_result.json`` row of the given cells."""
    rows: List[dict] = []
    for cell in cells:
        rows.extend(json.loads((cell / "fold_result.json").read_text()))
    return rows


def metric_mean(rows: Sequence[dict], metric: str) -> Tuple[Optional[float], int]:
    """``(mean, rows counted)`` of one metric over an arm's rows."""
    values: List[float] = []
    for row in rows:
        value = row.get(metric)
        if isinstance(value, (int, float)):
            values.append(float(value))
        elif not (metric.startswith("pred_")
                  and row.get("pred_undefined_reason") == NO_TEST_STATES):
            values.append(0.0)
    return (sum(values) / len(values) if values else None), len(values)


def arm_metrics(rows: Sequence[dict], arms: Sequence[str]) -> Dict[str, Dict[str, object]]:
    """Per arm: its row count and the mean of every report metric."""
    result: Dict[str, Dict[str, object]] = {}
    for arm in arms:
        arm_rows = [row for row in rows if row.get("algorithm") == arm]
        metrics: Dict[str, object] = {"rows": len(arm_rows)}
        for metric, _label in METRICS:
            metrics[metric], metrics[f"{metric}__n"] = metric_mean(arm_rows, metric)
        result[arm] = metrics
    return result


def prepare_image_pool(corpus: Path, domain_file: Path, work_dir: Path) -> Path:
    """Fold-prepare a copy of an image corpus's text files; return the copy's root."""
    target = work_dir / corpus.parent.name
    for problem_dir in pool_problem_dirs(corpus / IMAGE_POOL_SUBPATH):
        copy_dir = target / IMAGE_POOL_SUBPATH / problem_dir.name
        copy_dir.mkdir(parents=True)
        name = problem_dir.name
        for file_name in (f"{name}.pddl", f"{name}.trajectory", f"{name}.masking_info",
                          f"{name}_trajectory.json"):
            shutil.copy2(problem_dir / file_name, copy_dir / file_name)
    shutil.copytree(corpus / GT_SUBPATH, target / GT_SUBPATH)
    with contextlib.redirect_stdout(io.StringIO()):
        pregenerate_all_gt_frame_axiom_files(
            pool_problem_dirs(target / IMAGE_POOL_SUBPATH), domain_file, [0],
            "after_gt_only", gt_setup=GtSetup.INIT_FINAL)
    return target


def image_cell_trajectories(cell: Path, prepared_corpus: Path) -> List[Trajectory]:
    """The prepared observations of an image cell's training problems."""
    info = json.loads((cell / "fold_info.json").read_text())
    pool = prepared_corpus / IMAGE_POOL_SUBPATH
    return [
        (pool / entry["problem"] / f"{entry['problem']}_{PREPARED_SUFFIX}.trajectory",
         pool / entry["problem"] / f"{entry['problem']}_{PREPARED_SUFFIX}.masking_info",
         pool / entry["problem"] / f"{entry['problem']}.pddl")
        for entry in info["trajectories"]
    ]


def simulated_cell_trajectories(cell: Path, corpus: Path) -> List[Trajectory]:
    """The frozen observations of a simulated cell's training problems."""
    info = json.loads((cell / "fold_info.json").read_text())
    observations = cell / ORIGINAL_OBSERVATIONS
    pool = corpus / POOL_SUBPATH
    return [
        (observations / entry["trajectory_file"], observations / entry["masking_file"],
         pool / entry["problem"] / f"{entry['problem']}.pddl")
        for entry in info["trajectories"]
    ]


def fold_signature(cells: Iterable[Path]) -> Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    """``{cell name: (training problems, test problems)}``."""
    signature = {}
    for cell in cells:
        info = json.loads((cell / "fold_info.json").read_text())
        signature[cell.name] = (
            tuple(entry["problem"] for entry in info["trajectories"]),
            tuple(info["test_problems"]),
        )
    return signature


def column_report(
    cells: Sequence[Path], trajectories_of, meter: StructureMeter, arms: Sequence[str]
) -> Dict[str, object]:
    """Arm metrics and observation structure of one column's cells."""
    structure = Structure()
    for cell in cells:
        for trajectory in trajectories_of(cell):
            structure.add(meter.measure(trajectory))
    return {
        "cells": len(cells),
        "arms": arm_metrics(cell_rows(cells), arms),
        "structure": structure.summary(),
    }


def domain_report(domain: str, spec: dict, arms: Sequence[str], work_dir: Path) -> Dict[str, object]:
    """Every column of one domain; also checks the columns share the image run's folds."""
    domain_file = Path(load_config()["domains"][domain]["domain_file"])
    image = spec["image"]
    image_corpus = Path(image["corpus"])
    image_cells = cell_dirs(Path(image["experiment"]))
    prepared = prepare_image_pool(image_corpus, domain_file, work_dir)
    image_meter = StructureMeter(domain_file, gt_trajectory_lookup(prepared))
    columns: Dict[str, object] = {
        image["label"]: column_report(
            image_cells, lambda cell: image_cell_trajectories(cell, prepared), image_meter, arms)
    }
    reference = fold_signature(image_cells)
    mismatches: List[str] = []
    for column in spec["simulated"]:
        corpus = Path(column["corpus"])
        meter = StructureMeter(domain_file, gt_trajectory_lookup(corpus))
        cells: List[Path] = []
        for experiment in column["experiments"]:
            experiment_cells = cell_dirs(Path(experiment))
            signature = fold_signature(experiment_cells)
            mismatches.extend(
                f"{experiment}: {name}" for name in sorted(set(reference) | set(signature))
                if reference.get(name) != signature.get(name))
            cells.extend(experiment_cells)
        columns[column["label"]] = column_report(
            cells, lambda cell, corpus=corpus: simulated_cell_trajectories(cell, corpus),
            meter, arms)
        columns[column["label"]]["experiments"] = len(column["experiments"])
    return {"columns": columns, "fold_mismatches": mismatches}


def _fmt(value: object, percent: bool = False, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if percent:
        return f"{100 * float(value):.{digits}f} %"
    return f"{float(value):.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def render_domain(domain: str, report: Mapping[str, object], arm_labels: Mapping[str, str]) -> List[str]:
    """The markdown tables of one domain."""
    columns: Mapping[str, dict] = report["columns"]
    labels = list(columns)
    lines = [f"### {domain}", ""]
    rate_rows = [
        ["cells (folds x sizes x seeds)", *[str(columns[c]["cells"]) for c in labels]],
        ["interior mask rate", *[_fmt(columns[c]["structure"]["mask_rate"], True) for c in labels]],
        ["interior flip rate", *[_fmt(columns[c]["structure"]["flip_rate"], True) for c in labels]],
    ]
    lines += _table(["", *labels], rate_rows) + [""]
    metric_rows = []
    for arm, arm_label in arm_labels.items():
        for metric, metric_label in METRICS:
            metric_rows.append([
                arm_label, metric_label,
                *[_fmt(columns[c]["arms"][arm][metric]) for c in labels],
            ])
    lines += _table(["arm", "metric", *labels], metric_rows) + [""]
    structure_rows = []
    for key, label, percent in (
        ("flipped", "flipped atoms (pooled over cells)", False),
        ("worst_predicate", "predicate with most flips", None),
        ("worst_predicate_share", "its share of all flips", True),
        ("worst_predicate_atom_share", "its share of all atoms", True),
        ("worst_predicate_flip_rate", "its own flip rate", True),
        ("predicates_with_flips", "predicates with a flip", False),
        ("false_positive", "false positives", False),
        ("false_negative", "false negatives", False),
        ("flip_persistence", "flip persistence into next frame", True),
    ):
        cells = []
        for column in labels:
            value = columns[column]["structure"][key]
            if percent is None:
                cells.append(str(value) if value else "n/a")
            elif percent:
                cells.append(_fmt(value, True, 1))
            else:
                cells.append(str(value))
        structure_rows.append([label, *cells])
    structure_rows.insert(6, [
        "predicates in the domain",
        *[str(columns[c]["structure"]["predicates"]) for c in labels],
    ])
    lines += _table(["error structure, interior frames", *labels], structure_rows) + [""]
    return lines


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="markdown tables")
    parser.add_argument("--json", type=Path, default=None, help="the numbers behind the tables")
    args = parser.parse_args()
    spec = yaml.safe_load(args.spec.read_text())
    arm_labels: Dict[str, str] = spec["arms"]
    reports: Dict[str, object] = {}
    lines: List[str] = []
    with tempfile.TemporaryDirectory() as work_dir:
        for domain, domain_spec in spec["domains"].items():
            report = domain_report(domain, domain_spec, list(arm_labels), Path(work_dir) / domain)
            reports[domain] = report
            lines += render_domain(domain, report, arm_labels)
            for mismatch in report["fold_mismatches"]:
                print(f"FOLD MISMATCH {domain}: {mismatch}")
            print(f"{domain}: {len(report['columns'])} columns")
    args.out.write_text("\n".join(lines) + "\n")
    if args.json:
        args.json.write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
