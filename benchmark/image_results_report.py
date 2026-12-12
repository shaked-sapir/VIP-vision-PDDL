"""Tables of the image-experiment results report, computed from ``fold_result.json`` rows.

Reads the small-corpora image experiment, its simulated counterparts and the
large-corpora image experiment under a results root and writes every table of
``docs/image-experiments-results-report-2026-12.md`` as markdown, one named
block per table.

Usage::

    python -m benchmark.image_results_report --out tables.md
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

DOMAINS: Tuple[str, ...] = ("blocksworld", "depot", "gripper", "hanoi", "npuzzle")
SMALL_EXPERIMENT = "TO=600__image-small10__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"
LARGE_EXPERIMENT = "large-corpora__image__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"
SIMULATED_PREFIX = "TO=600__sim-small10__setup=init_final__"
HARDWARE_PREFIX = "running_results_small10_pixel26_ep5000"
MAIN_SOURCE = "main tree"
RESCORE_ROOT_MARKER = "teststates_min_distinct"
PROVENANCE_FILE = "merge_provenance.json"
DEFAULT_RESCORE_ROOT = "running_results_small10_teststates_min_distinct"
PREDICTIVE_FIELDS: Tuple[str, ...] = (
    "pred_app_precision",
    "pred_app_recall",
    "pred_eff_precision",
    "pred_eff_recall",
    "pred_undefined_reason",
)
DEFAULT_EXTRA_ROOT_GLOBS: Tuple[str, ...] = (
    "running_results_small10_pixel26_ep5000native_*",
    "running_results_large_pixel26_*",
)

SMALL_SIZES: Tuple[int, ...] = (3, 4, 5, 6, 7, 8)
LARGE_SIZES: Tuple[int, ...] = (10, 50, 100, 500, 2000)
N_FOLDS = 5
LARGE_BUDGET_SECONDS = 3600.0

PLAN_METRICS: Tuple[str, ...] = ("solving_ratio", "false_plans_ratio")
MODEL_METRICS: Tuple[str, ...] = ("precision_overall", "recall_overall")
PREDICTIVE_METRICS: Tuple[str, ...] = (
    "pred_app_precision",
    "pred_app_recall",
    "pred_eff_precision",
    "pred_eff_recall",
)
NO_TEST_STATES = "no_test_states"
BUDGET_STOP_REASONS = frozenset({"timeout", "budget_seconds"})

VLM_ARMS: Tuple[str, ...] = ("PI-SAM", "NPI-SAM", "ROSAME", "ROSAME+MILP")
PIXEL_ARMS: Tuple[str, ...] = ("ROSAME-I 26", "ROSAME-I 26+MILP")
ARM_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("PISAM_MILP_LOOP", "NPI-SAM"),
    ("PISAM", "PI-SAM"),
    ("ROSAME_MILP_24", "ROSAME+MILP"),
    ("ROSAME_24", "ROSAME"),
    ("ROSAME-I_MILP_26", "ROSAME-I 26+MILP"),
    ("ROSAME-I_26", "ROSAME-I 26"),
)
CELL_PATTERN = re.compile(r"fold(\d+)_numtrajs(\d+)")
SIM_LEVELS: Tuple[str, ...] = ("VLM", "sim matched", "sim 5 %", "sim 10 %", "sim 20 %")
SIM_PERCENTAGE_LEVELS: Dict[str, str] = {"0.05": "sim 5 %", "0.1": "sim 10 %", "0.2": "sim 20 %"}
DASH = "–"


@dataclass(frozen=True)
class Row:
    """One algorithm row of one cell's ``fold_result.json``."""

    domain: str
    experiment: str
    cell: str
    fold: int
    size: int
    label: str
    values: Dict[str, Any]
    source: str = MAIN_SOURCE
    merged_from: Optional[str] = None

    @property
    def arm(self) -> str:
        """Display name of the arm the row's label belongs to."""
        return arm_name(self.label)

    @property
    def specific(self) -> Dict[str, Any]:
        """The row's ``algorithm_specific`` block."""
        return self.values.get("algorithm_specific") or {}


def arm_name(label: str) -> str:
    """Map a row label to its arm's display name; unknown labels map to themselves."""
    for prefix, name in ARM_PREFIXES:
        if label.startswith(prefix):
            return name
    return label


def label_tags(label: str) -> Dict[str, str]:
    """Parse the ``__key=value`` parts of a row label."""
    tags: Dict[str, str] = {}
    for part in label.split("__")[1:]:
        key, _, value = part.partition("=")
        tags[key] = value
    return tags


def pixel_version(label: str) -> str:
    """Describe a ROSAME-I row's image size, batch and budget from its label."""
    tags = label_tags(label)
    size = "original size" if tags.get("res") == "native" else f"res {tags.get('res')}"
    if tags.get("res") == "420":
        size = "70% size"
    if "to" in tags:
        budget = f"{int(tags['to']):,} s snapshot"
    elif tags.get("budget") == "none":
        budget = "5,000 epochs, no limit"
    else:
        budget = "600 s"
    batch = f", batch {tags['bs']}" if "bs" in tags else ""
    return f"{size}, {budget}{batch}"


def _strip_bulk(row: Dict[str, Any]) -> Dict[str, Any]:
    """Replace a row's per-epoch loss history by its length."""
    specific = row.get("algorithm_specific")
    if isinstance(specific, dict) and isinstance(specific.get("loss_history"), list):
        specific = dict(specific)
        specific["loss_history_length"] = len(specific.pop("loss_history"))
        row = dict(row)
        row["algorithm_specific"] = specific
    return row


def _read_provenance(cell_dir: Path) -> Dict[str, str]:
    """Map each merged row label of a cell to the name of the root it was merged from."""
    provenance_file = cell_dir / PROVENANCE_FILE
    if not provenance_file.exists():
        return {}
    records = json.loads(provenance_file.read_text())
    return {label: Path(str(record.get("source_root", ""))).name for label, record in records.items()}


def predictive_scoring_note(rows: Sequence[Row]) -> str:
    """Say which scoring a group's predictive values carry: the re-score root's or the run's own."""
    rescored = sum(1 for row in rows if row.merged_from and RESCORE_ROOT_MARKER in row.merged_from)
    if not rows:
        return DASH
    if rescored == len(rows):
        return "re-scored"
    if rescored == 0:
        return "run's own scoring"
    return f"mixed: {rescored} of {len(rows)} re-scored"


def load_rows(experiment_dir: Path, domain: str, source: str = MAIN_SOURCE) -> List[Row]:
    """Read every row of every ``testing/fold*_numtrajs*/fold_result.json`` of an experiment."""
    rows: List[Row] = []
    for result_file in sorted((experiment_dir / "testing").glob("fold*_numtrajs*/fold_result.json")):
        match = CELL_PATTERN.match(result_file.parent.name)
        if match is None:
            continue
        provenance = _read_provenance(result_file.parent)
        for raw in json.loads(result_file.read_text()):
            rows.append(
                Row(
                    domain=domain,
                    experiment=experiment_dir.name,
                    cell=result_file.parent.name,
                    fold=int(match.group(1)),
                    size=int(match.group(2)),
                    label=raw["algorithm"],
                    values=_strip_bulk(raw),
                    source=source,
                    merged_from=provenance.get(raw["algorithm"]),
                )
            )
    return rows


def add_unmerged_rows(rows: List[Row], extra_roots: Sequence[Path], experiment: str) -> None:
    """Append the rows of mirrored out roots that the main tree does not hold yet."""
    present = {(row.domain, row.cell, row.label) for row in rows}
    for root in extra_roots:
        for domain in DOMAINS:
            experiment_dir = root / domain / experiment
            if not experiment_dir.is_dir():
                continue
            for row in load_rows(experiment_dir, domain, source="out root, not merged"):
                if (row.domain, row.cell, row.label) not in present:
                    present.add((row.domain, row.cell, row.label))
                    rows.append(row)


def apply_rescored_predictive(rows: List[Row], rescore_root: Path, experiment: str) -> int:
    """Give rows that carry their run's own predictive scores the re-score root's scores of the same run.

    A row is replaced only when the re-score root holds the same (domain, cell,
    label) with an equal ``learning_time_seconds``. Only the predictive fields change.

    Returns:
        The number of rows whose predictive fields were replaced.
    """
    rescored: Dict[Tuple[str, str, str], Row] = {}
    for domain in DOMAINS:
        experiment_dir = rescore_root / domain / experiment
        if experiment_dir.is_dir():
            for row in load_rows(experiment_dir, domain):
                rescored[(row.domain, row.cell, row.label)] = row
    replaced = 0
    for index, row in enumerate(rows):
        if row.merged_from and RESCORE_ROOT_MARKER in row.merged_from:
            continue
        other = rescored.get((row.domain, row.cell, row.label))
        if other is None or other.values.get("learning_time_seconds") != row.values.get("learning_time_seconds"):
            continue
        values = dict(row.values)
        values.update({field: other.values.get(field) for field in PREDICTIVE_FIELDS})
        rows[index] = Row(
            domain=row.domain, experiment=row.experiment, cell=row.cell, fold=row.fold, size=row.size,
            label=row.label, values=values, source=row.source, merged_from=rescore_root.name,
        )
        replaced += 1
    return replaced


def sources_note(rows: Sequence[Row]) -> str:
    """Name where a group's rows were read from."""
    return ", ".join(sorted({row.source for row in rows})) or DASH


def load_fold_infos(experiment_dir: Path) -> List[Dict[str, Any]]:
    """Read the ``fold_info.json`` of every cell of an experiment."""
    infos: List[Dict[str, Any]] = []
    for info_file in sorted((experiment_dir / "testing").glob("fold*_numtrajs*/fold_info.json")):
        infos.append(json.loads(info_file.read_text()))
    return infos


def _number(value: Any) -> Optional[float]:
    """Return a numeric field as float, or None when it holds no number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def metric_values(rows: Sequence[Row], metric: str) -> Tuple[List[float], int, int]:
    """Collect one metric over rows.

    A predictive value that is undefined for want of test states is left out;
    any other undefined predictive value counts as 0.

    Returns:
        The values, the number of rows left out, and the number counted as 0.
    """
    values: List[float] = []
    excluded = 0
    zeroed = 0
    for row in rows:
        number = _number(row.values.get(metric))
        if number is not None:
            values.append(number)
        elif metric in PREDICTIVE_METRICS and row.values.get("pred_undefined_reason") == NO_TEST_STATES:
            excluded += 1
        elif metric in PREDICTIVE_METRICS:
            values.append(0.0)
            zeroed += 1
        else:
            raise ValueError(f"{row.experiment}/{row.cell}/{row.label}: no value for {metric}")
    return values, excluded, zeroed


def fmt_mean(rows: Sequence[Row], metric: str) -> str:
    """Format the mean of a metric over rows with two decimals."""
    values, _, _ = metric_values(rows, metric)
    return f"{statistics.fmean(values):.2f}" if values else DASH


def undefined_note(rows: Sequence[Row]) -> str:
    """Count the rows whose predictive values were left out or counted as 0."""
    _, excluded, zeroed = metric_values(rows, PREDICTIVE_METRICS[0])
    if not excluded and not zeroed:
        return "0"
    return f"{excluded} left out, {zeroed} as 0"


def cells_note(rows: Sequence[Row], expected: int) -> str:
    """Format a group's cell count against the count of a complete group."""
    count = len({(row.experiment, row.cell) for row in rows})
    return f"{count}" if count == expected else f"{count} of {expected} (partial)"


def is_complete(rows: Sequence[Row], expected: int) -> bool:
    """True when a group holds one row for every expected cell."""
    return len({(row.experiment, row.cell) for row in rows}) == expected and len(rows) == expected


def metric_cells(rows: Sequence[Row], expected: int, metrics: Sequence[str]) -> List[str]:
    """Format the means of several metrics, or a range of the first one for a partial group."""
    if is_complete(rows, expected):
        return [fmt_mean(rows, metric) for metric in metrics]
    if not rows:
        return ["pending"] + [DASH] * (len(metrics) - 1)
    values, _, _ = metric_values(rows, metrics[0])
    return [f"not averaged; range {min(values):.2f} to {max(values):.2f}"] + [DASH] * (len(metrics) - 1)


def markdown_table(header: Sequence[str], body: Iterable[Sequence[str]]) -> str:
    """Render a markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(str(cell) for cell in line) + " |" for line in body)
    return "\n".join(lines)


def group_by(rows: Iterable[Row], key: Callable[[Row], Any]) -> Dict[Any, List[Row]]:
    """Group rows by a key function, keeping first-seen order."""
    groups: Dict[Any, List[Row]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def epochs_run(row: Row) -> Optional[int]:
    """Epochs a ROSAME-I run completed, or reached at its snapshot."""
    specific = row.specific
    for record in (specific.get("early_stopping") or {}).values():
        if isinstance(record, dict) and record.get("ran_epochs") is not None:
            return int(record["ran_epochs"])
    for key in ("ran_epochs", "epochs_run", "loss_history_length"):
        if specific.get(key) is not None:
            return int(specific[key])
    return None


def reached_budget(row: Row, budget_seconds: float) -> bool:
    """True when a row's learner ran to its time budget."""
    specific = row.specific
    reasons = {specific.get("stop_reason"), specific.get("milp_loop_stop_reason"), specific.get("terminated_by")}
    learning = _number(row.values.get("learning_time_seconds")) or 0.0
    return bool(reasons & BUDGET_STOP_REASONS) or learning >= budget_seconds


def spread(values: Sequence[float], digits: int = 0) -> str:
    """Format min / median / max of a list of numbers."""
    if not values:
        return DASH
    return " / ".join(f"{v:,.{digits}f}" for v in (min(values), statistics.median(values), max(values)))


# --------------------------------------------------------------------------
# Small corpora
# --------------------------------------------------------------------------


def small_reference_label(rows: Sequence[Row], arm: str, budget: str) -> Optional[str]:
    """The label of an arm's original-size ROSAME-I rows under one budget, if present."""
    labels = {row.label for row in rows if row.arm == arm}
    for label in sorted(labels):
        tags = label_tags(label)
        if tags.get("res") == "native" and tags.get("budget", "600s") == budget and "to" not in tags:
            return label
    return None


def small_main_groups(rows: Sequence[Row]) -> List[Tuple[str, str, List[Row]]]:
    """The groups of the small all-arms table: (arm, version, rows) per domain."""
    groups: List[Tuple[str, str, List[Row]]] = []
    for arm in VLM_ARMS:
        groups.append((arm, "", [row for row in rows if row.arm == arm]))
    for arm in PIXEL_ARMS:
        for label in sorted({row.label for row in rows if row.arm == arm}):
            groups.append((arm, pixel_version(label), [row for row in rows if row.label == label]))
    return groups


def table_small_all_arms(rows: Sequence[Row]) -> str:
    """Small corpora: every arm and version, all metrics, mean over cells."""
    expected = N_FOLDS * len(SMALL_SIZES)
    header = [
        "Domain", "Arm", "Version", "Cells", "Solved", "False plans", "Precision", "Recall",
        "App. precision", "App. recall", "Eff. precision", "Eff. recall", "Pred. undefined", "Predictive scores",
    ]
    body: List[List[str]] = []
    for domain in DOMAINS:
        domain_rows = [row for row in rows if row.domain == domain]
        for arm, version, group in small_main_groups(domain_rows):
            metrics = metric_cells(group, expected, PLAN_METRICS + MODEL_METRICS + PREDICTIVE_METRICS)
            body.append([
                domain, arm, version, cells_note(group, expected), *metrics,
                undefined_note(group), predictive_scoring_note(group),
            ])
    return markdown_table(header, body)


def table_small_solved_matrix(rows: Sequence[Row]) -> str:
    """Small corpora: solved / false plans per arm (rows) and domain (columns)."""
    expected = N_FOLDS * len(SMALL_SIZES)
    lines: List[List[str]] = []
    specs: List[Tuple[str, Callable[[Row], bool]]] = [(arm, _arm_filter(arm)) for arm in VLM_ARMS]
    for arm in PIXEL_ARMS:
        specs.append((f"{arm}, 600 s, original size", _pixel_filter(arm, "native", "600s")))
        specs.append((f"{arm}, 5,000 epochs, original size", _pixel_filter(arm, "native", "none")))
        specs.append((f"{arm}, 600 s, 70% size", _pixel_filter(arm, "420", "600s")))
        specs.append((f"{arm}, 5,000 epochs, 70% size", _pixel_filter(arm, "420", "none")))
    for name, keep in specs:
        line = [name]
        for domain in DOMAINS:
            group = [row for row in rows if row.domain == domain and keep(row)]
            if not group:
                line.append("not run" if "70%" in name else "pending")
            elif is_complete(group, expected):
                line.append(f"{fmt_mean(group, 'solving_ratio')} / {fmt_mean(group, 'false_plans_ratio')}")
            else:
                line.append(f"partial, {len(group)} of {expected}")
        lines.append(line)
    return markdown_table(["Arm", *DOMAINS], lines)


def _arm_filter(arm: str) -> Callable[[Row], bool]:
    """Predicate selecting the rows of one arm."""
    return lambda row: row.arm == arm


def _pixel_filter(arm: str, res: str, budget: str) -> Callable[[Row], bool]:
    """Predicate selecting one arm's ROSAME-I rows of one size and budget."""

    def keep(row: Row) -> bool:
        tags = label_tags(row.label)
        return (
            row.arm == arm
            and tags.get("res") == res
            and tags.get("budget", "600s") == budget
            and "to" not in tags
        )

    return keep


def hardware_record(results_root: Path, row: Row) -> Optional[Dict[str, Any]]:
    """The hardware record a 5,000-epoch small-corpora run left in its out root, if present."""
    tags = label_tags(row.label)
    if tags.get("budget") != "none":
        return None
    arm_key = "rosame_i_milp_26" if row.arm.endswith("+MILP") else "rosame_i_26"
    native = "native" if tags.get("res") == "native" and row.domain in ("depot", "gripper") else ""
    path = results_root.parent / f"{HARDWARE_PREFIX}{native}_{row.domain}_{arm_key}" / "hardware" / f"{row.cell}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def table_small_pixel_versions(rows: Sequence[Row], results_root: Path) -> str:
    """Small corpora, ROSAME-I 26: every version with epochs reached and time per run."""
    expected = N_FOLDS * len(SMALL_SIZES)
    header = [
        "Domain", "Arm", "Version", "Cells", "Solved", "False plans", "Precision", "Recall",
        "Epochs: min / median / max", "Stop reasons", "Degenerate models",
        "Minutes per run, all runs: min / median / max", "Minutes per run, fold-0 runs alone on a card (runs)",
        "Rows read from",
    ]
    body: List[List[str]] = []
    for domain in DOMAINS:
        domain_rows = [row for row in rows if row.domain == domain and row.arm in PIXEL_ARMS]
        for (arm, label), group in sorted(group_by(domain_rows, lambda r: (r.arm, r.label)).items()):
            epochs = [float(e) for e in (epochs_run(row) for row in group) if e is not None]
            stops = Counter(str(row.specific.get("stop_reason")) for row in group)
            degenerate = sum(1 for row in group if row.specific.get("degenerate"))
            minutes = [float(row.specific.get("training_seconds") or 0.0) / 60.0 for row in group]
            alone: List[float] = []
            recorded = 0
            for row in group:
                record = hardware_record(results_root, row)
                if record is None:
                    continue
                recorded += 1
                if row.fold == 0 and int(record.get("shared_processes") or 1) == 1:
                    alone.append(float(row.specific.get("training_seconds") or 0.0) / 60.0)
            alone_note = f"{spread(alone)} ({len(alone)})" if recorded else "no hardware record"
            body.append([
                domain, arm, pixel_version(label), cells_note(group, expected),
                *metric_cells(group, expected, PLAN_METRICS + MODEL_METRICS),
                spread(epochs), ", ".join(f"{k} x{v}" for k, v in sorted(stops.items())),
                str(degenerate), spread(minutes), alone_note, sources_note(group),
            ])
    return markdown_table(header, body)


def table_small_pixel_by_size(rows: Sequence[Row]) -> str:
    """Small corpora, ROSAME-I 26: solved share per training size, one line per version."""
    header = ["Domain", "Arm", "Version", *[f"{size}" for size in SMALL_SIZES]]
    body: List[List[str]] = []
    for domain in DOMAINS:
        domain_rows = [row for row in rows if row.domain == domain and row.arm in PIXEL_ARMS]
        for (arm, label), group in sorted(group_by(domain_rows, lambda r: (r.arm, r.label)).items()):
            line = [domain, arm, pixel_version(label)]
            for size in SMALL_SIZES:
                at_size = [row for row in group if row.size == size]
                line.append(fmt_mean(at_size, "solving_ratio") if is_complete(at_size, N_FOLDS) else f"{len(at_size)} of {N_FOLDS}")
            body.append(line)
    return markdown_table(header, body)


# --------------------------------------------------------------------------
# Small corpora against simulated noise
# --------------------------------------------------------------------------


def simulated_level(experiment_name: str) -> Optional[str]:
    """The noise level a simulated experiment folder belongs to."""
    if not experiment_name.startswith(SIMULATED_PREFIX):
        return None
    tags = label_tags("x__" + experiment_name[len(SIMULATED_PREFIX):])
    if tags.get("nstrat") == "random":
        return "sim matched"
    return SIM_PERCENTAGE_LEVELS.get(tags.get("noise", ""))


def pooled_flip_rate(infos: Sequence[Dict[str, Any]]) -> str:
    """Flipped atoms over all atoms of the cells' training observations, endpoint states included."""
    atoms = sum(int((info.get("realised_corruption") or {}).get("n_atoms") or 0) for info in infos)
    flipped = sum(int((info.get("realised_corruption") or {}).get("n_flipped") or 0) for info in infos)
    return f"{100.0 * flipped / atoms:.2f} %" if atoms else DASH


def load_simulated(results_root: Path) -> Tuple[Dict[Tuple[str, str], List[Row]], Dict[Tuple[str, str], List[Dict[str, Any]]], Dict[Tuple[str, str], int]]:
    """Load the simulated counterparts: rows, fold infos and experiment counts per (domain, level)."""
    rows: Dict[Tuple[str, str], List[Row]] = defaultdict(list)
    infos: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    experiments: Dict[Tuple[str, str], int] = Counter()
    for domain in DOMAINS:
        domain_dir = results_root / domain
        if not domain_dir.is_dir():
            continue
        for experiment_dir in sorted(domain_dir.iterdir()):
            level = simulated_level(experiment_dir.name)
            if level is None:
                continue
            rows[(domain, level)].extend(load_rows(experiment_dir, domain))
            infos[(domain, level)].extend(load_fold_infos(experiment_dir))
            experiments[(domain, level)] += 1
    return rows, infos, experiments


def table_vlm_vs_simulated(small_rows: Sequence[Row], results_root: Path) -> str:
    """Small corpora: the four VLM-trajectory arms on VLM data and on each simulated noise level."""
    sim_rows, sim_infos, sim_experiments = load_simulated(results_root)
    per_experiment = N_FOLDS * len(SMALL_SIZES)
    header = ["Domain", "Data", "Cells", "Flip rate, all training states", *[f"{arm}: solved / false plans" for arm in VLM_ARMS]]
    body: List[List[str]] = []
    for domain in DOMAINS:
        for level in SIM_LEVELS:
            if level == "VLM":
                rows = [row for row in small_rows if row.domain == domain]
                infos = load_fold_infos(results_root / domain / SMALL_EXPERIMENT)
                expected = per_experiment
            else:
                rows = sim_rows.get((domain, level), [])
                infos = sim_infos.get((domain, level), [])
                expected = per_experiment * sim_experiments.get((domain, level), 0)
            line = [domain, level]
            cells = len({(row.experiment, row.cell) for row in rows})
            line.append(f"{cells}" if cells == expected and cells else f"{cells} of {expected}")
            line.append(pooled_flip_rate(infos))
            for arm in VLM_ARMS:
                group = [row for row in rows if row.arm == arm]
                if group and is_complete(group, expected):
                    line.append(f"{fmt_mean(group, 'solving_ratio')} / {fmt_mean(group, 'false_plans_ratio')}")
                else:
                    line.append(f"partial, {len(group)} of {expected}")
            body.append(line)
    return markdown_table(header, body)


def table_simulated_undefined(results_root: Path) -> str:
    """Simulated counterparts: rows whose predictive values are undefined, by reason."""
    sim_rows, _, _ = load_simulated(results_root)
    body: List[List[str]] = []
    for (domain, level), rows in sorted(sim_rows.items()):
        for row in rows:
            if any(_number(row.values.get(metric)) is None for metric in PREDICTIVE_METRICS):
                body.append([domain, level, row.arm, row.experiment.rsplit("__", 1)[-1], row.cell, str(row.values.get("pred_undefined_reason"))])
    if not body:
        body.append(["none", "", "", "", "", ""])
    return markdown_table(["Domain", "Level", "Arm", "Seed", "Cell", "Reason"], body)


# --------------------------------------------------------------------------
# Large corpora
# --------------------------------------------------------------------------


def table_large_vlm_arms(rows: Sequence[Row], domain: str) -> str:
    """Large corpora, one domain: the four VLM-trajectory arms per training size."""
    header = [
        "Size", "Arm", "Folds", "Solved", "False plans", "Precision", "Recall", "App. precision", "App. recall",
        "Eff. precision", "Eff. recall", "Pred. undefined", "Learning time (s): mean / max",
        f"Folds that reached {LARGE_BUDGET_SECONDS:,.0f} s",
    ]
    body: List[List[str]] = []
    for size in LARGE_SIZES:
        for arm in VLM_ARMS:
            group = [row for row in rows if row.domain == domain and row.size == size and row.arm == arm]
            times = [_number(row.values.get("learning_time_seconds")) or 0.0 for row in group]
            time_note = f"{statistics.fmean(times):,.0f} / {max(times):,.0f}" if is_complete(group, N_FOLDS) else DASH
            body.append([
                f"{size:,}", arm, cells_note(group, N_FOLDS),
                *metric_cells(group, N_FOLDS, PLAN_METRICS + MODEL_METRICS + PREDICTIVE_METRICS),
                undefined_note(group), time_note,
                str(sum(1 for row in group if reached_budget(row, LARGE_BUDGET_SECONDS))),
            ])
    return markdown_table(header, body)


def table_large_solved_matrix(rows: Sequence[Row]) -> str:
    """Large corpora: solved / false plans per domain and arm (rows) and training size (columns)."""
    body: List[List[str]] = []
    for domain in DOMAINS:
        for arm in VLM_ARMS:
            line = [domain, arm]
            for size in LARGE_SIZES:
                group = [row for row in rows if row.domain == domain and row.size == size and row.arm == arm]
                if is_complete(group, N_FOLDS):
                    line.append(f"{fmt_mean(group, 'solving_ratio')} / {fmt_mean(group, 'false_plans_ratio')}")
                else:
                    line.append(f"partial, {len(group)} of {N_FOLDS}")
            body.append(line)
    return markdown_table(["Domain", "Arm", *[f"{size:,}" for size in LARGE_SIZES]], body)


def table_large_budget(rows: Sequence[Row]) -> str:
    """Large corpora: the cells whose learner ran to the time budget."""
    body: List[List[str]] = []
    vlm_rows = [row for row in rows if row.arm in VLM_ARMS]
    for (domain, arm, size), group in sorted(group_by(vlm_rows, lambda r: (r.domain, r.arm, r.size)).items()):
        hit = [row for row in group if reached_budget(row, LARGE_BUDGET_SECONDS)]
        if hit:
            times = [_number(row.values.get("learning_time_seconds")) or 0.0 for row in hit]
            body.append([domain, arm, f"{size:,}", f"{len(hit)} of {len(group)}", f"{min(times):,.0f} to {max(times):,.0f}"])
    if not body:
        body.append(["none", "", "", "", ""])
    return markdown_table(["Domain", "Arm", "Size", "Folds at the budget", "Their learning time (s)"], body)


def table_large_pixel(rows: Sequence[Row]) -> str:
    """Large corpora, ROSAME-I 26: every (domain, size, label) group present, with its fold count."""
    header = [
        "Domain", "Size", "Arm", "Version", "Folds", "Solved", "False plans", "Precision", "Recall",
        "App. precision", "App. recall", "Eff. precision", "Eff. recall",
        "Epochs: min / median / max", "Hours per run: min / median / max", "Degenerate models", "Rows read from",
    ]
    pixel_rows = [row for row in rows if row.arm in PIXEL_ARMS]
    body: List[List[str]] = []
    for (domain, size, arm, label), group in sorted(group_by(pixel_rows, lambda r: (r.domain, r.size, r.arm, r.label)).items()):
        epochs = [float(e) for e in (epochs_run(row) for row in group) if e is not None]
        hours = [(_number(row.values.get("learning_time_seconds")) or 0.0) / 3600.0 for row in group]
        body.append([
            domain, f"{size:,}", arm, pixel_version(label), cells_note(group, N_FOLDS),
            *metric_cells(group, N_FOLDS, PLAN_METRICS + MODEL_METRICS + PREDICTIVE_METRICS),
            spread(epochs), spread(hours, digits=1), str(sum(1 for row in group if row.specific.get("degenerate"))),
            sources_note(group),
        ])
    if not body:
        body.append(["no ROSAME-I row in the result tree"] + [""] * (len(header) - 1))
    return markdown_table(header, body)


def table_row_counts(small_rows: Sequence[Row], large_rows: Sequence[Row]) -> str:
    """Rows found per experiment, domain and label."""
    body: List[List[str]] = []
    for name, rows in (("small", small_rows), ("large", large_rows)):
        for (domain, label), group in sorted(group_by(rows, lambda r: (r.domain, r.label)).items()):
            sizes = Counter(row.size for row in group)
            body.append([
                name, domain, f"`{label}`", str(len(group)),
                ", ".join(f"{s}: {n}" for s, n in sorted(sizes.items())), sources_note(group),
            ])
    return markdown_table(["Corpus", "Domain", "Row label", "Rows", "Rows per training size", "Rows read from"], body)


def build_tables(
    results_root: Path, extra_roots: Sequence[Path] = (), rescore_root: Optional[Path] = None
) -> Dict[str, str]:
    """Compute every table of the report, keyed by its name."""
    small_rows: List[Row] = []
    large_rows: List[Row] = []
    for domain in DOMAINS:
        small_rows.extend(load_rows(results_root / domain / SMALL_EXPERIMENT, domain))
        large_rows.extend(load_rows(results_root / domain / LARGE_EXPERIMENT, domain))
    add_unmerged_rows(small_rows, extra_roots, SMALL_EXPERIMENT)
    add_unmerged_rows(large_rows, extra_roots, LARGE_EXPERIMENT)
    if rescore_root is not None and rescore_root.is_dir():
        replaced = apply_rescored_predictive(small_rows, rescore_root, SMALL_EXPERIMENT)
        logger.info("small rows given the re-score root's predictive scores: %d", replaced)
    logger.info("rows read: small %d, large %d", len(small_rows), len(large_rows))
    tables: Dict[str, str] = {
        "row_counts": table_row_counts(small_rows, large_rows),
        "small_solved_matrix": table_small_solved_matrix(small_rows),
        "small_all_arms": table_small_all_arms(small_rows),
        "small_pixel_versions": table_small_pixel_versions(small_rows, results_root),
        "small_pixel_by_size": table_small_pixel_by_size(small_rows),
        "vlm_vs_simulated": table_vlm_vs_simulated(small_rows, results_root),
        "simulated_undefined": table_simulated_undefined(results_root),
        "large_solved_matrix": table_large_solved_matrix(large_rows),
        "large_budget": table_large_budget(large_rows),
        "large_pixel": table_large_pixel(large_rows),
    }
    for domain in DOMAINS:
        tables[f"large_vlm_arms_{domain}"] = table_large_vlm_arms(large_rows, domain)
    return tables


def write_tables(tables: Dict[str, str], out_path: Path) -> None:
    """Write the tables to one markdown file, each under a heading with its name."""
    blocks = [f"## {name}\n\n{table}\n" for name, table in tables.items()]
    out_path.write_text("\n".join(blocks))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-root", type=Path, default=Path("benchmark/running_results"))
    parser.add_argument("--out", type=Path, required=True, help="markdown file the tables are written to")
    parser.add_argument(
        "--extra-root-glob",
        action="append",
        default=None,
        help="glob, beside the results root, of mirrored out roots whose rows are not merged yet (repeatable)",
    )
    parser.add_argument(
        "--rescore-root-name",
        default=DEFAULT_RESCORE_ROOT,
        help="folder beside the results root holding the small experiment re-scored on min_distinct test states",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Compute the tables and write them."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    globs = args.extra_root_glob if args.extra_root_glob is not None else list(DEFAULT_EXTRA_ROOT_GLOBS)
    extra_roots = sorted(root for pattern in globs for root in args.results_root.parent.glob(pattern) if root.is_dir())
    tables = build_tables(args.results_root, extra_roots, args.results_root.parent / args.rescore_root_name)
    write_tables(tables, args.out)
    logger.info("%d tables written to %s", len(tables), args.out)


if __name__ == "__main__":
    main()
