"""Config-driven batch benchmark runner.

Reads a YAML run config and runs one benchmark experiment per cell, delegating
each cell to ``experiment_runner.main(...)`` (the single-experiment runner).

The default config is the single editable file ``benchmark/run_config.yaml``.
Edit it in place with the desired ``run_name`` and params, then run the batch —
no need to create a new file per run. ``--config`` can override the default.

Two sources are supported via the top-level ``source`` field:
    - ``image``     — real image-pipeline data (ImageDataSource); one cell per domain.
    - ``simulated`` — synthetic in-memory noise (SimulatedDataSource); cells are
      the cartesian product of domains × grid.masking_ps × grid.noising_ps.
      GT trajectories are auto-discovered from ``<data_dir>/gt_trajectories/``.
      A pre-flight check validates every simulated cell's GT trajectories before
      anything runs; if any are missing it aborts up front, printing the exact
      generation command for each offending data_dir.

Results are written by experiment_runner.main to:
    benchmark/running_results/<domain>/<experiment_name>/
A timestamped run manifest (params + per-domain output paths) is archived to:
    benchmark/finished_run_configs/<run_name>/<timestamp>.json
Runs where no cell succeeded (e.g. missing GT trajectories) are archived under:
    benchmark/finished_run_configs/failed_runs/<run_name>/<timestamp>.json

Usage:
    python -m benchmark.benchmark_runner [--config path/to/run_config.yaml] [--dry-run]

Example run config (simulated):
    run_name: sim_run_2026_07
    source: simulated
    shared:
      n_folds: 5
      num_trajectories: [3, 5, 8]
      gt_rates: [0]
      algorithms: [cdps, rosame]
    simulation:
      masking_strategy: percentage
      noising_strategy: percentage
      seed: 42
      grid:
        masking_ps: [0.2, 0.4]
        noising_ps: [0.1, 0.15]
      # Optional: seeds: [42, 142] adds a noise-seed axis; each cell is then
      # named ...__nseed=<seed> and `seed` is not read.
    domains:
      - {domain_key: blocksworld, data_dir: benchmark/data/blocksworld/<experiment>}
      - {domain_key: hanoi,       data_dir: benchmark/data/hanoi/<experiment>}
"""

import argparse
import json
import re
import sys
import traceback
from dataclasses import dataclass, asdict
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

benchmark_path = Path(__file__).resolve().parent
project_root = benchmark_path.parent
sys.path.insert(0, str(project_root))

from benchmark import experiment_runner
from benchmark.algorithms import resolve_algorithms
from benchmark.baselines.regime import DegradationRegime, gate_baselines
from benchmark.evaluation.cfm.cfm_quality_analysis import generate_cfm_quality_analysis
from benchmark.evaluation.cfm.cfm_quality_table import generate_cfm_quality_table
from benchmark.evaluation.experiment_report import generate_experiment_report
from benchmark.experiment_running_helpers.data_source import ImageDataSource, SimulatedDataSource
from benchmark.image_variant_config import add_variant_arguments, apply_variant, requested_variant
from src.utils.gt_setup import GtSetup
from src.observation_degradation.masking import MaskingType
from src.observation_degradation.noising import NoisingType
from src.plan_denoising.milp_denoiser.config import (
    CONFIG_KEYS as MILP_CONFIG_KEYS,
    expand_pisam_milp_ablations,
    select_milp_block,
)
from src.utils.time import create_experiment_timestamp

# Default editable config; override with --config.
DEFAULT_CONFIG_PATH = benchmark_path / "run_config.yaml"
# Where per-run manifests are archived (timestamped, never overwritten).
MANIFEST_ROOT = benchmark_path / "finished_run_configs"
# Runs that never got off the ground (no cell succeeded) go under this subdir.
FAILED_MANIFEST_ROOT = MANIFEST_ROOT / "failed_runs"
# Filesystem-safe timestamp (no ':') for manifest filenames.
_MANIFEST_TIME_FORMAT = "%d-%m-%YT%H-%M-%S"


# ---------------------------------------------------------------------------
# Cell model
# ---------------------------------------------------------------------------

@dataclass
class CellResult:
    """Outcome of running a single run cell."""
    domain_key: str
    experiment_name: str
    result_dir: str
    masking_p: Optional[float]
    noising_p: Optional[float]
    status: str            # "ok" | "failed" | "skipped"
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Config loading & path resolution
# ---------------------------------------------------------------------------

def _load_config(config_path: Path) -> dict:
    """Parse the YAML run config."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Run config must be a mapping, got {type(config)}")
    return config


def _resolve_data_dir(data_dir: str) -> Path:
    """Resolve a (possibly relative) data_dir against the project root."""
    path = Path(data_dir).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _gt_generation_command(data_dir: Path) -> str:
    """The CLI command that generates GT trajectories for a data dir."""
    return f"python -m benchmark.generate_gt_trajectories --experiment-dir {data_dir}"


def _discover_gt_trajectories(data_dir: Path) -> List[Path]:
    """Collect GT .trajectory files from <data_dir>/gt_trajectories/problemN/.

    Mirrors the nested layout written by generate_gt_trajectories.py. When the
    GT trajectories are missing, the raised error carries the exact command that
    generates them for this data_dir.
    """
    gt_root = data_dir / "gt_trajectories"
    hint = f"Generate them with:\n    {_gt_generation_command(data_dir)}"
    if not gt_root.is_dir():
        raise FileNotFoundError(
            f"No gt_trajectories/ dir found under {data_dir}. Expected: {gt_root}\n{hint}"
        )
    paths = sorted(gt_root.glob("*/*.trajectory"), key=_natural_sort_key)
    if not paths:
        raise FileNotFoundError(f"No .trajectory files found under {gt_root}\n{hint}")
    return paths


def _natural_sort_key(path: Path):
    """Order problem1, problem2, ..., problem10 numerically by parent dir name."""
    name = path.parent.name
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', name)]


# ---------------------------------------------------------------------------
# Cell expansion
# ---------------------------------------------------------------------------

def _filter_domains(domains: List[dict], selected: Optional[List[str]]) -> List[dict]:
    """Keep only the domains whose domain_key is in `selected` (order-preserving).

    When `selected` is None/empty, all domains are returned. Unknown keys raise
    a ValueError listing the available domain keys (fail fast on typos).
    """
    if not selected:
        return domains

    available = {d["domain_key"] for d in domains}
    unknown = [key for key in selected if key not in available]
    if unknown:
        raise ValueError(
            f"Unknown domain(s) {unknown} not in config. "
            f"Available: {sorted(available)}"
        )
    selected_set = set(selected)
    return [d for d in domains if d["domain_key"] in selected_set]


def _filter_grid_points(
    values: List[float], selected: Optional[List[float]], axis: str
) -> List[float]:
    """``values`` narrowed to ``selected``, comparing numerically.

    The CSV a job scheduler hands back carries "0.01", the config holds 0.01;
    comparing as floats is what lets one manifest row name one grid point.

    Raises:
        ValueError: if a requested value is not in the config's grid, so a typo
            fails at submit time rather than silently running the whole sweep.
    """
    if selected is None:
        return values
    missing = [s for s in selected if not any(abs(s - v) < 1e-9 for v in values)]
    if missing:
        raise ValueError(
            f"--only-{axis} {missing} not in the config's {axis}ing_ps {values}"
        )
    return [v for v in values if any(abs(s - v) < 1e-9 for s in selected)]


def _expand_cells(
    config: dict,
    selected_domains: Optional[List[str]] = None,
    selected_masks: Optional[List[float]] = None,
    selected_noises: Optional[List[float]] = None,
    selected_seeds: Optional[List[int]] = None,
) -> List[dict]:
    """Build the list of (domain × config) cells from the run config.

    Each cell is a dict with keys: domain_key, data_dir, masking_p, noising_p.
    For image runs masking_p / noising_p are None. When `selected_domains` is
    given, only those domains are expanded (subset run without editing the file).
    A simulated config with ``simulation.seeds`` yields one cell per seed, each
    with a ``seed`` key.
    """
    source = config.get("source")
    if source not in ("image", "simulated"):
        raise ValueError(f"source must be 'image' or 'simulated', got {source!r}")

    domains = config.get("domains") or []
    if not domains:
        raise ValueError("Run config has no 'domains'.")
    domains = _filter_domains(domains, selected_domains)

    if source == "image":
        return [
            {"domain_key": d["domain_key"], "data_dir": d["data_dir"],
             "masking_p": None, "noising_p": None}
            for d in domains
        ]

    sim = config.get("simulation") or {}
    grid = sim.get("grid") or {}
    masking_ps = grid.get("masking_ps")
    noising_ps = grid.get("noising_ps")
    if not masking_ps or not noising_ps:
        raise ValueError("simulation.grid must define non-empty masking_ps and noising_ps.")
    masking_ps = _filter_grid_points(masking_ps, selected_masks, "mask")
    noising_ps = _filter_grid_points(noising_ps, selected_noises, "nois")

    cells = []
    for d, mp, np_ in product(domains, masking_ps, noising_ps):
        cells.append({
            "domain_key": d["domain_key"], "data_dir": d["data_dir"],
            "masking_p": mp, "noising_p": np_,
        })
    seeds = _selected_noise_seeds(sim.get(_SEEDS_KEY), selected_seeds)
    if seeds is None:
        return cells
    return [{**cell, "seed": seed} for cell in cells for seed in seeds]


def _selected_noise_seeds(
    configured: Optional[List[int]], selected: Optional[List[int]]
) -> Optional[List[int]]:
    """The noise seeds of a simulated run, or ``None`` without a seed axis.

    Raises:
        ValueError: if a seed is selected that the config does not list, or
            any seed is selected while the config has no ``seeds``.
    """
    if not configured:
        if selected:
            raise ValueError(f"--only-seed {selected} needs simulation.{_SEEDS_KEY} in the config")
        return None
    if selected is None:
        return list(configured)
    unknown = sorted(set(selected) - set(configured))
    if unknown:
        raise ValueError(f"--only-seed {unknown} not in the config's seeds {configured}")
    return [seed for seed in configured if seed in selected]


def _cell_experiment_name(run_name: str, cell: dict) -> str:
    """Compose a distinct experiment_name for a cell.

    Image cells (no grid) → run_name (domain is already in the result path).
    Simulated cells → run_name__mask=<mp>__noise=<np>, plus __nseed=<seed>
    when the run has a noise-seed axis.
    """
    if cell["masking_p"] is None:
        return run_name
    name = f"{run_name}__mask={cell['masking_p']}__noise={cell['noising_p']}"
    return f"{name}__nseed={cell['seed']}" if "seed" in cell else name


def _cell_experiment_paths(run_name: str, cell: dict) -> Tuple[str, str]:
    """Return (experiment_name, result_dir) for a cell.

    Shared by the run loop and the pre-flight abort path so both compose the
    result directory identically.
    """
    experiment_name = _cell_experiment_name(run_name, cell)
    domain_display_name = _safe_display_name(cell["domain_key"])
    result_dir = str(benchmark_path / "running_results" / domain_display_name / experiment_name)
    return experiment_name, result_dir


# ---------------------------------------------------------------------------
# Data source construction
# ---------------------------------------------------------------------------

def _build_data_source(source: str, sim_cfg: dict, data_dir: Path, cell: dict,
                       gt_setup: GtSetup = GtSetup.INIT):
    """Construct the DataSource for a cell under the run's ``gt_setup``."""
    if source == "image":
        return ImageDataSource(gt_setup=gt_setup)

    gt_paths = _discover_gt_trajectories(data_dir)
    return SimulatedDataSource(
        gt_trajectory_paths=gt_paths,
        masking_strategy=MaskingType(sim_cfg.get("masking_strategy", "percentage")),
        masking_p=cell["masking_p"],
        noising_strategy=NoisingType(sim_cfg.get("noising_strategy", "percentage")),
        noising_p=cell["noising_p"],
        seed=cell.get("seed", sim_cfg.get("seed", 42)),
        gt_setup=gt_setup,
    )


# ---------------------------------------------------------------------------
# main() kwargs assembly
# ---------------------------------------------------------------------------

# Shared-config keys that map onto experiment_runner.main() parameters as-is.
_PASSTHROUGH_KEYS = {
    "n_folds", "cv_scheme", "folds", "frame_axiom_mode",
    "learning_timeout_seconds", "planning_timeout_seconds",
    "fluent_patch_cost", "fluent_patch_weight",
    "model_patch_cost", "model_constraint_weight",
    "max_search_nodes", "search_mode", "node_choosing_strategy",
    "conflict_group_strategy", "fluent_branch_mode",
    "normalize", "force_normalize", "events_tracing", "resume",
    "test_states_rule",
}

# Shared-config keys forwarded to the BASELINE RUNNERS rather than to main().
# `_instantiate` drops any a runner's __init__ does not accept, so listing one
# here does not force every runner to take it.
_RUNNER_KWARG_KEYS = {
    "snapshot_interval", "train_per_trajectory", "mip_traces",
    # The ROSAME train/solve loop's budget: `epochs` total, the first
    # `pre_mip_epochs` of them warmup before any MILP round fires.
    "epochs", "pre_mip_epochs",
    # Transitions per optimizer step. ICAPS-24 pools traces into one
    # DataLoader and defaults to 128 (train.py:150); 0 steps once per trace.
    "batch_size",
    # ROSAME+MILP arms only: divide the base loss terms by the step's
    # transition count (ICAPS-26's B * (T+1)) before adding the pseudo-label CE.
    "normalize_base_loss",
    # Seed for the symbolic ROSAME arms' RNGs (torch, numpy, random).
    "rosame_seed",
    # Symbolic ROSAME arms: the training-loss plateau rule (a mapping of window /
    # min_improvement / patience / min_epochs; absent = off), and the MILP arms'
    # agreement threshold (null = recorded, never a stop rule).
    "rosame_convergence", "agreement_stop",
    # NOLAM: the flip probability it is given ("oracle" = the fold's realised
    # rate, or a pinned float), its negative-precondition variant, and its seed.
    "nolam_noise", "nolam_allow_neg_precs", "nolam_seed", "nolam_log_space",
    # The run's GT setup (src/utils/gt_setup.py): the endpoint states the arms
    # that fix states of their own (a MILP, a CV anchor) fix. Absent = each
    # arm's own anchors, as before setups.
    "gt_setup",
}


# Shared-config keys read by this runner itself, never forwarded to main().
_GATE_KEY = "baseline_regime_gate"
_GATE_MODES = ("strict", "off")
#: The GT setup of a run's data (src/utils/gt_setup.py); builds the data source.
_GT_SETUP_KEY = "gt_setup"
#: The noise-seed axis of a simulated run (``simulation.seeds``).
_SEEDS_KEY = "seeds"
_RUN_LEVEL_KEYS = {_GATE_KEY, _GT_SETUP_KEY}


def _gate_is_strict(shared: dict) -> bool:
    """Whether the regime gate drops arms outside their regime (``strict``, the default)."""
    mode = shared.get(_GATE_KEY, "strict")
    if mode not in _GATE_MODES:
        raise ValueError(f"{_GATE_KEY} must be one of {_GATE_MODES}, got {mode!r}")
    return mode == "strict"


def _cell_regime(source: str, cell: dict, data_dir: Path) -> DegradationRegime:
    """The degradation regime of one cell."""
    if source == "image":
        return DegradationRegime.image(data_dir)
    return DegradationRegime.simulated(cell["masking_p"], cell["noising_p"], data_dir)


def _gate_cell_baselines(
    main_kwargs: Dict[str, Any], regime: DegradationRegime, strict: bool
) -> Dict[str, Any]:
    """``main_kwargs`` with the baselines this cell may run, and the ones it may not."""
    kept, skipped = gate_baselines(main_kwargs["baselines"], regime, strict=strict)
    return {**main_kwargs, "baselines": kept, "skipped_baselines": skipped}


def _build_main_kwargs(shared: dict) -> Dict[str, Any]:
    """Translate the shared config block into experiment_runner.main() kwargs.

    Only keys present in the config are forwarded; anything omitted falls back
    to main()'s own defaults. Unknown keys raise, so a typo (e.g. ``n_fold``) or
    a stale key (e.g. the removed ``mode``) fails loudly instead of being
    silently dropped. The ``baselines`` here are the run's full set; each cell
    narrows them through :func:`_gate_cell_baselines`.
    """
    known_keys = _PASSTHROUGH_KEYS | MILP_CONFIG_KEYS | {
        "num_trajectories", "gt_rates", "algorithms", "baselines",
    } | _RUNNER_KWARG_KEYS | _RUN_LEVEL_KEYS
    unknown = set(shared) - known_keys
    if unknown:
        raise ValueError(
            f"Unknown shared config key(s): {sorted(unknown)}. "
            f"Known keys: {sorted(known_keys)}."
        )

    kwargs: Dict[str, Any] = {}

    for key in _PASSTHROUGH_KEYS:
        if key in shared:
            kwargs[key] = shared[key]

    # List params use different names in main().
    if "num_trajectories" in shared:
        kwargs["num_trajectories_list"] = shared["num_trajectories"]
    if "gt_rates" in shared:
        kwargs["gt_rate_percentages"] = shared["gt_rates"]

    # Algorithms: resolve names → (run_cdps, baseline runners). Accepts either
    # the new `algorithms` key or a legacy `baselines` list (implies cdps too).
    if "algorithms" in shared:
        algorithm_names = shared["algorithms"]
    elif "baselines" in shared:
        algorithm_names = ["cdps"] + [b for b in shared["baselines"] if b != "none"]
    else:
        algorithm_names = ["cdps", "rosame_24"]
    runner_kwargs = {k: shared[k] for k in _RUNNER_KWARG_KEYS if k in shared}
    (kwargs["run_cdps"], kwargs["run_cdps_anchored"], kwargs["run_pisam_milp"],
     kwargs["run_pisam_milp_loop"], kwargs["baselines"]) = resolve_algorithms(
        algorithm_names, **runner_kwargs
    )

    # The block both MILP arms share; each arm pins its own variant from the
    # selected key. Expanded here because an `ablations:` sub-block turns it into
    # several arms, and the run banner has to name them before anything runs.
    # Validated (and rejected on a typo) even when both arms are off, so a bad
    # `pisam_milp:` never sits unnoticed in a config that will later enable one.
    kwargs["pisam_milp_configs"] = expand_pisam_milp_ablations(select_milp_block(shared))

    return kwargs


# ---------------------------------------------------------------------------
# Manifest & summary
# ---------------------------------------------------------------------------

def _index_results_by_domain(results: List[CellResult]) -> Dict[str, List[str]]:
    """Map each domain_key to the list of its cells' output result_dirs."""
    by_domain: Dict[str, List[str]] = {}
    for r in results:
        by_domain.setdefault(r.domain_key, []).append(r.result_dir)
    return by_domain


def _write_manifest(
    run_name: str, source: str, shared: dict, sim_cfg: dict,
    results: List[CellResult], selected_domains: Optional[List[str]] = None,
    failed: bool = False,
) -> Path:
    """Archive a timestamped run manifest under finished_run_configs/.

    The manifest records the run params (for reproducibility), the domain subset
    (if any), every cell's outcome, and a per-domain index of output paths.
    Never overwrites — each run gets its own timestamped file. Runs where no
    cell succeeded are archived under finished_run_configs/failed_runs/ instead.
    """
    timestamp = create_experiment_timestamp(_MANIFEST_TIME_FORMAT)
    root = FAILED_MANIFEST_ROOT if failed else MANIFEST_ROOT
    manifest_dir = root / run_name
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{timestamp}.json"

    manifest = {
        "run_name": run_name,
        "source": source,
        "generated_at": timestamp,
        "run_status": "failed" if failed else "ok",
        "selected_domains": selected_domains or "all",
        "shared": shared,
        "simulation": sim_cfg if source == "simulated" else None,
        "num_cells": len(results),
        "by_domain": _index_results_by_domain(results),
        "cells": [asdict(r) for r in results],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def _print_summary(results: List[CellResult]) -> None:
    """Print a pass/fail summary of all cells."""
    ok = [r for r in results if r.status == "ok"]
    failed = [r for r in results if r.status != "ok"]

    print("\n" + "=" * 80)
    print(f"RUN SUMMARY: {len(ok)}/{len(results)} cells succeeded")
    print("=" * 80)
    for r in results:
        marker = "✓" if r.status == "ok" else "✗"
        cfg = "" if r.masking_p is None else f" (mask={r.masking_p}, noise={r.noising_p})"
        line = f"  {marker} {r.domain_key}{cfg} → {r.experiment_name}"
        if r.error:
            line += f"  [{r.status}: {r.error}]"
        print(line)
    print()


def _finalize_run(
    run_name: str, source: str, shared: dict, simulation_config: dict,
    results: List[CellResult], selected_domains: Optional[List[str]],
) -> List[CellResult]:
    """Archive the manifest, print the summary, and return the results.

    A run where no cell succeeded is archived under failed_runs/ (see
    _write_manifest); the printed label reflects that.
    """
    run_failed = not any(r.status == "ok" for r in results)
    manifest_path = _write_manifest(
        run_name, source, shared, simulation_config, results, selected_domains,
        failed=run_failed,
    )
    _print_summary(results)
    label = "Failed-run manifest" if run_failed else "Manifest"
    print(f"{label} written to: {manifest_path}")
    return results


# ---------------------------------------------------------------------------
# Run driver
# ---------------------------------------------------------------------------

def _missing_gt_data_dirs(experiment_cells: List[dict]) -> Dict[str, str]:
    """Return {data_dir: reason} for cells whose GT trajectories are missing.

    Each unique data_dir is checked once (grid expansion repeats it). An empty
    result means every simulated cell has its GT trajectories ready to go.
    """
    missing: Dict[str, str] = {}
    for data_dir_raw in dict.fromkeys(cell["data_dir"] for cell in experiment_cells):
        resolved = _resolve_data_dir(data_dir_raw)
        if not resolved.exists():
            missing[data_dir_raw] = f"data_dir not found: {resolved}"
            continue
        try:
            _discover_gt_trajectories(resolved)
        except FileNotFoundError as exc:
            missing[data_dir_raw] = str(exc)
    return missing


def _abort_on_missing_gt(
    run_name: str, source: str, shared: dict, simulation_config: dict,
    experiment_cells: List[dict], missing_gt: Dict[str, str],
    selected_domains: Optional[List[str]],
) -> List[CellResult]:
    """Report missing GT trajectories and finalize a failed run without running.

    Prints the fix command for every offending data_dir, records each cell as
    failed, and writes a failed-run manifest. No experiment is executed.
    """
    print("\n" + "=" * 80)
    print("PRE-FLIGHT FAILED — missing GT trajectories; nothing will run.")
    print("=" * 80)
    for data_dir_raw, reason in missing_gt.items():
        print(f"\n- {data_dir_raw}:\n    {reason}")

    results = []
    for cell in experiment_cells:
        experiment_name, result_dir = _cell_experiment_paths(run_name, cell)
        results.append(CellResult(
            domain_key=cell["domain_key"], experiment_name=experiment_name,
            result_dir=result_dir, masking_p=cell["masking_p"], noising_p=cell["noising_p"],
            status="failed",
            error=missing_gt.get(cell["data_dir"], "not run: missing GT for another domain"),
        ))
    return _finalize_run(run_name, source, shared, simulation_config, results, selected_domains)


def _generate_cell_reports(result_dir: Path) -> None:
    """Build the xlsx report + CFM quality plots for a completed cell.

    Best-effort: each report is generated independently and a failure is logged
    but never propagated — a broken report must not fail an experiment that
    already succeeded.
    """
    for label, generate in (
        ("experiment report", generate_experiment_report),
        ("CFM quality analysis", generate_cfm_quality_analysis),
        ("CFM quality table", generate_cfm_quality_table),
    ):
        try:
            print(f"\nGenerating {label} for {result_dir} ...")
            generate(result_dir)
        except Exception as exc:  # noqa: BLE001 — report failure must not fail the cell
            print(f"  ! Skipped {label}: {exc}")


def execute_run(
    run_config: dict, dry_run: bool = False, selected_domains: Optional[List[str]] = None,
    selected_masks: Optional[List[float]] = None,
    selected_noises: Optional[List[float]] = None,
    selected_seeds: Optional[List[int]] = None,
) -> List[CellResult]:
    """Run a benchmark configuration as a batch of experiments — one per cell.

    A run config is expanded into "cells", where each cell is a single
    experiment (a domain paired with one parameter combination). Every cell is
    executed independently via ``experiment_runner.main``; a failed cell is
    recorded and the run continues. Afterwards a timestamped manifest and a
    pass/fail summary are written.

    Args:
        run_config: Parsed run config (see module docstring for the schema).
        dry_run: If True, print the configurations that would run and return
            without executing anything.
        selected_domains: Optional subset of domain_keys to run. None → all
            domains defined in the config.
        selected_masks: Optional subset of ``simulation.grid.masking_ps``. None
            → the whole axis. Narrowing all three selectors to one value each is
            how a scheduler runs a single cell per job off one shared config.
        selected_noises: Optional subset of ``simulation.grid.noising_ps``.
        selected_seeds: Optional subset of ``simulation.seeds``.

    Returns:
        One CellResult per executed cell (empty on a dry run).
    """
    run_name = run_config.get("run_name")
    if not run_name:
        raise ValueError("Run config must define 'run_name'.")
    source = run_config.get("source")
    shared = run_config.get("shared") or {}
    simulation_config = run_config.get("simulation") or {}

    experiment_cells = _expand_cells(
        run_config, selected_domains, selected_masks, selected_noises, selected_seeds
    )
    domains_label = "all domains" if not selected_domains else f"domains={selected_domains}"
    print(f"Run '{run_name}' (source={source}, {domains_label}): {len(experiment_cells)} cell(s)")

    gate_strict = _gate_is_strict(shared)
    shared_experiment_kwargs = _build_main_kwargs(shared)

    if dry_run:
        for cell in experiment_cells:
            experiment_name = _cell_experiment_name(run_name, cell)
            regime = _cell_regime(source, cell, _resolve_data_dir(cell["data_dir"]))
            gated = _gate_cell_baselines(shared_experiment_kwargs, regime, gate_strict)
            note = ""
            if gated["skipped_baselines"]:
                note = f"  [gated out: {', '.join(gated['skipped_baselines'])}]"
            print(f"  - {cell['domain_key']}: {experiment_name}  (data_dir={cell['data_dir']}){note}")
        return []

    # Pre-flight: simulated runs need GT trajectories for every cell. Abort the
    # whole run up front (before any experiment) if any are missing, listing the
    # generation command for each offending data_dir at once.
    if source == "simulated":
        missing_gt = _missing_gt_data_dirs(experiment_cells)
        if missing_gt:
            return _abort_on_missing_gt(
                run_name, source, shared, simulation_config,
                experiment_cells, missing_gt, selected_domains,
            )

    results: List[CellResult] = []

    for cell_index, cell in enumerate(experiment_cells, start=1):
        domain_key = cell["domain_key"]
        experiment_name, result_dir = _cell_experiment_paths(run_name, cell)

        print("\n" + "=" * 80)
        print(f"[cell {cell_index}/{len(experiment_cells)}] domain={domain_key} experiment={experiment_name}")
        print("=" * 80)

        try:
            data_dir = _resolve_data_dir(cell["data_dir"])
            if not data_dir.exists():
                raise FileNotFoundError(f"data_dir not found: {data_dir}")

            data_source = _build_data_source(
                source, simulation_config, data_dir, cell,
                gt_setup=GtSetup.parse(shared.get(_GT_SETUP_KEY)),
            )

            regime = _cell_regime(source, cell, data_dir)
            cell_kwargs = _gate_cell_baselines(shared_experiment_kwargs, regime, gate_strict)
            for name, why in cell_kwargs["skipped_baselines"].items():
                print(f"  [GATE] {name} skipped in {regime.describe()}: {why}")

            experiment_runner.main(
                domain_key=domain_key,
                data_dir=data_dir,
                data_source=data_source,
                experiment_name=experiment_name,
                **cell_kwargs,
            )
            results.append(CellResult(
                domain_key=domain_key, experiment_name=experiment_name, result_dir=result_dir,
                masking_p=cell["masking_p"], noising_p=cell["noising_p"], status="ok",
            ))
            _generate_cell_reports(Path(result_dir))
        except Exception as exc:  # noqa: BLE001 — run must survive a failed cell
            traceback.print_exc()
            results.append(CellResult(
                domain_key=domain_key, experiment_name=experiment_name, result_dir=result_dir,
                masking_p=cell["masking_p"], noising_p=cell["noising_p"],
                status="failed", error=str(exc),
            ))

    return _finalize_run(run_name, source, shared, simulation_config, results, selected_domains)


def _safe_display_name(domain_key: str) -> str:
    """Resolve the domain's display name (result-dir component); fall back to key."""
    try:
        return experiment_runner._resolve_domain_config(domain_key)["display_name"]
    except Exception:  # noqa: BLE001 — manifest path is best-effort before the run
        return domain_key


def selected_training_sizes(configured: List[int], selected: List[int]) -> List[int]:
    """The configured training sizes that were selected, in configured order.

    Raises:
        ValueError: if a selected size is not one the config lists.
    """
    unknown = sorted(set(selected) - set(configured))
    if unknown:
        raise ValueError(f"training sizes {unknown} are not in the config's {configured}")
    return [size for size in configured if size in selected]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Config-driven batch benchmark runner.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                        help=f"Path to the YAML run config (default: {DEFAULT_CONFIG_PATH}).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print all configurations (domain × params) that would run, "
                             "without executing them.")
    parser.add_argument("--only-fold", nargs="*", type=int, default=None,
                        metavar="N", help="Run only these fold indices (default: "
                        "all 0..n_folds-1). The CV split is still defined by "
                        "n_folds, so this selects which folds to run, it does not "
                        "change the split. One fold per job is how a repair run "
                        "recovers a cell without re-entering its finished folds.")
    parser.add_argument("--only-num-trajectories", nargs="*", type=int, default=None,
                        metavar="N", help="Run only these training sizes of the "
                        "config's num_trajectories (default: all of them).")
    parser.add_argument("--only-mask", nargs="*", type=float, default=None,
                        metavar="P", help="Run only these masking_ps values "
                        "(default: the whole axis). One value per job is how a "
                        "SLURM array runs a single cell off a shared config.")
    parser.add_argument("--only-noise", nargs="*", type=float, default=None,
                        metavar="P", help="Run only these noising_ps values "
                        "(default: the whole axis).")
    parser.add_argument("--only-seed", nargs="*", type=int, default=None,
                        metavar="SEED", help="Run only these noise seeds of the "
                        "config's simulation.seeds (default: all of them).")
    parser.add_argument("--domains", nargs="*", default=None, metavar="DOMAIN_KEY",
                        help="Subset of domain_keys to run (space-separated). "
                             "Omit to run all domains in the config.")
    add_variant_arguments(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    config = _load_config(args.config)
    variant = requested_variant(args)
    if variant is not None:
        config = apply_variant(config, variant, domains=args.domains)
    if args.only_fold is not None:
        config.setdefault("shared", {})["folds"] = args.only_fold
    if args.only_num_trajectories is not None:
        config["shared"]["num_trajectories"] = selected_training_sizes(
            config["shared"]["num_trajectories"], args.only_num_trajectories)
    results = execute_run(
        config, dry_run=args.dry_run, selected_domains=args.domains,
        selected_masks=args.only_mask, selected_noises=args.only_noise,
        selected_seeds=args.only_seed,
    )

    if results and any(r.status != "ok" for r in results):
        sys.exit(1)
