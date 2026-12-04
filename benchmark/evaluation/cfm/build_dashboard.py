"""Build the VIP results dashboard — simulation + image — as one dark HTML page.

Driven entirely by ``dashboard_config.yaml`` (next to this file). The page has a
Simulation / Image toggle; within each, a metric nav switches every view.

Simulation section (per domain: a mask x noise grid-search):
  - a colour-coded summary heatmap (Best CFM / Last CFM toggle), columns grouped
    by p_mask with p_n sub-columns and white separators between mask blocks;
  - a data-corruption table (avg fluents/state): a leading "masked" column per
    p_mask block, then flipped values coloured per p_n;
  - stacked charts: one row per (p_mask, p_n) config, all domains across, using
    the shared-x plot copies so every cell shares an x-axis per domain.

Image section (single experiment per domain):
  - a summary heatmap row over domains (Best / Last), plus a per-domain chart row;
  - the realised corruption of each domain's folds (mask rate, flip rate with
    frame 0 apart from frames 1..T, flip persistence), pooled over the folds.

Numbers are derived, not guessed:
  best/last CFM  -> max/min and final of the padded-mean trend (per metric);
  masked/state   -> avg predicates per line in .masking_info (simulation);
  flipped/state  -> noise_ratio * unmasked-candidate pool (the percentage noiser;
                    simulation only -- an image cell has no nominal noise_ratio);
  image rates    -> the ``realised_corruption`` block each fold's fold_info.json
                    records, measured against the corpus gt_trajectories/
                    (fold_corruption.py; backfill_realised_corruption.py for old cells).

Usage:
    python -m benchmark.evaluation.cfm.build_dashboard          # HTML only (fast)
    python -m benchmark.evaluation.cfm.build_dashboard --regen-plots   # + shared-x PNGs
        [--config PATH] [--refresh-stats] [--domains ...]

By default the shared-x trend PNGs are reused (only the HTML is rebuilt). Pass
--regen-plots to (re)generate them; that writes just the per-metric trend PNGs
the page uses, not the full plot suite.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import yaml

from benchmark.evaluation.cfm.cfm_quality_analysis import (
    ERROR_BANDS,
    compute_padded_trend,
    compute_padded_trend_band,
    find_instance_dirs,
    get_max_solution_index,
    load_cfm_metrics,
    load_fluent_patch_counts,
    _apply_axis_scaling,
    _BOUNDED_METRICS,
)
from benchmark.backfill_common import find_test_states
from benchmark.evaluation.predictive_metrics import NO_SIMULATOR, NO_TEST_STATES
from benchmark.experiment_running_helpers.fold_corruption import read_fold_corruption
from src.utils.atomic_json import read_json_or_none

# Error band drawn around the mean in trend plots (see compute_padded_trend_band).
# Overridden by the ``error_band`` key in dashboard_config.yaml.
DEFAULT_ERROR_BAND = "std"

# What a fold without any test state does to the predictive series: scored 0
# like every other undefined row, or left out of the fold values. Overridden by
# the ``no_test_states_folds`` key in dashboard_config.yaml.
NO_TEST_STATES_POLICIES = ("zero", "exclude")
DEFAULT_NO_TEST_STATES_POLICY = "zero"


def instance_counts(instance_dirs: List[Path]) -> List[int]:
    """[contributing, total]: instances with >= 1 CFM, and the total found."""
    contrib = sum(1 for d in instance_dirs if load_cfm_metrics(d))
    return [contrib, len(instance_dirs)]


def anchored_instance_counts(instance_dirs: List[Path]) -> Optional[List[int]]:
    """[contributing, total] for the anchored variant, or None if not backfilled.

    An instance contributes when its ``cdps_anchored/`` subdir holds >= 1
    numbered CFM; the total is ALL fold instances (same denominator as the
    plain count), so the two badges are directly comparable.
    """
    anch = [d / "cdps_anchored" for d in instance_dirs]
    present = [d for d in anch if (d / "all_solutions_metrics.json").exists()]
    if not present:
        return None
    contrib = sum(1 for d in present if load_cfm_metrics(d))
    return [contrib, len(instance_dirs)]

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CONFIG = Path(__file__).resolve().parent / "dashboard_config.yaml"

SHARED_SUBDIR = "CFM_quality_shared"   # shared-x copies for the sim charts
RAW_SUBDIR = "CFM_quality"             # raw own-x plots (used by the image section)
CELL_PATTERN = re.compile(r"mask=([0-9.]+)__noise=([0-9.]+)")
_STATS_FILENAME = "_grid_fluent_stats.json"
INVERT_METRICS = {"fluent_patch_count"}  # lower is better


# ── Cell discovery ─────────────────────────────────────────────────────────

def parse_cell(dir_name: str) -> Optional[tuple[str, str]]:
    """Return (p_mask, p_noise) as strings parsed from a folder name, or None."""
    m = CELL_PATTERN.search(dir_name)
    return (m.group(1), m.group(2)) if m else None


def find_grid_cells(domain_dir: Path, prefix: Optional[str]) -> List[Path]:
    """Return a domain's grid-cell dirs, sorted by (p_mask, p_noise)."""
    cells = [
        c for c in domain_dir.iterdir()
        if c.is_dir()
        and (prefix is None or c.name.startswith(prefix))
        and parse_cell(c.name) is not None
    ]
    return sorted(cells, key=lambda p: tuple(float(x) for x in parse_cell(p.name)))


# ── Metric best/last ───────────────────────────────────────────────────────

def _metric_source(key: str) -> str:
    return "conflict_free_solutions_log" if key == "fluent_patch_count" else "all_solutions_metrics"


# ── Learning-curve data (per-algorithm, per-instance) ──────────────────────

_INSTANCE_RE = re.compile(r"^fold(\d+)_numtrajs(\d+)_gtrate(\d+)$")

# Our own series (derived from CDPS's CFM set); baselines are discovered from
# fold_result.json rows. Rows carrying these labels belong to us and are NOT
# baselines. Older result files also carry an internal "PISAM" row, marked
# ``_internal_phase``; the PI-SAM baseline arm writes the same label without it.
_OUR_ROW_LABELS = {"CDPS"}
_LEGACY_INTERNAL_LABEL = "PISAM"
CDPS_SERIES = "CDPS"
ORACLE_SERIES = "CDPS (oracle)"
# The init+final-anchored CDPS variant. It carries its own fold_result.json row
# (and its own CFM set under cdps_anchored/), so the dashboard discovers it like
# a baseline series but gives it a fixed CDPS-family label/colour below.
ANCHORED_SERIES = "CDPS_ANCHORED"


def _finite(v) -> bool:
    """True for real, finite numbers (guards against NaN leaking into the JSON payload)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _cfm_last_and_best(instance_dir: Path, metric_keys: List[str]) -> Dict[str, Dict[str, float]]:
    """Per metric: the last CFM's value (returned model) and the oracle best.

    The anchored variant's series is built the SAME way from its own CFM set
    (``cdps_anchored/all_solutions_metrics.json``): last-CFM values, and no
    entry at all when it found no CFM. This mirrors the plain-CDPS convention —
    both series drop their failures — instead of the old row-based source,
    which fell back to the conflicted final model on failed instances and made
    the anchored averages incomparable.
    """
    out: Dict[str, Dict[str, float]] = {CDPS_SERIES: {}, ORACLE_SERIES: {}}
    cfms = load_cfm_metrics(instance_dir)
    if cfms:
        cfms = sorted(cfms, key=lambda c: c["solution_index"])
        for key in metric_keys:
            vals = [c[key] for c in cfms if _finite(c.get(key))]
            if not vals:
                continue
            last = cfms[-1].get(key)
            if _finite(last):
                out[CDPS_SERIES][key] = last
            out[ORACLE_SERIES][key] = min(vals) if key in INVERT_METRICS else max(vals)

    anch_dir = instance_dir / "cdps_anchored"
    if (anch_dir / "all_solutions_metrics.json").exists():
        acfms = load_cfm_metrics(anch_dir)
        if acfms:
            acfms = sorted(acfms, key=lambda c: c["solution_index"])
            avals = {}
            for key in metric_keys:
                last = acfms[-1].get(key)
                if _finite(last):
                    avals[key] = last
            if avals:
                out[ANCHORED_SERIES] = avals
    if "fluent_patch_count" in metric_keys:
        entries = load_fluent_patch_counts(instance_dir)
        if entries:
            entries = sorted(entries, key=lambda e: e["index"])
            counts = [e["fluent_patch_count"] for e in entries if _finite(e.get("fluent_patch_count"))]
            if counts:
                out[CDPS_SERIES]["fluent_patch_count"] = counts[-1]
                out[ORACLE_SERIES]["fluent_patch_count"] = min(counts)
        # CDPS-family metric for the anchored variant too: its own CFM log,
        # same last-entry convention, absent when it found no CFM. This lets
        # the fluent-patch-count heat/Δ/curves compare CDPS vs CDPS_ANCHORED
        # instead of showing "–" for the anchored side.
        aentries = load_fluent_patch_counts(anch_dir)
        if aentries:
            aentries = sorted(aentries, key=lambda e: e["index"])
            acounts = [e["fluent_patch_count"] for e in aentries if _finite(e.get("fluent_patch_count"))]
            if acounts:
                out.setdefault(ANCHORED_SERIES, {})["fluent_patch_count"] = acounts[-1]
    return out


#: Predictive metrics that a recorded ``pred_undefined_reason`` scores as 0.
#: The model was applicable in no test state (or could not be simulated at
#: all), which is a floor, not a missing measurement; the raw ``null`` and its
#: reason stay on disk.
_UNDEFINED_AS_ZERO_METRICS = frozenset({
    "pred_app_precision", "pred_app_recall",
    "pred_eff_precision", "pred_eff_recall",
})


def _undefined_as_zero(row: dict, metric_keys: List[str]) -> Dict[str, float]:
    """``{metric: 0.0}`` for the predictive metrics this row leaves undefined."""
    if not row.get("pred_undefined_reason"):
        return {}
    return {
        k: 0.0
        for k in metric_keys
        if k in _UNDEFINED_AS_ZERO_METRICS and row.get(k) is None
    }


def _fold_rows(instance_dir: Path) -> List[dict]:
    """The rows of an instance's fold_result.json; empty when absent or unreadable."""
    marker = instance_dir / "fold_result.json"
    if not marker.exists():
        return []
    try:
        return json.loads(marker.read_text())
    except json.JSONDecodeError:
        return []


def _test_states_file_is_empty(instance_dir: Path) -> bool:
    """True when the instance's fold has a test_states.json holding no state."""
    path = find_test_states(instance_dir)
    states = read_json_or_none(path) if path is not None else None
    return isinstance(states, dict) and not any(states.values())


def row_lacks_test_states(row: dict, states_file_empty: bool) -> bool:
    """True when this row's predictive metrics are undefined for want of test states.

    Either the row says so (``no_test_states``), or it recorded ``no_simulator``
    while the fold's test_states.json is empty, which is how a row written
    before the ``no_test_states`` reason reports the same fold.
    """
    reason = row.get("pred_undefined_reason")
    return reason == NO_TEST_STATES or (reason == NO_SIMULATOR and states_file_empty)


def instance_lacks_test_states(instance_dir: Path) -> bool:
    """True when any row of the instance is undefined for want of test states."""
    rows = _fold_rows(instance_dir)
    if not any(row.get("pred_undefined_reason") in (NO_TEST_STATES, NO_SIMULATOR) for row in rows):
        return False
    empty = _test_states_file_is_empty(instance_dir)
    return any(row_lacks_test_states(row, empty) for row in rows)


def _baseline_rows(instance_dir: Path, metric_keys: List[str],
                   exclude_no_test_states: bool = False) -> Dict[str, Dict[str, float]]:
    """Per baseline algorithm: its metric values from fold_result.json.

    An undefined predictive metric is scored 0. With ``exclude_no_test_states``
    a row that is undefined for want of test states is the exception: its
    predictive metrics are left out. The decision is per row.
    """
    rows = _fold_rows(instance_dir)
    states_file_empty = exclude_no_test_states and _test_states_file_is_empty(instance_dir)
    out: Dict[str, Dict[str, float]] = {}
    for row in rows:
        alg = row.get("algorithm")
        legacy = alg == _LEGACY_INTERNAL_LABEL and row.get("_internal_phase")
        if not alg or alg in _OUR_ROW_LABELS or alg == ANCHORED_SERIES or legacy:
            # CDPS_ANCHORED is ours: its series comes from its own CFM set
            # (see _cfm_last_and_best), not from the returned-model row —
            # the row falls back to a conflicted final model when the search
            # found no CFM, which would mix failures into the series.
            continue
        vals = {k: row[k] for k in metric_keys if _finite(row.get(k))}
        if not (exclude_no_test_states and row_lacks_test_states(row, states_file_empty)):
            vals.update(_undefined_as_zero(row, metric_keys))
        if vals:
            out[alg] = vals
    return out


def cell_learning_curves(testing_dir: Path, metric_keys: List[str],
                         no_test_states_policy: str = DEFAULT_NO_TEST_STATES_POLICY) -> Dict:
    """Assemble per-algorithm learning-curve data for one experiment cell.

    Returns ``{"ntrajs": [...], "algs": {alg: {metric: {ntraj: [fold values]}}}}``
    where fold values are the raw per-fold metric values at that trajectory
    count (aggregation — mean/band — happens client-side in the dashboard).

    When some instance's fold has no test states the result also carries
    ``"no_test_states": {"policy": ..., "folds": {ntraj: count}}``. Under
    ``"zero"`` the rows undefined for want of test states are fold values of 0;
    under ``"exclude"`` those rows, and only those, are left out.
    """
    series: Dict[str, Dict[str, Dict[int, List[float]]]] = {}
    ntrajs: set = set()
    stateless: Dict[int, int] = {}

    def _add(alg: str, ntraj: int, vals: Dict[str, float]) -> None:
        for key, v in vals.items():
            series.setdefault(alg, {}).setdefault(key, {}).setdefault(ntraj, []).append(v)

    for inst in find_instance_dirs(testing_dir):
        m = _INSTANCE_RE.match(inst.name)
        if not m:
            continue
        ntraj = int(m.group(2))
        ntrajs.add(ntraj)
        for alg, vals in _cfm_last_and_best(inst, metric_keys).items():
            _add(alg, ntraj, vals)
        if instance_lacks_test_states(inst):
            stateless[ntraj] = stateless.get(ntraj, 0) + 1
        exclude = no_test_states_policy == "exclude"
        for alg, vals in _baseline_rows(inst, metric_keys, exclude_no_test_states=exclude).items():
            _add(alg, ntraj, vals)

    curves = {
        "ntrajs": sorted(ntrajs),
        "algs": {alg: {k: {str(t): v for t, v in per.items()}
                       for k, per in metrics.items()}
                 for alg, metrics in series.items()},
    }
    if stateless:
        curves["no_test_states"] = {
            "policy": no_test_states_policy,
            "folds": {str(t): n for t, n in sorted(stateless.items())},
        }
    return curves


def no_test_states_policy(cfg: dict) -> str:
    """The config's ``no_test_states_folds`` policy; raises on an unknown value."""
    policy = cfg.get("no_test_states_folds", DEFAULT_NO_TEST_STATES_POLICY)
    if policy not in NO_TEST_STATES_POLICIES:
        raise ValueError(
            f"dashboard_config.yaml: unknown no_test_states_folds '{policy}'. "
            f"Available: {', '.join(NO_TEST_STATES_POLICIES)}")
    return policy


def metric_stats(instance_dirs: List[Path], key: str) -> Optional[Dict[str, float]]:
    """Best/last value (and their CFM index) of a metric's padded-mean trend."""
    sol, means, _stds, _n = compute_padded_trend(instance_dirs, key, source=_metric_source(key))
    if len(sol) == 0:
        return None
    means = [float(v) for v in means]
    sol = [int(v) for v in sol]
    if key in INVERT_METRICS:
        bi = min(range(len(means)), key=lambda i: means[i])
    else:
        bi = max(range(len(means)), key=lambda i: means[i])
    return {"best": round(means[bi], 3), "best_i": sol[bi],
            "last": round(means[-1], 3), "last_i": sol[-1]}


def all_metric_stats(instance_dirs: List[Path], metrics: List[dict]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for m in metrics:
        s = metric_stats(instance_dirs, m["key"])
        if s is not None:
            out[m["key"]] = s
    return out


# ── Fluent statistics (masked / flipped per state) ─────────────────────────

def _masked_per_state(masking_info_path: Path) -> List[int]:
    lines = [ln.strip() for ln in masking_info_path.read_text().splitlines()]
    return [0 if not ln else len(ln.split(", ")) for ln in lines[1:]]  # skip initial state


def _candidate_counts(cell: Path) -> List[int]:
    """Unmasked-candidate count per state (t>=1): total grounded fluents minus
    the masked count.

    Deliberately avoids applying masking (``load_masked_observation``): we only
    parse and ground the noisy trajectory to get the total fluent universe, then
    subtract the masked count read straight from the ``.masking_info`` text. This
    is robust for any p_mask (the mask-application path fails on masked cells).
    """
    from pddl_plus_parser.lisp_parsers import DomainParser

    from src.utils.pddl_state import (
        ground_observation_completely,
        get_state_grounded_predicates,
    )
    from src.utils.pddl_trajectory import parse_trajectory_with_declared_types

    counts: List[int] = []
    for fold in sorted(cell.glob("testing/*")):
        domain_file = fold / "domain_reference.pddl"
        obs_dir = fold / "original_observations"
        if not domain_file.exists() or not obs_dir.is_dir():
            continue
        domain = DomainParser(domain_file, partial_parsing=True).parse_domain()
        for tf in sorted(obs_dir.glob("*.trajectory")):
            mf = tf.with_suffix(".masking_info")
            if not mf.exists():
                continue
            obs = parse_trajectory_with_declared_types(tf, domain)
            grounded = ground_observation_completely(domain, obs)
            states = [grounded.components[0].previous_state] + [
                c.next_state for c in grounded.components
            ]
            masked = _masked_per_state(mf)  # one entry per state t>=1
            for i in range(1, len(states)):
                total = len(get_state_grounded_predicates(states[i]))
                mc = masked[i - 1] if i - 1 < len(masked) else 0
                counts.append(max(0, total - mc))
    return counts


def cell_fluent_stats(cell: Path, noise_ratio: float) -> Dict[str, Optional[float]]:
    """Avg masked and flipped fluents per state for one cell."""
    masked = [c for mf in sorted(cell.glob("testing/*/original_observations/*.masking_info"))
              for c in _masked_per_state(mf)]
    out: Dict[str, Optional[float]] = {
        "masked": round(statistics.mean(masked), 1) if masked else None,
        "flipped": None,
    }
    try:
        cand = _candidate_counts(cell)
    except Exception as exc:  # noqa: BLE001 — degrade gracefully (e.g. no PDDL parser)
        print(f"    [stats] candidates unavailable for {cell.name}: {exc}")
        cand = []
    if cand:
        # Noise flips noise_ratio of the *unmasked* pool per state; report the
        # continuous average so the dependence on masking stays visible (rounding
        # each state to an integer collapses small differences at low noise).
        out["flipped"] = round(noise_ratio * statistics.mean(cand), 1)
    return out


def stats_cache_path(domain_dir: Path, prefix: Optional[str]) -> Path:
    """The stats cache for one simulation prefix of a domain: ``_grid_fluent_stats__<prefix>.json``,
    or the unsuffixed name when no prefix is configured."""
    if not prefix:
        return domain_dir / _STATS_FILENAME
    return domain_dir / f"{Path(_STATS_FILENAME).stem}__{prefix}.json"


def load_or_compute_stats(
    domain_dir: Path, cells: List[Path], refresh: bool, prefix: Optional[str] = None,
) -> Dict[str, dict]:
    cache = stats_cache_path(domain_dir, prefix)
    if cache.exists() and not refresh:
        data = json.loads(cache.read_text())
        if not any(v and v.get("flipped") is None for v in data.values()):
            return data
    stats: Dict[str, dict] = {}
    for cell in cells:
        m, n = parse_cell(cell.name)
        print(f"    fluent stats: {cell.name}")
        stats[f"{m}_{n}"] = cell_fluent_stats(cell, float(n))
    cache.write_text(json.dumps(stats, indent=2))
    return stats


# ── Shared-x plot copies (simulation charts) ───────────────────────────────

def _plot_trend_thumb(solution_ids, center, lower, upper, metric_key: str,
                      output_path: Path, x_max: Optional[int]) -> None:
    """A lean grid thumbnail: mean line + error band, tick numbers kept, but no
    title, axis labels, legend or footnote (the grid supplies those via the
    domain/config labels and the corner axis key).
    """
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    if len(solution_ids) == 1:
        # No conflicts: one CFM only. Show a bold point at its value + a note,
        # keeping the same axes as every other cell.
        val = float(center[0])
        ax.plot(solution_ids, center, "o", color="#1B6DB5", markersize=8, zorder=5)
        label = f"{val:.0f}" if metric_key == "fluent_patch_count" else f"{val:.2f}"
        ax.annotate(label, xy=(0, val), xytext=(8, -3), textcoords="offset points",
                    ha="left", va="top", fontsize=8, fontweight="bold", color="#1B6DB5")
        ax.text(0.5, 0.5, "single model\n(no conflicts)", transform=ax.transAxes,
                ha="center", va="center", color="#888888", fontsize=8)
    else:
        ax.plot(solution_ids, center, color="#1B6DB5", linewidth=1.4)
        lo, hi = np.asarray(lower), np.asarray(upper)
        if metric_key in _BOUNDED_METRICS:
            lo, hi = np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)
        ax.fill_between(solution_ids, lo, hi, color="#1B6DB5", alpha=0.2)
    _apply_axis_scaling(ax, metric_key)          # integer x ticks + fixed y scale
    if x_max and x_max > 0:
        margin = max(0.5, 0.02 * x_max)
        ax.set_xlim(-margin, x_max + margin)
    ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _generate_shared_trend_plots(cell: Path, x_max: int, metrics: List[dict],
                                 error_band: str = DEFAULT_ERROR_BAND) -> None:
    """Write only the lean per-metric trend PNGs (shared x) the dashboard uses."""
    out_dir = cell / "evaluation_results" / SHARED_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    instance_dirs = find_instance_dirs(cell / "testing")
    for m in metrics:
        key = m["key"]
        sol, center, lower, upper, _n = compute_padded_trend_band(
            instance_dirs, key, source=_metric_source(key), band=error_band)
        if len(sol) == 0:
            continue
        _plot_trend_thumb(sol, center, lower, upper, key, out_dir / f"{key}_trend.png", x_max)


def regenerate_shared_x_plots(cells: List[Path], metrics: List[dict],
                              error_band: str = DEFAULT_ERROR_BAND) -> None:
    """Write shared-x trend PNGs (CFM_quality_shared/) for a domain's cells."""
    per_max = {c: (get_max_solution_index(c) or 0) for c in cells}
    domain_max = max(per_max.values(), default=0)
    if domain_max == 0:
        return
    # Includes single-CFM cells (noise=0): they get a one-point plot with the
    # same shared x-axis and a "single model" note (see _plot_trend_thumb).
    for cell in cells:
        _generate_shared_trend_plots(cell, domain_max, metrics, error_band)


# ── Data assembly ──────────────────────────────────────────────────────────

def _rel(png: Path, out_dir: Path) -> str:
    return os.path.relpath(png, out_dir).replace(os.sep, "/")


def img_src(png: Path, out_dir: Path, embed: bool) -> str:
    """A relative ``<img src>`` path, or a self-contained base64 data URI when
    ``embed`` is set (so the whole page can be shared as one file)."""
    if embed:
        return "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
    return _rel(png, out_dir)


DATA_SIZES = ("small", "large")


def exclusions_by_size(raw) -> Dict[str, List[str]]:
    """``exclude_algorithms`` as ``{"all": [...], "small": [...], "large": [...]}``.

    A plain list applies to every data size; a mapping names the size each
    list applies to, with ``all`` for both.
    """
    if not raw:
        return {"all": [], "small": [], "large": []}
    if isinstance(raw, list):
        return {"all": [str(a) for a in raw], "small": [], "large": []}
    if isinstance(raw, dict):
        unknown = set(raw) - {"all", "small", "large"}
        if unknown:
            raise ValueError(f"exclude_algorithms: unknown data size(s) {sorted(unknown)}")
        return {size: [str(a) for a in (raw.get(size) or [])] for size in ("all", "small", "large")}
    raise ValueError("exclude_algorithms must be a list or a mapping by data size")


def _algorithms_in(part: dict) -> set:
    """Algorithm names that actually have rows in one built payload.

    Arm names live under ``curves["algs"]`` -- ``stats`` is keyed by metric, not
    by algorithm. Walks both payload shapes: simulation nests
    ``cells[domain][cell]``, image nests ``domains_data[domain]``. Used to build
    each selector pair's legend from data rather than from the config's mode
    list, since the two data sizes ran different arm sets.
    """
    found: set = set()

    def _harvest(node) -> None:
        algs = ((node or {}).get("curves") or {}).get("algs")
        if isinstance(algs, dict):
            found.update(str(k) for k in algs)
        elif isinstance(algs, list):
            found.update(str(a) for a in algs)

    for domain_cells in (part.get("cells") or {}).values():
        for cell in (domain_cells or {}).values():
            _harvest(cell)
    for domain in (part.get("domains_data") or {}).values():
        _harvest(domain)
    return found


def mode_block(cfg: dict, mode: str, data_size: str) -> dict:
    """The ``mode``/``data_size`` config block, or ``{}`` when unconfigured.

    A config written before the data-size split has ``simulation.prefix``
    directly; that shape is read as the ``small`` block so an old config keeps
    working and its runs stay where they were.
    """
    block = cfg.get(mode) or {}
    if any(k in block for k in DATA_SIZES):
        return block.get(data_size) or {}
    return block if data_size == "small" else {}


def build_sim_data(cfg: dict, root: Path, out_dir: Path, metrics: List[dict],
                   regen: bool, refresh: bool, embed: bool,
                   data_size: str = "small") -> dict:
    prefixes = mode_block(cfg, "simulation", data_size).get("prefix", {})
    masks, noises = set(), set()
    cells_out: Dict[str, dict] = {}

    for domain in cfg["domains"]:
        domain_dir = root / domain
        if not domain_dir.is_dir():
            continue
        cells = find_grid_cells(domain_dir, prefixes.get(domain))
        if not cells:
            continue
        print(f"  [sim] {domain}: {len(cells)} cells")
        if regen:
            print("    regenerating shared-x trend plots...")
            regenerate_shared_x_plots(cells, metrics, error_band=cfg.get("error_band", DEFAULT_ERROR_BAND))
        fluent = load_or_compute_stats(domain_dir, cells, refresh, prefixes.get(domain))

        cells_out[domain] = {}
        for cell in cells:
            m, n = parse_cell(cell.name)
            masks.add(m); noises.add(n)
            key = f"{m}_{n}"
            instance_dirs = find_instance_dirs(cell / "testing")
            stats = all_metric_stats(instance_dirs, metrics)
            max_id = get_max_solution_index(cell)
            if max_id is not None:
                status = "single" if max_id == 0 else "ok"
            elif instance_dirs:
                # Instances exist but no numbered-CFM set: an arms-only sweep,
                # where CDPS never ran. Not "missing" -- the cell has every
                # arm's metrics, it just has no CFM index to plot against.
                status = "no_cfm"
            else:
                status = "missing"
            shared = cell / "evaluation_results" / SHARED_SUBDIR
            pngs = {mk["key"]: img_src(shared / f'{mk["key"]}_trend.png', out_dir, embed)
                    for mk in metrics if (shared / f'{mk["key"]}_trend.png').exists()}
            fl = fluent.get(key, {})
            cells_out[domain][key] = {
                "status": status, "stats": stats, "pngs": pngs,
                "masked": fl.get("masked"), "flipped": fl.get("flipped"),
                "n": instance_counts(instance_dirs),
                "n_anch": anchored_instance_counts(instance_dirs),
                "curves": cell_learning_curves(cell / "testing", [mk["key"] for mk in metrics],
                                               no_test_states_policy(cfg)),
            }

    return {
        "cells": cells_out,
        "masks": sorted(masks, key=float),
        "noises": sorted(noises, key=float),
    }


# ── Image corruption (the recorded realised rates) ─────────────────────────

def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def image_corruption_summary(instance_dirs: List[Path]) -> Optional[dict]:
    """Pooled realised corruption over the instances whose fold_info.json records it.

    Counts are summed across folds before dividing, so a fold with more atoms
    weighs more; ``flip_rate`` is over visible (unmasked) atoms, as the
    recorded block defines it. ``None`` when no instance was measured, which
    the page reports as a prompt to run ``backfill_realised_corruption``.
    """
    blocks = [b for b in (read_fold_corruption(d) for d in instance_dirs) if b]
    if not blocks:
        return None

    def pooled(group: Optional[str]) -> Dict[str, Optional[float]]:
        parts = [b[group] if group else b for b in blocks]
        atoms = sum(int(p.get("n_atoms", 0)) for p in parts)
        masked = sum(int(p.get("n_masked", 0)) for p in parts)
        flipped = sum(int(p.get("n_flipped", 0)) for p in parts)
        return {"mask_rate": _ratio(masked, atoms), "flip_rate": _ratio(flipped, atoms - masked)}

    total, frame0, later = pooled(None), pooled("frame0"), pooled("later_frames")
    n_states = sum(int(b.get("n_states", 0)) for b in blocks)
    n_atoms = sum(int(b.get("n_atoms", 0)) for b in blocks)
    return {
        "n_instances": len(blocks),
        "n_atoms_per_state": round(n_atoms / n_states, 1) if n_states else None,
        "mask_rate": total["mask_rate"],
        "flip_rate": total["flip_rate"],
        "frame0_mask_rate": frame0["mask_rate"],
        "frame0_flip_rate": frame0["flip_rate"],
        "later_mask_rate": later["mask_rate"],
        "later_flip_rate": later["flip_rate"],
        "flip_persistence": _ratio(
            sum(int(b.get("n_flip_persisted", 0)) for b in blocks),
            sum(int(b.get("n_flipped_with_next", 0)) for b in blocks),
        ),
    }


def inherit_modes(alg_modes: Dict[str, List[str]], labels: Iterable[str]) -> Dict[str, List[str]]:
    """The registry plus, for each unregistered label, the modes of its arm.

    A label ``A__k=v`` is a variant of arm ``A`` (``__res=native``,
    ``__mode=converge``, ``__anchor=init`` ...) and lives where its arm does.
    The longest registered ``__``-prefix wins, so ``ROSAME-I_26__res=native``
    inherits from ``ROSAME-I_26`` even though ``ROSAME-I_2`` is not a key.
    Labels with no registered arm are left unlisted and keep the default of
    both modes.
    """
    out = dict(alg_modes)
    for label in labels:
        if label in out:
            continue
        parts = label.split("__")
        for cut in range(len(parts) - 1, 0, -1):
            base = "__".join(parts[:cut])
            if base in alg_modes:
                out[label] = list(alg_modes[base])
                break
    return out


def regenerate_image_thumbs(exp: Path, metrics: List[dict],
                            error_band: str = DEFAULT_ERROR_BAND) -> None:
    """Write lean trend thumbnails for one image experiment (own x-axis)."""
    out_dir = exp / "evaluation_results" / SHARED_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    instance_dirs = find_instance_dirs(exp / "testing")
    for m in metrics:
        key = m["key"]
        sol, center, lower, upper, _n = compute_padded_trend_band(
            instance_dirs, key, source=_metric_source(key), band=error_band)
        if len(sol) == 0:
            continue
        _plot_trend_thumb(sol, center, lower, upper, key, out_dir / f"{key}_trend.png", None)  # own x


DEFAULT_IMAGE_VARIANT = "default"


def image_variants(cfg: dict, data_size: str) -> List[dict]:
    """The image variants of one data size, in display order.

    ``image.<size>.variants`` lists them, or ``variants_file`` names a YAML file
    holding that list: ``key``, ``label``, ``experiment_dir`` and optional
    ``display_names`` / ``include_algorithms`` / ``exclude_algorithms``. A bare
    ``experiment_dir`` is one more variant keyed ``default``, listed last when
    other variants exist and labelled by ``experiment_dir_label``.
    """
    block = mode_block(cfg, "image", data_size)
    listed = [dict(variant) for variant in block.get("variants") or []]
    variants_file = block.get("variants_file")
    if variants_file and (_PROJECT_ROOT / variants_file).exists():
        listed.extend(yaml.safe_load((_PROJECT_ROOT / variants_file).read_text()) or [])
    bare = block.get("experiment_dir") or {}
    if bare or not listed:
        listed.append({"key": DEFAULT_IMAGE_VARIANT, "experiment_dir": bare,
                       "label": block.get("experiment_dir_label", "" if not listed else "original run")})
    return listed


def build_image_data(cfg: dict, root: Path, out_dir: Path, metrics: List[dict],
                     regen: bool, embed: bool, data_size: str = "small",
                     experiment_dirs: Optional[Dict[str, str]] = None) -> dict:
    """One image variant's payload; ``experiment_dirs`` overrides the size's bare ``experiment_dir``."""
    dirs = (experiment_dirs if experiment_dirs is not None
            else mode_block(cfg, "image", data_size).get("experiment_dir", {}))
    out: Dict[str, dict] = {}
    for domain in cfg["domains"]:
        rel = dirs.get(domain)
        if not rel:
            continue
        exp = (_PROJECT_ROOT / rel).resolve()
        testing = exp / "testing"
        if not testing.is_dir():
            print(f"  [img] {domain}: SKIP (no testing/ at {rel})")
            continue
        if regen:
            regenerate_image_thumbs(exp, metrics, error_band=cfg.get("error_band", DEFAULT_ERROR_BAND))
        instance_dirs = find_instance_dirs(testing)
        stats = all_metric_stats(instance_dirs, metrics)
        cfmq = exp / "evaluation_results" / SHARED_SUBDIR
        pngs = {mk["key"]: img_src(cfmq / f'{mk["key"]}_trend.png', out_dir, embed)
                for mk in metrics if (cfmq / f'{mk["key"]}_trend.png').exists()}
        corruption = image_corruption_summary(instance_dirs)
        out[domain] = {"stats": stats, "pngs": pngs, "n": instance_counts(instance_dirs),
                       "curves": cell_learning_curves(testing, [mk["key"] for mk in metrics],
                                                      no_test_states_policy(cfg)),
                       "corruption": corruption}
        measured = f"{corruption['n_instances']}/{len(instance_dirs)} folds measured" if corruption \
            else "no realised rates recorded (run backfill_realised_corruption)"
        print(f"  [img] {domain}: ok, {measured}")
    return {"domains_data": out}


def build(config_path: Path, regen: bool, refresh: bool,
          domains: Optional[List[str]] = None, embed: bool = False) -> Path:
    cfg = yaml.safe_load(config_path.read_text())["results_dashboard"]
    if domains:
        cfg["domains"] = [d for d in cfg["domains"] if d in domains]
    band = cfg.get("error_band", DEFAULT_ERROR_BAND)
    if band not in ERROR_BANDS:
        raise ValueError(
            f"dashboard_config.yaml: unknown error_band '{band}'. "
            f"Available: {', '.join(ERROR_BANDS)}")
    print(f"Error band: {band}")
    print(f"Folds without test states: {no_test_states_policy(cfg)}")
    root = (_PROJECT_ROOT / cfg["results_root"]).resolve()
    out_html = (_PROJECT_ROOT / cfg["output_html"]).resolve()
    out_dir = out_html.parent
    # Embedded export goes to a separate self-contained file so the live
    # relative-path page is left intact.
    if embed:
        out_html = out_html.with_name(out_html.stem + "_standalone" + out_html.suffix)
    metrics = cfg["metrics"]

    # Every (mode, data_size) pair is built independently. A pair with no
    # configured runs yields an empty dict and the page renders a note for it.
    sim, img = {}, {}
    for size in DATA_SIZES:
        print(f"Assembling simulation data ({size})...")
        sim[size] = build_sim_data(
            cfg, root, out_dir, metrics, regen, refresh, embed, data_size=size)
        img[size] = {}
        for variant in image_variants(cfg, size):
            print(f"Assembling image data ({size}, {variant['key']})...")
            img[size][variant["key"]] = build_image_data(
                cfg, root, out_dir, metrics, regen, embed, data_size=size,
                experiment_dirs=variant.get("experiment_dir") or {})

    # Baseline registry → {algorithm: [modes]}. Unlisted baselines default to
    # both modes (they still only render where they actually have data).
    alg_modes = {a["key"]: [str(x).lower() for x in a.get("modes", ["simulation", "image"])]
                 for a in cfg.get("algorithms", [])}
    # Which arms actually have rows in each (mode, size) pair. The legend is
    # built from this rather than from `alg_modes` alone: the two data sizes ran
    # different arm sets, so a mode-only filter would list CDPS under a sweep
    # that never ran it.
    alg_present = {f"simulation:{size}": sorted(_algorithms_in(part)) for size, part in sim.items()}
    for size, per_variant in img.items():
        alg_present[f"image:{size}"] = sorted(set().union(*[_algorithms_in(p) for p in per_variant.values()] or [set()]))
        for key, part in per_variant.items():
            alg_present[f"image:{size}:{key}"] = sorted(_algorithms_in(part))
    image_variant_meta = {
        size: [{"key": v["key"], "label": v.get("label") or "",
                "display_names": {str(k): str(n) for k, n in (v.get("display_names") or {}).items()},
                "include": [str(a) for a in v.get("include_algorithms") or []],
                "exclude": [str(a) for a in v.get("exclude_algorithms") or []]}
               for v in image_variants(cfg, size)]
        for size in DATA_SIZES
    }
    # A variant label the config does not list (a new ``__k=v`` suffix) takes
    # its arm's modes instead of defaulting to both tabs.
    alg_modes = inherit_modes(alg_modes, {a for labels in alg_present.values() for a in labels})
    selectors = cfg.get("selectors") or {}
    exclude_algs = exclusions_by_size(cfg.get("exclude_algorithms"))
    display_names = {str(k): str(v) for k, v in (cfg.get("display_names") or {}).items()}

    payload = {
        "domains": cfg["domains"],
        "metrics": [{"key": m["key"], "label": m["label"],
                     "invert": m["key"] in INVERT_METRICS,
                     "bounded": m["key"] in _BOUNDED_METRICS} for m in metrics],
        "sim": sim,
        "image": img,
        "error_band": band,
        "cdps_series": CDPS_SERIES,
        "oracle_series": ORACLE_SERIES,
        "anchored_series": ANCHORED_SERIES,
        "alg_modes": alg_modes,
        "alg_present": alg_present,
        "selectors": selectors,
        "exclude_algs": exclude_algs,
        "display_names": display_names,
        "image_variants": image_variant_meta,
    }
    out_html.write_text(_HTML.replace("__DATA__", json.dumps(payload)))
    size_mb = out_html.stat().st_size / 1e6
    print(f"\nDashboard written to: {out_html}  ({size_mb:.1f} MB"
          f"{', self-contained' if embed else ', relative image paths'})")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the VIP results dashboard.")
    ap.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    ap.add_argument("--regen-plots", action="store_true",
                    help="Regenerate the shared-x trend PNGs (CFM_quality_shared/). "
                         "Off by default — existing copies are reused.")
    ap.add_argument("--refresh-stats", action="store_true",
                    help="Recompute cached per-domain fluent statistics.")
    ap.add_argument("--domains", nargs="*", default=None,
                    help="Restrict to these domains (default: all in the config).")
    ap.add_argument("--embed", action="store_true",
                    help="Export a self-contained <name>_standalone.html with every chart "
                         "embedded as base64 (shareable as a single file). Larger file.")
    args = ap.parse_args()
    build(args.config, args.regen_plots, args.refresh_stats, args.domains, args.embed)


_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VIP — results</title>
<style>
  body{background:#16181d;color:#e8e8e8;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;margin:0;padding:18px 22px;}
  h1{font-size:18px;font-weight:500;margin:0;}
  button{font-family:inherit;}
  #metricnav button,.et,.ds,.seg{background:#1f232b;border:1px solid #333842;color:#cfd3da;padding:6px 11px;border-radius:6px;cursor:pointer;font-size:13px;}
  #metricnav button.on{background:#1d4ed8;border-color:#3b6fe0;color:#fff;}
  .et.on,.ds.on{background:#33384a;border-color:#4a5a86;color:#dce6ff;}
  /* Header: centred title, and the two selectors as visibly separate groups --
     one shared strip read as a single control. */
  .hdr{display:flex;align-items:flex-end;gap:16px;margin-bottom:12px;}
  .hdrtitle{flex:1 1 auto;text-align:center;padding-bottom:2px;}
  .hdrtitle h1{display:inline-block;vertical-align:middle;}
  .hdrtitle #modelabel{display:inline-block;vertical-align:middle;font-size:12px;color:#9aa0a8;margin-left:10px;}
  .selgroups{flex:0 0 auto;display:flex;gap:18px;align-items:flex-end;}
  .selgroup{display:flex;flex-direction:column;gap:4px;}
  .selbtns{display:flex;gap:4px;background:#1f232b;border:1px solid #333842;border-radius:8px;padding:3px;}
  .sellab{color:#8b94a3;font-size:10px;text-transform:uppercase;letter-spacing:.08em;text-align:center;} .seg.on{background:#243049;border-color:#3b6fe0;color:#dce6ff;}
  .card{background:#1f232b;border:1px solid #333842;border-radius:10px;padding:12px;margin-bottom:14px;}
  .card h4{margin:0 0 10px;font-size:13px;font-weight:500;color:#c3c8d0;display:flex;align-items:center;gap:10px;}
  .twrap{overflow-x:auto;}
  table.heat{border-collapse:collapse;font-size:12px;white-space:nowrap;}
  table.heat th{color:#9aa0a8;font-weight:500;padding:4px 8px;text-align:center;font-size:11px;}
  table.heat th.mk{color:#8fa6c6;}
  table.heat td.dom{color:#c3c8d0;text-align:left;padding:4px 12px 4px 4px;font-size:12.5px;}
  table.heat td.hc{width:50px;text-align:center;color:#f2f4f7;padding:7px 0;}
  table.heat td.mkv{width:56px;text-align:center;color:#aab6c6;padding:7px 0;}
  table.heat td.na{width:50px;text-align:center;color:#5b616b;}
  .msep{border-left:3px solid #ffffff !important;}
  td.hl{box-shadow:inset 0 0 0 2px #ef4444;}
  tr.hlr{outline:2px solid #ef4444;outline-offset:-2px;}
  .domhead,.colhead{text-align:center;font-size:12px;color:#c3c8d0;font-weight:500;align-self:center;}
  .cfglab{font-size:10.5px;color:#c8cdd6;border-left:2px solid #3b6fe0;padding-left:6px;line-height:1.3;align-self:center;}
  .cfglab span{display:block;color:#8b929c;font-size:10.5px;}
  #metricnav{position:sticky;top:0;background:#16181d;z-index:20;}
  .allscroll{max-height:74vh;overflow:auto;}
  .allhead{position:sticky;top:0;z-index:3;background:#1f232b;padding-bottom:6px;}
  .rowlab{font-size:12px;color:#c3c8d0;font-weight:500;border-left:2px solid #3b6fe0;padding-left:6px;align-self:center;}
  .keywrap{display:flex;align-items:center;justify-content:center;}
  .cell{border:1px solid #333842;border-radius:8px;padding:3px;background:#1b1e25;min-height:120px;}
  .cell img{width:100%;height:auto;display:block;cursor:zoom-in;background:#fff;border-radius:3px;}
  .cell .ph{font-size:10.5px;color:#6b7280;text-align:center;padding:20px 4px;}
  .ncap{font-size:10px;color:#8b929c;text-align:center;margin-top:3px;}
  .empty{border:1px dashed #3a4150;border-radius:8px;background:#1a1d24;color:#6b7280;font-size:11px;display:flex;align-items:center;justify-content:center;text-align:center;min-height:110px;padding:6px;}
  .rowsep{grid-column:1/-1;border-top:1px solid #333842;margin:9px 0;}
  .colsep{background:#333842;}
  .grow{display:flex;gap:12px;align-items:stretch;flex-wrap:wrap;margin-bottom:14px;}
  .grow>.card{margin:0;}
  .gcorr{flex:1 1 380px;min-width:0;}
  .gex{flex:0 0 320px;display:flex;flex-direction:column;}
  .gexfig{flex:1 1 auto;min-height:180px;}
  .gexp{flex:0 0 250px;}
  .gtext p{margin:5px 0;font-size:12px;color:#c3c8d0;line-height:1.5;}
  .gtext b{color:#dce6ff;font-weight:500;}
  .gtext .ex{color:#9aa0a8;} .gtext .ex b{color:#7aa2ff;}
  .dgrid{max-width:1000px;}
  .dgrid .cell img{max-height:210px;object-fit:contain;}
  .ctab{background:none;border:1px solid transparent;color:#8b929c;padding:4px 11px;cursor:pointer;font-size:12.5px;border-radius:6px;}
  .ctab.on{color:#fff;background:#243049;border-color:#3b6fe0;}
  #ctrlbar{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;padding:8px 0 10px;border-bottom:1px solid #333842;margin-bottom:14px;font-size:12.5px;color:#c3c8d0;}
  #ctrlbar select{background:#1f232b;color:#cfd3da;border:1px solid #333842;border-radius:6px;padding:4px 6px;font-size:12px;}
  .algchk{display:inline-flex;align-items:center;gap:6px;cursor:pointer;color:#c3c8d0;}
  .algchk input{accent-color:#3b6fe0;}
  g.trend{transition:opacity .12s ease;}
  g.trend.hl path.ln{stroke-width:3.2px;}
  g.trend.hl circle{r:3px;}
  .legkey.legwrap{flex-wrap:wrap;row-gap:6px;justify-content:flex-end;min-width:0;max-width:100%;}
  .legkey .algchk{border-radius:5px;padding:2px 6px;margin:-2px -6px;white-space:nowrap;}
  .legkey .algchk:hover{background:#243049;color:#dce6ff;}
  .legkey .algchk:has(input:not(:checked)){color:#6f7580;}
  .legkey .algchk:has(input:not(:checked)) i{opacity:0.45;}
  .gflex{flex:1 1 460px;min-width:0;}
  .lcgrid{max-width:1000px;}
  table.lctbl{font-size:14px;height:100%;}
  table.lctbl th{font-size:13px;padding:6px 12px;}
  table.lctbl td{padding:7px 12px;}
  .lctcard{flex:0 0 auto;display:flex;flex-direction:column;}
  .lctwrap{flex:1 1 auto;display:flex;overflow-x:auto;}
  .gexpl{flex:0 0 400px;display:flex;flex-direction:column;}
  .gexpl .gtext p{font-size:11.5px;line-height:1.45;margin:4px 0;}
  .chdr{display:flex;align-items:center;gap:6px;border-bottom:1px solid #2b303a;padding-bottom:8px;margin-bottom:12px;flex-wrap:wrap;}
  .legkey{margin-left:auto;font-size:13px;color:#c3c8d0;display:flex;gap:16px;align-items:center;}
  .legkey i{display:inline-block;vertical-align:middle;}
  .cap{font-size:11px;color:#9aa0a8;text-align:center;margin-bottom:3px;}
  .note{font-size:11px;color:#7d828b;margin-top:8px;}
  #lb{position:fixed;inset:0;background:rgba(0,0,0,.88);display:none;align-items:center;justify-content:center;z-index:50;cursor:zoom-out;}
  #lb img{max-width:96vw;max-height:96vh;background:#fff;border-radius:4px;}
</style></head><body>
<div class="hdr">
  <div class="hdrtitle">
    <h1>VIP — results</h1>
    <span id="modelabel"></span>
  </div>
  <div class="selgroups">
    <div class="selgroup" id="ivgroup" style="display:none;">
      <div class="sellab">Image variant</div>
      <select id="ivbtns" style="background:#1f232b;border:1px solid #333842;color:#dce6ff;border-radius:8px;padding:7px 9px;font-size:13px;font-family:inherit;"></select>
    </div>
    <div class="selgroup">
      <div class="sellab">Mode</div>
      <div class="selbtns">
        <button class="et on" data-et="sim">Simulation</button><button class="et" data-et="img">Image</button>
      </div>
    </div>
    <div class="selgroup">
      <div class="sellab">Data size</div>
      <div class="selbtns">
        <button class="ds on" data-ds="small">Small data</button><button class="ds" data-ds="large">Large data</button>
      </div>
    </div>
  </div>
</div>
<div id="metricnav" style="display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid #333842;padding-bottom:10px;margin-bottom:8px;"></div>
<div id="ctrlbar"></div>
<div id="view"></div>
<div id="lb" onclick="this.style.display='none'"><div style="text-align:center;"><div id="lbcap" style="color:#cbd2dc;font-size:13px;margin-bottom:8px;"></div><img id="lbimg" src="" alt=""></div></div>
<script>
const DATA=__DATA__;
const DOMAINS=DATA.domains, METRICS=DATA.metrics;
// Both data sizes are in the payload; these read whichever is selected.
function simData(){return (DATA.sim||{})[S.ds]||{};}
const IVARIANTS=DATA.image_variants||{};
function ivList(){return IVARIANTS[S.ds]||[];}
function ivCur(){const l=ivList();return l.find(v=>v.key===S.iv)||l[0]||{key:"default",display_names:{},include:[],exclude:[]};}
function imgData(){return ((DATA.image||{})[S.ds]||{})[ivCur().key]||{};}
function masksOf(){return simData().masks||[];}
function noisesOf(){return simData().noises||[];}
const CDPS=DATA.cdps_series, ORACLE=DATA.oracle_series, ANCHORED=DATA.anchored_series;
const ALG_MODES=DATA.alg_modes||{};
const EXCLUDE=DATA.exclude_algs||{};
const DISPLAY=DATA.display_names||{};
function excluded(a){return (EXCLUDE.all||[]).indexOf(a)>=0||(EXCLUDE[S.ds]||[]).indexOf(a)>=0;}
function etMode(){return S.et==="sim"?"simulation":"image";}
const ALG_PRESENT=DATA.alg_present||{};
function algAllowed(a){
  const img=S.et!=="sim";
  const present=ALG_PRESENT[etMode()+":"+S.ds+(img?":"+ivCur().key:"")];
  const here=!present||!present.length||present.indexOf(a)>=0;
  if(img&&(ivCur().exclude||[]).indexOf(a)>=0)return false;
  if(img&&(ivCur().include||[]).indexOf(a)>=0)return here;
  if(excluded(a))return false;
  const m=ALG_MODES[a]; if(m&&m.indexOf(etMode())<0)return false;
  // The two data sizes ran different arm sets, so a mode-only filter would
  // list arms that never ran in the selected pair.
  return here;
}
const SEL=DATA.selectors||{};
const S={et:(((SEL.default||{}).mode==="image")?"img":"sim"),ds:((SEL.default||{}).data_size||"small"),iv:(SEL.default||{}).image_variant||null,metric:METRICS[0].key,stat:"last",tab:"all",ltab:"all",cmp:((SEL.default||{}).view==="baselines"),band:DATA.error_band||"ci95",off:{},base:null};
const $=id=>document.getElementById(id);
const meta=k=>METRICS.find(m=>m.key===k)||{};
const CONFIGS=[]; for(const m of masksOf())for(const n of noisesOf())CONFIGS.push([m,n]);

/* ── learning-curve helpers ─────────────────────────────────────────── */
const TCRIT={1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,
 11:2.201,12:2.179,13:2.160,14:2.145,15:2.131,16:2.120,17:2.110,18:2.101,19:2.093,20:2.086,25:2.060,30:2.042};
function tcrit(df){if(df<=0)return 0;if(TCRIT[df])return TCRIT[df];for(const b of[25,30])if(df<=b)return TCRIT[b];return 1.96;}
function bandStats(v){const n=v.length;if(!n)return null;const mean=v.reduce((s,x)=>s+x,0)/n;
 if(S.band==="minmax")return[mean,Math.min(...v),Math.max(...v)];
 const dd=(S.band==="ci95"&&n>1)?n-1:n;
 const sd=Math.sqrt(v.reduce((s,x)=>s+(x-mean)*(x-mean),0)/dd);
 const hw=S.band==="ci95"?(n>1?tcrit(n-1)*sd/Math.sqrt(n):0):sd;
 return[mean,mean-hw,mean+hw];}
function bases(){
 // Baselines available in the CURRENT mode only, then filtered by the registry
 // (hard mode gating) and exclude_algorithms. Our CDPS/oracle series are
 // excluded — they're not baselines.
 const set=new Set();
 if(S.et==="sim"){
  for(const d of DOMAINS)for(const[m,n]of CONFIGS){const c=cellOf(d,m,n);
   if(c&&c.curves)for(const a of Object.keys(c.curves.algs))if(a!==CDPS&&a!==ORACLE)set.add(a);}
 }else{
  const dd=imgData().domains_data||{};
  for(const d of Object.keys(dd))if(dd[d].curves)for(const a of Object.keys(dd[d].curves.algs))if(a!==CDPS&&a!==ORACLE)set.add(a);
 }
 return[...set].filter(algAllowed).sort();}
const PAL=["#c98500","#9085e9","#d55181","#e66767","#1baf7a","#e8710a"];
// Named colours (longest prefix first) so a series keeps its colour across
// tabs instead of cycling with BASES sort order. ROSAME_24 is blue so it
// does not share orange with ROSAME_MILP_24_TAG.
const ALG_COLOR={
 "NOLAM":"#6aa84f",
 "OffLAM":"#cc3333",
 "ROSAME_24":"#2563eb",
 "ROSAME_MILP_24_TAG":"#e69138",
 "PISAM_MILP_LOOP__gt=none":"#f2f2f2",
 "PISAM_MILP_LOOP":"#8e7cc3",
};
const ALG_COLOR_KEYS=["ROSAME_MILP_24_TAG","PISAM_MILP_LOOP__gt=none","PISAM_MILP_LOOP","ROSAME_24","NOLAM","OffLAM"];
function namedColor(a){
 for(const k of ALG_COLOR_KEYS){if(a===k||a.startsWith(k+"__"))return ALG_COLOR[k];}
 return null;}
function algStyle(a){if(a===CDPS)return{c:"#4b8fe2",dash:null};if(a===ORACLE)return{c:"#9dc1f0",dash:"5 4"};
 if(a===ANCHORED)return{c:"#2f6fb0",dash:"6 3"};
 // The no-ground-truth variant of an arm keeps its colour and gets a longer dash.
 const dash=a.indexOf("__s0=noisy")>=0?"7 3":"2 3";
 const named=namedColor(a);
 if(named)return{c:named,dash:dash};
 return{c:PAL[Math.max(0,BASES.indexOf(a))%PAL.length],dash:dash};}
function algLabel(a){const v=S.et!=="sim"?(ivCur().display_names||{})[a]:null;return a===ORACLE?"oracle":a===ANCHORED?"CDPS (anchored)":(v||DISPLAY[a]||a);}
function enabledAlgs(){return [CDPS,ORACLE,...(S.cmp?BASES:[])].filter(a=>!S.off[a]);}

function curveSVG(cv){
 const mk=S.metric;
 if(!cv||!cv.ntrajs||!cv.ntrajs.length)return `<div class="empty" style="min-height:120px;">no data</div>`;
 const NT=cv.ntrajs;
 const algs=enabledAlgs().filter(a=>cv.algs[a]&&cv.algs[a][mk]);
 if(!algs.length)return `<div class="empty" style="min-height:120px;">no data</div>`;
 const per={};let ymax=1;
 for(const a of algs)per[a]=NT.map(t=>{const v=(cv.algs[a][mk]||{})[String(t)];return v&&v.length?bandStats(v):null;});
 if(!meta(mk).bounded){ymax=0;for(const a of algs)for(const q of per[a])if(q)ymax=Math.max(ymax,q[2]);ymax=ymax>0?ymax*1.08:1;}
 const W=210,H=150,L=31,B=17,T=6,R=7,pw=W-L-R,ph=H-B-T;
 const t0=NT[0],t1=NT[NT.length-1]>t0?NT[NT.length-1]:t0+1;
 // Log x whenever the sweep spans a wide range: the large-data sizes are
 // 10/50/100/500/2000, and on a linear axis the first three collide against the
 // left edge while 2000 sits alone at the right. Small data (3..8) stays linear.
 const LOGX=(t0>0 && t1/t0>=20);
 const lx=v=>Math.log(v), l0=LOGX?lx(t0):0, l1=LOGX?lx(t1):1;
 const X=t=>LOGX?(L+pw*(lx(t)-l0)/(l1-l0)):(L+pw*(t-t0)/(t1-t0)),
       Y=v=>T+ph*(1-Math.max(0,Math.min(1,v/ymax)));
 let s=`<svg viewBox="0 0 ${W} ${H}" style="width:100%;display:block;background:#12151b;border:1px solid #2b303a;border-radius:6px;">`;
 for(const g of [0,ymax/2,ymax]){s+=`<line x1="${L}" y1="${Y(g)}" x2="${W-R}" y2="${Y(g)}" stroke="#2b303a"/>`
  +`<text x="${L-3}" y="${Y(g)+3}" font-size="8.5" text-anchor="end" fill="#9aa0a8">${meta(mk).bounded?g.toFixed(1):Math.round(g)}</text>`;}
 // Anchor the end labels inward so they are not clipped by the plot edges, and
 // drop any label that would collide with the one before it.
 let lastX=-1e9;
 NT.forEach((t,i)=>{
  const x=X(t);
  if(x-lastX<15 && i>0 && i<NT.length-1)return;   // keep the endpoints, thin the middle
  lastX=x;
  const anchor=i===0?"start":(i===NT.length-1?"end":"middle");
  const dx=i===0?-2:(i===NT.length-1?2:0);
  s+=`<text x="${x+dx}" y="${H-4}" font-size="8.5" text-anchor="${anchor}" fill="#9aa0a8">${t}</text>`;
 });
 algs.forEach((a,ai)=>{const st=algStyle(a);
  const pts=NT.map((t,i)=>per[a][i]?{t:t,q:per[a][i]}:null).filter(p=>p);
  if(!pts.length)return;
  s+=`<g class="trend" data-alg="${a}" data-di="${ai}">`;
  if(pts.length>1){
   let band="M"+pts.map(p=>`${X(p.t)} ${Y(p.q[2])}`).join(" L");
   band+=" L"+pts.slice().reverse().map(p=>`${X(p.t)} ${Y(p.q[1])}`).join(" L")+" Z";
   s+=`<path d="${band}" fill="${st.c}" opacity="0.14"/>`;
   s+=`<path class="ln" d="M${pts.map(p=>`${X(p.t)} ${Y(p.q[0])}`).join(" L")}" fill="none" stroke="${st.c}" stroke-width="1.8"${st.dash?` stroke-dasharray="${st.dash}"`:""}/>`;
  }
  for(const p of pts)s+=`<circle cx="${X(p.t)}" cy="${Y(p.q[0])}" r="2.2" fill="${st.c}"/>`;
  s+=`</g>`;
 });
 return s+"</svg>"+noStatesCap(cv,mk);}
// A fold whose test problems produced no test state has undefined predictive
// metrics for every arm; the caption says how many such folds a curve holds
// and whether they are in it as 0 or left out (no_test_states_folds).
function noStatesCap(cv,mk){
 const ns=cv.no_test_states;
 if(!ns||!mk.startsWith("pred_"))return "";
 const n=Math.max(...Object.values(ns.folds));
 return `<div class="ncap" style="color:#d9a441;">${n} fold${n>1?"s":""} without test states: ${ns.policy==="exclude"?"left out of the mean":"scored 0"}</div>`;}

function hlAlg(a,on){
 document.querySelectorAll("svg g.trend").forEach(g=>{
  if(on){
   const hit=g.getAttribute("data-alg")===a;
   g.style.opacity=hit?"1":"0.15";
   g.classList.toggle("hl",hit);
   if(hit)g.parentNode.appendChild(g);   // bring to front (SVG paints in DOM order)
  }else{
   g.style.opacity="";
   g.classList.remove("hl");
  }
 });
 if(!on){ // restore original paint order
  document.querySelectorAll("svg").forEach(svg=>{
   const gs=[...svg.querySelectorAll("g.trend")];
   if(gs.length<2)return;
   gs.sort((x,y)=>(+x.getAttribute("data-di"))-(+y.getAttribute("data-di"))).forEach(g=>svg.appendChild(g));
  });
 }
}

function bandLabel(){return S.band==="ci95"?"95% CI":(S.band==="minmax"?"min–max":"±1 std");}
function toggleableAlgs(){return [CDPS,ORACLE,...(S.cmp?BASES:[])];}
function algCheckbox(a,lockCdps){const st=algStyle(a);const esc=a.replace(/'/g,"\\'");
 return `<label class="algchk" onmouseenter="hlAlg('${esc}',true)" onmouseleave="hlAlg('${esc}',false)"><input type="checkbox" ${S.off[a]?"":"checked"} ${(lockCdps&&a===CDPS)?"disabled":""} onchange="toggleAlg('${esc}')"><i style="width:14px;height:0;border-top:2px ${st.dash?"dashed":"solid"} ${st.c};display:inline-block;"></i>${algLabel(a)}</label>`;}
// The curve-card legend doubles as a toggle row: every arm of the current mode
// is listed, checked or not, so a hidden series can be re-enabled in place.
// CDPS is toggleable here; the top control bar keeps it locked on.
function lcLegend(){return `<span class="legkey legwrap">`+toggleableAlgs().map(a=>algCheckbox(a,false)).join("")
 +`<span><i style="width:20px;height:12px;background:rgba(75,143,226,0.25);border-radius:2px;"></i> ${bandLabel()}</span></span>`;}

function curveTable(entries){
 const algs=enabledAlgs();
 let head=`<tr><th></th>`+algs.map(a=>`<th>${algLabel(a)}</th>`).join("")+`</tr>`,body="";
 for(const e of entries){body+=`<tr${e.key?` data-lcr="${e.key}"`:""}><td class="dom">${e.label}</td>`;
  for(const a of algs){let cellv=`<span style="color:#5b616b;">–</span>`;
   const cv=e.cv;
   if(cv&&cv.ntrajs&&cv.ntrajs.length&&cv.algs[a]&&cv.algs[a][S.metric]){
    const t=cv.ntrajs[cv.ntrajs.length-1],v=cv.algs[a][S.metric][String(t)];
    if(v&&v.length){const q=bandStats(v);
     cellv=`${q[0].toFixed(2)}<br><span style="color:#8b929c;">±${((q[2]-q[1])/2).toFixed(2)}</span>`;}}
   body+=`<td style="text-align:center;padding:4px 7px;color:#e8e8e8;">${cellv}</td>`;}
  body+=`</tr>`;}
 return `<table class="heat lctbl"><thead>${head}</thead><tbody>${body}</tbody></table>`;}

function deltaOf(d,m,n){const c=cellOf(d,m,n);if(!c||!c.curves||!S.base)return null;
 const our=c.curves.algs[S.stat==="best"?ORACLE:CDPS],base=c.curves.algs[S.base];
 if(!our||!base)return null;
 const om=our[S.metric],bm=base[S.metric];if(!om||!bm)return null;
 let s=0,k=0;
 for(const t of Object.keys(om)){const A=om[t],B=bm[t];if(!A||!B)continue;
  const len=Math.min(A.length,B.length);for(let i=0;i<len;i++){s+=A[i]-B[i];k++;}}
 return k?s/k:null;}
function dheat(v){const t=Math.max(-0.5,Math.min(0.5,v))/0.5;
 const neg=[124,52,52],zero=[38,41,48],pos=[46,110,64];
 const c=t<0?zero.map((x,i)=>Math.round(x+(neg[i]-x)*(-t))):zero.map((x,i)=>Math.round(x+(pos[i]-x)*t));
 return `rgb(${c})`;}
function heat(v){const t=Math.max(0,Math.min(1,v));const lo=[124,52,52],mid=[132,110,52],hi=[46,110,64];const c=t<.5?lo.map((x,i)=>Math.round(x+(mid[i]-x)*t*2)):mid.map((x,i)=>Math.round(x+(hi[i]-x)*(t-.5)*2));return `rgb(${c})`;}
function amber(t){t=Math.max(0,Math.min(1,t));const lo=[38,41,48],hi=[205,124,38];return `rgb(${lo.map((x,i)=>Math.round(x+(hi[i]-x)*t))})`;}
function cellOf(d,m,n){return (((simData().cells||{})[d]||{})[`${m}_${n}`])||null;}
let BASES=[];  // baselines for the current mode; recomputed in render()

function simHeat(){
  const ml=meta(S.metric).label;
  let h1=`<tr><th></th>`+masksOf().map((m,gi)=>`<th colspan="${noisesOf().length}"${gi>0?' class="msep"':''}>p_mask = ${m}</th>`).join("")+`</tr>`;
  let h2=`<tr><th></th>`+masksOf().map((m,gi)=>noisesOf().map((n,ni)=>`<th${(gi>0&&ni===0)?' class="msep"':''}>p_n = ${n}</th>`).join("")).join("")+`</tr>`;
  let body="";
  for(const d of DOMAINS){body+=`<tr><td class="dom">${d}</td>`;for(const[m,n]of CONFIGS){const sep=(n===noisesOf()[0]&&m!==masksOf()[0])?' msep':'';const c=cellOf(d,m,n),s=c&&c.stats[S.metric];if(!s){body+=`<td class="na${sep}">–</td>`;continue;}body+=`<td class="hc${sep}" style="background:${heat(s[S.stat])}">${s[S.stat].toFixed(2)}</td>`;}body+=`</tr>`;}
  return `<div class="card gflex"><h4>${ml} — summary heatmap<span style="margin-left:auto;display:flex;gap:6px;"><button class="seg ${S.stat==='best'?'on':''}" onclick="setStat('best')">Best CFM</button><button class="seg ${S.stat==='last'?'on':''}" onclick="setStat('last')">Last CFM</button></span></h4><div class="twrap"><table class="heat"><thead>${h1}${h2}</thead><tbody>${body}</tbody></table></div><div class="note">fixed colour scale · 0.0 red · 0.5 amber · 1.0 green (same for all metrics; fluent patch count is a raw count, so its colours are only indicative) · “–” = no data</div></div>`;
}
function simDeltaCard(){
  const ml=meta(S.metric).label;
  let h1=`<tr><th></th>`+masksOf().map((m,gi)=>`<th colspan="${noisesOf().length}"${gi>0?' class="msep"':''}>p_mask = ${m}</th>`).join("")+`</tr>`;
  let h2=`<tr><th></th>`+masksOf().map((m,gi)=>noisesOf().map((n,ni)=>`<th${(gi>0&&ni===0)?' class="msep"':''}>p_n = ${n}</th>`).join("")).join("")+`</tr>`;
  let body="";
  for(const d of DOMAINS){body+=`<tr><td class="dom">${d}</td>`;
    for(const[m,n]of CONFIGS){const sep=(n===noisesOf()[0]&&m!==masksOf()[0])?' msep':'';
      const dv=deltaOf(d,m,n);
      if(dv==null){body+=`<td class="na${sep}">–</td>`;continue;}
      body+=`<td class="hc${sep}" style="background:${dheat(meta(S.metric).invert?-dv:dv)}">${dv>=0?"+":""}${dv.toFixed(2)}</td>`;}
    body+=`</tr>`;}
  return `<div class="card gflex"><h4>${ml} — Δ vs ${algLabel(S.base)} <span style="color:#7d828b;font-weight:400;font-size:11px;">(${S.stat==='best'?'oracle-best':'last'} CFM − ${algLabel(S.base)}, paired per instance)</span></h4><div class="twrap"><table class="heat"><thead>${h1}${h2}</thead><tbody>${body}</tbody></table></div><div class="note">green = CDPS ahead · red = ${algLabel(S.base)} ahead · “–” = ${algLabel(S.base)} not backfilled for this cell</div></div>`;
}
function heatRow(){
  if(!(S.cmp&&S.base))return simHeat();
  return `<div class="grow">${simHeat()}${simDeltaCard()}</div>`;
}
/* ── learning-curve views ───────────────────────────────────────────── */
function lcDomainGrid(d){
  let grid=`<div class="lcgrid" style="min-width:0;display:grid;grid-template-columns:70px repeat(${masksOf().length},1fr);gap:7px;">`;
  grid+=`<div></div>`+masksOf().map(m=>`<div class="colhead">p_mask = ${m}</div>`).join("");
  const entries=[];
  for(const n of noisesOf()){grid+=`<div class="rowlab">p_n = ${n}</div>`;
    for(const m of masksOf()){const c=cellOf(d,m,n);
      grid+=`<div onmouseenter="hlCorr('${d}|${m}|${n}',true)" onmouseleave="hlCorr('${d}|${m}|${n}',false)">${curveSVG(c&&c.curves)}${ncap(c)}</div>`;
      entries.push({label:`m=${m} n=${n}`,cv:c&&c.curves,key:`${m}|${n}`});}}
  grid+=`</div>`;
  return {grid:grid,entries:entries};
}
function lcTableCard(entries){
  return `<div class="card lctcard"><h4>at max #trajectories (mean ± ${S.band})</h4><div class="lctwrap">${curveTable(entries)}</div></div>`;
}
function lcAll(){
  const cols=`84px 1fr`+` 1px 1fr`.repeat(DOMAINS.length-1);
  let head=`<div class="allhead" style="display:grid;grid-template-columns:${cols};gap:7px;"><div></div>`+DOMAINS.map((d,i)=>(i?`<div class="colsep"></div>`:"")+`<div class="domhead">${d}</div>`).join("")+`</div>`;
  let body=`<div style="display:grid;grid-template-columns:${cols};gap:7px;">`;
  CONFIGS.forEach(([m,n],ri)=>{
    body+=`<div class="cfglab">p_mask = ${m}<span>p_n = ${n}</span></div>`+DOMAINS.map((d,i)=>{const c=cellOf(d,m,n);
      return (i?`<div class="colsep"></div>`:"")+`<div onmouseenter="hlCorr('${d}|${m}|${n}',true)" onmouseleave="hlCorr('${d}|${m}|${n}',false)">${curveSVG(c&&c.curves)}${ncap(c)}</div>`;}).join("");
    if(ri<CONFIGS.length-1)body+=`<div class="rowsep"></div>`;
  });
  return `<div class="allscroll">${head}${body}</div>`;
}
function simCurvesCard(){
  const tabs=["all",...DOMAINS];
  const tabbar=tabs.map(t=>`<button class="ctab ${t===S.ltab?'on':''}" onclick="setLTab('${t}')">${t}</button>`).join("");
  const hdr=`<h4>${meta(S.metric).label} — learning curves (value vs #training trajectories)</h4><div class="chdr">${tabbar}${lcLegend()}</div>`;
  if(S.ltab==="all")return `<div class="card">${hdr}${lcAll()}</div>`;
  const g=lcDomainGrid(S.ltab);
  return `<div class="grow" style="align-items:stretch;">`
    +`<div class="card" style="flex:1 1 auto;min-width:0;">${hdr}${g.grid}</div>`
    +lcTableCard(g.entries)+`</div>`;
}
function imgCurvesCard(){
  const dd=imgData().domains_data||{};
  const have=DOMAINS.filter(d=>dd[d]&&dd[d].curves&&dd[d].curves.ntrajs&&dd[d].curves.ntrajs.length);
  if(!have.length)return "";
  let grid=`<div class="lcgrid" style="min-width:0;display:grid;grid-template-columns:repeat(${have.length},1fr);gap:7px;">`;
  grid+=have.map(d=>`<div class="domhead">${d}</div>`).join("");
  grid+=have.map(d=>`<div onmouseenter="hlLcr('${d}',true)" onmouseleave="hlLcr('${d}',false)">${curveSVG(dd[d].curves)}</div>`).join("")+`</div>`;
  const entries=have.map(d=>({label:d,cv:dd[d].curves,key:d}));
  const hdr=`<h4>${meta(S.metric).label} — learning curves (value vs #training trajectories)</h4><div class="chdr" style="border-bottom:none;padding-bottom:0;margin-bottom:8px;">${lcLegend()}</div>`;
  return `<div class="grow" style="align-items:stretch;">`
    +`<div class="card" style="flex:1 1 auto;min-width:0;">${hdr}${grid}</div>`
    +lcTableCard(entries)+`</div>`;
}
function corruption(){
  const fmax=Math.max(1,...DOMAINS.flatMap(d=>CONFIGS.map(([m,n])=>{const c=cellOf(d,m,n);return c&&c.flipped!=null?c.flipped:0;})));
  let h1=`<tr><th></th>`+masksOf().map((m,gi)=>`<th colspan="${noisesOf().length+1}"${gi>0?' class="msep"':''}>p_mask = ${m}</th>`).join("")+`</tr>`;
  let h2=`<tr><th></th>`+masksOf().map((m,gi)=>`<th class="mk${gi>0?' msep':''}">masked</th>`+noisesOf().map(n=>`<th>p_n = ${n}</th>`).join("")).join("")+`</tr>`;
  let body="";
  for(const d of DOMAINS){body+=`<tr><td class="dom">${d}</td>`;
    for(let gi=0;gi<masksOf().length;gi++){const m=masksOf()[gi];const cm=cellOf(d,m,noisesOf()[0])||cellOf(d,m,noisesOf()[1]);const mv=cm&&cm.masked!=null?cm.masked:"–";
      body+=`<td class="mkv${gi>0?' msep':''}" data-mk="${d}|${m}">${mv}</td>`;
      for(const n of noisesOf()){const c=cellOf(d,m,n);const fv=c&&c.flipped!=null?c.flipped:null;if(fv==null){body+=`<td class="na" data-fc="${d}|${m}|${n}">–</td>`;continue;}body+=`<td class="hc" data-fc="${d}|${m}|${n}" style="background:${amber(fv/fmax)}">${fv}</td>`;}}
    body+=`</tr>`;}
  return `<div class="card gcorr"><h4>Data corruption — avg fluents / state <span style="color:#7d828b;font-weight:400;font-size:11px;">(masked = leading column per p_mask block; flipped coloured per p_n)</span></h4><div class="twrap"><table class="heat"><thead>${h1}${h2}</thead><tbody>${body}</tbody></table></div></div>`;
}
function guideSVG(){const w=300,h=210,lp=32,bp=26,tp=10,rp=12,MAX=24;
  const sd=s=>{let x=Math.sin(s)*1e4;return x-Math.floor(x);};
  const X=k=>lp+(w-lp-rp)*k/MAX,Y=v=>h-bp-(h-tp-bp)*v;
  const insts=[{stop:24,s:1},{stop:12,s:2},{stop:6,s:3}];
  const series=inst=>{const a=[];let last=0;for(let k=0;k<=MAX;k++){if(k<=inst.stop)last=Math.max(.05,Math.min(1,0.45+0.5*Math.pow(k/MAX,0.5)+(sd(inst.s*9+k)-.5)*.05));a.push(last);}return a;};
  const Sr=insts.map(series),mn=[];for(let k=0;k<=MAX;k++)mn.push(Sr.reduce((t,a)=>t+a[k],0)/Sr.length);
  const path=a=>{let p="";a.forEach((v,k)=>p+=(k?"L":"M")+X(k)+","+Y(v));return p;};
  const YT=[0,.5,1],XT=[0,5,10,15,20],ex={x:X(5),y:Y(mn[5])};
  let inst="";Sr.forEach((a,i)=>{inst+=`<path d="${path(a)}" fill="none" stroke="#6f9fe0" stroke-width="1" opacity="0.42"/><circle cx="${X(insts[i].stop)}" cy="${Y(a[insts[i].stop])}" r="2.3" fill="#6f9fe0" opacity="0.6"/>`;});
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:100%;display:block;background:#12151b;border:1px solid #2b303a;border-radius:6px;">
    <line x1="${lp}" y1="${tp}" x2="${lp}" y2="${h-bp}" stroke="#8a93a3"/><line x1="${lp}" y1="${h-bp}" x2="${w-rp}" y2="${h-bp}" stroke="#8a93a3"/>
    ${YT.map(t=>`<text x="${lp-4}" y="${Y(t)+3}" font-size="8.5" text-anchor="end" fill="#9aa0a8">${t.toFixed(1)}</text>`).join("")}
    ${XT.map(v=>`<text x="${X(v)}" y="${h-bp+11}" font-size="8.5" text-anchor="middle" fill="#9aa0a8">${v}</text>`).join("")}
    <text x="9" y="${(h-bp)/2}" font-size="9" fill="#aeb6c2" transform="rotate(-90 9 ${(h-bp)/2})" text-anchor="middle">metric value</text>
    <text x="${lp+(w-lp-rp)/2}" y="${h-4}" font-size="9" fill="#aeb6c2" text-anchor="middle">CFM solution index</text>
    ${inst}<path d="${path(mn)}" fill="none" stroke="#1B6DB5" stroke-width="2.3"/>
    <line x1="${lp}" y1="${ex.y}" x2="${ex.x}" y2="${ex.y}" stroke="#7aa2ff" stroke-dasharray="2 2" stroke-width=".9"/><line x1="${ex.x}" y1="${h-bp}" x2="${ex.x}" y2="${ex.y}" stroke="#7aa2ff" stroke-dasharray="2 2" stroke-width=".9"/>
    <circle cx="${ex.x}" cy="${ex.y}" r="5.5" fill="none" stroke="#7aa2ff" stroke-width="1.7"/><circle cx="${ex.x}" cy="${ex.y}" r="2.2" fill="#7aa2ff"/><text x="${ex.x+8}" y="${ex.y-7}" font-size="9" fill="#9db6ff">(5, 0.80)</text></svg>`;
}
function exampleCard(){return `<div class="card gex"><h4>Example plot</h4><div class="gexfig">${guideSVG()}</div></div>`;}
function explainCard(){return `<div class="card gexp"><h4>How to read the plots</h4><div class="gtext">`+
    `<p><b>x — CFM solution index.</b> The k-th conflict-free model the search produced (0 = base model).</p>`+
    `<p><b>y — metric value.</b> Mean over the test instances; the shaded band is ±1 std.</p>`+
    `<p><b>“padded” mean.</b> Each instance is forward-filled — once it stops finding new models its last value is carried forward, so every instance contributes at every index (the mean flattens on the right).</p>`+
    `<p class="ex"><b>Example:</b> index 5 → 0.80 = the mean over instances of each one's value at its 6th CFM (or its last value, if it found fewer).</p>`+
  `</div></div>`;}
function lcGuideSVG(){const w=300,h=210,lp=32,bp=26,tp=10,rp=12;
  const NT=[3,4,5,6,7,8];
  const X=t=>lp+(w-lp-rp)*(t-3)/5,Y=v=>h-bp-(h-tp-bp)*v;
  const cd=[.48,.58,.66,.72,.77,.80],hw=[.14,.12,.10,.09,.08,.07];
  const orc=cd.map((v,i)=>Math.min(.98,v+.09));
  const bs=[.38,.46,.52,.57,.61,.64];
  let band="M"+NT.map((t,i)=>`${X(t)},${Y(Math.min(1,cd[i]+hw[i]))}`).join(" L");
  band+=" L"+NT.slice().reverse().map((t,ri)=>{const i=NT.length-1-ri;return `${X(t)},${Y(Math.max(0,cd[i]-hw[i]))}`;}).join(" L")+" Z";
  const path=a=>"M"+NT.map((t,i)=>`${X(t)},${Y(a[i])}`).join(" L");
  const YT=[0,.5,1];
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:100%;display:block;background:#12151b;border:1px solid #2b303a;border-radius:6px;">
    <line x1="${lp}" y1="${tp}" x2="${lp}" y2="${h-bp}" stroke="#8a93a3"/><line x1="${lp}" y1="${h-bp}" x2="${w-rp}" y2="${h-bp}" stroke="#8a93a3"/>
    ${YT.map(t=>`<text x="${lp-4}" y="${Y(t)+3}" font-size="8.5" text-anchor="end" fill="#9aa0a8">${t.toFixed(1)}</text>`).join("")}
    ${NT.map(t=>`<text x="${X(t)}" y="${h-bp+11}" font-size="8.5" text-anchor="middle" fill="#9aa0a8">${t}</text>`).join("")}
    <text x="9" y="${(h-bp)/2}" font-size="9" fill="#aeb6c2" transform="rotate(-90 9 ${(h-bp)/2})" text-anchor="middle">metric value</text>
    <text x="${lp+(w-lp-rp)/2}" y="${h-4}" font-size="9" fill="#aeb6c2" text-anchor="middle"># training trajectories</text>
    <path d="${band}" fill="#4b8fe2" opacity="0.16"/>
    <path d="${path(cd)}" fill="none" stroke="#4b8fe2" stroke-width="2.2"/>
    <path d="${path(orc)}" fill="none" stroke="#9dc1f0" stroke-width="1.8" stroke-dasharray="5 4"/>
    <path d="${path(bs)}" fill="none" stroke="#e8710a" stroke-width="1.8" stroke-dasharray="2 3"/>
    ${NT.map((t,i)=>`<circle cx="${X(t)}" cy="${Y(cd[i])}" r="2.3" fill="#4b8fe2"/>`).join("")}
    <text x="${X(8)-4}" y="${Y(orc[5])-6}" font-size="9" fill="#9dc1f0" text-anchor="end">oracle</text>
    <text x="${X(8)-4}" y="${Y(cd[5])+13}" font-size="9" fill="#7aa2ff" text-anchor="end">CDPS</text>
    <text x="${X(8)-4}" y="${Y(bs[5])+13}" font-size="9" fill="#e8965a" text-anchor="end">baseline</text></svg>`;
}
function lcExampleCard(){return `<div class="card gex"><h4>Example plot</h4><div class="gexfig">${lcGuideSVG()}</div></div>`;}
function lcExplainCard(){return `<div class="card gexpl"><h4>How to read the plots</h4><div class="gtext">`+
    `<p><b>x — # training trajectories.</b> Each point is one experiment instance size (all its folds).</p>`+
    `<p><b>y — metric value.</b> Mean over the folds at that trajectory count; the shaded band is the selected statistic (${bandLabel()} — switch it in the bar above).</p>`+
    `<p><b>Lines.</b> <b>CDPS</b> = the model the search returns (its last CFM). <b>oracle</b> = the best CFM in each instance's set, picked per metric with hindsight — an upper bound on what a better selection rule could return, not a separate algorithm. <b>Baselines</b> (e.g. ROSAME) = their single learned model, trained on the identical degraded trajectories.</p>`+
    `<p class="ex"><b>Δ heatmap:</b> the paired per-instance difference (CDPS − baseline) averaged over the cell; green = CDPS ahead. The side table lists values at the largest trajectory count.</p>`+
  `</div></div>`;}
function guideRow(){
  return S.cmp
    ? `<div class="grow">${corruption()}${lcExampleCard()}${lcExplainCard()}</div>`
    : `<div class="grow">${corruption()}${exampleCard()}${explainCard()}</div>`;
}
function ncap(c){
 if(!(c&&c.n))return "";
 let t=`instances: ${c.n[0]}(${c.n[1]})`;
 if(c.n_anch)t+=` · anchored ${c.n_anch[0]}(${c.n_anch[1]})`;
 return `<div class="ncap">${t}</div>`;
}
function chartCell(c,cap,hk){
  const hov=hk?` onmouseenter="hlCorr('${hk}',true)" onmouseleave="hlCorr('${hk}',false)"`:"";
  if(c&&c.pngs[S.metric]) return `<div${hov}><div class="cell"><img loading="lazy" src="${c.pngs[S.metric]}" onclick="zoom('${c.pngs[S.metric]}','${cap}')"></div>${ncap(c)}</div>`;
  if(c&&c.status==="single") return `<div${hov}><div class="empty">single model<br>(no conflicts)</div>${ncap(c)}</div>`;
  // An arms-only sweep has no CFM index to plot against; its results live in the
  // learning curves and the tables below, not in this per-CFM grid.
  if(c&&c.status==="no_cfm") return `<div${hov}><div class="empty">no CFM set<br>(arms-only run)</div>${ncap(c)}</div>`;
  return `<div><div class="empty">no data</div>${ncap(c)}</div>`;
}
function hlCorr(key,on){const p=key.split("|");
  document.querySelectorAll(`[data-mk="${p[0]}|${p[1]}"],[data-fc="${p[0]}|${p[1]}|${p[2]}"]`).forEach(e=>e.classList.toggle("hl",on));
  hlLcr(`${p[1]}|${p[2]}`,on);
}
function hlLcr(key,on){
  document.querySelectorAll(`tr[data-lcr="${key}"]`).forEach(e=>e.classList.toggle("hlr",on));
}
function allView(){
  const cols=`84px 1fr`+` 1px 1fr`.repeat(DOMAINS.length-1);
  let head=`<div class="allhead" style="display:grid;grid-template-columns:${cols};gap:7px;"><div></div>`+DOMAINS.map((d,i)=>(i?`<div class="colsep"></div>`:"")+`<div class="domhead">${d}</div>`).join("")+`</div>`;
  let body=`<div style="display:grid;grid-template-columns:${cols};gap:7px;">`;
  CONFIGS.forEach(([m,n],ri)=>{
    body+=`<div class="cfglab">p_mask = ${m}<span>p_n = ${n}</span></div>`+DOMAINS.map((d,i)=>(i?`<div class="colsep"></div>`:"")+chartCell(cellOf(d,m,n),`${d} · p_mask=${m} p_n=${n} · ${meta(S.metric).label}`)).join("");
    if(ri<CONFIGS.length-1)body+=`<div class="rowsep"></div>`;
  });
  body+="</div>";
  return `<div class="allscroll">${head}${body}</div>`;
}
function domainView(d){
  let h=`<div class="dgrid" style="display:grid;grid-template-columns:70px repeat(${masksOf().length},1fr);gap:7px;">`;
  h+=`<div></div>`+masksOf().map(m=>`<div class="colhead">p_mask = ${m}</div>`).join("");
  for(const n of noisesOf()){h+=`<div class="rowlab">p_n = ${n}</div>`;
    for(const m of masksOf())h+=chartCell(cellOf(d,m,n),`${d} · p_mask=${m} p_n=${n} · ${meta(S.metric).label}`,`${d}|${m}|${n}`);}
  return h+"</div>";
}
function chartsBody(){return S.tab==="all"?allView():domainView(S.tab);}
function simCharts(){
  const tabs=["all",...DOMAINS];
  const tabbar=tabs.map(t=>`<button class="ctab ${t===S.tab?'on':''}" data-tab="${t}" onclick="setTab('${t}')">${t}</button>`).join("");
  const legend=`<span class="legkey"><span><i style="width:20px;height:3px;background:#1B6DB5;"></i> mean</span><span><i style="width:20px;height:12px;background:#B5D4F4;border-radius:2px;"></i> ${bandLabel()}</span></span>`;
  return `<div class="card"><div class="chdr">${tabbar}${legend}</div><div id="chgrid">${chartsBody()}</div></div>`;
}
function pct(v){return v==null?"–":(100*v).toFixed(1)+"%";}
function imgCorrCard(have,dd){
  // The realised corruption each fold recorded in fold_info.json, pooled per
  // domain (fold_corruption.py). An image cell has no nominal p_mask / p_n;
  // this is the row that places it on the simulated grid.
  const rows=[["mask rate",c=>pct(c.mask_rate)],["flip rate (of visible atoms)",c=>pct(c.flip_rate)],
   ["flip rate · frame 0",c=>pct(c.frame0_flip_rate)],["flip rate · frames 1..T",c=>pct(c.later_flip_rate)],
   ["flip persistence (next frame)",c=>pct(c.flip_persistence)],["atoms / state",c=>c.n_atoms_per_state==null?"–":c.n_atoms_per_state],
   ["folds measured",c=>c.n_instances]];
  const any=have.some(d=>dd[d].corruption);
  const head=`<tr><th></th>`+have.map(d=>`<th>${d}</th>`).join("")+`</tr>`;
  const body=rows.map(([lab,f])=>`<tr><td class="dom">${lab}</td>`+have.map(d=>{const c=dd[d].corruption;return c?`<td class="hc" style="min-width:80px;">${f(c)}</td>`:`<td class="na">–</td>`;}).join("")+`</tr>`).join("");
  const note=any?"":`<div class="note">No fold recorded its realised rates yet. Run <code>python -m benchmark.backfill_realised_corruption --from-dashboard-config</code>, then rebuild.</div>`;
  return `<div class="card"><h4>Data corruption — realised, measured against gt_trajectories/ <span style="color:#7d828b;font-weight:400;font-size:11px;">(pooled over folds; flip rate = flipped / visible atoms; persistence = flipped atoms still flipped in the next frame)</span></h4><div class="twrap"><table class="heat"><thead>${head}</thead><tbody>${body}</tbody></table></div>${note}</div>`;
}
function imgView(){
  const dd=imgData().domains_data||{},ml=meta(S.metric).label;
  const have=DOMAINS.filter(d=>dd[d]);
  if(!have.length)return `<div class="card"><h4>Image · ${S.ds==="small"?"Small":"Large"} data</h4><div class="note">No experiments configured for this combination. Add paths under <code>image.${S.ds}.experiment_dir</code> in dashboard_config.yaml.</div></div>`;
  const head=`<tr><th></th>`+have.map(d=>`<th>${d}</th>`).join("")+`</tr>`;
  const row=(label,key)=>`<tr><td class="dom">${label}</td>`+have.map(d=>{const s=dd[d].stats[S.metric];return s?`<td class="hc" style="min-width:80px;background:${heat(s[key])}">${s[key].toFixed(2)}</td>`:`<td class="na">–</td>`;}).join("")+`</tr>`;
  const table=`<div class="card"><h4>${ml} — image experiments</h4><div class="twrap"><table class="heat"><thead>${head}</thead><tbody>${row("best CFM","best")}${row("last CFM","last")}</tbody></table></div></div>`+imgCorrCard(have,dd);
  const guide=S.cmp?`<div class="grow">${lcExampleCard()}${lcExplainCard()}</div>`:`<div class="grow">${exampleCard()}${explainCard()}</div>`;
  if(S.cmp)return table+guide+imgCurvesCard();
  let charts=`<div class="card"><h4>${ml} — per domain (single config)<span class="legkey"><span><i style="width:20px;height:3px;background:#1B6DB5;"></i> mean</span><span><i style="width:20px;height:12px;background:#B5D4F4;border-radius:2px;"></i> ${bandLabel()}</span></span></h4>`;
  charts+=`<div style="display:grid;grid-template-columns:repeat(${have.length},1fr);gap:7px;margin-bottom:6px;">`+have.map(d=>`<div class="domhead">${d}</div>`).join("")+`</div>`;
  charts+=`<div style="display:grid;grid-template-columns:repeat(${have.length},1fr);gap:7px;">`+have.map(d=>{const p=dd[d].pngs[S.metric],cap=`${d} · ${ml}`,nc=dd[d].n?`<div class="ncap">instances: ${dd[d].n[0]}(${dd[d].n[1]})</div>`:"";return `<div>${p?`<div class="cell"><img loading="lazy" src="${p}" onclick="zoom('${p}','${cap}')"></div>`:`<div class="empty">no plot</div>`}${nc}</div>`;}).join("")+`</div></div>`;
  return table+guide+charts;
}
function ctrlBar(){
  const modes=`<span style="display:flex;gap:6px;"><button class="seg ${!S.cmp?'on':''}" onclick="setCmp(false)">CDPS only</button><button class="seg ${S.cmp?'on':''}" onclick="setCmp(true)">vs baselines</button></span>`;
  const band=`<label>band <select onchange="setBand(this.value)">${["std","ci95","minmax"].map(b=>`<option ${b===S.band?"selected":""}>${b}</option>`).join("")}</select></label>`;
  const boxes=toggleableAlgs().map(a=>algCheckbox(a,true)).join("");
  const baseSel=(S.cmp&&BASES.length>1)?`<label>Δ vs <select onchange="setBase(this.value)">${BASES.map(b=>`<option value="${b}" ${b===S.base?"selected":""}>${algLabel(b)}</option>`).join("")}</select></label>`:"";
  const note=(S.cmp&&!BASES.length)?`<span style="color:#7d828b;">no baseline rows found (run the backfill)</span>`:"";
  $("ctrlbar").innerHTML=modes+band+boxes+baseSel+note;
}
function render(){
  BASES=bases();                                   // mode-gated baselines
  if(S.base&&BASES.indexOf(S.base)<0)S.base=null;  // drop a baseline not in this mode
  if(!S.base&&BASES.length)S.base=BASES[0];
  $("modelabel").textContent=(S.et==="sim"?"mask × noise grid per domain":"single config per domain")
    +" · "+(S.ds==="small"?"small data":"large data");
  $("metricnav").innerHTML=METRICS.map(m=>`<button class="${m.key===S.metric?'on':''}" onclick="setMetric('${m.key}')">${m.label}</button>`).join("");
  document.querySelectorAll(".et[data-et]").forEach(b=>b.classList.toggle("on",b.dataset.et===S.et));
  document.querySelectorAll(".ds[data-ds]").forEach(b=>b.classList.toggle("on",b.dataset.ds===S.ds));
  const ivs=ivList(), ivg=$("ivgroup");
  ivg.style.display=(S.et!=="sim"&&ivs.length>1)?"flex":"none";
  $("ivbtns").innerHTML=ivs.map(v=>`<option value="${v.key}" ${v.key===ivCur().key?"selected":""}>${v.label||v.key}</option>`).join("");
  ctrlBar();
  const simEmpty=(S.et==="sim" && !Object.keys(simData().cells||{}).length);
  if(simEmpty){$("view").innerHTML=`<div class="card"><h4>Simulation · ${S.ds==="small"?"Small":"Large"} data</h4><div class="note">No experiments configured for this combination. Add prefixes under <code>simulation.${S.ds}.prefix</code> in dashboard_config.yaml.</div></div>`;return;}
  $("view").innerHTML=S.et==="sim"
    ? heatRow()+guideRow()+(S.cmp?simCurvesCard():simCharts())
    : imgView();
}
function setMetric(k){S.metric=k;render();}
function setStat(s){S.stat=s;render();}
function setCmp(v){S.cmp=v;render();}
function setBand(b){S.band=b;render();}
function setBase(b){S.base=b;render();}
function toggleAlg(a){S.off[a]=!S.off[a];render();}
function setLTab(t){S.ltab=t;render();}
function renderCharts(){
  const g=$("chgrid");
  if(!g){render();return;}
  g.innerHTML=chartsBody();
  document.querySelectorAll(".ctab[data-tab]").forEach(b=>b.classList.toggle("on",b.dataset.tab===S.tab));
}
function setTab(t){S.tab=t;renderCharts();}
function zoom(src,cap){$("lbimg").src=src;$("lbcap").textContent=cap||"";$("lb").style.display="flex";}
document.querySelectorAll(".et[data-et]").forEach(b=>b.onclick=()=>{S.et=b.dataset.et;render();});
document.querySelectorAll(".ds[data-ds]").forEach(b=>b.onclick=()=>{S.ds=b.dataset.ds;render();});
$("ivbtns").onchange=e=>{S.iv=e.target.value;render();};
document.addEventListener("keydown",e=>{if(e.key==="Escape")$("lb").style.display="none";});
render();
</script></body></html>
"""


if __name__ == "__main__":
    main()
