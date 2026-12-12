"""Write the fold manifest of a simulated run for ``simulated_fold.sbatch``.

    python scripts/cluster_image/make_simulated_manifest.py --out <manifest.csv> \\
        --levels <run config>:<noise>[,<noise>...] \\
        --levels <run config>:<domain>=<noise>[,<domain>=<noise>...] \\
        [--single-seed-at 0.0]

One row per (domain, noise, seed, fold), in blocks of one (domain, noise): a
block is one array. A level given as ``<noise>`` applies to every domain of
the config; ``<domain>=<noise>`` to that domain only. A noise value listed in
``--single-seed-at`` gets the config's first seed only. The block ranges are
printed as the ``sbatch`` commands that submit them.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import yaml

HEADER = ("domain", "data_dir", "experiment", "fold", "config", "noise", "seed")
TEMPLATE = "scripts/cluster_image/simulated_fold.sbatch"


def parse_levels(spec: str) -> Tuple[Path, Dict[str, List[float]], List[float]]:
    """``(config path, {domain: [noise]}, [noise for every domain])`` of one ``--levels`` value."""
    config, _, levels = spec.partition(":")
    per_domain: Dict[str, List[float]] = {}
    for_all: List[float] = []
    for item in levels.split(","):
        domain, separator, value = item.partition("=")
        if separator:
            per_domain.setdefault(domain, []).append(float(value))
        else:
            for_all.append(float(domain))
    return Path(config), per_domain, for_all


def experiment_name(run_name: str, mask: float, noise: float, seed: int) -> str:
    """The cell name ``benchmark_runner`` gives a seeded simulated cell."""
    return f"{run_name}__mask={mask}__noise={noise}__nseed={seed}"


def config_rows(
    config_path: Path, per_domain: Dict[str, List[float]], for_all: Sequence[float],
    single_seed_at: Sequence[float],
) -> Iterator[Tuple[Tuple[str, float], List[Tuple]]]:
    """``((domain, noise), rows)`` per block of one config.

    Raises:
        ValueError: if a level is not in the config's grid, or the config has
            no seed axis or more than one mask level.
    """
    config = yaml.safe_load(config_path.read_text())
    simulation = config["simulation"]
    grid = simulation["grid"]
    seeds = simulation.get("seeds")
    if not seeds or len(grid["masking_ps"]) != 1:
        raise ValueError(f"{config_path}: needs simulation.seeds and one masking level")
    mask = grid["masking_ps"][0]
    folds = range(config["shared"]["n_folds"])
    for domain in config["domains"]:
        key = domain["domain_key"]
        for noise in [*for_all, *per_domain.get(key, [])]:
            if noise not in grid["noising_ps"]:
                raise ValueError(f"{config_path}: noise {noise} not in {grid['noising_ps']}")
            block_seeds = seeds[:1] if noise in single_seed_at else seeds
            rows = [
                (key, domain["data_dir"], experiment_name(config["run_name"], mask, noise, seed),
                 fold, str(config_path), noise, seed)
                for seed in block_seeds for fold in folds
            ]
            yield (key, noise), rows


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--levels", action="append", required=True)
    parser.add_argument("--single-seed-at", nargs="*", type=float, default=[])
    args = parser.parse_args()

    rows: List[Tuple] = []
    commands: List[str] = []
    for spec in args.levels:
        config_path, per_domain, for_all = parse_levels(spec)
        for (domain, noise), block in config_rows(
            config_path, per_domain, for_all, args.single_seed_at
        ):
            first = len(rows)
            rows.extend(block)
            commands.append(
                f"sbatch --job-name vip-sim-{domain[:3]}-{noise} "
                f"--array={first}-{len(rows) - 1} {TEMPLATE} {args.out}"
            )
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"{len(rows)} rows, {len(commands)} arrays -> {args.out}")
    print("\n".join(commands))


if __name__ == "__main__":
    main()
