"""Write the fold manifests of an image experiment from its run config(s).

One row per (domain, fold) of every domain in the given ``source: image`` run
configs, in config order, so one domain is a block of ``n_folds`` rows. Two
files share that row order:

    <name>_symbolic_manifest.csv   domain,data_dir,experiment,fold,config
    <name>_pixel_manifest.csv      domain,data_dir,experiment,fold

The first feeds ``symbolic_fold.sbatch``, the second ``pixel_fold.sbatch``. The
experiment of an image cell is the config's ``run_name``.

    python -m scripts.cluster_image.make_image_manifests --name image_small \\
        --config benchmark/run_config_small_image.yaml benchmark/run_config_small_image_n9.yaml
    python -m scripts.cluster_image.make_image_manifests --name image_large \\
        --config benchmark/run_config_large_image.yaml
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional, List, Sequence, Tuple

import yaml

from benchmark.image_variant_config import (
    RunVariant,
    add_variant_arguments,
    apply_variant,
    requested_variant,
)
from scripts.cluster_image.make_pixel_manifest import HEADER, write_manifest

OUT_DIR = Path("scripts/cluster_image")
SYMBOLIC_HEADER = (*HEADER, "config")
DEFAULT_N_FOLDS = 5

SymbolicRow = Tuple[str, str, str, int, str]


def config_rows(config_path: Path, variant: Optional[RunVariant] = None,
                domains: Optional[Sequence[str]] = None) -> List[SymbolicRow]:
    """``(domain, data_dir, experiment, fold, config)`` for every fold of one config.

    With ``variant`` the data folders and the experiment are that variant's.

    Raises:
        ValueError: if the config is not an image config, names no run, or
            gives an absolute ``data_dir``.
    """
    config = yaml.safe_load(config_path.read_text())
    if config.get("source") != "image":
        raise ValueError(f"{config_path}: source must be 'image', got {config.get('source')!r}")
    known = {d["domain_key"] for d in config.get("domains") or []}
    kept = [d for d in (domains or []) if d in known] or None
    if domains and kept is None:
        return []
    if variant is not None:
        config = apply_variant(config, variant, domains=kept)
    elif kept:
        config = {**config, "domains": [d for d in config["domains"] if d["domain_key"] in kept]}
    run_name = config.get("run_name")
    if not run_name:
        raise ValueError(f"{config_path}: run_name is required")
    n_folds = int((config.get("shared") or {}).get("n_folds", DEFAULT_N_FOLDS))

    rows: List[SymbolicRow] = []
    for domain in config.get("domains") or []:
        data_dir = Path(domain["data_dir"])
        if data_dir.is_absolute():
            raise ValueError(f"{config_path}: data_dir {data_dir} must be relative to the repository")
        rows.extend(
            (domain["domain_key"], data_dir.as_posix(), run_name, fold, config_path.as_posix())
            for fold in range(n_folds)
        )
    return rows


def manifest_rows(config_paths: Sequence[Path], variant: Optional[RunVariant] = None,
                  domains: Optional[Sequence[str]] = None) -> List[SymbolicRow]:
    """The rows of every config, in the order given.

    Raises:
        ValueError: if two configs put the same domain in the same experiment.
    """
    rows: List[SymbolicRow] = []
    seen = set()
    for config_path in config_paths:
        for row in config_rows(config_path, variant, domains):
            cell = row[0], row[2], row[3]
            if cell in seen:
                raise ValueError(f"{row[0]} fold {row[3]} of {row[2]} appears in two configs")
            seen.add(cell)
            rows.append(row)
    return rows


def write_symbolic_manifest(rows: Sequence[SymbolicRow], out: Path) -> None:
    """Write ``rows`` under the symbolic manifest header."""
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SYMBOLIC_HEADER)
        writer.writerows(rows)


def cell_rows(rows: Sequence[SymbolicRow]) -> List[Tuple[str, str, str, int, str, int]]:
    """One row per training size of each fold row's config, the fold row plus the size."""
    sizes = {
        config: [int(n) for n in yaml.safe_load(Path(config).read_text())["shared"]["num_trajectories"]]
        for config in dict.fromkeys(row[4] for row in rows)
    }
    return [(*row, size) for row in rows for size in sizes[row[4]]]


def write_cell_manifest(rows: Sequence[SymbolicRow], out: Path) -> int:
    """Write the per-size rows of ``rows``; return their number."""
    cells = cell_rows(rows)
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow((*SYMBOLIC_HEADER, "num_trajectories"))
        writer.writerows(cells)
    return len(cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="Stem of the two manifest files.")
    parser.add_argument("--split-sizes", action="store_true",
                        help="also write <name>_symbolic_cell_manifest.csv, one row per "
                             "(domain, fold, training size), for symbolic_cell.sbatch")
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--domains", nargs="*", default=None, metavar="DOMAIN_KEY")
    add_variant_arguments(parser)
    args = parser.parse_args()

    rows = manifest_rows(args.config, requested_variant(args), args.domains)
    symbolic = args.out_dir / f"{args.name}_symbolic_manifest.csv"
    pixel = args.out_dir / f"{args.name}_pixel_manifest.csv"
    write_symbolic_manifest(rows, symbolic)
    write_manifest([row[:4] for row in rows], pixel)
    print(f"{len(rows)} rows -> {symbolic} and {pixel}")
    if args.split_sizes:
        cells = args.out_dir / f"{args.name}_symbolic_cell_manifest.csv"
        print(f"{write_cell_manifest(rows, cells)} rows -> {cells}")
    for domain in dict.fromkeys(row[0] for row in rows):
        indices = [index for index, row in enumerate(rows) if row[0] == domain]
        print(f"  {domain}: --array={indices[0]}-{indices[-1]}")


if __name__ == "__main__":
    main()
