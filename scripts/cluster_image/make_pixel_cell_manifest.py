"""Write a per-run pixel manifest: one row per (domain, arm, cell) of an image run config.

    python -m scripts.cluster_image.make_pixel_cell_manifest --name image_small10_qwen_ep5000 \\
        --config benchmark/run_config_small_image_qwen.yaml \\
        --arms rosame_i_26 rosame_i_milp_26 --resize depot=420 gripper=420

Rows are grouped by (domain, arm), each group in fold then training-size
order, so one group is one array range of ``pixel_cell.sbatch``:

    <name>_pixel_cell_manifest.csv   domain,data_dir,experiment,cell,arm,resize
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

OUT_DIR = Path("scripts/cluster_image")
HEADER = ("domain", "data_dir", "experiment", "cell", "arm", "resize")
DEFAULT_RESIZE = "native"

Row = Tuple[str, str, str, str, str, str]


def manifest_rows(config: dict, arms: Sequence[str], resize: Dict[str, str],
                  sizes: Optional[Sequence[int]] = None) -> List[Row]:
    """Every (domain, arm, cell) of ``config``, grouped by domain then arm.

    ``sizes`` keeps those training sizes only; ``None`` keeps the config's.
    """
    shared = config["shared"]
    cells = [
        f"fold{fold}_numtrajs{size}_gtrate{gt_rate}"
        for fold in range(int(shared["n_folds"]))
        for size in shared["num_trajectories"]
        if sizes is None or size in sizes
        for gt_rate in shared["gt_rates"]
    ]
    return [
        (domain["domain_key"], domain["data_dir"], config["run_name"], cell, arm,
         resize.get(domain["domain_key"], DEFAULT_RESIZE))
        for domain in config["domains"]
        for arm in arms
        for cell in cells
    ]


def group_ranges(rows: Sequence[Row]) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """``{(domain, arm): (first, last)}`` array indices of each group."""
    ranges: Dict[Tuple[str, str], Tuple[int, int]] = {}
    for index, row in enumerate(rows):
        key = (row[0], row[4])
        first, _ = ranges.get(key, (index, index))
        ranges[key] = (first, index)
    return ranges


def size_indices(rows: Sequence[Row]) -> Dict[Tuple[str, str, int], List[int]]:
    """``{(domain, arm, training size): array indices}``."""
    indices: Dict[Tuple[str, str, int], List[int]] = {}
    for index, row in enumerate(rows):
        size = int(row[3].split("_numtrajs")[1].split("_")[0])
        indices.setdefault((row[0], row[4], size), []).append(index)
    return indices


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="Stem of the manifest file.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--resize", nargs="*", default=[], metavar="DOMAIN=VALUE",
                        help="backfill_baseline --resize value per domain (default native).")
    parser.add_argument("--sizes", nargs="*", type=int, default=None,
                        help="Keep these training sizes only (default: the config's).")
    args = parser.parse_args()
    resize = dict(item.split("=", 1) for item in args.resize)
    rows = manifest_rows(yaml.safe_load(args.config.read_text()), args.arms, resize, args.sizes)
    out = OUT_DIR / f"{args.name}_pixel_cell_manifest.csv"
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {out}")
    for (domain, arm), (first, last) in group_ranges(rows).items():
        print(f"  {domain} {arm}: --array={first}-{last}")
    for (domain, arm, size), indices in size_indices(rows).items():
        print(f"  {domain} {arm} size {size}: --array={','.join(map(str, indices))}")


if __name__ == "__main__":
    main()
