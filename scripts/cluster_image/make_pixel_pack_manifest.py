"""Group pixel-arm runs into packs that share one GPU, sized by estimated memory.

    python -m scripts.cluster_image.make_pixel_pack_manifest --name image_small10_qwen_ep5000 \\
        --config benchmark/run_config_small_image_qwen.yaml --frozen-root <frozen source tree> \\
        --arms rosame_i_26 rosame_i_milp_26 --folds 1 2 3 4 --resize depot=420 gripper=420 \\
        --mib-per-slot depot=280 gripper=350 ... --max-procs depot=4 ... \\
        --small-budget 22000 --large-budget 44000

With ``--uniform-pack N --estimated-mib M`` no memory is estimated: the runs of
one training size are packed N at a time (the measured peak M is recorded), and
``--frozen-root`` / ``--mib-per-slot`` / ``--max-procs`` are not read.

One run is one (domain, arm, cell). Its memory is estimated as
``mib_per_slot * n_trajectories * longest trajectory (frames)``, the padded
batch the network holds. Runs of one domain are packed first-fit, largest
first, into packs of at most ``max_procs`` runs: ``small`` packs fit
``--small-budget`` (any card), and a run that does not fit there goes to a
``large`` pack under ``--large-budget``. Output, packs numbered small first:

    <name>_pixel_pack_manifest.csv   pack,card,domain,data_dir,experiment,cell,arm,resize,estimated_mib
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from src.utils.corpus_layout import FRAME_GLOB, IMAGE_POOL_SUBPATH

OUT_DIR = Path("scripts/cluster_image")
HEADER = ("pack", "card", "domain", "data_dir", "experiment", "cell", "arm", "resize", "estimated_mib")
SMALL, LARGE = "small", "large"
_PROBLEM = re.compile(r'"problem": "([^"]+)"')


@dataclass(frozen=True)
class Run:
    """One pixel-arm run and its estimated GPU memory."""

    domain: str
    data_dir: str
    experiment: str
    cell: str
    arm: str
    resize: str
    estimated_mib: int


def frames_per_problem(data_dir: Path) -> Dict[str, int]:
    """``{problem: frame count}`` of a corpus's image pool."""
    pool = data_dir / IMAGE_POOL_SUBPATH
    return {p.name: len(list(p.glob(FRAME_GLOB))) for p in pool.iterdir() if p.is_dir()}


def cell_slots(fold_info: Path, frames: Dict[str, int]) -> int:
    """``n_trajectories * longest trajectory`` of a frozen cell, in frames."""
    problems = _PROBLEM.findall(fold_info.read_text())
    return len(problems) * max(frames[p] for p in problems)


def domain_runs(domain: dict, experiment: str, frozen_root: Path, cells: Sequence[str],
                arms: Sequence[str], resize: str, mib_per_slot: float) -> List[Run]:
    """Every (arm, cell) run of one domain with its memory estimate."""
    frames = frames_per_problem(Path(domain["data_dir"]))
    runs = []
    for cell in cells:
        info = frozen_root / domain["domain_key"] / experiment / "testing" / cell / "fold_info.json"
        estimate = round(mib_per_slot * cell_slots(info, frames))
        runs.extend(Run(domain["domain_key"], domain["data_dir"], experiment, cell, arm, resize,
                        estimate) for arm in arms)
    return runs


def pack_runs(runs: Sequence[Run], budget: int, max_procs: int) -> Tuple[List[List[Run]], List[Run]]:
    """First-fit-decreasing packs under ``budget``; also the runs too large for one pack."""
    packs: List[List[Run]] = []
    oversized: List[Run] = []
    for run in sorted(runs, key=lambda r: -r.estimated_mib):
        if run.estimated_mib > budget:
            oversized.append(run)
            continue
        for pack in packs:
            if len(pack) < max_procs and sum(r.estimated_mib for r in pack) + run.estimated_mib <= budget:
                pack.append(run)
                break
        else:
            packs.append([run])
    return packs, oversized


def uniform_packs(domain: dict, experiment: str, shared: dict, folds: Sequence[int],
                  arms: Sequence[str], resize: str, pack_size: int,
                  estimated_mib: int, sizes: Optional[Sequence[int]]) -> List[List[Run]]:
    """Packs of ``pack_size`` runs, each pack within one training size, sizes ascending."""
    packs: List[List[Run]] = []
    for size in shared["num_trajectories"]:
        if sizes is not None and size not in sizes:
            continue
        runs = [
            Run(domain["domain_key"], domain["data_dir"], experiment,
                f"fold{fold}_numtrajs{size}_gtrate{gt_rate}", arm, resize, estimated_mib)
            for fold in folds for gt_rate in shared["gt_rates"] for arm in arms
        ]
        packs.extend(list(runs[i:i + pack_size]) for i in range(0, len(runs), pack_size))
    return packs


def _pairs(items: Sequence[str]) -> Dict[str, str]:
    return dict(item.split("=", 1) for item in items)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--frozen-root", type=Path, default=None)
    parser.add_argument("--uniform-pack", type=int, default=None, metavar="N")
    parser.add_argument("--estimated-mib", type=int, default=0)
    parser.add_argument("--sizes", nargs="*", type=int, default=None)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--folds", nargs="+", type=int, required=True)
    parser.add_argument("--resize", nargs="*", default=[], metavar="DOMAIN=VALUE")
    parser.add_argument("--mib-per-slot", nargs="*", default=[], metavar="DOMAIN=MIB")
    parser.add_argument("--max-procs", nargs="*", default=[], metavar="DOMAIN=N")
    parser.add_argument("--small-budget", type=int, default=0)
    parser.add_argument("--large-budget", type=int, default=0)
    parser.add_argument("--domains", nargs="*", default=None)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    shared = config["shared"]
    cells = [f"fold{fold}_numtrajs{size}_gtrate{gt_rate}" for fold in args.folds
             for size in shared["num_trajectories"] for gt_rate in shared["gt_rates"]]
    resize, per_slot, max_procs = _pairs(args.resize), _pairs(args.mib_per_slot), _pairs(args.max_procs)

    small: List[List[Run]] = []
    large: List[List[Run]] = []
    for domain in config["domains"]:
        key = domain["domain_key"]
        if args.domains and key not in args.domains:
            continue
        if args.uniform_pack:
            packs = uniform_packs(domain, config["run_name"], shared, args.folds, args.arms,
                                  resize.get(key, "native"), args.uniform_pack,
                                  args.estimated_mib, args.sizes)
            small.extend(packs)
            print(f"  {key}: {sum(map(len, packs))} runs -> {len(packs)} packs of up to {args.uniform_pack}")
            continue
        runs = domain_runs(domain, config["run_name"], args.frozen_root, cells, args.arms,
                           resize.get(key, "native"), float(per_slot[key]))
        packs, oversized = pack_runs(runs, args.small_budget, int(max_procs[key]))
        big_packs, impossible = pack_runs(oversized, args.large_budget, int(max_procs[key]))
        if impossible:
            raise ValueError(f"{key}: {len(impossible)} runs exceed --large-budget")
        small.extend(packs)
        large.extend(big_packs)
        print(f"  {key}: {len(runs)} runs -> {len(packs)} small packs, {len(big_packs)} large packs")

    out = OUT_DIR / f"{args.name}_pixel_pack_manifest.csv"
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        for index, (card, pack) in enumerate([(SMALL, p) for p in small] + [(LARGE, p) for p in large]):
            for run in pack:
                writer.writerow((index, card, run.domain, run.data_dir, run.experiment, run.cell,
                                 run.arm, run.resize, run.estimated_mib))
    print(f"{len(small)} small packs (--array=0-{len(small) - 1}), {len(large)} large packs "
          f"(--array={len(small)}-{len(small) + len(large) - 1}) -> {out}")
    print(json.dumps({"small_budget": args.small_budget, "large_budget": args.large_budget}))


if __name__ == "__main__":
    main()
