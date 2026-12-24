"""Per-predicate mask and flip rates of a classified image corpus on interior frames.

    python -m benchmark.image_interior_rates --domain gripper --data-dir <corpus> [--json out.json]

Reads each problem's inferred ``.trajectory`` + ``.masking_info`` from the image
pool and compares it with ``gt_trajectories/``. Interior frames are frames
1..T-1 of a trajectory with frames 0..T; the endpoint frames are counted apart.
A flip is an unmasked atom whose polarity differs from the GT; a false positive
is a GT-false atom read true.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

from benchmark.algorithm_adapters.lamanna.realised_rates import (
    _aligned_states,
    _atom_key,
    gt_trajectory_lookup,
)
from src.utils.config import load_config
from src.utils.corpus_layout import IMAGE_POOL_SUBPATH, pool_problem_dirs
from src.utils.pddl_state import get_state_grounded_predicates

INTERIOR = "interior"
ENDPOINT = "endpoint"


@dataclass
class PredicateTally:
    """Counts of one predicate's atoms over a set of frames."""

    atoms: int = 0
    masked: int = 0
    false_positive: int = 0
    false_negative: int = 0
    gt_true: int = 0
    gt_true_read_true: int = 0

    @property
    def flipped(self) -> int:
        """Unmasked atoms whose polarity differs from the GT."""
        return self.false_positive + self.false_negative

    def rates(self) -> Dict[str, object]:
        """The counts with the mask and flip rates over all atoms."""
        return {
            **asdict(self),
            "flipped": self.flipped,
            "mask_rate": self.masked / self.atoms if self.atoms else None,
            "flip_rate": self.flipped / self.atoms if self.atoms else None,
        }


def inferred_trajectories(data_dir: Path) -> List[Tuple[Path, Path, Path]]:
    """``(trajectory, masking_info, problem_pddl)`` of every classified problem of the pool."""
    found = []
    for problem_dir in pool_problem_dirs(Path(data_dir) / IMAGE_POOL_SUBPATH):
        name = problem_dir.name
        trajectory = problem_dir / f"{name}.trajectory"
        masking = problem_dir / f"{name}.masking_info"
        if trajectory.exists() and masking.exists():
            found.append((trajectory, masking, problem_dir / f"{name}.pddl"))
    return found


def tally_corpus(data_dir: Path, domain_file: Path) -> Dict[str, Dict[str, PredicateTally]]:
    """``{frame class: {predicate name: tally}}`` over the corpus's classified problems."""
    return tally_trajectories(
        inferred_trajectories(data_dir), domain_file, gt_trajectory_lookup(data_dir))


def tally_trajectories(
    trajectories: Sequence[Tuple], domain_file: Path, gt_lookup: Mapping[str, Path]
) -> Dict[str, Dict[str, PredicateTally]]:
    """``{frame class: {predicate name: tally}}`` over the given observations.

    Args:
        trajectories: ``(trajectory, masking_info | None, problem_pddl, ...)`` tuples.
        domain_file: The reference domain.
        gt_lookup: ``{problem name: GT .trajectory}``.
    """
    tallies: Dict[str, Dict[str, PredicateTally]] = {
        INTERIOR: defaultdict(PredicateTally), ENDPOINT: defaultdict(PredicateTally)}
    aligned = _aligned_states(trajectories, domain_file, gt_lookup)
    for _problem, observed_states, truth_states in aligned:
        last = len(observed_states) - 1
        for index, (observed, truth) in enumerate(zip(observed_states, truth_states)):
            frame_class = ENDPOINT if index in (0, last) else INTERIOR
            truth_by_key = {_atom_key(p): p.is_positive
                            for p in get_state_grounded_predicates(truth)}
            for predicate in get_state_grounded_predicates(observed):
                tally = tallies[frame_class][predicate.name]
                gt_positive = truth_by_key[_atom_key(predicate)]
                tally.atoms += 1
                tally.gt_true += int(gt_positive)
                if predicate.is_masked:
                    tally.masked += 1
                elif predicate.is_positive and gt_positive:
                    tally.gt_true_read_true += 1
                elif predicate.is_positive:
                    tally.false_positive += 1
                elif gt_positive:
                    tally.false_negative += 1
    return tallies


def total(per_predicate: Dict[str, PredicateTally]) -> PredicateTally:
    """The sum of the per-predicate tallies."""
    summed = PredicateTally()
    for tally in per_predicate.values():
        for field in asdict(tally):
            setattr(summed, field, getattr(summed, field) + getattr(tally, field))
    return summed


def report(data_dir: Path, domain_file: Path) -> Dict[str, object]:
    """The corpus's rates: totals and per predicate, interior and endpoint frames."""
    tallies = tally_corpus(data_dir, domain_file)
    result: Dict[str, object] = {"data_dir": str(data_dir),
                                 "problems": len(inferred_trajectories(data_dir))}
    for frame_class, per_predicate in tallies.items():
        result[frame_class] = {
            "total": total(per_predicate).rates(),
            "per_predicate": {name: per_predicate[name].rates() for name in sorted(per_predicate)},
        }
    return result


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domain", required=True)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--json", type=Path, default=None, help="also write the report here")
    args = parser.parse_args()
    domain_file = Path(load_config()["domains"][args.domain]["domain_file"])
    result = report(args.data_dir, domain_file)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))
    interior = result[INTERIOR]
    print(f"{args.domain}: {result['problems']} problems; interior total {interior['total']}")
    for name, rates in interior["per_predicate"].items():
        print(f"  {name}: {rates}")


if __name__ == "__main__":
    main()
