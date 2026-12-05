"""Stage the symbolic pool of a simulated run from an image corpus's problems.

    python -m benchmark.stage_simulated_corpus --source <image corpus> --target <new corpus>

The target holds, per problem of the source's image pool, the ``.pddl`` and
the clean ``_trajectory.json`` under ``training/trajectories/<problem>/``, and
a copy of the source's ``gt_trajectories/``. No frame and no inferred file is
copied. The problem folders keep their names, so a fold split of the target
selects the problems the same split selects in the source.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import List

from src.utils.corpus_layout import (
    GT_SUBPATH,
    IMAGE_POOL_SUBPATH,
    POOL_SUBPATH,
    pool_problem_dirs,
    problem_files,
)


def stage_problem(source_dir: Path, source_gt: Path, target_dir: Path, target_gt: Path) -> None:
    """Copy one problem's pddl and GT into the target's symbolic pool and GT folder.

    Raises:
        FileNotFoundError: if the problem lacks its pddl, GT json or GT trajectory.
    """
    name = source_dir.name
    pddl_name, gt_json_name = problem_files(name)
    required = [source_dir / pddl_name, source_gt / gt_json_name, source_gt / f"{name}.trajectory"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{name}: missing {missing}")
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_dir / pddl_name, target_dir / pddl_name)
    shutil.copy2(source_gt / gt_json_name, target_dir / gt_json_name)
    shutil.copytree(source_gt, target_gt, dirs_exist_ok=True)


def stage_corpus(source: Path, target: Path) -> List[str]:
    """Stage every problem of ``source``'s image pool; return their names.

    Raises:
        FileExistsError: if the target's symbolic pool already exists.
    """
    target_pool = target / POOL_SUBPATH
    if target_pool.exists():
        raise FileExistsError(f"{target_pool} already exists")
    staged: List[str] = []
    for source_dir in pool_problem_dirs(source / IMAGE_POOL_SUBPATH):
        name = source_dir.name
        stage_problem(source_dir, source / GT_SUBPATH / name,
                      target_pool / name, target / GT_SUBPATH / name)
        staged.append(name)
    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    staged = stage_corpus(args.source, args.target)
    print(f"staged {len(staged)} problems into {args.target}")


if __name__ == "__main__":
    main()
