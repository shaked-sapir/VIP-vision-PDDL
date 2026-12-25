"""Generate a symbolic Sokoban corpus: one planner walk per random puzzle.

Every problem has the same objects (a square grid, the boxes, four directions),
so the corpus has one object universe. Problems differ in walls and in the
start and goal cells.

    <out>/puzzles/puzzleN.pddl            the puzzle each problem was walked from
    <out>/training/trajectories/, gt_trajectories/, generation_info.json

Usage:
    python -m benchmark.generate_sokoban_corpus --out benchmark/data/sokoban/<name> \
        --num-problems 2500 --workers 5
"""

from __future__ import annotations

import argparse
import logging
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Set, Tuple

from src.trace_generation.corpus import Corpus, emit_corpus
from src.trace_generation.cutter import CutMode, Window, WindowSignature, cut
from src.trace_generation.sokoban_puzzles import (
    SokobanPuzzle,
    problem_pddl,
    sample_layouts,
    sample_puzzle,
)
from src.trace_generation.sources import ProblemWalkSource, WalkConfig

logger = logging.getLogger(__name__)

DOMAIN_FILE = Path(__file__).resolve().parents[1] / "src/domains/sokoban/sokoban.pddl"
DOMAIN_NAME = "sokoban"
PUZZLES_SUBPATH = "puzzles"


@dataclass(frozen=True)
class SokobanCorpusConfig:
    """What the puzzles and walks of a corpus look like.

    Attributes:
        size: Rows and columns of the grid.
        num_boxes: Boxes per puzzle.
        num_walls: Wall cells per layout.
        num_layouts: Distinct wall layouts the puzzles are drawn from.
        length_min: Fewest actions of a trajectory.
        length_max: Most actions of a trajectory; a longer plan is cut there.
        min_pushes: Fewest pushes of a puzzle's shortest plan.
        num_problems: Trajectories to write.
        seed: Seed of the layouts, the puzzles and the walks.
    """

    size: int = 5
    num_boxes: int = 2
    num_walls: int = 4
    num_layouts: int = 10
    length_min: int = 10
    length_max: int = 18
    min_pushes: int = 3
    num_problems: int = 2500
    seed: int = 42


def sample_puzzles(config: SokobanCorpusConfig) -> Iterator[SokobanPuzzle]:
    """Distinct puzzles, without end, in an order fixed by the seed."""
    rng = random.Random(config.seed)
    layouts = sample_layouts(rng, config.size, config.num_walls, config.num_layouts)
    seen: Set[SokobanPuzzle] = set()
    while True:
        puzzle = sample_puzzle(rng, rng.choice(layouts), config.num_boxes,
                               (config.length_min, config.length_max), config.min_pushes)
        if puzzle is not None and puzzle not in seen:
            seen.add(puzzle)
            yield puzzle


def walk_puzzle(problem_file: Path, max_steps: int, seed: int) -> Optional[Window]:
    """The planner's walk of one puzzle as a single window, or ``None`` without a plan."""
    walk = WalkConfig(p_rnd=0.0, seed=seed, max_steps=max_steps, stop_at_goal=True)
    source = ProblemWalkSource(problem_file, DOMAIN_FILE, walk=walk)
    windows = cut(source.steps(), mode=CutMode.NONE)
    return windows[0] if windows else None


def _write_puzzles(puzzles: Iterator[SokobanPuzzle], start: int, count: int, folder: Path) -> List[Path]:
    """Write the next ``count`` puzzles as ``puzzleN.pddl``, numbered from ``start``."""
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for index in range(start, start + count):
        path = folder / f"puzzle{index}.pddl"
        path.write_text(problem_pddl(next(puzzles), path.stem, DOMAIN_NAME))
        files.append(path)
    return files


def collect_windows(config: SokobanCorpusConfig, puzzles_dir: Path, workers: int) -> List[Tuple[Window, str]]:
    """Walk puzzles until ``num_problems`` distinct windows of a legal length are found."""
    puzzles = sample_puzzles(config)
    accepted: List[Tuple[Window, str]] = []
    signatures: Set[WindowSignature] = set()
    walked = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(accepted) < config.num_problems:
            files = _write_puzzles(puzzles, walked, config.num_problems - len(accepted), puzzles_dir)
            walked += len(files)
            windows = pool.map(walk_puzzle, files, [config.length_max] * len(files),
                               [config.seed] * len(files), chunksize=4)
            for path, window in zip(files, windows):
                if window is None or window.length < config.length_min or window.signature in signatures:
                    logger.warning("%s gave no usable trajectory; skipped.", path.name)
                    continue
                signatures.add(window.signature)
                accepted.append((window, f"{PUZZLES_SUBPATH}/{path.name}"))
    return accepted


def generate(config: SokobanCorpusConfig, out: Path, workers: int) -> Corpus:
    """Write the corpus ``config`` describes under ``out``."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose another --out.")
    windows = collect_windows(config, out / PUZZLES_SUBPATH, workers)
    params = {"source_kind": "sokoban_puzzles", "domain": DOMAIN_NAME,
              "domain_file": str(DOMAIN_FILE), "p_rnd": 0.0, "stop_at_goal": True,
              "cut_mode": CutMode.NONE.value, "render": False, **asdict(config)}
    return emit_corpus(windows, domain_name=DOMAIN_NAME, corpus_root=out,
                       params=params, num_requested=config.num_problems)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    for name, value in asdict(SokobanCorpusConfig()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    args = vars(parser.parse_args())
    out, workers = args.pop("out"), args.pop("workers")
    corpus = generate(SokobanCorpusConfig(**args), out, workers)
    print(f"{corpus.num_problems} problems written to {corpus.root}")


if __name__ == "__main__":
    main()
