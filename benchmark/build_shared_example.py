"""Build a domain's held-out one-shot example folder from a problem file.

    python -m benchmark.build_shared_example --domain depot \\
        --problem <example problem .pddl> --out src/domains/depot/example \\
        --corpus <corpus root> [--corpus <corpus root> ...]

The folder gets ``example.pddl``, ``example_trajectory.json`` (one walked step,
so the first state is the problem's initial state) and the rendered frame of
that state, ``state_00.png``. The build fails when the example state equals a
state of any GT trajectory of a ``--corpus``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import FrozenSet, Iterable, List, Set

from src.trace_generation.cutter import Window, window_signature
from src.trace_generation.emitter import window_to_trajectory_json
from src.trace_generation.frame_renderer import RenderedSource
from src.trace_generation.renderer_registry import build_renderer
from src.trace_generation.sources import ProblemWalkSource, WalkConfig
from src.utils.config import load_config
from src.utils.corpus_layout import GT_SUBPATH, pool_problem_dirs, problem_files

EXAMPLE_NAME = "example"
EXAMPLE_FRAME = "state_00.png"
WALK_SEED = 0


def corpus_states(corpus: Path) -> Set[FrozenSet[str]]:
    """Every state of every GT trajectory of ``corpus``, as sets of positive literals."""
    states: Set[FrozenSet[str]] = set()
    for problem_dir in pool_problem_dirs(Path(corpus) / GT_SUBPATH):
        steps = json.loads((problem_dir / problem_files(problem_dir.name)[1]).read_text())
        for step in steps:
            states.add(frozenset(step["current_state"]["literals"]))
            states.add(frozenset(step["next_state"]["literals"]))
    return states


def clear_example_dir(out_dir: Path) -> List[str]:
    """Remove the files of ``out_dir``; return their names."""
    removed = []
    for path in sorted(out_dir.iterdir()) if out_dir.exists() else []:
        if path.is_file():
            path.unlink()
            removed.append(path.name)
    return removed


def build_example(domain: str, problem: Path, out_dir: Path,
                  corpora: Iterable[Path]) -> Path:
    """Render ``problem``'s initial state and write the example folder.

    Raises:
        ValueError: if the example state is a state of one of ``corpora``.
    """
    domain_file = Path(load_config()["domains"][domain]["domain_file"])
    renderer = build_renderer(domain)
    if hasattr(renderer, "use_problem"):
        renderer.use_problem(problem)
    source = RenderedSource(
        ProblemWalkSource(problem, domain_file, walk=WalkConfig(seed=WALK_SEED, max_steps=1)),
        renderer)
    steps = tuple(source.steps())[:1]
    if hasattr(renderer, "close"):
        renderer.close()
    window = Window(steps=steps, signature=window_signature(steps))

    example_state = steps[0].prev_state.fluent_set()
    for corpus in corpora:
        if example_state in corpus_states(corpus):
            raise ValueError(f"the example state is a state of a GT trajectory of {corpus}")

    problem_text = Path(problem).read_text()
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_example_dir(out_dir)
    pddl_name, json_name = problem_files(EXAMPLE_NAME)
    (out_dir / pddl_name).write_text(problem_text)
    (out_dir / json_name).write_text(json.dumps(window_to_trajectory_json(window), indent=4))
    shutil.copy(steps[0].frame_before, out_dir / EXAMPLE_FRAME)
    return out_dir


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domain", required=True)
    parser.add_argument("--problem", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--corpus", action="append", default=[], type=Path)
    args = parser.parse_args()
    out = build_example(args.domain, args.problem, args.out, args.corpus)
    print(f"example written to {out}: {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()
