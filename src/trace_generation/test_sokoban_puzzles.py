"""Sokoban puzzles: layouts, reachable goals, and agreement with the PDDL domain."""

import random
from pathlib import Path

import pytest

from src.trace_generation.sokoban_puzzles import (
    SokobanLayout,
    SokobanPuzzle,
    box_placements_by_distance,
    problem_pddl,
    sample_layouts,
    sample_puzzle,
)
from src.trace_generation.sources import ProblemWalkSource, WalkConfig

DOMAIN = Path(__file__).resolve().parents[1] / "domains/sokoban/sokoban.pddl"


def test_layouts_are_distinct_connected_and_reproducible():
    layouts = sample_layouts(random.Random(3), 5, 4, 12)
    assert len({layout.walls for layout in layouts}) == 12
    assert all(len(layout.floor) == 21 for layout in layouts)
    assert layouts == sample_layouts(random.Random(3), 5, 4, 12)


def test_a_box_is_pushed_along_a_corridor_and_not_past_its_end():
    corridor = SokobanLayout(3, frozenset({(1, 2), (2, 2), (3, 2), (1, 3), (2, 3), (3, 3)}))
    assert box_placements_by_distance(corridor, (1, 1), ((2, 1),)) == {
        ((2, 1),): (0, 0), ((3, 1),): (1, 1)}


def test_a_box_does_not_push_another_box():
    row = SokobanLayout(4, frozenset((x, y) for x in range(1, 5) for y in range(2, 5)))
    assert box_placements_by_distance(row, (1, 1), ((2, 1), (3, 1))) == {((2, 1), (3, 1)): (0, 0)}


def test_sampled_puzzles_respect_length_and_pushes():
    rng = random.Random(0)
    layouts = sample_layouts(rng, 5, 4, 5)
    puzzles = [p for _ in range(60) if (p := sample_puzzle(rng, rng.choice(layouts), 2, (10, 18), 3))]
    assert puzzles
    for puzzle in puzzles:
        actions, pushes = box_placements_by_distance(puzzle.layout, puzzle.robot, puzzle.boxes)[puzzle.goals]
        assert 10 <= actions <= 18 and pushes >= 3
        assert all(goal != box for goal, box in zip(puzzle.goals, puzzle.boxes))


@pytest.mark.parametrize("seed", range(3))
def test_a_random_pddl_walk_visits_only_placements_the_search_reaches(seed, tmp_path):
    rng = random.Random(seed)
    layout = sample_layouts(rng, 4, 2, 1)[0]
    robot, *boxes = rng.sample(layout.floor, 3)
    puzzle = SokobanPuzzle(layout, robot, tuple(boxes), tuple(boxes))
    problem = tmp_path / "p.pddl"
    problem.write_text(problem_pddl(puzzle, "p"))
    reachable = box_placements_by_distance(layout, robot, tuple(boxes))
    for step in ProblemWalkSource(problem, DOMAIN, walk=WalkConfig(seed=seed, max_steps=60)).steps():
        placed = dict(
            literal[len("at("):-1].replace(":box", "").replace(":loc", "").split(",")
            for literal in step.next_state.literals if literal.startswith("at("))
        cells = tuple(
            tuple(int(part) for part in placed[f"box{i}"].strip().split("_")[1:]) for i in (1, 2))
        assert cells in reachable
