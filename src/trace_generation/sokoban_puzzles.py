"""Random Sokoban puzzles as PDDL problems over ``src/domains/sokoban/sokoban.pddl``.

A location is ``pos_X_Y``: column X, row Y, counted from 1 at the top left. Every
cell of the grid is an object, walls included; a wall is a cell that is never
``clear`` and holds no box. The robot's own cell is ``clear``.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple

Cell = Tuple[int, int]
"""``(column, row)``, counted from 1."""

DIRECTIONS: Dict[str, Cell] = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


@dataclass(frozen=True)
class SokobanLayout:
    """The static part of a puzzle: a square grid and its walls."""

    size: int
    walls: FrozenSet[Cell]

    @property
    def cells(self) -> Tuple[Cell, ...]:
        """Every cell of the grid, walls included, row by row."""
        return tuple((x, y) for y in range(1, self.size + 1) for x in range(1, self.size + 1))

    @property
    def floor(self) -> Tuple[Cell, ...]:
        """The cells that are not walls, row by row."""
        return tuple(cell for cell in self.cells if cell not in self.walls)

    def neighbour(self, cell: Cell, direction: str) -> Optional[Cell]:
        """The next cell in ``direction``, or ``None`` past the edge of the grid."""
        dx, dy = DIRECTIONS[direction]
        x, y = cell[0] + dx, cell[1] + dy
        return (x, y) if 1 <= x <= self.size and 1 <= y <= self.size else None


@dataclass(frozen=True)
class SokobanPuzzle:
    """A layout, the start cells and the goal cell of each box.

    ``boxes[i]`` and ``goals[i]`` belong to the object ``box{i+1}``.
    """

    layout: SokobanLayout
    robot: Cell
    boxes: Tuple[Cell, ...]
    goals: Tuple[Cell, ...]


def _is_connected(layout: SokobanLayout) -> bool:
    """Whether every floor cell is reachable from every other."""
    floor = set(layout.floor)
    if not floor:
        return False
    frontier = [next(iter(floor))]
    seen = set(frontier)
    while frontier:
        cell = frontier.pop()
        for direction in DIRECTIONS:
            nxt = layout.neighbour(cell, direction)
            if nxt in floor and nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen == floor


def sample_layouts(rng: random.Random, size: int, num_walls: int, count: int) -> List[SokobanLayout]:
    """``count`` distinct layouts whose floor is one connected region."""
    layouts: Dict[FrozenSet[Cell], SokobanLayout] = {}
    cells = SokobanLayout(size, frozenset()).cells
    while len(layouts) < count:
        layout = SokobanLayout(size, frozenset(rng.sample(cells, num_walls)))
        if _is_connected(layout):
            layouts.setdefault(layout.walls, layout)
    return list(layouts.values())


def _moves(layout: SokobanLayout, robot: Cell, boxes: Tuple[Cell, ...]
           ) -> Iterator[Tuple[Cell, Tuple[Cell, ...], bool]]:
    """``(robot, boxes, pushed)`` after every legal action."""
    for direction in DIRECTIONS:
        target = layout.neighbour(robot, direction)
        if target is None or target in layout.walls:
            continue
        if target not in boxes:
            yield target, boxes, False
            continue
        beyond = layout.neighbour(target, direction)
        if beyond is None or beyond in layout.walls or beyond in boxes:
            continue
        index = boxes.index(target)
        yield target, boxes[:index] + (beyond,) + boxes[index + 1:], True


def box_placements_by_distance(
    layout: SokobanLayout, robot: Cell, boxes: Tuple[Cell, ...]
) -> Dict[Tuple[Cell, ...], Tuple[int, int]]:
    """Every reachable placement of the boxes -> ``(actions, pushes)`` of a shortest plan to it."""
    start = (robot, boxes)
    placements = {boxes: (0, 0)}
    seen = {start}
    queue = deque([(start, 0, 0)])
    while queue:
        (robot, boxes), actions, pushes = queue.popleft()
        for next_robot, next_boxes, pushed in _moves(layout, robot, boxes):
            state = (next_robot, next_boxes)
            if state in seen:
                continue
            seen.add(state)
            cost = (actions + 1, pushes + pushed)
            placements.setdefault(next_boxes, cost)
            queue.append((state, *cost))
    return placements


def sample_puzzle(
    rng: random.Random,
    layout: SokobanLayout,
    num_boxes: int,
    plan_length: Tuple[int, int],
    min_pushes: int,
) -> Optional[SokobanPuzzle]:
    """A puzzle whose shortest plan length is in ``plan_length`` with ``min_pushes`` or more pushes.

    Draws one start state and picks its goal among the placements reachable from
    it, every box moved. ``None`` when that start state has no such goal.
    """
    *boxes, robot = rng.sample(layout.floor, num_boxes + 1)
    low, high = plan_length
    goals = [
        placement
        for placement, (actions, pushes) in box_placements_by_distance(layout, robot, tuple(boxes)).items()
        if low <= actions <= high and pushes >= min_pushes
        and all(goal != box for goal, box in zip(placement, boxes))
    ]
    if not goals:
        return None
    return SokobanPuzzle(layout, robot, tuple(boxes), rng.choice(sorted(goals)))


def location(cell: Cell) -> str:
    """The object name of a cell."""
    return f"pos_{cell[0]}_{cell[1]}"


def problem_pddl(puzzle: SokobanPuzzle, name: str, domain_name: str = "sokoban") -> str:
    """The puzzle as a PDDL problem whose goal is the box placement."""
    layout = puzzle.layout
    objects = [
        " ".join(DIRECTIONS) + " - dir",
        " ".join(f"box{i}" for i in range(1, len(puzzle.boxes) + 1)) + " - box",
        " ".join(map(location, layout.cells)) + " - loc",
    ]
    init = [f"(at_robot {location(puzzle.robot)})"]
    init += [f"(at box{i} {location(cell)})" for i, cell in enumerate(puzzle.boxes, start=1)]
    init += [f"(clear {location(cell)})" for cell in layout.floor if cell not in puzzle.boxes]
    init += [
        f"(adjacent {location(cell)} {location(nxt)} {direction})"
        for cell in layout.cells for direction in DIRECTIONS
        if (nxt := layout.neighbour(cell, direction)) is not None
    ]
    goal = [f"(at box{i} {location(cell)})" for i, cell in enumerate(puzzle.goals, start=1)]
    return (
        f"(define (problem {name}) (:domain {domain_name})\n"
        f"  (:objects\n    " + "\n    ".join(objects) + "\n  )\n"
        f"  (:init\n    " + "\n    ".join(init) + "\n  )\n"
        f"  (:goal (and " + " ".join(goal) + "))\n)\n"
    )
