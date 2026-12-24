"""Grounding of a ``planning_structs`` Domain on an object set.

``TypedInstance`` and ``RepeatedArgsInstance`` list the same actions and
propositions, in the same order, as enumerating every object tuple and keeping
the well-typed ones. The first grounds tuples of distinct objects (the vendored
vocabulary), the second also tuples that repeat an object.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

from planning_structs.domain import ActionSchema, Predicate
from planning_structs.instance import Action, Instance, Object, Proposition


class OnDemandActors(Mapping):
    """``Proposition -> [Action, ...]`` over the actions naming all its objects.

    Each entry is computed when it is read. Actions keep their grounding order.
    """

    def __init__(self, propositions: Sequence[Proposition], actions: Sequence[Action]) -> None:
        self._propositions = dict.fromkeys(propositions)
        self._actions = actions

    def __getitem__(self, proposition: Proposition) -> List[Action]:
        if proposition not in self._propositions:
            raise KeyError(proposition)
        needed = set(proposition.args)
        return [action for action in self._actions if needed.issubset(action.args)]

    def __iter__(self) -> Iterator[Proposition]:
        return iter(self._propositions)

    def __len__(self) -> int:
        return len(self._propositions)


class TypedInstance(Instance):
    """Vendored Instance that draws each argument from the objects of its type."""

    repeats_objects = False

    def _typed_tuples(self, lifted: Union[ActionSchema, Predicate]) -> Iterator[Tuple[Object, ...]]:
        """Well-typed argument tuples, in the order of ``self.objects``."""
        pools = [
            [obj for obj in self.objects if obj.type.is_child_of(slot)]
            for slot in lifted.types
        ]
        for args in product(*pools):
            if self.repeats_objects or len(set(args)) == len(args):
                yield args

    def _build_actions(self) -> List[Action]:
        return [
            Action(schema, args)
            for schema in self.domain.action_schemas
            for args in self._typed_tuples(schema)
        ]

    def _build_propositions(self) -> List[Proposition]:
        return [
            Proposition(predicate, args)
            for predicate in self.domain.predicates
            for args in self._typed_tuples(predicate)
        ]

    def build_actors(self) -> OnDemandActors:
        return OnDemandActors(self.propositions, self.actions)
