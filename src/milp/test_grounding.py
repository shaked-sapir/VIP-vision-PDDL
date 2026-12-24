"""The typed grounding lists exactly what enumerate-and-filter lists, in the same order."""

from itertools import permutations, product
from pathlib import Path

import pytest
from pddl_plus_parser.lisp_parsers import DomainParser, ProblemParser

from src.milp.converter import (
    InstancePool,
    RepeatedArgsInstance,
    build_ps_domain,
    build_ps_instance_from_objects,
)
from src.milp.grounding import TypedInstance
from planning_structs.domain import Domain as PSDomain
from planning_structs.instance import Action, Instance, Proposition

DOMAINS = Path(__file__).resolve().parents[1] / "domains"
DOMAIN_FILES = {
    "blocks": "blocks/blocks.pddl",
    "depot": "depot/depot.pddl",
    "gripper": "gripper/gripper.pddl",
    "hanoi": "hanoi/hanoi.pddl",
    "n_puzzle": "n_puzzle/n_puzzle.pddl",
}


class FilteredRepeats(Instance):
    """Enumerates every object tuple, repeats included, and keeps the well-typed ones."""

    def _build_actions(self):
        return [Action(s, t) for s in self.domain.action_schemas
                for t in product(self.objects, repeat=s.arity) if self._type_match(t, s)]

    def _build_propositions(self):
        return [Proposition(p, t) for p in self.domain.predicates
                for t in product(self.objects, repeat=p.arity) if self._type_match(t, p)]


def _load(name: str):
    domain = DomainParser(DOMAINS / DOMAIN_FILES[name], partial_parsing=True).parse_domain()
    problem_file = sorted((DOMAINS / name / "problems").rglob("*.pddl"))[0]
    problem = ProblemParser(problem_path=problem_file, domain=domain).parse_problem()
    return domain, problem


def _assert_same(reference: Instance, typed: Instance) -> None:
    assert typed.actions == reference.actions
    assert typed.propositions == reference.propositions
    assert typed.prop_index == reference.prop_index
    assert list(typed.actors) == list(reference.actors)
    for proposition, actions in reference.actors.items():
        assert typed.actors[proposition] == actions


@pytest.mark.parametrize("name", sorted(DOMAIN_FILES))
@pytest.mark.parametrize("reference_cls,typed_cls", [
    (Instance, TypedInstance), (FilteredRepeats, RepeatedArgsInstance)])
def test_same_grounding_on_the_repo_domains(name, reference_cls, typed_cls):
    domain, problem = _load(name)
    ps_domain = build_ps_domain(domain)
    objects = [(n, str(o.type)) for n, o in problem.objects.items()]
    # a prefix of each type keeps the reference enumeration small
    kept, seen = [], {}
    for obj, type_name in objects:
        seen[type_name] = seen.get(type_name, 0) + 1
        if seen[type_name] <= 3:
            kept.append((obj, type_name))
    _assert_same(reference_cls(ps_domain, kept), typed_cls(ps_domain, kept))


@pytest.mark.parametrize("reference_cls,typed_cls", [
    (Instance, TypedInstance), (FilteredRepeats, RepeatedArgsInstance)])
def test_same_grounding_with_subtypes_and_mixed_object_order(reference_cls, typed_cls):
    ps_domain = PSDomain(
        [("container", "object"), ("shot", "container"), ("shaker", "container"), ("hand", "object")],
        [("clean", ["container"]), ("holding", ["hand", "container"]), ("ready", []), ("near", ["object", "object"])],
        [("pour", ["container", "shaker", "hand"]), ("wait", [])],
    )
    objects = [("s1", "shot"), ("h1", "hand"), ("k1", "shaker"), ("s2", "shot"), ("h2", "hand"), ("k2", "shaker")]
    _assert_same(reference_cls(ps_domain, objects), typed_cls(ps_domain, objects))


def test_the_pool_shares_an_instance_only_between_equal_object_lists():
    domain, problem = _load("depot")
    ps_domain = build_ps_domain(domain)
    pool = InstancePool(ps_domain, domain, include_repeated_args=True)
    objects = dict(problem.objects)
    first = pool.from_objects(objects)
    assert pool.from_objects(dict(objects)) is first

    fewer = dict(list(objects.items())[:-1])
    reordered = dict(reversed(list(objects.items())))
    some_name = next(iter(objects))
    retyped = {some_name: "object"}
    others = [pool.from_objects(fewer), pool.from_objects(reordered), pool.from_objects(objects, retyped)]
    assert len({id(i) for i in [first, *others]}) == 4 == len(pool)

    direct = build_ps_instance_from_objects(ps_domain, domain, reordered, include_repeated_args=True)
    assert others[1].propositions == direct.propositions
