"""The matcher returns the actions the simulator accepts, asked one by one."""

from pathlib import Path

import pytest

from benchmark.evaluation.applicable_actions import PreconditionMatcher, UnsupportedProblem
from benchmark.evaluation.upenv_compat import CompatibleUPEnv

HEADER = """(define (domain d) (:requirements :typing :negative-preconditions :equality :disjunctive-preconditions)
(:types place thing - object box ball - thing)
(:predicates (at ?t - thing ?p - place) (link ?a - place ?b - place) (free ?p - place) (done))
"""
PROBLEM = """(define (problem p) (:domain d)
(:objects p1 p2 p3 - place b1 - box s1 - ball)
(:init (at b1 p1) (at s1 p2) (link p1 p2) (link p2 p3) (free p3))
(:goal (and (at b1 p3))))"""

MOVE = """(:action move :parameters (?t - thing ?a - place ?b - place)
 :precondition (and (at ?t ?a) (link ?a ?b) (free ?b)) :effect (and (at ?t ?b) (not (at ?t ?a)) (not (free ?b))))"""
ACTIONS = {
    "positive": MOVE,
    "subtype": MOVE.replace("?t - thing", "?t - box"),
    "negative": """(:action a :parameters (?t - thing ?a - place ?b - place)
 :precondition (and (at ?t ?a) (not (free ?b)) (not (= ?a ?b))) :effect (and (free ?b) (not (at ?t ?a))))""",
    "no_precondition": "(:action a :parameters (?t - thing ?a - place) :effect (and (at ?t ?a)))",
    "only_inequality": """(:action a :parameters (?a - place ?b - place)
 :precondition (and (not (= ?a ?b))) :effect (and (link ?a ?b) (not (link ?a ?b))))""",
    "repeated_parameter": """(:action a :parameters (?a - place ?t - thing)
 :precondition (and (link ?a ?a) (at ?t ?a)) :effect (and (not (at ?t ?a))))""",
    "no_effect": "(:action a :parameters (?a - place) :precondition (and (free ?a)))",
    "no_parameters": "(:action a :parameters () :precondition (and (not (done))) :effect (and (done)))",
}
STATES = [
    ["(at b1 p1)", "(at s1 p2)", "(link p1 p2)", "(link p2 p3)", "(free p3)"],
    ["(at b1 p3)", "(at s1 p3)", "(link p1 p1)", "(link p3 p3)", "(free p1)", "(free p2)"],
    ["(done)", "(at b1 p2)", "(link p1 p2)", "(link p2 p3)"],
    [],
]


def _env(tmp_path: Path, actions: str) -> CompatibleUPEnv:
    (tmp_path / "d.pddl").write_text(HEADER + actions + ")")
    (tmp_path / "p.pddl").write_text(PROBLEM)
    return CompatibleUPEnv(str(tmp_path / "d.pddl"), str(tmp_path / "p.pddl"))


@pytest.mark.parametrize("name", sorted(ACTIONS))
def test_same_actions_as_the_simulator(name, tmp_path):
    env = _env(tmp_path, ACTIONS[name])
    assert env._matcher is not None
    for state in STATES:
        assert env.applicable_actions(set(state)) == env.applicable_actions_by_enumeration(set(state))


def test_a_predicate_no_action_changes_is_read_from_the_initial_state(tmp_path):
    env = _env(tmp_path, MOVE)
    state = {"(at b1 p1)", "(free p2)"}  # link is missing here, present initially
    assert env.applicable_actions(state) == {"move": {"(move b1 p1 p2)"}}
    assert env.applicable_actions_by_enumeration(state) == {"move": {"(move b1 p1 p2)"}}


def test_an_unsupported_precondition_falls_back_to_the_simulator(tmp_path):
    env = _env(tmp_path, """(:action a :parameters (?a - place)
 :precondition (or (free ?a) (link ?a ?a)) :effect (and (done)))""")
    with pytest.raises(UnsupportedProblem):
        PreconditionMatcher(env.problem)
    assert env._matcher is None
    assert env.applicable_actions(set(STATES[0])) == {"a": {"(a p3)"}}
