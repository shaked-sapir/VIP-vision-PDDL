"""Tests for the S_test budget, its two rules and the generation record.

    python -m pytest benchmark/evaluation/test_test_states_generator.py
"""

import json
import logging
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from benchmark.evaluation import test_states_generator as gen
from benchmark.evaluation.test_states_generator import TestStatesRule

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLOCKS_DOMAIN = PROJECT_ROOT / "src" / "domains" / "blocks" / "blocks.pddl"
# Four blocks on the table, goal (holding a): a one-step plan, two states.
ONE_STEP_PROBLEM = PROJECT_ROOT / "src" / "domains" / "blocks" / "problems" / "problem1" / "problem1.pddl"


class TestPerFoldBudget(unittest.TestCase):
    """The walk budget belongs to the fold, not to each problem."""

    def _run(self, n_problems: int, **kwargs) -> int:
        """Generate over ``n_problems`` fakes; return the per-problem quota used."""
        seen = {}

        def fake_collect(domain_str, problem_path, rng, num_trajectories, *a, **kw):
            seen["quota"] = num_trajectories
            return gen.ProblemStates([["(p)"]], num_trajectories, num_trajectories)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(gen, "_collect_problem_states", fake_collect):
            gen.generate_predictive_power_test_states(
                domain_ref_path=Path("d.pddl"),
                test_problem_paths=[f"p{i}.pddl" for i in range(n_problems)],
                output_dir=Path(tmp), **kwargs,
            )
        return seen["quota"]

    def test_budget_is_split_across_the_folds_problems(self):
        self.assertEqual(self._run(500), math.ceil(gen._DEFAULT_TRAJECTORIES_PER_FOLD / 500))
        self.assertEqual(self._run(10), math.ceil(gen._DEFAULT_TRAJECTORIES_PER_FOLD / 10))

    def test_every_problem_gets_at_least_one_walk(self):
        """A test split larger than the budget must still cover every problem."""
        self.assertEqual(self._run(5000), 1)

    def test_an_explicit_rate_overrides_the_budget(self):
        self.assertEqual(self._run(500, num_trajectories_per_problem=7), 7)


def _collect(lengths, rule: TestStatesRule, no_plan_walks=()):
    """Run _collect_problem_states against a walker yielding ``lengths``.

    ``no_plan_walks`` are the walk indices (or ``"all"``) in which the planner
    reports no plan. Returns ``(result, walker call kwargs)``.
    """
    calls = []

    def fake_walk(*a, **kw):
        i = len(calls)
        calls.append(kw)
        if no_plan_walks == "all" or i in no_plan_walks:
            kw["on_no_plan"]()
        length = lengths[min(i, len(lengths) - 1)]
        return [[f"(s{i}_{k})"] for k in range(length)]

    with mock.patch.object(gen, "_trajectory_states", fake_walk), \
            mock.patch.object(gen, "ground_actions_of", lambda *a: {}), \
            mock.patch.object(gen, "parse_problem", lambda *a: object()), \
            mock.patch.object(gen, "ground_fluents", lambda p: []), \
            mock.patch.object(gen, "_upstate_to_literals", lambda s, f: s):
        result = gen._collect_problem_states(
            "d.pddl", "p.pddl", random.Random(0),
            num_trajectories=34, p_rnd=0.2, traj_len_min=5,
            traj_len_max=30, max_planning_time=1, rule=rule,
        )
    return result, calls


class TestPlanOnlyRule(unittest.TestCase):
    """The rule of the files written before rules existed."""

    def test_a_repeating_short_walk_is_abandoned(self):
        """Three identical 2-state walks, not 34*3 of them, and no state kept."""
        result, calls = _collect([2], TestStatesRule.PLAN_ONLY)
        self.assertLessEqual(len(calls), gen._ABANDON_AFTER_REPEATS + 1)
        self.assertEqual(result.states, [])
        self.assertEqual(result.walks_kept, 0)

    def test_varying_short_walks_still_retry(self):
        """Different lengths mean the randomness is doing something; keep going."""
        _, calls = _collect([2, 3, 4, 2, 3, 4], TestStatesRule.PLAN_ONLY)
        self.assertGreater(len(calls), gen._ABANDON_AFTER_REPEATS + 1)

    def test_a_long_walk_is_accepted_without_retrying(self):
        result, calls = _collect([9], TestStatesRule.PLAN_ONLY)
        self.assertEqual(len(calls), 34)
        self.assertEqual(result.walks_kept, 34)

    def test_the_walk_is_not_asked_to_continue_past_the_goal(self):
        _, calls = _collect([9], TestStatesRule.PLAN_ONLY)
        self.assertEqual({kw["min_distinct_states"] for kw in calls}, {0})


class TestMinDistinctRule(unittest.TestCase):
    """Every walk is kept and asked to reach traj_len_min distinct states."""

    def test_the_walk_is_asked_for_traj_len_min_distinct_states(self):
        _, calls = _collect([9], TestStatesRule.MIN_DISTINCT)
        self.assertEqual({kw["min_distinct_states"] for kw in calls}, {5})

    def test_a_walk_that_stays_short_is_kept(self):
        """A dead end can still end a walk early; its states count."""
        result, calls = _collect([2], TestStatesRule.MIN_DISTINCT)
        self.assertEqual(len(calls), 34)
        self.assertEqual(result.walks_kept, 34)
        self.assertEqual(len(result.states), 34 * 2)

    def test_it_is_not_the_default(self):
        """A config or launcher that names no rule keeps the previous behaviour."""
        self.assertIs(gen.DEFAULT_TEST_STATES_RULE, TestStatesRule.PLAN_ONLY)
        self.assertIs(TestStatesRule.parse(None), TestStatesRule.PLAN_ONLY)

    def test_a_problem_the_planner_never_solves_is_abandoned_with_its_states(self):
        """Three planner calls, not one per walk; the random-walk states are kept."""
        result, calls = _collect([5], TestStatesRule.MIN_DISTINCT, no_plan_walks="all")
        self.assertEqual(len(calls), gen._ABANDON_AFTER_REPEATS + 1)
        self.assertEqual(result.planner_failures, gen._ABANDON_AFTER_REPEATS + 1)
        self.assertEqual(len(result.states), 5 * (gen._ABANDON_AFTER_REPEATS + 1))

    def test_scattered_planner_failures_do_not_abandon(self):
        result, calls = _collect([5], TestStatesRule.MIN_DISTINCT, no_plan_walks=(0, 1, 3, 4, 6))
        self.assertEqual(len(calls), 34)
        self.assertEqual(result.planner_failures, 5)


class TestRuleParsing(unittest.TestCase):
    def test_a_value_or_a_member_is_accepted(self):
        self.assertIs(TestStatesRule.parse("plan_only"), TestStatesRule.PLAN_ONLY)
        self.assertIs(TestStatesRule.parse(TestStatesRule.PLAN_ONLY), TestStatesRule.PLAN_ONLY)

    def test_an_unknown_rule_is_refused(self):
        with self.assertRaisesRegex(ValueError, "min_distinct"):
            TestStatesRule.parse("keep_short")


def _generate(tmp_path: Path, states_by_problem, **kwargs) -> Path:
    """Generate with a fake collector returning ``states_by_problem[problem name]``."""
    def fake_collect(domain_str, problem_path, rng, num_trajectories, *a, **kw):
        states = states_by_problem[Path(problem_path).name]
        return gen.ProblemStates(states, walks_attempted=3, walks_kept=len(states))

    with mock.patch.object(gen, "_collect_problem_states", fake_collect):
        return gen.generate_predictive_power_test_states(
            domain_ref_path=Path("d.pddl"), test_problem_paths=list(states_by_problem),
            output_dir=tmp_path, **kwargs,
        )


class TestGenerationRecord:
    STATES = {"p0.pddl": [["(on a b)", "(clear a)"], ["(handempty)"]], "p1.pddl": []}

    def test_the_states_file_keeps_the_amlgym_literal_format(self, tmp_path: Path):
        path = _generate(tmp_path, self.STATES)
        assert path.name == "test_states.json"
        assert json.loads(path.read_text()) == self.STATES
        assert gen.load_test_states(path) == self.STATES

    def test_the_record_names_the_rule_the_parameters_and_each_problems_counts(self, tmp_path: Path):
        path = _generate(tmp_path, self.STATES, rule="plan_only", seed=45, traj_len_min=4)
        info = gen.load_test_states_info(path)
        assert info["rule"] == "plan_only"
        assert (info["seed"], info["traj_len_min"], info["traj_len_max"], info["p_rnd"]) == (45, 4, 30, 0.2)
        assert info["num_trajectories_per_problem"] == 50
        assert info["problems"]["p0.pddl"] == {"states": 2, "walks_attempted": 3, "walks_kept": 2,
                                               "planner_failures": 0}
        assert info["problems"]["p1.pddl"]["states"] == 0

    def test_the_default_rule_is_recorded_when_none_is_named(self, tmp_path: Path):
        assert gen.recorded_rule(_generate(tmp_path, self.STATES)) is TestStatesRule.PLAN_ONLY

    def test_the_record_counts_planner_failures(self, tmp_path: Path):
        info = gen.load_test_states_info(_generate(tmp_path, self.STATES))
        assert info["problems"]["p0.pddl"]["planner_failures"] == 0

    def test_a_states_file_without_a_record_is_plan_only(self, tmp_path: Path):
        path = tmp_path / "test_states.json"
        path.write_text(json.dumps(self.STATES))
        assert gen.load_test_states_info(path) is None
        assert gen.recorded_rule(path) is TestStatesRule.PLAN_ONLY

    def test_an_existing_file_under_another_rule_is_refused(self, tmp_path: Path):
        path = tmp_path / "test_states.json"
        path.write_text(json.dumps(self.STATES))
        with pytest.raises(ValueError, match="plan_only.*min_distinct"):
            _generate(tmp_path, {"p0.pddl": [["(other)"]]}, rule="min_distinct")
        assert json.loads(path.read_text()) == self.STATES
        assert gen.load_test_states_info(path) is None

    def test_an_existing_file_without_a_record_is_reused_under_the_default(self, tmp_path: Path):
        path = tmp_path / "test_states.json"
        path.write_text(json.dumps(self.STATES))
        assert json.loads(_generate(tmp_path, {"p0.pddl": [["(other)"]]}).read_text()) == self.STATES

    def test_an_existing_file_under_the_same_rule_is_reused_silently(self, tmp_path: Path, caplog):
        _generate(tmp_path, self.STATES, rule="min_distinct")
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=gen.logger.name):
            _generate(tmp_path, self.STATES, rule="min_distinct")
        assert caplog.text == ""


class TestOnAOneStepProblem:
    """The real planner on a problem whose plan has two states."""

    def _generate(self, tmp_path: Path, rule: str) -> dict:
        path = gen.generate_predictive_power_test_states(
            domain_ref_path=BLOCKS_DOMAIN, test_problem_paths=[str(ONE_STEP_PROBLEM)],
            output_dir=tmp_path / rule, num_trajectories_per_problem=4, seed=42, rule=rule,
        )
        return json.loads(path.read_text())

    def test_plan_only_yields_no_state(self, tmp_path: Path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert self._generate(tmp_path, "plan_only") == {"problem1.pddl": []}

    def test_min_distinct_yields_states_in_the_literal_format(self, tmp_path: Path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        states = self._generate(tmp_path, "min_distinct")["problem1.pddl"]
        assert len(states) >= 5
        assert len({frozenset(s) for s in states}) == len(states)
        initial = {"(clear a)", "(clear b)", "(clear c)", "(clear d)", "(ontable a)",
                   "(ontable b)", "(ontable c)", "(ontable d)", "(handempty)"}
        assert initial in [set(s) for s in states]
        assert all(lit.startswith("(") and lit.endswith(")") for s in states for lit in s)
