"""Generate S_test (predictive power test states) for evaluating learned models.

Follows the procedure described in the AMLGym paper (Stern et al.):

  1. For each test problem, solve it with a planner using the reference domain.
  2. Execute the plan but interleave random actions with probability p_rnd.
  3. After a random action, replan from the resulting state.
  4. Collect all visited states as S_test.

Steps 1-3 are :func:`src.trace_generation.sources.walk_problem`; this module owns
only the S_test-specific part: repeat until enough trajectories are collected,
treat the short ones as its :class:`TestStatesRule` says, deduplicate states,
and write them in AMLGym's literal format, which is not the eval schema the
trace-generation corpus uses.

The generated states are saved as ``test_states.json``, compatible with AMLGym's
predictive_power / applicability / predicted_effects metric functions. The
parameters that produced it and each problem's walk and state counts are
written beside it as ``test_states_info.json``; a ``test_states.json`` without
that file was generated before the rules existed, under ``plan_only``.

Usage:
    from benchmark.evaluation.test_states_generator import generate_predictive_power_test_states

    test_states_path = generate_predictive_power_test_states(
        domain_ref_path=Path("blocksworld.pddl"),
        test_problem_paths=["problem1.pddl", "problem2.pddl"],
        output_dir=fold_work_dir / "predictive_power_test_states",
        num_trajectories_per_problem=50,
    )
"""

import json
import math
import os
import logging
import random
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Optional

from src.trace_generation.sources import (
    ground_actions_of,
    parse_problem,
    walk_problem,
)
from src.trace_generation.up_bridge import ground_fluents
from src.utils.atomic_json import read_json_or_none, write_json_atomic

logger = logging.getLogger(__name__)

_DEFAULT_TRAJ_LEN_MIN = 5
_DEFAULT_TRAJ_LEN_MAX = 30
_DEFAULT_P_RND = 0.2
_DEFAULT_NUM_TRAJECTORIES_PER_PROBLEM = 50
#: Walks per FOLD, split across its test problems -- upstream AMLGym's
#: ``TRAJ_PER_DOMAIN``. A per-problem rate multiplies with the test-split size;
#: at 500 test problems the old 50-per-problem rate meant 25,000 walks.
_DEFAULT_TRAJECTORIES_PER_FOLD = 100
#: Consecutive same-length rejected walks after which a problem is abandoned.
#: The planner is deterministic on a fixed problem and only ``p_rnd`` of steps
#: are random, so a problem whose walk repeats its length is plan-bound: more
#: attempts cannot lengthen it.
_ABANDON_AFTER_REPEATS = 2
_DEFAULT_MAX_PLANNING_TIME = 120       # seconds
_DEFAULT_MAX_REPLANNING_TIME = 60      # seconds, for the post-random-action check
_DEFAULT_MAX_RANDOM_TRIALS = 3         # re-samples when a random action blocks the goal

TEST_STATES_FILENAME = "test_states.json"
TEST_STATES_INFO_FILENAME = "test_states_info.json"


class TestStatesRule(str, Enum):
    """What happens to a walk that reaches the goal in under ``traj_len_min`` states.

    ``PLAN_ONLY``: the walk is dropped and retried, and a problem whose dropped
    walks repeat their length is abandoned, so a problem with a short plan
    contributes no state.

    ``MIN_DISTINCT``: the walk continues past the goal with random actions until
    it has visited ``traj_len_min`` distinct states; every walk is kept. A
    problem is abandoned only when the planner finds no plan in
    ``_ABANDON_AFTER_REPEATS + 1`` consecutive walks; the states those walks
    visited are kept.
    """

    __test__ = False  # not a pytest class, despite the name

    PLAN_ONLY = "plan_only"
    MIN_DISTINCT = "min_distinct"

    @classmethod
    def parse(cls, value: "Optional[str | TestStatesRule]") -> "TestStatesRule":
        """The rule named by ``value``; ``None`` is the default rule."""
        if value is None:
            return DEFAULT_TEST_STATES_RULE
        try:
            return cls(value)
        except ValueError:
            names = ", ".join(rule.value for rule in cls)
            raise ValueError(f"Unknown test_states_rule {value!r}. Available: {names}.") from None


DEFAULT_TEST_STATES_RULE = TestStatesRule.PLAN_ONLY


@dataclass(frozen=True)
class ProblemStates:
    """One problem's deduplicated test states and the walks they came from."""

    states: List[List[str]]
    walks_attempted: int
    walks_kept: int
    planner_failures: int = 0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _trajectory_states(
    problem: Any,
    ground_actions: dict,
    rng: random.Random,
    p_rnd: float,
    traj_len_max: int,
    max_planning_time: int,
    max_replanning_time: int,
    max_random_trials: int,
    min_distinct_states: int = 0,
    on_no_plan: Optional[Callable[[], None]] = None,
) -> List[Any]:
    """Walk the problem once and return the states it visited, in order.

    Returns an empty list when the walk yields no transition at all.
    """
    steps = list(walk_problem(
        problem,
        ground_actions,
        rng=rng,
        p_rnd=p_rnd,
        max_steps=max(traj_len_max - 1, 0),
        preserve_solvability=True,
        stop_at_goal=True,
        min_distinct_states=min_distinct_states,
        on_no_plan=on_no_plan,
        max_planning_time=max_planning_time,
        max_replanning_time=max_replanning_time,
        max_random_trials=max_random_trials,
    ))
    if not steps:
        return []
    return [steps[0].prev_state] + [step.next_state for step in steps]


def _upstate_to_literals(state: Any, fluents: Sequence[Any]) -> List[str]:
    """Convert a UPState to its true fluents, as '(predicate_name obj1 obj2)'.

    False fluents are omitted; ``CompatibleUPEnv._state_from_literals`` rebuilds
    a state from the positive literals over an all-false base, so absence is how
    falsity is expressed.

    Every fluent is evaluated explicitly, because a UPState may store only its
    difference from an ancestor rather than the whole assignment.
    """
    literals = []
    for fluent_expr in fluents:
        if not state.get_value(fluent_expr).is_true():
            continue
        name = fluent_expr.fluent().name
        objs = [str(o) for o in fluent_expr.args]
        literals.append(f"({name} {' '.join(objs)})" if objs else f"({name})")
    return literals


def _collect_problem_states(
    domain_str: str,
    problem_path_str: str,
    rng: random.Random,
    num_trajectories: int,
    p_rnd: float,
    traj_len_min: int,
    traj_len_max: int,
    max_planning_time: int,
    rule: TestStatesRule = DEFAULT_TEST_STATES_RULE,
) -> ProblemStates:
    """Walk one problem repeatedly, returning its deduplicated visited states."""
    extend = rule is TestStatesRule.MIN_DISTINCT
    ground_acts = ground_actions_of(Path(domain_str), Path(problem_path_str))

    collected_states: List[List[str]] = []
    seen_state_sets = set()

    trajectories_generated = 0
    attempts = 0
    max_attempts = num_trajectories * 3  # allow retries for short trajectories
    last_rejected_length = None
    repeats = 0
    planner_failures: List[int] = []
    consecutive_planner_failures = 0

    while trajectories_generated < num_trajectories and attempts < max_attempts:
        attempts += 1
        # Re-parse the problem each time; planning mutates it.
        problem = parse_problem(Path(domain_str), Path(problem_path_str))
        fluents = ground_fluents(problem)
        try:
            states = _trajectory_states(
                problem, ground_acts, rng, p_rnd, traj_len_max,
                max_planning_time, _DEFAULT_MAX_REPLANNING_TIME,
                _DEFAULT_MAX_RANDOM_TRIALS,
                min_distinct_states=traj_len_min if extend else 0,
                on_no_plan=lambda: planner_failures.append(attempts),
            )
        except Exception as e:
            logger.warning(f"Trajectory generation failed: {e}")
            continue

        planner_failed = bool(planner_failures) and planner_failures[-1] == attempts
        consecutive_planner_failures = consecutive_planner_failures + 1 if planner_failed else 0

        if not extend and len(states) < traj_len_min:
            repeats = repeats + 1 if len(states) == last_rejected_length else 0
            last_rejected_length = len(states)
            if repeats >= _ABANDON_AFTER_REPEATS:
                logger.debug(
                    f"Trajectory length {len(states)} repeated "
                    f"{repeats + 1}x and stays under {traj_len_min}; the walk is "
                    f"plan-bound, abandoning this problem."
                )
                break
            logger.debug(
                f"Trajectory too short ({len(states)} < {traj_len_min}), retrying."
            )
            continue

        last_rejected_length = None
        repeats = 0
        trajectories_generated += 1

        for state in states:
            literals = _upstate_to_literals(state, fluents)
            key = frozenset(literals)
            if key not in seen_state_sets:
                seen_state_sets.add(key)
                collected_states.append(literals)

        if extend and consecutive_planner_failures > _ABANDON_AFTER_REPEATS:
            logger.warning(
                f"The planner found no plan in {consecutive_planner_failures} "
                f"consecutive walks; abandoning this problem with the states so far."
            )
            break

    return ProblemStates(collected_states, attempts, trajectories_generated,
                         planner_failures=len(planner_failures))


def _generation_info(
    rule: TestStatesRule,
    seed: int,
    num_trajectories_per_problem: int,
    p_rnd: float,
    traj_len_min: int,
    traj_len_max: int,
    max_planning_time: int,
    per_problem: Dict[str, ProblemStates],
) -> Dict[str, Any]:
    """The content of ``test_states_info.json``."""
    return {
        "rule": rule.value,
        "seed": seed,
        "num_trajectories_per_problem": num_trajectories_per_problem,
        "p_rnd": p_rnd,
        "traj_len_min": traj_len_min,
        "traj_len_max": traj_len_max,
        "max_planning_time": max_planning_time,
        "problems": {
            name: {
                "states": len(result.states),
                "walks_attempted": result.walks_attempted,
                "walks_kept": result.walks_kept,
                "planner_failures": result.planner_failures,
            }
            for name, result in per_problem.items()
        },
    }


def load_test_states_info(test_states_path: Path) -> Optional[Dict[str, Any]]:
    """The generation record beside a ``test_states.json``, or ``None`` when it has none."""
    return read_json_or_none(Path(test_states_path).with_name(TEST_STATES_INFO_FILENAME))


def recorded_rule(test_states_path: Path) -> TestStatesRule:
    """The rule that produced a ``test_states.json``; one without a record is ``PLAN_ONLY``."""
    info = load_test_states_info(test_states_path)
    return TestStatesRule(info["rule"]) if info else TestStatesRule.PLAN_ONLY


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_predictive_power_test_states(
    domain_ref_path: Path,
    test_problem_paths: List[str],
    output_dir: Path,
    num_trajectories_per_problem: Optional[int] = None,
    trajectories_per_fold: int = _DEFAULT_TRAJECTORIES_PER_FOLD,
    p_rnd: float = _DEFAULT_P_RND,
    traj_len_min: int = _DEFAULT_TRAJ_LEN_MIN,
    traj_len_max: int = _DEFAULT_TRAJ_LEN_MAX,
    max_planning_time: int = _DEFAULT_MAX_PLANNING_TIME,
    seed: int = 42,
    rule: "Optional[str | TestStatesRule]" = None,
) -> Path:
    """
    Generate predictive power test states (S_test) for a set of test problems.

    For each test problem, generates multiple trajectories using the reference
    domain and a planner with random action interleaving. All visited states
    are collected as S_test.

    Args:
        domain_ref_path: Path to the reference (ground truth) domain PDDL file.
        test_problem_paths: List of paths to PDDL test problem files.
        output_dir: Directory to save the generated test_states.json.
        num_trajectories_per_problem: Walks per test problem. ``None`` (the
            default) derives it from ``trajectories_per_fold``; pass an int to
            pin the per-problem rate instead.
        trajectories_per_fold: Walk budget for the whole fold, split evenly
            across its test problems. Ignored when
            ``num_trajectories_per_problem`` is given.
        p_rnd: Probability of executing a random action instead of the planned one.
        traj_len_min: Minimum trajectory length, in states. What a shorter
            walk becomes is the ``rule``'s decision.
        traj_len_max: Maximum trajectory length.
        max_planning_time: Planner timeout in seconds.
        seed: Random seed for reproducibility.
        rule: A :class:`TestStatesRule` or its value; ``None`` is
            ``DEFAULT_TEST_STATES_RULE`` (``plan_only``, the rule of the files
            written before the rules existed). An existing file generated
            under another rule raises ``ValueError``.

    Returns:
        Path to the generated test_states.json file.
    """
    rule = TestStatesRule.parse(rule)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / TEST_STATES_FILENAME

    # Skip if already generated
    if output_path.exists():
        existing = recorded_rule(output_path)
        if existing is not rule:
            raise ValueError(
                f"S_test at {output_path} was generated under rule "
                f"'{existing.value}', not the requested '{rule.value}'. Request "
                f"'{existing.value}', or write the '{rule.value}' states to "
                f"another experiment directory."
            )
        logger.info(f"S_test already exists at {output_path}, skipping generation.")
        return output_path

    if num_trajectories_per_problem is None:
        num_trajectories_per_problem = max(
            1, math.ceil(trajectories_per_fold / max(1, len(test_problem_paths)))
        )
        logger.info(
            f"S_test budget: {trajectories_per_fold} walks over "
            f"{len(test_problem_paths)} problems -> "
            f"{num_trajectories_per_problem} per problem"
        )

    rng = random.Random(seed)
    domain_str = str(domain_ref_path)

    # Collect states per problem: {problem_filename: [state_literals_list, ...]}
    all_test_states: Dict[str, List[List[str]]] = {}
    per_problem: Dict[str, ProblemStates] = {}

    for problem_path in test_problem_paths:
        problem_filename = Path(problem_path).name
        logger.info(f"Generating S_test for {problem_filename}...")

        result = _collect_problem_states(
            domain_str, str(problem_path), rng,
            num_trajectories_per_problem, p_rnd,
            traj_len_min, traj_len_max, max_planning_time, rule=rule,
        )

        all_test_states[problem_filename] = result.states
        per_problem[problem_filename] = result
        log = logger.info if result.states else logger.warning
        log(
            f"  {problem_filename}: {len(result.states)} unique states "
            f"from {result.walks_kept} of {result.walks_attempted} walks "
            f"(rule {rule.value})"
        )

    write_json_atomic(
        output_dir / TEST_STATES_INFO_FILENAME,
        _generation_info(rule, seed, num_trajectories_per_problem, p_rnd,
                         traj_len_min, traj_len_max, max_planning_time, per_problem),
    )

    # Written via a temp file and renamed: the cache guard above is a
    # check-then-write, and this dir is now shared by every training size of the
    # fold, so a reader must never observe a half-written file.
    tmp_path = output_path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp_path, "w") as f:
        json.dump(all_test_states, f, indent=2)
    os.replace(tmp_path, output_path)

    total_states = sum(len(v) for v in all_test_states.values())
    logger.info(f"S_test saved to {output_path} ({total_states} total states)")
    print(
        f"  [S_TEST] Generated {total_states} unique test states "
        f"from {len(test_problem_paths)} problems (rule {rule.value}) → {output_path.name}"
    )
    empty = [name for name, states in all_test_states.items() if not states]
    if empty:
        print(f"  [S_TEST] WARNING: no test states for {', '.join(empty)}")

    return output_path


def load_test_states(test_states_path: Path) -> Dict[str, List[List[str]]]:
    """
    Load previously generated test states from JSON.

    Args:
        test_states_path: Path to test_states.json.

    Returns:
        Dict mapping problem filename → list of states,
        where each state is a list of string literals.
    """
    with open(test_states_path, "r") as f:
        return json.load(f)
