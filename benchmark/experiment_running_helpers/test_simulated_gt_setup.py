"""Tests for the GT setup of a simulated run: which endpoint states stay clean.

    python -m pytest benchmark/experiment_running_helpers/test_simulated_gt_setup.py
"""

from pathlib import Path
from typing import Dict, List

import pytest
from pddl_plus_parser.lisp_parsers import DomainParser
from pddl_plus_parser.models import State

from benchmark.algorithm_adapters.lamanna.realised_rates import _states, state_flips
from benchmark.experiment_running_helpers.data_source import SimulatedDataSource
from benchmark.experiment_running_helpers.simulated_data_utils import (
    load_gt_observation,
    prepare_simulated_observations,
)
from src.observation_degradation.masking import MaskingType
from src.observation_degradation.noising import NoisingType
from src.utils.gt_setup import GtSetup
from src.utils.masking import load_masked_observation

BLOCKS_DOMAIN = Path(__file__).resolve().parents[2] / "src" / "domains" / "blocks" / "blocks.pddl"
PROBLEM = "problem7"
LAST_STATE = 4

_PROBLEM_PDDL = """
(define (problem problem7) (:domain blocks)
  (:objects a - block b - block c - block)
  (:init (ontable a) (ontable b) (ontable c) (clear a) (clear b) (clear c) (handempty))
  (:goal (and (on c a) (on a b)))
)
"""

_GT_TRAJECTORY = "\n".join([
    "(",
    "(:init (clear a) (clear b) (clear c) (handempty) (ontable a) (ontable b) (ontable c))",
    "(operator: (pick_up a))",
    "(:state (clear b) (clear c) (holding a) (ontable b) (ontable c))",
    "(operator: (stack a b))",
    "(:state (clear a) (clear c) (handempty) (on a b) (ontable b) (ontable c))",
    "(operator: (pick_up c))",
    "(:state (clear a) (holding c) (on a b) (ontable b))",
    "(operator: (stack c a))",
    "(:state (clear c) (handempty) (on a b) (on c a) (ontable b))",
    ")",
])


@pytest.fixture
def corpus(tmp_path: Path) -> Dict[str, Path]:
    """A one-problem corpus: symbolic pool folder and GT trajectory."""
    problem_dir = tmp_path / "training" / "trajectories" / PROBLEM
    gt_dir = tmp_path / "gt_trajectories" / PROBLEM
    problem_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    (problem_dir / f"{PROBLEM}.pddl").write_text(_PROBLEM_PDDL)
    gt = gt_dir / f"{PROBLEM}.trajectory"
    gt.write_text(_GT_TRAJECTORY)
    return {"problem_dir": problem_dir, "problem": problem_dir / f"{PROBLEM}.pddl", "gt": gt}


def gt_states(corpus: Dict[str, Path]) -> List[State]:
    domain = DomainParser(BLOCKS_DOMAIN, partial_parsing=True).parse_domain()
    return _states(load_gt_observation(corpus["gt"], domain, corpus["problem"]))


def degraded_states(corpus: Dict[str, Path], gt_setup: GtSetup, seed: int = 42):
    observations, gt_indices = prepare_simulated_observations(
        domain_path=BLOCKS_DOMAIN,
        gt_trajectory_paths=[corpus["gt"]],
        masking_strategy=MaskingType.PERCENTAGE,
        masking_p=0.2,
        noising_strategy=NoisingType.PERCENTAGE,
        noising_p=0.3,
        seed=seed,
        problem_paths=[corpus["problem"]],
        gt_setup=gt_setup,
    )
    return _states(observations[0]), gt_indices


def corrupted_state_indices(observed: List[State], truth: List[State]) -> set:
    """Indices of the states holding a masked or flipped atom."""
    corrupted = set()
    for index, (observed_state, truth_state) in enumerate(zip(observed, truth)):
        _atoms, masked, flipped = state_flips(observed_state, truth_state)
        if masked or flipped:
            corrupted.add(index)
    return corrupted


class TestCleanStatesFollowTheSetup:
    def test_init_setup_corrupts_the_final_state(self, corpus):
        observed, gt_indices = degraded_states(corpus, GtSetup.INIT)
        corrupted = corrupted_state_indices(observed, gt_states(corpus))
        assert 0 not in corrupted
        assert LAST_STATE in corrupted
        assert gt_indices == {0: {0}}

    def test_init_final_setup_leaves_both_endpoints_clean(self, corpus):
        observed, gt_indices = degraded_states(corpus, GtSetup.INIT_FINAL)
        corrupted = corrupted_state_indices(observed, gt_states(corpus))
        assert corrupted and corrupted <= {1, 2, 3}
        assert gt_indices == {0: {0, LAST_STATE}}

    def test_the_default_setup_is_init(self, corpus):
        default, default_indices = prepare_simulated_observations(
            domain_path=BLOCKS_DOMAIN, gt_trajectory_paths=[corpus["gt"]],
            masking_p=0.2, noising_p=0.3, seed=42, problem_paths=[corpus["problem"]],
        )
        explicit, explicit_indices = degraded_states(corpus, GtSetup.INIT)
        truth = gt_states(corpus)
        assert default_indices == explicit_indices
        assert [state_flips(s, t) for s, t in zip(_states(default[0]), truth)] == [
            state_flips(s, t) for s, t in zip(explicit, truth)
        ]

    def test_interior_states_do_not_depend_on_the_setup(self, corpus):
        """The final state is drawn last, so the setup changes no earlier state."""
        truth = gt_states(corpus)
        init, _ = degraded_states(corpus, GtSetup.INIT)
        init_final, _ = degraded_states(corpus, GtSetup.INIT_FINAL)
        for index in (1, 2, 3):
            assert state_flips(init[index], truth[index]) == state_flips(
                init_final[index], truth[index]
            )


class TestSimulatedDataSource:
    def source(self, corpus, gt_setup: GtSetup) -> SimulatedDataSource:
        source = SimulatedDataSource(
            gt_trajectory_paths=[corpus["gt"]], masking_p=0.2, noising_p=0.3,
            seed=42, gt_setup=gt_setup,
        )
        source.setup([corpus["problem_dir"]], BLOCKS_DOMAIN, [0], "after_gt_only")
        return source

    def test_prepared_files_and_gt_indices_carry_the_setup(self, corpus, tmp_path):
        source = self.source(corpus, GtSetup.INIT_FINAL)
        prepared, observations, gt_indices = source.prepare(
            [corpus["problem_dir"]], 1, 0, 0, tmp_path / "cell")
        trajectory, masking, problem, tuple_indices = prepared[0]
        assert tuple_indices == {0, LAST_STATE}
        assert gt_indices == {0: {0, LAST_STATE}}
        domain = DomainParser(BLOCKS_DOMAIN, partial_parsing=True).parse_domain()
        on_disk = _states(load_masked_observation(trajectory, masking, domain, problem))
        corrupted = corrupted_state_indices(on_disk, gt_states(corpus))
        assert corrupted and corrupted <= {1, 2, 3}

    def test_default_setup_keeps_only_the_initial_state(self, corpus, tmp_path):
        source = SimulatedDataSource(
            gt_trajectory_paths=[corpus["gt"]], masking_p=0.2, noising_p=0.3, seed=42)
        source.setup([corpus["problem_dir"]], BLOCKS_DOMAIN, [0], "after_gt_only")
        prepared, _observations, gt_indices = source.prepare(
            [corpus["problem_dir"]], 1, 0, 0, tmp_path / "cell")
        assert source.gt_setup is GtSetup.INIT
        assert prepared[0][3] == {0}
        assert gt_indices == {0: {0}}

    def test_gt_lookup_names_the_corpus_gt(self, corpus):
        source = self.source(corpus, GtSetup.INIT_FINAL)
        assert source.gt_lookup == {PROBLEM: corpus["gt"]}
        assert source.gt_root == corpus["gt"].parent.parent

    @pytest.mark.parametrize("setup", [GtSetup.NONE, GtSetup.FINAL])
    def test_a_setup_without_the_initial_state_is_refused(self, corpus, setup):
        with pytest.raises(ValueError, match="initial state"):
            SimulatedDataSource(gt_trajectory_paths=[corpus["gt"]], gt_setup=setup)
