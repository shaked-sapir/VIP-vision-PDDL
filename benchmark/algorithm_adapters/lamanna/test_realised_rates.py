"""Realised corruption rates are measured, not read off the config.

    python -m pytest benchmark/algorithm_adapters/lamanna/test_realised_rates.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.algorithm_adapters.lamanna.realised_rates import (
    gt_trajectory_lookup,
    realised_corruption,
    realised_rates,
)

ROOT = Path(__file__).resolve().parents[3]
BLOCKS_DOMAIN = ROOT / "src" / "domains" / "blocks" / "blocks.pddl"

PROBLEM = """(define (problem tiny) (:domain blocks)
  (:objects a - block b - block)
  (:init (clear a) (clear b) (ontable a) (ontable b) (handempty))
  (:goal (and (holding a))))
"""

GT = """(
(:init (clear a) (clear b) (ontable a) (ontable b) (handempty))
(operator: (pick_up a))
(:state (clear b) (ontable b) (holding a))
(operator: (stack a b))
(:state (clear a) (ontable b) (on a b) (handempty))
)
"""

# State 1: (holding a) flipped to false, (clear a) flipped to true.
# State 2: (clear b) hidden (its GT sign is negative there).
DEGRADED = """(
(:init (clear a) (clear b) (ontable a) (ontable b) (handempty))
(operator: (pick_up a))
(:state (clear b) (clear a) (ontable b))
(operator: (stack a b))
(:state (clear a) (ontable b) (on a b) (handempty))
)
"""
# The typed spelling ``save_masking_info`` writes.
MASKING_INFO = "\n\n(not (clear b - block))\n"

# Frame 0: (clear a) flipped to false. State 1: (holding a) flipped to false,
# (clear a) flipped to true. State 2: (holding a) flipped to true (GT: false),
# (clear b) hidden. So (clear a) is flipped in frames 0 and 1 and (holding a)
# in frames 1 and 2: of the three flips with a next frame, two persist.
PERSISTING = """(
(:init (clear b) (ontable a) (ontable b) (handempty))
(operator: (pick_up a))
(:state (clear b) (clear a) (ontable b))
(operator: (stack a b))
(:state (clear a) (ontable b) (on a b) (handempty) (holding a))
)
"""

N_ATOMS = 11
N_STATES = 3


@pytest.fixture
def layout(tmp_path):
    data_dir = tmp_path / "corpus"
    problem_dir = data_dir / "training" / "trajectories" / "problem7"
    problem_dir.mkdir(parents=True)
    (problem_dir / "problem7.pddl").write_text(PROBLEM)
    gt_dir = data_dir / "gt_trajectories" / "problem7"
    gt_dir.mkdir(parents=True)
    (gt_dir / "problem7.trajectory").write_text(GT)
    cell = tmp_path / "cell" / "original_observations"
    cell.mkdir(parents=True)
    (cell / "original_observation_problem7.trajectory").write_text(DEGRADED)
    (cell / "original_observation_problem7.masking_info").write_text(MASKING_INFO)
    prepared = [(
        cell / "original_observation_problem7.trajectory",
        cell / "original_observation_problem7.masking_info",
        problem_dir / "problem7.pddl",
        {0},
    )]
    return data_dir, prepared


def test_lookup_maps_problem_names_to_gt_files(layout):
    data_dir, _ = layout
    lookup = gt_trajectory_lookup(data_dir)
    assert set(lookup) == {"problem7"}
    assert lookup["problem7"].name == "problem7.trajectory"


def test_counts_hidden_and_flipped_atoms_against_gt(layout):
    data_dir, prepared = layout
    rates = realised_rates(prepared, BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir))
    assert rates.n_states == N_STATES
    assert rates.n_atoms == N_STATES * N_ATOMS
    assert rates.n_masked == 1
    assert rates.n_flipped == 2
    assert rates.mask_rate == pytest.approx(1 / 33)
    assert rates.noise_rate == pytest.approx(2 / 32)


def test_a_masked_atom_is_not_a_flip_even_when_its_sign_disagrees(layout):
    """The masked (clear b) is absent from the degraded state 2 text, so a
    positives-only reading would call it false; its recorded GT sign is what
    counts, and a hidden atom is hidden, not wrong."""
    data_dir, prepared = layout
    rates = realised_rates(prepared, BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir))
    assert rates.n_flipped == 2  # the two in state 1 only


def test_a_clean_fold_measures_zero(layout):
    data_dir, prepared = layout
    traj, masking, problem, gt = prepared[0]
    traj.write_text(GT)
    masking.write_text("\n\n\n")
    rates = realised_rates([(traj, masking, problem, gt)], BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir))
    assert (rates.n_masked, rates.n_flipped) == (0, 0)
    assert rates.mask_rate == 0.0
    assert rates.noise_rate == 0.0


def test_a_missing_gt_entry_is_an_error(layout):
    _, prepared = layout
    with pytest.raises(KeyError):
        realised_rates(prepared, BLOCKS_DOMAIN, {})


def test_as_dict_carries_counts_and_rates(layout):
    data_dir, prepared = layout
    payload = realised_rates(prepared, BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir)).as_dict()
    assert set(payload) == {"n_states", "n_atoms", "n_masked", "n_flipped", "mask_rate", "noise_rate"}


class TestRealisedCorruption:
    def test_the_totals_are_what_realised_rates_returns(self, layout):
        data_dir, prepared = layout
        lookup = gt_trajectory_lookup(data_dir)
        corruption = realised_corruption(prepared, BLOCKS_DOMAIN, lookup)
        assert corruption.total == realised_rates(prepared, BLOCKS_DOMAIN, lookup)

    def test_frame0_is_split_from_the_later_frames(self, layout):
        data_dir, prepared = layout
        corruption = realised_corruption(prepared, BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir))
        assert (corruption.frame0.n_states, corruption.later_frames.n_states) == (1, 2)
        assert corruption.frame0.n_atoms == N_ATOMS
        assert (corruption.frame0.n_masked, corruption.frame0.n_flipped) == (0, 0)
        assert (corruption.later_frames.n_masked, corruption.later_frames.n_flipped) == (1, 2)
        assert corruption.later_frames.noise_rate == pytest.approx(2 / 21)

    def test_a_flip_that_vanishes_in_the_next_frame_does_not_persist(self, layout):
        data_dir, prepared = layout
        corruption = realised_corruption(prepared, BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir))
        # Both state-1 flips have a next frame (state 2), where neither is flipped.
        assert (corruption.n_flipped_with_next, corruption.n_flip_persisted) == (2, 0)
        assert corruption.flip_persistence == 0.0

    def test_persistence_counts_the_same_atom_flipped_in_consecutive_frames(self, layout):
        data_dir, prepared = layout
        traj, masking, problem, gt = prepared[0]
        traj.write_text(PERSISTING)
        corruption = realised_corruption(
            [(traj, masking, problem, gt)], BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir)
        )
        assert corruption.frame0.n_flipped == 1
        assert corruption.later_frames.n_flipped == 3
        assert (corruption.n_flipped_with_next, corruption.n_flip_persisted) == (3, 2)
        assert corruption.flip_persistence == pytest.approx(2 / 3)

    def test_a_clean_fold_has_no_persistence_to_speak_of(self, layout):
        data_dir, prepared = layout
        traj, masking, problem, gt = prepared[0]
        traj.write_text(GT)
        masking.write_text("\n\n\n")
        corruption = realised_corruption(
            [(traj, masking, problem, gt)], BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir)
        )
        assert corruption.flip_persistence is None
        assert corruption.as_dict()["flip_persistence"] is None

    def test_as_dict_nests_the_frame_groups(self, layout):
        data_dir, prepared = layout
        payload = realised_corruption(prepared, BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir)).as_dict()
        assert set(payload) >= {"n_atoms", "mask_rate", "noise_rate", "frame0", "later_frames",
                                "n_flipped_with_next", "n_flip_persisted", "flip_persistence"}
        assert payload["frame0"]["n_states"] == 1


def test_a_gt_in_the_corpus_raw_dialect_is_read_in_the_domains_spelling(layout):
    """gt_trajectories/ keeps hyphens where a normalized cell's domain has
    underscores (depot's at-crane, gripper's at-robby); the GT must still match."""
    data_dir, prepared = layout
    gt_path = gt_trajectory_lookup(data_dir)["problem7"]
    gt_path.write_text(GT.replace("pick_up", "pick-up"))
    rates = realised_rates(prepared, BLOCKS_DOMAIN, gt_trajectory_lookup(data_dir))
    assert (rates.n_masked, rates.n_flipped) == (1, 2)


def test_an_uncounted_setup_leaves_its_endpoint_states_out(layout):
    from src.utils.gt_setup import GtSetup

    data_dir, prepared = layout
    lookup = gt_trajectory_lookup(data_dir)
    interior = realised_rates(prepared, BLOCKS_DOMAIN, lookup, GtSetup.INIT_FINAL)
    assert (interior.n_states, interior.n_atoms) == (1, N_ATOMS)
    assert (interior.n_masked, interior.n_flipped) == (0, 2)

    corruption = realised_corruption(prepared, BLOCKS_DOMAIN, lookup, GtSetup.INIT_FINAL)
    assert corruption.frame0.n_states == 0 and corruption.later_frames.n_states == 1
    assert corruption.n_flipped_with_next == 0
