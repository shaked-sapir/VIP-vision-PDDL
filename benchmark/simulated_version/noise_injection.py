"""Bounded noise injection for simulated conflict-search experiments.

Pipeline
--------
Given a fully ground-truth observation, this module produces a degraded
copy by:
  1. Leaving the endpoint states the GT setup gives untouched — trusted GT,
     matching ``gt_rate=0`` file-based experiments. The default setup gives
     the initial state (t=0) only.
  2. Masking a subset of fluents in every other state (making them invisible
     to the learner).
  3. Flipping the polarity of a subset of the *remaining* (visible) fluents
     in those states.
  4. Applying selective frame-axiom propagation from GT states (matching
     the non-simulated preprocessing pipeline).

The exact set of injected flips is returned as ``set[FluentLevelPatch]``,
which is the same type the conflict search produces, so precision/recall
can be computed directly by set comparison.
"""

from typing import List, Set, Tuple

from pddl_plus_parser.models import Observation

from src.plan_denoising.typings import FluentLevelPatch
from src.observation_degradation.predicate_masking import PredicateMasker
from src.observation_degradation.predicate_noising import PredicateNoiser
from src.utils.gt_setup import GtSetup
from src.utils.pddl_state import copy_observation_linked, flip_fluent_in_state
from src.utils.pddl_trajectory import propagate_frame_axioms_in_memory


def create_bounded_noisy_observation(
    gt_observation: Observation,
    masker: PredicateMasker,
    noiser: PredicateNoiser,
    obs_idx: int,
    gt_setup: GtSetup = GtSetup.INIT,
) -> Tuple[Observation, List[Set], Set[FluentLevelPatch]]:
    """Inject bounded masking and polarity noise into a GT observation.

    The endpoint states ``gt_setup`` gives are preserved as ground truth: no
    masking and no polarity flips are applied there.  Every other state is
    degraded.

    Args:
        gt_observation: A fully ground-truth observation (no masking applied).
        masker: Configured masker that decides which fluents to hide.
        noiser: Configured noiser that selects which visible fluents to flip.
        obs_idx: The observation index to embed in each ``FluentLevelPatch``
            (must match the index used when passing the observation to the
            conflict search).
        gt_setup: The endpoint states left as ground truth.

    Returns:
        A three-tuple:
          - ``noisy_obs``: Deep copy of the observation with masking and
            polarity flips applied to the states the setup does not give.
            Consecutive components
            share the same boundary state object (shared-state invariant is
            preserved).
          - ``masking_info``: ``list[set[GroundedPredicate]]`` with one entry
            per state (N+1 total), matching the format of ``save_masking_info``.
            The entry of a ground-truth state is always empty.
          - ``ground_truth_flips``: ``set[FluentLevelPatch]`` recording every
            injected polarity flip (never on a ground-truth state).  Compare this
            against the conflict search's proposed patches to compute
            precision/recall.
    """
    noisy_obs = copy_observation_linked(gt_observation)

    # N+1 states: initial state + one next_state per component.
    states = [noisy_obs.components[0].previous_state] + [
        comp.next_state for comp in noisy_obs.components
    ]

    masking_info: List[Set] = []
    ground_truth_flips: Set[FluentLevelPatch] = set()
    gt_state_indices = gt_setup.state_indices(len(states))

    for state_idx, state in enumerate(states):
        if state_idx in gt_state_indices:
            masking_info.append(set())
            continue

        # Step 1: apply masking — sets is_masked=True on selected predicates.
        masked_predicates, unmasked_predicates = masker.mask_state(state)
        masking_info.append(masked_predicates)

        # Step 2: select a subset of the *unmasked* predicates to flip.
        to_flip = noiser.noise(unmasked_predicates)

        comp_idx, state_type = state_idx - 1, "next"

        for pred in to_flip:
            fluent_str = pred.untyped_representation
            flip_fluent_in_state(state, fluent_str)
            ground_truth_flips.add(FluentLevelPatch(
                observation_index=obs_idx,
                component_index=comp_idx,
                state_type=state_type,
                fluent=fluent_str,
            ))

    # Step 3: frame-axiom propagation from GT states, matching the
    # non-simulated preprocessing pipeline.
    fa_corrections = propagate_frame_axioms_in_memory(
        noisy_obs, masking_info, gt_state_indices,
    )

    return noisy_obs, masking_info, ground_truth_flips
