"""Converters: our pddl_plus_parser world -> vendored planning_structs inputs.

Parameter-order convention: the planning_structs Domain is built with predicate
and action-schema parameter types in **PDDL signature order**. Consequently the
lifted binding tuples ``x`` map predicate positions to *PDDL* action-parameter
positions (1-based), grounded Actions carry their args in PDDL order (exactly
as they appear in trajectories), and no ROSAME-style type-grouped
canonicalization is needed anywhere in the encoder.

Grounding width: see :class:`RepeatedArgsInstance` and the
``include_repeated_args`` flag on the instance builders.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from planning_structs.domain import Domain as PSDomain
from planning_structs.instance import Action as PSAction
from planning_structs.instance import Instance as PSInstance
from planning_structs.traces import ObservationP, ObservationT

from src.milp.grounding import TypedInstance

logger = logging.getLogger(__name__)

_EPS = 1e-5


class GtAnchoring(Enum):
    """Which known-ground-truth states the MILP hard-fixes.

    CDPS receives its ground truth as ``gt_states_by_obs`` (obs_idx -> 0-based
    STATE indices that were injected clean and left unmasked). The MILP can use
    the same information as *hard* constraints — a hard-fixed state is
    unrepairable, which shrinks the search space and rules out repairs that
    contradict known truth.

    - ``INIT_ONLY``: only the initial state (GT by assumption everywhere in this
      project). Matches plain ``cdps``.
    - ``ALL_GT_STATES``: every state in ``gt_state_indices``. Matches
      ``cdps_anchored``, whose data prep injects the final state as GT too.
    - ``GT_STATES_ONLY``: exactly the states in ``gt_state_indices``; the
      initial state only when index 0 is among them.
    - ``NONE``: nothing is hard-fixed. Every state including the initial one is
      repairable, and ``gt_state_indices`` is ignored. No CDPS variant matches.
    """

    INIT_ONLY = "init_only"
    ALL_GT_STATES = "all_gt_states"
    GT_STATES_ONLY = "gt_states_only"
    NONE = "none"

    def anchors_init(self, gt_state_indices: Optional[Set[int]]) -> bool:
        """Whether the initial state is hard-fixed under this mode."""
        if self is GtAnchoring.NONE:
            return False
        if self is GtAnchoring.GT_STATES_ONLY:
            return 0 in (gt_state_indices or ())
        return True

    @property
    def anchors_listed_states(self) -> bool:
        """Whether the states in ``gt_state_indices`` are hard-fixed."""
        return self in (GtAnchoring.ALL_GT_STATES, GtAnchoring.GT_STATES_ONLY)


_STATE_BLOCK_RE = re.compile(r"\((?::init|:state)((?:\s*\([^()]*\))*)\s*\)")
_FLUENT_RE = re.compile(r"\(([^()]*)\)")


def build_ps_domain(pddl_domain) -> PSDomain:
    """Vendored Domain from a pddl_plus_parser Domain (signature order preserved)."""
    types_spec = []
    for name, ptype in pddl_domain.types.items():
        parent = getattr(ptype, "parent", None)
        types_spec.append((name, parent.name if parent is not None else None))

    predicates_spec = [
        (name, [str(t) for t in pred.signature.values()])
        for name, pred in pddl_domain.predicates.items()
    ]
    schemas_spec = [
        (name, [str(t) for t in action.signature.values()])
        for name, action in pddl_domain.actions.items()
    ]
    return PSDomain(types_spec, predicates_spec, schemas_spec, name=pddl_domain.name)


class RepeatedArgsInstance(TypedInstance):
    """Vendored Instance widened to ground *repeated*-object argument tuples.

    Upstream grounds with ``itertools.permutations`` (instance.py:96,104), so an
    n-ary predicate or schema is only grounded on tuples of **distinct** objects:
    there is no ``(on a a)`` proposition and no ``stack(a,a)`` action. That is a
    safe assumption for ROSAME, whose network shares the same vocabulary, but it
    breaks two ways in our pipeline:

    1. Our observations are completed with ``get_all_possible_groundings``, which
       uses ``itertools.product`` — so states genuinely contain ``(on a a)``. With
       upstream grounding those fluents get no ``hol`` variable, pass through the
       repair untouched, and reach PI-SAM entirely unconstrained by the MILP.
       That is exactly the hole design §4.1 forbids: a "feasible" T' on which
       PI-SAM may still raise a conflict.
    2. A trajectory step whose action has repeated objects (``stack(a,a)``) has no
       grounded Action to match, so ``observation_to_trace`` drops the whole trace.

    The *lifted* vocabulary needs no widening: PI-SAM's matcher enumerates
    distinct action-parameter slots (``create_signature_permutations``), the same
    as ``Domain.build_predicate_arguments``. When the action itself repeats an
    object, PI-SAM matches ``(on a a)`` against ``stack(a,a)`` to *both*
    ``(on ?x ?y)`` and ``(on ?y ?x)``; the encoder reproduces that by OR-ing all
    unifying bindings (``encoder.CPSATObservedActions._bindings`` + ``cp.any``).

    Cost is small — the tuple count grows from n!/(n-k)! to n^k (~8% on a 10-block
    blocksworld instance).
    """

    repeats_objects = True


def _typed_objects(
    pddl_domain,
    pddl_objects: Mapping[str, Any],
    object_types: Optional[Mapping[str, str]] = None,
) -> List[Tuple[str, str]]:
    """``(name, type name)`` of every object, then of every domain constant."""
    def type_of(name: str, obj) -> str:
        if object_types is not None and name in object_types:
            return object_types[name]
        return str(obj.type)

    objects = [(name, type_of(name, obj)) for name, obj in pddl_objects.items()]
    for name, const in getattr(pddl_domain, "constants", {}).items():
        if name not in pddl_objects:
            objects.append((name, type_of(name, const)))
    return objects


def build_ps_instance_from_objects(
    ps_domain: PSDomain,
    pddl_domain,
    pddl_objects: Mapping[str, Any],
    include_repeated_args: bool = False,
    object_types: Optional[Mapping[str, str]] = None,
) -> PSInstance:
    """Vendored Instance grounded on a name -> PDDLObject map (+ domain constants).

    Works from any object map: a parsed problem's ``objects`` or an
    ``Observation.grounded_objects`` (which the trajectory parser fills from the
    problem), so the MILP can be built without re-parsing the problem file.

    Args:
        include_repeated_args: ground repeated-object tuples too. ``True`` for
            the ``pisam_milp_*`` learners, whose observations contain them and
            whose output is consumed by PI-SAM (see :class:`RepeatedArgsInstance`);
            ``False`` for the ``rosame_milp*`` baselines, which must keep the
            upstream vocabulary their network shares.
        object_types: name -> type name, overriding the type carried by
            ``pddl_objects`` for the names it mentions. Only *types* are
            overridden; the grounded object set stays exactly ``pddl_objects``.
            The proposition and action vocabularies do move — that is the whole
            point, since a corrected type admits the groundings the trace
            actually uses — but no object appears or disappears, which is what
            keeps this from being a wholesale object-map swap. See
            :func:`problem_object_types`.
    """
    objects = _typed_objects(pddl_domain, pddl_objects, object_types)
    instance_cls = RepeatedArgsInstance if include_repeated_args else TypedInstance
    return instance_cls(ps_domain, objects)


class InstancePool:
    """Instances of one domain, one per distinct ordered list of typed objects.

    Traces over the same objects get the same Instance object, which none of the
    encoders modifies.
    """

    def __init__(self, ps_domain: PSDomain, pddl_domain, include_repeated_args: bool = False) -> None:
        self._ps_domain = ps_domain
        self._pddl_domain = pddl_domain
        self._include_repeated_args = include_repeated_args
        self._instances: Dict[Tuple[Tuple[str, str], ...], PSInstance] = {}

    def __len__(self) -> int:
        return len(self._instances)

    def from_objects(
        self,
        pddl_objects: Mapping[str, Any],
        object_types: Optional[Mapping[str, str]] = None,
    ) -> PSInstance:
        """The Instance :func:`build_ps_instance_from_objects` gives for these objects."""
        key = tuple(_typed_objects(self._pddl_domain, pddl_objects, object_types))
        if key not in self._instances:
            self._instances[key] = build_ps_instance_from_objects(
                self._ps_domain, self._pddl_domain, pddl_objects,
                self._include_repeated_args, object_types,
            )
        return self._instances[key]


def problem_object_types(problem) -> Dict[str, str]:
    """name -> declared type name, read off a parsed problem's ``:objects``.

    Feed the result to ``build_ps_instance_from_objects(object_types=...)`` when
    grounding from an ``Observation``.

    Why this is needed: a ``.trajectory`` file carries no ``(:objects ...)``
    block, so ``TrajectoryParser`` *infers* each object's type from the
    predicate slots it appears in, last occurrence in the init state winning.
    Any object that appears in an **untyped** predicate slot therefore comes
    back typed ``object`` — depot's ``(clear ?x)`` is untyped (it must hold of
    both packages and piles, which share no supertype), so ``problem9``'s
    ``pile2`` is typed ``object`` because its init lists ``(clear pile2)``
    after ``(at-pile pile2 d2)``. ``object`` is not a child of ``pile``, so
    ``Instance._type_match`` rejects every grounding of ``drop(?c ?p ?pl - pile
    ?d)`` that mentions it, ``get_action`` returns ``None``, and the whole trace
    is unencodable. It silently cost 250 of 320 depot MILP folds one training
    trajectory each.

    The problem file declares the types correctly, so it is the authority. Only
    the types are lifted from it, never the object *set*: a problem may declare
    objects the trajectory never mentions, and grounding those would add
    propositions that no state of the observation has an entry for — a change to
    the MILP's shape, rather than a fix to its types.
    """
    return {name: str(obj.type) for name, obj in problem.objects.items()}


def build_ps_instance(
    ps_domain: PSDomain, pddl_domain, problem, include_repeated_args: bool = False
) -> PSInstance:
    """Vendored Instance grounded on a problem's objects (+ domain constants)."""
    return build_ps_instance_from_objects(
        ps_domain, pddl_domain, problem.objects, include_repeated_args
    )


def proposition_of(instance: PSInstance, name: str, arg_names: Sequence[str]):
    pred = instance.domain.get_predicate(name)
    if pred is None:
        return None
    args = tuple(instance.get_object(a) for a in arg_names)
    if any(a is None for a in args):
        return None
    return instance.get_proposition(pred, args)


def _action_of(instance: PSInstance, name: str, arg_names: Sequence[str]):
    schema = instance.domain.get_action_schema(name)
    if schema is None:
        return None
    args = tuple(instance.get_object(a) for a in arg_names)
    if any(a is None for a in args):
        return None
    return instance.get_action(schema, args)


def _unmatched_action_reason(
    instance: PSInstance, name: str, arg_names: Sequence[str]
) -> str:
    """Why :func:`_action_of` came back empty, in the caller's terms.

    Three very different defects land on the same ``None`` — an action the
    domain does not declare, an object the instance was not grounded on, and an
    argument whose type does not fit the schema slot. The third is the one that
    is nearly impossible to guess from the outside (see
    :func:`problem_object_types`), so the message names the offending slots.
    """
    schema = instance.domain.get_action_schema(name)
    if schema is None:
        declared = sorted(s.name for s in instance.domain.action_schemas)
        return f"the domain declares no action '{name}' (it declares {declared})"

    missing = [n for n in arg_names if instance.get_object(n) is None]
    if missing:
        return f"the instance was not grounded on object(s) {missing}"

    slots = [t.name for t in schema.types]
    mismatched = [
        f"{n}:{instance.get_object(n).type.name} (slot {i + 1} wants {slots[i]})"
        for i, n in enumerate(arg_names)
        if not instance.get_object(n).type.is_child_of(schema.types[i])
    ]
    if mismatched:
        return (
            f"argument type mismatch: {'; '.join(mismatched)}. Object types read "
            f"off a .trajectory are inferred, not declared — pass "
            f"object_types=problem_object_types(problem) to correct them"
        )
    return f"no grounded action for {name}{list(arg_names)} (arity {schema.arity})"


def _state_prob(gp) -> float:
    """Ternary encoding of one grounded predicate: masked=0.5, else 1-eps/eps."""
    if getattr(gp, "is_masked", False):
        return 0.5
    return 1.0 - _EPS if gp.is_positive else _EPS


def _positive_propositions(entries: List[ObservationP]) -> List:
    """Propositions observed TRUE and unmasked (masked entries sit at prob 0.5)."""
    return [op.proposition for op in entries if op.prob > 0.5]


def _unresolved_fluent_reason(
    instance: PSInstance, name: str, arg_names: Sequence[str]
) -> str:
    """Why :func:`proposition_of` came back empty, in the caller's terms."""
    if instance.domain.get_predicate(name) is None:
        declared = sorted(p.name for p in instance.domain.predicates)
        return f"the domain declares no predicate '{name}' (it declares {declared})"
    missing = [n for n in arg_names if instance.get_object(n) is None]
    if missing:
        return f"the instance was not grounded on object(s) {missing}"
    return f"no grounded proposition for {name}{list(arg_names)}"


def _resolve_fluents(
    instance: PSInstance, fluents: Optional[Set[Tuple[str, Tuple[str, ...]]]]
) -> Optional[List]:
    """``(name, args)`` fluent tuples -> instance Propositions; None stays None.

    Raises:
        ValueError: on a fluent with no grounding. These are GT anchors over the
            trace's own problem, so an unresolved one is a caller's defect.
    """
    if fluents is None:
        return None
    resolved = []
    for name, arg_names in fluents:
        prop = proposition_of(instance, name, arg_names)
        if prop is None:
            raise ValueError(
                f"anchor fluent ({name} {' '.join(arg_names)}) has no grounding — "
                f"{_unresolved_fluent_reason(instance, name, arg_names)}"
            )
        resolved.append(prop)
    return resolved


def proposition_columns(
    instance: PSInstance, proposition_names: Sequence[str]
) -> Dict[Any, int]:
    """``{instance Proposition: column}`` for a head's ``"name arg1 arg2"`` keys.

    A column over an object the instance was not grounded on has no counterpart
    and is left out: the head is grounded over a corpus-wide object union, so
    such columns are expected. A column naming a predicate the domain does not
    declare is a spelling defect, not a phantom.

    Raises:
        ValueError: on an empty key, or one whose predicate the domain lacks.
    """
    columns: Dict[Any, int] = {}
    phantom = 0
    for index, key in enumerate(proposition_names):
        parts = key.split()
        if not parts:
            raise ValueError(f"column {index} has an empty proposition key")
        name, arg_names = parts[0], parts[1:]
        if instance.domain.get_predicate(name) is None:
            raise ValueError(
                f"column {index} '{key}' has no counterpart in the instance grounding — "
                f"{_unresolved_fluent_reason(instance, name, arg_names)}"
            )
        prop = proposition_of(instance, name, arg_names)
        if prop is None:
            phantom += 1
            continue
        columns[prop] = index
    if phantom:
        logger.debug(
            "%d of %d columns name objects outside the instance grounding",
            phantom, len(proposition_names),
        )
    return columns


def _resolve_actions(
    instance: PSInstance, calls: Sequence[Tuple[str, Sequence[str]]]
) -> Dict[int, PSAction]:
    """1-based step -> grounded Action; raises on any call with no grounding."""
    actions: Dict[int, PSAction] = {}
    for t, (name, arg_names) in enumerate(calls, start=1):
        args = list(arg_names)
        action = _action_of(instance, name, args)
        if action is None:
            raise ValueError(
                f"Step {t}: no grounded action matches the observed call "
                f"({name} {' '.join(args)}) — "
                f"{_unmatched_action_reason(instance, name, args)}"
            )
        actions[t] = action
    return actions


def _assemble_trace(
    instance: PSInstance,
    step: int,
    init: List,
    obs_p: Dict[int, List[ObservationP]],
    goal: Optional[List],
    actions: Dict[int, PSAction],
    hard_states: Dict[int, Set],
    anchor_init: bool = True,
) -> ObservationT:
    """ObservationT plus the four attributes our encoder reads off it."""
    trace = ObservationT(step, init, obs_p, goal, obs_a={})
    trace.instance = instance
    trace.actions = actions
    trace.hard_states = hard_states
    trace.anchor_init = anchor_init
    return trace


def observation_to_trace(
    instance: PSInstance,
    observation,
    goal_fluents: Optional[Set[Tuple[str, Tuple[str, ...]]]] = None,
    gt_state_indices: Optional[Set[int]] = None,
    gt_anchoring: GtAnchoring = GtAnchoring.INIT_ONLY,
) -> Optional[ObservationT]:
    """One (grounded, masked) pddl_plus Observation -> vendored ObservationT.

    The returned ObservationT carries four extra attributes used by our encoder:
    ``instance`` (the trace's own grounding), ``actions`` (t -> observed grounded
    Action), ``hard_states`` (t -> set of true Propositions to hard-fix) and
    ``anchor_init`` (whether the initial state is hard-fixed).

    Args:
        goal_fluents: positive fluents of the (GT) final state as
            ``(pred_name, (obj, ...))`` tuples; ``None`` leaves the final state
            soft (no hard goal constraints — encoder skips paper eqs. 21–22).
        gt_state_indices: 0-based STATE indices known to be ground truth (the
            CDPS ``gt_states_by_obs`` convention). Read only when
            ``gt_anchoring`` is ``ALL_GT_STATES`` or ``GT_STATES_ONLY``.
        gt_anchoring: which of those states to hard-fix (see :class:`GtAnchoring`).
    """
    components = observation.components
    if not components:
        return None
    states = [components[0].previous_state] + [c.next_state for c in components]
    step = len(components)

    # obs_p: ternary probabilities for every grounded predicate of every state
    obs_p: Dict[int, List[ObservationP]] = {}
    for t, state in enumerate(states, start=1):
        entries: List[ObservationP] = []
        for preds in state.state_predicates.values():
            for gp in preds:
                prop = proposition_of(
                    instance, gp.name, [gp.object_mapping[k] for k in gp.signature.keys()]
                )
                if prop is not None:
                    entries.append(ObservationP(prop, _state_prob(gp)))
        seen = Counter(op.proposition for op in entries)
        duplicated = [str(p) for p, n in seen.items() if n > 1]
        if duplicated:
            raise ValueError(
                f"State {t} maps multiple grounded predicates to the same "
                f"proposition(s) {duplicated} — the observation is "
                f"contradictory (e.g. both polarities of one fluent). "
                f"This is a defect in the observation, not in the encoding: "
                f"the caller has handed us a state asserting p and not-p."
            )
        obs_p[t] = entries

    # init: positive unmasked fluents of state 1 (GT by assumption)
    init = _positive_propositions(obs_p[1])

    # extra hard-fixed states: the injected-GT ones are clean and unmasked, so
    # their positive fluents read straight off obs_p (state idx s -> time s+1).
    hard_states: Dict[int, Set] = {}
    if gt_anchoring.anchors_listed_states and gt_state_indices:
        for state_idx in gt_state_indices:
            if 0 <= state_idx <= step:
                hard_states[state_idx + 1] = set(_positive_propositions(obs_p[state_idx + 1]))

    # goal: GT final state when provided, else None (soft)
    goal = _resolve_fluents(instance, goal_fluents)

    calls = [
        (c.grounded_action_call.name, list(c.grounded_action_call.parameters))
        for c in components
    ]
    actions = _resolve_actions(instance, calls)
    return _assemble_trace(
        instance,
        step,
        init,
        obs_p,
        goal,
        actions,
        hard_states,
        anchor_init=gt_anchoring.anchors_init(gt_state_indices),
    )


def try_observation_to_trace(*args, **kwargs) -> Optional[ObservationT]:
    """:func:`observation_to_trace`, reporting *every* failure as ``None``.

    ``observation_to_trace`` raises for anything it cannot encode — a
    contradictory state, or an observed action with no grounding. Both mean the
    same thing to a caller whose policy is to drop what it cannot encode, and a
    single bad trace should not take a whole fold down with it.

    The raise is kept — it is the right signal for a caller that wants to know,
    and it carries the diagnosis (see :func:`_unmatched_action_reason`) that the
    old silent ``return None`` threw away — so this wrapper logs the reason
    rather than swallowing it. Prefer the raising form wherever dropping a trace
    would corrupt a comparison; only the callers that genuinely tolerate a
    smaller trace set should reach for this.
    """
    try:
        return observation_to_trace(*args, **kwargs)
    except ValueError as error:
        logger.warning("Observation could not be encoded, dropping it: %s", error)
        return None


def _hard_row(instance: PSInstance, fluents: Set[Tuple[str, Tuple[str, ...]]]) -> List[ObservationP]:
    """Every instance proposition at ``1 - eps`` if in ``fluents``, else ``eps``."""
    true_props = set(_resolve_fluents(instance, fluents) or [])
    return [
        ObservationP(prop, 1.0 - _EPS if prop in true_props else _EPS)
        for prop in instance.propositions
    ]


def _cv_row(
    instance: PSInstance, columns: Mapping[Any, int], row: Sequence[float]
) -> List[ObservationP]:
    """Every instance proposition at its clamped head value; ``0.5`` without a column."""
    return [
        ObservationP(
            prop,
            min(max(float(row[columns[prop]]), _EPS), 1.0 - _EPS)
            if prop in columns else 0.5,
        )
        for prop in instance.propositions
    ]


def _grounded_fluents(instance: PSInstance, fluents: Set[Tuple[str, Tuple[str, ...]]]) -> Set:
    """The instance Propositions of ``fluents``; one with no grounding is left out."""
    props = (proposition_of(instance, name, arg_names) for name, arg_names in fluents)
    return {prop for prop in props if prop is not None}


def _labelled_row(
    instance: PSInstance,
    true_fluents: Set[Tuple[str, Tuple[str, ...]]],
    unknown_fluents: Set[Tuple[str, Tuple[str, ...]]],
) -> List[ObservationP]:
    """Every instance proposition at ``0.5`` if unknown, else ``1 - eps`` if true, else ``eps``."""
    true_props = _grounded_fluents(instance, true_fluents)
    unknown_props = _grounded_fluents(instance, unknown_fluents)
    return [
        ObservationP(
            prop,
            0.5 if prop in unknown_props else (1.0 - _EPS if prop in true_props else _EPS),
        )
        for prop in instance.propositions
    ]


def cv_predictions_to_trace(
    instance: PSInstance,
    proposition_names: Sequence[str],
    probs: Sequence[Sequence[float]],
    calls: Sequence[Tuple[str, Sequence[str]]],
    init_fluents: Optional[Set[Tuple[str, Tuple[str, ...]]]],
    goal_fluents: Optional[Set[Tuple[str, Tuple[str, ...]]]] = None,
    final_observed: Optional[
        Tuple[Set[Tuple[str, Tuple[str, ...]]], Set[Tuple[str, Tuple[str, ...]]]]
    ] = None,
) -> Optional[ObservationT]:
    """A CV head's per-frame proposition probabilities -> vendored ObservationT.

    The soft rows cover the interior frames ``t = 2 .. T``. An endpoint given as
    ground truth (``init_fluents``, ``goal_fluents``) is a hard row and is fixed,
    and the head's own row for that frame is not read. Without ``init_fluents``
    state 1 is the head's soft row ``probs[0]``; without ``goal_fluents`` state
    ``T + 1`` is the soft row of ``final_observed``, or carries no row at all.
    ``probs[T]`` is never read. Every proposition of ``instance`` appears in
    every row; one the CV head has no column for gets ``0.5``, which carries zero
    weight in the encoder's objective. A head column over an object the instance
    lacks is skipped (see :func:`proposition_columns`).

    Args:
        proposition_names: the CV head's column order, as ``"name arg1 arg2"``
            strings (ROSAME's ``rosame.propositions`` keys).
        probs: ``(T + 1, n_props)`` values, clamped here to ``[eps, 1 - eps]``.
        calls: ``T`` observed grounded action calls as ``(name, args)``.
        init_fluents: positive fluents of the GT initial state; ``None`` leaves
            the initial state soft and unfixed.
        goal_fluents: positive fluents of the GT final state; ``None`` leaves the
            final state soft and drops the hard row at ``T + 1``.
        final_observed: ``(true fluents, unknown fluents)`` of a labelling of
            the final state that is not ground truth; a soft row at ``T + 1``
            with the unknown fluents at ``0.5``. A fluent with no grounding is
            left out.

    Raises:
        ValueError: on a shape mismatch, an action call or anchor fluent with no
            grounding, a column naming a predicate the domain does not declare,
            or both ``goal_fluents`` and ``final_observed`` given.
    """
    step = len(calls)
    if len(probs) != step + 1:
        raise ValueError(f"expected {step + 1} prediction rows for {step} actions, got {len(probs)}")
    if step and len(probs[0]) != len(proposition_names):
        raise ValueError(
            f"prediction width {len(probs[0])} != {len(proposition_names)} proposition names"
        )
    if goal_fluents is not None and final_observed is not None:
        raise ValueError("the final state is either fixed (goal_fluents) or observed, not both")

    columns = proposition_columns(instance, proposition_names)

    obs_p: Dict[int, List[ObservationP]] = {}
    for t in range(2, step + 1):
        obs_p[t] = _cv_row(instance, columns, probs[t - 1])

    if init_fluents is not None:
        obs_p[1] = _hard_row(instance, init_fluents)
    elif step:
        obs_p[1] = _cv_row(instance, columns, probs[0])
    if goal_fluents is not None:
        obs_p[step + 1] = _hard_row(instance, goal_fluents)
    elif final_observed is not None:
        obs_p[step + 1] = _labelled_row(instance, *final_observed)

    init = _resolve_fluents(instance, init_fluents) or []
    goal = _resolve_fluents(instance, goal_fluents)
    actions = _resolve_actions(instance, calls)
    return _assemble_trace(
        instance, step, init, obs_p, goal, actions, hard_states={},
        anchor_init=init_fluents is not None,
    )


def gt_final_state_fluents(gt_trajectory_path: Path) -> Optional[Set[Tuple[str, Tuple[str, ...]]]]:
    """Positive fluents of the last state in a GT ``.trajectory`` file."""
    if not gt_trajectory_path.exists():
        return None
    blocks = _STATE_BLOCK_RE.findall(gt_trajectory_path.read_text())
    if not blocks:
        return None
    fluents: Set[Tuple[str, Tuple[str, ...]]] = set()
    for raw in _FLUENT_RE.findall(blocks[-1]):
        parts = raw.split()
        if parts:
            fluents.add((parts[0], tuple(parts[1:])))
    return fluents


def find_gt_trajectory(problem_pddl_path: Path) -> Optional[Path]:
    """Locate a problem's GT trajectory relative to the standard data_dir layout.

    Standard layout: ``<data_dir>/training/<pool>/<prob>/<prob>.pddl`` and
    ``<data_dir>/gt_trajectories/<prob>/<prob>.trajectory``.
    """
    problem = problem_pddl_path.stem
    parents = list(problem_pddl_path.parents)
    candidates = []
    for base in parents[:4]:
        candidates.append(base / "gt_trajectories" / problem / f"{problem}.trajectory")
        candidates.append(base / "gt_trajectories" / f"{problem}.trajectory")
    for c in candidates:
        if c.exists():
            return c
    return None
