"""ROSAME+MILP baseline runners (simulation mode).

Two registered variants (ROSAME-side glue in
``benchmark/algorithm_adapters/rosame_milp/``; the MILP encoder itself lives in
``src/milp/``, shared with the ``pisam_milp_*`` learners):

- ``rosame_milp_24`` (:class:`RosameMilpRunner`) — the ICAPS-26 iterative loop:
  ``pre_mip_epochs`` warmup, then a MILP solve every ``mip_interval`` epochs
  whose 4-way model pseudo-labels supervise further training (undecayed, per
  upstream code); output = decode of the final MILP solution.
- ``rosame_milp_24_tag`` (:class:`RosameMilpTagRunner`) — the same loop with the
  ``tag`` encoding rules (``MilpEncodingConfig.tag``): >=1 add effect per
  schema (no precondition requirement) and no redundant-add ban. The ``tag``
  comparison is scoped to this arm alone; no other arm has a ``tag`` variant.

:class:`RosameMilpBaseRunner` holds the MILP plumbing both share and the
one-shot ``learn`` they inherit. It is not a registered arm: ``name`` is
abstract there, so it cannot be instantiated.

The MILP constraint rule-set is bundled in
:class:`~src.milp.encoding_config.MilpEncodingConfig`
and passed to the runners via ``encoding_config`` (default ``upstream()``).

Both fall back to the plain ROSAME model (with ``milp_failed=True`` in the
report) when no feasible MILP solution is found.
"""

from __future__ import annotations

import inspect
import random
import time
from abc import abstractmethod
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

from pddl_plus_parser.lisp_parsers import DomainParser

import benchmark.algorithm_adapters.rosame_milp  # noqa: F401  (vendor sys.path bootstrap)
from src.milp import encoder as _encoder_module  # noqa: F401  (factory registration)
from src.milp.converter import (
    GtAnchoring,
    build_ps_domain,
    InstancePool,
    find_gt_trajectory,
    gt_final_state_fluents,
    observation_to_trace,
)
from src.milp.encoding_config import MilpEncodingConfig
from benchmark.algorithm_adapters.anytime_snapshots import SnapshotWriter
from benchmark.algorithm_adapters.rosame_milp.milp_loop import MilpPORosame
from benchmark.algorithm_adapters.seeding import seed_everything
from benchmark.algorithm_adapters.rosame_milp.model_bridge import (
    extract_model_labels,
    model_agreement,
    rosame_to_observation_m,
)
from benchmark.algorithm_adapters.po_rosame_runner import PORosame_Runner
from benchmark.baselines.rosame_runner import (
    LearningBudget,
    RosameBaselineRunner,
    _setup_rosame_workspace,
    write_training_series,
)
from benchmark.baselines.setup_option import (
    GtSetupOption,
    reject_explicit_switches,
    runner_gt_setup,
)
from benchmark.experiment_running_helpers.normalize import _normalize_hyphens

from src.utils.gt_setup import GtSetup

from constraint_opt.factory import resolve as resolve_encoder
from planning_structs.traces import Traces

_OBJECTIVES = {"state", "model"}

#: ``agreement_stop`` before it became optional; rows produced with it carry no key.
LEGACY_AGREEMENT_STOP = 1.0
#: Seconds one MILP solve may take unless configured otherwise; rows at this cap carry no suffix.
DEFAULT_MIP_TIME_LIMIT = 60


def capped_solve_limit(mip_time_limit: int, seconds_left: float) -> int:
    """One solve's time limit: the configured cap, or what is left of the fold budget.

    Never below one second, so a solve started with the budget nearly spent
    still returns promptly rather than being handed a non-positive limit.
    """
    if seconds_left == float("inf"):
        return int(mip_time_limit)
    return max(1, min(int(mip_time_limit), int(seconds_left)))


def goal_fluents_from_trajectory(
    gt_trajectory_path: Optional[Path],
    normalize_identifiers: bool = False,
) -> Optional[set]:
    """Final-state fluents of a GT trajectory, or None (-> soft final state).

    Args:
        gt_trajectory_path: an already-resolved GT ``.trajectory``.
        normalize_identifiers: hyphen→underscore the fluent names and arguments,
            matching the normalization image-mode staging applies to the domain
            and to trajectories but not to ``gt_trajectories/``.
    """
    if gt_trajectory_path is None:
        return None
    fluents = gt_final_state_fluents(gt_trajectory_path)
    if fluents is None or not normalize_identifiers:
        return fluents
    return {
        (_normalize_hyphens(name), tuple(_normalize_hyphens(arg) for arg in args))
        for name, args in fluents
    }


GT_GOAL_MODE = "gt"
FREE_GOAL_MODE = "none"


def milp_switches_for(
    gt_setup: Optional[GtSetup],
    goal_mode: Optional[str] = None,
    gt_anchoring: Optional[GtAnchoring] = None,
) -> Tuple[str, GtAnchoring]:
    """The ``(goal_mode, gt_anchoring)`` the MILP of a symbolic arm solves under.

    Without a setup the explicit switches apply, each defaulting to its fixed
    form (final state fixed, initial state fixed). With a setup the MILP fixes
    the endpoint states the setup gives and no explicit switch may be passed.

    Raises:
        ValueError: if a setup is combined with an explicit switch.
    """
    reject_explicit_switches(gt_setup, goal_mode=goal_mode, gt_anchoring=gt_anchoring)
    if gt_setup is None:
        return (
            GT_GOAL_MODE if goal_mode is None else goal_mode,
            GtAnchoring.INIT_ONLY if gt_anchoring is None else gt_anchoring,
        )
    return (
        GT_GOAL_MODE if gt_setup.gives_final else FREE_GOAL_MODE,
        GtAnchoring.INIT_ONLY if gt_setup.gives_init else GtAnchoring.NONE,
    )


def goal_fluents_for(
    problem_pddl_path: Optional[Path],
    goal_mode: str = GT_GOAL_MODE,
    normalize_identifiers: bool = False,
) -> Optional[set]:
    """GT final-state fluents for one problem, or None (-> soft final state)."""
    if goal_mode != GT_GOAL_MODE or problem_pddl_path is None:
        return None
    gt_path = find_gt_trajectory(problem_pddl_path)
    if gt_path is None:
        print(f"  [MILP] Warning: no GT trajectory for "
              f"{problem_pddl_path.stem} — final state left soft")
        return None
    return goal_fluents_from_trajectory(gt_path, normalize_identifiers)


class RosameMilpBaseRunner(RosameBaselineRunner):
    """Shared MILP plumbing plus a one-shot ``learn``: train, then project once.

    Abstract: ``name`` is re-declared abstract here, so only its subclasses are
    instantiable. Without that it would inherit ``RosameBaselineRunner``'s and
    file its rows under that arm's label.
    """

    @property
    @abstractmethod
    def name(self) -> str: ...

    def __init__(
        self,
        train_per_trajectory: bool = True,
        epochs: int = 100,
        mip_time_limit: int = DEFAULT_MIP_TIME_LIMIT,
        encoding_config: Optional[MilpEncodingConfig] = None,
        goal_mode: Optional[str] = None,
        milp_solver: str = "cp-sat-observed",
        snapshot_interval: Optional[int] = None,
        batch_size: Optional[int] = None,
        normalize_base_loss: bool = True,
        rosame_seed: Optional[int] = 8800,
        rosame_convergence: Optional[Mapping[str, object]] = None,
        gt_anchoring: Optional[GtAnchoring] = None,
        gt_setup: GtSetupOption = None,
    ) -> None:
        """
        Args:
            goal_mode: ``gt`` fixes each trace's final state in the MILP,
                ``none`` leaves it free; ``None`` is ``gt``.
            gt_anchoring: Whether the MILP fixes each trace's initial state;
                ``None`` is ``INIT_ONLY``.
            gt_setup: The experiment's ground-truth setup. Given, it decides
                both switches above and the row keeps the plain arm label.

        Raises:
            ValueError: if ``gt_setup`` is combined with ``goal_mode`` or
                ``gt_anchoring``.
        """
        super().__init__(
            train_per_trajectory=train_per_trajectory,
            snapshot_interval=snapshot_interval,
            batch_size=batch_size,
            rosame_seed=rosame_seed,
            epochs=epochs,
            rosame_convergence=rosame_convergence,
        )
        self.normalize_base_loss = normalize_base_loss
        self.mip_time_limit = mip_time_limit
        self.encoding_config = encoding_config or MilpEncodingConfig.upstream()
        self.gt_setup = runner_gt_setup(gt_setup)
        self.goal_mode, self.gt_anchoring = milp_switches_for(
            self.gt_setup, goal_mode, gt_anchoring
        )
        self.milp_solver = milp_solver

    def row_name(self, domain_path: Path) -> str:
        """``name``, suffixed with whichever endpoint states the MILP does not fix and a non-default solve cap.

        ``__goal=<mode>`` when only the final state is free, ``__init=none`` when
        only the initial state is, ``__gt=none`` when neither is fixed;
        ``__solve=<n>`` when one solve may take other than the default seconds.
        Under a ``gt_setup`` the endpoint suffixes are dropped.
        """
        parts = self._free_endpoint_parts()
        if self.mip_time_limit != DEFAULT_MIP_TIME_LIMIT:
            parts.append(f"solve={self.mip_time_limit}")
        return self.name + "".join(f"__{part}" for part in parts)

    def _free_endpoint_parts(self) -> List[str]:
        """The label part naming the endpoint states the MILP leaves free; none under a setup."""
        goal_fixed = self.goal_mode == GT_GOAL_MODE
        init_fixed = self.gt_anchoring is not GtAnchoring.NONE
        if self.gt_setup is not None or (goal_fixed and init_fixed):
            return []
        if init_fixed:
            return [f"goal={self.goal_mode}"]
        if goal_fixed:
            return [f"init={GtAnchoring.NONE.value}"]
        return [f"gt={GtAnchoring.NONE.value}"]

    def run_params(self) -> Dict[str, object]:
        params = {
            **super().run_params(),
            "normalize_base_loss": self.normalize_base_loss,
            "epochs": self.epochs,
        }
        if self.goal_mode != GT_GOAL_MODE:
            params["goal_mode"] = self.goal_mode
        if self.gt_anchoring is not GtAnchoring.INIT_ONLY:
            params["gt_anchoring"] = self.gt_anchoring.value
        if self.mip_time_limit != DEFAULT_MIP_TIME_LIMIT:
            params["mip_time_limit"] = self.mip_time_limit
        if self.gt_setup is not None:
            params["gt_setup"] = self.gt_setup.value
        return params

    # ------------------------------------------------------------ MILP plumbing

    def _goal_fluents_for(self, problem_pddl_path: Optional[Path]):
        """GT final-state fluents for one problem, or None (-> soft final state)."""
        return goal_fluents_for(problem_pddl_path, self.goal_mode)

    def _build_milp_traces(
        self,
        partial_domain,
        prepared: List[Tuple[object, object]],
        original_problem_paths: Dict[str, Path],
        problem_stems: List[str],
    ):
        """(ps_domain, obs_t list, GT-goal count) from the trained-side prepared pairs.

        Args:
            prepared: ``(problem, observation)`` pairs.
            original_problem_paths: problem file stem -> original problem PDDL path.
            problem_stems: the problem file stem of each ``prepared`` pair, in order.
        """
        ps_domain = build_ps_domain(partial_domain)
        instances = InstancePool(ps_domain, partial_domain)
        obs_t = []
        n_gt_goals = 0
        for (problem, observation), stem in zip(prepared, problem_stems):
            instance = instances.from_objects(problem.objects)
            goal = self._goal_fluents_for(original_problem_paths.get(stem))
            trace = observation_to_trace(
                instance, observation, goal, gt_anchoring=self.gt_anchoring,
            )
            if trace is None:
                continue
            if goal is not None:
                n_gt_goals += 1
            obs_t.append(trace)
        return ps_domain, obs_t, n_gt_goals

    def _solve(self, ps_domain, obs_t, obs_m, time_limit: Optional[int] = None):
        """One MILP solve; returns (encoder, ok). ``time_limit`` defaults to ``mip_time_limit``."""
        traces = Traces(instance=None, obs_m=obs_m, obs_t=obs_t)
        encoder = resolve_encoder(self.milp_solver)(
            ps_domain,
            traces,
            _OBJECTIVES,
            config=self.encoding_config,
        )
        ok = encoder.solve(
            time_limit=self.mip_time_limit if time_limit is None else time_limit
        )
        return encoder, ok

    @staticmethod
    def _problem_stems(traj_paths: List[str]) -> List[str]:
        """The problem file stem each workspace trajectory was staged under."""
        return [Path(traj_path).stem for traj_path in traj_paths]

    @staticmethod
    def _original_problem_paths(prepared_trajectories) -> Dict[str, Path]:
        """Problem file stem -> original problem PDDL path (for GT trajectory lookup)."""
        return {
            problem_pddl_path.stem: problem_pddl_path
            for _traj, _mask, problem_pddl_path, *_ in prepared_trajectories
        }

    # ------------------------------------------------------------ learn

    def learn(
        self,
        domain_path: Path,
        prepared_trajectories: List[Tuple[Path, Path, Path]],
        work_dir: Path,
        timeout_seconds: int = 60,
    ) -> Tuple[Optional[str], Dict]:
        traj_paths = _setup_rosame_workspace(prepared_trajectories, work_dir)
        if not traj_paths:
            print(f"  [{self.name}] No valid trajectories, skipping")
            return None, {}

        extra: Dict = {
            "train_per_trajectory": self.train_per_trajectory,
            **({} if self.gt_setup is None else {"gt_setup": self.gt_setup.value}),
            "goal_mode": self.goal_mode,
            "gt_anchoring": self.gt_anchoring.value,
            "mip_time_limit": self.mip_time_limit,
            "milp_solver": self.milp_solver,
            "encoding_config": self.encoding_config.as_stats(),
        }
        budget = LearningBudget(timeout_seconds)
        snapshot = None
        if self.snapshot_interval is not None:
            snapshot = SnapshotWriter(
                work_dir / "anytime_snapshots" / self.name,
                interval=self.snapshot_interval,
            )
            extra["snapshot_interval"] = self.snapshot_interval

        try:
            partial_domain = DomainParser(domain_path, partial_parsing=True).parse_domain()
            seed_everything(self.rosame_seed)
            rosame = PORosame_Runner(str(domain_path))
            prepared = self._build_prepared(traj_paths, partial_domain)

            # The DL phase is the same loop the DL-only arm runs, so the loss
            # curve is captured the same way. The MILP phase below is not
            # snapshotted; it does not train.
            _pddl, training = rosame.learn_full_with_report(
                prepared, train_per_trajectory=self.train_per_trajectory,
                epochs=self.epochs, snapshot=snapshot,
                stop_check=self._stop_check(), timeout_check=budget.exhausted,
                tracker=self._tracker(),
            )
            extra.update(training.as_stats())

            ps_domain, obs_t, n_gt_goals = self._build_milp_traces(
                partial_domain, prepared, self._original_problem_paths(prepared_trajectories),
                self._problem_stems(traj_paths),
            )
            extra["n_traces"] = len(obs_t)
            extra["n_gt_goals"] = n_gt_goals
            if not obs_t:
                raise ValueError("No usable traces for the MILP")

            obs_m = rosame_to_observation_m(rosame, ps_domain)
            encoder, ok = self._solve(
                ps_domain, obs_t, obs_m,
                time_limit=capped_solve_limit(self.mip_time_limit, budget.seconds_left()),
            )
            extra["milp"] = encoder.solve_stats

            # The learned model is what this arm reports; the MILP supervises it
            # through pseudo-labels rather than replacing it. See
            # ``RosameIMilpRunner._model_from`` for why, and what changed.
            model = rosame.rosame_to_pddl()
            extra["milp_failed"] = not ok
            if not ok:
                print(f"  [{self.name}] MILP failed — the model is DL-only for this cell")

            if model and ":action" in model:
                return model, extra
            raise ValueError("Invalid ROSAME+MILP model")

        except Exception as e:
            print(f"  Warning: {self.name} learning failed: {e}")
            return None, extra


class RosameMilpRunner(RosameMilpBaseRunner):
    """Iterative variant: the paper's train/solve/pseudo-label loop.

    Runs on the pooled schedule only (the paper trains pooled batches);
    ``train_per_trajectory`` is fixed to False.
    """

    def __init__(
        self,
        epochs: int = 100,
        pre_mip_epochs: int = 50,
        mip_interval: int = 1,
        mip_traces: Optional[int] = None,
        agreement_stop: Optional[float] = LEGACY_AGREEMENT_STOP,
        mip_time_limit: int = DEFAULT_MIP_TIME_LIMIT,
        encoding_config: Optional[MilpEncodingConfig] = None,
        goal_mode: Optional[str] = None,
        milp_solver: str = "cp-sat-observed",
        snapshot_interval: Optional[int] = None,
        batch_size: Optional[int] = None,
        normalize_base_loss: bool = True,
        rosame_seed: Optional[int] = 8800,
        rosame_convergence: Optional[Mapping[str, object]] = None,
        gt_anchoring: Optional[GtAnchoring] = None,
        gt_setup: GtSetupOption = None,
    ) -> None:
        super().__init__(
            train_per_trajectory=False,
            epochs=epochs,
            mip_time_limit=mip_time_limit,
            encoding_config=encoding_config,
            goal_mode=goal_mode,
            milp_solver=milp_solver,
            snapshot_interval=snapshot_interval,
            batch_size=batch_size,
            normalize_base_loss=normalize_base_loss,
            rosame_seed=rosame_seed,
            rosame_convergence=rosame_convergence,
            gt_anchoring=gt_anchoring,
            gt_setup=gt_setup,
        )
        self.pre_mip_epochs = pre_mip_epochs
        self.mip_interval = mip_interval
        self.mip_traces = mip_traces
        self.agreement_stop = agreement_stop

    def run_params(self) -> Dict[str, object]:
        params = super().run_params()
        if self.agreement_stop != LEGACY_AGREEMENT_STOP:
            params["agreement_stop"] = self.agreement_stop
        return params

    @property
    def name(self) -> str:
        return "ROSAME_MILP_24"

    @property
    def display_name(self) -> str:
        return "ROSAME+MILP (24)"

    @property
    def uses_milp(self) -> bool:
        return True

    @property
    def color(self) -> str:
        return "#9085e9"

    def learn(
        self,
        domain_path: Path,
        prepared_trajectories: List[Tuple[Path, Path, Path]],
        work_dir: Path,
        timeout_seconds: int = 60,
    ) -> Tuple[Optional[str], Dict]:
        traj_paths = _setup_rosame_workspace(prepared_trajectories, work_dir)
        if not traj_paths:
            print(f"  [{self.name}] No valid trajectories, skipping")
            return None, {}

        extra: Dict = {
            **self.run_params(),
            "goal_mode": self.goal_mode,
            "gt_anchoring": self.gt_anchoring.value,
            "mip_time_limit": self.mip_time_limit,
            "milp_solver": self.milp_solver,
            "encoding_config": self.encoding_config.as_stats(),
            "pre_mip_epochs": self.pre_mip_epochs,
            "mip_interval": self.mip_interval,
            "mip_traces": self.mip_traces,
        }
        seed_everything(self.rosame_seed)
        budget = LearningBudget(timeout_seconds)
        try:
            partial_domain = DomainParser(domain_path, partial_parsing=True).parse_domain()
            rosame = MilpPORosame(str(domain_path), normalize_base_loss=self.normalize_base_loss)
            prepared = self._build_prepared(traj_paths, partial_domain)

            ps_domain, obs_t, n_gt_goals = self._build_milp_traces(
                partial_domain, prepared, self._original_problem_paths(prepared_trajectories),
                self._problem_stems(traj_paths),
            )
            extra["n_traces"] = len(obs_t)
            extra["n_gt_goals"] = n_gt_goals
            if not obs_t:
                raise ValueError("No usable traces for the MILP")

            def milp_round():
                round_obs_t = obs_t
                if self.mip_traces is not None and self.mip_traces < len(obs_t):
                    round_obs_t = random.sample(obs_t, self.mip_traces)
                obs_m = rosame_to_observation_m(rosame, ps_domain)
                encoder, ok = self._solve(
                    ps_domain, round_obs_t, obs_m,
                    time_limit=capped_solve_limit(self.mip_time_limit, budget.seconds_left()),
                )
                if not ok:
                    return {}, 0.0, encoder.solve_stats, None
                solution = encoder.action_model_sol()
                labels = extract_model_labels(rosame, ps_domain, solution)
                agreement = model_agreement(rosame, labels)
                return labels, agreement, encoder.solve_stats, solution

            snapshot = None
            if self.snapshot_interval is not None:
                snapshot = SnapshotWriter(
                    work_dir / "anytime_snapshots" / self.name,
                    interval=self.snapshot_interval,
                )
                extra["snapshot_interval"] = self.snapshot_interval

            start = time.perf_counter()
            tracker = self._tracker()
            try:
                report = rosame.learn_pooled_with_milp(
                    prepared,
                    milp_round,
                    epochs=self.epochs,
                    pre_mip_epochs=self.pre_mip_epochs,
                    mip_interval=self.mip_interval,
                    agreement_stop=self.agreement_stop,
                    snapshot=snapshot,
                    stop_check=self._stop_check(),
                    timeout_check=budget.exhausted,
                    tracker=tracker,
                    **({"batch_size": self.batch_size}
                       if self.batch_size is not None else {}),
                )
            finally:
                if snapshot is not None:
                    snapshot.close()
            tracker.restore(rosame.rosame)
            extra["loop_seconds"] = round(time.perf_counter() - start, 2)
            extra["milp_rounds"] = report["rounds"]
            extra["final_agreement"] = report["final_agreement"]
            for key in ("stop_reason", "epochs_run", "first_solve_epoch",
                        "best_epoch", "best_loss"):
                extra[key] = report[key]
            extra["agreement_stop"] = self.agreement_stop
            if report["losses"]:
                write_training_series(work_dir, self.name, {
                    key: report[key] for key in (
                        "stop_reason", "epochs_run", "first_solve_epoch", "best_epoch",
                        "best_loss", "losses", "base_losses", "ce_losses",
                    )
                })

            solution = report["final_solution"]
            if solution is None:
                # last-chance whole-fold solve before giving up on the MILP
                obs_m = rosame_to_observation_m(rosame, ps_domain)
                encoder, ok = self._solve(
                    ps_domain, obs_t, obs_m,
                    time_limit=capped_solve_limit(self.mip_time_limit, budget.seconds_left()),
                )
                extra.setdefault("milp_rounds", []).append(
                    {"epoch": "final_fallback", **encoder.solve_stats})
                solution = encoder.action_model_sol() if ok else None

            model = rosame.rosame_to_pddl()
            extra["milp_failed"] = solution is None
            if solution is None:
                print(f"  [{self.name}] MILP failed — the model is DL-only for this cell")

            if model and ":action" in model:
                return model, extra
            raise ValueError("Invalid ROSAME+MILP model")

        except Exception as e:
            print(f"  Warning: {self.name} learning failed: {e}")
            return None, extra


class RosameMilpTagRunner(RosameMilpRunner):
    """Iterative loop with the ``tag`` encoding rules.

    Same train/solve/pseudo-label loop as :class:`RosameMilpRunner`, but the
    MILP uses :meth:`MilpEncodingConfig.tag`: every schema must have >=1 add
    effect (no precondition requirement) and the redundant-add ban is dropped.
    """

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("encoding_config", MilpEncodingConfig.tag())
        super().__init__(**kwargs)

    # ``_instantiate`` filters kwargs against the visible signature, and
    # ``**kwargs`` is not visible, so the options this arm forwards are declared
    # here rather than inferred.
    __init__.__signature__ = inspect.signature(RosameMilpRunner.__init__)

    @property
    def name(self) -> str:
        return "ROSAME_MILP_24_TAG"

    @property
    def display_name(self) -> str:
        return "ROSAME+MILP (24, tag)"

    @property
    def color(self) -> str:
        return "#e98545"
