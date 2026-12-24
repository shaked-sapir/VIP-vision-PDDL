"""ROSAME-I baseline runner (imaged mode only).

Trains the joint CV + ROSAME model (:class:`RosameI_Runner`) directly from each
trajectory's *state images*, using the observed action sequence and the GT final
state as supervision — never the (VLM-inferred / degraded) trajectory states.
This is the ICAPS-24 ROSAME-I baseline; see
``docs/rosame-i-implementation-plan.md`` for the full design.

Under a ``gt_setup`` the endpoint anchors follow the setup instead
(:func:`as_prepared_problem`): the final-state anchor is the GT final state
when the setup gives it and the degraded trajectory's own last state otherwise,
and the GT initial state is anchored when the setup gives it.

Traces are trained pooled, one shuffled pass over all of them per epoch, as in
ICAPS-24 ``train.py``. To mitigate small-data variance, ``n_seeds`` independent
models are trained and the one with the lowest final training loss is kept (a
selection rule that never touches test data).

On simulation-mode cells (no images on disk) the runner emits a clear skip
message and returns ``(None, {})`` so the harness records a null row.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pddl_plus_parser.lisp_parsers import DomainParser
from pddl_plus_parser.models import Domain

from benchmark.algorithm_adapters.best_checkpoint import BestModelTracker
from benchmark.algorithm_adapters.endpoint_anchors import EndpointAnchors
from benchmark.algorithm_adapters.rosame_i_runner import AuthorResize
from benchmark.baselines.base_runner import BaselineRunner
from benchmark.baselines.setup_option import GtSetupOption, runner_gt_setup
from src.utils.gt_setup import GtSetup
from src.milp.loss_convergence import LossConvergenceRule
from src.utils.torch_device import resolve_device
from benchmark.baselines.image_fold_inputs import (
    ResolvedTrace,
    infer_bench_key,
    resolve_fold_inputs,
)

# An image resize setting: shorter-edge int, explicit (h, w), or None for native.
ResizeSpec = Union[int, Sequence[int], None, AuthorResize]

# Paper per-domain defaults (epochs, lambda_, gamma), keyed by our bench names.
_HYPERPARAMS: Dict[str, Dict[str, float]] = {
    "blocksworld": {"epochs": 100, "lambda_": 0.2, "gamma": 10},
    "hanoi": {"epochs": 70, "lambda_": 0.2, "gamma": 10},
    "npuzzle": {"epochs": 300, "lambda_": 0.4, "gamma": 10},
    "gripper": {"epochs": 100, "lambda_": 0.2, "gamma": 10},
    "depot": {"epochs": 100, "lambda_": 0.2, "gamma": 10},
}
_DEFAULT_HYPERPARAMS = {"epochs": 100, "lambda_": 0.2, "gamma": 10}

# Domains whose renderings are horizontal-flip invariant (paper augments these).
_AUGMENT_DOMAINS = {"blocksworld"}

# Per-domain image resize, applied by every pixel arm (ROSAME-I, ROSAME-I+MILP).
# Written out per domain rather than left to a code default: resolution is an
# experimental variable here, so it belongs where the experiment is read.
#   int          -> Resize(n), shorter edge, aspect PRESERVED (ICAPS-24 form)
#   (h, w)       -> Resize((h, w)), forced, aspect distorted -- torchvision order
#                   is (height, width), not (width, height)
#   None         -> no resize, native size (ICAPS-26 form)
# An entry differing from _RESIZE_DEFAULT suffixes that domain's row name; a new
# suffix needs a matching key in benchmark/evaluation/cfm/dashboard_config.yaml
# or the series will not render.
# See docs/rosame-i-milp-26-implementation-plan.md §4.6 / §4.6.1.
_RESIZE_DEFAULT: ResizeSpec = 64
_RESIZE: Dict[str, ResizeSpec] = {
    "blocksworld": 64,
    "hanoi": 64,
    "npuzzle": 64,
    "gripper": 64,
    "depot": 64,  # candidate for 224 -- see docs/algorithm_comparison_analysis.md §5.1
}

class _ResizeFromTable:
    """Sentinel: "no explicit override, use the per-domain table".

    A bare ``object()`` is **not** usable here: ``backfill_baseline`` forwards
    this value to a ``ProcessPoolExecutor`` worker, and pickling a plain
    ``object()`` yields a *different* instance on the far side, so the ``is``
    check silently fails and the sentinel itself is passed on as a resize value.
    This singleton round-trips through pickle to the same instance.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __reduce__(self):
        return (_ResizeFromTable, ())

    def __repr__(self) -> str:
        return "RESIZE_FROM_TABLE"


_RESIZE_FROM_TABLE = _ResizeFromTable()


def _resize_tag(resize: ResizeSpec) -> str:
    """Canonical form of a resize setting (``64``, ``64x96``, ``native``, ``icaps26-64x64``).

    Doubles as the equality test between two settings: tags compare equal iff
    the settings name the same torchvision operation, so ``(64, 64)`` and
    ``[64, 64]`` agree while ``64`` and ``[64, 64]`` — a preserved aspect ratio
    versus a forced square — do not.
    """
    if resize is None:
        return "native"
    if isinstance(resize, AuthorResize):
        return resize.tag
    if isinstance(resize, int):
        return str(resize)
    return "x".join(str(int(v)) for v in resize)


class RosameIBaselineRunner(BaselineRunner):
    """ROSAME-I (imaged-mode CV + ROSAME) baseline."""

    #: Row label before the resize suffix is appended.
    _base_name: str = "ROSAME-I_24"

    def __init__(
        self,
        n_seeds: int = 1,
        device: Optional[str] = None,
        base_seed: int = 8800,
        resize: ResizeSpec = _RESIZE_FROM_TABLE,
        rosame_convergence: Optional[Mapping[str, object]] = None,
        epochs: Optional[int] = None,
        gt_setup: GtSetupOption = None,
    ) -> None:
        """
        Args:
            n_seeds: Independent models trained under the one budget; the lowest
                final training loss is kept. Upstream trains once.
            device: Torch device; ``None`` autodetects. A named device that this
                host cannot use raises here, before any data is prepared.
            epochs: Overrides the per-domain ICAPS-24 epoch count. ``None``
                keeps the paper's table; an off-default value labels the row.
            gt_setup: The experiment's ground-truth setup; ``None`` anchors the
                GT final state only. The row label does not carry it.
        """
        self.gt_setup = runner_gt_setup(gt_setup)
        self.n_seeds = n_seeds
        self.device = None if device is None else resolve_device(device, prefer_mps=True)
        self.base_seed = base_seed
        self.resize = resize
        self.epochs = epochs
        self.convergence_rule = LossConvergenceRule.from_config(rosame_convergence)
        self._bench_cache: Dict[Path, Tuple[str, Domain]] = {}

    def run_params(self) -> Dict[str, object]:
        params: Dict[str, object] = {}
        if self.convergence_rule is not None:
            params["rosame_convergence"] = self.convergence_rule.as_stats()
        if self.gt_setup is not None:
            params["gt_setup"] = self.gt_setup.value
        return params

    def _stop_check(self) -> Optional[Callable[[List[float]], bool]]:
        """The loop's stop hook: the plateau rule, or ``None`` when it is off."""
        return None if self.convergence_rule is None else self.convergence_rule.converged

    def _tracker(self) -> BestModelTracker:
        """Best-loss checkpointing per seed, active only when the rule is on."""
        return BestModelTracker(active=self.convergence_rule is not None)

    def _bench_and_domain(self, domain_path: Path) -> Tuple[str, Domain]:
        """Parse ``domain_path`` and derive its bench key, memoized per instance.

        The single derivation shared by :meth:`row_name` and :meth:`learn`, so a
        row can never be labelled for one domain's resolution and trained at
        another's.
        """
        key = Path(domain_path).resolve()
        if key not in self._bench_cache:
            partial_domain = DomainParser(domain_path, partial_parsing=True).parse_domain()
            self._bench_cache[key] = (
                infer_bench_key(domain_path, partial_domain), partial_domain,
            )
        return self._bench_cache[key]

    def _resolve_resize(self, bench: str) -> ResizeSpec:
        """Explicit override if given, else the per-domain table, else the default."""
        if self.resize is not _RESIZE_FROM_TABLE:
            return self.resize
        return _RESIZE.get(bench, _RESIZE_DEFAULT)

    def _resize_suffix(self, bench: str) -> str:
        """``__res=<tag>`` when this domain's effective resize is off-default.

        Keyed on the effective value rather than on whether an override was
        passed: a per-domain table entry that diverges from ``_RESIZE_DEFAULT``
        must be labelled just as an override is, or two resolutions end up
        averaged under one row name -- the failure the ``__gt=none`` suffix rule
        exists to prevent.
        """
        tag = _resize_tag(self._resolve_resize(bench))
        if tag == _resize_tag(_RESIZE_DEFAULT):
            return ""
        return f"__res={tag}"

    def _epochs(self, bench: str) -> int:
        """The epoch count this domain trains for: the override, else the table."""
        if self.epochs is not None:
            return self.epochs
        return int(_HYPERPARAMS.get(bench, _DEFAULT_HYPERPARAMS)["epochs"])

    def _epoch_suffix(self, bench: str) -> str:
        """``__ep=<n>`` when this domain's epoch count is off the paper's table."""
        table = int(_HYPERPARAMS.get(bench, _DEFAULT_HYPERPARAMS)["epochs"])
        return "" if self._epochs(bench) == table else f"__ep={self._epochs(bench)}"

    def row_name(self, domain_path: Path) -> str:
        """Row label for this domain, carrying an off-default resize or epoch count."""
        bench, _ = self._bench_and_domain(domain_path)
        return f"{self._base_name}{self._resize_suffix(bench)}{self._epoch_suffix(bench)}"

    @property
    def name(self) -> str:
        return self._base_name

    @property
    def display_name(self) -> str:
        return "ROSAME-I (24)"

    @property
    def input_kind(self) -> str:
        return "imaged"

    @property
    def paper(self) -> str:
        return "24"

    @property
    def uses_milp(self) -> bool:
        return False

    @property
    def color(self) -> str:
        return "#d55181"

    # ------------------------------------------------------------------ learn

    def learn(
        self,
        domain_path: Path,
        prepared_trajectories: List[Tuple[Path, Path, Path]],
        work_dir: Path,
        timeout_seconds: int = 60,
    ) -> Tuple[Optional[str], Dict]:
        bench, partial_domain = self._bench_and_domain(domain_path)
        hp = _HYPERPARAMS.get(bench, _DEFAULT_HYPERPARAMS)
        augment = bench in _AUGMENT_DOMAINS
        resize = self._resolve_resize(bench)

        prepared_problems, _gt_paths = self._resolve_inputs(
            partial_domain, prepared_trajectories, bench
        )
        if not prepared_problems:
            print("  [ROSAME-I] skipping: no images (simulation-mode cell?)")
            return None, {}

        # Imported lazily so a torch-less environment can still import the registry.
        from benchmark.algorithm_adapters.rosame_i_runner import RosameI_Runner

        start = time.perf_counter()

        def timeout_check() -> bool:
            return (time.perf_counter() - start) > timeout_seconds

        seed_losses: Dict[int, float] = {}
        seed_models: Dict[int, str] = {}
        seed_stops: Dict[int, Dict[str, object]] = {}
        skipped_seeds: List[int] = []

        for i in range(self.n_seeds):
            seed = self.base_seed + i
            if seed_models and timeout_check():
                skipped_seeds.append(seed)
                continue
            tracker = self._tracker()
            try:
                runner = RosameI_Runner(
                    str(domain_path), device=self.device, seed=seed, resize=resize
                )
                final_loss = runner.learn_full(
                    prepared_problems,
                    epochs=self._epochs(bench),
                    gamma=float(hp["gamma"]),
                    lambda_=float(hp["lambda_"]),
                    augment=augment,
                    timeout_check=timeout_check,
                    stop_check=self._stop_check(),
                    tracker=tracker,
                )
            except Exception as e:  # keep one bad seed from killing the cell
                print(f"  [ROSAME-I] seed {seed} failed: {e}")
                continue

            if final_loss is None:
                continue
            model = runner.to_pddl()
            if not model or ":action" not in model:
                print(f"  [ROSAME-I] seed {seed}: invalid model, skipping")
                continue

            if tracker.best_loss is not None:
                final_loss = tracker.best_loss
            seed_stops[seed] = runner.training_report.as_stats()
            seed_losses[seed] = final_loss
            seed_models[seed] = model
            seed_dir = Path(work_dir) / "baseline_models" / self.name / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            (seed_dir / "model.pddl").write_text(model)

        if not seed_models:
            print("  [ROSAME-I] no seed produced a valid model")
            return None, {}

        chosen = min(seed_losses, key=seed_losses.get)
        extra_info: Dict = {
            "seeds": seed_losses,
            "chosen_seed": chosen,
            "chosen_final_loss": seed_losses[chosen],
            # Distinguishes these rows from ones written before the continual
            # schedule was removed, which carry "train_per_trajectory": true.
            "schedule": "pooled",
            "resize": resize,
            "epochs": self._epochs(bench),
            "n_seeds": self.n_seeds,
            **self.run_params(),
            **seed_stops[chosen],
            "seed_stops": seed_stops,
        }
        if skipped_seeds:
            extra_info["skipped_seeds_timeout"] = skipped_seeds
        return seed_models[chosen], extra_info

    # ------------------------------------------------------------------ inputs

    def _resolve_inputs(
        self,
        partial_domain: Domain,
        prepared_trajectories: List[Tuple[Path, Path, Path]],
        bench: str,
    ) -> Tuple[List[Tuple[object, ...]], List[Path]]:
        """The fold walk, in the tuple shape ``RosameI_Runner`` consumes.

        Returns:
            ``(prepared_problems, gt_trajectory_paths)``, the latter positionally
            aligned with the former and holding each trace's GT trajectory.
            Without a ``gt_setup`` the GT *init* state that
            :func:`resolve_fold_inputs` also returns is dropped.
        """
        resolved = resolve_fold_inputs(
            partial_domain, prepared_trajectories, bench,
            with_observed_final=reads_observed_final(self.gt_setup),
        )
        return (
            [as_prepared_problem(trace, self.gt_setup) for trace in resolved],
            [trace.gt_trajectory_path for trace in resolved],
        )


def reads_observed_final(gt_setup: Optional[GtSetup]) -> bool:
    """Whether a setup's final-state anchor is the degraded trajectory's own last state."""
    return gt_setup is not None and not gt_setup.gives_final


def as_prepared_problem(
    trace: ResolvedTrace, gt_setup: Optional[GtSetup] = None
) -> Tuple[object, ...]:
    """A :class:`ResolvedTrace` in the positional shape the ICAPS-24 adapter takes.

    Without a setup: ``(problem, image_paths, action_strings, GT final atoms)``.
    Under a setup the fourth element is the final-state anchor's true atoms —
    the GT final state when the setup gives it, the trajectory's own last state
    otherwise — and a fifth :class:`EndpointAnchors` carries that state's
    unknown atoms and, when the setup gives it, the GT initial state.

    Raises:
        ValueError: if the setup needs the trajectory's own last state and the
            trace was resolved without it.
    """
    head = (trace.problem, trace.image_paths, trace.action_strings)
    if gt_setup is None:
        return (*head, trace.gt_final_predicates)

    init = tuple(trace.gt_init_predicates) if gt_setup.gives_init else None
    if gt_setup.gives_final:
        return (*head, trace.gt_final_predicates, EndpointAnchors(init_predicates=init))
    if trace.observed_final is None:
        raise ValueError(
            f"gt_setup '{gt_setup.value}' anchors the trajectory's own last state, "
            f"which '{trace.problem_name}' was resolved without"
        )
    return (
        *head,
        trace.observed_final.positive,
        EndpointAnchors(
            final_unknown=tuple(trace.observed_final.unknown), init_predicates=init
        ),
    )
