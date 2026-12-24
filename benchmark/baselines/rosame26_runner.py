"""ROSAME-I (26) baseline runner — the ICAPS-26 network, imaged, DL-only.

The fourth of the six ROSAME arms and the first that is not the ICAPS-24
network. It composes three pieces that already exist and adds no learning of its
own:

* :func:`~benchmark.baselines.rosame26_data.build_fold_batch` turns the fold into
  the padded tensors, the corpus-wide grounding and the head-column maps;
* :class:`~src.milp.rosame26_training.Rosame26Trainer` runs the loop, with no
  ``mip_repairer`` injected — which is what makes this arm DL-only and
  ``rosame_i_milp_26`` the same code with one;
* :func:`~src.milp.rosame26_emitter.emit_pddl` writes the learned schemas back in
  the reference domain's own argument order, guarded by
  :func:`~src.milp.rosame26_emitter.check_not_degenerate`.

WHAT DIFFERS FROM THE 24 ARM, and is not a matter of implementation, is the
table in ``rosame_i_26_fixing_PROCESS.md`` §4 Phase 4. Eight things move between
the two arms, and a 24-vs-26 delta is not an architecture comparison unless that
table travels with it. The two this file decides are named in
:data:`_EPOCHS` and :data:`_RESIZE`.

Simulation-mode cells have no images; the runner reports the skip and returns
``(None, {})`` so the harness records a null row, exactly as the 24 arm does.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

from pddl_plus_parser.lisp_parsers import DomainParser
from pddl_plus_parser.models import Domain

from benchmark.algorithm_adapters.best_checkpoint import BestModelTracker as _BestModelTracker
from benchmark.algorithm_adapters.anytime_snapshots import SnapshotWriter, TimeLimitSnapshot
from benchmark.algorithm_adapters.rosame_i_runner import AuthorResize
from benchmark.baselines.base_runner import BaselineRunner
from benchmark.baselines.image_fold_inputs import infer_bench_key, resolve_fold_inputs
from benchmark.baselines.regime import DegradationRegime
from benchmark.baselines.rosame_i_runner import (
    ResizeSpec,
    _RESIZE_FROM_TABLE,
    _resize_tag,
)
from benchmark.baselines.setup_option import (
    GtSetupOption,
    only_init_final,
    runner_gt_setup,
)
from src.milp.rosame26_budget import PER_EPOCH_DL_SECONDS, BudgetMode
from src.utils.torch_device import resolve_device

#: Epochs per domain, before the §1.2 pre-flight is allowed to lower it. 5000 is
#: the ICAPS-26 code default and is what gate 7 measures against *outside* the
#: cell timeout. 600 is the plan's conservative round number: it is not derived,
#: it is a ceiling the pre-flight lowers against the cell's actual budget, and
#: each row records the count it actually ran. Written per domain rather than
#: left to one constant so an off-default budget is visible where the experiment
#: is read.
_EPOCH_DEFAULT: int = 600
_EPOCHS: Dict[str, int] = {
    "blocksworld": 600,
    "hanoi": 600,
    "npuzzle": 600,
    "gripper": 600,
    "depot": 600,
}

#: The upstream batch size, in traces; a run at another size carries it in its label.
_BATCH_DEFAULT: int = 128

#: Epochs the timing probe runs before the budget is re-projected (§1.2). Small
#: enough to be a rounding error against the budget, large enough that build and
#: first-batch overhead do not dominate the per-epoch figure it yields.
_PROBE_EPOCHS: int = 20

#: Image resize, as the 24 arm's table. Kept equal to it on purpose: resolution
#: is one of the eight movable factors, and holding it fixed is what keeps the
#: 24-vs-26 delta about the network.
_RESIZE_DEFAULT: ResizeSpec = 64
_RESIZE: Dict[str, ResizeSpec] = {
    "blocksworld": 64,
    "hanoi": 64,
    "npuzzle": 64,
    "gripper": 64,
    "depot": 64,
}


#: ``Rosame26MipRepairer.rounds`` statuses that did not produce pseudo-labels.
_UNSOLVED_ROUND_STATUSES = frozenset({"NO_TRACES", "NO_SOLUTION"})


def choose_seed(losses: Mapping[int, float], degenerate: Mapping[int, str]) -> int:
    """The lowest-loss seed, preferring any seed that passed gate 4.

    A collapsed model is never chosen over a usable one, whatever its loss; when
    every seed collapsed the lowest-loss one is returned and the caller marks
    the row.
    """
    usable = [seed for seed in losses if seed not in degenerate]
    pool = usable or list(losses)
    return min(pool, key=lambda seed: losses[seed])


def _has_successful_round(mip_repairer) -> bool:
    """Whether the repairer has solved at least once; ``False`` for the DL-only arm."""
    rounds = getattr(mip_repairer, "rounds", None) or []
    return any(r.get("status") not in _UNSOLVED_ROUND_STATUSES for r in rounds)


class Rosame26BaselineRunner(BaselineRunner):
    """ROSAME-I (26): the ICAPS-26 network on images, without the MILP."""

    #: Row label before any suffix.
    _base_name: str = "ROSAME-I_26"

    def __init__(
        self,
        n_seeds: int = 1,
        device: Optional[str] = None,
        base_seed: int = 8800,
        resize: ResizeSpec = _RESIZE_FROM_TABLE,
        epochs: Optional[int] = None,
        batch_size: int = 128,
        budget_mode: str = BudgetMode.PREFLIGHT.value,
        gt_setup: GtSetupOption = None,
        norm_cache_dir: Optional[Path] = None,
        snapshot_seconds: Optional[float] = None,
        checkpoint_seconds: Optional[float] = None,
    ) -> None:
        """
        Args:
            checkpoint_seconds: Save the run's state at most this often, and
                resume from a saved state found in the work folder; ``None``
                does neither. One seed, and not in ``converge`` mode.
            norm_cache_dir: Where the corpus image statistic is cached when the
                corpus folder is not to be written; ``None`` caches beside it.
            snapshot_seconds: Also emit the model a run stopped at this many
                seconds would have emitted, as the report's ``extra_rows``
                entry tagged ``to=<seconds>``; the run goes on to its own end.
            gt_setup: The experiment's ground-truth setup. The network takes
                both endpoint states as inputs, so the arm runs only under
                ``init_final`` (or with no setup); :meth:`supports` gates it
                out of any other and :meth:`learn` raises there.
            n_seeds: Independent models trained under the one budget; upstream
                trains once. The one with the lowest final
                training loss is kept, as the 24 arm does. It multiplies the
                §1.2 projection, so the pre-flight sees it.
            device: Torch device; defaults to cuda when available. A named
                device this host cannot use raises here, before any data.
            base_seed: Seeds weight init and the loader's shuffle; seed ``i`` is
                ``base_seed + i``.
            resize: Explicit override, else the per-domain table.
            epochs: Explicit override, else the per-domain table. Gate 7 runs
                this at 5000, with ``respect_budget=False``.
            batch_size: Capped at the fold size by the trainer.
            budget_mode: One of :class:`~src.milp.rosame26_budget.BudgetMode`.
                ``preflight`` lets the §1.2 check lower ``epochs`` to fit the
                cell timeout (the grid's mode); ``fixed`` runs ``epochs``
                whatever the projection says (gate 7's control, outside the
                timeout); ``converge`` early-stops on a training-loss plateau
                with ``epochs`` as a ceiling, and is the only mode that emits
                the best-loss model rather than the final epoch's.

        Raises:
            ValueError: on an unknown ``budget_mode`` or ``gt_setup``, on
                ``snapshot_seconds`` or ``checkpoint_seconds`` in ``converge``
                mode, or on ``checkpoint_seconds`` with more than one seed.
        """
        self.gt_setup = runner_gt_setup(gt_setup)
        try:
            self.budget_mode = BudgetMode(budget_mode)
        except ValueError:
            raise ValueError(
                f"unknown budget_mode {budget_mode!r}; expected one of "
                f"{[m.value for m in BudgetMode]}"
            ) from None
        self.n_seeds = n_seeds
        self.device = None if device is None else resolve_device(device)
        self.base_seed = base_seed
        self.resize = resize
        self.epochs = epochs
        self.batch_size = batch_size
        self.norm_cache_dir = None if norm_cache_dir is None else Path(norm_cache_dir)
        if snapshot_seconds is not None and self.budget_mode is BudgetMode.CONVERGE:
            raise ValueError("snapshot_seconds is not defined for budget_mode 'converge'")
        self.snapshot_seconds = snapshot_seconds
        if checkpoint_seconds is not None and (
                self.budget_mode is BudgetMode.CONVERGE or n_seeds != 1):
            raise ValueError("checkpoint_seconds needs one seed and a budget_mode other than 'converge'")
        self.checkpoint_seconds = checkpoint_seconds
        self._bench_cache: Dict[Path, Tuple[str, Domain]] = {}

    # ------------------------------------------------------------- identity

    @property
    def name(self) -> str:
        return self._base_name

    @property
    def display_name(self) -> str:
        return "ROSAME-I (26)"

    @property
    def input_kind(self) -> str:
        return "imaged"

    @property
    def paper(self) -> str:
        return "26"

    @property
    def uses_milp(self) -> bool:
        return False

    @property
    def color(self) -> str:
        return "#7b4fb5"

    def supports(self, regime: DegradationRegime) -> Tuple[bool, str]:
        """Whether the arm's ``gt_setup`` gives both endpoint states it needs."""
        return only_init_final(self.gt_setup, self.name)

    def run_params(self) -> Dict[str, object]:
        return {} if self.gt_setup is None else {"gt_setup": self.gt_setup.value}

    def row_name(self, domain_path: Path) -> str:
        """Row label for this domain, carrying an off-default resize or budget."""
        bench, _ = self._bench_and_domain(domain_path)
        return f"{self._base_name}{self._suffix(bench)}"

    def _suffix(self, bench: str) -> str:
        """``__res=`` / ``__ep=`` for whatever this domain runs off-default; ``__bs=`` also beside a paper's resize.

        Keyed on the *effective* value, not on whether an override was passed:
        two budgets averaged under one row name is the failure the 24 arm's
        resize suffix exists to prevent, and an epoch sweep would repeat it.

        Note what is *not* suffixed: an epoch count the §1.2 pre-flight lowered.
        That is the configured budget meeting the cell's own timeout, the same
        for every arm, and it is recorded per row rather than in the label.
        Gate 7's control cell is a different arm — it opts out of the budget —
        and it is the configured count that labels it.
        """
        parts: List[str] = []
        if _resize_tag(self._resolve_resize(bench)) != _resize_tag(_RESIZE_DEFAULT):
            parts.append(f"__res={_resize_tag(self._resolve_resize(bench))}")
        if self._resolve_epochs(bench) != _EPOCH_DEFAULT:
            parts.append(f"__ep={self._resolve_epochs(bench)}")
        if self.budget_mode is not BudgetMode.PREFLIGHT:
            parts.append(f"__mode={self.budget_mode.value}")
        if self.batch_size != _BATCH_DEFAULT or isinstance(self._resolve_resize(bench), AuthorResize):
            parts.append(f"__bs={self.batch_size}")
        return "".join(parts)

    # ------------------------------------------------------------- settings

    def _bench_and_domain(self, domain_path: Path) -> Tuple[str, Domain]:
        """Parse ``domain_path`` and derive its bench key, memoized per instance."""
        key = Path(domain_path).resolve()
        if key not in self._bench_cache:
            partial_domain = DomainParser(domain_path, partial_parsing=True).parse_domain()
            self._bench_cache[key] = (
                infer_bench_key(domain_path, partial_domain),
                partial_domain,
            )
        return self._bench_cache[key]

    def _resolve_resize(self, bench: str) -> ResizeSpec:
        """Explicit override if given, else the per-domain table, else the default."""
        if self.resize is not _RESIZE_FROM_TABLE:
            return self.resize
        return _RESIZE.get(bench, _RESIZE_DEFAULT)

    def _resolve_epochs(self, bench: str) -> int:
        """Explicit override if given, else the per-domain table, else the default."""
        if self.epochs is not None:
            return int(self.epochs)
        return _EPOCHS.get(bench, _EPOCH_DEFAULT)

    def _budgeted_epochs(
        self, bench: str, timeout_seconds: float
    ) -> Tuple[int, Dict]:
        """The epoch count to run, and what the §1.2 pre-flight said about it.

        The configured count is a ceiling, not a derived constant: the pre-flight
        lowers it to whatever fits the cell, and the row records what actually
        ran. With ``respect_budget=False`` the count stands whatever the
        projection says — the control-cell setting.

        Returns:
            ``(epochs, projection report)``.
        """
        from src.milp.rosame26_budget import project

        requested = self._resolve_epochs(bench)
        projection = project(
            epochs=requested,
            # DL-only, so nothing solves and the DL term is the whole cost.
            pre_mip_epoch=requested,
            mip_interval=1,
            timeout_seconds=timeout_seconds,
            n_seeds=self.n_seeds,
        )
        report = {
            "mode": self.budget_mode.value,
            "requested_epochs": requested,
            "projected_seconds": projection.seconds,
            "budget_seconds": projection.budget,
            "fits": projection.fits,
        }
        if projection.fits or self.budget_mode is not BudgetMode.PREFLIGHT:
            return requested, report

        print(
            f"  [ROSAME-I 26] budget: {requested} epochs x {self.n_seeds} seed(s) "
            f"project to {projection.seconds:.0f} s, past the "
            f"{projection.budget:.0f} s of this cell's {timeout_seconds:.0f} s; "
            f"running {projection.max_epochs}"
        )
        return projection.max_epochs, report

    def _reprojected_epochs(
        self,
        bench: str,
        fold: object,
        epochs: int,
        timeout_seconds: float,
        run_dir: Path,
    ) -> Tuple[int, Dict]:
        """Time a short probe and re-project the budget against it (§1.2).

        The seeded per-epoch constant is one domain's, and the domains differ by
        roughly 2x, so it is slack by up to ~2.6x — the right direction for a
        refuse-to-start guard, the wrong one for an epoch budget. Timing
        :data:`_PROBE_EPOCHS` on this fold recovers the difference without a
        per-domain table.

        The probe is thrown away rather than continued: the trainer builds its
        own network per run and continuing one would mean a partially-trained
        seed 0, which the lowest-final-loss selection would then compare against
        fully-trained peers.

        Returns:
            ``(epochs, probe report)``. The count is only ever *raised* — a
            probe that finds the run more expensive than projected leaves the
            already-conservative count alone rather than shrinking a budget the
            pre-flight has agreed to.
        """
        from src.milp.rosame26_budget import reproject
        from src.milp.rosame26_training import Rosame26Trainer, default_parameters

        if (
            self.budget_mode is not BudgetMode.PREFLIGHT
            or epochs >= self._resolve_epochs(bench)
        ):
            return epochs, {"ran": False, "reason": "budget not binding"}

        start = time.perf_counter()
        try:
            parameters = default_parameters(
                domain=bench,
                domain_assets_root=fold.grounding.assets_root,
                epoch=_PROBE_EPOCHS,
                batch_size=self.batch_size,
                pre_mip_epoch=_PROBE_EPOCHS,
                device=self.device,
                seed=self.base_seed,
            )
            Rosame26Trainer(
                run_dir / "probe", parameters, mip_repairer=None
            ).train(fold.batch)
        except Exception as error:  # a probe failure is not a cell failure
            print(f"  [ROSAME-I 26] probe failed, keeping {epochs} epochs: {error}")
            return epochs, {"ran": False, "reason": str(error)}
        measured = time.perf_counter() - start

        projection = reproject(
            epochs=self._resolve_epochs(bench),
            measured_seconds=measured,
            measured_epochs=_PROBE_EPOCHS,
            pre_mip_epoch=self._resolve_epochs(bench),
            mip_interval=1,
            timeout_seconds=timeout_seconds,
            elapsed_seconds=measured * self.n_seeds,
            n_seeds=self.n_seeds,
        )
        probe = {
            "ran": True,
            "probe_epochs": _PROBE_EPOCHS,
            "probe_seconds": measured,
            "measured_per_epoch": measured / _PROBE_EPOCHS,
            "seeded_per_epoch": PER_EPOCH_DL_SECONDS,
            "reprojected_epochs": projection.max_epochs,
        }
        if projection.max_epochs <= epochs:
            return epochs, probe

        print(
            f"  [ROSAME-I 26] probe: {measured / _PROBE_EPOCHS:.3f} s/epoch "
            f"against the seeded {PER_EPOCH_DL_SECONDS:.3f}; raising "
            f"{epochs} epochs to {projection.max_epochs}"
        )
        return projection.max_epochs, probe

    def pre_mip_epoch(self, epochs: int) -> int:
        """The first epoch at which the MILP may run.

        ``>= epochs`` is upstream's own way of asking for a DL-only run
        (``network.py``'s gate never opens), which is what makes this arm and
        ``rosame_i_milp_26`` the same code.
        """
        return epochs

    def parameter_overrides(self) -> Dict:
        """Extra ``default_parameters`` entries a subclass needs. Empty here."""
        return {}

    def make_repairer(self, trainer, fold, bench: str, traces):
        """The solve collaborator, or ``None`` for a DL-only run.

        Called once per seed, after the trainer exists and before it trains, so
        an implementation may close over ``trainer.domain_model``.
        """
        return None

    def _stop_check(self, tracker: "_BestModelTracker", trainer_ref: Dict):
        """The per-epoch hook the trainer calls: track the best, then decide.

        Returns ``None`` outside ``converge`` mode, so ``preflight`` and
        ``fixed`` run their full epoch count and keep emitting the final model —
        which is what their already-recorded numbers mean.
        """
        if self.budget_mode is not BudgetMode.CONVERGE:
            return None

        from src.milp.rosame26_budget import has_converged

        # Index of the first epoch scored. 0 for the DL-only arm; for the MILP arm
        # it moves to the epoch after the first successful solve, where the
        # pseudo-label term joins the loss and shifts its scale.
        series_start = {"index": 0, "solved": False}

        def check(history: List[Dict[str, float]]) -> bool:
            # Bound here rather than before `train`: `domain_model` is created by
            # `build()` inside it, and this hook first fires after epoch 0.
            trainer = trainer_ref["trainer"]
            tracker.bind(trainer.domain_model)
            if not series_start["solved"] and _has_successful_round(trainer.mip_repairer):
                series_start["solved"] = True
                series_start["index"] = len(history)
                tracker.reset()
                return False
            losses = [float(record["total_loss"]) for record in history[series_start["index"]:]]
            if not losses:
                return False
            tracker.observe(losses[-1], len(history) - 1)
            return has_converged(losses)

        return check

    def _checkpoint_hooks(self, seed_dir: Path, clock: Dict[str, float], elapsed,
                          snapshot: Optional[TimeLimitSnapshot]) -> Dict:
        """The trainer's checkpoint arguments; empty when checkpointing is off.

        A resumed run's clock is moved back by the time the saved run had used,
        and its time-limit snapshot, if already taken, is not taken again.
        """
        if self.checkpoint_seconds is None:
            return {}

        def extra() -> Dict:
            return {"elapsed_seconds": elapsed(),
                    "snapshot": None if snapshot is None else snapshot.state()}

        def on_restored(state: Dict) -> None:
            clock["start"] = time.perf_counter() - state["elapsed_seconds"]
            clock["before_resume"] = state["elapsed_seconds"]
            if snapshot is not None and state.get("snapshot"):
                snapshot.restore(state["snapshot"])

        return {"checkpoint_path": seed_dir / "checkpoint.pt",
                "checkpoint_seconds": self.checkpoint_seconds,
                "checkpoint_extra": extra, "on_restored": on_restored}

    def _snapshot_check(self, snapshot: TimeLimitSnapshot, trainer_ref: Dict,
                        bench: str, partial_domain: Domain):
        """The per-epoch hook that captures the time-limited model; never stops the run."""
        import torch

        from src.milp.rosame26_emitter import emit_pddl

        def render() -> str:
            with torch.no_grad():
                return emit_pddl(trainer_ref["trainer"].domain_model, bench, partial_domain)

        def check(history: List[Dict[str, float]]) -> bool:
            snapshot.observe(len(history), render, loss=float(history[-1]["total_loss"]))
            return False

        return check

    def _snapshot_row(self, snapshot: TimeLimitSnapshot, report: Dict) -> Dict:
        """The ``extra_rows`` entry of the chosen seed's time-limited model.

        A run that ended before the limit has no snapshot: the entry then says
        the row is the final row's, and carries no model.
        """
        from src.milp.rosame26_emitter import (
            DegenerateModelError,
            check_not_degenerate,
            effect_counts,
            empty_schema_fraction,
        )

        carried = {key: report[key] for key in (
            "resize", "batch_size", "effective_batch_size", "steps_per_epoch", "n_traces",
            "base_seed", "device") if key in report}
        if not snapshot.captured:
            return {
                "label_tag": f"to={int(self.snapshot_seconds)}",
                "model": None,
                "same_as_final": True,
                "algorithm_specific": dict(
                    carried, time_limit_seconds=self.snapshot_seconds, reached_limit=False,
                    ran_epochs=len(report["loss_history"]), stop_reason=report["stop_reason"],
                    training_seconds=report["training_seconds"]),
            }
        counts = effect_counts(snapshot.text)
        try:
            check_not_degenerate(snapshot.text)
            is_degenerate = False
        except DegenerateModelError:
            is_degenerate = True
        return {
            "label_tag": f"to={int(self.snapshot_seconds)}",
            "model": snapshot.text,
            "same_as_final": False,
            "learning_time_seconds": snapshot.elapsed_at_capture,
            "algorithm_specific": dict(
                carried, time_limit_seconds=self.snapshot_seconds, reached_limit=True,
                ran_epochs=snapshot.epochs, stop_reason="timeout",
                training_seconds=snapshot.elapsed_at_capture, effect_counts=counts,
                empty_schema_fraction=empty_schema_fraction(counts), degenerate=is_degenerate,
                loss_history=report["loss_history"][: snapshot.epochs]),
        }

    # ---------------------------------------------------------------- learn

    def learn(
        self,
        domain_path: Path,
        prepared_trajectories: List[Tuple[Path, Path, Path]],
        work_dir: Path,
        timeout_seconds: int = 60,
    ) -> Tuple[Optional[str], Dict]:
        """Train one fold over ``n_seeds`` models and return the best one's domain.

        The kept seed is the one with the lowest final *training* loss, which
        never touches test data — the 24 arm's selection rule.

        Returns:
            ``(pddl string | None, report)``. ``None`` on a simulation-mode cell,
            a budget that fits no epoch at all, or when every seed's training
            failed; all are reported rather than raised, so one bad cell does not
            kill a grid. A model that fails gate 4 is still returned, with
            ``degenerate`` set on the report, so the cell scores a row rather
            than leaving a hole; a seed that passed the gate is preferred.

        Raises:
            ValueError: under a ``gt_setup`` other than ``init_final``.
        """
        supported, reason = only_init_final(self.gt_setup, self.name)
        if not supported:
            raise ValueError(reason)
        bench, partial_domain = self._bench_and_domain(domain_path)
        resolved = resolve_fold_inputs(partial_domain, prepared_trajectories, bench)
        if not resolved:
            print("  [ROSAME-I 26] skipping: no images (simulation-mode cell?)")
            return None, {}

        # Imported lazily so a torch-less environment can still import the registry.
        from benchmark.baselines.rosame26_data import build_fold_batch
        from src.milp.rosame26_emitter import (
            DegenerateModelError,
            check_not_degenerate,
            effect_counts,
            emit_pddl,
            empty_schema_fraction,
        )
        from src.milp.rosame26_training import (
            CheckpointRestoreError,
            Rosame26Trainer,
            default_parameters,
        )

        run_dir = Path(work_dir) / "baseline_models" / self.name
        run_dir.mkdir(parents=True, exist_ok=True)

        epochs, budget = self._budgeted_epochs(bench, timeout_seconds)
        if epochs < 1:
            print(f"  [ROSAME-I 26] skipping: no epoch fits {timeout_seconds:.0f} s")
            return None, {"budget": budget}

        clock = {"start": time.perf_counter(), "before_resume": 0.0}

        def elapsed() -> float:
            return time.perf_counter() - clock["start"]

        def timeout_check() -> bool:
            return elapsed() > timeout_seconds

        def seconds_left() -> float:
            return max(0.0, timeout_seconds - elapsed())

        fold = build_fold_batch(
            resolved,
            partial_domain,
            bench,
            assets_root=run_dir / "grounding",
            resize=self._resolve_resize(bench),
            stats_cache_dir=self.norm_cache_dir,
        )
        effective_batch = min(self.batch_size, len(fold.kept))

        report: Dict = {
            "epochs": epochs,
            "budget": budget,
            "resize": self._resolve_resize(bench),
            "batch_size": self.batch_size,
            "effective_batch_size": effective_batch,
            "steps_per_epoch": -(-len(fold.kept) // effective_batch),
            "n_seeds": self.n_seeds,
            "base_seed": self.base_seed,
            "n_traces": len(fold.kept),
            "kept_traces": fold.kept,
            "dropped_traces": fold.dropped,
            "prop_dim": len(fold.grounding.proposition_index),
            "action_dim": len(fold.grounding.action_index),
            "timeout_seconds": timeout_seconds,
        }

        epochs, probe = self._reprojected_epochs(
            bench, fold, epochs, timeout_seconds, run_dir
        )
        report["epochs"] = epochs
        report["budget"] = dict(budget, probe=probe)

        seed_losses: Dict[int, float] = {}
        seed_models: Dict[int, str] = {}
        seed_counts: Dict[int, Dict[str, int]] = {}
        seed_histories: Dict[int, List[Dict[str, float]]] = {}
        seed_stops: Dict[int, Dict] = {}
        seed_rounds: Dict[int, List[Dict]] = {}
        degenerate: Dict[int, str] = {}
        skipped_seeds: List[int] = []
        seed_snapshots: Dict[int, TimeLimitSnapshot] = {}

        for index in range(self.n_seeds):
            seed = self.base_seed + index
            if seed_models and timeout_check():
                skipped_seeds.append(seed)
                continue
            parameters = default_parameters(
                domain=bench,
                domain_assets_root=fold.grounding.assets_root,
                epoch=epochs,
                batch_size=self.batch_size,
                pre_mip_epoch=self.pre_mip_epoch(epochs),
                device=self.device,
                seed=seed,
            )
            parameters.update(self.parameter_overrides())
            tracker = _BestModelTracker(self.budget_mode is BudgetMode.CONVERGE)
            trainer_ref: Dict = {}
            epoch_hook = self._stop_check(tracker, trainer_ref)
            if self.snapshot_seconds is not None:
                seed_snapshots[seed] = TimeLimitSnapshot(
                    SnapshotWriter(run_dir / f"seed_{seed}" / "time_snapshots"),
                    self.snapshot_seconds,
                    elapsed=elapsed,
                )
                epoch_hook = self._snapshot_check(
                    seed_snapshots[seed], trainer_ref, bench, partial_domain
                )
            trainer = Rosame26Trainer(
                run_dir / f"seed_{seed}",
                parameters,
                mip_repairer=None,
                stop_check=epoch_hook,
                timeout_check=timeout_check,
                seconds_left=seconds_left,
                **self._checkpoint_hooks(run_dir / f"seed_{seed}", clock, elapsed,
                                         seed_snapshots.get(seed)),
            )
            trainer_ref["trainer"] = trainer
            trainer.on_built = lambda built: setattr(
                built, "mip_repairer", self.make_repairer(built, fold, bench, resolved)
            )
            try:
                history = trainer.train(fold.batch)
            except CheckpointRestoreError:
                raise
            except Exception as error:  # keep one bad seed from killing the cell
                print(f"  [ROSAME-I 26] seed {seed} failed: {error}")
                continue

            # Only "converge" restores a checkpoint; the other two modes emit the
            # final epoch, which is what their recorded numbers already mean.
            tracker.restore(trainer.domain_model)
            model = emit_pddl(trainer.domain_model, bench, partial_domain)
            (run_dir / f"seed_{seed}" / "model.pddl").write_text(model)
            seed_counts[seed] = effect_counts(model)
            try:
                check_not_degenerate(model)
            except DegenerateModelError as error:
                # Gate 4, per seed: recorded, not dropped.
                print(f"  [ROSAME-I 26] seed {seed} gate 4: {error}")
                degenerate[seed] = str(error)

            seed_losses[seed] = (
                tracker.best_loss
                if tracker.best_loss is not None
                else float(history[-1]["total_loss"])
            )
            seed_models[seed] = model
            seed_histories[seed] = history
            rounds = getattr(trainer.mip_repairer, "rounds", None)
            if rounds:
                seed_rounds[seed] = rounds
            if trainer.checkpoint_path is not None:
                trainer.checkpoint_path.unlink(missing_ok=True)
            seed_stops[seed] = {
                "resumed_from_epoch": trainer.resumed_from_epoch,
                "stop_reason": trainer.stop_reason,
                "stopped_early": trainer.stopped_early,
                "ran_epochs": len(history),
                "emitted_epoch": tracker.best_epoch
                if tracker.best_epoch is not None
                else len(history) - 1,
            }

        report.update(self.run_params())
        report["training_seconds"] = elapsed()
        if clock["before_resume"]:
            report["elapsed_before_resume_seconds"] = clock["before_resume"]
        report["device"] = default_parameters(
            domain=bench,
            domain_assets_root=fold.grounding.assets_root,
            epoch=epochs,
            device=self.device,
        )["device"]
        if degenerate:
            report["degenerate_seeds"] = degenerate
        if skipped_seeds:
            report["skipped_seeds_timeout"] = skipped_seeds

        if not seed_models:
            print("  [ROSAME-I 26] no seed produced a model")
            return None, report

        chosen = choose_seed(seed_losses, degenerate)
        history = seed_histories[chosen]
        losses = [float(record["total_loss"]) for record in history]
        best = min(losses)
        report.update(
            seeds=seed_losses,
            chosen_seed=chosen,
            chosen_final_loss=seed_losses[chosen],
            effect_counts=seed_counts[chosen],
            empty_schema_fraction=empty_schema_fraction(seed_counts[chosen]),
            degenerate=chosen in degenerate,
            loss_history=history,
            best_loss=best,
            best_loss_epoch=losses.index(best),
            stop_reason=seed_stops[chosen]["stop_reason"],
        )
        if seed_stops:
            report["early_stopping"] = seed_stops
        if seed_rounds:
            report["milp_rounds"] = seed_rounds
        if self.snapshot_seconds is not None:
            report["extra_rows"] = [self._snapshot_row(seed_snapshots[chosen], report)]
        (run_dir / "model.pddl").write_text(seed_models[chosen])
        return seed_models[chosen], report
