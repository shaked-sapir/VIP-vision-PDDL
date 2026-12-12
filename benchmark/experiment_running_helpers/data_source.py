"""
Data source abstraction for benchmark experiments.

Separates *where observations come from* from *which algorithm learns from them*.
Two concrete implementations:

  ImageDataSource     — reads pre-generated .trajectory / .masking_info files
                        produced by the real image pipeline (data_generator.py).
  SimulatedDataSource — builds Observation objects in-memory by injecting
                        synthetic masking + noise into ground-truth trajectories.

Both expose the same two-method interface so run_single_fold() is data-source-agnostic:

    data_source.setup(problem_dirs, domain_ref_path, gt_rate_percentages, frame_axiom_mode)
    prepared, pre_built_obs, gt_indices = data_source.prepare(
        selected_pool, num_trajectories, gt_rate, fold, output_dir
    )

Both guarantee the same contract: ``prepared_trajectories`` always point at real,
on-disk degraded (masked + flipped) files. ``ImageDataSource`` reads pre-generated
files; ``SimulatedDataSource`` persists its in-memory degraded observations to
``output_dir/original_observations/`` so the learner and the baselines consume
byte-identical data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from pddl_plus_parser.models import Observation

from benchmark.experiment_running_helpers.cleaned_trajectories import save_fold_observations
from benchmark.experiment_running_helpers.simulated_data_utils import (
    build_gt_trajectory_lookup,
    prepare_simulated_observations,
    select_simulated_gt_trajectories,
)
from benchmark.experiment_running_helpers.trajectory_utils import (
    pregenerate_all_gt_frame_axiom_files,
    prepare_fold_trajectories,
)
from src.observation_degradation.masking import MaskingType
from src.observation_degradation.noising import NoisingType
from src.utils.gt_setup import GtSetup
from src.utils.corpus_layout import GT_SUBPATH, corpus_root

# Type alias: (trajectory_path, masking_path, problem_pddl_path, gt_state_indices)
PreparedTrajectory = Tuple[Path, Path, Path, Set[int]]

PrepareResult = Tuple[
    List[PreparedTrajectory],            # prepared_trajectories
    Optional[List[Observation]],         # pre_built_observations (None for file-based)
    Optional[Dict[int, Set[int]]],       # gt_source_indices (None for file-based)
]


class DataSource(ABC):
    """Abstract base for experiment data sources."""

    @abstractmethod
    def setup(
        self,
        problem_dirs: List[Path],
        domain_ref_path: Path,
        gt_rate_percentages: List[int],
        frame_axiom_mode: str,
    ) -> None:
        """One-time pre-experiment setup (called once before the fold loop)."""

    @abstractmethod
    def prepare(
        self,
        selected_pool: List[Path],
        num_trajectories: int,
        gt_rate: int,
        fold: int,
        output_dir: Path,
    ) -> PrepareResult:
        """Prepare observations for one fold.

        Args:
            output_dir: The fold's working directory. Used by sources that must
                persist their degraded data to disk (so ``prepared_trajectories``
                point at real files). File-based sources may ignore it.

        Returns:
            prepared_trajectories: List of (traj_path, masking_path, pddl_path, gt_indices),
                always pointing at real on-disk degraded files.
            pre_built_observations: Pre-built Observation objects, or None when
                observations should be loaded from prepared_trajectories by the
                learning helper.
            gt_source_indices: Explicit GT index map, or None to derive from
                prepared_trajectories in the learning helper.
        """

    @property
    def gt_lookup(self) -> Optional[Dict[str, Path]]:
        """``{problem: GT .trajectory}`` a fold's observations are measured against.

        ``None`` when the source records no realised corruption per fold. Both
        sources here do: an image fold carries no nominal rate, and a simulated
        fold's nominal rate is not the one in its data, so the measured one is
        what ``fold_info.json`` records (see ``fold_corruption.py``).
        """
        return None

    @property
    def gt_root(self) -> Optional[Path]:
        """The ``gt_trajectories/`` folder behind :attr:`gt_lookup`, or ``None``."""
        return None


class ImageDataSource(DataSource):
    """Reads pre-generated trajectory files produced by the image pipeline.

    setup() pre-generates all GT + frame-axiom files on disk (once) and binds
    the corpus's ``gt_trajectories/`` so each fold's realised corruption can
    be measured. prepare() loads the correct subset for a given fold/gt_rate.
    """

    def __init__(self, gt_setup: GtSetup = GtSetup.INIT) -> None:
        """Args:
            gt_setup: Which endpoint states of each trajectory are prepared as
                ground truth.
        """
        self.gt_setup = gt_setup
        self._gt_root: Optional[Path] = None
        self._gt_lookup: Optional[Dict[str, Path]] = None

    def setup(
        self,
        problem_dirs: List[Path],
        domain_ref_path: Path,
        gt_rate_percentages: List[int],
        frame_axiom_mode: str,
    ) -> None:
        pregenerate_all_gt_frame_axiom_files(
            problem_dirs, domain_ref_path, gt_rate_percentages, frame_axiom_mode,
            gt_setup=self.gt_setup,
        )
        if problem_dirs:
            self._gt_root = corpus_root(problem_dirs[0]) / GT_SUBPATH
            self._gt_lookup = build_gt_trajectory_lookup(
                sorted(self._gt_root.glob("*/*.trajectory"))
            )

    @property
    def gt_lookup(self) -> Optional[Dict[str, Path]]:
        return self._gt_lookup

    @property
    def gt_root(self) -> Optional[Path]:
        return self._gt_root

    def prepare(
        self,
        selected_pool: List[Path],
        num_trajectories: int,
        gt_rate: int,
        fold: int,
        output_dir: Path,
    ) -> PrepareResult:
        # File-based sources already point at real on-disk degraded files.
        prepared = prepare_fold_trajectories(selected_pool, num_trajectories, gt_rate)
        return prepared, None, None


class SimulatedDataSource(DataSource):
    """Builds observations in-memory by injecting noise into GT trajectories.

    setup() is a no-op — no disk pre-generation is needed.
    prepare() loads GT trajectory files and applies synthetic masking + noise
    on the fly for each fold, using fold-offset seeds for reproducibility.
    The endpoint states ``gt_setup`` gives are left as ground truth; a fold's
    realised corruption is measured against the same GT trajectories.
    """

    def __init__(
        self,
        gt_trajectory_paths: List[Path],
        masking_strategy: MaskingType = MaskingType.PERCENTAGE,
        masking_p: float = 0.4,
        noising_strategy: NoisingType = NoisingType.PERCENTAGE,
        noising_p: float = 0.15,
        seed: int = 42,
        gt_setup: GtSetup = GtSetup.INIT,
    ) -> None:
        """Args:
            gt_setup: Which endpoint states of each trajectory stay ground
                truth. The initial state must be one of them.

        Raises:
            ValueError: if ``gt_setup`` does not give the initial state.
        """
        if not gt_setup.gives_init:
            raise ValueError(
                f"SimulatedDataSource needs a gt_setup that gives the initial state; "
                f"got '{gt_setup.value}'"
            )
        self.gt_setup = gt_setup
        self._gt_paths = gt_trajectory_paths
        self._masking_strategy = masking_strategy
        self._masking_p = masking_p
        self._noising_strategy = noising_strategy
        self._noising_p = noising_p
        self._seed = seed
        self._gt_lookup = build_gt_trajectory_lookup(gt_trajectory_paths)
        self._domain_ref_path: Optional[Path] = None

    # Read-only accessors so callers (e.g. run_params logging) don't reach into
    # private attributes.
    @property
    def masking_p(self) -> float:
        return self._masking_p

    @property
    def noising_p(self) -> float:
        return self._noising_p

    @property
    def masking_strategy(self) -> MaskingType:
        return self._masking_strategy

    @property
    def noising_strategy(self) -> NoisingType:
        return self._noising_strategy

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def gt_lookup(self) -> Optional[Dict[str, Path]]:
        return self._gt_lookup

    @property
    def gt_root(self) -> Optional[Path]:
        return self._gt_paths[0].parent.parent if self._gt_paths else None

    def setup(
        self,
        problem_dirs: List[Path],
        domain_ref_path: Path,
        gt_rate_percentages: List[int],
        frame_axiom_mode: str,
    ) -> None:
        """Store domain path for use in prepare(); no disk pre-generation needed."""
        self._domain_ref_path = domain_ref_path

    def prepare(
        self,
        selected_pool: List[Path],
        num_trajectories: int,
        gt_rate: int,
        fold: int,
        output_dir: Path,
    ) -> PrepareResult:
        if self._domain_ref_path is None:
            raise RuntimeError("SimulatedDataSource.setup() must be called before prepare().")

        if gt_rate > 0:
            # TODO: implement injection if desired to run with gt_rate>0
            raise NotImplementedError(
                "SimulatedDataSource.prepare() does not support gt_rate>0 yet "
                "(GT-state injection is not implemented for simulated runs); "
                f"got gt_rate={gt_rate}."
            )

        selected_dirs = selected_pool[:num_trajectories]
        selected_gt = select_simulated_gt_trajectories(
            selected_pool, num_trajectories, self._gt_lookup,
        )
        print(
            f"  [SIMULATED] Loading {len(selected_gt)} GT trajectories "
            f"({', '.join(p.parent.name for p in selected_gt)}) + injecting noise..."
        )
        # selected_dirs is positionally aligned with selected_gt, so each
        # trajectory is paired with the problem that declares its objects.
        observations, gt_source_indices = prepare_simulated_observations(
            domain_path=self._domain_ref_path,
            gt_trajectory_paths=selected_gt,
            problem_paths=[d / f"{d.name}.pddl" for d in selected_dirs],
            masking_strategy=self._masking_strategy,
            masking_p=self._masking_p,
            noising_strategy=self._noising_strategy,
            noising_p=self._noising_p,
            seed=self._seed + fold,
            gt_setup=self.gt_setup,
        )

        # Persist the degraded (masked + flipped) observations to the cell so
        # every consumer — our conflict search and the baselines — reads the
        # identical on-disk data. The problem .pddl comes from the training-pool
        # dir, where it actually lives (gt_trajectories/ holds only .trajectory).
        original_obs_dir = output_dir / "original_observations"
        problem_pddls = [d / f"{d.name}.pddl" for d in selected_dirs]
        gt_indices = [gt_source_indices[index] for index in range(len(observations))]
        naming = [(None, None, pddl, gt) for pddl, gt in zip(problem_pddls, gt_indices)]
        save_fold_observations(observations, naming, original_obs_dir, "original_observation")

        prepared: List[PreparedTrajectory] = []
        for problem_dir, problem_pddl, gt in zip(selected_dirs, problem_pddls, gt_indices):
            stem = f"original_observation_{problem_dir.name}"
            prepared.append((
                original_obs_dir / f"{stem}.trajectory",
                original_obs_dir / f"{stem}.masking_info",
                problem_pddl,
                set(gt),
            ))

        print(f"  ✓ Simulated {len(observations)} noisy observations "
              f"→ {original_obs_dir.name}/")
        return prepared, observations, gt_source_indices
