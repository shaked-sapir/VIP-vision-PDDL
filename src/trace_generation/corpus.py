"""Compose a source, the cutter and the emitter into one corpus on disk.

This is the only place the three pieces meet, and it stays source-agnostic: it
sees a :class:`TraceSource`, a cut policy and a destination.

    <corpus>/training/trajectories/problemN/    the symbolic pool a fold trains on
    <corpus>/training/image_trajectories/problemN/  the image pool, when rendering
    <corpus>/gt_trajectories/problemN/          the matching ground truth
    <corpus>/generation_info.json               source + cut parameters
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from src.trace_generation.cutter import CutMode, Window, cut
from src.trace_generation.emitter import (
    IMAGE_POOL_SUBPATH,
    POOL_SUBPATH,
    EmittedProblem,
    build_generation_info,
    emit_window,
    write_generation_info,
)
from src.trace_generation.sources import (
    ProblemWalkSource,
    TraceSource,
    TrajectorySource,
    WalkConfig,
)

logger = logging.getLogger(__name__)

DEFAULT_PROBLEM_PREFIX = "problem"


class SourceKind(str, Enum):
    """Which :class:`TraceSource` a corpus is generated from."""

    PROBLEM = "problem"
    TRAJECTORY = "trajectory"


@dataclass(frozen=True)
class Corpus:
    """Where a generated corpus landed, and what went into it."""

    root: Path
    trajectories_dir: Path
    problems: Tuple[EmittedProblem, ...]
    info: Dict[str, Any]
    info_file: Path
    problems_requested: Optional[int] = None
    image_trajectories_dir: Optional[Path] = None

    @property
    def num_problems(self) -> int:
        """How many problem folders were written."""
        return len(self.problems)


def _is_short(produced: int, requested: Optional[int]) -> bool:
    """Whether a run fell short of its request. ``None`` requests never do."""
    return requested is not None and produced < requested


def build_source(
    kind: SourceKind,
    *,
    domain_file: Path,
    problem_file: Optional[Path] = None,
    trajectory_file: Optional[Path] = None,
    walk: Optional[WalkConfig] = None,
    attach_frames: bool = False,
    frames_dir: Optional[Path] = None,
) -> TraceSource:
    """Build the source ``kind`` names, reading only the arguments it needs.

    Args:
        kind: ``PROBLEM`` walks ``problem_file``; ``TRAJECTORY`` replays
            ``trajectory_file``.
        domain_file: The PDDL domain, required by both kinds.
        problem_file: The problem to walk, or the trajectory's problem.
        trajectory_file: The trajectory to replay. ``TRAJECTORY`` only.
        walk: The walk's settings. ``PROBLEM`` only.
        attach_frames: Pair each step with its images. ``TRAJECTORY`` only.
        frames_dir: Where those images live. ``TRAJECTORY`` only.

    Returns:
        A configured :class:`TraceSource`.

    Raises:
        ValueError: A file needed by ``kind`` is missing, or one belonging to
            the other kind was supplied.
    """
    kind = SourceKind(kind)
    if problem_file is None:
        raise ValueError(f"source_kind={kind.value} requires a problem file.")

    if kind is SourceKind.PROBLEM:
        if trajectory_file is not None:
            raise ValueError(
                "source_kind=problem walks the problem file; it has no use for "
                f"trajectory_file={str(trajectory_file)!r}. Use "
                "source_kind=trajectory to replay it.")
        return ProblemWalkSource(problem_file, domain_file, walk=walk)

    if trajectory_file is None:
        raise ValueError("source_kind=trajectory requires a trajectory file.")
    return TrajectorySource(
        trajectory_file, problem_file, domain_file,
        attach_frames=attach_frames, frames_dir=frames_dir)


def generate_corpus(
    source: TraceSource,
    *,
    corpus_root: Path,
    cut_mode: CutMode,
    length_range: Optional[Tuple[int, int]] = None,
    skip: int = 1,
    num_problems: Optional[int] = None,
    seed: Optional[int] = None,
    problem_prefix: str = DEFAULT_PROBLEM_PREFIX,
    render: bool = False,
    extra_info: Optional[Dict[str, Any]] = None,
) -> Corpus:
    """Cut ``source`` into windows and write each one as a problem folder.

    Args:
        source: The trace to cut. Its steps are pulled lazily.
        corpus_root: Directory to write the corpus into; created if absent.
        cut_mode: How to split the trace. See :func:`~src.trace_generation.cutter.cut`.
        length_range: Inclusive ``(min, max)`` window length, for ``UNIFORM``.
        skip: Steps discarded between consecutive windows.
        num_problems: Cap on the number of problem folders.
        seed: Seed for the cutter's window-length RNG, independent of the walk's.
        problem_prefix: Folder name prefix; folders are numbered from 0.
        render: Copy each window's frames as ``state_*.png``.
        extra_info: Extra keys merged into ``generation_info.json``.

    Returns:
        A :class:`Corpus` describing what was written. Its manifest carries a
        ``short_of_requested`` flag when the trace yielded fewer windows than
        ``num_problems``.

    Raises:
        ValueError: The trace yielded no window, so there is no corpus to write.
    """
    corpus_root = Path(corpus_root)
    cut_mode = CutMode(cut_mode)

    windows = cut(source.steps(), mode=cut_mode, length_range=length_range,
                  skip=skip, num_problems=num_problems, seed=seed)
    if not windows:
        raise ValueError(
            f"{source.describe()['source_file']} yielded no window under "
            f"cut_mode={cut_mode.value}; there is no corpus to write. Check the "
            "trace length against length_range and skip.")
    if _is_short(len(windows), num_problems):
        logger.warning("Asked for %d problems but the trace only yielded %d.",
                       num_problems, len(windows))

    described = source.describe()
    return emit_corpus(
        [(window, described["source_file"]) for window in windows],
        domain_name=source.domain_name,
        corpus_root=corpus_root,
        params=_manifest_params(described, cut_mode, length_range, skip,
                                num_problems, seed, render, len(windows), extra_info),
        num_requested=num_problems,
        problem_prefix=problem_prefix,
        render=render,
    )


def emit_corpus(
    windows: Sequence[Tuple[Window, str]],
    *,
    domain_name: str,
    corpus_root: Path,
    params: Dict[str, Any],
    num_requested: Optional[int] = None,
    problem_prefix: str = DEFAULT_PROBLEM_PREFIX,
    render: bool = False,
) -> Corpus:
    """Write ``windows`` as consecutively numbered problem folders plus the manifest.

    Args:
        windows: ``(window, source file)`` pairs, in problem order.
        domain_name: The ``(:domain ...)`` name the problems reference.
        corpus_root: Directory to write the corpus into; created if absent.
        params: Generation parameters recorded in ``generation_info.json``.
        num_requested: How many problems the caller asked for.
        problem_prefix: Folder name prefix; folders are numbered from 0.
        render: Copy each window's frames as ``state_*.png``.
    """
    corpus_root = Path(corpus_root)
    problems = tuple(
        emit_window(window, problem_name=f"{problem_prefix}{index}", index=index,
                    domain_name=domain_name, corpus_root=corpus_root,
                    render=render, source=source_file)
        for index, (window, source_file) in enumerate(windows)
    )
    info = build_generation_info(problems, params)
    return Corpus(
        root=corpus_root,
        trajectories_dir=corpus_root / POOL_SUBPATH,
        problems=problems,
        info=info,
        info_file=write_generation_info(corpus_root, info),
        problems_requested=num_requested,
        image_trajectories_dir=(corpus_root / IMAGE_POOL_SUBPATH
                                if any(p.rendered for p in problems) else None),
    )


def _manifest_params(
    described: Dict[str, Any],
    cut_mode: CutMode,
    length_range: Optional[Tuple[int, int]],
    skip: int,
    num_problems: Optional[int],
    seed: Optional[int],
    render: bool,
    produced: int,
    extra_info: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge the source's own description with the cut parameters."""
    params: Dict[str, Any] = dict(described)
    params.update({
        "cut_mode": cut_mode.value,
        "length_range": list(length_range) if length_range is not None else None,
        "skip": skip,
        "num_problems": num_problems,
        "cut_seed": seed,
        "render": render,
        "short_of_requested": _is_short(produced, num_problems),
    })
    if extra_info:
        params.update(extra_info)
    return params
