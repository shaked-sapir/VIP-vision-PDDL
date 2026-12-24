"""How often each distinct image repeats across the trajectories of an image pool.

Two frames are the same image when their files hold the same bytes (SHA-256).
For every corpus the script reports, over all frames and over interior frames
only (frame 0 and the last frame of a trajectory left out):

* frames, distinct images, the share of images seen once and the share of
  classifier calls a per-image cache saves;
* the distribution of occurrences per distinct image and of the number of
  trajectories an image appears in;
* the same counts for the union of every fold's first N training problems;
* a cross-check of file hashes against the ground-truth states in
  ``gt_trajectories/``.

Usage::

    python -m benchmark.image_repetition_stats \\
        --corpus blocksworld=benchmark/data/blocksworld/large_corpus_L500_n2500 \\
        --corpus hanoi=benchmark/data/hanoi/large_corpus_n2500 \\
        --sizes 10 50 100 500 2000 --n-folds 5 --cv-scheme kfold \\
        --json-out stats.json --markdown-out tables.md --figures-dir docs/images

``--cache-dir`` keeps each corpus's frame digests, so a second call does not
read the frames again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.utils.atomic_json import read_json_or_none, write_json_atomic
from src.utils.corpus_layout import FRAME_GLOB, GT_SUBPATH, IMAGE_POOL_SUBPATH, pool_problem_dirs

#: problem name -> frame digests in frame order.
FrameDigests = Dict[str, List[str]]
#: one frame: (problem name, frame index, digest).
Occurrence = Tuple[str, int, str]

_STATE_LINE = re.compile(r"^\(:(?:init|state)\b(.*)\)\s*$")
_FLUENT = re.compile(r"\([^()]+\)")
_ALL_COLOUR = "#257de0"
_INTERIOR_COLOUR = "#f47230"
_TEXT_COLOUR = "#191919"
_MUTED_COLOUR = "#666666"


@dataclass(frozen=True)
class Distribution:
    """Summary of a list of positive counts."""

    minimum: int
    median: float
    mean: float
    p90: float
    p99: float
    maximum: int


@dataclass(frozen=True)
class RepetitionStats:
    """Repetition counts of one set of frames."""

    trajectories: int
    frames: int
    distinct_images: int
    seen_once: int
    share_seen_once: float
    share_calls_saved: float
    occurrences: Distribution
    trajectories_per_image: Distribution
    histogram: Dict[str, int]
    trajectory_histogram: Dict[str, int]


@dataclass(frozen=True)
class ConsistencyReport:
    """File hashes checked against the ground-truth states of the same frames."""

    frames_checked: int
    problems_with_frame_state_mismatch: int
    distinct_images: int
    distinct_states: int
    images_with_several_states: int
    states_with_several_images: int
    example_state_with_several_images: Optional[List[str]]


def file_digest(path: Path) -> str:
    """SHA-256 of a file's bytes, as hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hash_problem_frames(problem_dir: Path) -> List[str]:
    """Digests of a problem folder's frames, in frame order."""
    return [file_digest(frame) for frame in sorted(problem_dir.glob(FRAME_GLOB))]


def hash_pool(pool: Path, workers: int) -> FrameDigests:
    """Digests of every frame of an image pool, keyed by problem name."""
    problem_dirs = pool_problem_dirs(pool)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        digests = list(executor.map(hash_problem_frames, problem_dirs))
    return {problem_dir.name: frames for problem_dir, frames in zip(problem_dirs, digests)}


def load_or_hash_pool(pool: Path, workers: int, cache_file: Optional[Path]) -> FrameDigests:
    """The pool's frame digests, read from ``cache_file`` when it exists."""
    if cache_file is not None:
        cached = read_json_or_none(cache_file)
        if cached is not None:
            return cached
    digests = hash_pool(pool, workers)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(cache_file, digests)
    return digests


def gt_state_keys(trajectory_file: Path) -> List[str]:
    """One key per state of a GT ``.trajectory``: its sorted true fluents."""
    keys: List[str] = []
    for line in Path(trajectory_file).read_text().splitlines():
        match = _STATE_LINE.match(line.strip())
        if match:
            keys.append(" ".join(sorted(_FLUENT.findall(match.group(1)))))
    return keys


def occurrences_of(
    digests: FrameDigests, problems: Optional[Iterable[str]] = None, interior_only: bool = False
) -> List[Occurrence]:
    """The frames of the chosen problems, optionally without each trajectory's two endpoints."""
    names = list(digests) if problems is None else list(problems)
    frames: List[Occurrence] = []
    for name in names:
        problem_frames = digests[name]
        indices = range(1, len(problem_frames) - 1) if interior_only else range(len(problem_frames))
        frames.extend((name, index, problem_frames[index]) for index in indices)
    return frames


def summarise(counts: Sequence[int]) -> Distribution:
    """Min, median, mean, p90, p99 and max of a non-empty list of counts."""
    values = np.asarray(counts, dtype=float)
    return Distribution(
        minimum=int(values.min()),
        median=float(np.median(values)),
        mean=float(values.mean()),
        p90=float(np.percentile(values, 90)),
        p99=float(np.percentile(values, 99)),
        maximum=int(values.max()),
    )


def bin_label(count: int) -> str:
    """The power-of-two bin a count falls in: ``1``, ``2``, ``3-4``, ``5-8``, ..."""
    upper = 1 << (count - 1).bit_length()
    lower = upper // 2 + 1
    return str(upper) if lower >= upper else f"{lower}-{upper}"


def bin_order(label: str) -> int:
    """Sort key of a bin label: its upper bound."""
    return int(label.split("-")[-1])


def binned(counts: Iterable[int]) -> Dict[str, int]:
    """Number of values per power-of-two bin, bins in ascending order."""
    tally = Counter(bin_label(count) for count in counts)
    return {label: tally[label] for label in sorted(tally, key=bin_order)}


def repetition_stats(frames: Sequence[Occurrence]) -> RepetitionStats:
    """Repetition counts of a set of frames."""
    per_image = Counter(digest for _, _, digest in frames)
    problems_per_image: Dict[str, set] = defaultdict(set)
    for problem, _, digest in frames:
        problems_per_image[digest].add(problem)
    occurrence_counts = list(per_image.values())
    trajectory_counts = [len(problems) for problems in problems_per_image.values()]
    seen_once = sum(1 for count in occurrence_counts if count == 1)
    return RepetitionStats(
        trajectories=len({problem for problem, _, _ in frames}),
        frames=len(frames),
        distinct_images=len(per_image),
        seen_once=seen_once,
        share_seen_once=seen_once / len(per_image),
        share_calls_saved=1 - len(per_image) / len(frames),
        occurrences=summarise(occurrence_counts),
        trajectories_per_image=summarise(trajectory_counts),
        histogram=binned(occurrence_counts),
        trajectory_histogram=binned(trajectory_counts),
    )


def check_against_gt(corpus: Path, digests: FrameDigests) -> ConsistencyReport:
    """Compare image identity by hash with state identity in ``gt_trajectories/``.

    A problem whose frame count differs from its GT state count is counted and
    left out of the comparison.
    """
    states_of_image: Dict[str, set] = defaultdict(set)
    images_of_state: Dict[str, set] = defaultdict(set)
    mismatched = 0
    checked = 0
    for problem, frames in digests.items():
        states = gt_state_keys(corpus / GT_SUBPATH / problem / f"{problem}.trajectory")
        if len(states) != len(frames):
            mismatched += 1
            continue
        for digest, state in zip(frames, states):
            states_of_image[digest].add(state)
            images_of_state[state].add(digest)
            checked += 1
    split_states = [state for state, images in images_of_state.items() if len(images) > 1]
    return ConsistencyReport(
        frames_checked=checked,
        problems_with_frame_state_mismatch=mismatched,
        distinct_images=len(states_of_image),
        distinct_states=len(images_of_state),
        images_with_several_states=sum(1 for states in states_of_image.values() if len(states) > 1),
        states_with_several_images=len(split_states),
        example_state_with_several_images=(
            sorted(images_of_state[split_states[0]]) if split_states else None
        ),
    )


def training_subsets(
    pool: Path, sizes: Sequence[int], n_folds: int, cv_scheme: str
) -> Dict[int, List[str]]:
    """Problem names of the union of every fold's first N training problems, per N."""
    from benchmark.infer_image_subset import fold_training_subset

    problem_dirs = pool_problem_dirs(pool)
    return {
        size: [d.name for d in fold_training_subset(problem_dirs, n_folds, cv_scheme, size)]
        for size in sizes
    }


def corpus_report(
    corpus: Path, digests: FrameDigests, sizes: Sequence[int], n_folds: int, cv_scheme: str
) -> Dict[str, object]:
    """Every table of one corpus, as plain data."""
    subsets = training_subsets(corpus / IMAGE_POOL_SUBPATH, sizes, n_folds, cv_scheme)
    lengths = [len(frames) for frames in digests.values()]
    return {
        "corpus": str(corpus),
        "frames_per_trajectory": asdict(summarise(lengths)),
        "all_frames": asdict(repetition_stats(occurrences_of(digests))),
        "interior_frames": asdict(repetition_stats(occurrences_of(digests, interior_only=True))),
        "consistency": asdict(check_against_gt(corpus, digests)),
        "by_training_size": {
            str(size): {
                "all_frames": asdict(repetition_stats(occurrences_of(digests, names))),
                "interior_frames": asdict(
                    repetition_stats(occurrences_of(digests, names, interior_only=True))
                ),
            }
            for size, names in subsets.items()
        },
    }


def pooled_distinct(all_digests: Dict[str, FrameDigests], interior_only: bool) -> int:
    """Distinct images over several corpora taken together."""
    return len(
        {
            digest
            for digests in all_digests.values()
            for _, _, digest in occurrences_of(digests, interior_only=interior_only)
        }
    )


def _number(value: float) -> str:
    """A count with thousands separators, or a float with one decimal."""
    return f"{int(value):,}" if float(value).is_integer() else f"{value:,.1f}"


def _percent(share: float) -> str:
    """A share as a percentage with one decimal."""
    return f"{100 * share:.1f}%"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """A markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _distribution_row(name: str, scope: str, stats: Dict[str, object], field: str) -> List[str]:
    """One row of a distribution table."""
    dist = stats[field]
    return [name, scope] + [
        _number(dist[key]) for key in ("minimum", "median", "mean", "p90", "p99", "maximum")
    ]


def render_markdown(reports: Dict[str, Dict[str, object]]) -> str:
    """Every table of the report as markdown."""
    scopes = (("all", "all_frames"), ("interior", "interior_frames"))
    sections: List[str] = []

    rows = [
        [
            name, scope, _number(r[key]["frames"]), _number(r[key]["distinct_images"]),
            _number(r[key]["seen_once"]), _percent(r[key]["share_seen_once"]),
            _percent(r[key]["share_calls_saved"]),
        ]
        for name, r in reports.items() for scope, key in scopes
    ]
    sections.append("### Totals\n\n" + _table(
        ["Domain", "Scope", "Frames", "Distinct images", "Seen once",
         "Share seen once", "Calls saved"], rows))

    dist_header = ["Domain", "Scope", "Min", "Median", "Mean", "p90", "p99", "Max"]
    for title, field in (("Occurrences per distinct image", "occurrences"),
                         ("Trajectories per distinct image", "trajectories_per_image")):
        rows = [_distribution_row(name, scope, r[key], field)
                for name, r in reports.items() for scope, key in scopes]
        sections.append(f"### {title}\n\n" + _table(dist_header, rows))

    for title, field in (("Histogram of occurrences per distinct image", "histogram"),
                         ("Histogram of trajectories per distinct image", "trajectory_histogram")):
        labels = sorted(
            {label for r in reports.values() for _, key in scopes for label in r[key][field]},
            key=bin_order,
        )
        rows = [[name, scope] + [_number(r[key][field].get(label, 0)) for label in labels]
                for name, r in reports.items() for scope, key in scopes]
        sections.append(f"### {title}\n\n" + _table(["Domain", "Scope"] + labels, rows))

    rows = []
    for name, r in reports.items():
        for size, by_scope in r["by_training_size"].items():
            everything, interior = by_scope["all_frames"], by_scope["interior_frames"]
            rows.append([
                name, _number(int(size)), _number(everything["trajectories"]),
                _number(everything["frames"]), _number(everything["distinct_images"]),
                _percent(everything["share_calls_saved"]),
                _number(interior["frames"]), _number(interior["distinct_images"]),
                _percent(interior["share_seen_once"]), _percent(interior["share_calls_saved"]),
            ])
    sections.append("### By training size\n\n" + _table(
        ["Domain", "Training size", "Problems", "Frames", "Distinct", "Saved",
         "Interior frames", "Interior distinct", "Interior seen once", "Interior saved"], rows))

    rows = [
        [name] + [_number(r["consistency"][key]) for key in (
            "frames_checked", "problems_with_frame_state_mismatch", "distinct_images",
            "distinct_states", "images_with_several_states", "states_with_several_images")]
        for name, r in reports.items()
    ]
    sections.append("### Hash against ground-truth state\n\n" + _table(
        ["Domain", "Frames checked", "Problems with frame/state count mismatch",
         "Distinct images", "Distinct states", "Images with >1 state",
         "States with >1 image"], rows))
    return "\n\n".join(sections) + "\n"


def save_histogram_figure(name: str, report: Dict[str, object], figure_file: Path) -> None:
    """Bar chart of distinct images per occurrence bin, all frames beside interior frames."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    everything, interior = report["all_frames"], report["interior_frames"]
    labels = sorted(set(everything["histogram"]) | set(interior["histogram"]), key=bin_order)
    positions = np.arange(len(labels))
    width = 0.38
    plt.style.use("default")
    figure, axis = plt.subplots(figsize=(8, 4.2), dpi=150)
    series = (
        (everything, -width / 2, _ALL_COLOUR, "All frames"),
        (interior, width / 2, _INTERIOR_COLOUR, "Interior frames"),
    )
    for stats, offset, colour, label in series:
        heights = [stats["histogram"].get(bin_name, 0) for bin_name in labels]
        legend = f"{label}: {stats['frames']:,} frames, {stats['distinct_images']:,} distinct"
        axis.bar(positions + offset, heights, width - 0.04, color=colour, label=legend)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_xlabel("Occurrences of one distinct image in the corpus", color=_TEXT_COLOUR)
    axis.set_ylabel("Distinct images", color=_TEXT_COLOUR)
    axis.set_title(f"{name}: how often a distinct image repeats", color=_TEXT_COLOUR, loc="left")
    axis.tick_params(colors=_MUTED_COLOUR)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#cccccc")
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_file)
    plt.close(figure)


def parse_corpus(argument: str) -> Tuple[str, Path]:
    """Split a ``name=path`` argument."""
    name, separator, path = argument.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError(f"expected name=path, got {argument!r}")
    return name, Path(path)


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", action="append", required=True, type=parse_corpus,
                        metavar="NAME=PATH", help="a corpus root; repeat per corpus")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 50, 100, 500, 2000],
                        help="training sizes (first N training problems of every fold)")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--cv-scheme", default="kfold", choices=("kfold", "montecarlo"))
    parser.add_argument("--workers", type=int, default=8, help="threads reading frames")
    parser.add_argument("--cache-dir", type=Path, help="folder for per-corpus frame digests")
    parser.add_argument("--json-out", type=Path, help="write every number as JSON")
    parser.add_argument("--markdown-out", type=Path, help="write the tables as markdown")
    parser.add_argument("--figures-dir", type=Path, help="write one histogram PNG per corpus")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the report over the given corpora."""
    args = build_parser().parse_args(argv)
    all_digests: Dict[str, FrameDigests] = {}
    reports: Dict[str, Dict[str, object]] = {}
    for name, corpus in args.corpus:
        cache_file = args.cache_dir / f"{name}__{corpus.name}.json" if args.cache_dir else None
        digests = load_or_hash_pool(corpus / IMAGE_POOL_SUBPATH, args.workers, cache_file)
        all_digests[name] = digests
        reports[name] = corpus_report(corpus, digests, args.sizes, args.n_folds, args.cv_scheme)
        if args.figures_dir:
            save_histogram_figure(
                name, reports[name], args.figures_dir / f"image_repetition_{name}.png"
            )
    pooled = {
        "frames": sum(r["all_frames"]["frames"] for r in reports.values()),
        "distinct_images_summed": sum(r["all_frames"]["distinct_images"] for r in reports.values()),
        "distinct_images_pooled": pooled_distinct(all_digests, interior_only=False),
        "interior_frames": sum(r["interior_frames"]["frames"] for r in reports.values()),
        "interior_distinct_summed": sum(
            r["interior_frames"]["distinct_images"] for r in reports.values()
        ),
        "interior_distinct_pooled": pooled_distinct(all_digests, interior_only=True),
    }
    markdown = render_markdown(reports)
    if args.json_out:
        write_json_atomic(args.json_out, {"corpora": reports, "pooled": pooled})
    if args.markdown_out:
        args.markdown_out.write_text(markdown)
    print(markdown)
    print(json.dumps(pooled, indent=2))


if __name__ == "__main__":
    main()
