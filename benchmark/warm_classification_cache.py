"""Fill a corpus's classification cache from one flat queue of its distinct images.

    python -m benchmark.warm_classification_cache --domain gripper --data-dir <corpus> \\
        --vendor vllm_think --all --skip-gt-frames init_final --workers 32 [--shard 0/4]

The selected problems' frames, without the endpoint frames the GT setup
gives, are grouped by content hash; one frame per distinct image is classified
through the corpus's ``CachingFluentClassifier``, ``--workers`` at a time.
``benchmark/infer_image_subset.py`` over the same problems then reads every
frame from the cache. ``--shard i/n`` keeps every n-th distinct image, so n
processes cover the corpus without sharing an image.

Each run appends one row to ``<data-dir>/cache_warm_usage.jsonl`` (distinct
images, cache hits and misses, failed images, requests sent, tokens, seconds).

The classifier is built for the first selected problem and used for every
image, so the corpus must use the shared-example protocol and one object
universe; the run stops when the last selected problem's classifier
configuration differs from the first's.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from benchmark.data_generator import InferenceOptions, _DOMAIN_REGISTRY, _build_handler
from benchmark.infer_image_subset import (
    append_usage,
    backend_usage,
    classification_cache_usage,
    listed_problems,
)
from src.fluent_classification.base_fluent_classifier import FluentClassifier
from src.utils.config import load_config
from src.utils.corpus_layout import FRAME_GLOB, IMAGE_POOL_SUBPATH, pool_problem_dirs
from src.utils.file_hash import file_sha256
from src.utils.gt_setup import GtSetup

WARM_LOG_NAME = "cache_warm_usage.jsonl"


def classified_frames(problem_dir: Path, setup: GtSetup) -> List[Path]:
    """The problem's frames in order, without the endpoint frames ``setup`` gives."""
    frames = sorted(problem_dir.glob(FRAME_GLOB))
    skipped = setup.state_indices(len(frames))
    return [frame for index, frame in enumerate(frames) if index not in skipped]


def distinct_images(problem_dirs: Sequence[Path], setup: GtSetup) -> Dict[str, Path]:
    """One frame per distinct image of the problems' classified frames, by content hash.

    The frame kept is the image's first occurrence in problem and frame order.
    """
    images: Dict[str, Path] = {}
    for problem_dir in problem_dirs:
        for frame in classified_frames(problem_dir, setup):
            images.setdefault(file_sha256(frame), frame)
    return images


def parse_shard(text: str) -> Tuple[int, int]:
    """``"i/n"`` as ``(i, n)``.

    Raises:
        ValueError: unless ``0 <= i < n``.
    """
    index, count = (int(part) for part in text.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"shard '{text}' must be i/n with 0 <= i < n")
    return index, count


def shard_images(images: Dict[str, Path], index: int, count: int) -> List[Path]:
    """Every ``count``-th image starting at ``index``, in hash order."""
    return [images[key] for position, key in enumerate(sorted(images)) if position % count == index]


def warm(classifier: FluentClassifier, frames: Sequence[Path], workers: int) -> List[str]:
    """Classify every frame, ``workers`` at a time; return one message per failed frame."""
    def classify(frame: Path) -> str:
        try:
            classifier.classify(frame)
        except Exception as error:  # noqa: BLE001 - recorded, the queue goes on
            return f"{frame.parent.name}/{frame.name}: {type(error).__name__}: {error}"
        return ""

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return [message for message in pool.map(classify, frames) if message]


def _corpus_classifier(domain: str, vendor: str, problem_dir: Path, options: InferenceOptions):
    """The handler of ``problem_dir`` with its visual components built."""
    handler = _build_handler(domain, vendor, 1, problem_dir=problem_dir, options=options)
    frames = sorted(problem_dir.glob(FRAME_GLOB))
    handler.init_visual_components(frames[0])
    if getattr(handler.fluent_classifier, "example_dir", None) is None:
        raise ValueError("cache warming needs the shared-example protocol (example_dir)")
    return handler


def run(domain: str, data_dir: Path, problems: Sequence[Path], vendor: str, workers: int,
        options: InferenceOptions, shard: Tuple[int, int] = (0, 1)) -> Dict[str, object]:
    """Warm the corpus's cache for the problems' distinct images; return the usage row.

    Raises:
        ValueError: if the cache is off, or the first and last problems'
            classifier configurations differ.
    """
    if not options.classification_cache:
        raise ValueError("the classification cache is off; pass --classification-cache on")
    handler = _corpus_classifier(domain, vendor, problems[0], options)
    last = _corpus_classifier(domain, vendor, problems[-1], options)
    if handler.fluent_classifier.fingerprint() != last.fluent_classifier.fingerprint():
        raise ValueError(
            f"{problems[0].name} and {problems[-1].name} have different classifier "
            f"configurations; one classifier cannot warm this selection")

    images = distinct_images(problems, options.unclassified_gt_setup)
    frames = shard_images(images, *shard)
    print(f"[{domain}] {len(problems)} problems, {len(images)} distinct images, "
          f"{len(frames)} in shard {shard[0]}/{shard[1]}, {workers} workers", flush=True)
    started = time.perf_counter()
    failures = warm(handler.fluent_classifier, frames, workers)
    for message in failures:
        print(f"  failed: {message}", file=sys.stderr, flush=True)
    row: Dict[str, object] = {
        "shard": f"{shard[0]}/{shard[1]}",
        "problems": len(problems),
        "distinct_images": len(images),
        "shard_images": len(frames),
        "workers": workers,
        "unclassified_gt_setup": options.unclassified_gt_setup.value,
        "fingerprint": handler.fluent_classifier.fingerprint(),
        "failed_images": len(failures),
        **backend_usage(handler),
        **classification_cache_usage(handler),
        "seconds": round(time.perf_counter() - started, 2),
    }
    append_usage(data_dir / WARM_LOG_NAME, row)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--domain", required=True, choices=sorted(_DOMAIN_REGISTRY))
    parser.add_argument("--data-dir", type=Path, required=True, help="the corpus root")
    parser.add_argument("--vendor", default="openai", help="a vendor block of config.yaml")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true", help="every problem of the pool")
    choice.add_argument("--problems-file", type=Path, help="one problem folder name per line")
    parser.add_argument("--workers", type=int, default=32, help="images classified together")
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th distinct image from the i-th")
    parser.add_argument("--classification-cache", choices=["on", "off"], default=None)
    parser.add_argument("--skip-gt-frames", choices=[s.value for s in GtSetup], default=None)
    parser.add_argument("--claim-timeout", type=float, default=None)
    parser.add_argument("--list-only", action="store_true",
                        help="print the counts, classify nothing")
    args = parser.parse_args()

    options = InferenceOptions.from_config(load_config())
    if args.classification_cache is not None:
        options = replace(options, classification_cache=args.classification_cache == "on")
    if args.skip_gt_frames is not None:
        options = replace(options, unclassified_gt_setup=GtSetup.parse(args.skip_gt_frames))
    if args.claim_timeout is not None:
        options = replace(options, claim_timeout_seconds=args.claim_timeout)

    pool = args.data_dir / IMAGE_POOL_SUBPATH
    problems = (pool_problem_dirs(pool) if args.all
                else listed_problems(args.problems_file.read_text().splitlines(), pool))
    shard = parse_shard(args.shard)
    if args.list_only:
        images = distinct_images(problems, options.unclassified_gt_setup)
        print(json.dumps({"problems": len(problems), "distinct_images": len(images),
                          "shard_images": len(shard_images(images, *shard))}))
        return 0
    row = run(args.domain, args.data_dir, problems, args.vendor, args.workers, options, shard)
    print(json.dumps(row, indent=2))
    return 1 if row["failed_images"] else 0


if __name__ == "__main__":
    sys.exit(main())
