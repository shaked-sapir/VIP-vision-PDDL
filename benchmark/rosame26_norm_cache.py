"""Compute and cache a corpus's image statistic for the ICAPS-26 pixel arms.

    python -m benchmark.rosame26_norm_cache --domain gripper --data-dir <corpus> \\
        --resize native --cache-dir <folder>

The statistic is the per-pixel mean and std over every frame of the corpus's
image pool, accumulated one frame at a time. The pixel arms read the cache
(``backfill_baseline.py --norm-cache-dir``), so a GPU job does not spend its
first minutes decoding the corpus. A cache that exists and fits is kept.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from benchmark.backfill_baseline import _parse_resize
from benchmark.baselines.rosame26_data import (
    build_image_tf,
    corpus_frame_paths,
    normalisation_stats,
    stats_cache_path,
)
from src.utils.corpus_layout import IMAGE_POOL_SUBPATH


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domain", required=True, help="bench key, e.g. gripper")
    parser.add_argument("--data-dir", required=True, type=Path, help="the corpus root")
    parser.add_argument("--resize", type=_parse_resize, default=None, metavar="N|H,W|native")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="default: beside the corpus's image pool")
    args = parser.parse_args()

    staging_dir = args.data_dir / IMAGE_POOL_SUBPATH
    started = time.perf_counter()
    stats = normalisation_stats(staging_dir, args.domain, args.resize,
                                build_image_tf(args.resize), args.cache_dir)
    path = stats_cache_path(staging_dir, args.domain, args.resize, args.cache_dir)
    print(f"{args.domain}: {len(corpus_frame_paths(staging_dir))} frames, statistic "
          f"{tuple(stats.mean.shape)} at {path} ({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()
