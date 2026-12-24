"""Audit classified corpora that share one classification cache.

    python -m benchmark.classification_cache_check --corpus <corpus A> [--corpus <corpus B> ...] \\
        [--skip-gt-frames init_final]

Prints one JSON report: per corpus the inferred problems, the classified
frames and their distinct images, the usage log's requests, cache hits and
misses; for the first corpus's cache the stored entries and the claim files
left; and, for every corpus after the first, the problems whose inferred
``.trajectory`` or ``.masking_info`` differ from the first corpus's.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from benchmark.data_generator import is_inferred
from benchmark.infer_image_subset import USAGE_LOG_NAME, read_usage
from benchmark.warm_classification_cache import WARM_LOG_NAME, distinct_images, classified_frames
from src.utils.corpus_layout import CLASSIFICATION_CACHE_SUBPATH, IMAGE_POOL_SUBPATH, pool_problem_dirs
from src.utils.gt_setup import GtSetup

_COUNTED = ("calls", "classification_cache_hits", "classification_cache_misses")


def corpus_report(corpus: Path, setup: GtSetup) -> Dict[str, object]:
    """Counts of one corpus's inferred problems and of its usage logs."""
    inferred = [d for d in pool_problem_dirs(corpus / IMAGE_POOL_SUBPATH) if is_inferred(d)]
    rows = read_usage(corpus / USAGE_LOG_NAME) + read_usage(corpus / WARM_LOG_NAME)
    return {
        "corpus": corpus.name,
        "inferred_problems": len(inferred),
        "classified_frames": sum(len(classified_frames(d, setup)) for d in inferred),
        "distinct_images": len(distinct_images(inferred, setup)),
        "usage_rows": len(rows),
        "failed_rows": sum(1 for row in rows if "error" in row),
        **{field: int(sum(row.get(field, 0) for row in rows)) for field in _COUNTED},
    }


def cache_report(corpus: Path) -> Dict[str, object]:
    """Stored entries and leftover claim files of a corpus's cache, per fingerprint."""
    root = corpus / CLASSIFICATION_CACHE_SUBPATH
    folders = sorted(d for d in root.iterdir() if d.is_dir()) if root.exists() else []
    return {
        "fingerprints": len(folders),
        "entries": sum(1 for d in folders for f in d.glob("*.json") if f.name != "identity.json"),
        "claim_files": sorted(f.name for d in folders for f in d.glob("*.claim*")),
    }


def differing_problems(reference: Path, other: Path) -> List[str]:
    """Problems inferred in both corpora whose inferred files differ, or inferred in one only."""
    differing: List[str] = []
    other_pool = other / IMAGE_POOL_SUBPATH
    for problem_dir in pool_problem_dirs(reference / IMAGE_POOL_SUBPATH):
        name = problem_dir.name
        twin = other_pool / name
        if not twin.is_dir() or (not is_inferred(problem_dir) and not is_inferred(twin)):
            continue
        for suffix in (".trajectory", ".masking_info"):
            ours, theirs = problem_dir / f"{name}{suffix}", twin / f"{name}{suffix}"
            if not ours.exists() or not theirs.exists() or ours.read_bytes() != theirs.read_bytes():
                differing.append(f"{name}{suffix}")
    return differing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", type=Path, action="append", required=True)
    parser.add_argument("--skip-gt-frames", choices=[s.value for s in GtSetup], default="init_final")
    args = parser.parse_args()
    setup = GtSetup.parse(args.skip_gt_frames)
    report = {
        "corpora": [corpus_report(corpus, setup) for corpus in args.corpus],
        "cache": cache_report(args.corpus[0]),
        "differing_from_first": {
            corpus.name: differing_problems(args.corpus[0], corpus) for corpus in args.corpus[1:]},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
