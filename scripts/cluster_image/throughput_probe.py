"""Classify several staged problems of one domain at the same time.

``benchmark/vlm_precheck.py`` classifies one problem after another, so the
calls in flight never exceed one problem's frame count. This probe runs the
same per-problem step for all selected problems together and records the wall
time of the whole batch::

    python -m scripts.cluster_image.throughput_probe --domain hanoi --vendor vllm_think \\
        --frames-root benchmark/data/hanoi/precheck_frames__seed7/training/image_trajectories \\
        --problems 5 --inference-workers 32

Output: ``benchmark/data/<domain>/<label>__model=<model>__<ts>/`` in the
pre-check layout, with ``precheck_summary.json`` carrying ``batch_seconds``.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from benchmark.data_generator import _DOMAIN_REGISTRY, _example_dir, _protocol_tag
from benchmark.vlm_precheck import _infer_one, _problem_dirs, _rates
from src.utils.config import load_config
from src.utils.corpus_layout import GT_SUBPATH, IMAGE_POOL_SUBPATH


def run(domain: str, vendor: str, frames_root: Path, problems: Optional[int],
        workers: int, output_base: Path, label: str) -> Path:
    """Classify the staged problems together; return the output dir."""
    registry = _DOMAIN_REGISTRY[domain]
    config = load_config()
    domain_config = config["domains"][registry["config_key"]]
    domain_file = Path(domain_config["domain_file"])
    domain_name = domain_config.get("gym_domain_name", registry["config_key"])
    model = config[vendor].get("fluent_classification_model", {}).get("model_name", vendor)
    example_dir = _example_dir(domain_config)

    stamp = datetime.now().strftime("%d-%m-%YT%H:%M:%S")
    experiment_dir = output_base / domain / f"{label}__model={model}{_protocol_tag(example_dir)}__{stamp}"
    trajectories_dir = experiment_dir / IMAGE_POOL_SUBPATH
    gt_root = experiment_dir / GT_SUBPATH
    trajectories_dir.mkdir(parents=True)
    sources = _problem_dirs(frames_root, problems)

    def classify(source: Path) -> Dict[str, object]:
        target = trajectories_dir / source.name
        try:
            row = _infer_one(registry, domain_file, domain_name, vendor, workers,
                             source, target, gt_root, example_dir)
            row.update(_rates(target, domain_file, gt_root))
        except Exception as error:  # one failed problem must not hide the others
            row = {"error": f"{type(error).__name__}: {error}"}
        print(f"[{domain}/{source.name}] {json.dumps(row)}", flush=True)
        return row

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        rows = list(pool.map(classify, sources))
    summary = {
        "domain": domain, "vendor": vendor, "model": model, "label": label,
        "frames_root": str(frames_root), "inference_workers": workers,
        "problem_parallelism": len(sources),
        "batch_seconds": round(time.perf_counter() - started, 1),
        "example_dir": str(example_dir) if example_dir else None,
        "problems": {source.name: row for source, row in zip(sources, rows)},
    }
    (experiment_dir / "precheck_summary.json").write_text(json.dumps(summary, indent=2))
    return experiment_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--domain", required=True, choices=sorted(_DOMAIN_REGISTRY))
    parser.add_argument("--vendor", required=True, help="a vendor block of config.yaml")
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--problems", type=int, default=None, help="first N problems only")
    parser.add_argument("--inference-workers", type=int, default=32)
    parser.add_argument("--output-base", type=Path, default=Path("benchmark/data"))
    parser.add_argument("--label", default="throughput_all")
    args = parser.parse_args()
    out = run(args.domain, args.vendor, args.frames_root, args.problems,
              args.inference_workers, args.output_base, args.label)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
