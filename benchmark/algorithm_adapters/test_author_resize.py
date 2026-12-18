"""The ICAPS papers' image preparation reproduced on real frames of every domain.

    python -m pytest benchmark/algorithm_adapters/test_author_resize.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
import torchvision
from PIL import Image
from torchvision import transforms

import src.milp  # noqa: F401  (puts the vendored ICAPS-26 code on sys.path)
from benchmark.algorithm_adapters.rosame_i_runner import AuthorResize, build_image_tf
from benchmark.backfill_baseline import _parse_resize
from benchmark.baselines.rosame_i_runner import _resize_tag
from dl.util.dataset import TraceResize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS = "small10__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"
DOMAINS = ("blocksworld", "depot", "gripper", "hanoi", "npuzzle")
TORCHVISION_ANTIALIASES_TENSORS = tuple(int(v) for v in torchvision.__version__.split("+")[0].split(".")[:2]) >= (0, 17)


def _frames(domain: str, limit: int = 4) -> List[Path]:
    pool = PROJECT_ROOT / "benchmark" / "data" / domain / CORPUS / "training" / "image_trajectories" / "problem0"
    frames = sorted(pool.glob("state_*.png"))[:limit]
    if not frames:
        pytest.skip(f"no frames of '{domain}' on this machine")
    return frames


def _authors_trace(paths: List[Path]) -> torch.Tensor:
    """``(T, C, H, W)`` in ``[0, 1]``, as ICAPS-26's ``load_data`` hands frames to ``TraceResize``."""
    stacked = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).float() / 255


def _ours(paths: List[Path], form: AuthorResize) -> torch.Tensor:
    tf = build_image_tf(form)
    return torch.stack([tf(Image.open(p).convert("RGB")) for p in paths])


@pytest.mark.parametrize("domain", DOMAINS)
def test_icaps26_equals_the_papers_square_resize(domain: str) -> None:
    paths = _frames(domain)
    trace = _authors_trace(paths)
    theirs = torch.stack([
        transforms.Resize((64, 64), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)(f)
        for f in trace
    ])
    ours = _ours(paths, AuthorResize.ICAPS26)
    assert ours.shape == (len(paths), 3, 64, 64)
    assert torch.allclose(ours, theirs, atol=1e-6)


@pytest.mark.skipif(not TORCHVISION_ANTIALIASES_TENSORS, reason="TraceResize's default antialias differs before torchvision 0.17")
@pytest.mark.parametrize("domain", DOMAINS)
def test_icaps26_equals_the_vendored_trace_resize(domain: str) -> None:
    paths = _frames(domain)
    assert torch.allclose(_ours(paths, AuthorResize.ICAPS26), TraceResize(size=64)(_authors_trace(paths)), atol=1e-6)


def test_the_vendored_trace_resize_is_a_bilinear_64_square() -> None:
    resize = TraceResize(size=64).resize
    assert tuple(resize.size) == (64, 64)
    assert resize.interpolation is transforms.InterpolationMode.BILINEAR


@pytest.mark.parametrize("domain", DOMAINS)
def test_icaps24_keeps_the_aspect_with_a_64_shorter_edge(domain: str) -> None:
    paths = _frames(domain, limit=1)
    width, height = Image.open(paths[0]).size
    ours = _ours(paths, AuthorResize.ICAPS24)
    assert min(ours.shape[-2:]) == 64
    assert abs(ours.shape[-1] / ours.shape[-2] - width / height) < 0.05


def test_the_papers_forms_parse_and_label() -> None:
    assert _parse_resize("icaps26") is AuthorResize.ICAPS26
    assert _parse_resize("ICAPS24") is AuthorResize.ICAPS24
    assert _resize_tag(AuthorResize.ICAPS26) == "icaps26-64x64"
    assert _resize_tag(AuthorResize.ICAPS24) == "icaps24-64"
    assert _resize_tag(None) == "native"


def test_a_papers_form_is_recorded_in_json_as_its_name() -> None:
    assert json.loads(json.dumps({"resize": AuthorResize.ICAPS26})) == {"resize": "icaps26"}
