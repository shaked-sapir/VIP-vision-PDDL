"""The flat-queue cache warmer: distinct images, shards, one call per image.

    python -m pytest benchmark/test_warm_classification_cache.py
"""

from pathlib import Path
from typing import List

import pytest

import src.object_detection  # noqa: F401  (breaks a circular import in visualize)
from benchmark.warm_classification_cache import (
    classified_frames,
    distinct_images,
    parse_shard,
    shard_images,
    warm,
)
from src.fluent_classification.classification_cache import (
    CachingFluentClassifier,
    ClassificationCache,
)
from src.fluent_classification.testing_fakes import (
    FakeBlocksClassifier,
    FakeImageBackend,
    write_example_dir,
)
from src.utils.gt_setup import GtSetup


def _problem(pool: Path, name: str, contents: List[bytes]) -> Path:
    folder = pool / name
    folder.mkdir(parents=True)
    for index, content in enumerate(contents):
        (folder / f"state_{index:06d}.png").write_bytes(content)
    return folder


@pytest.fixture
def problems(tmp_path: Path) -> List[Path]:
    pool = tmp_path / "pool"
    return [
        _problem(pool, "problem0", [b"s", b"a", b"b", b"a", b"e"]),
        _problem(pool, "problem1", [b"e", b"b", b"c", b"s"]),
        _problem(pool, "problem2", [b"x", b"y"]),
    ]


def _cached(tmp_path: Path, backend: FakeImageBackend) -> CachingFluentClassifier:
    example = write_example_dir(tmp_path / "example")
    classifier = FakeBlocksClassifier(
        backend, example / "state_0000.png", ("a", "b", "c"), example_dir=example)
    return CachingFluentClassifier(
        classifier, ClassificationCache(tmp_path / "cache", poll_seconds=0.01))


def test_endpoint_frames_of_the_setup_are_left_out(problems: List[Path]) -> None:
    names = [f.name for f in classified_frames(problems[0], GtSetup.INIT_FINAL)]

    assert names == ["state_000001.png", "state_000002.png", "state_000003.png"]
    assert classified_frames(problems[2], GtSetup.INIT_FINAL) == []
    assert len(classified_frames(problems[0], GtSetup.NONE)) == 5


def test_distinct_images_are_the_interior_contents_once_each(problems: List[Path]) -> None:
    images = distinct_images(problems, GtSetup.INIT_FINAL)

    assert sorted(path.read_bytes() for path in images.values()) == [b"a", b"b", b"c"]
    first_a = next(path for path in images.values() if path.read_bytes() == b"a")
    assert (first_a.parent.name, first_a.name) == ("problem0", "state_000001.png")


def test_shards_partition_the_images(problems: List[Path]) -> None:
    images = distinct_images(problems, GtSetup.NONE)
    shards = [shard_images(images, index, 3) for index in range(3)]

    assert sorted(p for shard in shards for p in shard) == sorted(images.values())
    assert sum(len(shard) for shard in shards) == len(images)


def test_a_shard_outside_its_count_is_rejected() -> None:
    assert parse_shard("1/4") == (1, 4)
    with pytest.raises(ValueError):
        parse_shard("4/4")


def test_warming_calls_once_per_image_and_a_second_pass_calls_nothing(
        tmp_path: Path, problems: List[Path]) -> None:
    backend = FakeImageBackend()
    classifier = _cached(tmp_path, backend)
    frames = list(distinct_images(problems, GtSetup.INIT_FINAL).values())

    assert warm(classifier, frames, workers=4) == []
    assert backend.calls == 3

    every_interior = [f for p in problems for f in classified_frames(p, GtSetup.INIT_FINAL)]
    assert warm(classifier, every_interior, workers=4) == []
    assert backend.calls == 3
    assert classifier.cache_usage() == {
        "classification_cache_hits": len(every_interior), "classification_cache_misses": 3}


def test_a_failed_image_is_reported_and_the_rest_are_stored(
        tmp_path: Path, problems: List[Path]) -> None:
    backend = FakeImageBackend()
    backend.fail_on = {b"b"}
    classifier = _cached(tmp_path, backend)
    frames = list(distinct_images(problems, GtSetup.INIT_FINAL).values())

    failures = warm(classifier, frames, workers=2)

    assert len(failures) == 1 and "RuntimeError" in failures[0]
    assert classifier.cache_usage()["classification_cache_misses"] == 2
