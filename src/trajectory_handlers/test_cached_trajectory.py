"""A trajectory built through the classification cache, and one with unclassified endpoints.

    python -m pytest src/trajectory_handlers/test_cached_trajectory.py
"""

from pathlib import Path
from typing import List, Optional

import pytest
from pddl_plus_parser.lisp_parsers import DomainParser

import src.object_detection  # noqa: F401  (breaks a circular import in visualize)
from src.fluent_classification.classification_cache import (
    CachingFluentClassifier,
    ClassificationCache,
)
from src.fluent_classification.testing_fakes import (
    FakeBlocksClassifier,
    FakeImageBackend,
    write_example_dir,
)
from src.trajectory_handlers.frame_classification import (
    ConcurrentFrameClassifier,
    SequentialFrameClassifier,
)
from src.trajectory_handlers.image_trajectory_handler import ImageTrajectoryHandler
from src.utils.gt_setup import GtSetup

BLOCKS_DOMAIN = Path(__file__).parents[1] / "domains" / "blocks" / "blocks.pddl"
OBJECTS = ("a", "b", "c")
ACTIONS = ["pick-up(a:block)", "put-down(a:block)", "pick-up(b:block)", "put-down(b:block)"]
#: Frame contents by index; frames 1 and 3 hold the same image.
FRAMES = [b"s0", b"s1", b"s2", b"s1", b"s4"]

STRATEGIES = [
    pytest.param(SequentialFrameClassifier, id="sequential"),
    pytest.param(lambda: ConcurrentFrameClassifier(max_workers=8), id="concurrent"),
]


class _Handler(ImageTrajectoryHandler):
    """The base pipeline over an injected classifier."""

    def __init__(self, classifier, **kwargs) -> None:
        super().__init__(domain_name="blocks", **kwargs)
        self.domain = DomainParser(BLOCKS_DOMAIN, partial_parsing=True).parse_domain()
        self.object_detector = object()
        self.fluent_classifier = classifier

    def init_visual_components(self, *args, **kwargs) -> None:
        """Nothing to initialise."""

    def run_pipeline(self, problem_name: str, images_path: Path, **kwargs) -> List[dict]:
        """Classify the folder's frames and write the trajectory and its masking."""
        return self.create_trajectory_and_masks(problem_name, ACTIONS, images_path)


def _problem(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    for index, content in enumerate(FRAMES):
        (folder / f"state_{index:04d}.png").write_bytes(content)
    return folder


def _classifier(tmp_path: Path, backend: FakeImageBackend, cache_dir: Optional[Path]):
    example = write_example_dir(tmp_path / "example")
    classifier = FakeBlocksClassifier(
        backend, example / "state_0000.png", OBJECTS, example_dir=example)
    if cache_dir is None:
        return classifier
    return CachingFluentClassifier(classifier, ClassificationCache(cache_dir, poll_seconds=0.01))


def _run(tmp_path: Path, name: str, *, cache_dir: Optional[Path] = None, strategy=SequentialFrameClassifier,
         backend: Optional[FakeImageBackend] = None, **handler_kwargs):
    """Run the pipeline on a fresh copy of the problem; return (steps, trajectory, masking lines, backend)."""
    backend = backend or FakeImageBackend()
    folder = _problem(tmp_path / name, "problem0")
    handler = _Handler(
        _classifier(tmp_path, backend, cache_dir), frame_classifier=strategy(), **handler_kwargs)
    steps = handler.run_pipeline("problem0", folder)
    trajectory = (folder / "problem0.trajectory").read_text()
    masking = [frozenset(line.split(", ")) for line in (folder / "problem0.masking_info").read_text().splitlines()]
    return steps, trajectory, masking, backend


@pytest.mark.parametrize("strategy", STRATEGIES)
class TestCachedTrajectory:
    def test_cold_and_warm_runs_equal_the_uncached_run(self, tmp_path, strategy):
        plain = _run(tmp_path, "plain", strategy=strategy)
        cold = _run(tmp_path, "cold", cache_dir=tmp_path / "cache", strategy=strategy)
        warm = _run(tmp_path, "warm", cache_dir=tmp_path / "cache", strategy=strategy)

        assert cold[:3] == plain[:3]
        assert warm[:3] == plain[:3]
        assert any(plain[2]), "the fake must mask something"

    def test_each_distinct_image_is_requested_once(self, tmp_path, strategy):
        plain_backend = _run(tmp_path, "plain", strategy=strategy)[3]
        cold_backend = _run(tmp_path, "cold", cache_dir=tmp_path / "cache", strategy=strategy)[3]
        warm_backend = _run(tmp_path, "warm", cache_dir=tmp_path / "cache", strategy=strategy)[3]

        assert plain_backend.calls == len(FRAMES)
        assert cold_backend.calls == len(set(FRAMES))
        assert warm_backend.calls == 0

    def test_the_repeated_image_keeps_its_frame_positions(self, tmp_path, strategy):
        steps = _run(tmp_path, "cold", cache_dir=tmp_path / "cache", strategy=strategy)[0]
        assert steps[0]["next_state"] == steps[2]["next_state"]
        assert steps[0]["next_state"] != steps[1]["next_state"]


class TestUnclassifiedEndpoints:
    def test_default_classifies_every_frame(self, tmp_path):
        backend = _run(tmp_path, "all")[3]
        assert sorted(backend.requested) == [f"state_{i:04d}.png" for i in range(len(FRAMES))]

    @pytest.mark.parametrize("setup, skipped", [
        (GtSetup.INIT_FINAL, {0, 4}), (GtSetup.INIT, {0}), (GtSetup.FINAL, {4}), (GtSetup.NONE, set())])
    def test_the_setups_frames_are_not_requested(self, tmp_path, setup, skipped):
        backend = _run(tmp_path, "skip", unclassified_gt_setup=setup)[3]
        expected = [f"state_{i:04d}.png" for i in range(len(FRAMES)) if i not in skipped]
        assert sorted(backend.requested) == expected

    def test_unclassified_states_are_fully_masked_and_interior_states_unchanged(self, tmp_path):
        full_steps, _, full_masking, _ = _run(tmp_path, "all")
        steps, _, masking, _ = _run(tmp_path, "skip", unclassified_gt_setup=GtSetup.INIT_FINAL)
        universe = 3 + 6

        assert steps[0]["current_state"]["literals"] == [] and steps[-1]["next_state"]["literals"] == []
        assert len(steps[0]["current_state"]["unknown"]) == universe
        assert len(steps[-1]["next_state"]["unknown"]) == universe
        assert len(masking[0]) == universe and len(masking[-1]) == universe
        assert masking[1:-1] == full_masking[1:-1]
        assert [s["next_state"] for s in steps[:-1]] == [s["next_state"] for s in full_steps[:-1]]

    def test_own_frame_0_example_keeps_its_state_0(self, tmp_path):
        folder = _problem(tmp_path / "own", "problem0")
        write_example_dir(folder).joinpath("state_0000.png").write_bytes(FRAMES[0])
        backend = FakeImageBackend()
        classifier = FakeBlocksClassifier(backend, folder / "state_0000.png", OBJECTS)
        handler = _Handler(classifier, unclassified_gt_setup=GtSetup.INIT_FINAL)

        steps = handler.construct_trajectory_from_images(folder, ACTIONS)

        assert sorted(backend.requested) == ["state_0001.png", "state_0002.png", "state_0003.png"]
        assert steps[0]["current_state"]["literals"] == ["clear(a:block)"]
