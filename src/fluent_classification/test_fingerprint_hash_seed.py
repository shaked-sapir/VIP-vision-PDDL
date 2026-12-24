"""A classifier's cache fingerprint does not depend on the process's hash seed.

    python -m pytest src/fluent_classification/test_fingerprint_hash_seed.py

Each domain's detector and classifier are built over the domain's example
folder in two processes with different ``PYTHONHASHSEED``.
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_PROBE = """
import contextlib, io, sys
from pathlib import Path
import src.object_detection  # noqa: F401
from src.fluent_classification.classification_cache import identity_fingerprint
from src.fluent_classification.testing_fakes import FakeImageBackend
from src.trajectory_handlers.llm_blocks_trajectory_handler import LLMBlocksImageTrajectoryHandler
from src.trajectory_handlers.llm_depot_trajectory_handler import LLMDepotImageTrajectoryHandler
from src.trajectory_handlers.llm_gripper_trajectory_handler import LLMGripperImageTrajectoryHandler
from src.trajectory_handlers.llm_hanoi_trajectory_handler import LLMHanoiImageTrajectoryHandler
from src.trajectory_handlers.llm_npuzzle_trajectory_handler import LLMNpuzzleImageTrajectoryHandler

HANDLERS = {
    "blocks": LLMBlocksImageTrajectoryHandler, "depot": LLMDepotImageTrajectoryHandler,
    "gripper": LLMGripperImageTrajectoryHandler, "hanoi": LLMHanoiImageTrajectoryHandler,
    "n_puzzle": LLMNpuzzleImageTrajectoryHandler,
}
for folder, handler in HANDLERS.items():
    example = Path("src/domains") / folder / "example"
    frame = sorted(example.glob("*.png"))[0]
    with contextlib.redirect_stdout(io.StringIO()):
        objects = handler.detector_class(
            llm_backend=FakeImageBackend(), init_state_image_path=frame).detect(str(frame))
        classifier = handler.classifier_class(
            llm_backend=FakeImageBackend(), type_to_objects=objects,
            init_state_image_path=frame, example_dir=example)
        identity = classifier.cache_identity()
    sys.stdout.write(f"{folder} {identity_fingerprint(identity)} {identity['system_prompt']!r}\\n")
"""


def _fingerprints(hash_seed: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=PROJECT_ROOT, capture_output=True, text=True,
        env={**os.environ, "PYTHONHASHSEED": hash_seed}, check=True)
    return "\n".join(line for line in result.stdout.splitlines()
                     if line.split(" ", 1)[0] in {"blocks", "depot", "gripper", "hanoi", "n_puzzle"})


def test_two_hash_seeds_give_the_same_fingerprints_in_every_domain() -> None:
    first, second = _fingerprints("1"), _fingerprints("2")

    assert len(first.splitlines()) == 5
    assert first == second
