"""Test-only stand-ins: a counting LLM backend and a blocks classifier over it."""

from __future__ import annotations

import hashlib
import itertools
import json
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

from src.fluent_classification.llm_fluent_classifier import LLMFluentClassifier

DEFAULT_PROMPT = "Score every predicate of the image 0, 1 or 2."


class FakeImageBackend:
    """Replies from the image's bytes alone and counts the requests it served."""

    def __init__(self, model: str = "fake-vlm", temperature: float = 0.0,
                 request_extras: Optional[dict] = None, delay_seconds: float = 0.0,
                 unreadable: bool = False) -> None:
        self.model = model
        self.temperature = temperature
        self.request_extras = dict(request_extras or {})
        self.delay_seconds = delay_seconds
        self.unreadable = unreadable
        self.fail_on: set = set()
        self.requested: List[str] = []
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        """Requests served so far."""
        with self._lock:
            return len(self.requested)

    def generate_text(self, system_prompt, user_instruction, image_path, temperature=None,
                      examples=None, cache_key=None) -> str:
        """One ``<predicate>: <score>`` line per example-answer predicate, scored from the image."""
        with self._lock:
            self.requested.append(Path(image_path).name)
        time.sleep(self.delay_seconds)
        content = Path(image_path).read_bytes()
        if content in self.fail_on:
            raise RuntimeError(f"backend failed on {Path(image_path).name}")
        if self.unreadable:
            return "I cannot tell."
        predicates = [line.rsplit(":", 1)[0] for line in examples[0][1]]
        return "\n".join(
            f"{p}: {hashlib.sha256(content + p.encode()).digest()[0] % 3}" for p in predicates)


class FakeBlocksClassifier(LLMFluentClassifier):
    """A blocks classifier with a settable prompt, over ``on`` and ``clear``."""

    def __init__(self, llm_backend, init_state_image_path: Path, objects: Sequence[str],
                 example_dir: Path | None = None, system_prompt: str = DEFAULT_PROMPT,
                 example_facts: Optional[List[str]] = None) -> None:
        self._prompt = system_prompt
        super().__init__(
            llm_backend=llm_backend, type_to_objects={"block": list(objects)},
            init_state_image_path=init_state_image_path, example_dir=example_dir)
        self.imaged_obj_to_gym_obj_name = {name: name for name in objects}
        facts = example_facts if example_facts is not None else [f"clear({objects[0]}:block)"]
        self.fewshot_examples = [(self.example_image_path, facts)]

    def _get_system_prompt(self) -> str:
        return self._prompt

    def _generate_all_possible_predicates(self) -> set[str]:
        blocks = self.type_to_objects["block"]
        return ({f"clear({b}:block)" for b in blocks}
                | {f"on({a}:block,{b}:block)" for a, b in itertools.permutations(blocks, 2)})


def write_example_dir(folder: Path, image_bytes: bytes = b"example") -> Path:
    """An example folder: one frame and a one-step GT trajectory JSON."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "state_0000.png").write_bytes(image_bytes)
    (folder / "example_trajectory.json").write_text(json.dumps([{
        "step": 1, "current_state": {"literals": []}, "ground_action": "noop()",
        "next_state": {"literals": []}}]))
    return folder
