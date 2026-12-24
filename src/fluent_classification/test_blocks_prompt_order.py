"""The blocks classifier's system prompt does not depend on the detected blocks' order.

    python -m pytest src/fluent_classification/test_blocks_prompt_order.py
"""

import src.object_detection  # noqa: F401  (breaks a circular import in visualize)
from src.fluent_classification.llm_blocks_fluent_classifier import LLMBlocksFluentClassifier


def _prompt(blocks: list[str]) -> str:
    classifier = LLMBlocksFluentClassifier.__new__(LLMBlocksFluentClassifier)
    classifier.type_to_objects = {"block": blocks}
    return classifier._get_system_prompt()


def test_the_prompt_is_the_same_for_every_order_of_the_blocks() -> None:
    assert _prompt(["red", "cyan", "blue"]) == _prompt(["blue", "red", "cyan"])
    assert "blue, cyan, red" in _prompt(["red", "cyan", "blue"])
