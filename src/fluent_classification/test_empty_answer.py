"""An answer with no content is an empty string, not a crash.

    python -m pytest src/fluent_classification/test_empty_answer.py
"""

from types import SimpleNamespace

import src.object_detection  # noqa: F401  (breaks a circular import in visualize)
from src.fluent_classification.openai_image_llm_backend import OpenAIImageLLMBackend


def _backend(content):
    """A backend whose client returns one message with the given content."""
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None),
    )
    completions = SimpleNamespace(create=lambda **request: response)
    backend = OpenAIImageLLMBackend(api_key="EMPTY", model="m", base_url="http://localhost:1/v1")
    backend.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return backend


def _generate(backend, image):
    return backend.generate_text(system_prompt="s", user_instruction="u", image_path=image)


def test_content_none_is_returned_as_an_empty_string(tmp_path):
    image = tmp_path / "state_0.png"
    image.write_bytes(b"\x89PNG")
    assert _generate(_backend(None), image) == ""


def test_content_is_returned_stripped(tmp_path):
    image = tmp_path / "state_0.png"
    image.write_bytes(b"\x89PNG")
    assert _generate(_backend("  on(a:block,b:block): 2\n"), image) == "on(a:block,b:block): 2"
