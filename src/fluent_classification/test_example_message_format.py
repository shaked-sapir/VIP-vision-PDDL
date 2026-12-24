"""``example_message_format: text`` sends the system prompt and example answers as plain strings.

    python -m pytest src/fluent_classification/test_example_message_format.py
"""

from types import SimpleNamespace

import pytest

import src.object_detection  # noqa: F401  (breaks a circular import in visualize)
from src.fluent_classification import image_llm_backend_factory as factory_module
from src.fluent_classification.image_llm_backend_factory import ImageLLMBackendFactory
from src.fluent_classification.openai_image_llm_backend import ExampleMessageFormat, OpenAIImageLLMBackend


def _capturing_backend(**kwargs):
    sent = {}
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="a: 2"))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None),
    )

    def create(**request):
        sent.update(request)
        return response

    backend = OpenAIImageLLMBackend(api_key="EMPTY", model="m", base_url="http://localhost:1/v1", **kwargs)
    backend.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return backend, sent


def _messages(backend, sent, tmp_path):
    image = tmp_path / "state_0.png"
    image.write_bytes(b"\x89PNG")
    backend.generate_text(system_prompt="sys", user_instruction="u", image_path=image,
                          examples=[(image, ["on(a,b): 2", "clear(a): 0"])])
    return sent["messages"]


def test_parts_is_the_default_and_unchanged(tmp_path):
    backend, sent = _capturing_backend()
    messages = _messages(backend, sent, tmp_path)
    assert backend.example_message_format is ExampleMessageFormat.PARTS
    assert messages[0]["content"] == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert messages[2] == {"role": "assistant", "content": [{"type": "text", "text": "on(a,b): 2\nclear(a): 0"}]}


def test_text_sends_plain_strings_with_real_line_breaks(tmp_path):
    backend, sent = _capturing_backend(example_message_format="text")
    messages = _messages(backend, sent, tmp_path)
    assert messages[0]["content"] == "sys"
    assert messages[2] == {"role": "assistant", "content": "on(a,b): 2\nclear(a): 0"}
    # images stay content parts
    assert messages[1]["content"][0]["type"] == "image_url"
    assert messages[3]["content"][0]["type"] == "image_url"


def test_an_unknown_format_is_refused():
    with pytest.raises(ValueError):
        OpenAIImageLLMBackend(api_key="EMPTY", model="m", base_url="http://localhost:1/v1", example_message_format="xml")


def test_the_factory_reads_the_vendor_setting(monkeypatch):
    config = {
        "glm": {"api": "openai", "api_key": "EMPTY", "base_url": "http://localhost:1/v1", "example_message_format": "text",
                "fluent_classification_model": {"model_name": "g", "temperature": 0.0}},
        "qwen": {"api": "openai", "api_key": "EMPTY", "base_url": "http://localhost:1/v1",
                 "fluent_classification_model": {"model_name": "q", "temperature": 0.0}},
    }
    monkeypatch.setattr(factory_module, "load_config", lambda: config)
    assert ImageLLMBackendFactory.create("glm", "fluent_classification").example_message_format is ExampleMessageFormat.TEXT
    assert ImageLLMBackendFactory.create("qwen", "fluent_classification").example_message_format is ExampleMessageFormat.PARTS
