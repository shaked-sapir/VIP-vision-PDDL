"""``benchmark/vlm_precheck.py`` for a server whose reasoning parser can return an empty answer.

Qwen4 behind vLLM's ``qwen4`` reasoning parser sometimes writes its whole
output, the scored list included, without closing the thinking block; the
server then returns ``content: null`` and the text in the ``reasoning`` field.
This launcher reads the answer from that field when ``content`` is empty,
counts how often it did, and otherwise runs the pre-check unchanged::

    python -m scripts.cluster_image.qwen4_precheck --domain hanoi --vendor vllm_qwen4_think \\
        --frames-root benchmark/data/hanoi/precheck_frames__seed7/training/image_trajectories --problems 5
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict

from benchmark import vlm_precheck
from src.fluent_classification.openai_image_llm_backend import OpenAIImageLLMBackend

_COUNTS: Dict[str, int] = {"calls": 0, "answer_in_reasoning": 0, "not_stopped": 0}
_LOCK = threading.Lock()


def _reasoning_text(message: Any) -> str:
    """The reasoning text of a chat message, under either field name vLLM has used."""
    return getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""


def _with_reasoning_fallback(create: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a chat-completions ``create`` so an empty answer is read from the reasoning field."""

    def wrapped(**request: Any) -> Any:
        response = create(**request)
        choice = response.choices[0]
        with _LOCK:
            _COUNTS["calls"] += 1
            _COUNTS["not_stopped"] += int(choice.finish_reason != "stop")
            if not choice.message.content and _reasoning_text(choice.message):
                _COUNTS["answer_in_reasoning"] += 1
        if not choice.message.content:
            choice.message.content = _reasoning_text(choice.message)
        return response

    return wrapped


def _patch_backend() -> None:
    """Make every ``OpenAIImageLLMBackend`` request go through the fallback."""
    original = OpenAIImageLLMBackend.generate_text

    def generate_text(self: OpenAIImageLLMBackend, *args: Any, **kwargs: Any) -> str:
        completions = self.client.chat.completions
        if not getattr(completions.create, "_qwen4_fallback", False):
            wrapped = _with_reasoning_fallback(completions.create)
            wrapped._qwen4_fallback = True
            completions.create = wrapped
        return original(self, *args, **kwargs)

    OpenAIImageLLMBackend.generate_text = generate_text


def main() -> None:
    """CLI entry point: the pre-check's own arguments."""
    _patch_backend()
    try:
        vlm_precheck.main()
    finally:
        print(f"reasoning fallback: {_COUNTS}", flush=True)


if __name__ == "__main__":
    main()
