"""``benchmark/vlm_precheck.py`` with one JSONL row per chat response.

Each row holds the finish reason, the completion tokens, the lengths of the
answer and of the reasoning text and the last characters of both, so a run can
be checked for answers that never left the thinking block::

    VIP_RAW_LOG=logs/raw.jsonl python -m scripts.cluster_image.vlm_precheck_raw \\
        --domain hanoi --vendor vllm_gemma4_12b_think --frames-root <frames> --problems 5
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Callable

from benchmark import vlm_precheck
from src.fluent_classification.openai_image_llm_backend import OpenAIImageLLMBackend

TAIL_CHARS = int(os.environ.get("VIP_RAW_TAIL_CHARS", "400"))
_LOCK = threading.Lock()


def _row(response: Any) -> dict:
    """The fields of one chat response that the log keeps."""
    choice = response.choices[0]
    content = choice.message.content or ""
    reasoning = getattr(choice.message, "reasoning", None) or getattr(choice.message, "reasoning_content", None) or ""
    usage = getattr(response, "usage", None)
    return {
        "finish_reason": choice.finish_reason,
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "content_tail": content[-TAIL_CHARS:],
        "reasoning_tail": reasoning[-TAIL_CHARS:],
    }


def _logged(create: Callable[..., Any], log_path: Path) -> Callable[..., Any]:
    """Wrap a chat-completions ``create`` so every response is appended to ``log_path``."""

    def wrapped(**request: Any) -> Any:
        response = create(**request)
        with _LOCK, log_path.open("a") as handle:
            handle.write(json.dumps(_row(response)) + "\n")
        return response

    wrapped._raw_logged = True
    return wrapped


def _patch_backend(log_path: Path) -> None:
    """Route every ``OpenAIImageLLMBackend`` request through the response log."""
    original = OpenAIImageLLMBackend.generate_text

    def generate_text(self: OpenAIImageLLMBackend, *args: Any, **kwargs: Any) -> str:
        completions = self.client.chat.completions
        if not getattr(completions.create, "_raw_logged", False):
            completions.create = _logged(completions.create, log_path)
        return original(self, *args, **kwargs)

    OpenAIImageLLMBackend.generate_text = generate_text


def main() -> None:
    """CLI entry point: the pre-check's own arguments; the log path comes from ``VIP_RAW_LOG``."""
    _patch_backend(Path(os.environ["VIP_RAW_LOG"]))
    vlm_precheck.main()


if __name__ == "__main__":
    main()
