import threading
import time
from abc import ABC
from enum import Enum
from pathlib import Path

from openai import OpenAI
from typing import Dict, List

from src.fluent_classification.answer_normalization import AnswerFormat
from src.fluent_classification.image_llm_backend_protocol import ImageLLMBackend
from src.utils.visualize import encode_image_to_base64


class ExampleMessageFormat(str, Enum):
    """How the system prompt and the example answers are sent."""

    PARTS = "parts"  # a list of content parts
    TEXT = "text"  # a plain string


class OpenAIImageLLMBackend(ImageLLMBackend, ABC):
    system_prompt: str

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        base_url: str | None = None,
        request_extras: dict | None = None,
        example_message_format: ExampleMessageFormat | str = ExampleMessageFormat.PARTS,
        answer_format: AnswerFormat | str = AnswerFormat.STRICT,
    ) -> None:
        """
        Args:
            base_url: An OpenAI-compatible server to send requests to instead of
                api.openai.com, such as a vLLM server serving an open VLM.
                ``None`` is the OpenAI API.
            request_extras: Extra fields merged into every chat request, such
                as vLLM's ``chat_template_kwargs`` or ``reasoning_effort``.
            example_message_format: ``text`` sends the system prompt and each
                example answer as a plain string (images stay content parts).
            answer_format: ``tolerant`` has the classifier repair the spelling of
                this model's answers before reading them.
        """
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.request_extras = dict(request_extras or {})
        self.example_message_format = ExampleMessageFormat(example_message_format)
        self.answer_format = AnswerFormat(answer_format)
        self.prompt_tokens_total = 0
        self.prompt_tokens_cached = 0
        self.completion_tokens_total = 0
        self.calls = 0
        self.request_seconds_total = 0.0
        # One backend serves every worker of a window under concurrent
        # inference, and `+=` is not atomic: without this the ratio reads low,
        # which is the one number that says whether the caching works.
        self._usage_lock = threading.Lock()

    def generate_text(
        self,
        system_prompt: str,
        user_instruction: str,
        image_path: Path | str,
        temperature: float = None,
        examples: List[tuple[Path | str, List[str]]] | None = None,
        cache_key: str | None = None,
    ) -> str:
        temperature = temperature if temperature is not None else self.temperature

        messages = [
            {
                "role": "system",
                "content": self._text_content(system_prompt, cache_control=True),
            }
        ]

        # Few-shot examples
        if examples:
            for example_img, example_facts in examples:
                example_b64 = encode_image_to_base64(example_img)
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{example_b64}"
                                },
                            },
                            {
                                "type": "text",
                                "text": (
                                    "Example image. According to the definitions "
                                    "in the system prompt, this is the correct "
                                    "answer for this image, in the required format."
                                ),
                            },
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": self._text_content("\n".join(example_facts)),
                    }
                )

        # Target image
        target_b64 = encode_image_to_base64(image_path)
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{target_b64}"},
                    },
                    {"type": "text", "text": user_instruction},
                ],
            }
        )

        # The prompt prefix is identical for every image of a corpus (one walk
        # over one problem -> one object universe), so it caches -- but only if
        # the requests reach the backend that holds it. `prompt_cache_key` is
        # the routing hint; without it a long run scatters across machines.
        request = {
            "model": self.model,
            "temperature": temperature,
            "messages": messages,
        }
        if cache_key is not None:
            request["prompt_cache_key"] = cache_key
        request.update(self.request_extras)

        started = time.perf_counter()
        response = self.client.chat.completions.create(**request)
        self._record_cache_usage(response)
        self._record_call(response, time.perf_counter() - started)
        # A reasoning parser returns content None when the answer never left the thinking block.
        return (response.choices[0].message.content or "").strip()

    def _text_content(self, text: str, cache_control: bool = False):
        """A text message's content in this backend's example message format."""
        if self.example_message_format is ExampleMessageFormat.TEXT:
            return text
        part = {"type": "text", "text": text}
        if cache_control:
            part["cache_control"] = {"type": "ephemeral"}
        return [part]

    def _record_cache_usage(self, response) -> None:
        """Accumulate cached-vs-total prompt tokens, so a miss is visible.

        Silent misses are the failure mode worth catching: the run completes
        either way, and only the bill differs.
        """
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0
        total = getattr(usage, "prompt_tokens", 0) or 0
        with self._usage_lock:
            self.prompt_tokens_total += total
            self.prompt_tokens_cached += cached

    def _record_call(self, response, seconds: float) -> None:
        """Accumulate the call count, completion tokens and request time."""
        usage = getattr(response, "usage", None)
        completion = getattr(usage, "completion_tokens", 0) or 0
        with self._usage_lock:
            self.calls += 1
            self.completion_tokens_total += completion
            self.request_seconds_total += seconds

    def usage(self) -> Dict[str, float]:
        """Token, call and request-time totals of this backend so far."""
        with self._usage_lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens_total,
                "cached_tokens": self.prompt_tokens_cached,
                "completion_tokens": self.completion_tokens_total,
                "request_seconds": round(self.request_seconds_total, 3),
            }

    @property
    def cache_hit_ratio(self) -> float:
        """Share of prompt tokens served from cache, or 0.0 before any call."""
        if not self.prompt_tokens_total:
            return 0.0
        return self.prompt_tokens_cached / self.prompt_tokens_total
