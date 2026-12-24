"""Spelling repairs applied to a VLM's answer before its scored predicates are extracted."""

import re
from enum import Enum

_ARGUMENTS = re.compile(r"\(([^()\n]*)\)")
_DECORATION = re.compile(r"[`*\"']")


class AnswerFormat(str, Enum):
    """How closely an answer must follow the ``<predicate>: <score>`` spelling."""

    STRICT = "strict"  # the answer is read as it is
    TOLERANT = "tolerant"  # the answer goes through :func:`normalize_answer` first


def normalize_answer(text: str) -> str:
    """``text`` with its spelling repaired; no predicate or score is added or changed.

    Literal ``\\n`` sequences become line breaks, quotes, asterisks and
    backticks are dropped, and spaces inside a predicate's parentheses are
    removed.
    """
    text = _DECORATION.sub("", text.replace("\\n", "\n"))
    return _ARGUMENTS.sub(lambda match: "(" + re.sub(r"\s+", "", match.group(1)) + ")", text)
