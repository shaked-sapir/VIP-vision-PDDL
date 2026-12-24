"""``answer_format: tolerant`` repairs the spelling of an answer and nothing else.

    python -m pytest src/fluent_classification/test_answer_normalization.py
"""

import re

import pytest

import src.object_detection  # noqa: F401  (breaks a circular import in visualize)
from src.fluent_classification import image_llm_backend_factory as factory_module
from src.fluent_classification.answer_normalization import AnswerFormat, normalize_answer
from src.fluent_classification.image_llm_backend_factory import ImageLLMBackendFactory
from src.fluent_classification.llm_depot_fluent_classifier import LLMDepotFluentClassifier
from src.fluent_classification.llm_fluent_classifier import LLMFluentClassifier
from src.fluent_classification.llm_hanoi_fluent_classifier import LLMHanoiFluentClassifier

DEFAULT = LLMFluentClassifier._get_result_regex()
DEPOT = LLMDepotFluentClassifier._get_result_regex()
HANOI = LLMHanoiFluentClassifier._get_result_regex()


@pytest.mark.parametrize("regex, reply, expected", [
    (DEPOT, "in-truck(p1:package, t1:truck): 2", [("in-truck(p1:package,t1:truck)", "2")]),
    (DEPOT, '"clear(p3:package)": 0,', [("clear(p3:package)", "0")]),
    (DEFAULT, "**on(a:block, b:block)**: 2", [("on(a:block,b:block)", "2")]),
    (DEFAULT, "handempty(): 2", [("handempty()", "2")]),
    (HANOI, "on-disc(d1:disc, d2:disc): 2\\nsmaller-peg(peg1:peg, d1:disc): 0",
     [("on-disc(d1:disc,d2:disc)", "2"), ("smaller-peg(peg1:peg,d1:disc)", "0")]),
])
def test_misspelled_facts_are_read(regex, reply, expected):
    assert re.findall(regex, normalize_answer(reply)) == expected


@pytest.mark.parametrize("regex, reply", [
    (DEPOT, "at(p1:package,D1:depot): 2\nclear(p1:package): 0"),
    (DEFAULT, "<answer>[on(a:block,b:block): 2, clear(a:block): 1]</answer>"),
    (HANOI, "clear-peg(peg1:peg): 2\non-peg(d1:disc,peg2:peg): 0"),
])
def test_a_well_formed_answer_reads_the_same(regex, reply):
    assert re.findall(regex, normalize_answer(reply)) == re.findall(regex, reply)


def test_a_predicate_without_a_score_stays_unread():
    assert re.findall(DEPOT, normalize_answer("clear(p1: package) is unclear\n...]")) == []


@pytest.mark.parametrize("block, expected", [({}, AnswerFormat.STRICT),
                                             ({"answer_format": "tolerant"}, AnswerFormat.TOLERANT)])
def test_the_vendor_block_names_the_format(monkeypatch, block, expected):
    config = {"v": {"api": "openai", "api_key": "EMPTY", "base_url": "http://localhost:1/v1",
                    "fluent_classification_model": {"model_name": "m", "temperature": 0}, **block}}
    monkeypatch.setattr(factory_module, "load_config", lambda: config)
    assert ImageLLMBackendFactory.create("v", "fluent_classification").answer_format is expected
