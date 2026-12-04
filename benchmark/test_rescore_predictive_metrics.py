"""Tests for re-scoring an experiment's rows on freshly generated test states.

    python -m pytest benchmark/test_rescore_predictive_metrics.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark import rescore_predictive_metrics as rescore
from benchmark.evaluation.test_states_generator import TestStatesRule

OLD = {"pred_app_precision": 0.1, "pred_app_recall": 0.2, "pred_eff_precision": 0.3,
       "pred_eff_recall": 0.4, "pred_undefined_reason": None}
NEW = {"pred_app_precision": 0.9, "pred_app_recall": 0.8, "pred_eff_precision": 0.7,
       "pred_eff_recall": 0.6, "pred_undefined_reason": None}
UNDEFINED = {"pred_app_precision": None, "pred_app_recall": None, "pred_eff_precision": None,
             "pred_eff_recall": None, "pred_undefined_reason": "no_applicable_operator"}


def _cell(testing: Path, name: str, algorithms_with_model: dict) -> Path:
    cell = testing / name
    cell.mkdir(parents=True)
    rows = [{"algorithm": alg, "solving_ratio": 0.5, **OLD} for alg in algorithms_with_model]
    (cell / "fold_result.json").write_text(json.dumps(rows))
    (cell / "fold_info.json").write_text(json.dumps({"fold": 0, "test_problems": ["problem0"]}))
    (cell / "domain_reference.pddl").write_text("(define (domain d))")
    for alg, has_model in algorithms_with_model.items():
        if has_model:
            (cell / f"learned_domain_{alg}.pddl").write_text(f"; {alg}")
    return cell


@pytest.fixture
def experiment(tmp_path: Path) -> Path:
    """A two-fold experiment with one corpus problem and stale test states."""
    exp = tmp_path / "results" / "npuzzle" / "EXP"
    testing = exp / "testing"
    _cell(testing, "fold0_numtrajs3_gtrate0", {"A": True, "B": True})
    _cell(testing, "fold0_numtrajs4_gtrate0", {"A": True, "LOST": False})
    _cell(testing, "fold1_numtrajs3_gtrate0", {"A": True})
    (testing / "fold0_gtrate0_shared").mkdir()
    (exp / "evaluation_results").mkdir()
    (exp / "evaluation_results" / "run_params.json").write_text(json.dumps({"normalized": False}))
    problem = tmp_path / "corpus" / "training" / "image_trajectories" / "problem0"
    problem.mkdir(parents=True)
    (problem / "problem0.pddl").write_text("(define (problem p))")
    return exp


@pytest.fixture
def fakes(monkeypatch):
    """Replace generation and scoring; record what each was asked for."""
    calls = {"generate": [], "score": []}

    def fake_generate(domain_ref_path, test_problem_paths, output_dir, seed, rule):
        calls["generate"].append({"seed": seed, "rule": rule, "problems": test_problem_paths,
                                  "cwd": Path.cwd()})
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "test_states.json"
        path.write_text(json.dumps({"problem0.pddl": [["(p)"]]}))
        return path

    def fake_score(model, ref, test_states, problems):
        calls["score"].append({"model": Path(model).name, "test_states": Path(test_states)})
        return dict(UNDEFINED if Path(model).name.endswith("_B.pddl") else NEW)

    monkeypatch.setattr(rescore, "generate_predictive_power_test_states", fake_generate)
    monkeypatch.setattr(rescore, "evaluate_predictive_power", fake_score)
    return calls


def _run(experiment: Path, tmp_path: Path, rule=TestStatesRule.MIN_DISTINCT) -> dict:
    return rescore.rescore_experiment(
        experiment, tmp_path / "corpus", tmp_path / "out", rule, workers=1,
    )


def _rows(tmp_path: Path, cell: str) -> dict:
    path = tmp_path / "out" / "npuzzle" / "EXP" / "testing" / cell / "fold_result.json"
    return {row["algorithm"]: row for row in json.loads(path.read_text())}


def test_fold_groups_are_keyed_by_fold_and_gt_rate(experiment: Path):
    groups = rescore.fold_groups(experiment / "testing")
    assert {key: [c.name for c in cells] for key, cells in groups.items()} == {
        (0, 0): ["fold0_numtrajs3_gtrate0", "fold0_numtrajs4_gtrate0"],
        (1, 0): ["fold1_numtrajs3_gtrate0"],
    }


def test_each_fold_generates_once_with_the_fold_seed_and_the_rule(experiment, tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(rescore, "ProcessPoolExecutor", _InlinePool)
    _run(experiment, tmp_path, TestStatesRule.PLAN_ONLY)
    assert sorted(c["seed"] for c in fakes["generate"]) == [42, 43]
    assert {c["rule"] for c in fakes["generate"]} == {TestStatesRule.PLAN_ONLY}
    assert all(Path(c["problems"][0]).name == "problem0.pddl" for c in fakes["generate"])


def test_the_rows_keep_their_other_fields_and_take_the_new_scores(experiment, tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(rescore, "ProcessPoolExecutor", _InlinePool)
    totals = _run(experiment, tmp_path)
    rows = _rows(tmp_path, "fold0_numtrajs3_gtrate0")
    assert rows["A"] == {"algorithm": "A", "solving_ratio": 0.5, **NEW}
    assert rows["B"] == {"algorithm": "B", "solving_ratio": 0.5, **UNDEFINED}
    assert totals == {"cells": 3, "rows": 5, "rows_scored": 3, "rows_undefined": 1, "no_model": 1,
                      "models_from_sibling": 0}


def test_a_row_without_its_model_holds_no_value_and_no_reason(experiment, tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(rescore, "ProcessPoolExecutor", _InlinePool)
    _run(experiment, tmp_path)
    lost = _rows(tmp_path, "fold0_numtrajs4_gtrate0")["LOST"]
    assert lost["solving_ratio"] == 0.5
    assert all(lost[key] is None for key in OLD)


def test_scoring_reads_the_new_states_and_the_source_is_untouched(experiment, tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(rescore, "ProcessPoolExecutor", _InlinePool)
    before = {p: p.read_bytes() for p in experiment.rglob("*") if p.is_file()}
    _run(experiment, tmp_path)
    out = (tmp_path / "out").resolve()
    assert all(out in c["test_states"].resolve().parents for c in fakes["score"])
    assert all(out in c["cwd"].resolve().parents for c in fakes["generate"])
    assert {p: p.read_bytes() for p in experiment.rglob("*") if p.is_file()} == before


def test_the_mirror_carries_the_cell_metadata_and_the_record(experiment, tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(rescore, "ProcessPoolExecutor", _InlinePool)
    _run(experiment, tmp_path)
    out_exp = tmp_path / "out" / "npuzzle" / "EXP"
    cell = out_exp / "testing" / "fold1_numtrajs3_gtrate0"
    assert (cell / "fold_info.json").exists() and (cell / "domain_reference.pddl").exists()
    assert (out_exp / "evaluation_results" / "run_params.json").exists()
    assert (out_exp / "testing" / "fold1_gtrate0_shared" / "predictive_power_test_states"
            / "test_states.json").exists()
    info = json.loads((out_exp / "rescore_info.json").read_text())
    assert info["test_states_rule"] == "min_distinct"
    assert info["source_experiment"] == str(experiment.resolve())


def _sibling_with(tmp_path: Path, label: str, learning_time: float) -> rescore.SiblingModels:
    cell = tmp_path / "sibling" / "testing" / "fold0_numtrajs4_gtrate0"
    cell.mkdir(parents=True)
    (cell / "fold_result.json").write_text(json.dumps(
        [{"algorithm": label, "learning_time_seconds": learning_time}]))
    (cell / f"learned_domain_{label}.pddl").write_text("; sibling")
    return rescore.SiblingModels(tmp_path / "sibling", label_suffix="__reasoning=off")


def _give_lost_row(experiment: Path, label: str, learning_time: float) -> None:
    path = experiment / "testing" / "fold0_numtrajs4_gtrate0" / "fold_result.json"
    rows = json.loads(path.read_text())
    rows[1].update(algorithm=label, learning_time_seconds=learning_time)
    path.write_text(json.dumps(rows))


def test_a_row_takes_its_model_from_the_same_run_of_a_sibling(experiment, tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(rescore, "ProcessPoolExecutor", _InlinePool)
    _give_lost_row(experiment, "LOST__reasoning=off", 12.5)
    sibling = _sibling_with(tmp_path, "LOST", 12.5)
    totals = rescore.rescore_experiment(experiment, tmp_path / "corpus", tmp_path / "out",
                                        TestStatesRule.MIN_DISTINCT, 1, sibling)
    row = _rows(tmp_path, "fold0_numtrajs4_gtrate0")["LOST__reasoning=off"]
    assert row["pred_app_precision"] == NEW["pred_app_precision"]
    assert (totals["no_model"], totals["models_from_sibling"]) == (0, 1)


def test_a_sibling_row_from_another_run_is_not_used(experiment, tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(rescore, "ProcessPoolExecutor", _InlinePool)
    _give_lost_row(experiment, "LOST__reasoning=off", 12.5)
    sibling = _sibling_with(tmp_path, "LOST", 99.0)
    totals = rescore.rescore_experiment(experiment, tmp_path / "corpus", tmp_path / "out",
                                        TestStatesRule.MIN_DISTINCT, 1, sibling)
    assert (totals["no_model"], totals["models_from_sibling"]) == (1, 0)


def test_an_unresolved_data_dir_skips_the_experiment(experiment, tmp_path, fakes):
    assert rescore.rescore_experiment(experiment, None, tmp_path / "out",
                                      TestStatesRule.MIN_DISTINCT, workers=1) is None
    assert not (tmp_path / "out").exists()


class _InlinePool:
    """A ProcessPoolExecutor stand-in that runs each task in the calling process."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self) -> "_InlinePool":
        return self

    def __exit__(self, *exc) -> None:
        return None

    def submit(self, fn, *args):
        from concurrent.futures import Future
        future: Future = Future()
        future.set_result(fn(*args))
        return future
