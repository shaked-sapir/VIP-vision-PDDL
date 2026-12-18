"""The repair tool scores only never-scored rows, from the models on disk.

    python -m pytest benchmark/test_repair_predictive_metrics.py
"""

from __future__ import annotations

import json

import benchmark.repair_predictive_metrics as repair

NULLS = {"pred_app_precision": None, "pred_app_recall": None, "pred_eff_precision": None,
         "pred_eff_recall": None, "pred_undefined_reason": None}
SCORED = {"pred_app_precision": 0.5, "pred_app_recall": 1.0, "pred_eff_precision": 1.0,
          "pred_eff_recall": 0.25, "pred_undefined_reason": None}
UNDEFINED = {**NULLS, "pred_undefined_reason": "no_applicable_operator"}


def _experiment(tmp_path, name, rows, models):
    cell = tmp_path / name / "testing" / "fold0_numtrajs3_gtrate0"
    states = cell / "predictive_power_test_states"
    states.mkdir(parents=True)
    (states / "test_states.json").write_text("{}")
    (cell / "fold_info.json").write_text(json.dumps({"test_problems": ["problem1"]}))
    (cell / "domain_reference.pddl").write_text("(define (domain d))")
    (cell / "fold_result.json").write_text(json.dumps(rows))
    for algorithm in models:
        (cell / f"learned_domain_{algorithm}.pddl").write_text("(define (domain d))")
    return cell


def _data(tmp_path):
    data = tmp_path / "data"
    (data / "training" / "trajectories" / "problem1").mkdir(parents=True)
    (data / "training" / "trajectories" / "problem1" / "problem1.pddl").write_text("(define)")
    return data


def _rows(cell):
    return {r["algorithm"]: r for r in json.loads((cell / "fold_result.json").read_text())}


def _record_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(
        repair, "evaluate_predictive_power",
        lambda model, ref, states, problems: calls.append(model) or SCORED,
    )
    return calls


def test_is_unscored_needs_no_value_and_no_reason():
    assert repair.is_unscored(NULLS)
    assert repair.is_unscored({})
    assert not repair.is_unscored(UNDEFINED)
    assert not repair.is_unscored({**NULLS, "pred_eff_recall": 0.0})


def test_only_unscored_rows_are_scored_and_other_fields_survive(tmp_path, monkeypatch):
    rows = [
        {"algorithm": "A", "precision_overall": 0.9, **NULLS},
        {"algorithm": "B", "precision_overall": 0.5, **UNDEFINED},
        {"algorithm": "C", "precision_overall": 0.1, **{**SCORED, "pred_app_precision": 0.75}},
    ]
    cell = _experiment(tmp_path, "exp", rows, models="ABC")
    calls = _record_calls(monkeypatch)

    counts = repair.repair_cell(cell, _data(tmp_path), None, dry_run=False)

    assert counts == {"rows": 1, "rows_scored": 1, "no_model": 0, "no_test_states": 0}
    assert [call.rsplit("/", 1)[-1] for call in calls] == ["learned_domain_A.pddl"]
    after = _rows(cell)
    assert after["A"] == {"algorithm": "A", "precision_overall": 0.9, **SCORED}
    assert after["B"] == rows[1] and after["C"] == rows[2]


def test_a_dry_run_counts_and_writes_nothing(tmp_path, monkeypatch):
    cell = _experiment(tmp_path, "exp", [{"algorithm": "A", **NULLS}], models="A")
    before = (cell / "fold_result.json").read_text()
    monkeypatch.setattr(repair, "evaluate_predictive_power", lambda *a, **k: 1 / 0)
    counts = repair.repair_cell(cell, _data(tmp_path), None, dry_run=True)
    assert counts["rows"] == 1 and counts["rows_scored"] == 0
    assert (cell / "fold_result.json").read_text() == before


def test_a_cell_without_test_states_is_counted_and_left_alone(tmp_path, monkeypatch):
    cell = _experiment(tmp_path, "exp", [{"algorithm": "A", **NULLS}], models="A")
    (cell / "predictive_power_test_states" / "test_states.json").unlink()
    monkeypatch.setattr(repair, "evaluate_predictive_power", lambda *a, **k: 1 / 0)
    counts = repair.repair_cell(cell, _data(tmp_path), None, dry_run=False)
    assert counts == {"rows": 1, "rows_scored": 0, "no_model": 0, "no_test_states": 1}


def test_a_missing_model_comes_from_the_same_run_in_another_experiment(tmp_path, monkeypatch):
    row = {"algorithm": "A", "learning_time_seconds": 12.5, **NULLS}
    cell = _experiment(tmp_path, "exp", [row], models="")
    source = _experiment(tmp_path, "source", [row], models="A")
    calls = _record_calls(monkeypatch)

    counts = repair.repair_cell(cell, _data(tmp_path), source.parent.parent, dry_run=False)

    assert counts["rows_scored"] == 1 and counts["no_model"] == 0
    assert calls == [str(source / "learned_domain_A.pddl")]
    assert _rows(cell)["A"]["pred_eff_recall"] == 0.25
    assert repair.is_unscored(_rows(source)["A"])


def test_another_experiments_model_of_a_different_run_is_not_used(tmp_path, monkeypatch):
    row = {"algorithm": "A", "learning_time_seconds": 12.5, **NULLS}
    cell = _experiment(tmp_path, "exp", [row], models="")
    source = _experiment(tmp_path, "source", [{**row, "learning_time_seconds": 99.0}], models="A")
    monkeypatch.setattr(repair, "evaluate_predictive_power", lambda *a, **k: 1 / 0)

    counts = repair.repair_cell(cell, _data(tmp_path), source.parent.parent, dry_run=False)

    assert counts == {"rows": 1, "rows_scored": 0, "no_model": 1, "no_test_states": 0}
