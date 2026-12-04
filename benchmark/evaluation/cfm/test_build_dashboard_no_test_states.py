"""Folds without test states in the dashboard's learning curves.

    python -m pytest benchmark/evaluation/cfm/test_build_dashboard_no_test_states.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pytest

from benchmark.evaluation.cfm.build_dashboard import (
    cell_learning_curves,
    instance_lacks_test_states,
    no_test_states_policy,
)

METRICS = ["pred_app_precision", "solving_ratio"]
NULLS = {"pred_app_precision": None, "pred_app_recall": None,
         "pred_eff_precision": None, "pred_eff_recall": None}


def _row(algorithm: str, precision: Optional[float], reason: Optional[str], solving: float = 0.5) -> dict:
    return {**NULLS, "algorithm": algorithm, "pred_app_precision": precision,
            "pred_undefined_reason": reason, "solving_ratio": solving}


def _instance(testing: Path, fold: int, rows: list, states: Optional[dict]) -> Path:
    inst = testing / f"fold{fold}_numtrajs3_gtrate0"
    inst.mkdir(parents=True)
    (inst / "fold_result.json").write_text(json.dumps(rows))
    if states is not None:
        shared = testing / f"fold{fold}_gtrate0_shared" / "predictive_power_test_states"
        shared.mkdir(parents=True)
        (shared / "test_states.json").write_text(json.dumps(states))
    return inst


@pytest.fixture
def testing(tmp_path: Path) -> Path:
    """Fold 0 scored; fold 1 without test states (old rows); fold 2 with a broken model."""
    root = tmp_path / "testing"
    _instance(root, 0, [_row("A", 0.8, None), _row("B", 0.6, None)],
              {"p0.pddl": [["(p)"]], "p1.pddl": []})
    _instance(root, 1, [_row("A", None, "no_simulator"), _row("B", None, "no_simulator")],
              {"p0.pddl": [], "p1.pddl": []})
    _instance(root, 2, [_row("A", 0.4, None), _row("B", None, "no_simulator")],
              {"p0.pddl": [["(p)"]]})
    return root


class TestInstanceLacksTestStates:
    def test_an_old_row_in_a_fold_with_an_empty_states_file(self, testing: Path):
        assert instance_lacks_test_states(testing / "fold1_numtrajs3_gtrate0")

    def test_no_simulator_beside_test_states_is_the_models_failure(self, testing: Path):
        assert not instance_lacks_test_states(testing / "fold2_numtrajs3_gtrate0")

    def test_a_scored_fold(self, testing: Path):
        assert not instance_lacks_test_states(testing / "fold0_numtrajs3_gtrate0")

    def test_the_recorded_reason_needs_no_states_file(self, tmp_path: Path):
        inst = _instance(tmp_path / "testing", 0, [_row("A", None, "no_test_states")], None)
        assert instance_lacks_test_states(inst)

    def test_no_simulator_without_a_states_file_is_not_assumed_stateless(self, tmp_path: Path):
        inst = _instance(tmp_path / "testing", 0, [_row("A", None, "no_simulator")], None)
        assert not instance_lacks_test_states(inst)


class TestPolicy:
    def test_zero_is_the_default_and_scores_the_fold_as_0(self, testing: Path):
        curves = cell_learning_curves(testing, METRICS)
        assert curves["algs"]["A"]["pred_app_precision"]["3"] == [0.8, 0.0, 0.4]
        assert curves["algs"]["B"]["pred_app_precision"]["3"] == [0.6, 0.0, 0.0]
        assert curves["no_test_states"] == {"policy": "zero", "folds": {"3": 1}}

    def test_exclude_leaves_the_fold_out_and_keeps_the_count(self, testing: Path):
        curves = cell_learning_curves(testing, METRICS, "exclude")
        assert curves["algs"]["A"]["pred_app_precision"]["3"] == [0.8, 0.4]
        assert curves["no_test_states"] == {"policy": "exclude", "folds": {"3": 1}}

    def test_exclude_still_scores_a_broken_model_as_0(self, testing: Path):
        curves = cell_learning_curves(testing, METRICS, "exclude")
        assert curves["algs"]["B"]["pred_app_precision"]["3"] == [0.6, 0.0]

    def test_exclude_does_not_touch_the_other_metrics(self, testing: Path):
        curves = cell_learning_curves(testing, METRICS, "exclude")
        assert curves["algs"]["A"]["solving_ratio"]["3"] == [0.5, 0.5, 0.5]

    def test_a_cell_with_states_in_every_fold_carries_no_count(self, tmp_path: Path):
        root = tmp_path / "testing"
        _instance(root, 0, [_row("A", 0.8, None)], {"p0.pddl": [["(p)"]]})
        assert "no_test_states" not in cell_learning_curves(root, METRICS, "exclude")


class TestMixedRowsInOneInstance:
    """A fold whose states were regenerated holds old stateless rows beside rows scored later."""

    @pytest.fixture
    def mixed(self, tmp_path: Path) -> Path:
        root = tmp_path / "testing"
        _instance(root, 0, [
            _row("STALE", None, "no_test_states"),
            _row("NOWHERE", None, "no_applicable_operator"),
            _row("SCORED", 0.7, None),
        ], {"p0.pddl": [["(p)"]]})
        return root

    def test_exclude_drops_only_the_row_that_lacks_test_states(self, mixed: Path):
        algs = cell_learning_curves(mixed, METRICS, "exclude")["algs"]
        assert "pred_app_precision" not in algs["STALE"]
        assert algs["NOWHERE"]["pred_app_precision"]["3"] == [0.0]
        assert algs["SCORED"]["pred_app_precision"]["3"] == [0.7]

    def test_zero_scores_both_undefined_rows(self, mixed: Path):
        algs = cell_learning_curves(mixed, METRICS)["algs"]
        assert algs["STALE"]["pred_app_precision"]["3"] == [0.0]
        assert algs["NOWHERE"]["pred_app_precision"]["3"] == [0.0]

    def test_the_instance_is_still_counted(self, mixed: Path):
        assert cell_learning_curves(mixed, METRICS, "exclude")["no_test_states"]["folds"] == {"3": 1}

    def test_an_old_no_applicable_operator_row_in_a_stateless_fold_keeps_its_zero(self, tmp_path: Path):
        root = tmp_path / "testing"
        _instance(root, 0, [_row("OLD", None, "no_simulator"), _row("NOWHERE", None, "no_applicable_operator")],
                  {"p0.pddl": []})
        algs = cell_learning_curves(root, METRICS, "exclude")["algs"]
        assert "pred_app_precision" not in algs["OLD"]
        assert algs["NOWHERE"]["pred_app_precision"]["3"] == [0.0]


class TestPolicyConfig:
    def test_absent_is_zero(self):
        assert no_test_states_policy({}) == "zero"

    def test_exclude_is_accepted(self):
        assert no_test_states_policy({"no_test_states_folds": "exclude"}) == "exclude"

    def test_an_unknown_policy_is_refused(self):
        with pytest.raises(ValueError, match="no_test_states_folds"):
            no_test_states_policy({"no_test_states_folds": "drop"})
