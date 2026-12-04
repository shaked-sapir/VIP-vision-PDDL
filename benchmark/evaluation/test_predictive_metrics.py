"""Tests for the undefined reasons of the predictive-power evaluation.

    python -m pytest benchmark/evaluation/test_predictive_metrics.py
"""

import json
from pathlib import Path
from unittest import mock

import pytest

from benchmark.evaluation import predictive_metrics as pm

PROBLEMS = ["/corpus/problem0/problem0.pddl", "/corpus/problem4/problem4.pddl"]
VALUE_KEYS = [key for key in pm.NULL_PREDICTIVE_RESULT if key != "pred_undefined_reason"]


def _evaluate(tmp_path: Path, states: dict, env=mock.MagicMock(), power=None) -> dict:
    path = tmp_path / "test_states.json"
    path.write_text(json.dumps(states))
    with mock.patch.object(pm, "CompatibleUPEnv", env), \
            mock.patch.object(pm, "predictive_power", power or mock.MagicMock()):
        return pm.evaluate_predictive_power("learned.pddl", "ref.pddl", str(path), PROBLEMS)


def _assert_undefined(result: dict, reason: str) -> None:
    assert result["pred_undefined_reason"] == reason
    assert all(result[key] is None for key in VALUE_KEYS)


@pytest.mark.parametrize("states", [
    {"problem0.pddl": [], "problem4.pddl": []},
    {"problem0.pddl": []},
    {},
])
def test_a_fold_without_any_test_state_is_no_test_states(tmp_path: Path, states: dict):
    env = mock.MagicMock()
    _assert_undefined(_evaluate(tmp_path, states, env=env), pm.NO_TEST_STATES)
    env.assert_not_called()


def test_states_without_a_buildable_simulator_is_no_simulator(tmp_path: Path):
    env = mock.MagicMock(side_effect=RuntimeError("unparseable domain"))
    result = _evaluate(tmp_path, {"problem0.pddl": [["(p)"]], "problem4.pddl": []}, env=env)
    _assert_undefined(result, pm.NO_SIMULATOR)


def test_one_problem_with_states_is_enough_to_score(tmp_path: Path):
    scores = {"applicability": {"mean_precision": 1.0, "mean_recall": 0.5},
              "predicted_effects": {"mean_precision": 0.75, "mean_recall": 0.25}}
    power = mock.MagicMock(return_value=scores)
    result = _evaluate(tmp_path, {"problem0.pddl": [], "problem4.pddl": [["(p)"]]}, power=power)
    assert result == {"pred_app_precision": 1.0, "pred_app_recall": 0.5,
                      "pred_eff_precision": 0.75, "pred_eff_recall": 0.25,
                      "pred_undefined_reason": None}
    assert power.call_args.kwargs["test_states"] == [[["(p)"]]]


def test_a_model_applicable_nowhere_is_no_applicable_operator(tmp_path: Path):
    nan = float("nan")
    scores = {"applicability": {"mean_precision": nan, "mean_recall": nan},
              "predicted_effects": {"mean_precision": nan, "mean_recall": nan}}
    result = _evaluate(tmp_path, {"problem0.pddl": [["(p)"]]}, power=mock.MagicMock(return_value=scores))
    _assert_undefined(result, pm.NO_APPLICABLE_OPERATOR)


def test_a_missing_states_file_records_no_reason(tmp_path: Path):
    result = pm.evaluate_predictive_power("learned.pddl", "ref.pddl", str(tmp_path / "absent.json"), PROBLEMS)
    assert result == pm.NULL_PREDICTIVE_RESULT
