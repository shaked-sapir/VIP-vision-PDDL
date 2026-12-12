"""A run's rows can be learned in one pass and scored in another.

    python -m pytest benchmark/test_backfill_deferred_rows.py -q
"""

from __future__ import annotations

from pathlib import Path

from benchmark import backfill_baseline
from benchmark.backfill_baseline import (
    PENDING_ROWS_FILENAME,
    _learn_and_score,
    _score_entries,
    read_pending_rows,
)


class _Runner:
    """Returns one model, plus the extra rows it is built with."""

    def __init__(self, extra_rows):
        self.extra_rows = extra_rows

    def row_name(self, domain_ref: Path) -> str:
        return "ARM"

    def learn(self, domain_path, prepared_trajectories, work_dir, timeout_seconds):
        return "(final model)", {"epochs": 5, "extra_rows": list(self.extra_rows)}


def _fake_evaluation(monkeypatch):
    def evaluate(model, name, *args, learning_time_seconds=None, algorithm_specific=None, **kwargs):
        return {"algorithm": name, "solving_ratio": float(len(model)),
                "learning_time_seconds": learning_time_seconds,
                "algorithm_specific": algorithm_specific}
    monkeypatch.setattr(backfill_baseline, "evaluate_and_build_result", evaluate)


def _learn(cell: Path, runner, defer: bool) -> None:
    _learn_and_score([runner], [], cell, cell / "domain_reference.pddl", "blocksworld", 0, 3, 0,
                     [], None, {}, cell / "fold_result.json", 60, 600,
                     label_suffix="__budget=none", extra_row_suffix="", defer_evaluation=defer)


def _rows(cell: Path) -> dict:
    import json
    return {row["algorithm"]: row for row in json.loads((cell / "fold_result.json").read_text())}


def test_a_snapshot_model_is_scored_as_its_own_row(tmp_path, monkeypatch):
    _fake_evaluation(monkeypatch)
    runner = _Runner([{"label_tag": "to=3600", "model": "(early)", "same_as_final": False,
                       "learning_time_seconds": 3600.5, "algorithm_specific": {"ran_epochs": 2}}])
    _learn(tmp_path, runner, defer=False)

    rows = _rows(tmp_path)
    assert set(rows) == {"ARM__budget=none", "ARM__to=3600"}
    assert rows["ARM__to=3600"]["solving_ratio"] == float(len("(early)"))
    assert rows["ARM__to=3600"]["learning_time_seconds"] == 3600.5
    assert "extra_rows" not in rows["ARM__budget=none"]["algorithm_specific"]
    assert (tmp_path / "baseline_models" / "ARM__to=3600" / "model.pddl").read_text() == "(early)"


def test_a_run_shorter_than_the_limit_repeats_its_scores_and_says_so(tmp_path, monkeypatch):
    _fake_evaluation(monkeypatch)
    runner = _Runner([{"label_tag": "to=3600", "model": None, "same_as_final": True,
                       "algorithm_specific": {"reached_limit": False}}])
    _learn(tmp_path, runner, defer=False)

    rows = _rows(tmp_path)
    assert rows["ARM__to=3600"]["solving_ratio"] == rows["ARM__budget=none"]["solving_ratio"]
    assert rows["ARM__to=3600"]["algorithm_specific"] == {
        "reached_limit": False, "same_model_as": "ARM__budget=none"}


def test_deferred_rows_wait_unscored_and_are_scored_later(tmp_path, monkeypatch):
    _fake_evaluation(monkeypatch)
    runner = _Runner([{"label_tag": "to=3600", "model": "(early)", "same_as_final": False,
                       "algorithm_specific": {}}])
    _learn(tmp_path, runner, defer=True)

    assert not (tmp_path / "fold_result.json").exists()
    pending = read_pending_rows(tmp_path)
    assert [entry["algorithm"] for entry in pending] == ["ARM__budget=none", "ARM__to=3600"]
    assert (tmp_path / PENDING_ROWS_FILENAME).exists()

    _score_entries(pending, tmp_path, tmp_path / "domain_reference.pddl", "blocksworld", 0, 3, 0,
                   [], None, {}, tmp_path / "fold_result.json", 60)
    assert set(_rows(tmp_path)) == {"ARM__budget=none", "ARM__to=3600"}
