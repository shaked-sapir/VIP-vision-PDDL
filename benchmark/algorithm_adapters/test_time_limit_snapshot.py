"""The time-limit snapshot captures once, at the first epoch boundary past the limit.

    python -m pytest benchmark/algorithm_adapters/test_time_limit_snapshot.py -q
"""

from __future__ import annotations

from pathlib import Path

from benchmark.algorithm_adapters.anytime_snapshots import SnapshotWriter, TimeLimitSnapshot


def _snapshot(tmp_path: Path, clock: dict) -> TimeLimitSnapshot:
    return TimeLimitSnapshot(SnapshotWriter(tmp_path / "snaps"), 100.0, elapsed=lambda: clock["t"])


def test_nothing_is_captured_before_the_limit(tmp_path: Path) -> None:
    clock = {"t": 0.0}
    snapshot = _snapshot(tmp_path, clock)
    for epochs, seconds in ((1, 40.0), (2, 100.0)):
        clock["t"] = seconds
        snapshot.observe(epochs, lambda: "model")
    assert not snapshot.captured and snapshot.text is None


def test_the_first_boundary_past_the_limit_is_captured_once(tmp_path: Path) -> None:
    clock = {"t": 0.0}
    snapshot = _snapshot(tmp_path, clock)
    rendered = []
    for epochs, seconds in ((1, 60.0), (2, 120.0), (3, 180.0)):
        clock["t"] = seconds
        snapshot.observe(epochs, lambda e=epochs: rendered.append(e) or f"model after {e}", loss=0.5)
    assert rendered == [2]
    assert snapshot.text == "model after 2"
    assert snapshot.epochs == 2 and snapshot.elapsed_at_capture == 120.0
    assert (tmp_path / "snaps" / snapshot.record.path).read_text() == "model after 2"
    assert (tmp_path / "snaps" / SnapshotWriter.INDEX_NAME).exists()


def test_a_restored_capture_is_not_taken_again(tmp_path: Path) -> None:
    clock = {"t": 150.0}
    first = _snapshot(tmp_path, clock)
    first.observe(2, lambda: "model after 2")

    resumed = _snapshot(tmp_path / "resumed", clock)
    resumed.restore(first.state())
    clock["t"] = 400.0
    resumed.observe(5, lambda: "model after 5")

    assert resumed.captured
    assert resumed.text == "model after 2" and resumed.epochs == 2
    assert resumed.elapsed_at_capture == 150.0
