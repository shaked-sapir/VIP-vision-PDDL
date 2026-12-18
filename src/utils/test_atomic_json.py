"""Tests for crash- and concurrency-safe JSON writes."""

import json
from pathlib import Path

from src.utils.atomic_json import read_json_or_none, write_json_atomic


class TestWriteJsonAtomic:
    def test_round_trips(self, tmp_path):
        p = tmp_path / "run_params.json"
        write_json_atomic(p, {"a": 1, "b": [1, 2]})
        assert json.loads(p.read_text()) == {"a": 1, "b": [1, 2]}

    def test_creates_missing_parents(self, tmp_path):
        p = tmp_path / "deep" / "nested" / "x.json"
        write_json_atomic(p, [1])
        assert p.is_file()

    def test_leaves_no_temp_file(self, tmp_path):
        p = tmp_path / "x.json"
        write_json_atomic(p, {"k": "v"})
        assert list(tmp_path.glob("*.tmp*")) == []

    def test_overwrites_in_place(self, tmp_path):
        p = tmp_path / "x.json"
        write_json_atomic(p, {"v": 1})
        write_json_atomic(p, {"v": 2})
        assert json.loads(p.read_text()) == {"v": 2}


class TestReadJsonOrNone:
    def test_absent_is_none(self, tmp_path):
        assert read_json_or_none(tmp_path / "nope.json") is None

    def test_empty_is_none(self, tmp_path):
        """A killed writer leaves a zero-byte file; resume must not die on it."""
        p = tmp_path / "x.json"
        p.write_text("")
        assert read_json_or_none(p) is None

    def test_truncated_is_none(self, tmp_path):
        p = tmp_path / "x.json"
        p.write_text('{"a": 1')
        assert read_json_or_none(p) is None

    def test_directory_is_none(self, tmp_path):
        assert read_json_or_none(tmp_path) is None

    def test_valid_parses(self, tmp_path):
        p = tmp_path / "x.json"
        write_json_atomic(p, {"a": 1})
        assert read_json_or_none(p) == {"a": 1}


class TestTempNames:
    def test_two_writers_sharing_pid_and_thread_use_different_temp_files(self, tmp_path, monkeypatch):
        """Processes on two hosts can share a pid and a thread id."""
        import os
        import threading

        from src.utils import atomic_json

        used = []
        real_replace = os.replace
        monkeypatch.setattr(os, "getpid", lambda: 4242)
        monkeypatch.setattr(threading, "get_ident", lambda: 7)
        monkeypatch.setattr(
            atomic_json.os, "replace", lambda src, dst: (used.append(str(src)), real_replace(src, dst)))

        write_json_atomic(tmp_path / "x.json", {"v": 1})
        write_json_atomic(tmp_path / "x.json", {"v": 2})

        assert len(set(used)) == 2
        assert read_json_or_none(tmp_path / "x.json") == {"v": 2}
        assert [p.name for p in tmp_path.iterdir()] == ["x.json"]
