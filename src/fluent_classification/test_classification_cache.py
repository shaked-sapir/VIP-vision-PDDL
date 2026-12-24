"""The per-image classification cache: hits, misses, concurrency and resume.

    python -m pytest src/fluent_classification/test_classification_cache.py
"""

import json
import multiprocessing
import os
import socket
import threading
import time
from pathlib import Path

import pytest

import src.object_detection  # noqa: F401  (breaks a circular import in visualize)
from src.fluent_classification.classification_cache import (
    CachingFluentClassifier,
    ClassificationCache,
    IDENTITY_FILE,
    identity_fingerprint,
)
from src.fluent_classification.testing_fakes import (
    FakeBlocksClassifier,
    FakeImageBackend,
    write_example_dir,
)
from src.typings.predicate_truth_value import PredicateTruthValue
from src.utils.file_hash import file_sha256

OBJECTS = ("a", "b", "c")


def _frame(folder: Path, name: str, content: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    return path


def _classifier(tmp_path: Path, backend=None, *, objects=OBJECTS, example_bytes=b"example",
                example_name="example", **kwargs) -> FakeBlocksClassifier:
    example = write_example_dir(tmp_path / example_name, example_bytes)
    return FakeBlocksClassifier(
        backend or FakeImageBackend(), example / "state_0000.png", objects,
        example_dir=example, **kwargs)


def _cached(tmp_path: Path, backend=None, **kwargs) -> CachingFluentClassifier:
    return CachingFluentClassifier(
        _classifier(tmp_path, backend, **kwargs), ClassificationCache(tmp_path / "cache", poll_seconds=0.01))


class TestHit:
    def test_second_request_makes_no_call_and_returns_the_same_dict(self, tmp_path):
        backend = FakeImageBackend()
        classifier = _cached(tmp_path, backend)
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")

        first = classifier.classify(frame)
        second = classifier.classify(frame)

        assert backend.calls == 1
        assert second == first and list(second) == list(first)
        assert classifier.cache_usage() == {
            "classification_cache_hits": 1, "classification_cache_misses": 1}

    def test_a_hit_equals_the_uncached_classifier(self, tmp_path):
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")
        plain = _classifier(tmp_path).classify(frame)
        cold = _cached(tmp_path).classify(frame)
        warm_backend = FakeImageBackend()
        warm = _cached(tmp_path, warm_backend).classify(frame)

        assert cold == plain and warm == plain
        assert warm_backend.calls == 0
        assert all(isinstance(value, PredicateTruthValue) for value in warm.values())

    def test_uncertain_survives_the_round_trip(self, tmp_path):
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")
        plain = _classifier(tmp_path).classify(frame)
        assert PredicateTruthValue.UNCERTAIN in plain.values(), "the fake must produce one"

        _cached(tmp_path).classify(frame)
        warm = _cached(tmp_path).classify(frame)

        assert {p for p, v in warm.items() if v is PredicateTruthValue.UNCERTAIN} == {
            p for p, v in plain.items() if v is PredicateTruthValue.UNCERTAIN}

    def test_the_same_image_in_another_trajectory_hits(self, tmp_path):
        backend = FakeImageBackend()
        classifier = _cached(tmp_path, backend)
        classifier.classify(_frame(tmp_path / "p0", "state_0003.png", b"same"))
        classifier.classify(_frame(tmp_path / "p7", "state_0009.png", b"same"))
        assert backend.calls == 1

    def test_the_identity_is_recorded_beside_the_entries(self, tmp_path):
        classifier = _cached(tmp_path)
        classifier.classify(_frame(tmp_path / "p0", "state_0001.png", b"image-1"))
        recorded = json.loads((tmp_path / "cache" / classifier.fingerprint() / IDENTITY_FILE).read_text())
        assert recorded["model"] == "fake-vlm" and recorded["temperature"] == 0.0


VARIANTS = {
    "model": dict(backend_kwargs={"model": "other-vlm"}),
    "request_extras": dict(backend_kwargs={"request_extras": {"reasoning_effort": "medium"}}),
    "thinking": dict(backend_kwargs={
        "request_extras": {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}}),
    "temperature": dict(backend_kwargs={"temperature": 0.7}),
    "system_prompt": dict(classifier_kwargs={"system_prompt": "Another prompt."}),
    "example_image": dict(classifier_kwargs={"example_bytes": b"another example", "example_name": "ex2"}),
    "example_answer": dict(classifier_kwargs={"example_facts": ["clear(b:block)"]}),
    "object_universe": dict(classifier_kwargs={"objects": ("a", "b", "c", "d")}),
}


class TestMiss:
    def test_another_image_misses(self, tmp_path):
        backend = FakeImageBackend()
        classifier = _cached(tmp_path, backend)
        classifier.classify(_frame(tmp_path / "p0", "state_0001.png", b"image-1"))
        classifier.classify(_frame(tmp_path / "p0", "state_0002.png", b"image-2"))
        assert backend.calls == 2

    @pytest.mark.parametrize("component", sorted(VARIANTS))
    def test_a_change_in_a_key_component_misses(self, tmp_path, component):
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")
        base = _cached(tmp_path, FakeImageBackend())
        base.classify(frame)

        variant = VARIANTS[component]
        backend = FakeImageBackend(**variant.get("backend_kwargs", {}))
        changed = _cached(tmp_path, backend, **variant.get("classifier_kwargs", {}))
        changed.classify(frame)

        assert changed.fingerprint() != base.fingerprint()
        assert backend.calls == 1

    def test_an_identical_configuration_shares_the_fingerprint(self, tmp_path):
        assert _cached(tmp_path).fingerprint() == _cached(tmp_path).fingerprint()

    def test_fingerprint_ignores_key_order(self):
        assert identity_fingerprint({"a": 1, "b": 2}) == identity_fingerprint({"b": 2, "a": 1})


class TestConcurrency:
    def test_simultaneous_requests_for_one_image_make_one_call(self, tmp_path):
        backend = FakeImageBackend(delay_seconds=0.3)
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")
        classifiers = [_cached(tmp_path, backend) for _ in range(16)]
        results = [None] * len(classifiers)
        barrier = threading.Barrier(len(classifiers))

        def run(index: int) -> None:
            barrier.wait()
            results[index] = classifiers[index].classify(frame)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(len(classifiers))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert backend.calls == 1
        assert all(result == results[0] for result in results)
        usage = [c.cache_usage() for c in classifiers]
        assert sum(u["classification_cache_misses"] for u in usage) == 1
        assert sum(u["classification_cache_hits"] for u in usage) == 15

    def test_several_processes_make_one_call(self, tmp_path):
        context = multiprocessing.get_context("spawn")
        log = tmp_path / "calls.log"
        processes = [
            context.Process(target=_compute_in_process, args=(str(tmp_path / "cache"), str(log)))
            for _ in range(4)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=120)

        assert [process.exitcode for process in processes] == [0, 0, 0, 0]
        assert len(log.read_text().splitlines()) == 1

    def test_a_failed_call_releases_the_entry_for_the_next_requester(self, tmp_path):
        backend = FakeImageBackend()
        backend.fail_on = {b"image-1"}
        classifier = _cached(tmp_path, backend)
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")

        with pytest.raises(RuntimeError, match="backend failed"):
            classifier.classify(frame)
        assert not list((tmp_path / "cache").rglob("*.claim"))

        backend.fail_on = set()
        classifier.classify(frame)
        assert backend.calls == 2


def _compute_in_process(cache_root: str, log_path: str) -> None:
    """Request one entry; the computation appends a line to the log."""
    def compute():
        with open(log_path, "a") as handle:
            handle.write(f"{os.getpid()}\n")
        time.sleep(1.0)
        return {"clear(a:block)": PredicateTruthValue.TRUE}

    cache = ClassificationCache(Path(cache_root), poll_seconds=0.02)
    predicates, _hit = cache.get_or_compute("f" * 64, "0" * 64, compute)
    assert predicates == {"clear(a:block)": PredicateTruthValue.TRUE}


class TestResume:
    def test_entries_written_before_a_crash_are_reused(self, tmp_path):
        frames = [_frame(tmp_path / "p0", f"state_000{i}.png", f"image-{i}".encode()) for i in range(4)]
        crashing = FakeImageBackend()
        crashing.fail_on = {b"image-2"}
        first_run = _cached(tmp_path, crashing)
        with pytest.raises(RuntimeError):
            for frame in frames:
                first_run.classify(frame)

        backend = FakeImageBackend()
        second_run = _cached(tmp_path, backend)
        results = [second_run.classify(frame) for frame in frames]

        assert backend.requested == ["state_0002.png", "state_0003.png"]
        plain = _classifier(tmp_path)
        assert results == [plain.classify(frame) for frame in frames]

    def test_a_truncated_entry_is_classified_again(self, tmp_path):
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")
        first = _cached(tmp_path)
        expected = first.classify(frame)
        entry = tmp_path / "cache" / first.fingerprint() / f"{file_sha256(frame)}.json"
        entry.write_text(entry.read_text()[:40])

        backend = FakeImageBackend()
        assert _cached(tmp_path, backend).classify(frame) == expected
        assert backend.calls == 1
        assert json.loads(entry.read_text())["image_sha256"] == file_sha256(frame)

    def test_a_claim_left_by_a_dead_process_is_taken_over(self, tmp_path):
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")
        backend = FakeImageBackend()
        classifier = _cached(tmp_path, backend)
        claim = tmp_path / "cache" / classifier.fingerprint() / f"{file_sha256(frame)}.claim"
        claim.write_text(json.dumps({"host": socket.gethostname(), "pid": _dead_pid()}))

        started = time.monotonic()
        classifier.classify(frame)

        assert backend.calls == 1 and time.monotonic() - started < 5
        assert not claim.exists()

    def test_a_claim_older_than_the_timeout_is_taken_over(self, tmp_path):
        cache = ClassificationCache(tmp_path / "cache", claim_timeout_seconds=0.2, poll_seconds=0.02)
        claim = cache.entry_path("f" * 64, "0" * 64).with_suffix(".claim")
        claim.parent.mkdir(parents=True)
        claim.write_text(json.dumps({"host": "another-host", "pid": 1}))

        predicates, hit = cache.get_or_compute(
            "f" * 64, "0" * 64, lambda: {"clear(a:block)": PredicateTruthValue.FALSE})

        assert not hit and predicates == {"clear(a:block)": PredicateTruthValue.FALSE}

    def test_a_live_claim_is_waited_for(self, tmp_path):
        cache = ClassificationCache(tmp_path / "cache", poll_seconds=0.02)
        claim = cache.entry_path("f" * 64, "0" * 64).with_suffix(".claim")
        claim.parent.mkdir(parents=True)
        claim.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid()}))
        stored = {"clear(a:block)": PredicateTruthValue.UNCERTAIN}
        threading.Timer(0.3, lambda: cache.store("f" * 64, "0" * 64, stored)).start()

        predicates, hit = cache.get_or_compute("f" * 64, "0" * 64, lambda: pytest.fail("computed"))

        assert hit and predicates == stored


class TestClaimOwnership:
    """A claim is removed only by its holder or by a waiter that judged that very claim abandoned."""

    FINGERPRINT, IMAGE = "f" * 64, "0" * 64

    def _cache(self, tmp_path, **kwargs) -> ClassificationCache:
        return ClassificationCache(tmp_path / "cache", poll_seconds=0.01, **kwargs)

    def _claim(self, cache: ClassificationCache) -> Path:
        return cache.entry_path(self.FINGERPRINT, self.IMAGE).with_suffix(".claim")

    def test_a_late_takeover_leaves_the_successors_live_claim(self, tmp_path):
        cache = self._cache(tmp_path)
        claim = self._claim(cache)
        claim.parent.mkdir(parents=True)
        claim.write_text(json.dumps({"host": socket.gethostname(), "pid": _dead_pid(), "token": "dead"}))

        cache._take_over(claim, "dead")
        successor = cache._acquire(claim)
        cache._take_over(claim, "dead")

        assert successor is not None
        assert json.loads(claim.read_text())["token"] == successor

    def test_a_holder_does_not_release_a_claim_it_no_longer_holds(self, tmp_path):
        cache = self._cache(tmp_path)
        claim = self._claim(cache)
        first = cache._acquire(claim)
        claim.unlink()
        second = cache._acquire(claim)

        cache._release(claim, first)
        assert json.loads(claim.read_text())["token"] == second

        cache._release(claim, second)
        assert not claim.exists()

    def test_a_claim_exists_only_with_its_content(self, tmp_path):
        cache = self._cache(tmp_path)
        claim = self._claim(cache)
        token = cache._acquire(claim)

        assert json.loads(claim.read_text()) == {
            "host": socket.gethostname(), "pid": os.getpid(), "token": token}
        assert cache._acquire(claim) is None
        assert sorted(p.name for p in claim.parent.iterdir()) == [claim.name]

    def test_many_waiters_on_a_dead_holders_claim_make_one_call(self, tmp_path):
        for attempt in range(5):
            root = tmp_path / str(attempt)
            backend = FakeImageBackend(delay_seconds=0.1)
            frame = _frame(root / "p0", "state_0001.png", b"image-1")
            classifiers = [_cached(root, backend) for _ in range(12)]
            claim = root / "cache" / classifiers[0].fingerprint() / f"{file_sha256(frame)}.claim"
            claim.write_text(json.dumps({"host": socket.gethostname(), "pid": _dead_pid(), "token": "dead"}))
            results = [None] * len(classifiers)
            barrier = threading.Barrier(len(classifiers))

            def run(index: int) -> None:
                barrier.wait()
                results[index] = classifiers[index].classify(frame)

            threads = [threading.Thread(target=run, args=(i,)) for i in range(len(classifiers))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            assert backend.calls == 1
            assert all(result == results[0] for result in results)
            assert not claim.exists()

    def test_a_result_computed_beside_a_stored_entry_is_replaced_by_the_entry(self, tmp_path):
        cache = self._cache(tmp_path)
        stored = {"clear(a:block)": PredicateTruthValue.TRUE}

        def compute():
            cache.store(self.FINGERPRINT, self.IMAGE, stored)
            return {"clear(a:block)": PredicateTruthValue.FALSE}

        predicates, hit = cache.get_or_compute(self.FINGERPRINT, self.IMAGE, compute)

        assert predicates == stored and not hit
        assert cache.load(self.FINGERPRINT, self.IMAGE) == stored


class TestWaiting:
    FINGERPRINT, IMAGE = "f" * 64, "0" * 64

    def test_a_waiter_reports_the_holder_and_the_takeover_time(self, tmp_path, capsys):
        cache = ClassificationCache(
            tmp_path / "cache", claim_timeout_seconds=45, poll_seconds=0.02, wait_log_seconds=0.05)
        claim = cache.entry_path(self.FINGERPRINT, self.IMAGE).with_suffix(".claim")
        claim.parent.mkdir(parents=True)
        claim.write_text(json.dumps({"host": "node-17", "pid": 4242, "token": "t"}))
        stored = {"clear(a:block)": PredicateTruthValue.TRUE}
        threading.Timer(0.4, lambda: cache.store(self.FINGERPRINT, self.IMAGE, stored)).start()

        cache.get_or_compute(self.FINGERPRINT, self.IMAGE, lambda: pytest.fail("computed"))

        printed = capsys.readouterr().out
        assert "claimed by pid 4242 on node-17" in printed
        assert "taken over after 45 s" in printed

    def test_a_claim_of_another_host_is_taken_over_after_the_configured_timeout(self, tmp_path, capsys):
        cache = ClassificationCache(tmp_path / "cache", claim_timeout_seconds=0.3, poll_seconds=0.02)
        claim = cache.entry_path(self.FINGERPRINT, self.IMAGE).with_suffix(".claim")
        claim.parent.mkdir(parents=True)
        claim.write_text(json.dumps({"host": "node-17", "pid": 4242, "token": "t"}))

        started = time.monotonic()
        _, hit = cache.get_or_compute(
            self.FINGERPRINT, self.IMAGE, lambda: {"clear(a:block)": PredicateTruthValue.TRUE})

        assert not hit and 0.25 < time.monotonic() - started < 5
        assert "took over the claim" in capsys.readouterr().out

    def test_the_default_timeout_is_ten_minutes_and_must_be_positive(self, tmp_path):
        assert ClassificationCache(tmp_path).claim_timeout_seconds == 600
        with pytest.raises(ValueError, match="positive"):
            ClassificationCache(tmp_path, claim_timeout_seconds=0)


class TestIdentityRecord:
    def test_simultaneous_writers_leave_one_readable_file_and_no_temp_files(self, tmp_path):
        cache = ClassificationCache(tmp_path / "cache")
        identity = {"model": "fake-vlm", "universe": [f"p{i}" for i in range(2000)]}
        barrier = threading.Barrier(16)

        def run() -> None:
            barrier.wait()
            cache.record_identity("f" * 64, identity)

        threads = [threading.Thread(target=run) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        folder = tmp_path / "cache" / ("f" * 64)
        assert json.loads((folder / IDENTITY_FILE).read_text()) == identity
        assert [p.name for p in folder.iterdir()] == [IDENTITY_FILE]

    def test_a_truncated_identity_file_is_rewritten(self, tmp_path):
        cache = ClassificationCache(tmp_path / "cache")
        path = tmp_path / "cache" / ("f" * 64) / IDENTITY_FILE
        path.parent.mkdir(parents=True)
        path.write_text('{"model": "fa')

        cache.record_identity("f" * 64, {"model": "fake-vlm"})
        assert json.loads(path.read_text()) == {"model": "fake-vlm"}


def _dead_pid() -> int:
    """The id of a process that has exited."""
    process = multiprocessing.get_context("spawn").Process(target=int)
    process.start()
    process.join()
    return process.pid


class TestUnparsedReply:
    def test_an_all_uncertain_result_is_returned_and_not_stored(self, tmp_path):
        backend = FakeImageBackend(unreadable=True)
        classifier = _cached(tmp_path, backend)
        frame = _frame(tmp_path / "p0", "state_0001.png", b"image-1")

        first = classifier.classify(frame)
        classifier.classify(frame)

        assert set(first.values()) == {PredicateTruthValue.UNCERTAIN}
        assert backend.calls == 6, "three attempts per request, two requests"
        assert not list((tmp_path / "cache").rglob("*[0-9a-f].json"))
        assert classifier.cache_usage()["classification_cache_hits"] == 0


class TestWrapper:
    def test_other_attributes_are_the_wrapped_classifiers(self, tmp_path):
        backend = FakeImageBackend()
        classifier = _cached(tmp_path, backend)
        assert classifier.backend is backend
        assert classifier.example_dir == tmp_path / "example"
        assert set(classifier.unobserved().values()) == {PredicateTruthValue.UNCERTAIN}


class TestExampleMessageFormatInIdentity:
    def test_the_default_format_leaves_the_identity_unchanged(self, tmp_path: Path) -> None:
        assert "example_message_format" not in _classifier(tmp_path).cache_identity()

    def test_the_text_format_changes_the_identity(self, tmp_path: Path) -> None:
        from src.fluent_classification.openai_image_llm_backend import ExampleMessageFormat
        backend = FakeImageBackend()
        before = _classifier(tmp_path, backend).cache_identity()
        backend.example_message_format = ExampleMessageFormat.TEXT
        after = _classifier(tmp_path, backend).cache_identity()
        assert after["example_message_format"] == "text"
        assert {k: v for k, v in after.items() if k != "example_message_format"} == before


class TestAnswerFormatInIdentity:
    def test_the_default_format_leaves_the_identity_unchanged(self, tmp_path: Path) -> None:
        assert "answer_format" not in _classifier(tmp_path).cache_identity()

    def test_the_tolerant_format_changes_the_identity(self, tmp_path: Path) -> None:
        from src.fluent_classification.answer_normalization import AnswerFormat
        backend = FakeImageBackend()
        before = _classifier(tmp_path, backend).cache_identity()
        backend.answer_format = AnswerFormat.TOLERANT
        after = _classifier(tmp_path, backend).cache_identity()
        assert after["answer_format"] == "tolerant"
        assert {k: v for k, v in after.items() if k != "answer_format"} == before
