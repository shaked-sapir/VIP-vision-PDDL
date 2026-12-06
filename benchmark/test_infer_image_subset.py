"""The subset picker, the resume marker and the usage summary of infer_image_subset.

    python -m pytest benchmark/test_infer_image_subset.py
"""

from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest

from benchmark.experiment_running_helpers.run_fold import cv_split, select_training_pool
from benchmark.infer_image_subset import (
    append_usage,
    backend_usage,
    fold_training_subset,
    is_inferred,
    listed_problems,
    read_usage,
    summarise,
)

N_FOLDS = 5
N_TRAIN = 3


@pytest.fixture
def pool(tmp_path: Path) -> List[Path]:
    dirs = [tmp_path / f"problem{i}" for i in range(50)]
    for d in dirs:
        d.mkdir()
    return sorted(dirs)


def _fold_picks(pool: List[Path], fold: int) -> List[Path]:
    train_idx, _ = cv_split(len(pool), fold, n_folds=N_FOLDS, scheme="kfold")
    return select_training_pool([pool[i] for i in train_idx], fold, N_TRAIN)[:N_TRAIN]


def test_subset_holds_every_folds_first_n(pool: List[Path]) -> None:
    subset = fold_training_subset(pool, N_FOLDS, "kfold", N_TRAIN)

    for fold in range(N_FOLDS):
        assert set(_fold_picks(pool, fold)) <= set(subset)
    assert len(subset) == len(set(subset))
    assert set(subset) == {p for fold in range(N_FOLDS) for p in _fold_picks(pool, fold)}


def test_no_pick_is_in_its_own_folds_test_set(pool: List[Path]) -> None:
    for fold in range(N_FOLDS):
        _, test_idx = cv_split(len(pool), fold, n_folds=N_FOLDS, scheme="kfold")
        assert not set(_fold_picks(pool, fold)) & {pool[i] for i in test_idx}


def test_subset_rejects_a_size_larger_than_the_training_pool(pool: List[Path]) -> None:
    with pytest.raises(ValueError, match="exceeds fold 0"):
        fold_training_subset(pool, N_FOLDS, "kfold", 41)


def test_a_folder_is_inferred_only_with_both_files(tmp_path: Path) -> None:
    folder = tmp_path / "problem7"
    folder.mkdir()
    assert not is_inferred(folder)
    (folder / "problem7.trajectory").write_text("")
    assert not is_inferred(folder)
    (folder / "problem7.masking_info").write_text("")
    assert is_inferred(folder)


def test_listed_problems_keeps_order_and_rejects_unknown_names(pool: List[Path]) -> None:
    root = pool[0].parent
    assert listed_problems(["problem9", "", " problem2 "], root) == [root / "problem9", root / "problem2"]
    with pytest.raises(FileNotFoundError, match="problem999"):
        listed_problems(["problem999"], root)


def test_backend_usage_sums_the_backends_that_report() -> None:
    def backend(calls: int):
        return SimpleNamespace(usage=lambda: {
            "calls": calls, "prompt_tokens": 10 * calls, "cached_tokens": calls,
            "completion_tokens": 2 * calls, "request_seconds": 0.5 * calls})
    handler = SimpleNamespace(
        object_detector=SimpleNamespace(backend=SimpleNamespace()),
        fluent_classifier=SimpleNamespace(backend=backend(4)),
    )
    assert backend_usage(handler) == {
        "calls": 4, "prompt_tokens": 40, "cached_tokens": 4,
        "completion_tokens": 8, "request_seconds": 2.0}


ROWS = [
    {"problem": "a", "frames": 10, "seconds": 5.0, "calls": 10, "prompt_tokens": 15000,
     "cached_tokens": 5000, "completion_tokens": 3000, "request_seconds": 40.0},
    {"problem": "b", "frames": 0, "seconds": 1.0, "error": "RuntimeError: x"},
]


def test_summary_counts_successful_rows_only() -> None:
    summary = summarise(ROWS)

    assert summary["problems"] == 1 and summary["failed_rows"] == 1
    assert summary["frames"] == 10 and summary["calls"] == 10
    assert summary["request_seconds_per_call"] == 4.0
    assert summary["cache_hit_ratio"] == round(5000 / 15000, 3)
    assert "cost_usd" not in summary


def test_summary_prices_cached_and_uncached_input_apart() -> None:
    summary = summarise(ROWS, price_input=2.0, price_cached=0.2, price_output=10.0)

    assert summary["cost_usd"] == round((10000 * 2.0 + 5000 * 0.2 + 3000 * 10.0) / 1e6, 2)
    assert summary["cost_usd_per_frame"] == round((10000 * 2.0 + 5000 * 0.2 + 3000 * 10.0) / 1e6 / 10, 5)


def test_usage_log_round_trips(tmp_path: Path) -> None:
    log = tmp_path / "usage.jsonl"
    assert read_usage(log) == []
    for row in ROWS:
        append_usage(log, row)
    assert read_usage(log) == ROWS


def test_cache_usage_is_empty_without_a_cache_and_read_from_the_classifier_with_one() -> None:
    from benchmark.infer_image_subset import classification_cache_usage

    usage = {"classification_cache_hits": 7, "classification_cache_misses": 3}
    assert classification_cache_usage(SimpleNamespace(fluent_classifier=SimpleNamespace())) == {}
    assert classification_cache_usage(
        SimpleNamespace(fluent_classifier=SimpleNamespace(cache_usage=lambda: usage))) == usage


def test_summary_totals_cache_hits_and_misses_apart_from_calls() -> None:
    rows = [
        {**ROWS[0], "classification_cache_hits": 6, "classification_cache_misses": 4},
        {**ROWS[0], "problem": "c", "classification_cache_hits": 10, "classification_cache_misses": 0},
    ]
    summary = summarise(rows)

    assert summary["classification_cache_hits"] == 16
    assert summary["classification_cache_misses"] == 4
    assert summary["calls"] == 20
    assert "classification_cache_hits" not in summarise(ROWS)


class TestInferenceOptions:
    def test_an_absent_block_is_both_options_off(self) -> None:
        from benchmark.data_generator import InferenceOptions
        from src.utils.gt_setup import GtSetup

        options = InferenceOptions.from_config({})
        assert options == InferenceOptions(False, GtSetup.NONE)
        assert options.cache_dir(Path("anywhere")) is None

    def test_the_block_switches_both_on(self, tmp_path: Path) -> None:
        from benchmark.data_generator import InferenceOptions
        from src.utils.gt_setup import GtSetup

        options = InferenceOptions.from_config({"image_inference": {
            "classification_cache": True, "skip_frames_of_gt_setup": "init_final"}})
        problem_dir = tmp_path / "corpus" / "training" / "image_trajectories" / "problem3"

        assert options.unclassified_gt_setup is GtSetup.INIT_FINAL
        assert options.cache_dir(problem_dir) == tmp_path / "corpus" / "classification_cache"

    def test_a_cache_outside_a_corpus_is_an_error(self, tmp_path: Path) -> None:
        from benchmark.data_generator import InferenceOptions

        with pytest.raises(ValueError):
            InferenceOptions(classification_cache=True).cache_dir(tmp_path / "loose" / "problem0")

    def test_an_unknown_setup_is_an_error(self) -> None:
        from benchmark.data_generator import InferenceOptions

        with pytest.raises(ValueError, match="unknown gt_setup"):
            InferenceOptions.from_config({"image_inference": {"skip_frames_of_gt_setup": "both"}})


class TestUnclassifiedSetupRecord:
    """A pool holds one skip-endpoint-frames setting."""

    @staticmethod
    def _corpus(tmp_path: Path, inferred: int = 0) -> tuple:
        from src.utils.corpus_layout import IMAGE_POOL_SUBPATH

        corpus = tmp_path / "corpus"
        dirs = []
        for index in range(3):
            folder = corpus / IMAGE_POOL_SUBPATH / f"problem{index}"
            folder.mkdir(parents=True)
            if index < inferred:
                (folder / f"problem{index}.trajectory").write_text("")
                (folder / f"problem{index}.masking_info").write_text("")
            dirs.append(folder)
        return corpus, dirs

    def test_a_fresh_pool_records_the_setting_and_resumes_under_it(self, tmp_path: Path) -> None:
        from benchmark.data_generator import record_unclassified_setup
        from src.utils.corpus_variant import read_unclassified_gt_setup
        from src.utils.gt_setup import GtSetup

        corpus, dirs = self._corpus(tmp_path)
        record_unclassified_setup(corpus, dirs, GtSetup.INIT_FINAL)
        record_unclassified_setup(corpus, dirs, GtSetup.INIT_FINAL)
        assert read_unclassified_gt_setup(corpus) is GtSetup.INIT_FINAL

    @pytest.mark.parametrize("resumed_as", ["none", "init"])
    def test_resuming_a_skipped_pool_under_another_setting_raises(self, tmp_path: Path, resumed_as) -> None:
        from benchmark.data_generator import record_unclassified_setup
        from src.utils.gt_setup import GtSetup

        corpus, dirs = self._corpus(tmp_path)
        record_unclassified_setup(corpus, dirs, GtSetup.INIT_FINAL)
        with pytest.raises(ValueError, match="a pool holds one setting"):
            record_unclassified_setup(corpus, dirs, GtSetup.parse(resumed_as))

    def test_a_pool_inferred_without_a_record_cannot_start_skipping(self, tmp_path: Path) -> None:
        from benchmark.data_generator import record_unclassified_setup
        from src.utils.corpus_variant import read_unclassified_gt_setup
        from src.utils.gt_setup import GtSetup

        corpus, dirs = self._corpus(tmp_path, inferred=1)
        with pytest.raises(ValueError, match="'none' and 'init_final'"):
            record_unclassified_setup(corpus, dirs, GtSetup.INIT_FINAL)
        record_unclassified_setup(corpus, dirs, GtSetup.NONE)
        assert read_unclassified_gt_setup(corpus) is None

    def test_the_options_carry_the_claim_timeout(self, tmp_path: Path) -> None:
        from benchmark.data_generator import InferenceOptions

        options = InferenceOptions.from_config({"image_inference": {
            "classification_cache": True, "classification_cache_claim_timeout_seconds": 120}})
        cache = options.cache(self._corpus(tmp_path)[1][0])

        assert cache.claim_timeout_seconds == 120 and cache.root == tmp_path / "corpus" / "classification_cache"
        assert InferenceOptions.from_config({}).claim_timeout_seconds == 600
        assert InferenceOptions.from_config({}).cache(tmp_path) is None


def test_rows_appended_from_many_threads_are_all_whole(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    log = tmp_path / "inference_usage.jsonl"
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: append_usage(log, {"problem": f"problem{i}", "pad": "x" * 500}), range(200)))

    assert sorted(row["problem"] for row in read_usage(log)) == sorted(f"problem{i}" for i in range(200))
