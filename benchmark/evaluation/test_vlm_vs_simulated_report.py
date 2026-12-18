"""Tests for the aggregation rules of the VLM-against-simulated report.

    python -m pytest benchmark/evaluation/test_vlm_vs_simulated_report.py
"""

from benchmark.evaluation.vlm_vs_simulated_report import Structure, arm_metrics, metric_mean
from benchmark.image_interior_rates import PredicateTally


class TestMetricMean:
    def test_mean_of_defined_values(self):
        rows = [{"solving_ratio": 1.0}, {"solving_ratio": 0.5}]
        assert metric_mean(rows, "solving_ratio") == (0.75, 2)

    def test_a_fold_without_test_states_is_left_out(self):
        rows = [
            {"pred_app_precision": 0.8, "pred_undefined_reason": None},
            {"pred_app_precision": None, "pred_undefined_reason": "no_test_states"},
        ]
        assert metric_mean(rows, "pred_app_precision") == (0.8, 1)

    def test_any_other_undefined_value_counts_as_zero(self):
        rows = [
            {"pred_app_precision": 0.8, "pred_undefined_reason": None},
            {"pred_app_precision": None, "pred_undefined_reason": "no_applicable_operator"},
        ]
        assert metric_mean(rows, "pred_app_precision") == (0.4, 2)

    def test_no_rows_is_undefined(self):
        assert metric_mean([], "solving_ratio") == (None, 0)

    def test_arms_are_kept_apart(self):
        rows = [{"algorithm": "A", "solving_ratio": 1.0}, {"algorithm": "B", "solving_ratio": 0.0}]
        metrics = arm_metrics(rows, ["A", "B"])
        assert metrics["A"]["solving_ratio"] == 1.0
        assert metrics["B"]["solving_ratio"] == 0.0
        assert metrics["A"]["rows"] == 1


class TestStructure:
    def structure(self) -> Structure:
        structure = Structure(n_flipped_with_next=4, n_flip_persisted=3, n_trajectories=1)
        structure.per_predicate["clear"] = PredicateTally(
            atoms=20, false_positive=3, false_negative=0)
        structure.per_predicate["on"] = PredicateTally(
            atoms=80, false_positive=0, false_negative=1)
        return structure

    def test_summary_names_the_worst_predicate_and_its_share(self):
        summary = self.structure().summary()
        assert summary["flip_rate"] == 4 / 100
        assert summary["worst_predicate"] == "clear"
        assert summary["worst_predicate_share"] == 3 / 4
        assert summary["worst_predicate_atom_share"] == 20 / 100
        assert (summary["false_positive"], summary["false_negative"]) == (3, 1)
        assert summary["flip_persistence"] == 3 / 4

    def test_adding_pools_the_counts(self):
        pooled = self.structure()
        pooled.add(self.structure())
        summary = pooled.summary()
        assert summary["flipped"] == 8
        assert summary["atoms"] == 200
        assert summary["trajectories"] == 2
        assert summary["n_flipped_with_next"] == 8

    def test_no_flip_has_no_worst_predicate(self):
        structure = Structure()
        structure.per_predicate["clear"] = PredicateTally(atoms=10)
        summary = structure.summary()
        assert summary["worst_predicate"] is None
        assert summary["worst_predicate_share"] is None
        assert summary["flip_persistence"] is None
