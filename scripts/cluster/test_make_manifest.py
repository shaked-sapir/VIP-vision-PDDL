"""The shared-config keys ``make_manifest`` forwards to ``experiment_runner``.

    python -m pytest scripts/cluster/test_make_manifest.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "cluster_make_manifest", Path(__file__).with_name("make_manifest.py"))
make_manifest = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(make_manifest)


def test_the_test_states_rule_is_forwarded():
    flags = make_manifest._build_common_flags({"shared": {"test_states_rule": "plan_only"}})
    assert "--test-states-rule plan_only" in flags


def test_a_config_without_the_rule_passes_no_flag():
    assert "--test-states-rule" not in make_manifest._build_common_flags({"shared": {"n_folds": 5}})


def test_every_forwarded_flag_is_one_the_runner_defines():
    runner_source = (Path(__file__).resolve().parents[2] / "benchmark" / "experiment_runner.py").read_text()
    for flag in make_manifest._SHARED_FLAG_MAP.values():
        assert f"'{flag}'" in runner_source or f'"{flag}"' in runner_source, flag
