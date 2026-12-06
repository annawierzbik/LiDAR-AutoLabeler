"""Guards of experiments/run_final_test.py and the frozen test plan (no model, no test data touched)."""
from __future__ import annotations

import sys

import pytest
import yaml

from experiments import run_final_test
from experiments.lib.paths import CONFIGS_DIR
from experiments.lib.results_io import cudnn_state
from experiments.lib.seeds import set_seeds

PLAN = CONFIGS_DIR / "frozen_test_config.yaml"


def _run(monkeypatch, cfg_path, *extra):
    monkeypatch.setattr(sys, "argv", ["run_final_test", "--config", str(cfg_path), *extra])
    run_final_test.main()


def test_plan_is_frozen_and_complete():
    cfg = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    assert cfg["status"] == "frozen"
    assert set(cfg["runs"]) == {"a_chosen", "b_chosen_seed1", "c_default"}
    a, b, c = (cfg["runs"][k] for k in ("a_chosen", "b_chosen_seed1", "c_default"))
    assert (a["model"], a["score_threshold"], a["tracker"]) == ("clean_666", 0.6, {"min_hits": 3, "max_age": 5})
    assert (b["model"], b["score_threshold"], b["tracker"]) == ("clean_1", 0.6, {"min_hits": 3, "max_age": 5})
    assert (c["model"], c["score_threshold"], c["tracker"]) == ("clean_666", 0.5, {"min_hits": 3, "max_age": 3})
    assert cfg["tau_fix_curve"]["run"] == "a_chosen"
    assert cfg["tau_fix_curve"]["tau_fix_shift"] == [-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2]
    assert cfg["frozen_from"] == a["dev_run"]
    assert cfg["test_sequences"].endswith(":test") and cfg["dev_sequences"].endswith(":dev")


def test_refuses_without_final_or_wrong_frozen_from(monkeypatch):
    cfg = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit, match="frozen_from"):
        _run(monkeypatch, PLAN, "--final", "--frozen-from", "some_other_run")
    with pytest.raises(SystemExit, match="frozen_from"):
        _run(monkeypatch, PLAN)
    with pytest.raises(Exception, match="--final"):      # right id, no --final: split access refuses
        _run(monkeypatch, PLAN, "--frozen-from", cfg["frozen_from"])


def test_refuses_unfrozen_plan_and_overrides(monkeypatch, tmp_path):
    cfg = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    cfg["status"] = "proposed"
    p = tmp_path / "plan.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match="not 'frozen'"):
        _run(monkeypatch, p, "--final", "--frozen-from", cfg["frozen_from"])
    with pytest.raises(SystemExit, match="no --set"):
        _run(monkeypatch, PLAN, "--final", "--frozen-from", cfg["frozen_from"], "--set", "seed=1")


def test_refuses_second_run(monkeypatch, tmp_path):
    monkeypatch.setattr(run_final_test, "RESULTS_ROOT", tmp_path)
    (tmp_path / "TEST").mkdir()
    assert run_final_test.already_run("TEST") == []
    (tmp_path / "TEST" / "20261206-000000_final_test_abcdef.start.json").write_text("{}")
    assert run_final_test.already_run("TEST") == []          # a start record alone is not a finished run
    (tmp_path / "TEST" / "20261206-000000_final_test_abcdef.json").write_text("{}")
    assert run_final_test.already_run("TEST") == ["20261206-000000_final_test_abcdef.json"]


def test_cudnn_settings_recorded():
    info = set_seeds(0)
    assert "cudnn_benchmark" in info
    if info["torch"] is not None:
        assert info["cudnn_benchmark"] is True and info["cudnn_deterministic"] is False
        assert cudnn_state() == {"benchmark": True, "deterministic": False}


def test_plan_is_json_serialisable():
    """The plan is stored in the result file as the run config: no YAML dates or other non-JSON types."""
    import json
    json.dumps(yaml.safe_load(PLAN.read_text(encoding="utf-8")))


def test_sign_test_exact():
    from experiments.run_posthoc_test import sign_test
    assert sign_test([1, 1, 1, 1, 1, 0])["p_two_sided"] == 2 / 32          # 5 of 5, one tie dropped
    r = sign_test([1, -1, 2, -3, 0.5, -0.1])
    assert (r["n_positive"], r["n_negative"], r["p_two_sided"]) == (3, 3, 1.0)
    assert sign_test([0, 0])["p_two_sided"] == 1.0
    assert abs(sign_test([1] * 8 + [-1] * 2)["p_two_sided"] - 2 * (1 + 10 + 45) / 1024) < 1e-12
