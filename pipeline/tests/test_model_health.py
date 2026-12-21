from __future__ import annotations

import json

from pipeline import model_health as MH


def _rec(**kw):
    base = {"rel_l2": {"trunk": 0.034, "head": 0.2}, "scalars": {"T": {"value": 0.5, "min": 0.01, "max": 10.0}}}
    base.update(kw)
    return base


def test_healthy_record_passes() -> None:
    assert MH.check_record(_rec()) == []


def test_temperature_at_clamp_floor_fails() -> None:
    fails = MH.check_record(_rec(scalars={"T": {"value": 0.0102, "min": 0.01, "max": 10.0}}))
    assert len(fails) == 1 and "min bound" in fails[0]


def test_logit_scale_at_ceiling_fails() -> None:
    fails = MH.check_record(_rec(scalars={"logit_scale": {"value": 99.0, "min": None, "max": 100.0}}))
    assert len(fails) == 1 and "max bound" in fails[0]


def test_frozen_module_fails_and_missing_movement_fails() -> None:
    assert any("did not adapt" in f for f in MH.check_record(_rec(rel_l2={"trunk": 0.004})))
    assert any("missing" in f for f in MH.check_record({"scalars": {}}))


def test_non_finite_values_fail() -> None:
    assert MH.check_record(_rec(rel_l2={"trunk": float("nan")}))
    assert MH.check_record(_rec(scalars={"T": {"value": float("inf"), "min": 0.01, "max": 10.0}}))


def test_cli_exit_code(tmp_path) -> None:
    good, bad = tmp_path / "good.record.json", tmp_path / "bad.record.json"
    good.write_text(json.dumps(_rec()))
    bad.write_text(json.dumps(_rec(rel_l2={"trunk": 0.0})))
    assert MH.main([str(good)]) == 0
    assert MH.main([str(good), str(bad)]) == 1
