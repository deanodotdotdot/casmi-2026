"""Profile validation and parity tests for Wave 15 Multi-Adduct W13-C1 (`w15_ma1a_0492`, `w15_ma1a_full`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline import config as CFG
from pipeline.paths import ROOT

PROFILES_DIR = ROOT / "pipeline" / "profiles"


@pytest.mark.parametrize("name", ["w15_ma1a_0492", "w15_ma1a_full"])
def test_w15_ma1a_profiles_validate_local_and_kaggle(name: str) -> None:
    local_cfg = CFG.PipelineConfig.from_profile(name, kaggle_mode=False, resolve_paths=True)
    assert local_cfg.subformula_ranker_file is not None
    assert Path(local_cfg.subformula_ranker_file).name == "w15_ma1a_joint_rxn_ema.pt"
    assert local_cfg.w13c1_extra_checkpoints is None
    assert local_cfg.subformula_ranker_weight == pytest.approx(0.02)
    assert local_cfg.subformula_ranker_h1_frac == pytest.approx(0.25)
    assert local_cfg.w13c1_use_per_candidate_formula is True
    assert local_cfg.w13c1_infer_missing_adduct is True
    assert local_cfg.w13c1_cond_weight_mode == "mol_top1_pubchem"
    assert local_cfg.w13c1_weight == pytest.approx(0.02)
    assert local_cfg.w13c1_weight_pubchem == pytest.approx(0.35)

    k_cfg = CFG.PipelineConfig.from_profile(name, kaggle_mode=True, resolve_paths=False)
    k_opts = k_cfg.to_stack_options()
    assert k_opts["subformula_ranker_file"] == "w15_ma1a_joint_rxn_ema.pt"
    assert k_opts["w13c1_cond_weight_mode"] == "mol_top1_pubchem"
    assert k_opts["w13c1_use_per_candidate_formula"] is True
    assert k_opts["w13c1_infer_missing_adduct"] is True


def test_w15_ma1a_full_differs_from_w14_full_only_in_subformula_ranker_file() -> None:
    a = json.loads((PROFILES_DIR / "w14_full.json").read_text(encoding="utf-8"))["options"]
    b = json.loads((PROFILES_DIR / "w15_ma1a_full.json").read_text(encoding="utf-8"))["options"]
    diffs = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert list(diffs.keys()) == ["subformula_ranker_file"]
    assert diffs["subformula_ranker_file"][1] == "$INPUTS/w15_ma1a_joint_rxn/w15_ma1a_joint_rxn_ema.pt"


def test_w15_ma1a_0492_differs_from_0492_only_in_t07_t08_and_ckpt() -> None:
    a = json.loads((PROFILES_DIR / "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1.json").read_text(encoding="utf-8"))["options"]
    b = json.loads((PROFILES_DIR / "w15_ma1a_0492.json").read_text(encoding="utf-8"))["options"]
    diffs = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diffs == {
        "subformula_ranker_file",
        "subformula_ranker_weight",
        "w13c1_cond_weight_mode",
        "w13c1_infer_missing_adduct",
        "w13c1_use_per_candidate_formula",
        "w13c1_weight",
        "w13c1_weight_pubchem",
    }
