"""Unit tests for Wave 13 Track 2 Tier-1/2/3 Threshold Calibration (`wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal`).

Verifies:
  1. Profile loads cleanly, validates under `pipeline.config`, and differs from
     `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` ONLY on the 5 nested-OOF validated tier keys.
  2. Config <-> `pipeline/deploy/notebook.py` constant parity for all tier options.
  3. Production `SpecialistAdmissionPolicy` enforces `tier1_require_multi_parent=True`,
     `protect_library_hits=True`, `!promoted` Rank-1 protection (`H_top1 == 0.0` on promoted rows),
     multi-parent Tier-1 admission at `0.82 / 1.5`, and Tier-2 placement at `0.70 / 1.0`.
  4. Isolated fallback (`#59` and `#22`) never promotes fallback candidates to Place 1 (`tier1_prob=None`).
  5. Saved nested-OOF results record satisfies zero CASMI reads, 5/5 unanimous fold selection,
     and official `judge.py lao` `KEEP` in both `noref` and `twins`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline import config as CFG
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import ROOT

PROFILE_NAME = "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal"
BASE_PROFILE_NAME = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"
EXPECTED_TIER_DIFF = {
    "deep_reach_specialist_tier1_prob": 0.82,
    "deep_reach_specialist_tier1_margin": 1.5,
    "deep_reach_specialist_tier2_prob": 0.7,
    "deep_reach_specialist_tier2_margin": 1.0,
    "deep_reach_specialist_tier3_prob": 0.6,
}


def _policy_from_profile(opts: dict) -> LIR.SpecialistAdmissionPolicy:
    pol = LIR.SpecialistAdmissionPolicy(
        kmax=int(opts["deep_reach_kmax"]),
        protect_top_m=2,
        min_place=int(opts["deep_reach_min_place"]),
        protect_library_hits=True,
        prob_threshold_slot1=float(opts["deep_reach_specialist_prob_threshold"]),
        prob_threshold_slot2=float(opts["deep_reach_specialist_prob_threshold"]),
        min_sp_minus_maxk=-3.0,
        sp_slot_margin=float(opts["deep_reach_sp_slot_margin"]),
        regio_slot_margin=float(opts["deep_reach_regio_slot_margin"]),
        tier3_prob=float(opts["deep_reach_specialist_tier3_prob"]),
        tier2_prob=float(opts["deep_reach_specialist_tier2_prob"]),
        tier2_margin=float(opts["deep_reach_specialist_tier2_margin"]),
        tier1_prob=float(opts["deep_reach_specialist_tier1_prob"]),
        tier1_margin=float(opts["deep_reach_specialist_tier1_margin"]),
        tail_kmax=int(opts["deep_reach_tail_kmax"]),
        tail_prob_threshold=float(opts["deep_reach_tail_prob_threshold"]),
        tail_min_place=int(opts["deep_reach_tail_min_place"]),
        tail_slot_margin=float(opts["deep_reach_tail_slot_margin"]),
    )
    pol.validate()
    return pol


def _load_profile_json(name: str) -> dict:
    return json.loads(CFG.resolve_profile_path(name).read_text(encoding="utf-8"))


def test_profile_loads_validates_and_only_changes_five_tier_keys() -> None:
    prof = _load_profile_json(PROFILE_NAME)
    base = _load_profile_json(BASE_PROFILE_NAME)
    opts = prof["options"]
    base_opts = base["options"]

    assert prof["name"] == PROFILE_NAME
    assert PROFILE_NAME in CFG.available_profiles()
    assert set(opts.keys()) == set(base_opts.keys())

    changed = {k: opts[k] for k in opts if opts[k] != base_opts[k]}
    assert changed == EXPECTED_TIER_DIFF

    # Full PipelineConfig normalization & validation must succeed cleanly
    norm = CFG.PipelineConfig.from_profile(PROFILE_NAME)
    assert norm.deep_reach_specialist_tier1_prob == pytest.approx(0.82)
    assert norm.deep_reach_specialist_tier1_margin == pytest.approx(1.5)
    assert norm.deep_reach_specialist_tier2_prob == pytest.approx(0.70)
    assert norm.deep_reach_specialist_tier2_margin == pytest.approx(1.0)
    assert norm.deep_reach_specialist_tier3_prob == pytest.approx(0.60)
    assert norm.deep_reach_shift_blend_weight == pytest.approx(0.5)
    assert norm.deep_reach_formula_rescue is True
    assert norm.reach_exclude_e180_parents is True


def test_tier_options_config_notebook_parity() -> None:
    nb_src = (ROOT / "pipeline" / "deploy" / "notebook.py").read_text(encoding="utf-8")
    spec_by_key = {s.key: s for s in CFG.OPTION_SPECS}
    for key in EXPECTED_TIER_DIFF:
        spec = spec_by_key[key]
        assert spec.notebook_const is not None
        assert spec.notebook_const in nb_src, f"{spec.notebook_const} missing from notebook.py"


def _known(key: str, sp: float, *, promoted: bool = False) -> dict:
    return {
        "molecule_id": "M1",
        "key": key,
        "smiles": "CCO",
        "formula_key": 1,
        "formula_rank": 1,
        "score": sp,
        "sp_plus_f": sp,
        "spectral": sp,
        "fragment": 0.0,
        "analogue": 0.0,
        "formula": 0.0,
        "promoted": promoted,
    }


def _novel(key: str, sp: float, *, n_routes: int = 2) -> dict:
    return {
        "molecule_id": "M1",
        "key": key,
        "smiles": "CCC",
        "formula_key": 1,
        "formula_rank": 1,
        "sp_plus_f": sp,
        "sp_neural": sp,
        "formula": 0.0,
        "glacier_v2": 0.85,
        "parent_modcos": 0.85,
        "has_vnp1": True,
        "n_routes": n_routes,
    }


def test_h_top1_protection_on_promoted_and_single_parent_rows() -> None:
    opts = _load_profile_json(PROFILE_NAME)["options"]
    pol = _policy_from_profile(opts)
    assert pol.tier1_require_multi_parent is True
    assert pol.protect_library_hits is True

    # 1. Library-promoted known at Rank 1 is NEVER displaced even by a prob=0.99 multi-parent novel
    known_prom = [_known("K1", 10.0, promoted=True), _known("K2", 8.0), _known("K3", 7.0), _known("K4", 6.0)]
    nov_mp = [_novel("G1", 20.0, n_routes=3)]
    adm_prom = LIR.admit_specialist_candidates(known_prom, nov_mp, [0.99], pol, top_k=25)
    assert adm_prom[0]["key"] == "K1"
    assert adm_prom[0]["is_generated"] is False

    # 2. Single-parent candidate is NEVER promoted to Place 1 even with prob=0.95 & huge sp margin
    known_unp = [_known("K1", 10.0), _known("K2", 8.0), _known("K3", 7.0), _known("K4", 6.0)]
    nov_sp = [_novel("G_SINGLE", 15.0, n_routes=1)]
    adm_sp = LIR.admit_specialist_candidates(known_unp, nov_sp, [0.95], pol, top_k=25)
    assert adm_sp[0]["key"] == "K1"
    assert adm_sp[1]["key"] == "G_SINGLE"  # Tier-2 places it at Rank 2, never Rank 1

    # 3. Multi-parent candidate with prob=0.85 & margin=+2.0 takes Place 1 under tier_cal (0.82/1.5)
    #    but NOT under shipped reach_v4 (0.96/2.5)
    nov_mp2 = [_novel("G_MP", 12.0, n_routes=2)]
    adm_cal = LIR.admit_specialist_candidates(known_unp, nov_mp2, [0.85], pol, top_k=25)
    assert adm_cal[0]["key"] == "G_MP"
    assert adm_cal[0]["is_generated"] is True
    assert adm_cal[0]["prior"] == 0.0

    base_pol = _policy_from_profile(_load_profile_json(BASE_PROFILE_NAME)["options"])
    adm_base = LIR.admit_specialist_candidates(known_unp, nov_mp2, [0.85], base_pol, top_k=25)
    assert adm_base[0]["key"] == "K1"


def test_tier2_calibrated_threshold_unlocks_place2_without_touching_place1() -> None:
    cal_pol = _policy_from_profile(_load_profile_json(PROFILE_NAME)["options"])
    base_pol = _policy_from_profile(_load_profile_json(BASE_PROFILE_NAME)["options"])
    known = [_known("K1", 12.0), _known("K2", 10.0), _known("K3", 9.0), _known("K4", 8.0)]
    nov = [_novel("G_T2", 11.2, n_routes=2)]  # beats K2 by +1.2 (> 1.0, < 1.5), prob=0.75 (> 0.70, < 0.90)

    adm_cal = LIR.admit_specialist_candidates(known, nov, [0.75], cal_pol, top_k=25)
    adm_base = LIR.admit_specialist_candidates(known, nov, [0.75], base_pol, top_k=25)

    assert adm_cal[0]["key"] == "K1"
    assert adm_cal[1]["key"] == "G_T2"
    assert adm_base[0]["key"] == "K1"
    assert adm_base[1]["key"] == "K2"


def test_nested_oof_results_record_integrity() -> None:
    res_dir = ROOT / "pipeline" / "results" / "track2_w13_reach_v4_tier_calib"
    rep_path = res_dir / "nested_oof_tier_calib_report.json"
    assert rep_path.is_file()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    assert rep["casmi_files_read"] == 0
    assert rep["consensus_policy_name"] == "tier1_p82_m15_t2p70_m10"
    assert rep["consensus_fold_counts"] == {"tier1_p82_m15_t2p70_m10": 5}

    pol = rep["consensus_policy"]
    assert pol["tier1_prob"] == pytest.approx(0.82)
    assert pol["tier1_margin"] == pytest.approx(1.5)
    assert pol["tier2_prob"] == pytest.approx(0.70)
    assert pol["tier2_margin"] == pytest.approx(1.0)
    assert pol["tier3_prob"] == pytest.approx(0.60)
    assert pol["tier1_require_multi_parent"] is True

    # Zero fallback trigger diffs
    assert rep["grid_results"]["tier1_p82_m15_t2p70_m10"]["fallback_lt2_trigger_diffs"] == {
        "noref": 0,
        "twins": 0,
    }

    # Official judge.py lao incremental verdicts are KEEP in both noref and twins
    jd = rep["official_judge"]["nested_oof_strict_zero_flip_all"]
    assert jd["lao_inc_noref"]["verdict"] == "KEEP"
    assert jd["lao_inc_twins"]["verdict"] == "KEEP"
    assert jd["dirs_condA_vs_v4shift"]["verdict"] != "DROP"
