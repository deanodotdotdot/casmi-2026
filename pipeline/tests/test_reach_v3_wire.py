"""Reach v3 wiring (pipeline/results/track2_reach_v3_placement): the tier options, the new profile, the loader of the
NumPy trees, the packaging of `monotone_hgbr.json`, and the shipped tier policy at its edges."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pipeline.config as CFG
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import OUT, ROOT

V3 = "wave_d_s4_t1a_v2_t1c_reach_v3"
V3_P12 = "wave_d_s4_t1a_v2_t1c_reach_v3_p12"
V3_P12_HYGIENE = "wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene"
V3_P12_HYGIENE_METASCI = "wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene_metasci"
V4_UNLOCKED = "wave_d_s4_t1a_v2_t1c_reach_v4_unlocked"
V4_SHIFT = "wave_d_s4_t1a_v2_t1c_reach_v4_shift"
V4_SHIFT_P59 = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59"
V4_SHIFT_P59_FB = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"
V4_TIER_CAL = "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal"
V4_TIER_CAL_P59V2 = "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2"
V4_SHIFT_P59V2_FB_W13C1 = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
W14_T35_BAYES = "w14_t35_bayes_rank1_placer"
TIERED_PROFILES = frozenset({V3, V3_P12, V3_P12_HYGIENE, V3_P12_HYGIENE_METASCI, V4_UNLOCKED, V4_SHIFT, V4_SHIFT_P59, V4_SHIFT_P59_FB, V4_TIER_CAL, V4_TIER_CAL_P59V2, V4_SHIFT_P59V2_FB_W13C1, W14_T35_BAYES, "w14_fast_armA", "w14_fast_armB", "w14_fast_bundle", "w14_full", "w15_ma1a_0492", "w15_ma1a_full", "w15_ma1a_cv2_0492", "w15_0492_anacross", "w15_ma1a_cv2_anacross_0492", "w15_0492_cv2_oof_anacross", "w16_sub1_c3_placer", "w16_sub1_c3_placer_twohop", "w16_sub2_w1a_search", "w16_sub2_w1a_search_rank23", "w17_sub_coconut_enz", "w17_sub_bioactive_enz", "w17_sub_bioactive_rank23", "w17_sub_w1a_rank23", "w18_c2a_full16_lse", "w18b_0494_idf_modcos_ana", "w18c_grand3_lse_dreams_idf", "w18b_0494_fiora_v2", "w18_0500_lse_fiora_v2", "w18_0500_lse_fiora_k1idf", "w18_0500_lse_fiora_k1idf_t27", "w19a_0501_mass_vnp", "w19a_w18e_mass_vnp", "w20c_0501_mass_vnp_v2", "w20c_w18e_mass_vnp_v2", "w20c_0501_mass_vnp_v2_calr1", "w22b_0501_libguard", "w22b_0506_libguard_mvnp_v2", "w22b_0506_libguard_mvnp_v2_calr1", "w24b_0506_libguard_mvnp_v2_u2", "w24b_0506_libguard_mvnp_v2_u2_calr1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_calr1", "w26c_0501_mvnp_v2_u2_sufmax_calr1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_t20", "w26c_0506_libguard_mvnp_v2_u2_sufmax_k1", "w27a_0506_libguard_mvnp_c1_sufmax2_flag", "w27a_0506_libguard_mvnp_c1_sufmax2_frnt", "w27a_0506_libguard_mvnp_c1_sufmax2_t275", "w27a_0506_libguard_mvnp_c1_sufmax2_k1", "w27a_0501_mvnp_c1_sufmax2_frnt", "w25a_0501_fiora_ens50", "w25a_0508_w27a_fiora_ens50_frnt", "w30a_0508_w25a_w27a_u3_frnt", "w30a_0508_w25a_w27a_u3_flag", "w30a_0501_w27a_u3_frnt", "w29a_0508_w30a_fg3_r2r3_k1", "w29a_0508_w30a_fg3_sufmax_k1", "w33a_0508_w30a_fg3s2_r2r3_k1", "w33a_0508_w30a_fg3s2_sufmax_k1", "w30a_0508_r2r3_k1", "w30a_0508_r2r3_k1", "w36a_0508_w20c_gslot_fg3s2_rx", "w36a_0508_w30a_gslot_fg3s2_rx", "w36a_0510_w30a_gslot_3fam_sdhyb", "w36a_0510_w30a_gslot_3fam_sdent", "w36a_0510_w30a_gslot_fg040_rx035"})
HYGIENE_KEYS = ("reach_exclude_e180_parents", "reach_novel_formula_rescue")
V2 = "wave_d_s4_t1a_v2_t1c_reach_v2"
TIER_KEYS = (
    "deep_reach_specialist_tier3_prob", "deep_reach_specialist_tier3_margin",
    "deep_reach_specialist_tier2_prob", "deep_reach_specialist_tier2_margin",
)
# The specialist the kept change ships, in this checkout's build/ until the merge installs it in the main checkout.
SHIPPED_SPEC_DIRS = (
    OUT / "track2_reach_v3_placement" / "production_specialist_live_tiered",
    ROOT / "build" / "track2_reach_v3_placement" / "production_specialist_live_tiered",
)
KAGGLE_UPLOAD_PATH = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"


def _load_kaggle_upload():
    spec = importlib.util.spec_from_file_location("_test_reach_v3_ku", KAGGLE_UPLOAD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _shipped_spec_dir() -> Path | None:
    return next((d for d in SHIPPED_SPEC_DIRS if (d / "specialist.record.json").is_file()), None)


# --------------------------------------------------------------------------- options and profiles


def test_tier_options_default_off_in_every_existing_profile() -> None:
    """Every profile outside TIERED_PROFILES resolves the four tier options to None: the live stage then builds the
    Reach v2 policy with no tier field set, so its admissions are the legacy ones (bit-exact: test_reach_v3_placement).
    Similarly, W9-E hygiene options (#51a/#51b) default False in every profile except V3_P12_HYGIENE."""
    for spec in CFG.OPTION_SPECS:
        if spec.key in TIER_KEYS:
            assert spec.default is None and spec.eff_notebook_default is None
        if spec.key in HYGIENE_KEYS:
            assert spec.default is False and spec.eff_notebook_default is False
    names = [p for p in CFG.available_profiles() if p not in TIERED_PROFILES]
    assert V2 in names and len(names) >= 10
    for name in names:
        for km in (False, True):
            pcfg = CFG.PipelineConfig.from_profile(name, kaggle_mode=km)
            opts = pcfg.to_stage_kwargs(include_defaults=True)
            assert all(opts[k] is None for k in TIER_KEYS), name
            assert all(opts[k] is False for k in HYGIENE_KEYS), name
            assert DRS._specialist_tier_kwargs(opts) == {}, name
            if km:
                stack = pcfg.to_stack_options()
                assert not any(k in stack for k in TIER_KEYS), name
                assert not any(k in stack for k in HYGIENE_KEYS), name
    for name in (V3, V3_P12):
        opts = CFG.PipelineConfig.from_profile(name).to_stage_kwargs(include_defaults=True)
        assert all(opts[k] is False for k in HYGIENE_KEYS), name
    for name in CFG.available_profiles():
        if name in (V3_P12_HYGIENE_METASCI, V4_UNLOCKED, V4_SHIFT, V4_SHIFT_P59, V4_SHIFT_P59_FB, V4_TIER_CAL, V4_TIER_CAL_P59V2, V4_SHIFT_P59V2_FB_W13C1, W14_T35_BAYES, "w14_fast_armA", "w14_fast_armB", "w14_fast_bundle", "w14_full", "w15_ma1a_0492", "w15_ma1a_full", "w15_ma1a_cv2_0492", "w15_0492_anacross", "w15_ma1a_cv2_anacross_0492", "w15_0492_cv2_oof_anacross", "w16_sub1_c3_placer", "w16_sub1_c3_placer_twohop", "w16_sub2_w1a_search", "w16_sub2_w1a_search_rank23", "w17_sub_coconut_enz", "w17_sub_bioactive_enz", "w17_sub_bioactive_rank23", "w17_sub_w1a_rank23", "w18_c2a_full16_lse", "w18b_0494_idf_modcos_ana", "w18c_grand3_lse_dreams_idf", "w18b_0494_fiora_v2", "w18_0500_lse_fiora_v2", "w18_0500_lse_fiora_k1idf", "w18_0500_lse_fiora_k1idf_t27", "w19a_0501_mass_vnp", "w19a_w18e_mass_vnp", "w20c_0501_mass_vnp_v2", "w20c_w18e_mass_vnp_v2", "w20c_0501_mass_vnp_v2_calr1", "w22b_0501_libguard", "w22b_0506_libguard_mvnp_v2", "w22b_0506_libguard_mvnp_v2_calr1", "w24b_0506_libguard_mvnp_v2_u2", "w24b_0506_libguard_mvnp_v2_u2_calr1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_calr1", "w26c_0501_mvnp_v2_u2_sufmax_calr1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_t20", "w26c_0506_libguard_mvnp_v2_u2_sufmax_k1", "w27a_0506_libguard_mvnp_c1_sufmax2_flag", "w27a_0506_libguard_mvnp_c1_sufmax2_frnt", "w27a_0506_libguard_mvnp_c1_sufmax2_t275", "w27a_0506_libguard_mvnp_c1_sufmax2_k1", "w27a_0501_mvnp_c1_sufmax2_frnt", "w25a_0501_fiora_ens50", "w25a_0508_w27a_fiora_ens50_frnt", "w30a_0508_w25a_w27a_u3_frnt", "w30a_0508_w25a_w27a_u3_flag", "w30a_0501_w27a_u3_frnt", "w29a_0508_w30a_fg3_r2r3_k1", "w29a_0508_w30a_fg3_sufmax_k1", "w33a_0508_w30a_fg3s2_r2r3_k1", "w33a_0508_w30a_fg3s2_sufmax_k1", "w30a_0508_r2r3_k1", "w30a_0508_r2r3_k1", "w36a_0508_w20c_gslot_fg3s2_rx", "w36a_0508_w30a_gslot_fg3s2_rx", "w36a_0510_w30a_gslot_3fam_sdhyb", "w36a_0510_w30a_gslot_3fam_sdent", "w36a_0510_w30a_gslot_fg040_rx035"):
            continue
        for km in (False, True):
            pcfg = CFG.PipelineConfig.from_profile(name, kaggle_mode=km)
            assert pcfg.extra_reference_parquet is None, name


def test_new_profile_resolves_to_the_all_fold_policy() -> None:
    v2 = CFG.PipelineConfig.from_profile(V2).to_stage_kwargs(include_defaults=True)
    v3 = CFG.PipelineConfig.from_profile(V3).to_stage_kwargs(include_defaults=True)
    diff = {k for k in set(v2) | set(v3) if CFG.value_changed(v2.get(k), v3.get(k))}
    assert diff == {
        "deep_reach_specialist_dir", "deep_reach_specialist_prob_threshold",
        "deep_reach_specialist_tier3_prob", "deep_reach_specialist_tier2_prob", "deep_reach_specialist_tier2_margin",
    }
    assert Path(v3["deep_reach_specialist_dir"]).parts[-2:] == ("track2_reach_v3_placement", "production_specialist_live_tiered")
    assert v3["deep_reach_specialist_prob_threshold"] == 0.16
    assert DRS._specialist_tier_kwargs(v3) == {"tier3_prob": 0.70, "tier2_prob": 0.90, "tier2_margin": 1.5}
    assert v3["deep_reach_specialist_tier3_margin"] is None
    # The policy the profile ships equals the all-fold pick of Phase 2.
    sel = json.loads((ROOT / "pipeline" / "results" / "track2_reach_v3_placement" / "placement_selection.json").read_text())
    pick = sel["live_v1"]["picks"]["all"]["final"]
    assert (pick["prob_threshold_slot1"], pick["tier3_prob"], pick["tier3_margin"], pick["tier2_prob"], pick["tier2_margin"]) == (
        0.16, 0.7, None, 0.9, 1.5)
    # Kaggle mode: the specialist travels by its folder name, the tier values as notebook constants.
    k = CFG.PipelineConfig.from_profile(V3, kaggle_mode=True).to_stack_options()
    assert k["deep_reach_specialist_dir"] == "production_specialist_live_tiered"
    assert (k["deep_reach_specialist_tier3_prob"], k["deep_reach_specialist_tier2_prob"], k["deep_reach_specialist_tier2_margin"]) == (0.7, 0.9, 1.5)
    assert "deep_reach_specialist_tier3_margin" not in k


def test_new_profile_round_trips_through_the_notebook() -> None:
    ku = _load_kaggle_upload()
    kcfg = CFG.PipelineConfig.from_profile(V3, kaggle_mode=True)
    src = ku.notebook_source(kcfg.weights, stack_options=kcfg.to_stack_options())
    assert "DEEP_REACH_SPECIALIST_TIER3_PROB = 0.7  #" in src and "DEEP_REACH_SPECIALIST_TIER2_PROB = 0.9  #" in src
    assert "DEEP_REACH_SPECIALIST_TIER2_MARGIN = 1.5  #" in src and "DEEP_REACH_SPECIALIST_TIER3_MARGIN = None\n" in src
    ns: dict[str, Any] = {}
    exec(compile(src, f"<{V3}>", "exec"), ns)
    out = ns["stack_options"](one_fn=lambda n: Path("/fake_kaggle_input") / n, copy_fn=lambda s, t: Path("/fake_tmp") / t / s.name)
    assert (out["deep_reach_specialist_tier3_prob"], out["deep_reach_specialist_tier2_prob"], out["deep_reach_specialist_tier2_margin"]) == (0.7, 0.9, 1.5)
    assert out["deep_reach_specialist_prob_threshold"] == 0.16
    assert "deep_reach_specialist_tier3_margin" not in out


@pytest.mark.parametrize(
    ("sets", "msg"),
    [
        ({"deep_reach_specialist_tier3_prob": 0.7}, "require --deep-reach"),
        ({"deep_reach": True, "deep_reach_specialist_tier3_prob": 0.7}, "require --deep-reach-specialist-dir"),
        ({"deep_reach": True, "deep_reach_specialist_dir": "x", "deep_reach_specialist_tier2_margin": 1.5}, "each margin requires its probability"),
        ({"deep_reach": True, "deep_reach_specialist_dir": "x", "deep_reach_specialist_tier3_margin": 1.5}, "each margin requires its probability"),
        ({"deep_reach": True, "deep_reach_specialist_dir": "x", "deep_reach_specialist_tier3_prob": 0.9, "deep_reach_specialist_tier2_prob": 0.8}, "tier2_prob must be >= tier3_prob"),
        ({"deep_reach": True, "deep_reach_specialist_dir": "x", "deep_reach_specialist_tier2_prob": 1.5}, None),
        ({"deep_reach": True, "deep_reach_specialist_dir": "x", "deep_reach_specialist_tier2_prob": 0.9, "deep_reach_specialist_tier2_margin": -1.0}, None),
    ],
)
def test_tier_options_are_validated(sets: dict, msg: str | None) -> None:
    with pytest.raises(ValueError, match=msg):
        CFG.PipelineConfig(**sets).validate(resolve_paths=False)


def test_unified_stage1_budget_is_not_an_option() -> None:
    """Part (b) of Reach v3 (one Stage-1 budget) was not kept: no profile or `--set` can turn it on."""
    assert "deep_reach_unified_total_cap" not in CFG.SPEC_BY_KEY
    with pytest.raises((ValueError, KeyError, SystemExit)):
        CFG.parse_set_overrides(["deep_reach_unified_total_cap=24"])
    with pytest.raises(TypeError):
        CFG.PipelineConfig(deep_reach_unified_total_cap=24)  # type: ignore[call-arg]
    src = (ROOT / "pipeline" / "isomer_rank" / "deep_reach_stage.py").read_text()
    assert "deep_reach_unified_total_cap" not in src


# --------------------------------------------------------------------------- the shipped specialist and its loader


def test_shipped_specialist_json_equals_joblib_and_its_saved_policy_matches_the_profile() -> None:
    d = _shipped_spec_dir()
    if d is None:
        pytest.skip("the shipped Reach v3 specialist is not installed (build/track2_reach_v3_placement/production_specialist_live_tiered)")
    spec_json, pol, rec = LIR.load_production_specialist(d)
    spec_jl, pol_jl, _ = LIR.load_production_specialist(d, prefer_json=False)
    assert type(spec_json.hgbr_).__name__ == "NumpyHGBClassifier"
    assert type(spec_jl.hgbr_).__name__ != "NumpyHGBClassifier"
    assert spec_json.feature_schema == LIR.FEATURE_SCHEMA_V1 and asdict(pol) == asdict(pol_jl)
    rng = np.random.default_rng(7)
    n_feat = len(LIR.FEATURES_BY_SCHEMA[LIR.FEATURE_SCHEMA_V1])
    X = rng.normal(0.0, 2.0, size=(20000, n_feat))
    assert float(np.max(np.abs(spec_json.predict_proba(X) - spec_jl.predict_proba(X)))) <= 1e-12
    # The policy saved with the specialist is the one the live stage builds from the profile.
    opts = CFG.PipelineConfig.from_profile(V3).to_stage_kwargs(include_defaults=True)
    live = LIR.SpecialistAdmissionPolicy(
        kmax=opts["deep_reach_kmax"], protect_top_m=2, min_place=opts["deep_reach_min_place"], protect_library_hits=True,
        prob_threshold_slot1=opts["deep_reach_specialist_prob_threshold"], prob_threshold_slot2=opts["deep_reach_specialist_prob_threshold"],
        min_sp_minus_maxk=pol.min_sp_minus_maxk, sp_slot_margin=opts["deep_reach_sp_slot_margin"],
        regio_slot_margin=opts["deep_reach_regio_slot_margin"], **DRS._specialist_tier_kwargs(opts),
    )
    assert asdict(live) == asdict(pol)
    assert rec["provenance"]["external_check_fold_used"] is False
    assert rec["provenance"]["molecules_excluded_for_held_out_answer"] == 0 or rec["provenance"]["held_out_keys"] > 0


# --------------------------------------------------------------------------- packaging


def _stub_specialist_dir(root: Path, *, with_json: bool) -> Path:
    root.mkdir(parents=True)
    names = ["monotone_logistic.json", "monotone_hgbr.joblib", "specialist.record.json"] + (["monotone_hgbr.json"] if with_json else [])
    for n in names:
        (root / n).write_text(f"stub:{n}", encoding="utf-8")
    (root / "huge_checkpoint.pt").write_bytes(b"PT")
    return root


def test_kaggle_bundle_adds_the_json_only_when_present(tmp_path: Path) -> None:
    ku = _load_kaggle_upload()
    with_json = ku.specialist_bundle_files(_stub_specialist_dir(tmp_path / "v3", with_json=True))
    assert sorted(with_json) == ["monotone_hgbr.joblib", "monotone_hgbr.json", "monotone_logistic.json", "specialist.record.json"]
    without = ku.specialist_bundle_files(_stub_specialist_dir(tmp_path / "v2", with_json=False))
    assert sorted(without) == ["monotone_hgbr.joblib", "monotone_logistic.json", "specialist.record.json"]
    (tmp_path / "v2" / "specialist.record.json").unlink()
    with pytest.raises(SystemExit):
        ku.specialist_bundle_files(tmp_path / "v2")


@pytest.mark.parametrize("with_json", [True, False])
def test_notebook_flat_fallback_copies_the_json_when_present(tmp_path: Path, with_json: bool) -> None:
    ranker_in = _stub_specialist_dir(tmp_path / "kaggle_input" / "ranker", with_json=with_json)
    dst_root = tmp_path / "tmp_out"

    def _one(name: str) -> Path:
        if (ranker_in / name).is_file():
            return ranker_in / name
        raise SystemExit(f"missing {name}")

    def _copy(src: Path, tag: str) -> Path:
        assert src.is_file()
        (dst_root / tag).mkdir(parents=True, exist_ok=True)
        return Path(shutil.copyfile(src, dst_root / tag / src.name))

    opts = CFG.notebook_stack_options({"DEEP_REACH_SPECIALIST_DIR": "production_specialist_live_tiered"}, one_fn=_one, copy_fn=_copy)
    out_dir = Path(opts["deep_reach_specialist_dir"])
    expect = ["monotone_hgbr.joblib", "monotone_logistic.json", "specialist.record.json"] + (["monotone_hgbr.json"] if with_json else [])
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(expect)


# --------------------------------------------------------------------------- the shipped tier policy at its edges

SHIPPED = LIR.SpecialistAdmissionPolicy(
    kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
    prob_threshold_slot1=0.16, prob_threshold_slot2=0.16, min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0, regio_slot_margin=2.5, tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
)
KNOWN_SP = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]


def _known(promoted: set[int] | None = None) -> list[dict]:
    promoted = promoted or set()
    return [{
        "molecule_id": "m", "key": f"KNOWN{i + 1:09d}", "smiles": "CCO", "formula_key": 1, "formula_rank": 1,
        "rank": i + 1, "score": sp + 3.0, "prior": 3.0, "formula": 1.0, "spectral": sp - 1.0, "fragment": 0.0,
        "analogue": 0.0, "promoted": (i + 1) in promoted, "source": "index", "is_generated": False, "sp_plus_f": sp,
    } for i, sp in enumerate(KNOWN_SP)]


def _gen(key: str, sp: float, src: str = "vnp1") -> dict:
    return {
        "molecule_id": "m", "key": key, "smiles": "CCCO", "formula_key": 1, "formula_rank": 1, "sp_plus_f": sp,
        "sp_neural": sp - 1.0, "formula": 1.0, "rk_v": 0.6, "glacier_v2": 0.6, "flare_v1": 0.8, "flare_v2": 0.85,
        "parent_modcos": 0.8 if src == "vnp1" else 0.0, "parent_n_matched": 8, "n_routes": 2,
        "min_seed_rank": 99 if src != "regio" else 2, "has_vnp1": src == "vnp1", "has_vnp2": False,
        "has_regio": src == "regio", "has_glyco_parent": False, "has_glyco_core": False, "has_mmp_parent": False,
        "has_mmp_seed": False, "is_generated": True,
    }


def _places(gens: list[dict], probs: list[float], promoted: set[int] | None = None) -> list[int]:
    out = LIR.admit_specialist_candidates(_known(promoted), copy.deepcopy(gens), np.array(probs, dtype=float), SHIPPED, top_k=25)
    assert out[0]["key"] == "KNOWN000000001"  # place 1 is never opened
    assert [r["rank"] for r in out] == list(range(1, len(out) + 1))
    assert [r["key"] for r in out if not r.get("is_generated")] == [k["key"] for k in _known()][: sum(1 for r in out if not r.get("is_generated"))]
    return [i + 1 for i, r in enumerate(out) if r.get("is_generated")]


def test_shipped_policy_admission_threshold_edge() -> None:
    assert _places([_gen("G", 9.5)], [0.1599]) == []  # below the admission threshold: not admitted
    assert _places([_gen("G", 9.5)], [0.16]) == [4]  # at the threshold: admitted, Reach v2 placement


def test_shipped_policy_place3_edges() -> None:
    assert _places([_gen("G", 9.5)], [0.6999]) == [4]  # under the place-3 probability
    assert _places([_gen("G", 9.5)], [0.70]) == [3]  # at it: 9.5 > 8.0 + 1.0
    assert _places([_gen("G", 9.0)], [0.70]) == [4]  # 9.0 is not > 8.0 + 1.0 (the known wins ties)
    assert _places([_gen("G", 9.0 + 1e-9)], [0.70]) == [3]
    assert _places([_gen("G", 10.5, "regio")], [0.70]) == [4]  # a regioisomer keeps its 2.5 margin: 10.5 is not > 8.0 + 2.5
    assert _places([_gen("G", 10.5 + 1e-9, "regio")], [0.70]) == [3]


def test_shipped_policy_place2_edges() -> None:
    assert _places([_gen("G", 10.6)], [0.8999]) == [3]  # place-3 confidence only
    assert _places([_gen("G", 10.5)], [0.90]) == [3]  # 10.5 is not > 9.0 + 1.5: place 2 refused, place 3 taken
    assert _places([_gen("G", 10.5 + 1e-9)], [0.90]) == [2]
    assert _places([_gen("G", 500.0)], [1.0]) == [2]  # never place 1, however strong


def test_shipped_policy_at_most_two_and_library_hits() -> None:
    strong = [_gen(f"G{i}", 50.0 + i) for i in range(5)]
    assert _places(strong, [1.0] * 5) == [2, 3]
    # A library-promoted known at place 2 keeps it: no generated candidate above it.
    assert _places([_gen("G", 50.0)], [1.0], promoted={2}) == [3]
    assert _places([_gen("G", 50.0)], [1.0], promoted={6}) == [7]
