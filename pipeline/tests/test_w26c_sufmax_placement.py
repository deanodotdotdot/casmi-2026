"""Unit and regression tests for Wave 26C (`w26c-c3-tail-placement`):
Monotone Suffix-Maximum Order-Preserving Two-Pointer Merge (`v2_u2_sufmax_*`).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import config as CFG
from pipeline.deploy import kaggle_upload
from pipeline.isomer_rank import mass_vnp as MV

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "pipeline" / "results" / "w26c_c3_tail_placement"

W26C_MODES = (
    "v2_u2_sufmax_cal_r1_t30",
    "v2_u2_sufmax_cal_r1_t20",
    "v2_u2_sufmax_k1",
)
W26C_PROFILES = (
    "w26c_0506_libguard_mvnp_v2_u2_sufmax_calr1",
    "w26c_0501_mvnp_v2_u2_sufmax_calr1",
    "w26c_0506_libguard_mvnp_v2_u2_sufmax_t20",
    "w26c_0506_libguard_mvnp_v2_u2_sufmax_k1",
)


def _vc(ck: str, vn: float, sc: float, ps: float = 0.0, bps: float = 0.0) -> dict:
    return {
        "comp_key": ck,
        "smiles": "C",
        "formula_key": 1,
        "s_neural_virt": vn,
        "score_p2": sc,
        "ps_modcos": ps,
        "batch_ps_modcos": bps,
        "g2_hybrid": 0.5,
    }


def test_compute_suffix_max_guarded_monotonicity_and_nan_protection() -> None:
    """Suffix maximum is monotone non-increasing on finite slots, propagates downstream maxima
    upstream, and preserves `NaN` on slots whose own `db_n[i]` is `NaN` (`deep_reach` protection)."""
    suf, dmax = MV._compute_suffix_max_guarded([25.0, 22.0, 28.0, float("nan"), 20.0, 18.0])
    assert dmax == pytest.approx(28.0)
    assert suf[0] == pytest.approx(28.0)
    assert suf[1] == pytest.approx(28.0)
    assert suf[2] == pytest.approx(28.0)
    assert math.isnan(suf[3])
    assert suf[4] == pytest.approx(20.0)
    assert suf[5] == pytest.approx(18.0)

    # Edge cases: empty and all-NaN
    suf_e, dmax_e = MV._compute_suffix_max_guarded([])
    assert suf_e == [] and math.isnan(dmax_e)
    suf_n, dmax_n = MV._compute_suffix_max_guarded([float("nan"), float("nan")])
    assert len(suf_n) == 2 and all(math.isnan(x) for x in suf_n) and math.isnan(dmax_n)


def test_sufmax_nan_slot_protects_deep_reach_novel_and_preserves_orders() -> None:
    """Virtual candidates must NEVER cheaply jump a `NaN`-anchored DB slot (e.g., `deep_reach` novel at Rank 4),
    and must strictly preserve BOTH DB order and `score_p2` virtual order."""
    db_keys = ["D0", "D1", "D2", "DR_NOVEL", "D4", "D5"]
    db_n = [30.0, 25.0, 24.0, float("nan"), 20.0, 18.0]
    # V0 has highest score_p2 (10.0) and vn=22.0: fails D1(25+2=27) and D2(24+0.5=24.5), skips NaN DR_NOVEL,
    # clears D4(20+0.5=20.5) -> inserted between DR_NOVEL and D4!
    # V1 has lower score_p2 (9.0) and HUGE vn=40.0: because two-pointer preserves score_p2 order,
    # V1 waits behind V0 and then ALSO inserts ahead of D4 right after V0!
    vcands = [_vc("V1", 40.0, 9.0), _vc("V0", 22.0, 10.0)]

    slots, info = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vcands,
        lib_max=0.20, lib_gate=0.80,
        delta_r2=2.0, delta_tail=0.5, k_max=25, allow_rank1=False,
    )
    out_keys = [db_keys[p] if k == "db" else p["comp_key"] for k, p in slots]
    assert out_keys == ["D0", "D1", "D2", "DR_NOVEL", "V0", "V1", "D4", "D5"]
    assert info["n_r1"] == 0 and info["n_r2"] == 0 and info["n_r3"] == 0 and info["n_tail"] == 2
    assert info["n_inserted"] == 2


def test_sufmax_hard_keep1_lock_and_dedup_and_lib_gate() -> None:
    """`allow_rank1=False` strictly locks Rank 1 even if virtual beats `dmax` by +50;
    shortlist/top25/duplicate virtual keys are deduplicated; `lib_max >= 0.80` is exact no-op."""
    db_keys = ["D0", "D1", "D2", "D3"]
    db_n = [20.0, 18.0, 15.0, 10.0]
    vcands = [
        _vc("D0", 99.0, 100.0),      # in db_top_keys -> excluded
        _vc("SL_KEY", 99.0, 90.0),   # in db_shortlist_keys -> excluded
        _vc("V0", 70.0, 50.0),       # strongest eligible virtual
        _vc("V0", 10.0, 40.0),       # duplicate comp_key -> excluded (keep higher score_p2)
        _vc("V1", 16.0, 30.0),       # fails R2 (18+2=20), clears R3 (15+0.5=15.5)
    ]

    # 1. Hard KEEP1 lock (V0 beats dmax by +50, still MUST stay at Rank 2, never Rank 1!)
    slots, info = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vcands,
        lib_max=0.10, lib_gate=0.80, db_shortlist_keys={"SL_KEY"},
        delta_r2=2.0, delta_tail=0.5, k_max=25, allow_rank1=False,
    )
    assert slots[0] == ("db", 0)
    out_keys = [db_keys[p] if k == "db" else p["comp_key"] for k, p in slots]
    assert out_keys == ["D0", "V0", "D1", "V1", "D2", "D3"]
    assert len(out_keys) == len(set(out_keys))
    assert info["n_r1"] == 0 and info["n_r2"] == 1 and info["n_r3"] == 1 and info["n_inserted"] == 2

    # 2. lib_max >= lib_gate exact no-op
    slots_g, info_g = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vcands,
        lib_max=0.80, lib_gate=0.80, db_shortlist_keys={"SL_KEY"},
        delta_r2=2.0, delta_tail=0.5, k_max=25, allow_rank1=True, tau1=2.0, r1_lib_gate=0.85,
    )
    assert slots_g == [("db", i) for i in range(4)]
    assert info_g["n_inserted"] == 0 and info_g["lib_gated"] is True


def test_sufmax_dmax_rank1_gating_blocks_low_d0_false_override() -> None:
    """`r1_ref='dmax'` protects against low `db_n[0]` when a downstream DB candidate has high `db_n[3]`,
    and enforces `r1_lib_gate` while placing `('db', 0)` at Rank 2 when Rank 1 fires."""
    db_keys = ["D0", "D1", "D2", "D3", "D4"]
    # D0 is prior-boosted with low neural score (15.0), while D3 has strong neural score (28.0) -> dmax = 28.0!
    db_n = [15.0, 20.0, 21.0, 28.0, 19.0]
    vcands = [_vc("V0", 25.0, 10.0), _vc("V1", 21.0, 8.0)]

    # Under r1_ref="dmax" with tau1=3.0: V0(25) - dmax(28) = -3.0 < 3.0 -> Rank 1 MUST NOT fire!
    # Also suf_max = [28, 28, 28, 28, 19], so V0(25) waits until D4(19), never displacing D3(28)!
    slots_safe, info_safe = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vcands,
        lib_max=0.10, lib_gate=0.80,
        delta_r2=2.0, delta_tail=0.5, k_max=25,
        allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
    )
    out_safe = [db_keys[p] if k == "db" else p["comp_key"] for k, p in slots_safe]
    assert out_safe == ["D0", "D1", "D2", "D3", "V0", "V1", "D4"]
    assert info_safe["n_r1"] == 0 and info_safe["n_tail"] == 2

    # Now V0 genuinely beats dmax(28.0) by +3.5 (vn=31.5) with lib_max=0.40 < 0.60 -> Rank 1 fires!
    vc_strong = [_vc("V0", 31.5, 10.0), _vc("V1", 21.0, 8.0)]
    slots_r1, info_r1 = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vc_strong,
        lib_max=0.40, lib_gate=0.80,
        delta_r2=2.0, delta_tail=0.5, k_max=25,
        allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
    )
    out_r1 = [db_keys[p] if k == "db" else p["comp_key"] for k, p in slots_r1]
    assert out_r1 == ["V0", "D0", "D1", "D2", "D3", "V1", "D4"]
    assert info_r1["n_r1"] == 1 and info_r1["n_tail"] == 1

    # Same strong V0, but lib_max=0.65 >= r1_lib_gate=0.60 -> Rank 1 blocked, V0 inserts at Rank 2!
    slots_lg, info_lg = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vc_strong,
        lib_max=0.65, lib_gate=0.80,
        delta_r2=2.0, delta_tail=0.5, k_max=25,
        allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
    )
    out_lg = [db_keys[p] if k == "db" else p["comp_key"] for k, p in slots_lg]
    assert out_lg == ["D0", "V0", "D1", "D2", "D3", "V1", "D4"]
    assert info_lg["n_r1"] == 0 and info_lg["n_r2"] == 1 and info_lg["n_tail"] == 1


def test_sufmax_topk_cap_kmax_and_monotonic_display_scores() -> None:
    """Output never exceeds `top_k`, respects `k_max`, and `assign_monotonic_inserted_scores`
    keeps emitted scores non-increasing across multi-slot tail insertions."""
    db_keys = [f"D{i}" for i in range(25)]
    db_n = [30.0 - 0.5 * i for i in range(25)]
    vcands = [_vc(f"V{j}", 35.0 - 0.1 * j, 50.0 - j) for j in range(10)]

    slots, info = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vcands,
        lib_max=0.10, lib_gate=0.80,
        delta_r2=2.0, delta_tail=0.5, k_max=4,
        allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60, top_k=25,
    )
    assert len(slots) == 25
    assert info["n_inserted"] == 4 and info["n_r1"] == 1

    emitted = []
    for rk, (kind, payload) in enumerate(slots, start=1):
        if kind == "db":
            emitted.append({"rank": rk, "source": "index", "score": 30.0 - 0.5 * payload})
        else:
            emitted.append({"rank": rk, "source": MV.MASS_VNP_SOURCE, "score": payload["s_neural_virt"], "spectral": payload["s_neural_virt"]})
    MV.assign_monotonic_inserted_scores(emitted)
    scores = [float(r["score"]) for r in emitted]
    assert all(scores[i] >= scores[i + 1] - 1e-12 for i in range(len(scores) - 1)), scores


def test_w26c_modes_profiles_config_and_zero_bloat(tmp_path: Path) -> None:
    """Verify all 3 W26C opt-in modes and 4 profiles wire cleanly with 0 new OptionSpecs,
    `config.py < 1000` lines, exact diffs vs W24B/W20C parents, and intact legacy modes."""
    cfg_lines = len((ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines())
    assert cfg_lines < 1000, f"pipeline/config.py has {cfg_lines} lines >= 1000"

    choices = CFG.SPEC_BY_KEY["mass_vnp_mode"].choices
    for mode in W26C_MODES:
        assert mode in choices
        assert mode in MV.MASS_VNP_MODES
        _, mcfg = MV.resolve_mode_params(mode)
        assert mcfg["v2"] is True and mcfg["u2"] is True and mcfg["sufmax"] is True
        assert mcfg["delta_r2"] == 2.0 and mcfg["delta_tail"] == 0.5 and mcfg["k_max"] == 25

    t30 = MV.MASS_VNP_MODES["v2_u2_sufmax_cal_r1_t30"]
    assert t30["allow_rank1"] is True and t30["r1_ref"] == "dmax" and t30["tau1"] == 3.0 and t30["r1_lib_gate"] == 0.60
    t20 = MV.MASS_VNP_MODES["v2_u2_sufmax_cal_r1_t20"]
    assert t20["allow_rank1"] is True and t20["r1_ref"] == "dmax" and t20["tau1"] == 2.0 and t20["r1_lib_gate"] == 0.60
    k1 = MV.MASS_VNP_MODES["v2_u2_sufmax_k1"]
    assert k1["allow_rank1"] is False

    # Legacy W24B modes remain untouched
    assert MV.MASS_VNP_MODES["v2_u2_k1_r2r3_t30_k25"].get("sufmax", False) is False
    assert MV.MASS_VNP_MODES["v2_u2_cal_r1_r2r3_t30_k25"].get("sufmax", False) is False

    for pname, ref_name, exp_mode, exp_diff in (
        ("w26c_0506_libguard_mvnp_v2_u2_sufmax_calr1", "w24b_0506_libguard_mvnp_v2_u2_calr1", "v2_u2_sufmax_cal_r1_t30", {"mass_vnp_mode"}),
        ("w26c_0506_libguard_mvnp_v2_u2_sufmax_t20", "w24b_0506_libguard_mvnp_v2_u2_calr1", "v2_u2_sufmax_cal_r1_t20", {"mass_vnp_mode"}),
        ("w26c_0506_libguard_mvnp_v2_u2_sufmax_k1", "w24b_0506_libguard_mvnp_v2_u2", "v2_u2_sufmax_k1", {"mass_vnp_mode"}),
        ("w26c_0501_mvnp_v2_u2_sufmax_calr1", "w20c_0501_mass_vnp_v2_calr1", "v2_u2_sufmax_cal_r1_t30", {"mass_vnp_dir", "mass_vnp_mode"}),
    ):
        assert pname in CFG.available_profiles()
        for km in (False, True):
            p = CFG.PipelineConfig.from_profile(pname, kaggle_mode=km)
            r = CFG.PipelineConfig.from_profile(ref_name, kaggle_mode=km)
            assert p.mass_vnp_mode == exp_mode
            assert Path(str(p.mass_vnp_dir)).name == "w24b_u2_tier01_rxns"
            po, ro = p.to_stage_kwargs(include_defaults=True), r.to_stage_kwargs(include_defaults=True)
            diff = {k for k in set(po) | set(ro) if CFG.value_changed(po.get(k), ro.get(k))}
            assert diff == exp_diff, f"{pname} (km={km}) unexpected diff vs {ref_name}: {diff}"

    # Verify mass_vnp.py stays clean of banned imports
    tree = ast.parse((ROOT / "pipeline" / "isomer_rank" / "mass_vnp.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pipeline.results")
                assert not alias.name.startswith("legacy")
                assert alias.name != "pickle"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("pipeline.results")
            assert not mod.startswith("legacy")
            assert mod != "pickle"

    # Kaggle bundler still reuses shipped w24b assets cleanly
    fake_dir = tmp_path / "w24b_u2_tier01_rxns"
    fake_dir.mkdir()
    for fn in ("clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"):
        (fake_dir / fn).write_bytes(b"x")
    specs = kaggle_upload.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(fake_dir)))
    assert [s.split(":")[-1] for s in specs] == [
        "clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"
    ]


def test_w26c_committed_reports_integrity() -> None:
    """Verify committed W26C Phase-1 10k-rep bootstrap, Phase-2 8k parity, and live smoke reports."""
    p1 = RES_DIR / "phase1_10k_bootstrap_report.json"
    if p1.is_file():
        r = json.loads(p1.read_text(encoding="utf-8"))
        assert r["n_boot"] == 10000
        assert r["casmi_files_read"] == 0 and r["sealed_1_3_rows_read"] == 0 and r["final_slice_t1_overlap"] == 0
        for key in (
            "K1_1param_twoptr_OOF",
            "K1_2param_twoptr_OOF",
            "UNIFIED_2param_OOF_ge2",
            "UNIFIED_3param_OOF_ge2",
            "UNIFIED_3param_OOF_ge3",
            "UNIFIED_3param_OOF_ge5",
            "UNIFIED_frozen_t30_d2_20_dt_05",
            "UNIFIED_frozen_t20_d2_20_dt_05",
            "K1_2param_frozen_d2_20_dt_05_c2b_safe",
        ):
            assert r["finalists_base_0501_w22b"][key]["gates"]["all_core_keep_gates_pass"] is True

    p2 = RES_DIR / "prod_w26c_parity_report.json"
    if p2.is_file():
        ep = json.loads(p2.read_text(encoding="utf-8"))
        assert ep["all_exact_zero_parity_passed"] is True
        assert ep["casmi_files_read"] == 0 and ep["sealed_1_3_rows_read"] == 0 and ep["final_slice_t1_overlap"] == 0
        for mode in W26C_MODES:
            st_oof = ep["placement_parity_regime_blind_oof"][mode]
            assert st_oof["n_probe_obs_checked"] == 8000 and st_oof["n_placement_mismatches"] == 0
            st_frz = ep["placement_parity_frozen_prod"][mode]
            assert st_frz["n_probe_obs_checked"] == 8000 and st_frz["n_placement_mismatches"] == 0

    ls_p = RES_DIR / "live_smoke_pure_rdkit_summary.json"
    if ls_p.is_file():
        ls = json.loads(ls_p.read_text(encoding="utf-8"))
        assert ls["all_checks_passed"] is True
        assert ls["env"]["MASS_SPEC_DISABLE_FAST_CHEM"] == "1"
        assert ls["n_jobs"] <= 5
        assert ls["off_parity"]["all_equal"] is True and ls["off_parity"]["max_abs_diff"] == 0.0
        for tag in ("cand_sufmax_calr1", "cand_sufmax_k1"):
            t = ls["mass_vnp_telemetry"][tag]
            assert t["u2_enabled"] is True and t["sufmax_enabled"] is True
            assert t["n_rxns"] == 109 and t["n_tier2_parents"] == 0 and t["n_mol_errors"] == 0
        assert ls["mass_vnp_telemetry"]["cand_sufmax_k1"]["rank1_locked_verified"] is True
        cs = ls["mass_vnp_telemetry"]["kaggle_commit_selftest"]["commit_selftest"]
        assert cs["triggered"] is True and cs["u2_enabled"] is True and cs["sufmax_enabled"] is True
        assert cs["n_rxns"] == 109 and cs["n_tier2_parents"] == 0 and cs["n_mol_errors"] == 0
        assert cs["output_discarded_unchanged"] is True
