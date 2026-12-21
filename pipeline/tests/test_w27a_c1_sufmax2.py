"""Unit and regression tests for Wave 27A (`w27a-c3-joint-scorer-placer`):
Pure Tier-0 C1 Scale-Preserving Centered Stage-2 Virtual Scorer (`C1_centered_3a_only`)
+ Matched Forward-Model (`t0_gf05`) & Rank-1 Self-Confidence Gap (`gap_p2` / `a_np`) Placement.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import config as CFG
from pipeline.deploy import kaggle_upload
from pipeline.isomer_rank import mass_vnp as MV

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "pipeline" / "results" / "w27a_c3_joint_scorer_placer"

W27A_MODES = (
    "v2_u2_c1_sufmax2_flag",
    "v2_u2_c1_sufmax2_frnt",
    "v2_u2_c1_sufmax2_t275",
    "v2_u2_c1_sufmax2_k1",
)
W27A_PROFILES = (
    "w27a_0506_libguard_mvnp_c1_sufmax2_flag",
    "w27a_0506_libguard_mvnp_c1_sufmax2_frnt",
    "w27a_0506_libguard_mvnp_c1_sufmax2_t275",
    "w27a_0506_libguard_mvnp_c1_sufmax2_k1",
    "w27a_0501_mvnp_c1_sufmax2_frnt",
)


def _vc(
    ck: str,
    vn: float,
    sc: float,
    *,
    g2: float = 0.5,
    fi: float = 0.5,
    nt0: int = 0,
    nt1: int = 0,
    ps: float = 0.0,
    bps: float = 0.0,
) -> dict:
    return {
        "comp_key": ck,
        "smiles": "C",
        "formula_key": 1,
        "s_neural_virt": vn,
        "score_p2": sc,
        "g2_hybrid": g2,
        "fiora_hybrid": fi,
        "n_par_t0": nt0,
        "n_par_t1": nt1,
        "ps_modcos": ps,
        "batch_ps_modcos": bps,
    }


def test_c1_weights_non_negative_scales_and_nan_safety() -> None:
    """All 21 C1 weights are finite and >= 0; `_centered_within_mol` preserves physical scale
    without amplifying flat noise; `score_stage2_c1_centered` is NaN-safe, sentinel-safe,
    permutation-invariant, and monotone in positive spectral evidence."""
    assert len(MV.V2_U2_C1_STAGE2_SCALES) == 12
    assert len(MV.V2_U2_C1_STAGE2_WEIGHTS) == 21
    assert all(math.isfinite(s) and s > 0.0 for s in MV.V2_U2_C1_STAGE2_SCALES)
    assert all(math.isfinite(w) and w >= 0.0 for w in MV.V2_U2_C1_STAGE2_WEIGHTS)

    # Scale-preserving centering suppresses tiny flat-channel noise (unlike z-score which amplifies to +-1)
    flat = np.array([0.50000, 0.50001, 0.49999, float("nan"), 0.80], dtype=np.float64)
    mids = np.array([0, 0, 0, 0, 1], dtype=np.int64)
    c_flat = MV._centered_within_mol(flat, mids, scale=0.10)
    assert np.all(np.isfinite(c_flat))
    assert abs(c_flat[1]) == pytest.approx(1e-4, abs=1e-9)
    assert c_flat[3] == 0.0  # NaN -> 0.0
    assert c_flat[4] == 0.0  # single finite candidate in mol 1 -> 0.0

    # Full C1 scorer: NaN safety, sentinel logodds handling (-10 -> 0), lo_2step clipping, row-order invariance
    n = 4
    kwargs = dict(
        s_neural=np.array([25.0, 22.0, 22.0, 20.0]),
        rk_mean=np.array([0.85, 0.70, float("nan"), 0.60]),
        g2_ent=np.array([0.80, 0.55, 0.50, 0.40]),
        g2_cos=np.array([0.75, 0.50, 0.45, 0.35]),
        fiora_ent=np.array([0.78, 0.52, float("nan"), 0.42]),
        fiora_cos=np.array([0.72, 0.48, float("nan"), 0.38]),
        fl1=np.array([0.70, 0.62, 0.60, 0.55]),
        fl2=np.array([0.76, 0.64, 0.61, 0.54]),
        w13_h2=np.array([0.68, 0.60, 0.58, 0.52]),
        w13_h1=np.array([-10.0, -30.0, -35.0, -45.0]),
        ana=np.array([1.2, 0.4, float("nan"), -0.2]),
        mass_err_ppm=np.array([0.2, 1.5, float("nan"), -4.0]),
        ps_modcos=np.array([0.82, 0.60, 0.40, 0.10]),
        batch_ps_modcos=np.array([0.75, 0.50, 0.0, 0.0]),
        best_logodds=np.array([2.5, -10.0, 0.5, -10.0]),  # -10 sentinel must map to 0.0!
        n_par_t0=np.array([3.0, 1.0, 0.0, 0.0]),
        n_par_t1=np.array([2.0, 0.0, 1.0, 0.0]),
        n_par_e1=np.array([1.0, 0.0, 0.0, 0.0]),
        lo_2step=np.array([12.0, -10.0, -8.0, 0.0]),  # >6 clips to 6, -10 -> 0, -8 clips to -4
        n_par_e3=np.array([2.0, 0.0, 1.0, 0.0]),
        mol_ids=np.array([7, 7, 7, 7], dtype=np.int64),
    )
    sc = MV.score_stage2_c1_centered(**kwargs)
    assert sc.shape == (n,) and np.all(np.isfinite(sc))
    assert sc[0] > sc[1] > sc[3]

    # Row-order permutation invariance
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    sc_perm = MV.score_stage2_c1_centered(**{k: v[perm] for k, v in kwargs.items()})
    assert np.allclose(sc_perm, sc[perm], atol=1e-12)

    # Monotonicity: raising g2_ent or fiora_ent on row 1 strictly increases its C1 score
    kw_up = {k: v.copy() for k, v in kwargs.items()}
    kw_up["g2_ent"][1] += 0.15
    sc_up = MV.score_stage2_c1_centered(**kw_up)
    assert sc_up[1] > sc[1]


def test_sufmax2_matched_t0_gf05_and_deep_reach_nan_protection() -> None:
    """`t0_gf05` applies identical `+0.5*(g2/0.10) + 0.5*(fiora/0.10)` reinforcement to both DB
    and virtual anchors inside `_compute_suffix_max_guarded`, while strictly keeping `NaN` DB slots protected."""
    # _combine_matched_neural preserves NaN base (deep_reach novel slot!) even with huge g2/fiora
    assert math.isnan(MV._combine_matched_neural(float("nan"), 0.99, 0.99, 0.5, 0.5))
    # Graceful skip of missing forward channel
    assert MV._combine_matched_neural(20.0, 0.60, float("nan"), 0.5, 0.5) == pytest.approx(23.0)
    assert MV._combine_matched_neural(20.0, 0.60, 0.50, 0.5, 0.5) == pytest.approx(25.5)

    # DB has D0(cv2=26, g2=0.40, fi=0.40 -> t0_gf05=30.0), D1(cv2=24, g2=0.30, fi=0.30 -> 27.0),
    # DR_NOVEL(cv2=NaN, g2=0.90, fi=0.90 -> MUST stay NaN!), D3(cv2=20, g2=0.30, fi=0.30 -> 23.0)
    db_keys = ["D0", "D1", "DR_NOVEL", "D3"]
    db_n = [26.0, 24.0, float("nan"), 20.0]
    db_g2 = [0.40, 0.30, 0.90, 0.30]
    db_fi = [0.40, 0.30, 0.90, 0.30]

    # V0 has cv2=26.5 (only +0.5 above D0 -> fails cv2 tau1=3.0!),
    # BUT strong g2=0.80 & fi=0.80 -> t0_gf05 = 26.5 + 4.0 + 4.0 = 34.5 (+4.5 above dmax=30.0 -> clears tau1=3.0!).
    # V1 has cv2=21.0, g2=0.60, fi=0.60 -> t0_gf05 = 27.0: fails D1(27.0+2.0), skips NaN DR_NOVEL, beats D3(23.0+0.5)!
    vcands = [_vc("V0", 26.5, 10.0, g2=0.80, fi=0.80), _vc("V1", 21.0, 8.0, g2=0.60, fi=0.60)]

    # Under pure cv2 (W26C): V0 fails Rank 1 (26.5 - 26.0 = 0.5 < 3.0)
    slots_cv2, info_cv2 = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vcands,
        lib_max=0.10, lib_gate=0.80,
        allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        delta_r2=2.0, delta_tail=0.5, k_max=25,
    )
    assert info_cv2["n_r1"] == 0 and slots_cv2[0] == ("db", 0)

    # Under matched t0_gf05 (W27A): V0 cleanly rescues Rank 1 AND V1 never jumps NaN DR_NOVEL!
    slots_gf, info_gf = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vcands,
        lib_max=0.10, lib_gate=0.80,
        allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        delta_r2=2.0, delta_tail=0.5, k_max=25,
        db_top_g2=db_g2, db_top_fiora=db_fi,
        matched_g2_weight=0.5, matched_fiora_weight=0.5,
    )
    out_gf = [db_keys[p] if k == "db" else p["comp_key"] for k, p in slots_gf]
    assert out_gf == ["V0", "D0", "D1", "DR_NOVEL", "V1", "D3"]
    assert info_gf["n_r1"] == 1 and info_gf["n_tail"] == 1

    # Symmetry check: if DB D0 ALSO has g2=0.80, fi=0.80 (dmax=34.0), V0 (34.5) margin is only +0.5 < 3.0 -> blocked!
    slots_sym, info_sym = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vcands,
        lib_max=0.10, lib_gate=0.80,
        allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        delta_r2=2.0, delta_tail=0.5, k_max=25,
        db_top_g2=[0.80, 0.30, 0.90, 0.30], db_top_fiora=[0.80, 0.30, 0.90, 0.30],
        matched_g2_weight=0.5, matched_fiora_weight=0.5,
    )
    assert info_sym["n_r1"] == 0 and slots_sym[0] == ("db", 0)


def test_sufmax2_r1_gap_p2_npar_gating_and_hard_keep1_lock() -> None:
    """`r1_gap_weight` and `r1_npar_weight` apply strictly to Rank-1 gating (respecting `r1_gap_cap`
    and `r1_lib_gate`), while `allow_rank1=False` enforces unconditional hard KEEP1 lock."""
    db_keys = ["D0", "D1", "D2"]
    db_n = [25.0, 22.0, 18.0]
    # V0 margin over dmax is +2.2 (fails tau1=3.0 alone; needs >= +0.8 bonus)
    # Case A: large self-confidence gap (10.0 - 6.0 = 4.0 -> 0.3*4.0 = +1.2 -> 2.2+1.2=3.4 >= 3.0 -> R1 fires!)
    vc_hi_gap = [_vc("V0", 27.2, 10.0, nt0=0, nt1=0), _vc("V1", 20.0, 6.0)]
    slots_a, info_a = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vc_hi_gap,
        lib_max=0.20, lib_gate=0.80, allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        r1_gap_weight=0.3, r1_npar_weight=0.0,
    )
    assert info_a["n_r1"] == 1 and slots_a[0][0] == "vnp" and info_a["r1_gap_p2"] == pytest.approx(4.0)

    # Case B: small gap (0.5 -> +0.15) -> blocked without npar bonus, rescued with a_np=0.5 & n_par_t0=4 (+0.805)
    vc_lo_gap = [_vc("V0", 27.2, 10.0, nt0=4, nt1=0), _vc("V1", 20.0, 9.5)]
    _, info_b0 = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vc_lo_gap,
        lib_max=0.20, lib_gate=0.80, allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        r1_gap_weight=0.3, r1_npar_weight=0.0,
    )
    assert info_b0["n_r1"] == 0
    _, info_b1 = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vc_lo_gap,
        lib_max=0.20, lib_gate=0.80, allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        r1_gap_weight=0.3, r1_npar_weight=0.5,
    )
    assert info_b1["n_r1"] == 1

    # Case C: gap cap (8.0) prevents unbounded bonus (gap=100 -> capped at 8.0 -> 0.3*8.0=2.4; 0.5+2.4=2.9 < 3.0)
    vc_huge_gap = [_vc("V0", 25.5, 110.0), _vc("V1", 20.0, 10.0)]
    _, info_cap = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vc_huge_gap,
        lib_max=0.20, lib_gate=0.80, allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        r1_gap_weight=0.3, r1_gap_cap=8.0,
    )
    assert info_cap["n_r1"] == 0

    # Case D: single virtual candidate -> gap_sc == 0.0 (no IndexError, no free gap bonus)
    _, info_one = MV.place_mass_vnp_sufmax(
        db_keys, db_n, [_vc("V0", 27.2, 50.0)],
        lib_max=0.20, lib_gate=0.80, allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        r1_gap_weight=0.3,
    )
    assert info_one["n_r1"] == 0 and info_one["r1_gap_p2"] == 0.0

    # Case E: r1_lib_gate=0.60 still hard-blocks Rank 1 even with huge gap + npar
    _, info_lg = MV.place_mass_vnp_sufmax(
        db_keys, db_n, vc_hi_gap,
        lib_max=0.65, lib_gate=0.80, allow_rank1=True, r1_ref="dmax", tau1=3.0, r1_lib_gate=0.60,
        r1_gap_weight=0.3, r1_npar_weight=0.5,
    )
    assert info_lg["n_r1"] == 0

    # Case F: allow_rank1=False (KEEP1) hard-locks Rank 1 even with +50 margin
    slots_k1, info_k1 = MV.place_mass_vnp_sufmax(
        db_keys, db_n, [_vc("V0", 80.0, 100.0, g2=0.95, fi=0.95, nt0=10)],
        lib_max=0.05, lib_gate=0.80, allow_rank1=False,
        db_top_g2=[0.2, 0.2, 0.2], db_top_fiora=[0.2, 0.2, 0.2],
        matched_g2_weight=0.5, matched_fiora_weight=0.5,
    )
    assert slots_k1[0] == ("db", 0) and info_k1["n_r1"] == 0 and info_k1["n_r2"] == 1


def test_glacier_score_virtuals_return_components_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_glacier_score_virtuals(..., return_components=True)` returns `(g2_hybrid, g2_cos, g2_ent)`
    with `g2_hybrid` bit-exact identical to legacy `return_components=False`."""
    monkeypatch.setattr(MV.simulated, "comparable", lambda mz, it, pmz, ad: (pmz, mz, it))
    monkeypatch.setattr(MV.simulated, "resolve_energy_plan", lambda ce, null_policy, merge_mode: ((35.0, 1.0),))
    monkeypatch.setattr(
        MV.simulated,
        "simulate_missing_multi",
        lambda jobs, ckpt, *a, **kw: ({("[M+H]+", 35.0, "timsTOF"): {"C": (np.array([100.0]), np.array([1.0])), "CC": (np.array([110.0]), np.array([1.0]))}},),
    )
    monkeypatch.setattr(MV.simulated, "cosine", lambda cut, mmz, mw, smz, sit: 0.60 if smz[0] == 100.0 else 0.30)
    monkeypatch.setattr(MV.simulated, "entropy_similarity", lambda cut, mmz, mw, smz, sit: 0.80 if smz[0] == 100.0 else 0.50)

    spec_rk = {
        "mol": np.array([0], dtype=np.int64),
        "adduct": ["[M+H]+"],
        "precursor_mz": np.array([200.0]),
        "off": np.array([0, 1], dtype=np.int64),
        "mz": np.array([100.0]),
        "it": np.array([1.0]),
        "energies": [35.0],
    }
    vrows = [{"mol_idx": 0, "smiles": "C"}, {"mol_idx": 0, "smiles": "CC"}]
    opts = {"glacier_pos_checkpoint": "dummy_pos.pt", "glacier_metric": "hybrid", "glacier_entropy_weight": 0.5}

    legacy = MV._glacier_score_virtuals(
        virt_rows=vrows, spec_rk=spec_rk, opts=opts, eff_neg_null_energy="35ev",
        model_cache={}, threads=1, processes=1,
    )
    hyb, cos, ent = MV._glacier_score_virtuals(
        virt_rows=vrows, spec_rk=spec_rk, opts=opts, eff_neg_null_energy="35ev",
        model_cache={}, threads=1, processes=1, return_components=True,
    )
    assert isinstance(legacy, np.ndarray)
    assert np.array_equal(legacy, hyb)
    assert np.allclose(cos, [0.60, 0.30])
    assert np.allclose(ent, [0.80, 0.50])
    assert np.allclose(hyb, [0.70, 0.40])


def test_w27a_modes_profiles_config_and_zero_bloat(tmp_path: Path) -> None:
    """Verify all 4 W27A opt-in modes and 5 profiles wire cleanly with 0 new OptionSpecs,
    `config.py < 1000` lines, exact diffs vs W26C parents, intact legacy modes, and zero banned imports."""
    cfg_lines = len((ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines())
    assert cfg_lines < 1000, f"pipeline/config.py has {cfg_lines} lines >= 1000"

    choices = CFG.SPEC_BY_KEY["mass_vnp_mode"].choices
    for mode in W27A_MODES:
        assert mode in choices
        assert mode in MV.MASS_VNP_MODES
        _, mcfg = MV.resolve_mode_params(mode)
        assert mcfg["v2"] is True and mcfg["u2"] is True and mcfg["c1_scorer"] is True and mcfg["sufmax"] is True
        assert mcfg["matched_g2_weight"] == 0.5 and mcfg["matched_fiora_weight"] == 0.5
        assert mcfg["delta_r2"] == 2.0 and mcfg["delta_tail"] == 0.5 and mcfg["k_max"] == 25

    assert MV.MASS_VNP_MODES["v2_u2_c1_sufmax2_flag"]["tau1"] == 3.0
    assert MV.MASS_VNP_MODES["v2_u2_c1_sufmax2_flag"]["r1_gap_weight"] == 0.3
    assert MV.MASS_VNP_MODES["v2_u2_c1_sufmax2_flag"]["r1_npar_weight"] == 0.0
    assert MV.MASS_VNP_MODES["v2_u2_c1_sufmax2_frnt"]["tau1"] == 3.0
    assert MV.MASS_VNP_MODES["v2_u2_c1_sufmax2_frnt"]["r1_npar_weight"] == 0.5
    assert MV.MASS_VNP_MODES["v2_u2_c1_sufmax2_t275"]["tau1"] == 2.75
    assert MV.MASS_VNP_MODES["v2_u2_c1_sufmax2_t275"]["r1_npar_weight"] == 0.5
    assert MV.MASS_VNP_MODES["v2_u2_c1_sufmax2_k1"]["allow_rank1"] is False

    # Legacy W26C & W24B modes remain completely untouched
    for leg in ("v2_u2_sufmax_cal_r1_t30", "v2_u2_sufmax_cal_r1_t20", "v2_u2_sufmax_k1"):
        assert MV.MASS_VNP_MODES[leg].get("c1_scorer", False) is False
        assert MV.MASS_VNP_MODES[leg].get("matched_g2_weight", 0.0) == 0.0
        assert MV.MASS_VNP_MODES[leg].get("r1_gap_weight", 0.0) == 0.0

    for pname, ref_name, exp_mode in (
        ("w27a_0506_libguard_mvnp_c1_sufmax2_flag", "w26c_0506_libguard_mvnp_v2_u2_sufmax_t20", "v2_u2_c1_sufmax2_flag"),
        ("w27a_0506_libguard_mvnp_c1_sufmax2_frnt", "w26c_0506_libguard_mvnp_v2_u2_sufmax_t20", "v2_u2_c1_sufmax2_frnt"),
        ("w27a_0506_libguard_mvnp_c1_sufmax2_t275", "w26c_0506_libguard_mvnp_v2_u2_sufmax_t20", "v2_u2_c1_sufmax2_t275"),
        ("w27a_0506_libguard_mvnp_c1_sufmax2_k1", "w26c_0506_libguard_mvnp_v2_u2_sufmax_k1", "v2_u2_c1_sufmax2_k1"),
        ("w27a_0501_mvnp_c1_sufmax2_frnt", "w26c_0501_mvnp_v2_u2_sufmax_calr1", "v2_u2_c1_sufmax2_frnt"),
    ):
        assert pname in CFG.available_profiles()
        for km in (False, True):
            p = CFG.PipelineConfig.from_profile(pname, kaggle_mode=km)
            r = CFG.PipelineConfig.from_profile(ref_name, kaggle_mode=km)
            assert p.mass_vnp_mode == exp_mode
            assert Path(str(p.mass_vnp_dir)).name == "w24b_u2_tier01_rxns"
            po, ro = p.to_stage_kwargs(include_defaults=True), r.to_stage_kwargs(include_defaults=True)
            diff = {k for k in set(po) | set(ro) if CFG.value_changed(po.get(k), ro.get(k))}
            assert diff == {"mass_vnp_mode"}, f"{pname} (km={km}) unexpected diff vs {ref_name}: {diff}"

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

    # Kaggle bundler reuses shipped w24b assets cleanly (0 MB new assets)
    fake_dir = tmp_path / "w24b_u2_tier01_rxns"
    fake_dir.mkdir()
    for fn in ("clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"):
        (fake_dir / fn).write_bytes(b"x")
    specs = kaggle_upload.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(fake_dir)))
    assert [s.split(":")[-1] for s in specs] == [
        "clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"
    ]


def test_w27a_committed_reports_integrity() -> None:
    """Verify committed W27A Phase-1 10k-rep bootstrap, Phase-2 8k parity, and live smoke reports."""
    p1 = RES_DIR / "phase1_10k_bootstrap_report.json"
    if p1.is_file():
        r = json.loads(p1.read_text(encoding="utf-8"))
        assert r["n_boot"] == 10000
        assert r["casmi_files_read"] == 0 and r["sealed_1_3_read"] == 0 and r["gpu_cu_spent"] == 0.0
        for key in (
            "ArmC_T0_OOF_unbuf",
            "ArmC_T0_Flag_gf05_g03_t30_OOF",
            "ArmC_T0_Frnt_gf05_g03_n05_t30_OOF",
            "ArmC_T0_Frnt_gf05_g03_n05_t275_OOF",
            "ArmC_T0_Flag_gf05_g03_t30_PROD",
            "ArmC_T0_Frnt_gf05_g03_n05_t30_PROD",
            "ArmC_T0_Frnt_gf05_g03_n05_t275_PROD",
        ):
            assert r["base_0501_w22b_audit"][key]["all_gates_pass"] is True

    p2 = RES_DIR / "prod_w27a_parity_report.json"
    if p2.is_file():
        ep = json.loads(p2.read_text(encoding="utf-8"))
        assert ep["all_exact_zero_parity_passed"] is True
        assert ep["casmi_files_read"] == 0 and ep["sealed_1_3_rows_read"] == 0 and ep["final_slice_t1_overlap"] == 0
        for mode in W27A_MODES:
            st_oof = ep["placement_parity_regime_blind_oof"][mode]
            assert st_oof["n_probe_obs_checked"] == 8000 and st_oof["n_placement_mismatches"] == 0
            assert st_oof["n_np3a_mismatches"] == 0 and st_oof["n_np3b_mismatches"] == 0
            st_prd = ep["placement_parity_frozen_prod"][mode]
            assert st_prd["n_probe_obs_checked"] == 8000 and st_prd["n_placement_mismatches"] == 0
            assert st_prd["n_np3a_mismatches"] == 0 and st_prd["n_np3b_mismatches"] == 0

    ls_p = RES_DIR / "live_smoke_pure_rdkit_summary.json"
    if ls_p.is_file():
        ls = json.loads(ls_p.read_text(encoding="utf-8"))
        assert ls["all_checks_passed"] is True
        assert ls["env"]["MASS_SPEC_DISABLE_FAST_CHEM"] == "1"
        assert ls["n_jobs"] <= 5
        assert ls["off_parity"]["all_equal"] is True and ls["off_parity"]["max_abs_diff"] == 0.0
        for tag in ("cand_c1_sufmax2_frnt", "cand_c1_sufmax2_k1"):
            t = ls["mass_vnp_telemetry"][tag]
            assert t["u2_enabled"] is True and t["c1_scorer_enabled"] is True and t["sufmax_enabled"] is True
            assert t["matched_g2_weight"] == 0.5 and t["matched_fiora_weight"] == 0.5
            assert t["n_rxns"] == 109 and t["n_tier2_parents"] == 0 and t["n_mol_errors"] == 0
            ch = t["c1_channel_health"]
            assert ch["n_s2"] > 0 and ch["g2_cos_finite"] > 0 and ch["g2_ent_finite"] > 0
            assert ch["fiora_entropy_finite"] > 0 and ch["fiora_cosine_finite"] > 0
            assert ch["score_p2_finite"] == ch["n_s2"]
            assert ch["db_g2_finite_slots"] > 0 and ch["db_fiora_finite_slots"] > 0
            assert ch["r1_gap_p2_finite_mols"] > 0
        assert ls["mass_vnp_telemetry"]["cand_c1_sufmax2_k1"]["rank1_locked_verified"] is True
        cs = ls["mass_vnp_telemetry"]["kaggle_commit_selftest"]["commit_selftest"]
        assert cs["triggered"] is True and cs["u2_enabled"] is True and cs["c1_scorer_enabled"] is True and cs["sufmax_enabled"] is True
        assert cs["n_rxns"] == 109 and cs["n_tier2_parents"] == 0 and cs["n_mol_errors"] == 0
        assert cs["output_discarded_unchanged"] is True
        assert all(cs["reused_models"].values()), cs["reused_models"]
