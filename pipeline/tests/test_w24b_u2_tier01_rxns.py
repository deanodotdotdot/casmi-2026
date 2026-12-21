"""Unit tests for Wave 24B (`w24b-u2-tier01-rxns`): U2 (+42 unsupervised NP reactions)
on W20C Tier-0/1 clean parents ONLY (ZERO Tier-2 parents) with exact literal production parity.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import config as CFG
from pipeline.deploy import kaggle_upload
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as P2B
from pipeline.results.w24b_u2_tier01_rxns import phase2_colab_score_delta as P2S
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as P2E

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "pipeline" / "results" / "w24b_u2_tier01_rxns"


def _make_tiny_asset_dir(tmp_path: Path, *, with_u2: bool = True, include_tier2: bool = False) -> Path:
    d = tmp_path / ("assets_u2" if with_u2 else "assets_v2")
    d.mkdir(parents=True, exist_ok=True)

    # Phenol (C6H6O, tier 0), aniline (C6H7N, tier 1), and optional benzoic acid (C7H6O2, tier 2)
    rows = [
        ("ISWSIDIOOBJBQZ", "ISWSIDIOOBJBQZ", "Oc1ccccc1", 0),
        ("PAYRUJLWNCNPSJ", "PAYRUJLWNCNPSJ", "Nc1ccccc1", 1),
    ]
    if include_tier2:
        rows.append(("WPYMKLBDIGXBTP", "WPYMKLBDIGXBTP", "O=C(O)c1ccccc1", 2))

    recs = []
    for ck, ik, smi, tier in rows:
        m = VNG._prepare_parent_mol(smi)
        assert m is not None
        cnt = VNG._mol_neutral_counts(m)
        assert cnt is not None
        fk = int(rules.pack_keys(cnt[None, :])[0])
        mass = float(rules.mass_of(cnt[None, :])[0])
        recs.append({
            "comp_key": ck,
            "ik14": ik,
            "smiles": smi,
            "formula_key": np.uint64(fk),
            "exact_mass": np.float64(mass),
            "in_coconut": bool(tier == 0),
            "in_lib": False,
            "parent_tier": np.uint8(tier),
        })
    df = pd.DataFrame(recs).sort_values("exact_mass").reset_index(drop=True)
    df["formula_key"] = df["formula_key"].astype(np.uint64)
    df["parent_tier"] = df["parent_tier"].astype(np.uint8)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), d / "clean_parents.parquet")

    np.savez(
        d / "lib_consensus.npz",
        comp_keys=np.array([], dtype="S14"),
        key_offsets=np.array([0], dtype=np.int64),
        entry_adduct_id=np.array([], dtype=np.int8),
        entry_prec_mz=np.array([], dtype=np.float32),
        peak_offsets=np.array([0], dtype=np.int64),
        peak_mz=np.array([], dtype=np.float32),
        peak_it=np.array([], dtype=np.float32),
    )

    lo_obj: dict = {"logodds": {r.name: 0.5 for r in MV.RXNS}}
    if with_u2:
        lo_obj["u2_reactions"] = {
            "bromination_arom": {
                "smirks": "[c;H1:1]>>[c:1]Br",
                "delta": list(VNG._delta(H=-1, Br=1)),
                "category": "halogen_ext",
                "max_products_per_parent": 6,
                "log_odds": -2.220478,
            },
            "o_benzoylation": {
                "smirks": "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)c1ccccc1",
                "delta": list(VNG._delta(C=7, H=4, O=1)),
                "category": "phenolic_acylation",
                "max_products_per_parent": 8,
                "log_odds": -3.129981,
            },
        }
    (d / "rxn_logodds.json").write_text(json.dumps(lo_obj, indent=2), encoding="utf-8")
    return d


def test_mass_vnp_use_u2_fail_closed_and_tier01_only(tmp_path: Path) -> None:
    """`use_u2=True` must fail closed on v2 assets, run 67+U2 reactions on Tier-0/1,
    strictly ignore any Tier-2 parents, track `any_vng67`, and leave `use_u2=False` bit-exact."""
    v2_dir = _make_tiny_asset_dir(tmp_path, with_u2=False)
    v2_assets = MV.load_mass_vnp_assets(v2_dir)
    assert v2_assets["has_u2_reactions"] is False
    assert v2_assets["n_u2_rxns"] == 0
    with pytest.raises(ValueError, match="use_u2=True"):
        MV._enumerate_v2_e2_and_e3_screen_one_mol(0, 172.0, [], False, frozenset(), v2_assets, use_u2=True)

    u2_dir = _make_tiny_asset_dir(tmp_path, with_u2=True, include_tier2=True)
    u2_assets = MV.load_mass_vnp_assets(u2_dir)
    assert u2_assets["has_u2_reactions"] is True
    assert u2_assets["n_u2_rxns"] == 2
    assert len(u2_assets["u2_rxns"]) == 69
    assert u2_assets["n_tier2_parents"] == 1

    # Query mass = bromophenol (phenol + Br - H) -> reached ONLY by U2 reaction `bromination_arom` on Tier-0!
    m_br = VNG._prepare_parent_mol("Oc1ccc(Br)cc1")
    assert m_br is not None
    mq_br = float(rules.mass_of(VNG._mol_neutral_counts(m_br)[None, :])[0])

    # Under use_u2=False, bromination_arom does NOT run!
    rows_v2, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(0, mq_br, [], False, frozenset(), u2_assets, use_u2=False)
    assert len(rows_v2) == 0

    # Under use_u2=True, bromination_arom fires on Tier-0 phenol with `any_vng67 == False`!
    rows_u2, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(0, mq_br, [], False, frozenset(), u2_assets, use_u2=True)
    assert len(rows_u2) >= 1
    assert all(r["n_par_t0"] == 1 and r["n_par_t1"] == 0 and r["any_vng67"] is False for r in rows_u2)

    # Query mass = bromobenzoic acid (benzoic acid [Tier-2!] + Br - H) -> MUST emit 0 products (Tier-2 ignored!)
    m_br_ba = VNG._prepare_parent_mol("O=C(O)c1ccc(Br)cc1")
    assert m_br_ba is not None
    mq_br_ba = float(rules.mass_of(VNG._mol_neutral_counts(m_br_ba)[None, :])[0])
    rows_t2, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(0, mq_br_ba, [], False, frozenset(), u2_assets, use_u2=True)
    assert len(rows_t2) == 0, "Tier-2 parent leaked into use_u2=True enumeration!"

    # Opus Note A: under use_u2=False (shipped v2), a synthetic Tier-2 parent row (benzoic acid + CH2 -> methyl
    # benzoate via VNG67 methylation) stays 100% bit-exact untouched (not skipped), while use_u2=True skips Tier-2!
    m_meba = VNG._prepare_parent_mol("COC(=O)c1ccccc1")
    assert m_meba is not None
    mq_meba = float(rules.mass_of(VNG._mol_neutral_counts(m_meba)[None, :])[0])
    rows_v2_t2, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(0, mq_meba, [], False, frozenset(), u2_assets, use_u2=False)
    by_s_v2 = {r["smiles"]: r for r in rows_v2_t2}
    assert "COC(=O)c1ccccc1" in by_s_v2 and by_s_v2["COC(=O)c1ccccc1"]["n_par_t1"] == 1, (
        "use_u2=False must preserve shipped v2 bit-exact behavior even on synthetic Tier-2 tables"
    )
    rows_u2_t2, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(0, mq_meba, [], False, frozenset(), u2_assets, use_u2=True)
    by_s_u2 = {r["smiles"]: r for r in rows_u2_t2}
    assert "COC(=O)c1ccccc1" not in by_s_u2, "use_u2=True must strictly ignore Tier-2 parents"


def test_merge_v2_chunk_candidates_preserves_any_vng67() -> None:
    e2_rows = [
        {"mol_idx": 0, "smiles": "S_U2_ONLY", "formula_key": 1, "mass_err_ppm": 0.0, "n_par_t0": 1, "n_par_t1": 0, "ps_modcos": 0.2, "best_logodds": -2.0, "any_vng67": False},
        {"mol_idx": 0, "smiles": "S_U2_AND_E1", "formula_key": 1, "mass_err_ppm": 0.0, "n_par_t0": 1, "n_par_t1": 0, "ps_modcos": 0.2, "best_logodds": -2.0, "any_vng67": False},
        {"mol_idx": 0, "smiles": "S_U2_AND_E3", "formula_key": 1, "mass_err_ppm": 0.0, "n_par_t0": 1, "n_par_t1": 0, "ps_modcos": 0.2, "best_logodds": -2.0, "any_vng67": False},
        {"mol_idx": 0, "smiles": "S_VNG67", "formula_key": 1, "mass_err_ppm": 0.0, "n_par_t0": 0, "n_par_t1": 1, "ps_modcos": 0.0, "best_logodds": 1.0, "any_vng67": True},
    ]
    e1_map = {
        "S_U2_AND_E1": {"formula_key": 1, "mass_err_ppm": 0.0, "n_par_e1": 1, "batch_ps_modcos": 0.5, "best_lo_e1": 0.8},
        "S_E1_ONLY": {"formula_key": 1, "mass_err_ppm": 0.0, "n_par_e1": 1, "batch_ps_modcos": 0.4, "best_lo_e1": 0.5},
    }
    e3_map = {
        "S_U2_AND_E3": {"formula_key": 1, "mass_err_ppm": 0.0, "n_par_e3": 1, "ps_2step": 0.6, "lo_2step": 2.0},
        "S_E3_ONLY": {"formula_key": 1, "mass_err_ppm": 0.0, "n_par_e3": 1, "ps_2step": 0.6, "lo_2step": 2.0},
    }
    merged, n_e1, n_e3 = MV._merge_v2_chunk_candidates([0], {0: e2_rows}, {0: e1_map}, {0: e3_map})
    assert n_e1 == 2 and n_e3 == 2
    by_s = {r["smiles"]: r for r in merged}
    assert by_s["S_U2_ONLY"]["any_vng67"] is False
    assert by_s["S_U2_AND_E1"]["any_vng67"] is True
    assert by_s["S_U2_AND_E3"]["any_vng67"] is False
    assert by_s["S_VNG67"]["any_vng67"] is True
    assert by_s["S_E1_ONLY"]["any_vng67"] is True
    assert by_s["S_E3_ONLY"]["any_vng67"] is False


def test_strict_anacross_cache_keying_zero_3a_to_3b_leak() -> None:
    """`classify_cache_reuse` must NEVER treat cached `anacross_3a` as valid for `in_3b`."""
    base_pw = {c: 0.5 for c in P2B.POINTWISE_COLS}
    w19a = pd.DataFrame([
        {"dataset": "ds", "molecule_id": "m1", "smiles": "CCO", "in_3a": True, "in_3b": False, "anacross_3a": 1.2, "anacross_3b": np.nan, **base_pw},
    ])
    w20c = pd.DataFrame(columns=w19a.columns)
    w23b = pd.DataFrame([
        {"dataset": "ds", "molecule_id": "m1", "smiles": "CCC", "in_3a": True, "in_3b": True, "anacross_3a": 0.9, "anacross_3b": 0.4, **base_pw},
    ])
    full_pairs = pd.DataFrame([
        {"dataset": "ds", "molecule_id": "m1", "smiles": "CCO", "in_3a": True, "in_3b": True},
        {"dataset": "ds", "molecule_id": "m1", "smiles": "CCC", "in_3a": True, "in_3b": True},
        {"dataset": "ds", "molecule_id": "m1", "smiles": "CCN", "in_3a": True, "in_3b": False},
    ])
    out, stats = P2B.classify_cache_reuse(full_pairs, w19a, w20c, w23b)
    r_cco = out[out["smiles"] == "CCO"].iloc[0]
    assert r_cco["pw_cache_source"] == "w19a"
    assert bool(r_cco["has_cached_anacross_3a"]) is True
    assert bool(r_cco["has_cached_anacross_3b"]) is False
    assert bool(r_cco["anacross_3b_only_backfill"]) is True
    r_ccc = out[out["smiles"] == "CCC"].iloc[0]
    assert r_ccc["pw_cache_source"] == "w23b"
    assert bool(r_ccc["has_cached_anacross_3b"]) is True
    r_ccn = out[out["smiles"] == "CCN"].iloc[0]
    assert r_ccn["pw_cache_source"] == "none"
    assert stats["anacross_3b_strict_keyed"]["n_3a_copied_into_3b"] == 0
    assert stats["anacross_3b_strict_keyed"]["zero_3a_into_3b_copy"] is True


def test_phase3_profiles_config_weights_and_kaggle_bundle(tmp_path: Path) -> None:
    """Verify both W24B opt-in modes & profiles pass config/Kaggle validation with zero bloat."""
    choices = CFG.SPEC_BY_KEY["mass_vnp_mode"].choices
    for mode in ("v2_u2_k1_r2r3_t30_k25", "v2_u2_cal_r1_r2r3_t30_k25"):
        assert mode in choices
        assert mode in MV.MASS_VNP_MODES
        _, mcfg = MV.resolve_mode_params(mode)
        assert mcfg["v2"] is True and mcfg["u2"] is True

    assert len(MV.V2_U2_STAGE1_WEIGHTS) == 14 and all(w >= 0.0 for w in MV.V2_U2_STAGE1_WEIGHTS)
    assert len(MV.V2_U2_STAGE2_WEIGHTS) == 16 and all(w >= 0.0 for w in MV.V2_U2_STAGE2_WEIGHTS)
    assert MV.MASS_VNP_MODES["v2_u2_k1_r2r3_t30_k25"]["allow_rank1"] is False
    c1 = MV.MASS_VNP_MODES["v2_u2_cal_r1_r2r3_t30_k25"]
    assert c1["allow_rank1"] is True and c1["tau1"] == 9.0 and c1["r1_lib_gate"] == 0.60 and c1["ps1_min"] == 0.0

    for pname, base_name, exp_mode in (
        ("w24b_0506_libguard_mvnp_v2_u2", "w22b_0506_libguard_mvnp_v2", "v2_u2_k1_r2r3_t30_k25"),
        ("w24b_0506_libguard_mvnp_v2_u2_calr1", "w22b_0506_libguard_mvnp_v2_calr1", "v2_u2_cal_r1_r2r3_t30_k25"),
    ):
        assert pname in CFG.available_profiles()
        for km in (False, True):
            p = CFG.PipelineConfig.from_profile(pname, kaggle_mode=km)
            b = CFG.PipelineConfig.from_profile(base_name, kaggle_mode=km)
            assert p.mass_vnp_mode == exp_mode
            assert Path(str(p.mass_vnp_dir)).name == "w24b_u2_tier01_rxns"
            po, bo = p.to_stage_kwargs(include_defaults=True), b.to_stage_kwargs(include_defaults=True)
            diff = {k for k in set(po) | set(bo) if CFG.value_changed(po.get(k), bo.get(k))}
            assert diff == {"mass_vnp_dir", "mass_vnp_mode"}, f"{pname} (km={km}) unexpected diff: {diff}"

    # Verify Kaggle flat-file bundler packages all 4 files (including cascades_2step.json)
    from types import SimpleNamespace
    u2_dir = _make_tiny_asset_dir(tmp_path, with_u2=True)
    (u2_dir / "cascades_2step.json").write_text("[]\n", encoding="utf-8")
    specs = kaggle_upload.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(u2_dir)))
    assert [s.split(":")[-1] for s in specs] == [
        "clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"
    ]


def test_fail_closed_manifest_and_static_hygiene(tmp_path: Path) -> None:
    f = tmp_path / "sample.bin"
    f.write_bytes(b"hello_w24b")
    manifest = {"schema_version": "w24b_phase2_cache_manifest/v1", "files": {
        "ok": {"path": str(f), "size_bytes": len(b"hello_w24b"), "sha256": P2B.sha256_file(f)},
        "bad_sha": {"path": str(f), "size_bytes": len(b"hello_w24b"), "sha256": "0" * 64},
        "bad_sz": {"path": str(f), "size_bytes": 999, "sha256": P2B.sha256_file(f)},
    }}
    assert P2B.verify_manifest_file(manifest, "ok") == f
    with pytest.raises(ValueError, match="digest mismatch"):
        P2B.verify_manifest_file(manifest, "bad_sha")
    with pytest.raises(ValueError, match="size mismatch"):
        P2B.verify_manifest_file(manifest, "bad_sz")

    # Config < 1000 lines, mass_vnp.py has zero banned imports, Colab script obeys security discipline
    cfg_lines = len((ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines())
    assert cfg_lines < 1000, f"pipeline/config.py has {cfg_lines} lines >= 1000"

    mv_src = (ROOT / "pipeline" / "isomer_rank" / "mass_vnp.py").read_text(encoding="utf-8")
    import ast
    tree = ast.parse(mv_src)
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

    colab_src = (RES_DIR / "phase2_colab_score_delta.py").read_text(encoding="utf-8")
    assert "allow_pickle=False" in colab_src
    assert "weights_only=True" in colab_src
    assert "w24b-u2-tier01-p2" in colab_src
    assert "_force_stop_colab_session" in colab_src
    assert "shell=True" not in colab_src
    assert "pickle.load" not in colab_src

    # Stage-2 feature sets have zero Tier-2 features
    for flist in (P2E.W24B_U2_FEAT_COLS, P2E.W24B_U2_MONO_FEAT_COLS):
        assert not any("t2" in c.lower() for c in flist), f"Unexpected Tier-2 feature in {flist}"


def test_phase1_committed_reports_integrity() -> None:
    """Verify all committed Wave 24B Phase-1 JSON artifacts pass anti-leakage, budget,
    kill-gate, and 0.000e+00 literal production parity invariants."""
    asset_p = RES_DIR / "phase1_asset_size_measured.json"
    if asset_p.is_file():
        a = json.loads(asset_p.read_text(encoding="utf-8"))
        assert a["n_parents"]["tier2"] == 0
        assert a["n_parents"]["total"] == 1_113_305
        assert a["n_reactions"]["total"] == 109
        assert a["total_mib"] < 175.0
        assert a["within_175_mib_budget"] is True
        assert a["anti_leakage"]["final_slice_t1_overlap"] == 0
        assert a["anti_leakage"]["casmi_files_read"] == 0

    s1_p = RES_DIR / "phase1_stage1_prod_report.json"
    if s1_p.is_file():
        s1 = json.loads(s1_p.read_text(encoding="utf-8"))
        assert s1["exact_production_enumeration"] is True
        assert s1["n_tier2_parents"] == 0
        assert s1["casmi_files_read"] == 0
        assert s1["sealed_1_3_rows_read"] == 0
        assert s1["final_slice_t1_overlap"] == 0
        assert s1["max_surviving_3b_parent_tanimoto"] < 0.72
        assert s1["fast_kill_gate_2pct_rel_pass"] is True
        assert all(float(w) >= 0.0 for w in s1["oof_weights_mean_3a"])

    pack_p = RES_DIR / "phase2_delta_pack_manifest.json"
    if pack_p.is_file():
        pk = json.loads(pack_p.read_text(encoding="utf-8"))
        assert pk["n_tier2_parents"] == 0
        assert pk["casmi_files_read"] == 0
        assert pk["sealed_1_3_rows_read"] == 0
        assert pk["final_slice_t1_overlap"] == 0
        assert pk["truth_columns_in_tarball"] == 0
        assert pk["anacross_3b"]["t72_violations"] == 0
        assert pk["gpu_projection"]["t4"]["est_cu_nominal_1p20_hr"] < 0.8

    par_p = RES_DIR / "prod_phase2_parity_report.json"
    if par_p.is_file():
        pr = json.loads(par_p.read_text(encoding="utf-8"))
        assert pr["parity_20mols_all_zero_diff"] is True
        assert pr["n_missing_in_literal_mv"] == 0
        for col, st in pr["parity_20mols_literal_mv_provenance"].items():
            assert st["n_differ_gt_0"] == 0, f"Provenance diff on {col}: {st}"
            assert st["max_abs_diff"] == 0.0, f"Non-zero max_abs_diff on {col}: {st}"
        assert pr["parity_20mols_stage1_top25_membership"]["3a"]["mean_jaccard_at_25"] == 1.0
        assert pr["parity_20mols_stage1_top25_membership"]["3b"]["mean_jaccard_at_25"] == 1.0


def test_phase2_committed_reports_integrity() -> None:
    """Verify committed Phase-2 GPU parity merge and coupled boardsim_ac reports pass all Keep Gates."""
    pm_p = RES_DIR / "phase2_parity_merge_report.json"
    if pm_p.is_file():
        pm = json.loads(pm_p.read_text(encoding="utf-8"))
        assert pm["parity_all_passed"] is True
        assert pm["n_parity_rows_checked"] >= 200
        for ch in pm["parity_checks"]:
            assert ch["passed"] is True and ch["nan_mismatch"] == 0 and ch["pearson_r"] >= 0.9999

    cb_p = RES_DIR / "phase2_coupled_boardsim_report.json"
    if cb_p.is_file():
        cb = json.loads(cb_p.read_text(encoding="utf-8"))
        assert cb["dry_run_synthetic"] is False
        assert cb["casmi_files_read"] == 0
        assert cb["sealed_1_3_rows_read"] == 0
        assert cb["final_slice_t1_overlap"] == 0
        for bk, pols in cb["phase2_keep_gates"].items():
            for pol, g in pols.items():
                assert g["all_keep_gates_pass"] is True, f"Keep gate failed for {bk}/{pol}: {g}"

    p3_par = RES_DIR / "prod_phase3_e2e_parity_report.json"
    if p3_par.is_file():
        ep = json.loads(p3_par.read_text(encoding="utf-8"))
        assert ep["all_exact_zero_parity_passed"] is True
        assert ep["all_weights_nonneg"] is True
        for cond, st in ep["stage2_score_parity_all"].items():
            assert st["max_abs_diff"] <= 1e-12, f"Stage-2 diff on {cond}: {st}"
        for mode, st in ep["placement_parity_base_0501_w22b"].items():
            assert st["n_placement_mismatches"] == 0, f"Placement mismatch on {mode}: {st}"
            assert st["n_20mol_placement_mismatches"] == 0

    ls_p = RES_DIR / "live_smoke_pure_rdkit_summary.json"
    if ls_p.is_file():
        ls = json.loads(ls_p.read_text(encoding="utf-8"))
        assert ls["all_checks_passed"] is True
        assert ls["env"]["MASS_SPEC_DISABLE_FAST_CHEM"] == "1"
        assert ls["n_jobs"] <= 5
        assert ls["off_parity"]["all_equal"] is True and ls["off_parity"]["max_abs_diff"] == 0.0
        for tag in ("cand_keep1", "cand_calr1"):
            t = ls["mass_vnp_telemetry"][tag]
            assert t["u2_enabled"] is True and t["n_rxns"] == 109 and t["n_tier2_parents"] == 0 and t["n_mol_errors"] == 0
        assert ls["mass_vnp_telemetry"]["cand_keep1"]["rank1_locked_verified"] is True
        cs = ls["mass_vnp_telemetry"]["kaggle_commit_selftest"]["commit_selftest"]
        assert cs["triggered"] is True and cs["u2_enabled"] is True and cs["n_rxns"] == 109
        assert cs["n_tier2_parents"] == 0 and cs["n_mol_errors"] == 0 and cs["output_discarded_unchanged"] is True
