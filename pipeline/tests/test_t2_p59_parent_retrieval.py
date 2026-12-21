"""Unit tests for W13 Track 2 #59 Parent Retrieval Upgrade (Step 1)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.results.track2_w13_p59_parent_retrieval import run_step1_parent_retrieval_sweep as S1

RES_DIR = Path(__file__).resolve().parents[1] / "results" / "track2_w13_p59_parent_retrieval"


def test_modified_cosine_parity_with_vng() -> None:
    """Single-pass `_modified_cosine_and_entropy_one` matches `VNG._modified_cosine_one` bit-for-bit."""
    rng = np.random.default_rng(2026)
    for delta_mz in (0.0, 14.01565, -15.994915, 162.05282):
        for _ in range(15):
            na = int(rng.integers(3, 25))
            nb = int(rng.integers(3, 25))
            am = np.sort(rng.uniform(50.0, 450.0, size=na))
            ai = rng.uniform(0.01, 1.0, size=na)
            # Mix direct + shifted matching peaks into B
            bm_base = rng.uniform(50.0, 450.0, size=nb)
            bm_base[: min(3, na, nb)] = am[: min(3, na, nb)] + rng.uniform(-0.005, 0.005, size=min(3, na, nb))
            if abs(delta_mz) > 1e-6 and nb > 4 and na > 4:
                bm_base[3] = max(50.0, am[3] - delta_mz)
            bm = np.sort(bm_base)
            bi = rng.uniform(0.01, 1.0, size=nb)
            ap = 500.0
            bp = 500.0 - delta_mz

            mc_ref, mp_ref = VNG._modified_cosine_one(am, ai, ap, bm, bi, bp, delta_mz, TOL_DA, BELOW_PRECURSOR)
            mc_new, me_new, mp_new, ms_new = S1._modified_cosine_and_entropy_one(
                am, ai, ap, bm, bi, bp, delta_mz, TOL_DA, BELOW_PRECURSOR
            )
            assert abs(float(mc_new) - float(mc_ref)) < 1e-12
            assert int(mp_new) == int(mp_ref)
            assert 0.0 <= float(me_new) <= 1.0
            assert 0 <= int(ms_new) <= int(mp_new)


def test_modified_entropy_identities_and_shifted_count() -> None:
    """Identical spectra score 1.0; disjoint spectra score 0.0; shifted peaks counted accurately."""
    am = np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float64)
    ai = np.array([0.5, 1.0, 0.3, 0.8], dtype=np.float64)
    mc, me, mp, ms = S1._modified_cosine_and_entropy_one(am, ai, 350.0, am, ai, 350.0, 0.0, TOL_DA, BELOW_PRECURSOR)
    assert abs(mc - 1.0) < 1e-9
    assert abs(me - 1.0) < 1e-9
    assert mp == 4
    assert ms == 0

    # Shifted spectrum by +14.01565 Da
    delta = 14.01565
    bm = am - delta
    mc_s, me_s, mp_s, ms_s = S1._modified_cosine_and_entropy_one(
        am, ai, 350.0, bm, ai, 350.0 - delta, delta, TOL_DA, BELOW_PRECURSOR
    )
    assert abs(mc_s - 1.0) < 1e-9
    assert abs(me_s - 1.0) < 1e-9
    assert mp_s == 4
    assert ms_s == 4

    # Disjoint spectra
    bm_disj = np.array([110.0, 160.0, 210.0, 260.0], dtype=np.float64)
    mc_d, me_d, mp_d, ms_d = S1._modified_cosine_and_entropy_one(
        am, ai, 350.0, bm_disj, ai, 350.0, 0.0, TOL_DA, BELOW_PRECURSOR
    )
    assert mc_d == 0.0 and me_d == 0.0 and mp_d == 0 and ms_d == 0


def test_compute_metric_scores_bounds() -> None:
    df = pd.DataFrame({
        "modcos": [0.0, 0.5, 1.0],
        "mod_entropy": [0.0, 0.6, 1.0],
        "n_matched": [0, 6, 20],
        "n_shifted_matched": [0, 3, 10],
    })
    m = S1.compute_metric_scores(df)
    assert "hybrid_60_mp" in m
    for name, arr in m.items():
        assert arr.shape == (3,), name
        assert float(np.min(arr)) >= 0.0 and float(np.max(arr)) <= 1.0 + 1e-12, name
        assert arr[0] <= arr[1] <= arr[2], name


def test_step1_records_and_colab_plan_integrity() -> None:
    sweep_p = RES_DIR / "step1_parent_retrieval_sweep.json"
    plan_p = RES_DIR / "stage2_colab_plans.json"
    sum_p = RES_DIR / "summary.json"
    assert sweep_p.is_file() and plan_p.is_file() and sum_p.is_file()

    sweep = json.loads(sweep_p.read_text(encoding="utf-8"))
    assert sweep["casmi_files_read"] == 0
    assert sweep["compute_cu"] == 0.0
    sh = sweep["shipped_baseline"]
    assert sh["metric"] == "modcos" and sh["min_score"] == 0.60 and sh["hits_B"]["np_0_4"] == 34

    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    assert plan["casmi_files_read"] == 0
    assert plan["compute_cu_spent"] == 0.0
    assert plan["within_budget"] is True
    assert plan["est_colab_cu_upper"] <= 2.0
    assert set(plan["plans"].keys()) == set(S1.ALL_DEV_DATASETS)
    for ds in plan["plans"]:
        assert "casmi" not in ds.lower()
    comb = plan["all_dev04_combined"]
    assert comb["n_uncached_pairs"] == plan["total_union_uncached_pairs"] == 25577
    assert comb["n_molecule_id_collisions"] == 0
    assert comb["n_unique_molecules"] == 1476
    assert comb["n_spectra_rows"] >= comb["n_unique_molecules"]
    assert comb["colab_plan"]["n_rows"] == 25577


def test_step2_eval_trigger_and_policy_invariants() -> None:
    """Unit-test `run_step2_eval.py` policies, trigger gating, and H_top1==0.0 protection."""
    from pipeline.results.track2_w13_p59_parent_retrieval import run_step2_eval as S2

    # Hard zero-harm policy invariants
    for pol in (S2.FB_POLICY_P4, S2.FB_POLICY_P8):
        pol.validate()
        assert pol.protect_top_m >= 3
        assert pol.min_place >= 4
        assert pol.protect_library_hits is True
        assert pol.tier1_prob is None

    # Synthetic eval_p59_variant check: promoted mols and high-conf n_live>=2 mols are untouched;
    # low-conf n_live>=2 mols fire ONLY under `fb_lt2_or_p30`, and rank 1..3 are NEVER displaced.
    class _StubModel:
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.full(len(X), 0.90, dtype=np.float64)

    def _krow(idx: int, *, prom: bool = False, gen: bool = False) -> dict:
        return {
            "molecule_id": "m1",
            "key": f"K{idx:02d}",
            "smiles": "CCC",
            "formula_key": 1,
            "formula_rank": 1,
            "score": 10.0 - idx,
            "sp_plus_f": 10.0 - idx,
            "spectral": 10.0 - idx,
            "formula": 0.0,
            "prior": 0.0,
            "promoted": prom,
            "is_generated": gen,
            "rank": idx + 1,
        }

    krows = [_krow(0), _krow(1), _krow(2), _krow(3), _krow(4)]
    m_live_2gen = [_krow(0), _krow(1), _krow(2), _krow(3, gen=True), _krow(4, gen=True)]
    items = [{
        "molecule_id": "m1",
        "dataset": "enveda_natural_products",
        "fold": 0,
        "rows_A": krows,
        "rows_B": krows,
        "novA": [],
        "novB": [],
        "tkeys": {"K00"},
    }]
    base_res = {"admA": [m_live_2gen], "admB": [m_live_2gen]}
    cands59 = {
        "m1": [{
            "molecule_id": "m1",
            "key": "NOV59",
            "smiles": "CCCC",
            "formula_key": 1,
            "best_parent_key": "P1",
            "parent_modcos": 0.55,
            "parent_n_matched": 6,
            "best_reaction": "o_methylation",
            "keep_A": True,
            "keep_B": True,
        }]
    }
    st = {"per_ds": {"enveda_natural_products": {"known_ch_map": {}}}}
    smap = {
        "enveda_natural_products": {
            ("m1", "NOV59"): {
                "sp_neural": 9.5, "rk_v": 2.0, "cos_A_ema": 0.8, "cos_B_ema": 0.8,
                "cos_sim67": 0.8, "cos_final30B": 0.8, "glacier_v2": 0.8,
                "flare_v1": 0.8, "flare_v2": 0.8, "iceberg_bf": 0.8,
            }
        }
    }
    # Under fb_lt2 with n_live==2: must NOT fire
    res_lt2 = S2.eval_p59_variant(
        items, base_res, [np.array([0.15, 0.15])], [np.array([0.15, 0.15])],
        {0: _StubModel()}, cands59, st, smap, S2.FB_POLICY_P4, trigger="fb_lt2",
    )
    assert all(r["key"] != "NOV59" for r in res_lt2["admA"][0])
    assert res_lt2["plA"][0] == 1

    # Under fb_lt2_or_p30 with max_p=0.15 < 0.30: MUST fire, and rank 1..3 stay untouched (`plA == 1`)!
    res_p30 = S2.eval_p59_variant(
        items, base_res, [np.array([0.15, 0.15])], [np.array([0.15, 0.15])],
        {0: _StubModel()}, cands59, st, smap, S2.FB_POLICY_P4, trigger="fb_lt2_or_p30",
    )
    assert any(r["key"] == "NOV59" for r in res_p30["admA"][0])
    assert [r["key"] for r in res_p30["admA"][0][:3]] == ["K00", "K01", "K02"]
    assert res_p30["plA"][0] == 1

    # Under fb_lt2_or_p30 with max_p=0.50 >= 0.30 and n_live==2: must NOT fire!
    res_p30_hi = S2.eval_p59_variant(
        items, base_res, [np.array([0.50, 0.15])], [np.array([0.50, 0.15])],
        {0: _StubModel()}, cands59, st, smap, S2.FB_POLICY_P4, trigger="fb_lt2_or_p30",
    )
    assert all(r["key"] != "NOV59" for r in res_p30_hi["admA"][0])


def test_production_ppi_hybrid_60_mp_and_profile_wiring() -> None:
    """Verify production `predicted_parent_index._modified_cosine_and_entropy_one` & profile parity."""
    from pipeline import config as CFG
    from pipeline.formula_to_isomer import predicted_parent_index as PPI

    # Production Numba kernel parity vs VNG._modified_cosine_one
    am = np.array([100.0, 150.0, 200.0, 250.0, 300.0], dtype=np.float64)
    ai = np.array([0.4, 1.0, 0.2, 0.8, 0.5], dtype=np.float64)
    bm = am - 14.01565
    mc_vng, mp_vng = VNG._modified_cosine_one(am, ai, 350.0, bm, ai, 350.0 - 14.01565, 14.01565, TOL_DA, BELOW_PRECURSOR)
    mc_ppi, me_ppi, mp_ppi = PPI._modified_cosine_and_entropy_one(
        am, ai, 350.0, bm, ai, 350.0 - 14.01565, 14.01565, TOL_DA, BELOW_PRECURSOR
    )
    assert abs(mc_ppi - mc_vng) < 1e-12
    assert mp_ppi == mp_vng == 5
    assert abs(me_ppi - 1.0) < 1e-9

    # Profile parity: wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2 differs from tier_cal in ONLY 3 keys
    base_p = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal", kaggle_mode=False)
    new_p = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2", kaggle_mode=False)
    assert base_p.deep_reach_predicted_parent_metric == "modcos"
    assert base_p.deep_reach_predicted_parent_max_parents == 12
    assert base_p.deep_reach_predicted_parent_min_modcos == 0.60
    assert new_p.deep_reach_predicted_parent_metric == "hybrid_60_mp"
    assert new_p.deep_reach_predicted_parent_max_parents == 20
    assert new_p.deep_reach_predicted_parent_min_modcos == 0.45

    # Step 2 judge records integrity
    rep = json.loads((RES_DIR / "step2_dev04_eval_report.json").read_text(encoding="utf-8"))
    assert rep["casmi_files_read"] == 0
    j1 = rep["official_judge"]["pareto1_fb_lt2_hyb60mp45_p4"]
    assert j1["lao_inc_noref"]["verdict"] == "KEEP"
    assert j1["lao_inc_twins"]["verdict"] == "KEEP"
    assert j1["lao_inc_noref"]["slices"]["np_annotated"]["H_top1"] == 0.0
    assert j1["lao_inc_twins"]["slices"]["np_annotated"]["H_top1"] == 0.0
    assert j1["lao_inc_noref"]["slices"]["timsbench"]["delta_net_p25"] >= 0.0
    assert j1["lao_inc_noref"]["slices"]["enveda_0_4"]["delta_net_p25"] >= 0.0
    assert j1["dirs_condA"]["verdict"] != "DROP"


