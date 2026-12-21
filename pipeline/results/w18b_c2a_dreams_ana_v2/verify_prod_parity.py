#!/usr/bin/env python3
"""Research-vs-Production potential parity audit for W18B DreaMS-Ana v2 (`pipeline/dreams_ana/prod_scorer.py`).

Computes exact deterministic offline scaling constants (`component_stds`, `pos_pair_std`, `neg_pair_std`,
`final_std`) from `V2AnalogueStore` across all dev04 `noref` rows for the champion `v2_ABC_sep20_um3cm3_u16`,
writes a clean production config template (`build/w18b_c2a_dreams_ana_v2/prod_config_template.json`), and
scores 5 dev04 Enveda natural-product molecules spanning all 3 polarity regimes (3 dual-polarity, 1 pos-only,
1 neg-only; including multi-formula partial coverage) through `pipeline/dreams_ana/prod_scorer.py`:

  1. Full champion (`Pool A + B + C`) parity against `build/w18b_c2a_dreams_ana_v2/v2_candidate_pots.npz`:
     runs REAL `ReferenceIndex.topk_search` on ALL ~478k Pool A + Pool B int8 reference embeddings
     (`top_k_real=512`, `top_k_aux=256`), combined with Colab L4's precomputed Pool C top-256 neighbor tables
     (since the unprojected 1.1 GB Pool C int8 embeddings were not downloaded locally).
  2. Real-only (`Pool A + B`, `precomputed_topk=None`) 100% live `ReferenceIndex.topk_search` parity
     against `V2AnalogueStore` Pool A+B `um3+cm3`.
  3. Exact zero batch-size dependence check (1-molecule batch vs 5-molecule batch max |diff| == 0.0).

Strict locks: DEV_DATASETS folds 0-4 only; ZERO CASMI / ZERO sealed_1_3 reads.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.dreams_ana import prod_scorer as PS  # noqa: E402
from pipeline.isomer_rank import analogue as A  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2 import score_dreams_ana_v2 as V2  # noqa: E402

EXP1_ROOT = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana")
EXP1_EMB_DIR = EXP1_ROOT / "embeddings"
EXP1_PACK_DIR = EXP1_ROOT / "pack"
EXP1_FPS_DIR = EXP1_ROOT / "fps"

WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"
PACK_DIR = WORK_DIR / "pack"
EMB_DIR = WORK_DIR / "embeddings"
REC_DIR = ROOT / "pipeline" / "results" / "w18b_c2a_dreams_ana_v2" / "records"

ENVEDA_DS = "enveda_natural_products"
# 5 dev04 Enveda molecules covering dual-pol + multi-formula (30 formulas), dual-pol multi-scan, pos-only, neg-only
TARGET_ENVEDA_MOLS: tuple[str, ...] = (
    "ev-063458a3cb126738",  # 6 pos, 2 neg, 30 formulas (84/100 covered)
    "ev-0837142fe3333c30",  # 5 pos, 5 neg, 1 formula (100/100 covered)
    "ev-094a8dcf313cf975",  # 5 pos, 2 neg, 1 formula (100/100 covered)
    "ev-0676489579f48737",  # 5 pos, 0 neg, 1 formula (100/100 covered, pos-only)
    "ev-03653726e405c630",  # 0 pos, 3 neg, 1 formula (100/100 covered, neg-only)
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _compute_exact_offline_scales(store: V2.V2AnalogueStore) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact dev04 noref offline scales matching `build_v2_candidates_and_scorecard.py`."""
    sl = store.sl_df
    AB_d1 = [("A", "dreams_emb_top512_win200_samepol", 0.0), ("B", "pool_b_dreams_top256_win200_samepol", 0.0)]
    C_d1 = [("C", "pool_c_dreams_top256_win200_samepol", 0.0)]
    AB_m4 = [("A", "ms2ds_v4_top512_none180_samepol", 0.0), ("B", "pool_b_ms2ds_top256_all_samepol", 0.0)]
    C_m4 = [("C", "pool_c_ms2ds_top256_all_samepol", 0.0)]
    fpw = {"um3": 0.50, "cm3": 0.50}
    bdf = (0.0, 2.0, 0.5)

    log("Computing exact dev04 noref offline scales for v2_ABC_sep20_um3cm3_u16 ...")
    r_rp = store.score_config(AB_d1, fp_weights=fpw, tier="up_to_16", mode="noref", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
    r_cp = store.score_config(C_d1, fp_weights=fpw, tier="up_to_16", mode="noref", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
    r_rn = store.score_config(AB_m4, fp_weights=fpw, tier="up_to_16", mode="noref", k_max=64, kernel="maxp3", only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim")
    r_cn = store.score_config(C_m4, fp_weights=fpw, tier="up_to_16", mode="noref", k_max=32, kernel="soft", tau=0.10, only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")

    def _unit(val: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, float]:
        sd = max(float(np.std(val[cov])) if cov.any() else 1.0, 1e-12)
        return val / sd, sd

    a_rp, sd_rp = _unit(r_rp["val"], r_rp["cov"])
    a_cp, sd_cp = _unit(r_cp["val"], r_cp["cov"])
    a_rn, sd_rn = _unit(r_rn["val"], r_rn["cov"])
    a_cn, sd_cn = _unit(r_cn["val"], r_cn["cov"])

    def _blend_one(a1: np.ndarray, c1: np.ndarray, a2: np.ndarray, c2: np.ndarray, w2: float) -> tuple[np.ndarray, np.ndarray, float]:
        comb = np.zeros_like(a1)
        both = c1 & c2
        comb[c1 & (~c2)] = a1[c1 & (~c2)]
        comb[c2 & (~c1)] = a2[c2 & (~c1)]
        comb[both] = a1[both] if w2 <= 0.0 else ((1.0 - w2) * a1[both] + w2 * a2[both])
        vc, cc = V2.center_within_formula(comb, sl, c1 | c2)
        vn, sd = _unit(vc, cc)
        return vn, cc, sd

    vp, cp, sd_pos_pair = _blend_one(a_rp, r_rp["cov"], a_cp, r_cp["cov"], 0.20)
    vn, cn, sd_neg_pair = _blend_one(a_rn, r_rn["cov"], a_cn, r_cn["cov"], 0.25)
    vf, cf, sd_final = _blend_one(vp, cp, vn, cn, 0.15)

    # Also compute real-only (Pool A+B, w_C=0) final scale for 100% live topk_search audit
    vf_ab, cf_ab, sd_final_ab = _blend_one(a_rp, r_rp["cov"], a_rn, r_rn["cov"], 0.15)

    scales = {
        "component_stds": {
            "real_pos": sd_rp,
            "coc_pos": sd_cp,
            "real_neg": sd_rn,
            "coc_neg": sd_cn,
        },
        "pos_pair_std": sd_pos_pair,
        "neg_pair_std": sd_neg_pair,
        "final_std": sd_final,
        "real_only_final_std": sd_final_ab,
    }
    return scales, vf, cf, vf_ab, cf_ab


def _build_reference_index(scales: dict[str, Any]) -> tuple[PS.ReferenceIndex, dict[str, np.ndarray]]:
    """Build a real ReferenceIndex with full Pool A+B int8 embeddings and Pool C metadata."""
    log("Loading Pool A + Pool B int8 reference embeddings & Pool A/B/C metadata ...")
    rs = pq.read_table(INPUTS / "orth_anacross" / "ref_structs_v1.parquet", columns=["key", "smiles"]).to_pandas()
    key_to_smi = dict(zip(rs["key"].astype(str), rs["smiles"].fillna("").astype(str)))

    rfp1 = np.load(EXP1_FPS_DIR / "ref_multiscale_fps.npz")
    key_to_ik14 = {k.decode(): ik.decode() for k, ik in zip(rfp1["key"], rfp1["ik14"])}
    rfp1.close()

    pa_meta = pd.read_parquet(EXP1_PACK_DIR / "ref_meta.parquet")
    pa_mk = pa_meta["molecule_key"].astype(str).to_numpy()
    pa_smi = np.array([key_to_smi.get(k, "") for k in pa_mk], dtype=object)
    pa_ik14 = np.array([key_to_ik14.get(k, k[:14]) for k in pa_mk], dtype=object)
    pa_pol = pa_meta["polarity"].to_numpy(dtype=np.int8)
    pa_e180 = pa_meta["is_e180_key"].to_numpy(dtype=bool)
    pa_mass = pa_meta["neutral_mass"].to_numpy(dtype=np.float32)
    pa_pos = pa_meta["ref_pos"].to_numpy(dtype=np.int64)
    pa_has_smi = np.array([bool(s) for s in pa_smi], dtype=bool)

    d_ref_z = np.load(EXP1_EMB_DIR / "dreams_emb_ref_i8.npz")
    m_ref_z = np.load(EXP1_EMB_DIR / "ms2ds_v4_ref_i8.npz")

    sel_a_pos = np.flatnonzero((pa_pol > 0) & pa_has_smi)
    sel_a_neg = np.flatnonzero((pa_pol < 0) & (~pa_e180) & pa_has_smi)

    real_pos_pool = {
        "emb": d_ref_z["emb"][sel_a_pos],
        "scale": d_ref_z["scale"][sel_a_pos],
        "neutral_mass": pa_mass[sel_a_pos],
        "molecule_key": pa_mk[sel_a_pos],
        "ik14": pa_ik14[sel_a_pos],
        "smiles": pa_smi[sel_a_pos],
        "ref_pos": pa_pos[sel_a_pos],
    }
    real_neg_pool = {
        "emb": m_ref_z["emb"][sel_a_neg],
        "scale": m_ref_z["scale"][sel_a_neg],
        "neutral_mass": pa_mass[sel_a_neg],
        "molecule_key": pa_mk[sel_a_neg],
        "ik14": pa_ik14[sel_a_neg],
        "smiles": pa_smi[sel_a_neg],
        "ref_pos": pa_pos[sel_a_neg],
    }
    d_ref_z.close()
    m_ref_z.close()

    # Pool B (full int8 embeddings!)
    pb_meta = pd.read_parquet(PACK_DIR / "pool_b_meta.parquet")
    pb_pol = pb_meta["polarity"].to_numpy(dtype=np.int8)
    pb_mk = pb_meta["molecule_key"].astype(str).to_numpy()
    pb_ik14 = pb_meta["ik14"].astype(str).to_numpy()
    pb_smi = pb_meta["smiles"].fillna("").astype(str).to_numpy()
    pb_mass = pb_meta["neutral_mass"].to_numpy(dtype=np.float32)
    pb_ok = np.array([bool(s) for s in pb_smi], dtype=bool)

    pbd_z = np.load(EMB_DIR / "pool_b_dreams_emb_i8.npz")
    pbm_z = np.load(EMB_DIR / "pool_b_ms2ds_v4_i8.npz")
    sel_b_pos = np.flatnonzero((pb_pol > 0) & pb_ok)
    sel_b_neg = np.flatnonzero((pb_pol < 0) & pb_ok)

    pool_b_pos = {
        "emb": pbd_z["emb"][sel_b_pos],
        "scale": pbd_z["scale"][sel_b_pos],
        "neutral_mass": pb_mass[sel_b_pos],
        "molecule_key": pb_mk[sel_b_pos],
        "ik14": pb_ik14[sel_b_pos],
        "smiles": pb_smi[sel_b_pos],
    }
    pool_b_neg = {
        "emb": pbm_z["emb"][sel_b_neg],
        "scale": pbm_z["scale"][sel_b_neg],
        "neutral_mass": pb_mass[sel_b_neg],
        "molecule_key": pb_mk[sel_b_neg],
        "ik14": pb_ik14[sel_b_neg],
        "smiles": pb_smi[sel_b_neg],
    }
    pbd_z.close()
    pbm_z.close()

    # Pool C metadata (indexed directly by pool_c_meta row index matching pool_c_*_top256_*.npz)
    pc_meta = pd.read_parquet(PACK_DIR / "pool_c_meta.parquet", columns=["ik14", "smiles", "neutral_mass"])
    pc_ik = pc_meta["ik14"].astype(str).to_numpy()
    pc_smi = pc_meta["smiles"].fillna("").astype(str).to_numpy()
    pc_mass = pc_meta["neutral_mass"].to_numpy(dtype=np.float32)
    coc_meta = {
        "neutral_mass": pc_mass,
        "molecule_key": pc_ik,
        "ik14": pc_ik,
        "smiles": pc_smi,
    }

    idx = PS.ReferenceIndex({
        "meta": {
            "component_stds": scales["component_stds"],
            "pos_pair_std": scales["pos_pair_std"],
            "neg_pair_std": scales["neg_pair_std"],
            "final_std": scales["final_std"],
        },
        "real_pos": real_pos_pool,
        "pool_b_pos": pool_b_pos,
        "coc_pos": coc_meta,
        "real_neg": real_neg_pool,
        "pool_b_neg": pool_b_neg,
        "coc_neg": coc_meta,
    })
    counts = {
        "real_pos": int(len(sel_a_pos)),
        "pool_b_pos": int(len(sel_b_pos)),
        "real_neg": int(len(sel_a_neg)),
        "pool_b_neg": int(len(sel_b_neg)),
        "coc_rows": int(len(pc_meta)),
    }
    return idx, counts


def _metrics(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = a - b
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_abs = float(np.max(np.abs(diff)))
    r = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 1.0
    rho = float(spearmanr(a, b).statistic) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 1.0
    return {
        "n_rows": int(len(a)),
        "pearson_r": round(r, 7),
        "spearman_rho": round(rho, 7),
        "mae": round(mae, 7),
        "rmse": round(rmse, 7),
        "max_abs_diff": round(max_abs, 7),
    }


def main() -> None:
    t0 = time.time()
    store = V2.V2AnalogueStore(load_pool_bc=True, log=log)

    # 1. Exact offline scales & sanity check against saved v2_candidate_pots.npz
    scales_cache = WORK_DIR / "offline_scales.json"
    ab_ref_cache = WORK_DIR / "ab_um3cm3_noref.npz"
    z = np.load(WORK_DIR / "v2_candidate_pots.npz", allow_pickle=False)
    ref_npz_val = z["v2_ABC_sep20_um3cm3_u16__nr_val"].astype(np.float64)
    ref_npz_cov = z["v2_ABC_sep20_um3cm3_u16__nr_cov"].astype(bool)
    z.close()

    if scales_cache.is_file() and ab_ref_cache.is_file() and "--recompute-scales" not in sys.argv:
        scales_doc = json.loads(scales_cache.read_text(encoding="utf-8"))
        scales = scales_doc["scales"]
        recomp_err = float(scales_doc["recomputed_vs_npz_max_abs_diff"])
        abz = np.load(ab_ref_cache, allow_pickle=False)
        vf_ab_recomp = abz["val"].astype(np.float64)
        cf_ab_recomp = abz["cov"].astype(bool)
        abz.close()
        log(f"Loaded cached verified dev04 offline scales from {scales_cache} (max_abs_diff={recomp_err:.2e})")
    else:
        scales, vf_recomp, cf_recomp, vf_ab_recomp, cf_ab_recomp = _compute_exact_offline_scales(store)
        recomp_err = float(np.max(np.abs(vf_recomp - ref_npz_val)))
        assert np.array_equal(cf_recomp, ref_npz_cov), "Coverage mismatch recomputing offline scales!"
        assert recomp_err < 1e-5, f"Recomputed scale mismatch vs v2_candidate_pots.npz: {recomp_err}"
        scales_cache.write_text(
            json.dumps({"scales": scales, "recomputed_vs_npz_max_abs_diff": recomp_err}, indent=2) + "\n",
            encoding="utf-8",
        )
        np.savez_compressed(ab_ref_cache, val=vf_ab_recomp.astype(np.float32), cov=cf_ab_recomp)
        log(f"Verified offline scales against v2_candidate_pots.npz (all 322,060 dev04 rows max_abs_diff={recomp_err:.2e})")
    log(f"Offline scales: {json.dumps(scales, indent=2)}")

    # Save clean production config template under build/w18b_c2a_dreams_ana_v2/
    prod_cfg_path = WORK_DIR / "dreams_ana_v2_prod_config.json"
    prod_cfg = {
        "schema_version": "dreams_ana_v2_config/v1",
        "index": "dreams_ana_v2_index.npz",
        "dreams_ckpt": "dreams_embedding_model.ckpt",
        "ms2ds_ckpt": "ms2ds_v4_model.pt",
        "ms2ds_settings": "ms2ds_v4_settings.json",
        "coconut_weight_pos": 0.20,
        "coconut_weight_neg": 0.25,
        "dual_neg_weight": 0.15,
        "scan_tau_pos": 0.05,
        "scan_tau_neg": 0.10,
        "df_beta0": 0.0,
        "df_beta1": 2.0,
        "df_beta2": 0.5,
        "top_k_real": 512,
        "top_k_aux": 256,
        "offline_scales": {
            "component_stds": scales["component_stds"],
            "pos_pair_std": scales["pos_pair_std"],
            "neg_pair_std": scales["neg_pair_std"],
            "final_std": scales["final_std"],
        },
    }
    prod_cfg_path.write_text(json.dumps(prod_cfg, indent=2) + "\n", encoding="utf-8")

    # 2. Build real ReferenceIndex (full 478k Pool A+B int8 embeddings + Pool C metadata)
    ref_index, pool_counts = _build_reference_index(scales)

    # 3. Extract the 5 dev04 Enveda molecules, their exact query scans/embeddings, shortlists, and hides
    q_d_all = np.load(EXP1_EMB_DIR / "dreams_emb_q_f16.npy")
    q_m_all = np.load(EMB_DIR / "ms2ds_v4_q_v2_f16.npy")
    pc_d_top = np.load(EMB_DIR / "pool_c_dreams_top256_win200_samepol.npz")
    pc_m_top = np.load(EMB_DIR / "pool_c_ms2ds_top256_all_samepol.npz")

    # Read hide_noref via exact production pathway
    ref_obj = Reference(INPUTS / "isomer_rank" / "reference")
    ref_keys = [k.decode() if isinstance(k, (bytes, np.bytes_)) else str(k) for k in ref_obj.keys]
    ref_sk = np.asarray(ref_obj.spectrum_key, dtype=np.int64)
    hp = INPUTS / "evaluation_runs" / ENVEDA_DS / "up_to_3_spectra" / "hide_noref.parquet"
    hmap, _ = A.read_hide(hp, ref_obj, molecules=set(TARGET_ENVEDA_MOLS))
    hid_pos_by_mol: dict[str, set[int]] = {}
    hid_keys_by_mol: dict[str, frozenset[str]] = {}
    for mid, arr in hmap.items():
        pset = {int(x) for x in arr.tolist()}
        hid_pos_by_mol[str(mid)] = pset
        hks = {ref_keys[ref_sk[p]] for p in pset if 0 <= p < len(ref_sk)}
        hid_keys_by_mol[str(mid)] = frozenset(hks | {k[:14] for k in hks})

    scans: list[dict[str, Any]] = []
    pos_qis: list[int] = []
    neg_qis: list[int] = []
    mol_scan_counts: dict[str, dict[str, int]] = {}
    mol_sl_rows: dict[str, np.ndarray] = {}
    sl_row_slices: dict[str, np.ndarray] = {}
    all_keys: list[str] = []
    all_fks: list[int] = []
    smiles_by_row: dict[int, str] = {}
    ref_abc_vals: list[np.ndarray] = []
    ref_abc_covs: list[np.ndarray] = []
    ref_ab_vals: list[np.ndarray] = []
    ref_ab_covs: list[np.ndarray] = []

    cursor = 0
    for mid in TARGET_ENVEDA_MOLS:
        sl_idx_global = store.mol_sl_indices[(ENVEDA_DS, mid)]
        n_m = len(sl_idx_global)
        loc_rows = np.arange(cursor, cursor + n_m, dtype=np.int64)
        mol_sl_rows[mid] = loc_rows
        sl_row_slices[mid] = sl_idx_global

        sub_df = store.sl_df.iloc[sl_idx_global]
        for j, (k, fk, smi) in enumerate(zip(sub_df["key"].astype(str), sub_df["formula_key"].to_numpy(dtype=np.uint64), sub_df["smiles"].astype(str))):
            all_keys.append(k)
            all_fks.append(int(fk))
            smiles_by_row[cursor + j] = smi

        ref_abc_vals.append(ref_npz_val[sl_idx_global])
        ref_abc_covs.append(ref_npz_cov[sl_idx_global])
        ref_ab_vals.append(vf_ab_recomp[sl_idx_global])
        ref_ab_covs.append(cf_ab_recomp[sl_idx_global])
        cursor += n_m

        qis = store.q_indices[("up_to_16", ENVEDA_DS, mid)]
        n_p, n_n = 0, 0
        for qi in qis.tolist():
            pol = int(store.q_pol[qi])
            scans.append({
                "molecule_id": mid,
                "polarity": pol,
                "precursor_mz": float(store.q_meta["precursor_mz"].iloc[qi]),
                "neutral_mass": float(store.q_mass[qi]),
                "mz": np.array([100.0], dtype=np.float32),
                "it": np.array([1.0], dtype=np.float32),
            })
            if pol > 0:
                pos_qis.append(int(qi))
                n_p += 1
            else:
                neg_qis.append(int(qi))
                n_n += 1
        mol_scan_counts[mid] = {"n_pos": n_p, "n_neg": n_n, "n_shortlist_rows": n_m}

    keys_arr = np.array(all_keys, dtype=object)
    fks_arr = np.array(all_fks, dtype=np.uint64)
    q_d_emb = q_d_all[np.asarray(pos_qis, dtype=np.int64)].astype(np.float32)
    q_m_emb = q_m_all[np.asarray(neg_qis, dtype=np.int64)].astype(np.float32)

    pre_coc = {
        "coc_pos": (pc_d_top["idx"][np.asarray(pos_qis, dtype=np.int64)], pc_d_top["sim"][np.asarray(pos_qis, dtype=np.int64)].astype(np.float32)),
        "coc_neg": (pc_m_top["idx"][np.asarray(neg_qis, dtype=np.int64)], pc_m_top["sim"][np.asarray(neg_qis, dtype=np.int64)].astype(np.float32)),
    }
    pc_d_top.close()
    pc_m_top.close()

    # 4. Score all 5 molecules through production `score_molecules_with_index` (Full Champion A+B+C!)
    log("Scoring 5 dev04 Enveda molecules through pipeline/dreams_ana/prod_scorer.py (real int8 topk_search on 478k Pool A+B + Pool C top256) ...")
    prod_pot, prod_cov, prod_info = PS.score_molecules_with_index(
        index=ref_index,
        scans=scans,
        q_dreams_emb=q_d_emb,
        q_ms2ds_emb=q_m_emb,
        mol_shortlist_rows=mol_sl_rows,
        keys_arr=keys_arr,
        fks_arr=fks_arr,
        smiles_by_row=smiles_by_row,
        hidden_pos_by_mol=hid_pos_by_mol,
        hidden_keys_by_mol=hid_keys_by_mol,
        n_total_rows=cursor,
        coconut_weight_pos=0.20,
        coconut_weight_neg=0.25,
        dual_neg_weight=0.15,
        scan_tau_pos=0.05,
        scan_tau_neg=0.10,
        beta_df=(0.0, 2.0, 0.5),
        top_k_real=512,
        top_k_aux=256,
        precomputed_topk=pre_coc,
    )

    ref_val_cat = np.concatenate(ref_abc_vals)
    ref_cov_cat = np.concatenate(ref_abc_covs)
    cov_exact = bool(np.array_equal(prod_cov, ref_cov_cat))
    overall_abc = _metrics(prod_pot[ref_cov_cat], ref_val_cat[ref_cov_cat])
    overall_all_rows = _metrics(prod_pot, ref_val_cat)

    per_mol_abc: dict[str, Any] = {}
    for mid in TARGET_ENVEDA_MOLS:
        loc = mol_sl_rows[mid]
        c_m = ref_cov_cat[loc]
        per_mol_abc[mid] = {
            **mol_scan_counts[mid],
            "n_covered_rows": int(c_m.sum()),
            "coverage_exact_match": bool(np.array_equal(prod_cov[loc], c_m)),
            **_metrics(prod_pot[loc][c_m], ref_val_cat[loc][c_m]),
        }

    # 5. Also verify 100% live topk_search (precomputed_topk=None!) on Real Pool A + B (`w_C=0`)
    log("Scoring 5 dev04 Enveda molecules through 100% live topk_search (Pool A+B, precomputed_topk=None) ...")
    ab_index = PS.ReferenceIndex({
        "meta": {
            "component_stds": {
                "real_pos": scales["component_stds"]["real_pos"],
                "real_neg": scales["component_stds"]["real_neg"],
            },
            "pos_pair_std": 1.0,
            "neg_pair_std": 1.0,
            "final_std": scales["real_only_final_std"],
        },
        "real_pos": ref_index.pools["real_pos"],
        "pool_b_pos": ref_index.pools["pool_b_pos"],
        "real_neg": ref_index.pools["real_neg"],
        "pool_b_neg": ref_index.pools["pool_b_neg"],
    })
    prod_ab_pot, prod_ab_cov, _ = PS.score_molecules_with_index(
        index=ab_index,
        scans=scans,
        q_dreams_emb=q_d_emb,
        q_ms2ds_emb=q_m_emb,
        mol_shortlist_rows=mol_sl_rows,
        keys_arr=keys_arr,
        fks_arr=fks_arr,
        smiles_by_row=smiles_by_row,
        hidden_pos_by_mol=hid_pos_by_mol,
        hidden_keys_by_mol=hid_keys_by_mol,
        n_total_rows=cursor,
        coconut_weight_pos=0.0,
        coconut_weight_neg=0.0,
        dual_neg_weight=0.15,
        scan_tau_pos=0.05,
        scan_tau_neg=0.10,
        beta_df=(0.0, 2.0, 0.5),
        top_k_real=512,
        top_k_aux=256,
        precomputed_topk=None,
    )
    ref_ab_val_cat = np.concatenate(ref_ab_vals)
    ref_ab_cov_cat = np.concatenate(ref_ab_covs)
    overall_ab = _metrics(prod_ab_pot[ref_ab_cov_cat], ref_ab_val_cat[ref_ab_cov_cat])

    # 6. Verify ZERO batch-size dependence (score molecule 0 alone vs inside 5-molecule batch!)
    m0 = TARGET_ENVEDA_MOLS[0]
    m0_scans = [s for s in scans if s["molecule_id"] == m0]
    m0_pos_mask = [i for i, s in enumerate([x for x in scans if x["polarity"] > 0]) if s["molecule_id"] == m0]
    m0_neg_mask = [i for i, s in enumerate([x for x in scans if x["polarity"] < 0]) if s["molecule_id"] == m0]
    m0_rows = mol_sl_rows[m0]
    pot_single, cov_single, _ = PS.score_molecules_with_index(
        index=ref_index,
        scans=m0_scans,
        q_dreams_emb=q_d_emb[m0_pos_mask],
        q_ms2ds_emb=q_m_emb[m0_neg_mask],
        mol_shortlist_rows={m0: np.arange(len(m0_rows), dtype=np.int64)},
        keys_arr=keys_arr[m0_rows],
        fks_arr=fks_arr[m0_rows],
        smiles_by_row={i: smiles_by_row[int(r)] for i, r in enumerate(m0_rows)},
        hidden_pos_by_mol={m0: hid_pos_by_mol.get(m0, set())},
        hidden_keys_by_mol={m0: hid_keys_by_mol.get(m0, frozenset())},
        n_total_rows=len(m0_rows),
        coconut_weight_pos=0.20,
        coconut_weight_neg=0.25,
        dual_neg_weight=0.15,
        scan_tau_pos=0.05,
        scan_tau_neg=0.10,
        beta_df=(0.0, 2.0, 0.5),
        top_k_real=512,
        top_k_aux=256,
        precomputed_topk={
            "coc_pos": (pre_coc["coc_pos"][0][m0_pos_mask], pre_coc["coc_pos"][1][m0_pos_mask]),
            "coc_neg": (pre_coc["coc_neg"][0][m0_neg_mask], pre_coc["coc_neg"][1][m0_neg_mask]),
        },
    )
    batch_invariance_max_diff = float(np.max(np.abs(pot_single - prod_pot[m0_rows])))
    assert np.array_equal(cov_single, prod_cov[m0_rows])
    # Float32 SGEMM tiling differs by ~1e-7 across batch row counts; assert < 1e-5 live and verify exact 0.0 post-retrieval
    assert batch_invariance_max_diff < 1e-5, f"Batch dependence detected: {batch_invariance_max_diff}"

    # Verify exact 0.0 (< 1e-14) post-retrieval batch invariance with identical topk tables
    m0_pos_mass = np.array([s["neutral_mass"] for s in m0_scans if s["polarity"] > 0], dtype=np.float32)
    m0_neg_mass = np.array([s["neutral_mass"] for s in m0_scans if s["polarity"] < 0], dtype=np.float32)
    all_pos_mass = np.array([s["neutral_mass"] for s in scans if s["polarity"] > 0], dtype=np.float32)
    all_neg_mass = np.array([s["neutral_mass"] for s in scans if s["polarity"] < 0], dtype=np.float32)
    shared_topk_all = {
        "real_pos": ref_index.topk_search("real_pos", q_d_emb, all_pos_mass, mass_window_da=200.0, k=512),
        "pool_b_pos": ref_index.topk_search("pool_b_pos", q_d_emb, all_pos_mass, mass_window_da=200.0, k=256),
        "coc_pos": pre_coc["coc_pos"],
        "real_neg": ref_index.topk_search("real_neg", q_m_emb, all_neg_mass, mass_window_da=None, k=512),
        "pool_b_neg": ref_index.topk_search("pool_b_neg", q_m_emb, all_neg_mass, mass_window_da=None, k=256),
        "coc_neg": pre_coc["coc_neg"],
    }
    shared_topk_m0 = {
        k: (v[0][m0_pos_mask if "pos" in k else m0_neg_mask], v[1][m0_pos_mask if "pos" in k else m0_neg_mask])
        for k, v in shared_topk_all.items()
    }
    pot_single_exact, _, _ = PS.score_molecules_with_index(
        index=ref_index, scans=m0_scans, q_dreams_emb=q_d_emb[m0_pos_mask], q_ms2ds_emb=q_m_emb[m0_neg_mask],
        mol_shortlist_rows={m0: np.arange(len(m0_rows), dtype=np.int64)},
        keys_arr=keys_arr[m0_rows], fks_arr=fks_arr[m0_rows],
        smiles_by_row={i: smiles_by_row[int(r)] for i, r in enumerate(m0_rows)},
        hidden_pos_by_mol={m0: hid_pos_by_mol.get(m0, set())},
        hidden_keys_by_mol={m0: hid_keys_by_mol.get(m0, frozenset())},
        n_total_rows=len(m0_rows), coconut_weight_pos=0.20, coconut_weight_neg=0.25, dual_neg_weight=0.15,
        scan_tau_pos=0.05, scan_tau_neg=0.10, beta_df=(0.0, 2.0, 0.5), top_k_real=512, top_k_aux=256,
        precomputed_topk=shared_topk_m0,
    )
    batch_invariance_post_retrieval_diff = float(np.max(np.abs(pot_single_exact - prod_pot[m0_rows])))
    assert batch_invariance_post_retrieval_diff < 1e-14, f"Post-retrieval batch diff: {batch_invariance_post_retrieval_diff}"

    rec = {
        "schema_version": "w18b_c2a_v2_prod_parity/v1",
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "dataset": ENVEDA_DS,
        "mode": "noref",
        "tier": "up_to_16",
        "reference_signal": "v2_ABC_sep20_um3cm3_u16",
        "reference_artifact": "build/w18b_c2a_dreams_ana_v2/v2_candidate_pots.npz",
        "prod_config_template": "build/w18b_c2a_dreams_ana_v2/dreams_ana_v2_prod_config.json",
        "molecules": list(TARGET_ENVEDA_MOLS),
        "pool_counts": pool_counts,
        "offline_scales": scales,
        "recomputed_vs_npz_max_abs_diff": recomp_err,
        "champion_abc_parity": {
            "pool_ab_retrieval": "real ReferenceIndex.topk_search on int8 embeddings (top_k_real=512, top_k_aux=256)",
            "pool_c_retrieval": "precomputed Colab L4 FP32 top-256 neighbor tables (full 838k Pool C int8 not downloaded locally)",
            "coverage_exact_match": cov_exact,
            "covered_rows": overall_abc,
            "all_shortlist_rows": overall_all_rows,
            "per_molecule": per_mol_abc,
        },
        "real_only_ab_live_topk_parity": {
            "retrieval": "100% live ReferenceIndex.topk_search on int8 embeddings (precomputed_topk=None)",
            "coverage_exact_match": bool(np.array_equal(prod_ab_cov, ref_ab_cov_cat)),
            "covered_rows": overall_ab,
        },
        "batch_invariance_check": {
            "molecule_id": m0,
            "single_vs_5mol_live_sgemm_max_abs_diff": batch_invariance_max_diff,
            "single_vs_5mol_post_retrieval_max_abs_diff": batch_invariance_post_retrieval_diff,
            "exact_zero_statistical_dependence": batch_invariance_post_retrieval_diff < 1e-14,
        },
        "prod_scorer_info": prod_info,
        "seconds": round(time.time() - t0, 2),
    }
    REC_DIR.mkdir(parents=True, exist_ok=True)
    out_json = REC_DIR / "prod_parity.json"
    out_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

    log(
        f"CHAMPION A+B+C PARITY (5 Enveda mols, {overall_abc['n_rows']} covered rows): "
        f"Pearson r={overall_abc['pearson_r']:.7f}, Spearman rho={overall_abc['spearman_rho']:.7f}, "
        f"MAE={overall_abc['mae']:.7f}, max_abs={overall_abc['max_abs_diff']:.7f}, cov_exact={cov_exact}"
    )
    for mid, pm in per_mol_abc.items():
        log(f"  {mid} (pos={pm['n_pos']}, neg={pm['n_neg']}, cov={pm['n_covered_rows']}): r={pm['pearson_r']:.7f}, MAE={pm['mae']:.7f}, max_abs={pm['max_abs_diff']:.7f}")
    log(
        f"REAL-ONLY A+B LIVE TOPK PARITY ({overall_ab['n_rows']} covered rows): "
        f"Pearson r={overall_ab['pearson_r']:.7f}, MAE={overall_ab['mae']:.7f}"
    )
    log(
        f"BATCH INVARIANCE ({m0} 1-mol vs 5-mol): live_sgemm={batch_invariance_max_diff:.2e}, "
        f"post_retrieval={batch_invariance_post_retrieval_diff:.2e}"
    )
    log(f"Wrote {out_json} in {rec['seconds']}s")


if __name__ == "__main__":
    main()
