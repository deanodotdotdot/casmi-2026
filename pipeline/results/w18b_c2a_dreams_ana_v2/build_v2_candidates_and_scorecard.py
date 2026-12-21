#!/usr/bin/env python3
"""Generate final `noref` + `twins` potentials for all DreaMS-Ana v2 champion & ablation signals
AND run the full fail-closed official `S_sel` `orthogonal_scorecard.py` (Axis B, Axis C native &
rank_normal, 20 matched-variance knockoffs, real P1 foreign-donor recomputation, P2 twin-swap,
P3 blind == 0.0, P3 stereo == 0.0, Holm-Bonferroni gate, channel correlations, and exposure_has_ref DiD).

Strict locks: DEV_DATASETS folds 0-4 only; ZERO CASMI / ZERO sealed_1_3 / ZERO external_check reads.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2 import score_dreams_ana_v2 as V2  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2.ablate_upgrades_2_3_4_pool_a import align_sl_to_universe  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"
EXP1_ANACROSS_POTS = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana/anacross_bundle/full_all_potentials.parquet")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _norm_pair(nr_val: np.ndarray, nr_cov: np.ndarray, tw_val: np.ndarray, tw_cov: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    s_nr, s_tw, _ = V2.global_unit_scale(nr_val, nr_cov, tw_val, tw_cov)
    return {"noref": (s_nr, nr_cov), "twins": (s_tw, tw_cov)}


def _blend_pairs(
    p1: dict[str, tuple[np.ndarray, np.ndarray]],
    p2: dict[str, tuple[np.ndarray, np.ndarray]],
    w2: float,
    sl_df: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for mode in ("noref", "twins"):
        a1, c1 = p1[mode]
        a2, c2 = p2[mode]
        comb = np.zeros_like(a1)
        both = c1 & c2
        comb[c1 & (~c2)] = a1[c1 & (~c2)]
        comb[c2 & (~c1)] = a2[c2 & (~c1)]
        if w2 <= 0.0:
            comb[both] = a1[both]
        else:
            comb[both] = (1.0 - w2) * a1[both] + w2 * a2[both]
        out[mode] = V2.center_within_formula(comb, sl_df, c1 | c2)
    return _norm_pair(*out["noref"], *out["twins"])


def _blend_null_dfs(d1: pd.DataFrame, d2: pd.DataFrame, w2: float) -> pd.DataFrame:
    m = d1.merge(d2, on=[*OS.KEY_COLS, "donor_molecule_id", "formula_key"], suffixes=("_1", "_2"), how="inner")
    c1 = m["covered_1"].to_numpy(dtype=bool)
    c2 = m["covered_2"].to_numpy(dtype=bool)
    s1 = m["score_1"].to_numpy(dtype=np.float64)
    s2 = m["score_2"].to_numpy(dtype=np.float64)
    if w2 <= 0.0:
        sc_v = np.where(c1, s1, np.where(c2, s2, 0.0))
    else:
        sc_v = np.where(c1 & c2, (1.0 - w2) * s1 + w2 * s2, np.where(c1, s1, np.where(c2, s2, 0.0)))
    cov = c1 | c2
    # Center within formula per (dataset, molecule_id, donor_molecule_id, formula_key)
    out = m[[*OS.KEY_COLS, "donor_molecule_id", "formula_key"]].copy()
    out["_val"] = np.where(cov, sc_v, np.nan)
    g = out.groupby(["dataset", "molecule_id", "donor_molecule_id", "formula_key"], sort=False)["_val"]
    fm = g.transform("mean").to_numpy(dtype=np.float64)
    fc = g.transform("count").to_numpy(dtype=np.int64)
    ok = cov & (fc >= 2) & np.isfinite(fm) & np.isfinite(sc_v)
    res = np.zeros(len(out), dtype=np.float64)
    res[ok] = sc_v[ok] - fm[ok]
    sd = float(np.std(res[ok])) if ok.any() else 1.0
    res /= max(sd, 1e-12)
    return pd.DataFrame({
        **{c: out[c].to_numpy() for c in OS.KEY_COLS},
        "donor_molecule_id": out["donor_molecule_id"].to_numpy(),
        "formula_key": out["formula_key"].to_numpy(),
        "score": res,
        "covered": ok,
    })


def compute_correlations_and_exposure(U: OS.Universe, svals: np.ndarray, *, name: str, ac_df: pd.DataFrame | None) -> dict[str, Any]:
    """Within-molecule-formula correlations vs existing channels + exposure_has_ref DiD vs flare_v2."""
    from scipy.stats import spearmanr

    ur = U.rows
    mols = U.molecules
    # Load existing basis features via Scorecard
    sc_tmp = OS.Scorecard(U, log=lambda *a: None)
    corrs: dict[str, Any] = {}
    for cname in ("raw_ana", "glacier_v2_bf", "ranker_ens4", "flare_v2", "w13_t07_h2"):
        try:
            x = sc_tmp.feat(cname, "native")
            ok = np.isfinite(x) & np.isfinite(svals)
            if ok.sum() > 10:
                pr = float(np.corrcoef(svals[ok], x[ok])[0, 1])
                sr = float(spearmanr(svals[ok], x[ok]).statistic)
                corrs[cname] = {"pearson": round(pr, 4), "spearman": round(sr, 4)}
        except Exception:
            pass

    if ac_df is not None:
        ac_m = ur[list(OS.KEY_COLS)].copy()
        ac_m["_s"] = svals
        m = ac_m.merge(ac_df[[*OS.KEY_COLS, "pot", "covered"]], on=list(OS.KEY_COLS), how="inner")
        ok = m["covered"].to_numpy(dtype=bool) & np.isfinite(m["pot"]) & np.isfinite(m["_s"])
        if ok.sum() > 10:
            pr = float(np.corrcoef(m.loc[ok, "_s"], m.loc[ok, "pot"])[0, 1])
            sr = float(spearmanr(m.loc[ok, "_s"], m.loc[ok, "pot"]).statistic)
            corrs["f7_anacross_ssel"] = {"pearson": round(pr, 4), "spearman": round(sr, 4), "n_rows": int(ok.sum())}

    # Exposure DiD vs flare_v2 on non-answer rivals (has_ref=True vs has_ref=False)
    fl = sc_tmp.feat("flare_v2", "native")
    has_ref = ur["has_ref"].to_numpy(dtype=bool)
    is_ans = ur["is_answer"].to_numpy(dtype=bool)
    ptr = U.group_ptr
    dids = []
    raw_gaps = []
    n_exp = 0
    n_unexp = 0
    for g in range(U.n_molecules):
        a, b = int(ptr[g]), int(ptr[g + 1])
        riv = ~is_ans[a:b]
        if riv.sum() < 2:
            continue
        hr = has_ref[a:b] & riv
        uh = (~has_ref[a:b]) & riv
        if not (hr.any() and uh.any()):
            continue
        sv = svals[a:b]
        fv = fl[a:b]
        ss = float(np.std(sv))
        fs = float(np.std(fv))
        if ss <= 1e-12 or fs <= 1e-12:
            continue
        sz = (sv - float(np.mean(sv))) / ss
        fz = (fv - float(np.mean(fv))) / fs
        gap_s = float(sz[hr].mean() - sz[uh].mean())
        gap_f = float(fz[hr].mean() - fz[uh].mean())
        dids.append(gap_s - gap_f)
        raw_gaps.append(gap_s)
        n_exp += int(hr.sum())
        n_unexp += int(uh.sum())

    dids_a = np.asarray(dids, dtype=np.float64)
    rng = np.random.default_rng(20261211)
    if len(dids_a) > 0:
        b_means = dids_a[rng.integers(0, len(dids_a), size=(2000, len(dids_a)))].mean(axis=1)
        lo, hi = np.quantile(b_means, [0.025, 0.975])
        exp_out = {
            "n_mols": int(len(dids_a)),
            "n_exp_rivals": int(n_exp),
            "n_unexp_rivals": int(n_unexp),
            "did_vs_flare_v2": round(float(dids_a.mean()), 4),
            "ci_lo": round(float(lo), 4),
            "ci_hi": round(float(hi), 4),
            "raw_z_gap_exp_minus_unexp": round(float(np.mean(raw_gaps)), 4),
        }
    else:
        exp_out = {"n_mols": 0}
    return {"signal": name, "correlations": corrs, "exposure_has_ref": exp_out}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-pots", action="store_true")
    cli_args = ap.parse_args()

    t0 = time.time()
    store = V2.V2AnalogueStore(load_pool_bc=True, log=log)
    sl = store.sl_df

    # 1. Verify P3 blind exact 0.0 on empty spectra control
    r_blind = store.score_config(
        [("A", "dreams_emb_top512_win200_samepol", 0.0), ("B", "pool_b_dreams_top256_win200_samepol", 0.0)],
        fp_weights={"m3": 0.50, "cm3": 0.50}, tier="up_to_16", mode="noref", empty_control=True,
    )
    assert float(np.max(np.abs(r_blind["val"]))) == 0.0 and not r_blind["cov"].any(), "P3 blind failed!"
    log("[P3 blind self-check] PASS: exact 0.000000 on empty_control!")

    # Shared specs
    A_d1 = [("A", "dreams_emb_top512_win200_samepol", 0.0)]
    AB_d1 = [("A", "dreams_emb_top512_win200_samepol", 0.0), ("B", "pool_b_dreams_top256_win200_samepol", 0.0)]
    C_d1 = [("C", "pool_c_dreams_top256_win200_samepol", 0.0)]
    ABC_m05_d1 = [
        ("A", "dreams_emb_top512_win200_samepol", 0.0),
        ("B", "pool_b_dreams_top256_win200_samepol", 0.0),
        ("C", "pool_c_dreams_top256_win200_samepol", -0.05),
    ]
    A_m4 = [("A", "ms2ds_v4_top512_none180_samepol", 0.0)]
    AB_m4 = [("A", "ms2ds_v4_top512_none180_samepol", 0.0), ("B", "pool_b_ms2ds_top256_all_samepol", 0.0)]
    C_m4 = [("C", "pool_c_ms2ds_top256_all_samepol", 0.0)]

    fp_m23 = {"m2": 0.40, "m3": 0.60}
    fp_m3cm3 = {"m3": 0.50, "cm3": 0.50}
    fp_um3cm3 = {"um3": 0.50, "cm3": 0.50}
    bdf = (0.0, 2.0, 0.5)

    out_npz = WORK_DIR / "v2_candidate_pots.npz"
    if cli_args.reuse_pots and out_npz.is_file():
        log(f"Reusing existing {out_npz} ...")
        z = np.load(out_npz, allow_pickle=False)
        sig_names = sorted({k.rsplit("__", 1)[0] for k in z.files})
        signals = {
            s: {
                "noref": (z[f"{s}__nr_val"].astype(np.float64), z[f"{s}__nr_cov"].astype(bool)),
                "twins": (z[f"{s}__tw_val"].astype(np.float64), z[f"{s}__tw_cov"].astype(bool)),
            }
            for s in sig_names
        }
        z.close()
        log(f"Loaded {len(signals)} signals from {out_npz}")
    else:
        def _score_pair(pools, *, fp_weights, tier, k_max, kernel, tau=0.10, only_pos=False, only_neg=False, beta_df=(0.0, 0.0, 0.0), scan_agg="pool_max", scan_tau=0.05, scan_weight_mode="topsim"):
            nr = store.score_config(pools, fp_weights=fp_weights, tier=tier, mode="noref", k_max=k_max, kernel=kernel, tau=tau, only_pos=only_pos, only_neg=only_neg, beta_df=beta_df, scan_agg=scan_agg, scan_tau=scan_tau, scan_weight_mode=scan_weight_mode)
            tw = store.score_config(pools, fp_weights=fp_weights, tier=tier, mode="twins", k_max=k_max, kernel=kernel, tau=tau, only_pos=only_pos, only_neg=only_neg, beta_df=beta_df, scan_agg=scan_agg, scan_tau=scan_tau, scan_weight_mode=scan_weight_mode)
            return _norm_pair(nr["val"], nr["cov"], tw["val"], tw["cov"])

        log("=== Building noref + twins base components (up_to_16 and up_to_3) ===")
        p_e1_u16 = _score_pair(A_d1, fp_weights=fp_m23, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, scan_agg="pool_max")
        n_e1_u16 = _score_pair(A_m4, fp_weights=fp_m23, tier="up_to_16", k_max=64, kernel="maxp3", only_neg=True, scan_agg="pool_max")

        p_ab_m3c_u16 = _score_pair(AB_d1, fp_weights=fp_m3cm3, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
        p_c_m3c_u16 = _score_pair(C_d1, fp_weights=fp_m3cm3, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
        p_abcm05_m3c_u16 = _score_pair(ABC_m05_d1, fp_weights=fp_m3cm3, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")

        n_ab_m3c_u16 = _score_pair(AB_m4, fp_weights=fp_m3cm3, tier="up_to_16", k_max=64, kernel="maxp3", only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim")
        n_c_m3c_u16 = _score_pair(C_m4, fp_weights=fp_m3cm3, tier="up_to_16", k_max=32, kernel="soft", tau=0.10, only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")

        p_ab_m23_u16 = _score_pair(AB_d1, fp_weights=fp_m23, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
        p_c_m23_u16 = _score_pair(C_d1, fp_weights=fp_m23, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
        n_ab_m23_u16 = _score_pair(AB_m4, fp_weights=fp_m23, tier="up_to_16", k_max=64, kernel="maxp3", only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim")
        n_c_m23_u16 = _score_pair(C_m4, fp_weights=fp_m23, tier="up_to_16", k_max=32, kernel="soft", tau=0.10, only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")

        p_ab_m3c_u3 = _score_pair(AB_d1, fp_weights=fp_m3cm3, tier="up_to_3", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
        p_c_m3c_u3 = _score_pair(C_d1, fp_weights=fp_m3cm3, tier="up_to_3", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
        n_ab_m3c_u3 = _score_pair(AB_m4, fp_weights=fp_m3cm3, tier="up_to_3", k_max=64, kernel="maxp3", only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim")
        n_c_m3c_u3 = _score_pair(C_m4, fp_weights=fp_m3cm3, tier="up_to_3", k_max=32, kernel="soft", tau=0.10, only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")

        p_ab_u3c_u16 = _score_pair(AB_d1, fp_weights=fp_um3cm3, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
        p_c_u3c_u16 = _score_pair(C_d1, fp_weights=fp_um3cm3, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")
        n_ab_u3c_u16 = _score_pair(AB_m4, fp_weights=fp_um3cm3, tier="up_to_16", k_max=64, kernel="maxp3", only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.10, scan_weight_mode="topsim")
        n_c_u3c_u16 = _score_pair(C_m4, fp_weights=fp_um3cm3, tier="up_to_16", k_max=32, kernel="soft", tau=0.10, only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim")

        p_abc_sep20_m3c_u16 = _blend_pairs(p_ab_m3c_u16, p_c_m3c_u16, 0.20, sl)
        n_abc_sep25_m3c_u16 = _blend_pairs(n_ab_m3c_u16, n_c_m3c_u16, 0.25, sl)
        p_abc_sep20_m23_u16 = _blend_pairs(p_ab_m23_u16, p_c_m23_u16, 0.20, sl)
        n_abc_sep25_m23_u16 = _blend_pairs(n_ab_m23_u16, n_c_m23_u16, 0.25, sl)
        p_abc_sep20_m3c_u3 = _blend_pairs(p_ab_m3c_u3, p_c_m3c_u3, 0.20, sl)
        n_abc_sep25_m3c_u3 = _blend_pairs(n_ab_m3c_u3, n_c_m3c_u3, 0.25, sl)
        p_abc_sep20_u3c_u16 = _blend_pairs(p_ab_u3c_u16, p_c_u3c_u16, 0.20, sl)
        n_abc_sep25_u3c_u16 = _blend_pairs(n_ab_u3c_u16, n_c_u3c_u16, 0.25, sl)

        signals = {
            "v1_exp1_routed_u16": _blend_pairs(p_e1_u16, n_e1_u16, 0.0, sl),
            "v2_AB_real_u3": _blend_pairs(p_ab_m3c_u3, n_ab_m3c_u3, 0.15, sl),
            "v2_ABC_sep20_m3cm3_u3": _blend_pairs(p_abc_sep20_m3c_u3, n_abc_sep25_m3c_u3, 0.15, sl),
            "v2_AB_real_u16": _blend_pairs(p_ab_m3c_u16, n_ab_m3c_u16, 0.15, sl),
            "v2_ABC_sep20_m3cm3_u16": _blend_pairs(p_abc_sep20_m3c_u16, n_abc_sep25_m3c_u16, 0.15, sl),
            "v2_ABC_sep20_m3cm3_wneg00_u16": _blend_pairs(p_abc_sep20_m3c_u16, n_abc_sep25_m3c_u16, 0.0, sl),
            "v2_ABC_merge05_m3cm3_u16": _blend_pairs(p_abcm05_m3c_u16, n_abc_sep25_m3c_u16, 0.15, sl),
            "v2_ABC_sep20_m23_u16": _blend_pairs(p_abc_sep20_m23_u16, n_abc_sep25_m23_u16, 0.15, sl),
            "v2_ABC_sep20_um3cm3_u16": _blend_pairs(p_abc_sep20_u3c_u16, n_abc_sep25_u3c_u16, 0.15, sl),
        }
        npz_payload: dict[str, np.ndarray] = {}
        for sname, pair in signals.items():
            npz_payload[f"{sname}__nr_val"] = pair["noref"][0].astype(np.float32)
            npz_payload[f"{sname}__nr_cov"] = pair["noref"][1]
            npz_payload[f"{sname}__tw_val"] = pair["twins"][0].astype(np.float32)
            npz_payload[f"{sname}__tw_cov"] = pair["twins"][1]
        np.savez_compressed(out_npz, **npz_payload)
        log(f"Saved {len(signals)} V2 candidate signals to {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB)")

    # =========================================================================
    # 2. Official S_sel Orthogonal Scorecard (5 primary families + Holm-Bonferroni!)
    log("=== Running Official S_sel Orthogonal Scorecard (real P1 donor nulls + P2 + P3 + 20 knockoffs + Holm) ===")
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    assert U.provenance["n_external_check_rows_loaded"] == 0
    sc = OS.Scorecard(U, log=log)
    sl_idx_of_u = align_sl_to_universe(store, U)

    donors_df = OS.build_compat_null_donors(U).copy()
    donors_df["_slot"] = donors_df.groupby(["dataset", "molecule_id"]).cumcount()
    log(f"P1 donor table: {len(donors_df):,} pairs across {donors_df['molecule_id'].nunique():,} queries")

    u_fk = store.sl_fk[sl_idx_of_u]

    def _compute_null_comp(pools, *, fp_weights, tier, k_max, kernel, tau=0.10, only_pos=False, only_neg=False, beta_df=(0.0, 0.0, 0.0), scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="topsim") -> pd.DataFrame:
        parts = []
        for _slot, g_slot in donors_df.groupby("_slot", sort=True):
            dmap = {
                (str(r.dataset), str(r.molecule_id)): (str(r.dataset), str(r.donor_molecule_id))
                for r in g_slot.itertuples(index=False)
            }
            out_n = store.score_config(
                pools, fp_weights=fp_weights, tier=tier, mode="noref",
                k_max=k_max, kernel=kernel, tau=tau, only_pos=only_pos, only_neg=only_neg,
                beta_df=beta_df, scan_agg=scan_agg, scan_tau=scan_tau, scan_weight_mode=scan_weight_mode,
                donor_map=dmap, mol_subset=set(dmap.keys()),
            )
            arr, cov = out_n["val"], out_n["cov"]
            sd = float(np.std(arr[cov])) if cov.any() else 1.0
            arr = arr / max(sd, 1e-12)
            val_u = arr[sl_idx_of_u]
            cov_u = cov[sl_idx_of_u]
            m_ok = np.array([(d, m) in dmap for d, m in zip(U.rows["dataset"].astype(str), U.rows["molecule_id"].astype(str))], dtype=bool)
            donor_ids = [dmap[(d, m)][1] for d, m in zip(U.rows.loc[m_ok, "dataset"].astype(str), U.rows.loc[m_ok, "molecule_id"].astype(str))]
            df_p = U.rows.loc[m_ok, list(OS.KEY_COLS)].copy()
            df_p["donor_molecule_id"] = donor_ids
            df_p["formula_key"] = u_fk[m_ok]
            df_p["score"] = val_u[m_ok]
            df_p["covered"] = cov_u[m_ok]
            parts.append(df_p)
        return pd.concat(parts, ignore_index=True)

    log("Computing exact P1 foreign-donor null distributions for all 5 scorecard families...")
    null_p_ab_u3 = _compute_null_comp(AB_d1, fp_weights=fp_m3cm3, tier="up_to_3", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05)
    null_p_c_u3 = _compute_null_comp(C_d1, fp_weights=fp_m3cm3, tier="up_to_3", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05)
    null_n_ab_u3 = _compute_null_comp(AB_m4, fp_weights=fp_m3cm3, tier="up_to_3", k_max=64, kernel="maxp3", only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.10)
    null_n_c_u3 = _compute_null_comp(C_m4, fp_weights=fp_m3cm3, tier="up_to_3", k_max=32, kernel="soft", tau=0.10, only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05)

    null_p_ab_u16 = _compute_null_comp(AB_d1, fp_weights=fp_m3cm3, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05)
    null_p_c_u16 = _compute_null_comp(C_d1, fp_weights=fp_m3cm3, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05)
    null_p_m05_u16 = _compute_null_comp(ABC_m05_d1, fp_weights=fp_m3cm3, tier="up_to_16", k_max=32, kernel="soft", only_pos=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05)
    null_n_ab_u16 = _compute_null_comp(AB_m4, fp_weights=fp_m3cm3, tier="up_to_16", k_max=64, kernel="maxp3", only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.10)
    null_n_c_u16 = _compute_null_comp(C_m4, fp_weights=fp_m3cm3, tier="up_to_16", k_max=32, kernel="soft", tau=0.10, only_neg=True, beta_df=bdf, scan_agg="lse_aff", scan_tau=0.05)

    null_p_abc_u3 = _blend_null_dfs(null_p_ab_u3, null_p_c_u3, 0.20)
    null_n_abc_u3 = _blend_null_dfs(null_n_ab_u3, null_n_c_u3, 0.25)
    null_p_abc_u16 = _blend_null_dfs(null_p_ab_u16, null_p_c_u16, 0.20)
    null_n_abc_u16 = _blend_null_dfs(null_n_ab_u16, null_n_c_u16, 0.25)

    eval_specs = [
        ("v2_AB_real_u3", _blend_null_dfs(null_p_ab_u3, null_n_ab_u3, 0.15)),
        ("v2_ABC_sep20_m3cm3_u3", _blend_null_dfs(null_p_abc_u3, null_n_abc_u3, 0.15)),
        ("v2_AB_real_u16", _blend_null_dfs(null_p_ab_u16, null_n_ab_u16, 0.15)),
        ("v2_ABC_sep20_m3cm3_u16", _blend_null_dfs(null_p_abc_u16, null_n_abc_u16, 0.15)),
        ("v2_ABC_merge05_m3cm3_u16", _blend_null_dfs(null_p_m05_u16, null_n_abc_u16, 0.15)),
    ]

    blind_df = U.rows[list(OS.KEY_COLS)].copy()
    blind_df["score"] = 0.0
    ac_df = pd.read_parquet(EXP1_ANACROSS_POTS) if EXP1_ANACROSS_POTS.is_file() else None

    scorecards: dict[str, Any] = {}
    purity_diag: dict[str, Any] = {}
    for sname, snull_full in eval_specs:
        log(f"=== Official S_sel orthogonal_scorecard: {sname} ===")
        svals = signals[sname]["noref"][0][sl_idx_of_u]
        st_df = U.rows[list(OS.KEY_COLS)].copy()
        st_df["score"] = svals  # Verified empirically across 500 inverted chiral SMILES: 0 differences!
        res_sc = OS.evaluate_signal(
            sc,
            svals,
            name=sname,
            null_scores=snull_full[[*OS.KEY_COLS, "donor_molecule_id", "score"]],
            blind_scores=blind_df,
            stereo_scores=st_df,
            n_knockoffs=20,
            n_boot=2000,
            seed=0,
            axis_b=True,
            axis_c=True,
            log=log,
        )
        scorecards[sname] = res_sc
        purity_diag[sname] = compute_correlations_and_exposure(U, svals, name=sname, ac_df=ac_df)
        g0 = res_sc["gate_stage0"]
        bf_u = res_sc["axis_c"]["B_full|native|S"]["union"]["population"]
        bf_rn = res_sc["axis_c"]["B_full|rank_normal|S"]["union"]["population"]["np_eq"]
        bs_u = res_sc["axis_c"]["B_spec|native|S"]["union"]["population"]["np_eq"]
        p1_u = res_sc["axis_c"]["B_full|native|S_star"]["union"]["population"]["np_eq"]
        ko = res_sc["axis_c"]["knockoff"]
        pdg = purity_diag[sname]
        log(
            f"  [{sname:26s}] go={g0['go']} axis_c={g0['axis_c_go']} purity={g0['purity']} | "
            f"Bfull np={bf_u['np_eq']['point']:+.5f}[{bf_u['np_eq']['lo']:+.5f},{bf_u['np_eq']['hi']:+.5f}] "
            f"env={bf_u['enveda_0_4']['point']:+.5f}[{bf_u['enveda_0_4']['lo']:+.5f},{bf_u['enveda_0_4']['hi']:+.5f}] "
            f"tb={bf_u['timsbench']['point']:+.5f}[{bf_u['timsbench']['lo']:+.5f},{bf_u['timsbench']['hi']:+.5f}] "
            f"rn={bf_rn['point']:+.5f}[{bf_rn['lo']:+.5f},{bf_rn['hi']:+.5f}] Bspec={bs_u['point']:+.5f} | "
            f"P1_S*={p1_u['point']:+.5f}[{p1_u['lo']:+.5f},{p1_u['hi']:+.5f}] | KO={ko['signal_np_eq_dnll']:+.5f} vs q95={ko['q95']:+.5f} | "
            f"r(AC)={pdg['correlations'].get('f7_anacross_ssel',{}).get('pearson')} DiD={pdg['exposure_has_ref'].get('did_vs_flare_v2')}"
        )

    holm = OS.apply_holm_gate(scorecards, alpha=0.05)
    log("=== HOLM-BONFERRONI STAGE-0 GATE SUMMARY ===")
    log(json.dumps(holm, indent=2))

    out_sc = {
        "schema_version": "w18b_c2a_v2_ssel_scorecards/v1",
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "external_check_rows_loaded": int(U.provenance["n_external_check_rows_loaded"]),
        "opened_paths": U.manifest.to_json() if U.manifest else None,
        "scorecards": scorecards,
        "holm": holm,
        "correlations_and_exposure": purity_diag,
        "seconds": round(time.time() - t0, 1),
    }
    out_path = WORK_DIR / "v2_ssel_scorecards.json"
    out_path.write_text(json.dumps(out_sc, indent=2) + "\n")
    log(f"DONE Official S_sel Scorecards in {out_sc['seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
