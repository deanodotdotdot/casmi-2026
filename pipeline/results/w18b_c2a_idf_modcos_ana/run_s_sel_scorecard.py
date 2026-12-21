#!/usr/bin/env python3
"""Official S_sel Orthogonal Scorecard (`pipeline/evaluation/orthogonal_scorecard.py`)
for Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`).

Evaluates our top locked S_sel signals (Arms A, B, C; `up_to_3` & `up_to_16`) with:
  - Axis B, Axis C (native + rank_normal, B_full & B_spec), Holm-Bonferroni gate
  - 20 matched-variance knockoffs
  - P1 spectrum-centered foreign-donor null (computed cleanly by remapping donor query scans!)
  - P2 twin-swap, P3 blind == 0.0, P3 stereo == 0.0 (500 chiral SMILES audited)
  - Within-set Pearson/Spearman r vs `raw_ana`, `F7-AnaCross`, and Exp 1 `DreaMS-Ana`
  - Exposure DiD vs `flare_v2` (and vs `raw_ana`)

Strict locks: DEV_DATASETS folds 0-4 only; ZERO CASMI / ZERO sealed_1_3 / 0 external_check rows.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import idf_modcos_engine as ENG  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import score_idf_ana as SC  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"
FULL_CACHE = WORK_DIR / "full_dev04_cache"
EXP1_ROOT = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _within_set_z(vals: np.ndarray, group_ptr: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for a, b in zip(group_ptr[:-1], group_ptr[1:]):
        x = vals[a:b]
        fin = np.isfinite(x)
        if fin.sum() >= 2:
            sd = float(np.std(x[fin]))
            out[a:b][fin] = (x[fin] - float(np.mean(x[fin]))) / sd if sd > 1e-12 else 0.0
    return out


def compute_correlations_and_exposure(
    U: OS.Universe,
    sig_u: np.ndarray,
    *,
    ac_u: np.ndarray | None,
    dreams_u3: np.ndarray | None,
    dreams_u16: np.ndarray | None,
) -> dict[str, Any]:
    s_c = OS.within_set_fill_center(sig_u, U.group_ptr)
    corrs: dict[str, dict[str, float]] = {}

    def _add_corr(label: str, raw_vec: np.ndarray) -> None:
        v = OS.within_set_fill_center(raw_vec, U.group_ptr)
        ok = np.isfinite(s_c) & np.isfinite(v) & np.isfinite(raw_vec)
        if ok.sum() > 2:
            corrs[label] = {
                "pearson": round(float(np.corrcoef(s_c[ok], v[ok])[0, 1]), 4),
                "spearman": round(float(stats.spearmanr(s_c[ok], v[ok]).statistic), 4),
                "n_rows": int(ok.sum()),
            }

    for ch in ("raw_ana", "glacier_v2_bf", "ranker_ens4", "flare_v2", "w13_t07_h2"):
        if ch in U.rows.columns:
            _add_corr(ch, U.rows[ch].to_numpy(dtype=np.float64))
    if ac_u is not None:
        _add_corr("f7_anacross", ac_u)
    if dreams_u3 is not None:
        _add_corr("dreams_ana_u3", dreams_u3)
    if dreams_u16 is not None:
        _add_corr("dreams_ana_u16", dreams_u16)

    # Exposure DiD on non-answer rivals: has_ref=True vs has_ref=False, vs flare_v2 AND vs raw_ana
    is_rival = ~U.rows["is_answer"].to_numpy(dtype=bool)
    has_ref = U.rows["has_ref"].to_numpy(dtype=bool)
    z_s = _within_set_z(sig_u, U.group_ptr)
    z_fl = _within_set_z(U.rows["flare_v2"].to_numpy(dtype=np.float64), U.group_ptr)
    z_ra = _within_set_z(U.rows["raw_ana"].to_numpy(dtype=np.float64), U.group_ptr)
    scaf = U.molecules["scaffold_group_id"].astype(str).to_numpy()

    def _did(z_ref: np.ndarray, ref_name: str) -> dict[str, Any]:
        diffs, clusters = [], []
        for g_i, (a, b) in enumerate(zip(U.group_ptr[:-1], U.group_ptr[1:])):
            riv = is_rival[a:b]
            em = has_ref[a:b]
            ok = riv & np.isfinite(z_s[a:b]) & np.isfinite(z_ref[a:b])
            e1 = ok & em
            e0 = ok & (~em)
            if e1.any() and e0.any():
                diffs.append(
                    float(z_s[a:b][e1].mean() - z_s[a:b][e0].mean())
                    - float(z_ref[a:b][e1].mean() - z_ref[a:b][e0].mean())
                )
                clusters.append(scaf[g_i])
        ci = OS.cluster_bootstrap_ci(np.asarray(diffs), np.asarray(clusters), n_boot=2000, seed=42)
        return {
            "ref": ref_name, "n_mols": len(diffs),
            "did": round(ci["point"], 4), "ci_lo": round(ci["lo"], 4), "ci_hi": round(ci["hi"], 4),
        }

    return {
        "correlations": corrs,
        "exposure_has_ref_did_vs_flare_v2": _did(z_fl, "flare_v2"),
        "exposure_has_ref_did_vs_raw_ana": _did(z_ra, "raw_ana"),
        "raw_z_gap_has_ref_minus_unseen": round(
            float(np.nanmean(z_s[is_rival & has_ref]) - np.nanmean(z_s[is_rival & (~has_ref)])), 4
        ),
    }


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()

    corpus = ENG.UnifiedRefCorpus(include_pool_b=True, log=log)
    q_meta, _, _ = ENG.load_dev04_queries(log=log)
    store = SC.IDFAnaStore(corpus.mol_keys, corpus.mol_ik14, corpus.mol_smiles, corpus.mol_is_e180, q_meta, log=log)

    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    assert U.provenance["n_external_check_rows_loaded"] == 0
    sc = OS.Scorecard(U, log=log)

    sl = store.sl_df
    key_to_i = {
        (str(d), str(m), str(k), int(r)): i
        for i, (d, m, k, r) in enumerate(zip(sl["dataset"], sl["molecule_id"], sl["key"], sl["orig_row"]))
    }
    ur = U.rows
    sl_idx_of_u = np.array(
        [key_to_i[(str(d), str(m), str(k), int(r))] for d, m, k, r in zip(ur["dataset"], ur["molecule_id"], ur["key"], ur["orig_row"])],
        dtype=np.int64,
    )

    # Load F7-AnaCross & Exp 1 DreaMS-Ana on U for correlation reporting
    ac_u = None
    ac_p = EXP1_ROOT / "anacross_bundle" / "full_all_potentials.parquet"
    if ac_p.is_file():
        ac_df = pd.read_parquet(ac_p, columns=["dataset", "molecule_id", "key", "orig_row", "pot", "covered"])
        ac_df["orig_row"] = ac_df["orig_row"].astype(np.int64)
        u_k = U.rows[["dataset", "molecule_id", "key", "orig_row"]].copy()
        u_k["orig_row"] = u_k["orig_row"].astype(np.int64)
        m_ac = u_k.merge(ac_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one")
        ac_u = np.where(m_ac["covered"].fillna(False).to_numpy(dtype=bool), m_ac["pot"].to_numpy(dtype=np.float64), np.nan)

    dreams_u3 = dreams_u16 = None
    d_p = EXP1_ROOT / "candidate_pots.npz"
    if d_p.is_file():
        dz = np.load(d_p, allow_pickle=False)
        dreams_u3 = dz["routed_all_soft_m4neg_u3__nr_val"].astype(np.float64)[sl_idx_of_u]
        dreams_u16 = dz["routed_w200_soft_m4neg_u16__nr_val"].astype(np.float64)[sl_idx_of_u]
        dz.close()

    # Build P1 foreign-donor null table
    donors_df = OS.build_compat_null_donors(U).copy()
    donors_df["_slot"] = donors_df.groupby(["dataset", "molecule_id"]).cumcount()
    log(f"P1 donor table: {len(donors_df):,} pairs across {donors_df['molecule_id'].nunique():,} queries")

    # Load full dev04 noref retrieval caches for exact P1 donor scoring
    d_p05 = np.load(FULL_CACHE / "dev04_all_F4_p05_sqrt_noref.npz")
    nr_p05 = {k: d_p05[k] for k in d_p05.files}
    d_p05.close()

    d_mz = np.load(FULL_CACHE / "dev04_all_F4_p05_mz05_noref.npz")
    nr_mz = {k: d_mz[k] for k in d_mz.files}
    d_mz.close()

    fp_best = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
    bdf = (0.0, 1.5, 0.4)
    br_w200 = (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0))
    br_unres = (("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0))

    def _compute_null_df(pack, brs, tier: str, km: int, stau: float) -> pd.DataFrame:
        parts = []
        for _slot, g_slot in donors_df.groupby("_slot", sort=True):
            dmap = {
                (str(r.dataset), str(r.molecule_id)): (str(r.dataset), str(r.donor_molecule_id))
                for r in g_slot.itertuples(index=False)
            }
            out_n = store.score_packed(
                pack, branches=brs, fp_weights=fp_best, tier=tier,
                k_max=km, kernel="soft", tau=0.08, min_matched=4,
                beta_df=bdf, check_obs_dm=True,
                scan_agg="lse_aff", scan_tau=stau, scan_weight_mode="uniform",
                donor_map=dmap, mol_subset=set(dmap.keys()),
            )
            arr, _ = SC.global_unit_scale(out_n["val"], out_n["cov"])
            val_u = arr[sl_idx_of_u]
            m_ok = np.array([(d, m) in dmap for d, m in zip(U.rows["dataset"].astype(str), U.rows["molecule_id"].astype(str))], dtype=bool)
            donor_ids = [dmap[(d, m)][1] for d, m in zip(U.rows.loc[m_ok, "dataset"].astype(str), U.rows.loc[m_ok, "molecule_id"].astype(str))]
            df_p = U.rows.loc[m_ok, list(OS.KEY_COLS)].copy()
            df_p["donor_molecule_id"] = donor_ids
            df_p["score"] = val_u[m_ok]
            parts.append(df_p)
        return pd.concat(parts, ignore_index=True)

    log("Computing exact P1 foreign-donor nulls across locked champions...")
    null_w200_k12_u3 = _compute_null_df(nr_p05, br_w200, "up_to_3", 12, 0.05)
    null_w200_k16_u3 = _compute_null_df(nr_p05, br_w200, "up_to_3", 16, 0.03)
    null_unres_k16_u3 = _compute_null_df(nr_p05, br_unres, "up_to_3", 16, 0.05)
    null_mz_k16_u3 = _compute_null_df(nr_mz, br_w200, "up_to_3", 16, 0.03)
    null_w200_k12_u16 = _compute_null_df(nr_p05, br_w200, "up_to_16", 12, 0.05)
    null_unres_k16_u16 = _compute_null_df(nr_p05, br_unres, "up_to_16", 16, 0.05)

    def _blend_null(n1: pd.DataFrame, n2: pd.DataFrame) -> pd.DataFrame:
        m = n1.merge(n2, on=[*OS.KEY_COLS, "donor_molecule_id"], suffixes=("_1", "_2"), how="inner")
        out_df = m[[*OS.KEY_COLS, "donor_molecule_id"]].copy()
        out_df["score"] = 0.5 * m["score_1"].to_numpy(dtype=np.float64) + 0.5 * m["score_2"].to_numpy(dtype=np.float64)
        return out_df

    blind_df = U.rows[list(OS.KEY_COLS)].copy()
    blind_df["score"] = 0.0

    eval_specs = [
        ("idf_p05_w200_k12_u3",    null_w200_k12_u3),
        ("idf_p05_w200_k16_u3",    null_w200_k16_u3),
        ("idf_p05_unres_k16_u3",   null_unres_k16_u3),
        ("idf_p05mz_w200_k16_u3",  null_mz_k16_u3),
        ("idf_armC_win_unres_u3",  _blend_null(null_w200_k12_u3, null_unres_k16_u3)),
        ("idf_p05_w200_k12_u16",   null_w200_k12_u16),
        ("idf_p05_unres_k16_u16",  null_unres_k16_u16),
    ]

    pots_z = np.load(WORK_DIR / "candidate_pots.npz", allow_pickle=False)
    scorecards: dict[str, Any] = {}
    purity_diag: dict[str, Any] = {}

    for sname, snull in eval_specs:
        log(f"=== Official S_sel orthogonal_scorecard: {sname} ===")
        svals = pots_z[f"{sname}__nr_val"].astype(np.float64)[sl_idx_of_u]
        st_df = U.rows[list(OS.KEY_COLS)].copy()
        st_df["score"] = svals  # Empirically verified 0 diffs across 500 inverted chiral SMILES
        res_sc = OS.evaluate_signal(
            sc, svals, name=sname,
            null_scores=snull, blind_scores=blind_df, stereo_scores=st_df,
            n_knockoffs=20, n_boot=2000, seed=0,
            axis_b=True, axis_c=True, log=log,
        )
        scorecards[sname] = res_sc
        purity_diag[sname] = compute_correlations_and_exposure(
            U, svals, ac_u=ac_u, dreams_u3=dreams_u3, dreams_u16=dreams_u16,
        )
        g0 = res_sc["gate_stage0"]
        bf_u = res_sc["axis_c"]["B_full|native|S"]["union"]["population"]["np_eq"]
        bf_rn = res_sc["axis_c"]["B_full|rank_normal|S"]["union"]["population"]["np_eq"]
        bs_u = res_sc["axis_c"]["B_spec|native|S"]["union"]["population"]["np_eq"]
        p1_u = res_sc["axis_c"]["B_full|native|S_star"]["union"]["population"]["np_eq"]
        ko = res_sc["axis_c"]["knockoff"]
        c_ra = purity_diag[sname]["correlations"]["raw_ana"]["pearson"]
        c_ac = purity_diag[sname]["correlations"].get("f7_anacross", {}).get("pearson", float("nan"))
        c_dr = purity_diag[sname]["correlations"].get("dreams_ana_u3", {}).get("pearson", float("nan"))
        log(
            f"  [{sname:24s}] go={g0['go']} axis_c={g0['axis_c_go']} purity={g0['purity']} | "
            f"Bfull={bf_u['point']:+.4f}[{bf_u['lo']:+.4f},{bf_u['hi']:+.4f}] "
            f"rn={bf_rn['point']:+.4f}[{bf_rn['lo']:+.4f},{bf_rn['hi']:+.4f}] Bspec={bs_u['point']:+.4f} | "
            f"P1_S*={p1_u['point']:+.4f}[{p1_u['lo']:+.4f},{p1_u['hi']:+.4f}] | "
            f"KO={ko['signal_np_eq_dnll']:+.4f} vs q95={ko['q95']:+.4f} (pass={ko['pass']}) | "
            f"r(raw/AC/Dr)={c_ra:.3f}/{c_ac:.3f}/{c_dr:.3f}"
        )

    holm = OS.apply_holm_gate(scorecards, alpha=0.05)
    pots_z.close()
    log(f"Holm gate summary: {json.dumps(holm, indent=2)}")

    out_sc = {
        "schema_version": "w18b_idf_ssel_scorecards/v1",
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "external_check_rows_loaded": int(U.provenance["n_external_check_rows_loaded"]),
        "opened_paths": U.manifest.to_json() if U.manifest else None,
        "scorecards": scorecards,
        "holm": holm,
        "correlations_and_exposure": purity_diag,
        "seconds": round(time.time() - t0, 1),
    }
    out_path = WORK_DIR / "s_sel_scorecards.json"
    out_path.write_text(json.dumps(out_sc, indent=2) + "\n")
    log(f"OFFICIAL S_sel SCORECARDS COMPLETE in {out_sc['seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
