#!/usr/bin/env python3
"""Official S_sel orthogonal_scorecard.py audit for the Arm C champion `idf_armC_sqrt_mz_u16`
and its `F4_p05_mz05` component `idf_p05mz_w200_k12_u16`, merged cleanly with `s_sel_scorecards.json`
with full Holm-Bonferroni correction across ALL 9 tested signals!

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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import idf_modcos_engine as ENG  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import score_idf_ana as SC  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana.run_s_sel_scorecard import (  # noqa: E402
    EXP1_ROOT,
    FULL_CACHE,
    WORK_DIR,
    compute_correlations_and_exposure,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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

    ac_df = pd.read_parquet(EXP1_ROOT / "anacross_bundle" / "full_all_potentials.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "pot", "covered"])
    ac_df["orig_row"] = ac_df["orig_row"].astype(np.int64)
    u_k = U.rows[["dataset", "molecule_id", "key", "orig_row"]].copy()
    u_k["orig_row"] = u_k["orig_row"].astype(np.int64)
    m_ac = u_k.merge(ac_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one")
    ac_u = np.where(m_ac["covered"].fillna(False).to_numpy(dtype=bool), m_ac["pot"].to_numpy(dtype=np.float64), np.nan)

    dz = np.load(EXP1_ROOT / "candidate_pots.npz", allow_pickle=False)
    dreams_u3 = dz["routed_all_soft_m4neg_u3__nr_val"].astype(np.float64)[sl_idx_of_u]
    dreams_u16 = dz["routed_w200_soft_m4neg_u16__nr_val"].astype(np.float64)[sl_idx_of_u]
    dz.close()

    donors_df = OS.build_compat_null_donors(U).copy()
    donors_df["_slot"] = donors_df.groupby(["dataset", "molecule_id"]).cumcount()

    d_p05 = np.load(FULL_CACHE / "dev04_all_F4_p05_sqrt_noref.npz")
    nr_p05 = {k: d_p05[k] for k in d_p05.files}
    d_p05.close()
    d_mz = np.load(FULL_CACHE / "dev04_all_F4_p05_mz05_noref.npz")
    nr_mz = {k: d_mz[k] for k in d_mz.files}
    d_mz.close()

    fp_best = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
    bdf = (0.0, 1.5, 0.4)
    br_w200 = (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0))

    def _compute_null(pack, tier: str, km: int, stau: float) -> pd.DataFrame:
        parts = []
        for _slot, g_slot in donors_df.groupby("_slot", sort=True):
            dmap = {(str(r.dataset), str(r.molecule_id)): (str(r.dataset), str(r.donor_molecule_id)) for r in g_slot.itertuples(index=False)}
            out_n = store.score_packed(
                pack, branches=br_w200, fp_weights=fp_best, tier=tier,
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

    log("Computing exact P1 foreign-donor nulls for idf_p05mz_w200_k12_u16 & idf_armC_sqrt_mz_u16...")
    null_sqrt_u16 = _compute_null(nr_p05, "up_to_16", 12, 0.05)
    null_mz_u16 = _compute_null(nr_mz, "up_to_16", 12, 0.05)
    m_hyb = null_sqrt_u16.merge(null_mz_u16, on=[*OS.KEY_COLS, "donor_molecule_id"], suffixes=("_1", "_2"), how="inner")
    null_hyb_u16 = m_hyb[[*OS.KEY_COLS, "donor_molecule_id"]].copy()
    null_hyb_u16["score"] = 0.5 * m_hyb["score_1"].to_numpy(dtype=np.float64) + 0.5 * m_hyb["score_2"].to_numpy(dtype=np.float64)

    blind_df = U.rows[list(OS.KEY_COLS)].copy()
    blind_df["score"] = 0.0

    # Load existing 7-signal scorecard and add these 2 champion signals cleanly
    prev = json.loads((WORK_DIR / "s_sel_scorecards.json").read_text())
    scorecards = dict(prev["scorecards"])
    purity_diag = dict(prev["correlations_and_exposure"])

    pots_z = np.load(WORK_DIR / "candidate_pots.npz", allow_pickle=False)
    for sname, snull in [
        ("idf_p05mz_w200_k12_u16", null_mz_u16),
        ("idf_armC_sqrt_mz_u16", null_hyb_u16),
    ]:
        log(f"=== Official S_sel orthogonal_scorecard: {sname} ===")
        svals = pots_z[f"{sname}__nr_val"].astype(np.float64)[sl_idx_of_u]
        st_df = U.rows[list(OS.KEY_COLS)].copy()
        st_df["score"] = svals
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
        c_dr = purity_diag[sname]["correlations"].get("dreams_ana_u16", {}).get("pearson", float("nan"))
        log(
            f"  [{sname:24s}] go={g0['go']} axis_c={g0['axis_c_go']} purity={g0['purity']} | "
            f"Bfull={bf_u['point']:+.4f}[{bf_u['lo']:+.4f},{bf_u['hi']:+.4f}] "
            f"rn={bf_rn['point']:+.4f}[{bf_rn['lo']:+.4f},{bf_rn['hi']:+.4f}] Bspec={bs_u['point']:+.4f} | "
            f"P1_S*={p1_u['point']:+.4f}[{p1_u['lo']:+.4f},{p1_u['hi']:+.4f}] | "
            f"KO={ko['signal_np_eq_dnll']:+.4f} vs q95={ko['q95']:+.4f} (pass={ko['pass']}) | "
            f"r(raw/AC/Dr16)={c_ra:.3f}/{c_ac:.3f}/{c_dr:.3f}"
        )

    pots_z.close()
    holm = OS.apply_holm_gate(scorecards, alpha=0.05)
    log(f"9-family Holm gate summary: {json.dumps(holm, indent=2)}")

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
    (WORK_DIR / "s_sel_scorecards_final.json").write_text(json.dumps(out_sc, indent=2) + "\n")
    log(f"CHAMPION SCORECARDS COMPLETE in {out_sc['seconds']}s -> {WORK_DIR / 's_sel_scorecards_final.json'}")


if __name__ == "__main__":
    main()
