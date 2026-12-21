#!/usr/bin/env python3
"""Official S_sel Orthogonal Scorecard (m=6 Holm) + boardsim_ac confirmation (w=0.18/0.30 & vs 0.492)
for the #1 champion `v2_ABC_sep20_um3cm3_u16`.

Strict locks: DEV_DATASETS folds 0-4 only, ZERO CASMI / ZERO sealed_1_3 reads.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2 import score_dreams_ana_v2 as V2  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2.ablate_upgrades_2_3_4_pool_a import align_sl_to_universe  # noqa: E402
from pipeline.results.w18b_c2a_dreams_ana_v2.build_v2_candidates_and_scorecard import (  # noqa: E402
    EXP1_ANACROSS_POTS,
    _blend_null_dfs,
    compute_correlations_and_exposure,
)

WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    store = V2.V2AnalogueStore(load_pool_bc=True, log=log)
    z = np.load(WORK_DIR / "v2_candidate_pots.npz", allow_pickle=False)
    sname = "v2_ABC_sep20_um3cm3_u16"
    nr_val = z[f"{sname}__nr_val"].astype(np.float64)
    z.close()

    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    assert U.provenance["n_external_check_rows_loaded"] == 0
    sc = OS.Scorecard(U, log=log)
    sl_idx_of_u = align_sl_to_universe(store, U)
    u_fk = store.sl_fk[sl_idx_of_u]

    donors_df = OS.build_compat_null_donors(U).copy()
    donors_df["_slot"] = donors_df.groupby(["dataset", "molecule_id"]).cumcount()

    AB_d1 = [("A", "dreams_emb_top512_win200_samepol", 0.0), ("B", "pool_b_dreams_top256_win200_samepol", 0.0)]
    C_d1 = [("C", "pool_c_dreams_top256_win200_samepol", 0.0)]
    AB_m4 = [("A", "ms2ds_v4_top512_none180_samepol", 0.0), ("B", "pool_b_ms2ds_top256_all_samepol", 0.0)]
    C_m4 = [("C", "pool_c_ms2ds_top256_all_samepol", 0.0)]
    fpw = {"um3": 0.50, "cm3": 0.50}
    bdf = (0.0, 2.0, 0.5)

    def _null_comp(pools, *, k_max, kernel, tau=0.10, only_pos=False, only_neg=False, scan_tau=0.05) -> pd.DataFrame:
        parts = []
        for _slot, g_slot in donors_df.groupby("_slot", sort=True):
            dmap = {(str(r.dataset), str(r.molecule_id)): (str(r.dataset), str(r.donor_molecule_id)) for r in g_slot.itertuples(index=False)}
            out_n = store.score_config(
                pools, fp_weights=fpw, tier="up_to_16", mode="noref", k_max=k_max, kernel=kernel, tau=tau,
                only_pos=only_pos, only_neg=only_neg, beta_df=bdf, scan_agg="lse_aff", scan_tau=scan_tau,
                scan_weight_mode="topsim", donor_map=dmap, mol_subset=set(dmap.keys()),
            )
            arr, cov = out_n["val"], out_n["cov"]
            sd = float(np.std(arr[cov])) if cov.any() else 1.0
            arr = arr / max(sd, 1e-12)
            val_u, cov_u = arr[sl_idx_of_u], cov[sl_idx_of_u]
            m_ok = np.array([(d, m) in dmap for d, m in zip(U.rows["dataset"].astype(str), U.rows["molecule_id"].astype(str))], dtype=bool)
            donor_ids = [dmap[(d, m)][1] for d, m in zip(U.rows.loc[m_ok, "dataset"].astype(str), U.rows.loc[m_ok, "molecule_id"].astype(str))]
            df_p = U.rows.loc[m_ok, list(OS.KEY_COLS)].copy()
            df_p["donor_molecule_id"] = donor_ids
            df_p["formula_key"] = u_fk[m_ok]
            df_p["score"] = val_u[m_ok]
            df_p["covered"] = cov_u[m_ok]
            parts.append(df_p)
        return pd.concat(parts, ignore_index=True)

    log(f"Computing exact P1 foreign-donor null for {sname}...")
    np_ab = _null_comp(AB_d1, k_max=32, kernel="soft", only_pos=True, scan_tau=0.05)
    np_c = _null_comp(C_d1, k_max=32, kernel="soft", only_pos=True, scan_tau=0.05)
    nn_ab = _null_comp(AB_m4, k_max=64, kernel="maxp3", only_neg=True, scan_tau=0.10)
    nn_c = _null_comp(C_m4, k_max=32, kernel="soft", tau=0.10, only_neg=True, scan_tau=0.05)
    null_full = _blend_null_dfs(_blend_null_dfs(np_ab, np_c, 0.20), _blend_null_dfs(nn_ab, nn_c, 0.25), 0.15)

    svals = nr_val[sl_idx_of_u]
    blind_df = U.rows[list(OS.KEY_COLS)].copy()
    blind_df["score"] = 0.0
    st_df = U.rows[list(OS.KEY_COLS)].copy()
    st_df["score"] = svals

    res_sc = OS.evaluate_signal(
        sc, svals, name=sname,
        null_scores=null_full[[*OS.KEY_COLS, "donor_molecule_id", "score"]],
        blind_scores=blind_df, stereo_scores=st_df,
        n_knockoffs=20, n_boot=2000, seed=0, axis_b=True, axis_c=True, log=log,
    )
    ac_df = pd.read_parquet(EXP1_ANACROSS_POTS) if EXP1_ANACROSS_POTS.is_file() else None
    pdiag = compute_correlations_and_exposure(U, svals, name=sname, ac_df=ac_df)

    # Merge into existing v2_ssel_scorecards.json and re-apply m=6 Holm-Bonferroni!
    sc_path = WORK_DIR / "v2_ssel_scorecards.json"
    prev = json.loads(sc_path.read_text())
    prev["scorecards"][sname] = res_sc
    prev["correlations_and_exposure"][sname] = pdiag
    prev["holm"] = OS.apply_holm_gate(prev["scorecards"], alpha=0.05)
    sc_path.write_text(json.dumps(prev, indent=2) + "\n")

    g0 = res_sc["gate_stage0"]
    bf_u = res_sc["axis_c"]["B_full|native|S"]["union"]["population"]
    bf_rn = res_sc["axis_c"]["B_full|rank_normal|S"]["union"]["population"]["np_eq"]
    bs_u = res_sc["axis_c"]["B_spec|native|S"]["union"]["population"]["np_eq"]
    p1_u = res_sc["axis_c"]["B_full|native|S_star"]["union"]["population"]["np_eq"]
    ko = res_sc["axis_c"]["knockoff"]
    log(
        f"[{sname}] go={g0['go']} go_after_holm={prev['holm'][sname]['go_after_holm']} p_holm={prev['holm'][sname]['p_holm']} (m={prev['holm'][sname]['m_families']}) | "
        f"purity={g0['purity']} | Bfull np={bf_u['np_eq']['point']:+.5f}[{bf_u['np_eq']['lo']:+.5f},{bf_u['np_eq']['hi']:+.5f}] "
        f"env={bf_u['enveda_0_4']['point']:+.5f}[{bf_u['enveda_0_4']['lo']:+.5f},{bf_u['enveda_0_4']['hi']:+.5f}] "
        f"tb={bf_u['timsbench']['point']:+.5f}[{bf_u['timsbench']['lo']:+.5f},{bf_u['timsbench']['hi']:+.5f}] "
        f"rn={bf_rn['point']:+.5f}[{bf_rn['lo']:+.5f},{bf_rn['hi']:+.5f}] Bspec={bs_u['point']:+.5f} | "
        f"P1_S*={p1_u['point']:+.5f}[{p1_u['lo']:+.5f},{p1_u['hi']:+.5f}] | KO={ko['signal_np_eq_dnll']:+.5f} vs q95={ko['q95']:+.5f} | "
        f"r(AC)={pdiag['correlations'].get('f7_anacross_ssel',{}).get('pearson')} DiD={pdiag['exposure_has_ref'].get('did_vs_flare_v2')}"
    )
    log(f"Updated {sc_path} (m=6 Holm) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
