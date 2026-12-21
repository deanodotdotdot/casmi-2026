#!/usr/bin/env python3
"""Quick 60s scientific diagnostic on S_sel (up_to_3) to isolate:
  1. Why task-97 p=0.5 ent hit +0.06127 (env +0.04026) while task-115 p=0.5 min(gf,gn) hit env +0.02571:
     Test clean IDF formulations:
       - F1: Pure Fragment-IDF only (no min(gf,gn) penalty on shifted matches; alpha=100)
       - F2: Capped Fragment-IDF (df floored at 300 so df=0 noise NEVER beats quercetin df=358!)
       - F3: Exact task-97 formula (direct=gf, shifted=gn, Z=max(gf,gn), alpha=1)
       - F4: Gentle IDF + small-NL suppression (suppress ONLY ubiquitous NL df>5000 like -H2O/-CO2)
  2. Complementarity of already-cached p=0.0 + p=0.5 + p=1.0 + mz05 on S_sel!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import idf_modcos_engine as ENG  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import score_idf_ana as SC  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"
CACHE_DIR = WORK_DIR / "ssel_cache"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()

    corpus = ENG.UnifiedRefCorpus(include_pool_b=True, log=log)
    q_meta, mz_list, it_list = ENG.load_dev04_queries(log=log)
    store = SC.IDFAnaStore(corpus.mol_keys, corpus.mol_ik14, corpus.mol_smiles, corpus.mol_is_e180, q_meta, log=log)
    ev = SC.FastSSelEvaluator(store)

    in_sel = np.array([(str(d), str(m)) in ev.sel_mols for d, m in zip(q_meta["dataset"], q_meta["molecule_id"])], dtype=bool)
    q_sel_u3 = np.flatnonzero((q_meta["tier"] == "up_to_3").to_numpy() & q_meta["usable_monomer"].to_numpy(dtype=bool) & in_sel)

    fp_std = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}

    # --- Part 1: Complementarity of cached Stage A configs (runs in ~15s!) ---
    log("=== Part 1: Complementarity & Blending of Cached Stage A Retrieval Configs ===")
    cached = {}
    for cname in ("p00_sqrt_01_all", "p025_sqrt_01_all", "p05_sqrt_01_all", "p075_sqrt_01_all", "p10_sqrt_01_all", "p05_mz05_01_all", "p05_sqrt_01_ne180"):
        d = np.load(CACHE_DIR / f"ssel_u3_{cname}.npz")
        cached[cname] = {k: d[k] for k in d.files}
        d.close()

    # Check single signals and pairwise standardized blends
    sigs = {}
    for label, cname, brs, mdm in [
        ("p00_w200_cos",    "p00_sqrt_01_all",   (("win_cos", "cos", 0.0),),  None),
        ("p00_w400_ent",    "p00_sqrt_01_all",   (("wide_ent", "ent", 0.0),), 400.0),
        ("p05_w200_ent",    "p05_sqrt_01_all",   (("win_ent", "ent", 0.0),),  None),
        ("p05_ne_w200_ent", "p05_sqrt_01_ne180", (("win_ent", "ent", 0.0),),  None),
        ("p075_w200_cos",   "p075_sqrt_01_all",  (("win_cos", "cos", 0.0),),  None),
        ("p10_w200_cosent", "p10_sqrt_01_all",   (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0)), None),
        ("p05mz_w200_ce",   "p05_mz05_01_all",   (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0)), None),
    ]:
        r = store.score_packed(cached[cname], branches=brs, fp_weights=fp_std, tier="up_to_3", k_max=32, kernel="soft", tau=0.08, min_matched=4, max_abs_dm=mdm, mol_subset=ev.sel_mols)
        v, _ = SC.global_unit_scale(r["val"], r["cov"])
        sigs[label] = (v, r["cov"])

    for bname, parts in [
        ("blend_p00w400e + p05ne_e (50/50)",  [("p00_w400_ent", 0.5), ("p05_ne_w200_ent", 0.5)]),
        ("blend_p00w400e + p075cos (50/50)",  [("p00_w400_ent", 0.5), ("p075_w200_cos", 0.5)]),
        ("blend_p00cos + p00w400e (50/50)",   [("p00_w200_cos", 0.5), ("p00_w400_ent", 0.5)]),
        ("blend_p00cos + p05ne_e (50/50)",    [("p00_w200_cos", 0.5), ("p05_ne_w200_ent", 0.5)]),
        ("blend_p00cos + p10ce (50/50)",      [("p00_w200_cos", 0.5), ("p10_w200_cosent", 0.5)]),
        ("blend_p00w400e + p05mz_ce (50/50)", [("p00_w400_ent", 0.5), ("p05mz_w200_ce", 0.5)]),
        ("blend_3way_p00c+p00e+p05ne",        [("p00_w200_cos", 0.34), ("p00_w400_ent", 0.33), ("p05_ne_w200_ent", 0.33)]),
    ]:
        tot = np.zeros_like(sigs["p00_w200_cos"][0])
        cov = np.zeros_like(sigs["p00_w200_cos"][1])
        for s_k, w in parts:
            tot += w * sigs[s_k][0]
            cov |= sigs[s_k][1]
        v_wf, c_wf = SC.center_within_formula(tot, store.sl_df, cov)
        m = ev.eval_signal(v_wf, c_wf)
        bf = m["vs_b_full"]
        log(f"  {bname:36s} | Bfull np={bf['np_eq']:+.5f} (env={bf['enveda']:+.5f} pub={bf['public_np']:+.5f} tb={bf['timsbench']:+.5f} gnps={bf['gnps']:+.5f}) | Bspec={m['vs_b_spec']['np_eq']:+.5f}")

    # --- Part 2: Test Pure Fragment-IDF (no NL penalty on shifted) & Capped IDF (df_floor=350) ---
    log("\n=== Part 2: Pure Fragment-IDF & Capped IDF (No Shifted-NL Shrinkage!) ===")
    idf_prod = np.load(WORK_DIR / "idf_tables.npz")
    pf = idf_prod["pos_frag_idf_01"].astype(np.float32)
    pn = idf_prod["pos_nl_idf_01"].astype(np.float32)
    nf = idf_prod["neg_frag_idf_01"].astype(np.float32)
    nn = idf_prod["neg_nl_idf_01"].astype(np.float32)

    # Pure Fragment-IDF: set NL array to a huge constant (99.0) so min(gf, gn) == gf ALWAYS!
    big_p = np.full_like(pn, 99.0)
    big_n = np.full_like(nn, 99.0)

    # Capped IDF: clip max IDF at 5.5 (df~1000) so df=0 noise peaks can NEVER outweight real diagnostic scaffold ions!
    pf_cap55 = np.minimum(pf, 5.5)
    pn_cap55 = np.minimum(pn, 5.5)
    nf_cap55 = np.minimum(nf, 5.5)
    nn_cap55 = np.minimum(nn, 5.5)

    # Gentle NL suppression: only suppress ubiquitous NL with IDF < 2.2 (e.g. -H2O=1.29, -CO2=1.84), leave all else at 99.0!
    pn_ubiq = np.where(pn < 2.2, pn, 99.0).astype(np.float32)
    nn_ubiq = np.where(nn < 2.2, nn, 99.0).astype(np.float32)

    for label, a_pf, a_pn, a_nf, a_nn, idf_p in [
        ("F1_pureFrag_p05",        pf,       big_p,   nf,       big_n,   0.5),
        ("F1_pureFrag_p10",        pf,       big_p,   nf,       big_n,   1.0),
        ("F2_cap55_pureFrag_p05",  pf_cap55, big_p,   nf_cap55, big_n,   0.5),
        ("F2_cap55_pureFrag_p10",  pf_cap55, big_p,   nf_cap55, big_n,   1.0),
        ("F4_cap55_ubiqNL_p05",    pf_cap55, pn_ubiq, nf_cap55, nn_ubiq, 0.5),
        ("F4_cap55_ubiqNL_p10",    pf_cap55, pn_ubiq, nf_cap55, nn_ubiq, 1.0),
    ]:
        t1 = time.time()
        idx = ENG.IDFModCosIndex(
            corpus, a_pf, a_pn, a_nf, a_nn,
            idf_bin_da=0.01, idf_p=idf_p, intensity_mode="sqrt",
            k_exact_win=2500, k_exact_wide=2500, min_pre=0.04, log=lambda *a: None,
        )
        packed = ENG.retrieve_for_queries(
            idx, q_meta, mz_list, it_list, q_sel_u3,
            store.hides_pos["noref"], store.hides_keys["noref"],
            k_keep_win=96, k_keep_wide=96, min_matched=2, threads=6,
        )
        del idx
        for aname, brs, mdm in [
            ("win200_cos",  (("win_cos", "cos", 0.0),),  None),
            ("win200_ent",  (("win_ent", "ent", 0.0),),  None),
            ("wide400_ent", (("wide_ent", "ent", 0.0),), 400.0),
        ]:
            r = store.score_packed(packed, branches=brs, fp_weights=fp_std, tier="up_to_3", k_max=32, kernel="soft", tau=0.08, min_matched=4, max_abs_dm=mdm, mol_subset=ev.sel_mols)
            m = ev.eval_signal(r["val"], r["cov"])
            bf = m["vs_b_full"]
            log(f"  {label:22s} {aname:11s} | Bfull np={bf['np_eq']:+.5f} (env={bf['enveda']:+.5f} pub={bf['public_np']:+.5f} tb={bf['timsbench']:+.5f} gnps={bf['gnps']:+.5f}) | Bspec={m['vs_b_spec']['np_eq']:+.5f} | r_raw={m['r_vs_raw_ana']:.3f}")
        np.savez_compressed(CACHE_DIR / f"ssel_u3_{label}.npz", **packed)

    log(f"Diagnostic complete in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
