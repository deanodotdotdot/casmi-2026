#!/usr/bin/env python3
"""Stage A S_sel Retrieval Sweep for Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`).

Strictly evaluated on `S_sel` (`up_to_3`, 2,052 molecules / 4,440 scans, 0 CASMI / 0 sealed_1_3).
Tests all 8 retrieval configurations cleanly with exact `hide_noref` + strict cross-set exclusion:
  1. p00_sqrt_01_all    : Unweighted ModCos + Entropy baseline (p=0.0, sqrt(I))
  2. p05_sqrt_01_all    : IDF^0.5, sqrt(I), 0.01 Da smooth-3, all clean corpus
  3. p10_sqrt_01_all    : IDF^1.0, sqrt(I), 0.01 Da smooth-3, all clean corpus
  4. p15_sqrt_01_all    : IDF^1.5, sqrt(I), 0.01 Da smooth-3, all clean corpus
  5. p05_mz05_01_all    : IDF^0.5, I^0.35 * mz^0.5, 0.01 Da smooth-3, all clean corpus
  6. p10_mz05_01_all    : IDF^1.0, I^0.35 * mz^0.5, 0.01 Da smooth-3, all clean corpus
  7. p10_sqrt_02_all    : IDF^1.0, sqrt(I), 0.02 Da bins, all clean corpus
  8. p10_sqrt_01_ne180  : IDF^1.0, sqrt(I), 0.01 Da smooth-3, non-e180 IDF

For each retrieval config, evaluates Arms A (+-200 Da cos/ent/cos_ent), B (wide +-400 Da,
unrestricted cos/ent, unrestricted Tversky), C (Hybrid Arm A + Arm B), Pool A vs A+B, and min_matched.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    corpus = ENG.UnifiedRefCorpus(include_pool_b=True, log=log)
    q_meta, mz_list, it_list = ENG.load_dev04_queries(log=log)
    store = SC.IDFAnaStore(corpus.mol_keys, corpus.mol_ik14, corpus.mol_smiles, corpus.mol_is_e180, q_meta, log=log)
    ev = SC.FastSSelEvaluator(store)

    # Strictly S_sel up_to_3 usable scans
    in_sel = np.array(
        [(str(d), str(m)) in ev.sel_mols for d, m in zip(q_meta["dataset"], q_meta["molecule_id"])],
        dtype=bool,
    )
    q_sel_u3 = np.flatnonzero((q_meta["tier"] == "up_to_3").to_numpy() & q_meta["usable_monomer"].to_numpy(dtype=bool) & in_sel)
    log(f"Stage A S_sel up_to_3 scans: {len(q_sel_u3):,} across {len(ev.sel_mols):,} S_sel molecules")

    idf_prod = np.load(WORK_DIR / "idf_tables.npz")
    idf_ext = np.load(WORK_DIR / "idf_tables_ablation.npz")

    # 9 exact retrieval configurations (zero-inflation Bayesian-smoothed IDF, alpha=100)
    ret_configs = [
        ("p00_sqrt_01_all",   idf_prod["pos_frag_idf_01"], idf_prod["pos_nl_idf_01"], idf_prod["neg_frag_idf_01"], idf_prod["neg_nl_idf_01"], 0.01, 0.0,  "sqrt"),
        ("p025_sqrt_01_all",  idf_prod["pos_frag_idf_01"], idf_prod["pos_nl_idf_01"], idf_prod["neg_frag_idf_01"], idf_prod["neg_nl_idf_01"], 0.01, 0.25, "sqrt"),
        ("p05_sqrt_01_all",   idf_prod["pos_frag_idf_01"], idf_prod["pos_nl_idf_01"], idf_prod["neg_frag_idf_01"], idf_prod["neg_nl_idf_01"], 0.01, 0.50, "sqrt"),
        ("p075_sqrt_01_all",  idf_prod["pos_frag_idf_01"], idf_prod["pos_nl_idf_01"], idf_prod["neg_frag_idf_01"], idf_prod["neg_nl_idf_01"], 0.01, 0.75, "sqrt"),
        ("p10_sqrt_01_all",   idf_prod["pos_frag_idf_01"], idf_prod["pos_nl_idf_01"], idf_prod["neg_frag_idf_01"], idf_prod["neg_nl_idf_01"], 0.01, 1.00, "sqrt"),
        ("p15_sqrt_01_all",   idf_prod["pos_frag_idf_01"], idf_prod["pos_nl_idf_01"], idf_prod["neg_frag_idf_01"], idf_prod["neg_nl_idf_01"], 0.01, 1.50, "sqrt"),
        ("p05_mz05_01_all",   idf_prod["pos_frag_idf_01"], idf_prod["pos_nl_idf_01"], idf_prod["neg_frag_idf_01"], idf_prod["neg_nl_idf_01"], 0.01, 0.50, "pow35_mz05"),
        ("p10_mz05_01_all",   idf_prod["pos_frag_idf_01"], idf_prod["pos_nl_idf_01"], idf_prod["neg_frag_idf_01"], idf_prod["neg_nl_idf_01"], 0.01, 1.00, "pow35_mz05"),
        ("p05_sqrt_02_all",   idf_ext["pos_frag_idf_02"],  idf_ext["pos_nl_idf_02"],  idf_ext["neg_frag_idf_02"],  idf_ext["neg_nl_idf_02"],  0.02, 0.50, "sqrt"),
        ("p05_sqrt_01_ne180", idf_ext["pos_frag_idf_01_ne"], idf_ext["pos_nl_idf_01_ne"], idf_ext["neg_frag_idf_01_ne"], idf_ext["neg_nl_idf_01_ne"], 0.01, 0.50, "sqrt"),
    ]

    # Standard fixed evaluation FP kernel during Stage A retrieval comparison
    fp_std = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
    results: dict[str, Any] = {}

    for cname, pf, pn, nf, nn, bda, idf_p, imode in ret_configs:
        cpath = CACHE_DIR / f"ssel_u3_{cname}.npz"
        if cpath.is_file():
            d = np.load(cpath)
            packed = {k: d[k] for k in d.files}
            d.close()
            log(f"[{cname}] loaded cached {cpath.name}")
        else:
            t1 = time.time()
            idx = ENG.IDFModCosIndex(
                corpus, pf, pn, nf, nn,
                idf_bin_da=bda, idf_p=idf_p, intensity_mode=imode,
                k_exact_win=2500, k_exact_wide=2500, min_pre=0.04, log=lambda *a: None,
            )
            packed = ENG.retrieve_for_queries(
                idx, q_meta, mz_list, it_list, q_sel_u3,
                store.hides_pos["noref"], store.hides_keys["noref"],
                k_keep_win=96, k_keep_wide=96, min_matched=2, threads=6,
            )
            np.savez_compressed(cpath, **packed)
            log(f"[{cname}] retrieved & cached {len(q_sel_u3):,} scans in {time.time()-t1:.1f}s ({cpath.stat().st_size/1e6:.1f} MB)")
            del idx

        # Evaluate core arms on S_sel (min_matched=4 primary, plus mm=3 check for ArmB)
        arm_specs = [
            ("ArmA_win200_cos",     (("win_cos", "cos", 0.0),),     None, (0, 1, 2), 4),
            ("ArmA_win200_ent",     (("win_ent", "ent", 0.0),),     None, (0, 1, 2), 4),
            ("ArmA_win200_cosent",  (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0)), None, (0, 1, 2), 4),
            ("ArmB_wide400_ent",    (("wide_ent", "ent", 0.0),),    400.0, (0, 1, 2), 4),
            ("ArmB_unres_cos",      (("wide_cos", "cos", 0.0),),    None, (0, 1, 2), 4),
            ("ArmB_unres_ent",      (("wide_ent", "ent", 0.0),),    None, (0, 1, 2), 4),
            ("ArmC_hyb_ent_cos",    (("win_ent", "ent", 0.0), ("wide_cos", "cos", 0.0)), None, (0, 1, 2), 4),
        ]
        log(f"--- Stage A S_sel Evaluation: {cname} ---")
        results[cname] = {}
        for aname, brs, mdm, pools, mm in arm_specs:
            r = store.score_packed(
                packed, branches=brs, fp_weights=fp_std, tier="up_to_3",
                k_max=32, kernel="soft", tau=0.08, min_matched=mm,
                max_abs_dm=mdm, allow_pools=pools, mol_subset=ev.sel_mols,
            )
            m = ev.eval_signal(r["val"], r["cov"])
            bf = m["vs_b_full"]
            bs = m["vs_b_spec"]
            results[cname][aname] = {**m, "stats": r["stats"]}
            log(
                f"  {aname:20s} | Bfull np={bf['np_eq']:+.5f} (env={bf['enveda']:+.5f} pub={bf['public_np']:+.5f} "
                f"tb={bf['timsbench']:+.5f} gnps={bf['gnps']:+.5f}) | Bspec={bs['np_eq']:+.5f} | SA={m['standalone']['np_eq']:+.4f} "
                f"| r_raw={m['r_vs_raw_ana']:.3f} | far={r['stats']['far_hits_gt200']:,}"
            )

        if cname in ("p00_sqrt_01_all", "p05_sqrt_01_all", "p10_sqrt_01_all"):
            for lbl, pools, mm, ex_e180 in [
                ("poolA_only_ent", (0,), 4, False),
                ("poolA_ms_ent", (0, 1), 4, False),
                ("poolAB_mm3_ent", (0, 1, 2), 3, False),
                ("poolAB_mm5_ent", (0, 1, 2), 5, False),
                ("poolAB_none180_ent", (0, 1, 2), 4, True),
            ]:
                r = store.score_packed(
                    packed, branches=(("win_ent", "ent", 0.0),), fp_weights=fp_std, tier="up_to_3",
                    k_max=32, kernel="soft", tau=0.08, min_matched=mm,
                    allow_pools=pools, exclude_e180=ex_e180, mol_subset=ev.sel_mols,
                )
                m = ev.eval_signal(r["val"], r["cov"])
                bf = m["vs_b_full"]
                results[cname][lbl] = {**m, "stats": r["stats"]}
                log(
                    f"  [ablat] {lbl:18s} | Bfull np={bf['np_eq']:+.5f} (env={bf['enveda']:+.5f} pub={bf['public_np']:+.5f} "
                    f"tb={bf['timsbench']:+.5f} gnps={bf['gnps']:+.5f}) | Bspec={m['vs_b_spec']['np_eq']:+.5f}"
                )

    out_path = WORK_DIR / "stage_a_retrieval_sweep.json"
    out_path.write_text(json.dumps({"schema_version": "w18b_idf_stage_a/v1", "seconds": round(time.time() - t0, 1), "results": results}, indent=2) + "\n")
    log(f"STAGE A COMPLETE in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
