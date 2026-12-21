#!/usr/bin/env python3
"""Fast 90s Stage B2 S_sel ablation: combine the winning `lse_aff` (U4) with `K=12/16/32` (B3)
across `p=0.0` (apples-to-apples control!), `F4_p05`, `F4_p10`, and `F4_p10_mz05` on BOTH
`up_to_3` and `up_to_16` (strictly S_sel, 0 CASMI / 0 sealed_1_3).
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
from pipeline.results.w18b_c2a_idf_modcos_ana.s_sel_stage_b_ablation import get_or_retrieve  # noqa: E402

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
    q_sel_u16 = np.flatnonzero((q_meta["tier"] == "up_to_16").to_numpy() & q_meta["usable_monomer"].to_numpy(dtype=bool) & in_sel)

    idf_prod = np.load(WORK_DIR / "idf_tables.npz")
    pf = idf_prod["pos_frag_idf_01"].astype(np.float32)
    pn = idf_prod["pos_nl_idf_01"].astype(np.float32)
    nf = idf_prod["neg_frag_idf_01"].astype(np.float32)
    nn = idf_prod["neg_nl_idf_01"].astype(np.float32)
    pf_c55 = np.minimum(pf, 5.5)
    nf_c55 = np.minimum(nf, 5.5)
    pn_u22 = np.where(pn < 2.2, pn, 99.0).astype(np.float32)
    nn_u22 = np.where(nn < 2.2, nn, 99.0).astype(np.float32)

    # Load cached u3 + retrieve missing u16 for p00 and F4_p10_mz05 (and F4_p05_mz05!)
    packs = {
        "u3_p00":     get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3,  "ssel_u3_p00_sqrt_01_all",         pf, pn, nf, nn, idf_p=0.0),
        "u3_p05":     get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3,  "ssel_u3_F4_cap55_ubiqNL_p05",     pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.50),
        "u3_p10":     get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3,  "ssel_u3_F4_cap55_ubiqNL_p10",     pf_c55, pn_u22, nf_c55, nn_u22, idf_p=1.00),
        "u3_p10mz":   get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3,  "ssel_u3_F4_cap55_ubiqNL_p10_mz05",pf_c55, pn_u22, nf_c55, nn_u22, idf_p=1.00, imode="pow35_mz05"),
        "u3_p05mz":   get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u3,  "ssel_u3_F4_cap55_ubiqNL_p05_mz05",pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.50, imode="pow35_mz05"),
        "u16_p00":    get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u16, "ssel_u16_p00_sqrt_01_all",        pf, pn, nf, nn, idf_p=0.0),
        "u16_p05":    get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u16, "ssel_u16_F4_cap55_ubiqNL_p05",    pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.50),
        "u16_p10":    get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u16, "ssel_u16_F4_cap55_ubiqNL_p10",    pf_c55, pn_u22, nf_c55, nn_u22, idf_p=1.00),
        "u16_p10mz":  get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u16, "ssel_u16_F4_cap55_ubiqNL_p10_mz05",pf_c55, pn_u22, nf_c55, nn_u22, idf_p=1.00, imode="pow35_mz05"),
        "u16_p05mz":  get_or_retrieve(corpus, q_meta, mz_list, it_list, store, q_sel_u16, "ssel_u16_F4_cap55_ubiqNL_p05_mz05",pf_c55, pn_u22, nf_c55, nn_u22, idf_p=0.50, imode="pow35_mz05"),
    }

    fp_best = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
    bdf = (0.0, 1.5, 0.4)
    br_ce = (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0))
    br_w400 = (("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0))
    br_unres = (("wide_cos", "cos_ent", 0.0), ("wide_ent", "cos_ent", 0.0))

    results: dict[str, Any] = {}
    log("=== Stage B2: Apples-to-Apples Control (p=0.0) vs F4_p05 / F4_p10 / F4_mz05 with U2+U3+U4(lse_aff)+K16 ===")
    for pname, pk in packs.items():
        tier_s = "up_to_3" if pname.startswith("u3") else "up_to_16"
        for lbl, brs, mdm, km, stau in [
            ("ce_k16_lse05",   br_ce,    None,  16, 0.05),
            ("ce_k16_lse03",   br_ce,    None,  16, 0.03),
            ("ce_k12_lse05",   br_ce,    None,  12, 0.05),
            ("ce_k32_lse05",   br_ce,    None,  32, 0.05),
            ("w400_k16_lse05", br_w400,  400.0, 16, 0.05),
            ("unrs_k16_lse05", br_unres, None,  16, 0.05),
        ]:
            if lbl in ("ce_k16_lse03", "ce_k12_lse05", "unrs_k16_lse05") and pname not in ("u3_p05", "u3_p05mz", "u16_p05", "u16_p05mz", "u16_p10mz"):
                continue
            r = store.score_packed(
                pk, branches=brs, fp_weights=fp_best, tier=tier_s,
                k_max=km, kernel="soft", tau=0.08, min_matched=4, max_abs_dm=mdm,
                beta_df=bdf, check_obs_dm=True,
                scan_agg="lse_aff", scan_tau=stau, scan_weight_mode="uniform", mol_subset=ev.sel_mols,
            )
            m = ev.eval_signal(r["val"], r["cov"])
            bf = m["vs_b_full"]
            bs = m["vs_b_spec"]
            key = f"{pname}__{lbl}"
            results[key] = {**m, "stats": r["stats"]}
            log(
                f"  {key:28s} | Bfull np={bf['np_eq']:+.5f} (env={bf['enveda']:+.5f} pub={bf['public_np']:+.5f} "
                f"tb={bf['timsbench']:+.5f} gnps={bf['gnps']:+.5f}) | Bspec={bs['np_eq']:+.5f} | r_raw={m['r_vs_raw_ana']:.3f}"
            )

    out_path = WORK_DIR / "stage_b2_sharp.json"
    out_path.write_text(json.dumps({"schema_version": "w18b_idf_stage_b2/v1", "seconds": round(time.time() - t0, 1), "results": results}, indent=2) + "\n")
    log(f"STAGE B2 COMPLETE in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
