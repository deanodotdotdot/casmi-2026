#!/usr/bin/env python3
"""Wave 30A Phase 1 — Step 1 (0.0 CU, 0 Eval Reads): Strictly Unsupervised Clean COCONUT
Calibration of Arm A (Unsupervised MMP SMIRKS) and Arm B (Biogenic NP SMIRKS).

Zero-leakage guarantees:
  - 0 reads of `boardsim_ac`, `dev_2_3`, `Enveda`, `TIMS Bench`, `CASMI`, `sealed_1_3`.
  - Reads ONLY `build/w24b_u2_tier01_rxns/clean_parents.parquet` (`1,113,305` Tier-0/1 parents,
    `0` Tier-2, `0` `final_slice_t1.txt` overlap) + `coconut_mmp_lib.json` (`zero_dev04_overlap: true`,
    `zero_final_slice_overlap: true`, `casmi_files_read: 0`).
  - Precomputes `w24b`'s exact `109`-reaction product set per sampled COCONUT parent so EVERY
    candidate reaction is scored on:
      * `n_coco_hits` & W19A-anchored `log_odds` (`background_logit = -3.946685`, `prior_n = 10.0`)
      * `n_net_new_hits`: clean COCONUT hits NOT produced by `w24b`'s 109 reactions!
      * `n_net_new_hits_t72`: net-new COCONUT hits with `Tanimoto(parent, prod) < 0.72` (unsupervised 3B reach!)
      * `est_cands_per_mol`: exact unsupervised `±5 ppm` parent-density × product fanout estimate!

Outputs:
  - `build/w30a_u3_clean_np_rxns/step1_u3_unsupervised_calibration.json` (full ~3,100-rxn table)
  - `pipeline/results/w30a_u3_clean_np_rxns/step1_unsupervised_calibration_summary.json` (compact summary)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS, OUT
from pipeline.results.w30a_u3_clean_np_rxns import u3_catalog as CAT

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
OUT_DIR = OUT / "w30a_u3_clean_np_rxns"
RES_DIR = Path(__file__).resolve().parent

_G: dict[str, Any] = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cal_chunk(items: list[tuple[str, int]]) -> dict[str, Any]:
    """Evaluate w24b_109 baseline + ALL Arm A & Arm B candidate reactions on a chunk of clean COCONUT parents."""
    coco_smis: frozenset[str] = _G["coco_smis"]
    w24b_rxns: list[VNG.Reaction] = _G["w24b_rxns"]
    w24b_deltas: list[np.ndarray] = _G["w24b_deltas"]
    cand_rxns: list[VNG.Reaction] = _G["cand_rxns"]
    cand_deltas: list[np.ndarray] = _G["cand_deltas"]
    n_c = len(cand_rxns)

    fired = np.zeros(n_c, dtype=np.int64)
    n_prod = np.zeros(n_c, dtype=np.int64)
    n_hit = np.zeros(n_c, dtype=np.int64)
    n_new = np.zeros(n_c, dtype=np.int64)
    n_new_t72 = np.zeros(n_c, dtype=np.int64)
    n_hit_t72 = np.zeros(n_c, dtype=np.int64)
    rxn_sec = np.zeros(n_c, dtype=np.float64)

    fp_cache: dict[str, Any] = {}

    def get_fp(s: str):
        fp = fp_cache.get(s)
        if fp is None:
            fp = BAD.morgan2048_fp(s)
            if len(fp_cache) < 50000:
                fp_cache[s] = fp
        return fp

    n_valid_parents = 0
    for smi, fk in items:
        pmol = VNG._prepare_parent_mol(smi)
        if pmol is None:
            continue
        n_valid_parents += 1
        pc = rules.unpack_keys(np.array([fk], dtype=np.uint64))[0].astype(np.int64)

        # 1. Precompute all clean COCONUT hits reachable from this parent via w24b's 109 reactions!
        w24b_hits_set: set[str] = set()
        for wr, wd in zip(w24b_rxns, w24b_deltas):
            tc = pc + wd
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            outs = VNG.apply_reaction_to_mol(pmol, wr, tc, max_products=wr.max_products_per_parent)
            for osmi in outs:
                if osmi != smi and osmi in coco_smis:
                    w24b_hits_set.add(osmi)

        pfp = None
        # 2. Evaluate all Arm A + Arm B candidate reactions
        for ri in range(n_c):
            r = cand_rxns[ri]
            tc = pc + cand_deltas[ri]
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue
            t0 = time.perf_counter()
            outs = VNG.apply_reaction_to_mol(pmol, r, tc, max_products=r.max_products_per_parent)
            rxn_sec[ri] += time.perf_counter() - t0
            if not outs:
                continue
            valid_outs = [o for o in outs if o != smi]
            if not valid_outs:
                continue
            fired[ri] += 1
            n_prod[ri] += len(valid_outs)
            for osmi in valid_outs:
                if osmi in coco_smis:
                    n_hit[ri] += 1
                    is_new = osmi not in w24b_hits_set
                    if is_new:
                        n_new[ri] += 1
                    if pfp is None:
                        pfp = get_fp(smi)
                    ofp = get_fp(osmi)
                    if pfp is not None and ofp is not None:
                        if float(DataStructs.TanimotoSimilarity(pfp, ofp)) < 0.72:
                            n_hit_t72[ri] += 1
                            if is_new:
                                n_new_t72[ri] += 1

    return {
        "n_valid_parents": n_valid_parents,
        "fired": fired,
        "n_prod": n_prod,
        "n_hit": n_hit,
        "n_new": n_new,
        "n_hit_t72": n_hit_t72,
        "n_new_t72": n_new_t72,
        "rxn_sec": rxn_sec,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-sample", type=int, default=12000)
    ap.add_argument("--n-density-masses", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build & pure-RDKit self-test Arm A and Arm B catalogs
    arm_a, meta_a = CAT.build_arm_a_mmp_reactions()
    arm_b, meta_b = CAT.build_arm_b_bio_reactions()
    log(f"Built candidate catalogs: Arm A (MMP)={len(arm_a)}, Arm B (Bio)={len(arm_b)}, total={len(arm_a)+len(arm_b)}")

    st_a = CAT.self_test_catalog(arm_a, meta_a)
    st_b = CAT.self_test_catalog(arm_b, meta_b)
    assert st_a["n_failed"] == 0, f"Arm A self-test failed: {st_a['failed']}"
    assert st_b["n_failed"] == 0, f"Arm B self-test failed: {st_b['failed']}"
    log(f"Pure-RDKit self-test PASS: Arm A {st_a['n_passed']}/{st_a['n_total']}, Arm B {st_b['n_passed']}/{st_b['n_total']}")

    cand_rxns = arm_a + arm_b
    cand_meta = {**meta_a, **meta_b}
    assert len(cand_meta) == len(cand_rxns), "Name collision between Arm A and Arm B!"

    # 2. Load w24b clean Tier-0/1 assets ONLY (0 eval reads, 0 CASMI, 0 Tier-2, 0 final_slice_t1!)
    BAD.assert_no_casmi([W24B_ASSETS / "clean_parents.parquet", W24B_ASSETS / "rxn_logodds.json"])
    assets = MV.load_mass_vnp_assets(W24B_ASSETS, log=log)
    assert assets["n_parents"] == 1_113_305 and assets["n_tier2_parents"] == 0
    assert len(assets["u2_rxns"]) == 109

    prot_keys = BAD.load_final_slice_t1_keys()
    assert len(set(assets["p_ck"]) & prot_keys) == 0
    assert len(set(assets["p_ik"]) & prot_keys) == 0

    w19a_lo = json.loads((W24B_ASSETS / "rxn_logodds.json").read_text(encoding="utf-8"))
    p_bg = float(w19a_lo["background_hit_rate"])
    logit_bg = float(w19a_lo["background_logit"])
    prior_n = 10.0

    # Clean Tier-0 COCONUT parents ONLY
    coco_idx = np.flatnonzero((assets["p_tier"] == 0) & assets["p_coco"])
    coco_smis = frozenset(assets["p_smi"][int(i)] for i in coco_idx)
    log(f"Clean Tier-0 COCONUT parent set: {len(coco_idx):,} molecules (0 eval reads, 0 final_slice_t1)")

    # 3. Compute exact unsupervised ±5 ppm Tier-0/1 parent density per unique delta across random clean COCONUT query masses!
    rng = np.random.default_rng(args.seed)
    p_mass = assets["p_mass"]
    dens_idx = rng.choice(coco_idx, size=min(int(args.n_density_masses), len(coco_idx)), replace=False)
    dens_masses = p_mass[dens_idx]
    uniq_deltas = sorted({r.delta for r in cand_rxns})
    delta_to_avg_par: dict[tuple[int, ...], float] = {}
    for d in uniq_deltas:
        dm = float(np.asarray(d, dtype=np.float64) @ rules.MASSES)
        tp = dens_masses - dm
        ok = tp >= 30.0
        if not ok.any():
            delta_to_avg_par[d] = 0.0
            continue
        mq_ok = dens_masses[ok]
        tp_ok = tp[ok]
        lo_m = tp_ok - mq_ok * MV.PPM_LO * 1e-6
        hi_m = tp_ok + mq_ok * MV.PPM_HI * 1e-6
        a = np.searchsorted(p_mass, lo_m, side="left")
        b = np.searchsorted(p_mass, hi_m, side="right")
        delta_to_avg_par[d] = float(np.sum(b - a)) / float(len(dens_masses))
    log(f"Computed unsupervised ±5 ppm Tier-0/1 parent density across {len(uniq_deltas)} unique deltas")

    # 4. Sample N clean COCONUT parents & calibrate all Arm A + Arm B reactions in parallel
    sample_idx = np.sort(rng.choice(coco_idx, size=min(int(args.n_sample), len(coco_idx)), replace=False))
    items = [(assets["p_smi"][int(i)], int(assets["p_fk"][int(i)])) for i in sample_idx]

    _G.clear()
    _G.update({
        "coco_smis": coco_smis,
        "w24b_rxns": assets["u2_rxns"],
        "w24b_deltas": [np.asarray(r.delta, dtype=np.int64) for r in assets["u2_rxns"]],
        "cand_rxns": cand_rxns,
        "cand_deltas": [np.asarray(r.delta, dtype=np.int64) for r in cand_rxns],
    })

    n_w = max(1, min(int(args.workers), 14))
    ch_sz = max(1, (len(items) + n_w * 6 - 1) // (n_w * 6))
    chunks = [items[i : i + ch_sz] for i in range(0, len(items), ch_sz)]
    log(f"Calibrating {len(cand_rxns):,} reactions vs w24b_109 on {len(items):,} clean COCONUT parents ({n_w} workers, {len(chunks)} chunks)...")

    n_c = len(cand_rxns)
    tot_valid = 0
    fired = np.zeros(n_c, dtype=np.int64)
    n_prod = np.zeros(n_c, dtype=np.int64)
    n_hit = np.zeros(n_c, dtype=np.int64)
    n_new = np.zeros(n_c, dtype=np.int64)
    n_hit_t72 = np.zeros(n_c, dtype=np.int64)
    n_new_t72 = np.zeros(n_c, dtype=np.int64)
    rxn_sec = np.zeros(n_c, dtype=np.float64)

    done_ch = 0
    t_cal = time.time()
    with ProcessPoolExecutor(max_workers=n_w, mp_context=get_context("fork")) as ex:
        for res in ex.map(_cal_chunk, chunks):
            tot_valid += int(res["n_valid_parents"])
            fired += res["fired"]
            n_prod += res["n_prod"]
            n_hit += res["n_hit"]
            n_new += res["n_new"]
            n_hit_t72 += res["n_hit_t72"]
            n_new_t72 += res["n_new_t72"]
            rxn_sec += res["rxn_sec"]
            done_ch += 1
            if done_ch % 20 == 0 or done_ch == len(chunks):
                log(f"  calibrated {done_ch}/{len(chunks)} chunks ({time.time() - t_cal:.1f}s)")

    _, w24b_deltas_set = CAT.load_w24b_109_names_and_deltas()
    records: dict[str, dict[str, Any]] = {}
    for ri, r in enumerate(cand_rxns):
        fc = int(fired[ri])
        pc = int(n_prod[ri])
        hc = int(n_hit[ri])
        nc = int(n_new[ri])
        ht72 = int(n_hit_t72[ri])
        nt72 = int(n_new_t72[ri])
        p_r = (hc + prior_n * p_bg) / (pc + prior_n)
        lo = math.log(p_r / max(1e-12, 1.0 - p_r)) - logit_bg
        dm = float(np.asarray(r.delta, dtype=np.float64) @ rules.MASSES)
        prods_per_par = pc / max(1, tot_valid)
        avg_par_5ppm = delta_to_avg_par[r.delta]
        est_cands = avg_par_5ppm * prods_per_par
        new_rate = nc / max(1, pc)
        new_t72_rate = nt72 / max(1, pc)
        # Unsupervised 3B-aware efficiency: expected net-new T<0.72 COCONUT hits per est candidate/mol!
        eff_all = (nc / max(1, tot_valid)) / max(1e-4, est_cands) if nc > 0 else 0.0
        eff_t72 = (nt72 / max(1, tot_valid)) / max(1e-4, est_cands) if nt72 > 0 else 0.0
        rm = cand_meta[r.name]
        records[r.name] = {
            "name": r.name,
            "arm": rm["arm"],
            "category": r.category,
            "family": rm.get("family", rm.get("mmp_type", r.category)),
            "smirks": r.smirks,
            "delta": [int(x) for x in r.delta],
            "delta_mass": round(dm, 6),
            "is_new_delta_vs_w24b": bool(r.delta not in w24b_deltas_set),
            "max_products_per_parent": int(r.max_products_per_parent),
            "mmp_count": int(rm.get("mmp_count", 0)),
            "r1": rm.get("r1", ""),
            "r2": rm.get("r2", ""),
            "attach_env": rm.get("attach_env", ""),
            "n_parents_fired": fc,
            "n_products": pc,
            "n_coco_hits": hc,
            "n_coco_hits_t72": ht72,
            "n_net_new_hits": nc,
            "n_net_new_hits_t72": nt72,
            "hit_rate": round(hc / max(1, pc), 6),
            "net_new_hit_rate": round(new_rate, 6),
            "net_new_t72_rate": round(new_t72_rate, 6),
            "log_odds": round(lo, 6),
            "prods_per_parent": round(prods_per_par, 6),
            "avg_parents_5ppm": round(avg_par_5ppm, 2),
            "est_cands_per_mol": round(est_cands, 4),
            "eff_all": round(eff_all, 6),
            "eff_t72": round(eff_t72, 6),
            "ms_per_1k_parents": round(1000.0 * float(rxn_sec[ri]) / max(1, tot_valid) * 1000.0, 2),
        }

    full_payload = {
        "schema_version": "w30a_step1_unsupervised_cal/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_reads": 0,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "n_tier2_parents": 0,
        "seed": int(args.seed),
        "n_sampled_coco_parents": int(tot_valid),
        "background_logit_w19a_anchor": logit_bg,
        "background_rate_w19a_anchor": p_bg,
        "prior_n": prior_n,
        "self_test_arm_a": st_a,
        "self_test_arm_b": st_b,
        "n_arm_a_tested": len(arm_a),
        "n_arm_b_tested": len(arm_b),
        "reactions": records,
        "seconds": round(time.time() - t0, 1),
    }
    full_p = OUT_DIR / "step1_u3_unsupervised_calibration.json"
    full_p.write_text(json.dumps(full_payload, indent=2) + "\n", encoding="utf-8")

    # Print rich unsupervised diagnostics for Arm A & Arm B!
    for arm_tag, title in [("A_mmp", "ARM A (UNSUPERVISED COCONUT MMP SMIRKS)"), ("B_bio", "ARM B (BIOGENIC NP SMIRKS)")]:
        sub = [v for v in records.values() if v["arm"] == arm_tag]
        has_new = [v for v in sub if v["n_net_new_hits"] > 0]
        has_t72 = [v for v in sub if v["n_net_new_hits_t72"] > 0]
        log(f"\n=== {title}: total={len(sub)}, net_new_hits>0: {len(has_new)}, net_new_t72>0: {len(has_t72)} ===")
        log("  Top 25 by n_net_new_hits_t72 (unsupervised 3B reach, 0 eval reads):")
        for v in sorted(has_t72, key=lambda x: (-x["n_net_new_hits_t72"], -x["log_odds"]))[:25]:
            desc = f"{v['r1']}->{v['r2']}" if v["r1"] else v["family"]
            log(
                f"    {v['name']:28s} | new={v['n_net_new_hits']:4d} t72={v['n_net_new_hits_t72']:4d} "
                f"| lo={v['log_odds']:+5.2f} | est_c/m={v['est_cands_per_mol']:6.2f} | dm={v['delta_mass']:+7.2f} | {desc[:42]}"
            )
        log("  Top 20 by n_net_new_hits (unsupervised overall NP reach, est_c/m <= 30):")
        for v in sorted([x for x in has_new if x["est_cands_per_mol"] <= 30.0], key=lambda x: (-x["n_net_new_hits"], -x["log_odds"]))[:20]:
            desc = f"{v['r1']}->{v['r2']}" if v["r1"] else v["family"]
            log(
                f"    {v['name']:28s} | new={v['n_net_new_hits']:4d} t72={v['n_net_new_hits_t72']:4d} "
                f"| lo={v['log_odds']:+5.2f} | est_c/m={v['est_cands_per_mol']:6.2f} | dm={v['delta_mass']:+7.2f} | {desc[:42]}"
            )

    # Save compact summary to git-tracked results dir
    summary = {
        "schema_version": "w30a_step1_unsupervised_summary/v1",
        "timestamp_utc": full_payload["timestamp_utc"],
        "eval_reads": 0,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "n_sampled_coco_parents": int(tot_valid),
        "n_arm_a_tested": len(arm_a),
        "n_arm_b_tested": len(arm_b),
        "arm_a_with_net_new_hits": sum(1 for v in records.values() if v["arm"] == "A_mmp" and v["n_net_new_hits"] > 0),
        "arm_a_with_net_new_t72": sum(1 for v in records.values() if v["arm"] == "A_mmp" and v["n_net_new_hits_t72"] > 0),
        "arm_b_with_net_new_hits": sum(1 for v in records.values() if v["arm"] == "B_bio" and v["n_net_new_hits"] > 0),
        "arm_b_with_net_new_t72": sum(1 for v in records.values() if v["arm"] == "B_bio" and v["n_net_new_hits_t72"] > 0),
        "top_40_arm_a_t72": sorted([v for v in records.values() if v["arm"] == "A_mmp" and v["n_net_new_hits_t72"] > 0], key=lambda x: (-x["n_net_new_hits_t72"], -x["log_odds"]))[:40],
        "top_40_arm_b_t72": sorted([v for v in records.values() if v["arm"] == "B_bio" and v["n_net_new_hits_t72"] > 0], key=lambda x: (-x["n_net_new_hits_t72"], -x["log_odds"]))[:40],
        "seconds": full_payload["seconds"],
    }
    (RES_DIR / "step1_unsupervised_calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"Saved full calibration ({full_p.name}) & summary in {full_payload['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
