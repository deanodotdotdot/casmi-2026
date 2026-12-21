#!/usr/bin/env python3
"""Wave 26C Step 1b: X-ray Diagnostics of Tail-Slot Harm vs Class 3 Rescue
on `w22b + w24b` (`boardsim_ac dev_2_3`, 0 CU).

Inspects:
  1. Why naive tail insertion (`T6_tail`) hurts Enveda / TIMS Bench / Class 1 / 2A / 2B.
  2. Distributions of candidate & query signals (`vn - d0`, `vn - d_slot`, `d0`, `p0`, `lib_max`,
     `is_promoted`, `v_score_p2`, `ps_modcos`) separating true Class 3 rescues from DB-harm cases.
  3. Exact oracle headroom on real `NP-637` Class 3A / 3B.
  4. Frequency and meaning of `NaN` in `db_n[0..24]`.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as S1  # noqa: E402


def main() -> int:
    ctx = S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    db_prior_obs = bd["db_prior_obs"]
    out_luts = ctx["w24b_sys"]["regime_blind_oof"]["out_luts"]

    # 1. Check NaN rates in db_n[0..15] across strata
    print("\n=== 1. NaN rate in db_n[slot] (lib_max < 0.80) ===")
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    for st in BAC.STRATA:
        idxs = [i for i in range(len(obs)) if strata[i] == st and float(arm_rows[i]["lib_max"]) < 0.80]
        rates = []
        for s in (0, 1, 2, 3, 5, 9):
            n_nan = sum(1 for i in idxs if s >= len(db_vec_obs[i]) or not math.isfinite(db_vec_obs[i][s]))
            rates.append(f"s{s}={100*n_nan/max(len(idxs),1):.1f}%")
        print(f"  {st:18s} (n={len(idxs):4d}): " + " ".join(rates))

    # 2. Run w24b KEEP1 vs naive T6_tail (k_tail=6, r_tail=4, r_tail_max=12, tau_tail=1.5) and inspect EVERY harmed obs!
    print("\n=== 2. Inspecting Naive Tail (`k_tail=6, r=4..12, tau_tail=1.5`) Harm vs Rescue ===")
    harm_rows = []
    gain_rows = []
    k1_mrr = np.zeros(len(obs))
    t6_mrr = np.zeros(len(obs))
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        st = str(om["stratum"])
        ds = str(om["dataset"])
        mid = str(om["molecule_id"])
        f = str(om["fold"])
        lm = float(ar["lib_max"])
        tset = frozenset(om["truth_keys"])
        db_keys = ar["top25_keys"][:25]
        sl_set = frozenset(ar["shortlist_keys"])
        db_n = db_vec_obs[i]
        db_p = db_prior_obs[i]
        vcands = out_luts[f].get((PU.STRATUM_TO_VIRT_COND[st], ds, mid), ())
        if lm >= 0.80 or not vcands:
            k1_mrr[i] = float(ar["base_mrr"])
            t6_mrr[i] = float(ar["base_mrr"])
            continue
        fk1, _ = W20C_E.place_tiered_keep1_bounded(
            db_keys, db_n, vcands, lib_max=lm, lib_gate=0.80, db_shortlist_keys=sl_set,
            score_key="score_p2_oof", neural_key="s_neural_virt", top_k=25, k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
        )
        fk2, info2 = W20C_E.place_tiered_keep1_bounded(
            db_keys, db_n, vcands, lib_max=lm, lib_gate=0.80, db_shortlist_keys=sl_set,
            score_key="score_p2_oof", neural_key="s_neural_virt", top_k=25, k2=2, tau2=3.0, k3=1, tau3=3.0,
            k_tail=6, r_tail=4, r_tail_max=12, tau_tail=1.5,
        )
        m1 = PU.mrr_at_k(fk1, tset, k=25)
        m2 = PU.mrr_at_k(fk2, tset, k=25)
        k1_mrr[i] = m1
        t6_mrr[i] = m2
        if abs(m2 - m1) > 1e-9:
            elig = S1._dedup_elig(db_keys, sl_set, vcands)
            v0n = float(elig[0]["s_neural_virt"]) if elig else float("nan")
            d0 = db_n[0] if db_n else float("nan")
            dmax = float(np.nanmax(db_n)) if any(math.isfinite(x) for x in db_n) else float("nan")
            p0 = db_p[0] if db_p else float("nan")
            rk1 = next((r for r, k in enumerate(fk1, 1) if k in tset), 0)
            rk2 = next((r for r, k in enumerate(fk2, 1) if k in tset), 0)
            rec = {
                "stratum": st, "dataset": ds, "mid": mid, "lm": round(lm, 3),
                "is_prom": bool(ar["is_promoted"]),
                "d_mrr": round(m2 - m1, 4), "rk1": rk1, "rk2": rk2,
                "n_tail": int(info2["n_tail"]), "d0": round(d0, 2), "dmax": round(dmax, 2),
                "v0_m_d0": round(v0n - d0, 2), "v0_m_dmax": round(v0n - dmax, 2),
                "p0": round(p0, 2) if math.isfinite(p0) else float("nan"),
                "v0_sc": round(float(elig[0]["score_p2_oof"]), 2) if elig else float("nan"),
            }
            if m2 < m1:
                harm_rows.append(rec)
            else:
                gain_rows.append(rec)

    s_t6 = S1._summarize_quick(t6_mrr, k1_mrr, bd["base_r1"], bd["base_r1"], obs, m7_weights)
    print(f"  Naive T6_tail vs w24b_K1: d_m7={s_t6['d_m7']:+.5f} | Ev={s_t6['Ev']:+.5f} TB={s_t6['TB']:+.5f} | strata={s_t6['strata']}")
    df_h = pd.DataFrame(harm_rows)
    df_g = pd.DataFrame(gain_rows)
    print(f"  Total harmed obs: {len(df_h)} | Total gained obs: {len(df_g)}")
    if len(df_h):
        print("\n  HARMED breakdown by stratum:")
        for st, g in df_h.groupby("stratum"):
            print(f"    {st:18s}: n={len(g):3d} sum_dmrr={g['d_mrr'].sum():+.3f} | "
                  f"lm q50={g['lm'].median():.2f} | d0 q50={g['d0'].median():.1f} | "
                  f"v0-d0 q50={g['v0_m_d0'].median():+.2f} q90={g['v0_m_d0'].quantile(0.9):+.2f} | "
                  f"v0-dmax q50={g['v0_m_dmax'].median():+.2f} | p0 q50={g['p0'].median():.2f} | "
                  f"rk1 med={g['rk1'].median():.0f} min={g['rk1'].min()}")
        print("\n  HARMED on Enveda & TIMS Bench (unique molecules):")
        evtb = df_h[df_h["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])].drop_duplicates(subset=["dataset", "mid", "stratum"])
        for r in evtb.itertuples(index=False):
            print(f"    {r.dataset[:6]} {r.stratum:15s} {r.mid[:16]} lm={r.lm:.2f} prom={int(r.is_prom)} rk {r.rk1}->{r.rk2} (dmrr={r.d_mrr:+.3f}) n_tail={r.n_tail} d0={r.d0:.1f} v0-d0={r.v0_m_d0:+.2f} v0-dmax={r.v0_m_dmax:+.2f} p0={r.p0:.2f} v0_sc={r.v0_sc:.2f}")
    if len(df_g):
        print("\n  GAINED breakdown by stratum:")
        for st, g in df_g.groupby("stratum"):
            print(f"    {st:18s}: n={len(g):3d} sum_dmrr={g['d_mrr'].sum():+.3f} | "
                  f"lm q50={g['lm'].median():.2f} | d0 q50={g['d0'].median():.1f} | "
                  f"v0-d0 q50={g['v0_m_d0'].median():+.2f} q10={g['v0_m_d0'].quantile(0.1):+.2f} | "
                  f"v0-dmax q50={g['v0_m_dmax'].median():+.2f} | p0 q50={g['p0'].median():.2f} | "
                  f"rk2 med={g['rk2'].median():.0f}")

    # 3. Check ALL DB-rank-2..25 harmed vs ALL C3 missed hits (not just T6_tail!) on key candidate features:
    # Specifically check: what is (vn - d0) AND (vn - dmax) AND (vn - db_n[slot]) AND (d0) for:
    # (A) True C3A/3B missed hits in elig[0..24] (lm < 0.80)
    # (B) False-positive virtuals on Class1/2A/2B/Enveda/TIMS queries where DB truth is at Rank 2..15 (lm < 0.80)
    print("\n=== 3. Feature Separation: Missed True C3 Hits vs DB-Truth-at-Rank-2..15 False-Positives (lm < 0.80) ===")
    c3_sig = []
    fp_sig = []
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        st = str(om["stratum"])
        ds = str(om["dataset"])
        mid = str(om["molecule_id"])
        f = str(om["fold"])
        lm = float(ar["lib_max"])
        if lm >= 0.80:
            continue
        tset = frozenset(om["truth_keys"])
        db_keys = ar["top25_keys"][:25]
        sl_set = frozenset(ar["shortlist_keys"])
        db_n = db_vec_obs[i]
        db_p = db_prior_obs[i]
        vcands = out_luts[f].get((PU.STRATUM_TO_VIRT_COND[st], ds, mid), ())
        elig = S1._dedup_elig(db_keys, sl_set, vcands)
        if not elig or not db_n or not math.isfinite(db_n[0]):
            continue
        d0 = db_n[0]
        fin_db = [x for x in db_n if math.isfinite(x)]
        dmax = max(fin_db)
        p0 = db_p[0] if db_p and math.isfinite(db_p[0]) else float("nan")
        db_rk = next((r for r, k in enumerate(db_keys, 1) if k in tset), 0)

        if st in ("Class3A_1hop", "Class3B_cluster"):
            for vrk, vc in enumerate(elig[:15], 1):
                if str(vc["comp_key"]) in tset:
                    vn = float(vc["s_neural_virt"])
                    c3_sig.append({
                        "vrk": vrk, "lm": lm, "d0": d0, "dmax": dmax, "p0": p0,
                        "vn_m_d0": vn - d0, "vn_m_dmax": vn - dmax,
                        "v0_m_d0": float(elig[0]["s_neural_virt"]) - d0,
                        "vsc": float(vc["score_p2_oof"]),
                        "vps": max(float(vc.get("ps_modcos", 0.0)), float(vc.get("batch_ps_modcos", 0.0))),
                    })
                    break
        elif db_rk >= 2 and db_rk <= 15:
            # Top virtual candidate on a query where DB truth sits at Rank 2..15
            vc = elig[0]
            vn = float(vc["s_neural_virt"])
            d_at_tr = db_n[db_rk - 1] if (db_rk - 1) < len(db_n) else float("nan")
            fp_sig.append({
                "st": st, "ds": ds, "db_rk": db_rk, "lm": lm, "d0": d0, "dmax": dmax, "p0": p0,
                "vn_m_d0": vn - d0, "vn_m_dmax": vn - dmax,
                "vn_m_dtr": vn - d_at_tr if math.isfinite(d_at_tr) else float("nan"),
                "vsc": float(vc["score_p2_oof"]),
                "vps": max(float(vc.get("ps_modcos", 0.0)), float(vc.get("batch_ps_modcos", 0.0))),
            })

    dfc = pd.DataFrame(c3_sig)
    dff = pd.DataFrame(fp_sig)
    for col in ("lm", "d0", "dmax", "p0", "vn_m_d0", "vn_m_dmax", "v0_m_d0", "vsc", "vps"):
        if col not in dff.columns:
            continue
        qc = np.nanpercentile(dfc[col], [10, 25, 50, 75, 90])
        qf = np.nanpercentile(dff[col], [10, 25, 50, 75, 90])
        print(f"  {col:10s} | C3_true(n={len(dfc):3d}): q25={qc[1]:+6.2f} q50={qc[2]:+6.2f} q75={qc[3]:+6.2f} | "
              f"DB_rk2..15(n={len(dff):4d}): q25={qf[1]:+6.2f} q50={qf[2]:+6.2f} q75={qf[3]:+6.2f}")

    # 4. Also check Real NP-637 oracle headroom (KEEP1 score_p2 order vs w24b KEEP1)
    print("\n=== 4. Real NP-637 Oracle Headroom (regime_blind_oof) ===")
    for label, recs, vcond in [("NP-637 3A", bd["np_c3"]["np_3a"], "3a"), ("NP-637 3B", bd["np_c3"]["np_3b"], "3b")]:
        base_v = np.array([float(r["base_mrr"]) for r in recs])
        k1_v = np.zeros(len(recs))
        ora_k1_v = base_v.copy()
        ora_r1_v = base_v.copy()
        for i, rec in enumerate(recs):
            f = str(rec["fold"])
            lm = float(rec["lib_max"])
            vcands = out_luts[f].get((vcond, rec["dataset"], rec["molecule_id"]), ())
            if lm >= 0.80 or not vcands:
                k1_v[i] = base_v[i]
                continue
            fk1, _ = W20C_E.place_tiered_keep1_bounded(
                rec["top25_keys"], rec["db_top25_n"], vcands, lib_max=lm, lib_gate=0.80,
                db_shortlist_keys=rec["shortlist_set"], score_key="score_p2_oof", neural_key="s_neural_virt",
                top_k=25, k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
            )
            k1_v[i] = PU.mrr_at_k(fk1, rec["truth_set"], k=25)
            elig = S1._dedup_elig(rec["top25_keys"][:25], rec["shortlist_set"], vcands)
            vrk = next((r for r, vc in enumerate(elig, 1) if str(vc["comp_key"]) in rec["truth_set"]), 0)
            if vrk > 0:
                if vrk + 1 <= 25:
                    ora_k1_v[i] = max(base_v[i], 1.0 / (vrk + 1))
                if vrk <= 25:
                    ora_r1_v[i] = max(base_v[i], 1.0 / vrk)
        print(f"  {label}: base={base_v.mean():.5f} | w24b_K1={k1_v.mean():.5f} ({k1_v.mean()-base_v.mean():+.5f}) | "
              f"ORACLE_K1_ord={ora_k1_v.mean():.5f} (vs K1: {ora_k1_v.mean()-k1_v.mean():+.5f}) | "
              f"ORACLE_R1_ord={ora_r1_v.mean():.5f} (vs K1: {ora_r1_v.mean()-k1_v.mean():+.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
