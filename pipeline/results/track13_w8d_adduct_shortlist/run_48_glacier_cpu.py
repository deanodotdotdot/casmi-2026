"""Parts #48a (NL-aligned GLACIER v2 [M+H]+ on 38 no_g2 molecules) &
#48b (Selective [M-H2O+H]+ / [M+NH4]+ adduct_energy routing on s3_arm3_v2.pt for pos_other).

Runs strictly on CPU (<= 4 workers, OMP_NUM_THREADS=1, nice -n 10), zero Colab GPU, zero CASMI.
"""
from __future__ import annotations

import json
import math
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

from clean.adducts import norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula_rank.stage import sha256
from pipeline.isomer_rank import simulated
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.paths import INPUTS
from pipeline.results.track13_w8d_adduct_shortlist.run_48a_no_g2 import make_wbf_hook

OUT_DIR = Path(__file__).resolve().parent
PROTON = 1.007276466621
ADDUCT_MASS_SHIFT = {
    "[M+Na]+": 22.989218 - PROTON,   # +21.9819415 Da relative to [M+H]+
    "[M+K]+": 38.963158 - PROTON,    # +37.9558815 Da relative to [M+H]+
}
DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)


def _spectra_path(ds: str) -> Path:
    matches = sorted((INPUTS / "evaluation" / ds).glob("*/queries/up_to_3_spectra.parquet"))
    if not matches:
        raise FileNotFoundError(f"no up_to_3_spectra.parquet for {ds}")
    return matches[0]


def _load_pos_stores(ck_sha: str, want_by_ev: dict[float, set[str]]) -> dict[float, dict]:
    out: dict[float, dict] = {}
    for ev, want in want_by_ev.items():
        d = INPUTS / "glacier_v2" / "simulations_pos" / "timsTOF" / f"e{int(round(ev))}"
        if d.is_dir() and want:
            out[ev] = simulated.store_lookup([d], want, glacier_sha256=ck_sha, adduct="[M+H]+", energy=ev, instrument="timsTOF")
        else:
            out[ev] = {}
    return out


def _adduct_tag(ad: str) -> str:
    return (
        ad.replace("[", "")
        .replace("]", "")
        .replace("+", "_pos")
        .replace("-", "_neg")
    )


def _load_neg_stores(neg_sha: str, want_by_key: dict[tuple[str, float, str], set[str]]) -> dict[tuple[str, float, str], dict]:
    neg_root = INPUTS / "glacier_v2" / "simulations_neg"
    out: dict[tuple[str, float, str], dict] = {}
    for (ad, ev, inst), want in want_by_key.items():
        if not want:
            out[(ad, ev, inst)] = {}
            continue
        atag = _adduct_tag(ad)
        etag = f"e{int(round(ev))}"
        cands = [
            neg_root / atag / inst / etag,
            neg_root / inst / atag / etag,
            neg_root / atag / etag,
            neg_root / inst / etag,
            neg_root / etag,
            neg_root,
        ]
        dirs = [d for d in cands if d.is_dir()]
        out[(ad, ev, inst)] = simulated.store_lookup(
            dirs, want, glacier_sha256=neg_sha, adduct=ad, energy=ev, instrument=inst, require_sha256=True
        )
    return out


def run_part48a_nl_glacier(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    spec: dict[str, Any],
    cv2_cfg: dict[str, Any],
    base_df_res: pd.DataFrame,
    no_g2_mids: set[str],
    pos_ckpt: Path,
    pos_sha: str,
) -> dict[str, Any]:
    print("\n================ PART #48a: NL-Aligned GLACIER v2 [M+H]+ on 38 no_g2 molecules ================")
    t0 = time.time()
    sl_mask = base["in_shortlist"].astype(bool).to_numpy()
    target_mask = sl_mask & base["molecule_id"].astype(str).isin(no_g2_mids).to_numpy()
    target_rows = np.flatnonzero(target_mask)
    sub = base.iloc[target_rows]

    # Collect spectra for the 38 no_g2 molecules
    mol_spectra: dict[str, list[tuple[float, np.ndarray, np.ndarray, float, tuple[tuple[float, float], ...]]]] = {}
    want_by_ev: dict[float, set[str]] = {}
    sm_by_mid = sub.groupby("molecule_id")["smiles"].apply(lambda s: set(s.dropna())).to_dict()

    for ds in DATASETS:
        ds_mids = set(sub.loc[sub["dataset"] == ds, "molecule_id"].astype(str).unique())
        if not ds_mids:
            continue
        sp_df = pd.read_parquet(
            _spectra_path(ds),
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        )
        sp_df = sp_df[sp_df["molecule_id"].astype(str).isin(ds_mids)]
        for row in sp_df.itertuples(index=False):
            mid = str(row.molecule_id)
            a = norm_adduct(row.adduct)
            if a not in ADDUCT_MASS_SHIFT:
                continue
            p_mz = float(row.precursor_mz)
            cut = p_mz - 17.0  # standard GLACIER precursor cut
            mzs = np.asarray(row.ms2_mzs, dtype=np.float64)
            its = np.asarray(row.ms2_normalized_intensities, dtype=np.float64)
            keep = np.isfinite(mzs) & np.isfinite(its) & (mzs < cut) & (its > 0.0)
            if not keep.any():
                continue
            mzs_k = mzs[keep]
            its_k = its[keep]
            mw = np.sqrt(its_k)
            nrm = float(np.linalg.norm(mw))
            if nrm <= 0.0:
                continue
            mw = mw / nrm
            plan = simulated.resolve_energy_plan(row.collision_energy_ev, null_policy="merge204060")
            shift = ADDUCT_MASS_SHIFT[a]
            mol_spectra.setdefault(mid, []).append((cut, mzs_k, mw, shift, plan))
            for ev, _ in plan:
                want_by_ev.setdefault(float(ev), set()).update(sm_by_mid.get(mid, set()))

    held_by_ev = _load_pos_stores(pos_sha, want_by_ev)
    jobs: dict[tuple[str, float, str], list[str]] = {}
    for ev, want in sorted(want_by_ev.items()):
        miss = sorted(want - set(held_by_ev.get(ev, {})))
        if miss:
            jobs[("[M+H]+", ev, "timsTOF")] = miss
    print(f"no_g2 [M+H]+ jobs to simulate on CPU: { {k: len(v) for k, v in jobs.items()} }")
    if jobs:
        made_by_k, sim_cnts = simulated.simulate_missing_multi(
            jobs, pos_ckpt, pos_sha, processes=4, threads=1, device="cpu", batch_size=64, log=print
        )
        for (_, ev, _), d in made_by_k.items():
            held_by_ev.setdefault(ev, {}).update(d)

    # Score NL-aligned (shift = +21.9819 / +37.9559 on simulated [M+H]+), direct (shift = 0), and 50/50 blend
    n_all = len(base)
    nl_scores = np.full(n_all, np.nan, dtype=np.float64)
    dir_scores = np.full(n_all, np.nan, dtype=np.float64)
    blend_scores = np.full(n_all, np.nan, dtype=np.float64)

    for r_idx, mid, sm in zip(target_rows.tolist(), sub["molecule_id"].astype(str).tolist(), sub["smiles"].tolist()):
        sp_list = mol_spectra.get(mid)
        if not sp_list or not isinstance(sm, str):
            continue
        v_nl, v_dir = [], []
        for cut, mmz, mw, shift, plan in sp_list:
            if len(plan) == 1:
                ev = float(plan[0][0])
                sim = held_by_ev.get(ev, {}).get(sm)
                if sim is None:
                    continue
                smz, sit = np.asarray(sim[0], np.float64), np.asarray(sim[1], np.float64)
            else:
                parts = []
                ok = True
                for ev, wt in plan:
                    sim = held_by_ev.get(float(ev), {}).get(sm)
                    if sim is None:
                        ok = False
                        break
                    parts.append((sim[0], sim[1], wt))
                if not ok:
                    continue
                smz, sit = simulated.merge_energy_spectra(parts)
            # NL-aligned: shift simulated [M+H]+ peaks by +(M_adduct - M_H) so Δm = m_prec - m_frag matches!
            v_nl.append(simulated.spectrum_similarity(cut, mmz, mw, smz + shift, sit, metric="hybrid", entropy_weight=0.5))
            # Direct: unshifted [M+H]+ peaks
            v_dir.append(simulated.spectrum_similarity(cut, mmz, mw, smz, sit, metric="hybrid", entropy_weight=0.5))
        if v_nl:
            nl_scores[r_idx] = float(np.mean(v_nl))
            dir_scores[r_idx] = float(np.mean(v_dir))
            blend_scores[r_idx] = 0.5 * nl_scores[r_idx] + 0.5 * dir_scores[r_idx]

    # Standalone MRR@25 on 38 no_g2 molecules
    standalone: dict[str, Any] = {}
    print("\n--- Standalone MRR@25 on 38 no_g2 molecules ---")
    for label, arr in [("g2_nl_hybrid", nl_scores), ("g2_direct_hybrid", dir_scores), ("g2_nl_direct_50_50", blend_scores)]:
        rrs_all, rrs_np, rrs_gnps = [], [], []
        for mid, grp in sub.groupby("molecule_id"):
            idx = grp.index.to_numpy()
            vals = arr[idx]
            ans = grp["is_answer"].to_numpy(bool)
            order = np.argsort(-np.nan_to_num(vals, nan=-1e9), kind="mergesort")
            pos = np.flatnonzero(ans[order])
            rr = 1.0 / (pos[0] + 1) if len(pos) > 0 and pos[0] < 25 else 0.0
            rrs_all.append(rr)
            if str(grp["dataset"].iloc[0]) == "gnps_timstof_stress":
                rrs_gnps.append(rr)
            else:
                rrs_np.append(rr)
        print(f"  {label:20s}: all38={np.mean(rrs_all):.4f}  np16={np.mean(rrs_np):.4f}  gnps22={np.mean(rrs_gnps):.4f}")
        standalone[label] = {
            "all38": float(np.mean(rrs_all)),
            "np16": float(np.mean(rrs_np)),
            "gnps22": float(np.mean(rrs_gnps)),
        }

    # Judge integration with variance-locked combiner on no_g2 only
    base_res = base_df_res.set_index("molecule_id")
    np_na_k_mask = (molecules["is_dev04"].astype(bool)) & (molecules["dataset"] != "gnps_timstof_stress") & (molecules["regime"] == "pos_na_k")
    na_k_mids = molecules.loc[np_na_k_mask, "molecule_id"].astype(str).tolist()
    all38_mids = sorted(no_g2_mids)

    combo_results: dict[str, Any] = {}
    for label, arr in [("g2_nl_hybrid", nl_scores), ("g2_direct_hybrid", dir_scores), ("g2_nl_direct_50_50", blend_scores)]:
        # Compute empirical mean within-mol std on the 38 no_g2 molecules
        stds = []
        for mid, grp in sub.groupby("molecule_id"):
            v = arr[grp.index.to_numpy()]
            v = v[np.isfinite(v)]
            if len(v) >= 2:
                stds.append(float(np.std(v, ddof=1)))
        alt_scale = float(np.mean(stds)) if stds else cv2_cfg["channel_scales"]["glacier"]
        for w_bf, w_alt in [(0.0, 0.20), (0.0, 0.37413514227065), (0.12, 0.20), (0.12, 0.12)]:
            hook = make_wbf_hook(
                w_bf, no_g2_mids, cv2_cfg, base, channels, spec,
                alt_no_g2_score_col=arr, alt_no_g2_scale=alt_scale, alt_weight=w_alt,
            )
            res = judge.score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", hook=hook, cube_dir=INPUTS / "dev04_cube")
            pm = res.set_index("molecule_id")
            cmp = judge.compare_per_molecule(molecules, base_df_res, res, tier="dev04", n_boot=2000)
            d_all38 = float(pm.loc[all38_mids, "rr_noref"].mean() - base_res.loc[all38_mids, "rr_noref"].mean())
            d_na_k = float(pm.loc[na_k_mids, "rr_noref"].mean() - base_res.loc[na_k_mids, "rr_noref"].mean())
            key = f"{label}_wbf{w_bf:.2f}_walt{w_alt:.2f}"
            print(
                f"  {key:36s} | all38={pm.loc[all38_mids, 'rr_noref'].mean():.4f} ({d_all38:+.4f})"
                f" | np_pos_na_k(15)={pm.loc[na_k_mids, 'rr_noref'].mean():.4f} ({d_na_k:+.4f})"
                f" | np_0_4={cmp['noref']['np_0_4']['diff']:+.4f} | dev_0_4={cmp['noref']['dev_0_4']['diff']:+.4f}"
            )
            combo_results[key] = {
                "all38_mrr_noref": float(pm.loc[all38_mids, "rr_noref"].mean()),
                "all38_diff_noref": d_all38,
                "np_pos_na_k_15_mrr_noref": float(pm.loc[na_k_mids, "rr_noref"].mean()),
                "np_pos_na_k_15_diff_noref": d_na_k,
                "np_0_4_diff_noref": cmp["noref"]["np_0_4"]["diff"],
                "dev_0_4_diff_noref": cmp["noref"]["dev_0_4"]["diff"],
            }

    print(f"Part #48a NL-GLACIER elapsed: {time.time() - t0:.1f}s")
    return {"standalone": standalone, "combinations": combo_results}


def run_part48b_pos_other_adduct_energy(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    spec: dict[str, Any],
    base_df_res: pd.DataFrame,
    pos_ckpt: Path,
    pos_sha: str,
    neg_ckpt: Path,
    neg_sha: str,
) -> dict[str, Any]:
    print("\n================ PART #48b: Selective [M-H2O+H]+ / [M+NH4]+ adduct_energy on pos_other ================")
    t0 = time.time()
    d04 = molecules[molecules["is_dev04"].astype(bool)]
    po_df = d04[d04["regime"] == "pos_other"]
    po_mids = set(po_df["molecule_id"].astype(str))
    np_po_mids = sorted(po_df.loc[po_df["dataset"] != "gnps_timstof_stress", "molecule_id"].astype(str).tolist())
    all_po_mids = sorted(po_mids)
    print(f"pos_other dev04 molecules: {len(all_po_mids)} (np_0_4: {len(np_po_mids)})")

    sl_mask = base["in_shortlist"].astype(bool).to_numpy()
    po_row_mask = sl_mask & base["molecule_id"].astype(str).isin(po_mids).to_numpy()
    po_rows = np.flatnonzero(po_row_mask)
    sub_po = base.iloc[po_rows]

    # Collect spectra for pos_other molecules using exact simulated.query_spectra_routed
    # 1) Baseline mh mode (to verify reproduction of channels['glacier_v2']['g2_hybrid'])
    # 2) Selective adduct_energy mode: [M-H2O+H]+ and [M+NH4]+ use native adduct, others stay [M+H]+
    pos_need_mh: dict[float, set[str]] = {}
    pos_need_ae: dict[tuple[str, float], set[str]] = {}
    neg_need_key: dict[tuple[str, float, str], set[str]] = {}
    spectra_by_ds: dict[str, tuple[list[str], dict]] = {}

    for ds in DATASETS:
        ds_mids = sorted(sub_po.loc[sub_po["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        if not ds_mids:
            continue
        sp_dict, _ = simulated.query_spectra_routed(
            _spectra_path(ds),
            ds_mids,
            null_policy="merge204060",
            energy_match=True,
            neg_mode="adduct_energy",
            neg_instrument="timsTOF",
            pos_mode="adduct_energy",
            neg_null_policy="35ev",
        )
        spectra_by_ds[ds] = (ds_mids, sp_dict)
        sub_ds = sub_po[sub_po["dataset"] == ds]
        sm_by_mid_ds = sub_ds.groupby("molecule_id")["smiles"].apply(lambda s: set(s.dropna())).to_dict()
        for m_code, entries in sp_dict.items():
            mid = ds_mids[m_code]
            sm_set = sm_by_mid_ds.get(mid, set())
            for entry in entries:
                fam, plan = entry[4], entry[5]
                if fam == "N":
                    neg_ad, neg_inst = entry[6], entry[7]
                    for ev, _ in plan:
                        neg_need_key.setdefault((neg_ad, float(ev), neg_inst), set()).update(sm_set)
                else:
                    pos_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M+H]+"
                    for ev, _ in plan:
                        pos_need_mh.setdefault(float(ev), set()).update(sm_set)
                        if pos_ad in ("[M-H2O+H]+", "[M+NH4]+"):
                            pos_need_ae.setdefault((pos_ad, float(ev)), set()).update(sm_set)

    # Load existing stores for [M+H]+ and negative
    pos_mh_sims = _load_pos_stores(pos_sha, pos_need_mh)
    neg_sims_by_key = _load_neg_stores(neg_sha, neg_need_key)

    # Check if any [M+H]+ or neg are missing (should be 0!)
    miss_mh = {ev: len(w - set(pos_mh_sims.get(ev, {}))) for ev, w in pos_need_mh.items()}
    miss_neg = {k: len(w - set(neg_sims_by_key.get(k, {}))) for k, w in neg_need_key.items()}
    print("pos_other store misses (mh):", miss_mh)
    print("pos_other store misses (neg):", miss_neg)

    # Simulate ONLY the [M-H2O+H]+ and [M+NH4]+ jobs on CPU with simulate_missing_multi
    jobs_ae: dict[tuple[str, float, str], list[str]] = {}
    for (ad, ev), want in sorted(pos_need_ae.items()):
        jobs_ae[(ad, ev, "timsTOF")] = sorted(want)
    # Also simulate any missing mh just in case
    for ev, want in sorted(pos_need_mh.items()):
        miss = sorted(want - set(pos_mh_sims.get(ev, {})))
        if miss:
            jobs_ae[("[M+H]+", ev, "timsTOF")] = miss

    print(f"pos_other adduct_energy jobs to simulate on CPU: { {k: len(v) for k, v in jobs_ae.items()} }")
    made_ae, _ = simulated.simulate_missing_multi(
        jobs_ae, pos_ckpt, pos_sha, processes=4, threads=1, device="cpu", batch_size=64, log=print
    )

    # Build pos_sims_by_key: [M+H]+ from pos_mh_sims, [M-H2O+H]+/[M+NH4]+ from made_ae
    pos_sims_by_key: dict[tuple[str, float], dict] = {}
    for ev, d in pos_mh_sims.items():
        pos_sims_by_key[("[M+H]+", float(ev))] = dict(d)
    for (ad, ev, _), d in made_ae.items():
        pos_sims_by_key.setdefault((ad, float(ev)), {}).update(d)

    # Compute baseline reproduction (mh) and selective adduct_energy scores for pos_other rows
    g2_orig = channels["glacier_v2"]["g2_hybrid"].to_numpy(np.float64)
    g2_new = g2_orig.copy()
    g2_repro = np.full(len(base), np.nan, dtype=np.float64)

    for ds, (ds_mids, sp_dict) in spectra_by_ds.items():
        mid_to_code = {m: i for i, m in enumerate(ds_mids)}
        ds_mask = po_row_mask & (base["dataset"].astype(str).to_numpy() == ds)
        ds_rows = np.flatnonzero(ds_mask)
        for r_idx in ds_rows.tolist():
            mid = str(base.iat[r_idx, base.columns.get_loc("molecule_id")])
            sm = base.iat[r_idx, base.columns.get_loc("smiles")]
            if not isinstance(sm, str):
                continue
            m_code = mid_to_code.get(mid)
            if m_code is None or m_code not in sp_dict:
                continue
            entries = sp_dict[m_code]
            # Check if all needed sims exist for this smiles
            try:
                v_mh = simulated.candidate_routed_similarity(
                    entries, sm, pos_mh_sims, {},
                    metric="hybrid", metric_scope="all", entropy_weight=0.5,
                    neg_sims_by_key=neg_sims_by_key, pos_sims_by_key=None,
                )
                v_ae = simulated.candidate_routed_similarity(
                    entries, sm, pos_mh_sims, {},
                    metric="hybrid", metric_scope="all", entropy_weight=0.5,
                    neg_sims_by_key=neg_sims_by_key, pos_sims_by_key=pos_sims_by_key,
                )
                g2_repro[r_idx] = v_mh
                g2_new[r_idx] = v_ae
            except KeyError:
                pass

    # Check reproduction parity against cube's g2_hybrid on pos_other
    both_fin = np.isfinite(g2_repro) & np.isfinite(g2_orig) & po_row_mask
    max_repro_diff = float(np.max(np.abs(g2_repro[both_fin] - g2_orig[both_fin]))) if both_fin.any() else float("nan")
    mean_repro_diff = float(np.mean(np.abs(g2_repro[both_fin] - g2_orig[both_fin]))) if both_fin.any() else float("nan")
    print(f"Reproduction parity on pos_other (n_rows={int(both_fin.sum())}): mean_abs_diff={mean_repro_diff:.6f}, max_abs_diff={max_repro_diff:.6f}")

    # Standalone MRR@25 on pos_other
    for label, arr in [("g2_orig (mh)", g2_orig), ("g2_selective_ae", g2_new)]:
        rrs_all, rrs_np, rrs_gnps = [], [], []
        for mid, grp in sub_po.groupby("molecule_id"):
            idx = grp.index.to_numpy()
            vals = arr[idx]
            ans = grp["is_answer"].to_numpy(bool)
            order = np.argsort(-np.nan_to_num(vals, nan=-1e9), kind="mergesort")
            pos = np.flatnonzero(ans[order])
            rr = 1.0 / (pos[0] + 1) if len(pos) > 0 and pos[0] < 25 else 0.0
            rrs_all.append(rr)
            if str(grp["dataset"].iloc[0]) == "gnps_timstof_stress":
                rrs_gnps.append(rr)
            else:
                rrs_np.append(rr)
        print(f"  standalone {label:18s}: all70={np.mean(rrs_all):.4f}  np40={np.mean(rrs_np):.4f}  gnps30={np.mean(rrs_gnps):.4f}")

    # Evaluate via judge.py cube on wave_d_s4_t1a (replacing g2_hybrid ONLY on pos_other molecules!)
    ch_new = dict(channels)
    g2_df_new = channels["glacier_v2"].copy()
    g2_df_new["g2_hybrid"] = g2_new
    ch_new["glacier_v2"] = g2_df_new

    var_df_res = judge.score_arrangement_on_cube(molecules, base, ch_new, spec, tier="dev04", cube_dir=INPUTS / "dev04_cube")
    cmp = judge.compare_per_molecule(molecules, base_df_res, var_df_res, tier="dev04", n_boot=10000)
    verdict, reasons = judge.decide_verdict(cmp)

    # Also compute exact paired bootstrap on pos_other (all 70 & np_0_4 40)
    b_pm = base_df_res.set_index("molecule_id")
    v_pm = var_df_res.set_index("molecule_id")
    po_np_boot = judge.paired_boot(
        b_pm.loc[np_po_mids, "rr_noref"].to_numpy(np.float64),
        v_pm.loc[np_po_mids, "rr_noref"].to_numpy(np.float64),
        b_pm.loc[np_po_mids, "place_noref"].to_numpy(np.float64),
        v_pm.loc[np_po_mids, "place_noref"].to_numpy(np.float64),
        n_boot=10000,
    )
    po_all_boot = judge.paired_boot(
        b_pm.loc[all_po_mids, "rr_noref"].to_numpy(np.float64),
        v_pm.loc[all_po_mids, "rr_noref"].to_numpy(np.float64),
        b_pm.loc[all_po_mids, "place_noref"].to_numpy(np.float64),
        v_pm.loc[all_po_mids, "place_noref"].to_numpy(np.float64),
        n_boot=10000,
    )

    print(f"\nPart #48b (pos_other) Judge Verdict: {verdict} ({reasons})")
    print(f"  pos_other np_0_4 (n=40): base={po_np_boot['base']:.4f} var={po_np_boot['variant']:.4f} diff={po_np_boot['diff']:+.4f} CI={po_np_boot['ci95']} (+{po_np_boot['better']}/-{po_np_boot['worse']})")
    print(f"  pos_other all    (n=70): base={po_all_boot['base']:.4f} var={po_all_boot['variant']:.4f} diff={po_all_boot['diff']:+.4f} CI={po_all_boot['ci95']} (+{po_all_boot['better']}/-{po_all_boot['worse']})")
    for sl_name in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "np_cho", "dev_pubchem_only"):
        r = cmp["noref"][sl_name]
        print(f"  {sl_name:18s}: base={r['base']:.4f} var={r['variant']:.4f} diff={r['diff']:+.4f} CI={r['ci95']} (+{r['better']}/-{r['worse']})")

    # Also check t1a_v2 library mode (light_lib_cutoff=0.80 on <= 348 Da)
    spec_v2 = {**spec, "light_lib_cutoff": 0.80}
    base_v2 = judge.score_arrangement_on_cube(molecules, base, channels, spec_v2, tier="dev04", cube_dir=INPUTS / "dev04_cube")
    var_v2 = judge.score_arrangement_on_cube(molecules, base, ch_new, spec_v2, tier="dev04", cube_dir=INPUTS / "dev04_cube")
    cmp_v2 = judge.compare_per_molecule(molecules, base_v2, var_v2, tier="dev04", n_boot=10000)
    verdict_v2, reasons_v2 = judge.decide_verdict(cmp_v2)
    print(f"  Under t1a_v2 (light_lib_cutoff=0.80): verdict={verdict_v2}, np_0_4={cmp_v2['noref']['np_0_4']['diff']:+.4f} {cmp_v2['noref']['np_0_4']['ci95']}, enveda_0_4={cmp_v2['noref']['enveda_0_4']['diff']:+.4f}")

    print(f"Part #48b elapsed: {time.time() - t0:.1f}s")
    return {
        "repro_mean_abs_diff": mean_repro_diff,
        "repro_max_abs_diff": max_repro_diff,
        "pos_other_np40_noref": po_np_boot,
        "pos_other_all70_noref": po_all_boot,
        "verdict_t1a": verdict,
        "reasons_t1a": reasons,
        "report_t1a": cmp,
        "verdict_t1a_v2": verdict_v2,
        "reasons_t1a_v2": reasons_v2,
        "report_t1a_v2": cmp_v2,
    }


def main() -> None:
    cube_dir = INPUTS / "dev04_cube"
    manifest, molecules, base, channels = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    cv2_cfg, _ = scv2.load_config(spec["combiner_json"])

    has_g2 = channels["glacier_v2"]["g2_hybrid"].notna().groupby(base["molecule_id"]).any()
    has_ice = channels["iceberg_backfill"]["iceberg_hybrid"].notna().groupby(base["molecule_id"]).any()
    molecules = molecules.copy()
    molecules["has_g2"] = molecules["molecule_id"].map(has_g2).fillna(False).astype(bool)
    molecules["has_ice"] = molecules["molecule_id"].map(has_ice).fillna(False).astype(bool)
    d04 = molecules[molecules["is_dev04"].astype(bool)]
    no_g2_mids = set(d04[(~d04["has_g2"]) & d04["has_ice"]]["molecule_id"].astype(str))

    base_df_res = judge.score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", cube_dir=cube_dir)

    pos_ckpt = INPUTS / "glacier" / "s3_arm3_v2.pt"
    pos_sha = sha256(pos_ckpt)
    neg_ckpt = INPUTS / "glacier" / "s3_neg_v2.pt"
    neg_sha = sha256(neg_ckpt)

    res_48a = run_part48a_nl_glacier(molecules, base, channels, spec, cv2_cfg, base_df_res, no_g2_mids, pos_ckpt, pos_sha)
    res_48b = run_part48b_pos_other_adduct_energy(molecules, base, channels, spec, base_df_res, pos_ckpt, pos_sha, neg_ckpt, neg_sha)

    out = {"part48a_nl_glacier": res_48a, "part48b_pos_other_adduct_energy": res_48b}
    out_path = OUT_DIR / "part48_glacier_cpu_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
