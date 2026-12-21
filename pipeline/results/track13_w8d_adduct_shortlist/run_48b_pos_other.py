"""Part #48b: Selective non-[M+H]+ ([M-H2O+H]+ / [M+NH4]+) adduct_energy routing on s3_arm3_v2.pt.

Scores ALL 70 pos_other dev04 molecules (40 np_0_4 + 30 gnps_0_4) with native adduct_energy
specifically on [M-H2O+H]+ and [M+NH4]+ spectra while keeping [M+H]+ and negative spectra identical.
Runs strictly on CPU (<= 4 workers, OMP_NUM_THREADS=1, nice -n 10), zero Colab GPU, zero CASMI.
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

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula_rank.stage import sha256
from pipeline.isomer_rank import scorers, simulated
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "build" / "w8d_sim_cache"
DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
TARGET_POS_ADDUCTS = ("[M-H2O+H]+", "[M+NH4]+")


def _spectra_path(ds: str) -> Path:
    matches = sorted((INPUTS / "evaluation" / ds).glob("*/queries/up_to_3_spectra.parquet"))
    if not matches:
        raise FileNotFoundError(f"no up_to_3_spectra.parquet for {ds}")
    return matches[0]


def _load_pos_stores(ck_sha: str, want_by_ev: dict[float, set[str]]) -> dict[float, dict]:
    out: dict[float, dict] = {}
    for ev, want in want_by_ev.items():
        if not want:
            out[ev] = {}
            continue
        etag = f"e{int(round(ev))}"
        dirs = [
            d for d in (
                CACHE_DIR / "pos" / "MH_pos" / "timsTOF" / etag,
                INPUTS / "glacier_v2" / "simulations_pos" / "timsTOF" / etag,
            ) if d.is_dir()
        ]
        out[ev] = simulated.store_lookup(dirs, want, glacier_sha256=ck_sha, adduct="[M+H]+", energy=ev, instrument="timsTOF") if dirs else {}
    return out


def _load_neg_stores(neg_sha: str, want_by_key: dict[tuple[str, float, str], set[str]]) -> dict[tuple[str, float, str], dict]:
    neg_root = INPUTS / "glacier_v2" / "simulations_neg"
    out: dict[tuple[str, float, str], dict] = {}
    for (ad, ev, inst), want in want_by_key.items():
        if not want:
            out[(ad, ev, inst)] = {}
            continue
        atag = scorers._adduct_tag(ad)
        etag = f"e{int(round(ev))}"
        cands = [
            CACHE_DIR / "neg" / atag / inst / etag,
            neg_root / atag / inst / etag,
            neg_root / inst / atag / etag,
            neg_root / atag / etag,
            neg_root / inst / etag,
            neg_root / etag,
            neg_root,
        ]
        dirs = [d for d in cands if d.is_dir()]
        out[(ad, ev, inst)] = (
            simulated.store_lookup(dirs, want, glacier_sha256=neg_sha, adduct=ad, energy=ev, instrument=inst, require_sha256=True)
            if dirs else {}
        )
    return out


def main() -> None:
    t0 = time.time()
    cube_dir = INPUTS / "dev04_cube"
    manifest, molecules, base, channels = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    base_df_res = judge.score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", cube_dir=cube_dir)

    pos_ckpt = INPUTS / "glacier" / "s3_arm3_v2.pt"
    pos_sha = sha256(pos_ckpt)
    neg_ckpt = INPUTS / "glacier" / "s3_neg_v2.pt"
    neg_sha = sha256(neg_ckpt)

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

    # Collect spectra for pos_other molecules that actually have >=1 [M-H2O+H]+ or [M+NH4]+ spectrum
    pos_need_mh: dict[float, set[str]] = {}
    pos_need_ae: dict[tuple[str, float], set[str]] = {}
    neg_need_key: dict[tuple[str, float, str], set[str]] = {}
    spectra_by_ds: dict[str, tuple[list[str], dict]] = {}
    affected_mids: set[str] = set()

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
            has_target = any(
                (entry[4] == "H") and (len(entry) >= 7) and (entry[6] in TARGET_POS_ADDUCTS)
                for entry in entries
            )
            if not has_target:
                continue
            affected_mids.add(mid)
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
                        if pos_ad in TARGET_POS_ADDUCTS:
                            pos_need_ae.setdefault((pos_ad, float(ev)), set()).update(sm_set)
                        else:
                            pos_need_mh.setdefault(float(ev), set()).update(sm_set)

    print(f"pos_other molecules with >=1 [M-H2O+H]+ / [M+NH4]+ spectrum: {len(affected_mids)} / {len(all_po_mids)}")

    # Load existing stores for non-target pos ([M+H]+ fallback) and neg
    pos_mh_sims = _load_pos_stores(pos_sha, pos_need_mh)
    neg_sims_by_key = _load_neg_stores(neg_sha, neg_need_key)

    # Check if any neg sims are missing and simulate them on s3_neg_v2.pt if needed
    neg_jobs: dict[tuple[str, float, str], list[str]] = {}
    neg_caches: dict[tuple[str, float, str], Path] = {}
    for (ad, ev, inst), want in sorted(neg_need_key.items()):
        miss = sorted(want - set(neg_sims_by_key.get((ad, ev, inst), {})))
        if miss:
            neg_jobs[(ad, ev, inst)] = miss
            neg_caches[(ad, ev, inst)] = CACHE_DIR / "neg" / scorers._adduct_tag(ad) / inst / f"e{int(round(ev))}"
    if neg_jobs:
        print(f"Simulating missing neg jobs on CPU: { {k: len(v) for k, v in neg_jobs.items()} }")
        made_neg, _ = simulated.simulate_missing_multi(
            neg_jobs, neg_ckpt, neg_sha, processes=4, threads=1, device="cpu", batch_size=64, caches=neg_caches, log=print
        )
        for k, d in made_neg.items():
            neg_sims_by_key.setdefault(k, {}).update(d)

    # Simulate target pos_adducts ([M-H2O+H]+, [M+NH4]+) + any missing [M+H]+ fallback
    pos_jobs: dict[tuple[str, float, str], list[str]] = {}
    pos_caches: dict[tuple[str, float, str], Path] = {}
    for (ad, ev), want in sorted(pos_need_ae.items()):
        cdir = CACHE_DIR / "pos" / scorers._adduct_tag(ad) / "timsTOF" / f"e{int(round(ev))}"
        held = simulated.store_lookup([cdir], want, glacier_sha256=pos_sha, adduct=ad, energy=ev, instrument="timsTOF") if cdir.is_dir() else {}
        miss = sorted(want - set(held))
        if miss:
            pos_jobs[(ad, ev, "timsTOF")] = miss
            pos_caches[(ad, ev, "timsTOF")] = cdir
    for ev, want in sorted(pos_need_mh.items()):
        miss = sorted(want - set(pos_mh_sims.get(ev, {})))
        if miss:
            pos_jobs[("[M+H]+", ev, "timsTOF")] = miss
            pos_caches[("[M+H]+", ev, "timsTOF")] = CACHE_DIR / "pos" / "MH_pos" / "timsTOF" / f"e{int(round(ev))}"

    pos_sims_by_key: dict[tuple[str, float], dict] = {}
    for ev, d in pos_mh_sims.items():
        pos_sims_by_key[("[M+H]+", float(ev))] = dict(d)
    for (ad, ev), want in sorted(pos_need_ae.items()):
        cdir = CACHE_DIR / "pos" / scorers._adduct_tag(ad) / "timsTOF" / f"e{int(round(ev))}"
        if cdir.is_dir():
            pos_sims_by_key[(ad, float(ev))] = simulated.store_lookup([cdir], want, glacier_sha256=pos_sha, adduct=ad, energy=ev, instrument="timsTOF")

    if pos_jobs:
        print(f"Simulating pos adduct_energy jobs on CPU: { {k: len(v) for k, v in pos_jobs.items()} }")
        made_pos, _ = simulated.simulate_missing_multi(
            pos_jobs, pos_ckpt, pos_sha, processes=4, threads=1, device="cpu", batch_size=64, caches=pos_caches, log=print
        )
        for (ad, ev, _), d in made_pos.items():
            pos_sims_by_key.setdefault((ad, float(ev)), {}).update(d)
            if ad == "[M+H]+":
                pos_mh_sims.setdefault(float(ev), {}).update(d)

    # Score affected pos_other rows with selective adduct_energy
    g2_orig = channels["glacier_v2"]["g2_hybrid"].to_numpy(np.float64)
    g2_new = g2_orig.copy()
    n_scored = 0
    n_keyerr = 0
    mids_scored: set[str] = set()

    mid_col = base["molecule_id"].astype(str).to_numpy()
    sm_col = base["smiles"].to_numpy()
    ds_col = base["dataset"].astype(str).to_numpy()

    for ds, (ds_mids, sp_dict) in spectra_by_ds.items():
        mid_to_code = {m: i for i, m in enumerate(ds_mids)}
        ds_rows = np.flatnonzero(po_row_mask & (ds_col == ds))
        for r_idx in ds_rows.tolist():
            mid = mid_col[r_idx]
            if mid not in affected_mids:
                continue
            sm = sm_col[r_idx]
            if not isinstance(sm, str):
                continue
            m_code = mid_to_code.get(mid)
            if m_code is None or m_code not in sp_dict:
                continue
            entries = sp_dict[m_code]
            try:
                v_ae = simulated.candidate_routed_similarity(
                    entries, sm, pos_mh_sims, {},
                    metric="hybrid", metric_scope="all", entropy_weight=0.5,
                    neg_sims_by_key=neg_sims_by_key, pos_sims_by_key=pos_sims_by_key,
                )
                g2_new[r_idx] = v_ae
                n_scored += 1
                mids_scored.add(mid)
            except KeyError:
                n_keyerr += 1

    print(f"Scored selective adduct_energy rows: {n_scored} across {len(mids_scored)} molecules (KeyErrors: {n_keyerr})")
    changed_rows = int(np.sum(np.isfinite(g2_new) & np.isfinite(g2_orig) & (np.abs(g2_new - g2_orig) > 1e-9)))
    print(f"Rows with changed g2_hybrid: {changed_rows}")

    # Standalone MRR@25 on pos_other
    standalone: dict[str, Any] = {}
    for label, arr in [("g2_orig_mh", g2_orig), ("g2_selective_ae", g2_new)]:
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
        standalone[label] = {"all70": float(np.mean(rrs_all)), "np40": float(np.mean(rrs_np)), "gnps30": float(np.mean(rrs_gnps))}

    # Judge on wave_d_s4_t1a
    ch_new = dict(channels)
    g2_df_new = channels["glacier_v2"].copy()
    g2_df_new["g2_hybrid"] = g2_new
    ch_new["glacier_v2"] = g2_df_new

    var_df_res = judge.score_arrangement_on_cube(molecules, base, ch_new, spec, tier="dev04", cube_dir=cube_dir)
    cmp = judge.compare_per_molecule(molecules, base_df_res, var_df_res, tier="dev04", n_boot=10000)
    verdict, reasons = judge.decide_verdict(cmp)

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

    print(f"\nPart #48b (pos_other) Judge Verdict (t1a): {verdict} ({reasons})")
    print(f"  pos_other np_0_4 (n=40): base={po_np_boot['base']:.4f} var={po_np_boot['variant']:.4f} diff={po_np_boot['diff']:+.4f} CI={po_np_boot['ci95']} (+{po_np_boot['better']}/-{po_np_boot['worse']})")
    print(f"  pos_other all    (n=70): base={po_all_boot['base']:.4f} var={po_all_boot['variant']:.4f} diff={po_all_boot['diff']:+.4f} CI={po_all_boot['ci95']} (+{po_all_boot['better']}/-{po_all_boot['worse']})")
    for sl_name in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "np_cho", "dev_pubchem_only"):
        r = cmp["noref"][sl_name]
        print(f"  {sl_name:18s}: base={r['base']:.4f} var={r['variant']:.4f} diff={r['diff']:+.4f} CI={r['ci95']} (+{r['better']}/-{r['worse']})")

    # Also check t1a_v2 library mode (light_lib_cutoff=0.80)
    spec_v2 = {**spec, "light_lib_cutoff": 0.80}
    base_v2 = judge.score_arrangement_on_cube(molecules, base, channels, spec_v2, tier="dev04", cube_dir=cube_dir)
    var_v2 = judge.score_arrangement_on_cube(molecules, base, ch_new, spec_v2, tier="dev04", cube_dir=cube_dir)
    cmp_v2 = judge.compare_per_molecule(molecules, base_v2, var_v2, tier="dev04", n_boot=10000)
    verdict_v2, reasons_v2 = judge.decide_verdict(cmp_v2)
    print(f"\nUnder t1a_v2 (light_lib_cutoff=0.80): verdict={verdict_v2}, np_0_4={cmp_v2['noref']['np_0_4']['diff']:+.4f} {cmp_v2['noref']['np_0_4']['ci95']}, enveda_0_4={cmp_v2['noref']['enveda_0_4']['diff']:+.4f}")

    out = {
        "n_pos_other_total": len(all_po_mids),
        "n_pos_other_np04": len(np_po_mids),
        "n_affected_with_h2o_nh4": len(affected_mids),
        "n_rows_scored": n_scored,
        "n_mols_scored": len(mids_scored),
        "n_keyerr": n_keyerr,
        "n_rows_changed": changed_rows,
        "standalone": standalone,
        "pos_other_np40_noref": po_np_boot,
        "pos_other_all70_noref": po_all_boot,
        "verdict_t1a": verdict,
        "reasons_t1a": reasons,
        "report_t1a": cmp,
        "verdict_t1a_v2": verdict_v2,
        "reasons_t1a_v2": reasons_v2,
        "report_t1a_v2": cmp_v2,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "part48b_pos_other_judge.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
