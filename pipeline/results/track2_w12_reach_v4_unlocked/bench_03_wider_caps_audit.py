"""W12 Bench 03 (0-CU): Audit wider Kaggle inference caps:
  (A) Wider shortlist (top = 200 and 250 across all masses, especially 350-500 Da vs <=350 Da and >500 Da)
  (B) Wider Stage-1 -> Stage-2 novel-candidate neural scoring (60-80/mol on !promoted queries):
      measure Stage-1 recall lift AND exact net-new uncached (molecule_id, key) pairs on dev04.

Zero CASMI reads; uses 12 CPU workers under nice -n 10; writes only to this worktree's
pipeline/results/track2_w12_reach_v4_unlocked/.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_reach_v4_unlocked"
CACHE_LIVE = INPUTS / "track2_reach_v2" / "score_cache"
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
PROCESSES = 12


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def audit_shortlist_depth(molecules: pd.DataFrame, base: pd.DataFrame, truth: dict[str, set[str]]) -> dict[str, Any]:
    """Audit where true answers sit in pre-shortlist rank (<=100, 101..200, 201..250, >250)
    broken down by mass band (<=350, 350-500, >500 Da) on dev04_cube."""
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    # Compute rank within each molecule using orig_row (pre-shortlist order in dev04_cube)
    out: dict[str, Any] = {}
    for band in ("le350", "350_500", "gt500", "all"):
        out[band] = {"np_0_4": {"n": 0, "le100": 0, "r101_200": 0, "r201_250": 0, "gt250": 0},
                     "enveda_0_4": {"n": 0, "le100": 0, "r101_200": 0, "r201_250": 0, "gt250": 0}}
    for (ds, mid), grp in base.groupby(["dataset", "molecule_id"], sort=False):
        m = str(mid)
        if m not in fold_ok or ds not in NP_DATASETS:
            continue
        tks = truth.get(m, set())
        if not tks:
            continue
        g_s = grp.sort_values("orig_row", kind="mergesort")
        hits = np.flatnonzero(g_s["key"].astype(str).isin(tks).to_numpy())
        if len(hits) == 0:
            continue
        best_r = int(hits[0]) + 1  # 1-based per-molecule rank in cube
        fk = int(g_s.iloc[int(hits[0])]["formula_key"]) & 0xFFFFFFFFFFFFFFFF
        mass = float(frules.mass_of(frules.unpack_keys(np.array([fk], dtype=np.uint64)))[0])
        band = "le350" if mass <= 350.0 else ("350_500" if mass <= 500.0 else "gt500")
        for b_key in (band, "all"):
            for sl in (("np_0_4", "enveda_0_4") if ds == "enveda_natural_products" else ("np_0_4",)):
                d = out[b_key][sl]
                d["n"] += 1
                if best_r <= 100:
                    d["le100"] += 1
                elif best_r <= 200:
                    d["r101_200"] += 1
                elif best_r <= 250:
                    d["r201_250"] += 1
                else:
                    d["gt250"] += 1
    _log(f"Shortlist depth audit (np_0_4): { {k: v['np_0_4'] for k, v in out.items()} }")
    return out


def audit_wider_stage2_caps(molecules: pd.DataFrame, base: pd.DataFrame, truth: dict[str, set[str]], e180: set[str]) -> dict[str, Any]:
    """Measure Stage-1 recall lift AND exact net-new uncached pairs on !promoted np_0_4 molecules
    when widening Stage-2 caps from (10, 6, 10) (~26/mol) to (25, 15, 25) (~65/mol) and (30, 20, 30) (~80/mol)."""
    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    pidx = R51A._build_filtered_pidx(idx, ref, e180)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", list(NP_DATASETS), ("noref",))
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))

    # Load all existing cached Stage-2 (molecule_id, key) pairs
    cached_pairs: set[tuple[str, str]] = set()
    for ds in NP_DATASETS:
        sp = CACHE_LIVE / f"{ds}_stage2_scores.parquet"
        if sp.is_file():
            t = pq.read_table(sp, columns=["molecule_id", "key"])
            for m, k in zip(t["molecule_id"].to_pylist(), t["key"].to_pylist()):
                cached_pairs.add((str(m), str(k)))

    cap_configs = {
        "shipped_10_6_10": (10, 6, 10),
        "wide_25_15_25": (25, 15, 25),
        "wide_30_20_30": (30, 20, 30),
    }
    agg = {k: {"np_hits": 0, "ev_hits": 0, "uncached_pairs": set(), "total_pairs": 0} for k in cap_configs}
    agg["raw_uncapped"] = {"np_hits": 0, "ev_hits": 0, "uncached_pairs": set(), "total_pairs": 0}

    for ds in NP_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        eval_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        rk_df = pq.read_table(base_dirs[(ds, "noref")] / "ranked.parquet").to_pandas()
        by_mid = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
        mids_all = sorted(
            str(m) for m in molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str)
            if str(m) in fold_ok and truth.get(str(m))
        )
        # Focus on !promoted molecules in Cond B (where wider Stage-2 scoring applies!)
        del_map = {m: set(truth[m]) for m in mids_all}
        unprom_mids = []
        for m in mids_all:
            g = by_mid.get(m)
            if g is None:
                unprom_mids.append(m)
                continue
            gb = g[~g["key"].astype(str).isin(del_map[m])]
            if not ("promoted" in gb.columns and bool(gb.head(2)["promoted"].astype(bool).any())):
                unprom_mids.append(m)

        flat_spec = VNS.load_flat_spectra(eval_dir / "spectra" / "spectra.parquet", unprom_mids)
        hidden, _ = read_hide(eval_dir / "hide_noref.parquet", unprom_mids, ref)
        excl_keys = {m: set(del_map[m]) for m in unprom_mids}
        if hidden is not None and len(hidden) > 0:
            hm = hidden // ref.n
            hr = hidden % ref.n
            h_kidx = ref.spectrum_key[hr]
            for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                kv = ref.keys[ki_h]
                ks = kv.decode("ascii") if isinstance(kv, (bytes, np.bytes_)) else str(kv)
                excl_keys.setdefault(unprom_mids[mi_h], set()).add(ks)

        top_f = R51A._load_top_formulas_from_base(base_dirs[(ds, "noref")])
        p1, _ = VNG.find_grounded_parents(
            unprom_mids, top_f, flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=excl_keys,
            max_parents_per_mol=12, min_modcos=0.50, min_matched_peaks=2,
        )
        p2, _ = DRW.find_grounded_2step_parents(
            unprom_mids, top_f, flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=excl_keys,
            max_parents_per_mol=16, min_modcos=0.58, min_matched_peaks=2,
        )
        v1, _ = VNG.generate_grounded_virtual_candidates(p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=128, processes=PROCESSES)
        v2, _ = DRW.generate_raw_2step_candidates(p2, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=128, processes=PROCESSES)

        # Also load shipped live pool hits for comparison
        live_df = pq.read_table(CACHE_LIVE / "pools" / f"{ds}_noref_live.parquet", columns=["molecule_id", "condition", "key"]).to_pandas()
        live_B = {}
        for m, k in zip(live_df.loc[live_df["condition"] == "B", "molecule_id"], live_df.loc[live_df["condition"] == "B", "key"]):
            live_B.setdefault(str(m), set()).add(str(k))

        for m in unprom_mids:
            # Sort v1 and v2 by max_parent_modcos desc (proxy for Stage-1 pre-rank ordering)
            r1 = sorted(v1.get(m, []), key=lambda c: (-float(c.get("max_parent_modcos", 0.0)), str(c["key"])))
            r2 = sorted(v2.get(m, []), key=lambda c: (-float(c.get("max_parent_modcos", 0.0)), str(c["key"])))
            lk = live_B.get(m, set())
            tks = truth[m]

            # Raw uncapped union with live
            u_raw = lk | {str(c["key"]) for c in r1} | {str(c["key"]) for c in r2}
            if u_raw & tks:
                agg["raw_uncapped"]["np_hits"] += 1
                if ds == "enveda_natural_products":
                    agg["raw_uncapped"]["ev_hits"] += 1
            for k in u_raw:
                if (m, k) not in cached_pairs:
                    agg["raw_uncapped"]["uncached_pairs"].add((m, k))
            agg["raw_uncapped"]["total_pairs"] += len(u_raw)

            for cname, (c1, c2, _) in cap_configs.items():
                u = lk | {str(c["key"]) for c in r1[:c1]} | {str(c["key"]) for c in r2[:c2]}
                if u & tks:
                    agg[cname]["np_hits"] += 1
                    if ds == "enveda_natural_products":
                        agg[cname]["ev_hits"] += 1
                for k in u:
                    if (m, k) not in cached_pairs:
                        agg[cname]["uncached_pairs"].add((m, k))
                agg[cname]["total_pairs"] += len(u)

        _log(f"[{ds}] audited {len(unprom_mids)} !promoted mols")

    out_caps = {}
    for k, v in agg.items():
        out_caps[k] = {
            "np_hits": v["np_hits"],
            "ev_hits": v["ev_hits"],
            "total_pairs": v["total_pairs"],
            "net_new_uncached_pairs": len(v["uncached_pairs"]),
        }
        _log(f"  [{k:16s}] np_hits={v['np_hits']}, ev_hits={v['ev_hits']}, net_new_uncached={len(v['uncached_pairs']):,}")
    return out_caps


def main() -> int:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    e180 = R51A._load_e180()
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(list(NP_DATASETS), base=base)

    sl_audit = audit_shortlist_depth(molecules, base, truth)
    cap_audit = audit_wider_stage2_caps(molecules, base, truth, e180)

    report = {
        "schema_version": "w12_bench03_wider_caps/v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "shortlist_depth_audit": sl_audit,
        "wider_stage2_caps_audit": cap_audit,
    }
    out_p = RES_DIR / "bench_03_wider_caps.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Saved {out_p} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
