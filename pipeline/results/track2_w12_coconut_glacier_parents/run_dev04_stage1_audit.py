"""Phase 2: Full dev04 Stage-1 Disjoint Recall Audit & Stage-2 Pair Budget for W12 #59 GLACIER v2 Pos Parents.

Runs across all 4 dev04 datasets (folds 0-4, N=3,370; ZERO CASMI reads):
  - Loads merged `coconut_glacier_pos_parents.parquet` (419,506 leak-free unmeasured COCONUT 2.0
    GLACIER v2 `s3_arm3_v2.pt` `merge204060` parents).
  - Identifies `!promoted` and `!promoted & n_admitted_live < 2` queries under `reach_v3_p12_hygiene`.
  - Finds predicted-grounded unmeasured COCONUT parents (`vnp1` `CURATED_REACTIONS`, `min_modcos=0.60`,
    `min_matched_peaks=4`, `max_parents_per_mol=12`) with strict Condition B `del_map` self-deletion
    and ZERO child lookup in `PredictedParentIndex`.
  - Expands 1-step `vnp1` children deduplicated against `index.arrow` (exempting `del_map` in Cond B)
    and existing `live` Stage-1/2 pools (`score_cache/pools/{ds}_noref_live.parquet`).
  - Pre-filters raw children per query with `FLARE v2` (`flare_v2_ema.pt`, `strip_stereo=False`)
    and reports exact Stage-1 disjoint hits, decoy:hit ratios, and net-new Stage-2 pair counts across
    `modcos in {0.60, 0.65, 0.68, 0.70, 0.72}` x `K_child in {10, 20, 40, uncapped}`.
  - Audits neg-only missing `np_annotated` molecules to quantify Wave B (`s3_neg_v2.pt`) ROI.
"""
from __future__ import annotations

import importlib.util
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
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.flare import scorer as flare_scorer
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS, OUT

OUT_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w12_coconut_glacier_parents"
POS_STORE = WORK_OUT / "coconut_glacier_pos_parents.parquet"
SCORE_CACHE = INPUTS / "track2_reach_v2/score_cache"
E180_PATH = INPUTS / "isomer_rank/e180_only_keys.npy"
FLARE_V2_CKPT = INPUTS / "flare/flare_v2_ema.pt"

ALL_DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
N_PROC = 8

REACH_V3_P12_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
    prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
    tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_e180() -> set[str]:
    arr = np.load(E180_PATH, allow_pickle=False)
    return {k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in arr}


def _load_phase2_module():
    p = ROOT / "pipeline/results/track2_reach_v3_placement/run_phase2_eval.py"
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_e180_parent_only(row: dict[str, Any], e180: set[str]) -> bool:
    bpk = str(row.get("best_parent_key") or "")
    if bpk not in e180:
        return False
    if bool(row.get("has_regio")) or bool(row.get("has_glyco_core")) or bool(row.get("has_mmp_seed")):
        return False
    return True


def _filter_items_e180(items: list[dict[str, Any]], e180: set[str]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        keepA = [i for i, g in enumerate(it["novA"]) if not _is_e180_parent_only(g, e180)]
        keepB = [i for i, g in enumerate(it["novB"]) if not _is_e180_parent_only(g, e180)]
        novA = [it["novA"][i] for i in keepA]
        novB = [it["novB"][i] for i in keepB]
        XA = it["XA"][keepA] if len(keepA) else np.zeros((0, it["XA"].shape[1]), dtype=np.float64)
        XB = it["XB"][keepB] if len(keepB) else np.zeros((0, it["XB"].shape[1]), dtype=np.float64)
        yB = it["yB"][keepB] if len(keepB) else np.zeros(0, dtype=np.float64)
        it2 = dict(it)
        it2.update({"novA": novA, "novB": novB, "XA": XA, "XB": XB, "yB": yB})
        out.append(it2)
    return out


def main() -> None:
    t0 = time.time()
    _log("=== Step 1: Loading PredictedParentIndex (419,506 GLACIER v2 Pos parents) ===")
    pidx = PPI.PredictedParentIndex(POS_STORE, polarities=("pos",))
    _log(f"Loaded PredictedParentIndex: {pidx.n_entries:,} entries, {len(pidx.unique_fkeys):,} formulas ({pidx.seconds_to_build}s)")

    _log("=== Step 2: Identifying !promoted & isolated-fallback queries on dev04 ===")
    e180 = _load_e180()
    R = _load_phase2_module()
    st = R.load_static(SCORE_CACHE)
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    truth = J._load_truth_keys(list(ALL_DEV_DATASETS), base=base)
    idx = Index(INPUTS / "formula_to_isomer/index")

    items_nr = _filter_items_e180(R.build_items(st, "live", "noref", LIR.FEATURE_SCHEMA_V1), e180)
    pA_nr, pB_nr, _ = R.run_oof(items_nr, LIR.FEATURE_SCHEMA_V1)
    res_nr = R.apply_policy(items_nr, pA_nr, pB_nr, REACH_V3_P12_POLICY)
    admA_by_mid = {str(m): rows for m, rows in zip(res_nr["mid"], res_nr["admA"])}
    admB_by_mid = {str(m): rows for m, rows in zip(res_nr["mid"], res_nr["admB"])}

    mol_meta: dict[str, dict[str, Any]] = {}
    live_keys_A: dict[str, set[str]] = {}
    live_keys_B: dict[str, set[str]] = {}
    for it in items_nr:
        mid = str(it["molecule_id"])
        if mid not in fold_ok:
            continue
        prom_A = any(bool(r.get("promoted", False)) for r in it["rows_A"])
        prom_B = any(bool(r.get("promoted", False)) for r in it["rows_B"])
        n_adm_A = sum(1 for r in admA_by_mid[mid] if bool(r.get("is_generated", False)))
        n_adm_B = sum(1 for r in admB_by_mid[mid] if bool(r.get("is_generated", False)))
        tkeys = truth.get(mid, set())
        live_keys_A[mid] = {str(g["key"]) for g in it["novA"]}
        live_keys_B[mid] = {str(g["key"]) for g in it["novB"]}
        mol_meta[mid] = {
            "dataset": str(it["dataset"]),
            "unprom_A": not prom_A,
            "unprom_B": not prom_B,
            "fb_A": (not prom_A) and (n_adm_A < 2),
            "fb_B": (not prom_B) and (n_adm_B < 2),
            "in_live_B": bool(live_keys_B[mid] & tkeys),
        }

    # Top-2 formulas (`formula_llr_fix3` / `window5_prior_ppm`) per molecule
    cand_df = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "formula_key", "formula_llr_fix3", "is_answer"],
    ).to_pandas()
    cand_df["molecule_id"] = cand_df["molecule_id"].astype(str)
    cand_df = cand_df[cand_df["molecule_id"].isin(set(mol_meta.keys()))]

    top2_fks_union: dict[str, list[int]] = {}
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        sA = g.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False)
        tA = [int(x) for x in sA.index[:2]]
        gb = g[~g["is_answer"].astype(bool)]
        if not gb.empty:
            sB = gb.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False)
            tB = [int(x) for x in sB.index[:2]]
        else:
            tB = tA
        top2_fks_union[mid_s] = list(dict.fromkeys(tA + tB))

    # Load existing Stage-2 score cache keys so we know exact uncached pairs!
    cached_pairs_by_ds: dict[str, set[tuple[str, str]]] = {}
    for ds in ALL_DEV_DATASETS:
        sc_p = SCORE_CACHE / f"{ds}_stage2_scores.parquet"
        if sc_p.is_file():
            sc_df = pq.read_table(sc_p, columns=["molecule_id", "key"]).to_pandas()
            cached_pairs_by_ds[ds] = set(zip(sc_df["molecule_id"].astype(str), sc_df["key"].astype(str)))
        else:
            cached_pairs_by_ds[ds] = set()

    # Step 3: Run Stage-1 parent search + expansion + FLARE v2 scoring per dataset
    all_rows: list[dict[str, Any]] = []
    neg_only_audit: dict[str, Any] = {}

    for ds in ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        ds_mids = sorted(m for m, v in mol_meta.items() if v["dataset"] == ds and (v["unprom_A"] or v["unprom_B"]))
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_path = er / "spectra/spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spec_path, ds_mids)

        # Neg-only audit on molecules missing from live pool
        smol = np.asarray(flat_spec["mol"], np.int64)
        sadd = flat_spec["adduct"]
        has_pos_arr = np.zeros(len(ds_mids), dtype=bool)
        has_neg_arr = np.zeros(len(ds_mids), dtype=bool)
        for si, mi in enumerate(smol.tolist()):
            if 0 <= mi < len(ds_mids):
                if str(sadd[si]).endswith("-"):
                    has_neg_arr[mi] = True
                else:
                    has_pos_arr[mi] = True
        n_miss_live = 0
        n_miss_live_neg_only = 0
        for mi, mid in enumerate(ds_mids):
            if not mol_meta[mid]["in_live_B"]:
                n_miss_live += 1
                if has_neg_arr[mi] and not has_pos_arr[mi]:
                    n_miss_live_neg_only += 1
        neg_only_audit[ds] = {
            "n_unprom": len(ds_mids),
            "n_missing_from_live_B": n_miss_live,
            "n_missing_live_neg_only": n_miss_live_neg_only,
            "pct_missing_neg_only": round(100.0 * n_miss_live_neg_only / max(1, n_miss_live), 2),
        }

        # Strict Condition B answer masking (exclude both full keys and IK14s)
        excl_map = {m: set(truth.get(m, set())) for m in ds_mids}
        parents_by_mol, pst = PPI.find_predicted_grounded_parents(
            ds_mids,
            {m: top2_fks_union.get(m, []) for m in ds_mids},
            flat_spec,
            pidx,
            excluded_parent_keys_by_mol=excl_map,
            max_parents_per_mol=12,
            min_modcos=0.60,
            min_matched_peaks=4,
        )

        # Expand 1-step vnp1 children (exempting truth in Cond B; we tag keep_A and keep_B separately!)
        cands_by_mol, _ = PPI.generate_predicted_parent_candidates(
            parents_by_mol,
            idx=None,  # we check index.arrow separately for Cond A vs Cond B
            max_virtual_per_mol=64,
            max_products_per_parent=12,
        )

        # Deduplicate against index.arrow and live pools for Cond A and Cond B
        known_fk_cache: dict[int, set[str]] = {}

        def _kkeys(fk: int) -> set[str]:
            if fk not in known_fk_cache:
                lo, hi = idx.span(fk)
                known_fk_cache[fk] = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
            return known_fk_cache[fk]

        ds_rows: list[dict[str, Any]] = []
        cached_set = cached_pairs_by_ds[ds]
        for mid in ds_mids:
            tkeys = truth.get(mid, set())
            meta = mol_meta[mid]
            lvA = live_keys_A[mid]
            lvB = live_keys_B[mid]
            for c in cands_by_mol.get(mid, ()):
                ck = str(c["key"])
                fk = int(c["formula_key"])
                kset = _kkeys(fk)
                in_idx_A = ck in kset
                in_idx_B = ck in (kset - tkeys)
                keep_A = meta["unprom_A"] and (not in_idx_A) and (ck not in lvA)
                keep_B = meta["unprom_B"] and (not in_idx_B) and (ck not in lvB)
                if not (keep_A or keep_B):
                    continue
                ds_rows.append({
                    "molecule_id": mid,
                    "dataset": ds,
                    "key": ck,
                    "smiles": str(c["smiles"]),
                    "formula_key": fk,
                    "best_parent_key": str(c["best_parent_key"]),
                    "parent_modcos": float(c["parent_modcos"]),
                    "parent_n_matched": int(c["parent_n_matched"]),
                    "best_reaction": str(c["best_reaction"]),
                    "keep_A": keep_A,
                    "keep_B": keep_B,
                    "fb_A": keep_A and meta["fb_A"],
                    "fb_B": keep_B and meta["fb_B"],
                    "is_answer": ck in tkeys,
                    "in_stage2_cache": (mid, ck) in cached_set,
                })

        # Score raw disjoint candidates with FLARE v2 (`strip_stereo=False`)
        if ds_rows:
            u_mids = sorted({r["molecule_id"] for r in ds_rows})
            m2i = {m: i for i, m in enumerate(u_mids)}
            vmol = np.array([m2i[r["molecule_id"]] for r in ds_rows], dtype=np.int64)
            vsmis = [r["smiles"] for r in ds_rows]
            spec_rk = read_spectra(resolve(er / "spectra"), u_mids, ranker_columns=True)
            fl_out = flare_scorer.score_shortlist(
                FLARE_V2_CKPT, vmol, np.ones(len(vsmis), dtype=bool), vsmis, spec_rk, len(u_mids),
                adduct_weights_table="formate_equal", pooling="weighted-mean",
                flare_mode="combined", strip_stereo=False, processes=N_PROC, cache_dir=False,
                log=lambda *_: None,
            )
            for rec, sc in zip(ds_rows, np.asarray(fl_out["flare_score"], dtype=np.float64).tolist()):
                rec["flare_v2"] = float(sc) if np.isfinite(sc) else -1e9

        all_rows.extend(ds_rows)
        n_hits = len({r["molecule_id"] for r in ds_rows if r["keep_B"] and r["is_answer"]})
        _log(
            f"  [{ds}] unprom={len(ds_mids)}, grounded={pst['molecules_with_grounded_parent']}, "
            f"disjoint_cands={len(ds_rows)}, disjoint_hits_B={n_hits} ({time.time() - t0:.1f}s)"
        )

    df = pd.DataFrame(all_rows)
    out_pq = WORK_OUT / "dev04_pos_stage1_candidates.parquet"
    if not df.empty:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_pq, compression="zstd")

    # Summarize across modcos thresholds x FLARE v2 K_child caps x query scope
    grid_summary: dict[str, Any] = {}
    for scope_name, colA, colB in (("unprom_all", "keep_A", "keep_B"), ("isolated_fb_nlive_lt2", "fb_A", "fb_B")):
        grid_summary[scope_name] = {}
        for mc_thr in (0.60, 0.65, 0.68, 0.70, 0.72):
            sub_mc = df[(df["parent_modcos"] >= mc_thr) & (df[colA] | df[colB])].copy() if not df.empty else pd.DataFrame()
            for k_cap in (10, 20, 40, 999):
                k_lbl = f"mc{int(round(mc_thr*100))}_k{k_cap if k_cap < 999 else 'all'}"
                if sub_mc.empty:
                    grid_summary[scope_name][k_lbl] = {"total_pairs_AB": 0, "uncached_pairs_AB": 0}
                    continue
                sub_k = sub_mc.sort_values(
                    ["molecule_id", "flare_v2", "parent_modcos", "key"],
                    ascending=[True, False, False, True],
                ).groupby("molecule_id", sort=False).head(k_cap)
                sl_out: dict[str, Any] = {}
                for sname, dset in (
                    ("enveda_0_4", {"enveda_natural_products"}),
                    ("timsbench", {"timsbench_plant_standards"}),
                    ("public_natural_products", {"public_natural_products"}),
                    ("np_0_4", set(NP_DATASETS)),
                    ("gnps_timstof_stress", {"gnps_timstof_stress"}),
                    ("dev_0_4", set(ALL_DEV_DATASETS)),
                ):
                    s = sub_k[sub_k["dataset"].isin(dset)]
                    sB = s[s[colB]]
                    hits_B = int(sB.loc[sB["is_answer"], "molecule_id"].nunique())
                    sl_out[sname] = {
                        "pairs_AB": int(len(s)),
                        "uncached_pairs_AB": int((~s["in_stage2_cache"]).sum()),
                        "pairs_B": int(len(sB)),
                        "mols_B": int(sB["molecule_id"].nunique()),
                        "disjoint_hits_B": hits_B,
                        "decoy_to_hit_B": round((len(sB) - hits_B) / max(1, hits_B), 1) if hits_B > 0 else None,
                    }
                grid_summary[scope_name][k_lbl] = sl_out

    report = {
        "title": "W12 #59 Full dev04 Stage-1 Disjoint Recall Audit (419,506 GLACIER v2 Pos Parents)",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "pos_store_path": str(POS_STORE),
        "candidates_parquet": str(out_pq),
        "neg_only_missing_audit": neg_only_audit,
        "grid_summary": grid_summary,
    }
    out_json = OUT_DIR / "dev04_pos_stage1_audit.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    print("=== Neg-only missing audit ===", json.dumps(neg_only_audit, indent=2), flush=True)
    print("=== isolated_fb_nlive_lt2 (np_0_4 / enveda_0_4 / dev_0_4) ===", flush=True)
    for k_lbl, sl in grid_summary["isolated_fb_nlive_lt2"].items():
        if not isinstance(sl, dict) or "np_0_4" not in sl:
            continue
        np_s, ev_s, dev_s = sl["np_0_4"], sl["enveda_0_4"], sl["dev_0_4"]
        print(
            f"  {k_lbl:12s} | dev_uncached={dev_s['uncached_pairs_AB']:5d} (tot={dev_s['pairs_AB']:5d}) | "
            f"np04_hits={np_s['disjoint_hits_B']:2d} (pairs_B={np_s['pairs_B']:4d}, d:h={np_s['decoy_to_hit_B']}) | "
            f"enveda_hits={ev_s['disjoint_hits_B']:2d} (pairs_B={ev_s['pairs_B']:4d})",
            flush=True,
        )


if __name__ == "__main__":
    main()
