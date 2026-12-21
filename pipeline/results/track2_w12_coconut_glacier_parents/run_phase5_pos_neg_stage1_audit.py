"""Phase 5: Unified Pos+Neg GLACIER v2 PredictedParentIndex Stage-1 Audit & Net-New Neg Stage-2 Plan.

Runs across:
  1. 21-target timsTOF kill-test (`coconut_glacier_parents.parquet`, polarities=('pos','neg'))
  2. Full dev04 (`enveda`, `timsbench`, `public_np`, `gnps`, folds 0-4, 0 CASMI reads) Stage-1
     disjoint recall audit (`vnp1`, `mc >= 0.60`, `FLARE v2` pre-filter, strict Cond-B answer masking)
  3. Exact net-new uncached Neg pair counts (deduped against `SCORE_CACHE` + Pos `stage2_scores`)
     for `isolated_fb_nlive_lt2` (`mc60_k20`) and `unprom_all` (`mc60_k20` / `mc60_kall`), plus
     validated 0-CU `colab_batch_score.py --mode plan` bundles in `stage2_neg_colab_plans.json`.
"""
from __future__ import annotations

import hashlib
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
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4_stage2_lao as P4

OUT_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w12_coconut_glacier_parents"
UNIFIED_STORE = WORK_OUT / "coconut_glacier_parents.parquet"
POS_STAGE2_DIR = WORK_OUT / "stage2_scores"
NEG_PLAN_DIR = WORK_OUT / "stage2_neg_plan"
SCORE_CACHE = INPUTS / "track2_reach_v2/score_cache"
FLARE_V2_CKPT = INPUTS / "flare/flare_v2_ema.pt"

ALL_DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
N_PROC = 12


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    _log("=== Step 1: Loading Unified Pos+Neg PredictedParentIndex (839,012 rows) ===")
    pidx = PPI.PredictedParentIndex(UNIFIED_STORE, polarities=("pos", "neg"))
    _log(f"Loaded Unified PredictedParentIndex: {pidx.n_entries:,} entries, {len(pidx.unique_fkeys):,} formulas ({pidx.seconds_to_build}s)")

    _log("=== Step 2: Identifying !promoted & isolated-fallback queries on dev04 (`reach_v4_unlocked`) ===")
    e180 = R51A._load_e180()
    st = P2.load_static(SCORE_CACHE)
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    truth = J._load_truth_keys(list(ALL_DEV_DATASETS), base=base)
    idx = Index(INPUTS / "formula_to_isomer/index")

    items_nr = R51A._filter_items_e180(P2.build_items(st, "live", "noref", LIR.FEATURE_SCHEMA_V1), e180)
    _, pA_nr, pB_nr = P4.fit_oof_v1_models(items_nr)

    mol_meta: dict[str, dict[str, Any]] = {}
    live_keys_A: dict[str, set[str]] = {}
    live_keys_B: dict[str, set[str]] = {}
    for it, a, b in zip(items_nr, pA_nr, pB_nr):
        mid = str(it["molecule_id"])
        if mid not in fold_ok:
            continue
        mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, P4.REACH_V4_POLICY, top_k=25)
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, P4.REACH_V4_POLICY, top_k=25)
        prom_A = any(bool(r.get("promoted", False)) for r in mA)
        prom_B = any(bool(r.get("promoted", False)) for r in mB)
        n_adm_A = sum(1 for r in mA if bool(r.get("is_generated", False)))
        n_adm_B = sum(1 for r in mB if bool(r.get("is_generated", False)))
        live_keys_A[mid] = {str(g["key"]) for g in it["novA"]}
        live_keys_B[mid] = {str(g["key"]) for g in it["novB"]}
        mol_meta[mid] = {
            "dataset": str(it["dataset"]),
            "unprom_A": not prom_A,
            "unprom_B": not prom_B,
            "fb_A": (not prom_A) and (n_adm_A < 2),
            "fb_B": (not prom_B) and (n_adm_B < 2),
        }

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
        tB = [int(x) for x in gb.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False).index[:2]] if not gb.empty else tA
        top2_fks_union[mid_s] = list(dict.fromkeys(tA + tB))

    # Already-scored pairs: SCORE_CACHE + Pos Stage-2 scores
    already_scored_by_ds: dict[str, set[tuple[str, str]]] = {}
    for ds in ALL_DEV_DATASETS:
        s_set: set[tuple[str, str]] = set()
        for p in (SCORE_CACHE / f"{ds}_stage2_scores.parquet", POS_STAGE2_DIR / ds / "scores.parquet"):
            if p.is_file():
                sdf = pq.read_table(p, columns=["molecule_id", "key"]).to_pandas()
                s_set.update(zip(sdf["molecule_id"].astype(str), sdf["key"].astype(str)))
        already_scored_by_ds[ds] = s_set

    _log("=== Step 3: Running Unified Pos+Neg Stage-1 Audit across dev04 ===")
    all_rows: list[dict[str, Any]] = []
    for ds in ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        ds_mids = sorted(m for m, v in mol_meta.items() if v["dataset"] == ds and (v["unprom_A"] or v["unprom_B"]))
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_path = er / "spectra/spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spec_path, ds_mids)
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
        cands_by_mol, _ = PPI.generate_predicted_parent_candidates(
            parents_by_mol,
            idx=None,
            max_virtual_per_mol=64,
            max_products_per_parent=12,
        )

        known_fk_cache: dict[int, set[str]] = {}
        def _kkeys(fk: int) -> set[str]:
            if fk not in known_fk_cache:
                lo, hi = idx.span(fk)
                known_fk_cache[fk] = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
            return known_fk_cache[fk]

        ds_rows: list[dict[str, Any]] = []
        scored_set = already_scored_by_ds[ds]
        for mid in ds_mids:
            tkeys = truth.get(mid, set())
            meta = mol_meta[mid]
            lvA = live_keys_A[mid]
            lvB = live_keys_B[mid]
            for c in cands_by_mol.get(mid, ()):
                ck = str(c["key"])
                fk = int(c["formula_key"])
                kset = _kkeys(fk)
                keep_A = meta["unprom_A"] and (ck not in kset) and (ck not in lvA)
                keep_B = meta["unprom_B"] and (ck not in (kset - tkeys)) and (ck not in lvB)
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
                    "already_scored": (mid, ck) in scored_set,
                })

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
        n_new = sum(1 for r in ds_rows if not r["already_scored"])
        _log(
            f"  [{ds}] unprom={len(ds_mids)}, grounded={pst['molecules_with_grounded_parent']}, "
            f"total_cands={len(ds_rows)}, net_new_uncached={n_new}, disjoint_hits_B={n_hits} ({time.time() - t0:.1f}s)"
        )

    df = pd.DataFrame(all_rows)
    out_pq = WORK_OUT / "dev04_pos_neg_stage1_candidates.parquet"
    if not df.empty:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_pq, compression="zstd")

    # Summary for mc60_k20 (fb and unprom) & mc60_kall
    summary: dict[str, Any] = {}
    for scope, cA, cB in (("isolated_fb_nlive_lt2", "fb_A", "fb_B"), ("unprom_all", "keep_A", "keep_B")):
        summary[scope] = {}
        sub_s = df[df[cA] | df[cB]].copy()
        for k_cap in (20, 999):
            lbl = f"mc60_k{k_cap if k_cap < 999 else 'all'}"
            sk = sub_s.sort_values(
                ["molecule_id", "flare_v2", "parent_modcos", "key"],
                ascending=[True, False, False, True],
            ).groupby("molecule_id", sort=False).head(k_cap)
            sl_out = {}
            for sname, dset in (
                ("enveda_0_4", {"enveda_natural_products"}),
                ("timsbench", {"timsbench_plant_standards"}),
                ("public_natural_products", {"public_natural_products"}),
                ("np_0_4", set(NP_DATASETS)),
                ("gnps_timstof_stress", {"gnps_timstof_stress"}),
                ("dev_0_4", set(ALL_DEV_DATASETS)),
            ):
                s = sk[sk["dataset"].isin(dset)]
                sB = s[s[cB]]
                hits_B = int(sB.loc[sB["is_answer"], "molecule_id"].nunique())
                sl_out[sname] = {
                    "pairs_AB": int(len(s)),
                    "net_new_uncached_AB": int((~s["already_scored"]).sum()),
                    "pairs_B": int(len(sB)),
                    "disjoint_hits_B": hits_B,
                }
            summary[scope][lbl] = sl_out

    # Build 0-CU Colab plans for net-new uncached pairs in `unprom_all` `mc60_k20` (superset of `fb_lt2_mc60_k20`!)
    NEG_PLAN_DIR.mkdir(parents=True, exist_ok=True)
    sub_plan = df[df["keep_A"] | df["keep_B"]].sort_values(
        ["molecule_id", "flare_v2", "parent_modcos", "key"],
        ascending=[True, False, False, True],
    ).groupby("molecule_id", sort=False).head(20)
    unc = sub_plan[~sub_plan["already_scored"]].copy()

    plans: dict[str, Any] = {}
    commands: list[str] = []
    tot_new_k20 = 0
    for i, ds in enumerate(ALL_DEV_DATASETS, start=1):
        sub = (
            unc[unc["dataset"] == ds][["molecule_id", "key", "smiles"]]
            .drop_duplicates(subset=["molecule_id", "key"])
            .sort_values(["molecule_id", "key"])
            .reset_index(drop=True)
        )
        if sub.empty:
            plans[ds] = {"n_uncached_pairs": 0}
            continue
        cand_pq = NEG_PLAN_DIR / f"{ds}_neg_uncached_k20.parquet"
        pq.write_table(pa.Table.from_pandas(sub, preserve_index=False), cand_pq, compression="zstd")
        out_ds = WORK_OUT / "stage2_neg_scores" / ds
        session = f"w12-59-neg-s2-{i}"
        plan = CBS.build_plan(
            candidates_path=cand_pq,
            out_dir=out_ds,
            dataset=ds,
            view="up_to_3_spectra",
            profile="wave_d_s4",
            scorers_sel=CBS.DEFAULT_SCORERS,
            session=session,
            gpu="L4",
            fallback_gpu="T4,A100",
            timeout_seconds=1800,
            max_cu_budget=6.0,
            max_active_sessions=6,
        )
        tot_new_k20 += int(len(sub))
        cmd = (
            f".venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode colab "
            f"--candidates {cand_pq} --dataset {ds} --out {out_ds} "
            f"--profile wave_d_s4 --session {session} --gpu L4 --fallback-gpu T4,A100 "
            f"--timeout-seconds 1800 --max-cu-budget 6.0 --max-active-sessions 6"
        )
        commands.append(cmd)
        plans[ds] = {
            "n_uncached_pairs": int(len(sub)),
            "n_unique_molecules": int(sub["molecule_id"].nunique()),
            "candidates_parquet": str(cand_pq),
            "candidates_sha256": _sha256(cand_pq),
            "out_dir": str(out_ds),
            "session": session,
            "coordinator_cmd": cmd,
            "within_budget": bool(plan["cu_budget"]["within_budget"]),
        }

    plan_json = OUT_DIR / "stage2_neg_colab_plans.json"
    plan_json.write_text(json.dumps({
        "title": "W12 #59 Wave B Neg Net-New Stage-2 Plans (mc60_k20 unprom_all superset, 0-CU dry run)",
        "total_net_new_uncached_pairs": tot_new_k20,
        "casmi_files_read": 0,
        "datasets": plans,
        "coordinator_commands": commands,
    }, indent=2) + "\n", encoding="utf-8")

    audit_json = OUT_DIR / "dev04_pos_neg_stage1_audit.json"
    audit_json.write_text(json.dumps({
        "title": "W12 #59 Unified Pos+Neg dev04 Stage-1 Disjoint Recall Audit",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "unified_store": str(UNIFIED_STORE),
        "candidates_parquet": str(out_pq),
        "summary": summary,
        "net_new_k20_uncached_total": tot_new_k20,
    }, indent=2) + "\n", encoding="utf-8")

    _log(f"Wrote {audit_json} and {plan_json} in {round(time.time() - t0, 1)}s")
    print("=== Unified Pos+Neg Summary ===", json.dumps(summary, indent=2), flush=True)
    print(f"=== Total net-new uncached Neg pairs (mc60_k20 unprom_all): {tot_new_k20} ===", flush=True)


if __name__ == "__main__":
    main()
