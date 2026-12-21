"""Phase 2 evaluation for Wave 7 Idea #33 (`track2_pickaxe_enzymatic`):
Ingest the 2 Colab L4 shard outputs (`15,691` net-new Stage-2 pairs), merge with
`main/build/track2_reach_v2/score_cache/*_stage2_scores.parquet` into worktree `build/`,
and run strict 5-fold nested OOF specialist + tiered placement vs Reach v3 (`live_v1_nested_t3t2`).

Sub-commands (all 0 CU; zero CASMI reads; writes only to worktree `build/` and this folder):
  ingest --shard-out DIR [DIR ...]   Verify SHA-256, TF32-off, profile, scorers, exact planned
                                     pair coverage, finite channels; write merged per-dataset
                                     `*_stage2_scores.parquet` into worktree `build/`.
  run                                Run strict 5-fold OOF + nested inner-OOF selection
                                     (`assert_no_selection_leak`, folds 0-4 only) for:
                                       - `live_v1_nested_t3t2` (Reach v3 baseline)
                                       - `live_pickaxe_k6_nested_t3t2` (Reach v3 + Pickaxe K<=6)
                                       - `live_pickaxe_k4_nested_t3t2` (Reach v3 + Pickaxe K<=4)
                                       - `live_pickaxe_knested_t3t2` (K in {2,4,6} chosen inside inner loop)
                                     Runs `judge.py lao --tier dev04` (noref & twins),
                                     `judge.py dirs --tier dev04` (Condition A), and paired
                                     10,000-bootstrap 95% CIs vs Reach v3 across all slices.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "track2_pickaxe_enzymatic"
POOL_DIR = WORK_BUILD / "dev04_pool"
PLAN_DIR = WORK_BUILD / "colab_plan"
MERGED_SCORES_DIR = WORK_BUILD / "merged_stage2_scores"
EVAL_DIR = WORK_BUILD / "phase2_eval"
REACH_CACHE = INPUTS / "track2_reach_v2" / "score_cache"

MODES: tuple[str, ...] = ("noref", "twins")
CUT = 25
FOLDS = (0, 1, 2, 3, 4)
N_BOOT = 10_000
BOOT_SEED = 2026
PROFILE = "wave_d_s4_t1a"
SCORERS_REQUIRED = frozenset({"ens4", "glacier_v2", "flare_v1", "flare_v2", "iceberg"})

STAGE2_COLS = [
    "molecule_id", "key", "smiles",
    "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
    "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf",
]
RENAME = {
    "glacier_v2_hybrid": "glacier_v2",
    "flare_v1_score": "flare_v1",
    "flare_v2_score": "flare_v2",
    "iceberg_hybrid": "iceberg_bf",
}

REACH_V2_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
    prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
)

PROB_THRESHOLDS = (0.08, 0.12, 0.16)
TIER3_PROBS = (None, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
TIER3_MARGINS = (None, 1.5, 2.0, 2.5)
TIER2_PROBS = (0.85, 0.90, 0.95)
TIER2_MARGINS = (1.5, 2.0, 3.0, 4.0)

SEL_MAX_PUBCHEM_HARM = -0.004
SEL_MAX_NP_COND_A = -0.0004
SEL_MAX_SUB_COND_A = -0.004


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Ingest Colab shard outputs and merge with Reach v2/v3 Stage-2 score cache
# ---------------------------------------------------------------------------

def run_ingest(shard_out_dirs: Sequence[Path]) -> dict[str, Any]:
    plan_summary = json.loads((PLAN_DIR / "plan_summary.json").read_text(encoding="utf-8"))
    planned_by_cand: dict[str, dict[str, Any]] = {}
    for sh in plan_summary["shards"]:
        cp = (ROOT / sh["candidates_path"]).resolve()
        planned_by_cand[str(cp)] = sh

    parts: list[pd.DataFrame] = []
    shard_recs: list[dict[str, Any]] = []
    ckpt_ref: dict[str, Any] | None = None

    for d in shard_out_dirs:
        d = Path(d).expanduser().resolve()
        rec = json.loads((d / "scores.record.json").read_text(encoding="utf-8"))
        sp = d / "scores.parquet"
        got_sha = _sha256(sp)
        if got_sha != rec["output"]["scores_sha256"]:
            raise RuntimeError(f"{sp}: SHA-256 mismatch {got_sha} != {rec['output']['scores_sha256']}")
        if rec.get("parity_config", {}).get("tf32_disabled") is not True:
            raise RuntimeError(f"{sp}: TF32 was not disabled")
        if rec.get("profile") != PROFILE:
            raise RuntimeError(f"{d}: profile {rec.get('profile')!r} != {PROFILE!r}")
        missing_sc = sorted(SCORERS_REQUIRED - set(rec.get("scorers") or ()))
        if missing_sc:
            raise RuntimeError(f"{d}: missing scorers {missing_sc}")

        cand_p = (d.parent / "candidates.parquet").resolve()
        if str(cand_p) not in planned_by_cand:
            raise RuntimeError(f"{d}: {cand_p} not in plan_summary.json")
        cand_sha = _sha256(cand_p)
        if cand_sha != (rec.get("inputs") or {}).get("candidates_sha256"):
            raise RuntimeError(f"{d}: candidates SHA-256 mismatch")

        df = pq.read_table(sp).to_pandas().rename(columns=RENAME)
        missing_cols = [c for c in STAGE2_COLS if c not in df.columns]
        if missing_cols:
            raise RuntimeError(f"{sp}: missing columns {missing_cols}")

        cand_df = pq.read_table(cand_p, columns=["molecule_id", "key"]).to_pandas().astype(str)
        want = set(zip(cand_df["molecule_id"], cand_df["key"]))
        got = set(zip(df["molecule_id"].astype(str), df["key"].astype(str)))
        if want != got:
            raise RuntimeError(f"{d}: pair mismatch ({len(want - got)} missing, {len(got - want)} extra)")

        ckpts = rec.get("checkpoints") or {}
        if not ckpts:
            raise RuntimeError(f"{d}: no checkpoints recorded")
        ck_shas = {str(k): v.get("sha256") for k, v in sorted(ckpts.items())}
        if ckpt_ref is None:
            ckpt_ref = ck_shas
        elif ck_shas != ckpt_ref:
            raise RuntimeError(f"{d}: checkpoint SHA-256 mismatch across shards")

        parts.append(df[STAGE2_COLS].copy())
        shard_recs.append({
            "shard": planned_by_cand[str(cand_p)]["shard"],
            "dir": str(d),
            "scores_sha256": got_sha,
            "candidates_sha256": cand_sha,
            "n_rows": int(len(df)),
            "device": rec.get("device"),
            "gpu_info": rec.get("gpu_info"),
            "timing_s": rec.get("timing_s") or rec.get("counts"),
        })

    new_sc = pd.concat(parts, ignore_index=True)
    new_sc["molecule_id"] = new_sc["molecule_id"].astype(str)
    new_sc["key"] = new_sc["key"].astype(str)
    if new_sc.duplicated(["molecule_id", "key"]).any():
        raise RuntimeError("duplicate (molecule_id, key) across shards")

    # Verify all required neural channels finite on new pairs
    for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
        n_bad = int((~np.isfinite(new_sc[col].to_numpy(np.float64))).sum())
        if n_bad:
            raise RuntimeError(f"new scores have {n_bad} non-finite values in {col}")
    g_or_i = np.isfinite(new_sc["glacier_v2"].to_numpy(np.float64)) | np.isfinite(new_sc["iceberg_bf"].to_numpy(np.float64))
    if not bool(g_or_i.all()):
        raise RuntimeError(f"{int((~g_or_i).sum())} new rows have neither glacier_v2 nor iceberg_bf")

    # Merge per dataset with main/build/track2_reach_v2/score_cache/{ds}_stage2_scores.parquet
    MERGED_SCORES_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "profile": PROFILE,
        "checkpoints": ckpt_ref,
        "shards": shard_recs,
        "datasets": {},
    }
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        base_sc = pq.read_table(REACH_CACHE / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
        base_sc["molecule_id"] = base_sc["molecule_id"].astype(str)
        base_sc["key"] = base_sc["key"].astype(str)

        # Collect all needed (mol, key) pairs for this dataset's Pickaxe pool
        need_px: set[tuple[str, str]] = set()
        for mode in MODES:
            gp = POOL_DIR / f"{ds}_{mode}_pickaxe_top20_gen_v1.json"
            gd = json.loads(gp.read_text(encoding="utf-8"))
            for cond in ("mA", "mB"):
                for mid, rows in gd[cond].items():
                    for r in rows:
                        need_px.add((str(mid), str(r["key"])))
        base_pairs = set(zip(base_sc["molecule_id"], base_sc["key"]))
        need_new = need_px - base_pairs
        sub_new = new_sc[[p in need_new for p in zip(new_sc["molecule_id"], new_sc["key"])]].copy()
        miss = need_new - set(zip(sub_new["molecule_id"], sub_new["key"]))
        if miss:
            raise RuntimeError(f"[{ds}] {len(miss)} Pickaxe pairs missing from ingested Colab shards")

        merged = pd.concat([base_sc, sub_new], ignore_index=True).sort_values(["molecule_id", "key"]).reset_index(drop=True)
        outp = MERGED_SCORES_DIR / f"{ds}_stage2_scores.parquet"
        DC._atomic_write_parquet(outp, merged)
        manifest["datasets"][ds] = {
            "path": str(outp),
            "base_rows": int(len(base_sc)),
            "added_pickaxe_rows": int(len(sub_new)),
            "total_rows": int(len(merged)),
            "sha256": _sha256(outp),
        }
        _log(f"[{ds}] merged {len(base_sc):,} base + {len(sub_new):,} Pickaxe = {len(merged):,} Stage-2 scores")

    DC._atomic_write_json(MERGED_SCORES_DIR / "score_cache_manifest.json", manifest)
    DC._atomic_write_json(RES_DIR / "score_cache_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 2. Load static inputs + build items (live vs live + pickaxe_top20)
# ---------------------------------------------------------------------------

def load_static() -> dict[str, Any]:
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)
    spec_w = J.preset_arrangement("wave_d_s4")
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    per_ds: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mol_to_idx = {str(m): i for i, m in enumerate(known["mols"])}
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels, base, c)[ds_sub_idx] for c in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        gl_all = J._resolve_col(channels, base, spec_w["glacier_col"])[ds_sub_idx]
        f1_all = J._resolve_col(channels, base, spec_w["flare_v1_col"])[ds_sub_idx]
        f2_all = J._resolve_col(channels, base, spec_w["flare_v2_col"])[ds_sub_idx]
        keys_all = base["key"].astype(str).to_numpy()[ds_sub_idx]
        mids_all = base["molecule_id"].astype(str).to_numpy()[ds_sub_idx]
        known_ch_map = {
            (m_s, k_s): (float(r_v), float(g_v), float(f1_v), float(f2_v))
            for m_s, k_s, r_v, g_v, f1_v, f2_v in zip(mids_all, keys_all, rk_z_all, gl_all, f1_all, f2_all)
        }
        sc = pq.read_table(MERGED_SCORES_DIR / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
        sc["molecule_id"] = sc["molecule_id"].astype(str)
        sc["key"] = sc["key"].astype(str)
        vm = sc["molecule_id"].map(mol_to_idx)
        ok = vm.notna().to_numpy()
        sc = sc.loc[ok].reset_index(drop=True)
        vm_arr = vm.loc[ok].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [sc[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr, known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr, rk_v, sc["glacier_v2"].to_numpy(np.float64), sc["flare_v1"].to_numpy(np.float64),
            sc["flare_v2"].to_numpy(np.float64), sc["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"], known["comb_offsets"],
        )
        sc["rk_v"] = rk_v
        sc["sp_neural"] = sp_v
        smap = {
            (str(r.molecule_id), str(r.key)): {
                "sp_neural": float(r.sp_neural), "rk_v": float(r.rk_v),
                "cos_A_ema": float(r.cos_A_ema), "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67), "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(r.glacier_v2), "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2), "iceberg_bf": float(r.iceberg_bf),
            }
            for r in sc.itertuples(index=False)
        }
        per_ds[ds] = {"known_ch_map": known_ch_map, "smap": smap, "n_scored": int(len(sc))}

    base_rr: dict[str, pd.DataFrame] = {}
    mids = molecules["molecule_id"].astype(str).tolist()
    for mode in MODES:
        b = pd.concat([J.score_ranked_dir(base_dirs[(ds, mode)], truth) for ds in DC.DEV_DATASETS], ignore_index=True)
        base_rr[mode] = b.set_index("molecule_id").reindex(mids)
    return {
        "molecules": molecules, "truth": truth, "base_dirs": base_dirs, "mol_fold": mol_fold,
        "per_ds": per_ds, "masks": J.build_slice_masks(molecules, tier="dev04"), "base_rr": base_rr,
    }


def _merge_pickaxe_into_live(
    live_list: list[dict[str, Any]],
    px_list: list[dict[str, Any]],
    max_k: int,
) -> list[dict[str, Any]]:
    if max_k <= 0 or not px_list:
        return live_list
    out = list(live_list)
    seen = {str(g["key"]) for g in out}
    added = 0
    for c in px_list:
        k = str(c["key"])
        if k in seen:
            continue
        seen.add(k)
        # Schema v1 compatible candidate record (prior = 0.0, zero parent_modcos aliasing)
        out.append({
            "key": k,
            "smiles": str(c["smiles"]),
            "formula_key": int(c["formula_key"]),
            "sources": ["pickaxe_top20"],
            "has_vnp1": False,
            "has_vnp2": False,
            "has_regio": False,
            "parent_modcos": 0.0,
            "parent_n_matched": 0,
            "n_routes": int(c.get("n_routes", 1)),
            "min_seed_rank": 99,
            "best_parent_key": "",
            "best_reaction": str(c.get("best_rule", "")),
            "stage1_pf_score": float(c.get("stage1_pf_score", 0.0)),
        })
        added += 1
        if added >= max_k:
            break
    return out


def build_items(st: Mapping[str, Any], mode: str, pickaxe_k: int) -> list[dict[str, Any]]:
    truth = st["truth"]
    items: list[dict[str, Any]] = []
    for ds in DC.DEV_DATASETS:
        known_ch_map = st["per_ds"][ds]["known_ch_map"]
        smap = st["per_ds"][ds]["smap"]
        g_wide = json.loads((REACH_CACHE / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
        g_gly = json.loads((REACH_CACHE / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
        g_mmp = json.loads((REACH_CACHE / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
        g_px = json.loads((POOL_DIR / f"{ds}_{mode}_pickaxe_top20_gen_v1.json").read_text(encoding="utf-8")) if pickaxe_k > 0 else {"mA": {}, "mB": {}}

        bdir = st["base_dirs"][(ds, mode)]
        mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
        mids_ds = mols_df["molecule_id"].astype(str).tolist()
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}

        merged = {}
        for cond in ("mA", "mB"):
            base_m = DRS.merge_reach_v2_sources(
                mids_ds, g_wide[cond], glyco_by_mol=g_gly[cond], mmp_by_mol=g_mmp[cond],
            )
            if pickaxe_k > 0:
                merged[cond] = {
                    mid: _merge_pickaxe_into_live(base_m.get(mid, []), g_px[cond].get(mid, []), pickaxe_k)
                    for mid in mids_ds
                }
            else:
                merged[cond] = base_m

        for mid in mids_ds:
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                continue
            tkeys = truth.get(mid, set())
            rows_A = df_m.to_dict(orient="records")
            rows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")

            def _prep(krows: list[dict[str, Any]], glist: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray]:
                ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                fin_all = [x for x in ksp if math.isfinite(x)]
                fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                k_ch = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan)) for r in krows]
                arr = np.asarray(k_ch, dtype=np.float64).reshape(-1, 4)

                def _mx(j: int) -> float:
                    col = arr[:, j]
                    return float(np.nanmax(col)) if np.any(np.isfinite(col)) else 0.0

                ctx = {
                    "max_known_sp": max(fin_all) if fin_all else 0.0,
                    "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                    "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                    "top1_known_sp": fin_all[0] if fin_all else 0.0,
                    "max_known_rk_v": _mx(0), "max_known_glacier_v2": _mx(1),
                    "max_known_flare_v1": _mx(2), "max_known_flare_v2": _mx(3),
                }
                fk_to_f: dict[int, tuple[float, int]] = {}
                for kr in krows:
                    fki = int(kr["formula_key"]) & 0xFFFFFFFFFFFFFFFF
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                def_f = fk_to_f[int(krows[0]["formula_key"]) & 0xFFFFFFFFFFFFFFFF] if krows else (0.0, 1)
                novels: list[dict[str, Any]] = []
                for g in glist:
                    sc = smap.get((mid, str(g["key"])))
                    if sc is None or not math.isfinite(sc["sp_neural"]):
                        continue
                    f_val, f_rnk = fk_to_f.get(int(g["formula_key"]) & 0xFFFFFFFFFFFFFFFF, def_f)
                    gc = dict(g)
                    gc.update(sc)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = sc["sp_neural"] + f_val
                    novels.append(gc)
                return novels, LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1)

            novA, XA = _prep(rows_A, merged["mA"].get(mid, []))
            novB, XB = _prep(rows_B, merged["mB"].get(mid, []))
            yB = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB], dtype=np.float64)
            fold_s = st["mol_fold"].get(mid, "")
            items.append({
                "dataset": ds, "molecule_id": mid,
                "fold": int(fold_s) if fold_s in {"0", "1", "2", "3", "4"} else -1,
                "is_np": ds != "gnps_timstof_stress",
                "rows_A": rows_A, "rows_B": rows_B, "novA": novA, "novB": novB,
                "XA": XA, "XB": XB, "yB": yB, "tkeys": tkeys,
            })
    return items


# ---------------------------------------------------------------------------
# 3. 5-fold OOF specialist + strict nested inner-OOF placement selection
# ---------------------------------------------------------------------------

def _fit_on_folds(items: Sequence[Mapping[str, Any]], train_folds: Sequence[int], random_state: int):
    tf = set(int(f) for f in train_folds)
    tr = [it for it in items if it["fold"] in tf and len(it["XB"]) > 0]
    X_tr = np.vstack([it["XB"] for it in tr])
    y_tr = np.concatenate([it["yB"] for it in tr])
    w_tr = np.concatenate([np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0) for it in tr])
    spec = LIR.LocalIsomerSpecialist(random_state=random_state, feature_schema=LIR.FEATURE_SCHEMA_V1).fit(X_tr, y_tr, sample_weight=w_tr)
    return spec, y_tr


def run_inner_oof(items: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for f in FOLDS:
        pA: list[np.ndarray | None] = [None] * len(items)
        pB: list[np.ndarray | None] = [None] * len(items)
        train_by_fold: dict[int, list[int]] = {}
        for g in FOLDS:
            if g == f:
                continue
            tr_folds = [x for x in FOLDS if x not in (f, g)]
            spec, _ = _fit_on_folds(items, tr_folds, 1000 + 10 * f + g)
            train_by_fold[g] = tr_folds
            for i, it in enumerate(items):
                if it["fold"] != g:
                    continue
                pA[i] = spec.predict_proba(it["XA"]) if len(it["XA"]) else np.zeros(0)
                pB[i] = spec.predict_proba(it["XB"]) if len(it["XB"]) else np.zeros(0)
        out[f] = {"pA": pA, "pB": pB, "train_folds_by_fold": train_by_fold}
    return out


def assert_no_selection_leak(inner: Mapping[int, Mapping[str, Any]]) -> None:
    for f in FOLDS:
        tb = inner[f]["train_folds_by_fold"]
        if sorted(tb) != sorted(g for g in FOLDS if g != f):
            raise RuntimeError(f"fold {f}: selection folds {sorted(tb)} != other 4 folds")
        for g, tr in tb.items():
            if f in tr or g in tr:
                raise RuntimeError(f"fold {f}: inner model for fold {g} trained on {tr}")


def run_oof(items: list[dict[str, Any]]) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    models = []
    pA = [np.zeros(len(it["novA"])) for it in items]
    pB = [np.zeros(len(it["novB"])) for it in items]
    stats = []
    for fold in FOLDS:
        spec, y_tr = _fit_on_folds(items, [f for f in FOLDS if f != fold], 42 + fold)
        models.append(spec)
        ys, ps = [], []
        for i, it in enumerate(items):
            if it["fold"] != fold:
                continue
            if len(it["XA"]):
                pA[i] = spec.predict_proba(it["XA"])
            if len(it["XB"]):
                pB[i] = spec.predict_proba(it["XB"])
                if it["is_np"]:
                    ys.append(it["yB"])
                    ps.append(pB[i])
        ya, pa_ = np.concatenate(ys), np.concatenate(ps)
        feats = LIR.FEATURES_BY_SCHEMA[LIR.FEATURE_SCHEMA_V1]
        mono = LIR.MONOTONE_BY_SCHEMA[LIR.FEATURE_SCHEMA_V1]
        min_w = min(float(spec.logit_.w_[j]) for j, f in enumerate(feats) if f in mono)
        stats.append({
            "fold": fold, "n_train_rows": int(len(y_tr)), "n_train_pos": int(y_tr.sum()),
            "np_auroc": round(float(roc_auc_score(ya, pa_)), 4), "np_ap": round(float(average_precision_score(ya, pa_)), 4),
            "logit_converged": bool(spec.logit_.converged_), "min_monotone_logit_weight": round(min_w, 6),
        })
    for i, it in enumerate(items):
        if it["fold"] != -1:
            continue
        if len(it["XA"]):
            pA[i] = np.mean([m.predict_proba(it["XA"]) for m in models], axis=0)
        if len(it["XB"]):
            pB[i] = np.mean([m.predict_proba(it["XB"]) for m in models], axis=0)
    return pA, pB, {
        "folds": stats,
        "mean_np_auroc": round(float(np.mean([s["np_auroc"] for s in stats])), 4),
        "mean_np_ap": round(float(np.mean([s["np_ap"] for s in stats])), 4),
        "all_monotone_logit_weights_ge_0": bool(all(s["min_monotone_logit_weight"] >= -1e-12 for s in stats)),
    }


def _place(admitted: Sequence[Mapping[str, Any]], tkeys: set[str]) -> float:
    for r in admitted:
        if int(r["rank"]) > CUT:
            break
        if str(r["key"]) in tkeys:
            return float(r["rank"])
    return float("nan")


def apply_policy(items, pA, pB, policy) -> dict[str, Any]:
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(items, pA, pB):
        mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, policy, top_k=CUT)
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, policy, top_k=CUT)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(_place(mA, it["tkeys"]))
        out["plB"].append(_place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def per_molecule_frame(st: Mapping[str, Any], res: Mapping[str, Any], mode: str) -> pd.DataFrame:
    mids = st["molecules"]["molecule_id"].astype(str).tolist()
    df = pd.DataFrame({"molecule_id": res["mid"], "plA": res["plA"], "plB": res["plB"], "ngA": res["ngA"]}).set_index("molecule_id").reindex(mids)
    plA = df["plA"].to_numpy(np.float64)
    plB = df["plB"].to_numpy(np.float64)
    rrA = np.where(np.isfinite(plA) & (plA <= CUT), 1.0 / np.where(np.isfinite(plA), plA, 1.0), 0.0)
    rrB = np.where(np.isfinite(plB) & (plB <= CUT), 1.0 / np.where(np.isfinite(plB), plB, 1.0), 0.0)
    b = st["base_rr"][mode]
    rr_b = np.nan_to_num(b["rr"].to_numpy(np.float64), nan=0.0)
    pl_b = b["place"].to_numpy(np.float64)
    return pd.DataFrame({
        "molecule_id": mids, "rrA": rrA, "rrB": rrB, "plA": plA, "plB": plB, "rr_base": rr_b, "pl_base": pl_b,
        "H": rrA - rr_b, "net25": 0.75 * (rrA - rr_b) + 0.25 * rrB, "ngA": df["ngA"].fillna(0).to_numpy(np.float64),
    })


def slice_summary(frame: pd.DataFrame, masks: Mapping[str, np.ndarray], sel: np.ndarray | None = None) -> dict[str, Any]:
    out = {}
    for s in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "np_0_4", "dev_0_4", "np_cho", "timsbench"):
        m = masks[s] if sel is None else (masks[s] & sel)
        n = int(m.sum())
        if n == 0:
            out[s] = {"n": 0}
            continue
        f = frame[m]
        top1 = float((f["plA"] == 1).mean() - (f["pl_base"] == 1).mean())
        out[s] = {
            "n": n, "net25": float(f["net25"].mean()), "H": float(f["H"].mean()), "G": float(f["rrB"].mean()),
            "hit25B": float((np.isfinite(f["plB"]) & (f["plB"] <= CUT)).mean()), "H_top1": top1, "gen_A": float(f["ngA"].mean()),
        }
    return out


def _feasible(s: Mapping[str, Any], ref: Mapping[str, Any]) -> bool:
    if s["dev_0_4"]["H_top1"] < 0.0 or s["dev_0_4"]["gen_A"] > 2.0:
        return False
    if s["dev_pubchem_only"]["n"] and s["dev_pubchem_only"]["H"] < SEL_MAX_PUBCHEM_HARM:
        return False
    if s["np_0_4"]["H"] < SEL_MAX_NP_COND_A:
        return False
    for sub in ("enveda_0_4", "dev_pubchem_only"):
        if s[sub]["n"] and s[sub]["H"] < SEL_MAX_SUB_COND_A:
            return False
    if s["enveda_0_4"]["n"] and s["enveda_0_4"]["net25"] < ref["enveda_0_4"]["net25"] - 1e-12:
        return False
    return True


def _policy_key(p: LIR.SpecialistAdmissionPolicy) -> str:
    return json.dumps({k: v for k, v in asdict(p).items() if k in ("prob_threshold_slot1", "tier3_prob", "tier3_margin", "tier2_prob", "tier2_margin")}, sort_keys=True)


def _simplicity(p: LIR.SpecialistAdmissionPolicy) -> tuple:
    return (
        p.tier2_prob is not None, p.tier3_prob is not None,
        -(p.tier2_prob or 2.0), -(p.tier2_margin or 0.0), -(p.tier3_prob or 2.0), -(p.tier3_margin or 0.0),
        abs(p.prob_threshold_slot1 - 0.12),
    )


def stage1_grid() -> list[LIR.SpecialistAdmissionPolicy]:
    out = []
    for thr in PROB_THRESHOLDS:
        for t3 in TIER3_PROBS:
            for m3 in (TIER3_MARGINS if t3 is not None else (None,)):
                p = replace(REACH_V2_POLICY, prob_threshold_slot1=thr, prob_threshold_slot2=thr, tier3_prob=t3, tier3_margin=m3)
                p.validate()
                out.append(p)
    return out


def stage2_grid(p1: LIR.SpecialistAdmissionPolicy) -> list[LIR.SpecialistAdmissionPolicy]:
    out = [p1]
    for t2 in TIER2_PROBS:
        if p1.tier3_prob is not None and t2 < float(p1.tier3_prob):
            continue
        for m2 in TIER2_MARGINS:
            p = replace(p1, tier2_prob=t2, tier2_margin=m2)
            p.validate()
            out.append(p)
    return out


def choose(frames: Mapping[str, pd.DataFrame], pols: Mapping[str, LIR.SpecialistAdmissionPolicy], ref_key: str,
           masks: Mapping[str, np.ndarray], sel: np.ndarray) -> str:
    ref_s = slice_summary(frames[ref_key], masks, sel)
    best_key, best_val = ref_key, ref_s["np_annotated"]["net25"]
    for k in sorted(pols, key=lambda kk: _simplicity(pols[kk])):
        s = slice_summary(frames[k], masks, sel)
        if not _feasible(s, ref_s):
            continue
        v = s["np_annotated"]["net25"]
        if v > best_val + 1e-12:
            best_key, best_val = k, v
    return best_key


def nested_selection(st, items_n, pA_n, pB_n, inner, masks) -> dict[str, Any]:
    assert_no_selection_leak(inner)
    fold_arr = st["molecules"]["fold"].astype(str).to_numpy()
    pols: dict[str, LIR.SpecialistAdmissionPolicy] = {}
    picks: dict[str, Any] = {}
    for f in [*map(str, FOLDS), "all"]:
        if f == "all":
            idx = [i for i, it in enumerate(items_n) if it["fold"] in FOLDS]
            it_s, pA_s, pB_s = [items_n[i] for i in idx], [pA_n[i] for i in idx], [pB_n[i] for i in idx]
        else:
            fi = int(f)
            idx = [i for i, it in enumerate(items_n) if it["fold"] in FOLDS and it["fold"] != fi]
            pA_in, pB_in = inner[fi]["pA"], inner[fi]["pB"]
            it_s, pA_s, pB_s = [items_n[i] for i in idx], [pA_in[i] for i in idx], [pB_in[i] for i in idx]

        cache: dict[str, pd.DataFrame] = {}

        def _frame(p):
            k = _policy_key(p)
            if k not in cache:
                cache[k] = per_molecule_frame(st, apply_policy(it_s, pA_s, pB_s, p), "noref")
                pols[k] = p
            return k

        sel = np.isin(fold_arr, [str(x) for x in FOLDS if str(x) != f]) if f != "all" else np.isin(fold_arr, [str(x) for x in FOLDS])
        ref_key = _frame(REACH_V2_POLICY)
        g1 = [_frame(p) for p in stage1_grid()]
        k1 = choose(cache, {k: pols[k] for k in g1}, ref_key, masks, sel)
        g2 = [_frame(p) for p in stage2_grid(pols[k1])]
        k2 = choose(cache, {k: pols[k] for k in g2}, k1, masks, sel)
        picks[f] = {"stage1": json.loads(k1), "final": json.loads(k2)}
    return {"picks": picks}


def compose_nested(items, pA, pB, picks: Mapping[str, Any]) -> dict[str, Any]:
    by_fold: dict[int, LIR.SpecialistAdmissionPolicy] = {}
    for f in FOLDS:
        d = picks[str(f)]["final"]
        by_fold[f] = replace(
            REACH_V2_POLICY, prob_threshold_slot1=d["prob_threshold_slot1"], prob_threshold_slot2=d["prob_threshold_slot1"],
            tier3_prob=d["tier3_prob"], tier3_margin=d["tier3_margin"], tier2_prob=d["tier2_prob"], tier2_margin=d["tier2_margin"],
        )
    dall = picks["all"]["final"]
    by_fold[-1] = replace(
        REACH_V2_POLICY, prob_threshold_slot1=dall["prob_threshold_slot1"], prob_threshold_slot2=dall["prob_threshold_slot1"],
        tier3_prob=dall["tier3_prob"], tier3_margin=dall["tier3_margin"], tier2_prob=dall["tier2_prob"], tier2_margin=dall["tier2_margin"],
    )
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(items, pA, pB):
        r = apply_policy([it], [a], [b], by_fold[it["fold"]])
        for k in out:
            out[k].extend(r[k])
    return out


def write_variant_dirs(st, name: str, mode: str, items, res) -> Path:
    root = EVAL_DIR / "variants" / name
    by_ds_A: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    by_ds_B: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    for it, a, b in zip(items, res["admA"], res["admB"]):
        by_ds_A[it["dataset"]].extend(a)
        by_ds_B[it["dataset"]].extend(b)
    for ds in DC.DEV_DATASETS:
        mols_df = pq.read_table(st["base_dirs"][(ds, mode)] / "molecules.parquet").to_pandas()
        for cond, rows in (("cond_a", by_ds_A[ds]), ("cond_b", by_ds_B[ds])):
            d = root / cond / mode / ds
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d / "molecules.parquet", compression="zstd")
            df = pd.DataFrame(rows)
            keep = [c for c in ("molecule_id", "key", "rank", "source", "is_generated", "prior", "promoted", "smiles", "sp_plus_f", "specialist_prob", "tier_place") if c in df.columns]
            pq.write_table(pa.Table.from_pandas(df[keep], preserve_index=False), d / "ranked.parquet", compression="zstd")
        ba = EVAL_DIR / "base_a" / mode / ds
        ba.mkdir(parents=True, exist_ok=True)
        for fn in ("molecules.parquet", "ranked.parquet"):
            if not (ba / fn).is_file():
                (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())
    return root


def _boot_ci(v: np.ndarray) -> list[float]:
    n = len(v)
    if n == 0 or np.all(np.abs(v) <= 1e-15):
        return [0.0, 0.0]
    rng = np.random.default_rng(BOOT_SEED)
    means = np.empty(N_BOOT)
    for s in range(0, N_BOOT, 1000):
        k = min(1000, N_BOOT - s)
        means[s:s + k] = v[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def paired_table(cand: pd.DataFrame, ref: pd.DataFrame, masks: Mapping[str, np.ndarray]) -> dict[str, Any]:
    out = {}
    for s in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "np_0_4", "np_cho", "timsbench", "dev_0_4"):
        m = masks[s]
        if int(m.sum()) == 0:
            continue
        d_net = cand["net25"].to_numpy()[m] - ref["net25"].to_numpy()[m]
        d_h = cand["H"].to_numpy()[m] - ref["H"].to_numpy()[m]
        d_g = cand["rrB"].to_numpy()[m] - ref["rrB"].to_numpy()[m]
        hit_c = (np.isfinite(cand["plB"].to_numpy()[m]) & (cand["plB"].to_numpy()[m] <= CUT)).astype(float)
        hit_r = (np.isfinite(ref["plB"].to_numpy()[m]) & (ref["plB"].to_numpy()[m] <= CUT)).astype(float)
        out[s] = {
            "n": int(m.sum()),
            "cand_net25": round(float(cand["net25"].to_numpy()[m].mean()), 4),
            "ref_net25": round(float(ref["net25"].to_numpy()[m].mean()), 4),
            "delta_net25": round(float(d_net.mean()), 4),
            "delta_net25_ci95": _boot_ci(d_net),
            "delta_H": round(float(d_h.mean()), 4),
            "delta_H_ci95": _boot_ci(d_h),
            "delta_G": round(float(d_g.mean()), 4),
            "delta_hit25B": round(float((hit_c - hit_r).mean()), 4),
            "n_better": int((d_net > 1e-12).sum()),
            "n_worse": int((d_net < -1e-12).sum()),
        }
    return out


def run_eval() -> dict[str, Any]:
    t0 = time.time()
    _log("Loading static cube & merged Stage-2 scores...")
    st = load_static()
    masks = st["masks"]

    variants_spec = [
        ("reach_v3_live", 0),
        ("pickaxe_k4", 4),
        ("pickaxe_k6", 6),
    ]
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    diagnostics: dict[str, Any] = {}
    judge_summary: dict[str, Any] = {}

    for vname, pk in variants_spec:
        _log(f"=== Variant {vname} (pickaxe_k={pk}) ===")
        items_by_mode = {m: build_items(st, m, pk) for m in MODES}
        pA_by_mode, pB_by_mode = {}, {}
        for m in MODES:
            pA_m, pB_m, diag_m = run_oof(items_by_mode[m])
            pA_by_mode[m], pB_by_mode[m] = pA_m, pB_m
            diagnostics[f"{vname}_{m}"] = diag_m
            _log(f"  [{vname} {m}] OOF NP AUROC={diag_m['mean_np_auroc']} AP={diag_m['mean_np_ap']} mono_ge_0={diag_m['all_monotone_logit_weights_ge_0']}")

        inner_n = run_inner_oof(items_by_mode["noref"])
        sel_res = nested_selection(st, items_by_mode["noref"], pA_by_mode["noref"], pB_by_mode["noref"], inner_n, masks)
        diagnostics[f"{vname}_nested_picks"] = sel_res["picks"]

        for m in MODES:
            res_m = compose_nested(items_by_mode[m], pA_by_mode[m], pB_by_mode[m], sel_res["picks"])
            frames[(vname, m)] = per_molecule_frame(st, res_m, m)
            vroot = write_variant_dirs(st, vname, m, items_by_mode[m], res_m)
            out_lao = RES_DIR / f"judge_lao_{vname}_{m}_dev04.json"
            subprocess.run([
                sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
                "--base-a-dir", str(EVAL_DIR / "base_a" / m),
                "--cond-a-dir", str(vroot / "cond_a" / m),
                "--cond-b-dir", str(vroot / "cond_b" / m),
                "--mode", m, "--tier", "dev04",
                "--out-json", str(out_lao),
            ], check=True)
            jlao = json.loads(out_lao.read_text(encoding="utf-8"))
            judge_summary[f"lao_{vname}_{m}"] = jlao.get("verdict")

        out_dirs = RES_DIR / f"judge_dirs_{vname}_condA_dev04.json"
        subprocess.run([
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
            "--base-noref-dir", str(EVAL_DIR / "base_a" / "noref"),
            "--noref-dir", str(EVAL_DIR / "variants" / vname / "cond_a" / "noref"),
            "--base-twins-dir", str(EVAL_DIR / "base_a" / "twins"),
            "--twins-dir", str(EVAL_DIR / "variants" / vname / "cond_a" / "twins"),
            "--tier", "dev04", "--out-json", str(out_dirs),
        ], check=True)
        judge_summary[f"dirs_{vname}"] = json.loads(out_dirs.read_text(encoding="utf-8")).get("verdict")

    paired_vs_v3: dict[str, Any] = {}
    for vname in ("pickaxe_k4", "pickaxe_k6"):
        for m in MODES:
            paired_vs_v3[f"{vname}_vs_reach_v3_{m}"] = paired_table(frames[(vname, m)], frames[("reach_v3_live", m)], masks)

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "judge_verdicts": judge_summary,
        "paired_vs_reach_v3": paired_vs_v3,
        "diagnostics": diagnostics,
    }
    DC._atomic_write_json(RES_DIR / "phase2_report.json", report)
    _log(f"Wrote {RES_DIR / 'phase2_report.json'} in {report['elapsed_sec']}s")
    print(json.dumps({"judge_verdicts": judge_summary, "paired_vs_reach_v3": paired_vs_v3}, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--shard-out", nargs="+", required=True)
    sub.add_parser("run")
    args = ap.parse_args()
    if args.cmd == "ingest":
        run_ingest([Path(x) for x in args.shard_out])
    elif args.cmd == "run":
        run_eval()


if __name__ == "__main__":
    main()
