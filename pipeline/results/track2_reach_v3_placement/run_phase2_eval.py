"""Phase 2 of Reach v3 (Deep Research Idea #15): ingest Stage-2 scores, reproduce Reach v2, refit, place, judge.

Sub-commands (all 0 CU; no CASMI file is read; writes only to this checkout's `build/` and this folder):
  ingest --shard-out DIR [DIR ...]  verify the Colab shard outputs (SHA-256, completeness, finite channels)
                                    and split them into `score_cache/{ds}_stage2_scores.parquet`
  run [--cache-dir DIR]             the full evaluation:
     1. parity     Reach v2 record pool (wide + mmp), schema v1, 5-fold OOF, REACH_V2_POLICY -> judge lao
     2. variants   OOF probabilities for each (pool, feature schema) combination
     3. placement  nested leave-one-fold-out choice of the tier thresholds on folds 0-4 (noref). For held-out
                   fold f, the thresholds are chosen on probabilities from an inner OOF loop whose models never
                   saw fold f (20 extra fits per pool and schema); `assert_no_selection_leak` checks it
     4. judge      ranked dirs + `judge.py lao` (noref, twins) for every variant, `judge.py dirs` (Condition A)
                   for the baseline, the parity run and the tiered candidates; paired bootstrap tables against
                   the BASELINE (`live_v1_reachv2`: the rebuilt shipped pool with the shipped Reach v2
                   placement, specialist cross-fitted) and against the parity run

The fitting and every threshold choice use folds 0-4 only. A molecule's probabilities always come from a
specialist that did not see its fold; a molecule's tier thresholds always come from the other four folds, scored by
specialists that did not see the molecule's fold either.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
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
POOL_ROOT = OUT / "track2_reach_v2"
DEFAULT_CACHE = POOL_ROOT / "score_cache"
PLAN_DIR = POOL_ROOT / "colab_plan"
EVAL_DIR = OUT / "track2_reach_v3_placement"
RECORD_DIR = RES_DIR  # judge records and reports; `--smoke` redirects both into build/
MODES: tuple[str, ...] = ("noref", "twins")
CUT = 25
FOLDS = (0, 1, 2, 3, 4)
N_BOOT = 10_000
BOOT_SEED = 2026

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
POOL_FILES = {
    "wide": "wide_gen_v1",
    "unified": "unified24_gen_v1",
    "mmp": "mmp_gen_v1",
    "mmp_live": "mmp_live_gen_v1",
    "glyco_live": "glyco_live_gen_v1",
}
# Pool compositions: base (vnp1/vnp2/regio) + optional glyco + optional mmp gen files.
POOLS: dict[str, dict[str, str | None]] = {
    "record": {"base": "wide", "glyco": None, "mmp": "mmp"},               # the Reach v2 LAO record
    "live": {"base": "wide", "glyco": "glyco_live", "mmp": "mmp_live"},     # Reach v2 as wired in production
    "v3": {"base": "unified", "glyco": "glyco_live", "mmp": "mmp_live"},    # Idea #15 (b) on the live sources
}

REACH_V2_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
    prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
)

# Placement grid. Stage 1: admission threshold x tier 3; stage 2: tier 2 on top of the stage-1 choice.
PROB_THRESHOLDS = (0.08, 0.12, 0.16)
TIER3_PROBS = (None, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
TIER3_MARGINS = (None, 1.5, 2.0, 2.5)
TIER2_PROBS = (0.85, 0.90, 0.95)
TIER2_MARGINS = (1.5, 2.0, 3.0, 4.0)

# (pool, feature schema) combinations fitted by OOF, and the ones that get the nested placement selection.
COMBOS: tuple[tuple[str, str], ...] = (("record", "v1"), ("live", "v1"), ("live", "v2"), ("v3", "v1"), ("v3", "v2"))
NESTED: tuple[tuple[str, str], ...] = (("v3", "v2"), ("live", "v1"), ("live", "v2"), ("record", "v1"))
# The baseline every change is judged against: the rebuilt shipped pool with the shipped Reach v2 placement,
# specialist cross-fitted (OOF) like every variant. `record_v1_reachv2` is only the parity check of the old record.
BASELINE = "live_v1_reachv2"
PARITY = "record_v1_reachv2"
# The frozen production specialist (read-only). It was fitted on folds 0-4 of the `wide` pool, so on dev04 it is
# in-sample: its reading is reported for information and never used as the baseline of a decision.
PROD_SPEC_DIR = INPUTS / "track2_deep_reach_wide" / "production_specialist"

PROFILE = "wave_d_s4_t1a"
SCORERS_REQUIRED = frozenset({"ens4", "glacier_v2", "flare_v1", "flare_v2", "iceberg"})
SMOKE_CACHE = OUT / "track2_reach_v3_placement" / "smoke_cache"

# Selection constraints on the selection folds (stricter than the judge, so the judge's gates hold).
SEL_MAX_PUBCHEM_HARM = -0.004   # judge: dev_pubchem_only H_mrr25 < -0.005 fails
SEL_MAX_NP_COND_A = -0.0004     # judge dirs: NP04 noref diff < -0.0005 with CI below 0 is DROP
SEL_MAX_SUB_COND_A = -0.004     # judge dirs: Enveda / PubChem-only noref diff < -0.005 with CI below 0 is DROP


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gen_path(cache_dir: Path, ds: str, mode: str, pool: str) -> Path:
    return cache_dir / f"{ds}_{mode}_{POOL_FILES[pool]}.json"


# ---------------------------------------------------------------------------
# 0. Ingest the Colab shard outputs
# ---------------------------------------------------------------------------

def planned_candidate_files(plan_dir: Path) -> dict[str, str]:
    """Resolved path of every candidates file the plan wrote -> its shard name (`shard_<s>` or `topup`)."""
    out: dict[str, str] = {}
    ps = plan_dir / "plan_summary.json"
    if ps.is_file():
        for name, pl in json.loads(ps.read_text(encoding="utf-8"))["plans"].items():
            out[str(Path(pl["candidates"]).resolve())] = str(name)
    tp = plan_dir / "topup" / "topup_plan.json"
    if tp.is_file():
        out[str(Path(json.loads(tp.read_text(encoding="utf-8"))["candidates"]).resolve())] = "topup"
    return out


def check_shard_provenance(d: Path, rec: Mapping[str, Any], scores: pd.DataFrame, planned: Mapping[str, str]) -> dict[str, Any]:
    """Fail closed unless the shard scored exactly a planned candidates file, with the profile and every scorer."""
    if rec.get("profile") != PROFILE:
        raise RuntimeError(f"{d}: profile {rec.get('profile')!r} is not {PROFILE!r}")
    missing_scorers = sorted(SCORERS_REQUIRED - set(rec.get("scorers") or ()))
    if missing_scorers:
        raise RuntimeError(f"{d}: scorers {missing_scorers} did not run")
    cand_p = (d.parent / "candidates.parquet").resolve()
    if str(cand_p) not in planned:
        raise RuntimeError(f"{d}: {cand_p} is not a candidates file of the plan")
    cand_sha = _sha256(cand_p)
    rec_sha = (rec.get("inputs") or {}).get("candidates_sha256")
    if cand_sha != rec_sha:
        raise RuntimeError(f"{d}: scored candidates SHA-256 {rec_sha} != plan file {cand_p} {cand_sha}")
    cand = pq.read_table(cand_p, columns=["molecule_id", "key"]).to_pandas().astype(str)
    want = set(zip(cand["molecule_id"], cand["key"]))
    got = set(zip(scores["molecule_id"].astype(str), scores["key"].astype(str)))
    if want != got:
        raise RuntimeError(f"{d}: scored pairs differ from the plan file ({len(want - got)} unscored, {len(got - want)} unplanned)")
    ckpts = rec.get("checkpoints") or {}
    if not ckpts:
        raise RuntimeError(f"{d}: the record lists no checkpoints")
    return {
        "shard": planned[str(cand_p)], "candidates": str(cand_p), "candidates_sha256": cand_sha,
        "checkpoints": {str(k): {"sha256": v.get("sha256"), "bytes": v.get("bytes")} for k, v in sorted(ckpts.items())},
    }


def run_ingest(shard_out_dirs: Sequence[Path], cache_dir: Path, plan_dir: Path | None = None) -> dict[str, Any]:
    plan_dir = PLAN_DIR if plan_dir is None else plan_dir
    planned = planned_candidate_files(plan_dir)
    parts = []
    shard_recs = []
    ckpt_ref: dict[str, Any] | None = None
    for d in shard_out_dirs:
        d = Path(d).expanduser().resolve()
        rec = json.loads((d / "scores.record.json").read_text(encoding="utf-8"))
        sp = d / "scores.parquet"
        got = _sha256(sp)
        if got != rec["output"]["scores_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {sp}: {got} != {rec['output']['scores_sha256']}")
        tf32 = rec.get("parity_config", {}).get("tf32_disabled")
        if tf32 is not True:
            raise RuntimeError(f"{sp}: TF32 was not disabled (parity_config.tf32_disabled={tf32!r})")
        df = pq.read_table(sp).to_pandas().rename(columns=RENAME)
        missing_cols = [c for c in STAGE2_COLS if c not in df.columns]
        if missing_cols:
            raise RuntimeError(f"{sp}: missing columns {missing_cols}")
        prov = check_shard_provenance(d, rec, df, planned)
        ck = {k: v["sha256"] for k, v in prov["checkpoints"].items()}
        if ckpt_ref is None:
            ckpt_ref = ck
        elif ck != ckpt_ref:
            raise RuntimeError(f"{d}: checkpoint SHA-256 values differ from the first shard's")
        parts.append(df[STAGE2_COLS].copy())
        shard_recs.append({"dir": str(d), "scores_sha256": got, "n_rows": int(len(df)), "device": rec.get("device"),
                           "mode": rec.get("mode"), "profile": rec.get("profile"), "gpu_info": rec.get("gpu_info"),
                           "timing_s": rec.get("timing_s") or rec.get("counts"), **prov})
    if not parts:
        raise RuntimeError("no shard output given")
    allsc = pd.concat(parts, ignore_index=True)
    allsc["molecule_id"] = allsc["molecule_id"].astype(str)
    allsc["key"] = allsc["key"].astype(str)
    if allsc.duplicated(["molecule_id", "key"]).any():
        raise RuntimeError("duplicate (molecule_id, key) pairs across shards")

    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"profile": PROFILE, "checkpoints": shard_recs[0]["checkpoints"], "shards": shard_recs, "datasets": {}}
    tot = 0
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        need: set[tuple[str, str]] = set()
        for mode in MODES:
            for pool in POOL_FILES:
                gp = gen_path(cache_dir, ds, mode, pool)
                d = json.loads(gp.read_text(encoding="utf-8"))
                for cond in ("mA", "mB"):
                    for mid, rows in d[cond].items():
                        for r in rows:
                            need.add((str(mid), str(r["key"])))
        mids = {m for m, _ in need}
        sub = allsc[allsc["molecule_id"].isin(mids)]
        sub = sub[[p in need for p in zip(sub["molecule_id"], sub["key"])]].sort_values(["molecule_id", "key"]).reset_index(drop=True)
        miss = need - set(zip(sub["molecule_id"], sub["key"]))
        if miss:
            raise RuntimeError(f"[{ds}] {len(miss)} planned pairs have no Stage-2 score")
        for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
            n_bad = int((~np.isfinite(sub[col].to_numpy(np.float64))).sum())
            if n_bad:
                raise RuntimeError(f"[{ds}] {n_bad} non-finite values in {col}")
        g_or_i = np.isfinite(sub["glacier_v2"].to_numpy(np.float64)) | np.isfinite(sub["iceberg_bf"].to_numpy(np.float64))
        if not bool(g_or_i.all()):
            raise RuntimeError(f"[{ds}] {int((~g_or_i).sum())} rows have neither glacier_v2 nor iceberg_bf")
        outp = cache_dir / f"{ds}_stage2_scores.parquet"
        DC._atomic_write_parquet(outp, sub)
        manifest["datasets"][ds] = {
            "path": str(outp), "rows": int(len(sub)), "bytes": outp.stat().st_size, "sha256": _sha256(outp),
            "glacier_finite": int(np.isfinite(sub["glacier_v2"].to_numpy(np.float64)).sum()),
            "iceberg_finite": int(np.isfinite(sub["iceberg_bf"].to_numpy(np.float64)).sum()),
        }
        tot += len(sub)
        _log(f"[{ds}] {len(sub):,} Stage-2 scores verified")
    manifest["total_rows"] = int(tot)
    manifest["columns"] = STAGE2_COLS
    DC._atomic_write_json(cache_dir / "score_cache_manifest.json", manifest)
    DC._atomic_write_json(RECORD_DIR / "score_cache_manifest.json", manifest)
    _log(f"ingest: {tot:,} Stage-2 scores in {cache_dir}")
    return manifest


# ---------------------------------------------------------------------------
# 1. Static inputs: known candidates, Stage-2 scores mapped onto the combiner scale
# ---------------------------------------------------------------------------

def load_static(cache_dir: Path) -> dict[str, Any]:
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
        sc = pq.read_table(cache_dir / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
        sc["molecule_id"] = sc["molecule_id"].astype(str)
        sc["key"] = sc["key"].astype(str)
        vm = sc["molecule_id"].map(mol_to_idx)
        ok = vm.notna().to_numpy()
        sc = sc.loc[ok].reset_index(drop=True)
        vm_arr = vm.loc[ok].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [sc[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")], vm_arr, known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr, rk_v, sc["glacier_v2"].to_numpy(np.float64), sc["flare_v1"].to_numpy(np.float64),
            sc["flare_v2"].to_numpy(np.float64), sc["iceberg_bf"].to_numpy(np.float64), known["cv2_cfg"], known["comb_offsets"],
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
        _log(f"[{ds}] {len(sc):,} scored pairs mapped onto the combiner scale")
    base_rr: dict[str, pd.DataFrame] = {}
    mids = molecules["molecule_id"].astype(str).tolist()
    for mode in MODES:
        b = pd.concat([J.score_ranked_dir(base_dirs[(ds, mode)], truth) for ds in DC.DEV_DATASETS], ignore_index=True)
        base_rr[mode] = b.set_index("molecule_id").reindex(mids)
    return {
        "molecules": molecules, "truth": truth, "base_dirs": base_dirs, "mol_fold": mol_fold,
        "per_ds": per_ds, "masks": J.build_slice_masks(molecules, tier="dev04"), "base_rr": base_rr,
        "cache_dir": cache_dir,
    }


# ---------------------------------------------------------------------------
# 2. Per-molecule items, OOF specialist
# ---------------------------------------------------------------------------

def build_items(st: Mapping[str, Any], pool: str, mode: str, schema: str) -> list[dict[str, Any]]:
    comp = POOLS[pool]
    cache_dir = st["cache_dir"]
    truth = st["truth"]
    items: list[dict[str, Any]] = []
    for ds in DC.DEV_DATASETS:
        known_ch_map = st["per_ds"][ds]["known_ch_map"]
        smap = st["per_ds"][ds]["smap"]
        g_base = json.loads(gen_path(cache_dir, ds, mode, str(comp["base"])).read_text(encoding="utf-8"))
        g_gly = json.loads(gen_path(cache_dir, ds, mode, str(comp["glyco"])).read_text(encoding="utf-8")) if comp["glyco"] else None
        g_mmp = json.loads(gen_path(cache_dir, ds, mode, str(comp["mmp"])).read_text(encoding="utf-8")) if comp["mmp"] else None
        bdir = st["base_dirs"][(ds, mode)]
        mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
        mids_ds = mols_df["molecule_id"].astype(str).tolist()
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}
        merged = {}
        for cond in ("mA", "mB"):
            merged[cond] = DRS.merge_reach_v2_sources(
                mids_ds, g_base[cond],
                glyco_by_mol=(g_gly[cond] if g_gly else None),
                mmp_by_mol=(g_mmp[cond] if g_mmp else None),
            )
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
                if schema != LIR.FEATURE_SCHEMA_V1:
                    ctx.update(LIR.known_rank_context(ksp))
                fk_to_f: dict[int, tuple[float, int]] = {}
                for kr in krows:
                    fki = int(kr["formula_key"])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
                novels: list[dict[str, Any]] = []
                for g in glist:
                    sc = smap.get((mid, str(g["key"])))
                    if sc is None or not math.isfinite(sc["sp_neural"]):
                        continue
                    f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), def_f)
                    gc = dict(g)
                    gc.update(sc)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = sc["sp_neural"] + f_val
                    novels.append(gc)
                return novels, LIR.extract_pool_features(novels, ctx, schema=schema)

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


def _fit_on_folds(items: Sequence[Mapping[str, Any]], train_folds: Sequence[int], schema: str, random_state: int):
    """Fit one specialist on Condition B of the molecules of `train_folds` (NP weight 2.0, GNPS 1.0)."""
    tf = set(int(f) for f in train_folds)
    tr = [it for it in items if it["fold"] in tf and len(it["XB"]) > 0]
    X_tr = np.vstack([it["XB"] for it in tr])
    y_tr = np.concatenate([it["yB"] for it in tr])
    w_tr = np.concatenate([np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0) for it in tr])
    spec = LIR.LocalIsomerSpecialist(random_state=random_state, feature_schema=schema).fit(X_tr, y_tr, sample_weight=w_tr)
    return spec, y_tr


def run_inner_oof(items: Sequence[Mapping[str, Any]], schema: str) -> dict[int, dict[str, Any]]:
    """Selection probabilities for each held-out fold f, from models that never saw f.

    For each outer fold f and each other fold g, a specialist is fitted on the three folds that are neither f nor g
    and scores the molecules of fold g. Fold f's thresholds are then chosen on these probabilities only. Molecules of
    fold f and of the `external_check` fold get `None` (they never enter fold f's selection).
    """
    out: dict[int, dict[str, Any]] = {}
    for f in FOLDS:
        pA: list[np.ndarray | None] = [None] * len(items)
        pB: list[np.ndarray | None] = [None] * len(items)
        train_by_fold: dict[int, list[int]] = {}
        for g in FOLDS:
            if g == f:
                continue
            tr_folds = [x for x in FOLDS if x not in (f, g)]
            spec, _ = _fit_on_folds(items, tr_folds, schema, 1000 + 10 * f + g)
            train_by_fold[g] = tr_folds
            for i, it in enumerate(items):
                if it["fold"] != g:
                    continue
                pA[i] = spec.predict_proba(it["XA"]) if len(it["XA"]) else np.zeros(0)
                pB[i] = spec.predict_proba(it["XB"]) if len(it["XB"]) else np.zeros(0)
        out[f] = {"pA": pA, "pB": pB, "train_folds_by_fold": train_by_fold}
    return out


def assert_no_selection_leak(inner: Mapping[int, Mapping[str, Any]]) -> None:
    """Fail if any model behind fold f's selection probabilities was trained on fold f or on its own fold."""
    for f in FOLDS:
        tb = inner[f]["train_folds_by_fold"]
        if sorted(tb) != sorted(g for g in FOLDS if g != f):
            raise RuntimeError(f"fold {f}: selection folds {sorted(tb)} are not the four other folds")
        for g, tr in tb.items():
            if f in tr or g in tr:
                raise RuntimeError(f"fold {f}: the model that scored fold {g} for the selection was trained on {tr}")


def run_oof(items: list[dict[str, Any]], schema: str) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """5-fold OOF exactly as the Reach v2 record: train on XB of the other folds (NP weight 2.0)."""
    models: list[LIR.LocalIsomerSpecialist] = []
    pA = [np.zeros(len(it["novA"])) for it in items]
    pB = [np.zeros(len(it["novB"])) for it in items]
    stats = []
    for fold in FOLDS:
        spec, y_tr = _fit_on_folds(items, [f for f in FOLDS if f != fold], schema, 42 + fold)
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
        feats = LIR.FEATURES_BY_SCHEMA[schema]
        mono = LIR.MONOTONE_BY_SCHEMA[schema]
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
    diag = {
        "schema": schema, "folds": stats,
        "mean_np_auroc": round(float(np.mean([s["np_auroc"] for s in stats])), 4),
        "mean_np_ap": round(float(np.mean([s["np_ap"] for s in stats])), 4),
        "all_monotone_logit_weights_ge_0": bool(all(s["min_monotone_logit_weight"] >= -1e-12 for s in stats)),
    }
    return pA, pB, diag


# ---------------------------------------------------------------------------
# 3. Placement: in-memory scoring (same rule as `judge.score_ranked_dir`) and nested selection
# ---------------------------------------------------------------------------

def _place(admitted: Sequence[Mapping[str, Any]], tkeys: set[str]) -> float:
    for r in admitted:
        if int(r["rank"]) > CUT:
            break
        if str(r["key"]) in tkeys:
            return float(r["rank"])
    return float("nan")


def apply_policy(items, pA, pB, policy) -> dict[str, Any]:
    """Per-molecule places and generated counts for one policy (both conditions)."""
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
    """Align a policy's places to the cube's molecule order with the frozen baseline's Condition A."""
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
    for s in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "np_0_4", "dev_0_4", "np_cho", "timsbench", "np_light_le348", "np_heavy_gt348"):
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
    # Never lower Enveda natural products against the same probabilities under the Reach v2 placement.
    if s["enveda_0_4"]["n"] and s["enveda_0_4"]["net25"] < ref["enveda_0_4"]["net25"] - 1e-12:
        return False
    return True


def _policy_key(p: LIR.SpecialistAdmissionPolicy) -> str:
    return json.dumps({k: v for k, v in asdict(p).items() if k in ("prob_threshold_slot1", "tier3_prob", "tier3_margin", "tier2_prob", "tier2_margin")}, sort_keys=True)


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


def _simplicity(p: LIR.SpecialistAdmissionPolicy) -> tuple:
    # Prefer fewer tiers, then stricter thresholds / margins (deterministic tie-break).
    return (
        p.tier2_prob is not None, p.tier3_prob is not None,
        -(p.tier2_prob or 2.0), -(p.tier2_margin or 0.0), -(p.tier3_prob or 2.0), -(p.tier3_margin or 0.0),
        abs(p.prob_threshold_slot1 - 0.12),
    )


def choose(frames: Mapping[str, pd.DataFrame], pols: Mapping[str, LIR.SpecialistAdmissionPolicy], ref_key: str,
           masks: Mapping[str, np.ndarray], sel: np.ndarray, *, min_gain: float = 0.0) -> str:
    """Best feasible policy on the selection molecules by np_annotated Net@25%; `ref_key` if none beats it."""
    ref_s = slice_summary(frames[ref_key], masks, sel)
    best_key, best_val = ref_key, ref_s["np_annotated"]["net25"]
    for k in sorted(pols, key=lambda kk: _simplicity(pols[kk])):
        s = slice_summary(frames[k], masks, sel)
        if not _feasible(s, ref_s):
            continue
        v = s["np_annotated"]["net25"]
        if v > best_val + min_gain + 1e-12:
            best_key, best_val = k, v
    return best_key


def selection_inputs(f: str, items_n, pA_n, pB_n, inner: Mapping[int, Mapping[str, Any]]):
    """(items, pA, pB) on which fold `f`'s policy is chosen.

    For a held-out fold f in 0-4: the molecules of the four other folds, with the inner-OOF probabilities of
    `run_inner_oof` (models that never saw f). For `"all"` (the pick used only by the `external_check` fold, which no
    model or choice ever sees): the molecules of folds 0-4 with their ordinary OOF probabilities.
    """
    if f == "all":
        idx = [i for i, it in enumerate(items_n) if it["fold"] in FOLDS]
        return [items_n[i] for i in idx], [pA_n[i] for i in idx], [pB_n[i] for i in idx]
    fi = int(f)
    idx = [i for i, it in enumerate(items_n) if it["fold"] in FOLDS and it["fold"] != fi]
    pA_in, pB_in = inner[fi]["pA"], inner[fi]["pB"]
    if any(pA_in[i] is None or pB_in[i] is None for i in idx):
        raise RuntimeError(f"fold {f}: a selection molecule has no inner-OOF probability")
    return [items_n[i] for i in idx], [pA_in[i] for i in idx], [pB_in[i] for i in idx]


def nested_selection(st, items_n, pA_n, pB_n, inner, masks, *, allow_tier2: bool) -> dict[str, Any]:
    """Leave-one-fold-out choice of the placement policy on noref; returns per-fold picks and the all-fold pick.

    Fold f's pick is chosen on `selection_inputs(f, ...)`: inner-OOF probabilities from models that never saw f.
    Both the pick without the place-2 tier (`stage1`) and the final pick (`final`) are kept.
    """
    assert_no_selection_leak(inner)
    fold_arr = st["molecules"]["fold"].astype(str).to_numpy()
    pols: dict[str, LIR.SpecialistAdmissionPolicy] = {}
    picks: dict[str, Any] = {}
    full_cache: dict[str, pd.DataFrame] = {}
    for f in [*map(str, FOLDS), "all"]:
        it_s, pA_s, pB_s = selection_inputs(f, items_n, pA_n, pB_n, inner)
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
        k2 = k1
        if allow_tier2:
            g2 = [_frame(p) for p in stage2_grid(pols[k1])]
            k2 = choose(cache, {k: pols[k] for k in g2}, k1, masks, sel)
        picks[f] = {"stage1": json.loads(k1), "final": json.loads(k2), "n_selection_molecules": len(it_s),
                    "probabilities": "outer OOF (folds 0-4)" if f == "all" else f"inner OOF: each other fold g scored by a model trained on the three folds that are neither {f} nor g"}
        if f == "all":
            full_cache = cache
    # Information only: every policy of the "all" grid on folds 0-4 with the ordinary OOF probabilities.
    grid_table = []
    full_sel = np.isin(fold_arr, [str(x) for x in FOLDS])
    ref_all = _policy_key(REACH_V2_POLICY)
    ref_full = slice_summary(full_cache[ref_all], masks, full_sel)
    for k, fr in full_cache.items():
        s = slice_summary(fr, masks, full_sel)
        grid_table.append({"policy": json.loads(k), "feasible_all_folds": _feasible(s, ref_full),
                           **{f"{sl}_{m}": round(s[sl][m], 5) for sl in ("np_annotated", "enveda_0_4", "np_0_4", "dev_pubchem_only") for m in ("net25", "H")}})
    grid_table.sort(key=lambda r: -r["np_annotated_net25"])
    inner_prov = {str(f): {str(g): tr for g, tr in inner[f]["train_folds_by_fold"].items()} for f in FOLDS}
    return {"picks": picks, "grid_all_folds": grid_table, "n_policies": len(pols), "inner_train_folds": inner_prov}


def compose_nested(st, items, pA, pB, picks: Mapping[str, Any], which: str) -> dict[str, Any]:
    """Apply each held-out fold's own pick (`which` = stage1 | final); fold -1 molecules use the all-fold pick."""
    by_fold: dict[int, LIR.SpecialistAdmissionPolicy] = {}
    for f in FOLDS:
        by_fold[f] = replace(REACH_V2_POLICY, **{
            "prob_threshold_slot1": picks[str(f)][which]["prob_threshold_slot1"],
            "prob_threshold_slot2": picks[str(f)][which]["prob_threshold_slot1"],
            "tier3_prob": picks[str(f)][which]["tier3_prob"], "tier3_margin": picks[str(f)][which]["tier3_margin"],
            "tier2_prob": picks[str(f)][which]["tier2_prob"], "tier2_margin": picks[str(f)][which]["tier2_margin"],
        })
    pall = picks["all"][which]
    by_fold[-1] = replace(REACH_V2_POLICY, prob_threshold_slot1=pall["prob_threshold_slot1"], prob_threshold_slot2=pall["prob_threshold_slot1"],
                          tier3_prob=pall["tier3_prob"], tier3_margin=pall["tier3_margin"],
                          tier2_prob=pall["tier2_prob"], tier2_margin=pall["tier2_margin"])
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(items, pA, pB):
        pol = by_fold[it["fold"]]
        r = apply_policy([it], [a], [b], pol)
        for k in out:
            out[k].extend(r[k])
    return out


# ---------------------------------------------------------------------------
# 4. Ranked dirs, judge, paired tables
# ---------------------------------------------------------------------------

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


def judge_lao(name: str, root: Path, mode: str) -> dict[str, Any]:
    out_json = RECORD_DIR / f"judge_lao_{name}_{mode}_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
        "--base-a-dir", str(EVAL_DIR / "base_a" / mode), "--cond-a-dir", str(root / "cond_a" / mode),
        "--cond-b-dir", str(root / "cond_b" / mode), "--mode", mode, "--tier", "dev04",
        "--out-json", str(out_json), "--no-log",
    ], check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def judge_dirs(name: str, root: Path) -> dict[str, Any]:
    out_json = RECORD_DIR / f"judge_dirs_{name}_condA_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
        "--base-noref-dir", str(EVAL_DIR / "base_a" / "noref"), "--noref-dir", str(root / "cond_a" / "noref"),
        "--base-twins-dir", str(EVAL_DIR / "base_a" / "twins"), "--twins-dir", str(root / "cond_a" / "twins"),
        "--tier", "dev04", "--out-json", str(out_json), "--no-log",
    ], check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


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
    for s in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "np_0_4", "np_cho", "timsbench", "np_light_le348", "np_heavy_gt348", "dev_0_4"):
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
            "cand_net25": round(float(cand["net25"].to_numpy()[m].mean()), 4), "ref_net25": round(float(ref["net25"].to_numpy()[m].mean()), 4),
            "delta_net25": round(float(d_net.mean()), 4), "delta_net25_ci95": _boot_ci(d_net),
            "delta_H": round(float(d_h.mean()), 4), "delta_H_ci95": _boot_ci(d_h),
            "delta_G": round(float(d_g.mean()), 4), "delta_G_ci95": _boot_ci(d_g),
            "delta_hit25B": round(float((hit_c - hit_r).mean()), 4),
            "n_better": int((d_net > 1e-12).sum()), "n_worse": int((d_net < -1e-12).sum()),
        }
    return out


def _strip(res: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def score_inputs(cache_dir: Path, *, require_manifest: bool) -> dict[str, Any]:
    """Path, size and SHA-256 of each Stage-2 score file; fail unless they match the ingest manifest."""
    man_p = cache_dir / "score_cache_manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else None
    if require_manifest and man is None:
        raise RuntimeError(f"{man_p} is missing: run `ingest` on the real shard outputs first")
    out: dict[str, Any] = {"manifest": str(man_p) if man else None, "files": {}}
    for ds in DC.DEV_DATASETS:
        sp = cache_dir / f"{ds}_stage2_scores.parquet"
        sha = _sha256(sp)
        if man is not None and man["datasets"][ds]["sha256"] != sha:
            raise RuntimeError(f"{sp}: SHA-256 {sha} differs from the ingest manifest")
        out["files"][ds] = {"path": str(sp), "bytes": sp.stat().st_size, "sha256": sha}
    if man is not None:
        out["checkpoints"] = man.get("checkpoints")
        out["shards"] = [{k: s.get(k) for k in ("shard", "candidates_sha256", "scores_sha256", "mode", "device")} for s in man.get("shards", [])]
    return out


def run_all(cache_dir: Path, *, skip_judge: bool = False) -> dict[str, Any]:
    t0 = time.time()
    smoke = EVAL_DIR == OUT / "track2_reach_v3_placement" / "smoke"
    cache_dir = Path(cache_dir).expanduser().resolve()
    if not smoke and cache_dir == SMOKE_CACHE.resolve():
        raise RuntimeError(f"{cache_dir} holds synthetic smoke-test scores: never use it for Phase 2")
    inputs = score_inputs(cache_dir, require_manifest=not smoke)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    st = load_static(cache_dir)
    masks = st["masks"]
    report: dict[str, Any] = {"cache_dir": str(cache_dir), "smoke": smoke, "score_inputs": inputs,
                              "variants": {}, "oof": {}, "paired": {}, "judge": {}}

    combos = list(COMBOS)
    probs: dict[tuple[str, str, str], Any] = {}
    items_by: dict[tuple[str, str, str], list] = {}
    for pool, schema in combos:
        for mode in MODES:
            items = build_items(st, pool, mode, schema)
            pA, pB, diag = run_oof(items, schema)
            items_by[(pool, schema, mode)] = items
            probs[(pool, schema, mode)] = (pA, pB)
            report["oof"][f"{pool}_{schema}_{mode}"] = diag
            _log(f"OOF {pool}/{schema}/{mode}: AUROC {diag['mean_np_auroc']}, AP {diag['mean_np_ap']}, items {len(items)}")

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    def _register(name: str, mode: str, items, res):
        frames.setdefault(name, {})[mode] = per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = (items, res)

    # Fixed Reach v2 placement on every pool / schema (parity = record/v1).
    for pool, schema in combos:
        for mode in MODES:
            items = items_by[(pool, schema, mode)]
            pA, pB = probs[(pool, schema, mode)]
            _register(f"{pool}_{schema}_reachv2", mode, items, apply_policy(items, pA, pB, REACH_V2_POLICY))

    # The shipped specialist itself on the shipped pool (in-sample on dev04: information only).
    if ("live", "v1", "noref") in items_by and (PROD_SPEC_DIR / "specialist.record.json").is_file():
        spec_frozen, _pol, _rec = LIR.load_production_specialist(PROD_SPEC_DIR)
        for mode in MODES:
            items = items_by[("live", "v1", mode)]
            pA_f = [spec_frozen.predict_proba(it["XA"]) if len(it["XA"]) else np.zeros(0) for it in items]
            pB_f = [spec_frozen.predict_proba(it["XB"]) if len(it["XB"]) else np.zeros(0) for it in items]
            _register("live_v1_frozen_reachv2", mode, items, apply_policy(items, pA_f, pB_f, REACH_V2_POLICY))

    # Nested placement selection on the candidate pools (noref), applied per held-out fold in both modes.
    selections = {}
    for pool, schema in NESTED:
        it_n = items_by[(pool, schema, "noref")]
        pA_n, pB_n = probs[(pool, schema, "noref")]
        inner = run_inner_oof(it_n, schema)
        _log(f"inner OOF {pool}/{schema}: {sum(len(v['train_folds_by_fold']) for v in inner.values())} fits")
        sel = nested_selection(st, it_n, pA_n, pB_n, inner, masks, allow_tier2=True)
        selections[f"{pool}_{schema}"] = {"picks": sel["picks"], "n_policies": sel["n_policies"],
                                          "inner_train_folds": sel["inner_train_folds"], "grid_top": sel["grid_all_folds"][:25]}
        for which in ("stage1", "final"):
            name = f"{pool}_{schema}_nested_{'t3' if which == 'stage1' else 't3t2'}"
            for mode in MODES:
                items = items_by[(pool, schema, mode)]
                pA, pB = probs[(pool, schema, mode)]
                _register(name, mode, items, compose_nested(st, items, pA, pB, sel["picks"], which))
    report["selections"] = selections
    DC._atomic_write_json(RECORD_DIR / "placement_selection.json", selections)

    # In-memory slice summaries + paired tables against the baseline (rebuilt shipped pool, shipped placement),
    # against the parity run, and against the same pool and schema under the Reach v2 placement.
    ref_name = BASELINE if BASELINE in frames else PARITY
    report["baseline"] = ref_name
    for name in frames:
        report["variants"][name] = {mode: slice_summary(frames[name][mode], masks) for mode in MODES}
        report["paired"][f"{name}__vs__{ref_name}"] = {mode: paired_table(frames[name][mode], frames[ref_name][mode], masks) for mode in MODES}
        if ref_name != PARITY:
            report["paired"][f"{name}__vs__{PARITY}"] = {mode: paired_table(frames[name][mode], frames[PARITY][mode], masks) for mode in MODES}
    for pool, schema in NESTED:
        same = f"{pool}_{schema}_reachv2"
        t3 = f"{pool}_{schema}_nested_t3"
        t3t2 = f"{pool}_{schema}_nested_t3t2"
        report["paired"][f"{t3}__vs__{same}"] = {mode: paired_table(frames[t3][mode], frames[same][mode], masks) for mode in MODES}
        report["paired"][f"{t3t2}__vs__{t3}"] = {mode: paired_table(frames[t3t2][mode], frames[t3][mode], masks) for mode in MODES}

    if not skip_judge:
        for name in frames:
            for mode in MODES:
                items, res = results[name][mode]
                root = write_variant_dirs(st, name, mode, items, res)
                rec = judge_lao(name, root, mode)
                report["judge"].setdefault(name, {})[f"lao_{mode}"] = {
                    "verdict": rec["verdict"], "live_vs_cube_baseline": rec.get("live_vs_cube_baseline"),
                    "np_annotated": rec["slices"]["np_annotated"], "enveda_0_4": rec["slices"]["enveda_0_4"],
                    "dev_pubchem_only": rec["slices"]["dev_pubchem_only"], "dev_0_4": rec["slices"]["dev_0_4"],
                }
            if "nested" in name or name in (BASELINE, PARITY):
                rec_d = judge_dirs(name, EVAL_DIR / "variants" / name)
                report["judge"][name]["dirs_condA"] = {"verdict": rec_d.get("verdict"), "reasons": rec_d.get("reasons")}
            _log(f"judge {name}: " + ", ".join(f"{k}={v.get('verdict')}" for k, v in report["judge"][name].items()))

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(RECORD_DIR / "phase2_report.json", report)
    _log(f"Phase 2 done in {report['elapsed_seconds']} s")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("ingest")
    pi.add_argument("--shard-out", type=Path, nargs="+", required=True)
    pi.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    pi.add_argument("--plan-dir", type=Path, default=None, help="the plan the shards came from (default: the Colab plan dir)")
    pr = sub.add_parser("run")
    pr.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    pr.add_argument("--skip-judge", action="store_true")
    pr.add_argument("--smoke", action="store_true", help="dry run: write every output under build/track2_reach_v3_placement/smoke/")
    args = ap.parse_args(argv)
    global EVAL_DIR, RECORD_DIR, COMBOS, NESTED, PROB_THRESHOLDS, TIER3_PROBS, TIER3_MARGINS, TIER2_PROBS, TIER2_MARGINS
    if getattr(args, "smoke", False):
        # Dry run on synthetic scores: small grids, two variants, every output under build/.
        EVAL_DIR = OUT / "track2_reach_v3_placement" / "smoke"
        RECORD_DIR = EVAL_DIR / "records"
        RECORD_DIR.mkdir(parents=True, exist_ok=True)
        COMBOS = (("record", "v1"), ("live", "v1"), ("v3", "v2"))
        NESTED = (("v3", "v2"),)
        PROB_THRESHOLDS, TIER3_PROBS, TIER3_MARGINS = (0.12,), (None, 0.7), (None,)
        TIER2_PROBS, TIER2_MARGINS = (0.9,), (2.0,)
    if args.cmd == "ingest":
        run_ingest(args.shard_out, args.cache_dir, args.plan_dir)
    else:
        run_all(args.cache_dir, skip_judge=args.skip_judge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
