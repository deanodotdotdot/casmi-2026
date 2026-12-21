"""Idea #51 Part A: e180 parent exclusion in RefParentIndex on reach_v3_p12 (0 CU, CPU-only).

Runs:
  1. Audit of e180_only_keys.npy in RefParentIndex and in build/track2_reach_v2/score_cache/pools/*_live.parquet
     across dev04 (enveda, timsbench, public_np, gnps; noref & twins; Cond A & Cond B).
  2. Level (i) Cache-level filter: exclude e180-parent-only candidates from the live pool and evaluate
     against reach_v3_p12 (OOF specialists, prob=0.12, tier3=0.70, tier2=0.90/margin=1.5) via official
     judge.py lao (Cond B, noref & twins) and judge.py dirs (Cond A, noref & twins).
  3. Level (ii) Stage-1 parent-cap rescue: rebuild Stage-1 vnp1 and vnp2 on np_0_4 (noref & twins, Cond B,
     strict hide + del_map) with e180 excluded BEFORE parent ranking/capping, measuring parent-slot
     occupancy, raw & capped Stage-1 recall lift, and net-new Stage-2 pair count vs score_cache.

Never reads any CASMI file. Never writes to main/build/. Caps CPU parallelism to <= 4 cores.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT

SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
E180_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
WORK_OUT = OUT / "track2_w9e_formula_reach" / "51a"
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
ALL_DEV_DATASETS = tuple(DC.DEV_DATASETS)
MODES = ("noref", "twins")
SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4")

# Exact reach_v3_p12 policy (wave_d_s4_t1a_v2_t1c_reach_v3_p12.json)
REACH_V3_P12_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2,
    protect_top_m=2,
    min_place=4,
    protect_library_hits=True,
    prob_threshold_slot1=0.12,
    prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.5,
    tier3_prob=0.70,
    tier3_margin=None,
    tier2_prob=0.90,
    tier2_margin=1.5,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_e180() -> set[str]:
    arr = np.load(E180_PATH, allow_pickle=False)
    return {k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in arr}


def _load_phase2_module():
    p = WT / "pipeline/results/track2_reach_v3_placement/run_phase2_eval.py"
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_e180_parent_only(row: dict[str, Any], e180: set[str]) -> bool:
    bpk = str(row.get("best_parent_key") or "")
    if bpk not in e180:
        return False
    # Non-parent sources can independently justify the candidate
    if bool(row.get("has_regio")) or bool(row.get("has_glyco_core")) or bool(row.get("has_mmp_seed")):
        return False
    return True


def run_audit(e180: set[str]) -> dict[str, Any]:
    _log("=== Part 1: Audit e180 in RefParentIndex & score_cache/pools/*_live.parquet ===")
    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    n_e180_pidx = sum(1 for k in pidx.keys if k in e180)
    n_e180_np_pidx = sum(1 for k, is_np in zip(pidx.keys, pidx.is_np) if k in e180 and bool(is_np))

    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(list(ALL_DEV_DATASETS), base=base)
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))

    pool_audit: dict[str, Any] = {}
    totals_by_cond: dict[str, dict[str, int]] = {}
    for ds in ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        pool_audit[ds] = {}
        for mode in MODES:
            p = SCORE_CACHE / "pools" / f"{ds}_{mode}_live.parquet"
            df = pq.read_table(p).to_pandas()
            df = df[df["molecule_id"].astype(str).isin(fold_ok)].copy()
            mode_res: dict[str, Any] = {}
            for cond in ("A", "B"):
                sub = df[df["condition"] == cond]
                n_total = len(sub)
                bpk = sub["best_parent_key"].fillna("").astype(str)
                in_e180 = bpk.isin(e180)
                non_parent = (
                    sub["has_regio"].astype(bool)
                    | sub["has_glyco_core"].astype(bool)
                    | sub["has_mmp_seed"].astype(bool)
                )
                e180_only = in_e180 & (~non_parent)
                is_hit = pd.Series(
                    [str(k) in truth.get(str(m), set()) for m, k in zip(sub["molecule_id"], sub["key"])],
                    index=sub.index,
                )
                n_e180_any = int(in_e180.sum())
                n_e180_only = int(e180_only.sum())
                n_hits_total = int(is_hit.sum())
                n_hits_e180_any = int((is_hit & in_e180).sum())
                n_hits_e180_only = int((is_hit & e180_only).sum())
                # Breakdown by source flags among e180_only
                by_src = {}
                for col in ("has_vnp1", "has_vnp2", "has_glyco_parent", "has_mmp_parent"):
                    m_col = sub[col].astype(bool)
                    by_src[col] = {
                        "total": int(m_col.sum()),
                        "e180_best_parent": int((m_col & in_e180).sum()),
                        "e180_only": int((m_col & e180_only).sum()),
                        "e180_only_hits": int((m_col & e180_only & is_hit).sum()),
                    }
                mode_res[cond] = {
                    "n_cands": n_total,
                    "n_e180_best_parent": n_e180_any,
                    "pct_e180_best_parent": round(100.0 * n_e180_any / max(1, n_total), 3),
                    "n_e180_parent_only": n_e180_only,
                    "pct_e180_parent_only": round(100.0 * n_e180_only / max(1, n_total), 3),
                    "n_hits_total": n_hits_total,
                    "n_hits_e180_best_parent": n_hits_e180_any,
                    "n_hits_e180_parent_only": n_hits_e180_only,
                    "by_source": by_src,
                }
                bucket = f"{'np' if ds in NP_DATASETS else 'gnps'}_{mode}_{cond}"
                t = totals_by_cond.setdefault(bucket, {"n_cands": 0, "n_e180_any": 0, "n_e180_only": 0, "n_hits": 0, "n_hits_e180_only": 0})
                t["n_cands"] += n_total
                t["n_e180_any"] += n_e180_any
                t["n_e180_only"] += n_e180_only
                t["n_hits"] += n_hits_total
                t["n_hits_e180_only"] += n_hits_e180_only
            pool_audit[ds][mode] = mode_res

    for b, t in sorted(totals_by_cond.items()):
        _log(
            f"  audit {b:<16s}: cands={t['n_cands']:6d}, e180_any={t['n_e180_any']:5d} ({100*t['n_e180_any']/max(1,t['n_cands']):5.2f}%), "
            f"e180_only={t['n_e180_only']:5d} ({100*t['n_e180_only']/max(1,t['n_cands']):5.2f}%), "
            f"hits={t['n_hits']:4d}, e180_only_hits={t['n_hits_e180_only']:3d}"
        )

    return {
        "ref_parent_index": {
            "total_parents": pidx.n_parents,
            "e180_parents": n_e180_pidx,
            "pct_e180": round(100.0 * n_e180_pidx / max(1, pidx.n_parents), 2),
            "e180_np_parents": n_e180_np_pidx,
            "non_e180_parents": pidx.n_parents - n_e180_pidx,
        },
        "live_pool_dev04": pool_audit,
        "totals": totals_by_cond,
    }


def _filter_items_e180(items: list[dict[str, Any]], e180: set[str]) -> list[dict[str, Any]]:
    """Return a copy of items with e180-parent-only candidates removed from novA/XA and novB/XB/yB."""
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


def _run_judge_dirs(cand_root: Path, base_noref: Path, base_twins: Path, out_json: Path) -> dict[str, Any]:
    cmd = [
        sys.executable, "-I", str(WT / "pipeline/evaluation/judge.py"),
        "dirs",
        "--base-noref-dir", str(base_noref),
        "--noref-dir", str(cand_root / "cond_a" / "noref"),
        "--base-twins-dir", str(base_twins),
        "--twins-dir", str(cand_root / "cond_a" / "twins"),
        "--tier", "dev04",
        "--out-json", str(out_json),
        "--no-log",
    ]
    res = subprocess.run(cmd, cwd=str(WT), capture_output=True, text=True)
    if res.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"judge dirs failed ({res.returncode}): {res.stderr}\n{res.stdout}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _run_judge_lao(cand_root: Path, base_a_dir: Path, mode: str, out_json: Path) -> dict[str, Any]:
    cmd = [
        sys.executable, "-I", str(WT / "pipeline/evaluation/judge.py"),
        "lao",
        "--base-a-dir", str(base_a_dir),
        "--cond-a-dir", str(cand_root / "cond_a" / mode),
        "--cond-b-dir", str(cand_root / "cond_b" / mode),
        "--mode", mode,
        "--tier", "dev04",
        "--out-json", str(out_json),
        "--no-log",
    ]
    res = subprocess.run(cmd, cwd=str(WT), capture_output=True, text=True)
    if res.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"judge lao failed ({res.returncode}): {res.stderr}\n{res.stdout}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_level1_cache_filter(e180: set[str]) -> dict[str, Any]:
    _log("=== Part 2: Level (i) Cache-level e180 filter on reach_v3_p12 (dev04 LAO + dirs) ===")
    R = _load_phase2_module()
    R.EVAL_DIR = WORK_OUT / "variants"
    R.RECORD_DIR = HERE
    R.EVAL_DIR.mkdir(parents=True, exist_ok=True)

    st = R.load_static(SCORE_CACHE)
    masks = st["masks"]
    out: dict[str, Any] = {"policy": asdict(REACH_V3_P12_POLICY), "modes": {}}
    root_base_last = None
    root_filt_last = None

    for mode in MODES:
        items_base = R.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        items_filt = _filter_items_e180(items_base, e180)

        pA_base, pB_base, diag_base = R.run_oof(items_base, LIR.FEATURE_SCHEMA_V1)
        pA_filt, pB_filt, diag_filt = R.run_oof(items_filt, LIR.FEATURE_SCHEMA_V1)

        res_base = R.apply_policy(items_base, pA_base, pB_base, REACH_V3_P12_POLICY)
        res_filt = R.apply_policy(items_filt, pA_filt, pB_filt, REACH_V3_P12_POLICY)

        f_base = R.per_molecule_frame(st, res_base, mode)
        f_filt = R.per_molecule_frame(st, res_filt, mode)
        s_base = R.slice_summary(f_base, masks)
        s_filt = R.slice_summary(f_filt, masks)
        paired = R.paired_table(f_filt, f_base, masks)

        root_base = R.write_variant_dirs(st, "reach_v3_p12_base", mode, items_base, res_base)
        root_filt = R.write_variant_dirs(st, "reach_v3_p12_no_e180_cache", mode, items_filt, res_filt)
        root_base_last = root_base
        root_filt_last = root_filt

        lao_base_json = HERE / f"judge_lao_51a_base_p12_{mode}_dev04.json"
        lao_filt_json = HERE / f"judge_lao_51a_cache_filter_{mode}_dev04.json"

        rec_lao_base = _run_judge_lao(root_base, R.EVAL_DIR / "base_a" / mode, mode, lao_base_json)
        rec_lao_filt = _run_judge_lao(root_filt, R.EVAL_DIR / "base_a" / mode, mode, lao_filt_json)

        out["modes"][mode] = {
            "base_oof_np_auroc": diag_base["mean_np_auroc"],
            "filt_oof_np_auroc": diag_filt["mean_np_auroc"],
            "judge_lao_base_verdict": rec_lao_base.get("verdict"),
            "judge_lao_filt_verdict": rec_lao_filt.get("verdict"),
            "slices_base": {s: s_base[s] for s in SLICES if s in s_base},
            "slices_filt": {s: s_filt[s] for s in SLICES if s in s_filt},
            "paired_filt_vs_base": {s: paired[s] for s in SLICES if s in paired},
            "records": {
                "lao_base": str(lao_base_json.relative_to(WT)),
                "lao_filt": str(lao_filt_json.relative_to(WT)),
            },
        }
        p_np = paired.get("np_0_4", {})
        p_pc = paired.get("dev_pubchem_only", {})
        _log(
            f"  [{mode}] LAO_base={rec_lao_base.get('verdict')} LAO_filt={rec_lao_filt.get('verdict')} | "
            f"np_0_4 d_net25={p_np.get('delta_net25', 0):+.6f} (+{p_np.get('n_better',0)}/-{p_np.get('n_worse',0)}) | "
            f"pubchem d_net25={p_pc.get('delta_net25', 0):+.6f} (+{p_pc.get('n_better',0)}/-{p_pc.get('n_worse',0)}) | "
            f"H_top1(np_0_4)={s_filt['np_0_4'].get('H_top1', 0):.6f}"
        )

    dirs_vs_p12_json = HERE / "judge_dirs_51a_cache_filter_vs_p12_condA_dev04.json"
    dirs_vs_t1a_json = HERE / "judge_dirs_51a_cache_filter_vs_t1a_condA_dev04.json"
    rec_dirs_vs_p12 = _run_judge_dirs(root_filt_last, root_base_last / "cond_a" / "noref", root_base_last / "cond_a" / "twins", dirs_vs_p12_json)
    rec_dirs_vs_t1a = _run_judge_dirs(root_filt_last, R.EVAL_DIR / "base_a" / "noref", R.EVAL_DIR / "base_a" / "twins", dirs_vs_t1a_json)
    out["cond_a_dirs"] = {
        "vs_p12_verdict": rec_dirs_vs_p12.get("verdict"),
        "vs_t1a_verdict": rec_dirs_vs_t1a.get("verdict"),
        "records": {
            "dirs_vs_p12": str(dirs_vs_p12_json.relative_to(WT)),
            "dirs_vs_t1a": str(dirs_vs_t1a_json.relative_to(WT)),
        },
    }
    _log(f"  [Cond A dirs] vs_p12={rec_dirs_vs_p12.get('verdict')} | vs_t1a={rec_dirs_vs_t1a.get('verdict')}")
    return out


def _build_filtered_pidx(idx: Index, ref: Reference, e180: set[str]) -> VNG.RefParentIndex:
    """Create a RefParentIndex instance with all e180_only_keys excluded BEFORE parent ranking/capping."""
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    keep = np.array([k not in e180 for k in pidx.keys], dtype=bool)
    pidx.formula_keys_all = pidx.formula_keys_all[keep]
    pidx.ref_key_idx = pidx.ref_key_idx[keep]
    pidx.is_np = pidx.is_np[keep]
    keep_idx = np.flatnonzero(keep)
    pidx.keys = [pidx.keys[i] for i in keep_idx]
    pidx.smiles = [pidx.smiles[i] for i in keep_idx]
    if len(pidx.formula_keys_all):
        first = np.r_[True, pidx.formula_keys_all[1:] != pidx.formula_keys_all[:-1]]
        pidx.unique_fkeys = pidx.formula_keys_all[first]
        pidx.starts = np.r_[np.flatnonzero(first), len(pidx.formula_keys_all)].astype(np.int64)
    else:
        pidx.unique_fkeys = np.zeros(0, np.uint64)
        pidx.starts = np.zeros(1, np.int64)
    pidx.n_parents = int(len(pidx.keys))
    return pidx


def _load_top_formulas_from_base(bdir: Path) -> dict[str, list[int]]:
    p = bdir / "ranked.parquet"
    df = pq.read_table(p, columns=["molecule_id", "formula_key", "formula_rank"]).to_pandas()
    out: dict[str, list[int]] = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        grp_s = grp.sort_values("formula_rank", kind="mergesort")
        seen: list[int] = []
        for fk in grp_s["formula_key"].to_numpy(dtype=np.uint64):
            fki = int(fk)
            if fki not in seen:
                seen.append(fki)
                if len(seen) >= 2:
                    break
        out[str(mid)] = seen
    return out


def run_level2_stage1_rescue(e180: set[str], processes: int = 4) -> dict[str, Any]:
    from pipeline.isomer_rank import virtual_np_stage as VNS

    _log("=== Part 3: Level (ii) Stage-1 parent-cap rescue on np_0_4 (noref & twins, Cond B) ===")
    t0 = time.time()
    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    pidx_full = VNG.RefParentIndex(idx, ref, np_only=False)
    pidx_no_e180 = _build_filtered_pidx(idx, ref, e180)
    _log(f"  pidx_full={pidx_full.n_parents:,}, pidx_no_e180={pidx_no_e180.n_parents:,}")

    cdir = DC.resolve_cube_dir()
    _, molecules, base_eval, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(list(NP_DATASETS), base=base_eval)
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", list(NP_DATASETS), list(MODES))
    wide_cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)

    # Load existing Stage-2 scored (molecule_id, key) pairs from score_cache
    cached_pairs: set[tuple[str, str]] = set()
    for ds in NP_DATASETS:
        sp = SCORE_CACHE / f"{ds}_stage2_scores.parquet"
        if sp.is_file():
            t_sc = pq.read_table(sp, columns=["molecule_id", "key"])
            for m, k in zip(t_sc.column("molecule_id").to_pylist(), t_sc.column("key").to_pylist()):
                cached_pairs.add((str(m), str(k)))
    _log(f"  existing Stage-2 cached pairs (NP): {len(cached_pairs):,}")

    out: dict[str, Any] = {"wide_cfg": asdict(wide_cfg), "datasets": {}, "np_0_4": {}}
    agg: dict[str, dict[str, Any]] = {}
    new_pairs_all: set[tuple[str, str]] = set()

    for ds in NP_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        mids_all = sorted(
            str(m) for m in molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str)
            if str(m) in fold_ok and truth.get(str(m))
        )
        flat_spec = VNS.load_flat_spectra(eval_run_dir / "spectra" / "spectra.parquet", mids_all)
        del_map = {m: set(truth[m]) for m in mids_all}
        out["datasets"][ds] = {}

        for mode in MODES:
            hide_p = eval_run_dir / f"hide_{mode}.parquet"
            hidden, _ = read_hide(hide_p, mids_all, ref)
            excl_keys = {m: set(del_map[m]) for m in mids_all}
            if hidden is not None and len(hidden) > 0:
                hm = hidden // ref.n
                hr = hidden % ref.n
                h_kidx = ref.spectrum_key[hr]
                for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                    mid_h = mids_all[mi_h]
                    kv = ref.keys[ki_h]
                    ks = kv.decode("ascii") if isinstance(kv, (bytes, np.bytes_)) else str(kv)
                    excl_keys.setdefault(mid_h, set()).add(ks)

            top_f = _load_top_formulas_from_base(base_dirs[(ds, mode)])

            # 1) Baseline (with e180) parent finding + raw Stage-1 vnp1 & vnp2
            p1_full, _ = VNG.find_grounded_parents(
                mids_all, top_f, flat_spec, ref, pidx_full,
                hidden=hidden, excluded_parent_keys_by_mol=excl_keys,
                max_parents_per_mol=wide_cfg.max_vnp1_parents,
                min_modcos=wide_cfg.min_gen_vnp1_modcos,
                min_matched_peaks=2,
            )
            p2_full, _ = DRW.find_grounded_2step_parents(
                mids_all, top_f, flat_spec, ref, pidx_full,
                hidden=hidden, excluded_parent_keys_by_mol=excl_keys,
                max_parents_per_mol=wide_cfg.max_vnp2_parents,
                min_modcos=wide_cfg.min_gen_vnp2_modcos,
                min_matched_peaks=2,
            )

            # Audit e180 occupancy in top-N parent slots
            p1_slots_tot = sum(len(v) for v in p1_full.values())
            p1_slots_e180 = sum(1 for v in p1_full.values() for r in v if str(r.get("parent_key", "")) in e180)
            p1_mols_at_cap_with_e180 = sum(
                1 for v in p1_full.values()
                if len(v) >= wide_cfg.max_vnp1_parents and any(str(r.get("parent_key", "")) in e180 for r in v)
            )
            p2_slots_tot = sum(len(v) for v in p2_full.values())
            p2_slots_e180 = sum(1 for v in p2_full.values() for r in v if str(r.get("parent_key", "")) in e180)
            p2_mols_at_cap_with_e180 = sum(
                1 for v in p2_full.values()
                if len(v) >= wide_cfg.max_vnp2_parents and any(str(r.get("parent_key", "")) in e180 for r in v)
            )

            # 2) Filtered (no e180) parent finding
            p1_filt, _ = VNG.find_grounded_parents(
                mids_all, top_f, flat_spec, ref, pidx_no_e180,
                hidden=hidden, excluded_parent_keys_by_mol=excl_keys,
                max_parents_per_mol=wide_cfg.max_vnp1_parents,
                min_modcos=wide_cfg.min_gen_vnp1_modcos,
                min_matched_peaks=2,
            )
            p2_filt, _ = DRW.find_grounded_2step_parents(
                mids_all, top_f, flat_spec, ref, pidx_no_e180,
                hidden=hidden, excluded_parent_keys_by_mol=excl_keys,
                max_parents_per_mol=wide_cfg.max_vnp2_parents,
                min_modcos=wide_cfg.min_gen_vnp2_modcos,
                min_matched_peaks=2,
            )

            # Generate raw candidates for both full and filtered
            v1_full, _ = VNG.generate_grounded_virtual_candidates(
                p1_full, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=wide_cfg.max_raw_vnp1_per_mol, processes=processes,
            )
            v2_full, _ = DRW.generate_raw_2step_candidates(
                p2_full, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=wide_cfg.max_raw_vnp2_per_mol, processes=processes,
            )
            v1_filt, _ = VNG.generate_grounded_virtual_candidates(
                p1_filt, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=wide_cfg.max_raw_vnp1_per_mol, processes=processes,
            )
            v2_filt, _ = DRW.generate_raw_2step_candidates(
                p2_filt, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=wide_cfg.max_raw_vnp2_per_mol, processes=processes,
            )

            # Also check against existing live pool keys in score_cache/pools
            live_df = pq.read_table(SCORE_CACHE / "pools" / f"{ds}_{mode}_live.parquet", columns=["molecule_id", "condition", "key"]).to_pandas()
            live_B: dict[str, set[str]] = {}
            for m, k in zip(live_df.loc[live_df["condition"] == "B", "molecule_id"], live_df.loc[live_df["condition"] == "B", "key"]):
                live_B.setdefault(str(m), set()).add(str(k))

            def _hits(cdict):
                return {m for m in mids_all if {str(r["key"]) for r in cdict.get(m, ())} & truth[m]}

            h_v1_full, h_v1_filt = _hits(v1_full), _hits(v1_filt)
            h_v2_full, h_v2_filt = _hits(v2_full), _hits(v2_filt)
            h_u_full = h_v1_full | h_v2_full
            h_u_filt = h_v1_filt | h_v2_filt
            h_live = {m for m in mids_all if live_B.get(m, set()) & truth[m]}

            rescued_v1 = sorted(h_v1_filt - h_v1_full)
            lost_v1 = sorted(h_v1_full - h_v1_filt)
            rescued_v2 = sorted(h_v2_filt - h_v2_full)
            lost_v2 = sorted(h_v2_full - h_v2_filt)
            rescued_union = sorted(h_u_filt - h_u_full)
            lost_union = sorted(h_u_full - h_u_filt)
            rescued_vs_live = sorted(h_u_filt - h_live)

            # Count net-new (molecule_id, key) pairs in filt that aren't in cached_pairs
            ds_new_pairs: set[tuple[str, str]] = set()
            for cdict in (v1_filt, v2_filt):
                for m, rows in cdict.items():
                    for r in rows:
                        pk = (str(m), str(r["key"]))
                        if pk not in cached_pairs:
                            ds_new_pairs.add(pk)
                            new_pairs_all.add(pk)

            rec = {
                "n_mols": len(mids_all),
                "parent_slots": {
                    "vnp1_total": p1_slots_tot,
                    "vnp1_e180": p1_slots_e180,
                    "vnp1_pct_e180": round(100.0 * p1_slots_e180 / max(1, p1_slots_tot), 2),
                    "vnp1_mols_at_cap_with_e180": p1_mols_at_cap_with_e180,
                    "vnp2_total": p2_slots_tot,
                    "vnp2_e180": p2_slots_e180,
                    "vnp2_pct_e180": round(100.0 * p2_slots_e180 / max(1, p2_slots_tot), 2),
                    "vnp2_mols_at_cap_with_e180": p2_mols_at_cap_with_e180,
                },
                "raw_stage1_hits": {
                    "vnp1_full": len(h_v1_full), "vnp1_no_e180": len(h_v1_filt),
                    "vnp1_rescued": len(rescued_v1), "vnp1_lost": len(lost_v1),
                    "vnp2_full": len(h_v2_full), "vnp2_no_e180": len(h_v2_filt),
                    "vnp2_rescued": len(rescued_v2), "vnp2_lost": len(lost_v2),
                    "union_full": len(h_u_full), "union_no_e180": len(h_u_filt),
                    "union_rescued": len(rescued_union), "union_lost": len(lost_union),
                    "live_pool_hits": len(h_live),
                    "disjoint_rescued_vs_live": len(rescued_vs_live),
                    "rescued_union_mols": rescued_union,
                    "lost_union_mols": lost_union,
                    "rescued_vs_live_mols": rescued_vs_live,
                },
                "net_new_raw_pairs_not_in_stage2_cache": len(ds_new_pairs),
            }
            out["datasets"][ds][mode] = rec

            a = agg.setdefault(mode, {
                "n_mols": 0, "p1_tot": 0, "p1_e180": 0, "p1_cap": 0, "p2_tot": 0, "p2_e180": 0, "p2_cap": 0,
                "v1_full": 0, "v1_filt": 0, "v1_resc": 0, "v1_lost": 0,
                "v2_full": 0, "v2_filt": 0, "v2_resc": 0, "v2_lost": 0,
                "u_full": 0, "u_filt": 0, "u_resc": 0, "u_lost": 0, "live": 0, "resc_vs_live": 0,
            })
            a["n_mols"] += len(mids_all)
            a["p1_tot"] += p1_slots_tot; a["p1_e180"] += p1_slots_e180; a["p1_cap"] += p1_mols_at_cap_with_e180
            a["p2_tot"] += p2_slots_tot; a["p2_e180"] += p2_slots_e180; a["p2_cap"] += p2_mols_at_cap_with_e180
            a["v1_full"] += len(h_v1_full); a["v1_filt"] += len(h_v1_filt); a["v1_resc"] += len(rescued_v1); a["v1_lost"] += len(lost_v1)
            a["v2_full"] += len(h_v2_full); a["v2_filt"] += len(h_v2_filt); a["v2_resc"] += len(rescued_v2); a["v2_lost"] += len(lost_v2)
            a["u_full"] += len(h_u_full); a["u_filt"] += len(h_u_filt); a["u_resc"] += len(rescued_union); a["u_lost"] += len(lost_union)
            a["live"] += len(h_live); a["resc_vs_live"] += len(rescued_vs_live)

            _log(
                f"  [{ds}/{mode}] p1_e180={p1_slots_e180}/{p1_slots_tot} ({rec['parent_slots']['vnp1_pct_e180']}%), "
                f"p2_e180={p2_slots_e180}/{p2_slots_tot} ({rec['parent_slots']['vnp2_pct_e180']}%) | "
                f"union {len(h_u_full)}->{len(h_u_filt)} (+{len(rescued_union)}/-{len(lost_union)}), "
                f"disjoint_vs_live=+{len(rescued_vs_live)}, net_new_raw_pairs={len(ds_new_pairs)}"
            )

    out["np_0_4"] = agg
    out["total_net_new_raw_pairs_np04"] = len(new_pairs_all)
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    for mode, a in agg.items():
        _log(
            f"  [NP_0_4 {mode}] N={a['n_mols']} | p1_e180={a['p1_e180']}/{a['p1_tot']} ({100*a['p1_e180']/max(1,a['p1_tot']):.2f}%), "
            f"p2_e180={a['p2_e180']}/{a['p2_tot']} ({100*a['p2_e180']/max(1,a['p2_tot']):.2f}%) | "
            f"v1 {a['v1_full']}->{a['v1_filt']} (+{a['v1_resc']}/-{a['v1_lost']}), "
            f"v2 {a['v2_full']}->{a['v2_filt']} (+{a['v2_resc']}/-{a['v2_lost']}), "
            f"union {a['u_full']}->{a['u_filt']} (+{a['u_resc']}/-{a['u_lost']}), "
            f"disjoint_vs_live=+{a['resc_vs_live']}"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Idea #51a e180 parent exclusion diagnostic & kill-test")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()
    procs = max(1, min(4, int(a.processes)))

    e180 = _load_e180()
    res = {
        "schema_version": "w9e_51a/v1",
        "e180_count": len(e180),
        "audit": run_audit(e180),
        "level1_cache_filter": run_level1_cache_filter(e180),
        "level2_stage1_rescue": run_level2_stage1_rescue(e180, processes=procs),
    }
    out_p = HERE / "51a_e180_parents_report.json"
    DC._atomic_write_json(out_p, res)
    _log(f"Wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
