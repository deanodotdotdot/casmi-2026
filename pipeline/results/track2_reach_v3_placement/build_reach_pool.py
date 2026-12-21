"""Rebuild the Unified Reach v2 dev04 Stage-1 pool (Conditions A and B) and write the Colab Stage-2 plan.

Why: the 74,121 Stage-2 pair scores of the Reach v2 record lived in two removed worktrees
(`mass-spec-exp-w3-deep-reach-wide`, `mass-spec-exp-w4-mmp-edit`). This script regenerates every
Stage-1 pool on CPU, in this checkout's `build/track2_reach_v2/`, with the same generator settings as
the records, and writes a zero-CU `colab_batch_score.py --mode plan` for the pairs that still need
Stage-2 neural scores.

Sub-commands:
  stage1 --dataset DS   Stage-1 generation for one dev04 dataset, both modes (noref, twins), both
                        conditions (A: answer present, B: answer deleted from the index):
                          wide       `deep_reach_wide` flare_10_6_10 (the Reach v2 record's pool)
                          unified    one cross-source FLARE v2 + ens4 budget (Idea #15 (b))
                          mmp        `mmp_edit` with the dev04 record's settings (parity pool)
                          mmp_live   `mmp_edit` with the production settings of `deep_reach_stage.py`
                          glyco_live `glyco_recomb` with the production settings of `deep_reach_stage.py`
  stage1-recall         Condition B Stage-1 recall (deleted answer in the pool) per pool, np_0_4 noref.
  plan                  Union of all pairs -> shards -> `colab_batch_score.build_plan` (0 CU, no GPU).
  export-tables         Each pool composition (record / live / v3) as one flat parquet per dataset and mode
                        in `score_cache/pools/`, so other experiments read the pools without this code.

Rules kept: reads no CASMI file (`enforce_casmi_lock` on every dataset), writes only under this
checkout's `build/`, allocates no GPU, never reads the held-out final slice.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
POOL_ROOT = OUT / "track2_reach_v2"
CACHE_DIR = POOL_ROOT / "score_cache"
STAGE1_DIR = POOL_ROOT / "stage1"
PLAN_DIR = POOL_ROOT / "colab_plan"
MODES: tuple[str, ...] = ("noref", "twins")
NP_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")

# The Reach v2 record's Stage-1 configuration (`flare_10_6_10`, min_modcos 0.50 / 0.55).
WIDE_CFG = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)
# Idea #15 (b): one cross-source FLARE v2 + ens4 budget of 24 per molecule.
UNIFIED_CFG = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True, unified_total_cap=24)
# Extra unified budgets evaluated for Stage-1 recall only (not sent to Stage-2 unless chosen).
UNIFIED_RECALL_SWEEP: tuple[tuple[str, int, int], ...] = (
    ("unified20", 20, 0),
    ("unified24", 24, 0),
    ("unified24_floor2", 24, 2),
    ("unified28", 28, 0),
    ("unified32", 32, 0),
)

POOL_FILES = {
    "wide": "wide_gen_v1",
    "unified": "unified24_gen_v1",
    "mmp": "mmp_gen_v1",
    "mmp_live": "mmp_live_gen_v1",
    "glyco_live": "glyco_live_gen_v1",
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gen_path(ds: str, mode: str, pool: str) -> Path:
    return CACHE_DIR / f"{ds}_{mode}_{POOL_FILES[pool]}.json"


def _seeds_from_df(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    return [
        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
        for i, (_, r) in enumerate(df.head(5).iterrows(), start=1)
    ]


def _raw_rows(cond: str, source: str, by_mol: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for mid, rows in by_mol.items():
        for r in rows:
            out.append({
                "cond": cond,
                "source": source,
                "molecule_id": str(mid),
                "key": str(r.get("key", "")),
                "smiles": str(r["smiles"]),
                "formula_key": int(r["formula_key"]),
                "parent_modcos": float(r.get("parent_modcos", 0.0) or 0.0),
                "parent_n_matched": int(r.get("parent_n_matched", 0) or 0),
                "n_routes": int(r.get("n_routes", 1) or 1),
                "min_seed_rank": int(r.get("min_seed_rank", 99) or 99),
                "regio_subfamily": str(r.get("regio_subfamily", "")),
                "best_parent_key": str(r.get("best_parent_key", "")),
                "best_reaction": str(r.get("best_reaction", "")),
            })
    return out


def run_stage1(ds: str, processes: int, pools: Sequence[str]) -> dict[str, Any]:
    from pipeline.formula_to_isomer import glyco_recomb as GR
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG

    t0 = time.time()
    CBS.enforce_casmi_lock(dataset=ds)
    if ds not in DC.DEV_DATASETS:
        raise ValueError(f"{ds} is not a dev04 dataset")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys([ds], base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", [ds], MODES)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    _log(f"[{ds}] Reference {ref.n:,} spectra, RefParentIndex {pidx.n_parents:,} parents")

    known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
    mols = known["mols"]
    spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    CBS.enforce_casmi_lock(dataset=ds, spectra_path=spectra_path)
    flat_spec = VNS.load_flat_spectra(spectra_path, mols)
    spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)

    ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
    spec_w = J.preset_arrangement("wave_d_s4")
    rk_parts = [J._resolve_col(channels, base, c)[ds_sub_idx] for c in spec_w["ranker_cols"]]
    rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
    max_known_rk: dict[str, float] = {}
    for mi, mid in enumerate(mols):
        rows_m = known["order_m"][known["starts_m"][mi] : known["ends_m"][mi]]
        vals = rk_z_all[rows_m]
        fin = vals[np.isfinite(vals)]
        max_known_rk[mid] = float(np.max(fin)) if len(fin) else -1e9

    del_map = {m: set(truth.get(m, set())) for m in mols}
    ens4_cache: dict[tuple[str, str], float] = {}
    flare2_cache: dict[tuple[str, str], float] = {}
    exact_key_cache: dict[tuple[str, int], str | None] = {}
    stats: dict[str, Any] = {"dataset": ds, "n_mols": len(mols), "modes": {}}

    for mode in MODES:
        bdir = base_dirs[(ds, mode)]
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}
        seeds = {"A": {}, "B": {}}
        for mid in mols:
            df_m = by_mid.get(mid)
            seeds["A"][mid] = _seeds_from_df(df_m)
            seeds["B"][mid] = _seeds_from_df(None if df_m is None else df_m[~df_m["key"].astype(str).isin(del_map[mid])])
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
        hidden, _ = read_hide(hide_p, mols, ref)
        mstats: dict[str, Any] = {}

        need_wide = any(not gen_path(ds, mode, p).is_file() for p in ("wide", "unified") if p in pools)
        if need_wide:
            raw_rows: list[dict[str, Any]] = []
            out_pools: dict[str, dict[str, Any]] = {"wide": {}, "unified": {}}
            sweep_pools: dict[str, dict[str, Any]] = {}
            for cond in ("A", "B"):
                excl = del_map if cond == "B" else None
                p1, _ = VNG.find_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=excl,
                    max_parents_per_mol=WIDE_CFG.max_vnp1_parents, min_modcos=WIDE_CFG.min_gen_vnp1_modcos,
                )
                v1_raw, _ = VNG.generate_grounded_virtual_candidates(
                    p1, idx, deleted_keys_by_mol=excl, max_virtual_per_mol=WIDE_CFG.max_raw_vnp1_per_mol, processes=processes,
                )
                p2, _ = DRW.find_grounded_2step_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=excl,
                    max_parents_per_mol=WIDE_CFG.max_vnp2_parents, min_modcos=WIDE_CFG.min_gen_vnp2_modcos,
                )
                v2_raw, _ = DRW.generate_raw_2step_candidates(
                    p2, idx, deleted_keys_by_mol=excl, max_virtual_per_mol=WIDE_CFG.max_raw_vnp2_per_mol, processes=processes,
                )
                vr_raw, _ = DRW.generate_raw_regio_swap_candidates(
                    seeds[cond], idx, deleted_keys_by_mol=excl,
                    max_candidates_per_mol=WIDE_CFG.max_raw_regio_per_mol, paired_cap_per_seed=WIDE_CFG.paired_cap_per_seed,
                    include_paired=WIDE_CFG.include_paired, processes=processes,
                )
                _log(f"[{ds}/{mode}/{cond}] raw v1={sum(map(len, v1_raw.values())):,} v2={sum(map(len, v2_raw.values())):,} regio={sum(map(len, vr_raw.values())):,}")
                raw_rows += _raw_rows(cond, DRW.SOURCE_VNP_1STEP, v1_raw)
                raw_rows += _raw_rows(cond, DRW.SOURCE_VNP_2STEP, v2_raw)
                raw_rows += _raw_rows(cond, DRW.SOURCE_REGIO_SWAP, vr_raw)
                common = dict(
                    deleted_keys_by_mol=excl, ens4_cache=ens4_cache, flare2_cache=flare2_cache,
                    exact_key_cache=exact_key_cache, spec_rk=spec_rk, processes=processes, log=_log,
                )
                out_pools["wide"][f"m{cond}"], st_w = DRW.prefilter_wide_stage1(
                    f"{ds}/{mode}/{cond}/wide", mols, v1_raw, v2_raw, vr_raw, spectra_path,
                    known["rk_stats"], max_known_rk, idx, WIDE_CFG, **common,
                )
                out_pools["unified"][f"m{cond}"], st_u = DRW.prefilter_wide_stage1(
                    f"{ds}/{mode}/{cond}/unified24", mols, v1_raw, v2_raw, vr_raw, spectra_path,
                    known["rk_stats"], max_known_rk, idx, UNIFIED_CFG, **common,
                )
                mstats[f"wide_{cond}"] = st_w
                mstats[f"unified_{cond}"] = st_u
                if cond == "B" and mode == "noref":
                    for name, tcap, floor in UNIFIED_RECALL_SWEEP:
                        cfg_s = DRW.WideStage1Config(
                            vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True,
                            unified_total_cap=tcap, unified_min_per_source=floor,
                        )
                        sweep_pools[name], _ = DRW.prefilter_wide_stage1(
                            f"{ds}/{mode}/{cond}/{name}", mols, v1_raw, v2_raw, vr_raw, spectra_path,
                            known["rk_stats"], max_known_rk, idx, cfg_s, **common,
                        )
            DC._atomic_write_json(gen_path(ds, mode, "wide"), out_pools["wide"])
            DC._atomic_write_json(gen_path(ds, mode, "unified"), out_pools["unified"])
            if sweep_pools:
                DC._atomic_write_json(STAGE1_DIR / f"{ds}_noref_unified_sweep_mB.json", sweep_pools)
            DC._atomic_write_parquet(STAGE1_DIR / f"{ds}_{mode}_raw.parquet", pd.DataFrame(raw_rows))

        if "mmp" in pools and not gen_path(ds, mode, "mmp").is_file():
            lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
            out_m: dict[str, Any] = {}
            for cond in ("A", "B"):
                excl = del_map if cond == "B" else None
                gp, _ = MEG.find_mmp_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx, lib, hidden=hidden, excluded_parent_keys_by_mol=excl,
                    top_n_deltas=120, max_parents_per_mol=6, min_modcos=0.60,
                )
                vp, _ = MEG.generate_mmp_parent_edits(gp, idx, lib, deleted_keys_by_mol=excl, max_candidates_per_mol=3, max_products_per_parent=8)
                vc_raw, _ = MEG.generate_mmp_seed_edits(seeds[cond], idx, lib, deleted_keys_by_mol=excl, max_candidates_per_mol=24, max_products_per_seed=12)
                pairs = [(str(m), str(r["smiles"])) for m, rows in vc_raw.items() for r in rows]
                DRW.score_pairs_ens4(mols, pairs, spectra_path, known["rk_stats"], ens4_cache, processes=processes, spec_rk=spec_rk)
                vc = _filter_seeds_with_ens4(mols, vc_raw, ens4_cache, max_known_rk, max_keep_per_mol=2, min_rk_vs_known_top=-0.015)
                out_m[f"m{cond}"] = MEG.merge_mmp_sources(mols, vp, vc)
            DC._atomic_write_json(gen_path(ds, mode, "mmp"), out_m)
            _log(f"[{ds}/{mode}] mmp (record settings) A={sum(map(len, out_m['mA'].values())):,} B={sum(map(len, out_m['mB'].values())):,}")

        if "mmp_live" in pools and not gen_path(ds, mode, "mmp_live").is_file():
            lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
            out_m = {}
            for cond in ("A", "B"):
                excl = del_map if cond == "B" else None
                gp, _ = MEG.find_mmp_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx, lib, hidden=hidden, excluded_parent_keys_by_mol=excl,
                    max_parents_per_mol=12, min_modcos=0.50,
                )
                vp, _ = MEG.generate_mmp_parent_edits(gp, idx, lib, deleted_keys_by_mol=excl, max_candidates_per_mol=4, max_products_per_parent=8)
                vc, _ = MEG.generate_mmp_seed_edits(seeds[cond], idx, lib, deleted_keys_by_mol=excl, max_candidates_per_mol=4, max_products_per_seed=12)
                out_m[f"m{cond}"] = MEG.merge_mmp_sources(mols, vp, vc)
            DC._atomic_write_json(gen_path(ds, mode, "mmp_live"), out_m)
            _log(f"[{ds}/{mode}] mmp (production settings) A={sum(map(len, out_m['mA'].values())):,} B={sum(map(len, out_m['mB'].values())):,}")

        if "glyco_live" in pools and not gen_path(ds, mode, "glyco_live").is_file():
            ms2_ev = GR.detect_ms2_conjugate_evidence(mols, flat_spec)
            out_g: dict[str, Any] = {}
            for cond in ("A", "B"):
                excl = del_map if cond == "B" else None
                gpar, _ = GR.find_grounded_conjugate_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=excl,
                    max_parents_per_mol=8, min_modcos=0.55,
                )
                gp_c, _ = GR.generate_conjugate_recomb_candidates(
                    gpar, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=excl, max_virtual_per_mol=4, processes=processes,
                )
                gc_c, _ = GR.generate_core_recomb_candidates(seeds[cond], idx, deleted_keys_by_mol=excl, max_candidates_per_mol=4, processes=processes)
                out_g[f"m{cond}"] = GR.merge_glyco_sources(mols, gp_c, gc_c)
            DC._atomic_write_json(gen_path(ds, mode, "glyco_live"), out_g)
            _log(f"[{ds}/{mode}] glyco (production settings) A={sum(map(len, out_g['mA'].values())):,} B={sum(map(len, out_g['mB'].values())):,}")

        stats["modes"][mode] = mstats

    if ens4_cache:
        e_df = pd.DataFrame([(m, s, v) for (m, s), v in ens4_cache.items()], columns=["molecule_id", "smiles", "ens4_z"])
        DC._atomic_write_parquet(STAGE1_DIR / f"{ds}_stage1_ens4.parquet", e_df)
    if flare2_cache:
        f_df = pd.DataFrame([(m, s, v) for (m, s), v in flare2_cache.items()], columns=["molecule_id", "smiles", "flare_v2"])
        DC._atomic_write_parquet(STAGE1_DIR / f"{ds}_stage1_flare2.parquet", f_df)
    if exact_key_cache:
        k_df = pd.DataFrame([(s, int(fk), k) for (s, fk), k in exact_key_cache.items()], columns=["smiles", "formula_key", "key"])
        DC._atomic_write_parquet(STAGE1_DIR / f"{ds}_exact_keys.parquet", k_df)
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    stats["wide_config"] = asdict(WIDE_CFG)
    stats["unified_config"] = asdict(UNIFIED_CFG)
    DC._atomic_write_json(STAGE1_DIR / f"{ds}_stage1_stats.json", stats)
    _log(f"[{ds}] Stage-1 done in {stats['elapsed_seconds']} s")
    return stats


def _filter_seeds_with_ens4(
    mols: Sequence[str],
    seed_by_mol: Mapping[str, list[dict[str, Any]]],
    ens4_cache: Mapping[tuple[str, str], float],
    max_known_rk_by_mol: Mapping[str, float],
    *,
    max_keep_per_mol: int = 2,
    min_rk_vs_known_top: float = -0.015,
) -> dict[str, list[dict[str, Any]]]:
    """Copy of `pipeline/results/track2_mmp_edit/run_dev04_eval.py::_filter_seeds_with_ens4` (record settings)."""
    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in mols}
    for mid in mols:
        m = str(mid)
        k_top = max_known_rk_by_mol.get(m, -1e9)
        scored: list[tuple[float, dict[str, Any]]] = []
        for r in seed_by_mol.get(m, ()):
            rz = ens4_cache.get((m, str(r["smiles"])), float("nan"))
            if not math.isfinite(rz):
                continue
            if k_top > -1e8 and rz < k_top + min_rk_vs_known_top:
                continue
            rc = dict(r)
            rc["ens4_rk_z"] = rz
            scored.append((rz, rc))
        scored.sort(key=lambda x: (-x[0], x[1]["key"]))
        out[m] = [x[1] for x in scored[:max_keep_per_mol]]
    return out


def _pool_keys(path: Path, cond: str) -> dict[str, set[str]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {str(m): {str(r["key"]) for r in rows} for m, rows in d[f"m{cond}"].items()}


def run_stage1_recall() -> dict[str, Any]:
    """Condition B Stage-1 recall (deleted answer kept in the pool) on np_0_4 (noref) for every pool."""
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(list(DC.DEV_DATASETS), base=base)
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    out: dict[str, Any] = {"mode": "noref", "condition": "B", "datasets": {}}
    tot: dict[str, list[int]] = {}
    for ds in DC.DEV_DATASETS:
        pools: dict[str, dict[str, set[str]]] = {}
        for p in POOL_FILES:
            gp = gen_path(ds, "noref", p)
            if gp.is_file():
                pools[p] = _pool_keys(gp, "B")
        sw_p = STAGE1_DIR / f"{ds}_noref_unified_sweep_mB.json"
        if sw_p.is_file():
            for name, mp in json.loads(sw_p.read_text(encoding="utf-8")).items():
                pools[f"sweep_{name}"] = {str(m): {str(r["key"]) for r in rows} for m, rows in mp.items()}
        if "wide" in pools and "mmp" in pools:
            pools["reach_v2_record(wide+mmp)"] = {m: pools["wide"].get(m, set()) | pools["mmp"].get(m, set()) for m in set(pools["wide"]) | set(pools["mmp"])}
        if all(p in pools for p in ("wide", "mmp_live", "glyco_live")):
            pools["reach_v2_live(wide+glyco+mmp_live)"] = {
                m: pools["wide"].get(m, set()) | pools["mmp_live"].get(m, set()) | pools["glyco_live"].get(m, set())
                for m in set(pools["wide"]) | set(pools["mmp_live"]) | set(pools["glyco_live"])
            }
        if all(p in pools for p in ("unified", "mmp_live", "glyco_live")):
            pools["reach_v3_live(unified24+glyco+mmp_live)"] = {
                m: pools["unified"].get(m, set()) | pools["mmp_live"].get(m, set()) | pools["glyco_live"].get(m, set())
                for m in set(pools["unified"]) | set(pools["mmp_live"]) | set(pools["glyco_live"])
            }
        mids = [m for m in molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str) if m in fold_ok and truth.get(m)]
        ds_rec: dict[str, Any] = {"n": len(mids)}
        for p, mp in pools.items():
            hits = sum(1 for m in mids if mp.get(m, set()) & truth[m])
            ncand = sum(len(mp.get(m, set())) for m in mids)
            ds_rec[p] = {"hits": hits, "pct": round(100.0 * hits / max(1, len(mids)), 2), "mean_cands": round(ncand / max(1, len(mids)), 2)}
            if ds in NP_DATASETS:
                t = tot.setdefault(p, [0, 0, 0])
                t[0] += hits
                t[1] += len(mids)
                t[2] += ncand
        out["datasets"][ds] = ds_rec
    out["np_0_4"] = {p: {"hits": t[0], "n": t[1], "pct": round(100.0 * t[0] / max(1, t[1]), 2), "mean_cands": round(t[2] / max(1, t[1]), 2)} for p, t in tot.items()}
    DC._atomic_write_json(RES_DIR / "stage1_recall_np04.json", out)
    for p, r in out["np_0_4"].items():
        _log(f"np_0_4 noref Cond B Stage-1 recall {p:<42s} {r['hits']:4d}/{r['n']} = {r['pct']:5.2f}%  ({r['mean_cands']:.2f} cands/mol)")
    return out


# Colab settings for the Stage-2 scoring (reviewed before any GPU is allocated).
PLAN_GPU = "L4"
PLAN_FALLBACK_GPU = "T4"          # no A100 fallback: it would raise the worst case to 10 CU per shard
PLAN_TIMEOUT_SECONDS = 3000       # under the 3,300 s hard cap of colab_client
PLAN_MAX_CU_BUDGET = 8.0          # per shard; the plan refuses anything above it


def run_plan(n_shards: int, pools: Sequence[str]) -> dict[str, Any]:
    """Union every (molecule_id, key) pair of the chosen pools, shard by molecule, and write 0-CU Colab plans."""
    t0 = time.time()
    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    per_pool: dict[str, int] = {}
    ds_of: dict[str, str] = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        for mode in MODES:
            for p in pools:
                gp = gen_path(ds, mode, p)
                if not gp.is_file():
                    raise FileNotFoundError(gp)
                d = json.loads(gp.read_text(encoding="utf-8"))
                for cond in ("mA", "mB"):
                    for mid, clist in d[cond].items():
                        for r in clist:
                            pk = (str(mid), str(r["key"]))
                            if pk not in rows:
                                rows[pk] = {"molecule_id": pk[0], "key": pk[1], "smiles": str(r["smiles"])}
                                per_pool[p] = per_pool.get(p, 0) + 1
                                ds_of[pk[0]] = ds
    cand = pd.DataFrame(list(rows.values()), columns=["molecule_id", "key", "smiles"])
    cand["dataset"] = cand["molecule_id"].map(ds_of)
    # Balanced molecule-level shards (greedy by pair count, largest first)
    cnt = cand.groupby("molecule_id").size().sort_values(ascending=False)
    loads = [0] * n_shards
    shard_of: dict[str, int] = {}
    for mid, c in cnt.items():
        s = int(np.argmin(loads))
        shard_of[str(mid)] = s
        loads[s] += int(c)
    cand["shard"] = cand["molecule_id"].map(shard_of)
    plans: dict[str, Any] = {}
    for s in range(n_shards):
        sdir = PLAN_DIR / f"shard_{s}"
        sdir.mkdir(parents=True, exist_ok=True)
        sub = cand[cand["shard"] == s][["molecule_id", "key", "smiles"]].sort_values(["molecule_id", "key"]).reset_index(drop=True)
        cand_p = sdir / "candidates.parquet"
        DC._atomic_write_parquet(cand_p, sub)
        # One spectra file per shard: the shard's molecules from each dev04 dataset's up_to_3_spectra view
        parts = []
        for ds in DC.DEV_DATASETS:
            mids_ds = sorted(set(cand.loc[(cand["shard"] == s) & (cand["dataset"] == ds), "molecule_id"]))
            if not mids_ds:
                continue
            sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            CBS.enforce_casmi_lock(dataset=ds, spectra_path=sp)
            parts.append(pq.read_table(sp, filters=[("molecule_id", "in", mids_ds)]))
        import pyarrow as pa
        spec_tbl = pa.concat_tables(parts, promote_options="default")
        spec_p = sdir / "spectra.parquet"
        pq.write_table(spec_tbl, spec_p, compression="zstd")
        plan = CBS.build_plan(
            cand_p, sdir, spectra_path=spec_p, profile="wave_d_s4_t1a",
            session=f"reach-v3-pool-{s}", gpu=PLAN_GPU, fallback_gpu=PLAN_FALLBACK_GPU,
            timeout_seconds=PLAN_TIMEOUT_SECONDS, max_cu_budget=PLAN_MAX_CU_BUDGET,
        )
        DC._atomic_write_json(sdir / "plan.json", plan)
        plans[f"shard_{s}"] = {
            "session": plan["session"],
            "out_dir": str(sdir / "out"),
            "coordinator_cmd": (
                f".venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode colab "
                f"--candidates {cand_p} --spectra {spec_p} --out {sdir / 'out'} --profile wave_d_s4_t1a "
                f"--session {plan['session']} --gpu {PLAN_GPU} --fallback-gpu {PLAN_FALLBACK_GPU} "
                f"--timeout-seconds {PLAN_TIMEOUT_SECONDS} --max-cu-budget {PLAN_MAX_CU_BUDGET}"
            ),
            "n_rows": plan["n_rows"],
            "n_molecules": plan["n_molecules"],
            "n_unique_smiles": plan["n_unique_smiles"],
            "total_upload_mb": plan["total_upload_mb"],
            "cu_budget": plan["cu_budget"],
            "candidates": str(cand_p),
            "spectra": str(spec_p),
            "remote_cmd": plan["remote_cmd"],
        }
    summary = {
        "status": "PRE_RUN_REVIEW_NEEDED",
        "pools": list(pools),
        "total_unique_pairs": int(len(cand)),
        "first_seen_pairs_by_pool": per_pool,
        "pairs_by_dataset": {ds: int((cand["dataset"] == ds).sum()) for ds in DC.DEV_DATASETS},
        "n_molecules": int(cand["molecule_id"].nunique()),
        "n_shards": n_shards,
        "shard_loads": loads,
        "plans": plans,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    DC._atomic_write_json(PLAN_DIR / "plan_summary.json", summary)
    _log(f"Plan: {len(cand):,} unique pairs over {summary['n_molecules']:,} molecules -> {n_shards} shards {loads}")
    return summary


# Pool compositions written as flat tables: (base gen file, glyco gen file, mmp gen file).
POOL_COMPOSITIONS: dict[str, tuple[str, str | None, str | None]] = {
    "record": ("wide", None, "mmp"),               # the Reach v2 LAO record's pool (no glyco, record MMP settings)
    "live": ("wide", "glyco_live", "mmp_live"),     # Reach v2 as shipped (production settings): the baseline pool
    "v3": ("unified", "glyco_live", "mmp_live"),    # Idea #15 (b) on the shipped glyco / MMP sources
}
TABLE_DIR = CACHE_DIR / "pools"
TABLE_COLS: tuple[str, ...] = (
    "molecule_id", "condition", "key", "smiles", "formula_key", "sources",
    "has_vnp1", "has_vnp2", "has_regio", "has_glyco_parent", "has_glyco_core", "has_mmp_parent", "has_mmp_seed",
    "parent_modcos", "parent_n_matched", "n_routes", "min_seed_rank", "mmp_count", "ms2_support",
    "regio_subfamily", "best_parent_key", "best_reaction",
)


def run_export_tables(datasets: Sequence[str]) -> dict[str, Any]:
    """Write each pool composition as one flat parquet per dataset and mode (readable without this code).

    `pools/{ds}_{mode}_{composition}.parquet` holds both conditions (`condition` = "A" answer present,
    "B" answer deleted from the index), one row per `(molecule_id, condition, key)`, merged with
    `deep_reach_stage.merge_reach_v2_sources` exactly as the live stage merges them.
    """
    import hashlib

    import pyarrow as pa

    from pipeline.isomer_rank import deep_reach_stage as DRS

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    man_p = TABLE_DIR / "pools_manifest.json"
    manifest: dict[str, Any] = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {}
    manifest.setdefault("compositions", {k: {"base": v[0], "glyco": v[1], "mmp": v[2]} for k, v in POOL_COMPOSITIONS.items()})
    manifest.setdefault("columns", list(TABLE_COLS))
    manifest.setdefault("files", {})
    for ds in datasets:
        CBS.enforce_casmi_lock(dataset=ds)
        for mode in MODES:
            gens = {p: json.loads(gen_path(ds, mode, p).read_text(encoding="utf-8")) for p in POOL_FILES}
            for comp, (b, g, mm) in POOL_COMPOSITIONS.items():
                recs: list[dict[str, Any]] = []
                for cond in ("A", "B"):
                    k = f"m{cond}"
                    mids = sorted(set(gens[b][k]) | (set(gens[g][k]) if g else set()) | (set(gens[mm][k]) if mm else set()))
                    merged = DRS.merge_reach_v2_sources(
                        mids, gens[b][k], glyco_by_mol=(gens[g][k] if g else None), mmp_by_mol=(gens[mm][k] if mm else None),
                    )
                    for mid in mids:
                        for r in merged.get(mid, ()):
                            recs.append({
                                "molecule_id": str(mid), "condition": cond, "key": str(r["key"]), "smiles": str(r["smiles"]),
                                "formula_key": int(r["formula_key"]), "sources": ",".join(str(s) for s in (r.get("sources") or ())),
                                **{f: bool(r.get(f, False)) for f in TABLE_COLS[6:13]},
                                "parent_modcos": float(r.get("parent_modcos", 0.0) or 0.0),
                                "parent_n_matched": int(r.get("parent_n_matched", 0) or 0),
                                "n_routes": int(r.get("n_routes", 1) or 1),
                                "min_seed_rank": int(r.get("min_seed_rank", 99) or 99),
                                "mmp_count": int(r.get("mmp_count", 0) or 0),
                                "ms2_support": float(r.get("ms2_support", 0.0) or 0.0),
                                "regio_subfamily": str(r.get("regio_subfamily", "") or ""),
                                "best_parent_key": str(r.get("best_parent_key", "") or ""),
                                "best_reaction": str(r.get("best_reaction", "") or ""),
                            })
                df = pd.DataFrame(recs, columns=list(TABLE_COLS))
                df["formula_key"] = df["formula_key"].astype("uint64")
                if df.duplicated(["molecule_id", "condition", "key"]).any():
                    raise RuntimeError(f"duplicate (molecule_id, condition, key) rows in {ds}/{mode}/{comp}")
                outp = TABLE_DIR / f"{ds}_{mode}_{comp}.parquet"
                pq.write_table(pa.Table.from_pandas(df, preserve_index=False), outp, compression="zstd")
                h = hashlib.sha256(outp.read_bytes()).hexdigest()
                manifest["files"][outp.name] = {
                    "dataset": ds, "mode": mode, "composition": comp, "rows": int(len(df)),
                    "rows_A": int((df["condition"] == "A").sum()), "rows_B": int((df["condition"] == "B").sum()),
                    "molecules": int(df["molecule_id"].nunique()), "bytes": outp.stat().st_size, "sha256": h,
                }
                _log(f"[{ds}/{mode}/{comp}] {len(df):,} rows -> {outp.name}")
    DC._atomic_write_json(man_p, manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("export-tables")
    pe.add_argument("--datasets", default=",".join(DC.DEV_DATASETS))
    s1 = sub.add_parser("stage1")
    s1.add_argument("--dataset", required=True, choices=list(DC.DEV_DATASETS))
    s1.add_argument("--processes", type=int, default=4)
    s1.add_argument("--pools", default="wide,unified,mmp,mmp_live,glyco_live")
    sub.add_parser("stage1-recall")
    pp = sub.add_parser("plan")
    pp.add_argument("--shards", type=int, default=4)
    pp.add_argument("--pools", default="wide,unified,mmp,mmp_live,glyco_live")
    args = ap.parse_args(argv)
    if args.cmd == "stage1":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        run_stage1(args.dataset, int(args.processes), [p.strip() for p in args.pools.split(",") if p.strip()])
    elif args.cmd == "stage1-recall":
        run_stage1_recall()
    elif args.cmd == "export-tables":
        run_export_tables([d.strip() for d in args.datasets.split(",") if d.strip()])
    else:
        run_plan(int(args.shards), [p.strip() for p in args.pools.split(",") if p.strip()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
