"""W14 T13 — 0-CU Vouched-DB Reach Pool Generator (with #36 Shift Features from GLACIER v2 Stores).

Generates Reach-vouched candidate metadata for shortlisted in-DB candidates on non-CASMI
datasets (`boardsim_ac` `dev_2_3` or `dev04_cube`), running the live Reach generators
(`vnp1`, `vnp2`, `regio_swap`, `glyco_recomb`, `mmp_edit`) with known-key filtering disabled
on shortlisted keys and strict self-seed exclusion (`cand_key != seed_key`).

Attaches `#36` double-differential shift features (`dd_*`) strictly from the read-only
GLACIER v2 stores (`pos_ckpt=None, neg_ckpt=None` -> 0 GPU, 0 CU, ZERO CASMI reads).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import parent_shift as PS
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _NoKnownFilterIndex:
    """Drop-in replacement for `Index` that disables known-key filtering so shortlisted DB keys pass."""

    def span(self, fk: int) -> tuple[int, int]:
        return (0, 0)


def _resolve_keys_and_filter(
    rows: list[dict[str, Any]],
    shortlist_keys: set[str],
    *,
    exclude_self_seed: bool = False,
    seed_key_by_rank: dict[int, str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Ensure every row has canonical `key`, enforce `cand_key != seed_key`, and keep only shortlisted keys."""
    kept: list[dict[str, Any]] = []
    n_self = 0
    for r in rows:
        k = str(r.get("key") or "").strip()
        if not k:
            smi = str(r.get("smiles") or "").strip()
            if smi:
                k = structures.competition_key(smi) or ""
        if not k or k not in shortlist_keys:
            continue
        if exclude_self_seed:
            sk = str(r.get("seed_key") or "").strip()
            if sk and sk == k:
                n_self += 1
                continue
            if seed_key_by_rank is not None and int(r.get("n_routes", 1) or 1) <= 1:
                msr = int(r.get("min_seed_rank", 99) or 99)
                if seed_key_by_rank.get(msr) == k:
                    n_self += 1
                    continue
        rc = dict(r)
        rc["key"] = k
        kept.append(rc)
    return kept, n_self


def generate_for_dataset(
    ds: str,
    mids: list[str],
    *,
    mode: str,
    seeds_by_mol: dict[str, list[dict[str, Any]]],
    top_f_by_mol: dict[str, list[int]],
    shortlist_keys_by_mol: dict[str, set[str]],
    shortlist_sp_by_mol: dict[str, dict[str, float]],
    ref: Reference,
    pidx: VNG.RefParentIndex,
    mmp_lib: MEG.MMPLibrary,
    processes: int = 3,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    BAD.assert_no_casmi([ds])
    t0 = time.time()
    idx_nofilt = _NoKnownFilterIndex()
    cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)

    eval_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    spec_path = eval_dir / "spectra" / "spectra.parquet"
    flat_spec = VNS.load_flat_spectra(spec_path, mids)
    hide_name = "hide_twins.parquet" if mode == "twins" else "hide_noref.parquet"
    hidden, _ = read_hide(eval_dir / hide_name, mids, ref)

    excluded_parent_keys_by_mol: dict[str, set[str]] = {}
    if hidden is not None and len(hidden) > 0:
        hm = hidden // ref.n
        hr = hidden % ref.n
        h_kidx = ref.spectrum_key[hr]
        for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
            mid_h = mids[mi_h]
            k_val = ref.keys[ki_h]
            k_str = k_val.decode("ascii") if isinstance(k_val, (bytes, np.bytes_)) else str(k_val)
            excluded_parent_keys_by_mol.setdefault(mid_h, set()).add(k_str)

    _log(f"[{ds}/{mode}] Running 5 live Reach generators on {len(mids)} mols (processes={processes})...")

    # 1. vnp1
    p1, _ = VNG.find_grounded_parents(
        mids, top_f_by_mol, flat_spec, ref, pidx,
        hidden=hidden, excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
        max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos,
    )
    v1_raw, _ = VNG.generate_grounded_virtual_candidates(
        p1, idx_nofilt, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=processes,
    )

    # 2. vnp2
    p2, _ = DRW.find_grounded_2step_parents(
        mids, top_f_by_mol, flat_spec, ref, pidx,
        hidden=hidden, excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
        max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos,
    )
    v2_raw, _ = DRW.generate_raw_2step_candidates(
        p2, idx_nofilt, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=processes,
    )

    # 3. regio_swap
    vr_raw, _ = DRW.generate_raw_regio_swap_candidates(
        seeds_by_mol, idx_nofilt,
        max_candidates_per_mol=cfg.max_raw_regio_per_mol,
        paired_cap_per_seed=cfg.paired_cap_per_seed,
        include_paired=cfg.include_paired,
        processes=processes,
    )

    # 4. glyco_recomb
    ms2_ev = GR.detect_ms2_conjugate_evidence(mids, flat_spec)
    gp_parents, _ = GR.find_grounded_conjugate_parents(
        mids, top_f_by_mol, flat_spec, ref, pidx,
        hidden=hidden, excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
        max_parents_per_mol=8, min_modcos=0.55,
    )
    gp_cands, _ = GR.generate_conjugate_recomb_candidates(
        gp_parents, idx_nofilt, ms2_evidence_by_mol=ms2_ev, max_virtual_per_mol=12, processes=processes,
    )
    gc_cands, _ = GR.generate_core_recomb_candidates(
        seeds_by_mol, idx_nofilt, max_candidates_per_mol=12, processes=processes,
    )

    # 5. mmp_edit
    mp_parents, _ = MEG.find_mmp_grounded_parents(
        mids, top_f_by_mol, flat_spec, ref, pidx, mmp_lib,
        hidden=hidden, excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
        max_parents_per_mol=12, min_modcos=0.50,
    )
    mp_cands, _ = MEG.generate_mmp_parent_edits(
        mp_parents, idx_nofilt, mmp_lib, max_candidates_per_mol=16, max_products_per_parent=8,
    )
    ms_cands, _ = MEG.generate_mmp_seed_edits(
        seeds_by_mol, idx_nofilt, mmp_lib, max_candidates_per_mol=16, max_products_per_seed=12,
    )

    # Filter to shortlisted DB keys + enforce strict self-seed guard (`cand_key != seed_key`)
    v1_f: dict[str, list[dict[str, Any]]] = {}
    v2_f: dict[str, list[dict[str, Any]]] = {}
    vr_f: dict[str, list[dict[str, Any]]] = {}
    gp_f: dict[str, list[dict[str, Any]]] = {}
    gc_f: dict[str, list[dict[str, Any]]] = {}
    mp_f: dict[str, list[dict[str, Any]]] = {}
    ms_f: dict[str, list[dict[str, Any]]] = {}
    n_self_filtered = 0

    for mid in mids:
        sl_keys = shortlist_keys_by_mol.get(mid, set())
        seed_rank_map = {int(s["rank"]): str(s["key"]) for s in seeds_by_mol.get(mid, ())}
        v1_f[mid], _ = _resolve_keys_and_filter(v1_raw.get(mid, []), sl_keys)
        v2_f[mid], _ = _resolve_keys_and_filter(v2_raw.get(mid, []), sl_keys)
        vr_f[mid], nf_r = _resolve_keys_and_filter(
            vr_raw.get(mid, []), sl_keys, exclude_self_seed=True, seed_key_by_rank=seed_rank_map
        )
        gp_f[mid], _ = _resolve_keys_and_filter(gp_cands.get(mid, []), sl_keys)
        gc_f[mid], nf_g = _resolve_keys_and_filter(
            gc_cands.get(mid, []), sl_keys, exclude_self_seed=True, seed_key_by_rank=seed_rank_map
        )
        mp_f[mid], _ = _resolve_keys_and_filter(mp_cands.get(mid, []), sl_keys)
        ms_f[mid], nf_m = _resolve_keys_and_filter(
            ms_cands.get(mid, []), sl_keys, exclude_self_seed=True, seed_key_by_rank=seed_rank_map
        )
        n_self_filtered += nf_r + nf_g + nf_m

    merged_base = DRW.merge_three_sources(mids, v1_f, v2_f, vr_f)
    glyco_merged = GR.merge_glyco_sources(mids, gp_f, gc_f)
    mmp_merged = MEG.merge_mmp_sources(mids, mp_f, ms_f)
    merged_all = DRS.merge_reach_v2_sources(mids, merged_base, glyco_by_mol=glyco_merged, mmp_by_mol=mmp_merged)

    # Attach temporary sp_plus_f so #36 shift feature attachment selects top-12 per molecule accurately
    nonempty_merged: dict[str, list[dict[str, Any]]] = {}
    for mid, rows in merged_all.items():
        if not rows:
            continue
        sp_map = shortlist_sp_by_mol.get(mid, {})
        for r in rows:
            r["sp_plus_f"] = float(sp_map.get(str(r["key"]), 0.0))
        nonempty_merged[mid] = rows

    # Attach #36 shift features strictly from read-only GLACIER v2 stores (0 GPU!)
    shift_stats = {"n_total": 0, "n_nonzero": 0}
    if nonempty_merged:
        _log(f"[{ds}/{mode}] Attaching #36 shift features (store-only, 0 GPU) for {len(nonempty_merged)} mols...")
        parent_smiles_map = dict(zip(pidx.keys, pidx.smiles))
        q_specs_shift = PS.load_query_spectra_from_parquet(spec_path, set(nonempty_merged.keys()))
        shift_stats = PS.attach_live_shift_features(
            nonempty_merged,
            q_specs_shift,
            ref,
            parent_smiles_map,
            hide_mol_pos={m: i for i, m in enumerate(mids)},
            hide_codes=hidden,
            pos_ckpt=None,
            neg_ckpt=None,
        )

    n_rows = sum(len(v) for v in nonempty_merged.values())
    stats = {
        "dataset": ds,
        "mode": mode,
        "n_mols": len(mids),
        "n_mols_with_vouch_hits": len(nonempty_merged),
        "n_vouch_rows": n_rows,
        "n_self_seed_filtered": n_self_filtered,
        "shift_stats": shift_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _log(
        f"[{ds}/{mode}] Done: {len(nonempty_merged)}/{len(mids)} mols have shortlisted Reach hits "
        f"({n_rows} rows, {n_self_filtered} self-seed filtered, shift={shift_stats}) in {stats['elapsed_sec']}s"
    )
    return nonempty_merged, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("dev_2_3", "dev04_rest", "sealed_1_3"), required=True)
    ap.add_argument("--sealed-confirm-locked", action="store_true")
    ap.add_argument("--mode", choices=("noref", "twins"), default="noref")
    ap.add_argument("--processes", type=int, default=3)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--out-dir", type=Path, default=OUT / "w14_t13_vouch_cache")
    args = ap.parse_args()

    if args.scope == "sealed_1_3" and not args.sealed_confirm_locked:
        raise SystemExit("Refusing to generate sealed_1_3 without --sealed-confirm-locked!")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_full = pd.read_parquet(INPUTS / "eval_boardsim_ac/timstof_np_expanded.parquet")
    BAD.assert_no_casmi(manifest_full["dataset"].unique().tolist())

    if args.scope in ("dev_2_3", "sealed_1_3"):
        BAD.validate_split_lock(args.scope, sealed_confirm_locked=args.sealed_confirm_locked)
        m_sub = BAD.filter_manifest_by_split(
            manifest_full, split=args.scope, sealed_confirm_locked=args.sealed_confirm_locked
        )
        m_prim = m_sub[m_sub["in_primary_pool"]].copy()
        target_by_ds: dict[str, list[str]] = {}
        for ds, g in m_prim.groupby("dataset"):
            target_by_ds[str(ds)] = sorted(g["molecule_id"].astype(str).unique().tolist())
    else:
        # dev04_rest: all dev04_cube molecules NOT already in dev_2_3 (excluding sealed_1_3 if desired? No, dev04 is dev04!)
        m_cube = pd.read_parquet(INPUTS / "dev04_cube/molecules.parquet")
        BAD.assert_no_casmi(m_cube["dataset"].unique().tolist())
        m_cube = m_cube[m_cube["is_dev04"].astype(bool) & (m_cube["fold"].astype(str) != "external_check")].copy()
        if args.datasets:
            m_cube = m_cube[m_cube["dataset"].isin(set(args.datasets))].copy()
        target_by_ds = {}
        for ds, g in m_cube.groupby("dataset"):
            mids_all = sorted(g["molecule_id"].astype(str).unique().tolist())
            # Reuse dev_2_3 cache if present for this dataset & mode
            prev_p = args.out_dir / f"dev_2_3_{ds}_{args.mode}.json"
            if prev_p.is_file():
                prev_mids = set(
                    BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
                    .query("in_primary_pool and dataset == @ds")["molecule_id"]
                    .astype(str)
                    .tolist()
                )
                mids_rem = [m for m in mids_all if m not in prev_mids]
                _log(f"[{ds}/{args.mode}] Reusing {len(mids_all) - len(mids_rem)} mols from dev_2_3 cache; generating {len(mids_rem)} remaining dev04 mols")
                mids_all = mids_rem
            if mids_all:
                target_by_ds[str(ds)] = mids_all

    # Load BoardSimContext (fast, load_reach=False, load_bdn=False) OR dev04_cube to get shortlist keys & top-5 seeds
    _log(f"Preparing shortlist keys and top-5 seeds for scope={args.scope}, mode={args.mode}...")
    base_cands = pd.read_parquet(
        INPUTS / "dev04_cube/base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "smiles", "formula_key", "formula_rank", "formula_llr_fix3", "in_shortlist", "prior", "pfs"],
    )
    base_cands["sp_plus_f"] = base_cands["pfs"].to_numpy(dtype=np.float64) - base_cands["prior"].to_numpy(dtype=np.float64)
    base_cands["tot_base"] = base_cands["pfs"].to_numpy(dtype=np.float64)

    idx_real = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    e180 = set(np.load(INPUTS / "isomer_rank/e180_only_keys.npy", allow_pickle=False).astype(str).tolist())
    pidx = VNG.RefParentIndex(idx_real, ref, np_only=False, exclude_keys=e180)
    mmp_lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit/coconut_mmp_lib.json")

    all_stats = []
    for ds, mids in sorted(target_by_ds.items()):
        out_p = args.out_dir / f"{args.scope}_{ds}_{args.mode}.json"
        if out_p.is_file():
            _log(f"Cache already exists: {out_p} (skipping)")
            continue
        sub_df = base_cands[(base_cands["dataset"] == ds) & (base_cands["molecule_id"].isin(set(mids)))]
        seeds_by_mol: dict[str, list[dict[str, Any]]] = {}
        top_f_by_mol: dict[str, list[int]] = {}
        sl_keys_by_mol: dict[str, set[str]] = {}
        sl_sp_by_mol: dict[str, dict[str, float]] = {}

        for mid, g in sub_df.groupby("molecule_id", sort=False):
            mid_s = str(mid)
            g_sl = g[g["in_shortlist"].astype(bool)]
            sl_keys_by_mol[mid_s] = set(g_sl["key"].astype(str).tolist())
            sl_sp_by_mol[mid_s] = dict(zip(g_sl["key"].astype(str).tolist(), g_sl["sp_plus_f"].to_numpy(dtype=np.float64).tolist()))
            g_ord = g.sort_values("tot_base", ascending=False, kind="mergesort")
            seeds_by_mol[mid_s] = [
                {
                    "smiles": str(r.smiles),
                    "formula_key": int(r.formula_key),
                    "rank": rnk,
                    "score": float(r.tot_base),
                    "key": str(r.key),
                }
                for rnk, r in enumerate(g_ord.head(5).itertuples(index=False), start=1)
            ]
            s_f = g.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False)
            top_f_by_mol[mid_s] = [int(x) for x in s_f.index[:2]]

        vouch_map, st = generate_for_dataset(
            ds,
            mids,
            mode=args.mode,
            seeds_by_mol=seeds_by_mol,
            top_f_by_mol=top_f_by_mol,
            shortlist_keys_by_mol=sl_keys_by_mol,
            shortlist_sp_by_mol=sl_sp_by_mol,
            ref=ref,
            pidx=pidx,
            mmp_lib=mmp_lib,
            processes=int(args.processes),
        )
        tmp_p = out_p.with_suffix(".tmp")
        tmp_p.write_text(json.dumps({"stats": st, "vouch_by_mol": vouch_map}), encoding="utf-8")
        tmp_p.replace(out_p)
        all_stats.append(st)

    _log(f"Finished scope={args.scope}, mode={args.mode}: {json.dumps(all_stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
