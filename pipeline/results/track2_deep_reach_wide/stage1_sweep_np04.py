"""Step-1 Stage-1 Pre-Filter Recall vs Budget Sweep on `np_0_4` (noref, Condition B, 0 CU, 0 CASMI).

Benchmarks widening `(vnp1_cap, vnp2_cap, regio_cap)` AND replacing `ens4`-only pre-filtering
with `FLARE v2 + ens4_AB_ema` across `enveda_natural_products`, `timsbench_plant_standards`,
and `public_natural_products` (`dev04` folds 0-4 only).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS

NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)


def _eval_config_in_memory(
    name: str,
    cfg: DRW.WideStage1Config,
    ds_data: dict[str, dict[str, Any]],
    *,
    vanilla_vnp_order: bool = False,
) -> dict[str, Any]:
    """Evaluate a WideStage1Config in memory across all 3 NP datasets using pre-computed scores & exact keys."""
    per_ds: dict[str, dict[str, Any]] = {}
    tot_n = 0
    tot_v1 = 0
    tot_v2 = 0
    tot_rg = 0
    tot_union = 0
    tot_cands = 0
    tot_net_new = 0

    for ds in NP_DATASETS:
        d = ds_data[ds]
        mols = d["mols"]
        truth = d["truth"]
        ens4_cache = d["ens4_cache"]
        fl2_cache = d["flare2_cache"]
        exact_key = d["exact_key_cache"]
        known_by_fkey = d["known_by_fkey"]
        max_known_rk = d["max_known_rk"]
        existing_keys = d["existing_keys"]

        n = len(mols)
        h_v1 = h_v2 = h_rg = h_u = 0
        n_cands_ds = 0
        n_new_ds = 0

        for mid in mols:
            tkeys = truth[mid]
            # Filter raw vnp1 / vnp2 by min_modcos
            r_v1 = [r for r in d["v1_raw"].get(mid, ()) if float(r.get("parent_modcos", 0.0)) >= cfg.min_gen_vnp1_modcos]
            r_v2 = [r for r in d["v2_raw"].get(mid, ()) if float(r.get("parent_modcos", 0.0)) >= cfg.min_gen_vnp2_modcos]
            r_rg = d["regio_screened"].get(mid, ())

            def _select_and_verify(rows: list[dict[str, Any]], src: str, cap: int) -> list[dict[str, Any]]:
                if cap <= 0 or not rows:
                    return []
                if vanilla_vnp_order and src in (DRW.SOURCE_VNP_1STEP, DRW.SOURCE_VNP_2STEP):
                    cand_buf = rows[: cap + 2]
                else:
                    e_map = {str(r["smiles"]): ens4_cache.get((mid, str(r["smiles"])), float("nan")) for r in rows}
                    f_map = (
                        {str(r["smiles"]): fl2_cache.get((mid, str(r["smiles"])), float("nan")) for r in rows}
                        if cfg.use_flare_v2
                        else None
                    )
                    cand_buf = DRW.score_and_select_pool_for_mol(
                        rows,
                        source=src,
                        cap=cap,
                        ens4_scores=e_map,
                        flare2_scores=f_map,
                        cfg=cfg,
                        max_known_rk=max_known_rk.get(mid, -1e9),
                        buffer_extra=2,
                    )
                seen_ck: set[str] = set()
                ver: list[dict[str, Any]] = []
                for r in cand_buf:
                    fk = int(r["formula_key"])
                    ck = exact_key.get((str(r["smiles"]), fk)) or str(r["key"])
                    if not ck or ck in seen_ck:
                        continue
                    if ck in known_by_fkey.get(fk, set()) and ck not in tkeys:
                        continue
                    seen_ck.add(ck)
                    rc = dict(r)
                    rc["key"] = ck
                    ver.append(rc)
                    if len(ver) >= cap:
                        break
                return ver

            k1 = _select_and_verify(r_v1, DRW.SOURCE_VNP_1STEP, cfg.vnp1_cap)
            k2 = _select_and_verify(r_v2, DRW.SOURCE_VNP_2STEP, cfg.vnp2_cap)
            kr = _select_and_verify(r_rg, DRW.SOURCE_REGIO_SWAP, cfg.regio_cap)

            s1 = {r["key"] for r in k1}
            s2 = {r["key"] for r in k2}
            sr = {r["key"] for r in kr}
            merged = DRW.merge_three_sources([mid], {mid: k1}, {mid: k2}, {mid: kr})[mid]
            if cfg.total_cap_per_mol is not None and len(merged) > int(cfg.total_cap_per_mol):
                merged.sort(key=lambda r: (-float(r.get("stage1_pf_score", 0.0)), str(r["key"])))
                merged = merged[: int(cfg.total_cap_per_mol)]
                kept_k = {r["key"] for r in merged}
                s1 &= kept_k
                s2 &= kept_k
                sr &= kept_k

            su = {r["key"] for r in merged}
            if s1 & tkeys:
                h_v1 += 1
            if s2 & tkeys:
                h_v2 += 1
            if sr & tkeys:
                h_rg += 1
            if su & tkeys:
                h_u += 1
            n_cands_ds += len(merged)
            for k in su:
                if (mid, k) not in existing_keys:
                    n_new_ds += 1

        per_ds[ds] = {
            "n": n,
            "vnp1_hits": h_v1,
            "vnp2_hits": h_v2,
            "regio_hits": h_rg,
            "union_hits": h_u,
            "union_pct": round(100.0 * h_u / max(1, n), 2),
            "mean_cands": round(n_cands_ds / max(1, n), 2),
            "total_cands": n_cands_ds,
            "net_new_vs_cache": n_new_ds,
        }
        tot_n += n
        tot_v1 += h_v1
        tot_v2 += h_v2
        tot_rg += h_rg
        tot_union += h_u
        tot_cands += n_cands_ds
        tot_net_new += n_new_ds

    return {
        "name": name,
        "caps": [cfg.vnp1_cap, cfg.vnp2_cap, cfg.regio_cap],
        "total_cap": cfg.total_cap_per_mol,
        "use_flare_v2": cfg.use_flare_v2,
        "vanilla_vnp_order": vanilla_vnp_order,
        "min_modcos": [cfg.min_gen_vnp1_modcos, cfg.min_gen_vnp2_modcos],
        "np_0_4": {
            "n": tot_n,
            "vnp1_hits": tot_v1,
            "vnp2_hits": tot_v2,
            "regio_hits": tot_rg,
            "union_hits": tot_union,
            "union_pct": round(100.0 * tot_union / max(1, tot_n), 2),
            "mean_cands": round(tot_cands / max(1, tot_n), 2),
            "total_cands": tot_cands,
            "net_new_vs_cache": tot_net_new,
        },
        "per_dataset": per_ds,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage-1 recall vs budget sweep on np_0_4 (noref, Cond B, 0 CU).")
    p.add_argument("--existing-score-cache-dir", type=Path, default=None)
    p.add_argument("--processes", type=int, default=3)
    p.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "stage1_sweep_np04.json")
    args = p.parse_args(argv)

    t0 = time.time()
    for ds in NP_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(NP_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", NP_DATASETS, ("noref",))

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    print(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,} in {pidx.seconds_to_build}s)", flush=True)

    ds_data: dict[str, dict[str, Any]] = {}
    timings: dict[str, dict[str, Any]] = {}
    raw_reach: dict[str, dict[str, Any]] = {}

    for ds in NP_DATASETS:
        t_ds = time.time()
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = [m for m in known["mols"] if truth.get(m)]
        bdir = base_dirs[(ds, "noref")]
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(mid): grp.sort_values("rank", kind="mergesort") for mid, grp in rk_df.groupby("molecule_id", sort=False)}

        # Max known ens4 per mol
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        spec_w = J.preset_arrangement("wave_d_s4")
        rk_parts = [J._resolve_col(channels, base, col_ref)[ds_sub_idx] for col_ref in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        max_known_rk: dict[str, float] = {}
        for mi, mid in enumerate(known["mols"]):
            rows_m = known["order_m"][known["starts_m"][mi] : known["ends_m"][mi]]
            vals = rk_z_all[rows_m]
            fin = vals[np.isfinite(vals)]
            max_known_rk[mid] = float(np.max(fin)) if len(fin) else -1e9

        del_map = {m: set(truth[m]) for m in mols}
        seeds_B: dict[str, list[dict[str, Any]]] = {}
        for mid in mols:
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                seeds_B[mid] = []
                continue
            df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])]
            seeds_B[mid] = [
                {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
            ]

        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        spec_rk = read_spectra(spectra_path, mols, ranker_columns=True)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, mols, ref)

        # Raw Stage-1 generation (wide: min_modcos=0.45 for vnp1/vnp2, max_cands=120 for regio)
        p1B, _ = VNG.find_grounded_parents(
            mols, known["top_formulas"], flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=12, min_modcos=0.45,
        )
        v1_raw, st_v1 = VNG.generate_grounded_virtual_candidates(
            p1B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=24, processes=args.processes,
        )
        p2B, _ = DRW.find_grounded_2step_parents(
            mols, known["top_formulas"], flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=8, min_modcos=0.45,
        )
        v2_raw, st_v2 = DRW.generate_raw_2step_candidates(
            p2B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=20, processes=args.processes,
        )
        vr_raw, st_rg = DRW.generate_raw_regio_swap_candidates(
            seeds_B, idx, deleted_keys_by_mol=del_map,
            max_candidates_per_mol=120, paired_cap_per_seed=16, include_paired=True,
            processes=args.processes,
        )

        # Score ALL raw pairs with ens4_AB_ema
        ens4_cache: dict[tuple[str, str], float] = {}
        all_raw_pairs: list[tuple[str, str]] = []
        for src_map in (v1_raw, v2_raw, vr_raw):
            for m in mols:
                for r in src_map.get(m, ()):
                    all_raw_pairs.append((m, str(r["smiles"])))
        st_ens4 = DRW.score_pairs_ens4(
            mols, all_raw_pairs, spectra_path, known["rk_stats"], ens4_cache,
            processes=args.processes, spec_rk=spec_rk,
        )

        # Fast ens4 screen on regio to top-32 per mol
        regio_screened: dict[str, list[dict[str, Any]]] = {}
        for m in mols:
            rlist = vr_raw.get(m, ())
            scored_r = []
            for r in rlist:
                rz = ens4_cache.get((m, str(r["smiles"])), float("nan"))
                if not math.isfinite(rz):
                    continue
                n_rt = int(r.get("n_routes", 1) or 1)
                scored_r.append((rz + 0.015 * (np.log1p(n_rt) - DRW.LOG2), str(r["key"]), r))
            scored_r.sort(key=lambda x: (-x[0], x[1]))
            regio_screened[m] = [x[2] for x in scored_r[:32]]

        # Score screened regio + raw vnp1 + raw vnp2 with FLARE v2
        fl2_cache: dict[tuple[str, str], float] = {}
        fl_pairs: list[tuple[str, str]] = []
        for src_map in (v1_raw, v2_raw, regio_screened):
            for m in mols:
                for r in src_map.get(m, ()):
                    fl_pairs.append((m, str(r["smiles"])))
        st_fl2 = DRW.score_pairs_flare2(
            mols, fl_pairs, spectra_path, fl2_cache, processes=args.processes, spec_rk=spec_rk,
        )

        # Resolve exact keys ONCE for all screened candidates (v1_raw + v2_raw + regio_screened)
        t_k = time.time()
        key_pairs: list[tuple[str, int]] = []
        needed_fkeys: set[int] = set()
        for src_map in (v1_raw, v2_raw, regio_screened):
            for m in mols:
                for r in src_map.get(m, ()):
                    key_pairs.append((str(r["smiles"]), int(r["formula_key"])))
                    needed_fkeys.add(int(r["formula_key"]))
        exact_key_cache = RG.resolve_exact_keys(list(dict.fromkeys(key_pairs)), workers=args.processes)
        key_sec = round(time.time() - t_k, 2)

        known_by_fkey: dict[int, set[str]] = {}
        for fk in sorted(needed_fkeys):
            a, b = idx.span(fk)
            known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

        # Raw reach after ens4 top-32 regio screen (ceiling for sweep)
        raw_v1 = raw_v2 = raw_rg = raw_u = 0
        for m in mols:
            tk = del_map[m]
            k1 = {exact_key_cache.get((str(r["smiles"]), int(r["formula_key"])), str(r["key"])) for r in v1_raw.get(m, ())}
            k2 = {exact_key_cache.get((str(r["smiles"]), int(r["formula_key"])), str(r["key"])) for r in v2_raw.get(m, ())}
            kr = {exact_key_cache.get((str(r["smiles"]), int(r["formula_key"])), str(r["key"])) for r in regio_screened.get(m, ())}
            if k1 & tk:
                raw_v1 += 1
            if k2 & tk:
                raw_v2 += 1
            if kr & tk:
                raw_rg += 1
            if (k1 | k2 | kr) & tk:
                raw_u += 1
        raw_reach[ds] = {
            "n": len(mols),
            "vnp1": raw_v1,
            "vnp2": raw_v2,
            "regio_top32_ens4": raw_rg,
            "union": raw_u,
            "union_pct": round(100.0 * raw_u / max(1, len(mols)), 2),
        }

        existing_keys = DRW.load_existing_score_cache_keys(args.existing_score_cache_dir, ds)
        ds_data[ds] = {
            "mols": mols,
            "truth": del_map,
            "v1_raw": v1_raw,
            "v2_raw": v2_raw,
            "regio_screened": regio_screened,
            "ens4_cache": ens4_cache,
            "flare2_cache": fl2_cache,
            "exact_key_cache": exact_key_cache,
            "known_by_fkey": known_by_fkey,
            "max_known_rk": max_known_rk,
            "existing_keys": existing_keys,
        }
        timings[ds] = {
            "n_mols": len(mols),
            "ens4": st_ens4,
            "flare2": st_fl2,
            "exact_keys_sec": key_sec,
            "total_sec": round(time.time() - t_ds, 2),
        }
        print(
            f"[{ds}] N={len(mols)} | ceiling(v1={raw_v1}, v2={raw_v2}, rg32={raw_rg}, union={raw_u}={raw_reach[ds]['union_pct']}%) | "
            f"ens4={st_ens4['seconds']}s ({st_ens4['n_miss']:,}) | flare2={st_fl2['seconds']}s ({st_fl2['n_miss']:,}) | keys={key_sec}s",
            flush=True,
        )

    # Sweep matrix
    sweep_specs: list[tuple[str, DRW.WideStage1Config, bool]] = [
        # 1. Baseline reproduction: (4, 2, 2), vanilla vnp modcos order, ens4-only regio, modcos=(0.58, 0.62)
        ("baseline_4_2_2_ens4", DRW.WideStage1Config(vnp1_cap=4, vnp2_cap=2, regio_cap=2, min_gen_vnp1_modcos=0.58, min_gen_vnp2_modcos=0.62, use_flare_v2=False, min_regio_rk_vs_top=-0.015), True),
        # 2. Same caps (4, 2, 2) with FLARE v2 + ens4 across all 3 sources
        ("flare_4_2_2_strict_mc", DRW.WideStage1Config(vnp1_cap=4, vnp2_cap=2, regio_cap=2, min_gen_vnp1_modcos=0.58, min_gen_vnp2_modcos=0.62, use_flare_v2=True), False),
        ("flare_4_2_2_wide_mc", DRW.WideStage1Config(vnp1_cap=4, vnp2_cap=2, regio_cap=2, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=True), False),
        # 3. Widened (6, 4, 6): ens4-only vs FLARE v2 + ens4
        ("ens4_6_4_6", DRW.WideStage1Config(vnp1_cap=6, vnp2_cap=4, regio_cap=6, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=False), False),
        ("flare_6_4_6", DRW.WideStage1Config(vnp1_cap=6, vnp2_cap=4, regio_cap=6, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=True), False),
        # 4. Widened (8, 4, 8): ens4-only vs FLARE v2 + ens4
        ("ens4_8_4_8", DRW.WideStage1Config(vnp1_cap=8, vnp2_cap=4, regio_cap=8, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=False), False),
        ("flare_8_4_8", DRW.WideStage1Config(vnp1_cap=8, vnp2_cap=4, regio_cap=8, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=True), False),
        # 5. Widened (8, 4, 8) with unified total_cap = 12 and 16
        ("flare_8_4_8_tot12", DRW.WideStage1Config(vnp1_cap=8, vnp2_cap=4, regio_cap=8, total_cap_per_mol=12, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=True), False),
        ("flare_8_4_8_tot16", DRW.WideStage1Config(vnp1_cap=8, vnp2_cap=4, regio_cap=8, total_cap_per_mol=16, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=True), False),
        # 6. Widened (10, 6, 10): ens4-only vs FLARE v2 + ens4
        ("ens4_10_6_10", DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=False), False),
        ("flare_10_6_10", DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=True), False),
        # 7. Even wider regio (10, 6, 14) with min_modcos=(0.45, 0.50)
        ("flare_10_6_14_mc45", DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=14, min_gen_vnp1_modcos=0.45, min_gen_vnp2_modcos=0.50, use_flare_v2=True), False),
    ]

    sweep_rows = []
    print("\n=== STAGE-1 RECALL VS BUDGET SWEEP (np_0_4 noref Cond B) ===", flush=True)
    print(f"{'Config':<24} | {'Enveda':>13} | {'NP04':>14} | {'v1/v2/rg':>13} | {'cands/m':>7} | {'net_new_np':>10}", flush=True)
    for name, cfg, van_vnp in sweep_specs:
        res = _eval_config_in_memory(name, cfg, ds_data, vanilla_vnp_order=van_vnp)
        sweep_rows.append(res)
        ev = res["per_dataset"]["enveda_natural_products"]
        np4 = res["np_0_4"]
        print(
            f"{name:<24} | {ev['union_hits']:3d}/{ev['n']:3d} ({ev['union_pct']:5.1f}%) | "
            f"{np4['union_hits']:3d}/{np4['n']:4d} ({np4['union_pct']:5.1f}%) | "
            f"{np4['vnp1_hits']:3d}/{np4['vnp2_hits']:3d}/{np4['regio_hits']:3d} | "
            f"{np4['mean_cands']:7.2f} | {np4['net_new_vs_cache']:10,d}",
            flush=True,
        )

    out_payload = {
        "datasets": list(NP_DATASETS),
        "mode": "noref",
        "condition": "B",
        "casmi_reads": 0,
        "raw_ceiling_after_ens4_top32": raw_reach,
        "timings": timings,
        "sweep": sweep_rows,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    DC._atomic_write_json(args.out_json, out_payload)
    print(f"\nWrote {args.out_json} in {out_payload['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
