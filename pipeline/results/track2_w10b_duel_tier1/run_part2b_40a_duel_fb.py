"""W10-B Part 2b — Re-score #40a's ~2,923 pairs with LocalIsomerDuel (v1_duel6) in strictly isolated fallback.

0-CU CPU-only; max 4 workers under nice -n 10 with OMP_NUM_THREADS=1; zero CASMI reads;
writes ONLY to this worktree's build/track2_w10b_duel_tier1/idea40a_fb/ and pipeline/results/track2_w10b_duel_tier1/.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8b_grounded_fb import eval_idea38_pickaxe_grounded as E38
from pipeline.results.track2_w8b_grounded_fb import eval_idea40a_stratified_quota as E40Q
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w10b_duel_tier1 import build_duel_sim_cache as BSC
from pipeline.results.track2_w10b_duel_tier1 import run_part2_idea56_duel as P56

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w10b_duel_tier1" / "idea40a_fb"
CACHE_LIVE = INPUTS / "track2_reach_v2" / "score_cache"
PYTHON = str(ROOT / ".venv" / "bin" / "python")

NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
MAX_WORKERS = 4
TOP_K_FALLBACK = 6
MAX_CPU_PAIRS_CAP = 5000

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


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _is_top2_promoted(df_m: pd.DataFrame) -> bool:
    if df_m is None or df_m.empty:
        return False
    top2 = df_m.head(2)
    return "promoted" in top2.columns and bool(top2["promoted"].astype(bool).any())


def build_and_score_40a_pools_hygiene(e180: set[str]) -> dict[str, Any]:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    pool_dir = WORK_DIR / "pools"
    score_dir = WORK_DIR / "scores"
    pool_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    ref = Reference()
    idx = Index()
    pidx = R51A._build_filtered_pidx(idx, ref, e180)

    total_uncached = 0
    cand_tables_by_ds: dict[str, pd.DataFrame] = {}

    for ds in NP_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = [m for m in known["mols"] if mol_fold.get(m, "") in {"0", "1", "2", "3", "4"}]
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        del_map = {m: truth.get(m, set()) for m in mols}

        live_sc_df = pq.read_table(CACHE_LIVE / f"{ds}_stage2_scores.parquet", columns=["molecule_id", "key"]).to_pandas()
        cached_pairs = set(zip(live_sc_df["molecule_id"].astype(str), live_sc_df["key"].astype(str)))

        uncached_rows: dict[tuple[str, str], str] = {}
        ens4_cache: dict[tuple[str, str], float] = {}

        for mode in MODES:
            pool_p = pool_dir / f"{ds}_{mode}_40a_k{TOP_K_FALLBACK}.json"
            if pool_p.is_file():
                gdata = json.loads(pool_p.read_text(encoding="utf-8"))
                for cond in ("mA", "mB"):
                    for mid, rows in gdata[cond].items():
                        for r in rows:
                            pk = (str(mid), str(r["key"]))
                            if pk not in cached_pairs:
                                uncached_rows[pk] = str(r["smiles"])
                continue

            bdir = base_dirs[(ds, mode)]
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
            unprom_A = [m for m in mols if not _is_top2_promoted(by_mid.get(m))]
            unprom_B = []
            for m in mols:
                df_m = by_mid.get(m)
                if df_m is None:
                    unprom_B.append(m)
                    continue
                df_b = df_m[~df_m["key"].astype(str).isin(del_map[m])]
                if not _is_top2_promoted(df_b):
                    unprom_B.append(m)

            hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
            hidden, _ = read_hide(hide_p, mols, ref)

            wide = json.loads((CACHE_LIVE / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            glyco = json.loads((CACHE_LIVE / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
            mmp = json.loads((CACHE_LIVE / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            live_mA = DRS.merge_reach_v2_sources(mols, wide["mA"], glyco_by_mol=glyco["mA"], mmp_by_mol=mmp["mA"])
            live_mB = DRS.merge_reach_v2_sources(mols, wide["mB"], glyco_by_mol=glyco["mB"], mmp_by_mol=mmp["mB"])

            pA, _ = E40Q.find_grounded_parents_stratified(
                mols, known["top_formulas"], flat_spec, ref, pidx,
                hidden=hidden, excluded_parent_keys_by_mol=None,
                max_parents_per_delta=3, min_modcos=0.38,
            )
            vA_raw, _ = VNG.generate_grounded_virtual_candidates(
                {m: pA[m] for m in unprom_A}, idx, deleted_keys_by_mol=None, max_virtual_per_mol=128, processes=MAX_WORKERS,
            )

            pB, _ = E40Q.find_grounded_parents_stratified(
                mols, known["top_formulas"], flat_spec, ref, pidx,
                hidden=hidden, excluded_parent_keys_by_mol=del_map,
                max_parents_per_delta=3, min_modcos=0.38,
            )
            vB_raw, _ = VNG.generate_grounded_virtual_candidates(
                {m: pB[m] for m in unprom_B}, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=128, processes=MAX_WORKERS,
            )

            preA, preB, pairs_ens4 = {}, {}, []
            for m in unprom_A:
                lk = {str(r["key"]) for r in live_mA.get(m, [])}
                nn = [c for c in vA_raw.get(m, []) if str(c["key"]) not in lk]
                nn.sort(key=lambda c: (-float(c.get("max_parent_modcos", 0.0)), str(c["key"])))
                preA[m] = nn[:32]
                for c in preA[m]:
                    pairs_ens4.append((m, str(c["smiles"])))
            for m in unprom_B:
                lk = {str(r["key"]) for r in live_mB.get(m, [])}
                nn = [c for c in vB_raw.get(m, []) if str(c["key"]) not in lk]
                nn.sort(key=lambda c: (-float(c.get("max_parent_modcos", 0.0)), str(c["key"])))
                preB[m] = nn[:32]
                for c in preB[m]:
                    pairs_ens4.append((m, str(c["smiles"])))

            if pairs_ens4:
                DRW.score_pairs_ens4(
                    known["mols"], pairs_ens4, spectra_path, known["rk_stats"], ens4_cache,
                    processes=MAX_WORKERS, threads=MAX_WORKERS,
                )

            def _select_k(pre_map):
                out_m = {}
                for m, nn in pre_map.items():
                    if not nn:
                        continue
                    e_vals = np.array([ens4_cache.get((m, str(c["smiles"])), float("nan")) for c in nn], np.float64)
                    mc_vals = np.array([float(c.get("max_parent_modcos", 0.0)) for c in nn], np.float64)
                    def _z(a):
                        fin = np.isfinite(a)
                        if fin.sum() < 2:
                            return np.zeros_like(a)
                        return np.where(fin, (a - float(np.mean(a[fin]))) / max(float(np.std(a[fin])), 1e-6), -5.0)
                    sc = 0.70 * _z(e_vals) + 0.30 * _z(mc_vals)
                    order = np.argsort(-sc, kind="mergesort")[:TOP_K_FALLBACK]
                    chosen = []
                    for j in order:
                        c = dict(nn[j])
                        c["source"] = "vnp_1step"
                        c["parent_modcos"] = float(c.get("max_parent_modcos", 0.0))
                        chosen.append(c)
                        pk = (str(m), str(c["key"]))
                        if pk not in cached_pairs:
                            uncached_rows[pk] = str(c["smiles"])
                    out_m[m] = chosen
                return out_m

            gdata = {"mA": _select_k(preA), "mB": _select_k(preB)}
            DC._atomic_write_json(pool_p, gdata)
            _log(f"[{ds} {mode}] built #40a hygiene K={TOP_K_FALLBACK}: mA={len(gdata['mA'])}, mB={len(gdata['mB'])}")

        df_cand = pd.DataFrame([{"molecule_id": m, "key": k, "smiles": s} for (m, k), s in sorted(uncached_rows.items())])
        cand_tables_by_ds[ds] = df_cand
        total_uncached += len(df_cand)
        _log(f"[{ds}] net-new uncached #40a pairs: {len(df_cand):,}")

    _log(f"TOTAL net-new uncached #40a pairs: {total_uncached:,}")
    if total_uncached > MAX_CPU_PAIRS_CAP:
        raise RuntimeError(f"Net-new pairs {total_uncached} > {MAX_CPU_PAIRS_CAP}")

    for ds in NP_DATASETS:
        df_cand = cand_tables_by_ds[ds]
        ds_out = score_dir / ds
        sp_out = ds_out / "scores.parquet"
        if sp_out.is_file() or len(df_cand) == 0:
            continue
        ds_out.mkdir(parents=True, exist_ok=True)
        cand_p = ds_out / "candidates.parquet"
        pq.write_table(pa.Table.from_pandas(df_cand, preserve_index=False), cand_p)
        spectra_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        subprocess.run([
            PYTHON, "-I", "pipeline/isomer_rank/colab_batch_score.py",
            "--mode", "local",
            "--candidates", str(cand_p),
            "--spectra", str(spectra_p),
            "--out", str(ds_out),
            "--profile", "wave_d_s4_t1a",
            "--scorers", "ens4,glacier_v2,flare_v1,flare_v2,iceberg",
            "--device", "cpu",
            "--threads", str(MAX_WORKERS),
            "--processes", str(MAX_WORKERS),
        ], check=True, cwd=str(ROOT))

    return {"total_uncached_scored": int(total_uncached)}


def main() -> int:
    t0 = time.time()
    P56._register_duel_schemas()
    e180 = R51A._load_e180()
    score_info = build_and_score_40a_pools_hygiene(e180)

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)
    spec_w = J.preset_arrangement("wave_d_s4")
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    pool_dir = WORK_DIR / "pools"
    score_dir = WORK_DIR / "scores"

    per_ds: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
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

        frames = [pq.read_table(CACHE_LIVE / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()]
        sp_new = score_dir / ds / "scores.parquet"
        if sp_new.is_file():
            frames.append(pq.read_table(sp_new).to_pandas().rename(columns=RENAME)[STAGE2_COLS].copy())
        sc = pd.concat(frames, ignore_index=True)
        sc["molecule_id"] = sc["molecule_id"].astype(str)
        sc["key"] = sc["key"].astype(str)
        sc = sc.drop_duplicates(["molecule_id", "key"], keep="first")

        vm = sc["molecule_id"].map(mol_to_idx)
        ok = vm.notna().to_numpy()
        sc = sc.loc[ok].reset_index(drop=True)
        vm_arr = vm.loc[ok].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [sc[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr, known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr, rk_v,
            sc["glacier_v2"].to_numpy(np.float64),
            sc["flare_v1"].to_numpy(np.float64),
            sc["flare_v2"].to_numpy(np.float64),
            sc["iceberg_bf"].to_numpy(np.float64),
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
        fb_by_mode = {}
        for mode in MODES:
            bdir = base_dirs[(ds, mode)]
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}
            fb_by_mode[mode] = (mols_df, by_mid)
        per_ds[ds] = {"known_ch_map": known_ch_map, "smap": smap, "fb_by_mode": fb_by_mode}

    mids = molecules["molecule_id"].astype(str).tolist()
    base_rr = {
        mode: pd.concat([J.score_ranked_dir(base_dirs[(ds, mode)], truth) for ds in DC.DEV_DATASETS], ignore_index=True).set_index("molecule_id").reindex(mids)
        for mode in MODES
    }
    masks = J.build_slice_masks(molecules, tier="dev04")
    st = {"molecules": molecules, "truth": truth, "base_dirs": base_dirs, "mol_fold": mol_fold, "per_ds": per_ds, "masks": masks, "base_rr": base_rr}

    q_specs = P56.load_query_spectra_with_ce()
    sims = P56.load_all_sims()
    dd_map = P56.load_dd_cache()

    # Build live_items (#51a-filtered) and fb_items (#40a) for both modes, then attach duel6 features!
    live_by_mode: dict[str, list[dict[str, Any]]] = {}
    fb_by_mode_items: dict[str, list[dict[str, Any]]] = {}
    needed_fb_sims: dict[tuple[str, str, int], str] = {}

    for mode in MODES:
        live_items, fb_items = [], []
        for ds in DC.DEV_DATASETS:
            pds = per_ds[ds]
            known_ch_map = pds["known_ch_map"]
            smap = pds["smap"]
            mols_df, by_mid = pds["fb_by_mode"][mode]
            mids_ds = mols_df["molecule_id"].astype(str).tolist()
            wide = json.loads((CACHE_LIVE / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            glyco = json.loads((CACHE_LIVE / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
            mmp = json.loads((CACHE_LIVE / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            merged_live = {c: DRS.merge_reach_v2_sources(mids_ds, wide[c], glyco_by_mol=glyco[c], mmp_by_mol=mmp[c]) for c in ("mA", "mB")}
            p40_path = pool_dir / f"{ds}_{mode}_40a_k{TOP_K_FALLBACK}.json"
            p40 = json.loads(p40_path.read_text(encoding="utf-8")) if p40_path.is_file() else {"mA": {}, "mB": {}}

            for mid, base_df in by_mid.items():
                tkeys = truth.get(mid, set())
                rows_A = base_df.to_dict("records")
                rows_B = [dict(r) for r in rows_A if str(r["key"]) not in tkeys]
                for i, r in enumerate(rows_B, 1):
                    r["rank"] = i

                def _prep(krows, glist, filter_e180: bool):
                    ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                    fin_all = [x for x in ksp if math.isfinite(x)]
                    fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                    chs = [known_ch_map.get((mid, str(r["key"]))) for r in krows]
                    def _mx(ci):
                        vals = [c[ci] for c in chs if c is not None and math.isfinite(c[ci])]
                        return max(vals) if vals else 0.0
                    ctx = {
                        "n_known": len(krows),
                        "max_known_sp": max(fin_all) if fin_all else 0.0,
                        "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                        "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                        "top1_known_sp": fin_all[0] if fin_all else 0.0,
                        "max_known_rk_v": _mx(0), "max_known_glacier_v2": _mx(1),
                        "max_known_flare_v1": _mx(2), "max_known_flare_v2": _mx(3),
                    }
                    fk_to_f = {}
                    for kr in krows:
                        fki = int(kr["formula_key"]) & 0xFFFFFFFFFFFFFFFF
                        if fki not in fk_to_f:
                            fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                    def_f = fk_to_f[int(krows[0]["formula_key"]) & 0xFFFFFFFFFFFFFFFF] if krows else (0.0, 1)
                    novels = []
                    for g in glist:
                        if filter_e180 and R51A._is_e180_parent_only(g, e180):
                            continue
                        ckey = str(g["key"])
                        sc = smap.get((mid, ckey))
                        if sc is None or not math.isfinite(sc["sp_neural"]):
                            continue
                        f_val, f_rnk = fk_to_f.get(int(g["formula_key"]) & 0xFFFFFFFFFFFFFFFF, def_f)
                        gc = dict(g)
                        gc.update(sc)
                        gc["formula"] = f_val
                        gc["formula_rank"] = f_rnk
                        gc["sp_plus_f"] = sc["sp_neural"] + f_val
                        gc["sp_minus_maxk"] = gc["sp_plus_f"] - ctx["max_known_sp"]
                        novels.append(gc)
                    return novels, LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1)

                novA_l, XA_l = _prep(rows_A, merged_live["mA"].get(mid, []), filter_e180=True)
                novB_l, XB_l = _prep(rows_B, merged_live["mB"].get(mid, []), filter_e180=True)
                yB_l = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_l], dtype=np.float64)

                novA_f, XA_f = _prep(rows_A, p40["mA"].get(mid, []), filter_e180=False)
                novB_f, XB_f = _prep(rows_B, p40["mB"].get(mid, []), filter_e180=False)
                yB_f = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_f], dtype=np.float64)

                # Collect any missing sims for #40a candidates
                q_list = q_specs.get(mid, [])
                pols = {qs["polarity"] for qs in q_list}
                hice = any(qs["polarity"] == "pos" and math.isfinite(qs["max_ce"]) and qs["max_ce"] >= 40.0 for qs in q_list)
                for novf in (novA_f, novB_f):
                    for g in novf:
                        ck, smi = str(g["key"]), str(g.get("smiles", "") or "")
                        if not smi:
                            continue
                        for pol in pols:
                            if (ck, pol, 35) not in sims:
                                needed_fb_sims[(ck, pol, 35)] = smi
                        if hice and (ck, "pos", 60) not in sims:
                            needed_fb_sims[(ck, "pos", 60)] = smi

                fold_s = mol_fold.get(mid, "")
                fold_i = int(fold_s) if fold_s in {"0", "1", "2", "3", "4"} else -1
                is_np = ds != "gnps_timstof_stress"
                live_items.append({"dataset": ds, "molecule_id": mid, "fold": fold_i, "is_np": is_np, "rows_A": rows_A, "rows_B": rows_B, "novA": novA_l, "novB": novB_l, "XA": XA_l, "XB": XB_l, "yB": yB_l, "tkeys": tkeys})
                fb_items.append({"dataset": ds, "molecule_id": mid, "fold": fold_i, "is_np": is_np, "rows_A": rows_A, "rows_B": rows_B, "novA": novA_f, "novB": novB_f, "XA": XA_f, "XB": XB_f, "yB": yB_f, "tkeys": tkeys})
        live_by_mode[mode] = live_items
        fb_by_mode_items[mode] = fb_items

    # Simulate missing #40a candidates on CPU (max 4 workers)
    if needed_fb_sims:
        _log(f"Simulating {len(needed_fb_sims):,} missing #40a (key, pol, E) entries on {MAX_WORKERS} CPU workers...")
        by_pe: dict[tuple[str, int], list[tuple[str, str]]] = {}
        for (k, p, e), smi in sorted(needed_fb_sims.items()):
            by_pe.setdefault((p, e), []).append((k, smi))
        tasks = []
        for (p, e), arr in sorted(by_pe.items()):
            csz = max(32, (len(arr) + MAX_WORKERS * 4 - 1) // (MAX_WORKERS * 4))
            for i in range(0, len(arr), csz):
                tasks.append((p, e, arr[i : i + csz]))
        with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=mp_worker_initializer) as ex:
            for part in ex.map(BSC._sim_worker_energy, tasks):
                for k, p, e, ml, il in part:
                    m = np.asarray(ml, dtype=np.float64)
                    w = np.sqrt(np.maximum(np.asarray(il, dtype=np.float64), 0.0))
                    nrm = float(np.linalg.norm(w))
                    if nrm > 0.0:
                        w = w / nrm
                    sims[(k, p, e)] = (m, w)

    # Attach duel6 features to both live and #40a items!
    _, live_duel6, _ = P56.compute_duel_features_for_items(st, live_by_mode, q_specs, sims, dd_map)
    _, fb_duel6, _ = P56.compute_duel_features_for_items(st, fb_by_mode_items, q_specs, sims, {})

    def _fit_frozen_oof(live_it, fb_it, schema: str):
        models = []
        pA_l = [np.zeros(len(it["novA"])) for it in live_it]
        pB_l = [np.zeros(len(it["novB"])) for it in live_it]
        pA_f = [np.zeros(len(it["novA"])) for it in fb_it]
        pB_f = [np.zeros(len(it["novB"])) for it in fb_it]
        for fold in FOLDS:
            tf = {f for f in FOLDS if f != fold}
            tr = [it for it in live_it if it["fold"] in tf and len(it["XB"]) > 0]
            X_tr = np.vstack([it["XB"] for it in tr])
            y_tr = np.concatenate([it["yB"] for it in tr])
            w_tr = np.concatenate([np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0) for it in tr])
            spec = LIR.LocalIsomerSpecialist(random_state=42 + fold, feature_schema=schema).fit(X_tr, y_tr, sample_weight=w_tr)
            models.append(spec)
            for i, (itl, itf) in enumerate(zip(live_it, fb_it)):
                if itl["fold"] != fold:
                    continue
                if len(itl["XA"]): pA_l[i] = spec.predict_proba(itl["XA"])
                if len(itl["XB"]): pB_l[i] = spec.predict_proba(itl["XB"])
                if len(itf["XA"]): pA_f[i] = spec.predict_proba(itf["XA"])
                if len(itf["XB"]): pB_f[i] = spec.predict_proba(itf["XB"])
        for i, (itl, itf) in enumerate(zip(live_it, fb_it)):
            if itl["fold"] != -1:
                continue
            if len(itl["XA"]): pA_l[i] = np.mean([m.predict_proba(itl["XA"]) for m in models], axis=0)
            if len(itl["XB"]): pB_l[i] = np.mean([m.predict_proba(itl["XB"]) for m in models], axis=0)
            if len(itf["XA"]): pA_f[i] = np.mean([m.predict_proba(itf["XA"]) for m in models], axis=0)
            if len(itf["XB"]): pB_f[i] = np.mean([m.predict_proba(itf["XB"]) for m in models], axis=0)
        return pA_l, pB_l, pA_f, pB_f

    fb_configs = {
        "fb_40a_p12_sp_m30": (lambda g: True, 0.12, -3.0),
        "fb_40a_p16_sp_m30": (lambda g: True, 0.16, -3.0),
        "fb_40a_p12_sp00": (lambda g: True, 0.12, 0.0),
        "fb_40a_p16_sp00": (lambda g: True, 0.16, 0.0),
    }

    report: dict[str, Any] = {
        "schema_version": "w10b_part2b_40a_duel_fb/v1",
        "score_info": score_info,
        "modes": {},
    }

    for mode in MODES:
        pA_l_v1, pB_l_v1, _, _ = _fit_frozen_oof(live_by_mode[mode], fb_by_mode_items[mode], LIR.FEATURE_SCHEMA_V1)
        pA_l_d6, pB_l_d6, pA_f_d6, pB_f_d6 = _fit_frozen_oof(live_duel6[mode], fb_duel6[mode], P56.SCHEMA_DUEL_6)

        base_hyg = E38.eval_variant(st, mode, live_by_mode[mode], fb_by_mode_items[mode], pA_l_v1, pB_l_v1, pA_f_d6, pB_f_d6, P1.REACH_V3_P12, None)
        base_d6 = E38.eval_variant(st, mode, live_duel6[mode], fb_duel6[mode], pA_l_d6, pB_l_d6, pA_f_d6, pB_f_d6, P1.REACH_V3_P12, None)

        vs_d6, vs_hyg = {}, {}
        for cname, (fn, pthr, spdiff) in fb_configs.items():
            ev = E38.eval_variant(st, mode, live_duel6[mode], fb_duel6[mode], pA_l_d6, pB_l_d6, pA_f_d6, pB_f_d6, P1.REACH_V3_P12, fn, pthr, spdiff)
            vs_d6[cname] = E38.paired_boot(ev, base_d6, masks)
            vs_hyg[cname] = E38.paired_boot(ev, base_hyg, masks)
            d1 = vs_d6[cname]["np_annotated"]
            d2 = vs_hyg[cname]["np_annotated"]
            _log(
                f"[#40a+duel6 {mode}] {cname:20s}: vs_duel6 np_ann Δ={d1['delta_net25']:+.6f} {d1['ci95']} "
                f"| vs_hyg np_ann Δ={d2['delta_net25']:+.6f} {d2['ci95']} | p1={d2['place_1_gen']}"
            )
        report["modes"][mode] = {"vs_duel6": vs_d6, "vs_reach_v3_p12_hygiene": vs_hyg}

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    out_p = RES_DIR / "part2b_40a_duel_fb_report.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Saved {out_p} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
