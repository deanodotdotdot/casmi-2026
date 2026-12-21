"""Idea #40a Phase 2 (0-CU CPU): Score net-new `#40a` (`strat_k3_mc38`, top-3/ΔF, modcos>=0.38)
candidates on `!promoted` `np_0_4` molecules (`<= 5,000` uncached pairs) via `colab_batch_score.py --mode local`
and evaluate strictly isolated fallback-only admission on top of `reach_v3` and `reach_v3_p12`
with 5-fold OOF + 10,000-bootstrap paired 95% CIs + official `judge.py lao` and `judge.py dirs`.

Strict 0-CU CPU run (<= 5 cores, nice -n 10, zero CASMI reads, strict hide_noref/hide_twins + del_map).
"""
from __future__ import annotations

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_idea40a_stratified_quota import find_grounded_parents_stratified

RES_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "track2_w8b_grounded_fb" / "idea40a_phase2"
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
N_BOOT = 10_000
BOOT_SEED = 2026
MAX_WORKERS = 5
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
SLICES = (
    "np_annotated",
    "np_0_4",
    "enveda_0_4",
    "timsbench",
    "np_cho",
    "dev_pubchem_only",
    "gnps_0_4",
    "dev_0_4",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _is_top2_promoted(df_m: pd.DataFrame) -> bool:
    if df_m is None or df_m.empty:
        return False
    top2 = df_m.head(2)
    if "promoted" in top2.columns and bool(top2["promoted"].astype(bool).any()):
        return True
    return False


def build_and_score_40a_pools() -> dict[str, Any]:
    """Generate stratified top-3/ΔF (modcos>=0.38) net-new pools for !promoted NP molecules,
    pre-rank to Top-K=6 by fast ens4 + modcos, and score uncached pairs on CPU via colab_batch_score."""
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    pool_dir = WORK_OUT / "pools"
    score_dir = WORK_OUT / "scores"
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
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)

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
            # Only generate for !promoted (in Cond A or Cond B) molecules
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

            # Condition A
            pA, _ = find_grounded_parents_stratified(
                mols, known["top_formulas"], flat_spec, ref, pidx,
                hidden=hidden, excluded_parent_keys_by_mol=None,
                max_parents_per_delta=3, min_modcos=0.38,
            )
            pA_filt = {m: pA[m] for m in unprom_A}
            vA_raw, _ = VNG.generate_grounded_virtual_candidates(
                pA_filt, idx, deleted_keys_by_mol=None, max_virtual_per_mol=128, processes=MAX_WORKERS,
            )

            # Condition B
            pB, _ = find_grounded_parents_stratified(
                mols, known["top_formulas"], flat_spec, ref, pidx,
                hidden=hidden, excluded_parent_keys_by_mol=del_map,
                max_parents_per_delta=3, min_modcos=0.38,
            )
            pB_filt = {m: pB[m] for m in unprom_B}
            vB_raw, _ = VNG.generate_grounded_virtual_candidates(
                pB_filt, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=128, processes=MAX_WORKERS,
            )

            # Net-new over live, pre-capped to top-32 by max_parent_modcos, then fast ens4 + modcos -> Top-K=6
            preA = {}
            preB = {}
            pairs_ens4 = []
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
            n_hits_B = sum(
                1 for m, rows in gdata["mB"].items()
                if any(str(r["key"]) in del_map[m] for r in rows)
                and not any(str(r["key"]) in del_map[m] for r in live_mB.get(m, []))
            )
            _log(f"[{ds} {mode}] built #40a K={TOP_K_FALLBACK} (!promoted): mA={len(gdata['mA'])} mols, mB={len(gdata['mB'])} mols, +disjoint_hits_B={n_hits_B}")

        df_cand = pd.DataFrame(
            [{"molecule_id": m, "key": k, "smiles": s} for (m, k), s in sorted(uncached_rows.items())]
        )
        cand_tables_by_ds[ds] = df_cand
        total_uncached += len(df_cand)
        _log(f"[{ds}] net-new uncached Stage-2 pairs to score on CPU: {len(df_cand):,}")

    _log(f"TOTAL net-new uncached Stage-2 pairs across all 3 NP datasets: {total_uncached:,}")
    if total_uncached > MAX_CPU_PAIRS_CAP:
        raise RuntimeError(f"Net-new pairs {total_uncached} > {MAX_CPU_PAIRS_CAP}; aborting CPU scoring.")

    # Score each dataset's uncached pairs via colab_batch_score.py --mode local
    for ds in NP_DATASETS:
        df_cand = cand_tables_by_ds[ds]
        ds_out = score_dir / ds
        sp_out = ds_out / "scores.parquet"
        if sp_out.is_file() or len(df_cand) == 0:
            _log(f"[{ds}] scores already cached or 0 pairs ({len(df_cand)})")
            continue
        ds_out.mkdir(parents=True, exist_ok=True)
        cand_p = ds_out / "candidates.parquet"
        pq.write_table(pa.Table.from_pandas(df_cand, preserve_index=False), cand_p)
        spectra_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        cmd = [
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
        ]
        _log(f"[{ds}] Scoring {len(df_cand):,} pairs on CPU via colab_batch_score.py --mode local...")
        subprocess.run(cmd, check=True, cwd=str(ROOT))

    return {"total_uncached_scored": int(total_uncached)}


def evaluate_40a_isolated_fallback(score_info: dict[str, Any]) -> None:
    """Evaluate #40a as strictly isolated fallback on top of reach_v3 and reach_v3_p12
    (5-fold frozen live OOF specialist + 10k bootstrap + official judge.py lao & dirs)."""
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)
    spec_w = J.preset_arrangement("wave_d_s4")
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    pool_dir = WORK_OUT / "pools"
    score_dir = WORK_OUT / "scores"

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
            df_n = pq.read_table(sp_new).to_pandas().rename(columns=RENAME)[STAGE2_COLS].copy()
            frames.append(df_n)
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
    if "gnps_0_4" not in masks:
        is_dev = molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}).to_numpy()
        masks["gnps_0_4"] = is_dev & (molecules["dataset"].astype(str).to_numpy() == "gnps_timstof_stress")

    st = {"molecules": molecules, "truth": truth, "base_dirs": base_dirs, "mol_fold": mol_fold, "per_ds": per_ds, "masks": masks, "base_rr": base_rr}

    # Import helper functions from eval_idea38_pickaxe_grounded
    import eval_idea38_pickaxe_grounded as E38

    POL_V3 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.16, prob_threshold_slot2=0.16,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
    )
    POL_P12 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
    )

    fb_configs = {
        "fb_40a_p12_sp_m30": (lambda g: True, 0.12, -3.0),
        "fb_40a_p16_sp_m30": (lambda g: True, 0.16, -3.0),
        "fb_40a_p20_sp_m10": (lambda g: True, 0.20, -1.0),
        "fb_40a_p12_sp00": (lambda g: True, 0.12, 0.0),
        "fb_40a_p16_sp00": (lambda g: True, 0.16, 0.0),
        "fb_40a_p12_mc45_sp_m30": (lambda g: float(g.get("parent_modcos", 0.0)) >= 0.45, 0.12, -3.0),
    }

    report: dict[str, Any] = {
        "idea": "#40a Stratified per-ΔF parent quota (top-3/ΔF, modcos>=0.38, K=6) isolated fallback Phase 2 (0-CU CPU)",
        "score_info": score_info,
        "modes": {},
    }

    best_cfg_for_judge = ("fb_40a_p12_sp_m30", lambda g: True, 0.12, -3.0)
    judge_dirs_root = WORK_OUT / "judge_dirs"

    for mode in MODES:
        live_items = []
        fb_items = []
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

                def _prep(krows, glist):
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

                novA_l, XA_l = _prep(rows_A, merged_live["mA"].get(mid, []))
                novB_l, XB_l = _prep(rows_B, merged_live["mB"].get(mid, []))
                yB_l = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_l], dtype=np.float64)

                novA_f, XA_f = _prep(rows_A, p40["mA"].get(mid, []))
                novB_f, XB_f = _prep(rows_B, p40["mB"].get(mid, []))
                yB_f = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_f], dtype=np.float64)

                fold_s = mol_fold.get(mid, "")
                fold_i = int(fold_s) if fold_s in {"0", "1", "2", "3", "4"} else -1
                is_np = ds != "gnps_timstof_stress"
                live_items.append({"dataset": ds, "molecule_id": mid, "fold": fold_i, "is_np": is_np, "rows_A": rows_A, "rows_B": rows_B, "novA": novA_l, "novB": novB_l, "XA": XA_l, "XB": XB_l, "yB": yB_l, "tkeys": tkeys})
                fb_items.append({"dataset": ds, "molecule_id": mid, "fold": fold_i, "is_np": is_np, "novA": novA_f, "novB": novB_f, "XA": XA_f, "XB": XB_f, "yB": yB_f, "tkeys": tkeys})

        # Stage-2 precision audit on np_0_4 folds 0-4
        s2_rows = []
        for it in fb_items:
            if not it["is_np"] or it["fold"] not in (0, 1, 2, 3, 4):
                continue
            for g, y in zip(it["novB"], it["yB"]):
                s2_rows.append({"dataset": it["dataset"], "is_hit": int(y > 0.5), "sp_minus_maxk": float(g["sp_minus_maxk"])})
        s2_df = pd.DataFrame(s2_rows)
        prec_s2 = {"n_cands": int(len(s2_df)), "n_hits": int(s2_df["is_hit"].sum()) if len(s2_df) else 0}
        for thr, tag in ((0.0, "gt00"), (0.5, "gt05"), (1.0, "gt10")):
            sub = s2_df[s2_df["sp_minus_maxk"] > thr] if len(s2_df) else s2_df
            h = int(sub["is_hit"].sum()) if len(sub) else 0
            d = int(len(sub) - h)
            prec_s2[tag] = {"hits": h, "decoys": d, "precision": round(h / len(sub), 4) if len(sub) else 0.0, "decoy_to_hit": round(d / h, 2) if h > 0 else None}
        _log(f"[#40a {mode}] Stage-2 precision (np_0_4): cands={prec_s2['n_cands']}, hits={prec_s2['n_hits']} | >maxk+0.5: {prec_s2['gt05']}")

        pA_l, pB_l, pA_f, pB_f = E38.fit_live_oof(live_items, fb_items)
        base_v3 = E38.eval_variant(st, mode, live_items, fb_items, pA_l, pB_l, pA_f, pB_f, POL_V3, None)
        base_p12 = E38.eval_variant(st, mode, live_items, fb_items, pA_l, pB_l, pA_f, pB_f, POL_P12, None)

        eval_v3 = {}
        eval_p12 = {}
        for cfg_name, (fn, pthr, spdiff) in fb_configs.items():
            c_v3 = E38.eval_variant(st, mode, live_items, fb_items, pA_l, pB_l, pA_f, pB_f, POL_V3, fn, pthr, spdiff)
            eval_v3[cfg_name] = E38.paired_boot(c_v3, base_v3, masks)
            c_p12 = E38.eval_variant(st, mode, live_items, fb_items, pA_l, pB_l, pA_f, pB_f, POL_P12, fn, pthr, spdiff)
            eval_p12[cfg_name] = E38.paired_boot(c_p12, base_p12, masks)
            d_np = eval_p12[cfg_name]["np_annotated"]
            d_ev = eval_p12[cfg_name]["enveda_0_4"]
            _log(
                f"  [#40a {mode} vs p12] {cfg_name:24s}: np_ann ΔNet25={d_np['delta_net25']:+.6f} {d_np['ci95']} "
                f"(b/w={d_np['better']}/{d_np['worse']}) | ev Δ={d_ev['delta_net25']:+.6f} | p1={d_np['place_1_gen']}"
            )

        report["modes"][mode] = {"stage2_precision": prec_s2, "vs_reach_v3": eval_v3, "vs_reach_v3_p12": eval_p12}

        # Write ranked dirs for best_cfg_for_judge and run judge.py lao
        bname, bfn, bpthr, bspdiff = best_cfg_for_judge
        for tag, fn_use in (("reach_v3_p12", None), (bname, bfn)):
            by_ds_A = {ds: [] for ds in DC.DEV_DATASETS}
            by_ds_B = {ds: [] for ds in DC.DEV_DATASETS}
            for itl, itf, al, bl, af, bf in zip(live_items, fb_items, pA_l, pB_l, pA_f, pB_f):
                if fn_use is None:
                    mA = LIR.admit_specialist_candidates(itl["rows_A"], itl["novA"], al, POL_P12, top_k=CUT)
                    mB = LIR.admit_specialist_candidates(itl["rows_B"], itl["novB"], bl, POL_P12, top_k=CUT)
                else:
                    mA = E38.admit_with_isolated_fallback(itl["rows_A"], itl["novA"], al, itf["novA"], af, POL_P12, fn_use, bpthr, bspdiff)
                    mB = E38.admit_with_isolated_fallback(itl["rows_B"], itl["novB"], bl, itf["novB"], bf, POL_P12, fn_use, bpthr, bspdiff)
                ds, mid = itl["dataset"], itl["molecule_id"]
                for r in mA:
                    by_ds_A[ds].append({"molecule_id": mid, "rank": int(r["rank"]), "key": str(r["key"]), "score": float(r.get("score", 0.0)), "is_generated": bool(r.get("is_generated", False))})
                for r in mB:
                    by_ds_B[ds].append({"molecule_id": mid, "rank": int(r["rank"]), "key": str(r["key"]), "score": float(r.get("score", 0.0)), "is_generated": bool(r.get("is_generated", False))})
            for ds in DC.DEV_DATASETS:
                mols_df, _ = per_ds[ds]["fb_by_mode"][mode]
                for cond, rlist in (("A", by_ds_A[ds]), ("B", by_ds_B[ds])):
                    d = judge_dirs_root / tag / mode / cond / ds
                    d.mkdir(parents=True, exist_ok=True)
                    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d / "molecules.parquet")
                    rk_df = pd.DataFrame(rlist) if rlist else pd.DataFrame(columns=["molecule_id", "rank", "key", "score", "is_generated"])
                    pq.write_table(pa.Table.from_pandas(rk_df, preserve_index=False), d / "ranked.parquet")

        subprocess.run([
            PYTHON, "-I", "pipeline/evaluation/judge.py", "lao",
            "--tier", "dev04", "--mode", mode,
            "--baseline-profile", "wave_d_s4_t1a",
            "--cond-a-dir", str(judge_dirs_root / bname / mode / "A"),
            "--cond-b-dir", str(judge_dirs_root / bname / mode / "B"),
            "--track", "track2",
            "--out-json", str(RES_DIR / f"judge_lao_idea40a_fb_{mode}_dev04.json"),
        ], check=True, cwd=str(ROOT))

    subprocess.run([
        PYTHON, "-I", "pipeline/evaluation/judge.py", "dirs",
        "--tier", "dev04",
        "--base-noref-dir", str(judge_dirs_root / "reach_v3_p12" / "noref" / "A"),
        "--noref-dir", str(judge_dirs_root / best_cfg_for_judge[0] / "noref" / "A"),
        "--base-twins-dir", str(judge_dirs_root / "reach_v3_p12" / "twins" / "A"),
        "--twins-dir", str(judge_dirs_root / best_cfg_for_judge[0] / "twins" / "A"),
        "--track", "track2",
        "--out-json", str(RES_DIR / "judge_dirs_idea40a_fb_vs_p12_condA_dev04.json"),
    ], check=True, cwd=str(ROOT))

    out_p = RES_DIR / "idea40a_phase2_report.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Wrote {out_p}")


def main() -> None:
    sinfo = build_and_score_40a_pools()
    evaluate_40a_isolated_fallback(sinfo)


if __name__ == "__main__":
    main()
