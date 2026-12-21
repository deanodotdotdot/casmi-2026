"""Step-3 full dev04 evaluation for widened `FLARE v2 + ens4` `deep_reach_wide` (`flare_10_6_10`, 0 CU, 0 CASMI).

1. Merges the 57,184 Colab-scored net-new pairs with the 11,884 reused cached pairs from
   `deep_reach`, cleanly mapping Colab column names (`glacier_v2_hybrid -> glacier_v2`,
   `flare_v1_score -> flare_v1`, `flare_v2_score -> flare_v2`, `iceberg_hybrid -> iceberg_bf`)
   and asserting 69,068/69,068 complete scores with zero NaN/missing pairs.
2. Emits Cond A & Cond B `ranked_dirs` (live `wave_d_s4_t1a` `base_a`, `H_top1 == 0.0000`, `prior == 0.0`) for:
   - (a) Vanilla `deep_reach_wide` (`UnifiedAdmissionPolicy`, `kmax=2, min_place=4`)
   - (b) `deep_reach_wide` + 5-fold OOF monotone `LocalIsomerSpecialist` (`kmax=2, min_place=4`)
   - Plus an in-memory diagnostic ablation for `kmax=3` (`min_place=4`) and production specialist artifact.
3. Computes exact 10,000-resample paired molecule-level bootstrap CIs vs BOTH:
   - vanilla `deep_reach` (`+0.0189` `np_annotated` / `+0.0289` `enveda_0_4`)
   - narrow `exp-w2-local-isomer-reranker` (`+0.0220` `np_annotated` / `+0.0319` `enveda_0_4`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import OUT

RES_DIR = Path(__file__).resolve().parent
WIDE_BUILD = OUT / "track2_deep_reach_wide"
BOOT = 10_000
BOOT_SEED = 2026

STAGE2_COLS = [
    "molecule_id",
    "key",
    "smiles",
    "cos_A_ema",
    "cos_B_ema",
    "cos_sim67",
    "cos_final30B",
    "flare_v1",
    "flare_v2",
    "glacier_v2",
    "iceberg_bf",
]


def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    if rows:
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def _paired_boot_ci(diff_vec: np.ndarray, n_boot: int = BOOT, seed: int = BOOT_SEED) -> list[float]:
    n = len(diff_vec)
    if n == 0 or np.all(np.abs(diff_vec) <= 1e-15):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s : s + k] = diff_vec[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def _score_dir_all_ds(root_dir: Path, mode: str, truth: dict[str, set[str]]) -> pd.DataFrame:
    parts = []
    for ds in DC.DEV_DATASETS:
        d = root_dir / mode / ds
        if (d / "ranked.parquet").is_file():
            df = J.score_ranked_dir(d, truth)
            df = df.rename(columns={"place": f"place_{mode}", "rr": f"rr_{mode}"})
            parts.append(df)
    return pd.concat(parts, ignore_index=True)


def _admit_kmax3_diagnostic(
    known_rows: list[dict[str, Any]],
    novel_rows: list[dict[str, Any]],
    probs: np.ndarray,
    *,
    kmax: int = 3,
    min_place: int = 4,
    prob_threshold: float = 0.08,
    min_sp_minus_maxk: float = -3.0,
    sp_slot_margin: float = 1.0,
    regio_slot_margin: float = 2.0,
    top_k: int = 25,
) -> list[dict[str, Any]]:
    """Read-only diagnostic ablation for kmax=3 (min_place=4, protect_top_m=2, prior=0.0)."""
    if not known_rows:
        return []
    known_list = []
    known_sp = []
    for r in known_rows:
        rec = dict(r)
        rec["key"] = str(rec["key"])
        rec["is_generated"] = False
        rec["promoted"] = bool(rec.get("promoted", False))
        known_list.append(rec)
        known_sp.append(LIR.known_pure_sp_plus_f(rec))
    if not novel_rows:
        out = known_list[:top_k]
        for i, item in enumerate(out, 1):
            item["rank"] = i
        return out

    fin_all = [x for x in known_sp if math.isfinite(x)]
    max_known_sp = max(fin_all) if fin_all else 0.0
    known_keys = {r["key"] for r in known_list}
    seen_gk: set[str] = set()
    elig = []
    for g, p_val in zip(novel_rows, probs):
        gk = str(g["key"])
        if gk in known_keys or gk in seen_gk:
            continue
        sp_v = float(g.get("sp_plus_f", np.nan))
        pv = float(p_val)
        if not math.isfinite(sp_v) or not math.isfinite(pv):
            continue
        if fin_all and (sp_v - max_known_sp) < min_sp_minus_maxk:
            continue
        if pv < prob_threshold:
            continue
        seen_gk.add(gk)
        is_pure_rg = bool(g.get("has_regio", False)) and not (bool(g.get("has_vnp1", False)) or bool(g.get("has_vnp2", False)))
        margin = regio_slot_margin if is_pure_rg else sp_slot_margin
        rec_g = {
            "molecule_id": str(g.get("molecule_id", known_list[0].get("molecule_id", ""))),
            "key": gk,
            "smiles": str(g.get("smiles", "")),
            "formula_key": int(g.get("formula_key", 0)),
            "formula_rank": int(g.get("formula_rank", 1)),
            "score": sp_v,
            "prior": 0.0,
            "promoted": False,
            "is_generated": True,
            "source": "deep_reach_wide_kmax3_diag",
            "_sp_raw": sp_v,
            "_margin": margin,
        }
        elig.append((pv, sp_v, gk, rec_g))
    if not elig:
        out = known_list[:top_k]
        for i, item in enumerate(out, 1):
            item["rank"] = i
        return out
    elig.sort(key=lambda x: (-x[0], -x[1], x[2]))
    chosen = sorted([x[3] for x in elig[:kmax]], key=lambda d: (-d["_sp_raw"], d["key"]))
    min_idx = max(2, min_place - 1)
    head = known_list[:min_idx]
    rem = list(zip(known_list[min_idx:], known_sp[min_idx:]))
    k_prom = [r for r, _ in rem if r["promoted"]]
    rem_unp = [(r, sp_k) for r, sp_k in rem if not r["promoted"]]
    tail = []
    gi = ki = 0
    while gi < len(chosen) and ki < len(rem_unp):
        if float(chosen[gi]["_sp_raw"]) > float(rem_unp[ki][1]) + float(chosen[gi]["_margin"]):
            item_g = dict(chosen[gi])
            item_g.pop("_sp_raw", None)
            item_g.pop("_margin", None)
            tail.append(item_g)
            gi += 1
        else:
            tail.append(rem_unp[ki][0])
            ki += 1
    while ki < len(rem_unp):
        tail.append(rem_unp[ki][0])
        ki += 1
    while gi < len(chosen) and (len(head) + len(k_prom) + len(tail)) < top_k:
        item_g = dict(chosen[gi])
        item_g.pop("_sp_raw", None)
        item_g.pop("_margin", None)
        tail.append(item_g)
        gi += 1
    merged = (head + k_prom + tail)[:top_k]
    for i, item in enumerate(merged, 1):
        item["rank"] = i
    return merged


def merge_stage2_scores(wide_build: Path, deep_reach_dir: Path) -> dict[str, Any]:
    """Merge 57,184 Colab scores + 11,884 reused cached pairs and verify 69,068/69,068 complete."""
    colab_p = wide_build / "colab_combined_out" / "scores.parquet"
    colab_df = pq.read_table(colab_p).to_pandas()
    colab_df = colab_df.rename(columns={
        "glacier_v2_hybrid": "glacier_v2",
        "flare_v1_score": "flare_v1",
        "flare_v2_score": "flare_v2",
        "iceberg_hybrid": "iceberg_bf",
    })[STAGE2_COLS].copy()
    colab_df["molecule_id"] = colab_df["molecule_id"].astype(str)
    colab_df["key"] = colab_df["key"].astype(str)

    wide_cache = wide_build / "score_cache"
    dr_cache = deep_reach_dir / "score_cache"

    per_ds_stats: dict[str, Any] = {}
    tot_expected = 0
    tot_merged = 0

    for ds in DC.DEV_DATASETS:
        needed_pairs: set[tuple[str, str]] = set()
        for mode in ("noref", "twins"):
            gd = json.loads((wide_cache / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            for md in (gd["mA"], gd["mB"]):
                for mid, clist in md.items():
                    for r in clist:
                        needed_pairs.add((str(mid), str(r["key"])))
        needed_mids = {m for m, _ in needed_pairs}

        ex_df = pq.read_table(dr_cache / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
        ex_df["molecule_id"] = ex_df["molecule_id"].astype(str)
        ex_df["key"] = ex_df["key"].astype(str)
        cb_ds = colab_df[colab_df["molecule_id"].isin(needed_mids)].copy()

        merged = pd.concat([ex_df, cb_ds], ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="last")
        pair_tuples = list(zip(merged["molecule_id"], merged["key"]))
        merged = merged[[p in needed_pairs for p in pair_tuples]].reset_index(drop=True)

        missing = needed_pairs - set(zip(merged["molecule_id"], merged["key"]))
        assert len(missing) == 0, f"[{ds}] missing {len(missing)} pairs after merge!"
        assert len(merged) == len(needed_pairs), f"[{ds}] count mismatch {len(merged)} != {len(needed_pairs)}"

        # Verify zero NaN on core neural channels (glacier_v2 OR iceberg_bf finite on every row)
        for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
            n_bad = int((~np.isfinite(merged[col].to_numpy(np.float64))).sum())
            assert n_bad == 0, f"[{ds}] {n_bad} non-finite values in {col}"
        g_or_i = np.isfinite(merged["glacier_v2"].to_numpy(np.float64)) | np.isfinite(merged["iceberg_bf"].to_numpy(np.float64))
        assert bool(g_or_i.all()), f"[{ds}] {int((~g_or_i).sum())} rows missing BOTH glacier_v2 and iceberg_bf!"

        out_p = wide_cache / f"{ds}_stage2_scores.parquet"
        DC._atomic_write_parquet(out_p, merged)
        tot_expected += len(needed_pairs)
        tot_merged += len(merged)
        per_ds_stats[ds] = {
            "expected": len(needed_pairs),
            "merged": len(merged),
            "from_colab": int(len(cb_ds)),
            "from_existing": int(len(merged) - len(cb_ds)),
            "glacier_finite": int(np.isfinite(merged["glacier_v2"].to_numpy(np.float64)).sum()),
            "iceberg_finite": int(np.isfinite(merged["iceberg_bf"].to_numpy(np.float64)).sum()),
        }
        print(f"  [{ds}] merged {len(merged):,}/{len(needed_pairs):,} scores (colab={len(cb_ds):,}, cached={len(merged)-len(cb_ds):,})", flush=True)

    assert tot_merged == 69_068 and tot_expected == 69_068, f"Expected 69,068 merged scores, got {tot_merged}/{tot_expected}"
    print(f"VERIFIED: {tot_merged:,}/{tot_expected:,} complete Stage-2 scores with ZERO missing/NaN!", flush=True)
    return {"total_merged": tot_merged, "per_dataset": per_ds_stats}


def _compute_paired_table(
    base_a_dir: Path,
    cand_dir: Path,
    ref_dir: Path,
    truth: dict[str, set[str]],
    molecules: pd.DataFrame,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    mids = molecules["molecule_id"].astype(str).tolist()
    out: dict[str, Any] = {"modes": {}}
    for mode in ("noref", "twins"):
        bA = _score_dir_all_ds(base_a_dir, mode, truth).set_index("molecule_id").reindex(mids)
        cA = _score_dir_all_ds(cand_dir / "cond_a", mode, truth).set_index("molecule_id").reindex(mids)
        cB = _score_dir_all_ds(cand_dir / "cond_b", mode, truth).set_index("molecule_id").reindex(mids)
        rA = _score_dir_all_ds(ref_dir / "cond_a", mode, truth).set_index("molecule_id").reindex(mids)
        rB = _score_dir_all_ds(ref_dir / "cond_b", mode, truth).set_index("molecule_id").reindex(mids)

        rr_bA = np.nan_to_num(bA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rr_cA = np.nan_to_num(cA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rr_cB = np.nan_to_num(cB[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rr_rA = np.nan_to_num(rA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rr_rB = np.nan_to_num(rB[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        pl_cB = cB[f"place_{mode}"].to_numpy(np.float64)
        pl_rB = rB[f"place_{mode}"].to_numpy(np.float64)

        h_c = rr_cA - rr_bA
        h_r = rr_rA - rr_bA
        hit_c = (np.isfinite(pl_cB) & (pl_cB <= 25)).astype(np.float64)
        hit_r = (np.isfinite(pl_rB) & (pl_rB <= 25)).astype(np.float64)

        slice_res: dict[str, Any] = {}
        for sname in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "np_0_4", "np_cho", "np_light_le348", "np_heavy_gt348", "dev_0_4"):
            if sname not in masks:
                continue
            m = masks[sname]
            n = int(m.sum())
            if n == 0:
                continue
            d_net25 = (0.75 * h_c[m] + 0.25 * rr_cB[m]) - (0.75 * h_r[m] + 0.25 * rr_rB[m])
            d_net35 = (0.65 * h_c[m] + 0.35 * rr_cB[m]) - (0.65 * h_r[m] + 0.35 * rr_rB[m])
            d_g = rr_cB[m] - rr_rB[m]
            d_hit = hit_c[m] - hit_r[m]
            d_h = h_c[m] - h_r[m]
            slice_res[sname] = {
                "n": n,
                "delta_net25": round(float(d_net25.mean()), 4),
                "delta_net25_ci95": _paired_boot_ci(d_net25),
                "delta_net35": round(float(d_net35.mean()), 4),
                "delta_net35_ci95": _paired_boot_ci(d_net35),
                "delta_G_mrr25": round(float(d_g.mean()), 4),
                "delta_G_mrr25_ci95": _paired_boot_ci(d_g),
                "delta_G_hit25": round(float(d_hit.mean()), 4),
                "delta_G_hit25_ci95": _paired_boot_ci(d_hit),
                "delta_H_mrr25": round(float(d_h.mean()), 4),
                "delta_H_mrr25_ci95": _paired_boot_ci(d_h),
                "cand_net25": round(float((0.75 * h_c[m] + 0.25 * rr_cB[m]).mean()), 4),
                "ref_net25": round(float((0.75 * h_r[m] + 0.25 * rr_rB[m]).mean()), 4),
                "cand_hit25": round(float(hit_c[m].mean()), 4),
                "ref_hit25": round(float(hit_r[m].mean()), 4),
            }
        out["modes"][mode] = slice_res
    return out


WIDE_SPECIALIST_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2,
    protect_top_m=2,
    min_place=4,
    protect_library_hits=True,
    prob_threshold_slot1=0.12,
    prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.5,
)


def _run_oof_specialist_for_pool(
    score_cache_dir: Path,
    gen_suffix: str,
    base_a_dir: Path,
    out_root: Path,
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, Any],
    truth: dict[str, set[str]],
    *,
    policy: LIR.SpecialistAdmissionPolicy = LIR.DEFAULT_SPECIALIST_POLICY,
    emit_vanilla_dir: Path | None = None,
    emit_kmax3_diag_dir: Path | None = None,
    prod_model_dir: Path | None = None,
    prod_record_path: Path | None = None,
) -> dict[str, Any]:
    spec_w = J.preset_arrangement("wave_d_s4")
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))
    policy.validate()
    vanilla_pol = DRS.UnifiedAdmissionPolicy(kmax=2, protect_top_m=2, min_place=4)
    vanilla_pol.validate()

    ds_static: dict[str, dict[str, Any]] = {}
    for ds in DC.DEV_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = known["mols"]
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels, base, col_ref)[ds_sub_idx] for col_ref in spec_w["ranker_cols"]]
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

        score_df = pq.read_table(score_cache_dir / f"{ds}_stage2_scores.parquet").to_pandas()
        vm = score_df["molecule_id"].astype(str).map(mol_to_idx)
        valid_mask = vm.notna().to_numpy()
        score_df = score_df.loc[valid_mask].reset_index(drop=True)
        vm_arr = vm.loc[valid_mask].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [score_df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr,
            rk_v,
            score_df["glacier_v2"].to_numpy(np.float64),
            score_df["flare_v1"].to_numpy(np.float64),
            score_df["flare_v2"].to_numpy(np.float64),
            score_df["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        score_df["rk_v"] = rk_v
        score_df["sp_neural"] = sp_v
        smap = {
            (str(r.molecule_id), str(r.key)): {
                "sp_neural": float(r.sp_neural),
                "rk_v": float(r.rk_v),
                "cos_A_ema": float(r.cos_A_ema),
                "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67),
                "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(r.glacier_v2),
                "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2),
                "iceberg_bf": float(r.iceberg_bf),
            }
            for r in score_df.itertuples(index=False)
        }
        ds_static[ds] = {"known_ch_map": known_ch_map, "smap": smap}

    oof_diag: dict[str, Any] = {"policy": asdict(policy), "modes": {}}

    for mode in ("noref", "twins"):
        all_items: list[dict[str, Any]] = []
        mols_df_by_ds: dict[str, pd.DataFrame] = {}

        for ds in DC.DEV_DATASETS:
            known_ch_map = ds_static[ds]["known_ch_map"]
            smap = ds_static[ds]["smap"]
            gen_data = json.loads((score_cache_dir / f"{ds}_{mode}_{gen_suffix}.json").read_text(encoding="utf-8"))
            mA_map, mB_map = gen_data["mA"], gen_data["mB"]

            bdir = base_a_dir / mode / ds
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            mols_df_by_ds[ds] = mols_df
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }

            for mid in mols_df["molecule_id"].astype(str).tolist():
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
                    k_rk = [x[0] for x in k_ch]
                    k_gl = [x[1] for x in k_ch]
                    k_f1 = [x[2] for x in k_ch]
                    k_f2 = [x[3] for x in k_ch]
                    ctx = {
                        "max_known_sp": max(fin_all) if fin_all else 0.0,
                        "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                        "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                        "top1_known_sp": fin_all[0] if fin_all else 0.0,
                        "max_known_rk_v": float(np.nanmax(k_rk)) if np.any(np.isfinite(k_rk)) else 0.0,
                        "max_known_glacier_v2": float(np.nanmax(k_gl)) if np.any(np.isfinite(k_gl)) else 0.0,
                        "max_known_flare_v1": float(np.nanmax(k_f1)) if np.any(np.isfinite(k_f1)) else 0.0,
                        "max_known_flare_v2": float(np.nanmax(k_f2)) if np.any(np.isfinite(k_f2)) else 0.0,
                    }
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
                    return novels, LIR.extract_pool_features(novels, ctx)

                novA, XA = _prep(rows_A, mA_map.get(mid, []))
                novB, XB = _prep(rows_B, mB_map.get(mid, []))
                yB = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB], dtype=np.float64)
                fold_s = mol_fold.get(mid, "")
                fold_i = int(fold_s) if fold_s in {"0", "1", "2", "3", "4"} else -1
                all_items.append({
                    "dataset": ds,
                    "molecule_id": mid,
                    "fold": fold_i,
                    "is_np": ds != "gnps_timstof_stress",
                    "is_enveda": ds == "enveda_natural_products",
                    "rows_A": rows_A,
                    "rows_B": rows_B,
                    "novA": novA,
                    "novB": novB,
                    "XA": XA,
                    "XB": XB,
                    "yB": yB,
                })

        fold_models: list[LIR.LocalIsomerSpecialist] = []
        pA_list = [np.zeros(len(it["novA"]), dtype=np.float64) for it in all_items]
        pB_list = [np.zeros(len(it["novB"]), dtype=np.float64) for it in all_items]
        fold_stats: list[dict[str, Any]] = []

        for fold in range(5):
            X_tr = np.vstack([it["XB"] for it in all_items if it["fold"] in {0, 1, 2, 3, 4} and it["fold"] != fold and len(it["XB"]) > 0])
            y_tr = np.concatenate([it["yB"] for it in all_items if it["fold"] in {0, 1, 2, 3, 4} and it["fold"] != fold and len(it["XB"]) > 0])
            w_tr = np.concatenate([
                np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0, dtype=np.float64)
                for it in all_items if it["fold"] in {0, 1, 2, 3, 4} and it["fold"] != fold and len(it["XB"]) > 0
            ])
            spec = LIR.LocalIsomerSpecialist(random_state=42 + fold).fit(X_tr, y_tr, sample_weight=w_tr)
            fold_models.append(spec)

            ys_np, ps_np = [], []
            top1_np = top2_np = pos_np = 0
            top1_ev = top2_ev = pos_ev = 0
            for idx_it, it in enumerate(all_items):
                if it["fold"] != fold:
                    continue
                if len(it["XA"]) > 0:
                    pA_list[idx_it] = spec.predict_proba(it["XA"])
                if len(it["XB"]) > 0:
                    pb = spec.predict_proba(it["XB"])
                    pB_list[idx_it] = pb
                    if it["is_np"]:
                        ys_np.append(it["yB"])
                        ps_np.append(pb)
                        if it["yB"].sum() > 0:
                            pos_np += 1
                            order = np.argsort(-pb, kind="mergesort")
                            if it["yB"][order[0]] > 0.5:
                                top1_np += 1
                            if any(it["yB"][k] > 0.5 for k in order[:2]):
                                top2_np += 1
                            if it["is_enveda"]:
                                pos_ev += 1
                                if it["yB"][order[0]] > 0.5:
                                    top1_ev += 1
                                if any(it["yB"][k] > 0.5 for k in order[:2]):
                                    top2_ev += 1
            ya = np.concatenate(ys_np)
            pa = np.concatenate(ps_np)
            fold_stats.append({
                "fold": fold,
                "np_auroc": round(float(roc_auc_score(ya, pa)), 4),
                "np_ap": round(float(average_precision_score(ya, pa)), 4),
                "np_top1": top1_np,
                "np_top2": top2_np,
                "np_pos": pos_np,
                "np_top2_rate": round(top2_np / max(pos_np, 1), 4),
                "ev_top1": top1_ev,
                "ev_top2": top2_ev,
                "ev_pos": pos_ev,
                "logit_converged": bool(spec.logit_.converged_),
                "min_mono_weight": round(float(min(
                    spec.logit_.w_[j] for j, f in enumerate(LIR.SPECIALIST_FEATURES) if f in LIR.MONOTONE_POS_FEATURES
                )), 6),
            })

        for idx_it, it in enumerate(all_items):
            if it["fold"] != -1:
                continue
            if len(it["XA"]) > 0:
                pA_list[idx_it] = np.mean([m.predict_proba(it["XA"]) for m in fold_models], axis=0)
            if len(it["XB"]) > 0:
                pB_list[idx_it] = np.mean([m.predict_proba(it["XB"]) for m in fold_models], axis=0)

        oof_diag["modes"][mode] = {
            "folds": fold_stats,
            "mean_np_auroc": round(float(np.mean([f["np_auroc"] for f in fold_stats])), 4),
            "mean_np_ap": round(float(np.mean([f["np_ap"] for f in fold_stats])), 4),
            "total_np_top1": sum(f["np_top1"] for f in fold_stats),
            "total_np_top2": sum(f["np_top2"] for f in fold_stats),
            "total_np_pos": sum(f["np_pos"] for f in fold_stats),
            "total_ev_top1": sum(f["ev_top1"] for f in fold_stats),
            "total_ev_top2": sum(f["ev_top2"] for f in fold_stats),
            "total_ev_pos": sum(f["ev_pos"] for f in fold_stats),
        }

        rows_A_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        rows_B_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        van_A_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        van_B_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        k3_A_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        k3_B_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}

        for it, pA, pB in zip(all_items, pA_list, pB_list):
            ds = it["dataset"]
            rows_A_by_ds[ds].extend(LIR.admit_specialist_candidates(it["rows_A"], it["novA"], pA, policy, top_k=25))
            rows_B_by_ds[ds].extend(LIR.admit_specialist_candidates(it["rows_B"], it["novB"], pB, policy, top_k=25))
            if emit_vanilla_dir is not None:
                van_A_by_ds[ds].extend(DRS.admit_unified_candidates(it["rows_A"], it["novA"], vanilla_pol, top_k=25))
                van_B_by_ds[ds].extend(DRS.admit_unified_candidates(it["rows_B"], it["novB"], vanilla_pol, top_k=25))
            if emit_kmax3_diag_dir is not None:
                k3_A_by_ds[ds].extend(_admit_kmax3_diagnostic(it["rows_A"], it["novA"], pA, kmax=3, prob_threshold=policy.prob_threshold_slot1, regio_slot_margin=float(policy.regio_slot_margin or policy.sp_slot_margin)))
                k3_B_by_ds[ds].extend(_admit_kmax3_diagnostic(it["rows_B"], it["novB"], pB, kmax=3, prob_threshold=policy.prob_threshold_slot1, regio_slot_margin=float(policy.regio_slot_margin or policy.sp_slot_margin)))

        for ds in DC.DEV_DATASETS:
            _write_ranked_dir(out_root / "cond_a" / mode / ds, mols_df_by_ds[ds], rows_A_by_ds[ds])
            _write_ranked_dir(out_root / "cond_b" / mode / ds, mols_df_by_ds[ds], rows_B_by_ds[ds])
            if emit_vanilla_dir is not None:
                _write_ranked_dir(emit_vanilla_dir / "cond_a" / mode / ds, mols_df_by_ds[ds], van_A_by_ds[ds])
                _write_ranked_dir(emit_vanilla_dir / "cond_b" / mode / ds, mols_df_by_ds[ds], van_B_by_ds[ds])
            if emit_kmax3_diag_dir is not None:
                _write_ranked_dir(emit_kmax3_diag_dir / "cond_a" / mode / ds, mols_df_by_ds[ds], k3_A_by_ds[ds])
                _write_ranked_dir(emit_kmax3_diag_dir / "cond_b" / mode / ds, mols_df_by_ds[ds], k3_B_by_ds[ds])

        if mode == "noref" and prod_model_dir is not None:
            dev_items = [it for it in all_items if it["fold"] in {0, 1, 2, 3, 4} and len(it["XB"]) > 0]
            X_prod = np.vstack([it["XB"] for it in dev_items])
            y_prod = np.concatenate([it["yB"] for it in dev_items])
            w_prod = np.concatenate([
                np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0, dtype=np.float64)
                for it in dev_items
            ])
            prod_prov = {
                "train_folds": [0, 1, 2, 3, 4],
                "train_mode": "noref_mB_flare_10_6_10",
                "n_train_molecules": len(dev_items),
                "n_train_rows": int(len(y_prod)),
                "n_train_positives": int(y_prod.sum()),
                "np_sample_weight": 2.0,
                "gnps_sample_weight": 1.0,
                "casmi_reads": 0,
                "final_slice_t1_overlap": 0,
            }
            _, prod_rec = LIR.fit_production_specialist(
                X_prod,
                y_prod,
                sample_weight=w_prod,
                out_dir=prod_model_dir,
                policy=policy,
                provenance=prod_prov,
                random_state=42,
            )
            if prod_rec is not None and prod_record_path is not None:
                prod_record_path.parent.mkdir(parents=True, exist_ok=True)
                prod_record_path.write_text(json.dumps(prod_rec, indent=2) + "\n", encoding="utf-8")

    return oof_diag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge Colab scores & run full dev04 eval for deep_reach_wide.")
    ap.add_argument("--deep-reach-dir", type=Path, required=True)
    ap.add_argument("--wide-build-dir", type=Path, default=WIDE_BUILD)
    args = ap.parse_args(argv)

    t0 = time.time()
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)

    dr_dir = args.deep_reach_dir.expanduser().resolve()
    wb_dir = args.wide_build_dir.expanduser().resolve()
    base_a_dir = dr_dir / "base_a"
    vanilla_dr_dir = dr_dir / "unified"

    print("=== 1. Merging & Verifying 69,068 Stage-2 Scores ===", flush=True)
    merge_stats = merge_stage2_scores(wb_dir, dr_dir)

    print("=== 2. Loading dev04_cube & Running 5-fold OOF Specialist on Widened Pool ===", flush=True)
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)

    spec_wide_dir = wb_dir / "specialist_wide"
    van_wide_dir = wb_dir / "vanilla_wide"
    k3_diag_dir = wb_dir / "specialist_wide_kmax3_diag"
    ref_lir_dir = wb_dir / "ref_local_isomer_narrow"

    oof_wide = _run_oof_specialist_for_pool(
        wb_dir / "score_cache",
        "wide_gen_v1",
        base_a_dir,
        spec_wide_dir,
        molecules,
        base,
        channels,
        truth,
        policy=WIDE_SPECIALIST_POLICY,
        emit_vanilla_dir=van_wide_dir,
        emit_kmax3_diag_dir=k3_diag_dir,
        prod_model_dir=wb_dir / "production_specialist",
        prod_record_path=RES_DIR / "production_specialist.record.json",
    )
    print(
        f"Wide OOF (noref): NP AUROC={oof_wide['modes']['noref']['mean_np_auroc']} | "
        f"AP={oof_wide['modes']['noref']['mean_np_ap']} | "
        f"NP Top-2={oof_wide['modes']['noref']['total_np_top2']}/{oof_wide['modes']['noref']['total_np_pos']} | "
        f"Enveda Top-2={oof_wide['modes']['noref']['total_ev_top2']}/{oof_wide['modes']['noref']['total_ev_pos']}",
        flush=True,
    )

    print("=== 3. Reproducing Narrow LocalIsomerSpecialist OOF for Exact Paired Bootstrap ===", flush=True)
    _run_oof_specialist_for_pool(
        dr_dir / "score_cache",
        "gen_v1",
        base_a_dir,
        ref_lir_dir,
        molecules,
        base,
        channels,
        truth,
    )

    print("=== 4. Running 10,000-Resample Paired Bootstraps ===", flush=True)
    masks = J.build_slice_masks(molecules, tier="dev04")
    cho_mids = set(
        base.loc[base["formula"].astype(str).str.match(r"^C\d+H\d+O\d*$"), "molecule_id"].astype(str)
    ) if "formula" in base.columns else set()
    if cho_mids:
        masks["np_cho"] = masks["np_0_4"] & molecules["molecule_id"].astype(str).isin(cho_mids).to_numpy()

    paired_vs_dr = _compute_paired_table(base_a_dir, spec_wide_dir, vanilla_dr_dir, truth, molecules, masks)
    paired_vs_lir = _compute_paired_table(base_a_dir, spec_wide_dir, ref_lir_dir, truth, molecules, masks)
    paired_k3_vs_k2 = _compute_paired_table(base_a_dir, k3_diag_dir, spec_wide_dir, truth, molecules, masks)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    DC._atomic_write_json(RES_DIR / "merge_verification.json", merge_stats)
    DC._atomic_write_json(RES_DIR / "oof_diagnostics.json", oof_wide)
    DC._atomic_write_json(RES_DIR / "paired_vs_deep_reach.json", paired_vs_dr)
    DC._atomic_write_json(RES_DIR / "paired_vs_local_isomer_reranker.json", paired_vs_lir)
    DC._atomic_write_json(RES_DIR / "paired_kmax3_vs_kmax2_diag.json", paired_k3_vs_k2)

    for label, tab in (
        ("Specialist-Wide vs Vanilla deep_reach (noref)", paired_vs_dr["modes"]["noref"]),
        ("Specialist-Wide vs Narrow LocalIsomerSpecialist (noref)", paired_vs_lir["modes"]["noref"]),
        ("kmax=3 Diag vs kmax=2 Specialist-Wide (noref)", paired_k3_vs_k2["modes"]["noref"]),
    ):
        print(f"\n=== {label} ===", flush=True)
        for sname, r in tab.items():
            print(
                f"  {sname:17s} (n={r['n']:4d}) | "
                f"dNet25={r['delta_net25']:+.4f} {r['delta_net25_ci95']} ({r['ref_net25']:+.4f}->{r['cand_net25']:+.4f}) | "
                f"dHit25={r['delta_G_hit25']*100:+5.2f}pp ({r['ref_hit25']*100:.1f}%->{r['cand_hit25']*100:.1f}%) | "
                f"dH={r['delta_H_mrr25']:+.4f}",
                flush=True,
            )

    print(f"\nDone in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
