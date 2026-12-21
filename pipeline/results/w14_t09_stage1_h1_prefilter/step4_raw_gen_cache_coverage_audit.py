"""Step 4 (0-CU local CPU): Raw Stage-1 Generation + Pre-Filter Recall Lift + Stage-2 Score Cache Audit.

Generates raw 3-source Stage-1 pools (`vnp1` max 24, `vnp2` max 16, `regio_swap` max 120) on all 185
strict dev04 real timsTOF NP molecules (`enveda_0_4` 168 + `timsbench` 17, Condition B `noref`), then
runs `DRW.prefilter_wide_stage1` with:
  - Shipped `stage1_mode="flare_10_6_10"` (`vnp1_cap=10, vnp2_cap=6, regio_cap=10`)
  - Opt-in `stage1_mode="h1_flare_v2"` (`h1_alpha=0.45`, `vnp1_cap=10, vnp2_cap=6, regio_cap=10`)

Audits:
  1. True raw-to-Top-(10,6,10) Stage-1 recall lift (rescued vs dropped ground-truth answers).
  2. Exact count of newly promoted Stage-1 candidates (`h1_flare_v2` Top-K that missed shipped
     `flare_10_6_10` Top-K) that lack Stage-2 scores in `build/track2_reach_v2/score_cache/`.
  3. Live CPU timing of `h1_flare_v2` vs `flare_10_6_10` pre-filtering.

Strict invariants:
  - 0 CU local CPU only (`OMP_NUM_THREADS=1`, <= 4 MP workers, `nice -n 10`).
  - ZERO CASMI reads, ZERO `fold == "external_check"` rows, ZERO Colab GPU allocations.
"""
from __future__ import annotations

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
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT

WORK_DIR = OUT / "w14_t09_stage1_h1_prefilter"
RES_DIR = ROOT / "pipeline" / "results" / "w14_t09_stage1_h1_prefilter"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
LOCKED_ALPHA = 0.45
N_PROC = 4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_h1_logits() -> dict[tuple[str, str], np.ndarray]:
    z = np.load(WORK_DIR / "dev04_h1_logits.npz", allow_pickle=True)
    out: dict[tuple[str, str], np.ndarray] = {}
    for d, m, f, lg, ok in zip(z["datasets"], z["molecule_ids"], z["folds"], z["h1_logits"], z["has_enc"]):
        assert str(f) != "external_check"
        if bool(ok):
            out[(str(d), str(m))] = lg
    return out


def main() -> int:
    t_all = time.time()
    logits_by_ds_mol = _load_h1_logits()

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    target_ds = ("enveda_natural_products", "timsbench_plant_standards")
    BAD.assert_no_casmi(list(target_ds))

    truth = J._load_truth_keys(target_ds, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", target_ds, ("noref",))
    spec_w = J.preset_arrangement("wave_d_s4")

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    _log(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,})")

    cfg_ship = DRW.WideStage1Config(
        stage1_mode=DRW.STAGE1_MODE_FLARE_10_6_10,
        vnp1_cap=10,
        vnp2_cap=6,
        regio_cap=10,
        use_flare_v2=True,
    )
    cfg_h1 = DRW.WideStage1Config(
        stage1_mode=DRW.STAGE1_MODE_H1_FLARE_V2,
        h1_alpha=LOCKED_ALPHA,
        vnp1_cap=10,
        vnp2_cap=6,
        regio_cap=10,
        use_flare_v2=True,
    )

    per_ds: dict[str, Any] = {}
    tot_h1_pairs = 0
    tot_ship_pairs = 0
    tot_newly_promoted = 0
    tot_newly_promoted_unscored = 0
    tot_h1_all_unscored = 0
    tot_newly_promoted_unscored_truth = 0
    tot_rescued_truth = 0
    tot_dropped_truth = 0

    for ds in target_ds:
        label = "enveda_0_4" if ds == "enveda_natural_products" else "timsbench"
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        # Strictly exclude fold == "external_check"
        dev_mids_set = set(
            molecules[
                (molecules["dataset"].astype(str) == ds)
                & (molecules["is_dev04"] == True)  # noqa: E712
                & (molecules["fold"].astype(str) != "external_check")
            ]["molecule_id"].astype(str)
        )
        mols = [m for m in known["mols"] if str(m) in dev_mids_set]
        _log(f"[{label}] Running raw Stage-1 generation for {len(mols)} strict dev04 molecules (Cond B, noref)...")

        spectra_path = DC._spectra_parquet_for(ds)
        BAD.assert_no_casmi([spectra_path])
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)

        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels, base, col_ref)[ds_sub_idx] for col_ref in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        max_known_rk: dict[str, float] = {}
        for mi, mid in enumerate(known["mols"]):
            rows_m = known["order_m"][known["starts_m"][mi] : known["ends_m"][mi]]
            vals = rk_z_all[rows_m]
            fin = vals[np.isfinite(vals)]
            max_known_rk[mid] = float(np.max(fin)) if len(fin) else -1e9

        bdir = base_dirs[(ds, "noref")]
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {
            str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
            for mid, grp in rk_df.groupby("molecule_id", sort=False)
        }
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, mols, ref)
        del_map = {m: set(truth.get(m, set())) for m in mols}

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

        # Generate raw Stage-1 pools (Cond B)
        p1B, _ = VNG.find_grounded_parents(
            mols, known["top_formulas"], flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=cfg_ship.max_vnp1_parents, min_modcos=cfg_ship.min_gen_vnp1_modcos,
        )
        v1B_raw, _ = VNG.generate_grounded_virtual_candidates(
            p1B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg_ship.max_raw_vnp1_per_mol, processes=N_PROC,
        )
        p2B, _ = DRW.find_grounded_2step_parents(
            mols, known["top_formulas"], flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=cfg_ship.max_vnp2_parents, min_modcos=cfg_ship.min_gen_vnp2_modcos,
        )
        v2B_raw, _ = DRW.generate_raw_2step_candidates(
            p2B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg_ship.max_raw_vnp2_per_mol, processes=N_PROC,
        )
        vrB_raw, _ = DRW.generate_raw_regio_swap_candidates(
            seeds_B, idx, deleted_keys_by_mol=del_map,
            max_candidates_per_mol=cfg_ship.max_raw_regio_per_mol,
            paired_cap_per_seed=cfg_ship.paired_cap_per_seed,
            include_paired=cfg_ship.include_paired,
            processes=N_PROC,
        )

        # Separate COLD caches for apples-to-apples cold-cache timing (zero warm-cache reuse!)
        flare2_cache_ship: dict[tuple[str, str], float] = {}
        exact_key_cache_ship: dict[tuple[str, int], str | None] = {}
        ens4_cache_ship: dict[tuple[str, str], float] = {}

        flare2_cache_h1: dict[tuple[str, str], float] = {}
        exact_key_cache_h1: dict[tuple[str, int], str | None] = {}
        h1_cache: dict[tuple[str, str], float] = {}

        # 1. Shipped flare_10_6_10 (cold caches)
        mB_ship, st_ship = DRW.prefilter_wide_stage1(
            f"{label}/ship", mols, v1B_raw, v2B_raw, vrB_raw, spectra_path,
            known["rk_stats"], max_known_rk, idx, cfg_ship,
            deleted_keys_by_mol=del_map,
            ens4_cache=ens4_cache_ship, flare2_cache=flare2_cache_ship, exact_key_cache=exact_key_cache_ship,
            spec_rk=spec_rk, processes=N_PROC, log=_log,
        )

        # 2. Opt-in h1_flare_v2 (alpha=0.45, 0 extra spectrum forward passes, cold caches)
        lg_ds = {m: logits_by_ds_mol.get((ds, m)) for m in mols}
        mB_h1, st_h1 = DRW.prefilter_wide_stage1(
            f"{label}/h1_flare_v2", mols, v1B_raw, v2B_raw, vrB_raw, spectra_path,
            known["rk_stats"], max_known_rk, idx, cfg_h1,
            deleted_keys_by_mol=del_map,
            flare2_cache=flare2_cache_h1, h1_cache=h1_cache, exact_key_cache=exact_key_cache_h1,
            mean_fp_logits_by_mol=lg_ds,
            spec_rk=spec_rk, processes=N_PROC, log=_log,
        )

        # Resolve canonical competition keys for all raw candidates (so raw_hits uses exact same key space as ship/h1)
        raw_ek_cache: dict[tuple[str, int], str | None] = dict(exact_key_cache_ship)
        raw_ek_cache.update(exact_key_cache_h1)
        raw_miss_pairs = list(dict.fromkeys(
            (str(r["smiles"]), int(r["formula_key"]))
            for src_m in (v1B_raw, v2B_raw, vrB_raw)
            for m in mols
            for r in src_m.get(m, ())
            if (str(r["smiles"]), int(r["formula_key"])) not in raw_ek_cache
        ))
        if raw_miss_pairs:
            raw_ek_cache.update(RG.resolve_exact_keys(raw_miss_pairs, workers=N_PROC))

        # Audit recall & Stage-2 score cache coverage
        existing_s2_keys = DRW.load_existing_score_cache_keys(SCORE_CACHE, ds)

        ship_pairs: set[tuple[str, str]] = set()
        h1_pairs: set[tuple[str, str]] = set()
        raw_hits = 0
        ship_hits = 0
        h1_hits = 0
        rescued_mids: list[str] = []
        dropped_mids: list[str] = []

        for m in mols:
            tk = del_map[m]
            raw_keys = {
                ck
                for src_m in (v1B_raw, v2B_raw, vrB_raw)
                for r in src_m.get(m, ())
                for ck in (raw_ek_cache.get((str(r["smiles"]), int(r["formula_key"]))),)
                if ck
            }
            s_keys = {str(r["key"]) for r in mB_ship.get(m, ())}
            h_keys = {str(r["key"]) for r in mB_h1.get(m, ())}
            for k in s_keys:
                ship_pairs.add((m, k))
            for k in h_keys:
                h1_pairs.add((m, k))
            has_raw = bool(raw_keys & tk)
            has_s = bool(s_keys & tk)
            has_h = bool(h_keys & tk)
            if has_raw:
                raw_hits += 1
            if has_s:
                ship_hits += 1
            if has_h:
                h1_hits += 1
            if has_h and not has_s:
                rescued_mids.append(m)
            elif has_s and not has_h:
                dropped_mids.append(m)

        newly_promoted = h1_pairs - ship_pairs
        newly_promoted_unscored = newly_promoted - existing_s2_keys
        h1_all_unscored = h1_pairs - existing_s2_keys
        newly_promoted_unscored_truth = sum(1 for m, k in newly_promoted_unscored if k in del_map[m])
        ship_in_cache = len(ship_pairs & existing_s2_keys)
        h1_in_cache = len(h1_pairs & existing_s2_keys)

        tot_h1_pairs += len(h1_pairs)
        tot_ship_pairs += len(ship_pairs)
        tot_newly_promoted += len(newly_promoted)
        tot_newly_promoted_unscored += len(newly_promoted_unscored)
        tot_h1_all_unscored += len(h1_all_unscored)
        tot_newly_promoted_unscored_truth += newly_promoted_unscored_truth
        tot_rescued_truth += len(rescued_mids)
        tot_dropped_truth += len(dropped_mids)

        per_ds[label] = {
            "n_mols": len(mols),
            "raw_stage1_hits": raw_hits,
            "raw_stage1_recall": round(raw_hits / max(1, len(mols)), 4),
            "ship_flare_10_6_10_hits": ship_hits,
            "ship_flare_10_6_10_recall": round(ship_hits / max(1, len(mols)), 4),
            "h1_flare_v2_hits": h1_hits,
            "h1_flare_v2_recall": round(h1_hits / max(1, len(mols)), 4),
            "net_truth_rescues": len(rescued_mids) - len(dropped_mids),
            "rescued_truth_count": len(rescued_mids),
            "dropped_truth_count": len(dropped_mids),
            "ship_total_pairs": len(ship_pairs),
            "h1_total_pairs": len(h1_pairs),
            "ship_in_score_cache": ship_in_cache,
            "h1_in_score_cache": h1_in_cache,
            "newly_promoted_pairs": len(newly_promoted),
            "newly_promoted_unscored_pairs": len(newly_promoted_unscored),
            "h1_all_unscored_pairs": len(h1_all_unscored),
            "newly_promoted_unscored_truth_pairs": newly_promoted_unscored_truth,
            "ship_prefilter_stats": st_ship,
            "h1_prefilter_stats": st_h1,
        }
        _log(
            f"  [{label}] Raw hits={raw_hits}/{len(mols)} | ship={ship_hits} -> h1_flare_v2={h1_hits} "
            f"(+{len(rescued_mids)}/-{len(dropped_mids)} net {len(rescued_mids)-len(dropped_mids):+d}) | "
            f"newly_promoted={len(newly_promoted):,}, unscored_in_cache={len(newly_promoted_unscored):,} "
            f"(truth={newly_promoted_unscored_truth})"
        )

    # Estimate L4 Colab CU cost for optional delta scoring pass (~30k pairs/CU on L4 based on Track 2 history)
    est_l4_cu_env_tb = round(tot_newly_promoted_unscored / 30_000.0, 4)
    # Extrapolate to full dev04 (3370 / 185 = 18.2x)
    est_dev04_unscored = int(round(tot_newly_promoted_unscored * (3370.0 / 185.0)))
    est_l4_cu_dev04 = round(est_dev04_unscored / 30_000.0, 2)

    out = {
        "locked_alpha": LOCKED_ALPHA,
        "caps": {"vnp1_cap": 10, "vnp2_cap": 6, "regio_cap": 10},
        "casmi_files_read": 0,
        "external_check_rows": 0,
        "colab_cu_spent": 0.0,
        "per_dataset": per_ds,
        "enveda_plus_timsbench_totals": {
            "n_mols": 185,
            "ship_total_pairs": tot_ship_pairs,
            "h1_total_pairs": tot_h1_pairs,
            "newly_promoted_pairs": tot_newly_promoted,
            "newly_promoted_unscored_pairs": tot_newly_promoted_unscored,
            "h1_all_unscored_pairs": tot_h1_all_unscored,
            "newly_promoted_unscored_truth_pairs": tot_newly_promoted_unscored_truth,
            "rescued_truth_count": tot_rescued_truth,
            "dropped_truth_count": tot_dropped_truth,
            "net_truth_rescues": tot_rescued_truth - tot_dropped_truth,
            "est_l4_cu_env_tb_only": est_l4_cu_env_tb,
            "est_dev04_unscored_pairs_extrapolated": est_dev04_unscored,
            "est_l4_cu_full_dev04_extrapolated": est_l4_cu_dev04,
        },
        "elapsed_seconds": round(time.time() - t_all, 2),
    }
    out_path = RES_DIR / "raw_gen_cache_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} in {out['elapsed_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
