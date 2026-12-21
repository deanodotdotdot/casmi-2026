"""Wave 14 T36 Phase 2 End-to-End Evaluation (`boardsim_ac dev_2_3` + 5-Fold Cluster-Disjoint Nested OOF).

Strictly obeys `w14-t20-prm-2hop-gen-05dec` (never mixes T36 mined transforms into the shared
`LocalIsomerSpecialist` pool alongside active 1-hop live pools `n_live >= 2`). Evaluates 3
strictly isolated / below-live admission arms on top of the shipped `0.492` stack
(`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`):
  - Arm A (`isolated_nlive_lt2`): admit T36 ONLY when `n_live < 2` (`min_place=4`, `H_top1==0.0`).
  - Arm B (`below_live_tail`): run the exact shipped `0.492` stack unchanged, then insert up to
    `k_t36` top Stage-2 T36 candidates strictly BELOW all admitted live/known top-3 slots
    (`min_place >= 4`, NEVER displacing an admitted live candidate!) when
    `t36_sp_neural - max_known_sp >= tau_margin`.
  - Arm C (`weak_live_gated`): same strictly below-live insertion as Arm B, gated further to
    queries where `max_live_sp - max_known_sp < tau_live_weak` (weak 1-hop live pool).

Hard invariants:
  - Strictly `boardsim_ac --split dev_2_3` (`0` `sealed_1_3` reads, `0` CASMI reads).
  - Strict 5-fold cluster-disjoint nested OOF over `(arm, k_t36, min_place, tau_margin, tau_live_weak)`.
  - Reports both `DEFAULT_WEIGHTS` and `M6_JOINT_WEIGHTS`, cluster-grouped 95% CIs, per-stratum
    breakdown (`Class 1..3B`), `H_top1` verification, and `enveda_0_4 + timsbench` `dev_2_3`
    Cond-B Class 3B + Section 6.1 joint expected MRR.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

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
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import OUT

RES_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "w14_t36_mined_coconut_transforms"
BASE_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
M6_JOINT_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.339831,
    "Class2A_coconut": 0.180675,
    "Class2B_unannot": 0.114730,
    "Class3A_1hop": 0.220778,
    "Class3B_cluster": 0.143986,
}
DEFAULT_WEIGHTS: dict[str, float] = {k: v / 400.0 for k, v in BAC.STRATUM_QUOTAS_400.items()}
DATASETS: tuple[str, ...] = (
    "gnps_timstof_stress",
    "enveda_natural_products",
    "timsbench_plant_standards",
)


def _log(msg: str) -> None:
    print(f"[T36 Phase 2 Eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mrr_at_k(keys: Sequence[str], truth_keys: set[str], k: int = 25) -> float:
    for r, key in enumerate(keys[:k], start=1):
        if key in truth_keys:
            return 1.0 / float(r)
    return 0.0


def _weighted_mrr_from_obs(
    mrr_arr: np.ndarray,
    strata_arr: np.ndarray,
    weights: Mapping[str, float],
) -> np.ndarray:
    counts = {s: int(np.sum(strata_arr == s)) for s in BAC.STRATA}
    w_obs = np.zeros(len(mrr_arr), dtype=np.float64)
    for s in BAC.STRATA:
        if counts[s] > 0:
            w_obs[strata_arr == s] = float(weights[s]) / float(counts[s])
    return w_obs


def _cluster_weighted_paired_bootstrap(
    mrr_cand: np.ndarray,
    mrr_base: np.ndarray,
    strata_arr: np.ndarray,
    cluster_ids: Sequence[str],
    weights: Mapping[str, float],
    *,
    n_boot: int = 4000,
    seed: int = 20261206,
) -> dict[str, Any]:
    w = _weighted_mrr_from_obs(mrr_cand, strata_arr, weights)
    diff = mrr_cand - mrr_base
    mean_cand = float(np.sum(w * mrr_cand))
    mean_base = float(np.sum(w * mrr_base))
    point = float(np.sum(w * diff))

    cmap: dict[str, int] = {}
    cidx = np.empty(len(diff), dtype=np.int64)
    for i, cid in enumerate(cluster_ids):
        k = str(cid)
        if k not in cmap:
            cmap[k] = len(cmap)
        cidx[i] = cmap[k]
    n_c = len(cmap)
    w_c = np.bincount(cidx, weights=w, minlength=n_c).astype(np.float64)
    wd_c = np.bincount(cidx, weights=w * diff, minlength=n_c).astype(np.float64)

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        draw = rng.integers(0, n_c, size=n_c)
        denom = float(np.sum(w_c[draw]))
        boot[bi] = float(np.sum(wd_c[draw]) / denom) if denom > 0 else 0.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_base": round(mean_base, 6),
        "mean_cand": round(mean_cand, 6),
        "delta": round(point, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "n_obs": int(len(diff)),
        "n_clusters": int(n_c),
    }


def _load_t36_stage2_novels(
    ctx: BAC.BoardSimContext,
    scores_root: Path,
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, Any]]:
    """Load T36 `pairs_to_score.parquet` + 3 Stage-2 `scores.parquet` files and compute exact `sp_neural`."""
    pairs_pq = WORK_BUILD / "pairs_to_score.parquet"
    pairs_df = pq.read_table(pairs_pq).to_pandas()

    score_dfs: list[pd.DataFrame] = []
    files_meta: dict[str, Any] = {}
    for ds in DATASETS:
        sp = scores_root / f"scored_{ds}" / "scores.parquet"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing Stage-2 scored parquet: {sp}")
        sdf = pq.read_table(sp).to_pandas()
        sdf["dataset"] = ds
        score_dfs.append(sdf)
        rec_p = sp.with_name("scores.record.json")
        rec_cu = None
        elapsed_s = None
        if rec_p.is_file():
            rec_d = json.loads(rec_p.read_text(encoding="utf-8"))
            if isinstance(rec_d.get("colab"), dict):
                rec_cu = rec_d["colab"].get("spent_cu")
                elapsed_s = rec_d["colab"].get("elapsed_s")
            elif isinstance(rec_d.get("timing_s"), dict):
                elapsed_s = rec_d["timing_s"].get("total")
        files_meta[ds] = {
            "path": str(sp),
            "bytes": int(sp.stat().st_size),
            "sha256": _sha256(sp),
            "n_rows": int(len(sdf)),
            "n_nan_flare2": int(sdf["flare_v2_score"].isna().sum()),
            "n_nan_glacier2": int(sdf["glacier_v2_hybrid"].isna().sum()),
            "spent_cu": rec_cu,
            "elapsed_s": elapsed_s,
        }

    all_s2 = pd.concat(score_dfs, ignore_index=True)
    smap: dict[tuple[str, str, str], dict[str, float]] = {}
    for ds, grp in all_s2.groupby("dataset", sort=False):
        kn = ctx.known_by_ds[str(ds)]
        mol_to_idx = {str(m): i for i, m in enumerate(kn["mols"])}
        vmol = grp["molecule_id"].astype(str).map(mol_to_idx).to_numpy(dtype=np.int64)
        valid = vmol >= 0
        grp = grp.loc[valid].reset_index(drop=True)
        vmol = vmol[valid]

        rk_v = VNS._map_virtual_ranker_zscore(
            [
                grp["cos_A_ema"].to_numpy(np.float64),
                grp["cos_B_ema"].to_numpy(np.float64),
                grp["cos_sim67"].to_numpy(np.float64),
                grp["cos_final30B"].to_numpy(np.float64),
            ],
            vmol,
            kn["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vmol,
            rk_v,
            grp["glacier_v2_hybrid"].to_numpy(np.float64),
            grp["flare_v1_score"].to_numpy(np.float64),
            grp["flare_v2_score"].to_numpy(np.float64),
            grp["iceberg_hybrid"].to_numpy(np.float64),
            kn["cv2_cfg"],
            kn["comb_offsets"],
        )
        for i, (m, k) in enumerate(zip(grp["molecule_id"].astype(str), grp["key"].astype(str))):
            smap[(str(ds), m, k)] = {
                "sp_neural": float(sp_v[i]),
                "ranker_z": float(rk_v[i]),
                "glacier_v2": float(grp["glacier_v2_hybrid"].iat[i]),
                "flare_v1": float(grp["flare_v1_score"].iat[i]),
                "flare_v2": float(grp["flare_v2_score"].iat[i]),
                "iceberg_bf": float(grp["iceberg_hybrid"].iat[i]),
            }

    # Group ALL Stage-2 scored T36 candidates by (ds, mid); regime-specific parent exclusion
    # (exact Class 3A vs strict Tier 3B T >= 0.72 parent exclusion) is applied per observation below!
    novels_by_dm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    n_fin = 0
    n_nan = 0
    for r in pairs_df.itertuples(index=False):
        ds, mid, ck = str(r.dataset), str(r.molecule_id), str(r.key)
        sc = smap.get((ds, mid, ck)) or ctx.reach_stage2_smap.get((ds, mid, ck))
        if sc is None or not math.isfinite(sc["sp_neural"]):
            n_nan += 1
            continue
        n_fin += 1
        rec = {
            "molecule_id": mid,
            "key": ck,
            "smiles": str(r.smiles),
            "formula_key": int(r.formula_key) & 0xFFFFFFFFFFFFFFFF,
            "best_parent_key": str(r.best_parent_key),
            "parent_modcos": float(r.parent_modcos),
            "tx_type": str(r.tx_type),
            "parent_source": str(r.parent_source),
            "h1_bce": float(r.h1_bce),
            "regime_tag": str(r.regime) if hasattr(r, "regime") else "",
            **sc,
        }
        novels_by_dm[(ds, mid)].append(rec)

    for lst in novels_by_dm.values():
        lst.sort(key=lambda x: (-float(x["sp_neural"]), str(x["key"])))

    return dict(novels_by_dm), {
        "stage2_files": files_meta,
        "n_pairs_in_parquet": int(len(pairs_df)),
        "n_finite_scored": int(n_fin),
        "n_nonfinite_dropped": int(n_nan),
        "n_mols_with_t36": int(len(novels_by_dm)),
    }


def _apply_below_live_t36_policy(
    base_merged_keys: Sequence[str],
    base_is_generated: Sequence[bool],
    base_promoted: bool,
    n_live_surviving: int,
    max_live_sp: float,
    max_known_sp: float,
    t36_cands: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    k_t36: int,
    min_place: int,
    tau_margin: float,
    tau_live_weak: float,
    top_k: int = 25,
) -> list[str]:
    """Strictly below-live / isolated T36 admission (obeying w14-t20-prm-2hop-gen-05dec).

    - NEVER modifies promoted queries (Class 1 protection: H_top1 == 0.0000).
    - NEVER displaces any admitted live candidate or any known candidate above `min_place` (>= 4).
    - Arm A (`isolated_nlive_lt2`): fires ONLY when `n_live_surviving < 2`.
    - Arm B (`below_live_tail`): inserts up to `k_t36` T36 candidates with `sp_neural - max_known_sp >= tau_margin`
      strictly AFTER `max(min_place - 1, last_admitted_live_idx + 1)`!
    - Arm C (`weak_live_gated`): same as Arm B, gated to `(max_live_sp - max_known_sp) < tau_live_weak`.
    """
    keys = list(base_merged_keys[:top_k])
    if arm == "off" or base_promoted or k_t36 <= 0 or not t36_cands:
        return keys
    if arm == "isolated_nlive_lt2" and n_live_surviving >= 2:
        return keys
    if arm == "weak_live_gated" and n_live_surviving > 0 and (max_live_sp - max_known_sp) >= tau_live_weak:
        return keys

    existing = set(keys)
    admitted_t36: list[str] = []
    for c in t36_cands:
        ck = str(c["key"])
        if ck in existing:
            continue
        if (float(c["sp_neural"]) - max_known_sp) < tau_margin:
            continue
        admitted_t36.append(ck)
        existing.add(ck)
        if len(admitted_t36) >= int(k_t36):
            break
    if not admitted_t36:
        return keys

    last_live_pos = -1
    for idx_pos, is_g in enumerate(base_is_generated[:top_k]):
        if is_g:
            last_live_pos = idx_pos
    insert_at = max(int(min_place) - 1, last_live_pos + 1)
    if insert_at >= top_k:
        return keys
    out = keys[:insert_at] + admitted_t36 + keys[insert_at:]
    return out[:top_k]


def _capture_board_observations(
    ctx: BAC.BoardSimContext,
    boards: Sequence[pd.DataFrame],
    spec: BAC.ProfileSpec,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Run exact shipped `BAC.evaluate_board` across all boards while capturing per-observation
    `(merged_keys, is_generated, promoted, n_live, max_live_sp, max_known_sp)` with 0.0 diff parity."""
    orig_admit = LIR.admit_specialist_candidates
    captured_by_mid: dict[str, dict[str, Any]] = {}

    def _spy_admit(known_rows, novels, probs, policy, top_k=25):
        merged = orig_admit(known_rows, novels, probs, policy, top_k=top_k)
        if known_rows:
            mid = str(known_rows[0]["molecule_id"])
            # Ignore counterfactual false_promo_reach_kills calls (which only happen after main call)
            if mid not in captured_by_mid:
                k_sp = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r.get("sp_plus_f", float("nan"))))]
                l_sp = [float(g["sp_neural"]) for g in novels if math.isfinite(float(g.get("sp_neural", float("nan"))))]
                captured_by_mid[mid] = {
                    "merged_keys": [str(r["key"]) for r in merged],
                    "is_generated": [bool(r.get("is_generated", False)) for r in merged],
                    "n_live": len(novels),
                    "max_live_sp": max(l_sp) if l_sp else -1e9,
                    "max_known_sp": max(k_sp) if k_sp else 0.0,
                }
        return merged

    obs: list[dict[str, Any]] = []
    base_mrr_all: list[np.ndarray] = []
    try:
        LIR.admit_specialist_candidates = _spy_admit
        for bi, b_df in enumerate(boards):
            captured_by_mid.clear()
            res = BAC.evaluate_board(ctx, b_df, spec)
            base_mrr_all.append(res["mrr"])
            for i in range(len(b_df)):
                ds = str(b_df["dataset"].iat[i])
                mid = str(b_df["molecule_id"].iat[i])
                st = str(res["strata"][i])
                cid = str(res["cluster_ids"][i])
                prom = bool(res["promoted"][i])
                tkeys = set(ctx.mol_info[(ds, mid)]["truth_keys"])
                cap = captured_by_mid.get(mid)
                if cap is None:
                    # No novels existed for this molecule; reconstruct top-25 known keys from ctx.mol_cands
                    df_m = ctx.mol_cands[(ds, mid)]
                    if st in ("Class3A_1hop", "Class3B_cluster"):
                        excl = set(tkeys)
                        df_m = df_m[~df_m["key"].astype(str).isin(excl)]
                    ord_k = np.argsort(-np.nan_to_num(df_m["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                    top_k_idx = ord_k[:25]
                    m_keys = [str(df_m["key"].iat[int(j)]) for j in top_k_idx]
                    k_sp = [float(df_m["sp_plus_f"].iat[int(j)]) for j in top_k_idx if "sp_plus_f" in df_m.columns and math.isfinite(float(df_m["sp_plus_f"].iat[int(j)]))]
                    cap = {
                        "merged_keys": m_keys,
                        "is_generated": [False] * len(m_keys),
                        "n_live": 0,
                        "max_live_sp": -1e9,
                        "max_known_sp": max(k_sp) if k_sp else 0.0,
                    }
                obs.append({
                    "board_idx": bi,
                    "dataset": ds,
                    "molecule_id": mid,
                    "stratum": st,
                    "cluster_id": cid,
                    "promoted": prom,
                    "truth_keys": tkeys,
                    "base_mrr": float(res["mrr"][i]),
                    **cap,
                })
    finally:
        LIR.admit_specialist_candidates = orig_admit

    return obs, np.concatenate(base_mrr_all) if base_mrr_all else np.zeros(0, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description="W14-T36 Phase 2 boardsim_ac dev_2_3 + 5-fold Nested OOF Evaluation")
    ap.add_argument("--scores-root", type=Path, default=WORK_BUILD / "phase2_stage2_scores")
    ap.add_argument("--n-boards", type=int, default=20)
    ap.add_argument("--board-size", type=int, default=400)
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    _log("Preparing BoardSimContext for split=dev_2_3 (0 sealed_1_3, 0 CASMI)...")
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    ctx = BAC.BoardSimContext(manifest_df, load_bdn=True, load_reach=True, log=_log)
    spec = BAC.profile_spec_from_json(BASE_PROFILE)
    dev_manifest = BAD.filter_manifest_by_split(manifest_df, split="dev_2_3")
    boards = BAC.sample_virtual_boards(dev_manifest, n_boards=int(args.n_boards), board_size=int(args.board_size), base_seed=BAC.BASE_SEED)

    t36_by_dm, load_meta = _load_t36_stage2_novels(ctx, args.scores_root)
    _log(
        f"Loaded {load_meta['n_finite_scored']} finite Stage-2 T36 pairs across {load_meta['n_mols_with_t36']} mols "
        f"(nonfinite={load_meta['n_nonfinite_dropped']})"
    )

    # Populate parent_smiles_map for all T36 parent keys so strict Tier 3B T >= 0.72 filtering is 100% exact
    missing_pks = sorted(
        {
            str(r["best_parent_key"])
            for rows in t36_by_dm.values()
            for r in rows
            if r.get("best_parent_key") and str(r["best_parent_key"]) not in ctx.parent_smiles_map
        }
    )
    if missing_pks:
        extra_smis = BAD.load_or_build_key_smiles_map(missing_pks, cache_dir=WORK_BUILD / "phase2_parent_smiles_cache")
        ctx.parent_smiles_map.update(extra_smis)

    # Precompute strict Class 3B congener parent exclusion set per unique (ds, mid) in dev_2_3
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    mgen_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache_3b: dict[str, Any] = {}

    def _get_fp(smi: str):
        if smi not in fp_cache_3b:
            m = Chem.MolFromSmiles(smi) if smi else None
            if m is not None:
                Chem.RemoveStereochemistry(m)
                fp_cache_3b[smi] = mgen_2048.GetFingerprint(m)
            else:
                fp_cache_3b[smi] = None
        return fp_cache_3b[smi]

    obs, base_mrr = _capture_board_observations(ctx, boards, spec)
    strata_arr = np.asarray([o["stratum"] for o in obs], dtype=object)
    cluster_ids = [o["cluster_id"] for o in obs]
    _log(f"Captured {len(obs)} board observations in {time.time() - t0:.1f}s")

    # Map each observation to its strictly parent-excluded T36 candidates (exact T >= 0.72 parent filter on Class 3B!)
    t36_filtered_cache: dict[tuple[str, str, bool], list[dict[str, Any]]] = {}
    t36_per_obs: list[list[dict[str, Any]]] = []
    for o in obs:
        ds, mid = o["dataset"], o["molecule_id"]
        is_3b = o["stratum"] == "Class3B_cluster"
        ckey = (ds, mid, is_3b)
        if ckey not in t36_filtered_cache:
            raw_cands = t36_by_dm.get((ds, mid), [])
            tkeys = o["truth_keys"]
            if not is_3b:
                # Class 3A / in-DB: exclude answer keys as parents
                filt = [c for c in raw_cands if str(c["best_parent_key"]) not in tkeys]
            else:
                # Strict Class 3B: exclude answer keys AND any parent with Morgan-2048 T >= 0.72 to truth!
                # (Candidates tagged Class3B_cluster already passed T < 0.72; verify Class3A_LAO rows too.)
                info = ctx.mol_info[(ds, mid)]
                tfp = _get_fp(str(info.get("primary_smiles") or ""))
                filt = []
                for c in raw_cands:
                    pk = str(c["best_parent_key"])
                    if pk in tkeys:
                        continue
                    if c.get("regime_tag") == "Class3B_cluster":
                        filt.append(c)
                        continue
                    psmi = ctx.parent_smiles_map.get(pk, "")
                    if not psmi:
                        # Fail-closed on Class 3B if parent SMILES unknown
                        continue
                    pfp = _get_fp(psmi)
                    if tfp is not None and pfp is not None:
                        if float(DataStructs.TanimotoSimilarity(tfp, pfp)) >= BAD.DEFAULT_TAU_CLUSTER:
                            continue
                    filt.append(c)
            t36_filtered_cache[ckey] = filt
        t36_per_obs.append(t36_filtered_cache[ckey])

    # Pre-specified T20-compliant policy grid (strictly isolated / below-live, min_place >= 4, H_top1 == 0.0)
    grid: list[dict[str, Any]] = [
        {"name": "t36_off", "arm": "off", "k_t36": 0, "min_place": 4, "tau_margin": 0.0, "tau_live_weak": 0.0},
    ]
    for k_t in (1, 2):
        for tau_m in (-1.0, 0.0, 0.5, 1.0):
            grid.append({"name": f"armA_nlive_lt2_k{k_t}_m{tau_m:+.1f}", "arm": "isolated_nlive_lt2", "k_t36": k_t, "min_place": 4, "tau_margin": tau_m, "tau_live_weak": 0.0})
    for k_t in (1, 2, 3):
        for mp in (4, 6):
            for tau_m in (-0.5, 0.0, 0.5, 1.0, 1.5):
                grid.append({"name": f"armB_below_live_k{k_t}_p{mp}_m{tau_m:+.1f}", "arm": "below_live_tail", "k_t36": k_t, "min_place": mp, "tau_margin": tau_m, "tau_live_weak": 0.0})
    for k_t in (1, 2):
        for tau_w in (-0.5, 0.0, 0.5):
            for tau_m in (0.0, 0.5, 1.0):
                grid.append({"name": f"armC_weak_live_k{k_t}_w{tau_w:+.1f}_m{tau_m:+.1f}", "arm": "weak_live_gated", "k_t36": k_t, "min_place": 4, "tau_margin": tau_m, "tau_live_weak": tau_w})

    def _eval_cfg(cfg: Mapping[str, Any]) -> tuple[np.ndarray, int]:
        out_mrr = np.empty(len(obs), dtype=np.float64)
        h_top1 = 0
        for i, o in enumerate(obs):
            if cfg["arm"] == "off":
                out_mrr[i] = o["base_mrr"]
                continue
            new_keys = _apply_below_live_t36_policy(
                o["merged_keys"],
                o["is_generated"],
                o["promoted"],
                o["n_live"],
                o["max_live_sp"],
                o["max_known_sp"],
                t36_per_obs[i],
                arm=str(cfg["arm"]),
                k_t36=int(cfg["k_t36"]),
                min_place=int(cfg["min_place"]),
                tau_margin=float(cfg["tau_margin"]),
                tau_live_weak=float(cfg["tau_live_weak"]),
            )
            if o["merged_keys"] and new_keys and new_keys[0] != o["merged_keys"][0]:
                h_top1 += 1
            if new_keys == o["merged_keys"]:
                out_mrr[i] = o["base_mrr"]
            else:
                out_mrr[i] = _mrr_at_k(new_keys, o["truth_keys"], k=25)
        return out_mrr, h_top1

    mrr_by_cfg: dict[str, np.ndarray] = {}
    grid_results: list[dict[str, Any]] = []
    for cfg in grid:
        mrr_c, h1 = _eval_cfg(cfg)
        mrr_by_cfg[cfg["name"]] = mrr_c
        res_def = _cluster_weighted_paired_bootstrap(mrr_c, base_mrr, strata_arr, cluster_ids, DEFAULT_WEIGHTS, n_boot=2000)
        res_m6 = _cluster_weighted_paired_bootstrap(mrr_c, base_mrr, strata_arr, cluster_ids, M6_JOINT_WEIGHTS, n_boot=2000)
        per_st = {}
        for s in BAC.STRATA:
            msk = strata_arr == s
            per_st[s] = round(float(np.mean(mrr_c[msk] - base_mrr[msk])), 6) if msk.any() else 0.0
        n_imp = int(np.sum(mrr_c > base_mrr + 1e-12))
        n_harm = int(np.sum(mrr_c < base_mrr - 1e-12))
        grid_results.append({
            **cfg,
            "h_top1_changes": int(h1),
            "n_improved": n_imp,
            "n_harmed": n_harm,
            "default": res_def,
            "m6": res_m6,
            "per_stratum_delta": per_st,
        })

    # Strict 5-fold cluster-disjoint nested OOF over the grid (selecting best M6 delta on train clusters)
    uniq_clusters = sorted(set(cluster_ids))
    cl_to_fold = {c: (i % 5) for i, c in enumerate(uniq_clusters)}
    fold_arr = np.asarray([cl_to_fold[c] for c in cluster_ids], dtype=np.int64)
    oof_mrr = np.empty(len(obs), dtype=np.float64)
    oof_choices: list[dict[str, Any]] = []
    for f in range(5):
        tr_m = fold_arr != f
        va_m = fold_arr == f
        w_tr = _weighted_mrr_from_obs(base_mrr[tr_m], strata_arr[tr_m], M6_JOINT_WEIGHTS)
        best_name = "t36_off"
        best_val = 0.0
        for cfg in grid:
            diff_tr = mrr_by_cfg[cfg["name"]][tr_m] - base_mrr[tr_m]
            val = float(np.sum(w_tr * diff_tr))
            if val > best_val + 1e-9:
                best_val = val
                best_name = cfg["name"]
        oof_mrr[va_m] = mrr_by_cfg[best_name][va_m]
        oof_choices.append({"fold": f, "chosen_cfg": best_name, "train_m6_delta": round(best_val, 6)})

    oof_def = _cluster_weighted_paired_bootstrap(oof_mrr, base_mrr, strata_arr, cluster_ids, DEFAULT_WEIGHTS, n_boot=4000)
    oof_m6 = _cluster_weighted_paired_bootstrap(oof_mrr, base_mrr, strata_arr, cluster_ids, M6_JOINT_WEIGHTS, n_boot=4000)
    oof_per_st = {}
    for s in BAC.STRATA:
        msk = strata_arr == s
        oof_per_st[s] = round(float(np.mean(oof_mrr[msk] - base_mrr[msk])), 6) if msk.any() else 0.0

    # Enveda + TIMS Bench dev_2_3 subset breakdown inside Class 3B & Class 3A
    env_tb_mask = np.asarray([o["dataset"] in ("enveda_natural_products", "timsbench_plant_standards") for o in obs], dtype=bool)
    env_tb_c3b = env_tb_mask & (strata_arr == "Class3B_cluster")
    env_tb_c3a = env_tb_mask & (strata_arr == "Class3A_1hop")
    env_tb_c2a = env_tb_mask & (strata_arr == "Class2A_coconut")
    env_tb_c2b = env_tb_mask & (strata_arr == "Class2B_unannot")

    env_tb_summary = {
        "n_obs_c3b": int(env_tb_c3b.sum()),
        "oof_c3b_delta": round(float(np.mean(oof_mrr[env_tb_c3b] - base_mrr[env_tb_c3b])), 6) if env_tb_c3b.any() else 0.0,
        "oof_c3a_delta": round(float(np.mean(oof_mrr[env_tb_c3a] - base_mrr[env_tb_c3a])), 6) if env_tb_c3a.any() else 0.0,
        "oof_c2a_delta": round(float(np.mean(oof_mrr[env_tb_c2a] - base_mrr[env_tb_c2a])), 6) if env_tb_c2a.any() else 0.0,
        "oof_c2b_delta": round(float(np.mean(oof_mrr[env_tb_c2b] - base_mrr[env_tb_c2b])), 6) if env_tb_c2b.any() else 0.0,
    }

    # Sort grid results by M6 delta descending
    grid_sorted = sorted(grid_results, key=lambda r: -float(r["m6"]["delta"]))

    out_report = {
        "schema_version": "w14_t36_phase2_eval_dev23/v1",
        "base_profile": BASE_PROFILE,
        "split": "dev_2_3",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "graveyard_rule_obeyed": "w14-t20-prm-2hop-gen-05dec",
        "load_meta": load_meta,
        "nested_5fold_oof": {
            "choices": oof_choices,
            "default": oof_def,
            "m6": oof_m6,
            "per_stratum_delta": oof_per_st,
            "enveda_timsbench_dev23": env_tb_summary,
            "n_improved": int(np.sum(oof_mrr > base_mrr + 1e-12)),
            "n_harmed": int(np.sum(oof_mrr < base_mrr - 1e-12)),
        },
        "top_10_grid": grid_sorted[:10],
        "all_grid": grid_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_json = RES_DIR / "phase2_eval_dev_2_3.json"
    out_json.write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved Phase 2 evaluation -> {out_json}")
    _log(
        f"5-Fold Nested OOF: default={oof_def['delta']:+.6f} [{oof_def['ci95_lo']:+.6f}, {oof_def['ci95_hi']:+.6f}] | "
        f"M6={oof_m6['delta']:+.6f} [{oof_m6['ci95_lo']:+.6f}, {oof_m6['ci95_hi']:+.6f}] | "
        f"C3B={oof_per_st['Class3B_cluster']:+.6f} | C3A={oof_per_st['Class3A_1hop']:+.6f} | "
        f"Enveda+TIMS C3B={env_tb_summary['oof_c3b_delta']:+.6f}"
    )
    _log(f"Best fixed grid: {grid_sorted[0]['name']} | M6={grid_sorted[0]['m6']['delta']:+.6f} [{grid_sorted[0]['m6']['ci95_lo']:+.6f}, {grid_sorted[0]['m6']['ci95_hi']:+.6f}] | C3B={grid_sorted[0]['per_stratum_delta']['Class3B_cluster']:+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
