"""Experiments 1 & 2 (Local, Dev Folds 0-4 Only — STRICT CASMI LOCK):

Step 0: Parity check of Wave D + S4 (`S4`: fix3 formula LLR, loss_weight_floor=0,
        fragment_rules_v2, ranker zscore_mean, combiner_v2, e180 high_gate) on dev folds 0-4.
Exp 1:  Out-of-Index Detector comparing (A) Answer Present vs (B) Answer Deleted (Cause 1 proxy)
        vs (C) True Formula Deleted (Cause 2 proxy), in both `noref` and `nolib` modes,
        with both recomputed (primary, inference-faithful) and frozen (sensitivity) scoring.
Exp 2:  Chemical closeness of remaining Rank #1, best of Top 5, and best of Top 25 guesses
        under Condition (B) Answer Deleted (`noref` and `nolib`): exact formula match,
        stereo-stripped Morgan ECFP4 Tanimoto, Bemis-Murcko & generic carbon-skeleton scaffolds,
        positional/regioisomer rate, 1-step biochemical edit rate (+ isobaric neighbor check),
        rdFMCS heavy-atom edit proximity, and 10 concrete Enveda unseen examples.

Outputs written ONLY to /home/dean/mass-spec-exp-cause1-detector/build/cause1_local/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path("/home/dean/mass-spec-exp-cause1-detector")
sys.path.insert(0, str(WORKTREE_ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from clean.adducts import norm_adduct
from pipeline.formula import rules as frules
from pipeline.isomer_rank import (
    combiner,
    meta_reranker as MR,
    score,
    scorers,
    spectral_combiner_v2 as scv2,
    stage,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Paths (read-only inputs + isolated worktree output dir)
# ---------------------------------------------------------------------------
OUT_DIR = WORKTREE_ROOT / "build" / "cause1_local"
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
DEV_CANDS = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_candidates.parquet")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
FLARE_V1_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V2_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_ema.parquet")
ICEBERG_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1/dev_unseen_iceberg_contr_best.parquet")
FORENSIC_DIR = Path("/home/dean/mass-spec-exp-forensic-0cu/build/forensic_0cu")
COMBINER_V2_JSON = Path("/home/dean/mass-spec/pipeline/results/combiner_v2/combiner_v2.json")
EVAL_RUNS = INPUTS / "evaluation_runs"

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
DEV_FOLDS: frozenset[str] = frozenset({"0", "1", "2", "3", "4"})
ENS4_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
CUT = 25
CAUSE1_PREVALENCE = 0.38

# 1-step biochemical formula shifts in frules.ELEMENTS order: (C, H, N, O, P, S, F, Cl, Br, I)
BIOCHEM_SHIFTS: dict[str, tuple[int, ...]] = {
    "CH2": (1, 2, 0, 0, 0, 0, 0, 0, 0, 0),
    "O": (0, 0, 0, 1, 0, 0, 0, 0, 0, 0),
    "H2": (0, 2, 0, 0, 0, 0, 0, 0, 0, 0),
    "H2O": (0, 2, 0, 1, 0, 0, 0, 0, 0, 0),
    "CO": (1, 0, 0, 1, 0, 0, 0, 0, 0, 0),
    "C2H2O": (2, 2, 0, 1, 0, 0, 0, 0, 0, 0),
    "C6H10O5": (6, 10, 0, 5, 0, 0, 0, 0, 0, 0),
    "C6H8O6": (6, 8, 0, 6, 0, 0, 0, 0, 0, 0),
    "SO3": (0, 0, 0, 3, 0, 1, 0, 0, 0, 0),
    "HPO3": (0, 1, 0, 3, 1, 0, 0, 0, 0, 0),
    "NH": (0, 1, 1, 0, 0, 0, 0, 0, 0, 0),
    "CH2O": (1, 2, 0, 1, 0, 0, 0, 0, 0, 0),
}
BIOCHEM_SHIFT_SET: set[tuple[int, ...]] = set()
for _v in BIOCHEM_SHIFTS.values():
    BIOCHEM_SHIFT_SET.add(_v)
    BIOCHEM_SHIFT_SET.add(tuple(-x for x in _v))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"STRICT CASMI LOCK VIOLATED: {bad}")


# ---------------------------------------------------------------------------
# Loading cached tables (dev folds 0-4 only, read-only)
# ---------------------------------------------------------------------------
def load_all_packs() -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    assert_no_casmi(DEV_DATASETS)
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())

    sp = pq.read_table(DEV_SPECTRA, columns=["molecule_id", "adduct"]).to_pandas()
    ads_by = sp.groupby("molecule_id")["adduct"].agg(list).to_dict()
    meta["regime"] = [MR.classify_regime(ads_by.get(m, ())) for m in meta["molecule_id"].tolist()]

    dev_cands = pq.read_table(DEV_CANDS, columns=["molecule_id", "key", "orig_row", "smiles"]).to_pandas()
    rk4 = pq.read_table(FORENSIC_DIR / "ranker_4ckpt_dev.parquet").to_pandas()
    g2r = pq.read_table(FORENSIC_DIR / "glacier_v2_rich_dev.parquet").to_pandas()
    fv2 = pq.read_table(FORENSIC_DIR / "frag_v2_dev.parquet").to_pandas()
    f3 = pq.read_table(FORENSIC_DIR / "fix3_formula_llr_dev.parquet").to_pandas()
    fl1 = pq.read_table(FLARE_V1_SCORES, columns=["flare_score"]).to_pandas()
    fl2 = pq.read_table(FLARE_V2_SCORES, columns=["flare_score_fe"]).to_pandas()
    ice = pq.read_table(ICEBERG_SCORES, columns=["iceberg_hybrid"]).to_pandas()

    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    w_ship = combiner.resolve(ENS4_SET)
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    excl_keys = score.load_excluded_keys(FORENSIC_DIR / "e180_only_keys.npy")

    packs: dict[str, dict[str, Any]] = {}
    off = 0
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        n = len(df)
        sl = slice(off, off + n)
        c_sl = dev_cands.iloc[sl].reset_index(drop=True)
        assert df["molecule_id"].equals(c_sl["molecule_id"]), f"molecule_id mismatch in {ds}"
        assert df["key"].equals(c_sl["key"]), f"key mismatch in {ds}"
        assert df["orig_row"].equals(c_sl["orig_row"]), f"orig_row mismatch in {ds}"

        sub_meta = meta[meta["dataset"] == ds].copy().reset_index(drop=True)
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        n_mol = len(mols)

        # Compute exact e180 high_gate library arrays for noref and twins
        keys_pa = pa.array(df["key"].astype(str).tolist(), type=pa.string())
        key_index = ref.key_index(keys_pa)
        e180_mask = score.mask_excluded_keys(keys_pa, excl_keys)
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spec = stage.read_spectra(spec_p, mols)

        lib_data: dict[str, dict[str, np.ndarray]] = {}
        for hk in ("noref", "twins"):
            hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / f"hide_{hk}.parquet"
            hidden, _ = stage.read_hide(hide_p, mols, ref)
            l_hg, _, _, _ = stage.library_matches(
                ref,
                mol_arr,
                key_index,
                spec,
                hidden,
                log=lambda *a: None,
                metric="entropy",
                cross_adduct=True,
                min_matched_peaks=2,
                per_candidate_min_matched=np.where(e180_mask, 4, 2).astype(np.int64),
            )
            lib_data[hk] = {
                "hg_sim": l_hg,
                "hg_cut": np.where(e180_mask, 0.90, 0.70),
            }

        reg_map = dict(zip(sub_meta["molecule_id"], sub_meta["regime"]))
        fold_map = dict(zip(sub_meta["molecule_id"], sub_meta["fold"].astype(str)))

        fk = df["formula_key"].to_numpy(np.uint64)
        fk_counts = frules.unpack_keys(fk)
        fk_masses = frules.mass_of(fk_counts)

        packs[ds] = {
            "mols": mols,
            "mol_arr": mol_arr,
            "n_mol": n_mol,
            "in_shortlist": df["in_shortlist"].to_numpy(bool),
            "prior": df["prior"].to_numpy(np.float64),
            "fllr_f3": f3["fix3_formula_llr"].iloc[sl].to_numpy(np.float64),
            "fk": fk,
            "fk_counts": fk_counts,
            "fk_masses": fk_masses,
            "frank": df["formula_rank"].to_numpy(np.int64),
            "is_ans": df["is_answer"].to_numpy(bool),
            "smiles": c_sl["smiles"].to_numpy(dtype=object),
            "keys": df["key"].to_numpy(dtype=object),
            "cos_mean": rk4["cos_ens4_mean"].iloc[sl].to_numpy(np.float64),
            "cos_zmean": rk4["cos_ens4_zscore_mean"].iloc[sl].to_numpy(np.float64),
            "rk_parts": [
                rk4["cos_A_ema"].iloc[sl].to_numpy(np.float64),
                rk4["cos_B_ema"].iloc[sl].to_numpy(np.float64),
                rk4["cos_sim67"].iloc[sl].to_numpy(np.float64),
                rk4["cos_final30B"].iloc[sl].to_numpy(np.float64),
            ],
            "g2_hyb": g2r["g2_hybrid"].iloc[sl].to_numpy(np.float64),
            "f1": fl1["flare_score"].iloc[sl].to_numpy(np.float64),
            "f2": fl2["flare_score_fe"].iloc[sl].to_numpy(np.float64),
            "ic": ice["iceberg_hybrid"].iloc[sl].to_numpy(np.float64),
            "frag_v2": fv2["raw_frag_v2"].iloc[sl].to_numpy(np.float64),
            "loss_v2": fv2["raw_loss_v2"].iloc[sl].to_numpy(np.float64),
            "ana": df["raw_ana"].to_numpy(np.float64),
            "regimes": [reg_map[m] for m in mols],
            "mol_folds": np.array([fold_map[m] for m in mols], dtype=object),
            "lib": lib_data,
        }
        off += n
    assert off == len(dev_cands), f"total row mismatch {off} != {len(dev_cands)}"
    return meta, packs, cv2_cfg, w_ship


# ---------------------------------------------------------------------------
# Wave D + S4 scoring on arbitrary candidate row subset (recomputed OR frozen)
# ---------------------------------------------------------------------------
def compute_dense_formula_rank(mol_arr: np.ndarray, frank: np.ndarray, n_mol: int) -> np.ndarray:
    """Re-index formula_rank densely (1, 2, 3, ...) within each molecule among kept rows.

    Prevents Condition (C) (True Formula Deleted) from leaking a missing formula_rank==1 gap!
    Preserves exact relative formula order for tie-breaking.
    """
    out = np.zeros(len(mol_arr), dtype=np.int64)
    order = np.lexsort((frank, mol_arr))
    ms = mol_arr[order]
    fs = frank[order]
    if len(order) == 0:
        return out
    seg = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1]])
    ends = np.r_[seg[1:], len(order)]
    for a, b in zip(seg.tolist(), ends.tolist()):
        idxs = order[a:b]
        f_sub = fs[a:b]
        # Dense rank 1..k for sorted f_sub
        is_new = np.r_[True, f_sub[1:] != f_sub[:-1]]
        out[idxs] = np.cumsum(is_new)
    return out


def score_s4_subset(
    pk: dict[str, Any],
    cv2_cfg: dict[str, Any],
    w_ship: dict[str, Any],
    keep_mask: np.ndarray,
    *,
    recompute: bool = True,
    frozen_tot_full: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score kept candidate rows under Wave D + S4.

    When recompute=True (primary, matches real inference):
      - Recomputes per-molecule ranker `zscore_mean` across kept rows via
        `scorers.combine_checkpoint_cosines(..., mode="zscore_mean")`.
      - Recomputes `scv2.apply_combiner(...)` on kept shortlist rows.
    When recompute=False (sensitivity check):
      - Slices `frozen_tot_full[keep_mask]` directly without recomputing z-scores or combiner.
    """
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])

    idx_keep = np.flatnonzero(keep_mask)
    mol_k = pk["mol_arr"][idx_keep]
    n_mol = pk["n_mol"]
    in_sh_k = pk["in_shortlist"][idx_keep]
    short_k = np.flatnonzero(in_sh_k)
    frank_k = pk["frank"][idx_keep]
    dense_frank_k = compute_dense_formula_rank(mol_k, frank_k, n_mol)

    if recompute:
        parts_k = [p[idx_keep] for p in pk["rk_parts"]]
        rk_z = scorers.combine_checkpoint_cosines(parts_k, mol_k, mode="zscore_mean")
        prior_k = pk["prior"][idx_keep]
        fllr_k = pk["fllr_f3"][idx_keep]
        gl_k = pk["g2_hyb"][idx_keep]
        f1_k = pk["f1"][idx_keep]
        f2_k = pk["f2"][idx_keep]
        ic_k = pk["ic"][idx_keep]
        frag_k = pk["frag_v2"][idx_keep]
        loss_k = pk["loss_v2"][idx_keep]
        ana_k = pk["ana"][idx_keep]

        fla_k = f_w * frag_k + l_w * loss_k + an_w * ana_k
        base_anchor = b_w * np.nan_to_num(rk_z[short_k], nan=0.0) + np.where(
            np.isfinite(gl_k[short_k]), c_w * gl_k[short_k], 0.0
        )
        new_sp, _ = scv2.apply_combiner(
            cv2_cfg,
            mol_k,
            short_k,
            n_mol,
            {
                "ranker": rk_z[short_k],
                "glacier": gl_k[short_k],
                "flare_v1": f1_k[short_k],
                "flare_v2": f2_k[short_k],
                "iceberg": ic_k[short_k],
            },
            base_anchor,
            pk["regimes"],
        )
        sp_sl = fla_k[short_k] + new_sp
        tot_k = prior_k + a_w * fllr_k + b_w * np.nan_to_num(rk_z, nan=0.0)
        tot_k[short_k] = prior_k[short_k] + a_w * fllr_k[short_k] + sp_sl
    else:
        assert frozen_tot_full is not None
        tot_k = frozen_tot_full[idx_keep].copy()

    return {
        "idx_keep": idx_keep,
        "mol_k": mol_k,
        "in_sh_k": in_sh_k,
        "tot_k": tot_k,
        "frank_k": frank_k,
        "dense_frank_k": dense_frank_k,
    }


def rank_subset(
    pk: dict[str, Any],
    scored: dict[str, Any],
    *,
    lib_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Order kept rows by Wave D + S4 ranking rule (`nolib`, `noref`, or `twins`)."""
    idx_keep = scored["idx_keep"]
    if lib_mode == "nolib":
        lib_v = None
        cut_v: float | np.ndarray = 0.70
    else:
        ld = pk["lib"][lib_mode]
        lib_v = ld["hg_sim"][idx_keep]
        cut_v = ld["hg_cut"][idx_keep]
    perm, promoted = score.order(
        scored["mol_k"],
        np.nan_to_num(scored["tot_k"], nan=-1e9),
        scored["dense_frank_k"],
        lib_v,
        cut_v,
    )
    return perm, promoted, (np.full(len(idx_keep), np.nan) if lib_v is None else lib_v), (
        np.full(len(idx_keep), 0.70) if np.ndim(cut_v) == 0 else cut_v
    )


# ---------------------------------------------------------------------------
# Step 0: Parity Check
# ---------------------------------------------------------------------------
def run_step0_parity(
    meta: pd.DataFrame,
    packs: dict[str, dict[str, Any]],
    cv2_cfg: dict[str, Any],
    w_ship: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, dict[str, float]]]:
    log("=== STEP 0: Wave D + S4 Parity Check on Unseen Dev Folds 0-4 ===")
    tot_full_by_ds: dict[str, np.ndarray] = {}
    place_A_by_mode: dict[str, dict[str, float]] = {"nolib": {}, "noref": {}, "twins": {}}
    rr_A_by_mode: dict[str, dict[str, float]] = {"nolib": {}, "noref": {}, "twins": {}}

    for ds in DEV_DATASETS:
        pk = packs[ds]
        keep_all = np.ones(len(pk["mol_arr"]), dtype=bool)
        sc = score_s4_subset(pk, cv2_cfg, w_ship, keep_all, recompute=True)
        tot_full_by_ds[ds] = sc["tot_k"]

        # Verify bit-exact parity of recomputed zscore_mean vs cached cos_ens4_zscore_mean
        rk_re = scorers.combine_checkpoint_cosines(pk["rk_parts"], pk["mol_arr"], mode="zscore_mean")
        max_z_diff = float(np.nanmax(np.abs(rk_re - pk["cos_zmean"])))
        assert max_z_diff < 1e-12, f"{ds}: zscore_mean parity failed ({max_z_diff})"

        for mode in ("nolib", "noref", "twins"):
            perm, _, _, _ = rank_subset(pk, sc, lib_mode=mode)
            pm = sc["mol_k"][perm]
            starts = np.searchsorted(pm, np.arange(pk["n_mol"]))
            ends = np.r_[starts[1:], len(perm)]
            is_ans = pk["is_ans"]
            for mi, mid in enumerate(pk["mols"]):
                a, b = int(starts[mi]), int(ends[mi])
                pl = np.nan
                for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
                    if is_ans[r]:
                        pl = float(k_idx + 1)
                        break
                place_A_by_mode[mode][mid] = pl
                rr_A_by_mode[mode][mid] = 1.0 / pl if np.isfinite(pl) else 0.0

    is_dev04 = meta["fold"].astype(str).isin(DEV_FOLDS)
    is_np = meta["dataset"].isin(NP_DATASETS)
    slices = [
        ("np_folds_0_4", is_np & is_dev04),
        ("enveda_0_4", (meta["dataset"] == "enveda_natural_products") & is_dev04),
        ("timsbench", (meta["dataset"] == "timsbench_plant_standards") & is_dev04),
        ("public_np_0_4", (meta["dataset"] == "public_natural_products") & is_dev04),
        ("gnps_stress_0_4", (meta["dataset"] == "gnps_timstof_stress") & is_dev04),
    ]
    parity: dict[str, Any] = {}
    for mode in ("nolib", "noref", "twins"):
        s_rr = pd.Series(rr_A_by_mode[mode]).reindex(meta["molecule_id"]).fillna(0.0)
        s_pl = pd.Series(place_A_by_mode[mode]).reindex(meta["molecule_id"])
        parity[mode] = {}
        log(f"  Mode={mode}:")
        for sname, m in slices:
            mids = meta.loc[m, "molecule_id"].tolist()
            vals = s_rr.loc[mids].to_numpy(dtype=np.float64)
            pls = s_pl.loc[mids].to_numpy(dtype=np.float64)
            parity[mode][sname] = {
                "n": int(len(vals)),
                "mrr25": round(float(vals.mean()), 4),
                "top1": int((pls == 1).sum()),
                "top1_pct": round(float((pls == 1).mean() * 100.0), 2),
            }
            log(
                f"    {sname:16s} (n={len(vals):4d}): MRR@25={vals.mean():.4f} | "
                f"Top1={(pls == 1).sum():4d} ({(pls == 1).mean() * 100.0:5.1f}%)"
            )

    # Hard parity assertions against recorded ablate_stacked_dev.py values
    assert abs(parity["nolib"]["np_folds_0_4"]["mrr25"] - 0.7532) <= 0.0002
    assert abs(parity["noref"]["np_folds_0_4"]["mrr25"] - 0.6666) <= 0.0002
    assert abs(parity["noref"]["enveda_0_4"]["mrr25"] - 0.7916) <= 0.0002
    assert parity["noref"]["np_folds_0_4"]["top1"] == 549
    assert parity["noref"]["enveda_0_4"]["top1"] == 114
    log("  PARITY CHECK PASSED (exact match to ablate_stacked_dev.py recorded S4 numbers).")
    return parity, tot_full_by_ds, place_A_by_mode


# ---------------------------------------------------------------------------
# Feature extraction for Conditions (A), (B), (C)
# ---------------------------------------------------------------------------
def extract_condition_features(
    ds: str,
    pk: dict[str, Any],
    eligible_mol_indices: np.ndarray,
    true_mass_by_mol: dict[int, float],
    scored: dict[str, Any],
    perm: np.ndarray,
    promoted: np.ndarray,
    lib_v: np.ndarray,
    condition: str,
    lib_mode: str,
    place_A_map: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray]]:
    """Extract inference-time signals for every eligible molecule with >=1 kept row.

    Returns (rows_list, top25_orig_row_indices_by_mi).
    """
    idx_keep = scored["idx_keep"]
    mol_k = scored["mol_k"]
    in_sh_k = scored["in_sh_k"]
    tot_k = scored["tot_k"]
    dense_frank_k = scored["dense_frank_k"]

    pm = mol_k[perm]
    starts = np.searchsorted(pm, np.arange(pk["n_mol"]))
    ends = np.r_[starts[1:], len(perm)]

    g2_all = pk["g2_hyb"]
    f1_all = pk["f1"]
    f2_all = pk["f2"]
    rk_raw_all = pk["cos_mean"]
    frag_all = pk["frag_v2"]
    fllr_all = pk["fllr_f3"]
    mols = pk["mols"]
    mol_folds = pk["mol_folds"]

    rows: list[dict[str, Any]] = []
    top25_orig: dict[int, np.ndarray] = {}

    for mi in eligible_mol_indices.tolist():
        a, b = int(starts[mi]), int(ends[mi])
        if a >= b:
            continue
        p_mol = perm[a:b]  # positions in kept-array
        orig_rows = idx_keep[p_mol]  # positions in original pk arrays
        top25_orig[mi] = orig_rows[:25]

        r0_k = int(p_mol[0])
        r0_orig = int(orig_rows[0])
        tots = tot_k[p_mol]
        top1_score = float(tots[0])
        margin_1_2 = float(tots[0] - tots[1]) if len(tots) >= 2 else np.nan
        margin_1_5 = float(tots[0] - tots[4]) if len(tots) >= 5 else np.nan

        # Also non-library sorted combined score margin (relevant when rank-0 is library-promoted)
        sorted_tots = np.sort(tots)[::-1]
        max_score = float(sorted_tots[0])
        score_margin_1_2 = float(sorted_tots[0] - sorted_tots[1]) if len(sorted_tots) >= 2 else np.nan

        # Shortlist subset among kept rows of this molecule
        sh_mask_mol = in_sh_k[p_mol]
        n_sh = int(sh_mask_mol.sum())
        sh_orig = orig_rows[sh_mask_mol]

        if n_sh > 0:
            g_sh = g2_all[sh_orig]
            max_glacier = float(np.nanmax(g_sh)) if np.isfinite(g_sh).any() else np.nan
            f2_sh = f2_all[sh_orig]
            max_flare_v2 = float(np.nanmax(f2_sh)) if np.isfinite(f2_sh).any() else np.nan
            rk_sh = rk_raw_all[sh_orig]
            max_ranker_raw = float(np.nanmax(rk_sh)) if np.isfinite(rk_sh).any() else np.nan
        else:
            max_glacier = np.nan
            f2_all_m = f2_all[orig_rows]
            max_flare_v2 = float(np.nanmax(f2_all_m)) if np.isfinite(f2_all_m).any() else np.nan
            rk_all_m = rk_raw_all[orig_rows]
            max_ranker_raw = float(np.nanmax(rk_all_m)) if np.isfinite(rk_all_m).any() else np.nan

        top1_glacier = float(g2_all[r0_orig]) if np.isfinite(g2_all[r0_orig]) else np.nan
        top1_flare_v1 = float(f1_all[r0_orig]) if np.isfinite(f1_all[r0_orig]) else np.nan
        top1_flare_v2 = float(f2_all[r0_orig]) if np.isfinite(f2_all[r0_orig]) else np.nan
        top1_ranker_raw = float(rk_raw_all[r0_orig]) if np.isfinite(rk_raw_all[r0_orig]) else np.nan
        top1_frag_v2 = float(frag_all[r0_orig]) if bool(in_sh_k[r0_k]) else np.nan
        top1_formula_llr = float(fllr_all[r0_orig])
        top1_formula_rank = int(dense_frank_k[r0_k])
        top1_lib_promoted = bool(promoted[r0_k]) if lib_mode != "nolib" else False
        top1_lib_sim = float(lib_v[r0_k]) if (lib_mode != "nolib" and np.isfinite(lib_v[r0_k])) else np.nan

        mid = mols[mi]
        rows.append(
            {
                "dataset": ds,
                "molecule_id": mid,
                "mi": mi,
                "fold": str(mol_folds[mi]),
                "condition": condition,
                "lib_mode": lib_mode,
                "place_A": float(place_A_map.get(mid, np.nan)),
                "top1_in_shortlist": bool(in_sh_k[r0_k]),
                "n_candidates_total": int(len(p_mol)),
                "n_candidates_shortlist": n_sh,
                "neutral_mass": float(true_mass_by_mol[mi]),
                "top1_score": top1_score,
                "max_score": max_score,
                "margin_1_2": margin_1_2,
                "score_margin_1_2": score_margin_1_2,
                "margin_1_5": margin_1_5,
                "top1_glacier": top1_glacier,
                "max_glacier": max_glacier,
                "top1_flare_v1": top1_flare_v1,
                "top1_flare_v2": top1_flare_v2,
                "max_flare_v2": max_flare_v2,
                "top1_ranker_raw": top1_ranker_raw,
                "max_ranker_raw": max_ranker_raw,
                "top1_frag_v2": top1_frag_v2,
                "top1_formula_llr": top1_formula_llr,
                "top1_formula_rank": float(top1_formula_rank),
                "top1_lib_promoted": float(1.0 if top1_lib_promoted else 0.0),
                "top1_lib_sim": top1_lib_sim,
                "top1_lib_sim_filled": float(top1_lib_sim) if np.isfinite(top1_lib_sim) else 0.0,
            }
        )
    return rows, top25_orig


# ---------------------------------------------------------------------------
# Experiment 1 statistical utilities
# ---------------------------------------------------------------------------
def median_iqr(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    fin = a[np.isfinite(a)]
    if len(fin) == 0:
        return {"n_fin": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    q25, med, q75 = np.quantile(fin, [0.25, 0.50, 0.75])
    return {
        "n_fin": int(len(fin)),
        "median": round(float(med), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
    }


def _dedup_roc_min_fpr(fpr: np.ndarray, tpr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each unique TPR value, retain the minimum FPR (exact optimistic-free frontier)."""
    df_r = pd.DataFrame({"tpr": tpr, "fpr": fpr}).groupby("tpr", as_index=False)["fpr"].min()
    return df_r["fpr"].to_numpy(np.float64), df_r["tpr"].to_numpy(np.float64)


def binary_detector_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    prevalence: float = CAUSE1_PREVALENCE,
    mol_ids: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 20261130,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    m_ok = mol_ids[ok] if mol_ids is not None else None
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < 2 or n_neg < 2:
        return {"n_pos": n_pos, "n_neg": n_neg, "auroc": None}

    auroc = float(roc_auc_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    tpr_at_10fpr = float(np.interp(0.10, fpr, tpr))
    tpr_at_20fpr = float(np.interp(0.20, fpr, tpr))
    u_fpr, u_tpr = _dedup_roc_min_fpr(fpr, tpr)
    fpr_at_50rec = float(np.interp(0.50, u_tpr, u_fpr))
    fpr_at_75rec = float(np.interp(0.75, u_tpr, u_fpr))
    prec_50rec_38 = (prevalence * 0.50) / max(prevalence * 0.50 + (1.0 - prevalence) * fpr_at_50rec, 1e-12)

    # Molecule-clustered bootstrap 95% CI for AUROC
    ci95 = None
    if n_boot > 0 and m_ok is not None:
        uniq_m, inv = np.unique(m_ok, return_inverse=True)
        # Fast molecule-level resampling (works for both paired and unpaired strata)
        rng = np.random.default_rng(seed)
        # Group indices by molecule
        order = np.argsort(inv, kind="stable")
        inv_s = inv[order]
        seg = np.flatnonzero(np.r_[True, inv_s[1:] != inv_s[:-1]])
        ends = np.r_[seg[1:], len(order)]
        # Fast path if every molecule has exact same count (paired design: 2 rows/mol)
        counts = ends - seg
        if np.all(counts == 2):
            pos_s = np.empty(len(uniq_m), dtype=np.float64)
            neg_s = np.empty(len(uniq_m), dtype=np.float64)
            ok_pair = True
            for i, (a, b) in enumerate(zip(seg.tolist(), ends.tolist())):
                r1, r2 = order[a], order[a + 1]
                if y[r1] == 1 and y[r2] == 0:
                    pos_s[i], neg_s[i] = s[r1], s[r2]
                elif y[r1] == 0 and y[r2] == 1:
                    pos_s[i], neg_s[i] = s[r2], s[r1]
                else:
                    ok_pair = False
                    break
            if ok_pair:
                n_m = len(uniq_m)
                boots = np.empty(n_boot, dtype=np.float64)
                y_pair = np.r_[np.ones(n_m, dtype=np.int64), np.zeros(n_m, dtype=np.int64)]
                for bi in range(n_boot):
                    idx_b = rng.integers(0, n_m, size=n_m)
                    boots[bi] = roc_auc_score(y_pair, np.r_[pos_s[idx_b], neg_s[idx_b]])
                ci95 = [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)]
        if ci95 is None:
            groups = [order[a:b] for a, b in zip(seg.tolist(), ends.tolist())]
            n_m = len(uniq_m)
            boots_l = []
            for _ in range(n_boot):
                idx_b = rng.integers(0, n_m, size=n_m)
                sel = np.concatenate([groups[i] for i in idx_b])
                yb = y[sel]
                if yb.min() < yb.max():
                    boots_l.append(float(roc_auc_score(yb, s[sel])))
            if boots_l:
                ci95 = [round(float(np.quantile(boots_l, 0.025)), 4), round(float(np.quantile(boots_l, 0.975)), 4)]

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": round(auroc, 4),
        "auroc_ci95": ci95,
        "tpr_at_10fpr": round(tpr_at_10fpr, 4),
        "tpr_at_20fpr": round(tpr_at_20fpr, 4),
        "fpr_at_50rec": round(fpr_at_50rec, 4),
        "fpr_at_75rec": round(fpr_at_75rec, 4),
        "prec_at_50rec_prev38": round(float(prec_50rec_38), 4),
    }


def single_feature_table(
    df_ab: pd.DataFrame,
    pos_cond: str,
    neg_cond: str,
    feat_specs: list[tuple[str, int]],
    *,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Evaluate single-feature AUROC & operating points.

    `feat_specs` is [(col_name, sign_for_pos)], where sign=-1 means lower values indicate positive class.
    """
    y = (df_ab["condition"] == pos_cond).to_numpy(np.int64)
    mols = df_ab["molecule_id"].to_numpy()
    out: dict[str, Any] = {}
    for col, sgn in feat_specs:
        vals = df_ab[col].to_numpy(np.float64) * float(sgn)
        m = binary_detector_metrics(y, vals, mol_ids=mols, n_boot=n_boot)
        m["direction_for_pos"] = "lower" if sgn < 0 else "higher"
        out[col] = m
    return out


def cv_logreg_oof(
    df_pair: pd.DataFrame,
    pos_cond: str,
    feature_cols: list[str],
    *,
    c_reg: float = 1.0,
) -> tuple[np.ndarray, dict[str, float], list[Pipeline]]:
    """5-fold CV logistic regression grouped strictly by molecule `fold` (0..4)."""
    folds = df_pair["fold"].astype(str).to_numpy()
    y = (df_pair["condition"] == pos_cond).to_numpy(np.int64)
    X = df_pair[feature_cols].to_numpy(np.float64)
    oof = np.full(len(df_pair), np.nan, dtype=np.float64)
    coefs = []
    models: list[Pipeline] = []

    for f in ("0", "1", "2", "3", "4"):
        va = folds == f
        tr = ~va
        pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")),
            ]
        )
        pipe.fit(X[tr], y[tr])
        oof[va] = pipe.predict_proba(X[va])[:, 1]
        coefs.append(pipe.named_steps["lr"].coef_[0])
        models.append(pipe)
    mean_coef = np.mean(coefs, axis=0)
    coef_map = {col: round(float(w), 4) for col, w in zip(feature_cols, mean_coef)}
    return oof, coef_map, models


def solved_core_fp_analysis(
    df_pair: pd.DataFrame,
    oof_probs: np.ndarray,
    pos_cond: str,
    neg_cond: str,
) -> dict[str, Any]:
    """Compute false-positive rate among Place-1 solved Answer-Present molecules at 50% and 75% Cause-1 recall."""
    is_pos = (df_pair["condition"] == pos_cond).to_numpy(bool)
    is_neg = (df_pair["condition"] == neg_cond).to_numpy(bool)
    p_pos = oof_probs[is_pos]
    p_neg = oof_probs[is_neg]
    pl_neg = df_pair.loc[is_neg, "place_A"].to_numpy(np.float64)

    solved = pl_neg == 1.0
    unsolved = ~solved

    res: dict[str, Any] = {
        "n_pos": int(len(p_pos)),
        "n_neg": int(len(p_neg)),
        "n_neg_solved_place1": int(solved.sum()),
        "n_neg_unsolved_gt1": int(unsolved.sum()),
        "solved_place1_pct": round(float(solved.mean() * 100.0), 2) if len(p_neg) else None,
    }
    for target_rec in (0.50, 0.75):
        # Threshold such that P(score >= thresh | pos) ~= target_rec
        thresh = float(np.quantile(p_pos, 1.0 - target_rec))
        achieved_tpr = float((p_pos >= thresh).mean())
        overall_fpr = float((p_neg >= thresh).mean())
        solved_fpr = float((p_neg[solved] >= thresh).mean()) if solved.any() else None
        unsolved_fpr = float((p_neg[unsolved] >= thresh).mean()) if unsolved.any() else None
        prec38 = (CAUSE1_PREVALENCE * achieved_tpr) / max(
            CAUSE1_PREVALENCE * achieved_tpr + (1.0 - CAUSE1_PREVALENCE) * overall_fpr, 1e-12
        )
        tag = f"at_{int(target_rec * 100)}rec"
        res[tag] = {
            "threshold": round(thresh, 4),
            "achieved_tpr": round(achieved_tpr, 4),
            "overall_fpr": round(overall_fpr, 4),
            "solved_place1_fpr": round(solved_fpr, 4) if solved_fpr is not None else None,
            "unsolved_gt1_fpr": round(unsolved_fpr, 4) if unsolved_fpr is not None else None,
            "prec_prev38": round(float(prec38), 4),
        }
    return res


# ---------------------------------------------------------------------------
# Experiment 2: RDKit chemical closeness (stereo-stripped + parallel MCS)
# ---------------------------------------------------------------------------
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


def _chem_features_for_smiles(smi: str) -> dict[str, Any] | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    fp = _MORGAN_GEN.GetFingerprint(mol)
    n_heavy = int(mol.GetNumHeavyAtoms())
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    if scaf is not None and scaf.GetNumAtoms() > 0:
        Chem.RemoveStereochemistry(scaf)
        scaf_smi = Chem.MolToSmiles(scaf, isomericSmiles=False, canonical=True)
        try:
            g_scaf = MurckoScaffold.MakeScaffoldGeneric(scaf)
            gen_smi = Chem.MolToSmiles(g_scaf, isomericSmiles=False, canonical=True)
        except Exception:
            gen_smi = None
    else:
        scaf_smi = ""
        gen_smi = ""
    return {
        "fp": fp,
        "n_heavy": n_heavy,
        "scaf_smi": scaf_smi,
        "gen_smi": gen_smi,
    }


def _mcs_worker(pair: tuple[str, str]) -> tuple[str, str, int, int, int, bool]:
    """Compute rdFMCS heavy-atom overlap on stereo-stripped molecules with timeout=1s."""
    RDLogger.DisableLog("rdApp.*")
    s1, s2 = pair
    m1 = Chem.MolFromSmiles(s1)
    m2 = Chem.MolFromSmiles(s2)
    if m1 is None or m2 is None:
        return (s1, s2, -1, 0, 0, False)
    Chem.RemoveStereochemistry(m1)
    Chem.RemoveStereochemistry(m2)
    n1 = int(m1.GetNumHeavyAtoms())
    n2 = int(m2.GetNumHeavyAtoms())
    res = rdFMCS.FindMCS([m1, m2], timeout=1)
    return (s1, s2, int(res.numAtoms), n1, n2, bool(res.canceled))


def summarize_exp2_slice(df_m: pd.DataFrame) -> dict[str, Any]:
    n = len(df_m)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": int(n),
        "n_cyclic_true": int((~df_m["true_acyclic"]).sum()),
        "exact_formula_match_pct": {
            "top1": round(float(df_m["same_fk_top1"].mean() * 100.0), 2),
            "best_top5": round(float(df_m["same_fk_top5"].mean() * 100.0), 2),
            "best_top25": round(float(df_m["same_fk_top25"].mean() * 100.0), 2),
        },
        "tanimoto": {},
    }
    for k_lbl, col in [("top1", "tan_top1"), ("best_top5", "tan_top5"), ("best_top25", "tan_top25")]:
        v = df_m[col].dropna().to_numpy(np.float64)
        out["tanimoto"][k_lbl] = {
            "median": round(float(np.median(v)), 4),
            "q25": round(float(np.quantile(v, 0.25)), 4),
            "q75": round(float(np.quantile(v, 0.75)), 4),
            "mean": round(float(np.mean(v)), 4),
            "pct_ge_060": round(float((v >= 0.60).mean() * 100.0), 2),
            "pct_ge_070": round(float((v >= 0.70).mean() * 100.0), 2),
            "pct_ge_080": round(float((v >= 0.80).mean() * 100.0), 2),
            "pct_ge_090": round(float((v >= 0.90).mean() * 100.0), 2),
        }

    # Scaffolds: report BOTH all molecules and cyclic-only (excluding empty acyclic Murcko scaffolds)
    cyc = df_m[~df_m["true_acyclic"]]
    out["murcko_scaffold_match_pct"] = {
        "all_top1": round(float(df_m["scaf_match_top1"].mean() * 100.0), 2),
        "all_best_top5": round(float(df_m["scaf_match_top5"].mean() * 100.0), 2),
        "cyclic_only_top1": round(float(cyc["scaf_match_top1"].mean() * 100.0), 2) if len(cyc) else None,
        "cyclic_only_best_top5": round(float(cyc["scaf_match_top5"].mean() * 100.0), 2) if len(cyc) else None,
    }
    out["generic_scaffold_match_pct"] = {
        "all_top1": round(float(df_m["gen_match_top1"].mean() * 100.0), 2),
        "all_best_top5": round(float(df_m["gen_match_top5"].mean() * 100.0), 2),
        "cyclic_only_top1": round(float(cyc["gen_match_top1"].mean() * 100.0), 2) if len(cyc) else None,
        "cyclic_only_best_top5": round(float(cyc["gen_match_top5"].mean() * 100.0), 2) if len(cyc) else None,
    }
    out["regioisomer_rate_pct"] = {
        "same_fk_and_scaf_top1_all": round(float(df_m["regio_scaf_top1"].mean() * 100.0), 2),
        "same_fk_and_scaf_top5_all": round(float(df_m["regio_scaf_top5"].mean() * 100.0), 2),
        "same_fk_and_scaf_top5_cyclic": round(float(cyc["regio_scaf_top5"].mean() * 100.0), 2) if len(cyc) else None,
        "same_fk_and_tan75_top1": round(float(df_m["regio_tan75_top1"].mean() * 100.0), 2),
        "same_fk_and_tan75_top5": round(float(df_m["regio_tan75_top5"].mean() * 100.0), 2),
    }
    out["diff_formula_neighbors_top5"] = {
        "pct_mols_with_any_diff_fk_in_top5": round(float(df_m["has_diff_fk_top5"].mean() * 100.0), 2),
        "biochem_1step_and_tan60_pct": round(float(df_m["biochem_1step_tan60_top5"].mean() * 100.0), 2),
        "biochem_1step_any_tan_pct": round(float(df_m["biochem_1step_any_top5"].mean() * 100.0), 2),
        "isobaric_diff_fk_and_tan60_pct": round(float(df_m["diff_fk_tan60_top5"].mean() * 100.0), 2),
    }

    mcs_sub = df_m[df_m["mcs_diff_top5"].notna()]
    if len(mcs_sub) > 0:
        d1 = mcs_sub["mcs_diff_top1"].to_numpy(np.float64)
        d5 = mcs_sub["mcs_diff_top5"].to_numpy(np.float64)
        f1 = mcs_sub["mcs_frac_top1"].to_numpy(np.float64)
        f5 = mcs_sub["mcs_frac_top5"].to_numpy(np.float64)
        out["mcs_heavy_atom_proximity"] = {
            "n_evaluated": int(len(mcs_sub)),
            "timeout_pair_rate_pct": round(float(mcs_sub["mcs_timeout_frac_top5"].mean() * 100.0), 2),
            "top1_heavy_atom_diff_median": round(float(np.median(d1)), 2),
            "top1_heavy_atom_diff_iqr": [round(float(np.quantile(d1, 0.25)), 2), round(float(np.quantile(d1, 0.75)), 2)],
            "top1_dist_frac_median": round(float(np.median(f1)), 4),
            "best_top5_heavy_atom_diff_median": round(float(np.median(d5)), 2),
            "best_top5_heavy_atom_diff_iqr": [round(float(np.quantile(d5, 0.25)), 2), round(float(np.quantile(d5, 0.75)), 2)],
            "best_top5_heavy_atom_diff_le_2_pct": round(float((d5 <= 2).mean() * 100.0), 2),
            "best_top5_heavy_atom_diff_le_4_pct": round(float((d5 <= 4).mean() * 100.0), 2),
            "best_top5_heavy_atom_diff_le_6_pct": round(float((d5 <= 6).mean() * 100.0), 2),
            "best_top5_dist_frac_median": round(float(np.median(f5)), 4),
            "best_top5_dist_frac_mean": round(float(np.mean(f5)), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta, packs, cv2_cfg, w_ship = load_all_packs()
    parity, tot_full_by_ds, place_A_by_mode = run_step0_parity(meta, packs, cv2_cfg, w_ship)

    # Identify eligible unseen dev 0-4 molecules whose true answer IS in K=100 shortlist
    eligible_by_ds: dict[str, np.ndarray] = {}
    true_row_by_ds: dict[str, dict[int, int]] = {}
    true_fk_by_ds: dict[str, dict[int, int]] = {}
    true_mass_by_ds: dict[str, dict[int, float]] = {}
    counts_summary: dict[str, Any] = {}

    for ds in DEV_DATASETS:
        pk = packs[ds]
        mol_arr = pk["mol_arr"]
        is_ans = pk["is_ans"]
        in_sh = pk["in_shortlist"]
        fk = pk["fk"]
        fk_masses = pk["fk_masses"]
        mol_folds = pk["mol_folds"]

        elig = []
        tr_row: dict[int, int] = {}
        tr_fk: dict[int, int] = {}
        tr_mass: dict[int, float] = {}
        c_zero_all = 0
        c_zero_sh = 0
        b_zero_sh = 0
        b_lt5 = 0

        # Group row indices by molecule fast
        order = np.argsort(mol_arr, kind="stable")
        ms = mol_arr[order]
        seg = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1]])
        ends = np.r_[seg[1:], len(order)]
        rows_by_mi = {int(ms[a]): order[a:b] for a, b in zip(seg.tolist(), ends.tolist())}

        for mi in range(pk["n_mol"]):
            if str(mol_folds[mi]) not in DEV_FOLDS:
                continue
            r_m = rows_by_mi.get(mi)
            if r_m is None:
                continue
            ans_sh = r_m[is_ans[r_m] & in_sh[r_m]]
            if len(ans_sh) == 0:
                continue
            r_ans = int(ans_sh[0])
            elig.append(mi)
            tr_row[mi] = r_ans
            tfk = int(fk[r_ans])
            tr_fk[mi] = tfk
            tr_mass[mi] = float(fk_masses[r_ans])

            rem_b = r_m[~is_ans[r_m]]
            if len(rem_b) < 5:
                b_lt5 += 1
            if not in_sh[rem_b].any():
                b_zero_sh += 1
            rem_c = r_m[fk[r_m] != tfk]
            if len(rem_c) == 0:
                c_zero_all += 1
            if not in_sh[rem_c].any():
                c_zero_sh += 1

        eligible_by_ds[ds] = np.array(elig, dtype=np.int64)
        true_row_by_ds[ds] = tr_row
        true_fk_by_ds[ds] = tr_fk
        true_mass_by_ds[ds] = tr_mass
        counts_summary[ds] = {
            "n_eligible_ans_in_shortlist": int(len(elig)),
            "n_mass_lt500": int(sum(tr_mass[mi] < 500.0 for mi in elig)),
            "n_mass_ge500": int(sum(tr_mass[mi] >= 500.0 for mi in elig)),
            "B_zero_shortlist": int(b_zero_sh),
            "B_lt5_candidates": int(b_lt5),
            "C_zero_remaining_all": int(c_zero_all),
            "C_ge1_remaining_all": int(len(elig) - c_zero_all),
            "C_zero_remaining_shortlist": int(c_zero_sh),
            "C_ge1_remaining_shortlist": int(len(elig) - c_zero_sh),
        }

    counts_summary["np_folds_0_4"] = {
        k: sum(counts_summary[ds][k] for ds in NP_DATASETS)
        for k in counts_summary["enveda_natural_products"]
    }
    log("=== Eligible Molecules (Unseen Dev Folds 0-4, True Answer in K=100 Shortlist) ===")
    for k in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "np_folds_0_4", "gnps_timstof_stress"):
        c = counts_summary[k]
        log(
            f"  {k:26s}: N={c['n_eligible_ans_in_shortlist']:4d} (<500:{c['n_mass_lt500']:4d}, >=500:{c['n_mass_ge500']:3d}) | "
            f"C_zero_all={c['C_zero_remaining_all']:3d} (C_ge1_all={c['C_ge1_remaining_all']:4d}) | "
            f"C_zero_sh={c['C_zero_remaining_shortlist']:3d} (C_ge1_sh={c['C_ge1_remaining_shortlist']:4d})"
        )

    # -----------------------------------------------------------------------
    # Build Condition (A), (B), (C) scored rankings (primary=recomputed, plus frozen check)
    # -----------------------------------------------------------------------
    log("=== Building Conditions (A), (B), (C) under Wave D + S4 (recomputed + frozen sensitivity) ===")
    feat_rows_recomp: list[dict[str, Any]] = []
    feat_rows_frozen: list[dict[str, Any]] = []
    # For Exp 2: store Top-25 original row indices for Condition (B) recomputed (`noref` and `nolib`)
    b_top25_by_mode: dict[str, dict[str, dict[int, np.ndarray]]] = {"noref": {}, "nolib": {}}

    for ds in DEV_DATASETS:
        pk = packs[ds]
        elig = eligible_by_ds[ds]
        tr_fk = true_fk_by_ds[ds]
        tr_mass = true_mass_by_ds[ds]
        n_rows = len(pk["mol_arr"])

        mask_A = np.ones(n_rows, dtype=bool)
        mask_B = ~pk["is_ans"]
        # Mask C: drop all rows sharing true answer's formula_key for eligible molecules
        ans_fk_arr = np.full(pk["n_mol"], -1, dtype=np.int64)
        for mi, fk_val in tr_fk.items():
            ans_fk_arr[mi] = fk_val
        mol_true_fk = ans_fk_arr[pk["mol_arr"]]
        mask_C = (mol_true_fk < 0) | (pk["fk"].astype(np.int64) != mol_true_fk)

        for variant_name, recomp_flag, target_rows in [
            ("recomputed", True, feat_rows_recomp),
            ("frozen", False, feat_rows_frozen),
        ]:
            for cond, mask in [("A_present", mask_A), ("B_ans_deleted", mask_B), ("C_formula_deleted", mask_C)]:
                sc = score_s4_subset(
                    pk,
                    cv2_cfg,
                    w_ship,
                    mask,
                    recompute=recomp_flag,
                    frozen_tot_full=tot_full_by_ds[ds],
                )
                for lib_mode in ("noref", "nolib"):
                    perm, promoted, lib_v, _ = rank_subset(pk, sc, lib_mode=lib_mode)
                    rows_c, top25_c = extract_condition_features(
                        ds,
                        pk,
                        elig,
                        tr_mass,
                        sc,
                        perm,
                        promoted,
                        lib_v,
                        cond,
                        lib_mode,
                        place_A_by_mode[lib_mode],
                    )
                    target_rows.extend(rows_c)
                    if variant_name == "recomputed" and cond == "B_ans_deleted":
                        b_top25_by_mode[lib_mode][ds] = top25_c

    df_re = pd.DataFrame(feat_rows_recomp)
    df_fr = pd.DataFrame(feat_rows_frozen)
    df_re.to_parquet(OUT_DIR / "exp1_features_recomputed.parquet", index=False)
    df_fr.to_parquet(OUT_DIR / "exp1_features_frozen.parquet", index=False)
    log(f"  Extracted {len(df_re)} recomputed rows and {len(df_fr)} frozen rows.")

    # -----------------------------------------------------------------------
    # EXPERIMENT 1 ANALYSIS
    # -----------------------------------------------------------------------
    log("=== EXPERIMENT 1: Out-of-Index Detector Analysis ===")
    summary_features = [
        "top1_score",
        "margin_1_2",
        "margin_1_5",
        "top1_glacier",
        "max_glacier",
        "top1_flare_v1",
        "top1_flare_v2",
        "max_flare_v2",
        "top1_ranker_raw",
        "max_ranker_raw",
        "top1_frag_v2",
        "top1_formula_llr",
        "top1_formula_rank",
        "top1_lib_promoted",
        "top1_lib_sim",
        "n_candidates_shortlist",
        "neutral_mass",
    ]

    # Features used in classifiers (STRICTLY EXCLUDING n_candidates_shortlist to prevent 100-vs-99 leak!)
    clf_features_nolib = [
        "top1_score",
        "margin_1_2",
        "margin_1_5",
        "top1_glacier",
        "max_glacier",
        "top1_flare_v1",
        "top1_flare_v2",
        "max_flare_v2",
        "top1_ranker_raw",
        "max_ranker_raw",
        "top1_frag_v2",
        "top1_formula_llr",
        "top1_formula_rank",
        "neutral_mass",
    ]
    clf_features_noref = clf_features_nolib + ["top1_lib_promoted", "top1_lib_sim_filled"]

    # Direction signs for single-feature AUROC (pos = B deleted, or pos = C formula deleted)
    single_specs_nolib: list[tuple[str, int]] = [
        ("top1_score", -1),
        ("margin_1_2", -1),
        ("score_margin_1_2", -1),
        ("margin_1_5", -1),
        ("top1_glacier", -1),
        ("max_glacier", -1),
        ("top1_flare_v1", -1),
        ("top1_flare_v2", -1),
        ("max_flare_v2", -1),
        ("top1_ranker_raw", -1),
        ("max_ranker_raw", -1),
        ("top1_frag_v2", -1),
        ("top1_formula_llr", -1),
        ("top1_formula_rank", +1),
        ("neutral_mass", +1),
    ]
    single_specs_noref = single_specs_nolib + [("top1_lib_promoted", +1), ("top1_lib_sim_filled", +1)]

    exp1_out: dict[str, Any] = {
        "leakage_guards": {
            "n_candidates_shortlist_excluded_from_classifiers": True,
            "reason_shortlist_count": "Cached K=100 shortlist has 100 rows in (A) and 99 rows in (B); including it would leak cache truncation.",
            "dense_formula_rank_reindexed": True,
            "reason_dense_formula_rank": "Condition (C) deletes the true formula; re-indexing remaining formulas densely (1,2,3...) prevents a missing formula_rank==1 gap artifact.",
            "cv_grouping": "Strict 5-fold CV by molecule fold (0-4); both (A) and (B) (or B and C) copies of a molecule always stay in the same fold.",
        },
        "medians_iqr": {},
        "ab_detection": {},
        "ab_frozen_sensitivity": {},
        "bc_separation": {},
    }

    # 1. Summary medians / IQRs for NP04 (noref, nolib) and Enveda (noref, nolib)
    for ds_lbl, ds_filter in [
        ("np_folds_0_4", df_re["dataset"].isin(NP_DATASETS)),
        ("enveda_0_4", df_re["dataset"] == "enveda_natural_products"),
        ("gnps_stress_0_4", df_re["dataset"] == "gnps_timstof_stress"),
    ]:
        exp1_out["medians_iqr"][ds_lbl] = {}
        for lib_mode in ("noref", "nolib"):
            sub_m = df_re[ds_filter & (df_re["lib_mode"] == lib_mode)]
            c_dict: dict[str, Any] = {}
            for cond_lbl, c_mask in [
                ("A_present", sub_m["condition"] == "A_present"),
                ("B_ans_deleted", sub_m["condition"] == "B_ans_deleted"),
                ("C_formula_deleted_all", sub_m["condition"] == "C_formula_deleted"),
                (
                    "C_formula_deleted_glacier_scored",
                    (sub_m["condition"] == "C_formula_deleted") & (sub_m["n_candidates_shortlist"] >= 1),
                ),
            ]:
                sc_df = sub_m[c_mask]
                c_dict[cond_lbl] = {
                    "n_molecules": int(len(sc_df)),
                    "top1_lib_promoted_pct": round(float(sc_df["top1_lib_promoted"].mean() * 100.0), 2) if len(sc_df) else None,
                    "features": {f: median_iqr(sc_df[f].to_numpy(np.float64)) for f in summary_features},
                }
            exp1_out["medians_iqr"][ds_lbl][lib_mode] = c_dict

    # Store OOF probabilities for Enveda examples later
    env_oof_noref: dict[tuple[str, str], float] = {}

    # 2. A vs B Detection (recomputed primary + frozen sensitivity)
    for tag_out, df_src in [("ab_detection", df_re), ("ab_frozen_sensitivity", df_fr)]:
        for lib_mode in ("noref", "nolib"):
            fcols = clf_features_noref if lib_mode == "noref" else clf_features_nolib
            sspecs = single_specs_noref if lib_mode == "noref" else single_specs_nolib
            sub_ab = df_src[
                (df_src["lib_mode"] == lib_mode)
                & (df_src["condition"].isin(["A_present", "B_ans_deleted"]))
            ].copy().reset_index(drop=True)

            # Fit 5-fold CV LR on NP04 (and separately 5-fold CV LR on GNPS, plus NP04->GNPS OOD transfer)
            np_ab = sub_ab[sub_ab["dataset"].isin(NP_DATASETS)].copy().reset_index(drop=True)
            gnps_ab = sub_ab[sub_ab["dataset"] == "gnps_timstof_stress"].copy().reset_index(drop=True)

            oof_np, coef_np, np_models = cv_logreg_oof(np_ab, "B_ans_deleted", fcols, c_reg=1.0)
            np_ab["oof_p"] = oof_np
            # Also check C=0.1 sensitivity on NP04
            oof_np_c01, _, _ = cv_logreg_oof(np_ab, "B_ans_deleted", fcols, c_reg=0.1)

            oof_gnps, coef_gnps, _ = cv_logreg_oof(gnps_ab, "B_ans_deleted", fcols, c_reg=1.0)
            gnps_ab["oof_p"] = oof_gnps
            # NP04-trained ensemble transferred zero-shot to GNPS
            X_gnps = gnps_ab[fcols].to_numpy(np.float64)
            gnps_ab["np_transfer_p"] = np.mean([m.predict_proba(X_gnps)[:, 1] for m in np_models], axis=0)

            if tag_out == "ab_detection" and lib_mode == "noref":
                env_sub = np_ab[np_ab["dataset"] == "enveda_natural_products"]
                for mid, cond, pval in zip(env_sub["molecule_id"], env_sub["condition"], env_sub["oof_p"]):
                    env_oof_noref[(str(mid), str(cond))] = float(pval)

            mode_res: dict[str, Any] = {
                "classifier_features": fcols,
                "logreg_coefs_np04_cv_mean": coef_np,
                "logreg_coefs_gnps_cv_mean": coef_gnps,
                "np04_c01_sensitivity_auroc": round(
                    float(roc_auc_score((np_ab["condition"] == "B_ans_deleted").to_numpy(np.int64), oof_np_c01)),
                    4,
                ),
                "single_features_np04": single_feature_table(np_ab, "B_ans_deleted", "A_present", sspecs, n_boot=500),
                "single_features_enveda": single_feature_table(
                    np_ab[np_ab["dataset"] == "enveda_natural_products"], "B_ans_deleted", "A_present", sspecs, n_boot=500
                ),
                "single_features_gnps": single_feature_table(gnps_ab, "B_ans_deleted", "A_present", sspecs, n_boot=300),
                "logreg_stratified": {},
                "solved_core_fp": {},
            }

            # Evaluate stratified OOF LR metrics
            strata_np = [
                ("np_folds_0_4", np.ones(len(np_ab), dtype=bool)),
                ("enveda_0_4", (np_ab["dataset"] == "enveda_natural_products").to_numpy()),
                ("timsbench", (np_ab["dataset"] == "timsbench_plant_standards").to_numpy()),
                ("public_np_0_4", (np_ab["dataset"] == "public_natural_products").to_numpy()),
                ("np_mass_lt500", (np_ab["neutral_mass"] < 500.0).to_numpy()),
                ("np_mass_ge500", (np_ab["neutral_mass"] >= 500.0).to_numpy()),
                ("enveda_mass_lt500", ((np_ab["dataset"] == "enveda_natural_products") & (np_ab["neutral_mass"] < 500.0)).to_numpy()),
                ("enveda_mass_ge500", ((np_ab["dataset"] == "enveda_natural_products") & (np_ab["neutral_mass"] >= 500.0)).to_numpy()),
            ]
            if lib_mode == "noref":
                strata_np.extend(
                    [
                        ("np_lib_promoted_false", (np_ab["top1_lib_promoted"] < 0.5).to_numpy()),
                        ("np_lib_promoted_true", (np_ab["top1_lib_promoted"] >= 0.5).to_numpy()),
                        ("enveda_lib_promoted_false", ((np_ab["dataset"] == "enveda_natural_products") & (np_ab["top1_lib_promoted"] < 0.5)).to_numpy()),
                        ("enveda_lib_promoted_true", ((np_ab["dataset"] == "enveda_natural_products") & (np_ab["top1_lib_promoted"] >= 0.5)).to_numpy()),
                    ]
                )
            for sname, m in strata_np:
                s_df = np_ab[m]
                y_s = (s_df["condition"] == "B_ans_deleted").to_numpy(np.int64)
                mode_res["logreg_stratified"][sname] = binary_detector_metrics(
                    y_s,
                    s_df["oof_p"].to_numpy(np.float64),
                    mol_ids=s_df["molecule_id"].to_numpy(),
                    n_boot=1000 if tag_out == "ab_detection" else 200,
                )

            # GNPS strata (5-fold CV on GNPS + NP04->GNPS transfer)
            strata_g = [
                ("gnps_cv_all", np.ones(len(gnps_ab), dtype=bool), "oof_p"),
                ("gnps_cv_mass_lt500", (gnps_ab["neutral_mass"] < 500.0).to_numpy(), "oof_p"),
                ("gnps_cv_mass_ge500", (gnps_ab["neutral_mass"] >= 500.0).to_numpy(), "oof_p"),
                ("gnps_from_np04_transfer", np.ones(len(gnps_ab), dtype=bool), "np_transfer_p"),
            ]
            if lib_mode == "noref":
                strata_g.extend(
                    [
                        ("gnps_cv_lib_promoted_false", (gnps_ab["top1_lib_promoted"] < 0.5).to_numpy(), "oof_p"),
                        ("gnps_cv_lib_promoted_true", (gnps_ab["top1_lib_promoted"] >= 0.5).to_numpy(), "oof_p"),
                    ]
                )
            for sname, m, pcol in strata_g:
                s_df = gnps_ab[m]
                y_s = (s_df["condition"] == "B_ans_deleted").to_numpy(np.int64)
                mode_res["logreg_stratified"][sname] = binary_detector_metrics(
                    y_s,
                    s_df[pcol].to_numpy(np.float64),
                    mol_ids=s_df["molecule_id"].to_numpy(),
                    n_boot=500 if tag_out == "ab_detection" else 200,
                )

            # Solved Place-1 core false-positive rates
            for sname, s_df, pcol in [
                ("np_folds_0_4", np_ab, "oof_p"),
                ("enveda_0_4", np_ab[np_ab["dataset"] == "enveda_natural_products"], "oof_p"),
                ("public_np_0_4", np_ab[np_ab["dataset"] == "public_natural_products"], "oof_p"),
                ("gnps_stress_0_4", gnps_ab, "oof_p"),
            ]:
                mode_res["solved_core_fp"][sname] = solved_core_fp_analysis(
                    s_df, s_df[pcol].to_numpy(np.float64), "B_ans_deleted", "A_present"
                )

            exp1_out[tag_out][lib_mode] = mode_res
            if tag_out == "ab_detection":
                r_np = mode_res["logreg_stratified"]["np_folds_0_4"]
                r_env = mode_res["logreg_stratified"]["enveda_0_4"]
                r_gnps = mode_res["logreg_stratified"]["gnps_cv_all"]
                sc_np = mode_res["solved_core_fp"]["np_folds_0_4"]
                log(
                    f"  [A vs B | {lib_mode:5s} | LR] NP04 AUROC={r_np['auroc']:.4f} {r_np['auroc_ci95']} "
                    f"(TPR@10%={r_np['tpr_at_10fpr']:.3f}, TPR@20%={r_np['tpr_at_20fpr']:.3f}, P@50%@38%={r_np['prec_at_50rec_prev38']:.3f}) | "
                    f"Env={r_env['auroc']:.4f} | GNPS={r_gnps['auroc']:.4f} | "
                    f"Solved-Top1 FPR@50%rec={sc_np['at_50rec']['solved_place1_fpr']:.3f}, @75%rec={sc_np['at_75rec']['solved_place1_fpr']:.3f}"
                )
            else:
                r_np_f = mode_res["logreg_stratified"]["np_folds_0_4"]
                r_env_f = mode_res["logreg_stratified"]["enveda_0_4"]
                log(
                    f"  [A vs B | {lib_mode:5s} | FROZEN sensitivity] NP04 AUROC={r_np_f['auroc']:.4f} | Env={r_env_f['auroc']:.4f}"
                )

    # 3. B (Cause 1) vs C (Cause 2) Separation
    log("=== EXPERIMENT 1.3: Separating (B) Cause 1 vs (C) Cause 2 ===")
    # Features available on ALL candidates (including non-shortlist rows without GLACIER/frag)
    bc_allrows_nolib = [
        "top1_formula_llr",
        "top1_formula_rank",
        "top1_ranker_raw",
        "max_ranker_raw",
        "top1_flare_v1",
        "top1_flare_v2",
        "max_flare_v2",
        "neutral_mass",
    ]
    bc_allrows_noref = bc_allrows_nolib + ["top1_lib_promoted", "top1_lib_sim_filled"]

    for lib_mode in ("noref", "nolib"):
        fcols_full = clf_features_noref if lib_mode == "noref" else clf_features_nolib
        fcols_allr = bc_allrows_noref if lib_mode == "noref" else bc_allrows_nolib
        sspecs_full = single_specs_noref if lib_mode == "noref" else single_specs_nolib

        sub_bc = df_re[
            (df_re["lib_mode"] == lib_mode)
            & (df_re["condition"].isin(["B_ans_deleted", "C_formula_deleted"]))
        ].copy()

        # Matched subsets:
        # (1) glacier_scored_matched: molecules that have >=1 remaining SHORTLIST candidate in C
        # (2) all_remaining_matched: molecules that have >=1 remaining candidate (any) in C
        c_rows = sub_bc[sub_bc["condition"] == "C_formula_deleted"]
        mids_c_sh = set(c_rows.loc[c_rows["n_candidates_shortlist"] >= 1, "molecule_id"].tolist())
        mids_c_all = set(c_rows["molecule_id"].tolist())

        exp1_out["bc_separation"][lib_mode] = {}
        for sub_name, allowed_mids, use_fcols in [
            ("glacier_scored_matched", mids_c_sh, fcols_full),
            ("all_remaining_matched_no_glacier_artifact", mids_c_all, fcols_allr),
        ]:
            m_df = sub_bc[sub_bc["molecule_id"].isin(allowed_mids)].copy().reset_index(drop=True)
            np_bc = m_df[m_df["dataset"].isin(NP_DATASETS)].copy().reset_index(drop=True)
            gnps_bc = m_df[m_df["dataset"] == "gnps_timstof_stress"].copy().reset_index(drop=True)

            oof_np, coef_np, _ = cv_logreg_oof(np_bc, "C_formula_deleted", use_fcols, c_reg=1.0)
            np_bc["oof_p"] = oof_np
            oof_g, coef_g, _ = cv_logreg_oof(gnps_bc, "C_formula_deleted", use_fcols, c_reg=1.0)
            gnps_bc["oof_p"] = oof_g

            use_sspecs = [x for x in sspecs_full if x[0] in set(use_fcols) or (sub_name == "glacier_scored_matched")]
            r_np = binary_detector_metrics(
                (np_bc["condition"] == "C_formula_deleted").to_numpy(np.int64),
                np_bc["oof_p"].to_numpy(np.float64),
                mol_ids=np_bc["molecule_id"].to_numpy(),
                n_boot=1000,
            )
            env_bc = np_bc[np_bc["dataset"] == "enveda_natural_products"]
            r_env = binary_detector_metrics(
                (env_bc["condition"] == "C_formula_deleted").to_numpy(np.int64),
                env_bc["oof_p"].to_numpy(np.float64),
                mol_ids=env_bc["molecule_id"].to_numpy(),
                n_boot=1000,
            )
            r_g = binary_detector_metrics(
                (gnps_bc["condition"] == "C_formula_deleted").to_numpy(np.int64),
                gnps_bc["oof_p"].to_numpy(np.float64),
                mol_ids=gnps_bc["molecule_id"].to_numpy(),
                n_boot=500,
            )

            exp1_out["bc_separation"][lib_mode][sub_name] = {
                "classifier_features": use_fcols,
                "logreg_coefs_np04_cv_mean": coef_np,
                "single_features_np04": single_feature_table(np_bc, "C_formula_deleted", "B_ans_deleted", use_sspecs, n_boot=500),
                "single_features_enveda": single_feature_table(env_bc, "C_formula_deleted", "B_ans_deleted", use_sspecs, n_boot=500),
                "single_features_gnps": single_feature_table(gnps_bc, "C_formula_deleted", "B_ans_deleted", use_sspecs, n_boot=300),
                "logreg_np04": r_np,
                "logreg_enveda": r_env,
                "logreg_gnps": r_g,
            }
            log(
                f"  [B vs C | {lib_mode:5s} | {sub_name}] NP04 (n={r_np['n_pos']} pairs) AUROC={r_np['auroc']:.4f} {r_np['auroc_ci95']} | "
                f"Env (n={r_env['n_pos']})={r_env['auroc']:.4f} | GNPS (n={r_g['n_pos']})={r_g['auroc']:.4f}"
            )

    # -----------------------------------------------------------------------
    # EXPERIMENT 2: Chemical Closeness of Remaining Top-1 / Top-5 / Top-25
    # -----------------------------------------------------------------------
    log("=== EXPERIMENT 2: Chemical Closeness Under Condition (B) Answer Deleted ===")

    # Precompute stereo-stripped RDKit features for all unique SMILES touched across true answers + Top-25 in noref/nolib
    unique_smis: set[str] = set()
    for ds in DEV_DATASETS:
        pk = packs[ds]
        smis = pk["smiles"]
        for mi in eligible_by_ds[ds].tolist():
            unique_smis.add(str(smis[true_row_by_ds[ds][mi]]))
            for lib_mode in ("noref", "nolib"):
                for r in b_top25_by_mode[lib_mode][ds][mi].tolist():
                    unique_smis.add(str(smis[r]))
    log(f"  Computing stereo-stripped Morgan ECFP4 + Murcko/generic scaffolds for {len(unique_smis)} unique SMILES...")
    t_rd = time.time()
    chem_cache: dict[str, dict[str, Any] | None] = {}
    for s in unique_smis:
        chem_cache[s] = _chem_features_for_smiles(s)
    n_fail_smi = sum(v is None for v in chem_cache.values())
    log(f"  Done in {time.time() - t_rd:.1f} s (parse failures={n_fail_smi}).")

    # Gather unique (true_smi, cand_smi) pairs for Top-5 rdFMCS:
    # Full 100% coverage for ALL NP04 (Enveda + TIMS Bench + Public NP) + seeded sample of 300 GNPS molecules!
    rng_gnps = np.random.default_rng(20261130)
    gnps_elig = eligible_by_ds["gnps_timstof_stress"]
    gnps_mcs_set = set(rng_gnps.choice(gnps_elig, size=min(300, len(gnps_elig)), replace=False).tolist())

    mcs_pairs_set: set[tuple[str, str]] = set()
    for ds in DEV_DATASETS:
        pk = packs[ds]
        smis = pk["smiles"]
        for mi in eligible_by_ds[ds].tolist():
            if ds == "gnps_timstof_stress" and mi not in gnps_mcs_set:
                continue
            s_true = str(smis[true_row_by_ds[ds][mi]])
            for lib_mode in ("noref", "nolib"):
                for r in b_top25_by_mode[lib_mode][ds][mi][:5].tolist():
                    s_cand = str(smis[r])
                    if s_true != s_cand:
                        mcs_pairs_set.add((s_true, s_cand))

    mcs_pairs_list = sorted(mcs_pairs_set)
    n_workers = min(24, max(1, len(os.sched_getaffinity(0)) - 2))
    log(f"  Running parallel rdFMCS (timeout=1s, {n_workers} workers) on {len(mcs_pairs_list)} unique Top-5 pairs (100% NP04 + 300 GNPS sample)...")
    t_mcs = time.time()
    mcs_cache: dict[tuple[str, str], tuple[int, int, int, bool]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s1, s2, n_mcs, n1, n2, canceled in ex.map(_mcs_worker, mcs_pairs_list, chunksize=32):
            mcs_cache[(s1, s2)] = (n_mcs, n1, n2, canceled)
    log(f"  rdFMCS completed in {time.time() - t_mcs:.1f} s.")

    # Compute per-molecule Experiment 2 metrics for `noref` and `nolib`
    exp2_out: dict[str, Any] = {
        "mcs_coverage": {
            "enveda_0_4": "100% (all 166 eligible)",
            "timsbench": "100% (all 17 eligible)",
            "public_np_0_4": "100% (all 797 eligible)",
            "np_folds_0_4": "100% (all 980 eligible)",
            "gnps_stress_0_4": f"Seeded random sample of {len(gnps_mcs_set)} / {len(gnps_elig)} eligible",
        },
        "by_mode": {},
        "enveda_examples_noref": [],
    }
    exp2_per_mol_dfs: dict[str, pd.DataFrame] = {}

    for lib_mode in ("noref", "nolib"):
        mol_records: list[dict[str, Any]] = []
        max_abs_dm_all = 0.0
        for ds in DEV_DATASETS:
            pk = packs[ds]
            smis = pk["smiles"]
            fks = pk["fk"]
            fk_cnts = pk["fk_counts"]
            fk_masses = pk["fk_masses"]
            mols = pk["mols"]
            for mi in eligible_by_ds[ds].tolist():
                r_true = true_row_by_ds[ds][mi]
                s_true = str(smis[r_true])
                fk_true = int(fks[r_true])
                cnt_true = fk_cnts[r_true]
                mass_true = float(fk_masses[r_true])
                ch_true = chem_cache[s_true]
                assert ch_true is not None

                top25 = b_top25_by_mode[lib_mode][ds][mi]
                tans = []
                same_fks = []
                scaf_matches = []
                gen_matches = []
                biochem_1step = []
                diff_fk_flags = []

                for r in top25.tolist():
                    s_c = str(smis[r])
                    ch_c = chem_cache[s_c]
                    if ch_c is None:
                        tans.append(0.0)
                        scaf_matches.append(False)
                        gen_matches.append(False)
                    else:
                        tans.append(float(DataStructs.TanimotoSimilarity(ch_true["fp"], ch_c["fp"])))
                        scaf_matches.append(ch_true["scaf_smi"] == ch_c["scaf_smi"])
                        gen_matches.append(
                            (ch_true["gen_smi"] is not None)
                            and (ch_c["gen_smi"] is not None)
                            and (ch_true["gen_smi"] == ch_c["gen_smi"])
                        )
                    is_same_fk = int(fks[r]) == fk_true
                    same_fks.append(is_same_fk)
                    diff_fk_flags.append(not is_same_fk)
                    if not is_same_fk:
                        dm = abs(float(fk_masses[r]) - mass_true)
                        if dm > max_abs_dm_all:
                            max_abs_dm_all = dm
                        delta = tuple(int(x) for x in (fk_cnts[r] - cnt_true).tolist())
                        biochem_1step.append(delta in BIOCHEM_SHIFT_SET)
                    else:
                        biochem_1step.append(False)

                k5 = min(5, len(top25))
                tan_t1 = tans[0]
                tan_t5 = max(tans[:k5])
                tan_t25 = max(tans)
                sf_t1 = same_fks[0]
                sf_t5 = any(same_fks[:k5])
                sf_t25 = any(same_fks)
                sc_t1 = scaf_matches[0]
                sc_t5 = any(scaf_matches[:k5])
                gn_t1 = gen_matches[0]
                gn_t5 = any(gen_matches[:k5])
                reg_sc_t1 = bool(same_fks[0] and scaf_matches[0])
                reg_sc_t5 = any(same_fks[j] and scaf_matches[j] for j in range(k5))
                reg_t75_t1 = bool(same_fks[0] and tans[0] >= 0.75)
                reg_t75_t5 = any(same_fks[j] and tans[j] >= 0.75 for j in range(k5))

                has_diff_t5 = any(diff_fk_flags[:k5])
                bio_t60_t5 = any(biochem_1step[j] and tans[j] >= 0.60 for j in range(k5))
                bio_any_t5 = any(biochem_1step[:k5])
                diff_t60_t5 = any(diff_fk_flags[j] and tans[j] >= 0.60 for j in range(k5))

                # MCS (Top-5) if evaluated
                mcs_diff_t1 = np.nan
                mcs_diff_t5 = np.nan
                mcs_frac_t1 = np.nan
                mcs_frac_t5 = np.nan
                mcs_to_frac = np.nan
                if ds != "gnps_timstof_stress" or mi in gnps_mcs_set:
                    diffs = []
                    fracs = []
                    timeouts = []
                    for r in top25[:k5].tolist():
                        s_c = str(smis[r])
                        if s_c == s_true:
                            n_h = ch_true["n_heavy"]
                            diffs.append(0.0)
                            fracs.append(0.0)
                            timeouts.append(0.0)
                        else:
                            n_mcs, n1, n2, canc = mcs_cache[(s_true, s_c)]
                            mx = max(n1, n2, 1)
                            diffs.append(float(mx - n_mcs))
                            fracs.append(float(1.0 - n_mcs / mx))
                            timeouts.append(1.0 if canc else 0.0)
                    mcs_diff_t1 = diffs[0]
                    mcs_diff_t5 = min(diffs)
                    mcs_frac_t1 = fracs[0]
                    mcs_frac_t5 = min(fracs)
                    mcs_to_frac = float(np.mean(timeouts))

                mol_records.append(
                    {
                        "dataset": ds,
                        "molecule_id": mols[mi],
                        "mi": mi,
                        "neutral_mass": mass_true,
                        "true_acyclic": ch_true["scaf_smi"] == "",
                        "same_fk_top1": sf_t1,
                        "same_fk_top5": sf_t5,
                        "same_fk_top25": sf_t25,
                        "tan_top1": tan_t1,
                        "tan_top5": tan_t5,
                        "tan_top25": tan_t25,
                        "scaf_match_top1": sc_t1,
                        "scaf_match_top5": sc_t5,
                        "gen_match_top1": gn_t1,
                        "gen_match_top5": gn_t5,
                        "regio_scaf_top1": reg_sc_t1,
                        "regio_scaf_top5": reg_sc_t5,
                        "regio_tan75_top1": reg_t75_t1,
                        "regio_tan75_top5": reg_t75_t5,
                        "has_diff_fk_top5": has_diff_t5,
                        "biochem_1step_tan60_top5": bio_t60_t5,
                        "biochem_1step_any_top5": bio_any_t5,
                        "diff_fk_tan60_top5": diff_t60_t5,
                        "mcs_diff_top1": mcs_diff_t1,
                        "mcs_diff_top5": mcs_diff_t5,
                        "mcs_frac_top1": mcs_frac_t1,
                        "mcs_frac_top5": mcs_frac_t5,
                        "mcs_timeout_frac_top5": mcs_to_frac,
                    }
                )

        df_e2 = pd.DataFrame(mol_records)
        exp2_per_mol_dfs[lib_mode] = df_e2
        df_e2.to_parquet(OUT_DIR / f"exp2_closeness_{lib_mode}.parquet", index=False)

        is_np_e2 = df_e2["dataset"].isin(NP_DATASETS)
        is_gnps_e2 = df_e2["dataset"] == "gnps_timstof_stress"
        slices_e2 = [
            ("enveda_0_4", df_e2["dataset"] == "enveda_natural_products"),
            ("timsbench", df_e2["dataset"] == "timsbench_plant_standards"),
            ("public_np_0_4", df_e2["dataset"] == "public_natural_products"),
            ("np_folds_0_4", is_np_e2),
            ("np_mass_lt500", is_np_e2 & (df_e2["neutral_mass"] < 500.0)),
            ("np_mass_ge500", is_np_e2 & (df_e2["neutral_mass"] >= 500.0)),
            ("gnps_stress_0_4", is_gnps_e2),
            ("gnps_mass_lt500", is_gnps_e2 & (df_e2["neutral_mass"] < 500.0)),
            ("gnps_mass_ge500", is_gnps_e2 & (df_e2["neutral_mass"] >= 500.0)),
        ]
        mode_e2 = {"max_abs_mass_diff_top25_Da": round(float(max_abs_dm_all), 5), "slices": {}}
        for sname, m in slices_e2:
            mode_e2["slices"][sname] = summarize_exp2_slice(df_e2[m])
        exp2_out["by_mode"][lib_mode] = mode_e2

        sn = mode_e2["slices"]["np_folds_0_4"]
        se = mode_e2["slices"]["enveda_0_4"]
        log(
            f"  [Exp 2 | {lib_mode:5s}] NP04 (n={sn['n']}): ExactForm Top1={sn['exact_formula_match_pct']['top1']:.1f}%/Top5={sn['exact_formula_match_pct']['best_top5']:.1f}% | "
            f"Tan med Top1={sn['tanimoto']['top1']['median']:.3f}, Top5={sn['tanimoto']['best_top5']['median']:.3f} (>=0.70: {sn['tanimoto']['best_top5']['pct_ge_070']:.1f}%) | "
            f"Murcko Top5={sn['murcko_scaffold_match_pct']['all_best_top5']:.1f}% | MCS diff med Top5={sn['mcs_heavy_atom_proximity']['best_top5_heavy_atom_diff_median']:.1f} heavy atoms"
        )
        log(
            f"  [Exp 2 | {lib_mode:5s}] Enveda (n={se['n']}): ExactForm Top1={se['exact_formula_match_pct']['top1']:.1f}%/Top5={se['exact_formula_match_pct']['best_top5']:.1f}% | "
            f"Tan med Top1={se['tanimoto']['top1']['median']:.3f}, Top5={se['tanimoto']['best_top5']['median']:.3f} (>=0.70: {se['tanimoto']['best_top5']['pct_ge_070']:.1f}%) | "
            f"Murcko Top5={se['murcko_scaffold_match_pct']['all_best_top5']:.1f}% | MCS diff med Top5={se['mcs_heavy_atom_proximity']['best_top5_heavy_atom_diff_median']:.1f} heavy atoms"
        )

    # -----------------------------------------------------------------------
    # 10 Concrete Examples from Enveda Unseen (`noref` deleted)
    # -----------------------------------------------------------------------
    pk_env = packs["enveda_natural_products"]
    df_e2_env = exp2_per_mol_dfs["noref"]
    df_e2_env = df_e2_env[df_e2_env["dataset"] == "enveda_natural_products"].copy().reset_index(drop=True)
    df_re_env_nr = df_re[(df_re["dataset"] == "enveda_natural_products") & (df_re["lib_mode"] == "noref")]
    row_A_by_mid = df_re_env_nr[df_re_env_nr["condition"] == "A_present"].set_index("molecule_id").to_dict("index")
    row_B_by_mid = df_re_env_nr[df_re_env_nr["condition"] == "B_ans_deleted"].set_index("molecule_id").to_dict("index")

    # Select 10 representative examples spanning high-Tanimoto regioisomers, moderate-Tanimoto,
    # >=500 Da natural products, a lib-promoted case (if any), and a low-Tanimoto miss.
    df_e2_env["lib_prom_B"] = [row_B_by_mid[m]["top1_lib_promoted"] >= 0.5 for m in df_e2_env["molecule_id"]]
    df_e2_env["place_A"] = [row_A_by_mid[m]["place_A"] for m in df_e2_env["molecule_id"]]

    picked_mids: list[str] = []

    def _pick(mask: pd.Series, sort_col: str, ascending: bool, k: int) -> None:
        cand = df_e2_env[mask & (~df_e2_env["molecule_id"].isin(picked_mids))].sort_values(sort_col, ascending=ascending)
        for m in cand["molecule_id"].tolist()[:k]:
            picked_mids.append(m)

    # 3 high-Tanimoto regioisomers (place_A==1, same formula, same scaffold, not lib-promoted, <500 Da)
    _pick((df_e2_env["place_A"] == 1) & (df_e2_env["regio_scaf_top1"]) & (~df_e2_env["lib_prom_B"]) & (df_e2_env["neutral_mass"] < 500), "tan_top1", False, 3)
    # 2 high-mass (>=500 Da) natural products with good scaffold/Tanimoto closeness
    _pick((df_e2_env["neutral_mass"] >= 500) & (~df_e2_env["lib_prom_B"]) & (df_e2_env["tan_top1"] >= 0.55), "tan_top1", False, 2)
    # 2 moderate-Tanimoto constitutional isomers (0.40 <= tan_top1 <= 0.65)
    _pick((df_e2_env["same_fk_top1"]) & (df_e2_env["tan_top1"] >= 0.40) & (df_e2_env["tan_top1"] <= 0.65) & (~df_e2_env["lib_prom_B"]), "tan_top1", False, 2)
    # 1 library-promoted wrong candidate in noref
    _pick(df_e2_env["lib_prom_B"], "tan_top1", False, 1)
    # 2 low-Tanimoto misses (tan_top1 < 0.35, one <500 and one >=500 if available)
    _pick((df_e2_env["tan_top1"] < 0.35) & (df_e2_env["neutral_mass"] < 500), "tan_top1", True, 1)
    _pick((df_e2_env["tan_top1"] < 0.35) & (df_e2_env["neutral_mass"] >= 500), "tan_top1", True, 1)
    # Fill to 10 if any bucket was short
    if len(picked_mids) < 10:
        _pick(pd.Series(True, index=df_e2_env.index), "tan_top1", False, 10 - len(picked_mids))

    examples_out = []
    for mid in picked_mids[:10]:
        rec2 = df_e2_env[df_e2_env["molecule_id"] == mid].iloc[0]
        mi = int(rec2["mi"])
        r_true = true_row_by_ds["enveda_natural_products"][mi]
        r_top1_b = int(b_top25_by_mode["noref"]["enveda_natural_products"][mi][0])
        f_true = frules.formula_strings(pk_env["fk_counts"][r_true : r_true + 1])[0]
        f_top1 = frules.formula_strings(pk_env["fk_counts"][r_top1_b : r_top1_b + 1])[0]
        rA = row_A_by_mid[mid]
        rB = row_B_by_mid[mid]
        examples_out.append(
            {
                "molecule_id": mid,
                "neutral_mass": round(float(rec2["neutral_mass"]), 2),
                "place_A_noref": int(rA["place_A"]) if np.isfinite(rA["place_A"]) else None,
                "true_formula": f_true,
                "deleted_true_smiles": str(pk_env["smiles"][r_true]),
                "top1_remaining_formula": f_top1,
                "top1_remaining_smiles": str(pk_env["smiles"][r_top1_b]),
                "same_formula_top1": bool(rec2["same_fk_top1"]),
                "same_murcko_scaffold_top1": bool(rec2["scaf_match_top1"]),
                "tanimoto_top1": round(float(rec2["tan_top1"]), 3),
                "tanimoto_best_top5": round(float(rec2["tan_top5"]), 3),
                "mcs_heavy_atom_diff_top1": int(round(float(rec2["mcs_diff_top1"]))),
                "mcs_heavy_atom_diff_best5": int(round(float(rec2["mcs_diff_top5"]))),
                "top1_lib_promoted_B": bool(rB["top1_lib_promoted"] >= 0.5),
                "top1_glacier_A": round(float(rA["top1_glacier"]), 3) if np.isfinite(rA["top1_glacier"]) else None,
                "top1_glacier_B": round(float(rB["top1_glacier"]), 3) if np.isfinite(rB["top1_glacier"]) else None,
                "glacier_drop": round(float(rA["top1_glacier"] - rB["top1_glacier"]), 3)
                if (np.isfinite(rA["top1_glacier"]) and np.isfinite(rB["top1_glacier"]))
                else None,
                "top1_flare_v2_A": round(float(rA["top1_flare_v2"]), 3) if np.isfinite(rA["top1_flare_v2"]) else None,
                "top1_flare_v2_B": round(float(rB["top1_flare_v2"]), 3) if np.isfinite(rB["top1_flare_v2"]) else None,
                "flare_v2_drop": round(float(rA["top1_flare_v2"] - rB["top1_flare_v2"]), 3)
                if (np.isfinite(rA["top1_flare_v2"]) and np.isfinite(rB["top1_flare_v2"]))
                else None,
                "top1_ranker_raw_A": round(float(rA["top1_ranker_raw"]), 3),
                "top1_ranker_raw_B": round(float(rB["top1_ranker_raw"]), 3),
                "top1_score_A": round(float(rA["top1_score"]), 2),
                "top1_score_B": round(float(rB["top1_score"]), 2),
                "detector_p_cause1_A": round(float(env_oof_noref[(mid, "A_present")]), 3),
                "detector_p_cause1_B": round(float(env_oof_noref[(mid, "B_ans_deleted")]), 3),
            }
        )
    exp2_out["enveda_examples_noref"] = examples_out

    # Save full JSON results
    full_results = {
        "strict_casmi_lock": True,
        "datasets_evaluated": list(DEV_DATASETS),
        "folds_evaluated": sorted(DEV_FOLDS),
        "elapsed_seconds": round(time.time() - t0, 1),
        "step0_parity": parity,
        "eligible_counts": counts_summary,
        "exp1_detector": exp1_out,
        "exp2_chemical_closeness": exp2_out,
    }
    out_json = OUT_DIR / "exp1_exp2_results.json"
    out_json.write_text(json.dumps(full_results, indent=2) + "\n")
    log(f"Saved full JSON results to {out_json} in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
