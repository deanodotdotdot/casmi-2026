"""M5 Diagnostics: Within-Fold Permuted-Spectrum Control (#72/T23 gate),
Mass-Matched Null Spectra Across All 5 Neural Channels, and 5-Channel Within-Shortlist Spearman Matrix.

STRICT ZERO-CASMI INVARIANT:
  - Calls `dev04_cube.assert_no_casmi(...)` on all datasets.
  - Strictly restricts to folds `0..4` (excludes `fold == "external_check"`).
  - Never reads `build/evaluation/casmi*`.
  - Records `casmi_files_read = 0`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_N_THREADS = int(os.environ.get("OMP_NUM_THREADS", "12"))
os.environ.setdefault("OMP_NUM_THREADS", str(_N_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_N_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_N_THREADS))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(_N_THREADS)
RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.flare import scorer as flare_scorer  # noqa: E402
from pipeline.isomer_rank import contrastive, simulated  # noqa: E402
from pipeline.isomer_rank import stage as rank_stage  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.subformula_ranker.model import score_candidates  # noqa: E402
from pipeline.subformula_ranker.scorer import (  # noqa: E402
    SubformulaRankerScorer,
    _unpack_fp5286,
    _zscore_1d,
)

OUT_DIR = Path(__file__).resolve().parent
W13C1_CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
W13C1_SCORES_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _derangement(indices: list[int], rng: np.random.Generator) -> dict[int, int]:
    """Random derangement (pi[i] != i) over `indices` (len >= 2)."""
    n = len(indices)
    if n < 2:
        raise ValueError("Cannot build derangement for fewer than 2 items")
    arr = np.asarray(indices, dtype=np.int64)
    for _ in range(100):
        perm = rng.permutation(arr)
        if not np.any(perm == arr):
            return {int(a): int(b) for a, b in zip(arr, perm)}
    # Fallback cyclic shift by 1..n-1
    shift = int(rng.integers(1, n))
    perm = np.roll(arr, shift)
    return {int(a): int(b) for a, b in zip(arr, perm)}


def build_within_fold_derangement(
    mol_meta: list[dict[str, Any]],
    seed: int,
) -> dict[int, int]:
    """Shuffle query indices strictly inside each `(dataset, fold)` (fallback to `fold` if group < 2)."""
    rng = np.random.default_rng(seed)
    by_ds_fold: dict[tuple[str, str], list[int]] = {}
    by_fold: dict[str, list[int]] = {}
    for m in mol_meta:
        mi = int(m["mi"])
        by_ds_fold.setdefault((m["dataset"], m["fold"]), []).append(mi)
        by_fold.setdefault(m["fold"], []).append(mi)

    mapping: dict[int, int] = {}
    singles: list[tuple[int, str]] = []
    for (_, fold), idxs in sorted(by_ds_fold.items()):
        if len(idxs) >= 2:
            mapping.update(_derangement(idxs, rng))
        else:
            singles.append((idxs[0], fold))
    # Any single-molecule (dataset, fold) cell (e.g. timsbench fold with 1 mol) gets paired inside same fold
    for mi, fold in singles:
        pool = [x for x in by_fold[fold] if x != mi]
        mapping[mi] = int(rng.choice(pool))
    return mapping


def build_mass_matched_within_fold_mapping(
    mol_meta: list[dict[str, Any]],
) -> dict[int, int]:
    """Map each molecule to the closest-neutral-mass distinct molecule within the same `(dataset, fold)`."""
    by_ds_fold: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_fold: dict[str, list[dict[str, Any]]] = {}
    for m in mol_meta:
        by_ds_fold.setdefault((m["dataset"], m["fold"]), []).append(m)
        by_fold.setdefault(m["fold"], []).append(m)

    mapping: dict[int, int] = {}
    for (_, fold), grp in sorted(by_ds_fold.items()):
        for m in grp:
            mi = int(m["mi"])
            mass = float(m["neutral_mass"])
            pool = [x for x in grp if int(x["mi"]) != mi]
            if not pool:
                pool = [x for x in by_fold[fold] if int(x["mi"]) != mi]
            best = min(pool, key=lambda x: abs(float(x["neutral_mass"]) - mass))
            mapping[mi] = int(best["mi"])
    return mapping


def _expected_random_metrics(
    mol_cand_info: list[tuple[int, int]],
    cut: int = 25,
) -> dict[str, float]:
    """Exact analytical random expectation for MRR@cut and Top-1 (= 1/K).

    Each item is `(K, n_ans)` where `K` is shortlist size and `n_ans` is # of answer rows in shortlist.
    """
    if not mol_cand_info:
        return {"n_molecules": 0, "random_mrr25_exact": 0.0, "random_1_over_K": 0.0}
    h_cache = np.cumsum(1.0 / np.arange(1, cut + 1, dtype=np.float64))
    exp_rrs: list[float] = []
    inv_ks: list[float] = []
    for k, n_ans in mol_cand_info:
        if k <= 0 or n_ans <= 0:
            exp_rrs.append(0.0)
            inv_ks.append(0.0)
            continue
        c = min(cut, k)
        if n_ans == 1:
            exp_rrs.append(float(h_cache[c - 1]) / float(k))
            inv_ks.append(1.0 / float(k))
        else:
            # Exact hypergeometric E[1/R] for first answer at rank r
            # P(first answer at rank r) = (n_ans / (k - r + 1)) * prod_{j=0}^{r-2} (k - n_ans - j)/(k - j)
            er = 0.0
            surv = 1.0
            for r in range(1, c + 1):
                if k - r + 1 <= 0:
                    break
                p_r = surv * (n_ans / float(k - r + 1))
                er += p_r / float(r)
                surv *= max(0.0, (k - n_ans - (r - 1)) / float(k - (r - 1)))
            exp_rrs.append(er)
            inv_ks.append(min(1.0, n_ans / float(k)))
    return {
        "n_molecules": len(mol_cand_info),
        "random_mrr25_exact": round(float(np.mean(exp_rrs)), 5),
        "random_1_over_K": round(float(np.mean(inv_ks)), 5),
        "mean_K": round(float(np.mean([k for k, _ in mol_cand_info])), 2),
        "answer_in_shortlist_rate": round(float(np.mean([1.0 if a > 0 else 0.0 for _, a in mol_cand_info])), 4),
    }


def _compute_mrr_top1_from_arrays(
    scores_by_mol: dict[int, np.ndarray],
    ans_by_mol: dict[int, np.ndarray],
    mol_ids: list[int],
    cut: int = 25,
) -> dict[str, float]:
    rrs: list[float] = []
    top1s: list[float] = []
    for mi in mol_ids:
        ans = ans_by_mol.get(mi)
        if ans is None or len(ans) == 0 or not ans.any():
            rrs.append(0.0)
            top1s.append(0.0)
            continue
        sc = scores_by_mol.get(mi)
        if sc is None or len(sc) != len(ans):
            rrs.append(0.0)
            top1s.append(0.0)
            continue
        sc_clean = np.where(np.isfinite(sc), sc, -1e9)
        order = np.argsort(-sc_clean, kind="mergesort")
        ranks = np.nonzero(ans[order])[0]
        rk = int(ranks[0]) + 1
        rrs.append(1.0 / float(rk) if rk <= cut else 0.0)
        top1s.append(1.0 if rk == 1 else 0.0)
    return {
        "n_molecules": len(mol_ids),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
        "top1": round(float(np.mean(top1s)) if top1s else 0.0, 5),
    }


def _load_dev04_spectra_for_mols(mols_sub: pd.DataFrame) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load `up_to_16_spectra.parquet` for target dev04 molecules (0 CASMI reads)."""
    datasets = sorted(mols_sub["dataset"].astype(str).unique().tolist())
    DC.assert_no_casmi(datasets)
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in datasets:
        ds_dir = Path(eval_idx["datasets"][ds]["dir"])
        sp = ds_dir / "queries" / "up_to_16_spectra.parquet"
        df = pq.read_table(
            sp,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "collision_energy_ev",
            ],
        ).to_pandas()
        want = set(mols_sub[mols_sub["dataset"] == ds]["molecule_id"].astype(str))
        df = df[df["molecule_id"].astype(str).isin(want)]
        for mid, grp in df.groupby("molecule_id", sort=False):
            recs = []
            for row in grp.itertuples(index=False):
                recs.append(
                    {
                        "ms2_mzs": row.ms2_mzs,
                        "ms2_normalized_intensities": row.ms2_normalized_intensities,
                        "precursor_mz": float(row.precursor_mz),
                        "adduct": str(row.adduct),
                        "collision_energy_ev": row.collision_energy_ev,
                    }
                )
            out[(ds, str(mid))] = recs
    return out


def compute_5ch_spearman_matrix(
    sh: pd.DataFrame,
    mols: pd.DataFrame,
    slice_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute full pairwise within-shortlist Spearman correlation matrix across the 5 neural channels (+lib_t1a)."""
    ch_cols = [
        "ranker_ens4",
        "glacier_v2",
        "flare_v1",
        "flare_v2",
        "w13c1_h2",
        "w13c1_h1_bce",
        "w13c1_h12",
        "lib_t1a",
    ]
    # Pre-group shortlist rows by (dataset, molecule_id)
    grouped: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (ds, mid), grp in sh.groupby(["dataset", "molecule_id"], sort=False):
        grouped[(str(ds), str(mid))] = {c: grp[c].to_numpy(dtype=np.float64) for c in ch_cols}

    out: dict[str, Any] = {}
    for sname in ("enveda_0_4", "timsbench", "np_0_4", "dev_pubchem_only", "dev_0_4"):
        mask = slice_masks[sname]
        pairs = list(
            zip(
                mols.loc[mask, "dataset"].astype(str),
                mols.loc[mask, "molecule_id"].astype(str),
            )
        )
        mat_mean: dict[str, dict[str, float | None]] = {c: {} for c in ch_cols}
        mat_med: dict[str, dict[str, float | None]] = {c: {} for c in ch_cols}
        mat_n: dict[str, dict[str, int]] = {c: {} for c in ch_cols}
        for i, ca in enumerate(ch_cols):
            for j, cb in enumerate(ch_cols):
                if i == j:
                    mat_mean[ca][cb] = 1.0
                    mat_med[ca][cb] = 1.0
                    mat_n[ca][cb] = len(pairs)
                    continue
                if j < i:
                    mat_mean[ca][cb] = mat_mean[cb][ca]
                    mat_med[ca][cb] = mat_med[cb][ca]
                    mat_n[ca][cb] = mat_n[cb][ca]
                    continue
                corrs: list[float] = []
                for p in pairs:
                    d = grouped.get(p)
                    if d is None:
                        continue
                    a, b = d[ca], d[cb]
                    ok = np.isfinite(a) & np.isfinite(b)
                    if int(ok.sum()) < 5:
                        continue
                    ao, bo = a[ok], b[ok]
                    if np.std(ao) < 1e-12 or np.std(bo) < 1e-12:
                        continue
                    r = float(spearmanr(ao, bo).statistic)
                    if np.isfinite(r):
                        corrs.append(r)
                mat_mean[ca][cb] = round(float(np.mean(corrs)), 4) if corrs else None
                mat_med[ca][cb] = round(float(np.median(corrs)), 4) if corrs else None
                mat_n[ca][cb] = len(corrs)
        out[sname] = {
            "n_molecules": len(pairs),
            "mean_spearman_r": mat_mean,
            "median_spearman_r": mat_med,
            "n_valid_pairs": mat_n,
        }
    return out


def run_5ch_mass_matched_null_enveda(
    mols_env: pd.DataFrame,
    sh_env: pd.DataFrame,
    mass_map_env: dict[int, int],
    w13c1_null_h2: dict[int, np.ndarray],
    w13c1_null_h1: dict[int, np.ndarray],
    w13c1_null_h12: dict[int, np.ndarray],
    ans_by_mol: dict[int, np.ndarray],
    env_mi_list: list[int],
    mi_to_mid: dict[int, str],
) -> dict[str, Any]:
    """Run mass-matched within-fold null spectra across all 5 neural channels on enveda_0_4 (168 mols)."""
    t0 = time.monotonic()
    _log(f"[M5 Part B] Running mass-matched null spectra across all 5 neural channels on enveda_0_4 ({len(env_mi_list)} mols)...")
    ds = "enveda_natural_products"
    spec_p = DC._spectra_parquet_for(ds)

    mols_ordered = [mi_to_mid[mi] for mi in env_mi_list]
    mid_to_local = {mid: i for i, mid in enumerate(mols_ordered)}
    mi_to_local = {mi: i for i, mi in enumerate(env_mi_list)}
    local_perm = {mi_to_local[mi]: mi_to_local[mass_map_env[mi]] for mi in env_mi_list}

    sub = sh_env.copy().reset_index(drop=True)
    mol_arr = sub["molecule_id"].astype(str).map(mid_to_local).to_numpy(dtype=np.int64)
    sl_idx = np.arange(len(sub), dtype=np.int64)
    smis = sub["smiles"].astype(str).tolist()
    n_mol = len(mols_ordered)

    # Helper to convert flat score vector to per-mi dict
    def _vec_to_mi_dict(vec: np.ndarray) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for mi in env_mi_list:
            li = mi_to_local[mi]
            out[mi] = vec[mol_arr == li]
        return out

    # 1. FLARE v1 & FLARE v2 under mass-matched null spectra
    _log("[M5 Part B] Scoring FLARE v1 + FLARE v2 on mass-matched null spectra...")
    spec_raw = rank_stage.read_spectra(spec_p, mols_ordered, ranker_columns=True)
    # Rebuild spec_perm by reassigning molecule pi(i)'s spectra to molecule i
    orig_mols = np.asarray(spec_raw["mol"], dtype=np.int64)
    orig_off = np.asarray(spec_raw["off"], dtype=np.int64)
    new_mol_list: list[int] = []
    new_mz_parts: list[np.ndarray] = []
    new_it_parts: list[np.ndarray] = []
    new_pmz: list[float] = []
    new_add: list[str] = []
    new_prec: list[Any] = []
    new_inst: list[Any] = []
    new_ener: list[Any] = []
    has_ranker = "precursor" in spec_raw
    for li in range(n_mol):
        src_li = local_perm[li]
        s_idxs = np.flatnonzero(orig_mols == src_li)
        for si in s_idxs:
            new_mol_list.append(li)
            a, b = int(orig_off[si]), int(orig_off[si + 1])
            new_mz_parts.append(spec_raw["mz"][a:b])
            new_it_parts.append(spec_raw["it"][a:b])
            new_pmz.append(float(spec_raw["precursor_mz"][si]))
            new_add.append(spec_raw["adduct"][si])
            if has_ranker:
                new_prec.append(spec_raw["precursor"][si])
                new_inst.append(spec_raw["instrument"][si])
                new_ener.append(spec_raw["energies"][si])

    new_off = np.zeros(len(new_mol_list) + 1, dtype=np.int64)
    for k, p in enumerate(new_mz_parts):
        new_off[k + 1] = new_off[k] + len(p)
    spec_perm: dict[str, Any] = {
        "mol": np.asarray(new_mol_list, dtype=np.int64),
        "adduct": new_add,
        "off": new_off,
        "mz": np.concatenate(new_mz_parts) if new_mz_parts else np.zeros(0, dtype=np.float64),
        "it": np.concatenate(new_it_parts) if new_it_parts else np.zeros(0, dtype=np.float64),
        "precursor_mz": np.asarray(new_pmz, dtype=np.float64),
        "counts": spec_raw.get("counts"),
    }
    if has_ranker:
        spec_perm.update(
            {
                "precursor": new_prec,
                "instrument": new_inst,
                "energies": new_ener,
                "ranker_columns": spec_raw.get("ranker_columns"),
            }
        )

    fl_res = flare_scorer.score_shortlist_multi(
        [INPUTS / "flare" / "flare_v1_last.pt", INPUTS / "flare" / "flare_v2_ema.pt"],
        mol_arr,
        sl_idx,
        smis,
        spec_perm,
        n_mol,
        adduct_weights_tables=["legacy", "formate_equal"],
        flare_mode="combined",
        device="cpu",
        threads=_N_THREADS,
        processes=1,
        cache_dir=None,
        log=lambda _: None,
    )
    flare_v1_null = _vec_to_mi_dict(np.asarray(fl_res[0]["flare_score"], dtype=np.float64))
    flare_v2_null = _vec_to_mi_dict(np.asarray(fl_res[1]["flare_score"], dtype=np.float64))
    _log(f"[M5 Part B] FLARE v1+v2 null done in {time.monotonic() - t0:.1f}s")

    # 2. ranker_ens4 under mass-matched null spectra (4 shipped checkpoints, z-scored mean)
    t_rk = time.monotonic()
    _log("[M5 Part B] Scoring ranker_ens4 (4 checkpoints) on mass-matched null spectra...")
    uniq_smis, inv_codes = np.unique(np.asarray(smis, dtype=object), return_inverse=True)
    uniq_smis_list = [str(s) for s in uniq_smis.tolist()]
    rk_ckpts = [
        INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt",
        INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt",
        INPUTS / "isomer_rank" / "ranker" / "sim67.pt",
        INPUTS / "isomer_rank" / "ranker" / "final30B.pt",
    ]
    rk_z_parts: list[np.ndarray] = []
    for ck in rk_ckpts:
        r_obj = contrastive.Ranker(ck, threads=_N_THREADS, log=lambda _: None)
        res = contrastive.cosines(
            r_obj,
            mol_arr,
            inv_codes.astype(np.int64),
            lambda codes: [uniq_smis_list[int(c)] for c in codes],
            spec_perm,
            n_mol,
            weights="formate_equal",
            processes=1,
            log=lambda _: None,
            pooling="weighted-mean",
        )
        raw_c = np.asarray(res["cosine"], dtype=np.float64)
        z_c = np.zeros_like(raw_c)
        for li in range(n_mol):
            m_mask = mol_arr == li
            z_c[m_mask] = _zscore_1d(raw_c[m_mask])
        rk_z_parts.append(z_c)
        del r_obj
    rk_ens4_null = _vec_to_mi_dict(np.mean(rk_z_parts, axis=0))
    _log(f"[M5 Part B] ranker_ens4 null done in {time.monotonic() - t_rk:.1f}s")

    # 3. GLACIER v2 under mass-matched null spectra (direct read from precomputed stores!)
    t_g2 = time.monotonic()
    _log("[M5 Part B] Scoring GLACIER v2 on mass-matched null spectra from precomputed stores...")
    q_routed, _ = simulated.query_spectra_routed(
        spec_p,
        mols_ordered,
        grid=(20.0, 35.0, 40.0, 60.0),
        null_policy="merge204060",
        merge_mode="bpi",
        energy_match=True,
        neg_mode="adduct_energy",
        pos_mode="mh",
    )
    q_routed_perm = {li: q_routed.get(local_perm[li], []) for li in range(n_mol)}
    smi_set = set(uniq_smis_list)

    def _load_glacier_store_dir(store_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if not store_dir.is_dir():
            return out
        for pf in sorted(store_dir.glob("*.parquet")):
            cols = pq.read_schema(pf).names
            if "smiles" not in cols or "mz" not in cols or "intensity" not in cols:
                continue
            tbl = pq.read_table(pf, columns=["smiles", "mz", "intensity"])
            s_col = tbl.column("smiles").to_pylist()
            mz_col = tbl.column("mz").to_pylist()
            it_col = tbl.column("intensity").to_pylist()
            for s, mz, it in zip(s_col, mz_col, it_col):
                if s in smi_set and s not in out and mz is not None and it is not None:
                    out[s] = (np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64))
        return out

    g2_root = INPUTS / "glacier_v2"
    pos_sims_by_e: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        20.0: _load_glacier_store_dir(g2_root / "simulations_pos" / "timsTOF" / "e20"),
        35.0: _load_glacier_store_dir(g2_root / "simulations_pos" / "timsTOF" / "e35"),
        40.0: _load_glacier_store_dir(g2_root / "simulations_pos" / "timsTOF" / "e40"),
        60.0: _load_glacier_store_dir(g2_root / "simulations_pos" / "timsTOF" / "e60"),
    }
    # Backfill [M+H]+ 35eV from the 3 shared GLACIER stores (glacier, glacier/isomers, simulated_feature)
    for extra_root in (
        INPUTS / "glacier" / "simulations",
        INPUTS / "glacier" / "isomers" / "simulations",
        INPUTS / "simulated_feature" / "simulations",
    ):
        if extra_root.is_dir():
            for pdir in sorted(set(pf.parent for pf in extra_root.rglob("*.parquet"))):
                extra_map = _load_glacier_store_dir(pdir)
                for s, val in extra_map.items():
                    if s not in pos_sims_by_e[35.0]:
                        pos_sims_by_e[35.0][s] = val
    neg_sims_by_key: dict[tuple[str, float], dict[str, tuple[np.ndarray, np.ndarray]]] = {
        ("[M-H]-", 20.0): _load_glacier_store_dir(g2_root / "simulations_neg" / "MH_neg" / "timsTOF" / "e20"),
        ("[M-H]-", 35.0): _load_glacier_store_dir(g2_root / "simulations_neg" / "MH_neg" / "timsTOF" / "e35"),
        ("[M+CH2O2-H]-", 35.0): _load_glacier_store_dir(g2_root / "simulations_neg" / "MFormate_neg" / "timsTOF" / "e35"),
        ("[M+Cl]-", 35.0): _load_glacier_store_dir(g2_root / "simulations_neg" / "MCl_neg" / "timsTOF" / "e35"),
    }

    def _safe_glacier_sim(entries: list, smi: str) -> float:
        vals: list[float] = []
        for entry in entries:
            cut, mmz, mw, shift, fam, plan = entry[:6]
            if fam == "N":
                neg_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M-H]-"
                parts = []
                for ev, wt in plan:
                    d_ev = neg_sims_by_key.get((neg_ad, float(ev))) or neg_sims_by_key.get((neg_ad, 35.0)) or neg_sims_by_key.get(("[M-H]-", 35.0))
                    if d_ev and smi in d_ev:
                        parts.append((d_ev[smi][0], d_ev[smi][1], wt))
                    elif smi in pos_sims_by_e[35.0]:
                        parts.append((pos_sims_by_e[35.0][smi][0] + shift, pos_sims_by_e[35.0][smi][1], wt))
                if not parts:
                    continue
                smz, sit = (parts[0][0], parts[0][1]) if len(parts) == 1 else simulated.merge_energy_spectra(parts)
            else:
                parts = []
                for ev, wt in plan:
                    d_ev = pos_sims_by_e.get(float(ev))
                    if d_ev and smi in d_ev:
                        parts.append((d_ev[smi][0], d_ev[smi][1], wt))
                    elif smi in pos_sims_by_e[35.0]:
                        parts.append((pos_sims_by_e[35.0][smi][0], pos_sims_by_e[35.0][smi][1], wt))
                if not parts:
                    continue
                smz, sit = (parts[0][0], parts[0][1]) if len(parts) == 1 else simulated.merge_energy_spectra(parts)
            vals.append(simulated.spectrum_similarity(cut, mmz, mw, smz, sit, metric="hybrid", entropy_weight=0.5))
        return float(np.mean(vals)) if vals else float("nan")

    g2_scores = np.array(
        [_safe_glacier_sim(q_routed_perm.get(int(m), []), s) for m, s in zip(mol_arr, smis)],
        dtype=np.float64,
    )
    g2_true_scores = np.array(
        [_safe_glacier_sim(q_routed.get(int(m), []), s) for m, s in zip(mol_arr, smis)],
        dtype=np.float64,
    )
    glacier_v2_null = _vec_to_mi_dict(g2_scores)
    glacier_v2_true_recomp = _vec_to_mi_dict(g2_true_scores)
    g2_recomp_m = _compute_mrr_top1_from_arrays(glacier_v2_true_recomp, ans_by_mol, env_mi_list)
    _log(
        f"[M5 Part B] GLACIER v2 null done in {time.monotonic() - t_g2:.1f}s "
        f"(finite={int(np.isfinite(g2_scores).sum())}/{len(g2_scores)}, recomp_true_mrr25={g2_recomp_m['mrr25']:.5f})"
    )

    # Gather all 5 neural channels under mass-matched null spectra on enveda_0_4
    null_channels = {
        "ranker_ens4": rk_ens4_null,
        "glacier_v2": glacier_v2_null,
        "flare_v1": flare_v1_null,
        "flare_v2": flare_v2_null,
        "w13c1_h2": w13c1_null_h2,
        "w13c1_h1_bce": w13c1_null_h1,
        "w13c1_h12": w13c1_null_h12,
    }
    true_channels = {
        "ranker_ens4": _vec_to_mi_dict(sub["ranker_ens4"].to_numpy(dtype=np.float64)),
        "glacier_v2": _vec_to_mi_dict(sub["glacier_v2"].to_numpy(dtype=np.float64)),
        "flare_v1": _vec_to_mi_dict(sub["flare_v1"].to_numpy(dtype=np.float64)),
        "flare_v2": _vec_to_mi_dict(sub["flare_v2"].to_numpy(dtype=np.float64)),
        "w13c1_h2": _vec_to_mi_dict(sub["w13c1_h2"].to_numpy(dtype=np.float64)),
        "w13c1_h1_bce": _vec_to_mi_dict(sub["w13c1_h1_bce"].to_numpy(dtype=np.float64)),
        "w13c1_h12": _vec_to_mi_dict(sub["w13c1_h12_75_25"].to_numpy(dtype=np.float64)),
    }

    rand_env = _expected_random_metrics(
        [(len(ans_by_mol.get(mi, np.zeros(0, dtype=bool))), int(ans_by_mol.get(mi, np.zeros(0, dtype=bool)).sum())) for mi in env_mi_list]
    )

    per_ch_summary: dict[str, Any] = {}
    for cname, ndict in null_channels.items():
        t_m = _compute_mrr_top1_from_arrays(true_channels[cname], ans_by_mol, env_mi_list)
        n_m = _compute_mrr_top1_from_arrays(ndict, ans_by_mol, env_mi_list)
        entry: dict[str, Any] = {
            "true_mrr25": t_m["mrr25"],
            "true_top1": t_m["top1"],
            "mass_matched_null_mrr25": n_m["mrr25"],
            "mass_matched_null_top1": n_m["top1"],
            "excess_over_exact_random_mrr25": round(n_m["mrr25"] - rand_env["random_mrr25_exact"], 5),
            "excess_over_1_over_K": round(n_m["mrr25"] - rand_env["random_1_over_K"], 5),
        }
        if cname == "glacier_v2":
            entry["store_finite_rows"] = int(np.isfinite(g2_scores).sum())
            entry["store_total_rows"] = int(len(g2_scores))
            entry["store_recomputed_true_mrr25"] = g2_recomp_m["mrr25"]
        per_ch_summary[cname] = entry

    # Within-shortlist Spearman correlation matrix UNDER MASS-MATCHED NULL SPECTRA (shared bias check!)
    ch_names = list(null_channels.keys())
    null_spearman: dict[str, dict[str, float | None]] = {c: {} for c in ch_names}
    for i, ca in enumerate(ch_names):
        for j, cb in enumerate(ch_names):
            if i == j:
                null_spearman[ca][cb] = 1.0
                continue
            if j < i:
                null_spearman[ca][cb] = null_spearman[cb][ca]
                continue
            corrs: list[float] = []
            for mi in env_mi_list:
                a, b = null_channels[ca][mi], null_channels[cb][mi]
                ok = np.isfinite(a) & np.isfinite(b)
                if int(ok.sum()) < 5:
                    continue
                ao, bo = a[ok], b[ok]
                if np.std(ao) < 1e-12 or np.std(bo) < 1e-12:
                    continue
                r = float(spearmanr(ao, bo).statistic)
                if np.isfinite(r):
                    corrs.append(r)
            null_spearman[ca][cb] = round(float(np.mean(corrs)), 4) if corrs else None

    return {
        "dataset": ds,
        "n_molecules": len(env_mi_list),
        "random_baseline": rand_env,
        "channels": per_ch_summary,
        "null_within_shortlist_spearman_mean": null_spearman,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    t0 = time.monotonic()
    cdir = DC.resolve_cube_dir()
    _, mols, base, chs = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "lib_t1a"],
    )
    DC.assert_no_casmi(mols["dataset"].unique().tolist())
    DC.assert_no_casmi(base["dataset"].unique().tolist())

    # Strictly folds 0..4 (exclude fold == "external_check")
    mols = mols[mols["fold"].astype(str).isin({"0", "1", "2", "3", "4"})].copy().reset_index(drop=True)
    dev_pairs = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
    slice_masks = J.build_slice_masks(mols, tier="dev04")

    w13_df = pq.read_table(W13C1_SCORES_PATH).to_pandas()
    DC.assert_no_casmi(w13_df["dataset"].unique().tolist())
    assert len(w13_df) == len(base)

    in_dev_row = np.array(
        [(str(d), str(m)) in dev_pairs for d, m in zip(base["dataset"].astype(str), base["molecule_id"].astype(str))],
        dtype=bool,
    )
    sl_mask = base["in_shortlist"].to_numpy(dtype=bool) & in_dev_row
    sh = base[sl_mask].copy().reset_index(drop=True)
    sh["ranker_ens4"] = chs["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)[sl_mask]
    sh["glacier_v2"] = chs["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)[sl_mask]
    sh["flare_v1"] = chs["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)[sl_mask]
    sh["flare_v2"] = chs["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)[sl_mask]
    sh["lib_t1a"] = chs["lib_t1a"]["lib_noref_t1a"].to_numpy(dtype=np.float64)[sl_mask]
    sh["w13c1_h2"] = w13_df["h2"].to_numpy(dtype=np.float64)[sl_mask]
    sh["w13c1_h1_bce"] = w13_df["h1_bce"].to_numpy(dtype=np.float64)[sl_mask]
    sh["w13c1_h12"] = w13_df["h12_blend"].to_numpy(dtype=np.float64)[sl_mask]
    sh["w13c1_h12_75_25"] = (
        0.75 * w13_df["z_h2"].to_numpy(dtype=np.float64)[sl_mask]
        + 0.25 * w13_df["z_h1_bce"].to_numpy(dtype=np.float64)[sl_mask]
    )

    # 1. Full 5-channel within-shortlist Spearman correlation matrix (true spectra)
    _log("[M5 Step 1] Computing 5-channel within-shortlist Spearman correlation matrix across dev04 slices...")
    spearman_true = compute_5ch_spearman_matrix(sh, mols, slice_masks)

    # 2. Target molecules for W13-C1 permuted-spectrum control: union of enveda_0_4, timsbench, np_0_4, dev_pubchem_only
    target_slices = ("enveda_0_4", "timsbench", "np_0_4", "dev_pubchem_only")
    target_mask = np.zeros(len(mols), dtype=bool)
    for s in target_slices:
        target_mask |= slice_masks[s]
    mols_tgt = mols[target_mask].copy().reset_index(drop=True)
    tgt_pairs = set(zip(mols_tgt["dataset"].astype(str), mols_tgt["molecule_id"].astype(str)))

    sh_tgt = sh[
        [(str(d), str(m)) in tgt_pairs for d, m in zip(sh["dataset"].astype(str), sh["molecule_id"].astype(str))]
    ].copy().reset_index(drop=True)

    # Map each target (dataset, molecule_id) to integer index mi
    pair_to_mi: dict[tuple[str, str], int] = {}
    mol_meta: list[dict[str, Any]] = []
    for mi, row in enumerate(mols_tgt.itertuples(index=False)):
        p = (str(row.dataset), str(row.molecule_id))
        pair_to_mi[p] = mi
        mol_meta.append(
            {
                "mi": mi,
                "dataset": str(row.dataset),
                "molecule_id": str(row.molecule_id),
                "fold": str(row.fold),
                "neutral_mass": float(row.neutral_mass) if np.isfinite(row.neutral_mass) else 0.0,
            }
        )

    # Slice -> list of mi
    slice_mis: dict[str, list[int]] = {}
    for s in target_slices:
        sub_m = mols[slice_masks[s]]
        slice_mis[s] = [
            pair_to_mi[(str(d), str(m))]
            for d, m in zip(sub_m["dataset"].astype(str), sub_m["molecule_id"].astype(str))
        ]

    # Per-molecule shortlist candidate SMILES, is_answer, and neutral formula
    cands_by_mi: dict[int, list[str]] = {}
    ans_by_mi: dict[int, np.ndarray] = {}
    mol_formulas: dict[int, str] = {}
    for (ds, mid), grp in sh_tgt.groupby(["dataset", "molecule_id"], sort=False):
        mi = pair_to_mi[(str(ds), str(mid))]
        smis = grp["smiles"].astype(str).tolist()
        cands_by_mi[mi] = smis
        ans_by_mi[mi] = grp["is_answer"].to_numpy(dtype=bool)
        for s in smis:
            mol_obj = Chem.MolFromSmiles(s)
            if mol_obj is not None:
                mol_formulas[mi] = rdMolDescriptors.CalcMolFormula(mol_obj)
                break

    # Load spectra for target molecules
    _log(f"[M5 Step 2] Loading spectra & encoding {len(mols_tgt)} molecules + {sh_tgt['smiles'].nunique():,} unique SMILES with W13-C1...")
    spec_by_pair = _load_dev04_spectra_for_mols(mols_tgt)
    mol_spectra: dict[int, list[dict[str, Any]]] = {
        mi: spec_by_pair[(m["dataset"], m["molecule_id"])]
        for mi, m in enumerate(mol_meta)
        if (m["dataset"], m["molecule_id"]) in spec_by_pair
    }

    scorer = SubformulaRankerScorer(W13C1_CKPT, device="cpu", mol_batch_size=128, spec_batch_size=128)
    t_enc = time.monotonic()
    all_unique_smis = sh_tgt["smiles"].astype(str).unique().tolist()
    scorer._ensure_smiles_encoded(all_unique_smis)
    _log(f"[M5 Step 2] Encoded {len(all_unique_smis):,} unique SMILES in {time.monotonic() - t_enc:.1f}s")

    t_sp = time.monotonic()
    spec_enc_by_mi = scorer.encode_molecule_spectra(mol_spectra, mol_formulas)
    _log(f"[M5 Step 2] Encoded {len(spec_enc_by_mi)} molecules' spectra in {time.monotonic() - t_sp:.1f}s")

    # Pre-build per-molecule padded atom tensors + unpacked FP5286 on CPU so each permutation takes ~1-2s!
    _log("[M5 Step 2] Caching per-molecule candidate tensors for fast multi-seed permutation scoring...")
    mol_cand_cache: dict[int, dict[str, Any]] = {}
    for mi in range(len(mol_meta)):
        smis = cands_by_mi.get(mi, [])
        ok_pos: list[int] = []
        items: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for pos, s in enumerate(smis):
            it = scorer._smi_cache.get(s)
            if it is not None:
                ok_pos.append(pos)
                items.append(it)
        if not ok_pos:
            continue
        fp_packed = np.stack([it[2] for it in items], axis=0)
        y_fp = _unpack_fp5286(fp_packed)  # (N_c, 5286) float32
        max_na = max(it[0].shape[0] for it in items)
        d_int = items[0][0].shape[1]
        a_tok = torch.zeros((len(items), max_na, d_int), dtype=torch.float32)
        a_msk = torch.zeros((len(items), max_na), dtype=torch.bool)
        g_vec = torch.empty((len(items), d_int), dtype=torch.float32)
        for j, it in enumerate(items):
            na = it[0].shape[0]
            a_tok[j, :na] = torch.from_numpy(it[0].astype(np.float32, copy=False))
            a_msk[j, :na] = True
            g_vec[j] = torch.from_numpy(it[1].astype(np.float32, copy=False))
        mol_cand_cache[mi] = {
            "n_total": len(smis),
            "ok_pos": np.asarray(ok_pos, dtype=np.int64),
            "y_fp": y_fp,
            "a_tok": a_tok,
            "a_msk": a_msk,
            "g_vec": g_vec,
        }

    def _score_with_mapping(mapping: dict[int, int]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
        h2_map: dict[int, np.ndarray] = {}
        h1_map: dict[int, np.ndarray] = {}
        h12_map: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            for mi in range(len(mol_meta)):
                c = mol_cand_cache.get(mi)
                src_mi = mapping[mi]
                s_enc = spec_enc_by_mi.get(src_mi)
                n_tot = len(cands_by_mi.get(mi, []))
                arr_h2 = np.full(n_tot, np.nan, dtype=np.float64)
                arr_h1 = np.full(n_tot, np.nan, dtype=np.float64)
                arr_h12 = np.full(n_tot, np.nan, dtype=np.float64)
                if c is not None and s_enc is not None:
                    fp_logits = s_enc["mean_fp_logits"].astype(np.float32, copy=False)
                    h1_vals = (c["y_fp"] @ fp_logits).astype(np.float64)
                    sc_out = score_candidates(
                        s_enc["peak_tokens"],
                        s_enc["peak_mask"],
                        s_enc["peak_weights"],
                        s_enc["global_vec"],
                        c["a_tok"],
                        c["a_msk"],
                        c["g_vec"],
                        alpha=scorer.alpha,
                        gamma=scorer.gamma,
                    )
                    h2_vals = sc_out["score"].mean(dim=0).numpy().astype(np.float64)
                    arr_h2[c["ok_pos"]] = h2_vals
                    arr_h1[c["ok_pos"]] = h1_vals
                    arr_h12 = 0.75 * _zscore_1d(arr_h2) + 0.25 * _zscore_1d(arr_h1)
                h2_map[mi] = arr_h2
                h1_map[mi] = arr_h1
                h12_map[mi] = arr_h12
        return h2_map, h1_map, h12_map

    # Score true (identity mapping), 8 random within-fold shuffles, and mass-matched within-fold null
    _log("[M5 Step 3] Scoring true, 8 random within-fold shuffles, and mass-matched null on W13-C1...")
    id_map = {mi: mi for mi in range(len(mol_meta))}
    true_h2, true_h1, true_h12 = _score_with_mapping(id_map)

    mass_map = build_mass_matched_within_fold_mapping(mol_meta)
    mass_h2, mass_h1, mass_h12 = _score_with_mapping(mass_map)

    seed_results: dict[str, dict[str, list[dict[str, float]]]] = {
        s: {"h2": [], "h1_bce": [], "h12_75_25": []} for s in target_slices
    }
    for sd in SEEDS:
        t_sd = time.monotonic()
        pmap = build_within_fold_derangement(mol_meta, sd)
        sh2, sh1, sh12 = _score_with_mapping(pmap)
        for s in target_slices:
            mis = slice_mis[s]
            seed_results[s]["h2"].append(_compute_mrr_top1_from_arrays(sh2, ans_by_mi, mis))
            seed_results[s]["h1_bce"].append(_compute_mrr_top1_from_arrays(sh1, ans_by_mi, mis))
            seed_results[s]["h12_75_25"].append(_compute_mrr_top1_from_arrays(sh12, ans_by_mi, mis))
        _log(f"  seed {sd} done in {time.monotonic() - t_sd:.1f}s (enveda H1+H2 perm MRR@25={seed_results['enveda_0_4']['h12_75_25'][-1]['mrr25']:.5f})")

    # Summarize W13-C1 permuted-spectrum control across slices
    w13c1_perm_summary: dict[str, Any] = {}
    for s in target_slices:
        mis = slice_mis[s]
        rand_b = _expected_random_metrics(
            [(len(ans_by_mi.get(mi, np.zeros(0, dtype=bool))), int(ans_by_mi.get(mi, np.zeros(0, dtype=bool)).sum())) for mi in mis]
        )
        heads_out: dict[str, Any] = {}
        for hname, t_arr, m_arr in (
            ("h2", true_h2, mass_h2),
            ("h1_bce", true_h1, mass_h1),
            ("h12_75_25", true_h12, mass_h12),
        ):
            t_m = _compute_mrr_top1_from_arrays(t_arr, ans_by_mi, mis)
            mm_m = _compute_mrr_top1_from_arrays(m_arr, ans_by_mi, mis)
            s_mrrs = [r["mrr25"] for r in seed_results[s][hname]]
            s_top1s = [r["top1"] for r in seed_results[s][hname]]
            mean_mrr = float(np.mean(s_mrrs))
            std_mrr = float(np.std(s_mrrs, ddof=1)) if len(s_mrrs) > 1 else 0.0
            heads_out[hname] = {
                "true_mrr25": t_m["mrr25"],
                "true_top1": t_m["top1"],
                "perm8_mean_mrr25": round(mean_mrr, 5),
                "perm8_std_mrr25": round(std_mrr, 5),
                "perm8_min_mrr25": round(float(np.min(s_mrrs)), 5),
                "perm8_max_mrr25": round(float(np.max(s_mrrs)), 5),
                "perm8_mean_top1": round(float(np.mean(s_top1s)), 5),
                "perm8_per_seed_mrr25": [round(x, 5) for x in s_mrrs],
                "mass_matched_null_mrr25": mm_m["mrr25"],
                "mass_matched_null_top1": mm_m["top1"],
                "perm8_excess_over_exact_random_mrr25": round(mean_mrr - rand_b["random_mrr25_exact"], 5),
                "perm8_excess_over_1_over_K": round(mean_mrr - rand_b["random_1_over_K"], 5),
                "mass_null_excess_over_exact_random_mrr25": round(mm_m["mrr25"] - rand_b["random_mrr25_exact"], 5),
            }
        w13c1_perm_summary[s] = {
            "random_baseline": rand_b,
            "heads": heads_out,
        }

    # 3. Mass-matched null spectra across all 5 neural channels on enveda_0_4
    env_mis = [mi for mi in slice_mis["enveda_0_4"] if mi in ans_by_mi and mi in mol_spectra]
    env_meta = [m for m in mol_meta if int(m["mi"]) in set(env_mis)]
    mass_map_env = build_mass_matched_within_fold_mapping(env_meta)
    mols_env = mols[slice_masks["enveda_0_4"]].copy().reset_index(drop=True)
    env_pairs = {(m["dataset"], m["molecule_id"]) for m in env_meta}
    sh_env = sh[
        [(str(d), str(m)) in env_pairs for d, m in zip(sh["dataset"].astype(str), sh["molecule_id"].astype(str))]
    ].copy().reset_index(drop=True)
    mi_to_mid = {int(m["mi"]): str(m["molecule_id"]) for m in mol_meta}

    five_ch_null = run_5ch_mass_matched_null_enveda(
        mols_env,
        sh_env,
        mass_map_env,
        {mi: mass_h2[mi] for mi in env_mis},
        {mi: mass_h1[mi] for mi in env_mis},
        {mi: mass_h12[mi] for mi in env_mis},
        ans_by_mi,
        env_mis,
        mi_to_mid,
    )

    # Gate #72/T23 verdict on enveda_0_4: DROP if permuted-spectrum excess < +0.02 above random on enveda_0_4
    env_h12 = w13c1_perm_summary["enveda_0_4"]["heads"]["h12_75_25"]
    env_h2 = w13c1_perm_summary["enveda_0_4"]["heads"]["h2"]
    env_h1 = w13c1_perm_summary["enveda_0_4"]["heads"]["h1_bce"]
    max_excess_exact = max(
        env_h12["perm8_excess_over_exact_random_mrr25"],
        env_h2["perm8_excess_over_exact_random_mrr25"],
        env_h1["perm8_excess_over_exact_random_mrr25"],
    )
    t23_verdict = "GO" if max_excess_exact >= 0.02 else "DROP"

    print(
        f"[M5] enveda_0_4 exact_rand={w13c1_perm_summary['enveda_0_4']['random_baseline']['random_mrr25_exact']:.5f} "
        f"(1/K={w13c1_perm_summary['enveda_0_4']['random_baseline']['random_1_over_K']:.5f}) | "
        f"W13-C1 perm8 MRR@25: H1+H2={env_h12['perm8_mean_mrr25']:.5f}±{env_h12['perm8_std_mrr25']:.5f} "
        f"(excess={env_h12['perm8_excess_over_exact_random_mrr25']:+.5f}), "
        f"H2={env_h2['perm8_mean_mrr25']:.5f} (excess={env_h2['perm8_excess_over_exact_random_mrr25']:+.5f}), "
        f"H1={env_h1['perm8_mean_mrr25']:.5f} (excess={env_h1['perm8_excess_over_exact_random_mrr25']:+.5f}) "
        f"-> T23 (#72): {t23_verdict}",
        flush=True,
    )

    report = {
        "schema": "w14_t04_m5_permuted_control/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "seeds": list(SEEDS),
        "w13c1_permuted_control": w13c1_perm_summary,
        "five_channel_mass_matched_null_enveda": five_ch_null,
        "five_channel_true_within_shortlist_spearman": spearman_true,
        "gate_rule": "DROP #72/T23 subtraction if W13-C1 permuted-spectrum MRR@25 excess < +0.02 above random on enveda_0_4",
        "enveda_max_w13c1_excess_over_exact_random_mrr25": round(max_excess_exact, 5),
        "t23_verdict": t23_verdict,
    }
    out_path = OUT_DIR / "m5_permuted_control.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"[M5] Wrote {out_path} in {report['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
