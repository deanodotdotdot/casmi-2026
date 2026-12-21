"""Idea #65 0-CU Kill-Test: Consensus(GLACIER v2, ISDB v5.0.0 10/20/40 eV) Domain-AUC & Real-Cosine Check.

Reuses W8-E Audit 4's exact 81-spectrum dev04 domain-gap audit set and evaluation
methodology (`pipeline/results/wave8_diag_and_w9_gates/audit4_glacier_v2_pregate.py`).

Kill gates (Idea #65):
  1. Linear sim-vs-real domain AUC must drop from 0.9555 to < 0.90
  2. Real-spectrum Ranker v2 B EMA cosine must beat 0.6373

Strictly dev folds 0-4 only (zero CASMI files read, 0 CU, CPU only).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.flare import scorer as fl_sc
from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank import fingerprint as FP
from pipeline.paths import INPUTS
from scripts.build_isdb_v5 import IsdbV5Store

torch.set_num_threads(1)


def _load_glacier_v2_sims(adduct_dir: Path, needed_keys: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in sorted(glob.glob(str(adduct_dir / "part-*.parquet"))):
        df = pd.read_parquet(p, columns=["molecule_key", "mz", "intensity", "error"])
        df = df.loc[df["molecule_key"].astype(str).isin(needed_keys)]
        for k, mz, it, err in zip(df["molecule_key"].astype(str), df["mz"], df["intensity"], df["error"]):
            if err or k in out or mz is None or len(mz) == 0:
                continue
            out[k] = (np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64))
    return out


def _normalize_spec(mz: np.ndarray, it: np.ndarray, top_k: int = 100) -> tuple[np.ndarray, np.ndarray]:
    if mz.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mask = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    mz = mz[mask]
    it = it[mask]
    if mz.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if top_k > 0 and mz.size > top_k:
        idx = np.argpartition(it, -top_k)[-top_k:]
        mz = mz[idx]
        it = it[idx]
    order = np.argsort(mz)
    mz = mz[order]
    it = it[order]
    m = float(it.max())
    if m > 0.0:
        it = it / m
    return mz.astype(np.float64), it.astype(np.float64)


def merge_weighted_spectra(
    specs: Sequence[tuple[np.ndarray, np.ndarray, float]],
    tol_da: float = 0.02,
    top_k: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge multiple spectra (mz, it, weight) by clustering peaks within tol_da."""
    all_mz: list[float] = []
    all_it: list[float] = []
    for mz, it, w in specs:
        if mz is None or len(mz) == 0 or w <= 0.0:
            continue
        mz_n, it_n = _normalize_spec(np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64), top_k=0)
        if mz_n.size == 0:
            continue
        all_mz.extend(mz_n.tolist())
        all_it.extend((it_n * w).tolist())
    if not all_mz:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mz_arr = np.asarray(all_mz, dtype=np.float64)
    it_arr = np.asarray(all_it, dtype=np.float64)
    order = np.argsort(mz_arr)
    mz_arr = mz_arr[order]
    it_arr = it_arr[order]

    out_mz: list[float] = []
    out_it: list[float] = []
    cur_mz_w = mz_arr[0] * it_arr[0]
    cur_it = it_arr[0]
    cur_anchor = mz_arr[0]
    for m, v in zip(mz_arr[1:], it_arr[1:]):
        if m - cur_anchor <= tol_da:
            cur_mz_w += m * v
            cur_it += v
        else:
            out_mz.append(cur_mz_w / max(1e-12, cur_it))
            out_it.append(cur_it)
            cur_mz_w = m * v
            cur_it = v
            cur_anchor = m
    out_mz.append(cur_mz_w / max(1e-12, cur_it))
    out_it.append(cur_it)
    return _normalize_spec(np.asarray(out_mz, dtype=np.float64), np.asarray(out_it, dtype=np.float64), top_k=top_k)


def consensus_geomean(
    mz_a: np.ndarray,
    it_a: np.ndarray,
    mz_b: np.ndarray,
    it_b: np.ndarray,
    tol_da: float = 0.02,
    fallback_to_a: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Peak-intersection geometric mean sqrt(I_a * I_b) for peaks matched within tol_da."""
    mz_a, it_a = _normalize_spec(mz_a, it_a, top_k=0)
    mz_b, it_b = _normalize_spec(mz_b, it_b, top_k=0)
    if mz_a.size == 0 or mz_b.size == 0:
        return (mz_a, it_a) if fallback_to_a else (np.empty(0), np.empty(0))

    out_mz: list[float] = []
    out_it: list[float] = []
    j = 0
    nb = mz_b.size
    for ma, ia in zip(mz_a, it_a):
        while j < nb and mz_b[j] < ma - tol_da:
            j += 1
        best_ib = 0.0
        best_mb = ma
        k = j
        while k < nb and mz_b[k] <= ma + tol_da:
            if it_b[k] > best_ib:
                best_ib = float(it_b[k])
                best_mb = float(mz_b[k])
            k += 1
        if best_ib > 0.0:
            out_mz.append(0.5 * (float(ma) + best_mb))
            out_it.append(float(np.sqrt(float(ia) * best_ib)))

    if not out_mz:
        return (mz_a, it_a) if fallback_to_a else (np.empty(0), np.empty(0))
    return _normalize_spec(np.asarray(out_mz, dtype=np.float64), np.asarray(out_it, dtype=np.float64), top_k=100)


def consensus_soft_boost(
    mz_a: np.ndarray,
    it_a: np.ndarray,
    mz_b: np.ndarray,
    it_b: np.ndarray,
    alpha: float = 2.0,
    tol_da: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep GLACIER peaks and boost those confirmed by ISDB: I_a * (1 + alpha * I_b)."""
    mz_a, it_a = _normalize_spec(mz_a, it_a, top_k=0)
    mz_b, it_b = _normalize_spec(mz_b, it_b, top_k=0)
    if mz_a.size == 0 or mz_b.size == 0:
        return mz_a, it_a
    out_it = it_a.copy()
    j = 0
    nb = mz_b.size
    for idx_a, ma in enumerate(mz_a):
        while j < nb and mz_b[j] < ma - tol_da:
            j += 1
        best_ib = 0.0
        k = j
        while k < nb and mz_b[k] <= ma + tol_da:
            if it_b[k] > best_ib:
                best_ib = float(it_b[k])
            k += 1
        if best_ib > 0.0:
            out_it[idx_a] = it_a[idx_a] * (1.0 + alpha * best_ib)
    return _normalize_spec(mz_a, out_it, top_k=100)


def _eval_embeddings(
    real_embs: np.ndarray,
    sim_embs: np.ndarray,
    mol_embs: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    if mask is not None:
        real_embs = real_embs[mask]
        sim_embs = sim_embs[mask]
        mol_embs = mol_embs[mask]
    n = len(real_embs)
    if n == 0:
        return {"n": 0}
    cos_rs = np.sum(real_embs * sim_embs, axis=1)
    cos_rm = np.sum(real_embs * mol_embs, axis=1)
    cos_sm = np.sum(sim_embs * mol_embs, axis=1)

    mu_real = real_embs.mean(axis=0)
    mu_real /= max(1e-12, float(np.linalg.norm(mu_real)))
    mu_sim = sim_embs.mean(axis=0)
    mu_sim /= max(1e-12, float(np.linalg.norm(mu_sim)))
    centroid_cos = float(np.dot(mu_real, mu_sim))

    diff_dir = mu_sim - mu_real
    diff_dir /= max(1e-12, float(np.linalg.norm(diff_dir)))
    proj_real = real_embs @ diff_dir
    proj_sim = sim_embs @ diff_dir
    auc = float(np.mean(proj_sim[:, None] > proj_real[None, :]))

    rho = float(spearmanr(cos_rm, cos_sm).statistic) if n >= 5 else None
    return {
        "n": int(n),
        "ranker_domain_linear_auc_sim_vs_real": round(auc, 4),
        "ranker_centroid_cos_real_vs_sim": round(centroid_cos, 4),
        "ranker_cos_real_sim_mean": round(float(cos_rs.mean()), 4),
        "ranker_cos_real_mol_mean": round(float(cos_rm.mean()), 4),
        "ranker_cos_sim_mol_mean": round(float(cos_sm.mean()), 4),
        "ranker_sim_minus_real_mean": round(float((cos_sm - cos_rm).mean()), 4),
        "ranker_real_vs_sim_spearman": round(rho, 4) if rho is not None and np.isfinite(rho) else None,
        "passes_auc_lt_0_90": bool(auc < 0.90),
        "passes_cos_gt_0_6373": bool(float(cos_rs.mean()) > 0.6373),
        "passes_both_gates": bool(auc < 0.90 and float(cos_rs.mean()) > 0.6373),
    }


def run_idea65_killtest(store_dir: Path) -> dict[str, Any]:
    t0 = time.time()

    # Exact Audit 4 81-spectrum dev04 domain-gap set reconstruction
    cdir = DC.resolve_cube_dir(None)
    mols = pq.read_table(cdir / "molecules.parquet").to_pandas()
    dev = mols.loc[mols["is_dev04"].to_numpy(bool) & mols["dataset"].isin(DC.NP_DATASETS)].copy()
    DC.assert_no_casmi(dev["dataset"].astype(str).unique().tolist())
    dev["element_class"] = DC.molecule_element_classes(dev)

    base = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "key", "smiles", "formula_key", "is_answer"],
    ).to_pandas()
    ans = base.loc[base["is_answer"].to_numpy(bool)].drop_duplicates("molecule_id").set_index("molecule_id")
    dev = dev.loc[dev["molecule_id"].isin(ans.index)].copy()
    dev["ans_key"] = dev["molecule_id"].map(ans["key"]).astype(str)
    dev["ans_smiles"] = dev["molecule_id"].map(ans["smiles"]).astype(str)
    dev["ans_formula"] = dev["molecule_id"].map(ans["formula_key"]).astype(str)

    needed_keys = set(dev["ans_key"])
    sim_pos_mh = _load_glacier_v2_sims(INPUTS / "glacier_v2" / "simulations_pos" / "timsTOF" / "e35", needed_keys)
    sim_neg_mh = _load_glacier_v2_sims(INPUTS / "glacier_v2" / "simulations_neg" / "MH_neg" / "timsTOF" / "e35", needed_keys)
    sim_neg_fa = _load_glacier_v2_sims(INPUTS / "glacier_v2" / "simulations_neg" / "MFormate_neg" / "timsTOF" / "e35", needed_keys)

    pairs: list[dict[str, Any]] = []
    dev_meta = dev.set_index("molecule_id")
    for ds in DC.NP_DATASETS:
        ds_mids = set(dev.loc[dev["dataset"] == ds, "molecule_id"].astype(str))
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        t = pq.read_table(
            sp_path,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "instrument_type"],
        ).to_pandas()
        t = t.loc[t["molecule_id"].astype(str).isin(ds_mids)]
        seen_mol_add: set[tuple[str, str]] = set()
        for m, a, p, mz, it, ev, inst in zip(
            t["molecule_id"].astype(str), t["adduct"], t["precursor_mz"],
            t["ms2_mzs"], t["ms2_normalized_intensities"], t["collision_energy_ev"], t["instrument_type"],
        ):
            a_norm = norm_adduct(a)
            if a_norm not in ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-"):
                continue
            if (m, a_norm) in seen_mol_add:
                continue
            ak = str(dev_meta.loc[m, "ans_key"])
            if a_norm == "[M+H]+":
                sim = sim_pos_mh.get(ak)
            elif a_norm == "[M-H]-":
                sim = sim_neg_mh.get(ak)
            else:
                sim = sim_neg_fa.get(ak)
            if sim is None or mz is None or len(mz) == 0:
                continue
            seen_mol_add.add((m, a_norm))
            pairs.append({
                "molecule_id": m,
                "dataset": ds,
                "element_class": str(dev_meta.loc[m, "element_class"]),
                "adduct": a_norm,
                "precursor_mz": float(p),
                "real_mz": np.asarray(mz, dtype=np.float64),
                "real_it": np.asarray(it, dtype=np.float64),
                "glacier_mz": sim[0],
                "glacier_it": sim[1],
                "energy": ev,
                "instrument": str(inst) if inst is not None else "unknown",
                "ans_key": ak.upper()[:14],
                "ans_smiles": str(dev_meta.loc[m, "ans_smiles"]),
            })

    rng = np.random.default_rng(42)
    df_pairs = pd.DataFrame(pairs)
    kept_idx: list[int] = []
    for (add, cls), g in df_pairs.groupby(["adduct", "element_class"], sort=True):
        cap = len(g) if add == "[M+CH2O2-H]-" else 50
        idx_arr = g.index.to_numpy()
        if len(idx_arr) > cap:
            idx_arr = rng.choice(idx_arr, size=cap, replace=False)
        kept_idx.extend(idx_arr.tolist())
    df_sub = df_pairs.loc[sorted(kept_idx)].reset_index(drop=True)
    n = len(df_sub)

    # Lookup ISDB v5.0.0 10/20/40 eV spectra for all ans_keys
    store = IsdbV5Store(store_dir)
    isdb_map = store.lookup(df_sub["ans_key"].unique().tolist(), min_peaks=2)

    has_isdb = np.zeros(n, dtype=bool)
    isdb_10_20_40: list[tuple[np.ndarray, np.ndarray] | None] = []
    isdb_20_40: list[tuple[np.ndarray, np.ndarray] | None] = []
    isdb_40: list[tuple[np.ndarray, np.ndarray] | None] = []

    for i, row in df_sub.iterrows():
        ik = row["ans_key"]
        pol = "pos" if row["adduct"] == "[M+H]+" else ("neg" if row["adduct"] == "[M-H]-" else None)
        if pol is None:
            isdb_10_20_40.append(None)
            isdb_20_40.append(None)
            isdb_40.append(None)
            continue
        sp10 = isdb_map.get((ik, pol, 10))
        sp20 = isdb_map.get((ik, pol, 20))
        sp40 = isdb_map.get((ik, pol, 40))
        parts_all = [(sp[0], sp[1], 1.0) for sp in (sp10, sp20, sp40) if sp is not None]
        parts_20_40 = [(sp[0], sp[1], 1.0) for sp in (sp20, sp40) if sp is not None]
        if parts_all:
            has_isdb[i] = True
            isdb_10_20_40.append(merge_weighted_spectra(parts_all, tol_da=0.02, top_k=100))
            isdb_20_40.append(
                merge_weighted_spectra(parts_20_40, tol_da=0.02, top_k=100) if parts_20_40 else isdb_10_20_40[-1]
            )
            isdb_40.append((sp40[0].astype(np.float64), sp40[1].astype(np.float64)) if sp40 is not None else isdb_20_40[-1])
        else:
            isdb_10_20_40.append(None)
            isdb_20_40.append(None)
            isdb_40.append(None)

    # Build candidate spectrum lists for each consensus variant
    variants: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    def _build_variant(name: str, fn: Callable[[int], tuple[np.ndarray, np.ndarray]]) -> None:
        mzs, its = [], []
        for i in range(n):
            mz, it = fn(i)
            mzs.append(mz)
            its.append(it)
        variants[name] = (mzs, its)

    _build_variant("glacier_v2_only", lambda i: (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]))
    _build_variant(
        "isdb_10_20_40_sum",
        lambda i: isdb_10_20_40[i] if isdb_10_20_40[i] is not None else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )
    _build_variant(
        "isdb_20_40_sum",
        lambda i: isdb_20_40[i] if isdb_20_40[i] is not None else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )
    _build_variant(
        "isdb_40ev_only",
        lambda i: isdb_40[i] if isdb_40[i] is not None else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )
    _build_variant(
        "consensus_geomean_10_20_40",
        lambda i: consensus_geomean(df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i], *isdb_10_20_40[i])
        if isdb_10_20_40[i] is not None
        else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )
    _build_variant(
        "consensus_geomean_20_40",
        lambda i: consensus_geomean(df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i], *isdb_20_40[i])
        if isdb_20_40[i] is not None
        else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )
    _build_variant(
        "consensus_blend_50_50_20_40",
        lambda i: merge_weighted_spectra(
            [(df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i], 0.5), (isdb_20_40[i][0], isdb_20_40[i][1], 0.5)]
        )
        if isdb_20_40[i] is not None
        else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )
    _build_variant(
        "consensus_blend_70_30_20_40",
        lambda i: merge_weighted_spectra(
            [(df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i], 0.7), (isdb_20_40[i][0], isdb_20_40[i][1], 0.3)]
        )
        if isdb_20_40[i] is not None
        else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )
    _build_variant(
        "consensus_blend_30_70_20_40",
        lambda i: merge_weighted_spectra(
            [(df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i], 0.3), (isdb_20_40[i][0], isdb_20_40[i][1], 0.7)]
        )
        if isdb_20_40[i] is not None
        else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )
    _build_variant(
        "consensus_soft_boost_20_40",
        lambda i: consensus_soft_boost(df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i], *isdb_20_40[i], alpha=2.0)
        if isdb_20_40[i] is not None
        else (df_sub["glacier_mz"].iloc[i], df_sub["glacier_it"].iloc[i]),
    )

    # Embed real spectra & molecules once with Ranker v2 B EMA
    ranker = contrastive.Ranker(
        INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt",
        threads=1,
        device="cpu",
        log=lambda *a: None,
    )
    real_embs = ranker.embed_spectra(
        df_sub["real_mz"].tolist(),
        df_sub["real_it"].tolist(),
        df_sub["precursor_mz"].to_numpy(np.float64),
        df_sub["adduct"].tolist(),
        df_sub["instrument"].tolist(),
        df_sub["energy"].tolist(),
        batch_size=64,
    )
    uniq_smis = sorted(set(df_sub["ans_smiles"].tolist()))
    smi_to_i = {s: i for i, s in enumerate(uniq_smis)}
    sp_fp = FP.fingerprints(uniq_smis, processes=1)
    dense_fp = np.stack(
        [
            FP.densify(
                sp_fp.idx[sp_fp.offsets[i] : sp_fp.offsets[i + 1]],
                sp_fp.cnt[sp_fp.offsets[i] : sp_fp.offsets[i + 1]],
            )
            for i in range(len(uniq_smis))
        ],
        axis=0,
    )
    mol_embs_uniq = ranker.embed_dense(dense_fp, batch_size=256)
    mol_embs = np.stack([mol_embs_uniq[smi_to_i[s]] for s in df_sub["ans_smiles"]], axis=0)

    variant_results: dict[str, Any] = {}
    for vname, (vmzs, vits) in variants.items():
        sim_embs = ranker.embed_spectra(
            vmzs,
            vits,
            df_sub["precursor_mz"].to_numpy(np.float64),
            df_sub["adduct"].tolist(),
            ["timsTOF"] * n,
            [35.0] * n,
            batch_size=64,
        )
        variant_results[vname] = {
            "all_81": _eval_embeddings(real_embs, sim_embs, mol_embs, mask=None),
            "isdb_covered_subset": _eval_embeddings(real_embs, sim_embs, mol_embs, mask=has_isdb),
        }
    del ranker

    # Determine best variant on all_81 and on isdb_covered_subset
    consensus_names = [k for k in variant_results if k != "glacier_v2_only"]
    best_all81_auc = min(consensus_names, key=lambda k: variant_results[k]["all_81"]["ranker_domain_linear_auc_sim_vs_real"])
    best_all81_cos = max(consensus_names, key=lambda k: variant_results[k]["all_81"]["ranker_cos_real_sim_mean"])
    any_pass_both_all81 = any(variant_results[k]["all_81"]["passes_both_gates"] for k in consensus_names)
    any_pass_both_covered = any(variant_results[k]["isdb_covered_subset"]["passes_both_gates"] for k in consensus_names)

    verdict = "GO" if any_pass_both_all81 else ("CONDITIONAL_CHECK" if any_pass_both_covered else "KILL")

    return {
        "schema_version": "idea65_killtest/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "store_dir": str(store_dir),
        "n_paired_spectra": int(n),
        "n_isdb_covered_ge2_peaks": int(has_isdb.sum()),
        "isdb_coverage_rate_on_81": round(float(has_isdb.mean()), 4),
        "kill_gates": {
            "baseline_auc": 0.9555,
            "target_auc_lt": 0.90,
            "baseline_real_sim_cos": 0.6373,
            "target_real_sim_cos_gt": 0.6373,
        },
        "variants": variant_results,
        "summary": {
            "best_all81_by_auc": {
                "variant": best_all81_auc,
                **variant_results[best_all81_auc]["all_81"],
            },
            "best_all81_by_cos": {
                "variant": best_all81_cos,
                **variant_results[best_all81_cos]["all_81"],
            },
            "any_variant_passes_both_all81": any_pass_both_all81,
            "any_variant_passes_both_covered_subset": any_pass_both_covered,
            "verdict": verdict,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Idea #65 0-CU domain-AUC & real-cosine kill-test.")
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    res = run_idea65_killtest(args.store_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(f"[Idea #65 Kill-Test] Done in {res['elapsed_s']}s | ISDB covered: {res['n_isdb_covered_ge2_peaks']}/{res['n_paired_spectra']} ({res['isdb_coverage_rate_on_81']:.1%})")
    print(f"  Verdict: {res['summary']['verdict']}")
    for k, v in res["variants"].items():
        a = v["all_81"]
        c = v["isdb_covered_subset"]
        print(
            f"  {k:28s} | all81: AUC={a['ranker_domain_linear_auc_sim_vs_real']:.4f} cos={a['ranker_cos_real_sim_mean']:.4f} "
            f"| cov({c['n']}): AUC={c['ranker_domain_linear_auc_sim_vs_real']:.4f} cos={c['ranker_cos_real_sim_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
