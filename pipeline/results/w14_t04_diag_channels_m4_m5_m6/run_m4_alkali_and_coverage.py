"""M4 Diagnostics: W13-C1 standalone MRR@25 on 38 no-GLACIER alkali mols (#73/T11 gate)
and #77/T30 0-CU measured same-adduct structural-relative coverage kill-test.

STRICT ZERO-CASMI INVARIANT:
  - Calls `dev04_cube.assert_no_casmi(...)` on all datasets.
  - Never reads `build/evaluation/casmi*` or `fold == "external_check"`.
  - Records `casmi_files_read = 0`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track3_w13c_subformula_ranker import cube_hook  # noqa: E402

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path(__file__).resolve().parent
W13C1_SCORES_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
COMBINED_PATH = INPUTS / "clean" / "combined.parquet"


def _fp_chunk_worker(smis: list[str]) -> np.ndarray:
    """Compute packed uint8 (N, 256) Morgan r=2 2048-bit fingerprints (zeros for invalid SMILES)."""
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smis), 256), dtype=np.uint8)
    for i, smi in enumerate(smis):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            bits = gen.GetFingerprintAsNumPy(mol)
            out[i] = np.packbits(bits)
    return out


def _compute_packed_fps_parallel(smis: list[str], n_workers: int = 4) -> np.ndarray:
    if not smis:
        return np.zeros((0, 256), dtype=np.uint8)
    chunk_sz = max(1, (len(smis) + n_workers * 8 - 1) // (n_workers * 8))
    chunks = [smis[i : i + chunk_sz] for i in range(0, len(smis), chunk_sz)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_fp_chunk_worker, chunks))
    return np.concatenate(parts, axis=0)


def _bulk_max_tanimoto_torch(
    q_packed: np.ndarray,
    q_keys: list[str],
    r_packed: np.ndarray,
    r_iks: list[str],
    *,
    q_block: int = 1024,
    r_block: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact max Tanimoto (all unbanned & strictly non-self IK14) via blocked float32 SGEMM."""
    n_q = len(q_keys)
    n_r = len(r_iks)
    max_all = np.zeros(n_q, dtype=np.float32)
    max_ns = np.zeros(n_q, dtype=np.float32)
    if n_q == 0 or n_r == 0:
        return max_all, max_ns

    r_ik_to_idx: dict[str, int] = {ik: i for i, ik in enumerate(r_iks)}
    q_self_idx = np.array([r_ik_to_idx.get(k[:14], -1) for k in q_keys], dtype=np.int64)

    with torch.inference_mode():
        for r0 in range(0, n_r, r_block):
            r1 = min(n_r, r0 + r_block)
            r_bits = np.unpackbits(r_packed[r0:r1], axis=1).astype(np.float32)
            r_t = torch.from_numpy(r_bits)  # (Rb, 2048)
            r_sum = r_t.sum(dim=1)  # (Rb,)
            r_t_T = r_t.T.contiguous()  # (2048, Rb)

            for q0 in range(0, n_q, q_block):
                q1 = min(n_q, q0 + q_block)
                q_bits = np.unpackbits(q_packed[q0:q1], axis=1).astype(np.float32)
                q_t = torch.from_numpy(q_bits)  # (Qb, 2048)
                q_sum = q_t.sum(dim=1)  # (Qb,)

                inter = torch.mm(q_t, r_t_T)  # (Qb, Rb)
                denom = (q_sum.unsqueeze(1) + r_sum.unsqueeze(0) - inter).clamp_(min=1.0)
                tan = inter.div_(denom)

                blk_all = tan.max(dim=1).values.numpy()
                np.maximum(max_all[q0:q1], blk_all, out=max_all[q0:q1])

                # Mask exact self-IK14 matches inside this r-block
                self_loc = q_self_idx[q0:q1]
                in_blk = (self_loc >= r0) & (self_loc < r1)
                if in_blk.any():
                    rows_hit = np.flatnonzero(in_blk)
                    cols_hit = self_loc[rows_hit] - r0
                    tan[torch.from_numpy(rows_hit), torch.from_numpy(cols_hit)] = -1.0
                    blk_ns = tan.max(dim=1).values.clamp_(min=0.0).numpy()
                else:
                    blk_ns = blk_all
                np.maximum(max_ns[q0:q1], blk_ns, out=max_ns[q0:q1])
    return max_all, max_ns


def _eval_standalone_mrr(
    sub_df: pd.DataFrame,
    score_col: str,
    truth: dict[str, set[str]],
    cut: int = 25,
) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    """Compute per-molecule RR@25 and Top-1 matching eval_w11_multiplex.py."""
    per_mol_rr: dict[tuple[str, str], float] = {}
    top1_hits: list[float] = []
    for (ds, mid), grp in sub_df.groupby(["dataset", "molecule_id"], sort=False):
        tkeys = truth.get(str(mid), set())
        if not tkeys:
            continue
        vals = grp[score_col].to_numpy(dtype=np.float64)
        ord_idx = np.argsort(-np.where(np.isfinite(vals), vals, -1e9), kind="mergesort")
        top_keys = grp["key"].iloc[ord_idx[:cut]].tolist()
        rr = 0.0
        for rk, k in enumerate(top_keys, start=1):
            if k in tkeys:
                rr = 1.0 / rk
                break
        per_mol_rr[(str(ds), str(mid))] = rr
        top1_hits.append(1.0 if rr == 1.0 else 0.0)
    vals_arr = np.array(list(per_mol_rr.values()), dtype=np.float64)
    return (
        {
            "n_molecules": len(per_mol_rr),
            "mrr25": round(float(vals_arr.mean()) if len(vals_arr) else 0.0, 5),
            "top1": round(float(np.mean(top1_hits)) if top1_hits else 0.0, 5),
        },
        per_mol_rr,
    )


def _paired_bootstrap_ci(
    a: dict[tuple[str, str], float],
    b: dict[tuple[str, str], float],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    keys = sorted(set(a.keys()) & set(b.keys()))
    va = np.array([a[k] for k in keys], dtype=np.float64)
    vb = np.array([b[k] for k in keys], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": len(keys),
        "diff": round(float(diff.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
        "ties": int((np.abs(diff) <= 1e-12).sum()),
    }


def _summarize_coverage(
    cand_df: pd.DataFrame,
    mol_adducts: dict[tuple[str, str], list[str]],
    tan_lookup: dict[tuple[str, str], tuple[float, float]],
    *,
    alkali_only: bool = False,
) -> dict[str, Any]:
    """Compute candidate-level and molecule-level relative-spectrum coverage."""
    n_cands = 0
    n_ans = 0
    cand_max_all: list[float] = []
    cand_max_nonself: list[float] = []
    ans_max_all: list[float] = []
    ans_max_nonself: list[float] = []
    mol_fracs_all_60: list[float] = []
    mol_fracs_nonself_60: list[float] = []
    mol_any_all_60 = 0
    mol_any_nonself_60 = 0
    n_mols = 0

    for (ds, mid), grp in cand_df.groupby(["dataset", "molecule_id"], sort=False):
        adds = mol_adducts.get((str(ds), str(mid)), [])
        if alkali_only:
            adds = [a for a in adds if a in ("[M+Na]+", "[M+K]+")]
        if not adds:
            continue
        n_mols += 1
        m_all: list[float] = []
        m_ns: list[float] = []
        for k, is_ans in zip(grp["key"].astype(str), grp["is_answer"].astype(bool)):
            best_all = 0.0
            best_ns = 0.0
            for a in adds:
                t_all, t_ns = tan_lookup.get((a, k), (0.0, 0.0))
                if t_all > best_all:
                    best_all = t_all
                if t_ns > best_ns:
                    best_ns = t_ns
            n_cands += 1
            cand_max_all.append(best_all)
            cand_max_nonself.append(best_ns)
            m_all.append(best_all)
            m_ns.append(best_ns)
            if is_ans:
                n_ans += 1
                ans_max_all.append(best_all)
                ans_max_nonself.append(best_ns)
        m_all_arr = np.asarray(m_all, dtype=np.float64)
        m_ns_arr = np.asarray(m_ns, dtype=np.float64)
        mol_fracs_all_60.append(float((m_all_arr >= 0.60).mean()))
        mol_fracs_nonself_60.append(float((m_ns_arr >= 0.60).mean()))
        if (m_all_arr >= 0.60).any():
            mol_any_all_60 += 1
        if (m_ns_arr >= 0.60).any():
            mol_any_nonself_60 += 1

    arr_all = np.asarray(cand_max_all, dtype=np.float64)
    arr_ns = np.asarray(cand_max_nonself, dtype=np.float64)
    ans_all = np.asarray(ans_max_all, dtype=np.float64)
    ans_ns = np.asarray(ans_max_nonself, dtype=np.float64)

    def _pct(a: np.ndarray, thr: float) -> float:
        return round(100.0 * float((a >= thr).mean()), 2) if len(a) else 0.0

    return {
        "n_molecules": n_mols,
        "n_candidates": n_cands,
        "n_answer_candidates": n_ans,
        "cand_cov_ge_0_60_pct_all_unbanned": _pct(arr_all, 0.60),
        "cand_cov_ge_0_60_pct_nonself": _pct(arr_ns, 0.60),
        "cand_cov_ge_0_50_pct_nonself": _pct(arr_ns, 0.50),
        "cand_cov_ge_0_70_pct_nonself": _pct(arr_ns, 0.70),
        "cand_median_max_tanimoto_nonself": round(float(np.median(arr_ns)), 4) if len(arr_ns) else 0.0,
        "ans_cov_ge_0_60_pct_all_unbanned": _pct(ans_all, 0.60),
        "ans_cov_ge_0_60_pct_nonself": _pct(ans_ns, 0.60),
        "mol_mean_cand_cov_ge_0_60_pct_all_unbanned": round(100.0 * float(np.mean(mol_fracs_all_60)), 2) if mol_fracs_all_60 else 0.0,
        "mol_mean_cand_cov_ge_0_60_pct_nonself": round(100.0 * float(np.mean(mol_fracs_nonself_60)), 2) if mol_fracs_nonself_60 else 0.0,
        "mol_any_cand_ge_0_60_pct_all_unbanned": round(100.0 * mol_any_all_60 / n_mols, 2) if n_mols else 0.0,
        "mol_any_cand_ge_0_60_pct_nonself": round(100.0 * mol_any_nonself_60 / n_mols, 2) if n_mols else 0.0,
    }


def main() -> int:
    t0 = time.monotonic()
    cdir = DC.resolve_cube_dir()
    _, mols, base, chs = DC.load_cube(
        cdir,
        channels=["iceberg_backfill", "ranker_ens4", "flare_v1_v2", "lib_t1a"],
    )
    DC.assert_no_casmi(mols["dataset"].unique().tolist())
    DC.assert_no_casmi(base["dataset"].unique().tolist())

    # Strictly exclude fold == "external_check" (keep only folds 0..4)
    dev_mols_mask = mols["fold"].astype(str).isin({"0", "1", "2", "3", "4"})
    mols = mols[dev_mols_mask].copy().reset_index(drop=True)
    dev_mol_pairs = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))

    # Load W13-C1 saved dev04 scores and verify alignment with cube_hook._load_z_scores
    w13_df = pq.read_table(W13C1_SCORES_PATH).to_pandas()
    DC.assert_no_casmi(w13_df["dataset"].unique().tolist())
    assert len(w13_df) == len(base), f"Row mismatch: {len(w13_df)} vs {len(base)}"
    assert (w13_df["dataset"].to_numpy() == base["dataset"].to_numpy()).all()
    assert (w13_df["molecule_id"].to_numpy() == base["molecule_id"].to_numpy()).all()
    assert (w13_df["key"].to_numpy() == base["key"].to_numpy()).all()
    assert (w13_df["orig_row"].to_numpy() == base["orig_row"].to_numpy()).all()

    hook_z = cube_hook._load_z_scores(W13C1_SCORES_PATH)

    # Identify exact 38 no-GLACIER molecules (matching eval_w11_multiplex.py, folds 0..4 only)
    in_dev_row = np.array(
        [(str(d), str(m)) in dev_mol_pairs for d, m in zip(base["dataset"].astype(str), base["molecule_id"].astype(str))],
        dtype=bool,
    )
    sl_mask = base["in_shortlist"].to_numpy(dtype=bool) & in_dev_row
    sh = base[sl_mask].copy()
    sh["iceberg_hybrid"] = chs["iceberg_backfill"]["iceberg_hybrid"].to_numpy(dtype=np.float64)[sl_mask]
    sh["ranker_ens4"] = chs["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)[sl_mask]
    sh["flare_v2"] = chs["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)[sl_mask]
    sh["lib_noref_t1a"] = chs["lib_t1a"]["lib_noref_t1a"].to_numpy(dtype=np.float64)[sl_mask]

    for col in ("h2", "h1_bce", "h1_tani", "h12_blend", "z_h2", "z_h1_bce", "z_h1_tani", "z_h12_blend"):
        sh[col] = w13_df[col].to_numpy(dtype=np.float64)[sl_mask]
    sh["z_h75_25"] = 0.75 * sh["z_h2"] + 0.25 * sh["z_h1_bce"]

    mol_has_g2 = sh.groupby(["dataset", "molecule_id"])["has_glacier"].any()
    no_g2_idx = set(mol_has_g2[~mol_has_g2].index.tolist())
    assert len(no_g2_idx) == 38, f"Expected 38 no_g2 molecules, got {len(no_g2_idx)}"

    no_g2_mask = [
        (str(d), str(m)) in no_g2_idx
        for d, m in zip(sh["dataset"].astype(str), sh["molecule_id"].astype(str))
    ]
    sub38 = sh[no_g2_mask].copy()

    # Cross-check cube_hook._load_z_scores on all 38 molecules
    max_hook_diff = 0.0
    for r in sub38.itertuples(index=False):
        zh2_h, zh1_h = hook_z[str(r.dataset)][(str(r.molecule_id), str(r.key), int(r.orig_row))]
        max_hook_diff = max(max_hook_diff, abs(zh2_h - float(r.z_h2)), abs(zh1_h - float(r.z_h1_bce)))
    assert max_hook_diff < 1e-12, f"cube_hook z-score mismatch: {max_hook_diff}"

    all_ds = tuple(sorted(sub38["dataset"].unique().tolist()))
    truth = J._load_truth_keys(all_ds, base=base)

    # Part 1: Standalone MRR@25 on 38 no-GLACIER molecules
    score_cols = {
        "iceberg_backfill": "iceberg_hybrid",
        "w13c1_h1_bce": "h1_bce",
        "w13c1_h1_tani": "h1_tani",
        "w13c1_h2": "h2",
        "w13c1_h12_blend": "h12_blend",
        "w13c1_z_h75_25": "z_h75_25",
        "ranker_ens4": "ranker_ens4",
        "flare_v2": "flare_v2",
        "lib_noref_t1a": "lib_noref_t1a",
    }
    standalone_all38: dict[str, Any] = {}
    per_mol_rr_map: dict[str, dict[tuple[str, str], float]] = {}
    for label, col in score_cols.items():
        stats, pm = _eval_standalone_mrr(sub38, col, truth, cut=25)
        standalone_all38[label] = stats
        per_mol_rr_map[label] = pm

    iceberg_mrr = standalone_all38["iceberg_backfill"]["mrr25"]
    assert abs(iceberg_mrr - 0.10519) < 1e-5, f"ICEBERG baseline mismatch: {iceberg_mrr} vs 0.10519"

    paired_vs_iceberg: dict[str, Any] = {}
    per_ds_38: dict[str, dict[str, Any]] = {}
    for label in score_cols:
        if label != "iceberg_backfill":
            paired_vs_iceberg[label] = _paired_bootstrap_ci(
                per_mol_rr_map[label], per_mol_rr_map["iceberg_backfill"]
            )
    for ds in all_ds:
        sub_ds = sub38[sub38["dataset"] == ds]
        per_ds_38[ds] = {}
        for label, col in score_cols.items():
            st, _ = _eval_standalone_mrr(sub_ds, col, truth, cut=25)
            per_ds_38[ds][label] = st

    best_w13c1_label = max(
        ("w13c1_h1_bce", "w13c1_h1_tani", "w13c1_h2", "w13c1_h12_blend", "w13c1_z_h75_25"),
        key=lambda k: standalone_all38[k]["mrr25"],
    )
    best_w13c1_mrr = standalone_all38[best_w13c1_label]["mrr25"]
    t11_verdict = "GO" if best_w13c1_mrr > 0.10519 else "DROP"

    print(
        f"[M4 Part 1] 38 no-GLACIER mols: ICEBERG={iceberg_mrr:.5f} | "
        f"W13-C1 H1_bce={standalone_all38['w13c1_h1_bce']['mrr25']:.5f}, "
        f"H1_tani={standalone_all38['w13c1_h1_tani']['mrr25']:.5f}, "
        f"H2={standalone_all38['w13c1_h2']['mrr25']:.5f}, "
        f"H1+H2(h12)={standalone_all38['w13c1_h12_blend']['mrr25']:.5f}, "
        f"H1+H2(75/25)={standalone_all38['w13c1_z_h75_25']['mrr25']:.5f} -> T11 (#73): {t11_verdict}",
        flush=True,
    )

    # Part 2: #77/T30 0-CU measured same-adduct structural-relative coverage kill-test
    banned_keys, ban_stats = collect_banned_keys(
        ROOT,
        include_dev04=True,
        include_final_slice=True,
        include_frozen_excludes=True,
    )
    assert ban_stats.get("casmi_files_read", 0) == 0
    banned_ik14 = {k[:14] for k in banned_keys}

    # Build mol -> adducts list from molecules.parquet
    mol_adducts: dict[tuple[str, str], list[str]] = {}
    for d, m, acsv in zip(
        mols["dataset"].astype(str),
        mols["molecule_id"].astype(str),
        mols["adducts_csv"].fillna("").astype(str),
    ):
        mol_adducts[(d, m)] = [x.strip() for x in acsv.split(",") if x.strip()]

    # Identify np_cho molecules using judge.build_slice_masks
    slice_masks = J.build_slice_masks(mols, tier="dev04")
    np_cho_mols = set(
        zip(
            mols.loc[slice_masks["np_cho"], "dataset"].astype(str),
            mols.loc[slice_masks["np_cho"], "molecule_id"].astype(str),
        )
    )
    np_cho_mask = [
        (str(d), str(m)) in np_cho_mols
        for d, m in zip(sh["dataset"].astype(str), sh["molecule_id"].astype(str))
    ]
    sub_np_cho = sh[np_cho_mask].copy()

    # Determine all required adducts across sub38 and sub_np_cho
    needed_adducts: set[str] = set()
    for pair in no_g2_idx | np_cho_mols:
        needed_adducts.update(mol_adducts.get(pair, []))
    print(f"[M4 Part 2] Needed adducts ({len(needed_adducts)}): {sorted(needed_adducts)}", flush=True)

    # Load combined.parquet filtered to needed adducts & unbanned IK14s
    comb = pq.read_table(
        COMBINED_PATH,
        columns=["adduct", "inchikey14", "normalized_smiles"],
    ).to_pandas()
    comb = comb[comb["adduct"].isin(needed_adducts)].copy()
    comb = comb[~comb["inchikey14"].astype(str).isin(banned_ik14)].copy()
    comb = comb.dropna(subset=["inchikey14", "normalized_smiles"])
    comb = comb.drop_duplicates(subset=["adduct", "inchikey14"])

    ref_smiles_by_adduct: dict[str, list[tuple[str, str]]] = {}
    ref_counts_by_adduct: dict[str, int] = {}
    for add, grp in comb.groupby("adduct", sort=False):
        pairs = list(zip(grp["inchikey14"].astype(str), grp["normalized_smiles"].astype(str)))
        ref_smiles_by_adduct[str(add)] = pairs
        ref_counts_by_adduct[str(add)] = len(pairs)
    print(f"[M4 Part 2] Unbanned ref unique IK14s by adduct: {ref_counts_by_adduct}", flush=True)

    # Collect unique (adduct, cand_key, smi) grouped by adduct across both sub38 and sub_np_cho
    unique_queries_by_adduct: dict[str, dict[str, str]] = {}
    all_q_smis_set: set[str] = set()
    for df_part in (sub38, sub_np_cho):
        for d, m, k, s in zip(
            df_part["dataset"].astype(str),
            df_part["molecule_id"].astype(str),
            df_part["key"].astype(str),
            df_part["smiles"].astype(str),
        ):
            for add in mol_adducts.get((d, m), []):
                amap = unique_queries_by_adduct.setdefault(add, {})
                if k not in amap:
                    amap[k] = s
                    all_q_smis_set.add(s)

    n_total_q = sum(len(v) for v in unique_queries_by_adduct.values())
    print(f"[M4 Part 2] Computing Morgan r=2 2048-bit FPs for {len(all_q_smis_set):,} unique query SMILES ({n_total_q:,} pairs)...", flush=True)
    t_fp = time.monotonic()
    q_smis_list = sorted(all_q_smis_set)
    q_smi_to_idx = {s: i for i, s in enumerate(q_smis_list)}
    q_fps_all = _compute_packed_fps_parallel(q_smis_list, n_workers=4)

    # Also compute unique reference SMILES FPs once across all adducts
    all_r_smis_set: set[str] = {s for pairs in ref_smiles_by_adduct.values() for _, s in pairs}
    r_smis_list = sorted(all_r_smis_set)
    r_smi_to_idx = {s: i for i, s in enumerate(r_smis_list)}
    print(f"[M4 Part 2] Computing Morgan r=2 2048-bit FPs for {len(r_smis_list):,} unique unbanned ref SMILES...", flush=True)
    r_fps_all = _compute_packed_fps_parallel(r_smis_list, n_workers=4)
    print(f"[M4 Part 2] Fingerprinting done in {time.monotonic() - t_fp:.1f}s; running blocked SGEMM Tanimoto...", flush=True)

    tan_lookup: dict[tuple[str, str], tuple[float, float]] = {}
    for add in sorted(unique_queries_by_adduct.keys()):
        q_dict = unique_queries_by_adduct[add]
        q_keys = list(q_dict.keys())
        q_idxs = np.array([q_smi_to_idx[q_dict[k]] for k in q_keys], dtype=np.int64)
        q_packed = q_fps_all[q_idxs]

        r_pairs = ref_smiles_by_adduct.get(add, [])
        if not r_pairs:
            for k in q_keys:
                tan_lookup[(add, k)] = (0.0, 0.0)
            continue
        r_iks = [ik for ik, _ in r_pairs]
        r_idxs = np.array([r_smi_to_idx[s] for _, s in r_pairs], dtype=np.int64)
        r_packed = r_fps_all[r_idxs]

        t_a = time.monotonic()
        m_all, m_ns = _bulk_max_tanimoto_torch(q_packed, q_keys, r_packed, r_iks)
        for k, va, vn in zip(q_keys, m_all, m_ns):
            tan_lookup[(add, k)] = (float(va), float(vn))
        print(f"  adduct {add:15s}: {len(q_keys):6d} q x {len(r_iks):6d} ref in {time.monotonic() - t_a:.1f}s", flush=True)

    cov_38_all_adds = _summarize_coverage(sub38, mol_adducts, tan_lookup, alkali_only=False)
    cov_38_alkali_only = _summarize_coverage(sub38, mol_adducts, tan_lookup, alkali_only=True)
    cov_np_cho = _summarize_coverage(sub_np_cho, mol_adducts, tan_lookup, alkali_only=False)

    # Per-dataset breakdown for 38 Na/K
    cov_38_by_ds = {
        ds: _summarize_coverage(sub38[sub38["dataset"] == ds], mol_adducts, tan_lookup, alkali_only=True)
        for ds in all_ds
    }

    t30_nak_cov = cov_38_alkali_only["cand_cov_ge_0_60_pct_nonself"]
    t30_verdict = "GO" if t30_nak_cov >= 50.0 else "DROP"

    print(
        f"[M4 Part 2] #77/T30 Coverage (Tanimoto>=0.60, non-self unbanned): "
        f"38 Na/K (alkali adducts)={t30_nak_cov:.2f}% (all_unbanned={cov_38_alkali_only['cand_cov_ge_0_60_pct_all_unbanned']:.2f}%, "
        f"all_query_adducts={cov_38_all_adds['cand_cov_ge_0_60_pct_nonself']:.2f}%) | "
        f"np_cho={cov_np_cho['cand_cov_ge_0_60_pct_nonself']:.2f}% (all_unbanned={cov_np_cho['cand_cov_ge_0_60_pct_all_unbanned']:.2f}%) "
        f"-> T30 (#77 Na/K): {t30_verdict}",
        flush=True,
    )

    report = {
        "schema": "w14_t04_m4_alkali_coverage/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "m4_part1_38_no_g2_standalone": {
            "n_no_g2_molecules": 38,
            "n_shortlist_rows": int(len(sub38)),
            "cube_hook_zscore_max_abs_diff": max_hook_diff,
            "iceberg_backfill_ref_mrr25": 0.10519,
            "standalone_all38": standalone_all38,
            "paired_bootstrap_vs_iceberg": paired_vs_iceberg,
            "per_dataset": per_ds_38,
            "best_w13c1_head": best_w13c1_label,
            "best_w13c1_mrr25": best_w13c1_mrr,
            "gate_rule": "DROP #73/T11 if standalone W13-C1 MRR@25 <= 0.10519",
            "t11_verdict": t11_verdict,
        },
        "m4_part2_77_relative_coverage": {
            "fp_spec": "Morgan radius=2, 2048-bit (RDKit GetMorganGenerator)",
            "tanimoto_threshold": 0.60,
            "banned_stats": ban_stats,
            "unbanned_ref_unique_ik14_by_adduct": ref_counts_by_adduct,
            "no_g2_38_alkali_adducts_only": cov_38_alkali_only,
            "no_g2_38_all_query_adducts": cov_38_all_adds,
            "no_g2_38_by_dataset_alkali_only": cov_38_by_ds,
            "dev04_np_cho_shortlists": cov_np_cho,
            "gate_rule": "DROP #77/T30 Na/K branch if candidate coverage < 50%",
            "t30_nak_verdict": t30_verdict,
        },
    }
    out_path = OUT_DIR / "m4_alkali_and_coverage.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[M4] Wrote {out_path} in {report['wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
