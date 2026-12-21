"""Idea #50c diagnostic: Shortlist recall impact of `npobt_before_shortlist` (`stage.py:506-516`).

Measures pre-shortlist top-100 recall (`shortlist.rows(..., 100)`) with `npobt_before_shortlist=True`
vs `npobt_before_shortlist=False` on `dev04`:
  - `enveda_0_4`, `timsbench`, `public_np_0_4`, `gnps_0_4`, `np_0_4`, `dev_pubchem_only`, `dev_0_4`
  - Low-documentation / rare natural products (`np_low_pmid_le2`, `np_non_obt`, `np_rare_both`, `dev_low_pmid_le2`)
  - Pseudo-rare counterfactual (`rare_view.md` style: setting the answer's `is_obtainable = False`
    for all `np_annotated` answers while keeping competitors' `is_obtainable` unchanged).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import judge
from pipeline.isomer_rank import annotation_kind, combiner, score, shortlist, structure_prior
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
LAM_BASE = 0.0143
Q_BASE = score.Q
NP_ANN_W = 0.5654
NP_PUB_W = 2.47
NPFLAG_W = 3.4011973816621555
NPOBT_W = 1.0986122886681098
SHORTLIST_N = 100


def shortlist_recall_from_s1(
    mol: np.ndarray,
    s1: np.ndarray,
    frank: np.ndarray,
    is_ans: np.ndarray,
    n_mol: int,
) -> np.ndarray:
    """Per-molecule bool: whether the molecule's answer is selected in `shortlist.rows(..., 100)`."""
    sl_rows = shortlist.rows(mol, s1, frank, SHORTLIST_N)
    in_sl = np.zeros(len(mol), dtype=bool)
    in_sl[sl_rows] = True
    hit = np.zeros(n_mol, dtype=bool)
    for ci in np.flatnonzero(is_ans & in_sl):
        hit[mol[ci]] = True
    return hit


def main() -> None:
    t0 = time.time()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    rk_df = pq.read_table(cube_dir / "channels" / "ranker_ens4.parquet").to_pandas()
    mids_all = mols_df["molecule_id"].astype(str).tolist()
    mid_to_idx = {m: i for i, m in enumerate(mids_all)}
    masks = judge.build_slice_masks(mols_df, tier="dev04")

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    cfg_w = combiner.configure(spec["weight_set"], ["m"], score.Q)
    a_w = float(cfg_w.weights["formula"])
    b_w = float(cfg_w.weights["cosine"])

    # Compute calibrated zscore_mean ranker score matching judge.py
    rk_cols = ["cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"]
    rk_parts = [rk_df[c].to_numpy(np.float64) for c in rk_cols]
    cal_stds = None

    # Load index.arrow metadata + NP scores for unique keys (100% coverage)
    import pyarrow.compute as pc
    unique_keys = base["key"].astype(str).unique().tolist()
    idx_dir = INPUTS / "formula_to_isomer" / "index"
    pool_cols = ["key", "pmid_count", "patent_count", "n_taxa", *score.ANNOTATION_FLAGS]
    with pa.memory_map(str(idx_dir / "index.arrow"), "r") as src:
        t = pa.ipc.open_file(src).read_all()
        key_arr = t.column("key").combine_chunks()
        mask = pc.is_in(key_arr, value_set=pa.array(unique_keys, pa.string())).to_numpy(zero_copy_only=False)
        rows = np.flatnonzero(mask)
        pool_df = t.select(pool_cols).take(pa.array(rows, pa.int64())).to_pandas()
    idx_np = np.load(idx_dir / "index_np_score.npy", mmap_mode="r")
    pool_df["np_score"] = np.asarray(idx_np[rows], dtype=np.float64)
    pool_df = pool_df.drop_duplicates("key", keep="first").set_index("key")
    obt_keys = set(pq.read_table(annotation_kind.default_table(), columns=["key"]).column("key").to_pylist())
    pool_df["is_obtainable"] = pool_df.index.isin(obt_keys)
    np_map = pool_df["np_score"].to_dict()

    # Rare/low-citation masks
    ans_rows = base[base["is_answer"]].drop_duplicates("molecule_id", keep="first").set_index("molecule_id")
    ans_pmid = np.full(len(mids_all), -1.0, dtype=np.float64)
    ans_obt = np.zeros(len(mids_all), dtype=bool)
    has_ans_in_cube = np.zeros(len(mids_all), dtype=bool)
    for i, mid in enumerate(mids_all):
        if mid not in ans_rows.index:
            continue
        has_ans_in_cube[i] = True
        k = str(ans_rows.at[mid, "key"])
        if k in pool_df.index:
            row = pool_df.loc[k]
            ans_pmid[i] = float(row["pmid_count"]) if pd.notna(row["pmid_count"]) else 0.0
            ans_obt[i] = bool(row["is_obtainable"])

    m_np_ann = masks["np_annotated"]
    m_dev = masks["dev_0_4"]
    all_slices = {
        "enveda_0_4": masks["enveda_0_4"],
        "timsbench": masks["timsbench"],
        "public_np_0_4": masks["public_np_0_4"],
        "gnps_0_4": masks["gnps_0_4"],
        "np_0_4": masks["np_0_4"],
        "dev_pubchem_only": masks["dev_pubchem_only"],
        "dev_0_4": m_dev,
        "np_low_pmid_le2": m_np_ann & (ans_pmid >= 0) & (ans_pmid <= 2),
        "np_non_obt": m_np_ann & (~ans_obt),
        "np_rare_both": m_np_ann & (ans_pmid >= 0) & (ans_pmid <= 2) & (~ans_obt),
        "dev_low_pmid_le2": m_dev & (ans_pmid >= 0) & (ans_pmid <= 2),
    }

    hit_with = np.zeros(len(mids_all), dtype=bool)
    hit_without = np.zeros(len(mids_all), dtype=bool)
    hit_pseudo_rare_with = np.zeros(len(mids_all), dtype=bool)
    hit_pseudo_rare_without = np.zeros(len(mids_all), dtype=bool)
    hit_cube_orig = np.zeros(len(mids_all), dtype=bool)

    mol_meta_by_id = mols_df.set_index("molecule_id")

    for ds in judge.DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        in_sl_cube = sub["in_shortlist"].to_numpy(dtype=bool)

        ds_parts = [p[ds_idx] for p in rk_parts]
        valid_mol_mask = np.array([str(mol_meta_by_id.at[m, "fold"]) != "external_check" for m in mols], dtype=bool)
        rk = judge._combine_ranker_parts(ds_parts, mol_arr, n_mol, "zscore_mean", valid_mol_mask=valid_mol_mask, precomputed_stds=cal_stds)
        fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)

        keys = sub["key"].astype(str).to_numpy()
        al = pool_df.reindex(keys)
        ann = np.zeros(len(keys), dtype=bool)
        for f in score.ANNOTATION_FLAGS:
            ann |= al[f].fillna(False).to_numpy(dtype=bool)
        fl = al["in_coconut"].fillna(False).to_numpy(dtype=bool) | al["in_taxonomy"].fillna(False).to_numpy(dtype=bool)
        ob = al["is_obtainable"].fillna(False).to_numpy(dtype=bool)
        pmid = al["pmid_count"].fillna(0).to_numpy(dtype=np.float64)
        pat = al["patent_count"].fillna(0).to_numpy(dtype=np.float64)
        n_taxa = al["n_taxa"].fillna(0).to_numpy(dtype=np.float64)
        np_vals = np.array([np_map.get(k, np.nan) for k in keys], dtype=np.float64)

        share = structure_prior.share_spread(mol_arr, ann, np_vals, NP_ANN_W, NP_PUB_W)
        flag_np = annotation_kind.spread(ann, fl, NPFLAG_W)
        flag_obt = annotation_kind.spread(ann, ob, NPOBT_W)

        prior_with = score.prior(ann, mol_arr, pmid, pat, LAM_BASE, Q_BASE, n_mol, n_taxa=n_taxa, organism=0.0, spread=share * flag_np * flag_obt)
        prior_without = score.prior(ann, mol_arr, pmid, pat, LAM_BASE, Q_BASE, n_mol, n_taxa=n_taxa, organism=0.0, spread=share * flag_np)

        s1_with = prior_with + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        s1_without = prior_without + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)

        # Pseudo-rare counterfactual: answer has is_obtainable = False
        ob_pr = ob.copy()
        ob_pr[is_ans] = False
        flag_obt_pr = annotation_kind.spread(ann, ob_pr, NPOBT_W)
        prior_pr_with = score.prior(ann, mol_arr, pmid, pat, LAM_BASE, Q_BASE, n_mol, n_taxa=n_taxa, organism=0.0, spread=share * flag_np * flag_obt_pr)
        s1_pr_with = prior_pr_with + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)

        hw = shortlist_recall_from_s1(mol_arr, s1_with, frank, is_ans, n_mol)
        hwo = shortlist_recall_from_s1(mol_arr, s1_without, frank, is_ans, n_mol)
        hprw = shortlist_recall_from_s1(mol_arr, s1_pr_with, frank, is_ans, n_mol)
        hprwo = hwo  # without npobt, answer's is_obtainable has zero effect!

        orig_hit = np.zeros(n_mol, dtype=bool)
        for ci in np.flatnonzero(is_ans & in_sl_cube):
            orig_hit[mol_arr[ci]] = True

        for i, mid in enumerate(mols):
            g = mid_to_idx[mid]
            hit_with[g] = hw[i]
            hit_without[g] = hwo[i]
            hit_pseudo_rare_with[g] = hprw[i]
            hit_pseudo_rare_without[g] = hprwo[i]
            hit_cube_orig[g] = orig_hit[i]

    def slice_summary(h_on: np.ndarray, h_off: np.ndarray) -> dict[str, Any]:
        out = {}
        for name, m in all_slices.items():
            n = int(m.sum())
            if n == 0:
                continue
            on_c = int(h_on[m].sum())
            off_c = int(h_off[m].sum())
            gained = int((h_on[m] & ~h_off[m]).sum())
            lost = int((~h_on[m] & h_off[m]).sum())
            out[name] = {
                "n": n,
                "recall_with_npobt": round(on_c / n, 6),
                "recall_without_npobt": round(off_c / n, 6),
                "diff_with_minus_without": round((on_c - off_c) / n, 6),
                "gained_by_npobt": gained,
                "lost_by_npobt": lost,
            }
        return out

    real_rep = slice_summary(hit_with, hit_without)
    pr_rep = slice_summary(hit_pseudo_rare_with, hit_pseudo_rare_without)

    print("\n=== Idea #50c Shortlist Top-100 Recall: npobt_before_shortlist=True vs False (Real) ===", flush=True)
    for k, v in real_rep.items():
        print(
            f"  {k:18s} (n={v['n']:4d}): with={v['recall_with_npobt']:.4f} without={v['recall_without_npobt']:.4f} "
            f"diff={v['diff_with_minus_without']:+.4f} (+{v['gained_by_npobt']}/-{v['lost_by_npobt']})",
            flush=True,
        )

    print("\n=== Idea #50c Shortlist Top-100 Recall: Pseudo-Rare Counterfactual (answer is_obtainable=False) ===", flush=True)
    for k, v in pr_rep.items():
        print(
            f"  {k:18s} (n={v['n']:4d}): with={v['recall_with_npobt']:.4f} without={v['recall_without_npobt']:.4f} "
            f"diff={v['diff_with_minus_without']:+.4f} (+{v['gained_by_npobt']}/-{v['lost_by_npobt']})",
            flush=True,
        )

    out = {
        "shortlist_size": SHORTLIST_N,
        "real_recall_with_vs_without_npobt": real_rep,
        "pseudo_rare_recall_with_vs_without_npobt": pr_rep,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json = OUT_DIR / "exp50c_shortlist_recall.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_json} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
