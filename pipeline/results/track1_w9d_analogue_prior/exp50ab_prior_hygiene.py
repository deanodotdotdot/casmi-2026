"""Idea #50a & #50b kill-test: Patent-spam hygiene & `ANNOTATION_FLAGS` hygiene in `score.py`.

Strict graveyard guards (`refit-collapse-18nov`, `source_prior.md`):
  - `lambda <= 0.0143`
  - EXACT `0.0%` spectral-to-prior shrinkage
  - ZERO vendor/collection documentation boosts

Evaluates incrementally on top of `wave_d_s4_t1a_v2_t1c` across `dev04` (`noref`, `twins`, `nolib`):
  - (50a) Patent-spam hygiene:
      * `patent_w0.0`, `patent_w0.25`, `patent_w0.50`: `pop = log1p(pmid) + w * log1p(patent)`
      * `patent_pmid0_w0.0`, `patent_pmid0_w0.25`, `patent_pmid0_w0.50`: discount `patent_count`
        ONLY when `pmid_count == 0`
      * `lam_half_w0.0` (`lambda=0.00715`, `w_patent=0.0`), `lam_zero` (`lambda=0.0`)
      * Strict 5-fold OOF selection over `(50a)` grid
  - (50b) `ANNOTATION_FLAGS` hygiene:
      * `drop_norman`: remove `in_norman` from `ANNOTATION_FLAGS`
      * `drop_norman_drugbank`: remove `in_norman` and `drugbank` (when `~in_coconut & ~in_taxonomy`)
  - Low-citation / pseudo-rare natural product guard (`rare_view.md` style):
      * `np_low_pmid` (`pmid_count <= 2`), `np_non_obt` (`~is_obtainable`),
        `np_rare_both` (`pmid_count <= 2 & ~is_obtainable`), `dev_low_pmid`,
        and `pseudo_rare_np` (8 draws/mol replacing answer's `(pmid, patent)` with `np_rare_both` answers).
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
import pyarrow.parquet as pq

from pipeline.evaluation import judge
from pipeline.isomer_rank import annotation_kind, score, structure_prior
from pipeline.paths import INPUTS
from pipeline.results.track1_w9d_analogue_prior.common import (
    Dev04T1Av2T1CHarness,
    format_diff,
    paired_diff,
    summarize_against_base,
)

OUT_DIR = Path(__file__).resolve().parent
LAM_BASE = 0.0143
Q_BASE = score.Q
NP_ANN_W = 0.5654
NP_PUB_W = 2.47
NPFLAG_W = 3.4011973816621555
NPOBT_W = 1.0986122886681098
FOLDS = ("0", "1", "2", "3", "4")


def load_index_metadata(unique_keys: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Load `pmid_count`, `patent_count`, `n_taxa`, `ANNOTATION_FLAGS`, `is_obtainable`, and `np_score`
    for `unique_keys` directly from `index.arrow` + `index_np_score.npy` (100% coverage)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    idx_dir = INPUTS / "formula_to_isomer" / "index"
    cols = ["key", "pmid_count", "patent_count", "n_taxa", *score.ANNOTATION_FLAGS]
    with pa.memory_map(str(idx_dir / "index.arrow"), "r") as src:
        t = pa.ipc.open_file(src).read_all()
        key_arr = t.column("key").combine_chunks()
        mask = pc.is_in(key_arr, value_set=pa.array(unique_keys, pa.string())).to_numpy(zero_copy_only=False)
        rows = np.flatnonzero(mask)
        sub_t = t.select(cols).take(pa.array(rows, pa.int64()))
    df = sub_t.to_pandas()
    idx_np = np.load(idx_dir / "index_np_score.npy", mmap_mode="r")
    df["np_score"] = np.asarray(idx_np[rows], dtype=np.float64)
    df = df.drop_duplicates("key", keep="first").set_index("key")
    obt_keys = set(pq.read_table(annotation_kind.default_table(), columns=["key"]).column("key").to_pylist())
    df["is_obtainable"] = df.index.isin(obt_keys)
    np_map = df["np_score"].to_dict()
    return df, np_map


def pop_variant(pmid: np.ndarray, pat: np.ndarray, *, mode: str, w: float) -> np.ndarray:
    p = np.log1p(np.maximum(pmid, 0.0))
    t = np.log1p(np.maximum(pat, 0.0))
    if mode == "global":
        return p + float(w) * t
    if mode == "pmid0":
        return p + np.where(pmid <= 0, float(w) * t, t)
    raise ValueError(mode)


def verify_prior_parity_on_full_candidates(ds: str, pool_df: pd.DataFrame, harness: Dev04T1Av2T1CHarness) -> dict[str, Any]:
    """Verify exact `prior` reconstruction on full `candidates.parquet` vs `base_candidates.parquet`."""
    cand_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula_to_isomer" / "candidates.parquet"
    cols = ["molecule_id", "key", "pmid_count", "patent_count", "n_taxa", *score.ANNOTATION_FLAGS]
    cdf = pq.read_table(cand_path, columns=cols).to_pandas()
    mols = sorted(cdf["molecule_id"].astype(str).unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol = cdf["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
    n_mol = len(mols)
    col = {c: cdf[c].to_numpy() for c in cols if c not in ("molecule_id", "key")}
    ann = score.annotated(col)
    keys_arr = cdf["key"].astype(str).to_numpy()
    # Map NP scores for all rows of full candidates.parquet directly from index.arrow + index_np_score.npy
    import pyarrow as pa
    import pyarrow.compute as pc
    idx_dir = INPUTS / "formula_to_isomer" / "index"
    uniq_k = cdf["key"].astype(str).unique().tolist()
    with pa.memory_map(str(idx_dir / "index.arrow"), "r") as src:
        t_idx = pa.ipc.open_file(src).read_all()
        k_arr = t_idx.column("key").combine_chunks()
        m_idx = pc.is_in(k_arr, value_set=pa.array(uniq_k, pa.string())).to_numpy(zero_copy_only=False)
        r_idx = np.flatnonzero(m_idx)
        k_sub = k_arr.take(pa.array(r_idx, pa.int64())).to_pylist()
    idx_np = np.load(idx_dir / "index_np_score.npy", mmap_mode="r")
    full_np_map = dict(zip(k_sub, np.asarray(idx_np[r_idx], dtype=np.float64)))
    np_vals = np.array([full_np_map.get(k, np.nan) for k in keys_arr], dtype=np.float64)
    share = structure_prior.share_spread(mol, ann, np_vals, NP_ANN_W, NP_PUB_W)
    fl = annotation_kind.flagged(col)
    ob = annotation_kind.obtainable(keys_arr, annotation_kind.default_table())
    flag = annotation_kind.spread(ann, fl, NPFLAG_W) * annotation_kind.spread(ann, ob, NPOBT_W)
    prior_full = score.prior(ann, mol, col["pmid_count"], col["patent_count"], LAM_BASE, Q_BASE, n_mol, n_taxa=col["n_taxa"], organism=0.0, spread=share * flag)

    d = harness.cache[(ds, "noref")]
    sub = d["sub"]
    orig_row = sub["orig_row"].to_numpy(np.int64)
    base_prior = sub["prior"].to_numpy(np.float64)
    max_diff = float(np.abs(prior_full[orig_row] - base_prior).max())

    # Also compute exact delta_prior for drop_norman and drop_norman_drugbank on full candidates!
    deltas: dict[str, np.ndarray] = {}
    flip_counts: dict[str, int] = {}
    for vname, drop_flags in [("drop_norman", {"in_norman"}), ("drop_norman_drugbank", {"in_norman", "drugbank"})]:
        ann_new = np.zeros(len(cdf), dtype=bool)
        for f in score.ANNOTATION_FLAGS:
            if f in drop_flags:
                continue
            ann_new |= np.asarray(col[f], bool)
        flip_counts[vname] = int((ann & ~ann_new).sum())
        share_new = structure_prior.share_spread(mol, ann_new, np_vals, NP_ANN_W, NP_PUB_W)
        flag_new = annotation_kind.spread(ann_new, fl, NPFLAG_W) * annotation_kind.spread(ann_new, ob, NPOBT_W)
        prior_new = score.prior(ann_new, mol, col["pmid_count"], col["patent_count"], LAM_BASE, Q_BASE, n_mol, n_taxa=col["n_taxa"], organism=0.0, spread=share_new * flag_new)
        deltas[vname] = (prior_new - prior_full)[orig_row]

    return {"max_abs_diff": max_diff, "n_full_rows": int(len(cdf)), "flip_counts_full": flip_counts, "deltas": deltas}


def compute_exact_annotation_hygiene_delta_cube(
    sub: pd.DataFrame,
    pool_df: pd.DataFrame,
    drop_flags: set[str],
    np_map: dict[str, float],
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute prior delta for removing `drop_flags` on `base_candidates` (exact for `class_term` over cube rows,
    and cross-checked against full `candidates.parquet` on enveda & timsbench)."""
    keys = sub["key"].astype(str).to_numpy()
    mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
    n_mol = len(mols)

    aligned = pool_df.reindex(keys)
    ann_old = np.zeros(len(keys), dtype=bool)
    ann_new = np.zeros(len(keys), dtype=bool)
    for f in score.ANNOTATION_FLAGS:
        v = aligned[f].fillna(False).to_numpy(dtype=bool)
        ann_old |= v
        if f not in drop_flags:
            ann_new |= v
    fl = aligned["in_coconut"].fillna(False).to_numpy(dtype=bool) | aligned["in_taxonomy"].fillna(False).to_numpy(dtype=bool)
    ob = aligned["is_obtainable"].fillna(False).to_numpy(dtype=bool)
    pmid = aligned["pmid_count"].fillna(0).to_numpy(dtype=np.float64)
    pat = aligned["patent_count"].fillna(0).to_numpy(dtype=np.float64)
    n_taxa = aligned["n_taxa"].fillna(0).to_numpy(dtype=np.float64)
    np_vals = np.array([np_map.get(k, np.nan) for k in keys], dtype=np.float64)

    share_old = structure_prior.share_spread(mol, ann_old, np_vals, NP_ANN_W, NP_PUB_W)
    flag_old = annotation_kind.spread(ann_old, fl, NPFLAG_W) * annotation_kind.spread(ann_old, ob, NPOBT_W)
    p_old = score.prior(ann_old, mol, pmid, pat, LAM_BASE, Q_BASE, n_mol, n_taxa=n_taxa, organism=0.0, spread=share_old * flag_old)

    share_new = structure_prior.share_spread(mol, ann_new, np_vals, NP_ANN_W, NP_PUB_W)
    flag_new = annotation_kind.spread(ann_new, fl, NPFLAG_W) * annotation_kind.spread(ann_new, ob, NPOBT_W)
    p_new = score.prior(ann_new, mol, pmid, pat, LAM_BASE, Q_BASE, n_mol, n_taxa=n_taxa, organism=0.0, spread=share_new * flag_new)

    is_ans = sub["is_answer"].to_numpy(dtype=bool)
    flipped = ann_old & ~ann_new
    stats = {
        "n_rows": int(len(keys)),
        "n_flipped": int(flipped.sum()),
        "n_flipped_shortlist": int((flipped & sub["in_shortlist"].to_numpy(dtype=bool)).sum()),
        "n_answers_flipped": int((flipped & is_ans).sum()),
    }
    return p_new - p_old, stats


def main() -> None:
    t0 = time.time()
    print("Loading Dev04T1Av2T1CHarness and index.arrow metadata...", flush=True)
    harness = Dev04T1Av2T1CHarness()
    unique_keys = harness.base["key"].astype(str).unique().tolist()
    pool_df, np_map = load_index_metadata(unique_keys)
    print(f"Loaded index metadata for {len(pool_df):,} / {len(unique_keys):,} unique keys", flush=True)

    # Build low-citation / rare natural product masks per molecule (from answer rows in base_candidates)
    ans_rows = harness.base[harness.base["is_answer"]].drop_duplicates("molecule_id", keep="first").set_index("molecule_id")
    ans_pmid = np.full(len(harness.mids_all), -1.0, dtype=np.float64)
    ans_pat = np.full(len(harness.mids_all), -1.0, dtype=np.float64)
    ans_obt = np.zeros(len(harness.mids_all), dtype=bool)
    ans_norman_only = np.zeros(len(harness.mids_all), dtype=bool)
    for i, mid in enumerate(harness.mids_all):
        if mid not in ans_rows.index:
            continue
        k = str(ans_rows.at[mid, "key"])
        if k in pool_df.index:
            row = pool_df.loc[k]
            ans_pmid[i] = float(row["pmid_count"]) if pd.notna(row["pmid_count"]) else 0.0
            ans_pat[i] = float(row["patent_count"]) if pd.notna(row["patent_count"]) else 0.0
            ans_obt[i] = bool(row["is_obtainable"])
            other_flags = any(bool(row[f]) for f in score.ANNOTATION_FLAGS if f != "in_norman" and pd.notna(row[f]))
            ans_norman_only[i] = bool(row["in_norman"]) and not other_flags

    m_np = harness.masks["np_0_4"]
    m_np_ann = harness.masks["np_annotated"]
    m_dev = harness.masks["dev_0_4"]
    rare_masks = {
        "np_low_pmid_le2": m_np_ann & (ans_pmid >= 0) & (ans_pmid <= 2),
        "np_non_obt": m_np_ann & (~ans_obt),
        "np_rare_both": m_np_ann & (ans_pmid >= 0) & (ans_pmid <= 2) & (~ans_obt),
        "dev_low_pmid_le2": m_dev & (ans_pmid >= 0) & (ans_pmid <= 2),
    }
    print("Rare/low-citation slice sizes:", {k: int(v.sum()) for k, v in rare_masks.items()}, flush=True)
    print(f"Answers with ONLY in_norman flag: {int(ans_norman_only.sum())} (np_0_4: {int((ans_norman_only & m_np).sum())})", flush=True)

    # Diagnostic: patent_count vs pmid_count across candidates
    all_aligned = pool_df.reindex(harness.base["key"].astype(str).to_numpy())
    all_pmid = all_aligned["pmid_count"].fillna(0).to_numpy(dtype=np.float64)
    all_pat = all_aligned["patent_count"].fillna(0).to_numpy(dtype=np.float64)
    is_ans_all = harness.base["is_answer"].to_numpy(dtype=bool)
    patent_diag = {
        "candidates_total": int(len(all_pmid)),
        "candidates_patent_gt0_pmid0": int(((all_pat > 0) & (all_pmid == 0)).sum()),
        "candidates_patent_gt0_pmid0_share": round(float(((all_pat > 0) & (all_pmid == 0)).mean()), 4),
        "answers_total": int(is_ans_all.sum()),
        "answers_patent_gt0_pmid0": int((is_ans_all & (all_pat > 0) & (all_pmid == 0)).sum()),
        "answers_patent_gt0_pmid0_share": round(float(((all_pat > 0) & (all_pmid == 0))[is_ans_all].mean()), 4),
        "candidates_mean_log1p_pat": round(float(np.log1p(all_pat).mean()), 4),
        "answers_mean_log1p_pat": round(float(np.log1p(all_pat[is_ans_all]).mean()), 4),
    }
    print("Patent diagnostic:", patent_diag, flush=True)

    # Pre-extract per-ds pmid & patent arrays
    ds_pmid_pat: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ds in judge.DC.DEV_DATASETS:
        sub = harness.cache[(ds, "noref")]["sub"]
        al = pool_df.reindex(sub["key"].astype(str).to_numpy())
        pm = al["pmid_count"].fillna(0).to_numpy(dtype=np.float64)
        pt = al["patent_count"].fillna(0).to_numpy(dtype=np.float64)
        ds_pmid_pat[ds] = (pm, pt, score.pop(pm, pt))

    # --- (50a) Patent-spam hygiene ---
    variants_50a = [
        ("patent_w0.0", "global", 0.0, LAM_BASE),
        ("patent_w0.25", "global", 0.25, LAM_BASE),
        ("patent_w0.50", "global", 0.50, LAM_BASE),
        ("patent_pmid0_w0.0", "pmid0", 0.0, LAM_BASE),
        ("patent_pmid0_w0.25", "pmid0", 0.25, LAM_BASE),
        ("patent_pmid0_w0.50", "pmid0", 0.50, LAM_BASE),
        ("lam_half_w0.0", "global", 0.0, 0.5 * LAM_BASE),
        ("lam_zero", "global", 0.0, 0.0),
    ]

    rr_50a: dict[str, dict[str, np.ndarray]] = {}
    rep_50a: dict[str, Any] = {}
    print("\n=== Idea #50a Patent-Spam Hygiene vs wave_d_s4_t1a_v2_t1c ===", flush=True)
    for vname, mode, w, lam in variants_50a:
        tot_delta = {}
        for ds in judge.DC.DEV_DATASETS:
            pm, pt, pop_old = ds_pmid_pat[ds]
            pop_new = pop_variant(pm, pt, mode=mode, w=w)
            tot_delta[ds] = lam * pop_new - LAM_BASE * pop_old
        rr_new, _ = harness.evaluate(tot_delta_by_ds=tot_delta, modes=("noref", "twins", "nolib"), recompute_t1c=True)
        rr_50a[vname] = rr_new
        rep = summarize_against_base(rr_new, harness.base_rr, harness.masks, harness.has_ref_mask, extra_masks=rare_masks)
        rep_50a[vname] = rep
        r_nr = rep["noref"]
        r_tw = rep["twins"]
        print(
            f"  {vname:18s} | np_nr={format_diff(r_nr['np_0_4'])} | env_nr={format_diff(r_nr['enveda_0_4'])} | "
            f"pub_nr={format_diff(r_nr['dev_pubchem_only'])} | np_tw={format_diff(r_tw['np_0_4'])} | "
            f"rare_both_nr={format_diff(r_nr['np_rare_both'])}",
            flush=True,
        )

    # Strict 5-fold OOF over primary (50a) grid (keeping lam=LAM_BASE)
    oof_50a_candidates = ["baseline", "patent_w0.0", "patent_w0.25", "patent_w0.50", "patent_pmid0_w0.0", "patent_pmid0_w0.25", "patent_pmid0_w0.50"]
    rr_50a_with_base = {"baseline": harness.base_rr, **rr_50a}
    oof_rr = {m: harness.base_rr[m].copy() for m in ("noref", "twins", "nolib")}
    oof_sel: dict[str, str] = {}
    for f in FOLDS:
        in_f = harness.folds == f
        tr_f = (~in_f) & np.isin(harness.folds, list(FOLDS))
        best_v, best_score = "baseline", -1e9
        for vn in oof_50a_candidates:
            d_np_nr = float((rr_50a_with_base[vn]["noref"][m_np & tr_f] - harness.base_rr["noref"][m_np & tr_f]).mean())
            d_np_tw = float((rr_50a_with_base[vn]["twins"][m_np & tr_f] - harness.base_rr["twins"][m_np & tr_f]).mean())
            if d_np_tw >= -0.0010 and d_np_nr > best_score:
                best_score = d_np_nr
                best_v = vn
        oof_sel[f] = best_v
        for m in ("noref", "twins", "nolib"):
            oof_rr[m][in_f] = rr_50a_with_base[best_v][m][in_f]
    oof_50a_rep = summarize_against_base(oof_rr, harness.base_rr, harness.masks, harness.has_ref_mask, extra_masks=rare_masks)
    print(f"  50a OOF selections: {oof_sel}", flush=True)
    print(f"  50a OOF np_nr={format_diff(oof_50a_rep['noref']['np_0_4'])} | np_tw={format_diff(oof_50a_rep['twins']['np_0_4'])}", flush=True)

    # --- (50b) ANNOTATION_FLAGS hygiene ---
    print("\n=== Idea #50b ANNOTATION_FLAGS Hygiene ===", flush=True)
    full_parity = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        full_parity[ds] = verify_prior_parity_on_full_candidates(ds, pool_df, harness)
        print(f"  [{ds}] full candidates prior max_abs_diff={full_parity[ds]['max_abs_diff']:.2e}, flips_full={full_parity[ds]['flip_counts_full']}", flush=True)

    rep_50b: dict[str, Any] = {}
    flip_stats_50b: dict[str, Any] = {}
    for vname, drop_flags in [("drop_norman", {"in_norman"}), ("drop_norman_drugbank", {"in_norman", "drugbank"})]:
        tot_delta = {}
        fstats = {}
        for ds in judge.DC.DEV_DATASETS:
            sub = harness.cache[(ds, "noref")]["sub"]
            cube_delta, st = compute_exact_annotation_hygiene_delta_cube(sub, pool_df, drop_flags, np_map)
            fstats[ds] = st
            if ds in full_parity:
                # Use exact full-candidate delta on enveda & timsbench, and log diff vs cube approximation
                exact_delta = full_parity[ds]["deltas"][vname]
                st["max_diff_cube_vs_full"] = round(float(np.abs(cube_delta - exact_delta).max()), 6)
                tot_delta[ds] = exact_delta
            else:
                tot_delta[ds] = cube_delta
        flip_stats_50b[vname] = fstats
        rr_new, _ = harness.evaluate(tot_delta_by_ds=tot_delta, modes=("noref", "twins", "nolib"), recompute_t1c=True)
        rep = summarize_against_base(rr_new, harness.base_rr, harness.masks, harness.has_ref_mask, extra_masks=rare_masks)
        rep_50b[vname] = rep
        r_nr = rep["noref"]
        r_tw = rep["twins"]
        print(
            f"  {vname:22s} | np_nr={format_diff(r_nr['np_0_4'])} | env_nr={format_diff(r_nr['enveda_0_4'])} | "
            f"pub_nr={format_diff(r_nr['dev_pubchem_only'])} | np_tw={format_diff(r_tw['np_0_4'])} | "
            f"rare_both_nr={format_diff(r_nr['np_rare_both'])}",
            flush=True,
        )

    out = {
        "patent_diagnostic": patent_diag,
        "rare_slice_sizes": {k: int(v.sum()) for k, v in rare_masks.items()},
        "answers_only_in_norman": {"total": int(ans_norman_only.sum()), "np_0_4": int((ans_norman_only & m_np).sum())},
        "full_prior_parity": {ds: {"max_abs_diff": v["max_abs_diff"], "n_full_rows": v["n_full_rows"], "flip_counts_full": v["flip_counts_full"]} for ds, v in full_parity.items()},
        "50a_variants_vs_t1a_v2_t1c": rep_50a,
        "50a_oof_selections": oof_sel,
        "50a_oof_vs_t1a_v2_t1c": oof_50a_rep,
        "50b_flip_stats": flip_stats_50b,
        "50b_variants_vs_t1a_v2_t1c": rep_50b,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json = OUT_DIR / "exp50ab_prior_hygiene.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_json} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
