"""MA-0A: build per-view pooling variants of W13-C1 v2 + T07 and read them standalone (dev04 folds 0..4 only).

Input: `build/w15_ma0a_killtest/per_view_scores.parquet` and `per_view_meta.parquet` (from `score_per_view.py`).

Variants (each written as a drop-in score cache with the T07 schema `dataset, molecule_id, key, orig_row, h2, h1_bce`;
rows off the dev04 cube shortlist keep their T07 (flat-pooled) values. The cube stack reads only shortlist rows. The board
simulator recomputes shortlists under congener exclusion and can admit such rows; for them every variant equals flat
pooling, so board variant differences come only from rows on the cube shortlist):
  a_flat          flat 1/K mean over views (the shipped pooling; must reproduce the T07 cache),
  b_formate_equal adduct-weighted mean, weights `contrastive.ADDUCT_WEIGHTS_FORMATE_EQUAL` of the effective adduct
                  (inferred when the spectrum's adduct is missing), default 1.0,
  c_rel_h1        Head-1 weighted by `1 - unassigned_tic_v`, Head-2 flat,
  c_rel_both      both heads weighted by `1 - unassigned_tic_v`,
  d_oracle        LABEL-USING, standalone-selected: per molecule, the best of {flat, each single view} by the
                  standalone reciprocal rank of the answer (ties keep flat). An upper bound on the standalone rank
                  only, not through the stack (the stack oracle is `d_oracle_stack` in `run_cube_eval.py`),
  d_oracle_single LABEL-USING: the best single view only (ties to the lowest view index),
  d_maxv          label-free candidate-wise max over views (both heads),
  v3, v6, v9      flat mean over the first 3 / 6 / 9 views in file order (sub-experiment A3; `a_flat` is "all"),
  view_00..view_15  view k alone where the molecule has a view k, flat pooling otherwise (inputs to the full-stack
                  oracle in `run_cube_eval.py` / `board_oracle.py`, which picks per molecule the best of a_flat and
                  these by the FINAL full-stack reciprocal rank).

Standalone metric (identical to `w14_t32_w13c1_v3/compare_enveda_v2_vs_v3.py`): shortlist rows of each molecule,
per-molecule z-scores of `h2` and `h1_bce`, blend `0.75 z_h2 + 0.25 z_h1`, stable descending order, MRR@25 with
answer-absent molecules counted as 0.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS_FORMATE_EQUAL  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w15_ma0a_killtest.ma0a_eval import paired  # noqa: E402
from pipeline.results.w15_ma0a_killtest.score_per_view import load_dev04_molecules, load_dev04_shortlist  # noqa: E402

WORK = OUT / "w15_ma0a_killtest"
VAR_DIR = WORK / "variants"
T07_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
RES = Path(__file__).resolve().parent
KEYS = ["dataset", "molecule_id", "key", "orig_row"]
DS_SHORT = {
    "enveda_natural_products": "enveda_0_4",
    "timsbench_plant_standards": "timsbench",
    "public_natural_products": "public_np_0_4",
    "gnps_timstof_stress": "gnps_0_4",
}
VARIANTS = ("a_flat", "b_formate_equal", "c_rel_h1", "c_rel_both", "d_oracle", "d_oracle_single", "d_maxv", "v3", "v6", "v9")


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def zscore(v: np.ndarray) -> np.ndarray:
    o = np.zeros_like(v, dtype=np.float64)
    fin = np.isfinite(v)
    if fin.sum() >= 2:
        sd = float(np.std(v[fin]))
        if sd > 1e-12:
            o[fin] = (v[fin] - float(np.mean(v[fin]))) / sd
    return o


def rr25(h2: np.ndarray, h1: np.ndarray, ans: np.ndarray, h1_frac: float = 0.25) -> float:
    if not ans.any():
        return 0.0
    sc = (1.0 - h1_frac) * zscore(h2) + h1_frac * zscore(h1)
    order = np.argsort(-sc, kind="mergesort")[:25]
    hits = np.flatnonzero(ans[order])
    return 1.0 / float(hits[0] + 1) if hits.size else 0.0


def main() -> int:
    t0 = time.monotonic()
    mols = load_dev04_molecules()
    cands = load_dev04_shortlist(mols, columns=["dataset", "molecule_id", "key", "orig_row", "in_shortlist", "is_answer"])
    cands["orig_row"] = cands["orig_row"].astype(np.int64)
    sc = pd.read_parquet(WORK / "per_view_scores.parquet")
    meta = pd.read_parquet(WORK / "per_view_meta.parquet")
    _log(f"{len(cands):,} shortlist rows, {len(sc):,} per-view score rows, {len(meta):,} view-meta rows")

    # Per-view reliability and adduct weights joined on (dataset, molecule_id, formula, view_idx)
    meta["w_rel"] = (1.0 - meta["unassigned_tic"].astype(np.float64)).clip(lower=0.0)
    meta["w_fe"] = [float(ADDUCT_WEIGHTS_FORMATE_EQUAL.get(a, 1.0)) for a in meta["adduct_eff"].astype(str)]
    sc = sc.merge(meta[["dataset", "molecule_id", "formula", "view_idx", "w_rel", "w_fe"]],
                  on=["dataset", "molecule_id", "formula", "view_idx"], how="left", validate="many_to_one")
    assert sc["w_rel"].notna().all()

    # Row index: order of the cube shortlist (the T32 standalone order)
    cands["row_id"] = np.arange(len(cands), dtype=np.int64)
    sc = sc.merge(cands[KEYS + ["row_id"]], on=KEYS, how="inner", validate="many_to_one")
    sc = sc.sort_values(["row_id", "view_idx"], kind="mergesort").reset_index(drop=True)
    n_rows = len(cands)
    rid = sc["row_id"].to_numpy(np.int64)
    vidx = sc["view_idx"].to_numpy(np.int64)
    h2v = sc["h2_v"].to_numpy(np.float64)
    h1v = sc["h1_v"].to_numpy(np.float64)
    wrel = sc["w_rel"].to_numpy(np.float64)
    wfe = sc["w_fe"].to_numpy(np.float64)

    def wmean(vals: np.ndarray, w: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is not None:
            vals, w, r = vals[mask], w[mask], rid[mask]
        else:
            r = rid
        num = np.bincount(r, weights=vals * w, minlength=n_rows)
        den = np.bincount(r, weights=w, minlength=n_rows)
        out = np.full(n_rows, np.nan)
        ok = den > 0
        out[ok] = num[ok] / den[ok]
        return out

    ones = np.ones_like(h2v)
    flat_h2, flat_h1 = wmean(h2v, ones), wmean(h1v, ones)
    # reliability: fall back to flat for rows whose views all carry zero weight
    rel_h1 = np.where(np.isfinite(wmean(h1v, wrel)), wmean(h1v, wrel), flat_h1)
    rel_h2 = np.where(np.isfinite(wmean(h2v, wrel)), wmean(h2v, wrel), flat_h2)
    fe_h2, fe_h1 = wmean(h2v, wfe), wmean(h1v, wfe)
    mx_h2 = np.full(n_rows, -np.inf)
    mx_h1 = np.full(n_rows, -np.inf)
    np.maximum.at(mx_h2, rid, h2v)
    np.maximum.at(mx_h1, rid, h1v)
    mx_h2[~np.isfinite(mx_h2)] = np.nan
    mx_h1[~np.isfinite(mx_h1)] = np.nan
    trunc = {f"v{k}": (wmean(h2v, ones, vidx < k), wmean(h1v, ones, vidx < k)) for k in (3, 6, 9)}

    # Parity with the shipped T07 cache
    t07 = pd.read_parquet(T07_PQ, columns=KEYS + ["h2", "h1_bce"],
                          filters=[("molecule_id", "in", sorted(set(mols["molecule_id"].astype(str))))])
    t07["orig_row"] = t07["orig_row"].astype(np.int64)
    chk = cands[KEYS].merge(t07, on=KEYS, how="left", validate="one_to_one")
    scored = np.isfinite(flat_h2)
    parity = {
        "rows_scored": int(scored.sum()),
        "rows_unscored_shortlist": int((~scored).sum()),
        "t07_rows_finite_where_unscored": int(np.isfinite(chk["h2"].to_numpy()[~scored]).sum()),
        "max_abs_diff_h2": float(np.nanmax(np.abs(flat_h2[scored] - chk["h2"].to_numpy()[scored]))),
        "max_abs_diff_h1": float(np.nanmax(np.abs(flat_h1[scored] - chk["h1_bce"].to_numpy()[scored]))),
        "max_rel_diff_h1": float(np.nanmax(np.abs(flat_h1[scored] - chk["h1_bce"].to_numpy()[scored])
                                           / np.maximum(1.0, np.abs(chk["h1_bce"].to_numpy()[scored])))),
    }
    _log(f"T07 parity: {parity}")

    # Molecule grouping in the cube shortlist order
    mkey = list(zip(cands["dataset"].astype(str), cands["molecule_id"].astype(str)))
    ans = cands["is_answer"].to_numpy(bool)
    starts: dict[tuple[str, str], list[int]] = {}
    for i, k in enumerate(mkey):
        starts.setdefault(k, []).append(i)
    mol_rows = {k: np.asarray(v, np.int64) for k, v in starts.items()}

    # Label-using oracles over single views
    view_rows: dict[tuple[str, str], dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    per_rv: dict[int, dict[int, tuple[float, float]]] = {}
    for r, v, a, b in zip(rid, vidx, h2v, h1v):
        per_rv.setdefault(int(r), {})[int(v)] = (a, b)
    or_h2, or_h1 = flat_h2.copy(), flat_h1.copy()
    ors_h2, ors_h1 = flat_h2.copy(), flat_h1.copy()
    oracle_choice: dict[str, Any] = {}
    for k, rows in mol_rows.items():
        views = sorted({v for r in rows for v in per_rv.get(int(r), {})})
        if len(views) <= 1:
            continue
        a_m = ans[rows]
        best_rr, best_v = rr25(flat_h2[rows], flat_h1[rows], a_m), None
        best_single_rr, best_single_v = -1.0, None
        for v in views:
            vh2 = np.array([per_rv.get(int(r), {}).get(v, (np.nan, np.nan))[0] for r in rows])
            vh1 = np.array([per_rv.get(int(r), {}).get(v, (np.nan, np.nan))[1] for r in rows])
            rr = rr25(vh2, vh1, a_m)
            if rr > best_rr:
                best_rr, best_v = rr, v
            if rr > best_single_rr:
                best_single_rr, best_single_v = rr, v
            view_rows.setdefault(k, {})[v] = (vh2, vh1)
        if best_v is not None:
            or_h2[rows], or_h1[rows] = view_rows[k][best_v]
        ors_h2[rows], ors_h1[rows] = view_rows[k][best_single_v]
        oracle_choice[f"{k[0]}:{k[1]}"] = {"oracle_view": best_v, "single_view": best_single_v}

    # Single-view variants for the full-stack oracle: view k where the molecule has it, flat pooling otherwise
    single = {}
    for k in range(int(vidx.max()) + 1):
        mk = vidx == k
        s2 = np.full(n_rows, np.nan)
        s1 = np.full(n_rows, np.nan)
        s2[rid[mk]] = h2v[mk]
        s1[rid[mk]] = h1v[mk]
        single[f"view_{k:02d}"] = (np.where(np.isfinite(s2), s2, flat_h2), np.where(np.isfinite(s1), s1, flat_h1))

    variants = {
        "a_flat": (flat_h2, flat_h1),
        "b_formate_equal": (fe_h2, fe_h1),
        "c_rel_h1": (flat_h2, rel_h1),
        "c_rel_both": (rel_h2, rel_h1),
        "d_oracle": (or_h2, or_h1),
        "d_oracle_single": (ors_h2, ors_h1),
        "d_maxv": (mx_h2, mx_h1),
        **trunc,
    }
    all_caches = {**variants, **single}

    # Write drop-in score caches (T07 schema)
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    t07_idx = t07.set_index(KEYS)
    cache_records: dict[str, Any] = {}
    for name, (vh2, vh1) in all_caches.items():
        upd = cands[KEYS].copy()
        upd["h2"] = vh2
        upd["h1_bce"] = vh1
        upd = upd[np.isfinite(vh2) | np.isfinite(vh1)].set_index(KEYS)
        out = t07_idx.copy()
        out.loc[upd.index, "h2"] = upd["h2"].astype(out["h2"].dtype)
        out.loc[upd.index, "h1_bce"] = upd["h1_bce"].astype(out["h1_bce"].dtype)
        out = out.reset_index()
        p = VAR_DIR / f"{name}.parquet"
        pq.write_table(pa.Table.from_pandas(out, preserve_index=False), p)
        cache_records[name] = {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p),
                               "rows": int(len(out)), "shortlist_rows_replaced": int(len(upd))}

    # View statistics and buckets per molecule (effective adducts of the answer's formula when shortlisted)
    form_of_row = sc.drop_duplicates("row_id").set_index("row_id")["formula"]
    meta_by_mf = {k: g for k, g in meta.groupby(["dataset", "molecule_id", "formula"], sort=False)}
    mol_info: dict[tuple[str, str], dict[str, Any]] = {}
    for k, rows in mol_rows.items():
        a_rows = rows[ans[rows]]
        f = None
        for r in list(a_rows) + list(rows):
            if int(r) in form_of_row.index:
                f = form_of_row.loc[int(r)]
                break
        g = meta_by_mf.get((k[0], k[1], f)) if f is not None else None
        if g is None:
            mol_info[k] = {"V": 0, "bucket": "none"}
            continue
        adds = {a for a in g["adduct_eff"].astype(str) if a and a.lower() != "nan"}
        pols = {"+" if a.endswith("+") else "-" for a in adds if a[-1:] in "+-"}
        ces = set(g["collision_energy_ev"].astype(str))
        V = int(g["view_idx"].nunique())
        bucket = "dual_pol" if len(pols) >= 2 else ("multi_add" if len(adds) >= 2 else ("multi_ce" if V >= 2 else "single"))
        mol_info[k] = {"V": V, "bucket": bucket, "n_ce": len(ces)}

    # Standalone readings
    mol_keys = [(str(d), str(m)) for d, m in zip(mols["dataset"], mols["molecule_id"])]
    rr: dict[str, dict[str, np.ndarray]] = {}
    for name, (vh2, vh1) in variants.items():
        rr[name] = {}
        for hf, lab in ((0.25, "blend"), (0.0, "h2"), (1.0, "h1")):
            arr = np.zeros(len(mol_keys))
            for i, k in enumerate(mol_keys):
                rows = mol_rows.get(k)
                if rows is not None:
                    arr[i] = rr25(vh2[rows], vh1[rows], ans[rows], h1_frac=hf)
            rr[name][lab] = arr
    ds_arr = np.array([d for d, _ in mol_keys])
    bucket_arr = np.array([mol_info.get(k, {"bucket": "none"})["bucket"] for k in mol_keys])
    V_arr = np.array([mol_info.get(k, {"V": 0})["V"] for k in mol_keys])
    pub_arr = mols["pubchem_only"].to_numpy(bool)

    slices: dict[str, np.ndarray] = {DS_SHORT[d]: ds_arr == d for d in DS_SHORT}
    slices["dev_pubchem_only"] = pub_arr
    slices["dev_0_4"] = np.ones(len(mol_keys), bool)
    standalone: dict[str, Any] = {"baseline_a_flat": {}, "vs_a_flat": {}}
    for s, m in slices.items():
        standalone["baseline_a_flat"][s] = {
            "n": int(m.sum()), **{lab: float(rr["a_flat"][lab][m].mean()) for lab in ("blend", "h2", "h1")},
            "by_bucket": {b: {"n": int((m & (bucket_arr == b)).sum()),
                              "blend": float(rr["a_flat"]["blend"][m & (bucket_arr == b)].mean()) if (m & (bucket_arr == b)).any() else None}
                          for b in ("dual_pol", "multi_add", "multi_ce", "single")},
        }
    for name in variants:
        if name == "a_flat":
            continue
        standalone["vs_a_flat"][name] = {}
        for s, m in slices.items():
            rec = paired(rr["a_flat"]["blend"][m], rr[name]["blend"][m])
            rec["by_bucket"] = {b: paired(rr["a_flat"]["blend"][m & (bucket_arr == b)], rr[name]["blend"][m & (bucket_arr == b)])
                                for b in ("dual_pol", "multi_add", "multi_ce", "single") if (m & (bucket_arr == b)).any()}
            standalone["vs_a_flat"][name][s] = rec

    # A3 view-count histograms (spectra per molecule in up_to_16, all dev folds)
    vh = {}
    for d, s in DS_SHORT.items():
        v = V_arr[ds_arr == d]
        vh[s] = {"n": int(len(v)), "mean_V": float(v.mean()), "median_V": float(np.median(v)), "max_V": int(v.max()),
                 "n_V_gt_3": int((v > 3).sum()), "n_V_gt_6": int((v > 6).sum()), "n_V_gt_9": int((v > 9).sum()),
                 "hist": {str(int(k)): int(c) for k, c in zip(*np.unique(v, return_counts=True))}}

    per_mol = pd.DataFrame({"dataset": ds_arr, "molecule_id": mols["molecule_id"].astype(str), "V": V_arr, "bucket": bucket_arr,
                            **{f"rr_{n}": rr[n]["blend"] for n in variants}})
    per_mol.to_parquet(WORK / "standalone_per_mol.parquet", index=False)

    rec = {
        "schema": "w15_ma0a_standalone/v1",
        "locks": {"casmi_files_read": 0, "sealed_1_3_read": False, "external_check_read": False, "folds": ["0", "1", "2", "3", "4"]},
        "t07_parity": parity,
        "variant_caches": cache_records,
        "view_count_histograms": vh,
        "standalone": standalone,
        "n_oracle_molecules_changed": int(sum(1 for v in oracle_choice.values() if v["oracle_view"] is not None)),
        "wall_seconds": round(time.monotonic() - t0, 1),
    }
    (RES / "standalone_variants.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    _log(json.dumps({s: standalone["baseline_a_flat"][s]["blend"] for s in slices}))
    for name in variants:
        if name != "a_flat":
            e = standalone["vs_a_flat"][name]
            _log(f"{name:16s} enveda {e['enveda_0_4']['diff']:+.5f} {e['enveda_0_4']['ci95']} | public {e['public_np_0_4']['diff']:+.5f} | gnps {e['gnps_0_4']['diff']:+.5f} | tims {e['timsbench']['diff']:+.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
