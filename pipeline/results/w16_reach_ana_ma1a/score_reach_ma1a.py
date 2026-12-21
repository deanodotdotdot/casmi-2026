"""W16-1A Part A (MA-1A): score every dev04 Stage-2 Reach live-pool row with the installed MA-1A-Joint-Rxn checkpoint.

Rows: each unique `(dataset, molecule_id, key, smiles)` of `track2_reach_v2/score_cache/pools/{ds}_{noref,twins}_live`
for the dev04 molecules (`is_dev04`, folds 0..4), plus every shortlisted known row of those molecules (`--with-known`,
for the parity check against the shipped dev04 MA-1A shortlist cache and for the known-side context features).

Model: `build/w15_ma1a_joint_rxn/w15_ma1a_joint_rxn_ema.pt` with the T07 flags of `w15_ma1a_cv2_0492`
(`per_candidate_formula=True`, `infer_missing_adduct=True`); pure Head-2 `h2` is the channel, Head-1 `h1_bce` is a
diagnostic. Spectra: `evaluation/<ds>/queries/up_to_16_spectra.parquet` (the T07 / MA-0C source). The scoring worker is
MA-0C's (`score_reach_w13c1._score_shard`) with the checkpoint swapped.

Every read goes through the MA-0C `strict_io` guard v2 (dev04 rows only; 0 CASMI; 0 `sealed_1_3`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.w15_ma0c_reach_w13c1 import strict_io  # noqa: E402

strict_io.install_read_guards()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w15_ma0c_reach_w13c1 import score_reach_w13c1 as S0C  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_reach_ana_ma1a"
CKPT_PATH = INPUTS / "w15_ma1a_joint_rxn" / "w15_ma1a_joint_rxn_ema.pt"
POOLS_DIR = INPUTS / "track2_reach_v2" / "score_cache" / "pools"
MA1A_SHORTLIST_PQ = Path("/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/ma1a_dev04_scores.parquet")
DATASETS = S0C.DATASETS


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def collect_rows(limit_per_ds: int | None, with_known: bool) -> pd.DataFrame:
    pairs = strict_io.dev04_pairs()
    frames = []
    for ds in DATASETS:
        ids = {m for d, m in pairs if d == ds}
        for mode in ("noref", "twins"):
            t = pq.read_table(POOLS_DIR / f"{ds}_{mode}_live.parquet", columns=["molecule_id", "key", "smiles"]).to_pandas()
            t["molecule_id"] = t["molecule_id"].astype(str)
            t = t[t["molecule_id"].isin(ids)]
            frames.append(pd.DataFrame({"dataset": ds, "molecule_id": t["molecule_id"], "key": t["key"].astype(str),
                                        "smiles": t["smiles"].astype(str), "is_pool": True, "is_known": False}))
    p = pd.concat(frames, ignore_index=True)
    p = p[p["smiles"].str.len() > 0]
    mols = sorted(set(zip(p["dataset"], p["molecule_id"])))
    if limit_per_ds:
        mols = [x for ds in DATASETS for x in [m for m in mols if m[0] == ds][:limit_per_ds]]
    ms = set(mols)
    p = p[[x in ms for x in zip(p["dataset"], p["molecule_id"])]]
    if with_known:
        b = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet",
                          columns=["dataset", "molecule_id", "key", "smiles", "in_shortlist"]).to_pandas()
        b["molecule_id"] = b["molecule_id"].astype(str)
        b = b[b["in_shortlist"].astype(bool)]
        b = b[[x in ms for x in zip(b["dataset"], b["molecule_id"])]]
        p = pd.concat([p, pd.DataFrame({"dataset": b["dataset"], "molecule_id": b["molecule_id"], "key": b["key"].astype(str),
                                        "smiles": b["smiles"].astype(str), "is_pool": False, "is_known": True})],
                      ignore_index=True)
    g = p.groupby(["dataset", "molecule_id", "key", "smiles"], sort=True).agg(is_pool=("is_pool", "max"),
                                                                            is_known=("is_known", "max")).reset_index()
    return g


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shards", type=int, default=48)
    ap.add_argument("--limit-per-ds", type=int, default=0)
    ap.add_argument("--with-known", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    rows = collect_rows(args.limit_per_ds or None, args.with_known)
    pairs = sorted(set(zip(rows["dataset"], rows["molecule_id"])))
    _log(f"{len(rows):,} rows ({int(rows['is_pool'].sum()):,} pool, {int(rows['is_known'].sum()):,} known), "
         f"{rows['smiles'].nunique():,} unique SMILES, {len(pairs):,} molecules")
    spectra: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DATASETS:
        mids = {m for d, m in pairs if d == ds}
        if mids:
            for m, recs in S0C.load_spectra(ds, mids).items():
                spectra[(ds, m)] = recs
    sizes = rows.groupby(["dataset", "molecule_id"]).size().to_dict()
    order = sorted(pairs, key=lambda p: -sizes[p])
    n_sh = max(1, min(args.shards, len(order)))
    loads = [0] * n_sh
    shard_pairs: list[list[tuple[str, str]]] = [[] for _ in range(n_sh)]
    for p in order:
        j = int(np.argmin(loads))
        shard_pairs[j].append(p)
        loads[j] += sizes[p]
    pair_rows = rows.groupby(["dataset", "molecule_id"]).indices
    payloads = []
    for sid, sp in enumerate(shard_pairs):
        if not sp:
            continue
        idx = np.concatenate([pair_rows[p] for p in sp])
        p2i = {p: i for i, p in enumerate(sp)}
        sub = rows.iloc[idx]
        payloads.append({
            "shard": sid, "ckpt": str(CKPT_PATH), "row_idx": idx,
            "mol_short": np.array([p2i[(d, m)] for d, m in zip(sub["dataset"], sub["molecule_id"])], dtype=np.int64),
            "smiles": sub["smiles"].tolist(), "n_mol": len(sp),
            "mol_spectra": {i: spectra.get(p, []) for i, p in enumerate(sp)},
        })
    h2 = np.full(len(rows), np.nan)
    h1 = np.full(len(rows), np.nan)
    form = np.array([""] * len(rows), dtype=object)
    secs = []
    t_sc = time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 6))) as ex:
        for res in ex.map(S0C._score_shard, payloads):
            h2[res["row_idx"]] = res["h2"]
            h1[res["row_idx"]] = res["h1_bce"]
            form[res["row_idx"]] = res["formula"]
            secs.append(res["seconds"])
            _log(f"shard {res['shard']}: {res['n']:,} rows in {res['seconds']:.1f}s")
    wall_sc = time.time() - t_sc
    out = rows.copy()
    out["formula_neutral"] = form.astype(str)
    out["h2"] = h2
    out["h1_bce"] = h1
    out["scored"] = np.isfinite(h2) & np.isfinite(h1)
    out["has_spectra"] = [bool(spectra.get(p)) for p in zip(out["dataset"], out["molecule_id"])]
    sample = bool(args.limit_per_ds)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = OUT_DIR / f"reach_ma1a_scores{'_sample' if sample else ''}.parquet"
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), out_pq)
    parity: dict[str, Any] = {}
    if args.with_known:
        kn = out[out["is_known"]]
        # Outside the guard's data roots (another worktree's build/): push the dev04 predicate in explicitly.
        pred, _ = strict_io.dev04_predicate(pq.read_schema(MA1A_SHORTLIST_PQ))
        ref = pq.read_table(MA1A_SHORTLIST_PQ, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"],
                            filters=pred).to_pandas()
        ref["molecule_id"] = ref["molecule_id"].astype(str)
        ref = ref.drop_duplicates(["dataset", "molecule_id", "key"])
        mg = kn.merge(ref, on=["dataset", "molecule_id", "key"], how="inner", suffixes=("", "_ref"))
        fin = np.isfinite(mg["h2"]) & np.isfinite(mg["h2_ref"])
        d2 = np.abs(mg.loc[fin, "h2"].to_numpy() - mg.loc[fin, "h2_ref"].to_numpy())
        parity = {"source": str(MA1A_SHORTLIST_PQ), "n_matched": int(fin.sum()),
                  "max_abs_diff_h2": float(d2.max()) if len(d2) else None,
                  "median_abs_diff_h2": float(np.median(d2)) if len(d2) else None,
                  "n_h2_diff_gt_1e-3": int((d2 > 1e-3).sum())}
    receipt = {
        "schema_version": "w16_reach_ma1a_scores/v1",
        "checkpoint": str(CKPT_PATH), "checkpoint_sha256": S0C.sha256_file(CKPT_PATH),
        "flags": {"w13c1_use_per_candidate_formula": True, "w13c1_infer_missing_adduct": True, "subformula_ranker_h1_frac": 0.0},
        "path": str(out_pq), "size_bytes": int(out_pq.stat().st_size), "sha256": S0C.sha256_file(out_pq),
        "rows": int(len(out)), "rows_scored": int(out["scored"].sum()), "rows_pool": int(out["is_pool"].sum()),
        "rows_known": int(out["is_known"].sum()), "molecules": len(pairs),
        "molecules_without_spectra": int(sum(1 for p in pairs if not spectra.get(p))),
        "unique_smiles": int(out["smiles"].nunique()), "known_parity_vs_shipped_shortlist_cache": parity,
        "scoring_wall_seconds": round(wall_sc, 1), "worker_cpu_seconds": round(float(sum(secs)), 1),
        "rows_per_wall_second": round(len(out) / max(wall_sc, 1e-9), 2), "workers": int(min(args.workers, 6)),
        "elapsed_seconds": round(time.time() - t0, 1),
        **strict_io.lock_receipt(),
    }
    (RES_DIR / f"reach_ma1a_receipt{'_sample' if sample else ''}.json").write_text(json.dumps(receipt, indent=2) + "\n",
                                                                                 encoding="utf-8")
    _log(json.dumps({k: receipt[k] for k in ("rows", "rows_scored", "known_parity_vs_shipped_shortlist_cache",
                                              "scoring_wall_seconds", "rows_per_wall_second")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
