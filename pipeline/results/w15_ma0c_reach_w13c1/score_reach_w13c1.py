"""MA-0C Part A: score every dev04 Stage-2 Reach novel and `#78` vouched candidate with shipped W13-C1 v2 + T07.

Scores each unique `(dataset, molecule_id, smiles)` in
  * `track2_reach_v2/score_cache/pools/{ds}_{noref,twins}_{live,v3}.parquet` (novel pools), and
  * `w14_t13_vouch_cache/{dev_2_3,dev04_rest}_{ds}_{mode}.json` (`#78` vouched index candidates)
with `w13c1_subformula_v2_last.pt` and the exact T07 flags
(`per_candidate_formula=True`, `infer_missing_adduct=True`; `h1_frac=0.25` is applied downstream).

Spectra: `evaluation/<ds>/queries/up_to_16_spectra.parquet` (the same source as the T07 dev04 cache).
Every read goes through `strict_io` (folds 0..4 only, 0 CASMI, 0 `sealed_1_3`, 0 `external_check`).

Output: `build/w15_ma0c_reach_w13c1/reach_w13c1_scores.parquet` and a JSON receipt with size, rows,
SHA-256 and a vouched-row parity check against the T07 known-candidate cache.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w15_ma0c_reach_w13c1 import strict_io  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
OUT_DIR = OUT / "w15_ma0c_reach_w13c1"
OUT_PQ = OUT_DIR / "reach_w13c1_scores.parquet"
CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
POOLS_DIR = INPUTS / "track2_reach_v2" / "score_cache" / "pools"
VOUCH_DIR = INPUTS / "w14_t13_vouch_cache"
T07_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
POOL_KINDS: tuple[str, ...] = ("noref_live", "twins_live", "noref_v3", "twins_v3")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_spectra(ds: str, mids: set[str]) -> dict[str, list[dict[str, Any]]]:
    sp = Path(catalog.entry(ds)["dir"]) / "queries" / "up_to_16_spectra.parquet"
    sdf = pq.read_table(
        sp,
        columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
    ).to_pandas()
    sdf["molecule_id"] = sdf["molecule_id"].astype(str)
    sdf = sdf[sdf["molecule_id"].isin(mids)]
    out: dict[str, list[dict[str, Any]]] = {}
    for r in sdf.itertuples(index=False):
        out.setdefault(str(r.molecule_id), []).append({
            "mzs": np.asarray(r.ms2_mzs, dtype=np.float64),
            "intensities": np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
            "precursor_mz": float(r.precursor_mz),
            "adduct": str(r.adduct),
            "collision_energy_ev": r.collision_energy_ev,
        })
    return out


def _index_smiles_map() -> dict[tuple[str, str, str], str]:
    """`(dataset, molecule_id, key) -> index SMILES` of shortlisted known candidates.

    Live production scores a `#78` vouched row with the known-candidate W13-C1 score of the INDEX
    SMILES (the vouch cache may carry a stereo/tautomer variant with the same IK14 key), so offline
    vouched rows are re-scored on the index SMILES for exact parity.
    """
    b = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "smiles", "in_shortlist"],
    ).to_pandas()
    b = b[b["in_shortlist"].astype(bool)].drop_duplicates(["dataset", "molecule_id", "key"])
    return {
        (str(d), str(m), str(k)): str(s)
        for d, m, k, s in zip(b["dataset"], b["molecule_id"], b["key"], b["smiles"])
    }


def collect_rows(limit_mols: int | None = None) -> pd.DataFrame:
    pairs = strict_io.dev04_pairs()
    idx_smi = _index_smiles_map()
    frames: list[pd.DataFrame] = []
    for ds in DATASETS:
        ds_ids = {m for d, m in pairs if d == ds}
        for kind in POOL_KINDS:
            p = POOLS_DIR / f"{ds}_{kind}.parquet"
            if not p.is_file():
                continue
            t = pq.read_table(p, columns=["molecule_id", "condition", "key", "smiles"]).to_pandas()
            t = t[t["molecule_id"].astype(str).isin(ds_ids)]
            frames.append(pd.DataFrame({
                "dataset": ds, "molecule_id": t["molecule_id"].astype(str), "key": t["key"].astype(str),
                "smiles": t["smiles"].astype(str), "src": kind,
            }))
        for scope in ("dev_2_3", "dev04_rest"):
            for mode in ("noref", "twins"):
                p = VOUCH_DIR / f"{scope}_{ds}_{mode}.json"
                strict_io.assert_path_allowed(p)
                if not p.is_file():
                    continue
                data = json.loads(p.read_text(encoding="utf-8"))
                recs = [
                    (str(mid), str(r.get("key", "")),
                     idx_smi.get((ds, str(mid), str(r.get("key", ""))), str(r.get("smiles", ""))))
                    for mid, rows in data.get("vouch_by_mol", {}).items() if str(mid) in ds_ids
                    for r in rows
                ]
                if recs:
                    frames.append(pd.DataFrame({
                        "dataset": ds, "molecule_id": [x[0] for x in recs], "key": [x[1] for x in recs],
                        "smiles": [x[2] for x in recs], "src": f"vouch_{mode}",
                    }))
    allr = pd.concat(frames, ignore_index=True)
    allr = allr[allr["smiles"].str.len() > 0]
    flags = pd.crosstab([allr["dataset"], allr["molecule_id"], allr["key"], allr["smiles"]], allr["src"]).reset_index()
    for c in list(POOL_KINDS) + ["vouch_noref", "vouch_twins"]:
        if c not in flags.columns:
            flags[c] = 0
        flags[c] = flags[c].to_numpy() > 0
    flags["is_vouched"] = flags["vouch_noref"] | flags["vouch_twins"]
    flags["is_novel_pool"] = flags[list(POOL_KINDS)].any(axis=1)
    if limit_mols:
        keep = sorted(set(zip(flags["dataset"], flags["molecule_id"])))[:limit_mols]
        ks = set(keep)
        flags = flags[[p in ks for p in zip(flags["dataset"], flags["molecule_id"])]]
    return flags.reset_index(drop=True)


def _score_shard(payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    torch.set_num_threads(1)
    t0 = time.time()
    scorer = SubformulaRankerScorer(payload["ckpt"], device="cpu", use_amp=False, mol_batch_size=256, spec_batch_size=128)
    raw = scorer.score_shortlist(
        mol_short=payload["mol_short"], smiles_short=payload["smiles"], mol_spectra=payload["mol_spectra"],
        n_mol=payload["n_mol"], per_candidate_formula=True, infer_missing_adduct=True,
    )
    forms = [scorer._get_smiles_formula(s, neutralize=True) for s in payload["smiles"]]
    return {
        "row_idx": payload["row_idx"], "h2": raw["h2"], "h1_bce": raw["h1_bce"], "formula": forms,
        "seconds": time.time() - t0, "n": len(payload["smiles"]), "shard": payload["shard"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shards", type=int, default=48)
    ap.add_argument("--limit-mols", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT_PQ)
    args = ap.parse_args(argv)
    t0 = time.time()
    strict_io.install_read_guards()
    rows = collect_rows(args.limit_mols or None)
    _log(f"{len(rows):,} unique (dataset, molecule_id, key, smiles) rows "
         f"({int(rows['is_novel_pool'].sum()):,} pool, {int(rows['is_vouched'].sum()):,} vouched, "
         f"{rows['smiles'].nunique():,} unique SMILES, {rows[['dataset','molecule_id']].drop_duplicates().shape[0]:,} molecules)")

    spectra: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DATASETS:
        mids = set(rows.loc[rows["dataset"] == ds, "molecule_id"])
        if mids:
            for m, recs in load_spectra(ds, mids).items():
                spectra[(ds, m)] = recs
    pairs = sorted(set(zip(rows["dataset"], rows["molecule_id"])))
    sizes = rows.groupby(["dataset", "molecule_id"]).size().to_dict()
    # Greedy balanced sharding by row count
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
    shard_secs = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 6))) as ex:
        for res in ex.map(_score_shard, payloads):
            h2[res["row_idx"]] = res["h2"]
            h1[res["row_idx"]] = res["h1_bce"]
            form[res["row_idx"]] = res["formula"]
            shard_secs.append(res["seconds"])
            _log(f"shard {res['shard']}: {res['n']:,} rows in {res['seconds']:.1f}s")
    out = rows.copy()
    out["formula_neutral"] = form.astype(str)
    out["h2"] = h2
    out["h1_bce"] = h1
    out["scored"] = np.isfinite(h2) & np.isfinite(h1)
    out["has_spectra"] = [bool(spectra.get(p)) for p in zip(out["dataset"], out["molecule_id"])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), args.out)

    # Vouched-row parity vs T07 known-candidate cache (same model, same flags, same spectra source)
    vt = out[out["is_vouched"]]
    t07 = pq.read_table(T07_PQ, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"]).to_pandas()
    t07 = t07.drop_duplicates(["dataset", "molecule_id", "key"])
    mg = vt.merge(t07, on=["dataset", "molecule_id", "key"], how="inner", suffixes=("", "_t07"))
    fin = np.isfinite(mg["h2"]) & np.isfinite(mg["h2_t07"])
    d2 = np.abs(mg.loc[fin, "h2"].to_numpy() - mg.loc[fin, "h2_t07"].to_numpy())
    d1 = np.abs(mg.loc[fin, "h1_bce"].to_numpy() - mg.loc[fin, "h1_bce_t07"].to_numpy())
    receipt = {
        "schema_version": "w15_ma0c_reach_w13c1_scores/v1",
        "checkpoint": str(CKPT_PATH), "checkpoint_sha256": sha256_file(CKPT_PATH),
        "flags": {"w13c1_use_per_candidate_formula": True, "w13c1_infer_missing_adduct": True, "subformula_ranker_h1_frac": 0.25},
        "path": str(args.out), "size_bytes": int(args.out.stat().st_size), "sha256": sha256_file(args.out),
        "rows": int(len(out)), "rows_scored": int(out["scored"].sum()),
        "rows_pool": int(out["is_novel_pool"].sum()), "rows_vouched": int(out["is_vouched"].sum()),
        "rows_by_src": {c: int(out[c].sum()) for c in list(POOL_KINDS) + ["vouch_noref", "vouch_twins"]},
        "molecules": int(len(pairs)), "molecules_without_spectra": int(sum(1 for p in pairs if not spectra.get(p))),
        "unique_smiles": int(out["smiles"].nunique()),
        "vouched_parity_vs_t07": {
            "n_matched": int(fin.sum()),
            "max_abs_diff_h2": float(d2.max()) if len(d2) else None,
            "max_abs_diff_h1_bce": float(d1.max()) if len(d1) else None,
            "n_h2_diff_gt_1e-3": int((d2 > 1e-3).sum()),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
        "worker_cpu_seconds": round(float(sum(shard_secs)), 1),
        **strict_io.lock_receipt(),
    }
    rec_path = RES_DIR / ("reach_w13c1_scores_receipt.json" if not args.limit_mols else "reach_w13c1_scores_receipt_sample.json")
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _log(json.dumps({k: receipt[k] for k in ("rows", "rows_scored", "vouched_parity_vs_t07", "elapsed_seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
