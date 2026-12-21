"""Sharded 0-CU CPU scorer for T29 DPO-post-trained W13-C1 across all 4 `dev04_cube` datasets.

Strictly uses `cand["in_shortlist"]` (NEVER `ctx["short"]`), `fold in {"0", "1", "2", "3", "4"}`,
`assert_no_casmi(...)`, `per_candidate_formula=True`, and `infer_missing_adduct=True`.
Uses spawn multiprocessing (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) to avoid PyArrow
fork deadlocks and stay within the swarm CPU budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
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
import torch  # noqa: E402

from pipeline.evaluation.dev04_cube import DEFAULT_SHARED_CUBE, DEV_DATASETS, assert_no_casmi  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer  # noqa: E402

DEFAULT_OUT_PARQUET = OUT / "w14_t29_w13c1_dpo_cho" / "t29_ema_dev04_scores.parquet"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _score_shard(payload: dict[str, Any]) -> list[tuple[str, str, str, int, float, float, float, float]]:
    """Worker: score one shard of `(ds, mid)` molecules on 1 CPU thread."""
    torch.set_num_threads(1)
    shard_id = int(payload["shard_id"])
    ckpt_path = Path(payload["ckpt_path"])
    pairs: list[tuple[str, str]] = payload["pairs"]
    mol_short: np.ndarray = payload["mol_short"]
    smiles_short: list[str] = payload["smiles_short"]
    row_keys: list[tuple[str, str, str, int]] = payload["row_keys"]
    mol_spectra: dict[int, list[dict[str, Any]]] = payload["mol_spectra"]

    t0 = time.monotonic()
    scorer = SubformulaRankerScorer(
        ckpt_path, device="cpu", use_amp=False, mol_batch_size=256, spec_batch_size=128
    )
    raw = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=len(pairs),
        per_candidate_formula=True,
        infer_missing_adduct=True,
    )
    print(
        f"[{time.strftime('%H:%M:%S')}] shard {shard_id}: scored {len(smiles_short):,} rows "
        f"({len(scorer._smi_cache):,} uniq SMILES, {len(pairs):,} mols) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    h2 = raw["h2"]
    h1 = raw["h1_bce"]
    zh2 = raw["z_h2"]
    zh1 = raw["z_h1_bce"]
    return [
        (d, m, k, r, float(h2[i]), float(h1[i]), float(zh2[i]), float(zh1[i]))
        for i, (d, m, k, r) in enumerate(row_keys)
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-parquet", type=Path, default=DEFAULT_OUT_PARQUET)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    mols_df = pq.read_table(DEFAULT_SHARED_CUBE / "molecules.parquet").to_pandas()
    if "fold" in mols_df.columns:
        mols_df = mols_df[mols_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})].copy()
    assert_no_casmi(mols_df["dataset"].unique().tolist())

    cands_df = pq.read_table(
        DEFAULT_SHARED_CUBE / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist"],
    ).to_pandas()
    assert_no_casmi(cands_df["dataset"].unique().tolist())

    allowed_pairs = set(zip(mols_df["dataset"].astype(str), mols_df["molecule_id"].astype(str)))
    in_allowed = np.asarray(
        [
            (str(d), str(m)) in allowed_pairs
            for d, m in zip(cands_df["dataset"].astype(str), cands_df["molecule_id"].astype(str))
        ],
        dtype=bool,
    )
    sl_df = cands_df[cands_df["in_shortlist"].astype(bool).to_numpy() & in_allowed].reset_index(drop=True)

    # Load all dev04 spectra (0 CASMI reads)
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    spec_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DEV_DATASETS:
        sp = Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
        sdf = pq.read_table(
            sp,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
        ).to_pandas()
        ds_ids = set(mols_df[mols_df["dataset"] == ds]["molecule_id"].astype(str))
        sdf["molecule_id"] = sdf["molecule_id"].astype(str)
        sdf = sdf[sdf["molecule_id"].isin(ds_ids)]
        for _, r in sdf.iterrows():
            pair = (ds, str(r["molecule_id"]))
            spec_by_pair.setdefault(pair, []).append(
                {
                    "mzs": np.asarray(r["ms2_mzs"], dtype=np.float64),
                    "intensities": np.asarray(r["ms2_normalized_intensities"], dtype=np.float64),
                    "precursor_mz": float(r["precursor_mz"]),
                    "adduct": str(r["adduct"]),
                    "collision_energy_ev": r["collision_energy_ev"],
                }
            )

    # Group shortlist rows by molecule and split evenly across shards
    all_pairs = sorted(set(zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str))))
    pair_to_rows: dict[tuple[str, str], list[int]] = {}
    for i, (d, m) in enumerate(zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str))):
        pair_to_rows.setdefault((d, m), []).append(i)

    n_workers = max(1, int(args.workers))
    n_shards = max(n_workers * 2, 10)
    shard_pairs: list[list[tuple[str, str]]] = [[] for _ in range(n_shards)]
    for idx_p, p in enumerate(all_pairs):
        shard_pairs[idx_p % n_shards].append(p)

    ds_col = sl_df["dataset"].astype(str).tolist()
    mid_col = sl_df["molecule_id"].astype(str).tolist()
    key_col = sl_df["key"].astype(str).tolist()
    orig_col = sl_df["orig_row"].astype(int).tolist()
    smi_col = sl_df["smiles"].astype(str).tolist()

    payloads: list[dict[str, Any]] = []
    for sid, spairs in enumerate(shard_pairs):
        if not spairs:
            continue
        p_to_local = {p: i for i, p in enumerate(spairs)}
        mol_short_l: list[int] = []
        smiles_l: list[str] = []
        row_keys_l: list[tuple[str, str, str, int]] = []
        mol_spectra_l: dict[int, list[dict[str, Any]]] = {}
        for p in spairs:
            li = p_to_local[p]
            if p in spec_by_pair:
                mol_spectra_l[li] = spec_by_pair[p]
            for r_i in pair_to_rows[p]:
                mol_short_l.append(li)
                smiles_l.append(smi_col[r_i])
                row_keys_l.append((ds_col[r_i], mid_col[r_i], key_col[r_i], orig_col[r_i]))
        payloads.append(
            {
                "shard_id": sid,
                "ckpt_path": str(args.ckpt),
                "pairs": spairs,
                "mol_short": np.asarray(mol_short_l, dtype=np.int64),
                "smiles_short": smiles_l,
                "row_keys": row_keys_l,
                "mol_spectra": mol_spectra_l,
            }
        )

    _log(
        f"Scoring {len(sl_df):,} dev04 shortlist rows across {len(all_pairs):,} mols "
        f"in {len(payloads)} shards ({n_workers} spawn workers) with {args.ckpt}"
    )
    rows_all: list[tuple[str, str, str, int, float, float, float, float]] = []
    if n_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            for chunk in pool.imap_unordered(_score_shard, payloads):
                rows_all.extend(chunk)
    else:
        for pl in payloads:
            rows_all.extend(_score_shard(pl))

    out_df = pd.DataFrame(
        rows_all,
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce", "z_h2", "z_h1_bce"],
    )
    out_p = Path(args.out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_p, compression="zstd")
    meta = {
        "ckpt": str(args.ckpt),
        "out_parquet": str(out_p),
        "rows": len(out_df),
        "bytes": int(out_p.stat().st_size),
        "sha256": _sha256_file(out_p),
        "casmi_files_read": 0,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    _log(f"Done: {json.dumps(meta)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
