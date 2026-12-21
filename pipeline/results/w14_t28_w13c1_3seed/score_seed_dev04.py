"""Fast sharded 0-CU CPU scorer for W13-C1 checkpoints on strict `is_dev04` (`T07` bugfixed).

Scores one or more W13-C1 checkpoints (e.g. `last.pt` + `best_ema.pt` in a single shared-featurization
pass!) over all strict `is_dev04` (`fold in 0..4`, 0 `external_check`, 0 CASMI) rows of `dev04_cube`
with `use_per_candidate_formula=True` and `infer_missing_adduct=True`.

Writes one parquet per checkpoint with exact `w13c1_v2_dev04_scores_t07.parquet` key alignment:
  `['dataset', 'molecule_id', 'key', 'orig_row', 'h2', 'h1_bce', 'z_h2', 'z_h1_bce']`.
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
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.subformula_ranker.ensemble_scorer import EnsembleSubformulaRankerScorer  # noqa: E402

DEV04_FOLDS: frozenset[str] = frozenset({"0", "1", "2", "3", "4"})


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _load_dev04_spectra(mols_dev: pd.DataFrame) -> dict[tuple[str, str], list[dict[str, Any]]]:
    DC.assert_no_casmi(DC.DEV_DATASETS)
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DC.DEV_DATASETS:
        ds_dir = Path(eval_idx["datasets"][ds]["dir"])
        sp_path = ds_dir / "queries" / "up_to_16_spectra.parquet"
        dev_ids = set(mols_dev.loc[mols_dev["dataset"] == ds, "molecule_id"].astype(str))
        if not dev_ids:
            continue
        tbl = pq.read_table(
            sp_path,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "collision_energy_ev",
            ],
        ).to_pandas()
        tbl = tbl[tbl["molecule_id"].astype(str).isin(dev_ids)]
        for row in tbl.itertuples(index=False):
            out.setdefault((ds, str(row.molecule_id)), []).append({
                "mzs": np.asarray(row.ms2_mzs, dtype=np.float64),
                "intensities": np.asarray(row.ms2_normalized_intensities, dtype=np.float64),
                "precursor_mz": float(row.precursor_mz),
                "adduct": str(row.adduct),
                "collision_energy_ev": row.collision_energy_ev,
            })
    return out


def _score_shard(payload: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    shard_id = int(payload["shard_id"])
    ckpt_paths = [Path(p) for p in payload["ckpt_paths"]]
    row_indices: np.ndarray = payload["row_indices"]
    mol_short: np.ndarray = payload["mol_short"]
    smiles_short: list[str] = payload["smiles_short"]
    mol_spectra: dict[int, list[dict[str, Any]]] = payload["mol_spectra"]
    n_mol = int(payload["n_mol"])

    t0 = time.monotonic()
    scorer = EnsembleSubformulaRankerScorer(
        ckpt_paths, device="cpu", use_amp=False, mol_batch_size=256, spec_batch_size=128
    )
    res = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=n_mol,
        use_per_candidate_formula=True,
        infer_missing_adduct=True,
        calibrate_per_query_zscore=True,
        renormalize_ensemble_z=True,
        return_per_checkpoint=True,
    )
    per_ckpt = [
        {
            "h2": pk["h2"].astype(np.float64, copy=False),
            "h1_bce": pk["h1_bce"].astype(np.float64, copy=False),
            "z_h2": pk["z_h2"].astype(np.float64, copy=False),
            "z_h1_bce": pk["z_h1_bce"].astype(np.float64, copy=False),
        }
        for pk in res["per_checkpoint"]
    ]
    dt = time.monotonic() - t0
    print(
        f"[{time.strftime('%H:%M:%S')}] shard {shard_id}: {len(smiles_short):,} rows "
        f"({n_mol:,} mols, {len(ckpt_paths)} ckpts) in {dt:.1f}s",
        flush=True,
    )
    return {"row_indices": row_indices, "per_ckpt": per_ckpt}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sharded 0-CU CPU T07 dev04 scorer for 1..K W13-C1 checkpoints")
    ap.add_argument("--ckpts", nargs="+", type=Path, required=True)
    ap.add_argument("--out-parquets", nargs="+", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if len(args.ckpts) != len(args.out_parquets):
        raise ValueError("--ckpts and --out-parquets must have the same length")
    for p in args.ckpts:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")

    t0 = time.monotonic()
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    mols = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(
        cube_dir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist"],
    ).to_pandas()
    DC.assert_no_casmi(mols["dataset"].astype(str).unique().tolist())

    fold_ok = mols["fold"].astype(str).isin(DEV04_FOLDS)
    dev_mask = fold_ok & (mols["is_dev04"].astype(bool) if "is_dev04" in mols.columns else True)
    mols_dev = mols.loc[dev_mask].reset_index(drop=True)
    allowed = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))
    bmask = np.array(
        [(d, m) in allowed for d, m in zip(base["dataset"].astype(str), base["molecule_id"].astype(str))],
        dtype=bool,
    )
    base_dev = base.loc[bmask].reset_index(drop=True)
    n_rows = len(base_dev)
    _log(
        f"Loaded strict is_dev04 cube: {len(mols_dev):,} mols, {n_rows:,} rows "
        f"(in_shortlist={int(base_dev['in_shortlist'].sum()):,}, 0 external_check, 0 CASMI)"
    )

    spectra_by_key = _load_dev04_spectra(mols_dev)
    mol_keys = list(dict.fromkeys(zip(base_dev["dataset"].astype(str), base_dev["molecule_id"].astype(str))))
    n_workers = max(1, min(int(args.workers), len(mol_keys)))

    # Group row indices by molecule key
    rows_by_key: dict[tuple[str, str], list[int]] = {}
    for idx, (d, m) in enumerate(zip(base_dev["dataset"].astype(str), base_dev["molecule_id"].astype(str))):
        rows_by_key.setdefault((d, m), []).append(idx)

    # Round-robin shard molecules for balanced load
    shards_keys: list[list[tuple[str, str]]] = [[] for _ in range(n_workers)]
    for i, mk in enumerate(mol_keys):
        shards_keys[i % n_workers].append(mk)

    smiles_all = base_dev["smiles"].fillna("").astype(str).tolist()
    payloads: list[dict[str, Any]] = []
    for sid, skeys in enumerate(shards_keys):
        r_idx: list[int] = []
        m_arr: list[int] = []
        smis: list[str] = []
        mspec: dict[int, list[dict[str, Any]]] = {}
        for local_mi, mk in enumerate(skeys):
            mspec[local_mi] = spectra_by_key.get(mk, [])
            for ri in rows_by_key[mk]:
                r_idx.append(ri)
                m_arr.append(local_mi)
                smis.append(smiles_all[ri])
        payloads.append({
            "shard_id": sid,
            "ckpt_paths": [str(p) for p in args.ckpts],
            "row_indices": np.asarray(r_idx, dtype=np.int64),
            "mol_short": np.asarray(m_arr, dtype=np.int64),
            "smiles_short": smis,
            "mol_spectra": mspec,
            "n_mol": len(skeys),
        })

    n_ckpts = len(args.ckpts)
    h2_all = [np.full(n_rows, np.nan, dtype=np.float64) for _ in range(n_ckpts)]
    h1_all = [np.full(n_rows, np.nan, dtype=np.float64) for _ in range(n_ckpts)]
    zh2_all = [np.zeros(n_rows, dtype=np.float64) for _ in range(n_ckpts)]
    zh1_all = [np.zeros(n_rows, dtype=np.float64) for _ in range(n_ckpts)]

    _log(f"Scoring {n_ckpts} checkpoint(s) across {n_workers} CPU workers (OMP_NUM_THREADS=1)...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_score_shard, payloads):
            ri = res["row_indices"]
            for k in range(n_ckpts):
                h2_all[k][ri] = res["per_ckpt"][k]["h2"]
                h1_all[k][ri] = res["per_ckpt"][k]["h1_bce"]
                zh2_all[k][ri] = res["per_ckpt"][k]["z_h2"]
                zh1_all[k][ri] = res["per_ckpt"][k]["z_h1_bce"]

    for k, out_pq in enumerate(args.out_parquets):
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.DataFrame({
            "dataset": base_dev["dataset"].astype(str),
            "molecule_id": base_dev["molecule_id"].astype(str),
            "key": base_dev["key"].astype(str),
            "orig_row": base_dev["orig_row"].to_numpy(dtype=np.int64),
            "h2": h2_all[k],
            "h1_bce": h1_all[k],
            "z_h2": zh2_all[k],
            "z_h1_bce": zh1_all[k],
        })
        pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_pq)
        _log(
            f"Wrote {out_pq} ({len(out_df):,} rows, finite_h2={int(np.isfinite(h2_all[k]).sum()):,}, "
            f"sha256={_sha256_file(out_pq)[:12]}...)"
        )
    _log(f"Done in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
