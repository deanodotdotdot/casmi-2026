#!/usr/bin/env python3
"""0-CU parallel CPU scorer for Wave 25A Stage-1 100% leak-free holdouts (Enveda 168 + TIMS Bench 17).

Strict locks:
  - Reads ONLY `enveda_natural_products` (168 `is_dev04`) and `timsbench_plant_standards` (17).
  - ZERO CASMI reads, ZERO `sealed_1_3` reads, ZERO `external_check` rows.
  - Loads checkpoint strictly via `weights_only=True` (`use_ema=True`).
  - Runs exact `P3 blind == 0.0` and `P3 stereo == 0.0` checks on holdout candidates.
  - Respects host CPU budget (`nice -n 10`, `OMP_NUM_THREADS=1`, `TORCH_NUM_THREADS=1` per worker).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.fiora_timstof.chemistry import strip_stereo  # noqa: E402
from pipeline.fiora_timstof.model import load_checkpoint  # noqa: E402
from pipeline.fiora_timstof.scoring import featurize_smiles_map, score_candidate_queries  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

HOLDOUT_DATASETS = ("enveda_natural_products", "timsbench_plant_standards")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _build_qmap(qdf: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in qdf.itertuples(index=False):
        key = f"{r.dataset}|{r.molecule_id}"
        out.setdefault(key, []).append({
            "mz": r.ms2_mzs,
            "inten": r.ms2_normalized_intensities,
            "precursor_mz": r.precursor_mz,
            "adduct": r.adduct,
            "ionization_mode": r.ionization_mode,
            "instrument_class": r.instrument_type,
            "instrument_type": r.instrument_type,
            "ce_ev": r.collision_energy_ev,
        })
    return out


def _score_shard_worker(task: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    ckpt_path = Path(task["ckpt_path"])
    model, _ = load_checkpoint(ckpt_path, device="cpu", use_ema=True)
    max_frags = int(model.cfg.max_frags)

    smiles: list[str] = task["smiles"]
    mids: list[str] = task["mids"]
    q3_map: dict[str, list[dict[str, Any]]] = task["q3_map"]
    q16_map: dict[str, list[dict[str, Any]]] = task["q16_map"]
    batch_size = int(task["batch_size"])

    uniq_canon = sorted({c for s in smiles if (c := strip_stereo(s)) is not None})
    gcache = featurize_smiles_map(uniq_canon, n_proc=1, max_frags=max_frags)

    s16 = score_candidate_queries(model, smiles, mids, q16_map, device="cpu", batch_size=batch_size, n_proc=1, graph_cache=gcache)
    s3 = score_candidate_queries(model, smiles, mids, q3_map, device="cpu", batch_size=batch_size, n_proc=1, graph_cache=gcache)
    s3_unk = score_candidate_queries(
        model, smiles, mids, q3_map, device="cpu", batch_size=batch_size, n_proc=1, instrument_override=0, graph_cache=gcache
    )
    s3_qtof = score_candidate_queries(
        model, smiles, mids, q3_map, device="cpu", batch_size=batch_size, n_proc=1, instrument_override=3, graph_cache=gcache
    )

    # P3 blind control on this shard
    blind_q = {
        k: [{
            "mz": [], "inten": [], "precursor_mz": v[0]["precursor_mz"], "adduct": v[0]["adduct"],
            "ionization_mode": v[0]["ionization_mode"], "instrument_class": v[0]["instrument_class"],
            "instrument_type": v[0]["instrument_type"], "ce_ev": v[0]["ce_ev"],
        }]
        for k, v in q3_map.items()
    }
    s3_blind = score_candidate_queries(model, smiles, mids, blind_q, device="cpu", batch_size=batch_size, n_proc=1, graph_cache=gcache)
    max_blind = float(np.max(np.abs(s3_blind["hybrid"]))) if len(s3_blind["hybrid"]) else 0.0

    # P3 stereo control on up to 80 stereo candidates per shard
    st_idx = [i for i, s in enumerate(smiles) if ("@" in s or "/" in s or "\\" in s)][:80]
    max_stereo = 0.0
    if st_idx:
        st_raw = [smiles[i] for i in st_idx]
        st_strip = [strip_stereo(s) or s for s in st_raw]
        st_mids = [mids[i] for i in st_idx]
        st_both = score_candidate_queries(
            model, st_raw + st_strip, st_mids + st_mids, q3_map, device="cpu", batch_size=batch_size, n_proc=1, graph_cache=gcache
        )
        n_st = len(st_idx)
        max_stereo = float(np.max(np.abs(st_both["hybrid"][:n_st] - st_both["hybrid"][n_st:])))

    return {
        "row_pos": task["row_pos"],
        "fiora_u16_hybrid": s16["hybrid"],
        "fiora_u16_cosine": s16["cosine"],
        "fiora_u16_entropy": s16["entropy"],
        "fiora_u16_n_spec": s16["n_scored_spectra"],
        "fiora_u3_hybrid": s3["hybrid"],
        "fiora_u3_cosine": s3["cosine"],
        "fiora_u3_entropy": s3["entropy"],
        "fiora_u3_n_spec": s3["n_scored_spectra"],
        "fiora_u3_hybrid_inst_unk": s3_unk["hybrid"],
        "fiora_u3_hybrid_inst_qtof": s3_qtof["hybrid"],
        "fiora_u3_blind": s3_blind["hybrid"],
        "max_blind": max_blind,
        "max_stereo": max_stereo,
        "n_stereo_checked": len(st_idx),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score 100% leak-free Enveda(168) + TIMS Bench(17) holdouts on local CPU (0 CU).")
    ap.add_argument("--ckpt", type=Path, default=OUT / "w25a_timstof_np_fwd_finetune" / "colab_out" / "fiora_timstof_np_best.pt")
    ap.add_argument("--bundle-tar", type=Path, default=INPUTS / "w18b_c2a_fiora_ik14_v2" / "dev04_bundle.tar")
    ap.add_argument("--out", type=Path, default=OUT / "w25a_timstof_np_fwd_finetune" / "colab_out" / "holdout_scores_best.parquet")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    t0 = time.time()
    _log(f"Loading holdout Enveda(168) + TIMS Bench(17) from {args.bundle_tar}...")
    with tarfile.open(args.bundle_tar, "r") as tf:
        cand = pq.read_table(io.BytesIO(tf.extractfile("candidates.parquet").read())).to_pandas()
        q3 = pq.read_table(io.BytesIO(tf.extractfile("queries_up_to_3_spectra.parquet").read())).to_pandas()
        q16 = pq.read_table(io.BytesIO(tf.extractfile("queries_up_to_16_spectra.parquet").read())).to_pandas()

    cand = cand[cand["dataset"].isin(HOLDOUT_DATASETS)].reset_index(drop=True)
    q3 = q3[q3["dataset"].isin(HOLDOUT_DATASETS)].reset_index(drop=True)
    q16 = q16[q16["dataset"].isin(HOLDOUT_DATASETS)].reset_index(drop=True)
    q3_all = _build_qmap(q3)
    q16_all = _build_qmap(q16)

    cand["mid_key"] = cand["dataset"].astype(str) + "|" + cand["molecule_id"].astype(str)
    uniq_mids = sorted(cand["mid_key"].unique().tolist())
    n_workers = max(1, min(int(args.workers), len(uniq_mids)))
    _log(f"Scoring {len(uniq_mids)} holdout mols ({len(cand):,} candidate rows) on {n_workers} CPU workers (0.0 CU)...")

    shards = [set(uniq_mids[w::n_workers]) for w in range(n_workers)]
    tasks = []
    for w, mset in enumerate(shards):
        mask = cand["mid_key"].isin(mset).to_numpy()
        pos = np.flatnonzero(mask)
        tasks.append({
            "ckpt_path": str(args.ckpt),
            "row_pos": pos,
            "smiles": cand.loc[mask, "smiles"].astype(str).tolist(),
            "mids": cand.loc[mask, "mid_key"].astype(str).tolist(),
            "q3_map": {m: q3_all[m] for m in mset if m in q3_all},
            "q16_map": {m: q16_all[m] for m in mset if m in q16_all},
            "batch_size": args.batch_size,
        })

    n_rows = len(cand)
    cols_out: dict[str, np.ndarray] = {
        "fiora_u16_hybrid": np.zeros(n_rows, dtype=np.float64),
        "fiora_u16_cosine": np.zeros(n_rows, dtype=np.float64),
        "fiora_u16_entropy": np.zeros(n_rows, dtype=np.float64),
        "fiora_u16_n_spec": np.zeros(n_rows, dtype=np.int32),
        "fiora_u3_hybrid": np.zeros(n_rows, dtype=np.float64),
        "fiora_u3_cosine": np.zeros(n_rows, dtype=np.float64),
        "fiora_u3_entropy": np.zeros(n_rows, dtype=np.float64),
        "fiora_u3_n_spec": np.zeros(n_rows, dtype=np.int32),
        "fiora_u3_hybrid_inst_unk": np.zeros(n_rows, dtype=np.float64),
        "fiora_u3_hybrid_inst_qtof": np.zeros(n_rows, dtype=np.float64),
        "fiora_u3_blind": np.zeros(n_rows, dtype=np.float64),
    }
    max_blind = 0.0
    max_stereo = 0.0
    n_stereo_checked = 0

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done_i, res in enumerate(ex.map(_score_shard_worker, tasks), start=1):
            pos = res["row_pos"]
            for k in cols_out:
                cols_out[k][pos] = res[k]
            max_blind = max(max_blind, float(res["max_blind"]))
            max_stereo = max(max_stereo, float(res["max_stereo"]))
            n_stereo_checked += int(res["n_stereo_checked"])
            _log(f"  Completed shard {done_i}/{n_workers} ({len(pos):,} rows, elapsed={time.time()-t0:.1f}s)")

    assert max_blind == 0.0, f"P3 blind failed: {max_blind}"
    assert max_stereo == 0.0, f"P3 stereo failed: {max_stereo}"

    out_df = cand[["dataset", "molecule_id", "key", "orig_row"]].copy()
    for k, arr in cols_out.items():
        out_df[k] = arr
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), args.out, compression="zstd")

    meta = {
        "ckpt": str(args.ckpt),
        "n_molecules": len(uniq_mids),
        "n_rows": n_rows,
        "datasets": list(HOLDOUT_DATASETS),
        "elapsed_seconds": round(time.time() - t0, 1),
        "p3_blind_max_abs": max_blind,
        "p3_stereo_max_abs_diff": max_stereo,
        "p3_stereo_n_checked": n_stereo_checked,
        "casmi_files_read": 0,
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    _log(
        f"DONE in {time.time()-t0:.1f}s! Wrote {args.out} ({n_rows:,} rows, P3 blind={max_blind}, "
        f"P3 stereo={max_stereo} across {n_stereo_checked} stereo cands)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
