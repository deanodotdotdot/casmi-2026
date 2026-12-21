#!/usr/bin/env python3
"""Reproduce the apples-to-apples `ep16` TIMS Bench 17 (`merge204060`) baseline JSON.

Evaluates the salvaged Wave 29A Stage-1 `ep16` checkpoint (`fiora_g3_best.pt`) on the 17
TIMS Bench plant standards molecules (`1,700` candidate rows) under `null_ce_policy="merge204060"`,
plus the single-call unstripped `P3` audit, writing `ep16_timsbench_merge204060.json`.

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq  # noqa: E402

from pipeline.fiora_g3.eval_gpu import _build_query_dict, _compute_diagnostics  # noqa: E402
from pipeline.fiora_g3.infer import (  # noqa: E402
    load_fiora_g3_bundle,
    run_single_call_p3_check,
    score_fiora_g3_bundle_queries,
)

DEFAULT_CKPT = ROOT / "build" / "w29a_fiora_g3_graphormer" / "colab_out" / "full" / "fiora_g3_best.pt"
DEFAULT_BUNDLE = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/dev04_bundle")
DEFAULT_OUT = Path(__file__).resolve().parent / "ep16_timsbench_merge204060.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-proc", type=int, default=4)
    args = ap.parse_args(argv)

    t0 = time.time()
    mols = pq.read_table(args.bundle / "molecules.parquet").to_pandas()
    mols = mols[mols["dataset"].astype(str) == "timsbench_plant_standards"].reset_index(drop=True)
    cand = pq.read_table(args.bundle / "candidates.parquet").to_pandas()
    cand = cand[cand["dataset"].astype(str) == "timsbench_plant_standards"].reset_index(drop=True)
    qu16 = pq.read_table(args.bundle / "queries_up_to_16_spectra.parquet").to_pandas()
    qu16 = qu16[qu16["dataset"].astype(str) == "timsbench_plant_standards"].reset_index(drop=True)

    qmap = _build_query_dict(qu16)
    smis = cand["smiles"].astype(str).tolist()
    mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]

    handle = load_fiora_g3_bundle(args.ckpt, device=args.device, use_ema=True)
    sc = score_fiora_g3_bundle_queries(
        handle, smis, mids, qmap,
        device=args.device, batch_size=int(args.batch_size), n_proc=int(args.n_proc),
        null_ce_policy="merge204060", use_amp=False,
    )
    p3 = run_single_call_p3_check(
        handle, smis, mids, qmap,
        device=args.device, batch_size=int(args.batch_size),
        null_ce_policy="merge204060", use_amp=False,
    )

    rep = {
        "schema_version": "w29a_ep16_timsbench_merge204060_baseline/v1",
        "checkpoint": str(args.ckpt.name),
        "epoch": 16,
        "dataset": "timsbench_plant_standards",
        "null_ce_policy": "merge204060",
        "n_molecules": int(len(mols)),
        "n_candidate_rows": int(len(cand)),
        "diagnostics_u16_merge204060": _compute_diagnostics(cand, sc, mols),
        "p3": p3,
        "elapsed_seconds": round(time.time() - t0, 1),
        "casmi_files_read": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} in {rep['elapsed_seconds']}s (p3_pass={p3['p3_pass']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
