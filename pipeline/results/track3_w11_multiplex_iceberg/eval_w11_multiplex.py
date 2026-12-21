"""Evaluate a trained Wave 11 Idea #66 ICEBERG 2.1 checkpoint on the 38 `no_g2`
dev04 alkali backfill molecules and emit a drop-in `iceberg_backfill` channel
parquet for `judge.py cube --tier dev04` (keeping all `with_g2` rows bit-exact).

Matches `pipeline/evaluation/dev04_cube.py:327-360` bit-for-bit:
  - spectra path: `DC._spectra_parquet_for(ds)` (`evaluation_runs/<ds>/up_to_3_spectra/spectra/spectra.parquet`)
  - scorer settings: `mode="ensemble"`, `instrument="timsTOF"`, `metric="hybrid"`,
    `entropy_weight=0.5`, `energy_match=True`, `null_energy="merge204060"`, `max_nodes=100`
  - baseline `iceberg_hybrid` read directly from `build/dev04_cube/channels/iceberg_backfill.parquet`
  - supports clean `best.pt -> last.pt` fallback when `--ckpt` points to a run directory or missing `best.pt`.

Zero CASMI reads.

Usage:
  SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
    pipeline/results/track3_w11_multiplex_iceberg/eval_w11_multiplex.py \
    --ckpt build/w11_multiplex_iceberg/run_l4/iceberg_w11_multiplex_best.pt \
    --out-dir build/w11_multiplex_iceberg/eval_dev04
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MAIN_ROOT = Path("/home/dean/mass-spec")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(threads=1)

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.iceberg import scorer as SC


def resolve_checkpoint_path(ckpt_arg: Path) -> Path:
    """Resolve checkpoint path with clean `best.pt -> last.pt` fallback (Warning b)."""
    if ckpt_arg.is_file():
        return ckpt_arg
    if ckpt_arg.is_dir():
        for name in ("iceberg_w11_multiplex_best.pt", "iceberg_w11_multiplex_last.pt"):
            cand = ckpt_arg / name
            if cand.is_file():
                return cand
    if ckpt_arg.name.endswith("_best.pt"):
        fallback = ckpt_arg.with_name(ckpt_arg.name.replace("_best.pt", "_last.pt"))
        if fallback.is_file():
            print(f"[eval] {ckpt_arg.name} not found; falling back to {fallback.name}")
            return fallback
    raise FileNotFoundError(f"Checkpoint not found: {ckpt_arg}")


def find_no_g2_molecules(base_df: pd.DataFrame) -> dict[str, list[str]]:
    """Return `{dataset: sorted_molecule_ids}` for all dev04 shortlisted molecules lacking GLACIER v2."""
    sh = base_df[base_df["in_shortlist"].astype(bool)]
    mol_has_g2 = sh.groupby(["dataset", "molecule_id"])["has_glacier"].any()
    no_g2_pairs = mol_has_g2[~mol_has_g2].index.tolist()
    by_ds: dict[str, list[str]] = {}
    for ds, mid in no_g2_pairs:
        by_ds.setdefault(str(ds), []).append(str(mid))
    return {ds: sorted(mids) for ds, mids in sorted(by_ds.items())}


def eval_checkpoint_on_no_g2(
    ckpt_path: Path,
    out_dir: Path,
    *,
    device: str = "cpu",
    batch_size: int = 32,
    max_nodes: int = 100,
    processes: int = 1,
    max_mols_per_ds: int = 0,
    use_existing_stores: bool = False,
    assert_parity_tol: float | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    ckpt_resolved = resolve_checkpoint_path(ckpt_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = DC.resolve_cube_dir()
    _, _, base_df, _ = DC.load_cube(cdir, channels=[])

    # Load baseline iceberg_backfill channel directly (fixes KeyError on base_df)
    base_ch_path = cdir / "channels/iceberg_backfill.parquet"
    ch_df = pd.read_parquet(base_ch_path)
    assert len(ch_df) == len(base_df), f"Channel row count mismatch: {len(ch_df)} vs {len(base_df)}"
    orig_scores = ch_df["iceberg_hybrid"].to_numpy(dtype=np.float64, copy=True)
    new_scores = orig_scores.copy()
    base_df = base_df.copy()
    base_df["base_iceberg_hybrid"] = orig_scores

    no_g2 = find_no_g2_molecules(base_df)
    all_ds = tuple(sorted(no_g2.keys()))
    truth = J._load_truth_keys(all_ds, base=base_df)

    ch_index: dict[tuple[str, str, str, int], int] = {
        (str(d), str(m), str(k), int(o)): i
        for i, (d, m, k, o) in enumerate(
            zip(ch_df["dataset"], ch_df["molecule_id"], ch_df["key"], ch_df["orig_row"])
        )
    }

    sim_cache_dir = out_dir / "sim_cache"
    per_ds_stats: dict[str, Any] = {}
    all_rrs_new: list[float] = []
    all_rrs_base: list[float] = []
    max_abs_diff_vs_base = 0.0
    n_compared_rows = 0

    for ds, mids in no_g2.items():
        if max_mols_per_ds > 0:
            mids = mids[: int(max_mols_per_ds)]
        qp = DC._spectra_parquet_for(ds)
        sub = base_df[
            (base_df["dataset"] == ds)
            & (base_df["molecule_id"].isin(mids))
            & (base_df["in_shortlist"].astype(bool))
            & (~base_df["has_glacier"].astype(bool))
        ].copy()
        if len(sub) == 0:
            continue

        mols_ordered = sorted(sub["molecule_id"].unique().tolist())
        mol_to_code = {m: i for i, m in enumerate(mols_ordered)}
        mol_codes = sub["molecule_id"].map(mol_to_code).to_numpy(dtype=np.int64)
        short = np.arange(len(sub), dtype=np.int64)
        smis = sub["smiles"].astype(str).tolist()

        # Exact production dev04_cube.py:341-358 settings
        raw_new, info = SC.score_shortlist(
            ckpt_resolved,
            qp,
            mols_ordered,
            mol_codes,
            short,
            smis,
            mode="ensemble",
            instrument="timsTOF",
            metric="hybrid",
            entropy_weight=0.5,
            energy_match=True,
            null_energy="merge204060",
            max_nodes=int(max_nodes),
            simulations=None if use_existing_stores else [],
            cache=sim_cache_dir,
            device=device,
            processes=processes,
            batch_size=batch_size,
        )
        sub["new_iceberg_hybrid"] = raw_new

        for r in sub.itertuples(index=False):
            cidx = ch_index.get((str(r.dataset), str(r.molecule_id), str(r.key), int(r.orig_row)))
            if cidx is not None:
                nv = float(r.new_iceberg_hybrid)
                ov = float(orig_scores[cidx])
                if np.isfinite(nv) and np.isfinite(ov):
                    max_abs_diff_vs_base = max(max_abs_diff_vs_base, abs(nv - ov))
                    n_compared_rows += 1
                new_scores[cidx] = nv

        ds_rrs_new = []
        ds_rrs_base = []
        for mid, g in sub.groupby("molecule_id", sort=False):
            tkeys = truth.get(str(mid), set())
            if not tkeys:
                continue
            for col_name, acc_ds, acc_all in (
                ("new_iceberg_hybrid", ds_rrs_new, all_rrs_new),
                ("base_iceberg_hybrid", ds_rrs_base, all_rrs_base),
            ):
                vals = g[col_name].to_numpy(dtype=np.float64)
                ord_idx = np.argsort(-np.where(np.isfinite(vals), vals, -1e9), kind="mergesort")
                top_keys = g["key"].iloc[ord_idx[:25]].tolist()
                rr = 0.0
                for rk, k in enumerate(top_keys, start=1):
                    if k in tkeys:
                        rr = 1.0 / rk
                        break
                acc_ds.append(rr)
                acc_all.append(rr)

        per_ds_stats[ds] = {
            "n_no_g2_mols": len(ds_rrs_new),
            "base_mrr25": round(float(np.mean(ds_rrs_base)), 5) if ds_rrs_base else None,
            "new_mrr25": round(float(np.mean(ds_rrs_new)), 5) if ds_rrs_new else None,
            "delta_mrr25": round(float(np.mean(ds_rrs_new) - np.mean(ds_rrs_base)), 5) if ds_rrs_new else None,
            "scorer_info": {k: v for k, v in info.items() if isinstance(v, (int, float, str, bool))},
        }

    if assert_parity_tol is not None:
        assert n_compared_rows > 0, "Parity check failed: 0 rows compared"
        assert max_abs_diff_vs_base < float(assert_parity_tol), (
            f"Step-0 parity FAILED: max_abs_diff={max_abs_diff_vs_base} >= {assert_parity_tol}"
        )

    ch_out = ch_df.copy()
    ch_out["iceberg_hybrid"] = new_scores
    ch_out_path = out_dir / "iceberg_backfill_w11.parquet"
    ch_out.to_parquet(ch_out_path, index=False)

    base_all = float(np.mean(all_rrs_base)) if all_rrs_base else 0.0
    new_all = float(np.mean(all_rrs_new)) if all_rrs_new else 0.0
    report = {
        "schema": "w11_multiplex_iceberg_eval_no_g2/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "checkpoint": str(ckpt_resolved),
        "checkpoint_sha256": SC.file_sha256(ckpt_resolved),
        "n_no_g2_mols_total": len(all_rrs_new),
        "n_compared_rows": n_compared_rows,
        "base_all38_mrr25": round(base_all, 5),
        "new_all38_mrr25": round(new_all, 5),
        "delta_all38_mrr25": round(new_all - base_all, 5),
        "gate_delta_ge_0_030": (new_all - base_all) >= 0.030,
        "max_abs_diff_vs_baseline_channel": round(max_abs_diff_vs_base, 10),
        "per_dataset": per_ds_stats,
        "output_channel_parquet": str(ch_out_path),
    }
    (out_dir / "eval_no_g2_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate W11 MULTIPLEX ICEBERG checkpoint on 38 no_g2 dev04 mols")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-nodes", type=int, default=100)
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--max-mols-per-ds", type=int, default=0, help="If >0, cap mols per dataset for quick smoke check")
    p.add_argument("--use-existing-stores", action="store_true", help="Allow reading shared ICEBERG store (for step-0 parity check)")
    p.add_argument("--assert-parity-tol", type=float, default=None, help="Assert max_abs_diff < tol vs baseline channel")
    args = p.parse_args()
    eval_checkpoint_on_no_g2(
        Path(args.ckpt),
        Path(args.out_dir),
        device=args.device,
        batch_size=args.batch_size,
        max_nodes=args.max_nodes,
        processes=args.processes,
        max_mols_per_ds=args.max_mols_per_ds,
        use_existing_stores=args.use_existing_stores,
        assert_parity_tol=args.assert_parity_tol,
    )


if __name__ == "__main__":
    main()
