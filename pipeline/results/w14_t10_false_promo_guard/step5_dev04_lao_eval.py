#!/usr/bin/env python3
"""Wave 14 T10 — Step 5: Direct Non-Tautological `dev04` LAO Evaluation via `judge.py lao` (0 CU).

Evaluates Part A (`W13-C1 H2` Reach unlock at Places >= 2, `gap_h2 > 0.05`, shortlist-only,
Rank-1 locked via `admit_with_rank1_lock`) directly on Track 2 `live` Stage-2 pools across
`dev04` (`enveda_0_4`, `timsbench`, `public_np`, `gnps_0_4`, `np_annotated`) in BOTH `noref`
and `twins` modes, then invokes official `pipeline/evaluation/judge.py lao --tier dev04`.

Hard rules: 0 CU, `casmi_files_read = 0`, `sealed_1_3` NOT read.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.results.w14_t10_false_promo_guard import false_promo_guard as FPG
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_idea36_parent_shift import bench_01_diagnose_and_ensemble as B01

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
W13C1_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
REACH_V4_POLICY = B01.REACH_V4_POLICY
TAU_GAP: float = 0.05
CUT: int = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_shortlist_w13c1_raw() -> dict[tuple[str, str], dict[str, float]]:
    """Load raw W13-C1 `h2` strictly for `in_shortlist == True` candidates from dev04_cube."""
    sl_df = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "in_shortlist"],
    ).to_pandas()
    DC.assert_no_casmi(sl_df["dataset"].unique().tolist())
    sl_df = sl_df[sl_df["in_shortlist"].astype(bool)]
    sl_keys: dict[tuple[str, str], set[str]] = {}
    for (ds, mid), grp in sl_df.groupby(["dataset", "molecule_id"], sort=False):
        sl_keys[(str(ds), str(mid))] = set(grp["key"].astype(str))

    w_df = pq.read_table(W13C1_PQ, columns=["dataset", "molecule_id", "key", "h2"]).to_pandas()
    DC.assert_no_casmi(w_df["dataset"].unique().tolist())
    out: dict[tuple[str, str], dict[str, float]] = {}
    for (ds, mid), grp in w_df.groupby(["dataset", "molecule_id"], sort=False):
        pair = (str(ds), str(mid))
        allowed = sl_keys.get(pair)
        if not allowed:
            continue
        d: dict[str, float] = {}
        for k, h2 in zip(grp["key"].astype(str), grp["h2"].to_numpy(dtype=np.float64)):
            if k not in allowed or not math.isfinite(h2):
                continue
            if k not in d or h2 > d[k]:
                d[k] = float(h2)
        if d:
            out[pair] = d
    return out


def _should_unlock(
    known_rows: list[dict[str, Any]],
    sl_h2_map: dict[str, float] | None,
    *,
    tau_gap: float = TAU_GAP,
) -> bool:
    if not known_rows or not sl_h2_map:
        return False
    prom_keys = [str(r["key"]) for r in known_rows if bool(r.get("promoted", False))]
    if not prom_keys:
        return False
    # Build shortlist-only arrays for compute_reach_promo_unlock_mask (exact production parity)
    sl_keys = list(sl_h2_map.keys())
    prom_set = set(prom_keys)
    n = len(sl_keys)
    mol0 = np.zeros(n, dtype=np.int64)
    prom_arr = np.array([k in prom_set for k in sl_keys], dtype=bool)
    h2_arr = np.array([sl_h2_map[k] for k in sl_keys], dtype=np.float64)
    in_sl = np.ones(n, dtype=bool)
    ul, _ = FPG.compute_reach_promo_unlock_mask(
        mol0, 1, prom_arr, h2_arr, in_shortlist=in_sl, tau_gap=tau_gap, gap_mode="raw"
    )
    return bool(ul[0])


def _write_ranked_by_dataset(
    rows_by_ds: dict[str, list[dict[str, Any]]],
    mids_by_ds: dict[str, list[str]],
    out_root: Path,
) -> None:
    for ds, rows in rows_by_ds.items():
        ds_dir = out_root / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), ds_dir / "ranked.parquet")
        mdf = pd.DataFrame({"molecule_id": mids_by_ds[ds]})
        pq.write_table(pa.Table.from_pandas(mdf, preserve_index=False), ds_dir / "molecules.parquet")


def main() -> int:
    t0 = time.time()
    _log("Loading static Track 2 live pools & shortlist-only W13-C1 h2 (0 CASMI)...")
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    mols_df = st["molecules"]
    DC.assert_no_casmi(mols_df["dataset"].unique().tolist())
    mid_to_ds = dict(zip(mols_df["molecule_id"].astype(str), mols_df["dataset"].astype(str)))
    sl_w13 = load_shortlist_w13c1_raw()
    _log(f"Loaded shortlist-only W13-C1 h2 for {len(sl_w13):,} dev04 molecules.")

    summary: dict[str, Any] = {
        "experiment": "w14_t10_dev04_lao_part_a",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "tau_gap": TAU_GAP,
        "gap_mode": "raw",
        "shortlist_only": True,
        "modes": {},
    }

    with tempfile.TemporaryDirectory(prefix="w14_t10_lao_") as tmp:
        tmp_path = Path(tmp)
        for mode in ("noref", "twins"):
            _log(f"=== Running dev04 LAO ({mode}) ===")
            raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
            hyg_it = R51A._filter_items_e180(raw_it, e180)
            pA_list, pB_list, _ = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)

            base_a_ds: dict[str, list[dict[str, Any]]] = {}
            base_b_ds: dict[str, list[dict[str, Any]]] = {}
            cand_a_ds: dict[str, list[dict[str, Any]]] = {}
            cand_b_ds: dict[str, list[dict[str, Any]]] = {}
            mids_by_ds: dict[str, list[str]] = {}

            n_ul_a = 0
            n_ul_b = 0
            for it, pA, pB in zip(hyg_it, pA_list, pB_list):
                mid = str(it["molecule_id"])
                ds = mid_to_ds[mid]
                mids_by_ds.setdefault(ds, []).append(mid)
                sl_map = sl_w13.get((ds, mid))

                rows_a = it["rows_A"]
                nov_a = it["novA"]
                rows_b = it["rows_B"]
                nov_b = it["novB"]

                ul_a = _should_unlock(rows_a, sl_map, tau_gap=TAU_GAP)
                ul_b = _should_unlock(rows_b, sl_map, tau_gap=TAU_GAP)
                if ul_a:
                    n_ul_a += 1
                if ul_b:
                    n_ul_b += 1

                adm_base_a = LIR.admit_specialist_candidates(rows_a, nov_a, pA, REACH_V4_POLICY, top_k=CUT)
                adm_base_b = LIR.admit_specialist_candidates(rows_b, nov_b, pB, REACH_V4_POLICY, top_k=CUT)
                adm_cand_a = FPG.admit_with_rank1_lock(
                    rows_a, nov_a, pA, REACH_V4_POLICY, unlock_places_ge2=ul_a, top_k=CUT
                )
                adm_cand_b = FPG.admit_with_rank1_lock(
                    rows_b, nov_b, pB, REACH_V4_POLICY, unlock_places_ge2=ul_b, top_k=CUT
                )

                for dst, adm in (
                    (base_a_ds, adm_base_a),
                    (base_b_ds, adm_base_b),
                    (cand_a_ds, adm_cand_a),
                    (cand_b_ds, adm_cand_b),
                ):
                    bucket = dst.setdefault(ds, [])
                    for rnk, r in enumerate(adm, start=1):
                        bucket.append(
                            {
                                "molecule_id": mid,
                                "rank": int(rnk),
                                "key": str(r["key"]),
                                "promoted": bool(r.get("promoted", False)),
                                "is_generated": bool(r.get("is_generated", False)),
                                "source": str(r.get("source", "index")),
                            }
                        )

            ba_dir = tmp_path / mode / "base_a"
            bb_dir = tmp_path / mode / "base_b"
            ca_dir = tmp_path / mode / "cand_a"
            cb_dir = tmp_path / mode / "cand_b"
            _write_ranked_by_dataset(base_a_ds, mids_by_ds, ba_dir)
            _write_ranked_by_dataset(base_b_ds, mids_by_ds, bb_dir)
            _write_ranked_by_dataset(cand_a_ds, mids_by_ds, ca_dir)
            _write_ranked_by_dataset(cand_b_ds, mids_by_ds, cb_dir)

            out_json = OUT_DIR / f"judge_lao_dev04_{mode}.json"
            cmd = [
                sys.executable,
                "-I",
                str(ROOT / "pipeline" / "evaluation" / "judge.py"),
                "lao",
                "--tier",
                "dev04",
                "--mode",
                mode,
                "--base-a-dir",
                str(ba_dir),
                "--base-b-dir",
                str(bb_dir),
                "--cond-a-dir",
                str(ca_dir),
                "--cond-b-dir",
                str(cb_dir),
                "--verdict-mode",
                "incremental",
                "--branch",
                "exp-w14-t10-false-promo-guard",
                "--track",
                "track1",
                "--no-log",
                "--out-json",
                str(out_json),
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
            _log(f"judge.py lao ({mode}) rc={proc.returncode} | n_unlocked_A={n_ul_a}, n_unlocked_B={n_ul_b}")
            if proc.stdout:
                print(proc.stdout, flush=True)
            if proc.returncode != 0 and proc.stderr:
                print(proc.stderr, file=sys.stderr, flush=True)
            summary["modes"][mode] = {
                "n_unlocked_cond_a": n_ul_a,
                "n_unlocked_cond_b": n_ul_b,
                "judge_rc": int(proc.returncode),
                "judge_json": out_json.name,
            }

    summary["elapsed_s"] = round(time.time() - t0, 1)
    (OUT_DIR / "dev04_lao_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log(f"Finished dev04 LAO evaluation in {summary['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
