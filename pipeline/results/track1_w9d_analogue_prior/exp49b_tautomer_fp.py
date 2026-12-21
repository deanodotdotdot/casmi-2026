"""Idea #49b kill-test: Tautomer canonicalization (`structures.standardize_smiles`) in `AnalogueIndex`.

Canonicalizes both `analogue/structures.parquet` SMILES and shortlisted candidate SMILES via
`pipeline.formula_to_isomer.structures.standardize_smiles` before computing Morgan fingerprints
(and substructure matching in `analogue_form={substructure:5, pool:top3, modes:pooled}`).

Evaluates on top of `wave_d_s4_t1a_v2_t1c` (`nolib`, `noref`, `twins`):
  - `taut_only`: tautomer canonicalization on baseline `AnalogueIndex`
  - `taut_plus_e180_exclude`: tautomer canonicalization + `e180` full exclusion (49a + 49b)
  - `taut_plus_e180_hg090`: tautomer canonicalization + `e180 >= 0.90` high-gate (49a + 49b)

Reads precomputed `found` analogues from `build/w9d/exp49a_analogues.pkl` (written by `exp49a_e180_mask.py`).
Uses `ProcessPoolExecutor` with `<= 4` workers and `pipeline.threading_guard.mp_worker_initializer(threads=1, nice=10)`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.evaluation import judge
from pipeline.formula_to_isomer import structures as S
from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank import analogue_term as AT
from pipeline.paths import INPUTS, OUT
from pipeline.results.track1_w9d_analogue_prior.common import (
    AN_WEIGHT,
    Dev04T1Av2T1CHarness,
    format_diff,
    summarize_against_base,
)
from pipeline.threading_guard import mp_worker_initializer

OUT_DIR = Path(__file__).resolve().parent
BUILD_W9D = OUT / "w9d"
ANALOGUE_FORM = {"substructure": 5, "pool": "top3", "modes": "pooled"}


def _std_and_fp_chunk(smiles_list: list[str]) -> list[tuple[str, str, bytes | None]]:
    """Worker function: standardize SMILES and compute packed Morgan FP."""
    out = []
    for s in smiles_list:
        s2 = S.standardize_smiles(s)
        fp = A.fingerprint(s2)
        out.append((s, s2, None if fp is None else fp.tobytes()))
    return out


def standardize_and_fingerprint_parallel(smiles_list: list[str], processes: int = 4) -> tuple[dict[str, str], dict[str, np.ndarray | None]]:
    """Standardize + fingerprint unique SMILES using `<= processes` workers with single-thread BLAS/OMP guard."""
    uniq = list(dict.fromkeys(smiles_list))
    if not uniq:
        return {}, {}
    chunk_size = max(250, (len(uniq) + processes * 8 - 1) // (processes * 8))
    chunks = [uniq[i : i + chunk_size] for i in range(0, len(uniq), chunk_size)]
    std_map: dict[str, str] = {}
    fp_map: dict[str, np.ndarray | None] = {}
    if processes > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(
            max_workers=processes,
            mp_context=mp.get_context("spawn"),
            initializer=mp_worker_initializer,
            initargs=(1, 10),
        ) as ex:
            for part in ex.map(_std_and_fp_chunk, chunks):
                for s, s2, b in part:
                    std_map[s] = s2
                    fp_map[s] = None if b is None else np.frombuffer(b, dtype=np.uint8).copy()
    else:
        for part in map(_std_and_fp_chunk, chunks):
            for s, s2, b in part:
                std_map[s] = s2
                fp_map[s] = None if b is None else np.frombuffer(b, dtype=np.uint8).copy()
    return std_map, fp_map


def compute_ana_taut(
    sub_df,
    mols: list[str],
    mol_arr: np.ndarray,
    found: dict[str, A.Analogues],
    ana_key_to_fp: dict[str, np.ndarray],
    ana_key_to_std_smiles: dict[str, str | None],
    sl_std_map: dict[str, str],
    sl_fp_map: dict[str, np.ndarray | None],
) -> np.ndarray:
    """Compute `raw_ana` using tautomer-canonicalized FPs & SMILES for both candidates and analogues."""
    short = np.flatnonzero(sub_df["in_shortlist"].to_numpy(dtype=bool))
    centre = np.ones(len(short), dtype=np.float64)
    formula_key = sub_df["formula_key"].to_numpy()
    keys = sub_df["key"].astype(str).to_numpy()
    smiles = sub_df["smiles"].astype(str).to_numpy()
    m_of = mol_arr[short]
    out = np.zeros(len(mol_arr), dtype=np.float64)
    bounds = np.flatnonzero(np.r_[True, m_of[1:] != m_of[:-1], True]) if len(short) else np.zeros(1, np.int64)
    form = AT.check_form(ANALOGUE_FORM)
    zero_fp = np.zeros(A.N_FP_BYTES, dtype=np.uint8)
    for i in range(len(bounds) - 1):
        r = short[bounds[i] : bounds[i + 1]]
        mid = mols[int(mol_arr[r[0]])]
        an = found.get(mid, A.Analogues.empty())
        if len(an):
            afp = np.stack([ana_key_to_fp.get(str(k), zero_fp) for k in an.key])
            ana_smiles = [ana_key_to_std_smiles.get(str(k)) for k in an.key[: form["substructure"]]]
        else:
            afp = np.zeros((0, A.N_FP_BYTES), dtype=np.uint8)
            ana_smiles = []
        sl_smiles = [sl_std_map[smiles[j]] for j in r]
        sl_fps = [sl_fp_map[smiles[j]] for j in r]
        out[r] = AT.molecule_terms(
            centre[bounds[i] : bounds[i + 1]],
            formula_key[r],
            keys[r],
            sl_fps,
            an,
            afp,
            AT.EPS,
            form=form,
            smiles=sl_smiles,
            analogue_smiles=ana_smiles,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"])
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--out", default=str(OUT_DIR / "exp49b_tautomer_fp.json"))
    args = ap.parse_args()

    t0 = time.time()
    cache_path = BUILD_W9D / "exp49a_analogues.pkl"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Run exp49a_e180_mask.py first to generate {cache_path}")
    with cache_path.open("rb") as fh:
        found_by_var = pickle.load(fh)

    print("Loading Dev04T1Av2T1CHarness and Structures...", flush=True)
    harness = Dev04T1Av2T1CHarness()
    structures = A.Structures(INPUTS / "isomer_rank" / "analogue" / "structures.parquet")

    target_ds = [ds for ds in judge.DC.DEV_DATASETS if ds in set(args.datasets)]
    print(f"Target datasets: {target_ds}, processes={args.processes}", flush=True)

    # Collect unique analogue keys used across target_ds and variants
    used_ana_keys: set[str] = set()
    for vname in ("baseline", "e180_exclude", "e180_hg090"):
        for ds in target_ds:
            for an in found_by_var[vname][ds].values():
                for k in an.key:
                    used_ana_keys.add(str(k))
    used_ana_keys_list = sorted(used_ana_keys)
    raw_ana_smiles = structures.smiles_of(used_ana_keys_list)
    ana_key_to_raw_smiles = {k: s for k, s in zip(used_ana_keys_list, raw_ana_smiles) if s}

    # Collect unique shortlist SMILES across target_ds
    sl_mask = harness.base["in_shortlist"].to_numpy(dtype=bool) & harness.base["dataset"].isin(target_ds).to_numpy(dtype=bool)
    sl_smiles_list = harness.base.loc[sl_mask, "smiles"].astype(str).unique().tolist()
    all_smiles_todo = list(dict.fromkeys(list(ana_key_to_raw_smiles.values()) + sl_smiles_list))
    print(
        f"Unique analogue keys: {len(used_ana_keys_list):,}, unique shortlist SMILES: {len(sl_smiles_list):,}, "
        f"union to standardize: {len(all_smiles_todo):,}",
        flush=True,
    )

    t1 = time.time()
    std_map, fp_map = standardize_and_fingerprint_parallel(all_smiles_todo, processes=args.processes)
    dt_std = round(time.time() - t1, 1)
    print(f"Standardized & fingerprinted {len(all_smiles_todo):,} SMILES in {dt_std}s", flush=True)

    # Measure how many analogue keys changed Morgan FP
    zero_fp = np.zeros(A.N_FP_BYTES, dtype=np.uint8)
    ana_key_to_fp: dict[str, np.ndarray] = {}
    ana_key_to_std_smiles: dict[str, str | None] = {}
    n_ana_fp_changed = 0
    for k, s in ana_key_to_raw_smiles.items():
        s2 = std_map[s]
        fp2 = fp_map[s]
        ana_key_to_std_smiles[k] = s2
        if fp2 is not None:
            ana_key_to_fp[k] = fp2
            orig_fp = structures.of([k])[0][0]
            if not np.array_equal(fp2, orig_fp):
                n_ana_fp_changed += 1
        else:
            ana_key_to_fp[k] = zero_fp

    print(f"Analogue keys whose Morgan FP changed after standardize_smiles: {n_ana_fp_changed:,} / {len(ana_key_to_raw_smiles):,} ({100*n_ana_fp_changed/max(len(ana_key_to_raw_smiles),1):.2f}%)", flush=True)

    variants = [
        ("taut_only", "baseline"),
        ("taut_plus_e180_exclude", "e180_exclude"),
        ("taut_plus_e180_hg090", "e180_hg090"),
    ]
    results: dict[str, Any] = {
        "datasets_evaluated": target_ds,
        "counts": {
            "unique_analogue_keys": len(used_ana_keys_list),
            "unique_shortlist_smiles": len(sl_smiles_list),
            "union_smiles_standardized": len(all_smiles_todo),
            "analogue_keys_fp_changed": n_ana_fp_changed,
            "standardize_seconds": dt_std,
        },
        "variants_vs_t1a_v2_t1c": {},
    }

    print("\n=== Idea #49b Paired Diffs vs wave_d_s4_t1a_v2_t1c ===", flush=True)
    for out_name, found_key in variants:
        tot_delta = {}
        for ds in target_ds:
            d = harness.cache[(ds, "noref")]
            ana_new = compute_ana_taut(
                d["sub"], d["mols"], d["mol_arr"],
                found_by_var[found_key][ds],
                ana_key_to_fp, ana_key_to_std_smiles,
                std_map, fp_map,
            )
            raw_ana_base = np.nan_to_num(d["sub"]["raw_ana"].to_numpy(np.float64), nan=0.0)
            tot_delta[ds] = AN_WEIGHT * (ana_new - raw_ana_base)
        rr_new, _ = harness.evaluate(tot_delta_by_ds=tot_delta, modes=("noref", "twins", "nolib"), recompute_t1c=True)
        rep = summarize_against_base(rr_new, harness.base_rr, harness.masks, harness.has_ref_mask)
        results["variants_vs_t1a_v2_t1c"][out_name] = rep
        print(f"\n--- {out_name} ---", flush=True)
        for mode in ("nolib", "noref", "twins"):
            r = rep[mode]
            print(
                f"  {mode:5s} | np={format_diff(r['np_0_4'])} | env={format_diff(r['enveda_0_4'])} | "
                f"tims={format_diff(r['timsbench'])} | pubnp={format_diff(r['public_np_0_4'])} | "
                f"dev={format_diff(r['dev_0_4'])}",
                flush=True,
            )

    results["elapsed_s"] = round(time.time() - t0, 1)
    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_path} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
