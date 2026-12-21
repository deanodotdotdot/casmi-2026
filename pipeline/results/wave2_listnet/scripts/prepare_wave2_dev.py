"""Prepare CPU-computed read-only Wave 2 dev inputs (STRICTLY dev folds 0-4, ZERO CASMI!).

Builds into worktree `build/wave2_listnet/`:
  1. `e180_only_keys.npy`: exact 180,650 sorted S14 competition keys present ONLY in
     `ingest_lib == 'enveda-180'` of `/home/dean/mass-spec/build/clean/combined.parquet`.
  2. `v2_A_clean_dev/{ds}.npy`: exact `v2_A_clean` (`ranker_v2_mp50_35_15_clean/last.pt`)
     adduct-weighted-mean cosines aligned 1-to-1 with `setrank/dev_cache/{ds}.parquet` for
     all 4 dev datasets (`enveda_natural_products`, `timsbench_plant_standards`,
     `public_natural_products`, `gnps_timstof_stress`).
     Verifies exact CPU parity (`max_abs_diff < 1e-6`) against the existing
     `enveda_natural_products` cosine cache!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import contrastive, scorers, stage  # noqa: E402
from pipeline.isomer_rank.cosine_cache import Cache  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
SETRANK_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
EXP0_PACKS = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy/packs/t2_cross")
V2_CLEAN_CKPT = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/rankers/ranker_v2_mp50_35_15_clean/last.pt")
V2_CLEAN_SHA = "bf35a8ae9f2caee0b73c760e3510f15387375d248817537fd21e12a5ae6865ff"
V2_CLEAN_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/cosines/v2_A_clean")

W2_BUILD = OUT / "wave2_listnet"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_e180_only_keys(out_path: Path) -> np.ndarray:
    if out_path.exists():
        arr = np.load(out_path, allow_pickle=False)
        log(f"Loaded existing {out_path} ({len(arr):,} keys)")
        return arr
    t0 = time.time()
    combined = INPUTS / "clean" / "combined.parquet"
    tbl = pq.read_table(combined, columns=["molecule_key", "ingest_lib"])
    df = tbl.to_pandas()
    is_e180 = df["ingest_lib"] == "enveda-180"
    e180 = set(df.loc[is_e180, "molecule_key"].dropna().unique())
    other = set(df.loc[~is_e180, "molecule_key"].dropna().unique())
    only = sorted(e180 - other)
    assert len(only) == 180650, f"Expected 180,650 enveda-180-only keys, got {len(only)}"
    # Belt-and-suspenders check: 0 rows of `only` in non-enveda-180
    assert not df.loc[~is_e180, "molecule_key"].isin(only).any()
    arr = np.array([k.encode("ascii") for k in only], dtype="S14")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr)
    log(f"Wrote {out_path}: {len(arr):,} enveda-180-only keys ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")
    return arr


def _compute_v2_cosines_for_rows(
    ranker: contrastive.Ranker,
    ds: str,
    df_cache_mols: list[str],
    mol_ids_col: np.ndarray,
    keys_col: np.ndarray,
    smiles_col: np.ndarray,
    processes: int,
) -> np.ndarray:
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    spectra_path = Path(inp["spectra"])
    mols = sorted(df_cache_mols)
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = np.array([mp[m] for m in mol_ids_col], dtype=np.int64)
    uniq_keys, ki = np.unique(keys_col, return_inverse=True)
    ki = ki.astype(np.int64).ravel()
    # Map each unique key code to its first SMILES
    first = np.zeros(len(uniq_keys), dtype=np.int64)
    first[ki[::-1]] = np.arange(len(ki), dtype=np.int64)[::-1]
    key_smiles = smiles_col[first]

    spec = stage.read_spectra(spectra_path, mols, ranker_columns=True)
    res = contrastive.cosines(
        ranker, mol_arr, ki,
        lambda codes: key_smiles[codes].tolist(),
        spec, len(mols), weights=None, processes=processes,
        log=log, pooling="weighted-mean",
    )
    cos = res["cosine"]
    cos_filled, without, _ = scorers.fill_missing_cosines(cos, mol_arr, len(mols))
    log(f"  [{ds}] computed v2_A_clean cosines: rows={len(cos):,}, without_cos_mols={int(without.sum())}, nan_after_fill={int(np.isnan(cos_filled).sum())}")
    return cos_filled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--processes", type=int, default=24)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    W2_BUILD.mkdir(parents=True, exist_ok=True)
    build_e180_only_keys(W2_BUILD / "e180_only_keys.npy")

    cos_dir = W2_BUILD / "v2_A_clean_dev"
    cos_dir.mkdir(parents=True, exist_ok=True)
    parity_record: dict = {}

    ranker: contrastive.Ranker | None = None

    def get_ranker() -> contrastive.Ranker:
        nonlocal ranker
        if ranker is None:
            ranker = contrastive.Ranker(
                V2_CLEAN_CKPT, threads=args.threads, expected_sha256=V2_CLEAN_SHA, log=log, device="cpu",
            )
        return ranker

    for ds in DEV_DATASETS:
        out_p = cos_dir / f"{ds}.npy"
        df_c = pq.read_table(SETRANK_CACHE / f"{ds}.parquet", columns=["molecule_id", "key", "orig_row"]).to_pandas()
        df_p = pq.read_table(EXP0_PACKS / f"{ds}.parquet", columns=["molecule_id", "key", "orig_row", "smiles"]).to_pandas()
        assert len(df_c) == len(df_p), f"[{ds}] row count mismatch dev_cache vs pack"
        assert (df_c["orig_row"].to_numpy() == df_p["orig_row"].to_numpy()).all(), f"[{ds}] orig_row mismatch"
        assert (df_c["key"].to_numpy() == df_p["key"].to_numpy()).all(), f"[{ds}] key mismatch"

        cache_ds = V2_CLEAN_COSINES / ds
        if (cache_ds / "record.json").exists():
            cobj = Cache(cache_ds)
            orig_rows = df_c["orig_row"].to_numpy(np.int64)
            raw_cached = cobj.combine(None, pooling="weighted-mean")[orig_rows]
            mols = sorted(df_c["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            mol_arr = df_c["molecule_id"].map(mp).to_numpy(np.int64)
            cached_filled, _, _ = scorers.fill_missing_cosines(raw_cached, mol_arr, len(mols))
            if ds == "enveda_natural_products":
                # Mandatory CPU parity verification vs existing enveda cache!
                t0 = time.time()
                fresh = _compute_v2_cosines_for_rows(
                    get_ranker(), ds, mols,
                    df_c["molecule_id"].to_numpy(object),
                    df_c["key"].to_numpy(object),
                    df_p["smiles"].to_numpy(object),
                    processes=args.processes,
                )
                valid = np.isfinite(cached_filled) & np.isfinite(fresh)
                max_diff = float(np.max(np.abs(cached_filled[valid] - fresh[valid]))) if valid.any() else 0.0
                nan_match = bool(np.array_equal(np.isnan(cached_filled), np.isnan(fresh)))
                parity_record["enveda_v2_A_clean_cpu_vs_cache"] = {
                    "rows": int(len(fresh)),
                    "finite_rows": int(valid.sum()),
                    "nan_mask_identical": nan_match,
                    "max_abs_diff": max_diff,
                    "seconds": round(time.time() - t0, 1),
                }
                log(f"PARITY CHECK enveda v2_A_clean CPU vs cache: max_abs_diff={max_diff:.3e}, nan_match={nan_match}")
                if not nan_match or max_diff >= 1e-6:
                    raise RuntimeError(f"v2_A_clean CPU vs cache parity FAILED: max_abs_diff={max_diff}, nan_match={nan_match}")
            np.save(out_p, cached_filled.astype(np.float64))
            log(f"[{ds}] saved v2_A_clean cosines from cache -> {out_p} ({len(cached_filled):,} rows)")
        else:
            if out_p.exists() and not args.overwrite:
                arr = np.load(out_p, allow_pickle=False)
                if len(arr) == len(df_c):
                    log(f"[{ds}] reusing existing {out_p} ({len(arr):,} rows)")
                    continue
            t0 = time.time()
            mols = sorted(df_c["molecule_id"].unique().tolist())
            fresh = _compute_v2_cosines_for_rows(
                get_ranker(), ds, mols,
                df_c["molecule_id"].to_numpy(object),
                df_c["key"].to_numpy(object),
                df_p["smiles"].to_numpy(object),
                processes=args.processes,
            )
            np.save(out_p, fresh.astype(np.float64))
            parity_record[f"{ds}_computed"] = {
                "rows": int(len(fresh)),
                "uniq_keys": int(df_c["key"].nunique()),
                "seconds": round(time.time() - t0, 1),
            }
            log(f"[{ds}] saved freshly computed v2_A_clean cosines -> {out_p} in {time.time() - t0:.1f}s")

    parity_record["checkpoint"] = str(V2_CLEAN_CKPT)
    parity_record["sha256"] = V2_CLEAN_SHA
    parity_record["total_seconds"] = round(time.time() - t_all, 1)
    (cos_dir / "record.json").write_text(json.dumps(parity_record, indent=1) + "\n")
    log(f"All Wave 2 dev inputs prepared in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
