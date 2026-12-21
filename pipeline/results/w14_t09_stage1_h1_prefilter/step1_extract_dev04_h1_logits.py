"""Step 1 (0-CU local CPU): Extract W13-C1 v2 `mean_fp_logits` (5,286 floats) for all dev04 molecules.

Strict invariants:
  - 0 CU local CPU only (`OMP_NUM_THREADS=1`, <= 4 MP workers, `nice -n 10`).
  - Strictly `is_dev04 == True` and `fold != "external_check"` (ZERO CASMI reads, ZERO external_check).
  - Uses predicted top-1 `formula_key` (`formula_rank == 1`) from `dev04_cube` (zero truth leakage).
  - Writes cache strictly inside worktree `OUT / "w14_t09_stage1_h1_prefilter"`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation.boardsim_ac_data import assert_no_casmi, load_final_slice_t1_keys
from pipeline.formula import rules
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
WORK_DIR = OUT / "w14_t09_stage1_h1_prefilter"
N_WORKERS = 4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _encode_chunk_worker(
    task: tuple[list[tuple[int, str, str]], dict[int, list[dict[str, Any]]], dict[int, str]]
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Encode a chunk of molecules on CPU with W13-C1 v2 SubformulaRankerScorer."""
    items, mol_spectra, mol_formulas = task
    scorer = SubformulaRankerScorer(CKPT_PATH, device="cpu", use_amp=False, spec_batch_size=64)
    enc = scorer.encode_molecule_spectra(mol_spectra, mol_formulas)
    qidxs = [qi for qi, _, _ in items]
    logits = np.zeros((len(items), FP_TOTAL_BITS), dtype=np.float32)
    has_enc = np.zeros(len(items), dtype=bool)
    for pos, (qi, _, _) in enumerate(items):
        e = enc.get(qi)
        if e is not None:
            lg = np.asarray(e["mean_fp_logits"], dtype=np.float32)
            if lg.shape == (FP_TOTAL_BITS,) and bool(np.isfinite(lg).all()):
                logits[pos] = lg
                has_enc[pos] = True
    return qidxs, logits, has_enc


def main() -> int:
    t_all = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = WORK_DIR / "dev04_h1_logits.npz"
    out_meta = WORK_DIR / "dev04_h1_meta.json"

    cdir = DC.resolve_cube_dir()
    _, mols_df, base_df, _ = DC.load_cube(cdir, channels=[])

    # Strict dev04 filter: NEVER read fold == "external_check" or CASMI
    mols_df = mols_df[
        (mols_df["is_dev04"] == True)  # noqa: E712
        & (mols_df["fold"].astype(str) != "external_check")
    ].copy()
    assert_no_casmi(mols_df["dataset"].unique().tolist())
    assert not (mols_df["fold"].astype(str) == "external_check").any()

    # Verify zero final_slice_t1 overlap on truth keys
    final_t1 = load_final_slice_t1_keys()
    dev_mids_by_ds: dict[str, set[str]] = {
        str(ds): set(g["molecule_id"].astype(str))
        for ds, g in mols_df.groupby("dataset", sort=False)
    }
    ans_rows = base_df[base_df["is_answer"] == True]  # noqa: E712
    ans_keys_dev = set()
    for ds, g in ans_rows.groupby("dataset", sort=False):
        mset = dev_mids_by_ds.get(str(ds), set())
        sub = g[g["molecule_id"].astype(str).isin(mset)]
        ans_keys_dev.update(sub["key"].astype(str))
    overlap = ans_keys_dev & final_t1
    assert not overlap, f"final_slice_t1.txt overlap: {len(overlap)}"

    # Predicted top-1 formula per (dataset, molecule_id) — zero truth leakage
    top1 = (
        base_df.sort_values(["dataset", "molecule_id", "formula_rank"], kind="mergesort")
        .drop_duplicates(subset=["dataset", "molecule_id"], keep="first")
    )
    top_fkey_map: dict[tuple[str, str], int] = {
        (str(d), str(m)): int(fk)
        for d, m, fk in zip(top1["dataset"], top1["molecule_id"], top1["formula_key"])
    }

    mols_df = mols_df.sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    n_q = len(mols_df)
    _log(f"Loaded {n_q} strict dev04 molecules across {mols_df['dataset'].nunique()} datasets (0 external_check, 0 CASMI).")

    mol_spectra: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_q)}
    mol_formulas: dict[int, str] = {}
    total_spec = 0

    for ds, grp in mols_df.groupby("dataset", sort=False):
        ds_str = str(ds)
        assert_no_casmi([ds_str])
        sp_path = DC._spectra_parquet_for(ds_str)
        assert_no_casmi([sp_path])
        mids = grp["molecule_id"].astype(str).tolist()
        mid_to_qi = {str(r["molecule_id"]): int(i) for i, r in grp.iterrows()}
        for i, r in grp.iterrows():
            fk = top_fkey_map.get((ds_str, str(r["molecule_id"])))
            mol_formulas[int(i)] = rules.formula_string(rules.unpack_keys([fk])[0]) if fk is not None else ""

        sp_df = pq.read_table(
            sp_path,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        for _, r in sp_df.iterrows():
            qi = mid_to_qi[str(r["molecule_id"])]
            mol_spectra[qi].append({
                "mzs": r["ms2_mzs"],
                "intensities": r["ms2_normalized_intensities"],
                "precursor_mz": float(r["precursor_mz"]),
                "adduct": str(r["adduct"]),
                "collision_energy_ev": r["collision_energy_ev"],
            })
            total_spec += 1

    _log(f"Loaded {total_spec:,} spectra for {n_q:,} dev04 molecules. Encoding with {N_WORKERS} CPU workers...")

    items = [
        (int(i), str(mols_df["dataset"].iat[i]), str(mols_df["molecule_id"].iat[i]))
        for i in range(n_q)
    ]
    chunk_size = (n_q + N_WORKERS - 1) // N_WORKERS
    tasks = []
    for start in range(0, n_q, chunk_size):
        sub_items = items[start : start + chunk_size]
        sub_spec = {qi: mol_spectra[qi] for qi, _, _ in sub_items}
        sub_form = {qi: mol_formulas[qi] for qi, _, _ in sub_items}
        tasks.append((sub_items, sub_spec, sub_form))

    t_enc0 = time.time()
    h1_logits = np.zeros((n_q, FP_TOTAL_BITS), dtype=np.float32)
    has_enc = np.zeros(n_q, dtype=bool)
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=ctx,
        initializer=mp_worker_initializer,
        initargs=(1,),
    ) as ex:
        for qidxs, lg_chunk, has_chunk in ex.map(_encode_chunk_worker, tasks):
            for pos, qi in enumerate(qidxs):
                h1_logits[qi] = lg_chunk[pos]
                has_enc[qi] = has_chunk[pos]
    t_enc = time.time() - t_enc0

    np.savez_compressed(
        out_npz,
        datasets=mols_df["dataset"].astype(str).to_numpy(dtype=object),
        molecule_ids=mols_df["molecule_id"].astype(str).to_numpy(dtype=object),
        folds=mols_df["fold"].astype(str).to_numpy(dtype=object),
        h1_logits=h1_logits,
        has_enc=has_enc,
    )
    meta = {
        "n_molecules": int(n_q),
        "n_encoded": int(has_enc.sum()),
        "total_spectra": int(total_spec),
        "n_workers": N_WORKERS,
        "encode_seconds": round(t_enc, 2),
        "total_seconds": round(time.time() - t_all, 2),
        "ms_per_mol_wall": round(1000.0 * t_enc / max(1, n_q), 2),
        "casmi_files_read": 0,
        "external_check_rows": 0,
        "final_slice_t1_overlap": 0,
        "by_dataset": {
            str(ds): int((mols_df["dataset"].astype(str) == ds).sum())
            for ds in sorted(mols_df["dataset"].astype(str).unique())
        },
        "out_npz": str(out_npz),
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _log(f"DONE: encoded {int(has_enc.sum())}/{n_q} dev04 molecules in {t_enc:.1f}s ({meta['ms_per_mol_wall']:.1f} ms/mol wall) -> {out_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
