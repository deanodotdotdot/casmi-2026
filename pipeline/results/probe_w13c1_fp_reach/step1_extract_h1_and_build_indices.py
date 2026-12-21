"""Step 1 (0-CU local CPU): Extract W13-C1 v2 H1 5,286-bit FPs on 385 unseen timsTOF NP queries
and build bit-packed 5,286-bit FP parent indices for:
  (a) Non-e180 Reference Parent store (`RefParentIndex`, measured MS2)
  (b) Unmeasured COCONUT 2.0 store (`coconut_glacier_parents.parquet`, unique IK14s)

Strict invariants:
  - 0 CU local CPU only (`OMP_NUM_THREADS=1`, max 8 worker processes).
  - ZERO CASMI reads (`casmi_files_read == 0`).
  - ZERO overlap with `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`.
  - All cache/index outputs written strictly inside worktree `build/probe_w13c1_fp_reach/`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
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
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation.boardsim_ac_data import assert_no_casmi, load_final_slice_t1_keys
from pipeline.formula_to_isomer.lookup import Index
from pipeline.formula_to_isomer.virtual_np_grounded import RefParentIndex
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker.fp_targets import (
    FP_TOTAL_BITS,
    compute_fp_5286,
    tanimoto_metrics_np,
)
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

WORK_DIR = OUT / "probe_w13c1_fp_reach"
CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
MANIFEST_PATH = INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet"
COCONUT_PATH = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
E180_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
EVAL_IDX_PATH = INPUTS / "evaluation" / "index.json"

SEED = 20261205
N_WORKERS = 8
N_PACKED_U64 = (FP_TOTAL_BITS + 63) // 64  # 83 uint64 words = 5312 bits (padded with 26 zeros)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pack_bits_u64(bits: np.ndarray) -> np.ndarray:
    """Pack `(N, 5286)` uint8 `{0,1}` into `(N, 83)` uint64 (little-endian bit order within byte,
    view as uint64 after zero-padding to 664 bytes) for fast bitwise popcount."""
    arr = np.asarray(bits, dtype=np.uint8)
    packed_u8 = np.packbits(arr, axis=-1, bitorder="little")  # (..., 661)
    pad_bytes = N_PACKED_U64 * 8 - packed_u8.shape[-1]  # 3 bytes
    if pad_bytes > 0:
        pad_shape = packed_u8.shape[:-1] + (pad_bytes,)
        packed_u8 = np.concatenate([packed_u8, np.zeros(pad_shape, dtype=np.uint8)], axis=-1)
    return np.ascontiguousarray(packed_u8).view(np.uint64)


def _worker_fp5286_chunk(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worker: compute `(M, 83)` uint64 packed FP5286, `(M,)` uint16 popcount, `(M,)` float32 exact_mass."""
    n = len(smiles_chunk)
    bits = np.zeros((n, FP_TOTAL_BITS), dtype=np.uint8)
    masses = np.full(n, np.nan, dtype=np.float32)
    for i, smi in enumerate(smiles_chunk):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        masses[i] = float(Descriptors.ExactMolWt(mol))
        bits[i] = compute_fp_5286(mol)
    popcnt = bits.sum(axis=1, dtype=np.uint16)
    packed = pack_bits_u64(bits)
    return packed, popcnt, masses


def build_packed_fp_store(smiles_list: list[str], label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel 8-process RDKit 5,286-bit FP packing."""
    t0 = time.time()
    n = len(smiles_list)
    chunk_size = max(1000, (n + N_WORKERS * 4 - 1) // (N_WORKERS * 4))
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=ctx,
        initializer=mp_worker_initializer,
        initargs=(1,),
    ) as ex:
        results = list(ex.map(_worker_fp5286_chunk, chunks))
    packed = np.concatenate([r[0] for r in results], axis=0)
    popcnt = np.concatenate([r[1] for r in results], axis=0)
    masses = np.concatenate([r[2] for r in results], axis=0)
    dt = time.time() - t0
    _log(f"[{label}] packed {n:,} mols -> shape={packed.shape} ({packed.nbytes/1e6:.1f} MB) in {dt:.1f}s ({n/max(dt,1e-6):.0f} mol/s)")
    return packed, popcnt, masses


def select_queries() -> pd.DataFrame:
    """Select all 168 enveda_0_4 + all 17 timsbench + deterministic stratified 200-mol GNPS timsTOF NP sample."""
    assert_no_casmi([MANIFEST_PATH])
    df = pq.read_table(MANIFEST_PATH).to_pandas()
    assert_no_casmi(df["dataset"].unique().tolist())

    final_t1 = load_final_slice_t1_keys()

    env = df[df["stratum_source"] == "enveda_0_4"].copy()
    tb = df[df["stratum_source"] == "timsbench"].copy()
    assert len(env) == 168, f"Expected 168 enveda_0_4, got {len(env)}"
    assert len(tb) == 17, f"Expected 17 timsbench, got {len(tb)}"

    # Stratified 200-mol sample from primary-pool GNPS timsTOF NP strata (100 coconut + 100 np_analog),
    # stratified by is_light_le348 within each stratum, deterministic seed=20261205.
    rng = np.random.default_rng(SEED)
    gnps_parts: list[pd.DataFrame] = []
    for stratum, target_n in [("gnps_timstof_coconut", 100), ("gnps_timstof_np_analog", 100)]:
        sub = df[(df["stratum_source"] == stratum) & (df["in_primary_pool"] == True)].copy()  # noqa: E712
        sub = sub.sort_values("molecule_id").reset_index(drop=True)
        light = sub[sub["is_light_le348"] == True]  # noqa: E712
        heavy = sub[sub["is_light_le348"] == False]  # noqa: E712
        n_light = int(round(target_n * len(light) / len(sub)))
        n_light = min(n_light, len(light))
        n_heavy = target_n - n_light
        idx_l = np.sort(rng.choice(len(light), size=n_light, replace=False))
        idx_h = np.sort(rng.choice(len(heavy), size=n_heavy, replace=False))
        gnps_parts.append(pd.concat([light.iloc[idx_l], heavy.iloc[idx_h]], ignore_index=True))

    qdf = pd.concat([env, tb] + gnps_parts, ignore_index=True)
    qdf = qdf.sort_values(["dataset", "molecule_id"]).reset_index(drop=True)

    # Hard anti-leakage checks
    assert_no_casmi(qdf["dataset"].unique().tolist())
    assert bool(qdf["is_dev04"].all()), "Non-dev04 molecule selected!"
    all_keys: set[str] = set(qdf["primary_key"].astype(str))
    for ks in qdf["accepted_keys_csv"].dropna():
        if ks:
            all_keys.update(str(ks).split(","))
    overlap = all_keys & final_t1
    assert not overlap, f"final_slice_t1.txt overlap: {len(overlap)}"

    _log(
        f"Selected {len(qdf)} queries: "
        + ", ".join(f"{k}={int(v)}" for k, v in qdf["stratum_source"].value_counts().items())
    )
    return qdf


def extract_query_h1_fps(qdf: pd.DataFrame) -> dict[str, Any]:
    """Run W13-C1 v2 SubformulaRankerScorer on CPU to extract 5,286-bit H1 logits/probs for all queries."""
    eval_idx = json.loads(EVAL_IDX_PATH.read_text(encoding="utf-8"))
    mol_spectra: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(qdf))}
    mol_formulas: dict[int, str] = {}

    for ds, grp in qdf.groupby("dataset"):
        assert_no_casmi([ds])
        ds_dir = Path(eval_idx["datasets"][str(ds)]["dir"])
        if str(ds) == "timsbench_plant_standards":
            sp_path = ds_dir / "queries" / "up_to_16_spectra__conditional_adducts.parquet"
        else:
            sp_path = ds_dir / "queries" / "up_to_16_spectra.parquet"
        assert_no_casmi([sp_path])
        mids = grp["molecule_id"].astype(str).tolist()
        mid_to_qidx = {str(r["molecule_id"]): int(i) for i, r in grp.iterrows()}
        for i, r in grp.iterrows():
            mol_formulas[int(i)] = str(r["formula"])

        sp_df = pq.read_table(
            sp_path,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        for _, r in sp_df.iterrows():
            qi = mid_to_qidx[str(r["molecule_id"])]
            mol_spectra[qi].append({
                "mzs": r["ms2_mzs"],
                "intensities": r["ms2_normalized_intensities"],
                "precursor_mz": float(r["precursor_mz"]),
                "adduct": str(r["adduct"]),
                "collision_energy_ev": r["collision_energy_ev"],
            })

    n_with_spec = sum(1 for v in mol_spectra.values() if len(v) > 0)
    total_spec = sum(len(v) for v in mol_spectra.values())
    _log(f"Loaded {total_spec} spectra for {n_with_spec}/{len(qdf)} queries. Running W13-C1 v2 encoder on CPU...")

    t0 = time.time()
    scorer = SubformulaRankerScorer(CKPT_PATH, device="cpu", use_amp=False, spec_batch_size=64)
    enc = scorer.encode_molecule_spectra(mol_spectra, mol_formulas)
    dt = time.time() - t0
    _log(f"Encoded {len(enc)}/{len(qdf)} query molecules ({total_spec} spectra) in {dt:.1f}s ({1000*dt/max(len(enc),1):.1f} ms/mol)")

    n_q = len(qdf)
    h1_logits = np.zeros((n_q, FP_TOTAL_BITS), dtype=np.float32)
    h1_probs = np.zeros((n_q, FP_TOTAL_BITS), dtype=np.float32)
    has_enc = np.zeros(n_q, dtype=bool)
    n_spec_arr = np.zeros(n_q, dtype=np.int32)
    for qi in range(n_q):
        n_spec_arr[qi] = len(mol_spectra[qi])
        e = enc.get(qi)
        if e is not None:
            lg = e["mean_fp_logits"].astype(np.float32)
            h1_logits[qi] = lg
            h1_probs[qi] = (1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0)))).astype(np.float32)
            has_enc[qi] = True

    # Compute ground-truth 5286-bit FPs for sanity check
    gt_bits = np.zeros((n_q, FP_TOTAL_BITS), dtype=np.uint8)
    for qi, smi in enumerate(qdf["primary_smiles"].astype(str).tolist()):
        gt_bits[qi] = compute_fp_5286(smi)

    sanity: dict[str, Any] = {
        "n_queries": n_q,
        "n_encoded": int(has_enc.sum()),
        "total_spectra": int(total_spec),
        "encode_seconds": round(dt, 2),
        "ms_per_mol": round(1000.0 * dt / max(n_q, 1), 2),
        "by_stratum": {},
    }
    for st in ["enveda_0_4", "timsbench", "gnps_timstof_coconut", "gnps_timstof_np_analog"]:
        m = (qdf["stratum_source"].to_numpy() == st) & has_enc
        if m.any():
            met = tanimoto_metrics_np(h1_probs[m], gt_bits[m], thresholds=(0.35, 0.50))
            sanity["by_stratum"][st] = {"n": int(m.sum()), **{k: round(v, 4) for k, v in met.items()}}
            _log(
                f"  H1 sanity [{st} n={int(m.sum())}]: "
                f"soft_tani={met['soft_tanimoto_mean']:.4f}, "
                f"bin35={met['bin_tanimoto_at_35_mean']:.4f}, "
                f"bin50={met['bin_tanimoto_at_50_mean']:.4f}, "
                f"frac>=0.50@T35={met['frac_ge_050_at_35']:.4f}"
            )

    return {
        "h1_logits": h1_logits,
        "h1_probs": h1_probs,
        "gt_bits": gt_bits,
        "has_enc": has_enc,
        "n_spec": n_spec_arr,
        "sanity": sanity,
    }


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # 1. Select queries & extract W13-C1 v2 H1 FPs
    qdf = select_queries()
    q_h1 = extract_query_h1_fps(qdf)

    pq.write_table(pa.Table.from_pandas(qdf, preserve_index=False), WORK_DIR / "queries_meta.parquet")
    np.savez_compressed(
        WORK_DIR / "queries_h1.npz",
        h1_logits=q_h1["h1_logits"],
        h1_probs=q_h1["h1_probs"],
        gt_bits_u64=pack_bits_u64(q_h1["gt_bits"]),
        has_enc=q_h1["has_enc"],
        n_spec=q_h1["n_spec"],
    )
    (WORK_DIR / "h1_sanity.json").write_text(json.dumps(q_h1["sanity"], indent=2) + "\n", encoding="utf-8")

    # 2a. Non-e180 Reference Parent store (`RefParentIndex`)
    _log("Building Non-e180 Reference Parent FP5286 index...")
    e180_arr = np.load(E180_PATH, allow_pickle=True)
    e180_set = frozenset(x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in e180_arr)
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    rpi = RefParentIndex(idx, ref, exclude_keys=e180_set)
    _log(f"RefParentIndex non-e180: n_parents={rpi.n_parents:,}, n_excluded_e180={rpi.n_excluded_keys:,}")

    ref_packed, ref_popcnt, ref_masses = build_packed_fp_store(rpi.smiles, "ref_non_e180")
    np.savez(
        WORK_DIR / "ref_parents_fp5286.npz",
        packed_u64=ref_packed,
        popcnt=ref_popcnt,
        exact_mass=ref_masses,
        formula_keys=rpi.formula_keys_all.astype(np.uint64),
        ref_key_idx=rpi.ref_key_idx.astype(np.int32),
        is_np=rpi.is_np.astype(bool),
        keys=np.asarray(rpi.keys, dtype=object),
        smiles=np.asarray(rpi.smiles, dtype=object),
    )

    # 2b. Unmeasured COCONUT 2.0 store (`coconut_glacier_parents.parquet`, all unique IK14s)
    _log("Building Unmeasured COCONUT 2.0 FP5286 index (all unique IK14s)...")
    coco_df = pq.read_table(
        COCONUT_PATH,
        columns=["ik14", "smiles", "formula", "formula_key", "exact_mass"],
    ).to_pandas()
    coco_u = coco_df.drop_duplicates(subset=["ik14"], keep="first").reset_index(drop=True)
    _log(f"COCONUT 2.0 unique IK14s: {len(coco_u):,} (from {len(coco_df):,} pos/neg rows)")

    coco_packed, coco_popcnt, coco_rdkit_masses = build_packed_fp_store(
        coco_u["smiles"].astype(str).tolist(), "coconut_419k"
    )
    coco_masses = coco_u["exact_mass"].to_numpy(dtype=np.float32)
    np.savez(
        WORK_DIR / "coconut_parents_fp5286.npz",
        packed_u64=coco_packed,
        popcnt=coco_popcnt,
        exact_mass=coco_masses,
        formula_keys=coco_u["formula_key"].to_numpy(dtype=np.uint64),
        keys=coco_u["ik14"].astype(str).to_numpy(dtype=object),
        smiles=coco_u["smiles"].astype(str).to_numpy(dtype=object),
    )

    _log(f"Step 1 COMPLETE in {time.time() - t_all:.1f}s. Saved to {WORK_DIR}")


if __name__ == "__main__":
    main()
