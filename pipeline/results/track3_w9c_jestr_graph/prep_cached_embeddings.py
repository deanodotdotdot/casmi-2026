"""Prepare leak-free pilot pack and pre-computed ``ranker_v2_v2_B_best_ema.pt`` spectrum embeddings.

Subcommands:
  1. ``build-pack`` (CPU, 0 CU):
     Reads ``/home/dean/mass-spec/build/track3_train_pack_glacier_v1/train_pack`` (read-only),
     independently verifies ZERO overlap against ``collect_banned_keys()`` (``final_slice_t1.txt``,
     ``exclude_keys.txt``, ``exclude_alias_keys.txt``, ``dev04_cube`` truth keys; ZERO CASMI reads)
     plus the pack's own ``banned_keys.txt`` — checking BOTH ``molecule_key[:14]`` AND RDKit
     SMILES-derived InChIKey14 (catching tautomer aliases!) — and writes a compact, CHO-enriched
     pilot pack with same-formula regioisomer hard-negative pools (preserving ``uint64`` formula
     keys and per-molecule ``n_atoms`` for length-bucketed batching) to ``<out>/``.
  2. ``preembed`` (Colab L4 Phase 1 ~2 min, or CPU for tiny smoke packs):
     Loads ``ranker_v2_v2_B_best_ema.pt`` ONCE, embeds all training and validation spectra into
     L2-normalized ``train_E_spec.npy`` (float16) and ``val_E_spec.npy`` (float32), verifies
     finite unit norms, and frees the ranker so the training loop NEVER runs a frozen spectrum
     encoder live on GPU.

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \\
      pipeline/results/track3_w9c_jestr_graph/prep_cached_embeddings.py build-pack
  OMP_NUM_THREADS=1 .venv/bin/python -I \\
      pipeline/results/track3_w9c_jestr_graph/prep_cached_embeddings.py preembed \\
      --pack-dir <pack_dir> --ranker-ckpt <ranker_v2_v2_B_best_ema.pt> --device cuda
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    N_ENERGY_BINS,
    Batch,
    adduct_id,
    instrument_id,
    preprocess_spectrum,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.threading_guard import mp_worker_initializer  # noqa: E402


DEFAULT_SRC_PACK = INPUTS / "track3_train_pack_glacier_v1" / "train_pack"
DEFAULT_OUT_PACK = OUT / "track3_w9c_jestr_graph" / "pilot_pack"
DEFAULT_RANKER_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def unpack_energy_bits(bits_arr: np.ndarray) -> np.ndarray:
    """Decode packed ``energy_bits`` int64 array into ``(B, N_ENERGY_BINS + 1)`` float32 multi-hot."""
    b = np.asarray(bits_arr, dtype=np.int64)
    shifts = np.arange(N_ENERGY_BINS + 1, dtype=np.int64)[None, :]
    out = ((b[:, None] >> shifts) & 1).astype(np.float32)
    empty = out.sum(axis=1) == 0
    if empty.any():
        out[empty, N_ENERGY_BINS] = 1.0
    return out


def _smiles_ik14_and_natoms_chunk(smiles_list: list[str]) -> list[tuple[str, int]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, int]] = []
    for smi in smiles_list:
        if not smi:
            out.append(("", 0))
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append(("", 0))
            continue
        n_atoms = int(mol.GetNumAtoms())
        try:
            ik = Chem.MolToInchiKey(mol)
            ik14 = ik[:14] if ik and len(ik) >= 14 else ""
        except Exception:
            ik14 = ""
        out.append((ik14, n_atoms))
    return out


def compute_smiles_ik14_and_natoms(
    smiles_list: list[str],
    *,
    processes: int = 5,
    chunk_size: int = 8192,
) -> tuple[list[str], np.ndarray]:
    """Compute RDKit SMILES-derived InChIKey14 and heavy-atom count for every SMILES."""
    n = len(smiles_list)
    if n == 0:
        return [], np.zeros(0, dtype=np.int32)
    if processes <= 1 or n < chunk_size * 2:
        pairs = _smiles_ik14_and_natoms_chunk(smiles_list)
    else:
        chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
        pairs = []
        with mp.Pool(processes=int(processes), initializer=mp_worker_initializer) as pool:
            for res in pool.imap(_smiles_ik14_and_natoms_chunk, chunks):
                pairs.extend(res)
    ik14s = [p[0] for p in pairs]
    natoms = np.fromiter((p[1] for p in pairs), dtype=np.int32, count=n)
    return ik14s, natoms


def load_combined_ban_set(src_pack: Path) -> tuple[set[str], set[str], dict[str, Any]]:
    """Build union of ``collect_banned_keys()`` and ``src_pack/banned_keys.txt`` (0 CASMI reads)."""
    banned_repo, repo_stats = collect_banned_keys(repo_root=ROOT)
    banned_pack: set[str] = set()
    pack_ban_file = src_pack / "banned_keys.txt"
    if pack_ban_file.exists():
        for line in pack_ban_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                banned_pack.add(s)
    full_ban = set(banned_repo) | banned_pack
    ban14 = {k[:14] for k in full_ban if len(k) >= 14}
    stats = {
        "casmi_files_read": 0,
        "repo_banned_stats": repo_stats,
        "pack_banned_keys": len(banned_pack),
        "union_banned_full": len(full_ban),
        "union_banned_prefix14": len(ban14),
    }
    return full_ban, ban14, stats


def _count_ban_hits(keys: pd.Series, full_ban: set[str], ban14: set[str]) -> int:
    s = keys.astype(str)
    hit_full = s.isin(full_ban)
    hit_14 = s.str.slice(0, 14).isin(ban14)
    return int((hit_full | hit_14).sum())


def build_pack(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    src = Path(args.src_pack)
    out = Path(args.out_dir)
    if not src.exists():
        raise FileNotFoundError(f"source train_pack not found: {src}")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed))

    full_ban, ban14, ban_stats = load_combined_ban_set(src)

    # 1. Load source tables (preserving uint64 formula_key!)
    mols = pd.read_parquet(src / "molecules.parquet")
    spec = pd.read_parquet(src / "spectra_meta.parquet")
    pools = pd.read_parquet(src / "isomer_pools.parquet")
    structs = pd.read_parquet(src / "structures.parquet")
    val_panel = pd.read_parquet(src / "val_panel.parquet")

    # 2. Strict independent ban filtering on molecule_key / inchikey14
    def _is_clean_df(df: pd.DataFrame, col: str = "molecule_key") -> np.ndarray:
        s = df[col].astype(str)
        bad = s.isin(full_ban) | s.str.slice(0, 14).isin(ban14)
        if "inchikey14" in df.columns:
            ik = df["inchikey14"].astype(str)
            bad = bad | ik.isin(full_ban) | ik.str.slice(0, 14).isin(ban14)
        return ~bad.to_numpy(dtype=bool)

    mols = mols[_is_clean_df(mols)].reset_index(drop=True)
    structs = structs[_is_clean_df(structs)].reset_index(drop=True)
    val_panel = val_panel[_is_clean_df(val_panel)].reset_index(drop=True)

    # 3. Build formula_key (uint64!) -> pool size map
    pool_size_map: dict[int, int] = {}
    for fk, tids in zip(pools["formula_key"].to_numpy(dtype=np.uint64), pools["train_struct_ids"]):
        pool_size_map[int(fk)] = len(tids) if tids is not None else 0

    val_mols = mols[mols["split"] == "val"]
    val_keys14 = set(val_mols["molecule_key"].astype(str).str.slice(0, 14))
    val_struct_ids = set(val_mols["struct_id"].to_numpy(dtype=np.int64).tolist())
    train_mols = mols[
        (mols["split"] == "train")
        & (~mols["molecule_key"].astype(str).str.slice(0, 14).isin(val_keys14))
    ].reset_index(drop=True)
    train_mols["pool_size"] = train_mols["formula_key"].to_numpy(dtype=np.uint64)
    train_mols["pool_size"] = [pool_size_map.get(int(fk), 0) for fk in train_mols["formula_key"].to_numpy(dtype=np.uint64)]

    # 4. Select focused pilot training spectra
    train_mol_ids = set(train_mols["mol_id"].to_numpy(dtype=np.int64).tolist())
    mol_info = train_mols.set_index("mol_id")[["el_class", "is_simulated", "formula_key", "struct_id", "pool_size"]]

    spec_train = spec[spec["mol_id"].isin(train_mol_ids)].copy()
    spec_train = spec_train[spec_train["n_peaks"] > 0].reset_index(drop=True)
    spec_train["el_class"] = spec_train["mol_id"].map(mol_info["el_class"])
    spec_train["formula_key"] = spec_train["mol_id"].map(mol_info["formula_key"]).astype(np.uint64)
    spec_train["struct_id"] = spec_train["mol_id"].map(mol_info["struct_id"])
    spec_train["pool_size"] = spec_train["mol_id"].map(mol_info["pool_size"])

    selected_parts: list[pd.DataFrame] = []

    # (a) 100% of leak-free real CHO spectra
    real_cho = spec_train[(~spec_train["is_simulated"]) & (spec_train["el_class"] == "CHO")]
    selected_parts.append(real_cho)

    # (b) Real non-CHO spectra: up to max_real_non_cho_per_mol per molecule
    real_other = spec_train[(~spec_train["is_simulated"]) & (spec_train["el_class"] != "CHO")]
    cap_real = int(args.max_real_non_cho_per_mol)
    if cap_real > 0 and len(real_other) > 0:
        real_other = real_other.copy()
        real_other["_r"] = rng.random(len(real_other))
        real_other = real_other.sort_values(["mol_id", "_r"])
        real_other = real_other.groupby("mol_id", sort=False).head(cap_real).drop(columns=["_r"])
    selected_parts.append(real_other)

    # (c) Simulated CHO spectra: prioritize molecules with >= 2 same-formula isomers (1 spec/mol)
    sim_cho = spec_train[(spec_train["is_simulated"]) & (spec_train["el_class"] == "CHO")]
    if len(sim_cho) > 0 and int(args.max_sim_cho_mols) > 0:
        sim_cho = sim_cho.copy()
        sim_cho["_r"] = rng.random(len(sim_cho))
        sim_cho_1 = sim_cho.sort_values(["mol_id", "_r"]).groupby("mol_id", sort=False).head(1)
        has_pool = sim_cho_1[sim_cho_1["pool_size"] >= 2]
        no_pool = sim_cho_1[sim_cho_1["pool_size"] < 2]
        n_want = int(args.max_sim_cho_mols)
        if len(has_pool) >= n_want:
            keep = has_pool.sort_values("_r").head(n_want)
        else:
            keep = pd.concat([has_pool, no_pool.sort_values("_r").head(n_want - len(has_pool))], ignore_index=True)
        selected_parts.append(keep.drop(columns=["_r"]))

    # (d) Simulated non-CHO spectra: prioritize molecules with >= 2 same-formula isomers (1 spec/mol)
    sim_other = spec_train[(spec_train["is_simulated"]) & (spec_train["el_class"] != "CHO")]
    if len(sim_other) > 0 and int(args.max_sim_other_mols) > 0:
        sim_other = sim_other.copy()
        sim_other["_r"] = rng.random(len(sim_other))
        sim_other_1 = sim_other.sort_values(["mol_id", "_r"]).groupby("mol_id", sort=False).head(1)
        has_pool = sim_other_1[sim_other_1["pool_size"] >= 2]
        no_pool = sim_other_1[sim_other_1["pool_size"] < 2]
        n_want = int(args.max_sim_other_mols)
        if len(has_pool) >= n_want:
            keep = has_pool.sort_values("_r").head(n_want)
        else:
            keep = pd.concat([has_pool, no_pool.sort_values("_r").head(n_want - len(has_pool))], ignore_index=True)
        selected_parts.append(keep.drop(columns=["_r"]))

    sel_train = pd.concat(selected_parts, ignore_index=True)

    # 5. Collect referenced structures FIRST, then compute RDKit SMILES-derived IK14 + n_atoms
    #    and strictly ban any tautomer/SMILES whose RDKit IK14 hits full_ban / ban14 or val_smiles_ik14!
    spec_by_id = spec.set_index("spec_id")
    val_panel = val_panel[val_panel["spec_id"].isin(spec_by_id.index)].reset_index(drop=True)

    ref_fks = set(int(x) for x in sel_train["formula_key"].to_numpy(dtype=np.uint64))
    pools_sub = pools[pools["formula_key"].map(lambda x: int(x) in ref_fks)].copy()

    cand_sids: set[int] = set(sel_train["struct_id"].to_numpy(dtype=np.int64).tolist())
    cand_sids.update(val_panel["pos_struct_id"].to_numpy(dtype=np.int64).tolist())
    for negs in val_panel["neg_struct_ids"]:
        if negs is not None:
            cand_sids.update(int(s) for s in negs)
    for tids in pools_sub["train_struct_ids"]:
        if tids is not None:
            cand_sids.update(int(s) for s in tids)

    structs_cand = structs[structs["struct_id"].isin(cand_sids)].reset_index(drop=True)
    t_rd = time.time()
    smiles_ik14s, natoms_arr = compute_smiles_ik14_and_natoms(
        structs_cand["smiles"].astype(str).tolist(),
        processes=int(args.processes),
    )
    structs_cand["smiles_ik14"] = smiles_ik14s
    structs_cand["n_atoms"] = natoms_arr
    print(f"  [build-pack] computed RDKit smiles_ik14 + n_atoms for {len(structs_cand)} structs in {time.time() - t_rd:.1f}s", flush=True)

    # Drop any structure whose SMILES is unparseable OR whose RDKit smiles_ik14 is banned!
    s_ik = structs_cand["smiles_ik14"].astype(str)
    bad_smiles_ban = (s_ik == "") | s_ik.isin(full_ban) | s_ik.isin(ban14) | (structs_cand["n_atoms"] <= 0)
    n_tautomer_banned = int((s_ik.isin(full_ban) | s_ik.isin(ban14)).sum())
    structs_clean = structs_cand[~bad_smiles_ban].reset_index(drop=True)

    clean_struct_ids = set(structs_clean["struct_id"].to_numpy(dtype=np.int64).tolist())
    sid_to_smiles_ik14 = dict(zip(
        structs_clean["struct_id"].to_numpy(dtype=np.int64).tolist(),
        structs_clean["smiles_ik14"].astype(str).tolist(),
    ))
    sid_to_natoms = dict(zip(
        structs_clean["struct_id"].to_numpy(dtype=np.int64).tolist(),
        structs_clean["n_atoms"].to_numpy(dtype=np.int32).tolist(),
    ))

    # Filter val_panel to clean pos_struct_id, collect val_smiles_ik14
    val_panel = val_panel[val_panel["pos_struct_id"].isin(clean_struct_ids)].reset_index(drop=True)
    val_smiles_ik14 = {sid_to_smiles_ik14[int(s)] for s in val_panel["pos_struct_id"].to_numpy(dtype=np.int64)}
    val_struct_ids_all = val_struct_ids | set(val_panel["pos_struct_id"].to_numpy(dtype=np.int64).tolist())

    # Filter sel_train: must have clean struct_id AND smiles_ik14 not in val_smiles_ik14
    sel_train = sel_train[sel_train["struct_id"].isin(clean_struct_ids)].copy()
    sel_train["smiles_ik14"] = sel_train["struct_id"].map(sid_to_smiles_ik14)
    sel_train["n_atoms"] = sel_train["struct_id"].map(sid_to_natoms).astype(np.int32)
    sel_train = sel_train[~sel_train["smiles_ik14"].isin(val_smiles_ik14)].reset_index(drop=True)

    # Deterministic shuffle of training rows
    perm = rng.permutation(len(sel_train))
    sel_train = sel_train.iloc[perm].reset_index(drop=True)

    val_spec = spec_by_id.loc[val_panel["spec_id"].to_numpy(dtype=np.int64)].reset_index()

    # 6. Build cleaned isomer_pools (preserving uint64 formula_key, excluding banned & val smiles_ik14)
    ref_fks_final = set(int(x) for x in sel_train["formula_key"].to_numpy(dtype=np.uint64))
    cleaned_pool_fks: list[int] = []
    cleaned_pool_tids: list[list[int]] = []
    used_struct_ids: set[int] = set(sel_train["struct_id"].to_numpy(dtype=np.int64).tolist())
    used_struct_ids.update(val_panel["pos_struct_id"].to_numpy(dtype=np.int64).tolist())

    val_panel_clean = val_panel.copy()
    val_panel_clean["neg_struct_ids"] = [
        [int(s) for s in ([] if negs is None else negs) if int(s) in clean_struct_ids]
        for negs in val_panel_clean["neg_struct_ids"]
    ]
    for negs in val_panel_clean["neg_struct_ids"]:
        used_struct_ids.update(negs)

    for fk_raw, tids in zip(pools_sub["formula_key"].to_numpy(dtype=np.uint64), pools_sub["train_struct_ids"]):
        fk = int(fk_raw)
        if fk not in ref_fks_final or tids is None:
            continue
        clean_tids = [
            int(s) for s in tids
            if int(s) in clean_struct_ids
            and int(s) not in val_struct_ids_all
            and sid_to_smiles_ik14.get(int(s), "") not in val_smiles_ik14
        ]
        if len(clean_tids) >= 2:
            cleaned_pool_fks.append(fk)
            cleaned_pool_tids.append(clean_tids)
            used_struct_ids.update(clean_tids)

    pools_out = pd.DataFrame({
        "formula_key": np.asarray(cleaned_pool_fks, dtype=np.uint64),
        "train_struct_ids": cleaned_pool_tids,
    })
    structs_out = structs_clean[structs_clean["struct_id"].isin(used_struct_ids)].reset_index(drop=True)

    # 7. Compact peaks_mz / peaks_int for selected train + val spectra ONLY
    src_mz = np.load(src / "peaks_mz.npy", mmap_mode="r")
    src_it = np.load(src / "peaks_int.npy", mmap_mode="r")

    def _compact_peaks(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        offs = df["off"].to_numpy(dtype=np.int64)
        lens = df["n_peaks"].to_numpy(dtype=np.int64)
        total = int(lens.sum())
        out_mz = np.empty(total, dtype=np.float32)
        out_it = np.empty(total, dtype=np.float16)
        new_offs = np.empty(len(df), dtype=np.int64)
        cur = 0
        for i in range(len(df)):
            a = int(offs[i])
            n_p = int(lens[i])
            new_offs[i] = cur
            out_mz[cur : cur + n_p] = src_mz[a : a + n_p]
            out_it[cur : cur + n_p] = src_it[a : a + n_p]
            cur += n_p
        return out_mz, out_it, new_offs

    tr_mz, tr_it, tr_off = _compact_peaks(sel_train)
    sel_train["off"] = tr_off
    va_mz, va_it, va_off = _compact_peaks(val_spec)
    val_spec["off"] = va_off

    # 8. Final ZERO-overlap leakage assertion (molecule_key AND RDKit smiles_ik14!)
    hits = {
        "train_spectra_banned_hits": _count_ban_hits(sel_train["molecule_key"], full_ban, ban14),
        "val_panel_banned_hits": _count_ban_hits(val_panel_clean["molecule_key"], full_ban, ban14),
        "structures_banned_hits": _count_ban_hits(structs_out["molecule_key"], full_ban, ban14),
        "smiles_ik14_banned_hits": _count_ban_hits(structs_out["smiles_ik14"], full_ban, ban14),
        "train_smiles_ik14_banned_hits": _count_ban_hits(sel_train["smiles_ik14"], full_ban, ban14),
        "train_val_prefix14_overlap": int(
            sel_train["molecule_key"].astype(str).str.slice(0, 14).isin(val_keys14).sum()
        ),
        "train_val_smiles_ik14_overlap": int(
            sel_train["smiles_ik14"].astype(str).isin(val_smiles_ik14).sum()
        ),
    }
    if any(v != 0 for v in hits.values()):
        raise RuntimeError(f"LEAKAGE CHECK FAILED: {hits}")

    # 9. Write outputs
    keep_cols = [
        "spec_id", "mol_id", "molecule_key", "struct_id", "formula_key", "el_class",
        "n_atoms", "precursor_mz", "adduct", "instrument", "energy_bits", "is_simulated",
        "is_real_timstof", "is_negative", "sample_weight", "off", "n_peaks",
    ]
    sel_train[keep_cols].to_parquet(out / "train_spectra.parquet", index=False)
    val_spec[["spec_id", "mol_id", "molecule_key", "precursor_mz", "adduct", "instrument",
              "energy_bits", "off", "n_peaks"]].to_parquet(out / "val_spectra.parquet", index=False)
    val_panel_clean.to_parquet(out / "val_panel.parquet", index=False)
    pools_out.to_parquet(out / "isomer_pools.parquet", index=False)
    structs_out[["struct_id", "molecule_key", "smiles", "formula_key", "smiles_ik14", "n_atoms"]].to_parquet(
        out / "structures.parquet", index=False
    )
    np.save(out / "train_peaks_mz.npy", tr_mz)
    np.save(out / "train_peaks_int.npy", tr_it)
    np.save(out / "val_peaks_mz.npy", va_mz)
    np.save(out / "val_peaks_int.npy", va_it)

    audit = {
        "schema_version": "w9c_jestr_pilot_pack/v2",
        "built_utc": _utc_now(),
        "elapsed_s": round(time.time() - t0, 2),
        "src_pack": str(src),
        "out_dir": str(out),
        "strip_stereo": False,
        "casmi_files_read": 0,
        "ban_stats": ban_stats,
        "tautomer_smiles_ik14_banned_removed": n_tautomer_banned,
        "leakage_hits": hits,
        "counts": {
            "train_spectra": int(len(sel_train)),
            "train_unique_molecules": int(sel_train["mol_id"].nunique()),
            "train_real_spectra": int((~sel_train["is_simulated"]).sum()),
            "train_sim_spectra": int(sel_train["is_simulated"].sum()),
            "train_cho_spectra": int((sel_train["el_class"] == "CHO").sum()),
            "train_real_cho_spectra": int(((~sel_train["is_simulated"]) & (sel_train["el_class"] == "CHO")).sum()),
            "train_sim_cho_spectra": int((sel_train["is_simulated"] & (sel_train["el_class"] == "CHO")).sum()),
            "train_median_n_atoms": int(np.median(sel_train["n_atoms"].to_numpy())) if len(sel_train) else 0,
            "val_panel_queries": int(len(val_panel_clean)),
            "isomer_pools": int(len(pools_out)),
            "structures": int(len(structs_out)),
            "train_peaks_total": int(len(tr_mz)),
            "train_peaks_bytes": int(tr_mz.nbytes + tr_it.nbytes),
        },
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out / "leakage_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(audit["counts"], indent=2))
    print(f"Tautomer smiles_ik14 banned & removed: {n_tautomer_banned}")
    print(f"Leakage hits: {hits} (casmi_files_read=0)")
    return audit


def preembed_spectra_with_ranker(
    spec_df: pd.DataFrame,
    peaks_mz: np.ndarray,
    peaks_int: np.ndarray,
    ranker: Any,
    *,
    batch_size: int = 512,
    out_dtype: np.dtype = np.float16,
    log_every: int = 50000,
) -> np.ndarray:
    """Embed spectra using a loaded ``contrastive.Ranker`` with exact ``energy_bits`` decoding."""
    import torch

    n = len(spec_df)
    d_model = int(ranker.model.spectrum_encoder.d_model)
    out = np.empty((n, d_model), dtype=out_dtype)
    if n == 0:
        return out

    offs = spec_df["off"].to_numpy(dtype=np.int64)
    lens = spec_df["n_peaks"].to_numpy(dtype=np.int64)
    pmz = spec_df["precursor_mz"].to_numpy(dtype=np.float64)
    adducts = spec_df["adduct"].astype(str).tolist()
    insts = spec_df["instrument"].astype(str).tolist()
    ebits = spec_df["energy_bits"].to_numpy(dtype=np.int64)
    it_transform = str(ranker.intensity_transform)

    dev = torch.device(ranker.device)
    is_cuda = dev.type == "cuda"
    t0 = time.time()
    next_log = log_every

    with torch.no_grad():
        for start in range(0, n, int(batch_size)):
            end = min(start + int(batch_size), n)
            specs = np.stack([
                preprocess_spectrum(
                    peaks_mz[int(offs[i]) : int(offs[i] + lens[i])],
                    peaks_int[int(offs[i]) : int(offs[i] + lens[i])],
                    float(pmz[i]),
                    intensity_transform=it_transform,
                )
                for i in range(start, end)
            ])
            add_t = torch.tensor([adduct_id(adducts[i]) for i in range(start, end)], dtype=torch.long)
            inst_t = torch.tensor([instrument_id(insts[i]) for i in range(start, end)], dtype=torch.long)
            eng_t = torch.from_numpy(unpack_energy_bits(ebits[start:end]))
            batch = Batch(torch.from_numpy(specs), add_t, inst_t, eng_t).to(dev)
            if is_cuda:
                with torch.autocast(device_type="cuda", enabled=False):
                    vec = ranker.model.encode_spectra(batch)
            else:
                vec = ranker.model.encode_spectra(batch)
            arr = vec.detach().cpu().numpy().astype(np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.clip(norms, 1e-8, None)
            out[start:end] = arr.astype(out_dtype)
            if end >= next_log or end == n:
                el = time.time() - t0
                rate = end / max(el, 1e-6)
                print(f"  [preembed] {end}/{n} ({100.0 * end / n:.1f}%) in {el:.1f}s ({rate:.0f} spec/s)", flush=True)
                next_log += log_every
    return out


def preembed(args: argparse.Namespace) -> dict[str, Any]:
    """Phase 1: compute and cache L2-normalized ``ranker_v2_v2_B_best_ema.pt`` spectrum embeddings ONCE."""
    import torch
    from pipeline.isomer_rank.contrastive import Ranker

    t0 = time.time()
    pack_dir = Path(args.pack_dir)
    ckpt = Path(args.ranker_ckpt)
    if not pack_dir.exists():
        raise FileNotFoundError(f"pack_dir not found: {pack_dir}")
    if not ckpt.exists():
        raise FileNotFoundError(f"ranker checkpoint not found: {ckpt}")

    train_spec = pd.read_parquet(pack_dir / "train_spectra.parquet")
    val_spec = pd.read_parquet(pack_dir / "val_spectra.parquet")
    tr_mz = np.load(pack_dir / "train_peaks_mz.npy", mmap_mode="r")
    tr_it = np.load(pack_dir / "train_peaks_int.npy", mmap_mode="r")
    va_mz = np.load(pack_dir / "val_peaks_mz.npy", mmap_mode="r")
    va_it = np.load(pack_dir / "val_peaks_int.npy", mmap_mode="r")

    ranker = Ranker(path=ckpt, device=args.device)
    ranker_info = ranker.info()

    print(f"Pre-embedding {len(train_spec)} train spectra + {len(val_spec)} val spectra on {ranker.device}...", flush=True)
    tr_emb = preembed_spectra_with_ranker(
        train_spec, tr_mz, tr_it, ranker, batch_size=int(args.batch_size), out_dtype=np.float16
    )
    va_emb = preembed_spectra_with_ranker(
        val_spec, va_mz, va_it, ranker, batch_size=int(args.batch_size), out_dtype=np.float32
    )

    del ranker
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not np.isfinite(tr_emb).all() or not np.isfinite(va_emb).all():
        raise RuntimeError("Non-finite spectrum embeddings produced during preembed!")

    np.save(pack_dir / "train_E_spec.npy", tr_emb)
    np.save(pack_dir / "val_E_spec.npy", va_emb)

    tr_norms = np.linalg.norm(tr_emb[: min(10000, len(tr_emb))].astype(np.float32), axis=1)
    va_norms = np.linalg.norm(va_emb.astype(np.float32), axis=1)
    rec = {
        "schema_version": "w9c_jestr_preembed/v1",
        "built_utc": _utc_now(),
        "elapsed_s": round(time.time() - t0, 2),
        "ranker_info": ranker_info,
        "train_shape": list(tr_emb.shape),
        "train_dtype": str(tr_emb.dtype),
        "train_norm_min": round(float(tr_norms.min()), 5) if len(tr_norms) else None,
        "train_norm_max": round(float(tr_norms.max()), 5) if len(tr_norms) else None,
        "val_shape": list(va_emb.shape),
        "val_dtype": str(va_emb.dtype),
        "val_norm_min": round(float(va_norms.min()), 5) if len(va_norms) else None,
        "val_norm_max": round(float(va_norms.max()), 5) if len(va_norms) else None,
        "casmi_files_read": 0,
    }
    (pack_dir / "preembed_record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build leak-free pilot pack and pre-compute target E_spec embeddings.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-pack", help="Build compact leak-free pilot pack from track3_train_pack_glacier_v1.")
    p_build.add_argument("--src-pack", type=Path, default=DEFAULT_SRC_PACK)
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_PACK)
    p_build.add_argument("--max-real-non-cho-per-mol", type=int, default=2)
    p_build.add_argument("--max-sim-cho-mols", type=int, default=120000)
    p_build.add_argument("--max-sim-other-mols", type=int, default=40000)
    p_build.add_argument("--processes", type=int, default=5)
    p_build.add_argument("--seed", type=int, default=20261203)

    p_pre = sub.add_parser("preembed", help="Pre-embed spectra with frozen ranker_v2_v2_B_best_ema.pt ONCE.")
    p_pre.add_argument("--pack-dir", type=Path, default=DEFAULT_OUT_PACK)
    p_pre.add_argument("--ranker-ckpt", type=Path, default=DEFAULT_RANKER_CKPT)
    p_pre.add_argument("--device", type=str, default="auto")
    p_pre.add_argument("--batch-size", type=int, default=512)

    args = ap.parse_args(argv)
    if args.cmd == "build-pack":
        build_pack(args)
    elif args.cmd == "preembed":
        preembed(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
