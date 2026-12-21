"""PG-03 Part 1: Leak-Free Frozen `ens4 + FLARE v2` Spectrum Embedding Extractor (0 CU, CPU bf16).

Extracts frozen query spectrum embeddings from:
  - Shipped `ens4` (4 checkpoints, `strip_stereo=False` untouched):
      * ranker_v2_v2_A_best_ema.pt (1024-d)
      * ranker_v2_v2_B_best_ema.pt (1024-d)
      * sim67.pt (1024-d)
      * final30B.pt (1024-d)
  - Shipped `FLARE v2` (`flare_v2_ema.pt`, `strip_stereo=False` untouched):
      * global_vec (128-d) + peak_weights-weighted mean of peak_tokens (128-d, L2-normed) -> 256-d

Strictly enforces:
  - ZERO CASMI file reads (`casmi_files_read = 0`)
  - Strictly excludes `collect_banned_keys()` (`final_slice_t1.txt`, `exclude_keys.txt`,
    `exclude_alias_keys.txt`, and all `dev04` truth keys) -> `0` IK14 leaks
  - Strictly excludes all non-empty Bemis-Murcko scaffolds appearing in `dev04` answers -> `0` Murcko leaks
  - 5-fold IK14 + Murcko-scaffold-disjoint OOF folds on the training slice
  - Large `.npz` outputs written ONLY to this worktree's `build/pregate_pg03_fp_ceiling/`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import contrastive
from pipeline.paths import INPUTS, OUT

ALLOWED_DEV04_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
ALLOWED_FOLDS = frozenset({"0", "1", "2", "3", "4"})
ENS4_NAMES = (
    "ranker_v2_v2_A_best_ema.pt",
    "ranker_v2_v2_B_best_ema.pt",
    "sim67.pt",
    "final30B.pt",
)
FLARE_V2_NAME = "flare_v2_ema.pt"

# Worker-local globals (populated once per spawned worker process)
_W_ENS4: list[Any] = []
_W_FLARE: Any = None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _murcko_smiles_chunk(smiles_list: list[str]) -> list[str]:
    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append("")
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            scaf = ""
        out.append(scaf or "")
    return out


def compute_murcko_scaffolds(smiles_list: list[str], processes: int = 5) -> list[str]:
    if not smiles_list:
        return []
    chunk_size = max(512, (len(smiles_list) + processes * 4 - 1) // (processes * 4))
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, len(smiles_list), chunk_size)]
    out: list[str] = []
    with ProcessPoolExecutor(max_workers=processes, mp_context=get_context("spawn")) as ex:
        for res in ex.map(_murcko_smiles_chunk, chunks):
            out.extend(res)
    return out


def assign_scaffold_disjoint_folds(
    ik14s: list[str],
    scaffolds: list[str],
    n_folds: int = 5,
    seed: int = 20261204,
) -> np.ndarray:
    """Assign each row to a fold in 0..n_folds-1 so zero IK14s and zero non-empty Murcko scaffolds cross folds."""
    groups: dict[str, list[int]] = {}
    for i, (ik, sc) in enumerate(zip(ik14s, scaffolds)):
        gkey = f"S:{sc}" if sc else f"A:{ik}"
        groups.setdefault(gkey, []).append(i)

    rng = np.random.default_rng(seed)
    items = list(groups.items())
    # Deterministic shuffle then sort descending by group size for balanced fold sizes
    order = rng.permutation(len(items))
    items = [items[k] for k in order]
    items.sort(key=lambda kv: len(kv[1]), reverse=True)

    fold_sizes = [0] * n_folds
    folds = np.full(len(ik14s), -1, dtype=np.int8)
    for _, idxs in items:
        f = int(np.argmin(fold_sizes))
        for idx in idxs:
            folds[idx] = f
        fold_sizes[f] += len(idxs)

    assert (folds >= 0).all()
    return folds


def _worker_init() -> None:
    global _W_ENS4, _W_FLARE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from pipeline.isomer_rank.model import PairModel
    from pipeline.flare.model import FlareMaxSimModel

    _W_ENS4 = []
    for name in ENS4_NAMES:
        m, _ = PairModel.load(INPUTS / "isomer_rank/ranker" / name, device="cpu")
        assert m.strip_stereo is False, f"Expected strip_stereo=False on {name}"
        enc = m.spectrum_encoder.eval()
        _W_ENS4.append(enc)
        del m
    fl, _ = FlareMaxSimModel.load(INPUTS / "flare" / FLARE_V2_NAME, device="cpu")
    assert fl.strip_stereo is False, f"Expected strip_stereo=False on {FLARE_V2_NAME}"
    _W_FLARE = fl.spec_encoder.eval()
    del fl
    gc.collect()


def _embed_chunk_worker(
    args: tuple[int, list[np.ndarray], list[np.ndarray], list[float], list[str], list[str], list[Any], int]
) -> tuple[int, np.ndarray, np.ndarray]:
    chunk_id, mzs, its, precs, adducts, insts, energies, bs = args
    import torch
    import torch.nn.functional as F
    from pipeline.isomer_rank.featurise import query_batch

    n = len(mzs)
    ens4_out = np.empty((n, 4, 1024), dtype=np.float16)
    flare_out = np.empty((n, 256), dtype=np.float16)

    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        for s in range(0, n, bs):
            e = min(n, s + bs)
            batch = query_batch(
                mzs[s:e], its[s:e], precs[s:e], adducts[s:e], insts[s:e], energies[s:e]
            )
            for mi, enc in enumerate(_W_ENS4):
                v = enc(batch).float()  # (B, 1024), L2-normed
                ens4_out[s:e, mi, :] = v.numpy().astype(np.float16)
            fout = _W_FLARE(batch)
            gvec = fout["global_vec"].float()  # (B, 128), L2-normed
            ptok = fout["peak_tokens"].float()  # (B, P, 128)
            pw = fout["peak_weights"].float().unsqueeze(-1)  # (B, P, 1)
            pmean = F.normalize((ptok * pw).sum(dim=1), dim=-1, eps=1e-6)  # (B, 128)
            fvec = torch.cat([gvec, pmean], dim=-1)  # (B, 256)
            flare_out[s:e, :] = fvec.numpy().astype(np.float16)

    return chunk_id, ens4_out, flare_out


def _run_parallel_embed(
    mzs: list[np.ndarray],
    its: list[np.ndarray],
    precs: list[float],
    adducts: list[str],
    insts: list[str],
    energies: list[Any],
    *,
    processes: int = 5,
    batch_size: int = 16,
    label: str = "embed",
) -> tuple[np.ndarray, np.ndarray]:
    n = len(mzs)
    t0 = time.perf_counter()
    chunk_size = 256
    tasks = []
    for cid, s in enumerate(range(0, n, chunk_size)):
        e = min(n, s + chunk_size)
        tasks.append((cid, mzs[s:e], its[s:e], precs[s:e], adducts[s:e], insts[s:e], energies[s:e], batch_size))

    ens4_all = np.empty((n, 4, 1024), dtype=np.float16)
    flare_all = np.empty((n, 256), dtype=np.float16)
    done_specs = 0

    with ProcessPoolExecutor(
        max_workers=processes,
        mp_context=get_context("spawn"),
        initializer=_worker_init,
    ) as ex:
        for cid, e4, fl in ex.map(_embed_chunk_worker, tasks):
            s = cid * chunk_size
            e = s + len(e4)
            ens4_all[s:e] = e4
            flare_all[s:e] = fl
            done_specs += len(e4)
            if done_specs % 2560 == 0 or done_specs == n:
                dt = time.perf_counter() - t0
                print(
                    f"[{label}] {done_specs}/{n} spectra ({done_specs / max(dt, 1e-6):.1f} spec/s, elapsed {dt:.1f}s)",
                    flush=True,
                )
    return ens4_all, flare_all


def _load_dev04_spectra(mols_df: pd.DataFrame) -> pd.DataFrame:
    with open(INPUTS / "evaluation/index.json") as f:
        eval_idx = json.load(f)

    parts = []
    for ds in ALLOWED_DEV04_DATASETS:
        ds_dir = Path(eval_idx["datasets"][ds]["dir"])
        p = ds_dir / "queries/up_to_16_spectra.parquet"
        df = pq.read_table(
            p,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "instrument_type",
                "collision_energy_ev",
            ],
        ).to_pandas()
        dev_ids = set(mols_df[mols_df["dataset"] == ds]["molecule_id"])
        df = df[df["molecule_id"].isin(dev_ids)].copy()
        df["dataset"] = ds
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def _select_leak_free_train_slice(
    banned_ik14: set[str],
    dev04_nonempty_scaffolds: set[str],
    max_train_ik14: int = 25000,
    processes: int = 5,
    seed: int = 20261204,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    pack_dir = INPUTS / "w13_unified_timstof_pack"
    rs = pq.read_table(
        pack_dir / "real_spectra.parquet",
        columns=[
            "mol_idx",
            "ik14",
            "source_kind",
            "adduct",
            "precursor_mz",
            "ce_ev",
            "num_peaks",
            "is_e180",
            "is_real_timstof_non_e180",
        ],
    ).to_pandas()
    rs["row_id"] = np.arange(len(rs), dtype=np.int64)
    mols = pq.read_table(
        pack_dir / "molecules.parquet",
        columns=["mol_idx", "ik14", "smiles", "is_cho", "in_coconut"],
    ).to_pandas()

    # 1. Exclude banned IK14s (double-check)
    n_banned_overlap = int(rs["ik14"].isin(banned_ik14).sum())
    if n_banned_overlap > 0:
        rs = rs[~rs["ik14"].isin(banned_ik14)].copy()

    # 2. Pick 1 best representative spectrum per unique mol_idx (preferring non-e180 timsTOF, [M+H]+/[M-H]-, >=5 peaks, 20-40 eV)
    rs["adduct_pref"] = rs["adduct"].isin(["[M+H]+", "[M-H]-"]).astype(np.int8)
    rs["peak_pref"] = np.minimum(rs["num_peaks"].to_numpy(dtype=np.int32), 64)
    rs["ce_dist"] = np.abs(rs["ce_ev"].fillna(30.0).to_numpy(dtype=np.float32) - 30.0)
    rs = rs.sort_values(
        ["is_real_timstof_non_e180", "adduct_pref", "peak_pref", "ce_dist"],
        ascending=[False, False, False, True],
    )
    rep = rs.drop_duplicates("mol_idx", keep="first").copy()
    rep = rep.merge(mols[["mol_idx", "smiles", "is_cho", "in_coconut"]], on="mol_idx", how="left")

    # 3. Compute Bemis-Murcko scaffolds on candidate pool and strictly exclude dev04 non-empty scaffolds
    # Prioritize: (a) all real_metasci_timstof & real_timsbench_iimn, (b) all in_coconut or is_cho,
    # (c) stratified sample of remaining real_combined_other and real_combined_e180
    rng = np.random.default_rng(seed)
    p1 = rep[rep["is_real_timstof_non_e180"]].copy()
    rem1 = rep[~rep["is_real_timstof_non_e180"]]
    p2 = rem1[rem1["in_coconut"] | rem1["is_cho"]].copy()
    rem2 = rem1[~(rem1["in_coconut"] | rem1["is_cho"])]
    rem_other = rem2[~rem2["is_e180"]]
    rem_e180 = rem2[rem2["is_e180"]]

    # Oversample candidate pool by 1.35x before Murcko filtering so we still hit exact max_train_ik14
    target_cand = int(max_train_ik14 * 1.45)
    need_rem = max(0, target_cand - len(p1) - len(p2))
    n_e180 = min(len(rem_e180), int(need_rem * 0.65))
    n_other = min(len(rem_other), need_rem - n_e180)
    p3_e180 = rem_e180.iloc[rng.choice(len(rem_e180), size=n_e180, replace=False)] if n_e180 > 0 else rem_e180.iloc[:0]
    p3_other = rem_other.iloc[rng.choice(len(rem_other), size=n_other, replace=False)] if n_other > 0 else rem_other.iloc[:0]

    cand = pd.concat([p1, p2, p3_other, p3_e180], ignore_index=True)
    cand["priority"] = (
        cand["is_real_timstof_non_e180"].astype(np.int8) * 3
        + (cand["in_coconut"] | cand["is_cho"]).astype(np.int8) * 2
        + (~cand["is_e180"]).astype(np.int8)
    )
    print(f"[train_slice] computing Murcko scaffolds for {len(cand)} candidate IK14s...", flush=True)
    cand["scaffold"] = compute_murcko_scaffolds(cand["smiles"].tolist(), processes=processes)

    scaf_overlap_mask = (cand["scaffold"] != "") & cand["scaffold"].isin(dev04_nonempty_scaffolds)
    n_scaf_excluded = int(scaf_overlap_mask.sum())
    cand_clean = cand[~scaf_overlap_mask].copy()
    print(
        f"[train_slice] excluded {n_scaf_excluded} candidate IK14s sharing a non-empty Murcko scaffold with dev04; remaining={len(cand_clean)}",
        flush=True,
    )

    # Take up to max_train_ik14 prioritizing real timsTOF + COCONUT/CHO + balanced e180/other
    if len(cand_clean) > max_train_ik14:
        # Shuffle within each priority tier deterministically
        cand_clean["_rand"] = rng.random(len(cand_clean))
        cand_clean = cand_clean.sort_values(["priority", "_rand"], ascending=[False, True]).head(max_train_ik14).drop(columns=["_rand"])
    cand_clean = cand_clean.reset_index(drop=True)

    # Assign 5-fold IK14 + Murcko-scaffold-disjoint folds
    cand_clean["fold"] = assign_scaffold_disjoint_folds(
        cand_clean["ik14"].tolist(),
        cand_clean["scaffold"].tolist(),
        n_folds=5,
        seed=seed,
    )

    # Load mz/inten ONLY for the selected row_ids
    full_rs = pq.read_table(pack_dir / "real_spectra.parquet", columns=["mz", "inten"])
    sel_indices = cand_clean["row_id"].to_numpy(dtype=np.int64)
    sub_tbl = full_rs.take(sel_indices)
    cand_clean["mz"] = sub_tbl["mz"].to_pylist()
    cand_clean["inten"] = sub_tbl["inten"].to_pylist()

    stats = {
        "pack_banned_ik14_overlap": n_banned_overlap,
        "candidate_murcko_excluded": n_scaf_excluded,
        "selected_train_ik14": int(len(cand_clean)),
        "selected_in_coconut": int(cand_clean["in_coconut"].sum()),
        "selected_is_cho": int(cand_clean["is_cho"].sum()),
        "selected_by_source_kind": {str(k): int(v) for k, v in cand_clean["source_kind"].value_counts().items()},
        "selected_by_fold": {str(k): int(v) for k, v in cand_clean["fold"].value_counts().sort_index().items()},
        "unique_nonempty_scaffolds": int(cand_clean.loc[cand_clean["scaffold"] != "", "scaffold"].nunique()),
        "acyclic_count": int((cand_clean["scaffold"] == "").sum()),
    }
    return cand_clean, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train-ik14", type=int, default=25000)
    parser.add_argument("--processes", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = OUT / "pregate_pg03_fp_ceiling"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dev04 molecules (strictly fold 0..4, ZERO CASMI)
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    mols_df = mols_df[
        mols_df["is_dev04"]
        & mols_df["dataset"].isin(ALLOWED_DEV04_DATASETS)
        & mols_df["fold"].astype(str).isin(ALLOWED_FOLDS)
    ].reset_index(drop=True)
    assert not any("casmi" in str(d).lower() for d in mols_df["dataset"].unique())

    base_ans = pq.read_table(
        cube_dir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "smiles", "is_answer"],
    ).to_pandas()
    base_ans = base_ans[base_ans["is_answer"]].drop_duplicates(["dataset", "molecule_id"])
    dev04_mols = mols_df.merge(base_ans[["dataset", "molecule_id", "key", "smiles"]], on=["dataset", "molecule_id"], how="left")

    # Collect banned keys (ZERO CASMI) + dev04 Murcko scaffolds
    banned_keys, banned_stats = collect_banned_keys()
    assert banned_stats["casmi_files_read"] == 0
    banned_ik14 = {k[:14] for k in banned_keys}
    dev04_ik14 = {str(k)[:14] for k in dev04_mols["key"].dropna().tolist()}
    banned_ik14 |= dev04_ik14

    dev04_smiles_valid = dev04_mols["smiles"].dropna().tolist()
    dev04_scaffolds = compute_murcko_scaffolds(dev04_smiles_valid, processes=args.processes)
    dev04_nonempty_scaffolds = {s for s in dev04_scaffolds if s}
    print(
        f"[pg03_extract] dev04 mols={len(dev04_mols)}, dev04 unique non-empty Murcko scaffolds={len(dev04_nonempty_scaffolds)}",
        flush=True,
    )

    # 2. Extract dev04 embeddings (or reuse if already written)
    dev04_npz = out_dir / "dev04_embeddings.npz"
    if not dev04_npz.exists():
        dev_spec = _load_dev04_spectra(dev04_mols)
        print(f"[pg03_extract] embedding {len(dev_spec)} dev04 spectra across {len(dev04_mols)} molecules...", flush=True)
        e4_spec, fl_spec = _run_parallel_embed(
            [np.asarray(x, dtype=np.float32) for x in dev_spec["ms2_mzs"]],
            [np.asarray(x, dtype=np.float32) for x in dev_spec["ms2_normalized_intensities"]],
            dev_spec["precursor_mz"].astype(float).tolist(),
            dev_spec["adduct"].astype(str).tolist(),
            dev_spec["instrument_type"].fillna("unknown").astype(str).tolist(),
            dev_spec["collision_energy_ev"].tolist(),
            processes=args.processes,
            batch_size=args.batch_size,
            label="dev04",
        )
        # Pool per molecule using exact `formate_equal` adduct weights
        adduct_w = contrastive.resolve_adduct_weights("formate_equal")
        n_mols = len(dev04_mols)
        mol_key_to_idx = {(r.dataset, r.molecule_id): i for i, r in enumerate(dev04_mols.itertuples(index=False))}
        mol_e4 = np.zeros((n_mols, 4, 1024), dtype=np.float32)
        mol_fl = np.zeros((n_mols, 256), dtype=np.float32)
        mol_wsum = np.zeros(n_mols, dtype=np.float32)
        mol_nspec = np.zeros(n_mols, dtype=np.int32)

        for i, (ds, mid, add) in enumerate(zip(dev_spec["dataset"], dev_spec["molecule_id"], dev_spec["adduct"])):
            mi = mol_key_to_idx[(ds, mid)]
            w = float(adduct_w.get(str(add), 1.0))
            mol_e4[mi] += w * e4_spec[i].astype(np.float32)
            mol_fl[mi] += w * fl_spec[i].astype(np.float32)
            mol_wsum[mi] += w
            mol_nspec[mi] += 1

        valid_mask = mol_wsum > 0
        mol_e4[valid_mask] /= mol_wsum[valid_mask, None, None]
        mol_fl[valid_mask] /= mol_wsum[valid_mask, None]
        # L2-normalize each 1024-d ens4 embedding and each 128-d FLARE half
        for k in range(4):
            norms = np.linalg.norm(mol_e4[:, k, :], axis=-1, keepdims=True)
            mol_e4[:, k, :] /= np.maximum(norms, 1e-8)
        for sl in (slice(0, 128), slice(128, 256)):
            norms = np.linalg.norm(mol_fl[:, sl], axis=-1, keepdims=True)
            mol_fl[:, sl] /= np.maximum(norms, 1e-8)

        np.savez_compressed(
            dev04_npz,
            ens4_emb=mol_e4.astype(np.float16),
            flare_emb=mol_fl.astype(np.float16),
            datasets=dev04_mols["dataset"].to_numpy(dtype=str),
            molecule_ids=dev04_mols["molecule_id"].to_numpy(dtype=str),
            folds=dev04_mols["fold"].astype(str).to_numpy(dtype=str),
            n_spectra_used=mol_nspec,
        )
        print(f"[pg03_extract] saved {dev04_npz} ({dev04_npz.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"[pg03_extract] reusing existing {dev04_npz}", flush=True)

    # 3. Select & extract leak-free training slice
    train_npz = out_dir / "train_embeddings.npz"
    train_df, train_stats = _select_leak_free_train_slice(
        banned_ik14=banned_ik14,
        dev04_nonempty_scaffolds=dev04_nonempty_scaffolds,
        max_train_ik14=args.max_train_ik14,
        processes=args.processes,
    )

    # Hard leakage assertions
    train_ik14_set = set(train_df["ik14"].tolist())
    train_scaf_set = {s for s in train_df["scaffold"].tolist() if s}
    assert len(train_ik14_set & banned_ik14) == 0, "LEAK: banned IK14 in train!"
    assert len(train_ik14_set & dev04_ik14) == 0, "LEAK: dev04 IK14 in train!"
    assert len(train_scaf_set & dev04_nonempty_scaffolds) == 0, "LEAK: dev04 Murcko scaffold in train!"
    # Verify fold disjointness
    for f in range(5):
        f_mask = train_df["fold"].to_numpy() == f
        f_ik = set(train_df.loc[f_mask, "ik14"])
        o_ik = set(train_df.loc[~f_mask, "ik14"])
        assert len(f_ik & o_ik) == 0, f"Fold {f} IK14 leak!"
        f_sc = {s for s in train_df.loc[f_mask, "scaffold"] if s}
        o_sc = {s for s in train_df.loc[~f_mask, "scaffold"] if s}
        assert len(f_sc & o_sc) == 0, f"Fold {f} Murcko scaffold leak!"

    print(f"[pg03_extract] embedding {len(train_df)} leak-free train spectra...", flush=True)
    tr_e4, tr_fl = _run_parallel_embed(
        [np.asarray(x, dtype=np.float32) for x in train_df["mz"]],
        [np.asarray(x, dtype=np.float32) for x in train_df["inten"]],
        train_df["precursor_mz"].astype(float).tolist(),
        train_df["adduct"].astype(str).tolist(),
        ["timsTOF" if (e or t) else "unknown" for e, t in zip(train_df["is_e180"], train_df["is_real_timstof_non_e180"])],
        [[] if pd.isna(c) else [float(c)] for c in train_df["ce_ev"]],
        processes=args.processes,
        batch_size=args.batch_size,
        label="train",
    )

    np.savez_compressed(
        train_npz,
        ens4_emb=tr_e4,
        flare_emb=tr_fl,
        mol_idx=train_df["mol_idx"].to_numpy(dtype=np.int32),
        ik14=train_df["ik14"].to_numpy(dtype=str),
        scaffold=train_df["scaffold"].to_numpy(dtype=str),
        fold=train_df["fold"].to_numpy(dtype=np.int8),
        source_kind=train_df["source_kind"].to_numpy(dtype=str),
        adduct=train_df["adduct"].to_numpy(dtype=str),
        in_coconut=train_df["in_coconut"].to_numpy(dtype=bool),
        is_cho=train_df["is_cho"].to_numpy(dtype=bool),
    )
    print(f"[pg03_extract] saved {train_npz} ({train_npz.stat().st_size / 1e6:.1f} MB)", flush=True)

    manifest = {
        "schema_version": "pg03_extract_manifest/v1",
        "casmi_files_read": 0,
        "banned_stats": banned_stats,
        "anti_leakage_checks": {
            "banned_ik14_overlap": 0,
            "dev04_ik14_overlap": 0,
            "dev04_nonempty_murcko_overlap": 0,
            "oof_fold_ik14_overlap": 0,
            "oof_fold_nonempty_murcko_overlap": 0,
        },
        "encoders": {
            "ens4": list(ENS4_NAMES),
            "flare_v2": FLARE_V2_NAME,
            "strip_stereo_on_encoders": False,
            "embedding_dim": 4352,
        },
        "dev04": {
            "n_molecules": int(len(dev04_mols)),
            "file": str(dev04_npz),
            "bytes": int(dev04_npz.stat().st_size),
            "sha256": _file_sha256(dev04_npz),
        },
        "train": {
            **train_stats,
            "file": str(train_npz),
            "bytes": int(train_npz.stat().st_size),
            "sha256": _file_sha256(train_npz),
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "extract_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[pg03_extract] DONE in {manifest['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
