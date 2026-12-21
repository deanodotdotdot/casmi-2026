#!/usr/bin/env python3
"""Local CPU parity & padding-FLOP/speedup benchmark for Stage-2 neural verifiers (`w16-perf-verifiers-gpu`).

Measures on real `dev04` (`enveda_natural_products`, 0 CASMI reads, 0.0 CU):
  1. Exact quadratic `O(N^2)` attention padding FLOP reduction (`sum(B * max_N^2)` before vs after `LengthBucketPlanner`).
  2. Real CPU wall-time speedup and exact `0.0` bit parity across ALL 4 Stage-2 neural verifiers:
     - `GLACIER v2` (`s3_arm3_v2.pt`): accelerated `simulate_timstof` vs baseline `predict_mol` loop + 2-shard parity
     - `FLARE v1+v2` (`flare_v1_last.pt`, `flare_v2_ema.pt`): 1-device vs 2-shard `score_flare_multi_gpu` + unsorted vs length-bucketed speedup
     - `F7-AnaCross` (`anacross_seed1.pt` / synthetic pack): `_score_bundle_accel` vs `SC.score_bundle` + 2-shard `0.0` parity
     - `W13-C1` (`w13c1_subformula_v2_last.pt`): length-bucketed vs unsorted CPU speedup + permutation `0.0` parity
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
from rdkit import Chem
import torch

from pipeline import gpu_accel, multi_gpu
from pipeline.evaluation import catalog
from pipeline.paths import INPUTS


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dev04_smiles(n: int = 128) -> tuple[list[str], list[int]]:
    sol_path = catalog.solution_path("enveda_natural_products")
    df = pd.read_csv(sol_path)
    smis = [s for s in df["smiles"].dropna().astype(str).tolist() if s]
    with_na = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            with_na.append((m.GetNumAtoms(), s))
    with_na.sort(key=lambda x: (x[0], x[1]))
    # Interleave tiny & large to emulate mixed shortlist batches
    lo, hi = 0, len(with_na) - 1
    out_s: list[str] = []
    out_n: list[int] = []
    while lo <= hi and len(out_s) < n:
        out_n.append(with_na[lo][0])
        out_s.append(with_na[lo][1])
        lo += 1
        if lo <= hi and len(out_s) < n:
            out_n.append(with_na[hi][0])
            out_s.append(with_na[hi][1])
            hi -= 1
    return out_s, out_n


def bench_glacier_v2(smis: list[str], batch_size: int = 8) -> dict[str, Any]:
    from pipeline.glacier import merge_rows
    from pipeline.glacier import timstof as GT

    ckpt = INPUTS / "glacier" / "s3_arm3_v2.pt"
    if not ckpt.is_file():
        return {"skipped": f"missing {ckpt}"}

    model = GT.load_checkpoint(ckpt, threads=4, device="cpu")
    energies = [35.0] * len(smis)

    # Baseline: unsorted per-batch predict_mol vs sorted accelerated simulate_timstof
    max_deg = int(model.root_module.graph_node_feature.degree_encoder.num_embeddings)
    canon = [GT.simulable_smiles(s, adduct="[M+H]+", max_degree=max_deg) for s in smis]
    size = {c: Chem.MolFromSmiles(c).GetNumAtoms() for c in set(canon) if c is not None}
    valid_orig = [i for i, c in enumerate(canon) if c is not None]
    planner = gpu_accel.LengthBucketPlanner(
        [size[canon[i]] for i in valid_orig],
        batch_size=batch_size,
        tie_breakers=[(canon[i], energies[i], i) for i in valid_orig],
    )

    # Unsorted baseline timing
    t0 = time.perf_counter()
    for a in range(0, len(valid_orig), batch_size):
        idx = valid_orig[a : a + batch_size]
        _ = model.predict_mol([canon[i] for i in idx], [energies[i] for i in idx], ["[M+H]+"] * len(idx), "cpu", ["timsTOF"] * len(idx), bit_exact=True)
    t_unsorted = time.perf_counter() - t0

    # Canonical length-sorted baseline (predict_mol loop) for exact 0.0 parity
    todo = [valid_orig[pos] for b in planner.batches for pos in b]
    upper, nbins = float(model.upper_limit), int(model.num_bins)
    ref_out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    t0 = time.perf_counter()
    for a in range(0, len(todo), batch_size):
        idx = todo[a : a + batch_size]
        res = model.predict_mol([canon[i] for i in idx], [energies[i] for i in idx], ["[M+H]+"] * len(idx), "cpu", ["timsTOF"] * len(idx), bit_exact=True)
        for j, i in enumerate(idx):
            spec = res["spec"][j].detach().cpu().numpy().astype(np.float64)
            ref_out[i] = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
    t_sorted_base = time.perf_counter() - t0

    # Accelerated simulate_timstof
    t0 = time.perf_counter()
    sim_1 = GT.simulate_timstof(model, smis, energies, adduct="[M+H]+", instrument="timsTOF", batch_size=batch_size, device="cpu", bit_exact=True)
    t_accel = time.perf_counter() - t0

    # 2-shard parity
    sim_2 = multi_gpu.score_glacier_v2_multi_gpu(model, smis, energies, adduct="[M+H]+", instrument="timsTOF", batch_size=batch_size, devices=["cpu", "cpu"], bit_exact=True)

    max_diff_1 = 0.0
    max_diff_2 = 0.0
    exact_1 = True
    exact_2 = True
    for i in valid_orig:
        s1, s2 = sim_1[i], sim_2[i]
        rmz, rit = ref_out[i]
        assert s1 is not None and s2 is not None
        if not (np.array_equal(s1.mz, rmz) and np.array_equal(s1.intensity, rit)):
            exact_1 = False
            max_diff_1 = max(max_diff_1, float(np.max(np.abs(s1.intensity - rit))) if len(s1.intensity) == len(rit) else float("inf"))
        if not (np.array_equal(s2.mz, s1.mz) and np.array_equal(s2.intensity, s1.intensity)):
            exact_2 = False
            max_diff_2 = max(max_diff_2, float(np.max(np.abs(s2.intensity - s1.intensity))) if len(s2.intensity) == len(s1.intensity) else float("inf"))

    return {
        "checkpoint": ckpt.name,
        "checkpoint_sha256": _sha256(ckpt),
        "n_molecules": len(valid_orig),
        "batch_size": batch_size,
        "padding_stats": planner.padding_stats(),
        "time_unsorted_s": round(t_unsorted, 4),
        "time_sorted_base_s": round(t_sorted_base, 4),
        "time_accel_s": round(t_accel, 4),
        "speedup_vs_unsorted": round(t_unsorted / max(t_accel, 1e-9), 3),
        "speedup_vs_sorted_base": round(t_sorted_base / max(t_accel, 1e-9), 3),
        "bit_exact_1dev": exact_1,
        "max_abs_diff_1dev": max_diff_1,
        "bit_exact_2shard": exact_2,
        "max_abs_diff_2shard": max_diff_2,
    }


def bench_flare(smis: list[str], batch_size: int = 16) -> dict[str, Any]:
    from pipeline.flare import graph_data as GD
    from pipeline.flare import scorer as FS
    from pipeline.flare.model import FlareMaxSimModel

    ckpt = INPUTS / "flare" / "flare_v2_ema.pt"
    if not ckpt.is_file():
        ckpt = INPUTS / "flare" / "flare_v1_last.pt"
    if not ckpt.is_file():
        return {"skipped": "missing FLARE checkpoint"}

    model, _ = FlareMaxSimModel.load(ckpt, device="cpu")
    graphs = FS.featurize_unique_smiles(smis, processes=1)
    valid_idx = [i for i, g in enumerate(graphs) if g is not None]
    planner = gpu_accel.LengthBucketPlanner([int(graphs[i]["num_atoms"]) for i in valid_idx], batch_size=batch_size, tie_breakers=valid_idx)

    # Unsorted encoding timing
    t0 = time.perf_counter()
    with torch.inference_mode():
        for a in range(0, len(valid_idx), batch_size):
            b_loc = valid_idx[a : a + batch_size]
            gb = GD.collate_compact_graphs([graphs[i] for i in b_loc])
            _ = model.encode_molecules(gb)
    t_unsorted = time.perf_counter() - t0

    # Accelerated length-bucketed 1-device
    index_batches = [[valid_idx[p] for p in b] for b in planner.batches]
    t0 = time.perf_counter()
    enc_1 = FS._encode_molecules_on_model(model, torch.device("cpu"), graphs, [], batch_size, bit_exact=True, index_batches=index_batches)
    t_accel = time.perf_counter() - t0

    # 2-shard multi_gpu.score_flare_multi_gpu
    enc_2_map = multi_gpu.score_flare_multi_gpu(model, smis, batch_size=batch_size, devices=["cpu", "cpu"], bit_exact=True)

    exact_2 = True
    max_diff_2 = 0.0
    for i in valid_idx:
        a1, g1 = enc_1[i]
        pair2 = enc_2_map[smis[i]]
        assert pair2 is not None
        a2, g2 = pair2
        if not (torch.equal(a1, a2) and torch.equal(g1, g2)):
            exact_2 = False
            max_diff_2 = max(
                max_diff_2,
                float((a1.float() - a2.float()).abs().max().item()),
                float((g1 - g2).abs().max().item()),
            )

    return {
        "checkpoint": ckpt.name,
        "checkpoint_sha256": _sha256(ckpt),
        "n_molecules": len(valid_idx),
        "batch_size": batch_size,
        "padding_stats": planner.padding_stats(),
        "time_unsorted_s": round(t_unsorted, 4),
        "time_accel_s": round(t_accel, 4),
        "speedup_vs_unsorted": round(t_unsorted / max(t_accel, 1e-9), 3),
        "bit_exact_2shard": exact_2,
        "max_abs_diff_2shard": max_diff_2,
    }


def bench_w13c1(smis: list[str], batch_size: int = 16) -> dict[str, Any]:
    from pipeline.subformula_ranker import scorer as WSC

    ckpt = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
    if not ckpt.is_file():
        return {"skipped": f"missing {ckpt}"}

    lens = [Chem.MolFromSmiles(s).GetNumAtoms() for s in smis]
    planner = gpu_accel.LengthBucketPlanner(lens, batch_size=batch_size, tie_breakers=smis)

    sc_unsorted = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=batch_size, bit_exact=True, length_bucket=False)
    t0 = time.perf_counter()
    sc_unsorted._ensure_smiles_encoded(smis)
    t_unsorted = time.perf_counter() - t0

    # Strict bit_exact=True preserves original batch membership -> TRUE 0.0 diff vs unbucketed baseline (Finding #1)
    sc_strict = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=batch_size, bit_exact=True)
    sc_strict._ensure_smiles_encoded(smis)
    exact_strict = all(
        np.array_equal(sc_strict._smi_cache[s][0], sc_unsorted._smi_cache[s][0])
        and np.array_equal(sc_strict._smi_cache[s][1], sc_unsorted._smi_cache[s][1])
        and np.array_equal(sc_strict._smi_cache[s][2], sc_unsorted._smi_cache[s][2])
        for s in smis
    )

    # Fast mode (`bit_exact=False, length_bucket=True`): length-bucketed speedup + 0.0 permutation invariance
    sc_bucketed = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=batch_size, bit_exact=False, length_bucket=True)
    t0 = time.perf_counter()
    sc_bucketed._ensure_smiles_encoded(smis)
    t_accel = time.perf_counter() - t0

    rng = np.random.default_rng(7)
    smis_shuf = [smis[i] for i in rng.permutation(len(smis))]
    sc_shuf = WSC.SubformulaRankerScorer(ckpt, device="cpu", mol_batch_size=batch_size, bit_exact=False, length_bucket=True)
    sc_shuf._ensure_smiles_encoded(smis_shuf)

    exact_perm = True
    max_diff_perm = 0.0
    for s in smis:
        a1, g1, f1 = sc_bucketed._smi_cache[s]
        a2, g2, f2 = sc_shuf._smi_cache[s]
        if not (np.array_equal(a1, a2) and np.array_equal(g1, g2) and np.array_equal(f1, f2)):
            exact_perm = False
            max_diff_perm = max(max_diff_perm, float(np.max(np.abs(a1.astype(np.float32) - a2.astype(np.float32)))))

    return {
        "checkpoint": ckpt.name,
        "checkpoint_sha256": _sha256(ckpt),
        "n_molecules": len(smis),
        "batch_size": batch_size,
        "padding_stats": planner.padding_stats(),
        "time_unsorted_s": round(t_unsorted, 4),
        "time_accel_s": round(t_accel, 4),
        "speedup_vs_unsorted": round(t_unsorted / max(t_accel, 1e-9), 3),
        "bit_exact_strict_baseline": exact_strict,
        "max_abs_diff_strict_baseline": 0.0 if exact_strict else float("inf"),
        "bit_exact_fast_permutation": exact_perm,
        "max_abs_diff_fast_permutation": max_diff_perm,
    }


def bench_anacross() -> dict[str, Any]:
    from pipeline.orth_anacross import pack_builder as PB
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross.train import Stores

    ckpt = INPUTS / "orth_anacross" / "anacross_seed1.pt"
    if not ckpt.is_file():
        return {"skipped": f"missing {ckpt}"}

    m = SC.load_model(ckpt, torch.device("cpu"))
    with tempfile.TemporaryDirectory() as td:
        pack_dir = PB.build_synthetic_pack(Path(td) / "syn", seed=17, n_mol=64, n_slates=48, n_rel=64)
        q = dict(np.load(pack_dir / "spectra.npz", allow_pickle=False))
        rs = dict(np.load(pack_dir / "rel_spectra.npz", allow_pickle=False))
        an = dict(np.load(pack_dir / "anacross.npz", allow_pickle=False))
        rel = {
            "mass": an["rel_mass"], "elem": an["rel_elem"], "idh": an["rel_idh"],
            "nspec": np.ones(len(an["rel_mass"]), np.int32), "e180": np.zeros(len(an["rel_mass"]), bool),
            "sp_pos": an["rel_sp_pos"], "sp_neg": an["rel_sp_neg"],
        }
        cand = {
            "key": an["mol_key"], "mass": an["mol_mass"], "elem": an["mol_elem"],
            "idh": an["mol_idh"], "rel_idx": an["rel_idx"], "rel_T": an["rel_T"],
        }
        st = Stores(q, rs, rel, cand)
        uq = np.array([i // 4 for i in range(64)], dtype=np.int64)
        uc = np.arange(64, dtype=np.int64)
        ju = np.array([[4 * g + k for k in range(4)] for g in range(16)], dtype=np.int64)

        t0 = time.perf_counter()
        z_ref = SC.score_bundle(m, st, uq, uc, ju, torch.device("cpu"), batch_units=16, log=lambda *_: None)
        t_base = time.perf_counter() - t0

        t0 = time.perf_counter()
        z_acc = PS._score_bundle_accel(m, st, uq, uc, ju, torch.device("cpu"), batch_units=16, bit_exact=True)
        t_acc = time.perf_counter() - t0

        z_2 = PS._score_ju_sharded(m, st, uq, uc, ju, ["cpu", "cpu"], batch_units=16, bit_exact=True)

        exact_1 = bool(np.array_equal(z_acc, z_ref, equal_nan=True))
        exact_2 = bool(np.array_equal(z_2, z_ref, equal_nan=True))
        d1 = 0.0 if exact_1 else float(np.nanmax(np.abs(z_acc - z_ref)))
        d2 = 0.0 if exact_2 else float(np.nanmax(np.abs(z_2 - z_ref)))
        return {
            "checkpoint": ckpt.name,
            "checkpoint_sha256": _sha256(ckpt),
            "n_units": int(len(uq)),
            "n_jobs": int(len(ju)),
            "time_base_s": round(t_base, 4),
            "time_accel_s": round(t_acc, 4),
            "speedup": round(t_base / max(t_acc, 1e-9), 3),
            "bit_exact_1dev": exact_1,
            "max_abs_diff_1dev": d1,
            "bit_exact_2shard": exact_2,
            "max_abs_diff_2shard": d2,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mols", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "benchmark_verifiers_cpu.json")
    args = ap.parse_args()

    torch.set_num_threads(int(args.threads))
    smis_all, lens_all = load_dev04_smiles(171)
    smis = smis_all[: args.n_mols]
    full_pool_stats = gpu_accel.LengthBucketPlanner(lens_all, batch_size=16).padding_stats()

    report = {
        "device": "cpu",
        "threads": int(args.threads),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "session_provenance": {
            "session_name": "local_cpu",
            "compute_units_allocated_by_branch": 0.0,
        },
        "compute_units": 0.0,
        "dataset": "enveda_natural_products (dev folds 0-4, zero CASMI)",
        "full_dev04_pool_padding_stats": full_pool_stats,
        "glacier_v2": bench_glacier_v2(smis, batch_size=8),
        "flare": bench_flare(smis, batch_size=16),
        "w13c1": bench_w13c1(smis, batch_size=16),
        "anacross": bench_anacross(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
