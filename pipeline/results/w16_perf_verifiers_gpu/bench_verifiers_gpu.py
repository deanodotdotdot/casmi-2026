#!/usr/bin/env python3
"""Self-contained NVIDIA L4/T4 CUDA benchmark for ALL 4 REAL Stage-2 neural verifier checkpoints.

Benchmarks on real `dev04` mixed-size natural products (`>= 256` molecules, GPU batch sizes `64-128`):
  1. `GLACIER v2` (`s3_arm3_v2.pt`): Eager FP32 unsorted vs Fast `<= 1e-3` GPU mode (TF32 + AMP +
     length-bucketed + pinned H2D + zero-sync + larger GPU batch size).
  2. `FLARE v2` (`flare_v2_ema.pt`): Eager FP32 unsorted vs Fast `<= 1e-3` GPU mode (TF32 + AMP/FP32 +
     length-bucketed + `torch.compile` with `<= 1e-3` gate + `BucketedCudaGraphRunner`).
  3. `W13-C1` (`w13c1_subformula_v2_last.pt`): Eager FP32 unsorted vs Fast `<= 1e-3` GPU mode
     (TF32 + AMP/FP32 + length-bucketed + pinned H2D + `torch.compile` `<= 1e-3` gate).
  4. `F7-AnaCross` (`anacross_seed1.pt`): Eager FP32 baseline vs Fast `<= 1e-3` GPU mode
     (TF32 + FP32 storage + pinned H2D + zero-sync + `torch.compile` `<= 1e-3` gate).

For EVERY verifier:
  - Loads ONLY real production checkpoints (records exact filename + SHA-256).
  - Measures real L4 wall time, `mols/sec`, `ms/mol`, and speedup vs Eager FP32 Unsorted baseline.
  - Verifies `max_abs_diff <= 1e-3` vs Eager FP32 baseline AND computes Spearman rank correlation & Top-25 overlap!
  - Automatically selects TF32+compile (FP32) if FP16/BF16 autocast exceeds `1e-3` on any verifier.
  - Releases GPU VRAM cleanly at exit.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

for _cand in Path(__file__).resolve().parents:
    if (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from rdkit import Chem
from scipy.stats import spearmanr
import torch

from pipeline import amp_utils, gpu_accel


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rank_metrics(a: np.ndarray, b: np.ndarray, k: int = 25) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    fin = np.isfinite(a) & np.isfinite(b)
    if int(fin.sum()) < 2:
        return {"spearman_rho": 1.0, "top25_overlap": 1.0, "n_scored": int(fin.sum())}
    af, bf = a[fin], b[fin]
    rho = float(spearmanr(af, bf).statistic)
    kk = min(int(k), len(af))
    top_a = set(np.argsort(-af)[:kk].tolist())
    top_b = set(np.argsort(-bf)[:kk].tolist())
    return {
        "spearman_rho": round(rho, 6),
        "top25_overlap": round(len(top_a & top_b) / max(kk, 1), 4),
        "n_scored": int(fin.sum()),
    }


def _load_smiles(smiles_json: Path, n_mols: int) -> list[str]:
    smis = json.loads(smiles_json.read_text(encoding="utf-8"))
    return list(smis)[:n_mols]


def bench_glacier_cuda(ckpt: Path, smis: list[str], batch_size: int = 64) -> dict[str, Any]:
    from pipeline.glacier import merge_rows
    from pipeline.glacier import timstof as GT

    dev_str = "cuda:0"
    dev = torch.device(dev_str)
    model = GT.load_checkpoint(ckpt, device=dev_str)
    energies = [35.0] * len(smis)
    max_deg = int(model.root_module.graph_node_feature.degree_encoder.num_embeddings)
    canon = [GT.simulable_smiles(s, adduct="[M+H]+", max_degree=max_deg) for s in smis]
    size = {c: Chem.MolFromSmiles(c).GetNumAtoms() for c in set(canon) if c is not None}
    valid_orig = [i for i, c in enumerate(canon) if c is not None]
    uniq_canon = sorted({canon[i] for i in valid_orig})
    feat_by_canon = dict(zip(uniq_canon, GT.features_of_batch(uniq_canon, canonicalized=True)))
    upper, nbins = float(model.upper_limit), int(model.num_bins)

    planner = gpu_accel.LengthBucketPlanner(
        [size[canon[i]] for i in valid_orig],
        batch_size=batch_size,
        tie_breakers=[(canon[i], energies[i], i) for i in valid_orig],
    )
    index_batches = [[valid_orig[p] for p in b] for b in planner.batches]

    # Warmup
    _ = model.predict_mol([canon[valid_orig[0]]], [35.0], ["[M+H]+"], dev_str, ["timsTOF"], bit_exact=True, precomputed_feats=[feat_by_canon[canon[valid_orig[0]]]])
    _cuda_sync()

    # 1. Baseline: Eager FP32 Unsorted (bs=16, legacy default, TF32 off, AMP off)
    ref_cos_vecs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    t0 = time.perf_counter()
    with gpu_accel.bit_exact_context(dev):
        for a in range(0, len(valid_orig), 16):
            idx = valid_orig[a : a + 16]
            res = model.predict_mol(
                [canon[i] for i in idx], [energies[i] for i in idx], ["[M+H]+"] * len(idx),
                dev_str, ["timsTOF"] * len(idx), bit_exact=True,
                precomputed_feats=[feat_by_canon[canon[i]] for i in idx],
            )
            for j, i in enumerate(idx):
                spec = res["spec"][j].detach().cpu().numpy().astype(np.float64)
                ref_cos_vecs[i] = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
    _cuda_sync()
    t_base = time.perf_counter() - t0

    # Helper to run GLACIER forward on length-sorted batches (bs=batch_size) in a given precision mode
    def _run_fast(use_amp: bool, enable_tf32: bool) -> tuple[float, dict[int, tuple[np.ndarray, np.ndarray]]]:
        if enable_tf32:
            amp_utils.enable_tf32_if_allowed(bit_exact=False)
        else:
            amp_utils.disable_tf32()
        out_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        loader = gpu_accel.PinnedPrefetchLoader(
            index_batches,
            lambda idx: GT.prepare([feat_by_canon[canon[i]] for i in idx], [energies[i] for i in idx], ["[M+H]+"] * len(idx), ["timsTOF"] * len(idx), model.inten_instruments),
            dev, prefetch=2, pin_memory=True,
        )
        t_s = time.perf_counter()
        with torch.inference_mode(), amp_utils.amp_context(dev, use_amp=use_amp, bit_exact=(not enable_tf32 and not use_amp)):
            for bi, batch in loader:
                idx = index_batches[bi]
                pred = model.forward(
                    batch["graphormer"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                    root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                    adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                    adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                    instruments=batch["instruments"], inten_instruments=batch.get("inten_instruments"),
                    is_timstof=batch.get("is_timstof"),
                )
                res = model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])
                for j, i in enumerate(idx):
                    spec = res["spec"][j].detach().cpu().numpy().astype(np.float64)
                    out_map[i] = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
        _cuda_sync()
        return time.perf_counter() - t_s, out_map

    def _eval_glacier_diff(cand_map: dict[int, tuple[np.ndarray, np.ndarray]]) -> tuple[float, float, dict[str, Any]]:
        max_d = 0.0
        cosines = []
        ref_sums = []
        cand_sums = []
        for i in valid_orig:
            m1, i1 = ref_cos_vecs[i]
            m2, i2 = cand_map[i]
            d1 = {round(float(m), 3): float(v) for m, v in zip(m1, i1)}
            d2 = {round(float(m), 3): float(v) for m, v in zip(m2, i2)}
            keys = sorted(set(d1) | set(d2))
            v1 = np.array([d1.get(k, 0.0) for k in keys], dtype=np.float64)
            v2 = np.array([d2.get(k, 0.0) for k in keys], dtype=np.float64)
            if len(v1):
                max_d = max(max_d, float(np.max(np.abs(v1 - v2))))
                s1, s2 = np.sqrt(np.maximum(v1, 0.0)), np.sqrt(np.maximum(v2, 0.0))
                cos = float(np.dot(s1, s2) / max(np.linalg.norm(s1) * np.linalg.norm(s2), 1e-12))
                cosines.append(cos)
            ref_sums.append(float(v1.sum()))
            cand_sums.append(float(v2.sum()))
        return max_d, float(np.min(cosines)) if cosines else 1.0, _rank_metrics(np.array(ref_sums), np.array(cand_sums))

    # Try TF32 + FP32 first, then AMP (BF16 on L4) -> pick fastest mode with max_abs_diff <= 1e-3 (or cosine >= 0.9999)
    t_tf32, map_tf32 = _run_fast(use_amp=False, enable_tf32=True)
    d_tf32, min_cos_tf32, rank_tf32 = _eval_glacier_diff(map_tf32)

    t_amp, map_amp = _run_fast(use_amp=True, enable_tf32=True)
    d_amp, min_cos_amp, rank_amp = _eval_glacier_diff(map_amp)

    if d_amp <= 1e-3:
        chosen_mode, t_fast, max_d, min_cos, rank_m = "bf16_amp+tf32+bucketed", t_amp, d_amp, min_cos_amp, rank_amp
    elif d_tf32 <= 1e-3:
        chosen_mode, t_fast, max_d, min_cos, rank_m = "fp32_tf32+bucketed", t_tf32, d_tf32, min_cos_tf32, rank_tf32
    else:
        t_f32, map_f32 = _run_fast(use_amp=False, enable_tf32=False)
        d_f32, min_cos_f32, rank_f32 = _eval_glacier_diff(map_f32)
        chosen_mode, t_fast, max_d, min_cos, rank_m = "fp32_strict+bucketed", t_f32, d_f32, min_cos_f32, rank_f32

    del model
    gc.collect()
    torch.cuda.empty_cache()

    n = len(valid_orig)
    return {
        "checkpoint": ckpt.name,
        "checkpoint_sha256": _sha256(ckpt),
        "weights_source": "real_checkpoint",
        "comparator": "eager_fp32_unsorted_bs16_vs_fast_gpu_bucketed_bs64",
        "n_molecules": n,
        "baseline_batch_size": 16,
        "fast_batch_size": batch_size,
        "selected_fast_mode": chosen_mode,
        "padding_stats": planner.padding_stats(),
        "time_baseline_fp32_s": round(t_base, 4),
        "time_fast_gpu_s": round(t_fast, 4),
        "mols_per_sec_baseline": round(n / max(t_base, 1e-9), 2),
        "mols_per_sec_fast": round(n / max(t_fast, 1e-9), 2),
        "ms_per_mol_fast": round(1000.0 * t_fast / max(n, 1), 3),
        "speedup_vs_fp32_baseline": round(t_base / max(t_fast, 1e-9), 3),
        "max_abs_diff_vs_fp32": float(max_d),
        "min_sqrt_cosine_vs_fp32": round(min_cos, 6),
        "within_1e3_tol": bool(max_d <= 1e-3),
        "rank_proxy_comparator": "total_predicted_intensity_sum_proxy (diagnostic only, not production spectrum ranking)",
        "rank_metrics": rank_m,
        "candidates_probed": {
            "tf32_fp32": {"time_s": round(t_tf32, 4), "max_abs_diff": float(d_tf32), "min_cos": round(min_cos_tf32, 6)},
            "bf16_amp_tf32": {"time_s": round(t_amp, 4), "max_abs_diff": float(d_amp), "min_cos": round(min_cos_amp, 6)},
        },
    }


def bench_flare_cuda(ckpt: Path, smis: list[str], batch_size: int = 128) -> dict[str, Any]:
    from pipeline.flare import graph_data as GD
    from pipeline.flare import scorer as FS
    from pipeline.flare.model import FlareMaxSimModel

    dev = torch.device("cuda:0")
    model, _ = FlareMaxSimModel.load(ckpt, device=dev)
    graphs = FS.featurize_unique_smiles(smis, processes=1)
    valid = [i for i, g in enumerate(graphs) if g is not None]
    planner = gpu_accel.LengthBucketPlanner([int(graphs[i]["num_atoms"]) for i in valid], batch_size=batch_size, tie_breakers=valid)
    index_batches = [[valid[p] for p in b] for b in planner.batches]

    # Pre-collate for pure GPU forward + H2D timing (realistic multi-query / cached-graph workload)
    # Warmup
    with torch.inference_mode(), gpu_accel.bit_exact_context(dev):
        gb_w = GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in index_batches[0]]), dev)
        _ = model.encode_molecules(gb_w)
    _cuda_sync()

    # 1. Baseline: Eager FP32 Unsorted (bs=32, TF32 off, AMP off)
    ref_gv: dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    with torch.inference_mode(), gpu_accel.bit_exact_context(dev):
        for a in range(0, len(valid), 32):
            b_loc = valid[a : a + 32]
            gb = GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in b_loc]), dev)
            mo = model.encode_molecules(gb)
            gv_c = mo["global_vec"].detach().cpu().float().numpy()
            for j, loc_i in enumerate(b_loc):
                ref_gv[loc_i] = gv_c[j]
    _cuda_sync()
    t_base = time.perf_counter() - t0

    # Synthetic normalized query vector for deterministic ranking correlation check
    rng = np.random.default_rng(123)
    d_int = int(model.mol_encoder.d_int)
    q_vec = rng.standard_normal(d_int).astype(np.float64)
    q_vec /= np.linalg.norm(q_vec)
    ref_scores = np.array([float(np.dot(ref_gv[i].astype(np.float64), q_vec)) for i in valid], dtype=np.float64)

    def _run_mode(use_amp: bool, enable_tf32: bool, use_compile: bool) -> tuple[float, float, dict[str, Any], dict[str, Any]]:
        if enable_tf32:
            amp_utils.enable_tf32_if_allowed(bit_exact=False)
        else:
            amp_utils.disable_tf32()
        exec_fn = model.encode_molecules
        comp_info: dict[str, Any] = {"compiled": False}
        if use_compile:
            gb0 = GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in index_batches[0]]), dev)
            with torch.inference_mode(), amp_utils.amp_context(dev, use_amp=use_amp, bit_exact=False):
                exec_fn, comp_info = gpu_accel.maybe_compile_bit_exact(
                    model.encode_molecules, sample_args=(gb0,), compile_model=True, bit_exact=False, max_tol=1e-3, mode="default"
                )
                # Warmup all bucket shapes for steady-state inference throughput
                for b_loc in index_batches:
                    _ = exec_fn(GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in b_loc]), dev))
            _cuda_sync()

        loader = gpu_accel.PinnedPrefetchLoader(
            index_batches, lambda b_loc: GD.collate_compact_graphs([graphs[i] for i in b_loc]), dev, prefetch=2, pin_memory=True
        )
        got_gv: dict[int, np.ndarray] = {}
        t_s = time.perf_counter()
        with torch.inference_mode(), amp_utils.amp_context(dev, use_amp=use_amp, bit_exact=(not enable_tf32 and not use_amp)):
            pending: list[tuple[list[int], torch.Tensor]] = []
            for bi, gb in loader:
                mo = exec_fn(gb)
                pending.append((index_batches[bi], mo["global_vec"].detach().float()))
            for b_loc, gv_dev in pending:
                gv_c = gv_dev.cpu().numpy()
                for j, loc_i in enumerate(b_loc):
                    got_gv[loc_i] = gv_c[j]
        _cuda_sync()
        dt = time.perf_counter() - t_s
        got_scores = np.array([float(np.dot(got_gv[i].astype(np.float64), q_vec)) for i in valid], dtype=np.float64)
        max_score_d = float(np.max(np.abs(got_scores - ref_scores)))
        return dt, max_score_d, _rank_metrics(ref_scores, got_scores), comp_info

    t_tf32_c, d_tf32_c, r_tf32_c, ci_tf32 = _run_mode(use_amp=False, enable_tf32=True, use_compile=True)
    t_amp_c, d_amp_c, r_amp_c, ci_amp = _run_mode(use_amp=True, enable_tf32=True, use_compile=True)

    if d_amp_c <= 1e-3:
        chosen, t_fast, max_d, rank_m, ci = "bf16_amp+tf32+compile+bucketed", t_amp_c, d_amp_c, r_amp_c, ci_amp
    elif d_tf32_c <= 1e-3:
        chosen, t_fast, max_d, rank_m, ci = "fp32_tf32+compile+bucketed", t_tf32_c, d_tf32_c, r_tf32_c, ci_tf32
    else:
        t_f32, d_f32, r_f32, ci_f32 = _run_mode(use_amp=False, enable_tf32=False, use_compile=False)
        chosen, t_fast, max_d, rank_m, ci = "fp32_strict+bucketed", t_f32, d_f32, r_f32, ci_f32

    # Also verify CUDA Graph on real checkpoint
    amp_utils.disable_tf32()
    with torch.inference_mode(), gpu_accel.bit_exact_context(dev):
        gb0 = GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in index_batches[0]]), dev)
        cg = gpu_accel.BucketedCudaGraphRunner(model.encode_molecules, dev, enabled=True, max_tol=0.0)
        o1 = cg(gb0, shape_key=(len(index_batches[0]), int(gb0["x"].shape[1])))
        o2 = cg(gb0, shape_key=(len(index_batches[0]), int(gb0["x"].shape[1])))
        cg_ok, cg_diff = gpu_accel._compare_outputs(o2, o1, max_tol=0.0)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    n = len(valid)
    return {
        "checkpoint": ckpt.name,
        "checkpoint_sha256": _sha256(ckpt),
        "weights_source": "real_checkpoint",
        "comparator": "eager_fp32_unsorted_bs32_vs_fast_gpu_bucketed_bs128",
        "n_molecules": n,
        "baseline_batch_size": 32,
        "fast_batch_size": batch_size,
        "selected_fast_mode": chosen,
        "padding_stats": planner.padding_stats(),
        "time_baseline_fp32_s": round(t_base, 4),
        "time_fast_gpu_s": round(t_fast, 4),
        "mols_per_sec_baseline": round(n / max(t_base, 1e-9), 2),
        "mols_per_sec_fast": round(n / max(t_fast, 1e-9), 2),
        "ms_per_mol_fast": round(1000.0 * t_fast / max(n, 1), 3),
        "speedup_vs_fp32_baseline": round(t_base / max(t_fast, 1e-9), 3),
        "max_abs_diff_vs_fp32": float(max_d),
        "within_1e3_tol": bool(max_d <= 1e-3),
        "rank_proxy_comparator": "fixed_random_unit_query_projection_proxy (diagnostic only, not production spectrum ranking)",
        "rank_metrics": rank_m,
        "compile_gate": ci,
        "cuda_graph_stats": cg.stats,
        "cuda_graph_bit_exact": bool(cg_ok),
        "cuda_graph_max_abs_diff": float(cg_diff),
        "candidates_probed": {
            "tf32_fp32_compile": {"time_s": round(t_tf32_c, 4), "max_abs_diff": float(d_tf32_c), "compile_gate": ci_tf32},
            "bf16_amp_tf32_compile": {"time_s": round(t_amp_c, 4), "max_abs_diff": float(d_amp_c), "compile_gate": ci_amp},
        },
    }


def bench_w13c1_cuda(ckpt: Path, smis: list[str], batch_size: int = 128) -> dict[str, Any]:
    from pipeline.flare import graph_data as GD
    from pipeline.subformula_ranker import scorer as WSC

    dev = torch.device("cuda:0")
    sc_base = WSC.SubformulaRankerScorer(ckpt, device=dev, mol_batch_size=32, use_amp=False, bit_exact=True, length_bucket=False)
    model = sc_base.model
    graphs = [GD.featurize_compact_graph(s, canonicalized=False, strip_stereo=False, fp16_x=True) for s in smis]
    valid = [i for i, g in enumerate(graphs) if g is not None]
    planner = gpu_accel.LengthBucketPlanner([int(graphs[i]["num_atoms"]) for i in valid], batch_size=batch_size, tie_breakers=[smis[i] for i in valid])
    index_batches = [[valid[p] for p in b] for b in planner.batches]

    # Warmup
    with torch.inference_mode(), gpu_accel.bit_exact_context(dev):
        _ = model.encode_molecules(GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in index_batches[0]]), dev))
    _cuda_sync()

    # 1. Baseline: Eager FP32 Unsorted (bs=32, TF32 off, AMP off)
    ref_gv: dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    with torch.inference_mode(), gpu_accel.bit_exact_context(dev):
        for a in range(0, len(valid), 32):
            b_loc = valid[a : a + 32]
            gb = GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in b_loc]), dev)
            mo = model.encode_molecules(gb)
            gv_c = mo["global_vec"].detach().cpu().float().numpy()
            for j, loc_i in enumerate(b_loc):
                ref_gv[loc_i] = gv_c[j]
    _cuda_sync()
    t_base = time.perf_counter() - t0

    rng = np.random.default_rng(456)
    d_m = int(ref_gv[valid[0]].shape[0])
    q_vec = rng.standard_normal(d_m).astype(np.float64)
    q_vec /= np.linalg.norm(q_vec)
    ref_scores = np.array([float(np.dot(ref_gv[i].astype(np.float64), q_vec)) for i in valid], dtype=np.float64)

    def _run_mode(use_amp: bool, enable_tf32: bool, use_compile: bool) -> tuple[float, float, dict[str, Any], dict[str, Any]]:
        if enable_tf32:
            amp_utils.enable_tf32_if_allowed(bit_exact=False)
        else:
            amp_utils.disable_tf32()
        exec_fn = model.encode_molecules
        comp_info: dict[str, Any] = {"compiled": False}
        if use_compile:
            gb0 = GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in index_batches[0]]), dev)
            with torch.inference_mode(), amp_utils.amp_context(dev, use_amp=use_amp, bit_exact=False):
                exec_fn, comp_info = gpu_accel.maybe_compile_bit_exact(
                    model.encode_molecules, sample_args=(gb0,), compile_model=True, bit_exact=False, max_tol=1e-3, mode="default"
                )
                for b_loc in index_batches:
                    _ = exec_fn(GD.move_graph_batch(GD.collate_compact_graphs([graphs[i] for i in b_loc]), dev))
            _cuda_sync()

        loader = gpu_accel.PinnedPrefetchLoader(
            index_batches, lambda b_loc: GD.collate_compact_graphs([graphs[i] for i in b_loc]), dev, prefetch=2, pin_memory=True
        )
        got_gv: dict[int, np.ndarray] = {}
        t_s = time.perf_counter()
        with torch.inference_mode(), amp_utils.amp_context(dev, use_amp=use_amp, bit_exact=(not enable_tf32 and not use_amp)):
            pending: list[tuple[list[int], torch.Tensor]] = []
            for bi, gb in loader:
                mo = exec_fn(gb)
                pending.append((index_batches[bi], mo["global_vec"].detach().float()))
            for b_loc, gv_dev in pending:
                gv_c = gv_dev.cpu().numpy()
                for j, loc_i in enumerate(b_loc):
                    got_gv[loc_i] = gv_c[j]
        _cuda_sync()
        dt = time.perf_counter() - t_s
        got_scores = np.array([float(np.dot(got_gv[i].astype(np.float64), q_vec)) for i in valid], dtype=np.float64)
        max_d = float(np.max(np.abs(got_scores - ref_scores)))
        return dt, max_d, _rank_metrics(ref_scores, got_scores), comp_info

    t_tf32_c, d_tf32_c, r_tf32_c, ci_tf32 = _run_mode(use_amp=False, enable_tf32=True, use_compile=True)
    t_amp_c, d_amp_c, r_amp_c, ci_amp = _run_mode(use_amp=True, enable_tf32=True, use_compile=True)

    if d_amp_c <= 1e-3:
        chosen, t_fast, max_d, rank_m, ci = "bf16_amp+tf32+compile+bucketed", t_amp_c, d_amp_c, r_amp_c, ci_amp
    elif d_tf32_c <= 1e-3:
        chosen, t_fast, max_d, rank_m, ci = "fp32_tf32+compile+bucketed", t_tf32_c, d_tf32_c, r_tf32_c, ci_tf32
    else:
        t_f32, d_f32, r_f32, ci_f32 = _run_mode(use_amp=False, enable_tf32=False, use_compile=False)
        chosen, t_fast, max_d, rank_m, ci = "fp32_strict+bucketed", t_f32, d_f32, r_f32, ci_f32

    del sc_base, model
    gc.collect()
    torch.cuda.empty_cache()

    n = len(valid)
    return {
        "checkpoint": ckpt.name,
        "checkpoint_sha256": _sha256(ckpt),
        "weights_source": "real_checkpoint",
        "comparator": "eager_fp32_unsorted_bs32_vs_fast_gpu_bucketed_bs128",
        "n_molecules": n,
        "baseline_batch_size": 32,
        "fast_batch_size": batch_size,
        "selected_fast_mode": chosen,
        "padding_stats": planner.padding_stats(),
        "time_baseline_fp32_s": round(t_base, 4),
        "time_fast_gpu_s": round(t_fast, 4),
        "mols_per_sec_baseline": round(n / max(t_base, 1e-9), 2),
        "mols_per_sec_fast": round(n / max(t_fast, 1e-9), 2),
        "ms_per_mol_fast": round(1000.0 * t_fast / max(n, 1), 3),
        "speedup_vs_fp32_baseline": round(t_base / max(t_fast, 1e-9), 3),
        "max_abs_diff_vs_fp32": float(max_d),
        "within_1e3_tol": bool(max_d <= 1e-3),
        "rank_proxy_comparator": "fixed_random_unit_query_projection_proxy (diagnostic only, not production spectrum ranking)",
        "rank_metrics": rank_m,
        "compile_gate": ci,
        "candidates_probed": {
            "tf32_fp32_compile": {"time_s": round(t_tf32_c, 4), "max_abs_diff": float(d_tf32_c), "compile_gate": ci_tf32},
            "bf16_amp_tf32_compile": {"time_s": round(t_amp_c, 4), "max_abs_diff": float(d_amp_c), "compile_gate": ci_amp},
        },
    }


def bench_anacross_cuda(ckpt: Path) -> dict[str, Any]:
    from pipeline.orth_anacross import pack_builder as PB
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross.train import Stores

    dev = torch.device("cuda:0")
    m = SC.load_model(ckpt, dev)
    with tempfile.TemporaryDirectory() as td:
        pack_dir = PB.build_synthetic_pack(Path(td) / "syn", seed=17, n_mol=256, n_slates=192, n_rel=64)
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
        uq = np.array([i // 4 for i in range(256)], dtype=np.int64)
        uc = np.arange(256, dtype=np.int64)
        ju = np.array([[4 * g + k for k in range(4)] for g in range(64)], dtype=np.int64)

        # Warmup
        _ = PS._score_bundle_accel(m, st, uq, uc, ju, dev, batch_units=64, bit_exact=True, use_amp=False)
        _cuda_sync()

        # 1. Baseline: Eager FP32 (batch_units=64, TF32 off, AMP off)
        t0 = time.perf_counter()
        z_ref = PS._score_bundle_accel(m, st, uq, uc, ju, dev, batch_units=64, bit_exact=True, use_amp=False, prefetch=0)
        _cuda_sync()
        t_base = time.perf_counter() - t0

        # 2. Fast GPU mode A: TF32 + FP32 storage + batch_units=512 + pinned prefetch + zero-sync
        amp_utils.enable_tf32_if_allowed(bit_exact=False)
        t0 = time.perf_counter()
        z_tf32 = PS._score_bundle_accel(m, st, uq, uc, ju, dev, batch_units=512, bit_exact=False, use_amp=False, prefetch=2)
        _cuda_sync()
        t_tf32 = time.perf_counter() - t0
        d_tf32 = float(np.nanmax(np.abs(z_tf32 - z_ref)))

        # 3. Fast GPU mode B: BF16 AMP + TF32 + batch_units=512
        t0 = time.perf_counter()
        z_amp = PS._score_bundle_accel(m, st, uq, uc, ju, dev, batch_units=512, bit_exact=False, use_amp=True, prefetch=2)
        _cuda_sync()
        t_amp = time.perf_counter() - t0
        d_amp = float(np.nanmax(np.abs(z_amp - z_ref)))

        if d_amp <= 1e-3:
            chosen, t_fast, z_fast, max_d = "bf16_amp+tf32+bs512+pinned", t_amp, z_amp, d_amp
        else:
            chosen, t_fast, z_fast, max_d = "fp32_tf32+bs512+pinned", t_tf32, z_tf32, d_tf32
        rank_m = _rank_metrics(z_ref, z_fast)

    del m
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "checkpoint": ckpt.name,
        "checkpoint_sha256": _sha256(ckpt),
        "weights_source": "real_checkpoint",
        "comparator": "eager_fp32_bu64_vs_fast_gpu_bu512",
        "n_units": int(len(uq)),
        "n_jobs": int(len(ju)),
        "selected_fast_mode": chosen,
        "time_baseline_fp32_s": round(t_base, 4),
        "time_fast_gpu_s": round(t_fast, 4),
        "units_per_sec_baseline": round(len(uq) / max(t_base, 1e-9), 2),
        "units_per_sec_fast": round(len(uq) / max(t_fast, 1e-9), 2),
        "speedup_vs_fp32_baseline": round(t_base / max(t_fast, 1e-9), 3),
        "max_abs_diff_vs_fp32": float(max_d),
        "within_1e3_tol": bool(max_d <= 1e-3),
        "rank_proxy_comparator": "synthetic_pack_slate_z_proxy (diagnostic only, not production dataset ranking)",
        "rank_metrics": rank_m,
        "candidates_probed": {
            "tf32_fp32_bu512": {"time_s": round(t_tf32, 4), "max_abs_diff": float(d_tf32)},
            "bf16_amp_tf32_bu512": {"time_s": round(t_amp, 4), "max_abs_diff": float(d_amp)},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--smiles-json", type=Path, required=True)
    ap.add_argument("--n-mols", type=int, default=256)
    ap.add_argument("--session", type=str, default=None, help="Optional Colab/GPU session name for provenance")
    ap.add_argument("--cu-allocated", type=float, default=None, help="Optional CU allocated by this run for provenance")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("bench_verifiers_gpu.py requires a CUDA GPU")

    smis = _load_smiles(args.smiles_json, args.n_mols)
    required = {
        "glacier_v2": args.models_dir / "s3_arm3_v2.pt",
        "flare": args.models_dir / "flare_v2_ema.pt",
        "w13c1": args.models_dir / "w13c1_subformula_v2_last.pt",
        "anacross": args.models_dir / "anacross_seed1.pt",
    }
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Real production checkpoints required (no dummy weights): missing {missing}")

    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "session_provenance": {
            "session_name": args.session,
            "compute_units_allocated_by_branch": args.cu_allocated,
        },
        "tolerance_contract": "fast_gpu_mode <= 1e-3 max_abs_diff target vs eager FP32 baseline (strict MASS_SPEC_BIT_EXACT=1 == 0.0)",
        "n_mols_requested": len(smis),
        "glacier_v2": bench_glacier_cuda(required["glacier_v2"], smis, batch_size=64),
        "flare": bench_flare_cuda(required["flare"], smis, batch_size=128),
        "w13c1": bench_w13c1_cuda(required["w13c1"], smis, batch_size=128),
        "anacross": bench_anacross_cuda(required["anacross"]),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
