"""FLARE Bidirectional Peak-to-Atom MaxSim Trainer & A100 Throughput Benchmark.

Supports:
  - `--benchmark`: 5-minute A100 throughput & VRAM benchmark across batch sizes (e.g. 256, 384),
    normal vs exact-formula curriculum steps, GPU utilization, 100-step loss decrease, and 1 validation pass!
  - Full clean training with differential LRs (DreaMS backbone, Graphormer backbone, new MaxSim heads),
    frozen-backbone head alignment warm-up, cosine decay, exact-formula constitutional isomer hard-negative
    curriculum with LR restart, per-epoch Combined + MaxSim-only + P2A-only + A2P-only + Global-only
    validation MRR@25 logging, atomic best.pt/last.pt saving, and zero-leakage run records!
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipeline.flare.data import (  # noqa: E402
    FlareTrainingData,
    MoleculeSampler,
    ParallelGraphFeaturizer,
    SubsetSampler,
    featurize_smiles_parallel,
    interleave,
    move_spec_batch,
    pin_spec_batch,
)
from pipeline.flare.graph_data import collate_compact_graphs, move_graph_batch  # noqa: E402
from pipeline.flare.model import FlareMaxSimModel  # noqa: E402

SIMULATED_SEED_OFFSET = 7919


@dataclass
class TrainConfig:
    run_name: str = "flare_v1"
    ranker_init: str = ""
    glacier_init: str = ""
    glacier_source: str = "inten_root_module"
    library: str = ""
    pool_a: str = ""
    library_keys: str = ""
    banned_keys: str = ""
    simulated_manifest: str = ""
    simulated_molecules: str = ""
    simulated_adduct_weights: str = "pos_mh:50,neg_mh:35,neg_formate:15"
    exact_formula_negatives: str = ""
    train_molecule_formulas: str = ""
    out_dir: str = ""

    d_int: int = 128
    init_alpha: float = 0.5
    init_gamma: float = 0.10
    max_gamma: float = 0.30
    init_scale: float = 20.0
    aux_maxsim_weight: float = 0.20

    epochs: int = 12
    batch_size: int = 256
    synthetic_cap: float = 0.30
    simulated_cap: float = 0.6666667
    batch_mode: str = "mixed"
    condition_dropout: float = 0.10
    energy_dropout: float = 0.50
    intensity_transform: str = "linear"

    # Hard-negative curriculum (exact-formula constitutional isomers)
    hard_negatives: bool = True
    k_negatives: int = 2
    max_neg_per_batch: int = 384
    exact_pubchem_share: float = 0.50
    negative_library_share: float = 0.50
    curriculum_final_share: float = 0.35
    curriculum_lr_restart: float = 0.35
    curriculum_warmup_steps: int = 150

    # Differential LRs + head warmup
    lr_dreams: float = 3e-5
    lr_graphormer: float = 5e-5
    lr_heads: float = 5e-4
    weight_decay: float = 0.01
    head_warmup_steps: int = 300
    backbone_warmup_steps: int = 300
    grad_clip: float = 1.0
    mixed_precision: bool = True

    # Validation & system
    n_val_molecules: int = 3000
    val_eval_rest_cap: int = 500
    val_eval_syn_cap: int = 150
    n_train_molecules: int | None = None
    n_simulated_molecules: int | None = None
    max_steps_per_epoch: int | None = None
    workers: int = 8
    worker_cache_size: int = 75000
    prefetch_depth: int = 8
    use_tf32: bool = True
    compile_dreams: bool = True
    compile_graphormer: bool = False
    seed: int = 0
    device: str = "auto"
    log_every: int = 25
    max_wall_seconds: float = 0.0  # optional soft wall-clock cap (stops cleanly at epoch end)


def make_log(path: Path | None):
    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(line + "\n")

    return log


def cosine_decay(step: int, total: int, warmup: int = 0) -> float:
    if warmup and step < warmup:
        return (step + 1) / warmup
    if total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def lr_schedule_mult(
    step: int,
    total_steps: int,
    head_warmup: int,
    backbone_warmup: int,
    curriculum_start: int | None,
    curriculum_restart: float,
    curriculum_warmup: int,
) -> tuple[float, float]:
    """Return `(backbone_mult, head_mult)` at `step`."""
    if step < head_warmup:
        h_mult = (step + 1) / max(1, head_warmup)
        return 0.0, h_mult

    if curriculum_start is not None and step >= curriculum_start:
        s = step - curriculum_start
        if curriculum_warmup and s < curriculum_warmup:
            m = curriculum_restart * (s + 1) / curriculum_warmup
        else:
            m = curriculum_restart * cosine_decay(s - curriculum_warmup, max(1, total_steps - curriculum_start - curriculum_warmup))
        return m, m

    s_post = step - head_warmup
    t_post = max(1, total_steps - head_warmup)
    base = cosine_decay(s_post, t_post, warmup=0)
    b_warm = min(1.0, (s_post + 1) / max(1, backbone_warmup)) if backbone_warmup > 0 else 1.0
    return base * b_warm, base


def epoch_batches(sampler: MoleculeSampler, sim_sampler: SubsetSampler | None, offset: int):
    if sim_sampler is None:
        for mols, rows in sampler.epoch():
            yield mols, rows, False
        return
    real, sim = sampler.epoch(), sim_sampler.epoch()
    for kind in interleave(sampler.batches_per_epoch(), sim_sampler.batches_per_epoch()):
        got = next(sim if kind else real, None)
        if got is not None:
            yield (got[0] + offset if kind else got[0]), got[1], bool(kind)


@torch.no_grad()
def validate(
    model: FlareMaxSimModel,
    data: FlareTrainingData,
    val_cand_graphs: list[dict[str, Any]],
    rng: np.random.Generator,
    device: torch.device,
    spec_batch_size: int = 256,
    mol_batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate Combined, MaxSim-only, P2A-only, A2P-only, and Global-only MRR@25 on held-out val windows."""
    model.eval()
    mols = data.val_eval_mols
    if len(mols) == 0:
        return {"n": 0, "combined": {"rest": {"mrr@25": 0.0}}}

    rows = np.array([data.rows[int(m)][rng.integers(len(data.rows[int(m)]))] for m in mols], dtype=np.int64)

    # 1. Encode all validation query spectra
    spec_outputs: list[dict[str, torch.Tensor]] = []
    with model.autocast(device):
        for i in range(0, len(rows), spec_batch_size):
            sb = move_spec_batch(data.store.batch(rows[i : i + spec_batch_size]), device)
            so = model.encode_spectra(sb)
            spec_outputs.append({k: v.cpu() for k, v in so.items()})

    # Pad peak dimension across chunks to uniform max_p
    max_p = max(so["peak_tokens"].shape[1] for so in spec_outputs)
    d = spec_outputs[0]["peak_tokens"].shape[2]
    n_q = len(rows)
    all_p = torch.zeros((n_q, max_p, d), dtype=torch.float32)
    all_pm = torch.zeros((n_q, max_p), dtype=torch.bool)
    all_pw = torch.zeros((n_q, max_p), dtype=torch.float32)
    all_pg = torch.zeros((n_q, d), dtype=torch.float32)
    cur = 0
    for so in spec_outputs:
        b, np_c, _ = so["peak_tokens"].shape
        all_p[cur : cur + b, :np_c] = so["peak_tokens"]
        all_pm[cur : cur + b, :np_c] = so["peak_mask"]
        all_pw[cur : cur + b, :np_c] = so["peak_weights"]
        all_pg[cur : cur + b] = so["global_vec"]
        cur += b

    # 2. Encode all unique validation candidate molecules (sorted by heavy atoms for minimal padding!)
    n_c = len(val_cand_graphs)
    order_c = sorted(range(n_c), key=lambda i: int(val_cand_graphs[i]["num_atoms"]))
    cand_atom_tok: list[torch.Tensor | None] = [None] * n_c
    cand_glob = torch.zeros((n_c, d), dtype=torch.float32)
    with model.autocast(device):
        for i in range(0, n_c, mol_batch_size):
            idxs = order_c[i : i + mol_batch_size]
            gb = move_graph_batch(collate_compact_graphs([val_cand_graphs[j] for j in idxs]), device)
            mo = model.encode_molecules(gb)
            at_cpu = mo["atom_tokens"].cpu().to(torch.float16)  # compact fp16 in RAM while scoring
            gv_cpu = mo["global_vec"].cpu()
            for k_i, cid in enumerate(idxs):
                na = int(val_cand_graphs[cid]["num_atoms"])
                cand_atom_tok[cid] = at_cpu[k_i, :na]
                cand_glob[cid] = gv_cpu[k_i]

    # 3. Score every validation molecule's window on GPU in fast batches!
    alpha = float(model.scorer.alpha.detach().item())
    gamma = float(model.scorer.gamma.detach().item())
    modes = ("combined", "maxsim", "p2a", "a2p", "global")
    rr_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}
    h1_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}
    h25_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}

    for j in range(n_q):
        cids, is_self = data.val_windows[j]
        if not cids or not any(is_self):
            continue
        k_w = len(cids)
        max_na = max(int(val_cand_graphs[c]["num_atoms"]) for c in cids)
        a_tok = torch.zeros((k_w, max_na, d), dtype=torch.float32)
        a_msk = torch.zeros((k_w, max_na), dtype=torch.bool)
        for ci, c in enumerate(cids):
            t = cand_atom_tok[c]
            assert t is not None
            na = t.shape[0]
            a_tok[ci, :na] = t.float()
            a_msk[ci, :na] = True
        a_glb = cand_glob[cids]

        # Move small 1-vs-K window to GPU/device and score
        pm_j = all_pm[j]
        np_j = int(pm_j.sum().item())
        np_sl = max(1, np_j)
        p_j = all_p[j : j + 1, :np_sl].to(device)
        pm_j_t = all_pm[j : j + 1, :np_sl].to(device)
        pw_j_t = all_pw[j : j + 1, :np_sl].to(device)
        pg_j_t = all_pg[j : j + 1].to(device)
        res = model.scorer.score_all_pairs(
            p_j, pm_j_t, pw_j_t, pg_j_t,
            a_tok.to(device), a_msk.to(device), a_glb.to(device),
            chunk_m=256,
        )
        self_arr = np.asarray(is_self, dtype=bool)
        for mode, key in (("combined", "score"), ("maxsim", "maxsim"), ("p2a", "p2a"), ("a2p", "a2p"), ("global", "global")):
            sc = res[key][0].detach().cpu().numpy()
            ord_s = np.argsort(-sc, kind="stable")
            rk = int(np.flatnonzero(self_arr[ord_s])[0]) + 1
            if rk <= 25:
                rr_map[mode][j] = 1.0 / rk
                h25_map[mode][j] = 1.0
            if rk == 1:
                h1_map[mode][j] = 1.0

    syn = data.synthetic[mols]
    out: dict[str, Any] = {
        "n": int(n_q),
        "n_rest": int((~syn).sum()),
        "n_enveda180": int(syn.sum()),
        "scalars": {"alpha": round(alpha, 4), "gamma": round(gamma, 4), "scale": round(float(model.scorer.scale.item()), 3)},
    }
    for mode in modes:
        def _summ(mask: np.ndarray) -> dict[str, Any]:
            n = int(mask.sum())
            return {
                "n": n,
                "mrr@25": round(float(rr_map[mode][mask].mean()), 4) if n else 0.0,
                "hit@1": round(float(h1_map[mode][mask].mean()), 4) if n else 0.0,
                "hit@25": round(float(h25_map[mode][mask].mean()), 4) if n else 0.0,
            }

        out[mode] = {
            "overall": _summ(np.ones(n_q, dtype=bool)),
            "rest": _summ(~syn),
            "enveda180": _summ(syn),
        }
    return out


def gpu_stats() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "n/a"


def build_model_and_opt(cfg: TrainConfig, device: torch.device, log) -> tuple[FlareMaxSimModel, torch.optim.Optimizer, dict]:
    if cfg.ranker_init and cfg.glacier_init:
        model, init_info = FlareMaxSimModel.from_pretrained(
            cfg.ranker_init,
            cfg.glacier_init,
            d_int=cfg.d_int,
            init_alpha=cfg.init_alpha,
            init_gamma=cfg.init_gamma,
            max_gamma=cfg.max_gamma,
            init_scale=cfg.init_scale,
            mixed_precision=cfg.mixed_precision,
            glacier_source=cfg.glacier_source,
        )
    else:
        model = FlareMaxSimModel.build(
            d_int=cfg.d_int,
            init_alpha=cfg.init_alpha,
            init_gamma=cfg.init_gamma,
            max_gamma=cfg.max_gamma,
            init_scale=cfg.init_scale,
            mixed_precision=cfg.mixed_precision,
        )
        init_info = {"scratch": True}
    model.to(device)
    is_cuda = device.type == "cuda"
    model.configure_fast_path(
        sparse_front_end=True,
        ff_fourier_bf16=is_cuda,
        use_sdpa=True,
        compile_dreams=bool(cfg.compile_dreams and is_cuda),
        compile_graphormer=bool(cfg.compile_graphormer and is_cuda),
    )

    # Ensure all intended params have requires_grad=True when creating optimizer groups
    model.spec_encoder.set_backbone_trainable(True)
    model.mol_encoder.set_backbone_trainable(True)

    groups = [
        {"params": model.spec_encoder.pretrained_parameters(), "lr": cfg.lr_dreams, "name": "dreams"},
        {"params": model.mol_encoder.pretrained_parameters(), "lr": cfg.lr_graphormer, "name": "graphormer"},
        {
            "params": (
                model.spec_encoder.head_parameters()
                + model.mol_encoder.head_parameters()
                + list(model.scorer.parameters())
            ),
            "lr": cfg.lr_heads,
            "name": "heads",
        },
    ]
    log(
        "param groups: "
        + ", ".join(f"{g['name']}={g['lr']:g} ({sum(p.numel() for p in g['params']):,})" for g in groups)
    )
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, fused=is_cuda)
    return model, opt, init_info


def run_benchmark(cfg: TrainConfig, batch_sizes: list[int], bench_steps: int = 100) -> dict[str, Any]:
    """Run a 5-minute A100 throughput, VRAM, GPU%, loss-drop, and validation benchmark."""
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = make_log(out_dir / "bench.log")
    device = torch.device("cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.use_tf32)
    log(f"=== FLARE Throughput Benchmark on {device} ({gpu_stats()}) ===")

    data = FlareTrainingData(
        library_path=Path(cfg.library),
        pool_a_path=Path(cfg.pool_a),
        library_keys_path=Path(cfg.library_keys) if cfg.library_keys else None,
        banned_keys_path=Path(cfg.banned_keys),
        simulated_manifest=Path(cfg.simulated_manifest) if cfg.simulated_manifest else None,
        simulated_molecules_path=Path(cfg.simulated_molecules) if cfg.simulated_molecules else None,
        simulated_adduct_weights=cfg.simulated_adduct_weights,
        exact_formula_negatives=Path(cfg.exact_formula_negatives) if cfg.exact_formula_negatives else None,
        train_molecule_formulas=Path(cfg.train_molecule_formulas) if cfg.train_molecule_formulas else None,
        n_val_molecules=cfg.n_val_molecules,
        val_eval_rest_cap=cfg.val_eval_rest_cap,
        val_eval_syn_cap=cfg.val_eval_syn_cap,
        n_train_molecules=cfg.n_train_molecules,
        n_simulated_molecules=cfg.n_simulated_molecules,
        intensity_transform=cfg.intensity_transform,
        processes=max(cfg.workers, 8),
        log=log,
    )

    t_vg = time.time()
    val_cand_graphs = [g for g in featurize_smiles_parallel(data.val_cand_smiles, processes=max(cfg.workers, 8), canonicalized=True, log=log) if g is not None]
    log(f"validation candidate graphs built: {len(val_cand_graphs):,} in {time.time() - t_vg:.1f} s")

    featurizer = ParallelGraphFeaturizer(workers=cfg.workers, cache_size_per_worker=cfg.worker_cache_size)
    featurizer.start()
    results: dict[str, Any] = {"gpu": gpu_stats(), "leakage_audit": data.leakage_audit, "arms": {}}
    try:
        for bs in batch_sizes:
            for mode_name, with_neg, max_neg in (
                (f"B{bs}_normal", False, 0),
                (f"B{bs}_curr_neg384", True, 384),
            ):
                log(f"\n--- Benchmarking {mode_name} (B={bs}, neg={with_neg}, max_neg={max_neg}) ---")
                torch.manual_seed(cfg.seed)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                model, opt, _ = build_model_and_opt(cfg, device, log)
                model.train()
                rng = np.random.default_rng(cfg.seed)
                rng_sim = np.random.default_rng(cfg.seed + SIMULATED_SEED_OFFSET)
                n_lib = data.n_library_train
                sampler = MoleculeSampler(data.rows[:n_lib], bs, rng, data.masses[:n_lib], data.synthetic[:n_lib], cfg.synthetic_cap, cfg.batch_mode)
                sim_sampler = None
                if data.n_train > n_lib:
                    n_sim_ep = int(np.floor(cfg.simulated_cap / (1.0 - cfg.simulated_cap) * sampler.n_epoch))
                    sim_sampler = SubsetSampler(
                        data.rows[n_lib : data.n_train], bs, rng_sim, data.masses[n_lib : data.n_train], n_sim_ep, cfg.batch_mode,
                        row_sampling=data.sim_row_sampling,
                    )

                n_warmup = 15
                n_total = bench_steps if mode_name == f"B{batch_sizes[0]}_normal" else 40
                raw_iter = epoch_batches(sampler, sim_sampler, n_lib)
                pending: collections.deque = collections.deque()

                def _enqueue_one() -> bool:
                    item = next(raw_iter, None)
                    if item is None:
                        return False
                    mols, rows, is_sim = item
                    step_rng = rng_sim if is_sim else rng
                    sb = data.store.batch(rows, cfg.condition_dropout, step_rng, cfg.energy_dropout)
                    pos_smis = [data.smiles[int(m)] for m in mols]
                    neg_smis: list[str] = []
                    if with_neg and data.exact_sampler is not None:
                        ex14 = {data.molecules[int(m)][:14] for m in mols}
                        ex14 |= {data.exact_sampler.mol_ik14[int(m)] for m in mols if data.exact_sampler.mol_ik14[int(m)]}
                        neg_smis = data.exact_sampler.sample_smiles(
                            mols, cfg.k_negatives, cfg.exact_pubchem_share,
                            0.0 if is_sim else cfg.negative_library_share,
                            step_rng, ex14, max_total_neg=max_neg,
                        )
                    fut = featurizer.submit(pos_smis, pos_canonicalized=True, neg_smiles=neg_smis)
                    pending.append((sb, fut, len(neg_smis)))
                    return True

                for _ in range(min(cfg.prefetch_depth, n_total)):
                    if not _enqueue_one():
                        break

                losses = []
                wait_times = []
                t_timed_start = None
                n_neg_tot = 0
                ok = True
                err_msg = ""
                try:
                    for step_i in range(n_total):
                        if not pending:
                            break
                        sb_cpu, fut, n_neg_s = pending.popleft()
                        if step_i + cfg.prefetch_depth < n_total:
                            _enqueue_one()
                        t_w0 = time.monotonic()
                        pos_gb_cpu, neg_gb_cpu = featurizer.resolve(fut, pin_memory=(device.type == "cuda"))
                        wait_times.append(time.monotonic() - t_w0)
                        if device.type == "cuda":
                            sb_cpu = pin_spec_batch(sb_cpu)
                        if step_i == n_warmup:
                            if device.type == "cuda":
                                torch.cuda.synchronize()
                            t_timed_start = time.monotonic()
                        sb = move_spec_batch(sb_cpu, device, non_blocking=(device.type == "cuda"))
                        pos_gb = move_graph_batch(pos_gb_cpu, device, non_blocking=(device.type == "cuda"))
                        neg_gb = move_graph_batch(neg_gb_cpu, device, non_blocking=(device.type == "cuda")) if neg_gb_cpu is not None else None
                        n_neg_tot += n_neg_s
                        with model.autocast(device):
                            so = model.encode_spectra(sb)
                            mo = model.encode_molecules(pos_gb)
                            nmo = model.encode_molecules(neg_gb) if neg_gb is not None else None
                        loss, _ = model.contrastive_loss(so, mo, nmo, aux_maxsim_weight=cfg.aux_maxsim_weight)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                        opt.step()
                        losses.append(float(loss.detach().item()))
                        if (step_i + 1) in (1, 15, 40, 60, 100):
                            log(f"  [{mode_name}] step {step_i + 1}/{n_total}: loss={losses[-1]:.4f}, wait={wait_times[-1]*1000:.1f}ms, gpu=({gpu_stats()})")
                except Exception as e:
                    ok = False
                    err_msg = f"{type(e).__name__}: {e}"
                    log(f"  [{mode_name}] FAILED: {err_msg}")

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_timed = (time.monotonic() - t_timed_start) if t_timed_start is not None else 0.0
                timed_steps = max(1, len(losses) - n_warmup)
                s_per_step = t_timed / timed_steps if ok and t_timed > 0 else None
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0

                val_res = None
                t_val = 0.0
                if ok and mode_name == f"B{batch_sizes[0]}_normal":
                    t_v0 = time.monotonic()
                    val_res = validate(model, data, val_cand_graphs, np.random.default_rng(cfg.seed + 999), device)
                    t_val = time.monotonic() - t_v0
                    log(
                        f"  [{mode_name}] 100-step val ({t_val:.1f}s): rest combined={val_res['combined']['rest']['mrr@25']:.4f}, "
                        f"maxsim={val_res['maxsim']['rest']['mrr@25']:.4f}, global={val_res['global']['rest']['mrr@25']:.4f}, "
                        f"scalars={val_res['scalars']}"
                    )

                steps_per_ep = sampler.batches_per_epoch() + (sim_sampler.batches_per_epoch() if sim_sampler else 0)
                results["arms"][mode_name] = {
                    "ok": ok,
                    "error": err_msg,
                    "batch_size": bs,
                    "with_neg": with_neg,
                    "steps_per_epoch": int(steps_per_ep),
                    "s_per_step": round(s_per_step, 4) if s_per_step else None,
                    "samples_per_s": round(bs / s_per_step, 1) if s_per_step else None,
                    "peak_vram_gb": round(peak_gb, 2),
                    "mean_wait_ms": round(float(np.mean(wait_times[n_warmup:])) * 1000, 1) if len(wait_times) > n_warmup else None,
                    "loss_first5": round(float(np.mean(losses[:5])), 4) if losses else None,
                    "loss_last10": round(float(np.mean(losses[-10:])), 4) if losses else None,
                    "val_s": round(t_val, 1),
                    "val": val_res,
                }
                log(f"  [{mode_name}] summary: s/step={s_per_step}, peak_vram={peak_gb:.2f} GB, steps/ep={steps_per_ep}")
                del model, opt
    finally:
        featurizer.close()

    (out_dir / "bench_results.json").write_text(json.dumps(results, indent=2) + "\n")
    log(f"Saved benchmark results -> {out_dir / 'bench_results.json'}")
    return results


def train(cfg: TrainConfig) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = make_log(out_dir / "train.log")
    t_run0 = time.monotonic()

    device = torch.device("cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.use_tf32)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    log(f"=== FLARE Training: {cfg.run_name} on {device} ({gpu_stats()}) ===")
    log(f"config: epochs={cfg.epochs}, B={cfg.batch_size}, d_int={cfg.d_int}, sim_cap={cfg.simulated_cap:.3f}, "
        f"hard_neg={cfg.hard_negatives} (k={cfg.k_negatives}, max_neg={cfg.max_neg_per_batch}, share={cfg.curriculum_final_share}), "
        f"lrs=({cfg.lr_dreams:g}/{cfg.lr_graphormer:g}/{cfg.lr_heads:g}), aux_ms={cfg.aux_maxsim_weight}")

    data = FlareTrainingData(
        library_path=Path(cfg.library),
        pool_a_path=Path(cfg.pool_a),
        library_keys_path=Path(cfg.library_keys) if cfg.library_keys else None,
        banned_keys_path=Path(cfg.banned_keys),
        simulated_manifest=Path(cfg.simulated_manifest) if cfg.simulated_manifest else None,
        simulated_molecules_path=Path(cfg.simulated_molecules) if cfg.simulated_molecules else None,
        simulated_adduct_weights=cfg.simulated_adduct_weights,
        exact_formula_negatives=Path(cfg.exact_formula_negatives) if cfg.exact_formula_negatives else None,
        train_molecule_formulas=Path(cfg.train_molecule_formulas) if cfg.train_molecule_formulas else None,
        n_val_molecules=cfg.n_val_molecules,
        val_eval_rest_cap=cfg.val_eval_rest_cap,
        val_eval_syn_cap=cfg.val_eval_syn_cap,
        n_train_molecules=cfg.n_train_molecules,
        n_simulated_molecules=cfg.n_simulated_molecules,
        intensity_transform=cfg.intensity_transform,
        processes=max(cfg.workers, 8),
        log=log,
    )

    t_vg = time.time()
    val_cand_graphs = [
        g for g in featurize_smiles_parallel(data.val_cand_smiles, processes=max(cfg.workers, 8), canonicalized=True, log=log)
        if g is not None
    ]
    log(f"precomputed {len(val_cand_graphs):,} validation candidate graphs in {time.time() - t_vg:.1f} s")

    model, opt, init_info = build_model_and_opt(cfg, device, log)

    n_lib = data.n_library_train
    sampler = MoleculeSampler(
        data.rows[:n_lib], cfg.batch_size, rng, data.masses[:n_lib], data.synthetic[:n_lib], cfg.synthetic_cap, cfg.batch_mode
    )
    sim_sampler, rng_sim = None, None
    if data.n_train > n_lib:
        rng_sim = np.random.default_rng(cfg.seed + SIMULATED_SEED_OFFSET)
        n_sim_epoch = int(np.floor(cfg.simulated_cap / (1.0 - cfg.simulated_cap) * sampler.n_epoch))
        sim_sampler = SubsetSampler(
            data.rows[n_lib : data.n_train],
            cfg.batch_size,
            rng_sim,
            data.masses[n_lib : data.n_train],
            n_sim_epoch,
            cfg.batch_mode,
            row_sampling=data.sim_row_sampling,
        )
        log(
            f"epoch: {sampler.n_epoch:,} real ({sampler.batches_per_epoch()} batches) + "
            f"{sim_sampler.n_epoch:,} sim ({sim_sampler.batches_per_epoch()} batches)"
        )
    else:
        log(f"epoch: {sampler.n_epoch:,} real ({sampler.batches_per_epoch()} batches)")

    steps_per_epoch = min(
        sampler.batches_per_epoch() + (sim_sampler.batches_per_epoch() if sim_sampler else 0),
        cfg.max_steps_per_epoch or 10**9,
    )
    total_steps = steps_per_epoch * cfg.epochs
    curr_start = int(round(total_steps * (1.0 - cfg.curriculum_final_share))) if (cfg.hard_negatives and data.exact_sampler is not None) else None
    head_warmup = min(cfg.head_warmup_steps, max(1, steps_per_epoch // 2)) if cfg.head_warmup_steps > 0 else 0
    log(
        f"schedule: {steps_per_epoch} steps/epoch x {cfg.epochs} = {total_steps} total steps; "
        f"head_warmup={head_warmup}, backbone_warmup={cfg.backbone_warmup_steps}, curriculum_start={curr_start}"
    )

    record: dict[str, Any] = {
        "run": cfg.run_name,
        "config": asdict(cfg),
        "init": init_info,
        "leakage_audit": data.leakage_audit,
        "runtime_leakage": 0,
        "hardware": {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu": gpu_stats(),
            "cpu_count": os.cpu_count(),
        },
        "schedule": {
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "head_warmup_steps": head_warmup,
            "curriculum_start_step": curr_start,
        },
        "epochs": [],
        "best": None,
    }

    featurizer = ParallelGraphFeaturizer(workers=cfg.workers, cache_size_per_worker=cfg.worker_cache_size)
    featurizer.start()

    step = 0
    best_mrr = -1.0
    best_epoch = -1
    selection_open = curr_start is None
    backbones_unfrozen = head_warmup == 0
    if not backbones_unfrozen:
        model.spec_encoder.set_backbone_trainable(False)
        model.mol_encoder.set_backbone_trainable(False)
        log(f"head warmup active for first {head_warmup} steps (backbones frozen)")

    try:
        for epoch in range(cfg.epochs):
            t_ep = time.monotonic()
            model.train()
            if not backbones_unfrozen:
                model.spec_encoder.backbone.eval()
                model.mol_encoder.graphormer.eval()

            raw_iter = epoch_batches(sampler, sim_sampler, n_lib)
            pending: collections.deque = collections.deque()
            submitted = 0

            def _enqueue() -> bool:
                nonlocal submitted
                if submitted >= steps_per_epoch:
                    return False
                item = next(raw_iter, None)
                if item is None:
                    return False
                mols, rows, is_sim = item
                st_idx = step + submitted
                step_rng = rng_sim if is_sim else rng
                sb = data.store.batch(rows, cfg.condition_dropout, step_rng, cfg.energy_dropout)
                pos_smis = [data.smiles[int(m)] for m in mols]
                neg_smis: list[str] = []
                active_curr = curr_start is not None and st_idx >= curr_start and data.exact_sampler is not None
                if active_curr:
                    ex14 = {data.molecules[int(m)][:14] for m in mols}
                    ex14 |= {data.exact_sampler.mol_ik14[int(m)] for m in mols if data.exact_sampler.mol_ik14[int(m)]}
                    neg_smis = data.exact_sampler.sample_smiles(
                        mols,
                        cfg.k_negatives,
                        cfg.exact_pubchem_share,
                        0.0 if is_sim else cfg.negative_library_share,
                        step_rng,
                        ex14,
                        max_total_neg=cfg.max_neg_per_batch,
                    )
                fut = featurizer.submit(pos_smis, pos_canonicalized=True, neg_smiles=neg_smis)
                pending.append((is_sim, active_curr, sb, fut, len(neg_smis)))
                submitted += 1
                return True

            for _ in range(min(cfg.prefetch_depth, steps_per_epoch)):
                if not _enqueue():
                    break

            losses_main: list[float] = []
            losses_ms: list[float] = []
            losses_sim: list[float] = []
            n_neg_epoch = 0
            b_idx = 0

            while pending:
                is_sim, active_curr, sb_cpu, fut, n_neg_s = pending.popleft()
                _enqueue()

                if not backbones_unfrozen and step >= head_warmup:
                    backbones_unfrozen = True
                    model.spec_encoder.set_backbone_trainable(True)
                    model.mol_encoder.set_backbone_trainable(True)
                    model.train()
                    log(f"step {step}: head warmup complete -> unfroze DreaMS + Graphormer backbones!")

                b_mult, h_mult = lr_schedule_mult(
                    step, total_steps, head_warmup, cfg.backbone_warmup_steps,
                    curr_start, cfg.curriculum_lr_restart, cfg.curriculum_warmup_steps,
                )
                for g in opt.param_groups:
                    if g["name"] == "dreams":
                        g["lr"] = cfg.lr_dreams * b_mult
                    elif g["name"] == "graphormer":
                        g["lr"] = cfg.lr_graphormer * b_mult
                    else:
                        g["lr"] = cfg.lr_heads * h_mult

                pos_gb_cpu, neg_gb_cpu = featurizer.resolve(fut, pin_memory=(device.type == "cuda"))
                if device.type == "cuda":
                    sb_cpu = pin_spec_batch(sb_cpu)
                sb = move_spec_batch(sb_cpu, device, non_blocking=(device.type == "cuda"))
                pos_gb = move_graph_batch(pos_gb_cpu, device, non_blocking=(device.type == "cuda"))
                neg_gb = move_graph_batch(neg_gb_cpu, device, non_blocking=(device.type == "cuda")) if neg_gb_cpu is not None else None
                n_neg_epoch += n_neg_s

                with model.autocast(device):
                    so = model.encode_spectra(sb)
                    mo = model.encode_molecules(pos_gb)
                    nmo = model.encode_molecules(neg_gb) if neg_gb is not None else None

                loss, linfo = model.contrastive_loss(so, mo, nmo, aux_maxsim_weight=cfg.aux_maxsim_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in opt.param_groups for p in g["params"] if p.grad is not None],
                        cfg.grad_clip,
                    )
                opt.step()

                losses_main.append(linfo["loss_main"])
                losses_ms.append(linfo["loss_maxsim"])
                if is_sim:
                    losses_sim.append(linfo["loss_main"])
                step += 1
                b_idx += 1

                if cfg.log_every and (b_idx % cfg.log_every == 0 or b_idx == steps_per_epoch):
                    sc = model.scorer.scalar_values()
                    log(
                        f"ep {epoch + 1}/{cfg.epochs} step {b_idx}/{steps_per_epoch} (tot {step}/{total_steps}) "
                        f"loss={np.mean(losses_main[-cfg.log_every:]):.4f} ms_loss={np.mean(losses_ms[-cfg.log_every:]):.4f} "
                        f"lr_b={b_mult:.3f} lr_h={h_mult:.3f} a={sc['alpha']:.3f} g={sc['gamma']:.3f} s={sc['scale']:.1f} "
                        f"{'CURR ' if active_curr else ''}({(time.monotonic() - t_ep) / b_idx:.3f} s/step)"
                    )

            train_s = time.monotonic() - t_ep
            t_val = time.monotonic()
            val = validate(model, data, val_cand_graphs, np.random.default_rng(cfg.seed + 1000 + epoch), device)
            val_s = time.monotonic() - t_val

            rest_comb = val["combined"]["rest"]["mrr@25"]
            rest_ms = val["maxsim"]["rest"]["mrr@25"]
            rest_p2a = val["p2a"]["rest"]["mrr@25"]
            rest_a2p = val["a2p"]["rest"]["mrr@25"]
            rest_glb = val["global"]["rest"]["mrr@25"]
            sc = model.scorer.scalar_values()

            if not selection_open and curr_start is not None and step > curr_start:
                selection_open = True
                best_mrr = -1.0
                best_epoch = -1
                log(f"curriculum active -> resetting best.pt selection from epoch {epoch + 1} onward")

            entry = {
                "epoch": epoch + 1,
                "steps": step,
                "loss_main": round(float(np.mean(losses_main)), 4) if losses_main else None,
                "loss_maxsim": round(float(np.mean(losses_ms)), 4) if losses_ms else None,
                "loss_sim": round(float(np.mean(losses_sim)), 4) if losses_sim else None,
                "negatives_used": int(n_neg_epoch),
                "scalars": sc,
                "train_s": round(train_s, 1),
                "val_s": round(val_s, 1),
                "val": val,
            }
            record["epochs"].append(entry)
            log(
                f"EPOCH {epoch + 1}/{cfg.epochs}: loss={entry['loss_main']:.4f} | "
                f"VAL rest MRR@25: combined={rest_comb:.4f}, maxsim={rest_ms:.4f} (p2a={rest_p2a:.4f}, a2p={rest_a2p:.4f}), "
                f"global={rest_glb:.4f} | alpha={sc['alpha']:.3f} gamma={sc['gamma']:.3f} scale={sc['scale']:.1f} | "
                f"{train_s:.0f}s train, {val_s:.0f}s val"
            )

            model.save(out_dir / "last.pt", asdict(cfg), {"epoch": epoch + 1, "val": val, "scalars": sc})
            if rest_comb > best_mrr:
                best_mrr = rest_comb
                best_epoch = epoch + 1
                model.save(out_dir / "best.pt", asdict(cfg), {"epoch": epoch + 1, "val": val, "scalars": sc})
            record["best"] = {
                "epoch": best_epoch,
                "rest_mrr25_combined": best_mrr,
                "selection_post_curriculum": selection_open,
            }
            record["elapsed_s"] = round(time.monotonic() - t_run0, 1)
            (out_dir / f"{cfg.run_name}.json").write_text(json.dumps(record, indent=2, default=str) + "\n")

            if cfg.max_wall_seconds > 0 and (time.monotonic() - t_run0) >= cfg.max_wall_seconds:
                log(f"Reached soft wall-clock cap ({cfg.max_wall_seconds:.0f}s) cleanly after epoch {epoch + 1}; stopping.")
                break
    finally:
        featurizer.close()

    record["elapsed_s"] = round(time.monotonic() - t_run0, 1)
    (out_dir / f"{cfg.run_name}.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    log(f"TRAINING DONE: best epoch {best_epoch} rest MRR@25={best_mrr:.4f} in {record['elapsed_s']:.1f}s")
    return record


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="FLARE Bidirectional Peak-to-Atom MaxSim Trainer")
    ap.add_argument("--benchmark", action="store_true", help="Run A100 throughput & VRAM benchmark instead of full training")
    ap.add_argument("--bench-batches", default="256,384", help="Comma-separated batch sizes for --benchmark")
    ap.add_argument("--bench-steps", type=int, default=100)
    ap.add_argument("--run-name", default="flare_v1")
    ap.add_argument("--ranker-init", default="")
    ap.add_argument("--glacier-init", default="")
    ap.add_argument("--library", required=True)
    ap.add_argument("--pool-a", required=True)
    ap.add_argument("--library-keys", default="")
    ap.add_argument("--banned-keys", required=True)
    ap.add_argument("--simulated-manifest", default="")
    ap.add_argument("--simulated-molecules", default="")
    ap.add_argument("--simulated-adduct-weights", default="pos_mh:50,neg_mh:35,neg_formate:15")
    ap.add_argument("--exact-formula-negatives", default="")
    ap.add_argument("--train-molecule-formulas", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--d-int", type=int, default=128)
    ap.add_argument("--simulated-cap", type=float, default=0.6666667)
    ap.add_argument("--hard-negatives", type=int, default=1)
    ap.add_argument("--k-negatives", type=int, default=2)
    ap.add_argument("--max-neg-per-batch", type=int, default=384)
    ap.add_argument("--curriculum-final-share", type=float, default=0.35)
    ap.add_argument("--lr-dreams", type=float, default=3e-5)
    ap.add_argument("--lr-graphormer", type=float, default=5e-5)
    ap.add_argument("--lr-heads", type=float, default=5e-4)
    ap.add_argument("--aux-maxsim-weight", type=float, default=0.20)
    ap.add_argument("--head-warmup-steps", type=int, default=300)
    ap.add_argument("--backbone-warmup-steps", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--worker-cache-size", type=int, default=75000)
    ap.add_argument("--prefetch-depth", type=int, default=8)
    ap.add_argument("--compile-dreams", type=int, default=1)
    ap.add_argument("--compile-graphormer", type=int, default=0)
    ap.add_argument("--n-train-molecules", type=int, default=None)
    ap.add_argument("--n-simulated-molecules", type=int, default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=25)
    return ap.parse_args()


def main() -> None:
    a = parse_args()
    cfg = TrainConfig(
        run_name=a.run_name,
        ranker_init=a.ranker_init,
        glacier_init=a.glacier_init,
        library=a.library,
        pool_a=a.pool_a,
        library_keys=a.library_keys,
        banned_keys=a.banned_keys,
        simulated_manifest=a.simulated_manifest,
        simulated_molecules=a.simulated_molecules,
        simulated_adduct_weights=a.simulated_adduct_weights,
        exact_formula_negatives=a.exact_formula_negatives,
        train_molecule_formulas=a.train_molecule_formulas,
        out_dir=a.out_dir,
        d_int=a.d_int,
        epochs=a.epochs,
        batch_size=a.batch_size,
        simulated_cap=a.simulated_cap,
        hard_negatives=bool(a.hard_negatives),
        k_negatives=a.k_negatives,
        max_neg_per_batch=a.max_neg_per_batch,
        curriculum_final_share=a.curriculum_final_share,
        lr_dreams=a.lr_dreams,
        lr_graphormer=a.lr_graphormer,
        lr_heads=a.lr_heads,
        aux_maxsim_weight=a.aux_maxsim_weight,
        head_warmup_steps=a.head_warmup_steps,
        backbone_warmup_steps=a.backbone_warmup_steps,
        workers=a.workers,
        worker_cache_size=a.worker_cache_size,
        prefetch_depth=a.prefetch_depth,
        compile_dreams=bool(a.compile_dreams),
        compile_graphormer=bool(a.compile_graphormer),
        n_train_molecules=a.n_train_molecules,
        n_simulated_molecules=a.n_simulated_molecules,
        max_steps_per_epoch=a.max_steps_per_epoch,
        max_wall_seconds=a.max_wall_seconds,
        device=a.device,
        seed=a.seed,
        log_every=a.log_every,
    )
    if a.benchmark:
        bss = [int(x.strip()) for x in a.bench_batches.split(",") if x.strip()]
        run_benchmark(cfg, bss, bench_steps=a.bench_steps)
    else:
        train(cfg)


if __name__ == "__main__":
    main()
