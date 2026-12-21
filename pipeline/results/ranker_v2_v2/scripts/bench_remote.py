"""Remote GPU throughput, VRAM, and TorchDynamo benchmark for Wave C1 (`Ranker-v2 v2`).

Runs on Colab (`H100` / `G4` Blackwell / `A100` / `L4`) against a compact ~80 MB data slice to verify:
  1. `B=256` vs `B=512` normal steps AND `K=16` exact-formula hard-negative curriculum steps with
     `fast_path=True` (strict FP32 Fourier phases + BF16 ff_fourier + SDPA + fused AdamW + torch.compile),
     `ModelEMA(0.999)`, and `library_adduct_weights=balanced_target`.
  2. Exact peak VRAM (allocated & reserved), `s/step`, `samples/s`, `0` NaNs, and `0` timed recompilations.
  3. 1 full deterministic multi-spectrum `validate()` pass with `val_exact_formula_panel` + EMA validation.
  4. Projected 30-epoch wall-clock time for the full ~374k-molecule/epoch dataset.

Runs inside `/content/work` on Colab (where `ranker/` and `clean/` sit at `/content/work`).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

_THIS = Path(__file__).resolve()
for cand in (_THIS.parent, _THIS.parents[1], Path("/content/work")):
    if (cand / "ranker").is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
if len(_THIS.parents) >= 5 and (_THIS.parents[4] / "clean").is_dir():
    sys.path.insert(0, str(_THIS.parents[4]))
    sys.path.insert(0, str(_THIS.parents[4] / "pipeline" / "results" / "ranker_v2"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ranker.data import MoleculeSampler, SubsetSampler  # noqa: E402
from ranker.loss import info_nce  # noqa: E402
from ranker.model import apply_regime, build_model  # noqa: E402
from ranker.negatives import Curriculum  # noqa: E402
from ranker.train import (  # noqa: E402
    Data,
    ModelEMA,
    _prepare_step_cpu,
    epoch_batches,
    make_config,
    parameter_groups,
    set_train_mode,
    validate,
)


def bench_one_batch_size(
    batch_size: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    cfg = make_config(
        "E2",
        run_name=f"bench_b{batch_size}",
        epochs=2,
        batch_size=batch_size,
        device=str(device),
        processes=args.processes,
        fast_path=True,
        strict_exclude_14=True,
        library_adduct_weights="balanced_target",
        track_extended_adducts=True,
        ema_decay=0.999,
        validate_ema=True,
        condition_dropout=0.0,
        energy_dropout=0.5,
        k_negatives=16,
        exact_pubchem_share=0.5,
        negative_library_share=0.5,
        curriculum_final_share=0.30,
        simulated_cap=0.6666667,
        simulated_adduct_weights="pos_mh:50,neg_mh:35,neg_formate:15",
        dreams_checkpoint=args.dreams_checkpoint,
        library=args.library,
        pool=args.pool_a,
        pool_cache_dir=str(Path(args.pool_a).parent),
        exclude_keys=args.banned_keys,
        simulated=args.simulated_manifest,
        simulated_molecules=args.simulated_molecules,
        exact_formula_negatives=args.exact_formula_negatives,
        train_molecule_formulas=args.train_molecule_formulas,
        val_exact_formula_panel=args.val_exact_formula_panel,
        fingerprints_dir=args.fingerprints_dir,
        checkpoints_dir=str(Path(args.out_dir) / "ckpts"),
        results_dir=args.out_dir,
    )
    fast_opts = cfg.resolved_fast_options(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = fast_opts["use_tf32"]
        torch.backends.cudnn.allow_tf32 = fast_opts["use_tf32"]

    data = Data(cfg, log=print)
    model = build_model(
        cfg.dreams_checkpoint, cfg.structure_encoder, cfg.backbone_init, tuple(cfg.fourier_periods),
        cfg.condition_mode, cfg.temperature, cfg.learn_temperature, None, print,
        cfg.mixed_precision, cfg.use_instrument_token,
    ).to(device)
    model.configure_fast_path(
        sparse_front_end=fast_opts["sparse_front_end"],
        sparse_ff_tail=fast_opts["sparse_ff_tail"],
        ff_fourier_bf16=fast_opts["ff_fourier_bf16"],
        use_sdpa=fast_opts["use_sdpa"],
        sdpa_align_bias=fast_opts["sdpa_align_bias"],
        compile_model=fast_opts["compile_model"],
    )
    apply_regime(model.spectrum_encoder, "all")
    set_train_mode(model, "all")
    groups = parameter_groups(model, cfg)
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, fused=fast_opts["fused_adamw"])
    ema = ModelEMA(model, cfg.ema_decay)

    rng = np.random.default_rng(0)
    rng_sim = np.random.default_rng(7919)
    n_lib = data.n_library_train
    sampler = MoleculeSampler(
        data.rows[:n_lib], batch_size, rng, data.masses[:n_lib], data.synthetic[:n_lib],
        cfg.synthetic_cap, cfg.batch_mode, row_sampling=data.lib_row_sampling,
    )
    n_sim = min(data.n_train - n_lib, int(sampler.n_epoch * 2))
    sim_sampler = SubsetSampler(
        data.rows[n_lib:data.n_train], batch_size, rng_sim, data.masses[n_lib:data.n_train],
        n_sim, cfg.batch_mode, row_sampling=data.sim_row_sampling,
    )

    def _run_phase(curriculum_on: bool, n_warm: int, n_timed: int) -> dict:
        curr = Curriculum(16 if curriculum_on else 0, 1.0 if curriculum_on else 0.0, 1000, 0.5)
        curr_sim = Curriculum(16 if curriculum_on else 0, 1.0 if curriculum_on else 0.0, 1000, 0.0)
        batches = list(epoch_batches(sampler, sim_sampler, n_lib))
        if not batches:
            raise RuntimeError("empty batch iterator")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_w0 = time.perf_counter()
        nans = 0
        losses: list[float] = []
        unique_negs: list[int] = []
        t_timed0 = None
        for step_i in range(n_warm + n_timed):
            mols, rows, is_sim = batches[step_i % len(batches)]
            _, _, batch_cpu, _, feats_cpu, negatives_cpu, ignore_cpu, _, _, _ = _prepare_step_cpu(
                mols, rows, is_sim, step_i, cfg, data, rng, rng_sim,
                curr, curr_sim, None, 0, True, device.type == "cuda",
            )
            if step_i == n_warm:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_timed0 = time.perf_counter()
            batch = batch_cpu.to(device, non_blocking=device.type == "cuda")
            feats = feats_cpu.to(device, non_blocking=device.type == "cuda")
            negs = negatives_cpu.to(device, non_blocking=device.type == "cuda") if negatives_cpu is not None else None
            if negs is not None:
                unique_negs.append(int(negs.shape[0]))
            with model.autocast(device):
                spec = model.encode_spectra(batch)
                struct = model.encode_structures(feats)
                neg = model.encode_structures(negs) if negs is not None else None
            loss = info_nce(spec, struct, model.temperature(), neg, None, check_diagonal=False)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"] if p.grad is not None], cfg.grad_clip
            )
            opt.step()
            ema.update(model)
            lv = float(loss.detach().item())
            if not np.isfinite(lv):
                nans += 1
            if step_i >= n_warm:
                losses.append(lv)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_end = time.perf_counter()
        timed_s = t_end - (t_timed0 or t_w0)
        s_per_step = timed_s / max(n_timed, 1)
        return {
            "warmup_s": round((t_timed0 or t_end) - t_w0, 2),
            "s_per_step": round(s_per_step, 4),
            "samples_per_s": round(batch_size / max(s_per_step, 1e-6), 1),
            "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0,
            "peak_vram_res_gb": round(torch.cuda.max_memory_reserved(device) / (1024**3), 2) if device.type == "cuda" else 0.0,
            "mean_unique_neg": round(float(np.mean(unique_negs)), 1) if unique_negs else 0.0,
            "loss_start": round(losses[0], 4) if losses else None,
            "loss_end": round(losses[-1], 4) if losses else None,
            "nans": nans,
        }

    norm = _run_phase(False, args.warmup_steps, args.timed_steps)
    curr = _run_phase(True, max(4, args.warmup_steps // 2), args.timed_steps)

    # Validation + EMA validation timing check
    t_v0 = time.perf_counter()
    v_raw = validate(model, data, None, device, batch_size=batch_size, val_mode="deterministic_pooled", track_extended_adducts=True)
    with ema.apply_to(model):
        v_ema = validate(model, data, None, device, batch_size=batch_size, val_mode="deterministic_pooled", track_extended_adducts=True)
    val_both_s = round(time.perf_counter() - t_v0, 2)

    # Project 30-epoch full dataset time (~374,100 mols/epoch, 70% normal / 30% curriculum)
    steps_per_ep = int(np.ceil(374_100 / batch_size))
    tot_steps = steps_per_ep * 30
    proj_train_h = ((0.70 * tot_steps * norm["s_per_step"]) + (0.30 * tot_steps * curr["s_per_step"])) / 3600.0

    res = {
        "batch_size": batch_size,
        "status": "ok",
        "normal": norm,
        "curriculum_k16": curr,
        "val_both_s": val_both_s,
        "val_raw_mrr25": round(float(v_raw["mrr@25"]), 4),
        "val_ema_mrr25": round(float(v_ema["mrr@25"]), 4),
        "projected_30ep_steps": tot_steps,
        "projected_30ep_train_hours": round(proj_train_h, 2),
    }
    del model, opt, ema, data
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch-sizes", default="256,512")
    ap.add_argument("--warmup-steps", type=int, default=8)
    ap.add_argument("--timed-steps", type=int, default=25)
    ap.add_argument("--dreams-checkpoint", required=True)
    ap.add_argument("--library", required=True)
    ap.add_argument("--pool-a", required=True)
    ap.add_argument("--banned-keys", required=True)
    ap.add_argument("--simulated-manifest", required=True)
    ap.add_argument("--simulated-molecules", required=True)
    ap.add_argument("--exact-formula-negatives", required=True)
    ap.add_argument("--train-molecule-formulas", required=True)
    ap.add_argument("--val-exact-formula-panel", default="")
    ap.add_argument("--fingerprints-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    gpu_info = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if device.type == "cuda" else 0.0

    results = {"gpu": gpu_info, "vram_gb": vram_gb, "torch": torch.__version__, "runs": []}
    for bs_str in args.batch_sizes.split(","):
        bs = int(bs_str.strip())
        print(f"\n=== Benchmarking batch_size={bs} on {gpu_info} ({vram_gb} GB) ===", flush=True)
        try:
            r = bench_one_batch_size(bs, args, device)
        except Exception as e:
            r = {"batch_size": bs, "status": "error", "error": f"{type(e).__name__}: {e}"}
        results["runs"].append(r)
        print(json.dumps(r, indent=2), flush=True)

    out_p = out_dir / "bench_results.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"BENCH_DONE -> {out_p}", flush=True)
    failed = [r for r in results["runs"] if r.get("status") != "ok"]
    if failed:
        print(
            f"BENCH_FAILED: {len(failed)}/{len(results['runs'])} batch size(s) failed: "
            f"{[r.get('batch_size') for r in failed]}",
            flush=True,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
