"""Resumable two-head training harness for W13-C1 (`pipeline.subformula_ranker.train`).

Supports:
  - Both `A100` (`--batch-size 512 --grad-accum 1`) and `L4` (`--batch-size 128 --grad-accum 4
    --grad-checkpointing --memory-bank-size 384`) so effective `B = 512` is preserved on either GPU.
  - EMA (`0.999`), cosine LR schedule with linear warmup, `24–30` epochs (`--epochs 28`).
  - Resumable `resume_state.pt` across Colab segments (`--resume`, `--max-wall-seconds`).
  - Guaranteed final `best.pt`, `best_ema.pt`, `last.pt`, `resume_state.pt`, `best.record.json`,
    and `last.record.json` on normal completion OR wall-clock early stop.
  - `--smoke-synthetic` mode for fast 2-step CPU verification passing `pipeline/model_health.py`.

Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from pipeline.flare.graph_data import move_graph_batch
from pipeline.paths import INPUTS
from pipeline.subformula_ranker.data import (
    DEFAULT_PACK_DIR,
    MixConfig,
    UnifiedPackDataset,
    collate_w13c1_batch,
    make_synthetic_smoke_samples,
)
from pipeline.subformula_ranker.fp_targets import tanimoto_metrics_np
from pipeline.subformula_ranker.model import (
    SubformulaRankerConfig,
    SubformulaRankerModel,
    score_candidates,
)
from pipeline.subformula_ranker.sim_augment import SimAugmentConfig
from pipeline.subformula_ranker.tokenizer import TokenizerConfig

DEFAULT_GLACIER_CKPT: Path = INPUTS / "glacier" / "s3_arm3_v2.pt"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MoleculeMemoryBank:
    """FIFO queue of detached molecule embeddings enabling effective B=512 InfoNCE on L4 micro-batches."""

    def __init__(self, max_size: int):
        self.max_size = int(max_size)
        self._atoms: deque[torch.Tensor] = deque()
        self._masks: deque[torch.Tensor] = deque()
        self._globals: deque[torch.Tensor] = deque()
        self._count = 0

    def get(self) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.max_size <= 0 or not self._atoms:
            return None, None, None
        max_na = max(t.shape[1] for t in self._atoms)
        pa = []
        pm = []
        for a, m in zip(self._atoms, self._masks):
            pad_n = max_na - a.shape[1]
            if pad_n > 0:
                a = torch.nn.functional.pad(a, (0, 0, 0, pad_n))
                m = torch.nn.functional.pad(m, (0, pad_n), value=False)
            pa.append(a)
            pm.append(m)
        return torch.cat(pa, dim=0), torch.cat(pm, dim=0), torch.cat(list(self._globals), dim=0)

    def push(self, atom_tokens: torch.Tensor, atom_mask: torch.Tensor, mol_global: torch.Tensor) -> None:
        if self.max_size <= 0:
            return
        a = atom_tokens.detach().cpu()
        m = atom_mask.detach().cpu()
        g = mol_global.detach().cpu()
        self._atoms.append(a)
        self._masks.append(m)
        self._globals.append(g)
        self._count += int(a.shape[0])
        while self._count > self.max_size and len(self._atoms) > 1:
            old = self._atoms.popleft()
            self._masks.popleft()
            self._globals.popleft()
            self._count -= int(old.shape[0])


def _update_ema(ema_model: SubformulaRankerModel, model: SubformulaRankerModel, decay: float) -> None:
    d = float(decay)
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.data.copy_(b.data)


def _move_spec_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch.items()}


def _save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _save_resume_state(
    path: Path,
    model: SubformulaRankerModel,
    ema_model: SubformulaRankerModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_loss: float,
    init_snapshot: dict[str, dict[str, torch.Tensor]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_loss": float(best_loss),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "init_snapshot": init_snapshot,
        },
        tmp,
    )
    tmp.replace(path)


@torch.no_grad()
def evaluate_val_same_formula(
    model: SubformulaRankerModel,
    val_samples: list[dict[str, Any]],
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
) -> dict[str, float]:
    """Evaluate held-out IK14-disjoint same-formula Top-1 / MRR and 5,286-bit FP Tanimoto."""
    if not val_samples:
        return {}
    was_training = model.training
    model.eval()
    alpha = float(model.scorer.alpha.item())
    gamma = float(model.scorer.gamma.item())

    top1_hits: list[float] = []
    rr_vals: list[float] = []
    fp_probs_all: list[np.ndarray] = []
    fp_tgts_all: list[np.ndarray] = []

    for i0 in range(0, len(val_samples), int(batch_size)):
        chunk = val_samples[i0 : i0 + int(batch_size)]
        batch = collate_w13c1_batch(chunk)
        spec_b = _move_spec_batch(batch["spec_batch"], device)
        cand_g = move_graph_batch(batch["cand_graphs"], device, non_blocking=(device.type == "cuda"))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            s_out = model.encode_spectra(spec_b)
            m_out = model.encode_molecules(cand_g)
        probs = torch.sigmoid(s_out["fp_logits"].float()).cpu().numpy()
        fp_probs_all.append(probs)
        fp_tgts_all.append(batch["fp_targets"].numpy())

        scores_mat = model.scorer.score_all_pairs(
            peak_tokens=s_out["peak_tokens"],
            peak_mask=s_out["peak_mask"],
            peak_weights=s_out["peak_weights"],
            spec_global=s_out["global_vec"],
            atom_tokens=m_out["atom_tokens"],
            atom_mask=m_out["atom_mask"],
            mol_global=m_out["global_vec"],
        )["score"].cpu().numpy()

        pos_idx = batch["pos_cand_idx"].numpy()
        hn_idx = batch["hn_cand_idx"].numpy()
        hn_val = batch["hn_valid"].numpy()
        for b in range(len(chunk)):
            valid_hns = hn_idx[b, hn_val[b]]
            if valid_hns.size == 0:
                continue
            p_sc = float(scores_mat[b, pos_idx[b]])
            n_scs = scores_mat[b, valid_hns]
            rank = 1 + int(np.sum(n_scs >= p_sc))
            top1_hits.append(1.0 if rank == 1 else 0.0)
            rr_vals.append(1.0 / float(rank))

    if was_training:
        model.train()

    fp_m = tanimoto_metrics_np(np.concatenate(fp_probs_all, axis=0), np.concatenate(fp_tgts_all, axis=0))
    return {
        "val_n_mols": len(top1_hits),
        "val_sf_top1": round(float(np.mean(top1_hits)) if top1_hits else 0.0, 4),
        "val_sf_mrr": round(float(np.mean(rr_vals)) if rr_vals else 0.0, 4),
        "val_fp_softT": round(float(fp_m.get("soft_tanimoto_mean", 0.0)), 4),
        "val_fp_binT35": round(float(fp_m.get("bin_tanimoto_at_35_mean", 0.0)), 4),
    }


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="W13-C1 MIST-style Dual-Polarity Subformula-Ranker + 5286-bit FP Head Trainer"
    )
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--banned-ik14-file", type=Path, default=None, help="Pre-exported banned IK14 list (required on Colab)")
    ap.add_argument("--simulable-mask", type=Path, default=None, help="Precomputed bool simulable_mask.npy (skips 6-min RDKit scan)")
    ap.add_argument("--glacier-ckpt", type=Path, default=DEFAULT_GLACIER_CKPT)
    ap.add_argument("--no-glacier-init", action="store_true", help="Skip Graphormer warm-start (tests/ablations)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=None, help="Path to resume_state.pt")

    # Architecture
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--ffn-dim", type=int, default=1536)
    ap.add_argument("--d-int", type=int, default=128)
    ap.add_argument("--fp-hidden", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--max-scale", type=float, default=150.0)
    ap.add_argument("--grad-checkpointing", action="store_true")

    # Optimization & Batching (effective B=512 default: 512x1 on A100, 128x4 on L4)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--epoch-size", type=int, default=131072)
    ap.add_argument("--batch-size", type=int, default=512, help="Micro-batch size per forward pass")
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (B_eff = batch_size * grad_accum)")
    ap.add_argument("--memory-bank-size", type=int, default=0, help="Detached molecule queue size (e.g. 384 on L4)")
    ap.add_argument("--lr-new", type=float, default=3e-4)
    ap.add_argument("--lr-backbone", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--w-contrastive", "--lambda-global", dest="w_contrastive", type=float, default=0.5)
    ap.add_argument("--lambda-same-formula", type=float, default=1.5)
    ap.add_argument("--w-fp", "--lambda-fp", dest="w_fp", type=float, default=2.0)
    ap.add_argument("--fp-pos-weight", type=float, default=1.0)
    ap.add_argument("--sim-subformula-dropout", type=float, default=0.20)
    ap.add_argument("--hard-negs-per-anchor", type=int, default=4)
    ap.add_argument("--val-size", type=int, default=512)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--filter-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-wall-seconds", type=int, default=0, help="Graceful stop & checkpoint save after N seconds (0=unlimited)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--smoke-synthetic", action="store_true", help="Fast 2-step CPU synthetic smoke test")
    return ap


def train_w13c1(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    seed_everything(int(args.seed))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_amp = (device.type == "cuda") and (not bool(args.no_amp))
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    eff_batch = int(args.batch_size) * int(args.grad_accum)
    if not args.smoke_synthetic and eff_batch < 128:
        raise ValueError(
            f"Effective batch size B_eff={eff_batch} is too small for contrastive learning (use >= 512 on GPU)"
        )

    tok_cfg = TokenizerConfig(
        grammar="M2",
        ppm=15.0,
        mz_floor_da=0.002,
        top_k=4,
        max_peaks=int(args.max_peaks),
        sim_subformula_dropout=float(args.sim_subformula_dropout),
    )
    cfg = SubformulaRankerConfig(
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        ffn_dim=int(args.ffn_dim),
        dropout=float(args.dropout),
        d_int=int(args.d_int),
        fp_hidden=int(args.fp_hidden),
        use_instrument_token=False,
        strip_stereo=False,
        attention_mask_mode="key",
        max_scale=float(args.max_scale),
        grad_checkpointing=bool(args.grad_checkpointing),
    )
    gargs: dict[str, Any] | None = None
    if args.smoke_synthetic:
        gargs = {"num_encoder_layers": 1, "embedding_dim": 64, "ffn_embedding_dim": 128, "num_attention_heads": 4}

    _log(f"[startup] Building SubformulaRankerModel (d_model={cfg.d_model}, n_layers={cfg.n_layers}, device={device})")
    model = SubformulaRankerModel(cfg=cfg, graphormer_args=gargs, tokenizer_cfg=tok_cfg)
    glacier_info: dict[str, Any] | None = None
    if not args.no_glacier_init and not args.smoke_synthetic and Path(args.glacier_ckpt).is_file():
        glacier_info = model.init_graphormer_from_glacier(args.glacier_ckpt)
        _log(f"[startup] Initialized Graphormer from {args.glacier_ckpt}: {glacier_info}")

    init_snapshot = model.snapshot_init_weights()
    model.to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Differential LR: pretrained Graphormer vs new Subformula Transformer + FP head + scorer
    backbone_ids = {id(p) for p in model.mol_encoder.graphormer.parameters()}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) in backbone_ids]
    new_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": new_params, "lr": float(args.lr_new)},
            {"params": backbone_params, "lr": float(args.lr_backbone)},
        ],
        weight_decay=float(args.weight_decay),
    )

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")
    if args.resume is not None and Path(args.resume).is_file():
        rstate = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rstate["model_state_dict"], strict=True)
        ema_model.load_state_dict(rstate["ema_state_dict"], strict=True)
        optimizer.load_state_dict(rstate["optimizer_state_dict"])
        init_snapshot = rstate.get("init_snapshot", init_snapshot)
        start_epoch = int(rstate.get("epoch", 0))
        global_step = int(rstate.get("global_step", 0))
        best_loss = float(rstate.get("best_loss", float("inf")))
        _log(f"Resumed from {args.resume} at epoch={start_epoch}, global_step={global_step}, best_loss={best_loss:.4f}")

    # Build dataset / loader
    if args.smoke_synthetic:
        samples = make_synthetic_smoke_samples(n_samples=max(4, int(args.batch_size) * 2), tok_cfg=tok_cfg, seed=args.seed)
        dataset: Any = samples
        loader = DataLoader(
            dataset,
            batch_size=int(args.batch_size),
            shuffle=True,
            num_workers=0,
            collate_fn=collate_w13c1_batch,
            drop_last=True,
        )
        ds_stats: dict[str, Any] = {"mode": "smoke_synthetic", "n_samples": len(samples), "casmi_files_read": 0}
        val_samples: list[dict[str, Any]] = []
    else:
        mix_cfg = MixConfig(
            sim_subformula_dropout=float(args.sim_subformula_dropout),
            hard_negs_per_anchor=int(args.hard_negs_per_anchor),
        )
        _log(f"[startup] Loading UnifiedPackDataset from {args.pack_dir} (simulable_mask={args.simulable_mask}, banned={args.banned_ik14_file})")
        dataset = UnifiedPackDataset(
            pack_dir=args.pack_dir,
            epoch_size=int(args.epoch_size),
            mix_cfg=mix_cfg,
            tok_cfg=tok_cfg,
            aug_cfg=SimAugmentConfig(),
            filter_workers=int(args.filter_workers),
            seed=int(args.seed),
            banned_ik14_file=args.banned_ik14_file,
            simulable_mask_path=args.simulable_mask,
            val_size=int(args.val_size),
        )
        _log(f"[startup] UnifiedPackDataset ready: {dataset.stats}")
        val_samples = dataset.build_val_samples(max_negs=16) if int(args.val_size) > 0 else []
        _log(f"[startup] Built {len(val_samples)} IK14-disjoint same-formula validation samples")
        loader = DataLoader(
            dataset,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            collate_fn=collate_w13c1_batch,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        ds_stats = dict(dataset.stats)

    steps_per_epoch = max(1, len(loader) // max(1, int(args.grad_accum)))
    total_steps = max(1, int(args.epochs) * steps_per_epoch)
    bank = MoleculeMemoryBank(max_size=int(args.memory_bank_size))

    def _lr_mult(step: int) -> float:
        wu = max(1, int(args.warmup_steps))
        if step < wu:
            return float(step + 1) / float(wu)
        prog = float(step - wu) / float(max(1, total_steps - wu))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    stopped_early = False
    last_epoch_loss = float("inf")
    history: list[dict[str, Any]] = []

    _log(
        f"Starting W13-C1 training on {device} | epochs={args.epochs} | B_micro={args.batch_size} x "
        f"accum={args.grad_accum} (B_eff={eff_batch}) | bank={args.memory_bank_size} | amp={use_amp}"
    )

    for epoch in range(start_epoch, int(args.epochs)):
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_c_sum = 0.0
        ep_sf_sum = 0.0
        ep_fp_sum = 0.0
        ep_batches = 0

        for b_idx, batch in enumerate(loader):
            if epoch == start_epoch and b_idx == 0:
                _log(
                    f"[startup] First batch fetched in {time.monotonic() - t0:.1f}s "
                    f"(cand_graphs={tuple(batch['cand_graphs']['x'].shape)}, hn_K={batch['hn_cand_idx'].shape[1]})"
                )
            spec_b = _move_spec_batch(batch["spec_batch"], device)
            cand_g = move_graph_batch(batch["cand_graphs"], device, non_blocking=(device.type == "cuda"))
            fp_t = batch["fp_targets"].to(device, non_blocking=(device.type == "cuda"))
            mid_t = batch["mol_indices"].to(device, non_blocking=(device.type == "cuda"))
            b_atoms, b_masks, b_globs = bank.get()

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_loss(
                    spec_b,
                    None,
                    fp_t,
                    cand_graph_batch=cand_g,
                    pos_cand_idx=batch["pos_cand_idx"],
                    hn_cand_idx=batch["hn_cand_idx"],
                    hn_valid=batch["hn_valid"],
                    bank_atom_tokens=b_atoms,
                    bank_atom_mask=b_masks,
                    bank_mol_global=b_globs,
                    w_contrastive=float(args.w_contrastive),
                    w_same_formula=float(args.lambda_same_formula),
                    w_fp=float(args.w_fp),
                    fp_pos_weight=float(args.fp_pos_weight),
                    pos_mol_indices=mid_t,
                )
                loss_scaled = out["loss"] / float(args.grad_accum)

            loss_scaled.backward()
            bank.push(out["atom_tokens_pos"], out["atom_mask_pos"], out["mol_global_pos"])

            ep_loss_sum += float(out["loss"].detach().item())
            ep_c_sum += float(out["loss_contrastive"].detach().item())
            ep_sf_sum += float(out["loss_same_formula"].detach().item())
            ep_fp_sum += float(out["loss_fp"].detach().item())
            ep_batches += 1

            if (b_idx + 1) % int(args.grad_accum) == 0:
                mult = _lr_mult(global_step)
                optimizer.param_groups[0]["lr"] = float(args.lr_new) * mult
                optimizer.param_groups[1]["lr"] = float(args.lr_backbone) * mult
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                _update_ema(ema_model, model, float(args.ema_decay))
                global_step += 1

                if args.log_every > 0 and global_step % int(args.log_every) == 0:
                    _log(
                        f"ep={epoch + 1}/{args.epochs} step={global_step} "
                        f"loss={ep_loss_sum / ep_batches:.4f} g={ep_c_sum / ep_batches:.4f} "
                        f"sf={ep_sf_sum / ep_batches:.4f} fp={ep_fp_sum / ep_batches:.4f} "
                        f"scale={model.scorer.scale.item():.2f}"
                    )

                if args.max_wall_seconds > 0 and (time.monotonic() - t0) >= float(args.max_wall_seconds):
                    _log(f"Reached --max-wall-seconds={args.max_wall_seconds}s at epoch={epoch + 1}, step={global_step}; saving and exiting cleanly.")
                    stopped_early = True
                    break

        val_metrics: dict[str, float] = {}
        if val_samples and (
            (int(args.val_every) > 0 and (epoch + 1) % int(args.val_every) == 0)
            or (epoch + 1 == int(args.epochs))
            or stopped_early
        ):
            val_metrics = evaluate_val_same_formula(
                ema_model, val_samples, device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            _log(f"Epoch {epoch + 1} held-out same-formula val (EMA): {val_metrics}")

        if ep_batches > 0:
            last_epoch_loss = ep_loss_sum / ep_batches
            ep_rec = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "loss": round(last_epoch_loss, 5),
                "loss_contrastive": round(ep_c_sum / ep_batches, 5),
                "loss_same_formula": round(ep_sf_sum / ep_batches, 5),
                "loss_fp": round(ep_fp_sum / ep_batches, 5),
                "wall_s": round(time.monotonic() - t0, 2),
                **val_metrics,
            }
            history.append(ep_rec)
            _log(f"Epoch {epoch + 1} complete: {ep_rec}")

        meta_common = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": last_epoch_loss,
            "effective_batch_size": eff_batch,
            "dataset_stats": ds_stats,
            "glacier_init": glacier_info,
            "stopped_early": stopped_early,
        }

        if last_epoch_loss < best_loss:
            best_loss = last_epoch_loss
            model.save(out_dir / "best.pt", metadata=meta_common)
            ema_model.save(out_dir / "best_ema.pt", metadata={**meta_common, "ema_decay": float(args.ema_decay)})
            _save_json_atomic(
                out_dir / "best.record.json",
                model.build_health_record(init_snapshot, extra=meta_common),
            )

        # Always save last & resume_state every epoch (and on early stop!)
        model.save(out_dir / "last.pt", metadata=meta_common)
        _save_json_atomic(
            out_dir / "last.record.json",
            model.build_health_record(init_snapshot, extra=meta_common),
        )
        _save_resume_state(
            out_dir / "resume_state.pt",
            model,
            ema_model,
            optimizer,
            epoch + (0 if stopped_early else 1),
            global_step,
            best_loss,
            init_snapshot,
        )

        if stopped_early:
            break

    summary = {
        "out_dir": str(out_dir),
        "global_step": global_step,
        "best_loss": best_loss,
        "last_loss": last_epoch_loss,
        "stopped_early": stopped_early,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "effective_batch_size": eff_batch,
        "history": history,
    }
    _save_json_atomic(out_dir / "train_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)
    train_w13c1(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
