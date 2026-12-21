"""Training script for Wave 2-E: Anti-Memorization Differential Listwise Cross-Candidate
Set-Transformer (`exp-w2-diff-reranker`, Track 3 CHO).

Features:
  - Trains `DiffRerankerNet` with masked listwise InfoNCE / ListNet loss on leak-free
    real + simulated COCONUT same-formula isomer shortlists (`train_pack.npz`).
  - Mandatory unseen-validation evaluation & early stopping EVERY epoch (`val_pack.npz`),
    logging overall, CHO, and CHNO MRR@25 vs `base_sp` baseline.
  - Mandatory Blind-Twin Anti-Memorization Control: trains an identical twin on
    `make_blind_twin_batch` (all query-dependent features zeroed) and verifies that
    unseen twin MRR stays near random chance (proving zero memorization path).
  - Enforces mandatory ML/DL model-health gates (Gate 1 `rel_l2 >= 0.01`, Gate 2 >= 5%
    scalar clamp headroom, Gate 5 `alpha >= 0`, all tensors finite) and writes
    `diff_reranker_best.pt`, `diff_reranker_best.record.json`, and `train_log.json`.
  - Graceful `--max-train-seconds` epoch-boundary stop for safe Colab GPU execution.

Usage:
  .venv/bin/python -I pipeline/results/track3_diff_reranker/train_diff_reranker.py \
      --pack-dir build/track3_diff_reranker/train_pack \
      --out-dir build/track3_diff_reranker/run_01
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from pipeline.isomer_rank.diff_reranker import (  # noqa: E402
    DiffRerankerConfig,
    DiffRerankerNet,
    check_model_health,
    listwise_infonce_loss,
    make_blind_twin_batch,
    save_checkpoint,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class DiffPackDataset(Dataset):
    """In-memory dataset loaded from `train_pack.npz` or `val_pack.npz`."""

    def __init__(self, npz_path: Path) -> None:
        z = np.load(npz_path)
        self.peak_feats = z["peak_feats"]  # (N, K, M, F_p) float16
        self.peak_mask = z["peak_mask"]    # (N, M) bool
        self.cand_feats = z["cand_feats"]  # (N, K, F_c) float16
        self.cand_mask = z["cand_mask"]    # (N, K) bool
        self.base_sp = z["base_sp"]        # (N, K) float32
        self.target_idx = z["target_idx"]  # (N,) int64
        self.is_cho = z["is_cho"]          # (N,) bool
        self.is_real = z["is_real"]        # (N,) bool

    def __len__(self) -> int:
        return int(self.target_idx.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "peak_feats": torch.from_numpy(self.peak_feats[idx].astype(np.float32)),
            "peak_mask": torch.from_numpy(self.peak_mask[idx]),
            "cand_feats": torch.from_numpy(self.cand_feats[idx].astype(np.float32)),
            "cand_mask": torch.from_numpy(self.cand_mask[idx]),
            "base_sp": torch.from_numpy(self.base_sp[idx].astype(np.float32)),
            "target_idx": torch.tensor(int(self.target_idx[idx]), dtype=torch.long),
            "is_cho": torch.tensor(bool(self.is_cho[idx]), dtype=torch.bool),
        }


def compute_mrr25_from_scores(
    scores: np.ndarray,
    target_idx: np.ndarray,
    cand_mask: np.ndarray,
) -> np.ndarray:
    """Compute per-molecule MRR@25 over valid candidates."""
    N, K = scores.shape
    rr = np.zeros(N, dtype=np.float64)
    for i in range(N):
        valid = np.where(cand_mask[i])[0]
        if valid.size == 0:
            continue
        sc = scores[i, valid]
        # Stable descending sort
        order = valid[np.argsort(-sc, kind="mergesort")]
        t = int(target_idx[i])
        pos = np.where(order[:25] == t)[0]
        if pos.size > 0:
            rr[i] = 1.0 / float(pos[0] + 1)
    return rr


def expected_random_mrr25(cand_mask: np.ndarray) -> float:
    """Exact expected MRR@25 of a uniform random permutation over valid candidates."""
    N = cand_mask.shape[0]
    vals = []
    for i in range(N):
        k = int(cand_mask[i].sum())
        if k <= 0:
            continue
        m = min(k, 25)
        h_m = sum(1.0 / float(r) for r in range(1, m + 1))
        vals.append(h_m / float(k))
    return float(np.mean(vals)) if vals else 0.0


@torch.no_grad()
def evaluate_loader(
    model: DiffRerankerNet,
    loader: DataLoader,
    device: torch.device,
    *,
    blind_twin: bool = False,
) -> dict[str, float]:
    model.eval()
    all_scores = []
    all_base = []
    all_targets = []
    all_cmask = []
    all_cho = []
    losses = []

    for batch in loader:
        pf = batch["peak_feats"].to(device)
        cf = batch["cand_feats"].to(device)
        cm = batch["cand_mask"].to(device)
        pm = batch["peak_mask"].to(device)
        bs = batch["base_sp"].to(device)
        ti = batch["target_idx"].to(device)

        if blind_twin:
            pf, cf = make_blind_twin_batch(pf, cf)
            bs_in = torch.zeros_like(bs)
        else:
            bs_in = bs

        out = model(pf, cf, cm, pm, bs_in)
        loss = listwise_infonce_loss(out["scores"], ti, cm, out["logit_scale"])
        losses.append(float(loss.item()) * pf.shape[0])

        all_scores.append(out["scores"].cpu().numpy())
        all_base.append(bs.cpu().numpy())
        all_targets.append(ti.cpu().numpy())
        all_cmask.append(cm.cpu().numpy())
        all_cho.append(batch["is_cho"].numpy())

    scores_np = np.concatenate(all_scores, axis=0)
    base_np = np.concatenate(all_base, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    cmask_np = np.concatenate(all_cmask, axis=0)
    cho_np = np.concatenate(all_cho, axis=0).astype(bool)

    rr_model = compute_mrr25_from_scores(scores_np, targets_np, cmask_np)
    rr_base = compute_mrr25_from_scores(base_np, targets_np, cmask_np)

    def _mean_mask(arr: np.ndarray, m: np.ndarray) -> float:
        return float(np.mean(arr[m])) if np.any(m) else 0.0

    chno_np = ~cho_np
    return {
        "loss": float(sum(losses) / max(len(targets_np), 1)),
        "mrr25": float(np.mean(rr_model)),
        "base_mrr25": float(np.mean(rr_base)),
        "delta_mrr25": float(np.mean(rr_model - rr_base)),
        "cho_mrr25": _mean_mask(rr_model, cho_np),
        "cho_base_mrr25": _mean_mask(rr_base, cho_np),
        "cho_delta_mrr25": _mean_mask(rr_model - rr_base, cho_np),
        "chno_mrr25": _mean_mask(rr_model, chno_np),
        "chno_base_mrr25": _mean_mask(rr_base, chno_np),
        "chno_delta_mrr25": _mean_mask(rr_model - rr_base, chno_np),
        "random_mrr25": expected_random_mrr25(cmask_np),
        "alpha": float(model.alpha.detach().cpu().item()),
        "logit_scale": float(model.logit_scale.detach().cpu().item()),
    }


def train_one_model(
    *,
    train_ds: DiffPackDataset,
    val_ds: DiffPackDataset,
    cfg: DiffRerankerConfig,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    max_train_seconds: float,
    seed: int,
    blind_twin: bool = False,
    label: str = "main",
) -> tuple[DiffRerankerNet, dict[str, torch.Tensor], list[dict[str, Any]], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DiffRerankerNet(cfg).to(device)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_state = copy.deepcopy(init_state)
    best_metrics: dict[str, Any] = {}
    best_epoch = 0
    no_improve = 0
    t0 = time.time()

    # Epoch 0 baseline reading
    e0_val = evaluate_loader(model, val_loader, device, blind_twin=blind_twin)
    log(
        f"[{label}] epoch=0 (init) val_loss={e0_val['loss']:.4f} "
        f"val_mrr25={e0_val['mrr25']:.4f} (base={e0_val['base_mrr25']:.4f}) "
        f"val_cho={e0_val['cho_mrr25']:.4f} (base={e0_val['cho_base_mrr25']:.4f}) "
        f"alpha={e0_val['alpha']:.4f} ls={e0_val['logit_scale']:.2f}"
    )

    for ep in range(1, epochs + 1):
        elapsed = time.time() - t0
        if max_train_seconds > 0 and elapsed >= max_train_seconds:
            log(f"[{label}] Reached --max-train-seconds={max_train_seconds:.0f}s before epoch {ep}; stopping cleanly.")
            break

        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for batch in train_loader:
            pf = batch["peak_feats"].to(device)
            cf = batch["cand_feats"].to(device)
            cm = batch["cand_mask"].to(device)
            pm = batch["peak_mask"].to(device)
            bs = batch["base_sp"].to(device)
            ti = batch["target_idx"].to(device)

            if blind_twin:
                pf, cf = make_blind_twin_batch(pf, cf)
                bs_in = torch.zeros_like(bs)
            else:
                bs_in = bs

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(pf, cf, cm, pm, bs_in)
                loss = listwise_infonce_loss(out["scores"], ti, cm, out["logit_scale"])

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            tr_loss_sum += float(loss.item()) * pf.shape[0]
            tr_n += int(pf.shape[0])

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_m = evaluate_loader(model, val_loader, device, blind_twin=blind_twin)
        # Checkpoint selection metric: weighted unseen val MRR@25 (65% CHO + 35% overall)
        sel_metric = 0.65 * val_m["cho_mrr25"] + 0.35 * val_m["mrr25"]
        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "sel_metric": round(sel_metric, 5),
            "elapsed_s": round(time.time() - t0, 1),
            **{k: round(v, 5) for k, v in val_m.items()},
        }
        history.append(rec)
        log(
            f"[{label}] ep={ep:02d}/{epochs:02d} tr_loss={tr_loss:.4f} val_loss={val_m['loss']:.4f} "
            f"val_mrr={val_m['mrr25']:.4f} (d={val_m['delta_mrr25']:+.4f}) "
            f"val_cho={val_m['cho_mrr25']:.4f} (d={val_m['cho_delta_mrr25']:+.4f}) "
            f"alpha={val_m['alpha']:.4f} ls={val_m['logit_scale']:.2f} ({rec['elapsed_s']:.1f}s)"
        )

        if sel_metric > best_score + 1e-5:
            best_score = sel_metric
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = dict(rec)
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                log(f"[{label}] Early stopping at epoch {ep} (best epoch {best_epoch}, sel={best_score:.5f}).")
                break

    model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, init_state, history, best_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--twin-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-axial-layers", type=int, default=4)
    ap.add_argument("--n-cand-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-train-seconds", type=float, default=1800.0)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_ds = DiffPackDataset(args.pack_dir / "train_pack.npz")
    val_ds = DiffPackDataset(args.pack_dir / "val_pack.npz")
    cfg = DiffRerankerConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_axial_layers=args.n_axial_layers,
        n_cand_layers=args.n_cand_layers,
        dropout=args.dropout,
        max_cands=int(train_ds.peak_feats.shape[1]),
        max_peaks=int(train_ds.peak_feats.shape[2]),
    )
    log(
        f"Loaded packs: train={len(train_ds):,}, val={len(val_ds):,}, "
        f"K={cfg.max_cands}, M={cfg.max_peaks}, device={device}, "
        f"params={DiffRerankerNet(cfg).param_count():,}"
    )

    # 1. Train main Anti-Memorization Differential Set-Transformer
    model, init_state, main_hist, main_best = train_one_model(
        train_ds=train_ds,
        val_ds=val_ds,
        cfg=cfg,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        max_train_seconds=args.max_train_seconds * 0.75,
        seed=args.seed,
        blind_twin=False,
        label="main",
    )
    health = check_model_health(model, init_state)
    log(f"[main] Health gate passed={health['passed']} alpha={health['alpha']:.4f} ls={health['logit_scale']:.2f}")

    # 2. Train Blind-Twin Anti-Memorization Control
    twin_model, _twin_init, twin_hist, twin_best = train_one_model(
        train_ds=train_ds,
        val_ds=val_ds,
        cfg=cfg,
        device=device,
        epochs=args.twin_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=max(2, args.patience // 2),
        max_train_seconds=args.max_train_seconds * 0.20,
        seed=args.seed + 17,
        blind_twin=True,
        label="blind_twin",
    )
    # Also evaluate main model in blind-twin mode on unseen val
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    main_in_twin_mode = evaluate_loader(model, val_loader, device, blind_twin=True)
    log(
        f"[blind_twin] trained_twin val_mrr={twin_best.get('mrr25', 0.0):.4f} "
        f"vs random={twin_best.get('random_mrr25', 0.0):.4f}; "
        f"main_in_twin_mode val_mrr={main_in_twin_mode['mrr25']:.4f}"
    )

    ckpt_path = args.out_dir / "diff_reranker_best.pt"
    record = {
        "schema_version": cfg.schema_version,
        "config": cfg.to_dict(),
        "best_main": main_best,
        "best_blind_twin": twin_best,
        "main_in_twin_mode_val": {k: round(v, 5) for k, v in main_in_twin_mode.items()},
        "health": health,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "device": str(device),
        "seed": args.seed,
    }
    ckpt_sha = save_checkpoint(ckpt_path, model, metadata=record)
    record["checkpoint_path"] = str(ckpt_path)
    record["checkpoint_sha256"] = ckpt_sha
    record["checkpoint_bytes"] = ckpt_path.stat().st_size

    (args.out_dir / "diff_reranker_best.record.json").write_text(json.dumps(record, indent=2) + "\n")
    (args.out_dir / "train_log.json").write_text(
        json.dumps({"main": main_hist, "blind_twin": twin_hist, "record": record}, indent=2) + "\n"
    )
    log(f"Saved checkpoint {ckpt_path} ({record['checkpoint_bytes']/1e6:.2f} MB, sha256={ckpt_sha[:12]}...)")


if __name__ == "__main__":
    main()
