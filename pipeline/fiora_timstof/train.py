"""Pure-PyTorch GPU/CPU trainer for FIORA-timsTOF v2 (~16M params, 256 frags).

Features:
  - Strict `e180 <= 22%` per-epoch batch cap (`--e180-frac 0.22`)
  - Non-e180 timsTOF / QTOF natural-product upweighting (boosted in final 6 epochs)
  - Conditioning dropout (`5%` adduct->unknown, `15%` instrument->unknown, `15%` CE->missing)
    guaranteeing gradient flow & non-zero trained norm on every conditioning embedding
  - Length-bucketed batching (jittered sort by `n_frags` -> batch slice -> batch shuffle)
    eliminating 256-fragment padding waste for ~2x faster A100 epochs with zero math change
  - Fast 4-thread collation prefetching + `pin_memory` on CUDA
  - `bf16` mixed precision on CUDA with `fp32` scatter-accelerated dual cosine+entropy loss
  - Cosine LR schedule + EMA weights + seamless resume (`--resume`) preserving init_snap & AdamW state
  - Writes `model_health.py`-compatible `.record.json` on every checkpoint
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.fiora_timstof.chemistry import MAX_FRAGS, MolCleavageGraph, featurize_molecule  # noqa: E402
from pipeline.fiora_timstof.model import (  # noqa: E402
    FioraTimsTOFConfig,
    FioraTimsTOFModel,
    batch_to_device,
    collate_graphs,
    compute_model_health,
    compute_spectral_loss,
    save_checkpoint,
    snapshot_init_weights,
)


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _feat_chunk(args_pair: tuple[list[str], int]) -> list[MolCleavageGraph | None]:
    smiles, max_frags = args_pair
    return [featurize_molecule(s, max_frags=max_frags) for s in smiles]


def precompute_mol_graphs(
    smiles_list: list[str],
    n_proc: int = 8,
    max_frags: int = MAX_FRAGS,
) -> list[MolCleavageGraph | None]:
    t0 = time.time()
    n = len(smiles_list)
    if n < 512 or n_proc <= 1:
        graphs = [featurize_molecule(s, max_frags=max_frags) for s in smiles_list]
    else:
        chunk_sz = max(1, (n + n_proc * 4 - 1) // (n_proc * 4))
        chunks = [(smiles_list[i : i + chunk_sz], max_frags) for i in range(0, n, chunk_sz)]
        graphs = []
        with ProcessPoolExecutor(max_workers=n_proc) as ex:
            for part in ex.map(_feat_chunk, chunks):
                graphs.extend(part)
    n_ok = sum(1 for g in graphs if g is not None)
    mean_f = float(np.mean([g.n_frags for g in graphs if g is not None])) if n_ok else 0.0
    _log(f"Precomputed {n_ok:,}/{n:,} MolCleavageGraphs (mean_frags={mean_f:.1f}) in {time.time() - t0:.1f}s")
    return graphs


def _collate_train_batch(
    spec_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[MolCleavageGraph | None],
    *,
    rng: np.random.Generator | None = None,
    adduct_drop: float = 0.05,
    inst_drop: float = 0.15,
    ce_drop: float = 0.15,
    sample_weights: np.ndarray | None = None,
    pin_memory: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    graphs: list[MolCleavageGraph] = []
    kept: list[int] = []
    for si in spec_indices:
        g = mol_graphs[int(sp["mol_idx"][si])]
        if g is not None:
            graphs.append(g)
            kept.append(int(si))
    if not kept:
        return None

    idx = np.asarray(kept, dtype=np.int64)
    B = len(idx)
    true_add = sp["adduct"][idx].astype(np.int64).copy()
    in_add = true_add.copy()
    inst = sp["instrument"][idx].astype(np.int64).copy()
    ck = sp["ce_kind"][idx].astype(np.int64).copy()
    cv = sp["ce_ev"][idx].astype(np.float32).copy()
    cmin = sp["ce_min"][idx].astype(np.float32).copy() if "ce_min" in sp else cv.copy()
    cmax = sp["ce_max"][idx].astype(np.float32).copy() if "ce_max" in sp else cv.copy()
    ckn = sp["ce_known"][idx].astype(np.bool_).copy()
    pmz = sp["prec_mz"][idx].astype(np.float32).copy()

    if rng is not None:
        if adduct_drop > 0.0:
            m = rng.random(B) < adduct_drop
            in_add[m] = 0
        if inst_drop > 0.0:
            m = rng.random(B) < inst_drop
            inst[m] = 0
        if ce_drop > 0.0:
            m = rng.random(B) < ce_drop
            ck[m] = 0
            cmin[m] = 0.0
            cv[m] = 0.0
            cmax[m] = 0.0
            ckn[m] = False

    batch = collate_graphs(
        graphs,
        adducts=in_add,
        instruments=inst,
        ce_kinds=ck,
        ce_mins=cmin,
        ce_evs=cv,
        ce_maxs=cmax,
        ce_knowns=ckn,
        precursor_mzs=pmz,
        carrier_adducts=true_add,
    )

    ptr = sp["peak_ptr"]
    pmz_all = sp["peak_mz"]
    pint_all = sp["peak_int"]
    lens = ptr[idx + 1] - ptr[idx]
    t_max = max(int(lens.max()), 1)
    true_mz = np.zeros((B, t_max), dtype=np.float32)
    true_int = np.zeros((B, t_max), dtype=np.float32)
    true_valid = np.zeros((B, t_max), dtype=np.bool_)
    for i, si in enumerate(idx):
        p0, p1 = int(ptr[si]), int(ptr[si + 1])
        L = p1 - p0
        if L > 0:
            true_mz[i, :L] = pmz_all[p0:p1]
            true_int[i, :L] = pint_all[p0:p1].astype(np.float32)
            true_valid[i, :L] = True

    sw = (
        np.asarray(sample_weights[idx], dtype=np.float32)
        if sample_weights is not None
        else np.ones(B, dtype=np.float32)
    )
    t_mz = torch.from_numpy(true_mz)
    t_in = torch.from_numpy(true_int)
    t_va = torch.from_numpy(true_valid)
    t_sw = torch.from_numpy(sw)
    if pin_memory:
        batch = {k: (v.pin_memory() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        t_mz, t_in, t_va, t_sw = t_mz.pin_memory(), t_in.pin_memory(), t_va.pin_memory(), t_sw.pin_memory()
    return batch, t_mz, t_in, t_va, t_sw


def _sample_epoch_indices(
    train_non_e180: np.ndarray,
    train_e180: np.ndarray,
    train_timstof_np: np.ndarray,
    *,
    e180_frac: float,
    timstof_np_repeat: int,
    rng: np.random.Generator,
    max_samples: int | None = None,
) -> np.ndarray:
    """Build epoch spectrum index list enforcing strict `e180 <= e180_frac` (<= 25%)."""
    parts = [train_non_e180]
    if timstof_np_repeat > 1 and len(train_timstof_np) > 0:
        parts.extend([train_timstof_np] * (timstof_np_repeat - 1))
    non_e180_pool = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    n_non = len(non_e180_pool)

    e180_cap = int(math.floor(n_non * (e180_frac / max(1.0 - e180_frac, 1e-6))))
    n_e180 = min(len(train_e180), e180_cap)
    if n_e180 > 0:
        e180_pick = rng.choice(train_e180, size=n_e180, replace=False)
        all_idx = np.concatenate([non_e180_pool, e180_pick])
    else:
        all_idx = non_e180_pool.copy()

    rng.shuffle(all_idx)
    if max_samples is not None and len(all_idx) > max_samples:
        all_idx = all_idx[:max_samples]
    return all_idx


def _make_length_bucketed_batches(
    ep_idx: np.ndarray,
    sp_mol_idx: np.ndarray,
    mol_n_frags: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Group similar `n_frags` molecules into batches with random jitter, then shuffle batch order."""
    if len(ep_idx) == 0:
        return []
    keys = mol_n_frags[sp_mol_idx[ep_idx]].astype(np.float32) + rng.uniform(-24.0, 24.0, size=len(ep_idx)).astype(np.float32)
    order = np.argsort(keys, kind="quicksort")
    sorted_idx = ep_idx[order]
    n_batches = (len(sorted_idx) + batch_size - 1) // batch_size
    chunks = [sorted_idx[b * batch_size : (b + 1) * batch_size] for b in range(n_batches)]
    b_perm = rng.permutation(len(chunks))
    return [chunks[int(i)] for i in b_perm]


@torch.no_grad()
def evaluate_val(
    model: FioraTimsTOFModel,
    val_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[MolCleavageGraph | None],
    mol_n_frags: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp: bool = True,
    max_val_samples: int = 20000,
) -> dict[str, float]:
    model.eval()
    amp_ok = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    idxs = val_indices[:max_val_samples]
    # Sort val indices by n_frags for fast evaluation
    if len(idxs) > 0:
        idxs = idxs[np.argsort(mol_n_frags[sp["mol_idx"][idxs]])]
    sums = {"loss": 0.0, "cos_sqrt_frag": 0.0, "ent_frag": 0.0, "cos_sqrt_full": 0.0, "ent_full": 0.0}
    n_tot = 0
    n_frag_tot = 0.0
    for s0 in range(0, len(idxs), batch_size):
        chunk = idxs[s0 : s0 + batch_size]
        packed = _collate_train_batch(chunk, sp, mol_graphs, rng=None, adduct_drop=0.0, inst_drop=0.0, ce_drop=0.0)
        if packed is None:
            continue
        batch, tmz, tint, tval, sw = packed
        bs = int(batch["batch_size"])
        batch = batch_to_device(batch, device)
        tmz, tint, tval, sw = tmz.to(device), tint.to(device), tval.to(device), sw.to(device)
        if amp_ok:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(batch)
        else:
            out = model(batch)
        _loss, m = compute_spectral_loss(out, tmz, tint, tval, sample_weight=sw)
        f_w = bs * float(m["frag_frac"])
        sums["loss"] += m["loss"] * bs
        sums["cos_sqrt_full"] += m["cos_sqrt_full"] * bs
        sums["ent_full"] += m["ent_full"] * bs
        sums["cos_sqrt_frag"] += m["cos_sqrt_frag"] * f_w
        sums["ent_frag"] += m["ent_frag"] * f_w
        n_tot += bs
        n_frag_tot += f_w
    return {
        "loss": sums["loss"] / max(n_tot, 1),
        "cos_sqrt_full": sums["cos_sqrt_full"] / max(n_tot, 1),
        "ent_full": sums["ent_full"] / max(n_tot, 1),
        "cos_sqrt_frag": sums["cos_sqrt_frag"] / max(n_frag_tot, 1e-6),
        "ent_frag": sums["ent_frag"] / max(n_frag_tot, 1e-6),
    }


def train(
    pack_dir: Path,
    out_dir: Path,
    *,
    epochs: int = 6,
    total_schedule_epochs: int = 30,
    batch_size: int = 512,
    lr: float = 8e-4,
    min_lr: float = 2e-5,
    weight_decay: float = 1e-4,
    e180_frac: float = 0.22,
    timstof_np_repeat: int = 2,
    final_np_boost_epochs: int = 6,
    ema_decay: float = 0.998,
    seed: int = 20261211,
    n_proc: int = 8,
    device_str: str = "auto",
    max_steps: int | None = None,
    max_epoch_samples: int | None = None,
    save_every: int = 6,
    resume_ckpt: Path | None = None,
    d_model: int = 352,
    d_frag: int = 320,
    n_struct_layers: int = 6,
    n_cond_layers: int = 2,
    n_frag_layers: int = 3,
    n_frag_heads: int = 8,
    max_frags: int = MAX_FRAGS,
) -> dict[str, Any]:
    assert e180_frac <= 0.25 + 1e-9, f"e180_frac must be <= 0.25, got {e180_frac}"
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    _log(f"Device: {device}, pack_dir: {pack_dir}, out_dir: {out_dir}")
    mols_df = pq.read_table(pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles", "is_val"]).to_pandas()
    mols_df = mols_df.sort_values("mol_idx").reset_index(drop=True)
    smiles_list = mols_df["canonical_smiles"].astype(str).tolist()
    mol_graphs = precompute_mol_graphs(smiles_list, n_proc=n_proc, max_frags=max_frags)
    mol_n_frags = np.array([g.n_frags if g is not None else 0 for g in mol_graphs], dtype=np.int32)

    npz = np.load(pack_dir / "spectra.npz", allow_pickle=False)
    sp = {k: npz[k] for k in npz.files}
    valid_mol = np.array([g is not None for g in mol_graphs], dtype=np.bool_)
    ok_spec = valid_mol[sp["mol_idx"]]

    is_val = sp["is_val"].astype(np.bool_) & ok_spec
    is_train = (~sp["is_val"].astype(np.bool_)) & ok_spec
    is_e180 = sp["is_e180"].astype(np.bool_)
    is_timstof_np = sp["is_timstof_np"].astype(np.bool_)

    train_non_e180 = np.flatnonzero(is_train & (~is_e180))
    train_e180 = np.flatnonzero(is_train & is_e180)
    train_timstof_np = np.flatnonzero(is_train & is_timstof_np)
    val_all = np.flatnonzero(is_val)
    val_non_e180 = np.flatnonzero(is_val & (~is_e180))

    # Mild inverse-fourth-root adduct weighting [0.75, 2.5] + timsTOF/QTOF NP boost
    add_train = sp["adduct"][is_train]
    add_counts = np.bincount(add_train, minlength=11).astype(np.float64)
    med_cnt = float(np.median(add_counts[add_counts > 0])) if (add_counts > 0).any() else 1.0
    add_w_lut = np.ones(11, dtype=np.float32)
    for aid in range(1, 11):
        if add_counts[aid] > 0:
            add_w_lut[aid] = float(np.clip((med_cnt / add_counts[aid]) ** 0.25, 0.75, 2.5))
    base_sw = add_w_lut[sp["adduct"]]
    is_qtof_or_tims_np = ((sp["instrument"] == 1) | (sp["instrument"] == 3)) & (~is_e180)
    base_sw = np.where(is_qtof_or_tims_np, base_sw * 1.25, base_sw).astype(np.float32)

    _log(
        f"Train spectra: non_e180={len(train_non_e180):,}, e180={len(train_e180):,}, "
        f"timstof_np={len(train_timstof_np):,} | Val: all={len(val_all):,}, non_e180={len(val_non_e180):,}"
    )

    cfg = FioraTimsTOFConfig(
        d_model=d_model,
        d_frag=d_frag,
        n_struct_layers=n_struct_layers,
        n_cond_layers=n_cond_layers,
        n_frag_layers=n_frag_layers,
        n_frag_heads=n_frag_heads,
        max_frags=max_frags,
    )
    model = FioraTimsTOFModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    _log(f"Model params: {n_params:,} ({n_params / 1e6:.2f}M)")

    init_snap_path = out_dir / "init_snap.pt"
    start_epoch = 0
    global_step = 0
    ema_state: dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))

    if resume_ckpt is not None:
        rp = Path(resume_ckpt)
        if not rp.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {rp}")
        ckpt = torch.load(rp, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(device)
        if "ema_state_dict" in ckpt:
            ema_state = {k: v.to(device) for k, v in ckpt["ema_state_dict"].items()}
        if "optimizer_state_dict" in ckpt:
            # PyTorch's AdamW.load_state_dict automatically casts exp_avg/exp_avg_sq to param device
            # while keeping `state["step"]` on CPU (preventing per-step CUDA syncs / device errors).
            opt.load_state_dict(ckpt["optimizer_state_dict"])
            _log("Restored AdamW optimizer state seamlessly from resume checkpoint.")
        meta_prev = ckpt.get("meta", {})
        start_epoch = int(meta_prev.get("epoch", 0))
        global_step = int(meta_prev.get("global_step", 0))
        history = list(meta_prev.get("history", []))
        if history:
            best_val_loss = min(float(r["val_loss"]) for r in history)
        prev_snap = rp.parent / "init_snap.pt"
        if "init_snap" in ckpt:
            init_snap = ckpt["init_snap"]
            if not init_snap_path.is_file():
                torch.save(init_snap, init_snap_path)
        elif prev_snap.is_file():
            init_snap = torch.load(prev_snap, map_location="cpu", weights_only=False)
            if not init_snap_path.is_file():
                torch.save(init_snap, init_snap_path)
        else:
            raise FileNotFoundError(
                f"Cannot resume without step-0 init_snap (neither embedded in {rp} nor sibling {prev_snap})"
            )
        _log(f"Resumed from {rp} at epoch={start_epoch}, global_step={global_step}, best_val_loss={best_val_loss:.5f}")
    else:
        init_snap = snapshot_init_weights(model)
        torch.save(init_snap, init_snap_path)
        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if ema_state is None:
        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Estimate total schedule steps for cosine decay
    est_non = len(train_non_e180) + max(0, timstof_np_repeat - 1) * len(train_timstof_np)
    est_epoch_samples = int(est_non / max(1.0 - e180_frac, 0.5))
    if max_epoch_samples is not None:
        est_epoch_samples = min(est_epoch_samples, max_epoch_samples)
    steps_per_epoch = max(1, est_epoch_samples // batch_size)
    total_steps = max_steps if max_steps is not None else max(1, total_schedule_epochs * steps_per_epoch)
    warmup_steps = max(10, int(0.03 * total_steps))

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_ok and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pin_mem = device.type == "cuda"

    stop_early = False
    end_epoch = start_epoch + epochs

    for ep in range(start_epoch + 1, end_epoch + 1):
        ep_t0 = time.time()
        rng = np.random.default_rng(seed + ep * 1009)
        in_final_boost = (total_schedule_epochs >= 15) and (ep > total_schedule_epochs - final_np_boost_epochs)
        rep = (timstof_np_repeat * 2) if in_final_boost else timstof_np_repeat
        ep_sw = np.where(is_qtof_or_tims_np, base_sw * 1.40, base_sw).astype(np.float32) if in_final_boost else base_sw
        ep_e180_frac = min(e180_frac, 0.18) if in_final_boost else e180_frac

        ep_idx = _sample_epoch_indices(
            train_non_e180,
            train_e180,
            train_timstof_np,
            e180_frac=ep_e180_frac,
            timstof_np_repeat=rep,
            rng=rng,
            max_samples=max_epoch_samples,
        )
        actual_e180_share = float(is_e180[ep_idx].mean()) if len(ep_idx) else 0.0
        assert actual_e180_share <= 0.2501, f"e180 cap violated: {actual_e180_share:.4f}"

        batch_chunks = _make_length_bucketed_batches(ep_idx, sp["mol_idx"], mol_n_frags, batch_size, rng)
        n_batches = len(batch_chunks)

        model.train()
        tr_sums = {"loss": 0.0, "cos_sqrt_frag": 0.0, "ent_frag": 0.0}
        tr_steps = 0

        def _prep_one(args_tuple):
            b_i, chunk = args_tuple
            brng = np.random.default_rng(seed + ep * 100003 + b_i)
            return _collate_train_batch(chunk, sp, mol_graphs, rng=brng, sample_weights=ep_sw, pin_memory=pin_mem)

        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = []
            max_prefetch = 8
            chunk_iter = iter(enumerate(batch_chunks))
            for _ in range(max_prefetch):
                try:
                    pending.append(pool.submit(_prep_one, next(chunk_iter)))
                except StopIteration:
                    break

            while pending:
                packed = pending.pop(0).result()
                try:
                    pending.append(pool.submit(_prep_one, next(chunk_iter)))
                except StopIteration:
                    pass
                if packed is None:
                    continue

                cur_lr = _lr_at(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                batch, tmz, tint, tval, sw = packed
                batch = batch_to_device(batch, device)
                tmz = tmz.to(device, non_blocking=True)
                tint = tint.to(device, non_blocking=True)
                tval = tval.to(device, non_blocking=True)
                sw = sw.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                if amp_ok:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        out = model(batch)
                    loss, m = compute_spectral_loss(out, tmz, tint, tval, sample_weight=sw)
                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                else:
                    out = model(batch)
                    loss, m = compute_spectral_loss(out, tmz, tint, tval, sample_weight=sw)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                global_step += 1
                tr_steps += 1
                for k in tr_sums:
                    tr_sums[k] += m[k]

                decay_eff = min(ema_decay, float(1 + global_step) / float(10 + global_step))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(decay_eff).add_(v.detach(), alpha=1.0 - decay_eff)
                        else:
                            ema_state[k].copy_(v.detach())

                if tr_steps % 250 == 0 or (max_steps is not None and global_step % 25 == 0):
                    _log(
                        f"  ep={ep} step={global_step} ({tr_steps}/{n_batches}) lr={cur_lr:.2e} "
                        f"loss={tr_sums['loss']/tr_steps:.4f} cos_f={tr_sums['cos_sqrt_frag']/tr_steps:.4f} "
                        f"ent_f={tr_sums['ent_frag']/tr_steps:.4f}"
                    )

                if max_steps is not None and global_step >= max_steps:
                    stop_early = True
                    break

        # Evaluate EMA weights on 5% IK14-disjoint val split
        raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
        val_m = evaluate_val(
            model,
            val_non_e180 if len(val_non_e180) > 0 else val_all,
            sp,
            mol_graphs,
            mol_n_frags,
            device=device,
            batch_size=min(batch_size, 256),
        )
        health = compute_model_health(model, init_snap)
        model.load_state_dict(raw_backup, strict=True)

        ep_sec = time.time() - ep_t0
        min_rel_l2 = min(health["rel_l2"].values())
        row = {
            "epoch": ep,
            "global_step": global_step,
            "seconds": round(ep_sec, 1),
            "e180_share": round(actual_e180_share, 4),
            "in_final_boost": in_final_boost,
            "train_loss": round(tr_sums["loss"] / max(tr_steps, 1), 5),
            "train_cos_frag": round(tr_sums["cos_sqrt_frag"] / max(tr_steps, 1), 5),
            "train_ent_frag": round(tr_sums["ent_frag"] / max(tr_steps, 1), 5),
            "val_loss": round(val_m["loss"], 5),
            "val_cos_frag": round(val_m["cos_sqrt_frag"], 5),
            "val_ent_frag": round(val_m["ent_frag"], 5),
            "val_cos_full": round(val_m["cos_sqrt_full"], 5),
            "min_rel_l2": round(min_rel_l2, 5),
        }
        history.append(row)
        _log(
            f"Epoch {ep}/{end_epoch} ({ep_sec:.1f}s, e180={actual_e180_share:.1%}): "
            f"tr_loss={row['train_loss']:.4f} tr_cos={row['train_cos_frag']:.4f} tr_ent={row['train_ent_frag']:.4f} | "
            f"val_loss={row['val_loss']:.4f} val_cos={row['val_cos_frag']:.4f} val_ent={row['val_ent_frag']:.4f} | "
            f"min_rel_l2={min_rel_l2:.4f}"
        )

        meta = {
            "epoch": ep,
            "global_step": global_step,
            "n_params": n_params,
            "e180_frac_cap": e180_frac,
            "seed": seed,
            "val_metrics": val_m,
            "history": history,
        }

        def _write_ckpt(name: str, *, include_opt: bool = False) -> Path:
            opt_sd = opt.state_dict() if include_opt else None
            snap_embed = init_snap if include_opt else None
            p = save_checkpoint(
                out_dir / f"{name}.pt",
                model,
                ema_state=ema_state,
                optimizer_state=opt_sd,
                init_snap=snap_embed,
                meta=meta,
            )
            rec = {
                **health,
                "checkpoint": p.name,
                "checkpoint_bytes": p.stat().st_size,
                "checkpoint_sha256": _sha256_file(p),
                "epoch": ep,
                "global_step": global_step,
                "n_params": n_params,
                "val_metrics": val_m,
            }
            (out_dir / f"{name}.record.json").write_text(json.dumps(rec, indent=2, sort_keys=True))
            return p

        _write_ckpt("fiora_timstof_last", include_opt=False)
        _write_ckpt("fiora_timstof_resume", include_opt=True)
        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            _write_ckpt("fiora_timstof_best", include_opt=False)
        if ep % save_every == 0 or ep == end_epoch or stop_early:
            _write_ckpt(f"fiora_timstof_ep{ep:02d}", include_opt=False)
        if stop_early:
            break

    summary = {
        "total_seconds": round(time.time() - t_start, 2),
        "epochs_completed": history[-1]["epoch"] if history else start_epoch,
        "global_step": global_step,
        "n_params": n_params,
        "best_val_loss": best_val_loss,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train FIORA-timsTOF v2 multi-cut bond-cleavage forward simulator.")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--total-schedule-epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--timstof-np-repeat", type=int, default=2)
    ap.add_argument("--final-np-boost-epochs", type=int, default=6)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-epoch-samples", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=6)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--d-model", type=int, default=352)
    ap.add_argument("--d-frag", type=int, default=320)
    ap.add_argument("--n-struct-layers", type=int, default=6)
    ap.add_argument("--n-cond-layers", type=int, default=2)
    ap.add_argument("--n-frag-layers", type=int, default=3)
    ap.add_argument("--n-frag-heads", type=int, default=8)
    ap.add_argument("--max-frags", type=int, default=MAX_FRAGS)
    args = ap.parse_args(argv)
    train(
        args.pack,
        args.out,
        epochs=args.epochs,
        total_schedule_epochs=args.total_schedule_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        e180_frac=args.e180_frac,
        timstof_np_repeat=args.timstof_np_repeat,
        final_np_boost_epochs=args.final_np_boost_epochs,
        n_proc=args.n_proc,
        device_str=args.device,
        max_steps=args.max_steps,
        max_epoch_samples=args.max_epoch_samples,
        save_every=args.save_every,
        resume_ckpt=args.resume,
        seed=args.seed,
        d_model=args.d_model,
        d_frag=args.d_frag,
        n_struct_layers=args.n_struct_layers,
        n_cond_layers=args.n_cond_layers,
        n_frag_layers=args.n_frag_layers,
        n_frag_heads=args.n_frag_heads,
        max_frags=args.max_frags,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
