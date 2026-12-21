"""Pure-PyTorch GPU/CPU trainer for `RingExo-Fwd v4` (~30.5M params, exact `0.0001 Da`).

Features:
  - Reuses verified 100% leak-free all-5-cohort Stage-1 pack (`allow_pickle=False`,
    zero CASMI / `sealed_1_3` / `final_slice_t1`)
  - Strict `e180 <= 25%` per-epoch cap (`--e180-frac 0.22` default)
  - Wave 25A real-`timsTOF` conditioning rule enforced in `dataset.load_stage1_pack`
  - 3-group differential LR (`cond_emb_fast=4.0x`, `cond_mlp_fast=2.0x`, `backbone=1.0x`)
    with zero WD on biases, LayerNorms, and embeddings so ALL 27/27 `TRACKED_MODULES`
    pass `pipeline/model_health.py` (`rel_l2 >= 0.01`, 0 clamped scalars)
  - Dual-Space Exact-Mass FP32 Loss (`0.70` Forward Peak + `0.30` Exact Neutral-Loss)
  - BF16/TF32 backbone autocast + FP32 heads + length-bucketed prefetch + immediate
    host-RAM release (`futs[bi] = None`) + peak GPU VRAM logging on first 5 batches
  - Device-resident `_foreach_lerp_` EMA weights (zero per-step GPU->CPU sync!) + cosine LR
    with linear warmup + `--resume` + `.record.json` on every ckpt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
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
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.ringexo_fwd.dataset import (  # noqa: E402
    HARD_E180_MAX_FRAC,
    collate_train_batch,
    load_stage1_pack,
    make_length_bucketed_batches,
    precompute_mol_graphs,
    sample_epoch_indices,
)
from pipeline.ringexo_fwd.featurizer import MAX_FRAGS, MAX_RINGS, RingExoGraph  # noqa: E402
from pipeline.ringexo_fwd.loss import compute_dual_space_loss  # noqa: E402
from pipeline.ringexo_fwd.model import (  # noqa: E402
    RingExoConfig,
    RingExoFwdModel,
    batch_to_device,
    compute_model_health,
    is_bf16_amp_supported,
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


class DeviceEMA:
    """Device-resident FP32 EMA updated in-place via `torch._foreach_lerp_` (zero per-step host sync!).

    Keeps EMA tensors on the training device (~120 MB for 30.5M params) and transfers to CPU
    ONLY when saving a checkpoint.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        init_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.device = device
        src = init_state if init_state is not None else model.state_dict()
        self.state: dict[str, torch.Tensor] = {}
        self._float_ema: list[torch.Tensor] = []
        self._float_model: list[torch.Tensor] = []
        self._other_keys: list[str] = []

        live_sd = model.state_dict()
        for k, live_v in live_sd.items():
            v_src = src[k]
            if live_v.is_floating_point():
                t_ema = v_src.detach().to(device=device, dtype=live_v.dtype).clone()
                self.state[k] = t_ema
                self._float_ema.append(t_ema)
                self._float_model.append(live_v)
            else:
                self.state[k] = v_src.detach().to(device=device).clone()
                self._other_keys.append(k)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, decay: float) -> None:
        """Vectorized in-place EMA update on `self.device` with ZERO GPU->CPU transfer."""
        if self._float_ema:
            # ema = ema + (1 - decay) * (model - ema) == decay * ema + (1 - decay) * model
            torch._foreach_lerp_(self._float_ema, self._float_model, 1.0 - float(decay))
        if self._other_keys:
            live_sd = model.state_dict()
            for k in self._other_keys:
                self.state[k].copy_(live_sd[k])

    @torch.no_grad()
    def swap_into(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Swap EMA weights into `model` directly on `self.device`; returns device-resident backup."""
        orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.state, strict=True)
        return orig

    @torch.no_grad()
    def restore(self, model: torch.nn.Module, orig: dict[str, torch.Tensor]) -> None:
        """Restore live training weights directly on `self.device`."""
        model.load_state_dict(orig, strict=True)

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        """Copy EMA state to CPU (called ONLY at checkpoint save time)."""
        return {k: v.detach().cpu() for k, v in self.state.items()}


class _SpecIndexDataset(Dataset):
    """Lightweight index-only Dataset for zero-GIL multiprocess `DataLoader` collation."""

    def __init__(self, n_spectra: int) -> None:
        self.n_spectra = int(n_spectra)

    def __len__(self) -> int:
        return self.n_spectra

    def __getitem__(self, idx: int) -> int:
        return int(idx)


class _MutableBatchSampler:
    """Mutable per-epoch length-bucketed batch sampler compatible with `persistent_workers=True`."""

    def __init__(self) -> None:
        self.batches: list[list[int]] = []

    def set_batches(self, batches: list[np.ndarray]) -> None:
        self.batches = [b.tolist() for b in batches]

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)


class _TrainBatchCollator:
    """Picklable/fork-safe collator for `DataLoader(..., num_workers=4, pin_memory=True, persistent_workers=True)`."""

    def __init__(
        self,
        sp: dict[str, np.ndarray],
        mol_graphs: list[RingExoGraph | None],
        sample_weights: np.ndarray | None,
        *,
        adduct_drop: float,
        inst_drop: float,
        ce_drop: float,
        base_seed: int,
    ) -> None:
        self.sp = sp
        self.mol_graphs = mol_graphs
        self.sample_weights = sample_weights
        self.adduct_drop = float(adduct_drop)
        self.inst_drop = float(inst_drop)
        self.ce_drop = float(ce_drop)
        self.base_seed = int(base_seed)
        self._rng: np.random.Generator | None = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            wi = torch.utils.data.get_worker_info()
            wid = wi.id if wi is not None else 0
            self._rng = np.random.default_rng(self.base_seed + 100003 * (wid + 1))
        return self._rng

    def __call__(
        self, batch_indices: list[int]
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        return collate_train_batch(
            np.asarray(batch_indices, dtype=np.int64),
            self.sp,
            self.mol_graphs,
            rng=self._get_rng(),
            adduct_drop=self.adduct_drop,
            inst_drop=self.inst_drop,
            ce_drop=self.ce_drop,
            sample_weights=self.sample_weights,
            pin_memory=False,  # Handled cleanly by DataLoader's single pin_memory thread (zero cudaHostAlloc lock storm!)
        )


def _dl_worker_init(_worker_id: int) -> None:
    """Keep forked DataLoader workers single-threaded so OpenMP never oversubscribes CPU."""
    torch.set_num_threads(1)


def build_train_dataloader(
    sp: dict[str, np.ndarray],
    mol_graphs: list[RingExoGraph | None],
    sample_weights: np.ndarray | None,
    *,
    adduct_drop: float,
    inst_drop: float,
    ce_drop: float,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> tuple[DataLoader, _MutableBatchSampler]:
    """Create a persistent-worker `DataLoader` (fork zero-copy on Linux, zero GIL/CUDA-pin contention)."""
    ds = _SpecIndexDataset(len(sp["mol_idx"]))
    sampler = _MutableBatchSampler()
    collator = _TrainBatchCollator(
        sp,
        mol_graphs,
        sample_weights,
        adduct_drop=adduct_drop,
        inst_drop=inst_drop,
        ce_drop=ce_drop,
        base_seed=seed,
    )
    nw = max(0, int(num_workers))
    dl_kwargs: dict[str, Any] = {
        "batch_sampler": sampler,
        "collate_fn": collator,
        "num_workers": nw,
        "pin_memory": bool(pin_memory),
    }
    if nw > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 2
        dl_kwargs["worker_init_fn"] = _dl_worker_init
        if sys.platform.startswith("linux"):
            dl_kwargs["multiprocessing_context"] = "fork"
    return DataLoader(ds, **dl_kwargs), sampler


def build_optimizer_param_groups(
    model: RingExoFwdModel,
    *,
    lr: float,
    cond_emb_lr_mult: float = 4.0,
    cond_mlp_lr_mult: float = 2.0,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Build differential LR param groups (zero WD on biases, LayerNorms, and embeddings)."""
    emb_fast: list[torch.nn.Parameter] = []
    mlp_decay: list[torch.nn.Parameter] = []
    mlp_nodecay: list[torch.nn.Parameter] = []
    bb_decay: list[torch.nn.Parameter] = []
    bb_nodecay: list[torch.nn.Parameter] = []

    emb_prefixes = (
        "cond_enc.adduct_emb.",
        "cond_enc.instrument_emb.",
        "cond_enc.ce_kind_emb.",
        "cond_enc.polarity_emb.",
        "nl_pair_bias.",
        "frag_type_emb.",
        "loss_id_emb.",
        "loss_attn_emb.",
        "n_cuts_emb.",
        "n_ring_cuts_emb.",
        "node_enc.embs.",
        "edge_enc.embs.",
        "lg_enc.embs.",
        "ring_enc.embs.",
    )
    mlp_prefixes = (
        "cond_enc.",
        "global_vnode",
        "global_cond_proj.",
        "ring_cond_proj.",
        "frag_pool_gate.",
        "node_enc.",
        "edge_enc.",
        "lg_enc.",
        "ring_enc.",
    )

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower()) or (name == "global_vnode")
        if name.startswith(emb_prefixes):
            emb_fast.append(p)
        elif name.startswith(mlp_prefixes):
            (mlp_nodecay if is_nodecay else mlp_decay).append(p)
        else:
            (bb_nodecay if is_nodecay else bb_decay).append(p)

    groups: list[dict[str, Any]] = []
    if bb_decay:
        groups.append({"name": "backbone_decay", "params": bb_decay, "lr": float(lr), "lr_mult": 1.0, "weight_decay": float(weight_decay)})
    if bb_nodecay:
        groups.append({"name": "backbone_nodecay", "params": bb_nodecay, "lr": float(lr), "lr_mult": 1.0, "weight_decay": 0.0})
    if mlp_decay:
        groups.append({"name": "cond_mlp_decay", "params": mlp_decay, "lr": float(lr) * float(cond_mlp_lr_mult), "lr_mult": float(cond_mlp_lr_mult), "weight_decay": float(weight_decay)})
    if mlp_nodecay:
        groups.append({"name": "cond_mlp_nodecay", "params": mlp_nodecay, "lr": float(lr) * float(cond_mlp_lr_mult), "lr_mult": float(cond_mlp_lr_mult), "weight_decay": 0.0})
    if emb_fast:
        groups.append({"name": "cond_emb_fast", "params": emb_fast, "lr": float(lr) * float(cond_emb_lr_mult), "lr_mult": float(cond_emb_lr_mult), "weight_decay": 0.0})

    n_listed = sum(len(g["params"]) for g in groups)
    n_total = sum(1 for p in model.parameters() if p.requires_grad)
    assert n_listed == n_total, f"Param group mismatch: {n_listed} vs {n_total}"
    return groups


@torch.no_grad()
def evaluate_split(
    model: RingExoFwdModel,
    spec_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[RingExoGraph | None],
    mol_n_frags: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 128,
    use_amp: bool = True,
    max_samples: int = 6000,
    fwd_weight: float = 0.70,
    nl_weight: float = 0.30,
) -> dict[str, float]:
    """Evaluate dual-space forward + neutral-loss metrics on an index slice."""
    model.eval()
    if len(spec_indices) == 0:
        return {"n": 0, "loss": 1.0, "hybrid_frag": 0.0, "hybrid_nl": 0.0, "dual_hybrid": 0.0}
    idx_use = spec_indices
    if max_samples > 0 and len(idx_use) > max_samples:
        step = len(idx_use) / float(max_samples)
        idx_use = idx_use[np.floor(np.arange(max_samples) * step).astype(np.int64)]

    batches = make_length_bucketed_batches(idx_use, sp["mol_idx"], mol_n_frags, batch_size=batch_size, rng=None)
    amp_ok = bool(use_amp and is_bf16_amp_supported(device))
    amp_dtype = torch.bfloat16

    sums = {
        "loss": 0.0,
        "cos_sqrt_frag": 0.0,
        "ent_frag": 0.0,
        "cos_sqrt_nl": 0.0,
        "ent_nl": 0.0,
        "cos_sqrt_full": 0.0,
        "ent_full": 0.0,
    }
    n_tot = 0
    for b_idx in batches:
        packed = collate_train_batch(
            b_idx, sp, mol_graphs, rng=None, adduct_drop=0.0, inst_drop=0.0, ce_drop=0.0, pin_memory=False
        )
        if packed is None:
            continue
        batch, t_mz, t_in, t_va, t_sw = packed
        batch = batch_to_device(batch, device)
        t_mz, t_in, t_va, t_sw = t_mz.to(device), t_in.to(device), t_va.to(device), t_sw.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_ok):
            out = model(batch)
        _loss, m = compute_dual_space_loss(
            out, t_mz, t_in, t_va, sample_weight=t_sw, fwd_weight=fwd_weight, nl_weight=nl_weight
        )
        bs = int(batch["batch_size"])
        for k in sums:
            sums[k] += m[k] * bs
        n_tot += bs

    if n_tot == 0:
        return {"n": 0, "loss": 1.0, "hybrid_frag": 0.0, "hybrid_nl": 0.0, "dual_hybrid": 0.0}
    res = {k: round(v / n_tot, 5) for k, v in sums.items()}
    hyb_frag = 0.5 * (res["cos_sqrt_frag"] + res["ent_frag"])
    hyb_nl = 0.5 * (res["cos_sqrt_nl"] + res["ent_nl"])
    res["n"] = n_tot
    res["hybrid_frag"] = round(hyb_frag, 5)
    res["hybrid_nl"] = round(hyb_nl, 5)
    res["dual_hybrid"] = round(float(fwd_weight) * hyb_frag + float(nl_weight) * hyb_nl, 5)
    return res


def _write_record_json(
    ckpt_path: Path,
    model: RingExoFwdModel,
    init_snap: dict[str, dict[str, torch.Tensor]],
    *,
    meta: dict[str, Any],
) -> tuple[Path, dict[str, Any], list[str]]:
    health = compute_model_health(model, init_snap)
    rec: dict[str, Any] = {
        "schema_version": "ringexo_fwd_record/v4",
        "checkpoint": str(ckpt_path.name),
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "checkpoint_bytes": int(ckpt_path.stat().st_size),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "meta": meta,
        **health,
    }
    rec_path = ckpt_path.with_suffix(".record.json")
    tmp = rec_path.with_suffix(".record.json.tmp")
    tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(rec_path)
    failures = MH.check_record(rec)
    return rec_path, rec, failures


def train_ringexo(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))

    if float(args.e180_frac) > HARD_E180_MAX_FRAC + 1e-9:
        raise ValueError(f"--e180-frac={args.e180_frac} violates hard cap <= {HARD_E180_MAX_FRAC}")

    smiles, sp = load_stage1_pack(Path(args.pack), log_fn=_log)
    is_val = sp["is_val"].astype(bool)
    is_e180 = sp["is_e180"].astype(bool)
    train_non = np.flatnonzero((~is_val) & (~is_e180))
    train_e180 = np.flatnonzero((~is_val) & is_e180)
    val_non = np.flatnonzero(is_val & (~is_e180))
    val_e180 = np.flatnonzero(is_val & is_e180)

    # Optional smoke subset mode (for fast local CPU verification)
    if args.max_mols_smoke > 0:
        keep_mols = np.arange(min(int(args.max_mols_smoke), len(smiles)), dtype=np.int64)
        keep_set = set(keep_mols.tolist())
        mol_graphs_raw = precompute_mol_graphs(
            [smiles[i] for i in keep_mols],
            n_proc=max(1, min(int(args.n_proc), 4)),
            max_frags=int(args.max_frags),
            max_rings=int(args.max_rings),
            log_fn=_log,
        )
        mol_graphs: list[RingExoGraph | None] = [None] * len(smiles)
        for i, g in zip(keep_mols, mol_graphs_raw):
            mol_graphs[int(i)] = g
        in_smoke = np.isin(sp["mol_idx"], keep_mols)
        train_non = train_non[in_smoke[train_non]]
        train_e180 = train_e180[in_smoke[train_e180]]
        val_non = val_non[in_smoke[val_non]]
        val_e180 = val_e180[in_smoke[val_e180]]
        if len(train_non) == 0:
            train_non = np.flatnonzero(in_smoke)
    else:
        mol_graphs = precompute_mol_graphs(
            smiles,
            n_proc=int(args.n_proc),
            max_frags=int(args.max_frags),
            max_rings=int(args.max_rings),
            log_fn=_log,
        )

    mol_ok = np.array([g is not None for g in mol_graphs], dtype=bool)
    mol_n_frags = np.array([g.n_frags if g is not None else 0 for g in mol_graphs], dtype=np.int32)
    train_non = train_non[mol_ok[sp["mol_idx"][train_non]]]
    train_e180 = train_e180[mol_ok[sp["mol_idx"][train_e180]]]
    val_non = val_non[mol_ok[sp["mol_idx"][val_non]]]
    val_e180 = val_e180[mol_ok[sp["mol_idx"][val_e180]]]

    # Optional MetaSci zero-shot diagnostic holdout
    ms_sp: dict[str, np.ndarray] | None = None
    ms_graphs: list[RingExoGraph | None] | None = None
    ms_nf: np.ndarray | None = None
    ms_path = Path(args.pack) / "metasci_zs.npz"
    if args.max_mols_smoke == 0 and ms_path.is_file():
        ms_mols = pq.read_table(Path(args.pack) / "metasci_zs_molecules.parquet", columns=["mol_idx", "canonical_smiles"]).to_pandas()
        ms_mols = ms_mols.sort_values("mol_idx").reset_index(drop=True)
        ms_graphs = precompute_mol_graphs(
            ms_mols["canonical_smiles"].astype(str).tolist(),
            n_proc=1,
            max_frags=int(args.max_frags),
            max_rings=int(args.max_rings),
        )
        ms_nf = np.array([g.n_frags if g is not None else 0 for g in ms_graphs], dtype=np.int32)
        with np.load(ms_path, allow_pickle=False) as mnpz:
            ms_sp = {k: mnpz[k].copy() for k in mnpz.files}

    # Inverse-sqrt per-molecule frequency sample weights so abundant molecules don't dominate
    mol_counts = np.bincount(sp["mol_idx"][np.concatenate([train_non, train_e180])], minlength=len(smiles))
    sample_weights = (1.0 / np.sqrt(np.maximum(mol_counts[sp["mol_idx"]], 1.0))).astype(np.float32)

    cfg = RingExoConfig(
        max_frags=int(args.max_frags),
        max_rings=int(args.max_rings),
        dropout=float(args.dropout),
    )
    model = RingExoFwdModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    _log(
        f"Initialized RingExoFwdModel: {n_params:,} params on {device} | "
        f"train_non={len(train_non):,}, train_e180={len(train_e180):,}, "
        f"val_non={len(val_non):,}, val_e180={len(val_e180):,}"
    )

    param_groups = build_optimizer_param_groups(
        model,
        lr=float(args.lr),
        cond_emb_lr_mult=float(args.cond_emb_lr_mult),
        cond_mlp_lr_mult=float(args.cond_mlp_lr_mult),
        weight_decay=float(args.weight_decay),
    )
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    start_epoch = 0
    global_step = 0
    best_val_score = -1.0
    history: list[dict[str, Any]] = []

    if args.resume is not None and Path(args.resume).is_file():
        ckpt = torch.load(Path(args.resume), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state_dict"])
        ema = DeviceEMA(model, device=device, init_state=ckpt.get("ema_state_dict", ckpt["state_dict"]))
        init_snap = ckpt["init_snap"]
        meta_prev = ckpt.get("meta", {})
        start_epoch = int(meta_prev.get("epoch", 0))
        global_step = int(meta_prev.get("global_step", 0))
        best_val_score = float(meta_prev.get("best_val_score", -1.0))
        history = list(meta_prev.get("history", []))
        _log(f"Resumed from {args.resume} (epoch={start_epoch}, step={global_step}, best_val={best_val_score:.5f})")
    else:
        init_snap = snapshot_init_weights(model)
        ema = DeviceEMA(model, device=device)

    start_step = int(global_step)
    total_sched_epochs = max(int(args.total_schedule_epochs), start_epoch + int(args.epochs))
    end_epoch = start_epoch + int(args.epochs)
    est_ep_samples = int(args.max_epoch_samples) if args.max_epoch_samples > 0 else (
        len(train_non) + min(len(train_e180), int(len(train_non) * args.e180_frac / max(1.0 - args.e180_frac, 1e-6)))
    )
    steps_per_ep = max(1, math.ceil(est_ep_samples / max(int(args.batch_size), 1)))
    warmup_epochs = float(args.warmup_frac) * float(total_sched_epochs)
    warmup_steps = max(10, int(args.warmup_frac * total_sched_epochs * steps_per_ep))
    if args.max_mols_smoke > 0:
        warmup_steps = min(warmup_steps, 5)

    amp_ok = bool((not args.no_amp) and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_ok and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pin_mem = device.type == "cuda"
    ema_decay = float(args.ema_decay)

    def _lr_scale(step_i: int) -> float:
        # Epoch-continuous cosine schedule so resuming across different batch sizes (e.g. L4 bs=96 -> 144 / A100 bs=192)
        # has ZERO LR discontinuity!
        if start_epoch == 0 and step_i < warmup_steps:
            return float(step_i + 1) / float(max(warmup_steps, 1))
        cur_ep = float(start_epoch) + float(max(0, step_i - start_step)) / float(steps_per_ep)
        if cur_ep < warmup_epochs:
            return max(1e-3, cur_ep / max(warmup_epochs, 1e-6))
        prog = min(1.0, max(0.0, (cur_ep - warmup_epochs) / max(float(total_sched_epochs) - warmup_epochs, 1e-6)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    vram_logged = False
    dl_workers = int(args.num_workers) if (device.type == "cuda" and args.max_mols_smoke == 0) else 0
    train_loader, batch_sampler = build_train_dataloader(
        sp,
        mol_graphs,
        sample_weights,
        adduct_drop=float(args.adduct_drop),
        inst_drop=float(args.inst_drop),
        ce_drop=float(args.ce_drop),
        seed=int(args.seed),
        num_workers=dl_workers,
        pin_memory=pin_mem,
    )
    for ep in range(start_epoch + 1, end_epoch + 1):
        t_ep = time.time()
        rng_ep = np.random.default_rng(int(args.seed) + 10007 * ep)
        ep_idx = sample_epoch_indices(
            train_non,
            train_e180,
            e180_frac=float(args.e180_frac),
            rng=rng_ep,
            max_samples=(int(args.max_epoch_samples) if args.max_epoch_samples > 0 else None),
        )
        batches = make_length_bucketed_batches(
            ep_idx, sp["mol_idx"], mol_n_frags, batch_size=int(args.batch_size), rng=rng_ep
        )
        batch_sampler.set_batches(batches)

        model.train()
        tr_loss_sum = 0.0
        tr_fwd_sum = 0.0
        tr_nl_sum = 0.0
        tr_n = 0

        for bi, packed in enumerate(train_loader):
            if packed is None:
                continue
            batch, t_mz, t_in, t_va, t_sw = packed
            batch = batch_to_device(batch, device)
            t_mz = t_mz.to(device, non_blocking=True)
            t_in = t_in.to(device, non_blocking=True)
            t_va = t_va.to(device, non_blocking=True)
            t_sw = t_sw.to(device, non_blocking=True)

            lrs = _lr_scale(global_step)
            for g in opt.param_groups:
                g["lr"] = float(args.lr) * float(g["lr_mult"]) * lrs

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_ok):
                out = model(batch)
            loss, m = compute_dual_space_loss(
                out,
                t_mz,
                t_in,
                t_va,
                sample_weight=t_sw,
                fwd_weight=float(args.fwd_weight),
                nl_weight=float(args.nl_weight),
            )
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                opt.step()

            # Vectorized device-resident EMA update via `torch._foreach_lerp_` (ZERO GPU->CPU sync!)
            global_step += 1
            eff_ema = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
            ema.update(model, eff_ema)

            bs = int(batch["batch_size"])
            tr_loss_sum += m["loss"] * bs
            tr_fwd_sum += 0.5 * (m["cos_sqrt_frag"] + m["ent_frag"]) * bs
            tr_nl_sum += 0.5 * (m["cos_sqrt_nl"] + m["ent_nl"]) * bs
            tr_n += bs

            if device.type == "cuda" and (not vram_logged) and bi == min(4, len(batches) - 1):
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                _log(f"Peak GPU VRAM after first {bi + 1} batches: {peak_gb:.2f} GB")
                vram_logged = True

        tr_loss = tr_loss_sum / max(tr_n, 1)
        tr_fwd = tr_fwd_sum / max(tr_n, 1)
        tr_nl = tr_nl_sum / max(tr_n, 1)

        # Evaluate EMA model on internal validation splits (swap directly on device!)
        orig_sd = ema.swap_into(model)
        val_non_m = evaluate_split(
            model, val_non, sp, mol_graphs, mol_n_frags,
            device=device, batch_size=int(args.batch_size), use_amp=amp_ok,
            max_samples=int(args.val_max_samples),
            fwd_weight=float(args.fwd_weight), nl_weight=float(args.nl_weight),
        )
        val_e180_m = evaluate_split(
            model, val_e180, sp, mol_graphs, mol_n_frags,
            device=device, batch_size=int(args.batch_size), use_amp=amp_ok,
            max_samples=min(2000, int(args.val_max_samples)),
            fwd_weight=float(args.fwd_weight), nl_weight=float(args.nl_weight),
        ) if len(val_e180) else {"n": 0, "dual_hybrid": 0.0, "hybrid_frag": 0.0, "hybrid_nl": 0.0}
        ms_m = (
            evaluate_split(
                model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs, ms_nf,
                device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]),
                fwd_weight=float(args.fwd_weight), nl_weight=float(args.nl_weight),
            )
            if (ms_sp is not None and ms_graphs is not None and ms_nf is not None)
            else None
        )

        # Compute model health on EMA model before restoring training weights
        ema_health_fail: list[str] = []
        ep_score = float(val_non_m["dual_hybrid"]) if val_non_m.get("n", 0) > 0 else float(1.0 - tr_loss)
        is_best = ep_score > best_val_score
        if is_best:
            best_val_score = ep_score

        ep_rec = {
            "epoch": ep,
            "global_step": global_step,
            "elapsed_s": round(time.time() - t_ep, 1),
            "train_n": tr_n,
            "train_loss": round(tr_loss, 5),
            "train_fwd_hybrid": round(tr_fwd, 5),
            "train_nl_hybrid": round(tr_nl, 5),
            "val_non_e180": val_non_m,
            "val_e180": val_e180_m,
            "metasci_zs": ms_m,
            "is_best": is_best,
        }
        history.append(ep_rec)

        meta_ckpt = {
            "epoch": ep,
            "global_step": global_step,
            "best_val_score": best_val_score,
            "train_loss": round(tr_loss, 5),
            "val_non_e180": val_non_m,
            "val_e180": val_e180_m,
            "metasci_zs": ms_m,
            "e180_frac": float(args.e180_frac),
            "fwd_weight": float(args.fwd_weight),
            "nl_weight": float(args.nl_weight),
        }

        # Copy EMA tensors to CPU ONCE per epoch for checkpoint saving
        ema_cpu = ema.cpu_state_dict()
        if is_best:
            best_p = save_checkpoint(out_dir / "ringexo_v4_best.pt", model, ema_state=ema_cpu, meta=meta_ckpt)
            _, _, ema_health_fail = _write_record_json(best_p, model, init_snap, meta=meta_ckpt)

        if (args.save_every > 0 and ep % int(args.save_every) == 0) or ep == end_epoch:
            ep_p = save_checkpoint(out_dir / f"ringexo_v4_ep{ep:02d}.pt", model, ema_state=ema_cpu, meta=meta_ckpt)
            _, _, ema_health_fail = _write_record_json(ep_p, model, init_snap, meta=meta_ckpt)

        if ep == end_epoch:
            last_p = save_checkpoint(out_dir / "ringexo_v4_last.pt", model, ema_state=ema_cpu, meta=meta_ckpt)
            _, _, ema_health_fail = _write_record_json(last_p, model, init_snap, meta=meta_ckpt)

        # Restore live training weights directly on device and save resume checkpoint
        ema.restore(model, orig_sd)
        del orig_sd
        save_checkpoint(
            out_dir / "ringexo_v4_resume.pt",
            model,
            ema_state=ema_cpu,
            optimizer_state=opt.state_dict(),
            init_snap=init_snap,
            meta={**meta_ckpt, "history": history},
        )

        ms_str = f" | MetaSci={ms_m['hybrid_frag']:.4f}" if ms_m else ""
        _log(
            f"Ep {ep:02d}/{end_epoch:02d} ({ep_rec['elapsed_s']:.1f}s, step={global_step}) "
            f"tr_loss={tr_loss:.4f} (fwd={tr_fwd:.4f}, nl={tr_nl:.4f}) | "
            f"val_non fwd={val_non_m['hybrid_frag']:.4f} nl={val_non_m['hybrid_nl']:.4f} "
            f"dual={val_non_m['dual_hybrid']:.4f}{ms_str} | mh_fails={len(ema_health_fail)}"
            + (" *BEST*" if is_best else "")
        )

    summary = {
        "schema_version": "ringexo_v4_train_summary/v1",
        "n_params": int(n_params),
        "epochs_completed": end_epoch,
        "global_step": global_step,
        "best_val_score": round(best_val_score, 5),
        "total_elapsed_s": round(time.time() - t_start, 1),
        "device": str(device),
        "history": history,
    }
    sum_p = out_dir / "train_summary.json"
    tmp_s = sum_p.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_s.replace(sum_p)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train RingExo-Fwd v4 (Wave 31A).")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--total-schedule-epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--cond-emb-lr-mult", type=float, default=4.0)
    ap.add_argument("--cond-mlp-lr-mult", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--fwd-weight", type=float, default=0.70)
    ap.add_argument("--nl-weight", type=float, default=0.30)
    ap.add_argument("--adduct-drop", type=float, default=0.05)
    ap.add_argument("--inst-drop", type=float, default=0.15)
    ap.add_argument("--ce-drop", type=float, default=0.15)
    ap.add_argument("--max-epoch-samples", type=int, default=384000)
    ap.add_argument("--val-max-samples", type=int, default=6000)
    ap.add_argument("--max-frags", type=int, default=MAX_FRAGS)
    ap.add_argument("--max-rings", type=int, default=MAX_RINGS)
    ap.add_argument("--save-every", type=int, default=6)
    ap.add_argument("--n-proc", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--max-mols-smoke", type=int, default=0)
    args = ap.parse_args(argv)
    train_ringexo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
