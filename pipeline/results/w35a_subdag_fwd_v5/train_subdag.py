#!/usr/bin/env python3
"""Pure-PyTorch GPU/CPU trainer for Wave 35A (`SubDAG-512`, ~25.3M params, exact `0.0001 Da`).

High-throughput & Stage-1.5-baked training features:
  - Verified 100% leak-free all-5-cohort Stage-1 pack (`260,388` mols / `1,401,088` real spectra,
    0 stored AND 0 recomputed RDKit IK14 overlap with `dev04`, `MetaSci ZS`, `final_slice_t1`).
  - Zero-pickle `/tmp` CSR graph cache (`allow_pickle=False`) built once across `n_proc` workers
    and reused instantaneously across Ep 6 -> Ep 7..16 resume.
  - Stage-1.5 learnings baked in from Epoch 1:
      * Strict `e180 <= 25%` cap (`--e180-frac 0.22`),
      * Wave 25A real-`timsTOF` remap (`non-e180 missing-CE timsTOF -> QTOF`),
      * Mild `[M+Na]+`/`[M+K]+` (`1.8x`) and `>500 Da` (`1.5x`) sample weighting from Ep 1!
  - `DeviceEMA` on GPU + zero per-step `.item()` GPU->CPU syncs + persistent thread prefetch pool
    + length-bucketed batching by `n_frags` + vectorized `torch.searchsorted` exact dual + NL loss.
  - Saves `weights_only=True` checkpoints (`subdag_best.pt`, `subdag_last.pt`, plus separate
    `trainer_state.pt` for exact optimizer/LR/EMA resume from Ep 6 -> Ep 7..16!) and companion
    `.record.json` verified via `pipeline/model_health.py`.
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5.dag_chemistry import (  # noqa: E402
    ADDUCT_POLARITY,
    INSTRUMENT_TO_ID,
    MAX_FRAGS,
    SubDAGGraph,
    featurize_subdag,
    load_subdag_cache_npz,
    save_subdag_cache_npz,
)
from pipeline.results.w35a_subdag_fwd_v5.model_subdag import (  # noqa: E402
    SubDAGConfig,
    SubDAGModel,
    batch_to_device,
    collate_subdag_graphs,
    compute_model_health,
    compute_subdag_spectral_loss,
    load_checkpoint,
    save_checkpoint,
    snapshot_init_weights,
)

HARD_E180_MAX_FRAC = 0.25


def _log(*a: Any) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _feat_chunk(args_pair: tuple[list[str], int]) -> list[SubDAGGraph | None]:
    smis, mf = args_pair
    return [featurize_subdag(s, max_frags=mf) for s in smis]


def build_or_load_subdag_graphs(
    smiles_list: list[str],
    cache_path: Path | None,
    *,
    n_proc: int = 12,
    max_frags: int = MAX_FRAGS,
    active_indices: np.ndarray | None = None,
) -> list[SubDAGGraph | None]:
    t0 = time.perf_counter()
    if cache_path is not None and cache_path.is_file():
        gs = load_subdag_cache_npz(cache_path, smiles_list)
        if len(gs) == len(smiles_list):
            n_ok = sum(1 for g in gs if g is not None)
            _log(f"Loaded zero-pickle SubDAG cache {cache_path.name}: {n_ok:,}/{len(gs):,} in {time.perf_counter()-t0:.1f}s")
            return gs

    n = len(smiles_list)
    _log(f"Building SubDAG graphs (host_vCPUs={os.cpu_count()}, workers={n_proc}, total={n:,})...")
    if active_indices is not None:
        act = sorted(set(int(i) for i in active_indices))
        act_smis = [smiles_list[i] for i in act]
        if n_proc <= 1 or len(act) < 256:
            part_gs = _feat_chunk((act_smis, max_frags))
        else:
            csz = max(1, (len(act) + n_proc * 4 - 1) // (n_proc * 4))
            chunks = [(act_smis[i : i + csz], max_frags) for i in range(0, len(act), csz)]
            part_gs = []
            with ProcessPoolExecutor(max_workers=n_proc) as ex:
                for p in ex.map(_feat_chunk, chunks):
                    part_gs.extend(p)
        graphs: list[SubDAGGraph | None] = [None] * n
        for idx, g in zip(act, part_gs):
            graphs[idx] = g
    else:
        if n_proc <= 1 or n < 512:
            graphs = _feat_chunk((smiles_list, max_frags))
        else:
            csz = max(1, (n + n_proc * 4 - 1) // (n_proc * 4))
            chunks = [(smiles_list[i : i + csz], max_frags) for i in range(0, n, csz)]
            graphs = []
            with ProcessPoolExecutor(max_workers=n_proc) as ex:
                for p in ex.map(_feat_chunk, chunks):
                    graphs.extend(p)

    n_ok = sum(1 for g in graphs if g is not None)
    mean_f = float(np.mean([g.n_frags for g in graphs if g is not None])) if n_ok else 0.0
    mean_e = float(np.mean([g.n_dag_edges for g in graphs if g is not None])) if n_ok else 0.0
    _log(f"Built {n_ok:,}/{n:,} SubDAGGraph (mean_frags={mean_f:.1f}, mean_edges={mean_e:.1f}) in {time.perf_counter()-t0:.1f}s")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_subdag_cache_npz(cache_path, graphs)
        _log(f"Saved zero-pickle SubDAG cache -> {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB)")
    return graphs


class DeviceEMA:
    """Zero-sync on-device Exponential Moving Average for GPU parameters."""

    def __init__(self, model: SubDAGModel, decay: float = 0.998) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: SubDAGModel, step: int = 1000) -> None:
        d = min(self.decay, (1.0 + float(step)) / (10.0 + float(step)))
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.is_floating_point():
                s.mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                s.copy_(v.detach())

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict[str, torch.Tensor], device: torch.device) -> None:
        for k in self.shadow:
            if k in sd:
                self.shadow[k] = sd[k].to(device=device, dtype=self.shadow[k].dtype).clone()


def build_optimizer_param_groups(
    model: SubDAGModel,
    *,
    lr: float,
    cond_emb_lr_mult: float = 4.0,
    cond_mlp_lr_mult: float = 2.0,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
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
        "frag_depth_emb.",
        "frag_kind_emb.",
        "loss_vocab_emb.",
        "dag_edge_kind_emb.",
    )
    mlp_prefixes = (
        "cond_enc.",
        "vnode_cond_proj.",
        "virtual_node",
        "frag_pool_gate.",
        "raw_nl_gate",
    )

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower()) or (name in ("virtual_node", "raw_nl_gate"))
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

    assert sum(len(g["params"]) for g in groups) == sum(1 for p in model.parameters() if p.requires_grad)
    return groups


def _collate_train_batch(
    spec_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[SubDAGGraph | None],
    *,
    rng: np.random.Generator | None = None,
    adduct_drop: float = 0.05,
    inst_drop: float = 0.15,
    ce_drop: float = 0.15,
    sample_weights: np.ndarray | None = None,
    pin_memory: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    graphs: list[SubDAGGraph] = []
    keep_s: list[int] = []
    for si in spec_indices.tolist():
        g = mol_graphs[int(sp["mol_idx"][si])]
        if g is not None:
            graphs.append(g)
            keep_s.append(si)
    if not graphs:
        return None

    ks = np.asarray(keep_s, dtype=np.int64)
    B = len(ks)
    adducts = sp["adduct"][ks].astype(np.int64).copy()
    carrier_adducts = adducts.copy()
    insts = sp["instrument"][ks].astype(np.int64).copy()
    ce_kinds = sp["ce_kind"][ks].astype(np.int64).copy()
    ce_mins = sp["ce_min"][ks].astype(np.float32).copy()
    ce_evs = sp["ce_ev"][ks].astype(np.float32).copy()
    ce_maxs = sp["ce_max"][ks].astype(np.float32).copy()
    ce_knowns = sp["ce_known"][ks].astype(np.bool_).copy()
    prec_mzs = sp["prec_mz"][ks].astype(np.float32).copy()
    pols = ADDUCT_POLARITY[np.clip(adducts, 0, len(ADDUCT_POLARITY) - 1)].astype(np.int64)

    # Wave 25A real-timsTOF conditioning rule: remap non-e180 missing-CE timsTOF -> QTOF
    # (metasci_zs.npz has no `is_e180` key since it is 100% real Bruker timsTOF spectra)
    is_e180 = sp["is_e180"][ks].astype(bool) if "is_e180" in sp else np.zeros(B, dtype=bool)
    tims_id = INSTRUMENT_TO_ID["timsTOF"]
    qtof_id = INSTRUMENT_TO_ID["QTOF"]
    remap_mask = (~is_e180) & (~ce_knowns) & (insts == tims_id)
    if remap_mask.any():
        insts[remap_mask] = qtof_id

    if rng is not None:
        if adduct_drop > 0.0:
            dm = rng.random(B) < adduct_drop
            adducts[dm] = 0
            pols[dm] = 0
        if inst_drop > 0.0:
            insts[rng.random(B) < inst_drop] = 0
        if ce_drop > 0.0:
            dm = rng.random(B) < ce_drop
            ce_kinds[dm] = 0
            ce_mins[dm] = 0.0
            ce_evs[dm] = 0.0
            ce_maxs[dm] = 0.0
            ce_knowns[dm] = False

    batch = collate_subdag_graphs(
        graphs,
        adducts=adducts,
        carrier_adducts=carrier_adducts,
        instruments=insts,
        ce_kinds=ce_kinds,
        ce_mins=ce_mins,
        ce_evs=ce_evs,
        ce_maxs=ce_maxs,
        ce_knowns=ce_knowns,
        polarities=pols,
        precursor_mzs=prec_mzs,
    )

    ptr = sp["peak_ptr"]
    pmz_all = sp["peak_mz"]
    pint_all = sp["peak_int"]
    lens = ptr[ks + 1] - ptr[ks]
    T = max(1, int(lens.max()))
    true_mz = np.zeros((B, T), dtype=np.float32)
    true_int = np.zeros((B, T), dtype=np.float32)
    true_valid = np.zeros((B, T), dtype=np.bool_)
    for i, si in enumerate(keep_s):
        p0, p1 = int(ptr[si]), int(ptr[si + 1])
        L = p1 - p0
        if L > 0:
            true_mz[i, :L] = pmz_all[p0:p1]
            true_int[i, :L] = pint_all[p0:p1]
            true_valid[i, :L] = True

    sw = np.ones(B, dtype=np.float32) if sample_weights is None else sample_weights[ks].astype(np.float32)
    tmz_t = torch.from_numpy(true_mz)
    tint_t = torch.from_numpy(true_int)
    tval_t = torch.from_numpy(true_valid)
    sw_t = torch.from_numpy(sw)
    if pin_memory:
        batch = {k: (v.pin_memory() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        tmz_t, tint_t, tval_t, sw_t = tmz_t.pin_memory(), tint_t.pin_memory(), tval_t.pin_memory(), sw_t.pin_memory()
    return batch, tmz_t, tint_t, tval_t, sw_t


@torch.no_grad()
def evaluate_split(
    model: SubDAGModel,
    spec_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[SubDAGGraph | None],
    *,
    device: torch.device,
    batch_size: int = 128,
    use_amp: bool = False,
) -> dict[str, float]:
    model.eval()
    if len(spec_indices) == 0:
        return {"n": 0, "loss": 0.0, "cos_frag": 0.0, "ent_frag": 0.0, "hyb_frag": 0.0}
    # Length-sort for minimal padding
    m_ids = sp["mol_idx"][spec_indices]
    nf = np.array([mol_graphs[int(m)].n_frags if mol_graphs[int(m)] is not None else 0 for m in m_ids])
    order = spec_indices[np.argsort(nf, kind="mergesort")]

    tot_n = 0
    loss_acc = torch.zeros((), device=device)
    cos_acc = torch.zeros((), device=device)
    ent_acc = torch.zeros((), device=device)
    amp_ok = bool(use_amp and device.type == "cuda")

    for s0 in range(0, len(order), batch_size):
        chunk = order[s0 : min(s0 + batch_size, len(order))]
        item = _collate_train_batch(chunk, sp, mol_graphs, rng=None, pin_memory=False)
        if item is None:
            continue
        batch, tmz, tint, tval, sw = item
        nb = int(batch["batch_size"])
        dev_b = batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
            out = model(dev_b)
        loss, met = compute_subdag_spectral_loss(out, tmz.to(device), tint.to(device), tval.to(device), sample_weight=sw.to(device))
        loss_acc += loss.detach() * nb
        cos_acc += met["cos_frag_t"] * nb
        ent_acc += met["ent_frag_t"] * nb
        tot_n += nb

    den = max(tot_n, 1)
    cf = float(cos_acc.item()) / den
    ef = float(ent_acc.item()) / den
    return {
        "n": int(tot_n),
        "loss": round(float(loss_acc.item()) / den, 5),
        "cos_frag": round(cf, 5),
        "ent_frag": round(ef, 5),
        "hyb_frag": round(0.5 * (cf + ef), 5),
    }


def _make_length_bucketed_batches(
    spec_indices: np.ndarray,
    mol_idx_arr: np.ndarray,
    mol_nfrags: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    # Sort by n_frags with small jitter -> group into batches -> shuffle batch order!
    nf = mol_nfrags[mol_idx_arr[spec_indices]].astype(np.float32) + rng.uniform(-12.0, 12.0, size=len(spec_indices))
    ord_s = spec_indices[np.argsort(nf, kind="mergesort")]
    batches = [ord_s[i : i + batch_size] for i in range(0, len(ord_s), batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[int(i)] for i in perm]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Wave 35A SubDAG-512 Forward Physics Simulator.")
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--graph-cache", type=Path, default=None)
    ap.add_argument("--start-epoch", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--total-epochs", type=int, default=16, help="Total schedule epochs (for seamless Ep 1..6 -> 7..16 cosine!).")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--warm-start", action="store_true", help="Warm-start from EMA weights with fresh cosine schedule.")
    ap.add_argument("--epoch-spectra", type=int, default=262144)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--val-batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--na-k-weight", type=float, default=1.8, help="Stage-1.5 baked mild [M+Na]+/[M+K]+ sample weight.")
    ap.add_argument("--gt500-weight", type=float, default=1.5, help="Stage-1.5 baked mild >500 Da heavy-NP sample weight.")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--prefetch-threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--use-amp", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true")
    args = ap.parse_args(argv)

    if args.e180_frac > HARD_E180_MAX_FRAC:
        raise ValueError(f"e180_frac={args.e180_frac} exceeds HARD_E180_MAX_FRAC={HARD_E180_MAX_FRAC}")

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu_smoke else "cpu")
    use_amp = bool(args.use_amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _log(
        f"SubDAG-512 Train | device={device} | AMP_BF16={use_amp} | ep={args.start_epoch}..{args.epochs}/{args.total_epochs} "
        f"| ep_spec={args.epoch_spectra:,} | bs={args.batch_size} | na_k_w={args.na_k_weight} | gt500_w={args.gt500_weight}"
    )

    mols = pq.read_table(args.pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles", "mol_mass", "is_val"]).to_pandas()
    mols = mols.sort_values("mol_idx").reset_index(drop=True)
    with np.load(args.pack_dir / "spectra.npz", allow_pickle=False) as z:
        sp = {k: z[k] for k in z.files}

    # Build train/val index arrays
    is_val_s = sp["is_val"].astype(bool)
    is_e180_s = sp["is_e180"].astype(bool)
    tr_non = np.flatnonzero((~is_val_s) & (~is_e180_s))
    tr_e180 = np.flatnonzero((~is_val_s) & is_e180_s)
    va_non = np.flatnonzero(is_val_s & (~is_e180_s))
    va_e180 = np.flatnonzero(is_val_s & is_e180_s)

    # Cap validation evaluation slice cleanly for fast deterministic per-epoch validation
    rng_val = np.random.default_rng(args.seed)
    if args.cpu_smoke:
        tr_non = rng_val.choice(tr_non, size=min(64, len(tr_non)), replace=False)
        tr_e180 = rng_val.choice(tr_e180, size=min(16, len(tr_e180)), replace=False)
        va_non_eval = rng_val.choice(va_non, size=min(24, len(va_non)), replace=False)
        va_e180_eval = rng_val.choice(va_e180, size=min(8, len(va_e180)), replace=False)
        act_mols = np.unique(sp["mol_idx"][np.concatenate([tr_non, tr_e180, va_non_eval, va_e180_eval])])
    else:
        va_non_eval = rng_val.choice(va_non, size=min(10000, len(va_non)), replace=False)
        va_e180_eval = rng_val.choice(va_e180, size=min(4000, len(va_e180)), replace=False)
        act_mols = None

    # Precompute sample weights (Stage-1.5 baked in from Ep 1: mild [M+Na]+/[M+K]+ & >500 Da upweight!)
    mol_masses = mols["mol_mass"].to_numpy(dtype=np.float32)
    s_mol_mass = mol_masses[sp["mol_idx"]]
    s_adduct = sp["adduct"]
    sample_weights = np.ones(len(s_adduct), dtype=np.float32)
    sample_weights[(s_adduct == 3) | (s_adduct == 4)] *= float(args.na_k_weight)
    sample_weights[s_mol_mass > 500.0] *= float(args.gt500_weight)

    mol_graphs = build_or_load_subdag_graphs(
        mols["canonical_smiles"].astype(str).tolist(),
        args.graph_cache,
        n_proc=min(args.workers, 4) if args.cpu_smoke else args.workers,
        max_frags=MAX_FRAGS,
        active_indices=act_mols,
    )
    mol_nfrags = np.array([g.n_frags if g is not None else 0 for g in mol_graphs], dtype=np.int32)

    # Optional MetaSci zero-shot validation diagnostic (104 unseen Bruker timsTOF mols)
    ms_sp: dict[str, np.ndarray] | None = None
    ms_graphs: list[SubDAGGraph | None] | None = None
    ms_idx = np.empty(0, dtype=np.int64)
    if (not args.cpu_smoke) and (args.pack_dir / "metasci_zs.npz").is_file() and (args.pack_dir / "metasci_zs_molecules.parquet").is_file():
        ms_mols = pq.read_table(args.pack_dir / "metasci_zs_molecules.parquet", columns=["mol_idx", "canonical_smiles"]).to_pandas().sort_values("mol_idx").reset_index(drop=True)
        with np.load(args.pack_dir / "metasci_zs.npz", allow_pickle=False) as mz:
            ms_sp = {k: mz[k] for k in mz.files}
        ms_graphs = build_or_load_subdag_graphs(ms_mols["canonical_smiles"].astype(str).tolist(), None, n_proc=min(args.workers, 8))
        ms_idx = np.arange(len(ms_sp["mol_idx"]), dtype=np.int64)

    # Model, Init Snapshot, Optimizer & DeviceEMA
    init_snaps_path = args.out_dir / "init_weight_snaps.pt"
    best_hyb = -1.0
    best_ep = 0
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    sched_step = 0
    if args.resume is not None and args.resume.is_file():
        use_ema_load = bool(args.warm_start)
        model, rmeta = load_checkpoint(args.resume, map_location="cpu", use_ema=use_ema_load)
        global_step = int(rmeta.get("global_step", 0))
        sched_step = 0 if args.warm_start else global_step
        if args.warm_start or (not init_snaps_path.is_file()):
            init_snaps = snapshot_init_weights(model)
            torch.save(init_snaps, init_snaps_path)
        else:
            init_snaps = torch.load(init_snaps_path, map_location="cpu", weights_only=True)
        prev_best_p = args.out_dir / "subdag_best.pt"
        if (not args.warm_start) and prev_best_p.is_file():
            _, bmeta = load_checkpoint(prev_best_p, map_location="cpu", use_ema=True)
            bm = bmeta.get("metrics") or {}
            if "val_non_hyb" in bm:
                best_hyb = float(bm["val_non_hyb"])
                best_ep = int(bmeta.get("epoch", 0))
                best_metrics = dict(bm)
        ts_old = args.out_dir / "train_summary.json"
        if (not args.warm_start) and ts_old.is_file():
            history = list(json.loads(ts_old.read_text(encoding="utf-8")).get("history") or [])
        _log(
            f"{'Warm-started' if args.warm_start else 'Resumed'} {args.resume.name} "
            f"(ep={rmeta.get('epoch')}, step={global_step}, sched_step={sched_step}, prev_best={best_hyb:.5f}@ep{best_ep})"
        )
    else:
        model = SubDAGModel(SubDAGConfig())
        global_step = 0
        init_snaps = snapshot_init_weights(model)
        torch.save(init_snaps, init_snaps_path)
        _log(f"Initialized SubDAGModel ({sum(p.numel() for p in model.parameters()):,} params)")

    model.to(device)
    ema = DeviceEMA(model, decay=args.ema_decay)
    param_groups = build_optimizer_param_groups(model, lr=args.lr, weight_decay=args.weight_decay)
    opt = torch.optim.AdamW(param_groups)

    # Restore exact optimizer + EMA state on resume if companion `trainer_state.pt` exists!
    tstate_p = args.out_dir / "trainer_state.pt"
    if (not args.warm_start) and args.resume is not None and tstate_p.is_file():
        ts_raw = torch.load(tstate_p, map_location="cpu", weights_only=True)
        if "ema_state_dict" in ts_raw:
            ema.load_state_dict(ts_raw["ema_state_dict"], device)
        if "optimizer_state_dict" in ts_raw:
            opt.load_state_dict(ts_raw["optimizer_state_dict"])
        _log("Restored exact DeviceEMA + AdamW optimizer state from trainer_state.pt")

    steps_per_ep = max(1, (min(args.epoch_spectra, len(tr_non) + len(tr_e180)) + args.batch_size - 1) // args.batch_size)
    if args.warm_start:
        n_sched_eps = max(1, args.epochs - args.start_epoch + 1)
        total_steps = max(1, n_sched_eps * steps_per_ep)
        warmup_steps = min(200, max(1, int(0.02 * total_steps))) if not args.cpu_smoke else 1
        min_mult = 0.02
    else:
        total_steps = max(1, args.total_epochs * steps_per_ep)
        warmup_steps = max(1, int(0.05 * total_steps)) if not args.cpu_smoke else 1
        min_mult = 0.03

    def _set_lr(step: int) -> float:
        if step < warmup_steps:
            mult = float(step + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps))
            mult = min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = float(args.lr) * float(g["lr_mult"]) * mult
        return float(args.lr) * mult

    # Persistent ThreadPoolExecutor across all epochs (zero per-epoch thread spawn overhead!)
    pin_mem = device.type == "cuda"
    with ThreadPoolExecutor(max_workers=max(1, args.prefetch_threads)) as pool:
        for ep in range(args.start_epoch, args.epochs + 1):
            t_ep = time.perf_counter()
            rng_ep = np.random.default_rng(args.seed + 7919 * ep)

            # Sample epoch spectra obeying strict e180 <= 0.25 cap
            n_tot_ep = min(args.epoch_spectra, len(tr_non) + len(tr_e180)) if args.cpu_smoke else args.epoch_spectra
            n_e180 = min(len(tr_e180), int(round(n_tot_ep * args.e180_frac)))
            n_non = n_tot_ep - n_e180
            sel_non = rng_ep.choice(tr_non, size=n_non, replace=(n_non > len(tr_non)))
            sel_e180 = rng_ep.choice(tr_e180, size=n_e180, replace=(n_e180 > len(tr_e180))) if n_e180 > 0 else np.empty(0, dtype=np.int64)
            ep_specs = np.concatenate([sel_non, sel_e180])
            batches = _make_length_bucketed_batches(ep_specs, sp["mol_idx"], mol_nfrags, args.batch_size, rng_ep)

            model.train()
            loss_sum = torch.zeros((), device=device)
            cos_sum = torch.zeros((), device=device)
            ent_sum = torch.zeros((), device=device)
            n_steps = 0

            # Pre-seed bounded prefetch window (size = 2 * prefetch_threads) to bound host RAM!
            win = max(2, 2 * args.prefetch_threads)
            futs: dict[int, Any] = {}
            next_sub = 0
            for bi in range(min(win, len(batches))):
                b_rng = np.random.default_rng(args.seed + ep * 100003 + bi)
                futs[bi] = pool.submit(
                    _collate_train_batch, batches[bi], sp, mol_graphs,
                    rng=b_rng, sample_weights=sample_weights, pin_memory=pin_mem,
                )
                next_sub = bi + 1

            for bi in range(len(batches)):
                item = futs.pop(bi).result()
                if next_sub < len(batches):
                    b_rng = np.random.default_rng(args.seed + ep * 100003 + next_sub)
                    futs[next_sub] = pool.submit(
                        _collate_train_batch, batches[next_sub], sp, mol_graphs,
                        rng=b_rng, sample_weights=sample_weights, pin_memory=pin_mem,
                    )
                    next_sub += 1
                if item is None:
                    continue

                batch, tmz, tint, tval, sw = item
                cur_lr = _set_lr(sched_step)
                dev_b = batch_to_device(batch, device, non_blocking=pin_mem)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    out = model(dev_b)
                loss, met = compute_subdag_spectral_loss(
                    out,
                    tmz.to(device, non_blocking=pin_mem),
                    tint.to(device, non_blocking=pin_mem),
                    tval.to(device, non_blocking=pin_mem),
                    sample_weight=sw.to(device, non_blocking=pin_mem),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ema.update(model, step=global_step)
                global_step += 1
                sched_step += 1
                n_steps += 1

                # Accumulate strictly on-device (ZERO per-step GPU->CPU syncs!)
                loss_sum += met["loss_t"]
                cos_sum += met["cos_frag_t"]
                ent_sum += met["ent_frag_t"]

                if (not args.cpu_smoke) and (n_steps % 500 == 0):
                    _log(
                        f"  [ep {ep:02d} step {n_steps:4d}/{len(batches)}] "
                        f"loss={float(loss_sum.item())/n_steps:.4f} cos={float(cos_sum.item())/n_steps:.4f} "
                        f"ent={float(ent_sum.item())/n_steps:.4f} lr={cur_lr:.2e}"
                    )

            # Evaluate EMA weights on held-out val_non, val_e180, and optional MetaSci ZS!
            orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.shadow, strict=True)
            v_non = evaluate_split(model, va_non_eval, sp, mol_graphs, device=device, batch_size=args.val_batch_size, use_amp=use_amp)
            v_e180 = evaluate_split(model, va_e180_eval, sp, mol_graphs, device=device, batch_size=args.val_batch_size, use_amp=use_amp)
            v_ms = (
                evaluate_split(model, ms_idx, ms_sp, ms_graphs, device=device, batch_size=args.val_batch_size, use_amp=use_amp)
                if (ms_sp is not None and ms_graphs is not None and len(ms_idx) > 0)
                else {}
            )
            # Keep EMA health record computed on the EMA model itself!
            ema_health_rec = compute_model_health(model, init_snaps)
            model.load_state_dict(orig_sd, strict=True)

            dt_ep = time.perf_counter() - t_ep
            ep_rec = {
                "epoch": ep,
                "global_step": global_step,
                "seconds": round(dt_ep, 1),
                "train_loss": round(float(loss_sum.item()) / max(n_steps, 1), 5),
                "train_cos_frag": round(float(cos_sum.item()) / max(n_steps, 1), 5),
                "train_ent_frag": round(float(ent_sum.item()) / max(n_steps, 1), 5),
                "val_non_hyb": v_non["hyb_frag"],
                "val_non_cos": v_non["cos_frag"],
                "val_non_ent": v_non["ent_frag"],
                "val_e180_hyb": v_e180["hyb_frag"],
                "metasci_hyb": v_ms.get("hyb_frag"),
                "nl_gate": round(float(ema_health_rec["scalars"]["nl_gate"]["value"]), 5),
            }
            history.append(ep_rec)
            _log(
                f"[ep {ep:02d}/{args.epochs:02d}] {dt_ep:.1f}s | tr_loss={ep_rec['train_loss']:.4f} "
                f"| val_non={ep_rec['val_non_hyb']:.5f} (cos={ep_rec['val_non_cos']:.4f}, ent={ep_rec['val_non_ent']:.4f}) "
                f"| val_e180={ep_rec['val_e180_hyb']:.5f} | metasci={ep_rec['metasci_hyb']} | nl_gate={ep_rec['nl_gate']:.4f}"
            )

            # Save last + companion health record + trainer_state (for seamless Ep 6 -> Ep 7..16 resume) + best!
            ema_cpu = ema.cpu_state_dict()
            save_checkpoint(args.out_dir / "subdag_last.pt", model, epoch=ep, global_step=global_step, metrics=ep_rec, ema_state=ema_cpu)
            last_health_rec = dict(ema_health_rec)
            last_health_rec["checkpoint"] = "subdag_last.pt"
            last_health_rec["epoch"] = ep
            last_health_rec["global_step"] = global_step
            last_health_rec["metrics"] = ep_rec
            (args.out_dir / "subdag_last.record.json").write_text(json.dumps(last_health_rec, indent=2) + "\n", encoding="utf-8")
            torch.save(
                {"ema_state_dict": ema_cpu, "optimizer_state_dict": opt.state_dict(), "epoch": ep, "global_step": global_step},
                tstate_p,
            )

            if ep_rec["val_non_hyb"] >= best_hyb:
                best_hyb = float(ep_rec["val_non_hyb"])
                best_ep = ep
                best_metrics = dict(ep_rec)
                save_checkpoint(args.out_dir / "subdag_best.pt", model, epoch=ep, global_step=global_step, metrics=best_metrics, ema_state=ema_cpu)
                ema_health_rec["checkpoint"] = "subdag_best.pt"
                ema_health_rec["best_epoch"] = ep
                ema_health_rec["global_step"] = global_step
                ema_health_rec["best_metrics"] = best_metrics
                (args.out_dir / "subdag_best.record.json").write_text(json.dumps(ema_health_rec, indent=2) + "\n", encoding="utf-8")

    # Verify model health on subdag_best.record.json!
    best_rec = json.loads((args.out_dir / "subdag_best.record.json").read_text(encoding="utf-8"))
    failures = MH.check_record(best_rec)
    summary = {
        "schema_version": "w35a_subdag_train_summary/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "use_amp": use_amp,
        "cpu_smoke": bool(args.cpu_smoke),
        "best_epoch": best_ep,
        "best_metrics": best_metrics,
        "model_health_pass": len(failures) == 0,
        "model_health_failures": failures,
        "min_rel_l2": round(min(best_rec["rel_l2"].values()), 6),
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log(f"Training done in {summary['total_seconds']}s | best_ep={best_ep} val_non={best_hyb:.5f} | health={'PASS' if not failures else failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
