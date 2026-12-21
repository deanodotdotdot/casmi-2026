"""Train & launch W9-C JESTR-style 2D molecular-graph contrastive structure tower on cached E_spec.

Modes:
  - ``--mode local-smoke`` (0 CU, CPU): 3-step training + inference verification on 32 molecules.
  - ``--mode plan`` (0 CU, zero ``colab`` calls): verifies local pack, leakage audit, ranker ckpt,
    tarball contents, and prints exact Colab L4 commands and CU budget.
  - ``--mode train`` (runs on Colab L4 GPU): Phase 1 pre-embeds ``E_spec`` ONCE with frozen
    ``ranker_v2_v2_B_best_ema.pt`` and deletes the ranker from GPU memory; Phase 2 trains ONLY
    ``JestrGraphTower`` with length-bucketed batching, float32 similarity/InfoNCE loss, separate
    low-LR zero-WD parameter group for ``log_t``, step-100 CU projection guard, and continuous
    in-loop wall-clock clean-stop guard (saving best EMA + ``.record.json`` before deadline).
  - ``--mode colab`` (COORDINATOR-ONLY after pre-run reviewer PASS): allocates L4 via
    ``pipeline/colab_client.py`` (``ColabSession`` with guaranteed ``finally: colab stop``),
    bundles ``pipeline/`` + explicit W9-C scripts, ensures RDKit, uploads compacted ``pilot_pack``
    + ``ranker_v2_v2_B_best_ema.pt``, runs detached training with timeout ``<= 3000s`` (50 min),
    and downloads ``jestr_graph_pilot_best_ema.pt`` + ``.record.json``.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
import math
import shlex
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Sampler  # noqa: E402

from pipeline import colab_client as cc  # noqa: E402
from pipeline.colab_client import APPROX_CU_PER_HR  # noqa: E402
from pipeline.isomer_rank.jestr_graph_tower import (  # noqa: E402
    GraphBatch,
    GraphData,
    JestrGraphTower,
    check_model_health,
    collate_graphs,
    featurize_smiles,
    snapshot_state_dict,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402


EXP_REL_DIR = "pipeline/results/track3_w9c_jestr_graph"
DEFAULT_PACK_DIR = OUT / "track3_w9c_jestr_graph" / "pilot_pack"
DEFAULT_OUT_DIR = OUT / "track3_w9c_jestr_graph" / "train_out"
DEFAULT_RANKER_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
RDKIT_PIN = "2026.3.3"
PACK_FILES: tuple[str, ...] = (
    "train_spectra.parquet",
    "val_spectra.parquet",
    "val_panel.parquet",
    "isomer_pools.parquet",
    "structures.parquet",
    "train_peaks_mz.npy",
    "train_peaks_int.npy",
    "val_peaks_mz.npy",
    "val_peaks_int.npy",
    "leakage_audit.json",
)
REMOTE_ROOT = "/content/w9c_jestr"

# 32 diverse CHO/CHNO molecules (including CHO regioisomer pairs & chiral centers) for 0-CU smoke
SMOKE_SMILES: tuple[str, ...] = (
    "CC1=CC(=O)C=C(C)C1O",
    "CC1=CC(O)=CC(=O)C1C",
    "COc1ccc(C=CC(=O)O)cc1O",
    "COc1cc(C=CC(=O)O)ccc1O",
    "O=C(O)c1ccc(O)c(O)c1",
    "O=C(O)c1cc(O)cc(O)c1",
    "C[C@H](O)CC(=O)O",
    "C[C@@H](O)CC(=O)O",
    "CC/C=C\\CC(=O)O",
    "CC/C=C/CC(=O)O",
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=c1cc(-c2cccc(O)c2)oc2cc(O)cc(O)c12",
    "CC(=O)Oc1ccccc1C(=O)O",
    "COc1ccccc1C(=O)OC",
    "CC1(C)CCC2(C)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1",
    "CC1CCC2(C)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1C",
    "OCC1OC(O)C(O)C(O)C1O",
    "OCC1OC(O)(CO)C(O)C1O",
    "Cc1ccc(C(C)C)c(O)c1",
    "Cc1ccc(O)c(C(C)C)c1",
    "COc1cc(CC=C)ccc1O",
    "COc1ccc(CC=C)cc1O",
    "O=C1CCC(O)CC1",
    "O=C1CCCC(O)C1",
    "CC(=O)c1ccc(O)cc1O",
    "CC(=O)c1cc(O)ccc1O",
    "CC1=CCC(C(=C)C)CC1",
    "CC1=CCCC(C(C)=C)C1",
    "O=C(O)CCC(=O)O",
    "CC(C(=O)O)C(=O)O",
    "Nc1ccc(C(=O)O)cc1",
    "Nc1cccc(C(=O)O)c1",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_hard_neg_infonce_loss(
    e_spec: torch.Tensor,            # (B, D) unit spectrum embeddings (cached, no grad)
    g_pos: torch.Tensor,             # (B, D) unit positive graph embeddings
    g_hard: torch.Tensor | None,     # (B, K, D) unit same-formula hard negative embeddings, or None
    hard_mask: torch.Tensor | None,  # (B, K) bool: True = valid hard negative
    mol_ids: torch.Tensor,           # (B,) int64 molecule IDs (for masking in-batch duplicates)
    temperature: torch.Tensor,       # scalar positive temperature
    sym_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Strict float32 in-batch + same-formula hard-negative InfoNCE loss with duplicate masking."""
    e_f = e_spec.float()
    g_f = g_pos.float()
    t_f = temperature.float()
    bsz = e_f.shape[0]
    device = e_f.device
    inv_t = 1.0 / t_f

    sim_bb = (e_f @ g_f.T) * inv_t  # (B, B) fp32
    dup = (mol_ids.unsqueeze(1) == mol_ids.unsqueeze(0)) & (~torch.eye(bsz, dtype=torch.bool, device=device))
    sim_s2g = sim_bb.masked_fill(dup, -1e9)

    if g_hard is not None and g_hard.shape[1] > 0:
        gh_f = g_hard.float()
        sim_hard = (e_f.unsqueeze(1) * gh_f).sum(dim=-1) * inv_t  # (B, K) fp32
        if hard_mask is not None:
            sim_hard = sim_hard.masked_fill(~hard_mask, -1e9)
        logits_s2g = torch.cat([sim_s2g, sim_hard], dim=1)  # (B, B + K)
    else:
        logits_s2g = sim_s2g

    targets = torch.arange(bsz, dtype=torch.long, device=device)
    loss_s2g = F.cross_entropy(logits_s2g, targets)

    if sym_weight > 0.0:
        sim_g2s = sim_bb.T.masked_fill(dup.T, -1e9)
        loss_g2s = F.cross_entropy(sim_g2s, targets)
        loss = (1.0 - sym_weight) * loss_s2g + sym_weight * loss_g2s
    else:
        loss_g2s = torch.zeros((), device=device)
        loss = loss_s2g

    with torch.no_grad():
        pos_cos = (e_f * g_f).sum(dim=-1).mean().item()
        top1 = (logits_s2g.argmax(dim=1) == targets).float().mean().item()
    return loss, {
        "loss_s2g": float(loss_s2g.item()),
        "loss_g2s": float(loss_g2s.item()),
        "pos_cos": float(pos_cos),
        "batch_top1": float(top1),
    }


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups molecules of similar heavy-atom count into batches to cut padding waste ~2.5-3x."""

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        *,
        bucket_mult: int = 16,
        drop_last: bool = True,
        seed: int = 20261203,
    ):
        self.lengths = np.asarray(lengths, dtype=np.int32)
        self.batch_size = int(batch_size)
        self.bucket_size = max(self.batch_size, self.batch_size * int(bucket_mult))
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        n = len(self.lengths)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 9973)
        perm = rng.permutation(len(self.lengths))
        batches: list[list[int]] = []
        for start in range(0, len(perm), self.bucket_size):
            chunk = perm[start : start + self.bucket_size]
            order = np.argsort(self.lengths[chunk], kind="mergesort")
            sorted_chunk = chunk[order]
            for b_start in range(0, len(sorted_chunk), self.batch_size):
                b = sorted_chunk[b_start : b_start + self.batch_size]
                if len(b) == self.batch_size or not self.drop_last:
                    batches.append(b.tolist())
        b_order = rng.permutation(len(batches))
        for bi in b_order:
            yield batches[int(bi)]


class CachedSpecGraphDataset(Dataset):
    """Dataset yielding cached ``E_spec`` + positive SMILES + ``K`` same-formula hard-negative SMILES."""

    def __init__(
        self,
        train_spec: pd.DataFrame,
        e_spec: np.ndarray,
        struct_smiles: dict[int, str],
        formula_pools: dict[int, list[int]],
        *,
        k_hard: int = 3,
        max_atoms: int = 128,
        seed: int = 20261203,
        cache_cap: int = 100000,
    ):
        self.mol_ids = train_spec["mol_id"].to_numpy(dtype=np.int64)
        self.struct_ids = train_spec["struct_id"].to_numpy(dtype=np.int64)
        self.formula_keys = train_spec["formula_key"].to_numpy(dtype=np.uint64)
        self.e_spec = e_spec
        self.struct_smiles = struct_smiles
        self.formula_pools = formula_pools
        self.k_hard = int(k_hard)
        self.max_atoms = int(max_atoms)
        self.base_seed = int(seed)
        self.epoch = 0
        self._graph_cache: dict[int, GraphData | None] = {}
        self._cache_cap = int(cache_cap)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_graph(self, sid: int) -> GraphData | None:
        g = self._graph_cache.get(sid)
        if g is not None or sid in self._graph_cache:
            return g
        smi = self.struct_smiles.get(sid)
        g = featurize_smiles(smi, max_atoms=self.max_atoms, strip_stereo=False)
        if len(self._graph_cache) < self._cache_cap:
            self._graph_cache[sid] = g
        return g

    def __len__(self) -> int:
        return len(self.mol_ids)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int, GraphData | None, list[GraphData]]:
        sid = int(self.struct_ids[idx])
        mid = int(self.mol_ids[idx])
        fk = int(self.formula_keys[idx])
        e = np.asarray(self.e_spec[idx], dtype=np.float32)
        pos_g = self._get_graph(sid)

        hard_graphs: list[GraphData] = []
        if pos_g is not None and self.k_hard > 0:
            pool = self.formula_pools.get(fk)
            if pool and len(pool) > 1:
                rng = np.random.default_rng(self.base_seed + self.epoch * 1_000_003 + idx)
                cands = [c for c in pool if c != sid]
                if cands:
                    n_pick = min(self.k_hard, len(cands))
                    picks = rng.choice(len(cands), size=n_pick, replace=False)
                    for p in picks:
                        hg = self._get_graph(cands[int(p)])
                        if hg is not None:
                            hard_graphs.append(hg)
        return e, mid, pos_g, hard_graphs


def collate_train_batch(
    items: list[tuple[np.ndarray, int, GraphData | None, list[GraphData]]],
) -> dict[str, Any] | None:
    valid = [it for it in items if it[2] is not None]
    if len(valid) < 2:
        return None
    e_spec = torch.from_numpy(np.stack([it[0] for it in valid]).astype(np.float32))
    mol_ids = torch.tensor([it[1] for it in valid], dtype=torch.long)
    pos_graphs = [it[2] for it in valid]
    pos_batch = collate_graphs(pos_graphs)  # type: ignore[arg-type]

    bsz = len(valid)
    max_k = max((len(it[3]) for it in valid), default=0)
    if max_k > 0:
        flat_hard: list[GraphData] = []
        hard_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
        hard_idx_map: list[tuple[int, int]] = []
        for i, it in enumerate(valid):
            for j, hg in enumerate(it[3]):
                hard_mask[i, j] = True
                hard_idx_map.append((i, j))
                flat_hard.append(hg)
        hard_batch = collate_graphs(flat_hard) if flat_hard else None
    else:
        hard_batch = None
        hard_mask = None
        hard_idx_map = []

    return {
        "e_spec": e_spec,
        "mol_ids": mol_ids,
        "pos_batch": pos_batch,
        "hard_batch": hard_batch,
        "hard_mask": hard_mask,
        "hard_idx_map": hard_idx_map,
        "max_k": max_k,
    }


@torch.no_grad()
def evaluate_val_panel(
    model: JestrGraphTower,
    val_panel: pd.DataFrame,
    val_e_spec: np.ndarray,
    struct_smiles: dict[int, str],
    device: torch.device,
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate same-formula MRR@25 and Hit@1 on val_panel (overall + CHO slice)."""
    model.eval()
    needed_sids: set[int] = set(val_panel["pos_struct_id"].to_numpy(dtype=np.int64).tolist())
    for negs in val_panel["neg_struct_ids"]:
        if negs is not None:
            needed_sids.update(int(s) for s in negs)
    sid_list = sorted(needed_sids)
    smiles_list = [struct_smiles.get(s) for s in sid_list]
    embs, valid = model.encode_smiles(smiles_list, batch_size=batch_size, strip_stereo=False, device=device)
    sid_to_idx = {s: i for i, s in enumerate(sid_list)}

    rrs_all: list[float] = []
    h1_all: list[float] = []
    rrs_cho: list[float] = []
    h1_cho: list[float] = []
    all_cos: list[float] = []

    for row_i, row in enumerate(val_panel.itertuples(index=False)):
        pos_sid = int(row.pos_struct_id)
        pi = sid_to_idx.get(pos_sid)
        if pi is None or not valid[pi]:
            continue
        negs = [int(s) for s in ([] if row.neg_struct_ids is None else row.neg_struct_ids) if int(s) != pos_sid]
        cand_idxs = [pi] + [sid_to_idx[s] for s in negs if s in sid_to_idx and valid[sid_to_idx[s]]]
        if len(cand_idxs) < 2:
            continue
        q = val_e_spec[row_i].astype(np.float32)
        c_embs = embs[cand_idxs]
        sims = c_embs @ q
        all_cos.extend(sims.tolist())
        pos_sim = float(sims[0])
        rank = 1 + int(np.sum(sims[1:] >= pos_sim))
        rr = 1.0 / rank if rank <= 25 else 0.0
        h1 = 1.0 if rank == 1 else 0.0
        rrs_all.append(rr)
        h1_all.append(h1)
        if str(row.el_class) == "CHO":
            rrs_cho.append(rr)
            h1_cho.append(h1)

    cos_arr = np.asarray(all_cos, dtype=np.float32)
    return {
        "n_val": len(rrs_all),
        "val_mrr25": round(float(np.mean(rrs_all)), 5) if rrs_all else 0.0,
        "val_hit1": round(float(np.mean(h1_all)), 5) if h1_all else 0.0,
        "n_val_cho": len(rrs_cho),
        "val_cho_mrr25": round(float(np.mean(rrs_cho)), 5) if rrs_cho else 0.0,
        "val_cho_hit1": round(float(np.mean(h1_cho)), 5) if h1_cho else 0.0,
        "val_cos_mean": round(float(cos_arr.mean()), 5) if len(cos_arr) else 0.0,
        "val_cos_std": round(float(cos_arr.std()), 5) if len(cos_arr) else 0.0,
    }


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _build_optimizer(model: JestrGraphTower, lr: float, weight_decay: float, temp_lr_mult: float = 0.05) -> torch.optim.AdamW:
    """Separate parameter group for ``log_t`` (zero WD, low LR) so temperature adapts gently."""
    main_params = [p for n, p in model.named_parameters() if n != "log_t" and p.requires_grad]
    temp_params = [p for n, p in model.named_parameters() if n == "log_t" and p.requires_grad]
    groups: list[dict[str, Any]] = [
        {"params": main_params, "lr": float(lr), "weight_decay": float(weight_decay), "lr_mult_base": 1.0},
    ]
    if temp_params:
        groups.append({
            "params": temp_params,
            "lr": float(lr) * float(temp_lr_mult),
            "weight_decay": 0.0,
            "lr_mult_base": float(temp_lr_mult),
        })
    return torch.optim.AdamW(groups)


def run_local_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """0-CU CPU 3-step training + inference smoke test on 32 molecules."""
    t0 = time.time()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cpu")

    model = JestrGraphTower(
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        d_ff=int(args.d_ff),
        out_dim=1024,
        dropout=0.1,
        strip_stereo=False,
    ).to(device)
    init_state = snapshot_state_dict(model)

    graphs = [featurize_smiles(s, strip_stereo=False) for s in SMOKE_SMILES]
    assert all(g is not None for g in graphs), "failed to featurize a smoke SMILES"
    graphs_ok: list[GraphData] = [g for g in graphs if g is not None]
    n_mol = len(graphs_ok)

    rng = np.random.default_rng(int(args.seed))
    raw_e = rng.standard_normal((n_mol, 1024)).astype(np.float32)
    e_spec = torch.from_numpy(raw_e / np.linalg.norm(raw_e, axis=1, keepdims=True))
    mol_ids = torch.arange(n_mol, dtype=torch.long)

    opt = _build_optimizer(model, lr=3e-3, weight_decay=1e-2, temp_lr_mult=0.05)
    losses: list[float] = []
    grad_tables_seen: set[str] = set()
    grad_blocks_seen: set[int] = set()

    model.train()
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        gb = collate_graphs(graphs_ok).to(device)
        g_pos = model(gb)
        h_idx1 = [(i + 1) % n_mol for i in range(n_mol)]
        h_idx2 = [(i + 2) % n_mol for i in range(n_mol)]
        g_hard = torch.stack([g_pos[h_idx1], g_pos[h_idx2]], dim=1)
        hard_mask = torch.ones((n_mol, 2), dtype=torch.bool, device=device)

        loss, _ = compute_hard_neg_infonce_loss(
            e_spec, g_pos, g_hard, hard_mask, mol_ids, model.temperature
        )
        assert torch.isfinite(loss), f"non-finite smoke loss at step {step}"
        loss.backward()

        for tname, emb in model.embedding_tables().items():
            if emb.weight.grad is not None and float(emb.weight.grad.abs().sum().item()) > 0.0:
                grad_tables_seen.add(tname)
        for bi, blk in enumerate(model.blocks):
            if any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in blk.parameters()):
                grad_blocks_seen.add(bi)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(round(float(loss.item()), 5))

    embs_stereo, valid_s = model.encode_smiles(SMOKE_SMILES, batch_size=16, strip_stereo=False, device=device)
    embs_nostereo, valid_ns = model.encode_smiles(SMOKE_SMILES, batch_size=16, strip_stereo=True, device=device)
    assert embs_stereo.shape == (n_mol, 1024) and valid_s.all()
    assert embs_nostereo.shape == (n_mol, 1024) and valid_ns.all()
    assert np.isfinite(embs_stereo).all() and np.isfinite(embs_nostereo).all()

    diff_chiral_with_stereo = float(np.linalg.norm(embs_stereo[6] - embs_stereo[7]))
    diff_chiral_nostereo = float(np.linalg.norm(embs_nostereo[6] - embs_nostereo[7]))

    health = check_model_health(model, init_state, min_rel_l2=0.01, min_headroom_frac=0.05)
    all_tables = set(model.embedding_tables().keys())
    missing_grad_tables = sorted(all_tables - grad_tables_seen)
    missing_grad_blocks = sorted(set(range(model.n_layers)) - grad_blocks_seen)

    res = {
        "mode": "local-smoke",
        "elapsed_s": round(time.time() - t0, 2),
        "n_molecules": n_mol,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "losses": losses,
        "missing_grad_tables": missing_grad_tables,
        "missing_grad_blocks": missing_grad_blocks,
        "eval_shape": list(embs_stereo.shape),
        "diff_chiral_with_stereo": round(diff_chiral_with_stereo, 6),
        "diff_chiral_nostereo": round(diff_chiral_nostereo, 6),
        "health": health,
        "smoke_ok": bool(
            health["all_gates_ok"]
            and not missing_grad_tables
            and not missing_grad_blocks
            and diff_chiral_with_stereo > 1e-5
            and diff_chiral_nostereo < 1e-5
        ),
    }
    print(json.dumps(res, indent=2))
    if not res["smoke_ok"]:
        raise RuntimeError(f"local-smoke failed checks: {res}")
    return res


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Full GPU training on cached E_spec with length-bucketed batching, step-100 + continuous guards."""
    t_start = time.time()
    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional Phase 1: pre-embed spectra ONCE if not yet cached, then free ranker from GPU!
    tr_emb_path = pack_dir / "train_E_spec.npy"
    va_emb_path = pack_dir / "val_E_spec.npy"
    phase1_s = 0.0
    if not (tr_emb_path.exists() and va_emb_path.exists()):
        if not args.preembed_if_missing:
            raise FileNotFoundError(
                f"Cached E_spec not found in {pack_dir}. Run prep_cached_embeddings.py preembed first "
                "or pass --preembed-if-missing --ranker-ckpt <path>."
            )
        from pipeline.results.track3_w9c_jestr_graph.prep_cached_embeddings import preembed

        t_p1 = time.time()
        preembed(argparse.Namespace(
            pack_dir=pack_dir,
            ranker_ckpt=Path(args.ranker_ckpt),
            device=args.device,
            batch_size=512,
        ))
        phase1_s = time.time() - t_p1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())

    train_spec = pd.read_parquet(pack_dir / "train_spectra.parquet")
    val_panel = pd.read_parquet(pack_dir / "val_panel.parquet")
    structs = pd.read_parquet(pack_dir / "structures.parquet")
    pools = pd.read_parquet(pack_dir / "isomer_pools.parquet")
    train_e_spec = np.load(tr_emb_path, mmap_mode="r")
    val_e_spec = np.load(va_emb_path)

    struct_smiles = dict(zip(
        structs["struct_id"].to_numpy(dtype=np.int64).tolist(),
        structs["smiles"].astype(str).tolist(),
    ))
    formula_pools = {
        int(fk): [int(s) for s in tids]
        for fk, tids in zip(pools["formula_key"].to_numpy(dtype=np.uint64), pools["train_struct_ids"])
        if tids is not None and len(tids) >= 2
    }

    lengths = (
        train_spec["n_atoms"].to_numpy(dtype=np.int32)
        if "n_atoms" in train_spec.columns
        else np.full(len(train_spec), 30, dtype=np.int32)
    )
    batch_sampler = LengthBucketBatchSampler(
        lengths, int(args.batch_size), bucket_mult=16, drop_last=True, seed=int(args.seed)
    )
    cache_cap = max(10_000, 1_000_000 // max(1, int(args.num_workers)))
    ds = CachedSpecGraphDataset(
        train_spec, train_e_spec, struct_smiles, formula_pools,
        k_hard=int(args.k_hard), max_atoms=int(args.max_atoms), seed=int(args.seed),
        cache_cap=cache_cap,
    )
    loader = DataLoader(
        ds,
        batch_sampler=batch_sampler,
        num_workers=int(args.num_workers),
        collate_fn=collate_train_batch,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(int(args.num_workers) > 0),
    )

    model = JestrGraphTower(
        d_model=int(args.d_model),
        n_layers=int(args.n_layers),
        n_heads=int(args.n_heads),
        d_ff=int(args.d_ff),
        out_dim=int(train_e_spec.shape[1]),
        dropout=float(args.dropout),
        max_atoms=int(args.max_atoms),
        strip_stereo=False,
    ).to(device)
    init_state = snapshot_state_dict(model)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    steps_per_epoch = len(batch_sampler)
    planned_steps = steps_per_epoch * int(args.epochs)
    total_steps = min(planned_steps, int(args.max_steps)) if int(args.max_steps) > 0 else max(1, planned_steps)
    warmup_steps = max(1, int(args.warmup_frac * total_steps))

    opt = _build_optimizer(model, lr=float(args.lr), weight_decay=float(args.weight_decay), temp_lr_mult=0.05)

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    cu_rate = float(APPROX_CU_PER_HR.get(str(args.gpu_type).upper(), APPROX_CU_PER_HR["L4"]))
    max_cu = float(args.max_cu)
    max_wall_s = float(args.max_minutes) * 60.0
    clean_stop_wall_s = max(60.0, max_wall_s - 180.0)  # 3-min reserve for final eval + ckpt save
    clean_stop_cu = max(0.1, max_cu - 0.14)

    best_val_cho_mrr = -1.0
    best_epoch = -1
    best_ckpt_path = out_dir / "jestr_graph_pilot_best_ema.pt"
    history: list[dict[str, Any]] = []
    step100_telemetry: dict[str, Any] = {}
    global_step = 0
    early_stopped_reason: str | None = None
    t_train_start = time.time()

    print(
        f"Training JestrGraphTower ({sum(p.numel() for p in model.parameters()):,} params) on {device} "
        f"(bf16={use_bf16}, epochs={args.epochs}, steps/ep={steps_per_epoch}, total_steps={total_steps}, "
        f"K_hard={args.k_hard}, workers={args.num_workers}, max_cu={max_cu}, cu_rate={cu_rate}/hr)",
        flush=True,
    )

    for epoch in range(1, int(args.epochs) + 1):
        ds.set_epoch(epoch)
        batch_sampler.set_epoch(epoch)
        model.train()
        ep_loss = 0.0
        ep_n = 0
        t_ep = time.time()

        for batch in loader:
            if batch is None:
                continue
            lr_mult = _lr_scale(global_step)
            for pg in opt.param_groups:
                pg["lr"] = float(args.lr) * float(pg["lr_mult_base"]) * lr_mult

            e_spec_b = batch["e_spec"].to(device, non_blocking=True)
            mol_ids_b = batch["mol_ids"].to(device, non_blocking=True)
            pos_gb: GraphBatch = batch["pos_batch"].to(device, non_blocking=True)
            hard_gb: GraphBatch | None = batch["hard_batch"].to(device, non_blocking=True) if batch["hard_batch"] is not None else None
            hard_mask_b = batch["hard_mask"].to(device, non_blocking=True) if batch["hard_mask"] is not None else None

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                g_pos = model(pos_gb)
                if hard_gb is not None and hard_mask_b is not None:
                    g_hard_flat = model(hard_gb)
                    bsz = e_spec_b.shape[0]
                    max_k = int(batch["max_k"])
                    g_hard = torch.zeros((bsz, max_k, g_pos.shape[-1]), dtype=g_pos.dtype, device=device)
                    rows = [p[0] for p in batch["hard_idx_map"]]
                    cols = [p[1] for p in batch["hard_idx_map"]]
                    g_hard[rows, cols] = g_hard_flat
                else:
                    g_hard = None

            # Warning #6: compute similarity matrix and InfoNCE strictly in float32 outside bf16 autocast
            loss, stats = compute_hard_neg_infonce_loss(
                e_spec_b, g_pos, g_hard, hard_mask_b, mol_ids_b, model.temperature
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {global_step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            opt.step()
            _update_ema(ema_model, model, float(args.ema_decay))

            ep_loss += float(loss.item())
            ep_n += 1
            global_step += 1

            # Mandatory Step-100 timing & CU budget projection guard
            if global_step == 100:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                el_100 = time.time() - t_train_start
                sec_per_step = el_100 / 100.0
                proj_train_s = sec_per_step * float(total_steps)
                proj_total_s = phase1_s + proj_train_s + 120.0
                proj_cu = (proj_total_s / 3600.0) * cu_rate
                step100_telemetry = {
                    "step100_elapsed_s": round(el_100, 2),
                    "ms_per_step": round(sec_per_step * 1000.0, 2),
                    "total_steps": total_steps,
                    "phase1_preembed_s": round(phase1_s, 2),
                    "projected_total_s": round(proj_total_s, 1),
                    "projected_total_min": round(proj_total_s / 60.0, 2),
                    "projected_cu": round(proj_cu, 3),
                    "max_cu": max_cu,
                    "max_minutes": float(args.max_minutes),
                    "gpu_type": str(args.gpu_type),
                    "cu_per_hr": cu_rate,
                }
                print(f"[STEP-100 GUARD] {json.dumps(step100_telemetry)}", flush=True)
                if proj_cu > max_cu or proj_total_s > max_wall_s:
                    raise RuntimeError(
                        f"AUTO-ABORT: projected {proj_cu:.3f} CU ({proj_total_s/60:.1f} min) "
                        f"exceeds cap {max_cu:.2f} CU / {args.max_minutes:.1f} min!"
                    )

            # Continuous in-loop wall-clock & CU clean-stop guard at every log step (Blocker #2)
            if global_step % int(args.log_every) == 0:
                wall_now = time.time() - t_start
                cu_now = (wall_now / 3600.0) * cu_rate
                print(
                    f"  ep {epoch} step {global_step}/{total_steps} loss={loss.item():.4f} "
                    f"pos_cos={stats['pos_cos']:.4f} top1={stats['batch_top1']:.3f} "
                    f"T={model.temperature.item():.4f} wall={wall_now/60:.1f}m cu={cu_now:.3f}",
                    flush=True,
                )
                if wall_now >= clean_stop_wall_s or cu_now >= clean_stop_cu:
                    early_stopped_reason = (
                        f"clean_budget_stop at step {global_step}: wall={wall_now/60:.1f}m, cu={cu_now:.3f}"
                    )
                    print(f"[CLEAN STOP] {early_stopped_reason}", flush=True)
                    break

            if global_step >= total_steps or (args.max_steps_per_epoch and ep_n >= int(args.max_steps_per_epoch)):
                break

        val_stats = evaluate_val_panel(ema_model, val_panel, val_e_spec, struct_smiles, device)
        ep_rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(ep_loss / max(1, ep_n), 5),
            "epoch_s": round(time.time() - t_ep, 2),
            "temperature": round(float(ema_model.temperature.item()), 6),
            **val_stats,
        }
        history.append(ep_rec)
        print(f"[EPOCH {epoch}] {json.dumps(ep_rec)}", flush=True)

        if val_stats["val_cho_mrr25"] > best_val_cho_mrr or not best_ckpt_path.exists():
            best_val_cho_mrr = val_stats["val_cho_mrr25"]
            best_epoch = epoch
            ema_model.save_checkpoint(best_ckpt_path, extra={"epoch": epoch, "global_step": global_step, "val": val_stats})

        if early_stopped_reason is not None or global_step >= total_steps:
            break

    best_model, best_extra = JestrGraphTower.load_checkpoint(best_ckpt_path, device="cpu")
    health = check_model_health(best_model, init_state, min_rel_l2=0.01, min_headroom_frac=0.05)

    total_wall_s = time.time() - t_start
    record = {
        "schema_version": "w9c_jestr_train_record/v2",
        "finished_utc": _utc_now(),
        "total_wall_s": round(total_wall_s, 2),
        "actual_cu_est": round((total_wall_s / 3600.0) * cu_rate, 4),
        "early_stopped_reason": early_stopped_reason,
        "global_step": global_step,
        "checkpoint": str(best_ckpt_path),
        "best_epoch": best_epoch,
        "best_val": best_extra.get("val"),
        "step100_telemetry": step100_telemetry,
        "health": health,
        "history": history,
        "config": best_model.config,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "casmi_files_read": 0,
    }
    rec_path = out_dir / "jestr_graph_pilot_best_ema.record.json"
    rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {best_ckpt_path} and {rec_path} (all_gates_ok={health['all_gates_ok']})", flush=True)
    return record


# ---------------------------------------------------------------------------
# Colab Launcher (--mode plan [0 CU] and --mode colab [coordinator-only])
# ---------------------------------------------------------------------------

def _build_remote_train_cmd(args: argparse.Namespace) -> str:
    parts = [
        "python3", "-I",
        f"{REMOTE_ROOT}/code/{EXP_REL_DIR}/colab_train_jestr_pilot.py",
        "--mode", "train",
        "--pack-dir", f"{REMOTE_ROOT}/pilot_pack",
        "--out-dir", f"{REMOTE_ROOT}/train_out",
        "--ranker-ckpt", f"{REMOTE_ROOT}/ranker_v2_v2_B_best_ema.pt",
        "--preembed-if-missing",
        "--device", "cuda",
        "--gpu-type", str(args.gpu_type),
        "--epochs", str(int(args.epochs)),
        "--max-steps", str(int(args.max_steps)),
        "--batch-size", str(int(args.batch_size)),
        "--k-hard", str(int(args.k_hard)),
        "--num-workers", str(int(args.num_workers)),
        "--lr", str(float(args.lr)),
        "--max-cu", str(float(args.max_cu)),
        "--max-minutes", str(float(args.max_minutes)),
        "--seed", str(int(args.seed)),
    ]
    return " ".join(shlex.quote(p) for p in parts)


def _build_w9c_code_bundle(dst_tar: Path) -> Path:
    """Build production code tarball + explicit W9-C scripts (since default bundle skips pipeline/results/)."""
    with tempfile.TemporaryDirectory(prefix="w9c_bundle_") as td:
        base_tar = Path(td) / "base.tar.gz"
        cc.build_code_tarball(base_tar, root=ROOT)
        extract_dir = Path(td) / "src"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(base_tar, "r:gz") as tf:
            tf.extractall(extract_dir)
        # Copy explicit W9-C scripts + __init__.py so `pipeline.results.track3_w9c_jestr_graph` imports cleanly
        res_root = extract_dir / "pipeline" / "results"
        w9c_dir = res_root / "track3_w9c_jestr_graph"
        w9c_dir.mkdir(parents=True, exist_ok=True)
        (res_root / "__init__.py").write_text("", encoding="utf-8")
        (w9c_dir / "__init__.py").write_text("", encoding="utf-8")
        for fname in ("prep_cached_embeddings.py", "colab_train_jestr_pilot.py"):
            src_f = ROOT / EXP_REL_DIR / fname
            (w9c_dir / fname).write_bytes(src_f.read_bytes())

        dst_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dst_tar, "w:gz") as out_tf:
            for item in sorted(extract_dir.iterdir()):
                out_tf.add(item, arcname=item.name)
    return dst_tar


def _pack_tar(pack_dir: Path, dst_tar: Path) -> Path:
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst_tar, "w") as tf:
        for fname in PACK_FILES:
            p = pack_dir / fname
            if not p.is_file():
                raise FileNotFoundError(f"missing pack file: {p}")
            tf.add(p, arcname=fname)
    return dst_tar


def run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """0-CU pre-flight plan check (ZERO colab calls, ZERO GPU allocation)."""
    pack_dir = Path(args.pack_dir)
    ranker_ckpt = Path(args.ranker_ckpt)
    missing_pack = [f for f in PACK_FILES if not (pack_dir / f).is_file()]
    if missing_pack:
        raise FileNotFoundError(f"pilot_pack incomplete in {pack_dir}: missing {missing_pack}")
    if not ranker_ckpt.is_file():
        raise FileNotFoundError(f"ranker checkpoint missing: {ranker_ckpt}")

    audit = json.loads((pack_dir / "leakage_audit.json").read_text(encoding="utf-8"))
    hits = audit.get("leakage_hits", {})
    if any(v != 0 for v in hits.values()):
        raise RuntimeError(f"leakage_audit.json has non-zero hits: {hits}")
    if audit.get("casmi_files_read", 1) != 0:
        raise RuntimeError(f"leakage_audit.json casmi_files_read != 0")

    pack_bytes = sum((pack_dir / f).stat().st_size for f in PACK_FILES)
    cu_rate = float(APPROX_CU_PER_HR.get(str(args.gpu_type).upper(), APPROX_CU_PER_HR["L4"]))
    plan = {
        "mode": "plan",
        "colab_called": False,
        "gpu_allocated": False,
        "casmi_files_read": 0,
        "session_name": str(args.session_name),
        "gpu_type": str(args.gpu_type),
        "cu_per_hr": cu_rate,
        "max_cu": float(args.max_cu),
        "max_minutes": float(args.max_minutes),
        "remote_timeout_s": min(3000, int(float(args.max_minutes) * 60 + 300)),
        "pack_dir": str(pack_dir),
        "pack_mb": round(pack_bytes / (1024 * 1024), 2),
        "ranker_ckpt": str(ranker_ckpt),
        "ranker_mb": round(ranker_ckpt.stat().st_size / (1024 * 1024), 2),
        "leakage_hits": hits,
        "train_counts": audit.get("counts"),
        "remote_train_cmd": _build_remote_train_cmd(args),
    }
    print(json.dumps(plan, indent=2))
    return plan


def run_colab(
    args: argparse.Namespace,
    *,
    session_factory: Any = None,
) -> dict[str, Any]:
    """Coordinator-only Colab L4 launcher with exact ``colab_client.ColabSession`` API."""
    plan = run_plan(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_dir = Path(args.pack_dir)
    ranker_ckpt = Path(args.ranker_ckpt)
    remote_timeout_s = int(plan["remote_timeout_s"])
    if remote_timeout_s > 3000:
        raise ValueError(f"remote_timeout_s={remote_timeout_s} exceeds 3000s (50 min) cap")

    with tempfile.TemporaryDirectory(prefix="w9c_colab_stage_") as td:
        code_tar = _build_w9c_code_bundle(Path(td) / "w9c_code.tar.gz")
        pack_tar = _pack_tar(pack_dir, Path(td) / "pilot_pack.tar")

        sess_cls = cc.ColabSession if session_factory is None else session_factory
        sess = sess_cls(
            str(args.session_name),
            out_dir,
            gpus=(str(args.gpu_type),),
            min_cu=1000.0,
            max_active_sessions=2,
            ledger_path=out_dir / "cu_ledger.jsonl",
            ledger_extra={"experiment": "exp-w9c-jestr-graph"},
        )
        with sess:
            # 1. Setup remote dirs & ensure RDKit
            setup_py = (
                "import os, subprocess, sys\n"
                f"os.makedirs('{REMOTE_ROOT}/code', exist_ok=True)\n"
                f"os.makedirs('{REMOTE_ROOT}/pilot_pack', exist_ok=True)\n"
                f"os.makedirs('{REMOTE_ROOT}/train_out', exist_ok=True)\n"
                "try:\n"
                "    import rdkit\n"
                "    print('rdkit already installed:', rdkit.__version__)\n"
                "except ImportError:\n"
                f"    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit=={RDKIT_PIN}'])\n"
                "    import rdkit\n"
                "    print('rdkit installed:', rdkit.__version__)\n"
            )
            sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)

            # 2. Upload code bundle, pilot pack, and ranker_v2_v2_B_best_ema.pt
            sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/w9c_code.tar.gz")
            sess.upload_file_chunked(pack_tar, f"{REMOTE_ROOT}/pilot_pack.tar")
            sess.upload_file_chunked(ranker_ckpt, f"{REMOTE_ROOT}/ranker_v2_v2_B_best_ema.pt")

            unpack_py = (
                "import tarfile\n"
                f"with tarfile.open('{REMOTE_ROOT}/w9c_code.tar.gz', 'r:gz') as tf: tf.extractall('{REMOTE_ROOT}/code')\n"
                f"with tarfile.open('{REMOTE_ROOT}/pilot_pack.tar', 'r:') as tf: tf.extractall('{REMOTE_ROOT}/pilot_pack')\n"
                "print('UNPACK_OK')\n"
            )
            sess.exec_python(unpack_py, remote_timeout=180, local_timeout=240)

            # 3. Launch detached training job with cd into code dir and hard timeout <= 50 min
            job_prefix = f"{REMOTE_ROOT}/train_job"
            remote_cmd = f"cd {REMOTE_ROOT}/code && timeout -k 30 {remote_timeout_s} {_build_remote_train_cmd(args)}"
            sess.launch_detached(remote_cmd, job_prefix=job_prefix)
            poll_res = sess.poll_remote_job(
                job_prefix=job_prefix,
                timeout_seconds=remote_timeout_s,
                stall_timeout_seconds=600,
                poll_interval_seconds=30,
            )

            # 4. Download best EMA checkpoint, record, and remote job log
            for rpath, lpath in (
                (f"{REMOTE_ROOT}/train_out/jestr_graph_pilot_best_ema.pt", out_dir / "jestr_graph_pilot_best_ema.pt"),
                (f"{REMOTE_ROOT}/train_out/jestr_graph_pilot_best_ema.record.json", out_dir / "jestr_graph_pilot_best_ema.record.json"),
                (f"{job_prefix}.log", out_dir / "remote_train_job.log"),
            ):
                try:
                    sess.download_file_chunked(rpath, lpath)
                except Exception as exc:
                    print(f"[warn] could not download {rpath}: {exc}", flush=True)

    summary = {"mode": "colab", "out_dir": str(out_dir), "poll": poll_res}
    (out_dir / "colab_launch_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train/launch W9-C JESTR 2D Graphormer tower on cached E_spec.")
    ap.add_argument("--mode", choices=("local-smoke", "plan", "train", "colab"), default="local-smoke")
    ap.add_argument("--session-name", type=str, default="w9c-jestr-l4")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ranker-ckpt", type=Path, default=DEFAULT_RANKER_CKPT)
    ap.add_argument("--preembed-if-missing", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--gpu-type", type=str, default="L4")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-atoms", type=int, default=128)
    ap.add_argument("--k-hard", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=16000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--max-cu", type=float, default=1.8)
    ap.add_argument("--max-minutes", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=20261203)

    args = ap.parse_args(argv)
    if args.mode == "local-smoke":
        run_local_smoke(args)
    elif args.mode == "plan":
        run_plan(args)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "colab":
        run_colab(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
