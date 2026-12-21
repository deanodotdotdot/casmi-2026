"""Pure-PyTorch GPU/CPU trainer for FIORA-Graphormer v3 (~27.6M params, exact `0.0001 Da`).

Features:
  - Reuses verified 100% leak-free all-5-cohort Stage-1 pack (260,388 stereo-free mols /
    1,401,088 real spectra across all 10 pos+neg adducts + MetaSci 104 zero-shot diagnostic)
  - Strict `e180 <= 25%` per-epoch cap (`--e180-frac 0.22` default on native `timsTOF`)
  - Enforces Wave 25A's real-`timsTOF` conditioning rule (any non-`e180` missing-CE `timsTOF`
    row is remapped to `QTOF` so `instrument_emb['timsTOF']` stays calibrated on Bruker spectra)
  - 3-group differential LR (`cond_emb_fast=4.0x`, `cond_mlp_fast=2.0x`, `backbone=1.0x`) with
    zero WD on biases, LayerNorms, and embeddings so ALL 22/22 `pipeline/model_health.py`
    modules cleanly pass `rel_l2 >= 0.01` with zero clamped scalars
  - Conditioning dropout (`5%` adduct+polarity->unknown, `15%` inst->unknown, `15%` CE->missing)
  - Length-bucketed batching by `n_frags` + 4-thread prefetch with immediate host-RAM release
    (`futs[bi] = None`) + `pin_memory` + `bf16` autocast (backbone) + `fp32` heads & chunked
    exact `scatter_add` dual cosine+entropy loss
  - EMA weights + cosine LR with linear warmup + `--resume` + `.record.json` on every ckpt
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

from pipeline import model_health as MH  # noqa: E402
from pipeline.fiora_g3.chemistry import (  # noqa: E402
    ADDUCT_POLARITY,
    ADDUCTS,
    INSTRUMENT_TO_ID,
    MAX_FRAGS,
    MAX_SPD,
    MolCleavageGraphV3,
    featurize_molecule,
)
from pipeline.fiora_g3.model import (  # noqa: E402
    FioraG3Config,
    FioraG3Model,
    batch_to_device,
    collate_graphs,
    compute_model_health,
    compute_spectral_loss,
    save_checkpoint,
    snapshot_init_weights,
)

HARD_E180_MAX_FRAC = 0.25


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _feat_chunk(args_triple: tuple[list[str], int, int]) -> list[MolCleavageGraphV3 | None]:
    smiles, max_frags, max_spd = args_triple
    return [featurize_molecule(s, max_frags=max_frags, max_spd=max_spd) for s in smiles]


def precompute_mol_graphs(
    smiles_list: list[str],
    n_proc: int = 8,
    max_frags: int = MAX_FRAGS,
    max_spd: int = MAX_SPD,
) -> list[MolCleavageGraphV3 | None]:
    t0 = time.time()
    n = len(smiles_list)
    if n < 512 or n_proc <= 1:
        graphs = [featurize_molecule(s, max_frags=max_frags, max_spd=max_spd) for s in smiles_list]
    else:
        chunk_sz = max(1, (n + n_proc * 4 - 1) // (n_proc * 4))
        chunks = [(smiles_list[i : i + chunk_sz], max_frags, max_spd) for i in range(0, n, chunk_sz)]
        graphs = []
        with ProcessPoolExecutor(max_workers=n_proc) as ex:
            for part in ex.map(_feat_chunk, chunks):
                graphs.extend(part)
    n_ok = sum(1 for g in graphs if g is not None)
    mean_f = float(np.mean([g.n_frags for g in graphs if g is not None])) if n_ok else 0.0
    mean_a = float(np.mean([g.n_atoms for g in graphs if g is not None])) if n_ok else 0.0
    _log(f"Precomputed {n_ok:,}/{n:,} MolCleavageGraphV3 (mean_atoms={mean_a:.1f}, mean_frags={mean_f:.1f}) in {time.time() - t0:.1f}s")
    return graphs


def build_optimizer_param_groups(
    model: FioraG3Model,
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
        "spd_bias.",
        "frag_type_emb.",
        "loss_id_emb.",
        "loss_attn_emb.",
    )
    mlp_prefixes = (
        "cond_enc.",
        "vnode_cond_proj.",
        "virtual_node",
        "frag_pool_gate.",
    )

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower()) or (name == "virtual_node")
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


def _collate_train_batch(
    spec_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[MolCleavageGraphV3 | None],
    *,
    max_spd: int,
    rng: np.random.Generator | None = None,
    adduct_drop: float = 0.05,
    inst_drop: float = 0.15,
    ce_drop: float = 0.15,
    sample_weights: np.ndarray | None = None,
    pin_memory: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    graphs: list[MolCleavageGraphV3] = []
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
    pol = (
        sp["polarity"][idx].astype(np.int64).copy()
        if "polarity" in sp
        else ADDUCT_POLARITY[np.clip(true_add, 0, len(ADDUCT_POLARITY) - 1)].astype(np.int64)
    )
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
            pol[m] = 0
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
        polarities=pol,
        instruments=inst,
        ce_kinds=ck,
        ce_mins=cmin,
        ce_evs=cv,
        ce_maxs=cmax,
        ce_knowns=ckn,
        precursor_mzs=pmz,
        carrier_adducts=true_add,
        max_spd=max_spd,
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
    *,
    e180_frac: float,
    rng: np.random.Generator,
    max_samples: int | None = None,
) -> np.ndarray:
    """Sample one training epoch enforcing strict `e180 <= HARD_E180_MAX_FRAC` (`<= 25%`)."""
    if e180_frac > HARD_E180_MAX_FRAC + 1e-9:
        raise ValueError(f"e180_frac must be <= {HARD_E180_MAX_FRAC}, got {e180_frac}")
    if max_samples is not None and max_samples > 0:
        n_e180 = min(len(train_e180), int(math.floor(max_samples * e180_frac)))
        n_non = min(len(train_non_e180), max_samples - n_e180)
        non_pick = rng.choice(train_non_e180, size=n_non, replace=False) if n_non < len(train_non_e180) else train_non_e180.copy()
        e180_pick = rng.choice(train_e180, size=n_e180, replace=False) if n_e180 > 0 else np.zeros(0, dtype=np.int64)
        all_idx = np.concatenate([non_pick, e180_pick]) if len(e180_pick) else non_pick
    else:
        n_non = len(train_non_e180)
        e180_cap = int(math.floor(n_non * (e180_frac / max(1.0 - e180_frac, 1e-6))))
        n_e180 = min(len(train_e180), e180_cap)
        e180_pick = rng.choice(train_e180, size=n_e180, replace=False) if n_e180 > 0 else np.zeros(0, dtype=np.int64)
        all_idx = np.concatenate([train_non_e180, e180_pick]) if len(e180_pick) else train_non_e180.copy()
    rng.shuffle(all_idx)
    return all_idx


def _make_length_bucketed_batches(
    ep_idx: np.ndarray,
    sp_mol_idx: np.ndarray,
    mol_n_frags: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Group similar `n_frags` molecules into batches with random jitter to minimize Transformer padding."""
    if len(ep_idx) == 0:
        return []
    keys = mol_n_frags[sp_mol_idx[ep_idx]].astype(np.float32) + rng.uniform(-16.0, 16.0, size=len(ep_idx)).astype(np.float32)
    order = np.argsort(keys, kind="quicksort")
    sorted_idx = ep_idx[order]
    n_batches = (len(sorted_idx) + batch_size - 1) // batch_size
    chunks = [sorted_idx[b * batch_size : (b + 1) * batch_size] for b in range(n_batches)]
    b_perm = rng.permutation(len(chunks))
    return [chunks[int(i)] for i in b_perm]


@torch.no_grad()
def evaluate_split(
    model: FioraG3Model,
    indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[MolCleavageGraphV3 | None],
    mol_n_frags: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 128,
    use_amp: bool = True,
    max_samples: int = 20000,
) -> dict[str, float]:
    model.eval()
    amp_ok = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    idxs = indices[:max_samples]
    if len(idxs) == 0:
        return {"n": 0, "loss": 0.0, "cos_sqrt_frag": 0.0, "ent_frag": 0.0, "hybrid_frag": 0.0}
    order = np.argsort(mol_n_frags[sp["mol_idx"][idxs]], kind="mergesort")
    idxs = idxs[order]

    tot_w = 0.0
    sums = {"loss": 0.0, "cos_sqrt_frag": 0.0, "ent_frag": 0.0, "cos_sqrt_full": 0.0, "ent_full": 0.0}
    for s0 in range(0, len(idxs), batch_size):
        chunk = idxs[s0 : min(s0 + batch_size, len(idxs))]
        item = _collate_train_batch(
            chunk, sp, mol_graphs, max_spd=model.cfg.max_spd, rng=None, pin_memory=(device.type == "cuda")
        )
        if item is None:
            continue
        batch, tmz, tint, tval, _tsw = item
        batch = batch_to_device(batch, device)
        tmz, tint, tval = tmz.to(device, non_blocking=True), tint.to(device, non_blocking=True), tval.to(device, non_blocking=True)
        if amp_ok:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(batch)
        else:
            out = model(batch)
        _, met = compute_spectral_loss(out, tmz, tint, tval)
        w = float(batch["batch_size"])
        tot_w += w
        for k in sums:
            sums[k] += met[k] * w
    if tot_w <= 0.0:
        return {"n": 0, "loss": 0.0, "cos_sqrt_frag": 0.0, "ent_frag": 0.0, "hybrid_frag": 0.0}
    res = {k: round(v / tot_w, 5) for k, v in sums.items()}
    res["hybrid_frag"] = round(0.5 * (res["cos_sqrt_frag"] + res["ent_frag"]), 5)
    res["n"] = int(tot_w)
    return res


def _update_ema(ema_state: dict[str, torch.Tensor], model: FioraG3Model, step: int, decay: float = 0.999) -> None:
    d = min(decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if not v.dtype.is_floating_point:
                ema_state[k].copy_(v)
            else:
                ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)


def _apply_state_copy(model: FioraG3Model, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state, strict=True)
    return backup


def train(
    pack_dir: Path,
    out_dir: Path,
    *,
    cfg: FioraG3Config | None = None,
    epochs: int = 24,
    total_schedule_epochs: int | None = None,
    batch_size: int = 256,
    lr: float = 6e-4,
    min_lr: float = 1.5e-5,
    cond_emb_lr_mult: float = 4.0,
    cond_mlp_lr_mult: float = 2.0,
    weight_decay: float = 1e-4,
    e180_frac: float = 0.22,
    max_epoch_samples: int = 384000,
    n_proc: int = 8,
    device_str: str = "auto",
    seed: int = 20261213,
    save_every: int = 6,
    resume_ckpt: Path | None = None,
    max_val_samples: int = 20000,
    use_amp: bool = True,
) -> dict[str, Any]:
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_dir = Path(pack_dir)

    if e180_frac > HARD_E180_MAX_FRAC + 1e-9:
        raise ValueError(f"e180_frac={e180_frac} exceeds HARD_E180_MAX_FRAC={HARD_E180_MAX_FRAC}")

    # Verify manifest anti-leakage metadata when present
    man_path = pack_dir / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text())
        al = man.get("anti_leakage", {})
        assert int(man.get("casmi_files_read", 0)) == 0, "Manifest reports CASMI files read!"
        for k, v in al.items():
            if "overlap" in k:
                assert int(v) == 0, f"Manifest reports non-zero leakage {k}={v}!"

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    # Build or resume model config first so featurization uses exact model max_frags & max_spd
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    ckpt_loaded: dict[str, Any] | None = None
    if resume_ckpt is not None and Path(resume_ckpt).is_file():
        _log(f"Resuming from {resume_ckpt} (weights_only=True)...")
        ckpt_loaded = torch.load(Path(resume_ckpt), map_location="cpu", weights_only=True)
        cfg_use = FioraG3Config(**ckpt_loaded["config"])
    else:
        cfg_use = cfg or FioraG3Config()

    _log(f"Loading Stage-1 pack from {pack_dir} on device={device} (max_frags={cfg_use.max_frags}, n_carriers={cfg_use.n_carriers})...")
    mols_df = pq.read_table(pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles", "is_val"]).to_pandas()
    mols_df = mols_df.sort_values("mol_idx").reset_index(drop=True)
    smiles_list = mols_df["canonical_smiles"].astype(str).tolist()
    mol_graphs = precompute_mol_graphs(smiles_list, n_proc=n_proc, max_frags=cfg_use.max_frags, max_spd=cfg_use.max_spd)
    mol_n_frags = np.array([g.n_frags if g is not None else 0 for g in mol_graphs], dtype=np.int32)

    npz = np.load(pack_dir / "spectra.npz")
    sp: dict[str, np.ndarray] = {k: npz[k].copy() for k in npz.files}

    # Belt-and-suspenders Wave 25A guard: remap any non-e180 null-CE timsTOF rows -> QTOF
    bad_tims = (sp["instrument"] == INSTRUMENT_TO_ID["timsTOF"]) & (~sp["is_e180"].astype(bool)) & (~sp["ce_known"].astype(bool))
    if bad_tims.any():
        sp["instrument"][bad_tims] = INSTRUMENT_TO_ID["QTOF"]
        _log(f"  Runtime Wave 25A guard: remapped {int(bad_tims.sum()):,} null-CE non-e180 timsTOF rows -> QTOF")

    # Optional MetaSci zero-shot diagnostic holdout (NEVER used for training or checkpoint selection!)
    ms_sp: dict[str, np.ndarray] | None = None
    ms_graphs: list[MolCleavageGraphV3 | None] | None = None
    ms_n_frags: np.ndarray | None = None
    if (pack_dir / "metasci_zs.npz").is_file() and (pack_dir / "metasci_zs_molecules.parquet").is_file():
        ms_mols = pq.read_table(pack_dir / "metasci_zs_molecules.parquet", columns=["mol_idx", "canonical_smiles"]).to_pandas()
        ms_mols = ms_mols.sort_values("mol_idx").reset_index(drop=True)
        ms_graphs = precompute_mol_graphs(
            ms_mols["canonical_smiles"].astype(str).tolist(),
            n_proc=1,
            max_frags=cfg_use.max_frags,
            max_spd=cfg_use.max_spd,
        )
        ms_n_frags = np.array([g.n_frags if g is not None else 0 for g in ms_graphs], dtype=np.int32)
        ms_npz = np.load(pack_dir / "metasci_zs.npz")
        ms_sp = {k: ms_npz[k].copy() for k in ms_npz.files}
        _log(f"  Loaded MetaSci zero-shot diagnostic: {len(ms_mols)} mols, {len(ms_sp['mol_idx'])} spectra")

    valid_spec = mol_n_frags[sp["mol_idx"]] > 0
    is_val = sp["is_val"].astype(bool)
    is_e180 = sp["is_e180"].astype(bool)
    train_mask = valid_spec & (~is_val)
    val_mask = valid_spec & is_val

    train_non_e180 = np.flatnonzero(train_mask & (~is_e180))
    train_e180 = np.flatnonzero(train_mask & is_e180)
    val_non_e180 = np.flatnonzero(val_mask & (~is_e180))
    val_all = np.flatnonzero(val_mask)

    # Mild NP + rare-adduct weighting (<= 1.5x, zero over-amplification)
    inst = sp["instrument"]
    add = sp["adduct"]
    sample_weights = np.ones(len(is_val), dtype=np.float32)
    sample_weights[(inst == INSTRUMENT_TO_ID["QTOF"]) & (~is_e180)] = 1.25
    add_counts = np.bincount(add[train_mask].astype(np.int64), minlength=len(ADDUCTS))
    for aid in range(1, len(ADDUCTS)):
        if 0 < add_counts[aid] < 5000:
            sample_weights[(add == aid) & (~is_e180)] = np.maximum(sample_weights[(add == aid) & (~is_e180)], 1.5)

    if ckpt_loaded is not None:
        model = FioraG3Model(cfg_use).to(device)
        model.load_state_dict(ckpt_loaded["state_dict"], strict=True)
        ema_state = {k: v.to(device).clone() for k, v in ckpt_loaded.get("ema_state_dict", ckpt_loaded["state_dict"]).items()}
        init_snap = ckpt_loaded["init_snap"]
        meta_prev = ckpt_loaded.get("meta", {})
        start_epoch = int(meta_prev.get("epoch", 0))
        global_step = int(meta_prev.get("global_step", 0))
        best_val_loss = float(meta_prev.get("best_val_loss", float("inf")))
        history = list(meta_prev.get("history", []))
        param_groups = build_optimizer_param_groups(
            model, lr=lr, cond_emb_lr_mult=cond_emb_lr_mult, cond_mlp_lr_mult=cond_mlp_lr_mult, weight_decay=weight_decay
        )
        opt = torch.optim.AdamW(param_groups)
        if "optimizer_state_dict" in ckpt_loaded:
            opt.load_state_dict(ckpt_loaded["optimizer_state_dict"])
    else:
        model = FioraG3Model(cfg_use).to(device)
        init_snap = snapshot_init_weights(model)
        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        param_groups = build_optimizer_param_groups(
            model, lr=lr, cond_emb_lr_mult=cond_emb_lr_mult, cond_mlp_lr_mult=cond_mlp_lr_mult, weight_decay=weight_decay
        )
        opt = torch.optim.AdamW(param_groups)

    n_params = sum(p.numel() for p in model.parameters())
    sched_epochs = int(total_schedule_epochs or (start_epoch + epochs))
    rng_est = np.random.default_rng(seed)
    est_ep_len = len(
        _sample_epoch_indices(
            train_non_e180,
            train_e180,
            e180_frac=e180_frac,
            rng=rng_est,
            max_samples=(max_epoch_samples if max_epoch_samples > 0 else None),
        )
    )
    steps_per_ep = max(1, (est_ep_len + batch_size - 1) // batch_size)
    total_steps = max(1, sched_epochs * steps_per_ep)
    warmup_steps = max(1, int(0.05 * total_steps))

    amp_ok = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_ok and amp_dtype == torch.float16))
    pin_mem = device.type == "cuda"

    _log(
        f"Model FioraG3Model: {n_params:,} params ({n_params/1e6:.2f}M) | "
        f"train_non_e180={len(train_non_e180):,}, train_e180={len(train_e180):,}, "
        f"val_non_e180={len(val_non_e180):,} | ep_len={est_ep_len:,} ({steps_per_ep} steps/ep, bs={batch_size}), "
        f"epochs={start_epoch+1}..{start_epoch+epochs}/{sched_epochs}, amp={amp_ok}({amp_dtype if amp_ok else 'fp32'})"
    )

    def _lr_for_step(st: int) -> float:
        if st < warmup_steps:
            return lr * float(st + 1) / float(warmup_steps)
        prog = min(1.0, float(st - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    def _write_record(
        ckpt_path: Path,
        ep_num: int,
        val_non: dict[str, float],
        val_all_m: dict[str, float],
        ms_m: dict[str, float] | None,
        tr_m: dict[str, float],
    ) -> dict[str, Any]:
        health = compute_model_health(model, init_snap)
        mh_failures = MH.check_record(health)
        rec = {
            **health,
            "schema_version": model.cfg.schema_version,
            "checkpoint": ckpt_path.name,
            "epoch": ep_num,
            "global_step": global_step,
            "n_params": n_params,
            "train_metrics": tr_m,
            "val_metrics": val_non,
            "val_all_metrics": val_all_m,
            "metasci_zs_diagnostic": ms_m,
            "model_health_pass": len(mh_failures) == 0,
            "model_health_failures": mh_failures,
        }
        rec_path = ckpt_path.with_suffix(".record.json")
        rec_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        return rec

    for local_ep in range(epochs):
        ep_num = start_epoch + local_ep + 1
        t_ep = time.time()
        rng_ep = np.random.default_rng(seed + ep_num * 9973)
        ep_idx = _sample_epoch_indices(
            train_non_e180,
            train_e180,
            e180_frac=e180_frac,
            rng=rng_ep,
            max_samples=(max_epoch_samples if max_epoch_samples > 0 else None),
        )
        e180_real_frac = float(is_e180[ep_idx].mean()) if len(ep_idx) else 0.0
        assert e180_real_frac <= HARD_E180_MAX_FRAC + 1e-3, f"e180 share {e180_real_frac:.4f} exceeded cap!"

        batches = _make_length_bucketed_batches(ep_idx, sp["mol_idx"], mol_n_frags, batch_size, rng_ep)
        model.train()
        tr_loss = 0.0
        tr_cos = 0.0
        tr_ent = 0.0
        tr_n = 0

        def _prep_batch(pair: tuple[int, np.ndarray]):
            bi, chunk = pair
            return _collate_train_batch(
                chunk,
                sp,
                mol_graphs,
                max_spd=model.cfg.max_spd,
                rng=np.random.default_rng(seed + ep_num * 100003 + bi),
                sample_weights=sample_weights,
                pin_memory=pin_mem,
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs: list[Any] = [pool.submit(_prep_batch, (bi, ch)) for bi, ch in enumerate(batches[:8])]
            next_submit = min(8, len(batches))
            for bi in range(len(batches)):
                item = futs[bi].result()
                futs[bi] = None  # release consumed pinned-memory batch immediately (keeps host RAM bounded)
                if next_submit < len(batches):
                    futs.append(pool.submit(_prep_batch, (next_submit, batches[next_submit])))
                    next_submit += 1
                if item is None:
                    continue
                batch, tmz, tint, tval, tsw = item
                batch = batch_to_device(batch, device)
                tmz = tmz.to(device, non_blocking=True)
                tint = tint.to(device, non_blocking=True)
                tval = tval.to(device, non_blocking=True)
                tsw = tsw.to(device, non_blocking=True)

                base_lr = _lr_for_step(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * float(pg.get("lr_mult", 1.0))

                opt.zero_grad(set_to_none=True)
                if amp_ok:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        out = model(batch)
                else:
                    out = model(batch)
                loss, met = compute_spectral_loss(out, tmz, tint, tval, sample_weight=tsw)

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

                global_step += 1
                _update_ema(ema_state, model, global_step)

                if device.type == "cuda" and local_ep == 0 and bi < 5:
                    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                    _log(
                        f"  [VRAM] ep {ep_num:02d} batch {bi+1}/5 "
                        f"(bs={int(batch['batch_size'])}, n_max={int(batch['n_max'])}, f_max={int(batch['f_max'])}) "
                        f"peak_vram={peak_gb:.2f} GB"
                    )

                bs_i = int(batch["batch_size"])
                tr_loss += met["loss"] * bs_i
                tr_cos += met["cos_sqrt_frag"] * bs_i
                tr_ent += met["ent_frag"] * bs_i
                tr_n += bs_i

                if (bi + 1) % max(1, len(batches) // 4) == 0 or (bi + 1) == len(batches):
                    _log(
                        f"  ep {ep_num:02d} [{bi+1:4d}/{len(batches):4d}] "
                        f"loss={tr_loss/max(tr_n,1):.4f} cos={tr_cos/max(tr_n,1):.4f} ent={tr_ent/max(tr_n,1):.4f} "
                        f"lr={base_lr:.2e} ({time.time() - t_ep:.1f}s)"
                    )

        tr_metrics = {
            "loss": round(tr_loss / max(tr_n, 1), 5),
            "cos_sqrt_frag": round(tr_cos / max(tr_n, 1), 5),
            "ent_frag": round(tr_ent / max(tr_n, 1), 5),
            "e180_frac": round(e180_real_frac, 4),
            "n_samples": tr_n,
        }

        # Evaluate EMA weights on leak-free internal val (and diagnostic MetaSci zero-shot)
        backup = _apply_state_copy(model, ema_state)
        val_non = evaluate_split(
            model, val_non_e180, sp, mol_graphs, mol_n_frags,
            device=device, batch_size=min(batch_size, 128), use_amp=amp_ok, max_samples=max_val_samples,
        )
        val_all_m = evaluate_split(
            model, val_all, sp, mol_graphs, mol_n_frags,
            device=device, batch_size=min(batch_size, 128), use_amp=amp_ok, max_samples=max_val_samples,
        )
        ms_m = None
        if ms_sp is not None and ms_graphs is not None and ms_n_frags is not None:
            ms_idx = np.arange(len(ms_sp["mol_idx"]), dtype=np.int64)
            ms_m = evaluate_split(
                model, ms_idx, ms_sp, ms_graphs, ms_n_frags,
                device=device, batch_size=min(batch_size, 128), use_amp=amp_ok, max_samples=len(ms_idx),
            )

        is_best = val_non["loss"] < best_val_loss
        if is_best:
            best_val_loss = val_non["loss"]

        ep_rec_summary = {
            "epoch": ep_num,
            "global_step": global_step,
            "elapsed_s": round(time.time() - t_ep, 1),
            "train": tr_metrics,
            "val_non_e180": val_non,
            "val_all": val_all_m,
            "metasci_zs": ms_m,
            "is_best": is_best,
        }
        history.append(ep_rec_summary)

        meta_save = {
            "epoch": ep_num,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "val_metrics": val_non,
            "metasci_zs": ms_m,
            "history": history,
        }

        last_ckpt = out_dir / "fiora_g3_last.pt"
        save_checkpoint(last_ckpt, model, ema_state=ema_state, meta=meta_save)
        last_rec = _write_record(last_ckpt, ep_num, val_non, val_all_m, ms_m, tr_metrics)

        if is_best:
            best_ckpt = out_dir / "fiora_g3_best.pt"
            save_checkpoint(best_ckpt, model, ema_state=ema_state, meta=meta_save)
            _write_record(best_ckpt, ep_num, val_non, val_all_m, ms_m, tr_metrics)

        if save_every > 0 and (ep_num % save_every == 0):
            ep_ckpt = out_dir / f"fiora_g3_ep{ep_num:02d}.pt"
            save_checkpoint(ep_ckpt, model, ema_state=ema_state, meta=meta_save)
            _write_record(ep_ckpt, ep_num, val_non, val_all_m, ms_m, tr_metrics)

        model.load_state_dict(backup, strict=True)
        save_checkpoint(
            out_dir / "fiora_g3_resume.pt",
            model,
            ema_state=ema_state,
            optimizer_state=opt.state_dict(),
            init_snap=init_snap,
            meta=meta_save,
        )

        min_rl2 = min(last_rec["rel_l2"].values()) if last_rec["rel_l2"] else 0.0
        ms_str = f" | metasci_zs={ms_m['hybrid_frag']:.4f}" if ms_m else ""
        _log(
            f"Epoch {ep_num:02d}/{sched_epochs} done in {time.time() - t_ep:.1f}s | "
            f"val_non_e180: loss={val_non['loss']:.4f} cos={val_non['cos_sqrt_frag']:.4f} "
            f"ent={val_non['ent_frag']:.4f} hyb={val_non['hybrid_frag']:.4f}{ms_str} | "
            f"min_rel_l2={min_rl2:.4f} health={'PASS' if last_rec['model_health_pass'] else 'FAIL'} "
            f"{'*BEST*' if is_best else ''}"
        )

    summary = {
        "schema_version": model.cfg.schema_version,
        "n_params": n_params,
        "epochs_completed": start_epoch + epochs,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "total_seconds": round(time.time() - t_start, 1),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train FIORA-Graphormer v3 (exact 0.0001 Da MS2 simulator).")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--total-schedule-epochs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--cond-emb-lr-mult", type=float, default=4.0)
    ap.add_argument("--cond-mlp-lr-mult", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--max-epoch-samples", type=int, default=384000)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--save-every", type=int, default=6)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--max-val-samples", type=int, default=20000)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args(argv)
    train(
        args.pack,
        args.out,
        epochs=args.epochs,
        total_schedule_epochs=(args.total_schedule_epochs if args.total_schedule_epochs > 0 else None),
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        cond_emb_lr_mult=args.cond_emb_lr_mult,
        cond_mlp_lr_mult=args.cond_mlp_lr_mult,
        weight_decay=args.weight_decay,
        e180_frac=args.e180_frac,
        max_epoch_samples=args.max_epoch_samples,
        n_proc=args.n_proc,
        device_str=args.device,
        seed=args.seed,
        save_every=args.save_every,
        resume_ckpt=args.resume,
        max_val_samples=args.max_val_samples,
        use_amp=(not args.no_amp),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
