"""Stage-1.5 Cosine-Tail (`Ep 17..24`) Trainer for `RingExo-Fwd v4` (Wave 31A Phase-2).

Warm-starts from the verified Stage-1 Ep-16 EMA weights inside `ringexo_v4_resume.pt`
(`weights_only=True`), runs 8 cosine-annealing epochs (`lr = 1.5e-4 -> 2e-6`) on the
100% leak-free W28A Stage-1 pack (`e180_frac = 0.22 <= 0.25`, `allow_pickle=False`,
zero CASMI / `sealed_1_3` / `final_slice_t1`), and writes BOTH:
  1. Incremental `ep16 -> ep24` `model_health.py` records (`ringexo_v4_s15_best.record.json`),
  2. Full-trajectory `ep0 -> ep24` `model_health.py` records
     (`ringexo_v4_s15_best_ep0_to_ep24.record.json`) anchored directly to the exact `ep0`
     `init_snap` saved inside `ringexo_v4_resume.pt`.

Stage-1.5 targeted real-spectrum upweighting (bounded `[1.0, 2.5]` relative boost,
combined with inverse-sqrt molecule frequency balancing):
  - `2.5x` on `[M+Na]+` and `[M+K]+` real `non-e180` spectra (+ `1.5x` on `e180` Na/K
    for Bruker timsTOF stepped-CE alkali adducts, targeting TIMS Bench `has_na_k`),
  - `1.5x` on `>500 Da` real `non-e180` natural products,
  - `1.5x` on `[M+CH2O2-H]-` real `non-e180` formate adducts (targeting the Stage-1 Ep-16
    formate gap identified in Step-1 adduct diagnostics),
  - `1.25x` on QTOF & rare adducts (`< 5,000` train spectra).

Differential LR groups (`slow_emb_lr_mult = 10.0`, `cond_mlp_lr_mult = 3.0`, `backbone = 1.0`)
ensure all `27/27` `TRACKED_MODULES` adapt cleanly (`rel_l2 >= 0.01`, `0` clamped scalars)
both incrementally (`ep16 -> ep24`) and across the full trajectory (`ep0 -> ep24`).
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

from pipeline import model_health as MH  # noqa: E402
from pipeline.ringexo_fwd.dataset import (  # noqa: E402
    HARD_E180_MAX_FRAC,
    load_stage1_pack,
    make_length_bucketed_batches,
    precompute_mol_graphs,
    sample_epoch_indices,
)
from pipeline.ringexo_fwd.featurizer import (  # noqa: E402
    ADDUCTS,
    ADDUCT_TO_ID,
    INSTRUMENT_TO_ID,
    RingExoGraph,
)
from pipeline.ringexo_fwd.loss import compute_dual_space_loss  # noqa: E402
from pipeline.ringexo_fwd.model import (  # noqa: E402
    RingExoConfig,
    RingExoFwdModel,
    batch_to_device,
    compute_model_health,
    save_checkpoint,
    snapshot_init_weights,
)
from pipeline.ringexo_fwd.train import (  # noqa: E402
    DeviceEMA,
    build_train_dataloader,
    evaluate_split,
)


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def build_s15_param_groups(
    model: RingExoFwdModel,
    *,
    lr: float = 1.5e-4,
    slow_emb_lr_mult: float = 10.0,
    cond_mlp_lr_mult: float = 3.0,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Build Stage-1.5 differential LR groups ensuring all 27/27 TRACKED_MODULES adapt cleanly.

    Small discrete conditioning & structural lookup tables (including `nl_pair_bias.step_emb`)
    get `slow_emb_lr_mult` (`10.0x` default, 0 WD); the two tiny 16-d high-norm count lookup
    tables (`n_cuts_emb`, `n_ring_cuts_emb`, 144 params total, Stage-1 norm 16-27) get
    `2.0 * slow_emb_lr_mult` (0 WD); conditioning MLPs, encoders, `prec_head`, and
    `nl_pair_bias` MLPs get `cond_mlp_lr_mult` (`3.0x` default); main GNN/Transformer/peak_head
    backbone gets `1.0x`.
    """
    tiny_high_norm_fast: list[torch.nn.Parameter] = []
    emb_fast: list[torch.nn.Parameter] = []
    mlp_decay: list[torch.nn.Parameter] = []
    mlp_nodecay: list[torch.nn.Parameter] = []
    bb_decay: list[torch.nn.Parameter] = []
    bb_nodecay: list[torch.nn.Parameter] = []

    high_norm_tiny_prefixes = (
        "n_cuts_emb.",
        "n_ring_cuts_emb.",
    )
    slow_emb_prefixes = (
        "cond_enc.adduct_emb.",
        "cond_enc.instrument_emb.",
        "cond_enc.ce_kind_emb.",
        "cond_enc.polarity_emb.",
        "frag_type_emb.",
        "loss_id_emb.",
        "loss_attn_emb.",
        "node_enc.embs.",
        "edge_enc.embs.",
        "lg_enc.embs.",
        "ring_enc.embs.",
        "nl_pair_bias.step_emb.",
    )
    mid_prefixes = (
        "cond_enc.",
        "global_vnode",
        "global_cond_proj.",
        "ring_cond_proj.",
        "frag_pool_gate.",
        "node_enc.",
        "edge_enc.",
        "lg_enc.",
        "ring_enc.",
        "prec_head.",
        "nl_pair_bias.",
    )

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = (
            (p.ndim <= 1)
            or name.endswith(".bias")
            or ("norm" in name.lower())
            or (name == "global_vnode")
        )
        if name.startswith(high_norm_tiny_prefixes):
            tiny_high_norm_fast.append(p)
        elif name.startswith(slow_emb_prefixes):
            emb_fast.append(p)
        elif name.startswith(mid_prefixes):
            (mlp_nodecay if is_nodecay else mlp_decay).append(p)
        else:
            (bb_nodecay if is_nodecay else bb_decay).append(p)

    groups: list[dict[str, Any]] = []
    if bb_decay:
        groups.append({
            "name": "backbone_decay",
            "params": bb_decay,
            "lr": float(lr),
            "lr_mult": 1.0,
            "weight_decay": float(weight_decay),
        })
    if bb_nodecay:
        groups.append({
            "name": "backbone_nodecay",
            "params": bb_nodecay,
            "lr": float(lr),
            "lr_mult": 1.0,
            "weight_decay": 0.0,
        })
    if mlp_decay:
        groups.append({
            "name": "cond_mlp_decay",
            "params": mlp_decay,
            "lr": float(lr) * float(cond_mlp_lr_mult),
            "lr_mult": float(cond_mlp_lr_mult),
            "weight_decay": float(weight_decay),
        })
    if mlp_nodecay:
        groups.append({
            "name": "cond_mlp_nodecay",
            "params": mlp_nodecay,
            "lr": float(lr) * float(cond_mlp_lr_mult),
            "lr_mult": float(cond_mlp_lr_mult),
            "weight_decay": 0.0,
        })
    if emb_fast:
        groups.append({
            "name": "slow_emb_fast",
            "params": emb_fast,
            "lr": float(lr) * float(slow_emb_lr_mult),
            "lr_mult": float(slow_emb_lr_mult),
            "weight_decay": 0.0,
        })
    if tiny_high_norm_fast:
        groups.append({
            "name": "high_norm_tiny_emb_fast",
            "params": tiny_high_norm_fast,
            "lr": float(lr) * float(2.0 * slow_emb_lr_mult),
            "lr_mult": float(2.0 * slow_emb_lr_mult),
            "weight_decay": 0.0,
        })

    n_listed = sum(len(g["params"]) for g in groups)
    n_total = sum(1 for p in model.parameters() if p.requires_grad)
    assert n_listed == n_total, f"Param group mismatch: {n_listed} vs {n_total}"
    return groups


def compute_stage15_sample_weights(
    sp: dict[str, np.ndarray],
    mol_mass_by_idx: np.ndarray,
    train_mask: np.ndarray,
    *,
    nak_weight: float = 2.5,
    heavy_weight: float = 1.5,
    heavy_mass_da: float = 500.0,
    formate_weight: float = 1.5,
) -> np.ndarray:
    """Compute Stage-1.5 bounded real-spectrum sample weights combined with inverse-sqrt molecule balancing.

    Targets:
      - `[M+Na]+` and `[M+K]+` (`2.5x` non-e180, `1.5x` e180 stepped-CE timsTOF)
      - `>500 Da` natural products (`1.5x` non-e180)
      - `[M+CH2O2-H]-` formate adducts (`1.5x` non-e180)
      - QTOF (`1.25x`) and rare adducts `< 5,000` train spectra (`1.5x`)
    """
    n_spec = len(sp["mol_idx"])
    n_mols = len(mol_mass_by_idx)
    is_e180 = sp["is_e180"].astype(bool)
    non_e180 = ~is_e180
    inst = sp["instrument"]
    add = sp["adduct"]
    spec_mass = mol_mass_by_idx[sp["mol_idx"]]

    # Base inverse-sqrt per-molecule frequency weight (consistent with Stage-1)
    mol_counts = np.bincount(sp["mol_idx"][train_mask], minlength=n_mols)
    base_w = (1.0 / np.sqrt(np.maximum(mol_counts[sp["mol_idx"]], 1.0))).astype(np.float64)

    # Bounded [1.0, max(2.5, nak_weight)] Stage-1.5 physics boost
    boost = np.ones(n_spec, dtype=np.float64)
    boost[(inst == INSTRUMENT_TO_ID["QTOF"]) & non_e180] = 1.25

    add_counts = np.bincount(add[train_mask].astype(np.int64), minlength=len(ADDUCTS))
    for aid in range(1, len(ADDUCTS)):
        if 0 < add_counts[aid] < 5000:
            boost[(add == aid) & non_e180] = np.maximum(boost[(add == aid) & non_e180], 1.5)

    if heavy_weight > 1.0:
        boost[(spec_mass > float(heavy_mass_da)) & non_e180] = np.maximum(
            boost[(spec_mass > float(heavy_mass_da)) & non_e180], float(heavy_weight)
        )

    fa_id = ADDUCT_TO_ID["[M+CH2O2-H]-"]
    if formate_weight > 1.0:
        boost[(add == fa_id) & non_e180] = np.maximum(
            boost[(add == fa_id) & non_e180], float(formate_weight)
        )

    na_id = ADDUCT_TO_ID["[M+Na]+"]
    k_id = ADDUCT_TO_ID["[M+K]+"]
    eff_nak = min(2.5, float(nak_weight))
    if eff_nak > 1.0:
        is_nak = (add == na_id) | (add == k_id)
        boost[is_nak & non_e180] = np.maximum(boost[is_nak & non_e180], eff_nak)
        boost[is_nak & is_e180] = np.maximum(boost[is_nak & is_e180], min(1.5, eff_nak))

    # Hard cap <= 2.5x relative boost per Stage-1.5 bounded-weighting contract
    boost = np.clip(boost, 1.0, 2.5)
    w = base_w * boost
    mean_tr = float(w[train_mask].mean()) if train_mask.any() else 1.0
    if mean_tr > 1e-12:
        w = w / mean_tr
    return w.astype(np.float32)


def _write_dual_records(
    ckpt_path: Path,
    model: RingExoFwdModel,
    *,
    s15_init_snap: dict[str, dict[str, torch.Tensor]],
    ep0_init_snap: dict[str, dict[str, torch.Tensor]] | None,
    ep0_init_err: float | None,
    init_ckpt_name: str,
    meta: dict[str, Any],
) -> tuple[Path, dict[str, Any], list[str], Path | None, list[str]]:
    """Write incremental (`ep16->ep24`) AND full-trajectory (`ep0->ep24`) `model_health.py` records."""
    ckpt_sha = _sha256_file(ckpt_path)
    ckpt_bytes = int(ckpt_path.stat().st_size)
    n_params = int(sum(p.numel() for p in model.parameters()))

    # 1. Incremental Stage-1.5 record (relative to Ep-16 warm-start weights)
    inc_health = compute_model_health(model, s15_init_snap)
    inc_rec: dict[str, Any] = {
        "schema_version": "ringexo_fwd_record/v4",
        "stage": "stage15_incremental_ep16_to_ep24",
        "init_checkpoint": init_ckpt_name,
        "checkpoint": str(ckpt_path.name),
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_bytes": ckpt_bytes,
        "n_params": n_params,
        "meta": meta,
        **inc_health,
    }
    inc_fails = MH.check_record(inc_rec)
    inc_rec["model_health_pass"] = len(inc_fails) == 0
    inc_rec["model_health_failures"] = inc_fails
    inc_path = ckpt_path.with_suffix(".record.json")
    tmp_inc = inc_path.with_suffix(".record.json.tmp")
    tmp_inc.write_text(json.dumps(inc_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_inc.replace(inc_path)

    # 2. Full-trajectory ep0 -> ep24 record (relative to exact ep0 init_snap)
    full_path: Path | None = None
    full_fails: list[str] = []
    if ep0_init_snap is not None:
        full_health = compute_model_health(model, ep0_init_snap)
        full_rec: dict[str, Any] = {
            "schema_version": "ringexo_fwd_record/v4",
            "stage": "stage1_plus_stage15_ep0_to_ep24",
            "init_checkpoint": "ep0_init_snap_from_resume_ckpt",
            "ep0_init_verified_max_abs_err_vs_ep16_record": ep0_init_err,
            "checkpoint": str(ckpt_path.name),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_bytes": ckpt_bytes,
            "n_params": n_params,
            "meta": meta,
            **full_health,
        }
        full_fails = MH.check_record(full_rec)
        full_rec["model_health_pass"] = len(full_fails) == 0
        full_rec["model_health_failures"] = full_fails
        full_path = ckpt_path.with_name(f"{ckpt_path.stem}_ep0_to_ep24.record.json")
        tmp_full = full_path.with_suffix(".record.json.tmp")
        tmp_full.write_text(json.dumps(full_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_full.replace(full_path)

    return inc_path, inc_rec, inc_fails, full_path, full_fails


def train_ringexo_s15(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    init_ckpt_path = Path(args.init_ckpt)
    if not init_ckpt_path.is_file():
        raise FileNotFoundError(f"Missing warm-start checkpoint: {init_ckpt_path}")
    if float(args.e180_frac) > HARD_E180_MAX_FRAC + 1e-9:
        raise ValueError(f"--e180-frac={args.e180_frac} violates hard cap <= {HARD_E180_MAX_FRAC}")

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))

    # Load warm-start checkpoint (`weights_only=True`) and extract exact ep0 init_snap if present
    ckpt_in = torch.load(init_ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt_in, dict) or "config" not in ckpt_in:
        raise ValueError(f"Invalid RingExo-Fwd v4 checkpoint: {init_ckpt_path}")
    cfg = RingExoConfig(**dict(ckpt_in["config"]))
    sd_key = "ema_state_dict" if ckpt_in.get("ema_state_dict") is not None else "state_dict"
    init_meta = dict(ckpt_in.get("meta") or {})
    prev_epoch = int(init_meta.get("epoch", 16))
    prev_step = int(init_meta.get("global_step", 0))
    ep0_init_snap: dict[str, dict[str, torch.Tensor]] | None = ckpt_in.get("init_snap")

    model = RingExoFwdModel(cfg).to(device)
    model.load_state_dict(ckpt_in[sd_key], strict=True)
    s15_init_snap = snapshot_init_weights(model)
    n_params = sum(p.numel() for p in model.parameters())

    # Fail-closed verification of ep0_init_snap against --ep16-record whenever init_snap is present
    ep0_init_err: float | None = None
    if ep0_init_snap is not None:
        if args.ep16_record is None or not Path(args.ep16_record).is_file():
            raise FileNotFoundError(
                "init_ckpt carries ep0 init_snap: --ep16-record must point to an existing Ep-16 .record.json "
                f"for fail-closed ep0 verification (got {args.ep16_record!r})"
            )
        ep16_rec = json.loads(Path(args.ep16_record).read_text(encoding="utf-8"))
        chk = compute_model_health(model, ep0_init_snap)
        ep0_init_err = float(
            max(abs(chk["rel_l2"][k] - float(ep16_rec["rel_l2"][k])) for k in ep16_rec["rel_l2"])
        )
        if ep0_init_err > 1e-4:
            raise ValueError(
                f"ep0_init_snap does not match {args.ep16_record}: max_abs_err={ep0_init_err:.6g}"
            )
        _log(f"Verified exact ep0_init_snap against {Path(args.ep16_record).name} (max_abs_err={ep0_init_err:.2e})")

    smiles, sp = load_stage1_pack(Path(args.pack), log_fn=_log)
    is_val = sp["is_val"].astype(bool)
    is_e180 = sp["is_e180"].astype(bool)
    train_non = np.flatnonzero((~is_val) & (~is_e180))
    train_e180 = np.flatnonzero((~is_val) & is_e180)
    val_non = np.flatnonzero(is_val & (~is_e180))
    val_e180 = np.flatnonzero(is_val & is_e180)

    if args.max_mols_smoke > 0:
        n_keep = min(int(args.max_mols_smoke), len(smiles))
        # Deterministic evenly strided selection spans diverse adducts/polarities/masses across the pack
        keep_mols = np.unique(np.linspace(0, len(smiles) - 1, n_keep, dtype=np.int64))
        mol_graphs_raw = precompute_mol_graphs(
            [smiles[i] for i in keep_mols],
            n_proc=max(1, min(int(args.n_proc), 4)),
            max_frags=int(cfg.max_frags),
            max_rings=int(cfg.max_rings),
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
            max_frags=int(cfg.max_frags),
            max_rings=int(cfg.max_rings),
            log_fn=_log,
        )

    mol_ok = np.array([g is not None for g in mol_graphs], dtype=bool)
    mol_n_frags = np.array([g.n_frags if g is not None else 0 for g in mol_graphs], dtype=np.int32)
    mol_mass_by_idx = np.array([g.mol_mass if g is not None else 0.0 for g in mol_graphs], dtype=np.float32)

    train_non = train_non[mol_ok[sp["mol_idx"][train_non]]]
    train_e180 = train_e180[mol_ok[sp["mol_idx"][train_e180]]]
    val_non = val_non[mol_ok[sp["mol_idx"][val_non]]]
    val_e180 = val_e180[mol_ok[sp["mol_idx"][val_e180]]]

    train_mask = np.zeros(len(sp["mol_idx"]), dtype=bool)
    train_mask[train_non] = True
    train_mask[train_e180] = True

    sample_weights = compute_stage15_sample_weights(
        sp,
        mol_mass_by_idx,
        train_mask,
        nak_weight=float(args.nak_weight),
        heavy_weight=float(args.heavy_weight),
        heavy_mass_da=float(args.heavy_mass_da),
        formate_weight=float(args.formate_weight),
    )

    na_id, k_id, fa_id = ADDUCT_TO_ID["[M+Na]+"], ADDUCT_TO_ID["[M+K]+"], ADDUCT_TO_ID["[M+CH2O2-H]-"]
    n_nak = int((train_mask & ((sp["adduct"] == na_id) | (sp["adduct"] == k_id))).sum())
    n_heavy = int((train_mask & (~is_e180) & (mol_mass_by_idx[sp["mol_idx"]] > float(args.heavy_mass_da))).sum())
    n_fa = int((train_mask & (~is_e180) & (sp["adduct"] == fa_id)).sum())
    _log(
        f"[stage15] Warm-started from {init_ckpt_path.name} ({sd_key}, ep={prev_epoch}, step={prev_step}) | "
        f"{n_params:,} params on {device} | Na/K({args.nak_weight}x)={n_nak:,}, "
        f">500Da({args.heavy_weight}x)={n_heavy:,}, Formate({args.formate_weight}x)={n_fa:,}"
    )

    # MetaSci zero-shot holdout
    ms_sp: dict[str, np.ndarray] | None = None
    ms_graphs: list[RingExoGraph | None] | None = None
    ms_nf: np.ndarray | None = None
    ms_path = Path(args.pack) / "metasci_zs.npz"
    if args.max_mols_smoke == 0 and ms_path.is_file():
        ms_mols = pq.read_table(
            Path(args.pack) / "metasci_zs_molecules.parquet", columns=["mol_idx", "canonical_smiles"]
        ).to_pandas().sort_values("mol_idx").reset_index(drop=True)
        ms_graphs = precompute_mol_graphs(
            ms_mols["canonical_smiles"].astype(str).tolist(),
            n_proc=1,
            max_frags=int(cfg.max_frags),
            max_rings=int(cfg.max_rings),
        )
        ms_nf = np.array([g.n_frags if g is not None else 0 for g in ms_graphs], dtype=np.int32)
        with np.load(ms_path, allow_pickle=False) as mnpz:
            ms_sp = {k: mnpz[k].copy() for k in mnpz.files}

    param_groups = build_s15_param_groups(
        model,
        lr=float(args.lr),
        slow_emb_lr_mult=float(args.slow_emb_lr_mult),
        cond_mlp_lr_mult=float(args.cond_mlp_lr_mult),
        weight_decay=float(args.weight_decay),
    )
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)
    ema = DeviceEMA(model, device=device)

    epochs = int(args.epochs)
    est_ep_samples = int(args.max_epoch_samples) if args.max_epoch_samples > 0 else (
        len(train_non) + min(len(train_e180), int(len(train_non) * args.e180_frac / max(1.0 - args.e180_frac, 1e-6)))
    )
    steps_per_ep = max(1, math.ceil(est_ep_samples / max(int(args.batch_size), 1)))
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(float(args.warmup_frac) * total_steps))
    if args.max_mols_smoke > 0:
        warmup_steps = min(warmup_steps, 4)

    lr_peak = float(args.lr)
    lr_min = float(args.min_lr)

    def _lr_for_step(st: int) -> float:
        if st < warmup_steps:
            return lr_peak * float(st + 1) / float(warmup_steps)
        prog = min(1.0, float(st - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * prog))

    amp_ok = bool((not args.no_amp) and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_ok and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pin_mem = device.type == "cuda"
    ema_decay = float(args.ema_decay)

    # Evaluate Ep-16 init baseline before Stage-1.5 step 1
    val_non_0 = evaluate_split(
        model, val_non, sp, mol_graphs, mol_n_frags,
        device=device, batch_size=int(args.batch_size), use_amp=amp_ok,
        max_samples=int(args.val_max_samples),
        fwd_weight=float(args.fwd_weight), nl_weight=float(args.nl_weight),
    )
    ms_0 = (
        evaluate_split(
            model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs, ms_nf,
            device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]),
            fwd_weight=float(args.fwd_weight), nl_weight=float(args.nl_weight),
        )
        if (ms_sp is not None and ms_graphs is not None and ms_nf is not None)
        else None
    )
    _log(
        f"[stage15] Init (ep={prev_epoch}) | val_non fwd={val_non_0['hybrid_frag']:.4f} "
        f"nl={val_non_0['hybrid_nl']:.4f} dual={val_non_0['dual_hybrid']:.4f}"
        + (f" | MetaSci={ms_0['hybrid_frag']:.4f}" if ms_0 else "")
    )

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

    best_val_score = -1.0
    best_healthy_val_score = -1.0
    have_healthy_best = False
    s15_step = 0
    vram_logged = False
    peak_vram_gb = 0.0
    history: list[dict[str, Any]] = []

    for ep_rel in range(1, epochs + 1):
        tot_ep = prev_epoch + ep_rel
        t_ep = time.time()
        rng_ep = np.random.default_rng(int(args.seed) + 20011 * ep_rel)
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

            cur_lr = _lr_for_step(s15_step)
            for g in opt.param_groups:
                g["lr"] = cur_lr * float(g["lr_mult"])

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

            s15_step += 1
            eff_ema = min(ema_decay, (1.0 + s15_step) / (10.0 + s15_step))
            ema.update(model, eff_ema)

            bs = int(batch["batch_size"])
            tr_loss_sum += m["loss"] * bs
            tr_fwd_sum += 0.5 * (m["cos_sqrt_frag"] + m["ent_frag"]) * bs
            tr_nl_sum += 0.5 * (m["cos_sqrt_nl"] + m["ent_nl"]) * bs
            tr_n += bs

            if device.type == "cuda" and (not vram_logged) and bi == min(4, len(batches) - 1):
                peak_vram_gb = torch.cuda.max_memory_allocated(device) / 1e9
                _log(f"[stage15] Peak GPU VRAM after first {bi + 1} batches: {peak_vram_gb:.2f} GB")
                vram_logged = True

        tr_loss = tr_loss_sum / max(tr_n, 1)
        tr_fwd = tr_fwd_sum / max(tr_n, 1)
        tr_nl = tr_nl_sum / max(tr_n, 1)

        orig_sd = ema.swap_into(model)
        val_non_m = evaluate_split(
            model, val_non, sp, mol_graphs, mol_n_frags,
            device=device, batch_size=int(args.batch_size), use_amp=amp_ok,
            max_samples=int(args.val_max_samples),
            fwd_weight=float(args.fwd_weight), nl_weight=float(args.nl_weight),
        )
        val_e180_m = (
            evaluate_split(
                model, val_e180, sp, mol_graphs, mol_n_frags,
                device=device, batch_size=int(args.batch_size), use_amp=amp_ok,
                max_samples=min(3000, int(args.val_max_samples)),
                fwd_weight=float(args.fwd_weight), nl_weight=float(args.nl_weight),
            )
            if len(val_e180)
            else {"n": 0, "dual_hybrid": 0.0, "hybrid_frag": 0.0, "hybrid_nl": 0.0}
        )
        ms_m = (
            evaluate_split(
                model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs, ms_nf,
                device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]),
                fwd_weight=float(args.fwd_weight), nl_weight=float(args.nl_weight),
            )
            if (ms_sp is not None and ms_graphs is not None and ms_nf is not None)
            else None
        )

        inc_health_check = compute_model_health(model, s15_init_snap)
        inc_fails_now = MH.check_record(inc_health_check)
        min_inc_rel = float(min(inc_health_check["rel_l2"].values()))
        full_fails_now = (
            MH.check_record(compute_model_health(model, ep0_init_snap))
            if ep0_init_snap is not None
            else []
        )
        is_healthy_now = (len(inc_fails_now) == 0) and (len(full_fails_now) == 0)

        ep_score = float(val_non_m["dual_hybrid"]) if val_non_m.get("n", 0) > 0 else float(1.0 - tr_loss)
        # Prefer model_health_pass == True (both incremental & ep0->ep24) when selecting best.pt
        if is_healthy_now:
            is_best = (not have_healthy_best) or (ep_score > best_healthy_val_score)
            if is_best:
                have_healthy_best = True
                best_healthy_val_score = ep_score
                best_val_score = ep_score
        else:
            is_best = (not have_healthy_best) and (ep_score > best_val_score)
            if is_best:
                best_val_score = ep_score

        ep_rec = {
            "s15_epoch": ep_rel,
            "total_epoch": tot_ep,
            "s15_step": s15_step,
            "global_step": prev_step + s15_step,
            "lr_end": round(_lr_for_step(max(0, s15_step - 1)), 8),
            "elapsed_s": round(time.time() - t_ep, 1),
            "train_n": tr_n,
            "train_loss": round(tr_loss, 5),
            "train_fwd_hybrid": round(tr_fwd, 5),
            "train_nl_hybrid": round(tr_nl, 5),
            "val_non_e180": val_non_m,
            "val_e180": val_e180_m,
            "metasci_zs": ms_m,
            "min_inc_rel_l2": round(min_inc_rel, 6),
            "inc_mh_fails": len(inc_fails_now),
            "full_mh_fails": len(full_fails_now),
            "model_health_pass_both": is_healthy_now,
            "is_best": is_best,
        }
        history.append(ep_rec)

        meta_ckpt = {
            "stage": "stage15",
            "s15_epoch": ep_rel,
            "epoch": tot_ep,
            "s15_step": s15_step,
            "global_step": prev_step + s15_step,
            "best_val_score": best_val_score,
            "train_loss": round(tr_loss, 5),
            "val_non_e180": val_non_m,
            "val_e180": val_e180_m,
            "metasci_zs": ms_m,
            "e180_frac": float(args.e180_frac),
            "nak_weight": float(args.nak_weight),
            "heavy_weight": float(args.heavy_weight),
            "formate_weight": float(args.formate_weight),
            "fwd_weight": float(args.fwd_weight),
            "nl_weight": float(args.nl_weight),
        }

        ema_cpu = ema.cpu_state_dict()
        inc_fails_saved = inc_fails_now
        full_fails_saved: list[str] = []
        if is_best:
            best_p = save_checkpoint(out_dir / "ringexo_v4_s15_best.pt", model, ema_state=ema_cpu, meta=meta_ckpt)
            _, _, inc_fails_saved, _, full_fails_saved = _write_dual_records(
                best_p,
                model,
                s15_init_snap=s15_init_snap,
                ep0_init_snap=ep0_init_snap,
                ep0_init_err=ep0_init_err,
                init_ckpt_name=init_ckpt_path.name,
                meta=meta_ckpt,
            )

        if ep_rel == epochs:
            last_p = save_checkpoint(out_dir / "ringexo_v4_s15_last.pt", model, ema_state=ema_cpu, meta=meta_ckpt)
            _, _, inc_fails_saved, _, full_fails_saved = _write_dual_records(
                last_p,
                model,
                s15_init_snap=s15_init_snap,
                ep0_init_snap=ep0_init_snap,
                ep0_init_err=ep0_init_err,
                init_ckpt_name=init_ckpt_path.name,
                meta=meta_ckpt,
            )

        ema.restore(model, orig_sd)
        del orig_sd
        save_checkpoint(
            out_dir / "ringexo_v4_s15_resume.pt",
            model,
            ema_state=ema_cpu,
            optimizer_state=opt.state_dict(),
            init_snap=ep0_init_snap if ep0_init_snap is not None else s15_init_snap,
            meta={**meta_ckpt, "history": history},
        )

        # Atomic summary update every epoch
        summary = {
            "schema_version": "ringexo_v4_s15_train_summary/v1",
            "stage": "stage15",
            "init_checkpoint": str(init_ckpt_path.name),
            "ep0_init_verified_max_abs_err": ep0_init_err,
            "n_params": int(n_params),
            "prev_epoch": prev_epoch,
            "s15_epochs_completed": ep_rel,
            "total_epoch": tot_ep,
            "s15_steps": s15_step,
            "global_step": prev_step + s15_step,
            "init_val_non_e180": val_non_0,
            "init_metasci_zs": ms_0,
            "best_val_score": round(best_val_score, 5),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "total_elapsed_s": round(time.time() - t_start, 1),
            "device": str(device),
            "config": {
                "epochs": epochs,
                "batch_size": int(args.batch_size),
                "lr": lr_peak,
                "min_lr": lr_min,
                "slow_emb_lr_mult": float(args.slow_emb_lr_mult),
                "cond_mlp_lr_mult": float(args.cond_mlp_lr_mult),
                "ema_decay": ema_decay,
                "e180_frac": float(args.e180_frac),
                "nak_weight": float(args.nak_weight),
                "heavy_weight": float(args.heavy_weight),
                "formate_weight": float(args.formate_weight),
                "max_epoch_samples": int(args.max_epoch_samples),
            },
            "history": history,
        }
        sum_p = out_dir / "train_summary_s15.json"
        tmp_s = sum_p.with_suffix(".json.tmp")
        tmp_s.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_s.replace(sum_p)

        ms_str = f" | MetaSci={ms_m['hybrid_frag']:.4f}" if ms_m else ""
        _log(
            f"[stage15] Ep {tot_ep:02d} ({ep_rel}/{epochs}, {ep_rec['elapsed_s']:.1f}s, lr={ep_rec['lr_end']:.2e}) "
            f"tr_loss={tr_loss:.4f} | val_non fwd={val_non_m['hybrid_frag']:.4f} nl={val_non_m['hybrid_nl']:.4f} "
            f"dual={val_non_m['dual_hybrid']:.4f}{ms_str} | min_inc_l2={min_inc_rel:.4f} "
            f"mh_inc={len(inc_fails_saved)} mh_full={len(full_fails_saved)}"
            + (" *BEST*" if is_best else "")
        )

    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-1.5 Cosine-Tail Trainer for RingExo-Fwd v4 (Ep 17..24).")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--ep16-record", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=2.0e-6)
    ap.add_argument("--slow-emb-lr-mult", type=float, default=10.0)
    ap.add_argument("--cond-mlp-lr-mult", type=float, default=3.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--nak-weight", type=float, default=2.5)
    ap.add_argument("--heavy-weight", type=float, default=1.5)
    ap.add_argument("--heavy-mass-da", type=float, default=500.0)
    ap.add_argument("--formate-weight", type=float, default=1.5)
    ap.add_argument("--fwd-weight", type=float, default=0.70)
    ap.add_argument("--nl-weight", type=float, default=0.30)
    ap.add_argument("--adduct-drop", type=float, default=0.05)
    ap.add_argument("--inst-drop", type=float, default=0.15)
    ap.add_argument("--ce-drop", type=float, default=0.15)
    ap.add_argument("--max-epoch-samples", type=int, default=256000)
    ap.add_argument("--val-max-samples", type=int, default=12000)
    ap.add_argument("--n-proc", type=int, default=12)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--max-mols-smoke", type=int, default=0)
    args = ap.parse_args(argv)
    train_ringexo_s15(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
