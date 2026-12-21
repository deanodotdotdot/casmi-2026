"""Trainer & chunked `dev04` scorer for `SubformulaStoichModel` (`exp-w3-subformula-stoich`).

Key properties:
  - Dual-polarity real + simulated (`GLACIER v2 pos/neg` + `GLACIER COCONUT`) training with
    dynamic same-formula hard negatives (`K_neg`) + in-batch negatives.
  - Compact bit-packed RDKit molecular feature cache (`~373 bytes/SMILES`, `< 100 MB` RAM for 200k SMILES).
  - Precomputed/cached stoichiometry peak tokens via `pipeline.spectra.subformula`.
  - Unseen 14-char-disjoint validation panel (`val_cho`, `val_neg`, `val_chno`, `val_composite`)
    with EMA weights (`decay=0.995`) and best-epoch selection (`best_epoch > 0`).
  - Full ML/DL Health Gates 1-5 recorded in `subformula_stoich_best_ema.record.json`:
      * per-module relative L2 weight movement (`rel_l2 >= 0.01`)
      * scalar clamp headroom (`>= 5%` for `logit_scale`, `alpha_peak`, `alpha_motif`)
      * `attention_mask_mode == "keys"` & `strip_stereo == False`
      * non-zero `adduct_emb` trained norm
  - Separate `--score-dev04-only` step so `colab_train_subformula.py` downloads trained checkpoints
    IMMEDIATELY after training before scoring `dev04_eval_pack`.

Usage:
  # Train:
  .venv/bin/python -I pipeline/results/track3_subformula_stoich/train_subformula.py \\
      --pack build/track3_subformula_stoich/train_pack \\
      --out build/track3_subformula_stoich/run_out --epochs 12 --device cuda

  # Score dev04_eval_pack (separate low-RAM chunked step):
  .venv/bin/python -I pipeline/results/track3_subformula_stoich/train_subformula.py \\
      --score-dev04-only \\
      --ckpt build/track3_subformula_stoich/run_out/subformula_stoich_best_ema.pt \\
      --dev04-pack build/track3_subformula_stoich/dev04_eval_pack \\
      --out build/track3_subformula_stoich/run_out --device cuda
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_PARENTS = Path(__file__).resolve().parents
ROOT = _PARENTS[3] if len(_PARENTS) > 3 else _PARENTS[-1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.isomer_rank.subformula_scorer import (  # noqa: E402
    ATOMPAIR_BITS,
    MACCS_BITS,
    MOL_FEAT_DIM,
    MORGAN_R2_BITS,
    MORGAN_R3_BITS,
    N_PHYS_DESC,
    SubformulaStoichModel,
    featurize_smiles_stoich,
    score_shortlist_subformula,
    stoich_adduct_id,
)
from pipeline.spectra.subformula import (  # noqa: E402
    DEFAULT_MAX_PEAKS,
    DEFAULT_TOL_PPM,
    PEAK_TOKEN_DIM,
    featurize_spectrum_subformula,
)

N_BIN_BITS = MORGAN_R2_BITS + MORGAN_R3_BITS + MACCS_BITS + ATOMPAIR_BITS  # 2215
N_PACKED_BYTES = (N_BIN_BITS + 7) // 8  # 277


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class CompactMolFeatureCache:
    """Bit-packed RDKit molecular feature cache (`~373 bytes/SMILES`) for low-RAM multi-epoch training."""

    def __init__(self) -> None:
        self._bits: dict[str, bytes] = {}
        self._desc: dict[str, np.ndarray] = {}

    def get(self, smiles: str) -> np.ndarray:
        b = self._bits.get(smiles)
        if b is not None:
            bits = np.unpackbits(np.frombuffer(b, dtype=np.uint8))[:N_BIN_BITS].astype(np.float32)
            desc = self._desc[smiles].astype(np.float32)
            out = np.empty(MOL_FEAT_DIM, dtype=np.float32)
            out[:N_BIN_BITS] = bits
            out[N_BIN_BITS:] = desc
            return out
        vec = featurize_smiles_stoich(smiles)
        packed = np.packbits((vec[:N_BIN_BITS] > 0.5).astype(np.uint8)).tobytes()
        self._bits[smiles] = packed
        self._desc[smiles] = vec[N_BIN_BITS:].astype(np.float16)
        return vec

    def get_batch(self, smiles_list: list[str]) -> np.ndarray:
        out = np.empty((len(smiles_list), MOL_FEAT_DIM), dtype=np.float32)
        for i, s in enumerate(smiles_list):
            out[i] = self.get(s)
        return out

    def __len__(self) -> int:
        return len(self._bits)


def compute_module_rel_l2(init_state: dict[str, torch.Tensor], final_state: dict[str, torch.Tensor]) -> dict[str, float]:
    """Gate 1: per-module relative L2 weight movement `||W_final - W_init|| / ||W_init||`."""
    groups = ("spec_encoder", "mol_encoder")
    out: dict[str, float] = {}
    for g in groups:
        num = 0.0
        den = 0.0
        for k, w0 in init_state.items():
            if not k.startswith(g + ".") or not w0.is_floating_point():
                continue
            w1 = final_state[k].detach().float().cpu()
            w0c = w0.detach().float().cpu()
            diff = w1 - w0c
            num += float((diff * diff).sum().item())
            den += float((w0c * w0c).sum().item())
        out[g] = round(math.sqrt(num) / max(math.sqrt(den), 1e-12), 6)
    return out


def build_health_record(
    model: SubformulaStoichModel,
    init_state: dict[str, torch.Tensor],
    *,
    best_epoch: int,
    best_val_composite: float,
    val_metrics: dict[str, Any],
    train_steps: int,
) -> dict[str, Any]:
    rel_l2 = compute_module_rel_l2(init_state, model.state_dict())
    sc = model.scalar_health()
    add_norm = float(model.spec_encoder.adduct_emb.weight.detach().float().norm().item())

    gates = {
        "gate1_spec_encoder_moved_ge_1pct": rel_l2["spec_encoder"] >= 0.01,
        "gate1_mol_encoder_moved_ge_1pct": rel_l2["mol_encoder"] >= 0.01,
        "gate1_best_epoch_gt_0": int(best_epoch) > 0,
        "gate2_scalars_healthy_ge_5pct_headroom": bool(sc["all_scalars_healthy"]),
        "gate2_adduct_emb_nonzero": add_norm > 1e-3,
        "gate3_attention_mask_keys": model.config.get("attention_mask_mode") == "keys",
        "gate4_strip_stereo_false": model.config.get("strip_stereo") is False,
        "gate5_positive_alphas": (sc["alpha_peak"] > 0.0) and (sc["alpha_motif"] > 0.0),
    }
    return {
        "arch": model.config["arch"],
        "config": dict(model.config),
        "best_epoch": int(best_epoch),
        "train_steps": int(train_steps),
        "best_val_composite": round(float(best_val_composite), 6),
        "val_metrics": val_metrics,
        "rel_l2_movement": rel_l2,
        "scalar_health": sc,
        "adduct_emb_norm": round(add_norm, 6),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


@torch.no_grad()
def evaluate_val_panel(
    model: SubformulaStoichModel,
    val_panel: pd.DataFrame,
    val_specs_by_k14: dict[str, list[dict[str, Any]]],
    mol_cache: CompactMolFeatureCache,
    device: torch.device,
    *,
    max_mols: int = 800,
) -> dict[str, float]:
    """Evaluate unseen 14-char-disjoint validation panel on CHO, CHNO, and negative-mode MRR."""
    model.eval()
    sub = val_panel.iloc[:max_mols] if len(val_panel) > max_mols else val_panel
    mrr_all: list[float] = []
    mrr_cho: list[float] = []
    mrr_neg: list[float] = []
    mrr_chno: list[float] = []
    mrr_tims: list[float] = []

    for r in sub.itertuples(index=False):
        specs = val_specs_by_k14.get(r.k14)
        if not specs:
            continue
        cands = [r.answer_smiles] + list(r.decoy_smiles)
        mol_f = torch.from_numpy(mol_cache.get_batch(cands)).to(device)
        mg, ms = model.encode_molecules(mol_f)  # [C, d], [C, S, dc]

        toks = np.stack([s["tokens"] for s in specs], axis=0)
        msks = np.stack([s["mask"] for s in specs], axis=0)
        adds = np.array([s["adduct_id"] for s in specs], dtype=np.int64)

        sg, pe, pw = model.encode_spectra(
            torch.from_numpy(toks).to(device),
            torch.from_numpy(msks).to(device),
            torch.from_numpy(adds).to(device),
        )
        logits = model.score_encoded_inbatch(sg, pe, pw, torch.from_numpy(msks).to(device), mg, ms)
        scores = logits.mean(dim=0).cpu().numpy()
        # Rank of index 0 (true answer), conservative tie-breaking
        rank = 1 + int(np.sum(scores[1:] >= scores[0]))
        rr = 1.0 / float(rank)
        mrr_all.append(rr)
        if r.el_class == "CHO":
            mrr_cho.append(rr)
        elif r.el_class == "CHNO":
            mrr_chno.append(rr)
        if r.has_neg:
            mrr_neg.append(rr)
        if r.has_tims:
            mrr_tims.append(rr)

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 5) if xs else 0.0

    c_mrr = _mean(mrr_cho)
    n_mrr = _mean(mrr_neg)
    h_mrr = _mean(mrr_chno)
    t_mrr = _mean(mrr_tims)
    a_mrr = _mean(mrr_all)
    comp = round(0.45 * c_mrr + 0.25 * n_mrr + 0.15 * h_mrr + 0.15 * (t_mrr if mrr_tims else a_mrr), 5)
    return {
        "val_all_mrr": a_mrr,
        "val_cho_mrr": c_mrr,
        "val_neg_mrr": n_mrr,
        "val_chno_mrr": h_mrr,
        "val_tims_mrr": t_mrr,
        "val_composite": comp,
        "n_val_eval": len(mrr_all),
    }


def score_dev04_pack(
    ckpt_path: Path,
    dev04_pack: Path,
    out_dir: Path,
    *,
    device: str = "auto",
    mol_chunk_size: int = 16384,
    processes: int = 1,
) -> Path:
    """Chunked low-RAM scoring of `dev04_eval_pack/` -> `dev04_subformula_scores.parquet`."""
    sl = pq.read_table(dev04_pack / "shortlist.parquet").to_pandas()
    sp = pq.read_table(dev04_pack / "spectra.parquet").to_pandas()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dev04_subformula_scores.parquet"

    score_col = np.full(len(sl), np.nan, dtype=np.float64)
    nspec_col = np.zeros(len(sl), dtype=np.int32)

    t0 = time.perf_counter()
    for ds in sorted(sl["dataset"].astype(str).unique().tolist()):
        if "casmi" in ds.lower():
            raise RuntimeError(f"STRICT CASMI LOCK violated: {ds!r}")
        ds_idx = np.flatnonzero(sl["dataset"].astype(str).to_numpy() == ds)
        sub_sl = sl.iloc[ds_idx]
        mols = sorted(sub_sl["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub_sl["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
        smiles_list = sub_sl["smiles"].astype(str).tolist()

        # Map each molecule_id -> causal parent_formula
        pf_map = dict(zip(sub_sl["molecule_id"].astype(str), sub_sl["parent_formula"].astype(str)))
        parent_formulas = [pf_map.get(m, "") for m in mols]

        sub_sp = sp[sp["dataset"].astype(str) == ds]
        spectra_rows = []
        for r in sub_sp.itertuples(index=False):
            mi = mol_map.get(str(r.molecule_id))
            if mi is None:
                continue
            spectra_rows.append({
                "mol_idx": mi,
                "ms2_mzs": r.ms2_mzs,
                "ms2_normalized_intensities": r.ms2_normalized_intensities,
                "adduct": r.adduct,
                "precursor_mz": r.precursor_mz,
                "collision_energy_ev": r.collision_energy_ev,
            })

        res = score_shortlist_subformula(
            ckpt_path,
            mol_arr,
            smiles_list,
            parent_formulas,
            spectra_rows,
            len(mols),
            device=device,
            mol_chunk_size=mol_chunk_size,
            processes=processes,
        )
        score_col[ds_idx] = res["score"]
        nspec_col[ds_idx] = res["n_spectra"]
        log(f"  scored {ds}: {len(ds_idx):,} rows ({len(mols):,} mols, {len(spectra_rows):,} spectra)")

    out_df = pd.DataFrame({
        "dataset": sl["dataset"],
        "molecule_id": sl["molecule_id"],
        "key": sl["key"],
        "orig_row": sl["orig_row"],
        "subformula_score": score_col,
        "n_spectra": nspec_col,
    })
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_path, compression="zstd")
    log(f"Wrote {out_path} ({len(out_df):,} rows) in {time.perf_counter() - t0:.1f}s")
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train or score SubformulaStoichModel.")
    ap.add_argument("--pack", type=Path, default=None, help="Path to train_pack directory.")
    ap.add_argument("--dev04-pack", type=Path, default=None, help="Path to dev04_eval_pack directory.")
    ap.add_argument("--ckpt", type=Path, default=None, help="Checkpoint path for --score-dev04-only.")
    ap.add_argument("--score-dev04-only", action="store_true", help="Only score dev04_eval_pack from --ckpt.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--k-neg", type=int, default=15, help="Same-formula hard negatives per query.")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-hidden", type=int, default=512)
    ap.add_argument("--d-cross", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-mol-slots", type=int, default=8)
    ap.add_argument("--max-train-seconds", type=int, default=1600)
    ap.add_argument("--val-max-mols", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--processes", type=int, default=1, help="Worker processes for RDKit fingerprinting in scoring.")
    ap.add_argument("--allow-health-fail", action="store_true")
    args = ap.parse_args(argv)

    if args.score_dev04_only:
        if args.ckpt is None or args.dev04_pack is None:
            raise ValueError("--score-dev04-only requires --ckpt and --dev04-pack")
        score_dev04_pack(args.ckpt, args.dev04_pack, args.out, device=args.device, processes=int(args.processes))
        return 0

    if args.pack is None:
        raise ValueError("Training requires --pack")

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    args.out.mkdir(parents=True, exist_ok=True)

    # Verify leakage audit before training
    audit = json.loads((args.pack / "leakage_audit.json").read_text())
    if any(int(v) != 0 for v in audit.get("leakage_hits", {}).values()):
        raise RuntimeError(f"Refusing to train on leaky pack: {audit['leakage_hits']}")
    if int(audit.get("casmi_files_read", -1)) != 0:
        raise RuntimeError("Refusing to train: casmi_files_read != 0")

    log(f"Loading train_pack from {args.pack} on device={dev}...")
    mols_df = pq.read_table(args.pack / "molecules.parquet").to_pandas()
    specs_df = pq.read_table(args.pack / "spectra.parquet").to_pandas()
    pools_df = pq.read_table(args.pack / "isomer_pools.parquet").to_pandas()
    val_panel = pq.read_table(args.pack / "val_panel.parquet").to_pandas()

    k14_to_smiles = dict(zip(mols_df["k14"].astype(str), mols_df["smiles"].astype(str)))
    pool_by_form: dict[str, list[str]] = collections.defaultdict(list)
    for r in pools_df.itertuples(index=False):
        pool_by_form[str(r.formula)].append(str(r.smiles))

    train_specs = specs_df[~specs_df["is_val"]].reset_index(drop=True)
    val_specs = specs_df[specs_df["is_val"]].reset_index(drop=True)
    log(f"Train spectra: {len(train_specs):,} | Val spectra: {len(val_specs):,} | Val panel: {len(val_panel):,}")

    # Pre-featurize validation spectra once
    val_specs_by_k14: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in val_specs.itertuples(index=False):
        tok, msk, _ = featurize_spectrum_subformula(
            r.ms2_mzs, r.ms2_normalized_intensities, r.formula, r.adduct, r.precursor_mz, r.collision_energy_ev
        )
        val_specs_by_k14[str(r.k14)].append({
            "tokens": tok,
            "mask": msk,
            "adduct_id": stoich_adduct_id(r.adduct),
        })

    # Sampling probabilities over train_specs
    weights = train_specs["sample_weight"].to_numpy(dtype=np.float64)
    weights = np.where(np.isfinite(weights) & (weights > 0.0), weights, 1.0)
    probs = weights / weights.sum()
    n_train_specs = len(train_specs)

    # Extract lightweight Python lists for fast indexing
    tr_k14 = train_specs["k14"].astype(str).tolist()
    tr_form = train_specs["formula"].astype(str).tolist()
    tr_add = train_specs["adduct"].astype(str).tolist()
    tr_pmz = train_specs["precursor_mz"].to_numpy(dtype=np.float64)
    tr_ce = train_specs["collision_energy_ev"].to_numpy(dtype=np.float64)
    tr_mzs = train_specs["ms2_mzs"].tolist()
    tr_ints = train_specs["ms2_normalized_intensities"].tolist()

    # Lazily cache peak tokens for sampled train spectra
    spec_tok_cache: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    mol_cache = CompactMolFeatureCache()

    def _get_spec_feat(idx: int) -> tuple[np.ndarray, np.ndarray, int]:
        hit = spec_tok_cache.get(idx)
        if hit is not None:
            return hit
        tok, msk, _ = featurize_spectrum_subformula(
            tr_mzs[idx], tr_ints[idx], tr_form[idx], tr_add[idx], float(tr_pmz[idx]), float(tr_ce[idx])
        )
        aid = stoich_adduct_id(tr_add[idx])
        spec_tok_cache[idx] = (tok, msk, aid)
        return tok, msk, aid

    model = SubformulaStoichModel(
        d_model=args.d_model,
        d_hidden=args.d_hidden,
        d_cross=args.d_cross,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_mol_slots=args.n_mol_slots,
        attention_mask_mode="keys",
        strip_stereo=False,
    ).to(dev)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_model = copy.deepcopy(model).to(dev)
    ema_model.eval()

    total_steps = int(args.epochs) * int(args.steps_per_epoch)
    warmup_steps = max(20, int(0.08 * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Initial epoch-0 validation reading
    t_start = time.perf_counter()
    v0 = evaluate_val_panel(ema_model, val_panel, val_specs_by_k14, mol_cache, dev, max_mols=args.val_max_mols)
    log(f"Epoch 0 (init): {v0}")

    best_val = -1.0
    best_epoch = 0
    best_val_metrics = v0
    history: list[dict[str, Any]] = [{"epoch": 0, "train_loss": None, "val": v0, "scalar_health": ema_model.scalar_health()}]
    global_step = 0
    ckpt_path = args.out / "subformula_stoich_best_ema.pt"
    rec_path = args.out / "subformula_stoich_best_ema.record.json"
    log_path = args.out / "train_log.json"

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        ep_loss = 0.0
        ep_steps = 0
        t_ep = time.perf_counter()

        for _ in range(int(args.steps_per_epoch)):
            if (time.perf_counter() - t_start) > float(args.max_train_seconds):
                log(f"Reached --max-train-seconds={args.max_train_seconds}s at epoch {epoch}, step {ep_steps}; stopping cleanly.")
                break

            batch_idx = rng.choice(n_train_specs, size=int(args.batch_size), replace=True, p=probs)
            bsz = len(batch_idx)
            k_cand = 1 + int(args.k_neg)

            pt_np = np.empty((bsz, DEFAULT_MAX_PEAKS, PEAK_TOKEN_DIM), dtype=np.float32)
            pm_np = np.empty((bsz, DEFAULT_MAX_PEAKS), dtype=bool)
            ad_np = np.empty(bsz, dtype=np.int64)
            cand_smis_flat: list[str] = []
            pos_smis: list[str] = []

            for bi, sidx in enumerate(batch_idx):
                tok, msk, aid = _get_spec_feat(int(sidx))
                pt_np[bi] = tok
                pm_np[bi] = msk
                ad_np[bi] = aid
                pos_s = k14_to_smiles[tr_k14[int(sidx)]]
                pos_smis.append(pos_s)
                cand_smis_flat.append(pos_s)

                pool = pool_by_form.get(tr_form[int(sidx)], [])
                negs = [s for s in pool if s != pos_s]
                if len(negs) >= int(args.k_neg):
                    pick = rng.choice(len(negs), size=int(args.k_neg), replace=False)
                    cand_smis_flat.extend(negs[int(p)] for p in pick)
                else:
                    cand_smis_flat.extend(negs)
                    # Backfill remaining negatives from random train molecules
                    need = int(args.k_neg) - len(negs)
                    for _ in range(need):
                        ri = int(rng.integers(n_train_specs))
                        cand_smis_flat.append(k14_to_smiles[tr_k14[ri]])

            # Deduplicate SMILES within batch for fast encoding
            uniq_s: list[str] = []
            s_map: dict[str, int] = {}
            cand_u_idx = np.empty(len(cand_smis_flat), dtype=np.int64)
            for i, s in enumerate(cand_smis_flat):
                u = s_map.get(s)
                if u is None:
                    u = len(uniq_s)
                    s_map[s] = u
                    uniq_s.append(s)
                cand_u_idx[i] = u

            mol_u_np = mol_cache.get_batch(uniq_s)
            pt_t = torch.from_numpy(pt_np).to(dev, non_blocking=True)
            pm_t = torch.from_numpy(pm_np).to(dev, non_blocking=True)
            ad_t = torch.from_numpy(ad_np).to(dev, non_blocking=True)
            mol_u_t = torch.from_numpy(mol_u_np).to(dev, non_blocking=True)
            cand_u_t = torch.from_numpy(cand_u_idx).to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                sg, pe, pw = model.encode_spectra(pt_t, pm_t, ad_t)
                mg_u, ms_u = model.encode_molecules(mol_u_t)

                mg_c = mg_u[cand_u_t].reshape(bsz, k_cand, -1)
                ms_c = ms_u[cand_u_t].reshape(bsz, k_cand, model.config["n_mol_slots"], -1)
                logits_hard = model.score_encoded(sg, pe, pw, pm_t, mg_c, ms_c)  # [B, 1+K_neg]
                targets_hard = torch.zeros(bsz, dtype=torch.long, device=dev)
                loss_hard = F.cross_entropy(logits_hard, targets_hard)

                # In-batch contrastive loss over positive molecules
                pos_u_t = cand_u_t[0::k_cand]
                logits_ib = model.score_encoded_inbatch(sg, pe, pw, pm_t, mg_u[pos_u_t], ms_u[pos_u_t])
                loss_ib = F.cross_entropy(logits_ib, torch.arange(bsz, device=dev))

                loss = 0.70 * loss_hard + 0.30 * loss_ib

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # EMA update
            with torch.no_grad():
                d_ema = float(args.ema_decay)
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(d_ema).add_(p_cur.data, alpha=1.0 - d_ema)

            ep_loss += float(loss.item())
            ep_steps += 1
            global_step += 1

        if ep_steps == 0:
            break

        mean_loss = ep_loss / float(ep_steps)
        vm = evaluate_val_panel(ema_model, val_panel, val_specs_by_k14, mol_cache, dev, max_mols=args.val_max_mols)
        sc = ema_model.scalar_health()
        log(
            f"Epoch {epoch}/{args.epochs} ({time.perf_counter() - t_ep:.1f}s): "
            f"loss={mean_loss:.4f} val_comp={vm['val_composite']:.5f} "
            f"(cho={vm['val_cho_mrr']:.4f} neg={vm['val_neg_mrr']:.4f} chno={vm['val_chno_mrr']:.4f}) "
            f"scale={sc['logit_scale']:.2f} a_pk={sc['alpha_peak']:.3f} a_mt={sc['alpha_motif']:.3f}"
        )
        history.append({"epoch": epoch, "train_loss": round(mean_loss, 5), "val": vm, "scalar_health": sc})

        if vm["val_composite"] > best_val:
            best_val = vm["val_composite"]
            best_epoch = epoch
            best_val_metrics = vm
            rec = build_health_record(
                ema_model,
                init_state,
                best_epoch=best_epoch,
                best_val_composite=best_val,
                val_metrics=best_val_metrics,
                train_steps=global_step,
            )
            ema_model.save(ckpt_path, extra_meta={"best_epoch": best_epoch, "val_metrics": best_val_metrics})
            rec_path.write_text(json.dumps(rec, indent=2) + "\n")

        if (time.perf_counter() - t_start) > float(args.max_train_seconds):
            break

    log_path.write_text(json.dumps({"best_epoch": best_epoch, "best_val_composite": best_val, "history": history}, indent=2) + "\n")
    final_rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
    log(f"Finished training: best_epoch={best_epoch}, best_val={best_val:.5f}, all_gates_passed={final_rec.get('all_gates_passed')}")

    if not args.allow_health_fail and not final_rec.get("all_gates_passed", False):
        raise RuntimeError(f"ML/DL Health Gates FAILED: {final_rec.get('gates')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
