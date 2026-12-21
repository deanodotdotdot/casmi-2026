"""W13-B MS-BART fine-tuning + Phase-0 44-target kill-test evaluator (pure PyTorch + RDKit).

Satisfies all Section 4 & ML Health Gates:
  - Zero live frozen models in the training loop (all Morgan-4096 FPs & SELFIES precomputed).
  - Realistic noisy-FP augmentation (25% clean + 40% continuous Beta noise + 35% binary noise,
    Tanimoto in [0.50, 0.78]) so the decoder generalizes to Stage-1 predicted FP probabilities.
  - 100-step GPU timing + projected wall-clock & CU guard using `pipeline.colab_client.APPROX_CU_PER_HR`,
    auto-aborting if projected wall-clock > 60 min or projected CU > 2.8 CU.
  - `.record.json` saving per-module `rel_l2 >= 0.01`, scalar/embedding health, and checkpoint SHA-256.
  - Phase-0 kill-test evaluation on (1) Clean oracle FP (T=1.0) and (2) Realistic noisy FP (T=0.60,
    3 seeded realizations) across the 36 MSG-unseen NPs and 14 hard timsTOF misses (Top-80 exact IK14).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parent, *here.parents):
        if (p / "pipeline" / "__init__.py").is_file():
            return p
    return here.parent


REPO_ROOT = _resolve_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.denovo.bart_model import (
    BartConfig,
    BartForConditionalGeneration,
    check_scalar_and_embedding_health,
    compute_module_weight_movement,
)
from pipeline.denovo.canonicalize import canonicalize_exact_formula_candidates
from pipeline.denovo.fingerprints import (
    corrupt_fp_to_tanimoto,
    load_real_fp_posteriors,
    smiles_to_morgan4096,
    tanimoto_binary,
    unpack_fp4096,
)
from pipeline.denovo.formula_constraints import (
    HeavyAtomBudgetLogitsProcessor,
    build_vocab_heavy_matrix,
    parse_heavy_counts,
)
from pipeline.denovo.safetensors_reader import load_state_dict_file, sha256_file
from pipeline.denovo.selfies_codec import (
    decode_selfies_to_smiles,
    join_selfies_tokens,
    split_selfies_tokens,
)
from pipeline.formula.rules import unpack_keys


class CoconutSelfiesDataset(Dataset):
    """Precomputed leak-free COCONUT 2.0 (Formula + Morgan-4096 FP) -> SELFIES dataset."""

    def __init__(
        self,
        parquet_path: Path,
        vocab: list[str],
        *,
        split: str = "train",
        max_len: int = 192,
        augment_noise: bool = True,
        seed: int = 42,
        max_rows: int | None = None,
    ) -> None:
        tbl = pq.read_table(
            parquet_path,
            columns=["formula_key", "rdbe", "selfies", "fp4096_packed", "split"],
        )
        splits = tbl["split"].to_pylist()
        idx = [i for i, s in enumerate(splits) if s == split]
        if max_rows is not None and len(idx) > max_rows:
            idx = idx[:max_rows]
        sub = tbl.take(idx)

        self.formula_keys = sub["formula_key"].to_numpy(zero_copy_only=False).astype(np.uint64)
        self.rdbes = sub["rdbe"].to_numpy(zero_copy_only=False).astype(np.float32)
        self.selfies = sub["selfies"].to_pylist()
        self.fps_packed = sub["fp4096_packed"].to_pylist()

        self.tok2id = {t: i for i, t in enumerate(vocab)}
        self.bos_id = self.tok2id.get("<s>", 0)
        self.pad_id = self.tok2id.get("<pad>", 1)
        self.eos_id = self.tok2id.get("</s>", 2)
        self.unk_id = self.tok2id.get("<unk>", 3)
        self.max_len = int(max_len)
        self.augment_noise = bool(augment_noise)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.selfies)

    def __getitem__(self, i: int) -> dict[str, Any]:
        counts = unpack_keys(np.array([self.formula_keys[i]], dtype=np.uint64))[0].astype(np.float32)
        fvec = np.concatenate([counts, np.array([self.rdbes[i]], dtype=np.float32)], axis=0)
        fp_bits = unpack_fp4096(self.fps_packed[i])

        if self.augment_noise:
            rng = np.random.default_rng(self.seed + i * 131 + int(torch.randint(0, 10_000_000, (1,)).item()))
            u = float(rng.random())
            if u < 0.25:
                fp_in = fp_bits.astype(np.float32)
            elif u < 0.65:
                t_tgt = float(rng.uniform(0.50, 0.78))
                fp_in, _ = corrupt_fp_to_tanimoto(fp_bits, t_tgt, rng, mode="continuous")
            else:
                t_tgt = float(rng.uniform(0.50, 0.78))
                fp_in, _ = corrupt_fp_to_tanimoto(fp_bits, t_tgt, rng, mode="binary")
        else:
            fp_in = fp_bits.astype(np.float32)

        toks = split_selfies_tokens(self.selfies[i])[: self.max_len - 1]
        # Align with BartForConditionalGeneration.generate(): dec_in starts with decoder_start_token_id,
        # so step 0 predicts tok[0] directly (no redundant leading bos_token_id).
        ids = [self.tok2id.get(t, self.unk_id) for t in toks] + [self.eos_id]
        return {
            "formula_vec": torch.from_numpy(fvec),
            "fp_vec": torch.from_numpy(fp_in),
            "token_ids": torch.tensor(ids, dtype=torch.long),
        }


def _collate_fn(batch: list[dict[str, Any]], *, pad_id: int, decoder_start_id: int) -> dict[str, torch.Tensor]:
    fvecs = torch.stack([b["formula_vec"] for b in batch], dim=0)
    fpvecs = torch.stack([b["fp_vec"] for b in batch], dim=0)
    max_t = max(b["token_ids"].numel() for b in batch)
    bsz = len(batch)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)
    dec_in = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    for i, b in enumerate(batch):
        ids = b["token_ids"]
        n = ids.numel()
        labels[i, :n] = ids
        dec_in[i, 0] = decoder_start_id
        if n > 1:
            dec_in[i, 1:n] = ids[:-1]
    return {
        "formula_vec": fvecs,
        "fp_vec": fpvecs,
        "decoder_input_ids": dec_in,
        "labels": labels,
    }


def detect_gpu_type() -> str:
    if not torch.cuda.is_available():
        return "CPU"
    name = torch.cuda.get_device_name(0).upper()
    for k in ("H100", "A100", "L4", "T4"):
        if k in name:
            return k
    return "L4"


@torch.no_grad()
def evaluate_targets_44(
    model: BartForConditionalGeneration,
    targets_parquet: Path,
    vocab: list[str],
    *,
    device: torch.device,
    n_samples: int = 256,
    batch_size: int = 64,
    max_new_tokens: int = 160,
    temperature: float = 0.9,
    top_p: float = 0.95,
    noisy_tanimoto: float = 0.60,
    noisy_seeds: tuple[int, ...] = (101, 102, 103),
    real_fp_posteriors_path: Path | None = None,
    wheel_path: str | None = None,
) -> dict[str, Any]:
    """Run Phase-0 evaluation on clean oracle FP, synthetic noisy FP, and optional real PG-03 FP posteriors."""
    model.eval()
    tbl = pq.read_table(targets_parquet)
    rows = tbl.to_pylist()
    deltas_np, dis_np = build_vocab_heavy_matrix(vocab, allowed_special_ids=(model.config.eos_token_id,))
    vocab_deltas = torch.from_numpy(deltas_np).to(device)
    disallowed = torch.from_numpy(dis_np).to(device)
    id2tok = vocab

    real_posteriors: dict[tuple[str, str], np.ndarray] | None = None
    if real_fp_posteriors_path is not None and Path(real_fp_posteriors_path).is_file():
        real_posteriors = load_real_fp_posteriors(real_fp_posteriors_path)
        missing_targets = [
            (r["dataset"], r["molecule_id"])
            for r in rows
            if (r["dataset"], r["molecule_id"]) not in real_posteriors
        ]
        if missing_targets:
            raise ValueError(
                f"real_fp_posteriors missing {len(missing_targets)}/{len(rows)} targets: {missing_targets[:5]}"
            )

    modes: list[tuple[str, float, int, str]] = [
        ("oracle_fp", 1.0, 0, "binary"),
    ]
    for s in noisy_seeds:
        modes.append((f"noisy_bin_s{s}", noisy_tanimoto, s, "binary"))
        modes.append((f"noisy_cont_s{s}", noisy_tanimoto, s, "continuous"))
    if real_posteriors is not None:
        modes.extend([
            ("real_pg03_prob", -1.0, 201, "real_prob"),
            ("real_pg03_tau35", 0.35, 202, "real_tau"),
            ("real_pg03_tau50", 0.50, 203, "real_tau"),
        ])

    mode_results: dict[str, Any] = {}
    use_amp = device.type == "cuda"

    for mode_name, tgt_t, seed, noise_kind in modes:
        t0 = time.perf_counter()
        per_mol: list[dict[str, Any]] = []
        realized_tans: list[float] = []

        for idx, r in enumerate(rows):
            counts = unpack_keys(np.array([int(r["formula_key"])], dtype=np.uint64))[0].astype(np.float32)
            fvec_np = np.concatenate([counts, np.array([float(r["rdbe"])], dtype=np.float32)], axis=0)
            heavy_np = parse_heavy_counts(r["formula"])
            fp_clean = unpack_fp4096(r["fp4096_packed"])
            if noise_kind == "real_prob":
                assert real_posteriors is not None
                fp_in = real_posteriors[(r["dataset"], r["molecule_id"])].astype(np.float32, copy=False)
                real_t = tanimoto_binary(fp_clean, fp_in)
            elif noise_kind == "real_tau":
                assert real_posteriors is not None
                raw_p = real_posteriors[(r["dataset"], r["molecule_id"])]
                fp_in = (raw_p >= float(tgt_t)).astype(np.float32)
                real_t = tanimoto_binary(fp_clean, fp_in)
            elif tgt_t >= 1.0:
                fp_in = fp_clean.astype(np.float32)
                real_t = 1.0
            else:
                rng = np.random.default_rng(seed * 1000 + idx)
                fp_in, real_t = corrupt_fp_to_tanimoto(fp_clean, tgt_t, rng, mode=noise_kind)
            realized_tans.append(real_t)

            all_smiles: list[str] = []
            all_lps: list[float] = []
            gen = torch.Generator(device=device).manual_seed(seed * 10000 + idx + 7)
            mol_t0 = time.perf_counter()

            n_done = 0
            while n_done < n_samples:
                cur_b = min(batch_size, n_samples - n_done)
                f_b = torch.from_numpy(fvec_np).to(device).unsqueeze(0).expand(cur_b, -1)
                fp_b = torch.from_numpy(fp_in).to(device).unsqueeze(0).expand(cur_b, -1)
                h_b = torch.from_numpy(heavy_np).to(device).unsqueeze(0).expand(cur_b, -1)
                proc = HeavyAtomBudgetLogitsProcessor(
                    h_b,
                    vocab_deltas,
                    disallowed,
                    eos_token_id=model.config.eos_token_id,
                    pad_token_id=model.config.pad_token_id,
                    bos_token_id=model.config.bos_token_id,
                    unk_token_id=vocab.index("<unk>") if "<unk>" in vocab else None,
                    require_exact_heavy_before_eos=True,
                )
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    seqs, lps = model.generate(
                        formula_vec=f_b,
                        fp_vec=fp_b,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        do_sample=True,
                        logits_processor=proc,
                        generator=gen,
                    )
                seqs_cpu = seqs.cpu().tolist()
                lps_cpu = lps.cpu().tolist()
                for seq, lp in zip(seqs_cpu, lps_cpu):
                    toks: list[str] = []
                    for tid in seq[1:]:
                        if tid == model.config.eos_token_id or tid == model.config.pad_token_id:
                            break
                        if 0 <= tid < len(id2tok):
                            toks.append(id2tok[tid])
                    sf = join_selfies_tokens(toks)
                    smi = decode_selfies_to_smiles(sf, wheel_path=wheel_path) if sf else None
                    all_smiles.append(smi or "")
                    all_lps.append(float(lp))
                n_done += cur_b

            gpu_s = time.perf_counter() - mol_t0
            canon = canonicalize_exact_formula_candidates(
                all_smiles,
                r["formula"],
                log_probs=all_lps,
                top_k=80,
            )
            truth_ik14s = {r["ik14"]} | {str(k)[:14] for k in json.loads(r["truth_keys_json"])}
            hit_rank: int | None = None
            best_tan = 0.0
            for rank_i, cand in enumerate(canon.candidates, start=1):
                if cand.ik14 in truth_ik14s and hit_rank is None:
                    hit_rank = rank_i
                cfp = smiles_to_morgan4096(cand.smiles)
                if cfp is not None:
                    best_tan = max(best_tan, tanimoto_binary(fp_clean, cfp))

            per_mol.append({
                "molecule_id": r["molecule_id"],
                "dataset": r["dataset"],
                "formula": r["formula"],
                "is_unseen_36": bool(r["is_unseen_36"]),
                "is_hard_timstof_14": bool(r["is_hard_timstof_14"]),
                "realized_input_tanimoto": round(real_t, 4),
                "n_valid": canon.n_valid_rdkit,
                "n_exact": canon.n_exact_formula,
                "n_unique_exact": canon.n_unique_exact,
                "hit_top80": hit_rank is not None,
                "hit_rank": hit_rank,
                "best_cand_tanimoto": round(best_tan, 4),
                "gen_s": round(gpu_s, 3),
            })

        def _slice(pred):
            sub = [m for m in per_mol if pred(m)]
            n = len(sub)
            hits = sum(1 for m in sub if m["hit_top80"])
            return {
                "n": n,
                "hits_top80": hits,
                "recall_pct": round(100.0 * hits / max(1, n), 2),
                "mean_valid_rate": round(float(np.mean([m["n_valid"] / max(1, n_samples) for m in sub])), 4),
                "mean_exact_rate": round(float(np.mean([m["n_exact"] / max(1, n_samples) for m in sub])), 4),
                "mean_unique_exact": round(float(np.mean([m["n_unique_exact"] for m in sub])), 2),
                "mean_best_tanimoto": round(float(np.mean([m["best_cand_tanimoto"] for m in sub])), 4),
                "mean_gen_s_per_mol": round(float(np.mean([m["gen_s"] for m in sub])), 3),
            }

        mode_results[mode_name] = {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "mean_input_tanimoto": round(float(np.mean(realized_tans)), 4),
            "unseen_36": _slice(lambda m: m["is_unseen_36"]),
            "hard_timstof_14": _slice(lambda m: m["is_hard_timstof_14"]),
            "union_44": _slice(lambda m: True),
            "molecules": per_mol,
        }

    # Aggregate noisy-FP seeds for the Go/No-Go gate
    noisy_bin_unseen = [mode_results[f"noisy_bin_s{s}"]["unseen_36"]["hits_top80"] for s in noisy_seeds]
    noisy_cont_unseen = [mode_results[f"noisy_cont_s{s}"]["unseen_36"]["hits_top80"] for s in noisy_seeds]
    noisy_bin_tims = [mode_results[f"noisy_bin_s{s}"]["hard_timstof_14"]["hits_top80"] for s in noisy_seeds]
    noisy_cont_tims = [mode_results[f"noisy_cont_s{s}"]["hard_timstof_14"]["hits_top80"] for s in noisy_seeds]

    best_noisy_unseen = max(float(np.mean(noisy_bin_unseen)), float(np.mean(noisy_cont_unseen)))
    best_noisy_tims = max(float(np.mean(noisy_bin_tims)), float(np.mean(noisy_cont_tims)))
    gate_go = (best_noisy_unseen >= 4.0) or (best_noisy_tims >= 2.0)

    gate_summary: dict[str, Any] = {
        "oracle_unseen_36_hits": mode_results["oracle_fp"]["unseen_36"]["hits_top80"],
        "oracle_hard_timstof_14_hits": mode_results["oracle_fp"]["hard_timstof_14"]["hits_top80"],
        "mean_noisy_bin_unseen_36": round(float(np.mean(noisy_bin_unseen)), 2),
        "mean_noisy_cont_unseen_36": round(float(np.mean(noisy_cont_unseen)), 2),
        "mean_noisy_bin_hard_timstof_14": round(float(np.mean(noisy_bin_tims)), 2),
        "mean_noisy_cont_hard_timstof_14": round(float(np.mean(noisy_cont_tims)), 2),
    }
    if real_posteriors is not None:
        for rm in ("real_pg03_prob", "real_pg03_tau35", "real_pg03_tau50"):
            gate_summary[f"{rm}_unseen_36_hits"] = mode_results[rm]["unseen_36"]["hits_top80"]
            gate_summary[f"{rm}_hard_timstof_14_hits"] = mode_results[rm]["hard_timstof_14"]["hits_top80"]
            gate_summary[f"{rm}_mean_input_binT"] = mode_results[rm]["mean_input_tanimoto"]

    return {
        "schema_version": "w13b_phase0_eval/v1",
        "casmi_files_read": 0,
        "n_samples_per_mol": n_samples,
        "real_fp_posteriors_path": str(real_fp_posteriors_path) if real_posteriors is not None else None,
        "gate_decision": "GO" if gate_go else ("STOP" if best_noisy_unseen < 3.0 else "BORDERLINE"),
        "gate_summary": gate_summary,
        "modes": mode_results,
    }


def train_msbart(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    gpu_type = detect_gpu_type()
    cu_per_hr = float(APPROX_CU_PER_HR.get(gpu_type, 2.73)) if device.type == "cuda" else 0.0

    vocab: list[str] = json.loads(Path(args.vocab_json).read_text(encoding="utf-8"))
    if args.base_config and Path(args.base_config).is_file():
        cfg_dict = json.loads(Path(args.base_config).read_text(encoding="utf-8"))
        cfg = BartConfig.from_dict(cfg_dict)
        cfg.vocab_size = len(vocab)
    else:
        cfg = BartConfig(
            vocab_size=len(vocab),
            d_model=args.d_model,
            encoder_layers=args.encoder_layers,
            decoder_layers=args.decoder_layers,
            encoder_attention_heads=args.heads,
            decoder_attention_heads=args.heads,
            encoder_ffn_dim=args.d_model * 4,
            decoder_ffn_dim=args.d_model * 4,
            n_fp_tokens=args.n_fp_tokens,
        )

    model = BartForConditionalGeneration(cfg, use_fp_adapter=True).to(device)
    loaded_base = None
    if args.base_checkpoint and Path(args.base_checkpoint).is_file():
        sd = load_state_dict_file(args.base_checkpoint, device="cpu")
        cur_sd = model.state_dict()
        shape_skipped: list[str] = []
        filtered_sd: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k in cur_sd and tuple(v.shape) != tuple(cur_sd[k].shape):
                shape_skipped.append(f"{k}:{tuple(v.shape)}!={tuple(cur_sd[k].shape)}")
                continue
            filtered_sd[k] = v
        missing, unexpected = model.load_hf_bart_state_dict(filtered_sd, strict_bart=False)
        loaded_base = {
            "path": str(args.base_checkpoint),
            "sha256": sha256_file(args.base_checkpoint),
            "n_loaded": len(filtered_sd),
            "n_shape_skipped": len(shape_skipped),
            "shape_skipped": shape_skipped[:10],
            "n_missing": len(missing),
            "n_unexpected": len(unexpected),
        }

    # Snapshot initial weights for ML Health Gate #1 (rel_l2 >= 0.01)
    init_state = {k: v.detach().float().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    train_ds = CoconutSelfiesDataset(
        Path(args.pack_parquet),
        vocab,
        split="train",
        max_len=args.max_len,
        augment_noise=True,
        seed=args.seed,
        max_rows=args.max_train_rows,
    )
    val_ds = CoconutSelfiesDataset(
        Path(args.pack_parquet),
        vocab,
        split="val",
        max_len=args.max_len,
        augment_noise=False,
        seed=args.seed + 1,
        max_rows=args.max_val_rows,
    )

    collate = lambda b: _collate_fn(b, pad_id=cfg.pad_token_id, decoder_start_id=cfg.decoder_start_token_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.max_steps if args.max_steps > 0 else max(1, len(train_loader) * args.epochs)
    warmup_steps = min(500, max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t_start = time.perf_counter()
    step = 0
    timing_projection: dict[str, Any] | None = None
    last_train_loss = float("nan")
    model.train()

    for epoch in range(args.epochs):
        for batch in train_loader:
            step += 1
            fvec = batch["formula_vec"].to(device, non_blocking=True)
            fpvec = batch["fp_vec"].to(device, non_blocking=True)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(dec_in, formula_vec=fvec, fp_vec=fpvec, labels=labels)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            last_train_loss = float(loss.item())

            if step == args.timing_step and timing_projection is None:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = max(1e-6, time.perf_counter() - t_start)
                sec_per_step = elapsed / float(step)
                proj_total_s = sec_per_step * float(total_steps)
                proj_cu = (proj_total_s / 3600.0) * cu_per_hr
                timing_projection = {
                    "measured_steps": step,
                    "elapsed_s": round(elapsed, 2),
                    "sec_per_step": round(sec_per_step, 4),
                    "total_steps": total_steps,
                    "gpu_type": gpu_type,
                    "cu_per_hr": cu_per_hr,
                    "projected_total_s": round(proj_total_s, 1),
                    "projected_total_min": round(proj_total_s / 60.0, 2),
                    "projected_cu": round(proj_cu, 3),
                    "max_wall_s": args.max_wall_s,
                    "max_cu": args.max_cu,
                }
                print(f"TIMING_PROJECTION: {json.dumps(timing_projection)}", flush=True)
                if proj_total_s > args.max_wall_s or proj_cu > args.max_cu:
                    raise RuntimeError(
                        f"Timing/CU guard tripped at step {step}: projected {proj_total_s/60.0:.1f} min / "
                        f"{proj_cu:.2f} CU exceeds limit ({args.max_wall_s/60.0:.1f} min / {args.max_cu:.2f} CU)."
                    )

            if args.max_steps > 0 and step >= args.max_steps:
                break
        print(
            f"EPOCH_DONE: epoch={epoch + 1}/{args.epochs} step={step}/{total_steps} "
            f"last_train_loss={last_train_loss:.5f} elapsed_s={time.perf_counter() - t_start:.1f}",
            flush=True,
        )
        if args.max_steps > 0 and step >= args.max_steps:
            break

    # Validation loss
    model.eval()
    val_losses: list[float] = []
    with torch.no_grad():
        for batch in val_loader:
            fvec = batch["formula_vec"].to(device)
            fpvec = batch["fp_vec"].to(device)
            dec_in = batch["decoder_input_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                val_losses.append(float(model(dec_in, formula_vec=fvec, fp_vec=fpvec, labels=labels)["loss"].item()))
    val_loss = float(np.mean(val_losses)) if val_losses else float("nan")

    # ML Health Gates #1 & #2
    rel_l2 = compute_module_weight_movement(model, init_state)
    health = check_scalar_and_embedding_health(model)
    min_rel_l2 = min(rel_l2.values()) if rel_l2 else 0.0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "msbart_w13b.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "vocab": vocab,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )
    ckpt_sha = sha256_file(ckpt_path)

    # Save checkpoint record IMMEDIATELY after training BEFORE running evaluate_targets_44()
    record: dict[str, Any] = {
        "schema_version": "w13b_msbart_train_record/v1",
        "casmi_files_read": 0,
        "device": str(device),
        "gpu_type": gpu_type,
        "steps_completed": step,
        "train_elapsed_s": round(time.perf_counter() - t_start, 2),
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "last_train_loss": round(last_train_loss, 5),
        "val_loss": round(val_loss, 5),
        "loaded_base": loaded_base,
        "timing_projection": timing_projection,
        "rel_l2": {k: round(v, 6) for k, v in rel_l2.items()},
        "scalars": {},
        "ml_health": {
            "module_rel_l2": {k: round(v, 6) for k, v in rel_l2.items()},
            "min_module_rel_l2": round(min_rel_l2, 6),
            "movement_gate_pass": min_rel_l2 >= 0.01,
            "scalar_embedding_health": health,
        },
        "checkpoint": {
            "path": str(ckpt_path),
            "bytes": ckpt_path.stat().st_size,
            "sha256": ckpt_sha,
        },
        "phase0_gate": None,
        "phase0_decision": None,
    }
    rec_path = out_dir / "msbart_w13b.record.json"
    rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"CHECKPOINT_SAVED: {ckpt_path} ({ckpt_path.stat().st_size} B, sha256={ckpt_sha[:16]}...)", flush=True)

    eval_report = None
    if args.targets_parquet and Path(args.targets_parquet).is_file() and not args.skip_eval:
        eval_report = evaluate_targets_44(
            model,
            Path(args.targets_parquet),
            vocab,
            device=device,
            n_samples=args.eval_samples,
            batch_size=args.eval_batch_size,
            real_fp_posteriors_path=Path(args.real_fp_posteriors) if args.real_fp_posteriors else None,
            wheel_path=args.selfies_wheel,
        )
        (out_dir / "phase0_eval.json").write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
        record["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
        record["phase0_gate"] = eval_report["gate_summary"]
        record["phase0_decision"] = eval_report["gate_decision"]
        rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="W13-B MS-BART fine-tuning + Phase-0 44-target kill-test.")
    ap.add_argument("--pack-parquet", required=True)
    ap.add_argument("--vocab-json", required=True)
    ap.add_argument("--targets-parquet", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-checkpoint", default=None)
    ap.add_argument("--base-config", default=None)
    ap.add_argument("--real-fp-posteriors", default=None, help="Optional PG-03 dev04_fp_posteriors.npz for real-FP eval.")
    ap.add_argument("--selfies-wheel", default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--encoder-layers", type=int, default=6)
    ap.add_argument("--decoder-layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--n-fp-tokens", type=int, default=32)
    ap.add_argument("--timing-step", type=int, default=100)
    ap.add_argument("--max-wall-s", type=float, default=3600.0)
    ap.add_argument("--max-cu", type=float, default=2.8)
    ap.add_argument("--eval-samples", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--max-val-rows", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    return ap


def assert_rdkit_available() -> None:
    """Fail fast in <0.5s if RDKit is missing, never after 44 min of GPU training."""
    from rdkit import Chem

    if Chem.MolFromSmiles("CCO") is None:
        raise RuntimeError("RDKit Chem.MolFromSmiles sanity check failed")


def main(argv: list[str] | None = None) -> int:
    assert_rdkit_available()
    args = build_arg_parser().parse_args(argv)
    rec = train_msbart(args)
    print(json.dumps(rec, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
