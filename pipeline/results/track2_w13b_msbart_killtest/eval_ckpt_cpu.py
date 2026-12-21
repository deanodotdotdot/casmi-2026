"""Multi-process 0-CU CPU Phase-0 evaluator for a saved W13-B MS-BART checkpoint.

Evaluates all 44 targets (36 MSG-unseen + 14 hard timsTOF post-#59) across all 10 modes:
  - `oracle_fp` (T=1.0)
  - `noisy_bin_s{101,102,103}` (T~0.60 binary)
  - `noisy_cont_s{101,102,103}` (T~0.60 continuous Beta)
  - `real_pg03_prob`, `real_pg03_tau35`, `real_pg03_tau50` (real PG-03 dev04_fp_posteriors.npz [:4096])

Zero GPU CU, zero CASMI reads, strictly `OMP_NUM_THREADS=1` & `torch.set_num_threads(1)` per worker.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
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

from pipeline.denovo.bart_model import BartConfig, BartForConditionalGeneration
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
from pipeline.denovo.selfies_codec import decode_selfies_to_smiles, join_selfies_tokens
from pipeline.formula.rules import unpack_keys
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

_W_MODEL: BartForConditionalGeneration | None = None
_W_VOCAB: list[str] = []
_W_DELTAS: torch.Tensor | None = None
_W_DISALLOWED: torch.Tensor | None = None
_W_WHEEL: str | None = None
_W_REAL_FP: dict[tuple[str, str], np.ndarray] | None = None


def _worker_init(ckpt_path: str, wheel_path: str | None, real_fp_path: str | None) -> None:
    mp_worker_initializer()
    torch.set_num_threads(1)
    global _W_MODEL, _W_VOCAB, _W_DELTAS, _W_DISALLOWED, _W_WHEEL, _W_REAL_FP
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = BartConfig.from_dict(ckpt["config"])
    vocab = ckpt["vocab"]
    model = BartForConditionalGeneration(cfg, use_fp_adapter=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    deltas_np, dis_np = build_vocab_heavy_matrix(vocab, allowed_special_ids=(cfg.eos_token_id,))
    _W_MODEL = model
    _W_VOCAB = vocab
    _W_DELTAS = torch.from_numpy(deltas_np)
    _W_DISALLOWED = torch.from_numpy(dis_np)
    _W_WHEEL = wheel_path
    _W_REAL_FP = load_real_fp_posteriors(real_fp_path) if real_fp_path else None


@torch.no_grad()
def _eval_one_task(task: dict[str, Any]) -> dict[str, Any]:
    assert _W_MODEL is not None and _W_DELTAS is not None and _W_DISALLOWED is not None
    model = _W_MODEL
    vocab = _W_VOCAB
    cfg = model.config

    r = task["row"]
    idx = int(task["idx"])
    mode_name = str(task["mode_name"])
    tgt_t = float(task["tgt_t"])
    seed = int(task["seed"])
    noise_kind = str(task["noise_kind"])
    n_samples = int(task["n_samples"])
    batch_size = int(task["batch_size"])
    max_new_tokens = int(task["max_new_tokens"])
    temperature = float(task["temperature"])
    top_p = float(task["top_p"])

    counts = unpack_keys(np.array([int(r["formula_key"])], dtype=np.uint64))[0].astype(np.float32)
    fvec_np = np.concatenate([counts, np.array([float(r["rdbe"])], dtype=np.float32)], axis=0)
    heavy_np = parse_heavy_counts(r["formula"])
    fp_clean = unpack_fp4096(r["fp4096_packed"])

    if noise_kind == "real_prob":
        assert _W_REAL_FP is not None
        fp_in = _W_REAL_FP[(r["dataset"], r["molecule_id"])].astype(np.float32, copy=False)
        real_t = tanimoto_binary(fp_clean, fp_in)
    elif noise_kind == "real_tau":
        assert _W_REAL_FP is not None
        raw_p = _W_REAL_FP[(r["dataset"], r["molecule_id"])]
        fp_in = (raw_p >= float(tgt_t)).astype(np.float32)
        real_t = tanimoto_binary(fp_clean, fp_in)
    elif tgt_t >= 1.0:
        fp_in = fp_clean.astype(np.float32)
        real_t = 1.0
    else:
        rng = np.random.default_rng(seed * 1000 + idx)
        fp_in, real_t = corrupt_fp_to_tanimoto(fp_clean, tgt_t, rng, mode=noise_kind)

    all_smiles: list[str] = []
    all_lps: list[float] = []
    gen = torch.Generator(device="cpu").manual_seed(seed * 10000 + idx + 7)
    t0 = time.perf_counter()

    n_done = 0
    while n_done < n_samples:
        cur_b = min(batch_size, n_samples - n_done)
        f_b = torch.from_numpy(fvec_np).unsqueeze(0).expand(cur_b, -1)
        fp_b = torch.from_numpy(fp_in).unsqueeze(0).expand(cur_b, -1)
        h_b = torch.from_numpy(heavy_np).unsqueeze(0).expand(cur_b, -1)
        proc = HeavyAtomBudgetLogitsProcessor(
            h_b,
            _W_DELTAS,
            _W_DISALLOWED,
            eos_token_id=cfg.eos_token_id,
            pad_token_id=cfg.pad_token_id,
            bos_token_id=cfg.bos_token_id,
            unk_token_id=vocab.index("<unk>") if "<unk>" in vocab else None,
            require_exact_heavy_before_eos=True,
        )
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
        for seq, lp in zip(seqs.tolist(), lps.tolist()):
            toks: list[str] = []
            for tid in seq[1:]:
                if tid == cfg.eos_token_id or tid == cfg.pad_token_id:
                    break
                if 0 <= tid < len(vocab):
                    toks.append(vocab[tid])
            sf = join_selfies_tokens(toks)
            smi = decode_selfies_to_smiles(sf, wheel_path=_W_WHEEL) if sf else None
            all_smiles.append(smi or "")
            all_lps.append(float(lp))
        n_done += cur_b

    gen_s = time.perf_counter() - t0
    canon = canonicalize_exact_formula_candidates(
        all_smiles,
        r["formula"],
        log_probs=all_lps,
        top_k=80,
    )
    truth_ik14s = {r["ik14"]} | {str(k)[:14] for k in json.loads(r["truth_keys_json"])}
    hit_rank: int | None = None
    hit_smiles: str | None = None
    best_tan = 0.0
    for rank_i, cand in enumerate(canon.candidates, start=1):
        if cand.ik14 in truth_ik14s and hit_rank is None:
            hit_rank = rank_i
            hit_smiles = cand.smiles
        cfp = smiles_to_morgan4096(cand.smiles)
        if cfp is not None:
            best_tan = max(best_tan, tanimoto_binary(fp_clean, cfp))

    return {
        "mode_name": mode_name,
        "idx": idx,
        "molecule_id": r["molecule_id"],
        "dataset": r["dataset"],
        "formula": r["formula"],
        "n_heavy": int(r["n_heavy"]),
        "is_unseen_36": bool(r["is_unseen_36"]),
        "is_hard_timstof_14": bool(r["is_hard_timstof_14"]),
        "realized_input_tanimoto": round(real_t, 4),
        "n_valid": canon.n_valid_rdkit,
        "n_exact": canon.n_exact_formula,
        "n_unique_exact": canon.n_unique_exact,
        "hit_top80": hit_rank is not None,
        "hit_rank": hit_rank,
        "hit_smiles": hit_smiles,
        "best_cand_tanimoto": round(best_tan, 4),
        "gen_s": round(gen_s, 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=OUT / "msbart" / "colab_run" / "msbart_w13b.pt")
    ap.add_argument("--targets-parquet", type=Path, default=OUT / "msbart" / "targets_44.parquet")
    ap.add_argument(
        "--real-fp-posteriors",
        type=Path,
        default=INPUTS / "pregate_pg03_fp_ceiling" / "dev04_fp_posteriors.npz",
    )
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "phase0_eval.json")
    ap.add_argument("--n-samples", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    wheels = sorted((OUT / "msbart" / "wheels").glob("selfies-*.whl"), reverse=True)
    wheel_path = str(wheels[0].resolve()) if wheels else None
    real_fp_str = str(args.real_fp_posteriors) if args.real_fp_posteriors and args.real_fp_posteriors.is_file() else None

    rows = pq.read_table(args.targets_parquet).to_pylist()
    noisy_seeds = (101, 102, 103)
    modes: list[tuple[str, float, int, str]] = [("oracle_fp", 1.0, 0, "binary")]
    for s in noisy_seeds:
        modes.append((f"noisy_bin_s{s}", 0.60, s, "binary"))
        modes.append((f"noisy_cont_s{s}", 0.60, s, "continuous"))
    if real_fp_str:
        modes.extend([
            ("real_pg03_prob", -1.0, 201, "real_prob"),
            ("real_pg03_tau35", 0.35, 202, "real_tau"),
            ("real_pg03_tau50", 0.50, 203, "real_tau"),
        ])

    tasks = []
    for mode_name, tgt_t, seed, noise_kind in modes:
        for idx, r in enumerate(rows):
            tasks.append({
                "mode_name": mode_name,
                "tgt_t": tgt_t,
                "seed": seed,
                "noise_kind": noise_kind,
                "idx": idx,
                "row": r,
                "n_samples": args.n_samples,
                "batch_size": args.batch_size,
                "max_new_tokens": args.max_new_tokens,
                "temperature": 0.9,
                "top_p": 0.95,
            })

    print(
        f"[W13-B CPU Eval] Launching {len(tasks)} tasks ({len(rows)} targets x {len(modes)} modes, "
        f"N={args.n_samples}/mol) across {args.workers} workers...",
        flush=True,
    )
    by_mode: dict[str, list[dict[str, Any]]] = {m[0]: [] for m in modes}
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_worker_init,
        initargs=(str(args.ckpt), wheel_path, real_fp_str),
    ) as ex:
        for res in ex.map(_eval_one_task, tasks, chunksize=2):
            by_mode[res["mode_name"]].append(res)
            done += 1
            if done % 44 == 0 or done == len(tasks):
                print(
                    f"[W13-B CPU Eval] {done}/{len(tasks)} done ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    def _slice(per_mol: list[dict[str, Any]], pred) -> dict[str, Any]:
        sub = [m for m in per_mol if pred(m)]
        n = len(sub)
        hits = sum(1 for m in sub if m["hit_top80"])
        return {
            "n": n,
            "hits_top80": hits,
            "recall_pct": round(100.0 * hits / max(1, n), 2),
            "mean_valid_rate": round(float(np.mean([m["n_valid"] / max(1, args.n_samples) for m in sub])), 4),
            "mean_exact_rate": round(float(np.mean([m["n_exact"] / max(1, args.n_samples) for m in sub])), 4),
            "mean_unique_exact": round(float(np.mean([m["n_unique_exact"] for m in sub])), 2),
            "mean_best_tanimoto": round(float(np.mean([m["best_cand_tanimoto"] for m in sub])), 4),
            "mean_gen_s_per_mol_1core": round(float(np.mean([m["gen_s"] for m in sub])), 3),
        }

    mode_results: dict[str, Any] = {}
    for mode_name, _, _, _ in modes:
        per_mol = sorted(by_mode[mode_name], key=lambda x: x["idx"])
        mode_results[mode_name] = {
            "mean_input_tanimoto": round(float(np.mean([m["realized_input_tanimoto"] for m in per_mol])), 4),
            "unseen_36": _slice(per_mol, lambda m: m["is_unseen_36"]),
            "hard_timstof_14": _slice(per_mol, lambda m: m["is_hard_timstof_14"]),
            "union_44": _slice(per_mol, lambda m: True),
            "molecules": per_mol,
        }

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
    if real_fp_str:
        for rm in ("real_pg03_prob", "real_pg03_tau35", "real_pg03_tau50"):
            gate_summary[f"{rm}_unseen_36_hits"] = mode_results[rm]["unseen_36"]["hits_top80"]
            gate_summary[f"{rm}_hard_timstof_14_hits"] = mode_results[rm]["hard_timstof_14"]["hits_top80"]
            gate_summary[f"{rm}_mean_input_binT"] = mode_results[rm]["mean_input_tanimoto"]

    report = {
        "schema_version": "w13b_phase0_eval/v1",
        "casmi_files_read": 0,
        "gpu_compute_units_eval": 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_workers": args.workers,
        "n_samples_per_mol": args.n_samples,
        "ckpt_path": str(args.ckpt),
        "real_fp_posteriors_path": real_fp_str,
        "gate_decision": "GO" if gate_go else ("STOP" if best_noisy_unseen < 3.0 else "BORDERLINE"),
        "gate_summary": gate_summary,
        "modes": mode_results,
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[W13-B CPU Eval] DONE in {report['elapsed_s']}s -> {args.out_json}", flush=True)
    print(json.dumps({"gate_decision": report["gate_decision"], "gate_summary": gate_summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
