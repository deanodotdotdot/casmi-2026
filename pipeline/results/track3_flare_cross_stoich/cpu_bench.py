"""CPU measurements on the real training pack (0 CU): what the Colab plan's time estimate and the pre-run review rest on.

1. Pack loading time and counts (`PackData`).
2. Time to build one training batch in one process (graph featurization, subformula tokens, collation), which the
   DataLoader workers do in parallel on the GPU VM.
3. FLARE v2 (the frozen anchor) on training batches: how often it already ranks the answer first among the same-formula
   candidates, and the answer's softmax probability at FLARE v2's own logit scale. A saturated anchor (top-1 near 1,
   probability near 1) leaves the main loss little to learn from; the auxiliary head loss does not depend on it.
4. FLARE v2 on the disjoint validation panel (MRR, by slice).
5. A three-step CPU run of the real training loop on the real pack and the real checkpoints (`train()`), whose
   `.record.json` shows the health audit on real tensors.

Writes `pipeline/results/track3_flare_cross_stoich/cpu_bench.json`.

  OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/cpu_bench.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipeline.isomer_rank.flare_cross_stoich import FlareCrossStoichModel  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = "track3_flare_cross_stoich"


def _trainer():
    spec = importlib.util.spec_from_file_location("fcs_trainer", HERE / "train_flare_cross_stoich.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, default=OUT / EXP / "train_pack")
    ap.add_argument("--flare-v2-ckpt", type=Path, default=INPUTS / "flare" / "flare_v2_ema.pt")
    ap.add_argument("--glacier-v2-ckpt", type=Path, default=INPUTS / "glacier" / "s3_arm3_v2.pt")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--k-cands", type=int, default=16)
    ap.add_argument("--build-batches", type=int, default=4)
    ap.add_argument("--anchor-batches", type=int, default=6)
    ap.add_argument("--val-rows", type=int, default=300)
    ap.add_argument("--smoke-steps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=HERE / "cpu_bench.json")
    args = ap.parse_args(argv)
    torch.set_num_threads(int(args.threads))
    tr = _trainer()
    res: dict = {"args": {k: str(v) for k, v in vars(args).items()}}

    t = time.monotonic()
    data = tr.PackData(args.pack)
    res["pack_load_seconds"] = round(time.monotonic() - t, 1)
    res["pack_counts"] = data.counts()
    samples = data.epoch_samples(0, 20261202, 3, 4)
    res["epoch_samples"] = int(len(samples))
    res["steps_per_epoch_at_batch"] = {str(args.batch_size): int(len(samples) // args.batch_size)}
    print(json.dumps(res, indent=1), flush=True)

    builder = tr.BatchBuilder(data, {0: samples}, {"batch_size": args.batch_size, "k_cands": args.k_cands, "seed": 20261202,
                                                   "p_unknown_adduct": 0.15, "p_unknown_instrument": 0.15,
                                                   "p_unknown_energy": 0.15, "graph_cache": 20000})
    times, pairs, sims = [], [], []
    batches = []
    for b in range(int(args.build_batches)):
        t = time.monotonic()
        batch = builder[(0, b)]
        times.append(time.monotonic() - t)
        pairs.append(batch["stats"]["n_pairs"])
        sims.append(batch["stats"]["n_sim"])
        batches.append(batch)
    res["batch_build"] = {"seconds_per_batch": [round(x, 2) for x in times], "mean_seconds": round(float(np.mean(times)), 2),
                          "pairs_per_batch": pairs, "simulated_items_per_batch": sims,
                          "frac_peaks_with_subformula": round(float(np.mean([bt["stats"]["frac_matched_mean"] for bt in batches])), 3)}
    print(json.dumps(res["batch_build"]), flush=True)

    model = FlareCrossStoichModel.new(args.flare_v2_ckpt, args.glacier_v2_ckpt, seed=1)
    model.eval()
    res["params"] = {"head": int(sum(p.numel() for p in model.head.parameters())),
                     "frozen_flare_v2": int(sum(p.numel() for p in model.backbones.flare.parameters())),
                     "frozen_glacier_v2_graphormer": int(sum(p.numel() for p in model.backbones.glacier_mol.graphormer.parameters())),
                     "frozen_glacier_v2_unused_zero_projections": int(sum(p.numel() for p in list(model.backbones.glacier_mol.atom_proj.parameters()) + list(model.backbones.glacier_mol.global_proj.parameters())))}
    top1, p_pos, n_rows, fwd_s = [], [], 0, []
    for b in range(int(args.anchor_batches)):
        batch = batches[b] if b < len(batches) else builder[(0, b)]
        t = time.monotonic()
        with torch.no_grad():
            so = model.encode_items(batch["items"], autocast=False)
            mo = model.encode_mols(batch["graphs"], autocast=False)
            out = model.score_pairs(batch["items"], so, batch["graphs"], mo, batch["pair_item"], batch["pair_mol"], batch["pair_item"])
        fwd_s.append(time.monotonic() - t)
        n = int(batch["stats"]["n_items"])
        k = int(batch["pair_slot"].max()) + 1
        mat = torch.full((n, k), float("-inf"))
        mat[batch["pair_item"], batch["pair_slot"]] = out["anchor"].float()
        top1.extend((mat.argmax(dim=1) == 0).tolist())
        p_pos.extend(torch.softmax(tr.FLARE_V2_TRAINED_LOGIT_SCALE * mat, dim=1)[:, 0].tolist())
        n_rows += n
    res["anchor_on_training_batches"] = {
        "rows": n_rows, "top1": round(float(np.mean(top1)), 4), "mean_answer_softmax_prob": round(float(np.mean(p_pos)), 4),
        "median_answer_softmax_prob": round(float(np.median(p_pos)), 4),
        "cpu_forward_seconds_per_batch": round(float(np.mean(fwd_s)), 1),
    }
    print(json.dumps(res["anchor_on_training_batches"]), flush=True)

    val = tr.ValPanel(data, int(args.val_rows), 4)
    t = time.monotonic()
    vres = val.evaluate(model, torch.device("cpu"), 16, autocast=False)
    res["anchor_on_val_panel"] = {"rows": int(args.val_rows), "seconds": round(time.monotonic() - t, 1),
                                  **{k: {"n": v["n"], "mrr_anchor": round(v["mrr_anchor"], 4), "top1_anchor": round(v["top1_anchor"], 4),
                                         "mrr_final_zero_init": round(v["mrr_final"], 4)} for k, v in vres.items()}}
    print(json.dumps(res["anchor_on_val_panel"]), flush=True)

    smoke_out = OUT / EXP / "cpu_smoke_real"
    if smoke_out.is_dir():  # this bench's own scratch output: the trainer refuses a fresh start over an old state
        shutil.rmtree(smoke_out)
    t = time.monotonic()
    st = tr.train(tr.build_parser().parse_args([
        "--pack", str(args.pack), "--out", str(smoke_out), "--flare-v2-ckpt", str(args.flare_v2_ckpt),
        "--glacier-v2-ckpt", str(args.glacier_v2_ckpt), "--device", "cpu", "--batch-size", "8", "--k-cands", "8",
        "--workers", "2", "--max-steps", str(args.smoke_steps), "--warmup-steps", "1", "--lr", "1e-3", "--ema-decay", "0.5",
        "--val-every", "0", "--val-max-rows", "40", "--log-every", "1", "--p-unknown-adduct", "0.5"]))
    rec = json.loads((smoke_out / "flare_cross_stoich_best_ema.record.json").read_text())
    h = rec["health"]
    res["cpu_smoke_real"] = {
        "status": st, "seconds": round(time.monotonic() - t, 1), "out": str(smoke_out),
        "frozen_rel_l2": {k: v["rel_l2"] for k, v in h["frozen"].items()},
        "head_total_rel_l2_ema": h["movement_ema"]["head_total"]["rel_l2"],
        "first_step_grad_norms": h["first_step_grad_norms"],
        "health_failures": h["failures"],
        "gate_w": h["gate_w"],
        "table_movement_passed": {k: v["passed"] for k, v in h["table_movement"]["tables"].items()},
        "unknown_rows_passed": {k: v["passed"] for k, v in h["table_movement"]["unknown_rows"].items()},
        "panel_ablation_change_all": {k: v.get("all") for k, v in (rec.get("panel_ablation") or {}).items() if k.startswith("change")},
        "note": f"{args.smoke_steps} steps cannot move every group by 1%: failures here are expected; the gate is read on the Colab run",
    }
    print(json.dumps(res["cpu_smoke_real"], default=str), flush=True)
    args.out.write_text(json.dumps(res, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
