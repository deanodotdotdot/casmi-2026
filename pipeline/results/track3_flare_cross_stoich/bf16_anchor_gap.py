"""The gap between FLARE v2's anchor under bfloat16 autocast (training) and in float32 (scoring), on real training
batches, on the CPU (0 CU). It sets the bounds of the trainer's first-batch check (`--max-bf16-anchor-gap`,
`--max-bf16-anchor-mean-gap`). CPU autocast casts a slightly different set of operations than CUDA autocast, so the
GPU run measures its own gap on its first batch and fails the segment above the bounds.

Writes `pipeline/results/track3_flare_cross_stoich/bf16_anchor_gap.json`.

  OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/bf16_anchor_gap.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipeline.isomer_rank.featurise import Batch  # noqa: E402
from pipeline.isomer_rank.flare_cross_stoich import FlareCrossStoichModel, anchor_pair_terms, featurize_cross_graph  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent


def _trainer():
    spec = importlib.util.spec_from_file_location("fcs_trainer", HERE / "train_flare_cross_stoich.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, default=OUT / "track3_flare_cross_stoich" / "train_pack")
    ap.add_argument("--flare-v2-ckpt", type=Path, default=INPUTS / "flare" / "flare_v2_ema.pt")
    ap.add_argument("--glacier-v2-ckpt", type=Path, default=INPUTS / "glacier" / "s3_arm3_v2.pt")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--k-cands", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "bf16_anchor_gap.json")
    args = ap.parse_args(argv)
    torch.set_num_threads(int(args.threads))
    tr = _trainer()
    t0 = time.time()
    data = tr.PackData(args.pack)
    model = FlareCrossStoichModel.new(args.flare_v2_ckpt, args.glacier_v2_ckpt, seed=1)
    model.eval()
    rng = np.random.default_rng(int(args.seed))
    elig = np.flatnonzero(data.eligible)
    rows = []
    for _ in range(int(args.batches)):
        mols = rng.choice(elig, size=int(args.batch_size), replace=False)
        batch = tr.build_training_batch(data, mols, rng, int(args.k_cands), (0.0, 0.0, 0.0),
                                        lambda s: featurize_cross_graph(data.smiles(s)))
        it, gb = batch["items"], batch["graphs"]
        pit, pmol, pslot = batch["pair_item"], batch["pair_mol"], batch["pair_slot"]
        n_items = int(batch["stats"]["n_items"])
        with torch.no_grad():
            bt = Batch(it["spec"], it["adduct"], it["instrument"], it["energy"])
            so32, mo32 = model.backbones.encode_spectra(bt), model.backbones.encode_molecules(gb)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                so16, mo16 = model.backbones.encode_spectra(bt), model.backbones.encode_molecules(gb)
            a32 = anchor_pair_terms(so32, mo32, pit, pmol, model.backbones.alpha, model.backbones.gamma)["score"]
            a16 = anchor_pair_terms(so16, mo16, pit, pmol, model.backbones.alpha, model.backbones.gamma)["score"]
        g = tr.anchor_gap_check(a16, a32, pit, pslot, n_items, 1e9, 1e9)
        k = int(pslot.max()) + 1
        m = torch.full((n_items, k), -1e9, dtype=torch.float64)
        m[pit, pslot] = a32.double()
        srt = torch.sort(m, dim=1, descending=True).values
        g["median_top1_top2_gap_fp32"] = float(torch.median(srt[:, 0] - srt[:, 1]))
        g["n_items"] = n_items
        rows.append(g)
        print(json.dumps(g), flush=True)
    pairs = sum(r["pairs"] for r in rows)
    out = {
        "what": "FLARE v2 anchor: CPU bfloat16 autocast vs float32, real training batches of the pack",
        "pack": str(args.pack),
        "batches": rows,
        "pairs": int(pairs),
        "spectra": int(sum(r["n_items"] for r in rows)),
        "max_abs_gap": max(r["max_abs_gap"] for r in rows),
        "mean_abs_gap": float(sum(r["mean_abs_gap"] * r["pairs"] for r in rows) / pairs),
        "same_top1_fraction": float(sum(r["same_top1_fraction"] * r["n_items"] for r in rows) / sum(r["n_items"] for r in rows)),
        "median_top1_top2_gap_fp32_by_batch": [r["median_top1_top2_gap_fp32"] for r in rows],
        "trainer_bounds": {"max_abs_gap": tr.DEFAULT_MAX_BF16_ANCHOR_GAP, "mean_abs_gap": tr.DEFAULT_MAX_BF16_ANCHOR_MEAN_GAP},
        "seconds": round(time.time() - t0, 1),
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "batches"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
