"""0-CU local CPU comparison of step-0 (`s3_arm3_v2.pt`) vs `pos_run1/best.pt` (step 2000) and
`pos_run1/last.pt` (step 3000) on the exact same internal `val_spectra.parquet` + `val_cho_panel.parquet`,
plus paired cosine/entropy shift on the 6,889 pairs already in `dev04_sims_base` vs `dev04_sims_w11`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.glacier import train_w11_stepped_cho as W11
from pipeline.glacier.timstof import TrainableGLACIER
from pipeline.isomer_rank.cosine import pair_cosines, pair_entropy_similarities
from pipeline.paths import INPUTS, OUT
from pipeline.results.track3_w11_glacier_stepped_cho.eval_w11_dev04 import _load_fresh_pos_shards, POS_GRID

OUT_DIR = Path(__file__).resolve().parent


def _check_partial_dev04_shift(base_dir: Path, w11_dir: Path) -> dict[str, Any]:
    if not base_dir.is_dir() or not w11_dir.is_dir():
        return {"available": False}
    b_sims = _load_fresh_pos_shards(base_dir, POS_GRID)
    w_sims = _load_fresh_pos_shards(w11_dir, POS_GRID)

    per_energy: dict[str, Any] = {}
    all_cos: list[float] = []
    all_ent: list[float] = []
    for ev in POS_GRID:
        bd, wd = b_sims.get(ev, {}), w_sims.get(ev, {})
        common = sorted(set(bd.keys()) & set(wd.keys()))
        if not common:
            continue
        # Compute spectrum-to-spectrum cosine & entropy between base and w11 predictions
        bmz_l, bit_l, boff = [], [], [0]
        wmz_l, wit_l, woff = [], [], [0]
        for s in common:
            bm, bi = bd[s]
            wm, wi = wd[s]
            bmz_l.append(bm); bit_l.append(bi); boff.append(boff[-1] + len(bm))
            wmz_l.append(wm); wit_l.append(wi); woff.append(woff[-1] + len(wm))
        bmz = np.concatenate(bmz_l) if bmz_l else np.zeros(0)
        bit = np.concatenate(bit_l) if bit_l else np.zeros(0)
        wmz = np.concatenate(wmz_l) if wmz_l else np.zeros(0)
        wit = np.concatenate(wit_l) if wit_l else np.zeros(0)
        idx = np.arange(len(common), dtype=np.int64)
        cos = pair_cosines(idx, idx, bmz, bit, np.asarray(boff, np.int64), wmz, wit, np.asarray(woff, np.int64), 0.02)
        prec = np.full(len(common), 1e9, dtype=np.float64)
        ent = pair_entropy_similarities(idx, idx, bmz, bit, np.asarray(boff, np.int64), prec, wmz, wit, np.asarray(woff, np.int64), prec, 0.02, 0.0, False)
        per_energy[str(int(ev))] = {
            "n_pairs": len(common),
            "mean_cos_base_vs_w11": round(float(np.mean(cos)), 5),
            "median_cos_base_vs_w11": round(float(np.median(cos)), 5),
            "p10_cos_base_vs_w11": round(float(np.percentile(cos, 10)), 5),
            "mean_ent_base_vs_w11": round(float(np.mean(ent)), 5),
        }
        all_cos.extend(cos.tolist())
        all_ent.extend(ent.tolist())

    return {
        "available": True,
        "total_pairs": len(all_cos),
        "overall_mean_cos_base_vs_w11": round(float(np.mean(all_cos)), 5) if all_cos else None,
        "overall_mean_ent_base_vs_w11": round(float(np.mean(all_ent)), 5) if all_ent else None,
        "by_energy": per_energy,
    }


def main() -> None:
    t0 = time.time()
    pack_dir = OUT / "w11_glacier_stepped_cho" / "positive"
    run_dir = OUT / "w11_glacier_stepped_cho" / "pos_run1"
    val_df = pq.read_table(pack_dir / "val_spectra.parquet").to_pandas()
    panel_df = pq.read_table(pack_dir / "val_cho_panel.parquet").to_pandas()
    fcache = W11._FeatureCache()

    ckpts = [
        ("step0_s3_arm3_v2", INPUTS / "glacier" / "s3_arm3_v2.pt"),
        ("step2000_best", run_dir / "best.pt"),
        ("step3000_last", run_dir / "last.pt"),
    ]
    results: dict[str, Any] = {}
    for label, p in ckpts:
        if not p.is_file():
            print(f"[skip] {label}: {p} not found", flush=True)
            continue
        t_c = time.time()
        net = TrainableGLACIER.load(p, device="cpu")
        vm = W11.evaluate_val_panel(net, val_df, panel_df, fcache, "cpu", max_val_rows=512, batch_size=32)
        sel = 0.40 * vm["val_cos_mean"] + 0.40 * vm["val_cho_hard_mrr25"] + 0.20 * vm["val_timstof_cos"]
        vm["selection_score"] = round(sel, 5)
        vm["eval_seconds"] = round(time.time() - t_c, 1)
        results[label] = vm
        print(
            f"[{label:18s}] cos={vm['val_cos_mean']:.5f} tims={vm['val_timstof_cos']:.5f} "
            f"cho_mrr25={vm['val_cho_hard_mrr25']:.5f} sel={vm['selection_score']:.5f} ({vm['eval_seconds']}s)",
            flush=True,
        )

    deltas: dict[str, Any] = {}
    if "step0_s3_arm3_v2" in results:
        b = results["step0_s3_arm3_v2"]
        for k in ("step2000_best", "step3000_last"):
            if k in results:
                r = results[k]
                deltas[f"{k}_minus_step0"] = {
                    m: round(r[m] - b[m], 5)
                    for m in ("val_cos_mean", "val_timstof_cos", "val_cho_hard_mrr25", "selection_score")
                }
                print(f"[delta {k} - step0] {deltas[f'{k}_minus_step0']}", flush=True)

    # Check partial 6,889-pair shift if downloaded under pos_run1 or w11_glacier_stepped_cho
    base_sim = OUT / "w11_glacier_stepped_cho" / "dev04_sims_base"
    w11_sim = OUT / "w11_glacier_stepped_cho" / "dev04_sims_w11"
    if not base_sim.is_dir():
        base_sim = run_dir / "dev04_sims_base"
        w11_sim = run_dir / "dev04_sims_w11"
    partial_shift = _check_partial_dev04_shift(base_sim, w11_sim)
    print(f"[partial 6,889-pair shift] {json.dumps(partial_shift)}", flush=True)

    out = {
        "results": results,
        "deltas": deltas,
        "partial_dev04_shift": partial_shift,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "eval_step0_vs_best_val.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_DIR / 'eval_step0_vs_best_val.json'} in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
