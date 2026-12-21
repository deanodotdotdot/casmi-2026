"""Timings of the vendored GLACIER on CPU (predict/scorers/glacier): seconds per simulation by heavy-atom count at batch
sizes 1 and 16, the featurisation's share, several energies of one SMILES in one batch against separate calls, and
whether a pair's output depends on the batch it ran in (same fragments, largest intensity difference).

  .venv/bin/python -I rankers/glacier/timing.py --per-bin 12 --threads 4 --out build/rankers/glacier/timing.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BINS = ((1, 20), (21, 35), (36, 50), (51, 75), (76, 100))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-bin", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--checkpoint", default=str(ROOT / "build/rankers/glacier/downloads/zenodo_23303289/glacier_msg.ckpt"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from rdkit import Chem
    from predict.scorers import glacier as G
    from predict.scorers.glacier._chem import normalize_smiles
    from predict.scorers.glacier._features import TreeProcessor
    model = G.load(a.checkpoint, threads=a.threads)
    ks = pd.read_parquet(ROOT / "build/rankers/_common/key_smiles.parquet").sample(6000, random_state=0)
    canon = [c for c in (normalize_smiles(s) for s in ks["smiles"]) if c is not None]
    size = {c: Chem.MolFromSmiles(c).GetNumAtoms() for c in canon}
    doc = {"threads": a.threads, "bins": {}}
    G.simulate(model, canon[:4], 30.0)  # warm-up
    tp = TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode="graphormer", embed_elem_group=model.embed_elem_group,
                       multi_hop_max_dist=model.multi_hop_max_dist)
    for lo, hi in BINS:
        pick = [c for c in canon if lo <= size[c] <= hi][:a.per_bin]
        if not pick:
            continue
        d = {"n": len(pick), "mean_heavy_atoms": round(float(np.mean([size[c] for c in pick])), 1)}
        for bs in (1, 16):
            t = time.time()
            G.simulate(model, pick, 30.0, batch_size=bs)
            d[f"s_per_sim_batch{bs}"] = round((time.time() - t) / len(pick), 4)
        t = time.time()
        for c in pick:
            tp.create_graphormer_input(Chem.MolFromSmiles(c), multi_hop_max_dist=tp.multi_hop_max_dist)
        d["s_featurise"] = round((time.time() - t) / len(pick), 4)
        doc["bins"][f"{lo}-{hi}"] = d
        print(f"{lo}-{hi}", d, flush=True)
    mid = [c for c in canon if 21 <= size[c] <= 50][:8]
    energies = [10.0, 20.0, 40.0, 60.0]
    t = time.time()
    G.simulate(model, [c for c in mid for _ in energies], [e for _ in mid for e in energies], batch_size=len(energies))
    joint = (time.time() - t) / (len(mid) * len(energies))
    t = time.time()
    single = [[G.simulate(model, [c], e, batch_size=1)[0] for e in energies] for c in mid]
    sep = (time.time() - t) / (len(mid) * len(energies))
    doc["energies"] = {"s_per_pair_one_batch_per_smiles": round(joint, 4), "s_per_pair_separate": round(sep, 4)}
    batched = G.simulate(model, [c for c in mid for _ in energies], [e for _ in mid for e in energies], batch_size=16)
    same_frag, max_diff, n = 0, 0.0, 0
    for i, c in enumerate(mid):
        for j, e in enumerate(energies):
            s1, s2 = single[i][j], batched[i * len(energies) + j]
            n += 1
            if s1.fragments.shape == s2.fragments.shape and (s1.fragments == s2.fragments).all():
                same_frag += 1
                if len(s1.rows_intensity) == len(s2.rows_intensity):
                    max_diff = max(max_diff, float(np.max(np.abs(s1.rows_intensity - s2.rows_intensity))) if len(s1.rows_intensity) else 0.0)
    doc["batch_dependence"] = {"pairs": n, "same_fragments": same_frag, "max_abs_intensity_difference_when_same": max_diff}
    e_dep = [float(np.mean([len(s.mz) for s in row])) for row in single]
    doc["energies"]["mean_peaks"] = round(float(np.mean(e_dep)), 1)
    print(doc["energies"], doc["batch_dependence"], flush=True)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
