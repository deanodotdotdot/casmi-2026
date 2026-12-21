"""A check of the training itself: the term's exact cosine on spectra of the training table, for the release
checkpoint and a fine-tuned one, simulated (a) at each spectrum's own energies and instrument and (b) as the ranking
stage simulates (QTOF, 35 eV).

  .venv/bin/python -I pipeline/results/glacier_finetune/scripts/diagnose.py CHECKPOINT [--n 200] [--threads 6]

It answers one question: does the smooth training loss move the exact value? These spectra are training spectra, so
this is not a reading of what the fine-tune does on unseen molecules (evaluate.py is).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402
from pipeline.isomer_rank import simulated as S  # noqa: E402
from table import TABLE  # noqa: E402


def simulate(net, rows, own: bool):
    import torch
    from model import features_of, merged, prepare
    from pipeline.glacier import strongest
    out = []
    for r in rows.itertuples():
        e = [float(x) for x in r.energies][:4] if own else [S.ENERGY]
        f = features_of(r.smiles)
        b = prepare([f] * len(e), e, ["[M+H]+"] * len(e), [r.instrument if own else S.INSTRUMENT] * len(e))
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m, i, counts = net.spectrum_rows(b)
        out.append(E.summed([strongest(*merged(net, m[j], i[j], counts[j])) for j in range(len(e))]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    import pandas as pd
    import torch
    torch.set_num_threads(args.threads)
    t = pd.read_parquet(TABLE / "spectra.parquet")
    t["row"] = np.arange(len(t))
    t = t[(t.adduct.astype(str) == "[M+H]+") & (t.heavy_atoms <= 60)]
    rng = np.random.default_rng(5)
    lib = t.ingest_lib.astype(str)
    groups = {"timsTOF library (enveda-180)": t[lib == "enveda-180"], "C,H,O only, other libraries": t[t.cho_only & (lib != "enveda-180")],
              "other elements, other libraries": t[~t.cho_only & (lib != "enveda-180")]}
    mz, w, off = np.load(TABLE / "peaks_mz.npy", mmap_mode="r"), np.load(TABLE / "peaks_w.npy", mmap_mode="r"), np.load(TABLE / "offsets.npy")
    nets = {"release": E.load_net("release"), "fine-tuned": E.load_net(args.checkpoint)}
    for name, g in groups.items():
        g = g.drop_duplicates("molecule_key")
        g = g.iloc[rng.permutation(len(g))[:args.n]]
        line = []
        for own in (True, False):
            for label, net in nets.items():
                sims = simulate(net, g, own)
                v = [S.cosine(r.cut, np.asarray(mz[off[r.row]:off[r.row + 1]]), np.asarray(w[off[r.row]:off[r.row + 1]], dtype=np.float64), sm, si)
                     for r, (sm, si) in zip(g.itertuples(), sims)]
                line.append(f"{label}, {'own energy and instrument' if own else 'QTOF 35 eV'}: {np.mean(v):.3f}")
        print(f"{name} ({len(g)} spectra): " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
