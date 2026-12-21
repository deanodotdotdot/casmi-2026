"""A sanity read of the vendored GLACIER (predict/scorers/glacier) on real spectra, since no reference implementation runs
here: for tier-2 molecules (class2 table) whose answer is among S4's first 100 and who have an [M+H]+ query spectrum,
simulate the answer and up to 9 rivals of its heavy-atom composition among the 100, compare each simulation with the
molecule's first [M+H]+ spectrum, and read the answer's within-group AUC and top-1 rate against a random order.

  .venv/bin/python -I rankers/glacier/sanity.py --molecules 50 --out build/rankers/glacier/sanity.json

Energy: the spectrum's collision energy when it is one value; the model's merged embedding (NaN) when it lists several
or none. Instrument: "Orbitrap" for Orbitrap/QFT rows, "QTOF" otherwise (setting `mapped`), and "QTOF" for all
(setting `qtof`). Cosine: peaks matched one to one, greedily by intensity product, within max(0.01 Da, 15 ppm), on
sqrt intensities; the measured spectrum as cleaned in the benchmark's query file; `--top N` keeps each simulation's N
strongest merged peaks (ms-pred's predictor writes the 100 strongest rows). Timings per batch are recorded too.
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


def cosine(mz1, it1, mz2, it2, tol_da=0.01, tol_ppm=15.0) -> float:
    a, b = np.sqrt(np.clip(np.asarray(it1, float), 0, None)), np.sqrt(np.clip(np.asarray(it2, float), 0, None))
    mz1, mz2 = np.asarray(mz1, float), np.asarray(mz2, float)
    if len(a) == 0 or len(b) == 0 or a.sum() == 0 or b.sum() == 0:
        return 0.0
    d = np.abs(mz1[:, None] - mz2[None, :])
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * mz1)[:, None]
    i, j = np.nonzero(d <= tol)
    if len(i) == 0:
        return 0.0
    o = np.argsort(-(a[i] * b[j]), kind="stable")
    used1, used2, s = set(), set(), 0.0
    for k in o:
        if i[k] in used1 or j[k] in used2:
            continue
        used1.add(i[k]); used2.add(j[k]); s += a[i[k]] * b[j[k]]
    return float(s / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--molecules", type=int, default=50)
    ap.add_argument("--rivals", type=int, default=9)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--checkpoint", default=str(ROOT / "build/rankers/glacier/downloads/zenodo_23303289/glacier_msg.ckpt"))
    ap.add_argument("--top", type=int, default=0, help="keep the N strongest merged peaks of each simulation (0: all)")
    ap.add_argument("--settings", nargs="+", default=["mapped", "qtof"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from predict.scorers import glacier as G
    t0 = time.time()
    model = G.load(a.checkpoint, threads=a.threads)
    load_s = time.time() - t0
    tab = pd.read_parquet(ROOT / "build/merge/rerank_t2.parquet", columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    tab = tab[tab["condition"] == "class2"]
    ks = pd.read_parquet(ROOT / "build/rankers/_common/key_smiles.parquet")
    smiles = dict(zip(ks["molecule_key"], ks["smiles"]))
    q = pd.read_parquet(ROOT / "build/benchmark/tier2_queries.parquet")
    q["molecule_id"] = q["molecule_id"].astype(str)
    q = q[q["adduct"] == "[M+H]+"].drop_duplicates("molecule_id")
    tab["molecule_id"] = tab["molecule_id"].astype(str)
    ans = tab[tab["is_answer"]].drop_duplicates("molecule_id")
    ids = sorted(set(ans["molecule_id"]) & set(q["molecule_id"]))
    rng = np.random.default_rng(0)
    ids = list(rng.choice(ids, size=min(a.molecules, len(ids)), replace=False))
    groups = []
    for mid in ids:
        g = tab[tab["molecule_id"] == mid].sort_values("position")
        r = ans[ans["molecule_id"] == mid].iloc[0]
        rivals = g[(g["composition"] == r["composition"]) & ~g["is_answer"]].head(a.rivals)
        if rivals.empty:
            continue
        row = q[q["molecule_id"] == mid].iloc[0]
        ce = row["collision_energy_ev"]
        energy = float(ce[0]) if ce is not None and len(ce) == 1 else None
        inst = str(row["instrument_type"])
        mapped = "Orbitrap" if any(t in inst for t in ("Orbitrap", "QFT", "HCD", "FT")) else "QTOF"
        groups.append({"molecule_id": mid, "keys": [r["candidate_key"]] + rivals["candidate_key"].tolist(), "energy": energy, "instrument": mapped,
                       "mz": np.asarray(row["ms2_mzs"], float), "it": np.asarray(row["ms2_normalized_intensities"], float)})
    doc = {"molecules": len(groups), "load_s": round(load_s, 2), "settings": {}}
    def top(s):
        if not a.top or len(s.mz) <= a.top:
            return s.mz, s.intensity
        o = np.sort(np.argsort(-s.intensity, kind="stable")[:a.top])
        return s.mz[o], s.intensity[o]

    doc["top"] = a.top
    for setting in a.settings:
        aucs, top1, rand_top1, cos_ans, cos_riv, n_none, secs, n_sim = [], [], [], [], [], 0, 0.0, 0
        for grp in groups:
            inst = grp["instrument"] if setting == "mapped" else "QTOF"
            t = time.time()
            sims = G.simulate(model, [smiles[k] for k in grp["keys"]], grp["energy"], "[M+H]+", inst, batch_size=16)
            secs += time.time() - t
            n_sim += len(sims)
            c = np.array([cosine(grp["mz"], grp["it"], *top(s)) if s is not None else np.nan for s in sims])
            n_none += int(np.isnan(c).sum())
            if np.isnan(c[0]):
                continue
            riv = c[1:][~np.isnan(c[1:])]
            if len(riv) == 0:
                continue
            aucs.append(float(np.mean((c[0] > riv) + 0.5 * (c[0] == riv))))
            top1.append(float(c[0] > riv.max()))
            rand_top1.append(1.0 / (len(riv) + 1))
            cos_ans.append(float(c[0])); cos_riv.append(float(riv.mean()))
        doc["settings"][setting] = {"groups": len(aucs), "auc_within": round(float(np.mean(aucs)), 4), "top1": round(float(np.mean(top1)), 4),
                                    "random_auc": 0.5, "random_top1": round(float(np.mean(rand_top1)), 4),
                                    "mean_cosine_answer": round(float(np.mean(cos_ans)), 4), "mean_cosine_rivals": round(float(np.mean(cos_riv)), 4),
                                    "unsimulated": n_none, "simulations": n_sim, "seconds": round(secs, 1),
                                    "seconds_per_simulation": round(secs / max(n_sim, 1), 4)}
        print(setting, doc["settings"][setting], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
