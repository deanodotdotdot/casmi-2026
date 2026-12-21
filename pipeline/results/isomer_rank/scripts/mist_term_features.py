"""MIST's predicted fingerprints of the evaluation molecules and the binary fingerprints of their shortlisted candidates,
for the MIST term experiment (17 November 2026; pipeline/results/isomer_rank/mist_term.md).

For each molecule of a dataset and each formula among its shortlisted candidates (the default set's first 100 by the
ranker's score), MIST's probability vector of every supported observation (pipeline/mist: [M+H]+ and [M+Na]+ only,
each predicted alone at batch size one) under that formula; and each shortlisted candidate's binary Morgan fingerprint
(radius 2, 4,096 bits, chirality off), as MIST's own retrieval scores candidates (pipeline/mist.fingerprint_bits).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term_features.py DATASET [--processes 6]

Reads the per-candidate table of the default set's library-off run (mist_term.candidate_table) and the dataset's
up_to_3_spectra spectra file; writes build/isomer_rank/mist_term/features/DATASET.npz in this checkout:
`pred|<molecule>|<formula_key>` (n_obs, 4096) float32, and the table of the shortlisted rows with their packed
fingerprints. The checkpoint is read by path (MIST_CHECKPOINT, default the enumerate-and-score worktree's copy).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank.fingerprint_term import formula_of  # noqa: E402
from pipeline.results.isomer_rank.scripts import mist_term as T  # noqa: E402

CHECKPOINT = Path(os.environ.get("MIST_CHECKPOINT", "/home/dean/mass-spec-enumerate-and-score/build/isomer_search/mist/mist_msg_aug.ckpt"))
OUT = ROOT / "build" / "isomer_rank" / "mist_term" / "features"
SPECTRA = Path("/home/dean/mass-spec/build/evaluation_runs")

_GUIDE = None


def _init(threads: int) -> None:
    global _GUIDE
    from pipeline.mist import Guide
    _GUIDE = Guide.load(CHECKPOINT, threads=threads)


def _predict(item):
    """One molecule: its observations and, for each formula, the per-observation probabilities."""
    from pipeline.mist import Guide
    mid, rows, formulas = item
    obs, counts = Guide.observations(rows)
    out = {}
    for fk, f in formulas:
        if not obs or f is None:
            continue
        try:
            p = _GUIDE.per_observation(obs, f)
        except ValueError as e:  # a nonfinite output: no prediction under that formula
            print(f"{mid} {f}: {e}", flush=True)
            p = None
        if p is not None:
            out[fk] = p.astype(np.float32)
    return mid, counts, [o.adduct for o in obs], out


def _fp(smiles: str):
    from pipeline.mist import fingerprint_smiles, N_BITS
    b = fingerprint_smiles(smiles)
    if b is None:
        return None
    x = np.zeros(N_BITS, np.uint8)
    x[b] = 1
    return np.packbits(x).tobytes()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    from multiprocessing import Pool

    from pipeline.mist import featurize as F
    ds = a.dataset
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    c = T.candidate_table(ds)
    s = c[c.shortlisted].copy()
    if ds == T.STRESS:  # the stress set is read only on the molecules the ranker never saw, folds 0 to 4
        d = T.molecules(ds)
        s = s[s.molecule_id.isin(set(d.index[d.fold.isin(T.FOLDS) & ~d.trained_on]))]
    sm = pq.read_table(T.TREE / ds / T.VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "charge"] + (["smiles"] if "smiles" not in s else []),
                       filters=[("molecule_id", "in", sorted(set(s.molecule_id)))]).to_pandas()
    sm = sm.drop_duplicates(["molecule_id", "key"])
    s = s.merge(sm, on=["molecule_id", "key"], how="left", validate="many_to_one")
    assert s.smiles.notna().all()
    T.log(f"{ds}: {s.molecule_id.nunique()} molecules, {len(s):,} shortlisted rows ({time.time() - t0:.0f} s)")
    # the formula of each (molecule, formula_key): fingerprint_term.formula_of, as the stage reads it
    first = s.drop_duplicates(["molecule_id", "formula_key"])
    form = {(m, int(k)): formula_of(g.smiles.tolist(), g.charge.tolist()) for (m, k), g in s.groupby(["molecule_id", "formula_key"], sort=False)}
    sp = pq.read_table(SPECTRA / ds / T.VIEW / "spectra" / "spectra.parquet").to_pandas()
    sp = sp[sp.molecule_id.isin(set(s.molecule_id))]
    by_mol = {m: g for m, g in sp.groupby("molecule_id", sort=False)}
    old, kept = {}, {}  # predictions of an earlier run under the same formula are kept (they depend on the spectra and the formula only)
    if (OUT / f"{ds}_predictions.npz").exists() and (OUT / f"{ds}_candidates.parquet").exists():
        prev = pd.read_parquet(OUT / f"{ds}_candidates.parquet", columns=["molecule_id", "formula_key", "formula"]).drop_duplicates(["molecule_id", "formula_key"])
        old = {(m, int(k)): f for m, k, f in zip(prev.molecule_id, prev.formula_key, prev.formula)}
        z = np.load(OUT / f"{ds}_predictions.npz")
        kept = {k: z[k] for k in z.files if (k.split("|")[1], int(k.split("|")[2])) in old and old[(k.split("|")[1], int(k.split("|")[2]))] == form.get((k.split("|")[1], int(k.split("|")[2])))}
    items = []
    for m, g in first.groupby("molecule_id", sort=True):
        rows = by_mol.get(m)
        fl = [(int(k), form[(m, int(k))]) for k in g.formula_key]
        items.append((m, rows, [x for x in fl if f"pred|{m}|{x[0]}" not in kept] if kept or old else fl))
    T.log(f"{ds}: {len(kept):,} earlier predictions kept (same formula), {sum(len(i[2]) for i in items):,} pairs to predict")
    T.log(f"{ds}: {len(items)} molecules, {len(first):,} (molecule, formula) pairs; fingerprints ...")
    with Pool(a.processes) as p:
        fps = p.map(_fp, s.smiles.tolist(), chunksize=256)
    s["fp"] = fps
    T.log(f"{ds}: fingerprints done ({time.time() - t0:.0f} s); MIST ...")
    t1 = time.time()
    arrays, counts, adducts = dict(kept), {}, {}
    with Pool(a.processes, initializer=_init, initargs=(a.threads,)) as p:
        for i, (m, cnt, add, out) in enumerate(p.imap_unordered(_predict, items, chunksize=2)):
            counts[m], adducts[m] = cnt, add
            for fk, arr in out.items():
                arrays[f"pred|{m}|{fk}"] = arr
            if (i + 1) % 200 == 0:
                T.log(f"  {i + 1} of {len(items)} ({time.time() - t1:.0f} s)")
    mist_s = time.time() - t1
    n_pos = sum(1 for m in counts if counts[m]["kept"] > 0)
    meta = {"dataset": ds, "molecules": len(items), "molecules_with_an_observation": n_pos, "pairs": len(first),
            "pairs_predicted": len(arrays), "observations": int(sum(counts[m]["kept"] for m in counts)),
            "mist_seconds": round(mist_s, 1), "processes": a.processes, "threads": a.threads, "checkpoint": str(CHECKPOINT),
            "formulas_refused": int(sum(1 for v in form.values() if v is None))}
    tab = s[["molecule_id", "key", "formula_key", "fp"]].reset_index(drop=True)
    tab["formula"] = [form[(m, int(k))] for m, k in zip(tab.molecule_id, tab.formula_key)]
    tab.to_parquet(OUT / f"{ds}_candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": m, **counts[m], "adducts": "|".join(adducts[m])} for m in counts]).to_parquet(OUT / f"{ds}_observations.parquet", index=False)
    np.savez(OUT / f"{ds}_predictions.npz", **arrays)
    (OUT / f"{ds}.json").write_text(json.dumps(meta, indent=1))
    T.log(f"{ds}: {json.dumps(meta)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
