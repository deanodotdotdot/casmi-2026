"""Variants of the analogue term, read without running the stage again for each one (17 November 2026).

Two steps:

  capture DATASET   runs the ranking stage's default set (ranker-glacier-fragments-analogues) with the library off on
                    one evaluation dataset, on the inputs of a reading tree (--tree; default the pubchem-only-share
                    branch's, the default set's reading), with the analogue search hiding each molecule's own reference
                    spectra (the tree's hide_noref.parquet), as the reading does. It keeps, per candidate row that can
                    reach a molecule's first 25 under any change of the analogue term (every shortlisted row, and the
                    first KEEP_OUTSIDE of the rows outside the shortlist, whose order no change of the term moves),
                    every column of the score and each raw scorer value; and, per molecule, its analogue lists deeper
                    than the stage keeps them (DEPTH per polarity, ranked by the entropy similarity and, separately,
                    by the modified cosine), with each analogue's spectrum, shift, matched peaks and query spectrum.
                    Writes <out>/<dataset>/rows.parquet, analogues.parquet and record.json.
  read              reads the variants on the captured datasets (analogue_variants_read.py).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants.py capture DATASET [--processes 5]

Read-only on every build/ but this checkout's: the stage's own output goes to <out>/<dataset>/stage, GLACIER's
simulations are read from the stores and caches named below and none is appended to.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import REFERENCE_DIR, analogue as A, combiner, score as S, stage  # noqa: E402

MAIN = Path("/home/dean/mass-spec")
TREE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
VIEW = "up_to_3_spectra"
SET = "ranker-glacier-fragments-analogues"
OUT = ROOT / "build" / "analogue_variants"
STORES = [MAIN / "build/glacier/simulations/MH_35eV", MAIN / "build/simulated_feature/simulations/MH_35eV",
          MAIN / "build/glacier/isomers/simulations/MH_35eV",
          Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV"), MAIN / "build/glacier/cache/MH_35eV"]
KEEP_OUTSIDE = 30  # rows outside the shortlist kept per molecule: only the first 25 of them can reach the first 25
DEPTH = 300  # analogues kept per molecule, polarity and similarity (the stage keeps 100 over both polarities)

CAP: dict = {}
EXTRA: dict = {}
_combine, _order, _find = combiner.combine, combiner.order, A.AnalogueIndex.find


def combine(cfg, prior, scores, mol, without=None):
    cols, total = _combine(cfg, prior, scores, mol, without)
    CAP.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
    return cols, total


def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
    perm, promoted = _order(cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
    CAP.update(short=short, perm=perm, formula_rank=formula_rank)
    return perm, promoted


def per_key_best(index, rows, sim, dm, extra, depth):
    """Per library molecule its best entry by (-sim, |shift|, key position), the `depth` best, best first: the order of
    AnalogueIndex.analogues."""
    if len(rows) == 0:
        return np.zeros(0, np.int64)
    codes = index.mol_code[rows]
    o = np.lexsort((codes, np.abs(dm), -sim))
    _, first = np.unique(codes[o], return_index=True)
    return o[np.sort(first)[:depth]]


def find(self, spectra, hidden=None, processes=1, depth=None, by_polarity=False):
    """AnalogueIndex.find (the pooled lists only: the default set's), keeping each molecule's deeper lists in EXTRA as well."""
    if by_polarity:
        raise ValueError("the capture runs the default set, whose analogue term pools the polarities")
    def one(mid):
        vis = self.visible(None if hidden is None else hidden.get(mid))
        results = [self.search(s, vis) for s in spectra[mid]]
        an = self.analogues(results, depth)
        frames = []
        if results:
            rows, cos, ent, m, dm = (np.concatenate(v) for v in zip(*results))
            q = np.concatenate([np.full(len(r[0]), i, np.int64) for i, r in enumerate(results)])
            ok = m >= A.MIN_MATCHED
            rows, cos, ent, m, dm, q = rows[ok], cos[ok], ent[ok], m[ok], dm[ok], q[ok]
            sign = np.array([spectra[mid][i][4] for i in range(len(spectra[mid]))], np.int64)[q] if len(q) else np.zeros(0, np.int64)
            for pol in (1, -1):
                p = sign == pol
                for name, sim in (("ent", ent), ("cos", cos)):
                    sel = np.flatnonzero(p)[per_key_best(self, rows[p], sim[p], dm[p], None, DEPTH)]
                    frames.append(pd.DataFrame({"list": name, "polarity": pol, "position": np.arange(len(sel)), "key_index": self.mol_code[rows[sel]],
                                                "spectrum": rows[sel], "cos": cos[sel], "ent": ent[sel], "matched": m[sel], "shift": dm[sel], "query": q[sel]}))
        EXTRA[mid] = (pd.concat(frames, ignore_index=True) if frames else None,
                      [(float(s[2]), float(s[3]), int(s[4]), int(len(s[0]))) for s in spectra[mid]])
        return an

    ids = list(spectra)
    if processes > 1 and len(ids) > 1:
        with ThreadPoolExecutor(processes) as ex:
            res = list(ex.map(one, ids))
    else:
        res = [one(mid) for mid in ids]
    EXTRA["__index__"] = self
    return dict(zip(ids, res))


def ranks(mol, perm):
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    r = np.empty(len(mol), np.int64)
    r[perm] = np.arange(len(perm)) - starts[pm] + 1
    return r


def capture(ds: str, tree: Path, out: Path, processes: int) -> None:
    from pipeline.evaluation import catalog
    combiner.combine, combiner.order, A.AnalogueIndex.find = combine, order, find
    run = tree / ds / VIEW
    name = f"isomer_rank_{SET.replace('-', '_')}_nolib"
    rec_old = json.loads((run / name / "record.json").read_text())
    spectra, cosines = rec_old["input"]["spectra"], rec_old["input"]["cosines"]
    o = out / ds
    o.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stage.run(run / "formula_to_isomer", spectra, o / "stage", reference=None, hide=None, weights=SET, cosines=cosines, threads=processes, processes=processes,
              analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
              simulations=[d for d in STORES if d.is_dir()], simulation_cache=False, log=lambda s: print(f"[{ds}] {s}", flush=True))
    print(f"[{ds}] stage {time.time() - t0:.0f} s", flush=True)
    a = pq.read_table(o / "stage" / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = pq.read_table(run / name / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    same = len(a) == len(b) and (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all()
    max_diff = float(np.abs(a.score.values - b.score.values).max()) if same else None
    print(f"[{ds}] the reading's ranked.parquet: same order {same}, max |score diff| {max_diff}", flush=True)
    if not same or max_diff > 1e-9:
        raise SystemExit("the capture does not reproduce the reading's run")
    cols = list(dict.fromkeys(["molecule_id", "key", "smiles", "formula_key", "formula_rank", "pmid_count", "patent_count", "in_coconut", "n_taxa", *S.ANNOTATION_FLAGS]))
    c = pq.read_table(run / "formula_to_isomer" / "candidates.parquet", columns=cols).to_pandas()
    mol = CAP["mol"]
    if len(c) != len(mol):
        raise SystemExit(f"duplicates dropped: {len(c)} rows vs {len(mol)}; this script assumes none")
    cl, sc = CAP["cols"], CAP["scores"]
    short = np.zeros(len(mol), bool)
    short[CAP["short"]] = True
    rank = ranks(mol, CAP["perm"])
    # the rank among the rows outside the shortlist, in the stage's order (their order does not depend on the term)
    perm = CAP["perm"]
    outside = ~short[perm]
    pm = mol[perm]
    cum = np.cumsum(outside)
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    before = np.r_[0, cum][starts]
    out_rank = np.zeros(len(mol), np.int64)
    out_rank[perm] = np.where(outside, cum - before[pm], 0)
    accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    is_acc = np.array([k in accepted.get(m, ()) for m, k in zip(c.molecule_id.values, c.key.values)])
    keep = short | ((out_rank >= 1) & (out_rank <= KEEP_OUTSIDE)) | is_acc
    t = pd.DataFrame({"molecule_id": c.molecule_id.values, "row": np.arange(len(c)), "key": c.key.values, "smiles": c.smiles.values,
                      "formula_key": c.formula_key.values, "formula_rank": c.formula_rank.values,
                      "annotated": c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1).values,
                      "in_coconut": c.in_coconut.fillna(False).astype(bool).values, "n_taxa": c.n_taxa.fillna(0).values,
                      "prior": CAP["prior"], "formula": cl["formula"], "spectral": cl["spectral"], "simulated": np.nan_to_num(cl["simulated"], nan=0.0),
                      "raw_frag": sc["frag"], "raw_loss": sc["loss"], "raw_ana": sc["ana"], "analogue": cl["analogue"], "total": CAP["total"],
                      "shortlisted": short, "rank": rank, "outside_rank": out_rank, "accepted": is_acc})
    t = t[keep].reset_index(drop=True)
    t.loc[~t.shortlisted, "smiles"] = None
    t.to_parquet(o / "rows.parquet", index=False)
    index = EXTRA.pop("__index__")
    frames, q = [], []
    for mid, (f, specs) in EXTRA.items():
        if f is not None and len(f):
            frames.append(f.assign(molecule_id=mid))
        for i, (prec, mass, sign, n) in enumerate(specs):
            q.append((mid, i, prec, mass, sign, n))
    an = pd.concat(frames, ignore_index=True)
    an["key"] = index.mol_keys[an.key_index.to_numpy()]
    pol_of = index.sign_of[an.spectrum.to_numpy()]
    mass = np.empty(len(an))
    for s, p in index.pol.items():
        sel = pol_of == s
        mass[sel] = p.mass[index.where[an.spectrum.to_numpy()[sel]]]
    an["ref_mass"] = mass
    an.to_parquet(o / "analogues.parquet", index=False)
    pd.DataFrame(q, columns=["molecule_id", "query", "precursor_mz", "neutral_mass", "polarity", "peaks"]).to_parquet(o / "queries.parquet", index=False)
    record = {"dataset": ds, "tree": str(tree), "view": VIEW, "set": SET, "spectra": spectra, "cosines": cosines,
              "analogue_hide": str(run / "hide_noref.parquet"), "weights": {k: float(v) for k, v in CAP["cfg"].weights.items()},
              "rows_kept": int(len(t)), "rows": int(len(mol)), "molecules": int(t.molecule_id.nunique()), "keep_outside": KEEP_OUTSIDE, "depth": DEPTH,
              "reproduces_the_reading": {"same_order": bool(same), "max_abs_score_diff": max_diff}, "seconds": round(time.time() - t0, 1)}
    (o / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    import shutil
    shutil.rmtree(o / "stage")
    print(f"[{ds}] wrote {o}: {len(t):,} rows, {len(an):,} analogue entries ({time.time() - t0:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("dataset")
    c.add_argument("--tree", default=str(TREE))
    c.add_argument("--out", default=str(OUT))
    c.add_argument("--processes", type=int, default=5)
    a = ap.parse_args()
    if a.command == "capture":
        capture(a.dataset, Path(a.tree), Path(a.out), a.processes)


if __name__ == "__main__":
    main()
