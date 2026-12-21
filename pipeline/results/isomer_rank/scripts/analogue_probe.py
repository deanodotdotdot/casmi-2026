"""A probe of analogue evidence before it is built into the ranking stage: on the development molecules of the
evaluation datasets that the ranker never saw, with each molecule's own reference spectra hidden, do the library's
relatives of the query (spectra that match it under a mass shift) separate the answer from the isomers of its own
formula, and does a term from them move the answer up when added to the current tier-2 score?

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_probe.py --ranked R --runs E --spectra-runs S \
      [--evaluation V] [--reference F] [--structures T] [--processes 4] [--table FILE]

Reads, per development dataset, a tier-2 run with the library off (R/<dataset>/isomer_rank_t1_nolib/ranked.parquet, as
pipeline/results/isomer_rank/scripts/evaluation_refit.py writes it for the variant `mrr_frag`: each molecule's first 100
candidates under the tier-2 score), the spectra its chain read (S/<dataset>/up_to_3_spectra/spectra), the hide file
that hides every reference spectrum of the molecule (E/<dataset>/up_to_3_spectra/hide_noref.parquet), the accepted
answers, the committed per-molecule strata (pipeline/results/evaluation/pipeline_readings/per_molecule.csv: fold,
trained_on, pubchem_only, reachable, n_target_references_surviving), the reference spectra and the library molecules'
fingerprints (pipeline/isomer_rank/analogue.py: the archive's analogue search, ported). The molecules: folds 0 to 4,
trained_on false.

The terms, per molecule over its 100 candidates:
  analogues   pipeline/isomer_rank/analogue.py's: per library molecule its best reference spectrum against any of the
              query's spectra by the entropy similarity s_j under a mass shift, at least 4 matched peaks, the 100 best.
  T[c, j]     the Tanimoto of candidate c and analogue j (Morgan, radius 2, 2,048 bits); 1 when c's key is the analogue's
              (the library table's SMILES and the candidate's may be different tautomers of one key).
  K_p,g(c)    sum_j s_j^p T[c, j]^g / sum_j s_j^p: how much c resembles the query's relatives, weighted by how well each
              relative's spectrum matches.
  ana_*       log((EPS + K(c)) / (EPS + Kbar(c))), Kbar the tier-2-probability-weighted mean of K over the candidates of
              c's formula among the 100 (as fragment_term.py's frag): ana_p3 (p 3, g 1), ana_p3_g3 (p 3, g 3), ana_p1 (p 1,
              g 1).
  ana_max     the same ratio of max_j s_j^3 T[c, j] (the archive's best column's form, with the entropy similarity).
  archive_ap  max_j c_j^3 T[c, j], c_j the modified cosine: the archive's analogue_ap, uncentred, for the AUC alone.
A candidate whose SMILES RDKit cannot read, or a molecule without an analogue, has every term 0.

The readings, as pipeline/results/isomer_rank/scripts/fragment_probe.py reads them (its functions, imported): the
within-formula AUC of each term beside the tier-2 score's, and the tier-2 score plus w * term, w fitted on the other four
folds, MRR@25 with the library off against the tier-2 order, paired by molecule. Writes
pipeline/results/isomer_rank/analogue_probe.json and .md.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR, RESULTS  # noqa: E402
from pipeline.results.isomer_rank.scripts import fragment_probe as FP  # noqa: E402

VIEW = "up_to_3_spectra"
DATASETS = FP.DATASETS
EPS = 0.05
TERMS = {"ana_p3": (3, 1), "ana_p3_g3": (3, 3), "ana_p1": (1, 1)}


def candidate_terms(g: pd.DataFrame, fps: list, an, afp: np.ndarray) -> dict:
    """The terms of one molecule's candidates (g in rank order; fps their fingerprints or None; an its Analogues; afp
    the analogues' fingerprints)."""
    from pipeline.isomer_rank import analogue as A
    n = len(g)
    out = {k: np.zeros(n) for k in (*TERMS, "ana_max", "archive_ap")}
    valid = np.array([f is not None for f in fps])
    if len(an) == 0 or not valid.any():
        return out
    cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in fps])
    T = A.tanimoto(cf, afp)  # (n, analogues)
    same = g.key.to_numpy(object)[:, None] == np.asarray(an.key, object)[None, :]
    T = np.where(same, 1.0, T)
    T[~valid] = 0.0
    s = np.asarray(an.sim, np.float64)
    c = np.asarray(an.cos, np.float64)
    score = g.score.to_numpy(np.float64)
    pi = np.exp(score - score.max())
    pi /= pi.sum()
    fk = g.formula_key.to_numpy()
    groups = []
    for k in np.unique(fk):
        v = np.flatnonzero((fk == k) & valid)
        if len(v):
            groups.append((v, pi[v] / pi[v].sum()))

    def centred(K):
        out_ = np.zeros(n)
        for v, wv in groups:
            out_[v] = np.log(EPS + K[v]) - np.log(EPS + wv @ K[v])
        return out_

    for name, (p, gam) in TERMS.items():
        w = s ** p
        out[name] = centred((T ** gam) @ w / w.sum())
    out["ana_max"] = centred((T * s[None, :] ** 3).max(1))
    out["archive_ap"] = np.where(valid, (T * c[None, :] ** 3).max(1), 0.0)
    return out


def dataset_table(ds: str, a, committed: pd.DataFrame, index, structures, log) -> pd.DataFrame:
    from clean.adducts import norm_adduct
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import analogue as A
    r = pq.read_table(Path(a.ranked) / ds / "isomer_rank_t1_nolib" / "ranked.parquet",
                      columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score"]).to_pandas()
    c = committed[committed.dataset == ds]
    keep = c[(c.fold.astype(str) != "external_check") & ~c.trained_on.astype(bool)]
    r = r[r.molecule_id.isin(keep.index)].sort_values(["molecule_id", "rank"])
    kw = {} if a.evaluation is None else {"root": a.evaluation}
    accepted = catalog.answers(ds, **kw).groupby("case_id").metric_key.agg(set).to_dict()
    r["is_answer"] = [k in accepted.get(m, ()) for m, k in zip(r.molecule_id, r.key)]
    sp = pq.read_table(Path(a.spectra_runs) / ds / VIEW / "spectra" / "spectra.parquet",
                       columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
    sp = sp[sp.molecule_id.isin(keep.index)]
    sp["adduct"] = [norm_adduct(x) for x in sp.adduct]
    spectra = A.molecule_spectra(sp)
    hidden, hide_counts = A.read_hide(Path(a.runs) / ds / VIEW / "hide_noref.parquet", index.reference, molecules=set(keep.index))
    t = time.time()
    found = index.find(spectra, hidden, processes=a.processes)
    log(f"{ds}: analogues of {len(found):,} molecules ({time.time() - t:.0f} s); hidden {hide_counts}")
    t = time.time()
    smiles = r.smiles.unique().tolist()
    fp_of = dict(zip(smiles, (A.fingerprint(s) for s in smiles)))
    log(f"{ds}: {len(smiles):,} candidate fingerprints ({time.time() - t:.0f} s)")
    frames = []
    for m, g in r.groupby("molecule_id", sort=False):
        an = found.get(m, A.Analogues.empty())
        afp, _ = structures.of(an.key) if len(an) else (np.zeros((0, A.N_FP_BYTES), np.uint8), None)
        terms = candidate_terms(g, [fp_of[s] for s in g.smiles], an, afp)
        frames.append(g.assign(**terms, n_analogues=len(an), best_sim=float(an.sim[0]) if len(an) else np.nan))
    out = pd.concat(frames)
    out["dataset"] = ds
    out = out.join(keep[["fold", "pubchem_only", "reachable", "n_target_references_surviving"]], on="molecule_id")
    place = out[out.is_answer].groupby("molecule_id")["rank"].min()
    out["place_t1_nolib"] = out.molecule_id.map(place)  # the tier-2 order's place (fragment_probe's rerank reads this column)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranked", required=True, help="the tier-2 runs, <dir>/<dataset>/isomer_rank_t1_nolib (evaluation_refit.py's variant mrr_frag)")
    ap.add_argument("--runs", required=True, help="the evaluation runs holding each dataset's hide files")
    ap.add_argument("--spectra-runs", required=True)
    ap.add_argument("--evaluation", default=None)
    ap.add_argument("--reference", default=str(REFERENCE_DIR))
    ap.add_argument("--structures", default=None, help="the library molecules' fingerprints (analogue.py structures)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--table", default=None, help="a parquet of the terms: read when it exists, else written")
    a = ap.parse_args()
    from pipeline.isomer_rank import analogue as A
    t0 = time.time()
    log = lambda m: print(f"{m} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731
    committed = pd.read_csv(FP.COMMITTED, low_memory=False)
    committed = committed[committed["view"] == VIEW].set_index("case_id")
    table = Path(a.table) if a.table else None
    if table is not None and table.exists():
        d = pd.read_parquet(table)
    else:
        index = A.AnalogueIndex(a.reference, log=log)
        structures = A.Structures(a.structures) if a.structures else A.Structures()
        d = pd.concat([dataset_table(ds, a, committed, index, structures, log) for ds in a.datasets])
        if table is not None:
            d.to_parquet(table)
    cols = (*TERMS, "ana_max")
    rec = {"what": "analogue evidence probed on the first 100 tier-2 candidates of the development molecules the ranker never saw, their own reference spectra hidden "
                   "(pipeline/results/isomer_rank/scripts/analogue_probe.py)",
           "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "ranked": a.ranked, "eps": EPS, "terms": {k: {"p": p, "g": g} for k, (p, g) in TERMS.items()},
           "molecules": {ds: int(d[d.dataset == ds].molecule_id.nunique()) for ds in a.datasets},
           "with_analogues": {ds: int((d[d.dataset == ds].groupby("molecule_id").n_analogues.first() > 0).sum()) for ds in a.datasets},
           "answer_among_the_100": {ds: int(d[(d.dataset == ds) & d.is_answer].molecule_id.nunique()) for ds in a.datasets},
           "within_formula_auc": {}, "reranked": {}}
    for ds in list(a.datasets) + ["pooled"]:
        g = d if ds == "pooled" else d[d.dataset == ds]
        rec["within_formula_auc"][ds] = {c: FP.within_formula_auc(g, c) for c in ("score", *cols, "archive_ap")}
    base_place = d.groupby(["dataset", "molecule_id"]).place_t1_nolib.first()
    po = d.groupby(["dataset", "molecule_id"]).pubchem_only.first().fillna(False).astype(bool)
    board = (d.groupby(["dataset", "molecule_id"]).reachable.first().astype(bool)
             & (d.groupby(["dataset", "molecule_id"]).n_target_references_surviving.first().fillna(0) == 0))
    for c in cols:
        new_place, weights = FP.rerank(d, [c])
        new_place = new_place.reindex(base_place.index)
        out = {"weights_by_fold": weights}
        for ds in list(a.datasets) + ["pooled"]:
            sel = np.ones(len(base_place), bool) if ds == "pooled" else (base_place.index.get_level_values(0) == ds)
            out[ds] = {"all": FP.paired(FP.rr(base_place[sel]), FP.rr(new_place[sel])),
                       "pubchem_only": FP.paired(FP.rr(base_place[sel & po.to_numpy()]), FP.rr(new_place[sel & po.to_numpy()])),
                       "no_reference_left": FP.paired(FP.rr(base_place[sel & board.to_numpy()]), FP.rr(new_place[sel & board.to_numpy()]))}
        rec["reranked"][c] = out
        log(f"{c}: pooled {out['pooled']['all']}")
    rec["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "analogue_probe.json").write_text(json.dumps(rec, indent=1) + "\n")
    (RESULTS / "analogue_probe.md").write_text(markdown(rec, list(a.datasets)))
    log("written")


def markdown(rec: dict, datasets: list) -> str:
    L = ["# Analogue evidence, probed on the first 100 tier-2 candidates", "",
         f"{rec['date']}. Written by [`scripts/analogue_probe.py`](scripts/analogue_probe.py) from [`analogue_probe.json`](analogue_probe.json); the script's "
         "docstring defines every term. The development molecules of the evaluation datasets (folds 0 to 4) that the ranker never saw, each molecule's own "
         "reference spectra hidden, its first 100 candidates under the tier-2 score (the `mrr` tier-1 weights and the fragment terms), library off.", "",
         "| dataset | molecules | with analogues | answer among the 100 |", "|---|---:|---:|---:|"]
    for ds in datasets:
        L.append(f"| {FP.NAMES[ds]} | {rec['molecules'][ds]:,} | {rec['with_analogues'][ds]:,} | {rec['answer_among_the_100'][ds]:,} |")
    L += ["", "## Does the term separate the answer from the isomers of its formula?", "",
          "Within-formula AUC (0.5 is chance).", "", "| dataset | molecules | tier-2 score | " + " | ".join(("ana_p3", "ana_p3_g3", "ana_p1", "ana_max", "archive_ap")) + " |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in datasets + ["pooled"]:
        r = rec["within_formula_auc"][ds]
        L.append(f"| {FP.NAMES[ds]} | {r['score']['molecules']:,} | " + " | ".join(f"{r[c]['auc']:.3f}" if r[c]["auc"] is not None else "–"
                                                                             for c in ("score", "ana_p3", "ana_p3_g3", "ana_p1", "ana_max", "archive_ap")) + " |")
    L += ["", "## Does it move the answer up?", "",
          "The tier-2 score plus the term, its weight fitted on the other four folds. MRR@25, library off, tier 2 → re-ranked (paired difference [95 %]; molecules up, "
          "down). An answer outside the 100 stays outside.", ""]
    for name, out in rec["reranked"].items():
        L += [f"**{name}** (weights by fold: {out['weights_by_fold']})", "", "| dataset | every molecule | PubChem-only answer | no reference spectrum left |", "|---|---|---|---|"]
        for ds in datasets + ["pooled"]:
            L.append(f"| {FP.NAMES[ds]} | {FP.fmt(out[ds]['all'])} | {FP.fmt(out[ds]['pubchem_only'])} | {FP.fmt(out[ds]['no_reference_left'])} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
