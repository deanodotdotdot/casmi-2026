"""A probe of fragment evidence before it is built into the ranking stage: on the development molecules of the
evaluation datasets that the ranker never saw, does a fragment term separate the answer from the isomers of its own
formula, and does it move the answer up when added to the current tier-1 score?

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_probe.py --runs R --spectra-runs S [--evaluation E] \
      [--processes 4] [--datasets ...]

Reads, per development dataset, the current pipeline's tier-1 run with the library off (R/<dataset>/up_to_3_spectra/
isomer_rank_t1_nolib/ranked.parquet: each molecule's first 100 candidates under the shipped score), the spectra its
chain read (S/<dataset>/up_to_3_spectra/spectra/spectra.parquet), the accepted answers (the evaluation build) and the
committed per-molecule reading (pipeline/results/evaluation/pipeline_readings/per_molecule.csv: fold, trained_on,
place). The molecules: folds 0 to 4, trained_on false, at least one usable spectrum. Nothing is fitted on the
external-check fold, which is not read here.

The terms, per molecule over its 100 candidates (pipeline/isomer_rank/fragment_term.py, which computes them for the
stage; fragments.py is the archive's frag2 machinery; adduct labels normalised as the stage reads them):
  pi(c)       the candidate's probability under the current score: a softmax over the 100.
  E[c, p]     the best explanation weight of peak p by c's fragments (fragments.explain: 1, 0.5 or 0).
  frag(c)     the mean over the molecule's usable spectra of sum_p w_p log((eps + E[c, p]) / (eps + Ebar[c, p])), w_p the
              peak's weight (sqrt intensity, summing to 1), Ebar the pi-weighted mean of E over the candidates of c's
              formula among the 100. A peak every isomer explains counts 0; a peak c alone explains counts for it; a peak
              its likely isomers explain and it cannot counts against it. Its pi-weighted mean over a formula is about 0,
              so it moves probability between isomers more than between formulas. eps 0.05 and 0.2 are both read.
  loss(c)     sum over the diagnostic losses of their observed strength (the largest over the spectra) times (c can lose
              it - the pi-weighted share of c's formula that can). Two of the archive's observations are left out
              (fragments.py "Archive behaviour"): the NH3 loss in an [M+NH4]+ spectrum and the HCOOH loss in an
              [M+CH2O2-H]- spectrum, which the adduct itself produces.
  weighted    the archive's uncentred explained share, sum_p w_p E[c, p], for comparison.
A candidate whose SMILES RDKit cannot read, or a molecule without a usable spectrum, has every term 0.

The readings:
  1. within-formula AUC: per molecule whose answer is among the 100 with at least one rival of its formula there, the
     share of those rivals the term places below the answer (a tie counts half), averaged over molecules; beside it
     the same for the ranker's term (`spectral`) and for the current score.
  2. re-ranked: the current score plus w_frag * frag + w_loss * loss, the two weights fitted by conditional logistic
     regression over the 100 on the molecules of the other four folds whose answer is among them, applied to the fold.
     MRR@25 with the library off against the current order (the committed place), paired by molecule, 2,000
     bootstrap resamples (seed 0). An answer outside the 100 stays outside: the reading is a lower bound of a term
     computed on more candidates.
Writes pipeline/results/isomer_rank/fragment_probe.json and .md.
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
from scipy.optimize import minimize  # noqa: E402

from pipeline.formula_to_isomer import ROOT  # noqa: E402
from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import RESULTS  # noqa: E402
from pipeline.isomer_rank import fragment_term as FT  # noqa: E402
from pipeline.isomer_rank import fragments as F  # noqa: E402

VIEW = "up_to_3_spectra"
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress", "pooled": "the four, pooled"}
COMMITTED = ROOT / "pipeline" / "results" / "evaluation" / "pipeline_readings" / "per_molecule.csv"
EPS = (0.05, 0.2)
BOOT, SEED, L2 = 2000, 0, 1e-3


def molecule_terms(g: pd.DataFrame, structs: list, spectra: list) -> dict:
    """The terms of one molecule's candidates (g: its ranked rows in rank order; spectra: fragment_term.prepared's),
    by pipeline/isomer_rank/fragment_term.py at each EPS, with the archive's uncentred explained share beside them."""
    out = {}
    for e in EPS:
        out[f"frag_{e}"], out["loss"] = FT.molecule_terms(FT.probabilities(g.score.to_numpy(np.float64)), g.formula_key.to_numpy(), structs, spectra, e)
    out["weighted"] = np.zeros(len(g))
    if spectra and any(s is not None for s in structs):
        tables: dict = {}
        for sp, _ in spectra:
            out["weighted"] += F.explain(structs, sp, tables) @ sp.w / len(spectra)
    return out


def spectra_of(rows: pd.DataFrame) -> list:
    return FT.prepared(zip(rows.ms2_mzs, rows.ms2_normalized_intensities, rows.precursor_mz, rows.adduct))


def dataset_table(ds: str, a, committed: pd.DataFrame, log) -> pd.DataFrame:
    from pipeline.evaluation import catalog
    run = Path(a.runs) / ds / VIEW / "isomer_rank_t1_nolib" / "ranked.parquet"
    r = pq.read_table(run, columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score", "spectral"]).to_pandas()
    c = committed[committed.dataset == ds]
    keep = c[(c.fold.astype(str) != "external_check") & ~c.trained_on.astype(bool)]
    r = r[r.molecule_id.isin(keep.index)].sort_values(["molecule_id", "rank"])
    kw = {} if a.evaluation is None else {"root": a.evaluation}
    accepted = catalog.answers(ds, **kw).groupby("case_id").metric_key.agg(set).to_dict()
    r["is_answer"] = [k in accepted.get(m, ()) for m, k in zip(r.molecule_id, r.key)]
    sp = pq.read_table(Path(a.spectra_runs) / ds / VIEW / "spectra" / "spectra.parquet",
                       columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
    sp = sp[sp.molecule_id.isin(keep.index)]
    t = time.time()
    smiles = r.smiles.unique().tolist()
    structs = dict(zip(smiles, F.structures(smiles, processes=a.processes)))
    log(f"{ds}: {len(smiles):,} structures of {r.molecule_id.nunique():,} molecules ({time.time() - t:.0f} s)")
    by_mol = {m: g for m, g in sp.groupby("molecule_id")}
    frames = []
    t = time.time()
    for m, g in r.groupby("molecule_id", sort=False):
        terms = molecule_terms(g, [structs[s] for s in g.smiles], spectra_of(by_mol[m]) if m in by_mol else [])
        frames.append(g.assign(**terms))
    out = pd.concat(frames)
    out["dataset"] = ds
    out = out.join(keep[["fold", "place_t1_nolib", "pubchem_only", "reachable", "n_target_references_surviving"]], on="molecule_id")
    log(f"{ds}: terms of {len(out):,} candidates ({time.time() - t:.0f} s)")
    first = out[out.is_answer].groupby("molecule_id")["rank"].min()
    p = keep.place_t1_nolib.reindex(first.index)
    if not (first == p).all():
        raise RuntimeError(f"{ds}: the answer's rank in the run differs from the committed place for {int((first != p).sum())} molecules")
    return out


def within_formula_auc(d: pd.DataFrame, col: str) -> dict:
    vals = []
    for _, g in d.groupby(["dataset", "molecule_id"], sort=False):
        ans = g[g.is_answer]
        if ans.empty:
            continue
        a = ans.iloc[0]
        riv = g[(g.formula_key == a.formula_key) & ~g.is_answer]
        if riv.empty:
            continue
        x = riv[col].to_numpy()
        vals.append(float(((x < a[col]).sum() + 0.5 * (x == a[col]).sum()) / len(x)))
    v = np.array(vals)
    return {"molecules": int(len(v)), "auc": round(float(v.mean()), 4) if len(v) else None}


def fit_weights(d: pd.DataFrame, cols: list) -> np.ndarray:
    """Conditional logistic regression over each molecule's candidates, the current score an offset."""
    d = d[d.groupby(["dataset", "molecule_id"]).is_answer.transform("any")]
    keys = d.dataset + "|" + d.molecule_id
    code = pd.factorize(keys)[0]
    order = np.argsort(code, kind="stable")
    code, X = code[order], d[cols].to_numpy(np.float64)[order]
    off = d.score.to_numpy(np.float64)[order]
    is_ans = d.is_answer.to_numpy()[order]
    seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    lens = np.diff(np.r_[seg, len(code)])
    first_ans = pd.Series(np.flatnonzero(is_ans)).groupby(code[is_ans]).min().to_numpy()

    def loss(w):
        z = off + X @ w
        top = np.maximum.reduceat(z, seg)
        e = np.exp(z - np.repeat(top, lens))
        tot = np.add.reduceat(e, seg)
        ll = (z[first_ans] - top - np.log(tot)).sum()
        p = e / np.repeat(tot, lens)
        grad = X[first_ans].sum(0) - X.T @ p
        return -ll + L2 * (w @ w), -grad + 2 * L2 * w

    return minimize(loss, np.zeros(len(cols)), jac=True, method="L-BFGS-B").x


def rerank(d: pd.DataFrame, cols: list) -> tuple[pd.Series, dict]:
    """The answer's new place per molecule (NaN outside the 100), each fold with weights fitted on the others."""
    place, weights = {}, {}
    for k in sorted(d.fold.astype(str).unique()):
        w = fit_weights(d[d.fold.astype(str) != k], cols)
        weights[k] = [round(float(x), 4) for x in w]
        f = d[d.fold.astype(str) == k]
        s = f.score.to_numpy() + f[cols].to_numpy() @ w
        f = f.assign(new=s)
        for (ds, m), g in f.groupby(["dataset", "molecule_id"], sort=False):
            ans = g[g.is_answer]
            if ans.empty:
                place[(ds, m)] = np.nan
                continue
            a = ans.new.max()
            # ties against the answer, as the readings count them
            place[(ds, m)] = float(1 + (g.new[~g.is_answer] >= a).sum())
    return pd.Series(place), weights


def rr(p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    return np.where(np.isfinite(p) & (p <= 25), 1 / np.where(np.isfinite(p), p, 1), 0.0)


def paired(base: np.ndarray, new: np.ndarray) -> dict:
    x = new - base
    if len(x) == 0:
        return {"n": 0}
    m = x[np.random.default_rng(SEED).integers(0, len(x), (BOOT, len(x)))].mean(1)
    return {"n": int(len(x)), "base": round(float(base.mean()), 4), "new": round(float(new.mean()), 4), "difference": round(float(x.mean()), 4),
            "interval": [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)], "higher": int((x > 0).sum()), "lower": int((x < 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(ROOT / "build" / "evaluation_runs"))
    ap.add_argument("--spectra-runs", default=None)
    ap.add_argument("--evaluation", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--table", default=None, help="a parquet of the terms written by an earlier run: read it in place of computing")
    a = ap.parse_args()
    a.spectra_runs = a.spectra_runs or a.runs
    t0 = time.time()
    log = lambda m: print(f"{m} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731
    from pipeline.results.evaluation.scripts.pipeline_summary import dated_names
    committed = dated_names(pd.read_csv(COMMITTED, low_memory=False))  # the columns under the names this script was written for (place_t1_*)
    committed = committed[committed["view"] == VIEW].set_index("case_id")
    table = Path(a.table) if a.table else None
    if table is not None and table.exists():
        d = pd.read_parquet(table)
    else:
        d = pd.concat([dataset_table(ds, a, committed, log) for ds in a.datasets])
        if table is not None:
            d.to_parquet(table)
    rec = {"what": "fragment evidence probed on the first 100 candidates of the development molecules the ranker never saw (pipeline/results/isomer_rank/scripts/fragment_probe.py)",
           "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "runs": a.runs, "eps": list(EPS), "adduct_losses_left_out": FT.ADDUCT_LOSSES,
           "molecules": {ds: int(d[d.dataset == ds].molecule_id.nunique()) for ds in a.datasets},
           "answer_among_the_100": {ds: int(d[(d.dataset == ds) & d.is_answer].molecule_id.nunique()) for ds in a.datasets},
           "within_formula_auc": {}, "reranked": {}}
    for ds in list(a.datasets) + ["pooled"]:
        g = d if ds == "pooled" else d[d.dataset == ds]
        rec["within_formula_auc"][ds] = {c: within_formula_auc(g, c) for c in ("spectral", "score", "weighted", *[f"frag_{e}" for e in EPS], "loss")}
    base_place = d.groupby(["dataset", "molecule_id"]).place_t1_nolib.first()
    po = d.groupby(["dataset", "molecule_id"]).pubchem_only.first().fillna(False).astype(bool)
    board = (d.groupby(["dataset", "molecule_id"]).reachable.first().astype(bool)
             & (d.groupby(["dataset", "molecule_id"]).n_target_references_surviving.first().fillna(0) == 0))
    for e in EPS:
        for cols in ([f"frag_{e}"], [f"frag_{e}", "loss"]):
            name = " + ".join(cols)
            new_place, weights = rerank(d, cols)
            new_place = new_place.reindex(base_place.index)
            out = {"weights_by_fold": weights}
            for ds in list(a.datasets) + ["pooled"]:
                sel = np.ones(len(base_place), bool) if ds == "pooled" else (base_place.index.get_level_values(0) == ds)
                out[ds] = {"all": paired(rr(base_place[sel]), rr(new_place[sel])),
                           "pubchem_only": paired(rr(base_place[sel & po.to_numpy()]), rr(new_place[sel & po.to_numpy()])),
                           "no_reference_left": paired(rr(base_place[sel & board.to_numpy()]), rr(new_place[sel & board.to_numpy()]))}
            rec["reranked"][name] = out
            log(f"{name}: pooled {out['pooled']['all']}")
    rec["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "fragment_probe.json").write_text(json.dumps(rec, indent=1) + "\n")
    (RESULTS / "fragment_probe.md").write_text(markdown(rec, list(a.datasets)))
    log("written")


def fmt(r: dict) -> str:
    if not r.get("n"):
        return "–"
    lo, hi = r["interval"]
    return f"{r['base']:.3f} → {r['new']:.3f} ({r['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]; {r['higher']} up, {r['lower']} down)"


def markdown(rec: dict, datasets: list) -> str:
    L = ["# Fragment evidence, probed on the first 100 candidates", "",
         f"{rec['date']}. Written by [`scripts/fragment_probe.py`](scripts/fragment_probe.py) from [`fragment_probe.json`](fragment_probe.json); the "
         "script's docstring defines every term. The development molecules of the evaluation datasets (folds 0 to 4) that the ranker never saw, each "
         "molecule's first 100 candidates under the current tier-1 score (sim67, the shipped weights, library off).", "",
         "## Does the term separate the answer from the isomers of its formula?", "",
         "Within-formula AUC: the share of the answer's same-formula rivals among the 100 that the column places below it (0.5 is chance).", "",
         "| dataset | molecules | ranker's term | current score | archive's explained share | frag, eps 0.05 | frag, eps 0.2 | loss |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in datasets + ["pooled"]:
        r = rec["within_formula_auc"][ds]
        L.append(f"| {NAMES[ds]} | {r['spectral']['molecules']:,} | " + " | ".join(f"{r[c]['auc']:.3f}" if r[c]["auc"] is not None else "–"
                                                                             for c in ("spectral", "score", "weighted", "frag_0.05", "frag_0.2", "loss")) + " |")
    L += ["", "## Does it move the answer up?", "",
          "The current score plus the term(s), weights fitted on the other four folds. MRR@25, library off, current → re-ranked (paired difference [95 %]; "
          "molecules up, down). An answer outside the 100 stays outside.", ""]
    for name, out in rec["reranked"].items():
        L += [f"**{name}** (weights by fold: {out['weights_by_fold']})", "", "| dataset | every molecule | PubChem-only answer | no reference spectrum left |", "|---|---|---|---|"]
        for ds in datasets + ["pooled"]:
            L.append(f"| {NAMES[ds]} | {fmt(out[ds]['all'])} | {fmt(out[ds]['pubchem_only'])} | {fmt(out[ds]['no_reference_left'])} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
