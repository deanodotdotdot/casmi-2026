"""The first test of the ranking stage's evidence model (pipeline/docs/ranking-evidence-model.md, section 9, written and
committed before this run): does a tree model beat the weighted sum on the same evidence, and does the query's context
make it carry over between populations?

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/evidence_trees_test.py --runs R --spectra-runs S --caches C \
      [--evaluation E] [--reference F] [--ranked T] [--fragments FR] [--analogues AN] [--probe P] [--table FILE] [--processes 6]

R: the evaluation runs whose candidates the stage ranked (with their hide files and the formula stage's outputs); S: the
tree with each dataset's spectra step; C: the cosine caches of R's candidates; T, FR, AN: the shipped tier 1's stage runs
with the library off and the fragment and analogue tables of their first 100 candidates (evaluation_refit.py, variant
`shipped`); P: the evidence-weights probe's feature table (its uncentred fragment score). --table caches the rows.

The rows, features, models, rounds, readings and the rule are the design note's section 9; the constants below restate
them. Writes pipeline/results/isomer_rank/evidence_trees_test.json and .md. Reads no molecule of the external-check fold.

  ... evidence_trees_test.py --read-external casmi2017 [the same paths] --table FILE

reads one external-check dataset instead, once, after the rule was applied (the user's request of 13 November 2026):
its groups built as the development groups are (every molecule, and those the ranker never saw), the three models
trained on all the folds of each development population (the rounds as for the transfer reading), and the shipped
tiers for reference. Nothing is chosen on it. Its fragment and analogue tables are written beside the development ones
when missing; its best fragment fit is computed as the probe computed it. Writes
pipeline/results/isomer_rank/evidence_trees_test_<dataset>.json and .md.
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
from pipeline.isomer_rank import DEV, REFERENCE_DIR, RESULTS  # noqa: E402
from pipeline.isomer_rank import fit as FIT  # noqa: E402

VIEW = FIT.VIEW
EVIDENCE = ["formula_llr", "cos", "frag", "loss", "ana"]
CONTEXT = ["peaks", "spectra", "precursor", "positive", "best_analogue", "best_fragment_fit", "formula_confidence"]
POPULATIONS = {"natural_products": ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"),
               "gnps_timstof_stress": ("gnps_timstof_stress",)}
NAMES = {"natural_products": "natural products", "gnps_timstof_stress": "GNPS timsTOF stress", "enveda_natural_products": "Enveda natural products",
         "timsbench_plant_standards": "TIMS Bench plant standards", "public_natural_products": "Public natural products"}
MODELS = {"linear": {"what": "a weighted sum of the five evidence features"},
          "curves": {"what": "XGBoost, depth 1, the five evidence features monotone rising, no context", "max_depth": 1, "context": False},
          "curves_with_context": {"what": "XGBoost, depth 3, the evidence features monotone rising with the seven context features, each tree one evidence "
                                          "feature with any context features", "max_depth": 3, "context": True}}
XGB = {"eta": 0.05, "min_child_weight": 20.0, "subsample": 1.0, "lambda": 1.0, "tree_method": "hist", "base_score": 0.0, "nthread": 8, "seed": 0,
       "disable_default_eval_metric": 1}
MAX_ROUNDS, BOOT, SEED = 400, 2000, 0


# ------------------------------------------------------------------------------------------------------------ rows

def build_table(a, log) -> pd.DataFrame:
    """The groups of section 9 with their evidence and context features, sorted group after group."""
    from pipeline.isomer_rank import weights as W
    c = FIT.EvaluationCandidates(a.runs, a.caches, a.evaluation, datasets=FIT.DEV_DATASETS, log=log)
    d = FIT.evidence_table(c, a.ranked, a.fragments, a.analogues)
    parts = []
    for ds, g in d.groupby("dataset", sort=False):
        rows = FIT.table_rows(c, ds, g)
        parts.append(g.assign(cos=np.nan_to_num(c.cosine[rows]), formula_llr=c.X[rows, 0], pop=c.X[rows, 1]))
    d = pd.concat(parts, ignore_index=True).merge(c.answers[["dataset", "molecule_id", "fold", "trained_on"]], on=["dataset", "molecule_id"])
    d = d[(d.fold >= 0) & ~d.trained_on]
    ans = d.loc[d.is_answer, ["dataset", "molecule_id", "annotated"]]
    if ans.duplicated(["dataset", "molecule_id"]).any():
        raise ValueError("a molecule with two answer rows")
    d = d.merge(ans.rename(columns={"annotated": "answer_annotated"}), on=["dataset", "molecule_id"])  # the answer in the shortlist
    d = d[d.annotated == d.answer_annotated]  # the answer's class, every formula
    d = d[d.groupby(["dataset", "molecule_id"]).key.transform("size") >= 2]
    ctx = context(a, d, log)
    n = d[["dataset", "molecule_id"]].drop_duplicates().shape[0]
    d = d.merge(ctx, on=["dataset", "molecule_id"])
    if d[["dataset", "molecule_id"]].drop_duplicates().shape[0] != n or d[CONTEXT].isna().any().any():
        raise ValueError("a molecule without its context")
    d["offset"] = W.COMBINER["ranker"]["lambda"] * d["pop"]
    keep = ["dataset", "molecule_id", "fold", "rank", "key", "formula_key", "annotated", "is_answer", "score", "offset", *EVIDENCE, *CONTEXT]
    return d[keep].sort_values(["dataset", "molecule_id", "rank"], kind="stable").reset_index(drop=True)


def context(a, d: pd.DataFrame, log, best_frag: pd.DataFrame | None = None) -> pd.DataFrame:
    """The seven context features of each molecule (section 9's table); `best_frag` (dataset, molecule_id,
    best_fragment_fit) in place of the probe's table."""
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import analogue as A
    index = A.AnalogueIndex(a.reference, log=log)
    if best_frag is None:
        probe = pd.read_parquet(a.probe, columns=["dataset", "molecule_id", "frag"])
        best_frag = probe.groupby(["dataset", "molecule_id"]).frag.max().rename("best_fragment_fit").reset_index()
    frames = []
    for ds in d.dataset.unique():
        mols = set(d.molecule_id[d.dataset == ds])
        sp = pq.read_table(Path(a.spectra_runs) / ds / VIEW / "spectra" / "spectra.parquet",
                           columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
        sp = sp[sp.molecule_id.isin(mols)].copy()
        sp["adduct"] = [norm_adduct(x) for x in sp.adduct]
        g = sp.groupby("molecule_id")
        precursor = pd.to_numeric(sp.precursor_mz, errors="coerce").groupby(sp.molecule_id).median()
        base = pd.DataFrame({"peaks": g.ms2_mzs.apply(lambda s: float(np.median([len(x) for x in s]))), "spectra": g.size().astype(float),
                             "precursor": precursor.astype(float), "positive": g.adduct.apply(lambda s: float(np.mean([str(x).endswith("+") for x in s])))})
        hidden = A.read_hide(Path(a.runs) / ds / VIEW / "hide_noref.parquet", index.reference, molecules=mols)[0]
        t = time.time()
        found = index.find(A.molecule_spectra(sp), hidden, processes=a.processes)
        base["best_analogue"] = [float(np.max(found[m].sim)) if m in found and len(found[m]) else 0.0 for m in base.index]
        f = pq.read_table(Path(a.runs) / ds / VIEW / "formula_to_isomer" / "formulas.parquet", columns=["molecule_id", "formula_rank", "posterior"]).to_pandas()
        base["formula_confidence"] = f[f.formula_rank == 1].set_index("molecule_id").posterior.reindex(base.index).fillna(0.0).astype(float)
        base.index.name = "molecule_id"
        frames.append(base.reset_index().assign(dataset=ds))
        log(f"{ds}: context of {len(base):,} molecules (analogue search {time.time() - t:.0f} s)")
    return pd.concat(frames, ignore_index=True).merge(best_frag, on=["dataset", "molecule_id"], how="left")


def best_fragment_fit(r: pd.DataFrame, sp: pd.DataFrame, processes: int) -> pd.DataFrame:
    """The probe's uncentred fragment score (evidence_weights_probe.raw_terms: the mean over usable spectra of
    sum_p w_p log(0.2 + E[c, p])), its highest over each molecule's shortlist rows `r`; `sp` the molecule's spectra."""
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank import fragments as F
    smiles = r.smiles.unique().tolist()
    structs = dict(zip(smiles, F.structures(smiles, processes=processes)))
    by_mol = {m: g for m, g in sp.groupby("molecule_id")}
    out = []
    for (ds, m), g in r.groupby(["dataset", "molecule_id"], sort=False):
        st = [structs[x] for x in g.smiles]
        rows = by_mol.get(m)
        spectra = FT.prepared(zip(rows.ms2_mzs, rows.ms2_normalized_intensities, rows.precursor_mz, rows.adduct)) if rows is not None else []
        frag = np.full(len(g), np.log(0.2))
        if spectra and any(x is not None for x in st):
            frag = np.zeros(len(g))
            tables: dict = {}
            for spc, _ in spectra:
                frag += np.log(0.2 + F.explain(st, spc, tables)) @ spc.w / len(spectra)
        out.append({"dataset": ds, "molecule_id": m, "best_fragment_fit": float(frag.max())})
    return pd.DataFrame(out)


def external_table(a, ds: str, log) -> pd.DataFrame:
    """The groups of one external-check dataset, built as the development groups are, with `trained_on` kept."""
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import analogue_term as AT
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank import weights as W
    run = FIT.ranker_run(a.ranked, ds)  # the run evidence_table reads: today's name, or the old one in a tree written before 14 November 2026
    spectra = Path(a.spectra_runs) / ds / VIEW / "spectra"
    for path, make in ((Path(a.fragments) / f"{ds}.parquet", lambda: FT.table(run, spectra, processes=a.processes, log=log)),
                       (Path(a.analogues) / f"{ds}.parquet", lambda: AT.table(run, spectra, a.reference, hide=Path(a.runs) / ds / VIEW / "hide_noref.parquet",
                                                                          processes=a.processes, log=log))):
        if not path.exists():
            make().to_parquet(path, index=False)
    c = FIT.EvaluationCandidates(a.runs, a.caches, a.evaluation, datasets=(ds,), log=log)
    d = FIT.evidence_table(c, a.ranked, a.fragments, a.analogues, datasets=(ds,))
    rows = FIT.table_rows(c, ds, d)
    d = d.assign(cos=np.nan_to_num(c.cosine[rows]), formula_llr=c.X[rows, 0], pop=c.X[rows, 1])
    d = d.merge(c.answers[["dataset", "molecule_id", "fold", "trained_on"]], on=["dataset", "molecule_id"])
    ans = d.loc[d.is_answer, ["dataset", "molecule_id", "annotated"]]
    if ans.duplicated(["dataset", "molecule_id"]).any():
        raise ValueError("a molecule with two answer rows")
    d = d.merge(ans.rename(columns={"annotated": "answer_annotated"}), on=["dataset", "molecule_id"])
    d = d[d.annotated == d.answer_annotated]
    d = d[d.groupby(["dataset", "molecule_id"]).key.transform("size") >= 2]
    r = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "key", "smiles"], filters=[("rank", "<=", FT.SCOPE)]).to_pandas()
    sm = d[["dataset", "molecule_id", "key"]].merge(r, on=["molecule_id", "key"])
    sp = pq.read_table(spectra / "spectra.parquet", columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
    sp = sp[sp.molecule_id.isin(set(d.molecule_id))].copy()
    sp["adduct"] = [norm_adduct(x) for x in sp.adduct]
    ctx = context(a, d, log, best_frag=best_fragment_fit(sm, sp, a.processes))
    n = d.molecule_id.nunique()
    d = d.merge(ctx, on=["dataset", "molecule_id"])
    if d.molecule_id.nunique() != n or d[CONTEXT].isna().any().any():
        raise ValueError("a molecule without its context")
    d["offset"] = W.COMBINER["ranker"]["lambda"] * d["pop"]
    keep = ["dataset", "molecule_id", "fold", "trained_on", "rank", "key", "formula_key", "annotated", "is_answer", "score", "offset", *EVIDENCE, *CONTEXT]
    return d[keep].sort_values(["dataset", "molecule_id", "rank"], kind="stable").reset_index(drop=True)


def read_external(a, dev: pd.DataFrame, ds: str, log) -> None:
    """The external-check reading (the module docstring)."""
    from pipeline.isomer_rank import weights as W
    path = Path(a.table).with_name(f"table_{ds}.parquet")
    if path.exists():
        x = pd.read_parquet(path)
    else:
        x = external_table(a, ds, log)
        x.to_parquet(path)
    mol = x.drop_duplicates(["dataset", "molecule_id"])
    subsets = {"every_molecule": np.ones(len(mol), bool), "never_seen": ~mol.trained_on.to_numpy(bool)}
    g = Groups(x)
    rr = {"tier1_alone": g.rr(x.score.to_numpy(np.float64)),
          "shipped_flat_score": g.rr(x.score.to_numpy() + W.COMBINER["ranker-fragments-analogues"]["f"] * x.frag.to_numpy() + W.COMBINER["ranker-fragments-analogues"]["l"] * x.loss.to_numpy() + W.COMBINER["ranker-fragments-analogues"]["an"] * x.ana.to_numpy())}
    for p, dss in POPULATIONS.items():
        tr = dev[dev.dataset.isin(dss)].reset_index(drop=True)
        for m in MODELS:
            fitted, rounds = fit_model(tr, m)
            rr[f"{m} | trained on {p}"] = g.rr(predict(m, fitted, g))
            log(f"{m} trained on {p} (rounds {rounds}): {rr[f'{m} | trained on {p}'].mean():.4f}")
    rec = {"what": f"the evidence models read on {ds}, an external-check dataset, once, after the rule was applied (the user's request); nothing chosen on it",
           "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "dataset": ds,
           "groups": {k: int(v.sum()) for k, v in subsets.items()}, "rows": int(len(x)),
           "readings": {k: {m: {"mrr": round(float(v[sel].mean()), 4), "first": round(float((v[sel] == 1).mean()), 4)} for m, v in rr.items()} for k, sel in subsets.items()},
           "paired": {k: {f"curves_with_context - linear | trained on {p}": mean_ci(rr[f"curves_with_context | trained on {p}"][sel] - rr[f"linear | trained on {p}"][sel])
                          for p in POPULATIONS} for k, sel in subsets.items()}}
    (RESULTS / f"evidence_trees_test_{ds}.json").write_text(json.dumps(rec, indent=1) + "\n")
    ci = lambda v: f"{v['mean']:+.4f} [{v['interval'][0]:+.4f}, {v['interval'][1]:+.4f}] ({v['higher']} up, {v['lower']} down)"  # noqa: E731
    L = [f"# The evidence models on {ds}, read once", "",
         f"{rec['date']}. Written by [`scripts/evidence_trees_test.py`](scripts/evidence_trees_test.py) `--read-external {ds}`. An external-check dataset, read "
         "after [the test's](evidence_trees_test.md) rule was applied, at the user's request; nothing is chosen on it. The answer's mean reciprocal rank within its "
         "group (its candidates of the answer's class in the shipped tier 1's first 100), the share placed first in brackets.", "",
         "| model | " + " | ".join(f"{k.replace('_', ' ')} ({n})" for k, n in rec["groups"].items()) + " |", "|---|" + "---:|" * len(subsets)]
    for m in rr:
        L.append(f"| {m.replace('_', ' ').replace(' | ', ', ')} | " + " | ".join(f"{rec['readings'][k][m]['mrr']:.4f} ({rec['readings'][k][m]['first']:.3f})" for k in subsets) + " |")
    L += ["", "Paired, curves with context minus linear:", ""] + [f"- {k.replace('_', ' ')}, {pk.split('| ')[1]}: {ci(v)}" for k, by in rec["paired"].items() for pk, v in by.items()]
    (RESULTS / f"evidence_trees_test_{ds}.md").write_text("\n".join(L) + "\n")
    log(f"wrote evidence_trees_test_{ds}.md")


class Groups:
    """Rows of whole groups, group after group: the answer's row per group and the offset."""

    def __init__(self, d: pd.DataFrame):
        code = pd.factorize(d.dataset.to_numpy() + "|" + d.molecule_id.to_numpy())[0]
        self.starts = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        self.lens = np.diff(np.r_[self.starts, len(d)])
        self.ans = np.flatnonzero(d.is_answer.to_numpy())
        if len(self.ans) != len(self.starts):
            raise ValueError("a group without exactly one answer")
        self.y = d.is_answer.to_numpy(np.float64)
        self.off = d.offset.to_numpy(np.float64)
        self.d = d

    def p(self, z: np.ndarray) -> np.ndarray:
        top = np.maximum.reduceat(z, self.starts)
        e = np.exp(z - np.repeat(top, self.lens))
        return e / np.repeat(np.add.reduceat(e, self.starts), self.lens)

    def logloss(self, z: np.ndarray) -> float:
        return float(-np.log(np.maximum(self.p(z)[self.ans], 1e-300)).mean())

    def rr(self, z: np.ndarray) -> np.ndarray:
        """The answer's reciprocal rank within its group; a tie counts against it."""
        place = np.add.reduceat((z >= np.repeat(z[self.ans], self.lens)).astype(np.int64), self.starts)
        return 1.0 / place

    def X(self, names) -> np.ndarray:
        return self.d[list(names)].to_numpy(np.float64)


def part(d: pd.DataFrame, mask_rows: np.ndarray) -> Groups:
    return Groups(d[mask_rows].reset_index(drop=True))


# ---------------------------------------------------------------------------------------------------------- models

def features_of(model: str) -> list[str]:
    return EVIDENCE + (CONTEXT if MODELS[model].get("context") else [])


def train_linear(g: Groups) -> np.ndarray:
    r = FIT.Candidates.maximise(g.X(EVIDENCE), g.off, g.ans, g.starts, g.lens, np.full(len(g.starts), 1.0 / len(g.starts)))
    return r.x


def train_xgb(g: Groups, model: str, rounds: int, val: Groups | None = None):
    """An XGBoost model of E on groups `g` (the softmax objective, the offset as base margin); with `val`, also the
    held-out within-group log-loss after every round."""
    import xgboost as xgb
    names = features_of(model)
    dm = xgb.DMatrix(g.X(names), base_margin=g.off, feature_names=names)
    params = {**XGB, "max_depth": MODELS[model]["max_depth"], "monotone_constraints": {f: 1 for f in EVIDENCE}}
    if MODELS[model]["context"]:
        params["interaction_constraints"] = [[e, *CONTEXT] for e in EVIDENCE]

    def objective(pred, _):
        p = g.p(pred)
        return p - g.y, np.maximum(p * (1.0 - p), 1e-6)

    curve: list[float] = []
    kw = {}
    if val is not None:
        dv = xgb.DMatrix(val.X(names), base_margin=val.off, feature_names=names)

        def metric(pred, dmat):
            curve.append(val.logloss(pred))
            return "group_logloss", curve[-1]
        kw = {"evals": [(dv, "val")], "custom_metric": metric, "verbose_eval": False}
    b = xgb.train(params, dm, rounds, obj=objective, **kw)
    if val is not None and abs(curve[-1] - val.logloss(b.predict(dv, output_margin=True))) > 1e-6:
        raise RuntimeError("the metric's predictions are not the margins with the offset")
    return b, curve


def predict(model: str, fitted, g: Groups) -> np.ndarray:
    if model == "linear":
        return g.X(EVIDENCE) @ fitted + g.off
    import xgboost as xgb
    names = features_of(model)
    return fitted.predict(xgb.DMatrix(g.X(names), base_margin=g.off, feature_names=names), output_margin=True)


def choose_rounds(d: pd.DataFrame, model: str) -> int:
    """The round with the lowest held-out within-group log-loss, pooled over a cross-validation by the folds of `d`."""
    folds = sorted(d.fold.unique())
    total, n = np.zeros(MAX_ROUNDS), 0
    for k in folds:
        val = part(d, (d.fold == k).to_numpy())
        _, curve = train_xgb(part(d, (d.fold != k).to_numpy()), model, MAX_ROUNDS, val)
        total += len(val.starts) * np.asarray(curve)
        n += len(val.starts)
    return int(np.argmin(total / n)) + 1


def fit_model(d: pd.DataFrame, model: str):
    """A model on all of `d`, with its rounds from a cross-validation over d's folds; (fitted, rounds)."""
    g = Groups(d.reset_index(drop=True))
    if model == "linear":
        return train_linear(g), None
    rounds = choose_rounds(d, model)
    return train_xgb(g, model, rounds)[0], rounds


def out_of_fold(d: pd.DataFrame, read: pd.DataFrame, model: str, log) -> tuple[np.ndarray, list]:
    """Each fold of `read` scored by a model fitted on `d` without that fold (rounds nested): the reciprocal rank per
    group of `read`, in its order, and the rounds chosen."""
    rr = np.full(read[["dataset", "molecule_id"]].drop_duplicates().shape[0], np.nan)
    gid = pd.factorize(read.dataset.to_numpy() + "|" + read.molecule_id.to_numpy())[0]
    rounds = []
    for k in sorted(read.fold.unique()):
        fitted, r = fit_model(d[d.fold != k], model)
        rounds.append(r)
        sel = (read.fold == k).to_numpy()
        g = part(read, sel)
        rr[np.unique(gid[sel])] = g.rr(predict(model, fitted, g))
    if np.isnan(rr).any():
        raise RuntimeError("a group without an out-of-fold reading")
    log(f"  {model}: out of fold {rr.mean():.4f} (rounds {rounds})")
    return rr, rounds


def mean_ci(x: np.ndarray) -> dict:
    idx = np.random.default_rng(SEED).integers(0, len(x), (BOOT, len(x)))
    m = x[idx].mean(1)
    return {"mean": round(float(x.mean()), 4), "interval": [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)],
            "higher": int((x > 0).sum()), "lower": int((x < 0).sum())}


# ------------------------------------------------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--spectra-runs", required=True)
    ap.add_argument("--caches", required=True)
    ap.add_argument("--evaluation", default=None)
    ap.add_argument("--reference", default=str(REFERENCE_DIR))
    ap.add_argument("--ranked", default=str(DEV / "evaluation" / "refit" / "shipped"))
    ap.add_argument("--fragments", default=str(DEV / "evaluation" / "fragments" / "shipped"))
    ap.add_argument("--analogues", default=str(DEV / "evaluation" / "analogues" / "shipped"))
    ap.add_argument("--probe", default=str(FIT.ROOT / "build" / "evidence_probe" / "features.parquet"))
    ap.add_argument("--table", default=None)
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--read-external", default=None, choices=FIT.EXTERNAL_DATASETS, help="read this external-check dataset once instead (the docstring)")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"{m} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731
    table = Path(a.table) if a.table else None
    if a.read_external:
        if table is None or not table.exists():
            raise SystemExit("--read-external needs the development table (--table) of the test's run")
        read_external(a, pd.read_parquet(table), a.read_external, log)
        return
    if table is not None and table.exists():
        d = pd.read_parquet(table)
    else:
        d = build_table(a, log)
        if table is not None:
            table.parent.mkdir(parents=True, exist_ok=True)
            d.to_parquet(table)
    pops = {p: d[d.dataset.isin(dss)].reset_index(drop=True) for p, dss in POPULATIONS.items()}
    rec = {"what": "the first test of the ranking stage's evidence model (pipeline/docs/ranking-evidence-model.md, section 9; "
                   "pipeline/results/isomer_rank/scripts/evidence_trees_test.py)",
           "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "evidence": EVIDENCE, "context": CONTEXT, "models": MODELS,
           "xgboost": {**XGB, "max_rounds": MAX_ROUNDS}, "bootstrap": {"resamples": BOOT, "seed": SEED},
           "groups": {p: {"groups": int(x[["dataset", "molecule_id"]].drop_duplicates().shape[0]), "rows": int(len(x)),
                          "by_dataset": {ds: int(x[x.dataset == ds].molecule_id.nunique()) for ds in POPULATIONS[p]}} for p, x in pops.items()},
           "out_of_fold": {}, "rounds": {}, "paired_natural_products": {}, "transfer": {}, "extra": {}}
    log(f"groups: {rec['groups']}")

    # out of fold, per population and model; the references: tier 1 alone (not fitted on these rows)
    rr = {}
    for p, x in pops.items():
        g = Groups(x)
        rr[p] = {"tier1_alone": g.rr(x.score.to_numpy(np.float64))}
        log(f"{p}:")
        for m in MODELS:
            rr[p][m], rec["rounds"].setdefault(p, {})[m] = out_of_fold(x, x, m, log)
        mol = x.drop_duplicates(["dataset", "molecule_id"])
        rec["out_of_fold"][p] = {m: {"mrr": round(float(v.mean()), 4), "first": round(float((v == 1).mean()), 4),
                                     "by_dataset": {ds: round(float(v[(mol.dataset == ds).to_numpy()].mean()), 4) for ds in POPULATIONS[p]}}
                                 for m, v in rr[p].items()}
    np_rr = rr["natural_products"]
    for x_, y_ in (("curves_with_context", "linear"), ("curves", "linear"), ("curves_with_context", "curves"), ("linear", "tier1_alone")):
        rec["paired_natural_products"][f"{x_} - {y_}"] = mean_ci(np_rr[x_] - np_rr[y_])

    # transfer: each population's model on all its folds read on the other
    full = {}
    for p, x in pops.items():
        for m in MODELS:
            full[(p, m)] = fit_model(x, m)
    for m in MODELS:
        losses = {}
        for src in pops:
            for dst in pops:
                if src == dst:
                    continue
                g = Groups(pops[dst])
                other = float(g.rr(predict(m, full[(src, m)][0], g)).mean())
                own = rec["out_of_fold"][dst][m]["mrr"]
                losses[f"{src} -> {dst}"] = {"own_out_of_fold": own, "with_the_other_model": round(other, 4), "loss": round(own - other, 4)}
        rec["transfer"][m] = {"directions": losses, "largest_loss": round(max(v["loss"] for v in losses.values()), 4),
                              "rounds_of_the_full_models": {p: full[(p, m)][1] for p in pops}}
        log(f"transfer {m}: {losses}")

    # the rule
    diff = rec["paired_natural_products"]["curves_with_context - linear"]
    l1, l3 = rec["transfer"]["linear"]["largest_loss"], rec["transfer"]["curves_with_context"]["largest_loss"]
    a_ok = diff["mean"] > 0 and diff["interval"][0] > 0
    b_ok = l3 <= 0.01 if l1 < 0.01 else l3 <= 0.5 * l1
    rec["rule"] = {"a_curves_with_context_beat_linear_on_natural_products": bool(a_ok), "b_transfer_loss_halved": bool(b_ok),
                   "linear_largest_transfer_loss": l1, "curves_with_context_largest_transfer_loss": l3, "trees_go_into_the_stage": bool(a_ok and b_ok)}

    # read, not part of the rule: curves with context trained on both populations, read out of fold on the natural products
    both = d.reset_index(drop=True)
    rr_both, rounds_both = out_of_fold(both, pops["natural_products"], "curves_with_context", log)
    rec["extra"]["both_populations_read_on_natural_products"] = {"mrr": round(float(rr_both.mean()), 4), "rounds": rounds_both,
                                                                 "against_natural_products_alone": mean_ci(rr_both - np_rr["curves_with_context"])}
    # Enveda natural products alone, the set closest to the hidden test: out of fold, and read with models trained elsewhere
    npm = pops["natural_products"].drop_duplicates(["dataset", "molecule_id"])
    env = (npm.dataset == "enveda_natural_products").to_numpy()
    en = d[d.dataset == "enveda_natural_products"].reset_index(drop=True)
    ge = Groups(en)
    elsewhere = {}
    for src in ("public_natural_products", "gnps_timstof_stress"):
        tr = d[d.dataset == src].reset_index(drop=True)
        elsewhere[src] = {m: round(float(ge.rr(predict(m, fit_model(tr, m)[0], ge)).mean()), 4) for m in MODELS}
    rec["extra"]["enveda_natural_products"] = {
        "groups": int(env.sum()), "out_of_fold": {m: round(float(np_rr[m][env].mean()), 4) for m in ["tier1_alone", *MODELS]},
        "curves_with_context - linear, out of fold": mean_ci(np_rr["curves_with_context"][env] - np_rr["linear"][env]),
        "trained_elsewhere": elsewhere}
    log(f"Enveda natural products: {rec['extra']['enveda_natural_products']}")
    # how the analogue curve bends with the closest analogue match: the mean change of E for ana + 0.5, by tertile of best_analogue
    cuts = np.quantile(d.drop_duplicates(["dataset", "molecule_id"]).best_analogue, [1 / 3, 2 / 3])
    bend = {}
    for p, x in pops.items():
        fitted = full[(p, "curves_with_context")][0]
        g0 = Groups(x)
        up = x.assign(ana=x.ana + 0.5)
        delta = predict("curves_with_context", fitted, Groups(up)) - predict("curves_with_context", fitted, g0)
        lin = full[(p, "linear")][0][EVIDENCE.index("ana")] * 0.5
        t = np.digitize(x.best_analogue, cuts)
        bend[p] = {"linear_model": round(float(lin), 4), **{f"best_analogue_{['low', 'middle', 'high'][i]}": round(float(delta[t == i].mean()), 4) for i in range(3)}}
    rec["extra"]["analogue_curve_by_best_analogue"] = {"tertile_cuts": [round(float(c), 4) for c in cuts], "change_of_E_for_ana_plus_half": bend}
    imp = {}
    for p in pops:
        s = full[(p, "curves_with_context")][0].get_score(importance_type="total_gain")
        tot = sum(s.values()) or 1.0
        imp[p] = {k: round(v / tot, 4) for k, v in sorted(s.items(), key=lambda kv: -kv[1])}
    rec["extra"]["total_gain_share_curves_with_context"] = imp
    rec["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "evidence_trees_test.json").write_text(json.dumps(rec, indent=1) + "\n")
    (RESULTS / "evidence_trees_test.md").write_text(markdown(rec))
    log(f"rule: {rec['rule']}")


def markdown(rec: dict) -> str:
    r, o, pr, tr = rec["rule"], rec["out_of_fold"], rec["paired_natural_products"], rec["transfer"]
    ci = lambda v: f"{v['mean']:+.4f} [{v['interval'][0]:+.4f}, {v['interval'][1]:+.4f}] ({v['higher']} up, {v['lower']} down)"  # noqa: E731
    L = ["# The first test of the ranking stage's evidence model", "",
         f"{rec['date']}. Written by [`scripts/evidence_trees_test.py`](scripts/evidence_trees_test.py) from [`evidence_trees_test.json`](evidence_trees_test.json). "
         "The rows, the models and the rule are section 9 of [the design note](../../docs/ranking-evidence-model.md), committed before the run.", "",
         f"**The rule's verdict: the trees {'go into the stage' if r['trees_go_into_the_stage'] else 'do not go into the stage; the linear flat score stays'}.** "
         f"(a) Curves with context beat the weighted sum on the natural products, the interval above zero: **{'yes' if r['a_curves_with_context_beat_linear_on_natural_products'] else 'no'}** "
         f"({ci(pr['curves_with_context - linear'])}). (b) The larger transfer loss at most half the weighted sum's: **{'yes' if r['b_transfer_loss_halved'] else 'no'}** "
         f"({r['curves_with_context_largest_transfer_loss']:.4f} against {r['linear_largest_transfer_loss']:.4f}).", "",
         "## The groups", "", "| population | groups | candidate rows | by dataset |", "|---|---:|---:|---|"]
    for p, v in rec["groups"].items():
        L.append(f"| {NAMES[p]} | {v['groups']:,} | {v['rows']:,} | " + ", ".join(f"{NAMES[k]} {n:,}" for k, n in v["by_dataset"].items()) + " |")
    L += ["", "## Out of fold", "", "The answer's mean reciprocal rank within its group (the share placed first). Tier 1 alone is the shipped tier-1 score, not fitted on these rows.", "",
          "| model | " + " | ".join(NAMES[p] for p in o) + " | " + " | ".join(NAMES[ds] for p in o for ds in POPULATIONS[p]) + " |",
          "|---|" + "---|" * (len(o) + sum(len(POPULATIONS[p]) for p in o))]
    for m in ["tier1_alone", *MODELS]:
        L.append(f"| {m.replace('_', ' ')} | " + " | ".join(f"{o[p][m]['mrr']:.4f} ({o[p][m]['first']:.3f})" for p in o) + " | "
                 + " | ".join(f"{o[p][m]['by_dataset'][ds]:.4f}" for p in o for ds in POPULATIONS[p]) + " |")
    L += ["", "Paired on the natural products, out of fold:", ""] + [f"- {k.replace('_', ' ')}: {ci(v)}" for k, v in pr.items()]
    L += ["", "## Transfer", "", "Each population's model on all its folds, read on the other population; the loss is the other population's out-of-fold reading with its own model minus this one.", "",
          "| model | " + " | ".join(next(iter(tr.values()))["directions"]) + " | largest loss |", "|---|---|---|---:|"]
    for m, v in tr.items():
        L.append(f"| {m.replace('_', ' ')} | " + " | ".join(f"{x['own_out_of_fold']:.4f} → {x['with_the_other_model']:.4f} (loss {x['loss']:+.4f})" for x in v["directions"].values())
                 + f" | {v['largest_loss']:.4f} |")
    e = rec["extra"]
    b = e["both_populations_read_on_natural_products"]
    L += ["", "## Read, not part of the rule", "",
          f"- **Curves with context trained on both populations**, read out of fold on the natural products: {b['mrr']:.4f}; against training on the natural products alone {ci(b['against_natural_products_alone'])}.",
          f"- **The analogue curve against the closest analogue match** (tertile cuts {e['analogue_curve_by_best_analogue']['tertile_cuts']}): the mean change of E when `ana` rises by 0.5.", "",
          "| population | linear model | best analogue low | middle | high |", "|---|---:|---:|---:|---:|"]
    for p, v in e["analogue_curve_by_best_analogue"]["change_of_E_for_ana_plus_half"].items():
        L.append(f"| {NAMES[p]} | {v['linear_model']:+.3f} | {v['best_analogue_low']:+.3f} | {v['best_analogue_middle']:+.3f} | {v['best_analogue_high']:+.3f} |")
    ev = e["enveda_natural_products"]
    L += ["", f"- **Enveda natural products alone** ({ev['groups']} groups), the set closest to the hidden test: out of fold "
          + ", ".join(f"{m.replace('_', ' ')} {v:.4f}" for m, v in ev["out_of_fold"].items())
          + f"; curves with context minus linear {ci(ev['curves_with_context - linear, out of fold'])}. Trained on one dataset and read on Enveda natural products: "
          + "; ".join(f"{NAMES[src]}: " + ", ".join(f"{m.replace('_', ' ')} {v:.4f}" for m, v in by.items()) for src, by in ev["trained_elsewhere"].items()) + "."]
    L += ["", "- **What the curves with context use** (share of the total gain): " + "; ".join(
        f"{NAMES[p]}: " + ", ".join(f"{k} {v:.2f}" for k, v in list(s.items())[:6]) for p, s in e["total_gain_share_curves_with_context"].items()), "",
          f"Rounds chosen: {rec['rounds']}.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
