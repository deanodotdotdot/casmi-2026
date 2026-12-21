"""A spectrum-blind baseline on the isomer stage's candidates (contract candidates/v1): where does the answer land when
each molecule's candidates are ordered by what the index already says about them (the formula's rank, the source flags,
the literature counts) and by nothing read from a spectrum beyond the formula stage's own score? Measured for the design
note pipeline/docs/isomer-reranking.md; nothing here is a stage.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/prior_baseline.py
        [--tier1 build/formula_to_isomer/tier1/formula_to_isomer] [--tier2 build/formula_to_isomer/tier2/formula_to_isomer]

Reads the two tiers' candidates.parquet (no SMILES, no spectrum), the dev answers through
pipeline/formula_to_isomer/recall.py (tier 1 without the held-out slice, filtered as the file is read; a stage output
holding a held-out molecule is refused) and documentation_mix.json beside this script's folder (documentation_mix.py).

Orders (ORDERS). A candidate's place is its row among its molecule's candidates sorted by the order's columns; ties
fall to the formula's rank and then to the competition key, which is the contract's own order and arbitrary:
  index            the formula's rank, then the key: what pipeline/submission.py writes today
  formula_lit      the formula's rank, then pmid_count + patent_count descending
  formula_bio_lit  the formula's rank, then a biological annotation other than the library flag, then the counts
  formula_bio_pmid the same with pmid_count alone (patent_count is PubChemLite's and is zero outside it)
  formula_lib_lit  the formula's rank, then the index's `biological` as stored (the library flag counted), then the
                   counts: what the dev answers' own library flag is worth
  formula_bio      the formula's rank, then the annotation alone: what the counts add is read against it
  flat_bio_lit     the annotation, then the counts, over all the molecule's candidates at once
  flat_bio_pop     the same with pop = log1p pmid_count + log1p patent_count, the legacy pipeline's documentation prior
  flat_bio         the annotation alone, over all the candidates at once
  flat_lit         the counts alone, over all the candidates at once
  fitted           one linear score over all the candidates, w . (formula_llr, annotation, log1p pmid_count,
                   log1p patent_count), its four weights fitted by conditional logistic regression (a softmax over a
                   molecule's candidates) on the OTHER tier's molecules whose answer is among their candidates
  class_prior_qNN  the score the design note recommends without its spectral term: log(share of the candidate's class
                   / the molecule's candidates of that class) + lambda * pop + a * formula_llr. The classes are
                   annotated and PubChem-only (no annotation); the PubChem-only class's share q is assumed, not fitted
                   (NN = 15, 30, 50 %), and (a, lambda) are fitted on the other tier as `fitted` is, each molecule
                   weighted so that its tier's answers have the PubMed strata of COCONUT's structures without a library
                   spectrum (documentation_mix.json, coconut_no_library)
`annotation` never reads `in_library`: every dev answer is a library molecule, a test molecule without a public
spectrum is not. The GNPS uploads in no database enter no fit; they are in the index only through the library that
measured them.

Writes, under pipeline/results/isomer_rank/:
  prior_baseline_t{1,2}.csv   one row per molecule: its set, whether the answer is among the candidates, the answer's
                              formula rank, flags and counts, its place under each order, its place within its formula,
                              and how many of its candidates are annotated and how many carry the library flag
  prior_baseline.json         by set and order: hit@1, hit@5, hit@25 and MRR@25 over every molecule of the set (an
                              answer that is not among the candidates is a miss) with a bootstrap interval of the MRR;
                              the same by the answer's pmid_count stratum, and re-weighted to the documentation mix of
                              each population of documentation_mix.json; what a perfect order within the formula could
                              reach under a strict formula order and under an interleaved one; how many of the first 25
                              places each order gives the first formula; the fitted weights
  prior_baseline.md           the tables
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from pipeline.formula_to_isomer import BUILD, ROOT  # noqa: E402
from pipeline.formula_to_isomer.index import FLAGS  # noqa: E402
from pipeline.formula_to_isomer.recall import answers, held_out, set_of  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1]
OTHER_FLAGS = [f for f in FLAGS if f != "in_library"]
KS = (1, 5, 25)
CUT = 25
STRATA = ("0", "1-9", "10-99", "100+")  # the answer's pmid_count; documentation_mix.py's strata
FEATURES = ("formula_llr", "annotation", "log1p_pmid_count", "log1p_patent_count")
PRIOR_FEATURES = ("formula_llr", "pop")  # the class-prior score's fitted terms; its class term is an offset
SHARES = (0.15, 0.30, 0.50)  # q: the share of answers assumed to be PubChem-only (no annotation)
Q = 0.30  # the share read in the headline tables
FIT_MIX = "coconut_no_library"  # the documentation mix the class-prior score's fit is weighted to
ORDERS = ("index", "formula_lit", "formula_bio_lit", "formula_bio_pmid", "formula_lib_lit", "formula_bio", "flat_bio_lit", "flat_bio_pop", "flat_bio", "flat_lit",
          "fitted", *[f"class_prior_q{round(100 * q)}" for q in SHARES])
RECOMMENDED = f"class_prior_q{round(100 * Q)}"
HEADLINE = ("index", "formula_bio_lit", "flat_bio_lit", "fitted", RECOMMENDED)
SETS = {"tier1_test_like": "**tier 1, test-like**", "tier1_gnps_A": "tier 1, GNPS uploads in COCONUT or a biological source",
        "tier1_gnps_B": "tier 1, GNPS uploads in PubChem only", "tier1_gnps_in_no_database": "tier 1, GNPS uploads in no database",
        "tier1_all": "**tier 1, all**", "tier2_all": "**tier 2, all**"}
BOOTSTRAP = 2000
L2 = 1e-4


class Tier:
    """A tier's candidates as arrays in the contract's order, its molecules and where each answer is."""

    def __init__(self, tier: int, stage: Path):
        self.tier, self.stage = tier, Path(stage)
        self.record = json.loads((self.stage / "record.json").read_text())
        cols = ["molecule_id", "formula_rank", "formula_llr", "key", "biological", "pmid_count", "patent_count", *FLAGS]
        t = pq.read_table(self.stage / "candidates.parquet", columns=cols)
        enc = pc.dictionary_encode(t.column("molecule_id")).combine_chunks()
        self.mol = enc.indices.to_numpy().astype(np.int64)
        self.names = enc.dictionary.to_pylist()
        if tier == 1 and set(held_out()) & set(self.names):
            raise RuntimeError("the stage output holds held-out molecules; run the chain with --exclude")
        self.n = t.num_rows
        self.starts = np.flatnonzero(np.r_[True, self.mol[1:] != self.mol[:-1]])
        if len(self.starts) != len(self.names):
            raise RuntimeError("candidates.parquet is not in molecule order")
        self.sizes = np.diff(np.r_[self.starts, self.n])
        self.formula_rank = t.column("formula_rank").to_numpy().astype(np.int64)
        self.llr = t.column("formula_llr").to_numpy()
        self.pmid = t.column("pmid_count").to_numpy().astype(np.int64)
        self.patent = t.column("patent_count").to_numpy().astype(np.int64)
        self.stored = t.column("biological").to_numpy(zero_copy_only=False)
        self.annotation = np.zeros(self.n, bool)
        for f in OTHER_FLAGS:
            self.annotation |= t.column(f).to_numpy(zero_copy_only=False)
        self.coconut = t.column("in_coconut").to_numpy(zero_copy_only=False)
        self.library = t.column("in_library").to_numpy(zero_copy_only=False)
        self.row = np.arange(self.n)
        group = np.r_[True, (self.mol[1:] != self.mol[:-1]) | (self.formula_rank[1:] != self.formula_rank[:-1])]
        self.group_start = np.flatnonzero(group)[np.cumsum(group) - 1]  # per row: the first row of its formula
        self.group_size = np.diff(np.r_[np.flatnonzero(group), self.n])[np.cumsum(group) - 1]

        a = answers(tier)
        a["set"] = [set_of(tier, s, w) for s, w in zip(a.slice, a.would_be)]
        missing = set(a.molecule_id) - set(pq.read_table(self.stage / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
        if missing:
            raise RuntimeError(f"{len(missing)} molecules of tier {tier} are not in the stage's output")
        keys = pa.table({"molecule_id": t.column("molecule_id").cast(pa.string()), "key": t.column("key").cast(pa.string()), "row": pa.array(self.row)})
        ans = pa.table({"molecule_id": pa.array(a.molecule_id, pa.string()), "key": pa.array(a.molecule_key, pa.string())})
        hits = keys.join(ans, keys=["molecule_id", "key"], join_type="inner").to_pandas()
        if hits.molecule_id.duplicated().any():
            raise RuntimeError("an answer's key is among a molecule's candidates twice")
        a["answer_row"] = a.molecule_id.map(hits.set_index("molecule_id").row).fillna(-1).astype(np.int64)
        self.answers = a.reset_index(drop=True)

    def place(self, *keys) -> np.ndarray:
        """Each row's place (1 = first) among its molecule's rows sorted by `keys` ascending, then the formula's rank,
        then the contract's order."""
        order = np.lexsort((self.row, self.formula_rank, *reversed(keys), self.mol))
        pos = np.empty(self.n, np.int64)
        pos[order] = self.row
        return pos - self.starts[self.mol] + 1

    def place_in_formula(self, *keys) -> np.ndarray:
        order = np.lexsort((self.row, *reversed(keys), self.formula_rank, self.mol))
        pos = np.empty(self.n, np.int64)
        pos[order] = self.row
        return pos - self.group_start + 1

    def columns(self, names) -> np.ndarray:
        col = {"formula_llr": lambda: self.llr, "annotation": lambda: self.annotation.astype(np.float64), "log1p_pmid_count": lambda: np.log1p(self.pmid),
               "log1p_patent_count": lambda: np.log1p(self.patent), "pop": lambda: np.log1p(self.pmid) + np.log1p(self.patent)}
        return np.column_stack([col[n]() for n in names])

    def class_prior(self, q: float) -> np.ndarray:
        """Per candidate, log(share of its class / the molecule's candidates of that class): the annotated class has
        the share 1 - q and the PubChem-only class q, each shared equally among the molecule's candidates of the class."""
        n_ann = np.add.reduceat(self.annotation.astype(np.int64), self.starts)[self.mol]
        n_pub = self.sizes[self.mol] - n_ann
        return np.where(self.annotation, np.log(1 - q) - np.log(np.maximum(n_ann, 1)), np.log(q) - np.log(np.maximum(n_pub, 1)))


def fit(t: Tier, sets: tuple[str, ...], names=FEATURES, offset: np.ndarray | None = None, mix: dict | None = None) -> dict:
    """The weights of the linear score (plus a fixed per-candidate `offset`) that maximise the log-probability of the
    answer under a softmax over each molecule's candidates, on the molecules of `sets` whose answer is among their
    candidates. With `mix` (a share per stratum of STRATA) each molecule is weighted so that the answers' PubMed strata
    have those shares."""
    a = t.answers[(t.answers.answer_row >= 0) & t.answers.set.isin(sets)].sort_values("answer_row")
    rows = a.answer_row.to_numpy()
    use_mol = np.zeros(len(t.names), bool)
    use_mol[t.mol[rows]] = True
    use = use_mol[t.mol]
    X = t.columns(names)[use]
    off = np.zeros(len(X)) if offset is None else offset[use]
    ans = (np.cumsum(use) - 1)[rows]
    mol = t.mol[use]
    seg = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]])
    lens = np.diff(np.r_[seg, len(mol)])
    m = len(seg)
    weight = np.ones(m)
    if mix is not None:
        stratum = stratum_of(pd.Series(t.pmid[rows])).to_numpy()
        have = {k: float((stratum == k).mean()) for k in STRATA}
        weight = np.array([mix[k] / have[k] for k in stratum])
    weight = weight / weight.sum()
    row_weight = np.repeat(weight, lens)
    target = (X[ans] * weight[:, None]).sum(0)

    def loss(w):
        z = X @ w + off
        top = np.maximum.reduceat(z, seg)
        e = np.exp(z - np.repeat(top, lens))
        total = np.add.reduceat(e, seg)
        ll = (weight * (z[ans] - top - np.log(total))).sum()
        grad = target - X.T @ (row_weight * e / np.repeat(total, lens))
        return -ll + L2 * (w @ w), -grad + 2 * L2 * w

    r = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    return {"fitted_on": {"tier": t.tier, "sets": list(sets), "molecules": int(m), "candidates": int(len(mol)),
                          "weighted_to": None if mix is None else {k: mix[k] for k in STRATA}},
            "weights": {f: round(float(w), 4) for f, w in zip(names, r.x)}, "mean_log_probability_of_the_answer": round(-float(r.fun), 4),
            "l2": L2, "converged": bool(r.success)}


def places(t: Tier, weights: dict, prior_weights: dict) -> dict:
    lit = -(t.pmid + t.patent)
    pop = -(np.log1p(t.pmid) + np.log1p(t.patent))
    w = np.array([weights[f] for f in FEATURES])
    out = {"index": t.place(t.formula_rank),
           "formula_lit": t.place(t.formula_rank, lit),
           "formula_bio_lit": t.place(t.formula_rank, ~t.annotation, lit),
           "formula_bio_pmid": t.place(t.formula_rank, ~t.annotation, -t.pmid),
           "formula_lib_lit": t.place(t.formula_rank, ~t.stored, lit),
           "formula_bio": t.place(t.formula_rank, ~t.annotation),
           "flat_bio_lit": t.place(~t.annotation, lit),
           "flat_bio_pop": t.place(~t.annotation, pop),
           "flat_bio": t.place(~t.annotation),
           "flat_lit": t.place(lit),
           "fitted": t.place(-(t.columns(FEATURES) @ w))}
    for q, f in prior_weights.items():
        out[f"class_prior_q{round(100 * q)}"] = t.place(-(t.class_prior(q) + t.columns(PRIOR_FEATURES) @ np.array([f["weights"][n] for n in PRIOR_FEATURES])))
    return out


def slots(t: Tier, p: dict) -> dict:
    """Per order, over the molecules with at least 25 candidates: how many of the first 25 places go to the first
    formula's candidates (mean and median), and how many formulas the 25 come from (mean)."""
    full = (t.sizes >= CUT)[t.mol]
    out = {}
    for name, place in p.items():
        top = full & (place <= CUT)
        first = np.bincount(t.mol[top], weights=(t.formula_rank[top] == 1), minlength=len(t.names))[t.sizes >= CUT]
        pairs = np.unique(np.column_stack([t.mol[top], t.formula_rank[top]]), axis=0)
        formulas = np.bincount(pairs[:, 0], minlength=len(t.names))[t.sizes >= CUT]
        out[name] = {"molecules": int((t.sizes >= CUT).sum()), "from_the_first_formula_mean": round(float(first.mean()), 2), "from_the_first_formula_median": float(np.median(first)),
                     "formulas_in_the_25_mean": round(float(formulas.mean()), 2)}
    return out


def per_molecule(t: Tier, p: dict) -> pd.DataFrame:
    a = t.answers
    r = a.answer_row.to_numpy()
    found = r >= 0
    rr = np.where(found, r, 0)
    d = pd.DataFrame({"molecule_id": a.molecule_id, "set": a.set, "slice": a.slice, "would_be": a.would_be, "exact_mass": a.exact_mass, "found": found})

    def at(x, fill=np.nan):
        return np.where(found, x[rr], fill)

    d["answer_formula_rank"] = at(t.formula_rank)
    d["n_candidates"] = pd.Series(t.sizes, index=t.names).reindex(a.molecule_id).fillna(0).astype(int).to_numpy()
    first = pd.Series(t.group_size[t.starts], index=t.names)  # the first formula's candidates
    d["n_first_formula"] = first.reindex(a.molecule_id).fillna(0).astype(int).to_numpy()
    for name, flag in (("n_annotated", t.annotation), ("n_library", t.library)):  # the molecule's candidates with the flag
        d[name] = pd.Series(np.add.reduceat(flag.astype(np.int64), t.starts), index=t.names).reindex(a.molecule_id).fillna(0).astype(int).to_numpy()
    d["n_before_answer_formula"] = at(t.group_start - t.starts[t.mol])  # candidates under the formulas ranked above the answer's
    d["n_answer_formula"] = at(t.group_size)
    d["answer_pmid_count"], d["answer_patent_count"] = at(t.pmid), at(t.patent)
    d["answer_annotation"], d["answer_in_coconut"] = at(t.annotation.astype(float)), at(t.coconut.astype(float))
    for name, x in p.items():
        d[f"place_{name}"] = at(x)
    lit = -(t.pmid + t.patent)
    d["place_in_formula_bio_lit"] = at(t.place_in_formula(~t.annotation, lit))
    d["place_oracle_formula_first"] = d.n_before_answer_formula + 1  # first within its formula, the formulas in strict order
    d["place_oracle_interleaved"] = d.answer_formula_rank            # first within its formula, one candidate per formula in turn
    return d


def stratum_of(pmid: pd.Series) -> pd.Series:
    return pd.cut(pmid, [-1, 0, 9, 99, np.inf], labels=list(STRATA)).astype(object)


def metrics(place: np.ndarray) -> dict:
    """hit@k and MRR@25 over every molecule given (NaN: the answer is not among the candidates, a miss)."""
    place = np.asarray(place, float)
    rr = np.where(place <= CUT, 1.0 / np.where(place > 0, place, 1), 0.0)
    rr[np.isnan(place)] = 0.0
    out = {f"hit@{k}": round(float(np.mean(place <= k)), 4) for k in KS}
    out[f"mrr@{CUT}"] = round(float(rr.mean()), 4)
    return out


def interval(place: np.ndarray, rng) -> list[float]:
    place = np.asarray(place, float)
    rr = np.where(place <= CUT, 1.0 / np.where(place > 0, place, 1), 0.0)
    rr[np.isnan(place)] = 0.0
    means = rr[rng.integers(0, len(rr), (BOOTSTRAP, len(rr)))].mean(1)
    return [round(float(x), 4) for x in np.quantile(means, [0.025, 0.975])]


def paired(a: np.ndarray, b: np.ndarray, rng) -> dict:
    """MRR@25 of order a minus order b on the same molecules, with a paired bootstrap interval."""
    def rr(place):
        place = np.asarray(place, float)
        x = np.where(place <= CUT, 1.0 / np.where(place > 0, place, 1), 0.0)
        x[np.isnan(place)] = 0.0
        return x
    diff = rr(a) - rr(b)
    means = diff[rng.integers(0, len(diff), (BOOTSTRAP, len(diff)))].mean(1)
    return {"delta": round(float(diff.mean()), 4), "interval": [round(float(x), 4) for x in np.quantile(means, [0.025, 0.975])]}


def sets_of(d: pd.DataFrame, tier: int) -> dict:
    if tier == 2:
        return {"tier2_all": d}
    gnps = d[d.set == "tier1_gnps_in_a_database"]
    return {"tier1_test_like": d[d.set == "tier1_test_like"], "tier1_gnps_A": gnps[gnps.would_be == "A"], "tier1_gnps_B": gnps[gnps.would_be == "B"],
            "tier1_gnps_in_no_database": d[d.set == "tier1_gnps_in_no_database"], "tier1_all": d}


def read_set(g: pd.DataFrame, mix: dict, rng) -> dict:
    out = {"molecules": int(len(g)), "answer_among_candidates": int(g.found.sum()),
           "candidates_per_molecule": {"mean": round(float(g.n_candidates.mean()), 1), "median": float(g.n_candidates.median()), "p90": float(g.n_candidates.quantile(.9)),
                                       "molecules_with_fewer_than_25": int((g.n_candidates < CUT).sum()), "molecules_with_none": int((g.n_candidates == 0).sum()),
                                       "annotated": {"median": float(g.n_annotated.median()), "p90": float(g.n_annotated.quantile(.9)), "share_of_all": round(float(g.n_annotated.sum() / max(g.n_candidates.sum(), 1)), 4)},
                                       "with_the_library_flag": {"median": float(g.n_library.median()), "p90": float(g.n_library.quantile(.9)), "max": int(g.n_library.max())}},
           "answer_formula_rank": {k: int(v) for k, v in pd.cut(g.answer_formula_rank, [0, 1, 2, 3, 5, 10, 20], labels=["1", "2", "3", "4-5", "6-10", "11-20"]).value_counts().sort_index().items()},
           "first_formula_candidates": {"median": float(g.n_first_formula.median()), "p10": float(g.n_first_formula.quantile(.1)), "share_below_25": round(float((g.n_first_formula < CUT).mean()), 4)},
           "orders": {}, "oracles": {}, "by_answer_pmid_stratum": {}, "reweighted": {}, "paired": {}}
    f = g[g.found]
    out["answer_given_found"] = {"annotation_share": round(float(f.answer_annotation.mean()), 4) if len(f) else None,
                                 "in_coconut_share": round(float(f.answer_in_coconut.mean()), 4) if len(f) else None,
                                 "pmid_count_median": float(f.answer_pmid_count.median()) if len(f) else None,
                                 "place_in_formula_bio_lit": {"median": float(f.place_in_formula_bio_lit.median()) if len(f) else None,
                                                              **{f"within_{k}": round(float((f.place_in_formula_bio_lit <= k).mean()), 4) if len(f) else None for k in KS}},
                                 "rivals_in_its_formula_median": float((f.n_answer_formula - 1).median()) if len(f) else None}
    for name in ORDERS:
        out["orders"][name] = {**metrics(g[f"place_{name}"]), "mrr_interval": interval(g[f"place_{name}"], rng)}
    for name in ("oracle_formula_first", "oracle_interleaved"):
        out["oracles"][name] = metrics(g[f"place_{name}"])
    out["paired"] = {f"{RECOMMENDED}_minus_formula_bio_lit": paired(g[f"place_{RECOMMENDED}"], g.place_formula_bio_lit, rng),
                     f"{RECOMMENDED}_minus_fitted": paired(g[f"place_{RECOMMENDED}"], g.place_fitted, rng),
                     "formula_bio_lit_minus_formula_bio": paired(g.place_formula_bio_lit, g.place_formula_bio, rng),
                     "fitted_minus_formula_bio_lit": paired(g.place_fitted, g.place_formula_bio_lit, rng),
                     "flat_bio_lit_minus_formula_bio_lit": paired(g.place_flat_bio_lit, g.place_formula_bio_lit, rng),
                     "formula_bio_lit_minus_index": paired(g.place_formula_bio_lit, g.place_index, rng),
                     "formula_lib_lit_minus_formula_bio_lit": paired(g.place_formula_lib_lit, g.place_formula_bio_lit, rng)}
    s = stratum_of(f.answer_pmid_count)
    found_share = len(f) / len(g) if len(g) else 0.0
    for k in STRATA:
        h = f[s == k]
        out["by_answer_pmid_stratum"][k] = {"molecules": int(len(h)), "share_of_found": round(len(h) / len(f), 4) if len(f) else None,
                                            **{name: metrics(h[f"place_{name}"]) if len(h) else None for name in HEADLINE}}
    for pop, p in mix.items():
        shares = p["share_by_pmid_stratum"]
        need = [k for k in STRATA if shares[k] > 0.005 and out["by_answer_pmid_stratum"][k]["molecules"] == 0]
        if need or not len(f):
            out["reweighted"][pop] = {"not_estimable": f"no molecule in stratum {need}"}
            continue
        w = np.array([shares[k] for k in STRATA])
        n = np.array([out["by_answer_pmid_stratum"][k]["molecules"] for k in STRATA])
        r = {"effective_molecules": round(float((w[n > 0] ** 2 / n[n > 0]).sum() ** -1 * w[n > 0].sum() ** 2), 1), "smallest_weighted_stratum": int(n[w > 0.005].min())}
        for name in HEADLINE:
            r[name] = {m: round(found_share * float(sum(shares[k] * out["by_answer_pmid_stratum"][k][name][m] for k in STRATA if n[STRATA.index(k)] > 0) / w[n > 0].sum()), 4)
                       for m in (*[f"hit@{k}" for k in KS], f"mrr@{CUT}")}
        out["reweighted"][pop] = r
    return out


def table(rows: list[list], head: list[str]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|", *["| " + " | ".join(str(c) for c in r) + " |" for r in rows]])


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f} %"


def render(rec: dict) -> str:
    sets = rec["sets"]
    lines = ["# A spectrum-blind baseline on the isomer stage's candidates", "",
             "Written by `scripts/prior_baseline.py` from `prior_baseline.json`. Each molecule's candidates (`candidates/v1`, the first 20",
             "formulas with a known structure) are ordered by what the index says about them and by nothing read from a spectrum beyond the",
             "formula stage's own score. The denominator is every molecule of the set; an answer that is not among the candidates is a miss.",
             "Tier 1 is read without its held-out slice. No order reads the library flag except `formula_lib_lit`.", ""]
    for name in ORDERS:
        lines += [f"## Order `{name}`", "", table([[SETS[s], f"{v['molecules']:,}", pct(v["answer_among_candidates"] / v["molecules"]), *[pct(v["orders"][name][f"hit@{k}"]) for k in KS],
                                                    f"{v['orders'][name]['mrr@25']:.3f}", "{:.3f} to {:.3f}".format(*v["orders"][name]["mrr_interval"])] for s, v in sets.items()],
                                                  ["set", "molecules", "answer among the candidates", "hit@1", "hit@5", "hit@25", "MRR@25", "95 % interval"]), ""]
    lines += ["## What a perfect order within the formula could reach", "",
              "`formula first`: the answer first within its formula, the formulas in strict order. `interleaved`: one candidate per formula in turn.", "",
              table([[SETS[s], *[f"{v['answer_formula_rank'].get(k, 0):,}" for k in ("1", "2", "3", "4-5", "6-10", "11-20")], f"{v['oracles']['oracle_formula_first']['mrr@25']:.3f}",
                      f"{v['oracles']['oracle_interleaved']['mrr@25']:.3f}", f"{v['first_formula_candidates']['median']:,.0f}", pct(v["first_formula_candidates"]["share_below_25"])] for s, v in sets.items()],
                    ["set", "answer's formula ranked 1", "2", "3", "4-5", "6-10", "11-20", "MRR@25, formula first", "MRR@25, interleaved", "first formula's candidates (median)", "fewer than 25"]), "",
              "## By the answer's PubMed count (molecules whose answer is among the candidates)", ""]
    for s, v in sets.items():
        rows = [[k, f"{b['molecules']:,}", *[f"{b[o]['mrr@25']:.3f}" if b[o] else "–" for o in HEADLINE], *[pct(b[o]["hit@25"]) if b[o] else "–" for o in HEADLINE]] for k, b in v["by_answer_pmid_stratum"].items()]
        lines += [f"### {SETS[s]}", "", table(rows, ["PubMed records of the answer", "molecules", *[f"MRR@25 `{o}`" for o in HEADLINE], *[f"hit@25 `{o}`" for o in HEADLINE]]), ""]
    lines += ["## Re-weighted to a population's documentation mix", "",
              "Each set's molecules re-weighted so that the answers' PubMed strata have the shares of a population of the index",
              f"(`documentation_mix.json`); the share of answers among the candidates is kept. MRR@25, `formula_bio_lit` / `fitted` / `{RECOMMENDED}`.", ""]
    pops = list(rec["documentation_mix"])
    rows = []
    for s, v in sets.items():
        row = [SETS[s], f"{v['orders']['formula_bio_lit']['mrr@25']:.3f} / {v['orders']['fitted']['mrr@25']:.3f} / {v['orders'][RECOMMENDED]['mrr@25']:.3f}"]
        for p in pops:
            r = v["reweighted"][p]
            row.append("not estimable" if "not_estimable" in r else f"{r['formula_bio_lit']['mrr@25']:.3f} / {r['fitted']['mrr@25']:.3f} / {r[RECOMMENDED]['mrr@25']:.3f} (n_eff {r['effective_molecules']:.0f})")
        rows.append(row)
    lines += [table(rows, ["set", "as measured", *pops]), "",
              "## How the first 25 places are shared between the formulas", "",
              "Molecules with at least 25 candidates: the places of the first 25 that go to the first formula's candidates, and the formulas the 25 come from.", "",
              table([[f"tier {k[-1]}", o, f"{v[o]['molecules']:,}", f"{v[o]['from_the_first_formula_mean']:.1f}", f"{v[o]['from_the_first_formula_median']:.0f}", f"{v[o]['formulas_in_the_25_mean']:.1f}"]
                     for k, v in rec["slots"].items() for o in HEADLINE if o != "index"],
                    ["tier", "order", "molecules", "from the first formula (mean)", "(median)", "formulas in the 25 (mean)"]), "",
              "## The fitted weights", "",
              "`fitted`: four free weights, each molecule counted once.", "",
              table([[f"tier {k[-1]}'s reading", f"tier {w['fitted_on']['tier']} ({w['fitted_on']['molecules']:,} molecules)", *[f"{w['weights'][f]:.3f}" for f in FEATURES]] for k, w in rec["fitted"].items()],
                    ["used for", "fitted on", *FEATURES]), "",
              f"`class_prior_qNN`: the class term fixed by the assumed share q, two weights fitted with the molecules weighted to `{FIT_MIX}`'s PubMed strata.", "",
              table([[f"tier {k[-1]}'s reading", f"{float(q):.2f}", f"tier {w['fitted_on']['tier']} ({w['fitted_on']['molecules']:,} molecules)", *[f"{w['weights'][f]:.3f}" for f in PRIOR_FEATURES]]
                     for k, byq in rec["fitted_class_prior"].items() for q, w in byq.items()],
                    ["used for", "q", "fitted on", *PRIOR_FEATURES]), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier1", default=str(BUILD / "tier1" / "formula_to_isomer"))
    ap.add_argument("--tier2", default=str(BUILD / "tier2" / "formula_to_isomer"))
    a = ap.parse_args()
    t0 = time.time()
    mix = json.loads((RESULTS / "documentation_mix.json").read_text())["populations"]
    mix = {k: v for k, v in mix.items() if k != "library"}
    tiers = {1: Tier(1, Path(a.tier1)), 2: Tier(2, Path(a.tier2))}
    print(f"read {tiers[1].n:,} and {tiers[2].n:,} candidates ({time.time() - t0:.0f} s)", flush=True)
    other = {1: (tiers[2], ("tier2",)), 2: (tiers[1], ("tier1_test_like", "tier1_gnps_in_a_database"))}  # each tier is read with the other's weights
    fits = {k: fit(t, s) for k, (t, s) in other.items()}
    strata_mix = mix[FIT_MIX]["share_by_pmid_stratum"]
    prior_fits = {k: {q: fit(t, s, PRIOR_FEATURES, t.class_prior(q), strata_mix) for q in SHARES} for k, (t, s) in other.items()}
    print(f"fitted ({time.time() - t0:.0f} s): {fits}\n{prior_fits}", flush=True)
    rng = np.random.default_rng(0)
    record = {"contract": "candidates/v1", "cut": CUT, "orders": list(ORDERS), "features": list(FEATURES), "annotation": OTHER_FLAGS,
              "stages": {f"tier{k}": {"path": str(t.stage), "git_commit": t.record.get("git_commit"), "top": t.record["config"]["top"], "index": t.record["index"]} for k, t in tiers.items()},
              "held_out_excluded": True, "documentation_mix": mix, "fitted": {f"tier{k}": v for k, v in fits.items()},
              "fitted_class_prior": {f"tier{k}": {str(q): f for q, f in v.items()} for k, v in prior_fits.items()}, "assumed_share_read": Q, "slots": {}, "sets": {}}
    for k, t in tiers.items():
        p = places(t, fits[k]["weights"], prior_fits[k])
        record["slots"][f"tier{k}"] = slots(t, p)
        d = per_molecule(t, p)
        d.to_csv(RESULTS / f"prior_baseline_t{k}.csv", index=False)
        for name, g in sets_of(d, k).items():
            record["sets"][name] = read_set(g, mix, rng)
    record["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--abbrev=40"], capture_output=True, text=True).stdout.strip()
    record["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "prior_baseline.json").write_text(json.dumps(record, indent=1) + "\n")
    (RESULTS / "prior_baseline.md").write_text(render(record))
    for s, v in record["sets"].items():
        print(f"{s:28s} {v['molecules']:5,}: " + "; ".join(f"{o} {v['orders'][o]['mrr@25']:.3f}" for o in ORDERS))
    print(f"{record['seconds']} s")


if __name__ == "__main__":
    main()
