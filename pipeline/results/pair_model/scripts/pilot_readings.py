"""The pair model pilot's readings and the verdict of its rule, as pipeline/docs/pair-model.md, section 6 ("The
pilot"), defines them, made exact here before any model exists, so that nothing about the readings can be chosen
after the result is seen.

  .venv/bin/python -I pipeline/results/pair_model/scripts/pilot_readings.py --pair PAIR.parquet --twin TWIN.parquet \
      [--pair-record RUN/record.json] [--twin-record RUN/record.json]
  .venv/bin/python -I pipeline/results/pair_model/scripts/pilot_readings.py --stand-in glacier_mh   # the checks: no model
  .venv/bin/python -I pipeline/results/pair_model/scripts/pilot_readings.py --stand-in glacier
  .venv/bin/python -I pipeline/results/pair_model/scripts/pilot_readings.py --stand-in random

**Inputs.** The score files that pipeline/pair_model/score.py writes for the reading table (one row per molecule,
[M+H]+ spectrum and candidate with a simulation; the file must hold every such pair of the table, or the script
stops), the reading table (pipeline/pair_model/table.py's read/: which molecules, their populations, their answer and
its formula, GLACIER's cosine over the [M+H]+ spectra, what the training saw), the training table's molecules (the
formulas of the training answers), and the saved shortlists (the captures: every candidate's place, terms and scores).

**The number of a candidate** (section 3.4) is the mean of its sequences' numbers over the molecule's [M+H]+ spectra.
A shortlisted candidate without a number (no simulation) gets its shortlist's median. An order is by a value, the
higher first; ties keep the saved order (`rank`). MRR@25 is the mean over molecules of 1 / the answer's place (the
best-placed accepted answer), 0 beyond place 25. A difference is paired by molecule. **Its interval** is the 2.5 % and
97.5 % quantiles of the statistic over 2,000 bootstrap draws (seed 0, a fresh generator per interval) of **clusters**:
a cluster is one answer (its 14-character key), since the same answer is the answer of several molecules (the same
structure in two datasets, or measured twice); the statistic stays the mean over the drawn clusters' molecules.

**The two cosines of GLACIER.** `glacier_mh` (the reading table) is GLACIER's cosine over the [M+H]+ spectra only, the
spectra the pair model reads, computed by the stage's own functions from the same simulations; `raw_glacier` (the
capture) is the stage's term, which pools every spectrum of GLACIER's adduct family, negative ones included. Reading 1
and every within-formula use of GLACIER's cosine (readings 3 and 4, the cut lists) take `glacier_mh`; reading 1 against
`raw_glacier` is given beside it for information. Reading 2 swaps the saved term itself (`simulated` = c ×
`raw_glacier`). A molecule with no comparable [M+H]+ spectrum (3 of Public natural products) has no `glacier_mh`: all
its candidates take 0, so that the saved order decides there.

**The populations** (never seen: the usable development molecules, folds 0 to 4, that the ranker never saw):
**the natural products** (Enveda natural products, TIMS Bench plant standards and Public natural products, 662) and
**GNPS timsTOF stress** (1,923). The memory sample (training molecules: 250 of Public natural products and 250 of
GNPS timsTOF stress) is read for reading 3 only. The external check is not read.

**The readings.**

1. *The comparison itself*: each shortlist's candidates of the answer's formula, ordered by `pair` and ordered by
   `glacier_mh`: the difference of MRR@25 (pair minus GLACIER).
2. *In today's score*: the saved score (the sum of its terms, as drop_terms.py sums them) with `w × pair` in place of
   GLACIER's term (`simulated`) and nothing else changed, against the saved score: the difference of MRR@25 among the
   shortlisted candidates. w is **matched**: the mean over the read molecules of the standard deviation of GLACIER's
   term over the shortlist's first 25 candidates (the saved order), divided by the same mean for `pair`. It reads no
   answer. One w for both populations (the never-seen molecules of both).
3. *Memory*: reading 1's measure on the memory sample beside the never-seen molecules, by dataset; and how far `pair`
   follows the ranker's cosine within a shortlist beside how far `glacier_mh` follows it: the mean over molecules of
   the Spearman correlation with the ranker's cosine (`raw_cosine`, the stage's term: the mean of three checkpoints;
   sim67's own cosine beside it) over the candidates of the answer's formula.
4. *The twin*: its MRR@25 within the answer's formula against a random order's (the exact expectation of 1/place under
   a random order of n candidates, the sum over k <= min(n, 25) of 1/k, over n), paired by molecule; the same over the
   whole shortlist, for information only and **not a candidate-alone measure** (the twin reads the query's precursor
   row, so the mass error can decide between formulas); its mean number for the annotated rivals minus that for the
   other rivals of the answer's formula, per molecule (the molecules that have both kinds); and the pair model's margin
   over the twin (pair minus twin within the answer's formula).
5. *For information*: the cascade's order, `prior + w' × pair + fragment + analogue` (the formula's term and the
   ranker's cosine out, GLACIER's term replaced; the fragment, loss and analogue terms stay, as section 1 says they do
   until their stage), with w' matched to the ranker's cosine and GLACIER's terms together (`spectral + simulated`),
   against the full saved score; the order by `pair` alone against the full saved score; readings 1 and 2 on the
   molecules that GLACIER never saw (`in_massspecgym_any_split` false, as the branch exp-sim-embedding marks them);
   readings 1 and 2 on the molecules whose answer's formula no training molecule's answer has.

**What the training saw** (for information, never in the verdict): a candidate is *drawn in training* when it was a
rival that a training molecule could draw, and a *training answer* when it is a training molecule's answer (the
reading table's flags, by the exclusions' identity). (a) Reading 1 again with each shortlist cut to the answer and the
rivals that are neither; (b) the twin against a random order on the same cut lists (the expectation recomputed for
them); (c) per molecule within the answer's formula, the mean number of the pair model and of the twin for the rivals
drawn in training minus that for the other rivals (neither drawn nor a training answer), and the same for the rivals
that are training answers.

**The rule** (on the natural products; written into `verdict`):

- twin above a random order: reading 4's within-formula difference has its interval above zero;
- **go on to stage 0** when reading 1 is above zero with its interval above zero, reading 2 itself (the difference, not
  its interval) is not below zero, and, if the twin is above a random order, the pair model beats GLACIER by more than
  the twin beats a random order: paired by molecule, reading 1's difference minus the twin's difference from a random
  order has its interval above zero;
- if the twin is above a random order and that last condition fails while the rest of "go" holds: **not decided: the
  twin is above a random order**, and the design's run from `final30` follows;
- **stop** when reading 1 is below zero with its interval below zero (the design is closed unless the user decides
  otherwise);
- **otherwise the pilot does not decide**: the user decides whether the larger table is worth its cost.

**Stand-ins** (`--stand-in`), for the checks before a model exists: `glacier_mh` gives every candidate `glacier_mh` as
its number (pair and twin), so reading 1 must be exactly zero; `glacier` gives every candidate the captured
`raw_glacier`, so reading 2 (w matched is then c) and reading 1 against `raw_glacier` must be exactly zero; `random`
gives every (spectrum, candidate) pair of the reading table a random number (seed 1 for the pair model, 2 for the twin)
through the score files' path. A stand-in's outputs go to build/pair_model/readings_stand_in_<kind>/ and are marked as
such: they are checks, not results.

Writes pilot_readings.json and pilot_readings.md (default: pipeline/results/pair_model/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.pair_model import BUILD, TABLE  # noqa: E402

CAPTURE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")  # as drop_terms.py
OUT = ROOT / "pipeline" / "results" / "pair_model"
TERMS = ["prior", "formula", "spectral", "simulated", "fragment", "analogue"]  # the capture's weighted terms; their sum is the score
NATURAL = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
GNPS = "gnps_timstof_stress"
POPULATIONS = {"the natural products": NATURAL, "GNPS timsTOF stress": (GNPS,)}
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", GNPS: "GNPS timsTOF stress"}
BOOT, SEED, LAST = 2000, 0, 25
WITH_COSINE, WITH_SIM67 = "with the ranker's cosine (raw_cosine)", "with sim67's cosine"
STAND_INS = ("glacier_mh", "glacier", "random")
CAPTURE_COLUMNS = ["molecule_id", "key", "formula_key", "rank", "shortlisted", "is_answer", "annotated", "raw_glacier", "raw_cosine", "cosine_sim67", "score"] + TERMS
TABLE_COLUMNS = ["candidate", "molecule", "dataset", "molecule_id", "key", "block", "glacier_mh", "drawn_in_training", "training_answer"]


# ------------------------------------------------------------------------------------------------- the arithmetic

def interval(d: np.ndarray, clusters=None) -> list[float]:
    """The 95 % bootstrap interval of the mean of d over molecules, drawing clusters (2,000 draws, seed 0): each draw
    takes as many clusters as there are, with replacement, and averages over all their molecules. `clusters` None:
    every molecule its own cluster."""
    d = np.asarray(d, np.float64)
    if len(d) == 0:
        return [float("nan"), float("nan")]
    labels = np.arange(len(d)) if clusters is None else np.asarray(clusters)
    if len(labels) != len(d):
        raise ValueError("one cluster per molecule")
    _, inv = np.unique(labels, return_inverse=True)
    sums, counts = np.bincount(inv, weights=d), np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(sums), (BOOT, len(sums)))
    lo, hi = np.quantile(sums[idx].sum(axis=1) / counts[idx].sum(axis=1), [0.025, 0.975])
    return [float(lo), float(hi)]


def paired(a: np.ndarray, b: np.ndarray, clusters) -> dict:
    """a minus b, paired by molecule: the means, the difference, its clustered interval, the counts up and down, the
    molecules and the distinct answers."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = a - b
    return {"molecules": int(len(d)), "answers": int(len(set(np.asarray(clusters).tolist()))), "a": float(a.mean()) if len(a) else None,
            "b": float(b.mean()) if len(b) else None, "difference": float(d.mean()) if len(d) else None, "interval": interval(d, clusters),
            "up": int((d > 0).sum()), "down": int((d < 0).sum())}


def reciprocal_ranks(rows: pd.DataFrame, values: np.ndarray, molecules: np.ndarray) -> np.ndarray:
    """Per molecule of `molecules`, 1 / the best-placed answer's place among `rows` ordered by `values` (higher first,
    ties by the saved order), 0 beyond place 25 or when no answer is among the rows."""
    if np.isnan(values).any():
        raise ValueError("an order by a value that is missing")
    d = rows[["molecule", "rank", "is_answer"]].assign(_v=values).sort_values(["molecule", "_v", "rank"], ascending=[True, False, True], kind="stable")
    d["_place"] = d.groupby("molecule").cumcount() + 1
    place = d[d["is_answer"]].groupby("molecule")["_place"].min()
    rr = (1.0 / place).where(place <= LAST, 0.0)
    return rr.reindex(molecules).fillna(0.0).to_numpy()


def random_expectation(rows: pd.DataFrame, molecules: np.ndarray) -> np.ndarray:
    """Per molecule, the expected 1/place (0 beyond 25) of its one answer under a random order of its rows."""
    n = rows.groupby("molecule").size().reindex(molecules).fillna(0).astype(int).to_numpy()
    h = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, LAST + 1))])
    return np.where(n > 0, h[np.minimum(n, LAST)] / np.maximum(n, 1), 0.0)


def spread(rows: pd.DataFrame, values: np.ndarray) -> float:
    """The mean over molecules of the standard deviation of `values` over the shortlist's first 25 candidates (the saved
    order)."""
    d = rows[["molecule", "rank"]].assign(_v=values).sort_values(["molecule", "rank"], kind="stable")
    return float(d.groupby("molecule").head(LAST).groupby("molecule")["_v"].std(ddof=0).mean())


def spearman_by_molecule(rows: pd.DataFrame, a: np.ndarray, b: np.ndarray) -> pd.Series:
    """Per molecule, the Spearman correlation of a and b over its rows (NaN when one of them is constant or it has
    fewer than 3 rows)."""
    d = rows[["molecule"]].assign(a=a, b=b)
    d["ra"] = d.groupby("molecule")["a"].rank()
    d["rb"] = d.groupby("molecule")["b"].rank()

    def corr(g):
        if len(g) < 3 or g["ra"].std() == 0 or g["rb"].std() == 0:
            return np.nan
        return float(np.corrcoef(g["ra"], g["rb"])[0, 1])
    return d.groupby("molecule")[["ra", "rb"]].apply(corr)


def kind_difference(rows: pd.DataFrame, values: np.ndarray, kind: np.ndarray, other: np.ndarray, cluster_of: dict) -> dict:
    """Per molecule, the mean of `values` over its rows of `kind` minus that over its rows of `other` (the molecules that
    have both), the mean over those molecules with its clustered interval, and the two pooled means."""
    d = pd.DataFrame({"molecule": rows["molecule"].to_numpy(), "v": values, "k": kind, "o": other})
    a = d[d["k"]].groupby("molecule")["v"].mean()
    b = d[d["o"]].groupby("molecule")["v"].mean()
    both = a.index.intersection(b.index)
    diff = (a.reindex(both) - b.reindex(both)).to_numpy()
    clusters = [cluster_of[m] for m in both]
    return {"molecules": int(len(both)), "answers": int(len(set(clusters))), "difference": float(diff.mean()) if len(both) else None,
            "interval": interval(diff, clusters) if len(both) else None, "kind_mean": float(d.loc[d["k"], "v"].mean()) if d["k"].any() else None,
            "other_mean": float(d.loc[d["o"], "v"].mean()) if d["o"].any() else None}


# ------------------------------------------------------------------------------------------------------- the inputs

def load_shortlists(table: Path, capture: Path) -> pd.DataFrame:
    """The reading table's molecules' shortlisted candidates, with the capture's columns and the table's own."""
    mols = pd.read_parquet(table / "molecules.parquet")
    cand = pd.read_parquet(table / "candidates.parquet", columns=TABLE_COLUMNS)
    parts = []
    for d in sorted(mols["dataset"].unique()):
        c = pd.read_parquet(capture / d / "candidates.parquet", columns=CAPTURE_COLUMNS)
        parts.append(c[c["shortlisted"]].assign(dataset=d))
    cap = pd.concat(parts, ignore_index=True)
    rows = cand.merge(cap, on=["dataset", "molecule_id", "key"], how="left", validate="one_to_one")
    if rows["rank"].isna().any():
        raise SystemExit("a candidate of the reading table is not in the saved shortlists")
    n_cap = cap.merge(mols[["dataset", "molecule_id"]], on=["dataset", "molecule_id"]).shape[0]
    if n_cap != len(rows):
        raise SystemExit(f"the reading table holds {len(rows):,} shortlisted candidates, the saved shortlists {n_cap:,}")
    residual = float((rows[TERMS].fillna(0.0).sum(axis=1) - rows["score"]).abs().max())
    if residual > 1e-9:
        raise SystemExit(f"the terms do not sum to the score (largest difference {residual})")
    return rows.merge(mols[["molecule", "role", "answer_key", "answer_formula_key", "in_massspecgym_any_split"]], on="molecule")


def numbers_from_scores(rows: pd.DataFrame, scores: pd.DataFrame, table: Path) -> tuple[np.ndarray, dict]:
    """Each shortlisted candidate's number: the mean over its molecule's [M+H]+ spectra (every one must be scored), or
    its shortlist's median when it has none."""
    spectra = pd.read_parquet(table / "spectra.parquet", columns=["spectrum", "molecule"])
    per_mol = spectra.groupby("molecule").size()
    want = rows[rows["block"] >= 0][["candidate", "molecule"]]
    expected = int(per_mol.reindex(want["molecule"]).sum())
    s = scores[["candidate", "spectrum", "number"]]
    if s.duplicated(["candidate", "spectrum"]).any():
        raise SystemExit("a (spectrum, candidate) pair is scored twice")
    if len(s) != expected or not s["candidate"].isin(want["candidate"]).all():
        raise SystemExit(f"the score file holds {len(s):,} pairs; the reading table has {expected:,}: read only a complete score file")
    if not np.isfinite(s["number"].to_numpy()).all():
        raise SystemExit("a number is not finite")
    mean = s.groupby("candidate")["number"].mean()
    got = mean.reindex(rows["candidate"]).to_numpy(np.float64)
    n_spec = s.groupby("candidate").size().reindex(want["candidate"])
    if (n_spec.to_numpy() != per_mol.reindex(want["molecule"]).to_numpy()).any():
        raise SystemExit("a candidate is not scored against every [M+H]+ spectrum of its molecule")
    return fill_median(rows, got)


def fill_median(rows: pd.DataFrame, got: np.ndarray) -> tuple[np.ndarray, dict]:
    missing = np.isnan(got)
    med = pd.Series(got).groupby(rows["molecule"].to_numpy()).median()
    filled = np.where(missing, med.reindex(rows["molecule"]).to_numpy(), got)
    if np.isnan(filled).any():
        raise SystemExit("a molecule has no candidate with a number")
    answers = rows["is_answer"].to_numpy()
    return filled, {"candidates": int(len(got)), "without_a_number": int(missing.sum()), "answers_without_a_number": int((missing & answers).sum())}


def glacier_baseline(rows: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """`glacier_mh`, with 0 for every candidate of a molecule that has no comparable [M+H]+ spectrum (the saved order
    decides there)."""
    g = rows["glacier_mh"].to_numpy(np.float64)
    missing = np.isnan(g)
    partial = pd.Series(missing).groupby(rows["molecule"].to_numpy()).agg(["any", "all"])
    if (partial["any"] & ~partial["all"]).any():
        raise SystemExit("a molecule with glacier_mh for some candidates only")
    return np.where(missing, 0.0, g), {"molecules_without_glacier_mh": int(partial["all"].sum())}


def stand_in_scores(kind: str, table: Path, seed: int) -> pd.DataFrame:
    """A random number for every (spectrum, candidate with a simulation) pair of the reading table, in score.py's rows
    (its own ScoringTable.pairs and columns)."""
    from pipeline.pair_model.score import ScoringTable
    if kind != "random":
        raise ValueError(kind)
    p = ScoringTable(table).pairs()
    rows = p[["dataset", "molecule_id", "spectrum_id", "key", "molecule", "spectrum", "candidate"]]
    return rows.assign(number=np.random.default_rng(seed).normal(size=len(p)).astype(np.float32))


# ----------------------------------------------------------------------------------------------------- the readings

def readings(rows: pd.DataFrame, pair: np.ndarray, twin: np.ndarray, training_formulas: set) -> dict:
    rows = rows.reset_index(drop=True)
    never = rows["role"] == "never seen"
    same = (rows["formula_key"] == rows["answer_formula_key"]).to_numpy()
    raw = rows["raw_glacier"].to_numpy(np.float64)
    if np.isnan(raw).any():
        raise SystemExit("a shortlisted candidate of a reading molecule has no GLACIER cosine")
    glacier, base_counts = glacier_baseline(rows)
    cluster_of = dict(zip(rows["molecule"], rows["answer_key"]))
    is_answer = rows["is_answer"].to_numpy()
    seen_rival = rows["drawn_in_training"].to_numpy(bool) & ~is_answer
    seen_answer = rows["training_answer"].to_numpy(bool) & ~is_answer
    other_rival = ~is_answer & ~seen_rival & ~seen_answer
    cut = is_answer | other_rival  # the answer and the rivals the training never saw
    terms = rows[TERMS].fillna(0.0)
    full = terms.sum(axis=1).to_numpy()
    w = spread(rows[never], rows.loc[never, "simulated"].fillna(0.0).to_numpy()) / spread(rows[never], pair[never.to_numpy()])
    w_cascade = spread(rows[never], (rows.loc[never, "spectral"].fillna(0.0) + rows.loc[never, "simulated"].fillna(0.0)).to_numpy()) / \
        spread(rows[never], pair[never.to_numpy()])
    swapped = terms.assign(simulated=w * pair).sum(axis=1).to_numpy()
    cascade = (terms["prior"] + w_cascade * pair + terms["fragment"] + terms["analogue"]).to_numpy()

    def molecules_of(mask) -> np.ndarray:
        return np.sort(rows.loc[mask, "molecule"].unique())

    def clusters(mols) -> list:
        return [cluster_of[m] for m in mols]

    def within(mask, values, mols):
        m = mask & same
        return reciprocal_ranks(rows[m], values[m], mols)

    def over(mask, values, mols):
        return reciprocal_ranks(rows[mask], values[mask], mols)

    def r1(mask, baseline=None) -> dict:
        mols = molecules_of(mask)
        return paired(within(mask, pair, mols), within(mask, glacier if baseline is None else baseline, mols), clusters(mols))

    def r2(mask) -> dict:
        mols = molecules_of(mask)
        return paired(over(mask, swapped, mols), over(mask, full, mols), clusters(mols))

    out = {"w_matched": float(w), "w_matched_cascade": float(w_cascade), "glacier_mh": base_counts, "populations": {}}
    ds = rows["dataset"]
    seen_by_glacier = rows["in_massspecgym_any_split"].fillna(False).astype(bool).to_numpy()
    new_formula = (~rows["answer_formula_key"].isin(training_formulas)).to_numpy()
    for name, members in POPULATIONS.items():
        pop = (never & ds.isin(members)).to_numpy()
        mols = molecules_of(pop)
        cl = clusters(mols)
        m = pop & same
        rr_pair, rr_glacier, rr_twin = within(pop, pair, mols), within(pop, glacier, mols), within(pop, twin, mols)
        rand = random_expectation(rows[m], mols)
        r3_corr = {}
        for label, mask in (("never seen", pop), ("memory sample", ((rows["role"] == "memory sample") & ds.isin(members)).to_numpy())):
            mm = mask & same
            if not mm.any():
                continue
            corr = {}
            for title, col in ((WITH_COSINE, "raw_cosine"), (WITH_SIM67, "cosine_sim67")):
                cp = spearman_by_molecule(rows[mm], pair[mm], rows.loc[mm, col].to_numpy())
                cg = spearman_by_molecule(rows[mm], glacier[mm], rows.loc[mm, col].to_numpy())
                ok = cp.notna() & cg.notna()
                corr[title] = paired(cp[ok].to_numpy(), cg[ok].to_numpy(), clusters(cp.index[ok.to_numpy()]))
            r3_corr[label] = corr
        memory = {}
        for d in members:
            mem = ((rows["role"] == "memory sample") & (ds == d)).to_numpy()
            if mem.any():
                memory[d] = {"memory sample": r1(mem), "never seen": r1((never & (ds == d)).to_numpy())}
        cut_m = m & cut
        cut_mols = molecules_of(pop)
        twin_rand = paired(rr_twin, rand, cl)
        out["populations"][name] = {
            "datasets": list(members), "molecules": int(len(mols)), "answers": int(len(set(cl))),
            "reading_1": paired(rr_pair, rr_glacier, cl),
            "reading_1_against_raw_glacier": r1(pop, raw),
            "reading_2": r2(pop),
            "reading_3": {"reading_1_by_dataset": memory, "spearman_within_the_answers_formula": r3_corr},
            "reading_4": {"twin_against_a_random_order": twin_rand,
                          "twin_against_a_random_order_over_the_shortlist": paired(over(pop, twin, mols), random_expectation(rows[pop], mols), cl),
                          "twin_annotated_minus_other_rivals": kind_difference(rows[m], twin[m], (rows["annotated"].astype(bool).to_numpy() & ~is_answer)[m],
                                                                               (~rows["annotated"].astype(bool).to_numpy() & ~is_answer)[m], cluster_of),
                          "pair_model_margin_over_the_twin": paired(rr_pair, rr_twin, cl),
                          "pair_over_glacier_minus_twin_over_random": paired(rr_pair - rr_glacier, rr_twin - rand, cl)},
            "reading_5": {"cascade_against_the_full_score": paired(over(pop, cascade, mols), over(pop, full, mols), cl),
                          "pair_alone_against_the_full_score": paired(over(pop, pair, mols), over(pop, full, mols), cl),
                          "glacier_never_saw": {"reading_1": r1(pop & ~seen_by_glacier), "reading_2": r2(pop & ~seen_by_glacier)},
                          "formula_no_training_molecule_has": {"reading_1": r1(pop & new_formula), "reading_2": r2(pop & new_formula)}},
            "seen_in_training": {
                "rivals_of_the_answers_formula": {"drawn_in_training": int((m & seen_rival).sum()), "training_answers": int((m & seen_answer).sum()),
                                                  "neither": int((m & other_rival).sum())},
                "reading_1_on_the_cut_lists": paired(reciprocal_ranks(rows[cut_m], pair[cut_m], cut_mols), reciprocal_ranks(rows[cut_m], glacier[cut_m], cut_mols),
                                                     clusters(cut_mols)),
                "twin_against_a_random_order_on_the_cut_lists": paired(reciprocal_ranks(rows[cut_m], twin[cut_m], cut_mols),
                                                                       random_expectation(rows[cut_m], cut_mols), clusters(cut_mols)),
                "pair_drawn_minus_other_rivals": kind_difference(rows[m], pair[m], seen_rival[m], other_rival[m], cluster_of),
                "twin_drawn_minus_other_rivals": kind_difference(rows[m], twin[m], seen_rival[m], other_rival[m], cluster_of),
                "pair_training_answers_minus_other_rivals": kind_difference(rows[m], pair[m], seen_answer[m], other_rival[m], cluster_of),
                "twin_training_answers_minus_other_rivals": kind_difference(rows[m], twin[m], seen_answer[m], other_rival[m], cluster_of)}}
    return out


def verdict(result: dict) -> dict:
    """The rule (the module's docstring), on the natural products, with the quantities it used."""
    p = result["populations"]["the natural products"]
    r1, r2 = p["reading_1"], p["reading_2"]
    tw = p["reading_4"]["twin_against_a_random_order"]
    margin = p["reading_4"]["pair_over_glacier_minus_twin_over_random"]
    twin_above = bool(tw["interval"][0] > 0)
    base_go = bool(r1["difference"] > 0 and r1["interval"][0] > 0 and r2["difference"] >= 0)
    beats_twin = bool(margin["interval"][0] > 0)
    stop = bool(r1["difference"] < 0 and r1["interval"][1] < 0)
    final30 = False
    if stop:
        call = "stop: the design is closed unless the user decides otherwise"
    elif base_go and (not twin_above or beats_twin):
        call = "go on to stage 0"
    elif base_go:
        call, final30 = "not decided: the twin is above a random order", True
    else:
        call = "the pilot does not decide: the user decides whether the larger table is worth its cost"
    return {"call": call, "final30_run_follows": final30,
            "quantities": {"reading_1": {"difference": r1["difference"], "interval": r1["interval"]},
                           "reading_2": {"difference": r2["difference"], "interval": r2["interval"]},
                           "twin_against_a_random_order": {"difference": tw["difference"], "interval": tw["interval"]},
                           "pair_over_glacier_minus_twin_over_random": {"difference": margin["difference"], "interval": margin["interval"]}},
            "conditions": {"reading_1_above_zero_with_its_interval": bool(r1["difference"] > 0 and r1["interval"][0] > 0),
                           "reading_2_not_below_zero": bool(r2["difference"] >= 0), "twin_above_a_random_order": twin_above,
                           "pair_beats_glacier_by_more_than_the_twin_beats_random": beats_twin,
                           "reading_1_below_zero_with_its_interval": stop},
            "the_rule": "go: reading 1 above zero with its interval above zero, reading 2 itself not below zero, and, when the twin is above a random "
                        "order (its interval above zero), reading 1's difference minus the twin's difference from a random order with its interval above "
                        "zero; that last failing alone: not decided, the run from final30 follows; stop: reading 1 below zero with its interval below "
                        "zero; otherwise undecided (all on the natural products)"}


# ------------------------------------------------------------------------------------------------------------ the page

def fmt(r: dict) -> str:
    if r is None or r.get("difference") is None:
        return "—"
    lo, hi = r["interval"]
    return f"{r['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def page(record: dict) -> str:
    stand_in = record.get("stand_in")
    v = record["verdict"]
    q = v["quantities"]
    lines = [f"# The pair model's pilot: the readings{' (STAND-IN: ' + stand_in + ', a check, not a result)' if stand_in else ''}\n",
             "Written by [`scripts/pilot_readings.py`](scripts/pilot_readings.py) from `pilot_readings.json`; do not edit it by hand. "
             "The readings and the rule are those of [the design](../../docs/pair-model.md), section 6, \"The pilot\", made exact in the script's "
             "docstring before the run. Never-seen molecules: the usable development molecules (folds 0 to 4) that the ranker never saw. Differences "
             "paired by molecule; 95 % intervals from 2,000 bootstrap draws of answers (a cluster is one answer). MRR@25.\n",
             f"**The verdict: {v['call']}.**" + (" The design's run from `final30` follows." if v["final30_run_follows"] else "") + "\n",
             "The quantities the rule used (the natural products): reading 1 " + fmt(q["reading_1"]) + "; reading 2 " + fmt(q["reading_2"]) +
             "; the twin against a random order " + fmt(q["twin_against_a_random_order"]) + "; the pair model's margin over GLACIER minus the twin's over "
             "a random order " + fmt(q["pair_over_glacier_minus_twin_over_random"]) + ". Conditions: " +
             ", ".join(f"{k.replace('_', ' ')} {'yes' if b else 'no'}" for k, b in v["conditions"].items()) + ".\n",
             "**Which GLACIER cosine each reading uses.** Reading 1, reading 3, reading 4's margin and the cut lists: `glacier_mh`, GLACIER's cosine "
             "over the [M+H]+ spectra the model reads. Reading 2 and the cascade: the saved term, `simulated` = c × `raw_glacier` (every spectrum of "
             "GLACIER's family). Reading 1 against `raw_glacier`: for information.\n",
             f"w matched to GLACIER's term: {record['readings']['w_matched']:.4g}; w' matched to the ranker's cosine and GLACIER's terms "
             f"(the cascade): {record['readings']['w_matched_cascade']:.4g}. Molecules without a comparable [M+H]+ spectrum (`glacier_mh` 0): "
             f"{record['readings']['glacier_mh']['molecules_without_glacier_mh']}.\n",
             "| reading | the natural products | GNPS timsTOF stress |", "|---|---|---|"]
    P = record["readings"]["populations"]
    a, b = P["the natural products"], P["GNPS timsTOF stress"]

    def row(label, f):
        lines.append(f"| {label} | {f(a)} | {f(b)} |")
    row("molecules / distinct answers", lambda p: f"{p['molecules']:,} / {p['answers']:,}")
    row("1. pair − GLACIER's [M+H]+ cosine, within the answer's formula", lambda p: fmt(p["reading_1"]))
    row("… MRR@25 by pair / by GLACIER's [M+H]+ cosine", lambda p: f"{p['reading_1']['a']:.3f} / {p['reading_1']['b']:.3f}")
    row("… for information: pair − raw_glacier (every spectrum of the family)", lambda p: fmt(p["reading_1_against_raw_glacier"]))
    row("2. w × pair in place of GLACIER's term, over the shortlist", lambda p: fmt(p["reading_2"]))
    row("… MRR@25 with it / the saved score", lambda p: f"{p['reading_2']['a']:.3f} / {p['reading_2']['b']:.3f}")
    row("4. the twin − a random order, within the answer's formula", lambda p: fmt(p["reading_4"]["twin_against_a_random_order"]))
    row("… over the shortlist (not a candidate-alone measure: the twin reads the query's precursor row, so the mass error can decide between "
        "formulas)", lambda p: fmt(p["reading_4"]["twin_against_a_random_order_over_the_shortlist"]))
    row("… the twin's number: annotated − other rivals", lambda p: fmt(p["reading_4"]["twin_annotated_minus_other_rivals"]))
    row("… the pair model − the twin, within the answer's formula", lambda p: fmt(p["reading_4"]["pair_model_margin_over_the_twin"]))
    row("… (pair − GLACIER) − (twin − random), the rule's margin", lambda p: fmt(p["reading_4"]["pair_over_glacier_minus_twin_over_random"]))
    row("5. the cascade (prior + w' × pair + fragment + analogue) − the full score", lambda p: fmt(p["reading_5"]["cascade_against_the_full_score"]))
    row("… pair alone − the full score", lambda p: fmt(p["reading_5"]["pair_alone_against_the_full_score"]))
    row("… reading 1 on the molecules GLACIER never saw", lambda p: f"{fmt(p['reading_5']['glacier_never_saw']['reading_1'])} ({p['reading_5']['glacier_never_saw']['reading_1']['molecules']})")
    row("… reading 2 on the molecules GLACIER never saw", lambda p: fmt(p["reading_5"]["glacier_never_saw"]["reading_2"]))
    row("… reading 1, answer's formula not a training formula", lambda p: f"{fmt(p['reading_5']['formula_no_training_molecule_has']['reading_1'])} ({p['reading_5']['formula_no_training_molecule_has']['reading_1']['molecules']})")
    row("… reading 2, answer's formula not a training formula", lambda p: fmt(p["reading_5"]["formula_no_training_molecule_has"]["reading_2"]))
    lines += ["", "**What the training saw** (for information, not in the verdict). Within the answer's formula: the rivals that a training molecule "
              "could draw, and those that are training answers; reading 1 and the twin again on lists cut to the answer and the rivals that are "
              "neither; the mean number of the rivals drawn in training (or of the training answers) minus that of the other rivals, per molecule.\n",
              "| | the natural products | GNPS timsTOF stress |", "|---|---|---|"]
    row("rivals: drawn in training / training answers / neither", lambda p: " / ".join(f"{p['seen_in_training']['rivals_of_the_answers_formula'][k]:,}"
                                                                                     for k in ("drawn_in_training", "training_answers", "neither")))
    row("reading 1 on the cut lists", lambda p: fmt(p["seen_in_training"]["reading_1_on_the_cut_lists"]))
    row("the twin − a random order on the cut lists", lambda p: fmt(p["seen_in_training"]["twin_against_a_random_order_on_the_cut_lists"]))
    row("pair: drawn − other rivals", lambda p: fmt(p["seen_in_training"]["pair_drawn_minus_other_rivals"]))
    row("twin: drawn − other rivals", lambda p: fmt(p["seen_in_training"]["twin_drawn_minus_other_rivals"]))
    row("pair: training answers − other rivals", lambda p: fmt(p["seen_in_training"]["pair_training_answers_minus_other_rivals"]))
    row("twin: training answers − other rivals", lambda p: fmt(p["seen_in_training"]["twin_training_answers_minus_other_rivals"]))
    lines += ["", "**Reading 3, memory.** Reading 1's measure (pair − GLACIER's [M+H]+ cosine within the answer's formula) on the memory sample "
              "(training molecules) beside the never-seen molecules; and the mean within-formula Spearman correlation with the ranker's cosine, of "
              "`pair` minus that of GLACIER's [M+H]+ cosine.\n", "| dataset | memory sample | never seen |", "|---|---|---|"]
    for p in (a, b):
        for d, x in p["reading_3"]["reading_1_by_dataset"].items():
            lines.append(f"| {NAMES[d]} | {fmt(x['memory sample'])} | {fmt(x['never seen'])} |")
    lines += ["", "| population | correlation with the ranker's cosine: pair − GLACIER (memory sample) | (never seen) |", "|---|---|---|"]
    for name, p in P.items():
        c = p["reading_3"]["spearman_within_the_answers_formula"]
        lines.append(f"| {name} | {fmt(c.get('memory sample', {}).get(WITH_COSINE))} | {fmt(c.get('never seen', {}).get(WITH_COSINE))} |")
    curves = record.get("training_curves") or {}
    if curves:
        n = max(len(x) for x in curves.values())
        lines += ["", "**The training curves** (per pass: mean loss, share of groups with the answer first).\n",
                  "| run | " + " | ".join(str(i + 1) for i in range(n)) + " |", "|---|" + "---|" * n]
        for run_name, passes in curves.items():
            lines.append(f"| {run_name} | " + " | ".join(f"{e['loss']:.3f} / {e['answer_first']:.2f}" for e in passes) + " |")
    lines += ["", f"Numbers: {json.dumps(record['numbers'])}.", ""]
    return "\n".join(lines)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def run(pair_file=None, twin_file=None, stand_in: str | None = None, table: Path = TABLE / "read", train_table: Path = TABLE / "train",
        capture: Path = CAPTURE, out: Path | None = None, pair_record=None, twin_record=None, write: bool = True) -> dict:
    t0 = time.time()
    rows = load_shortlists(Path(table), Path(capture))
    training_formulas = set(pd.read_parquet(Path(train_table) / "molecules.parquet", columns=["answer_formula_key"])["answer_formula_key"])
    if stand_in == "glacier":
        pair, n_pair = fill_median(rows, rows["raw_glacier"].to_numpy(np.float64))
        twin, n_twin = pair.copy(), dict(n_pair)
    elif stand_in == "glacier_mh":
        g, _ = glacier_baseline(rows)
        pair, n_pair = fill_median(rows, g)
        twin, n_twin = pair.copy(), dict(n_pair)
    elif stand_in == "random":
        pair, n_pair = numbers_from_scores(rows, stand_in_scores("random", Path(table), 1), Path(table))
        twin, n_twin = numbers_from_scores(rows, stand_in_scores("random", Path(table), 2), Path(table))
    elif stand_in is None:
        if pair_file is None or twin_file is None:
            raise SystemExit("give --pair and --twin (score.py's files), or a --stand-in")
        pair, n_pair = numbers_from_scores(rows, pd.read_parquet(pair_file), Path(table))
        twin, n_twin = numbers_from_scores(rows, pd.read_parquet(twin_file), Path(table))
    else:
        raise SystemExit(f"unknown stand-in {stand_in!r}")
    result = readings(rows, pair, twin, training_formulas)
    record = {"what": "the pair model pilot's readings (pipeline/docs/pair-model.md, section 6)", "stand_in": stand_in,
              "written": time.strftime("%Y-%m-%d %H:%M"), "readings": result, "verdict": verdict(result),
              "numbers": {"pair": n_pair, "twin": n_twin},
              "inputs": {"table": str(table), "table_record_sha256": sha256(Path(table).parent / "record.json") if (Path(table).parent / "record.json").exists() else None,
                         "capture": str(capture),
                         "pair": None if pair_file is None else {"path": str(pair_file), "sha256": sha256(pair_file)},
                         "twin": None if twin_file is None else {"path": str(twin_file), "sha256": sha256(twin_file)}},
              "training_curves": {}, "seconds": None}
    for name, rec in (("pair model", pair_record), ("twin", twin_record)):
        if rec:
            r = json.loads(Path(rec).read_text())
            record["training_curves"][name] = [{"pass": e["pass"], "loss": e["loss"], "answer_first": e["answer_first"], "frozen": e["frozen"]} for e in r["passes"]]
    record["seconds"] = round(time.time() - t0, 1)
    if write:
        out = Path(out) if out is not None else (BUILD / f"readings_stand_in_{stand_in}" if stand_in else OUT)
        out.mkdir(parents=True, exist_ok=True)
        (out / "pilot_readings.json").write_text(json.dumps(record, indent=1) + "\n")
        (out / "pilot_readings.md").write_text(page(record))
        record["written_to"] = str(out)
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=Path, default=None, help="score.py's file for the pair model")
    ap.add_argument("--twin", type=Path, default=None, help="score.py's file for the twin")
    ap.add_argument("--stand-in", choices=STAND_INS, default=None)
    ap.add_argument("--table", type=Path, default=TABLE / "read")
    ap.add_argument("--train-table", type=Path, default=TABLE / "train")
    ap.add_argument("--capture", type=Path, default=CAPTURE)
    ap.add_argument("--pair-record", type=Path, default=None, help="the pair model's training record.json (the curves)")
    ap.add_argument("--twin-record", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.stand_in and a.out is not None and Path(a.out).resolve() == OUT.resolve():
        raise SystemExit("a stand-in's readings are checks, not results: they are not written to the results directory")
    rec = run(a.pair, a.twin, a.stand_in, a.table, a.train_table, a.capture, a.out, a.pair_record, a.twin_record)
    print(Path(rec["written_to"], "pilot_readings.md").read_text())


if __name__ == "__main__":
    main()
