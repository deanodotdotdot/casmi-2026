"""MIST's predicted fingerprint as a term of the ranking stage, read from the default set's existing runs (17 November
2026; the page: pipeline/results/isomer_rank/mist_term.md).

MIST (pipeline/mist) predicts a molecule's fingerprint (4,096 probabilities) from its [M+H]+ and [M+Na]+ spectra under a
precursor formula. The term scores each shortlisted candidate (the default set's first 100 by the ranker's score) against
the prediction under the candidate's own formula, and is centred within the formula over the shortlisted candidates (the
equal centring of the fragment and analogue terms), so it moves candidates within a formula and leaves the formula's mean
score unchanged. A molecule without a supported spectrum, or whose formula MIST refuses, gets no term (0).

    new score(c) = score(c) + w * term(c)        (c shortlisted; other rows unchanged)

Variants: the measure (cos: the cosine of the prediction and the candidate's bits; tani: the Tanimoto of the bits
predicted above 0.5 and the candidate's bits; tani19: the same above the checkpoint's calibrated threshold 0.1879; ll: the Bernoulli log likelihood of the candidate's bits, probabilities
clipped to [1e-7, 1 - 1e-7] as pipeline/mist.score_bits; ll3: the same clipped to [1e-3, 1 - 1e-3]; llconf: the log
likelihood over the bits predicted with confidence, p <= 0.1 or p >= 0.9, clipped at 1e-3), the pooling over the
molecule's observations (pred: the mean prediction scored; score: each observation scored, the scores averaged), and the
scale (raw: centred within the formula; std: centred and divided by the standard deviation within the formula).

The harness reads the per-candidate table of the default set's library-off run with every candidate (the capture runs,
mist_term_capture.py) or, for GNPS timsTOF stress, its ranked.parquet (each molecule's best 100), re-orders the
candidates by the new score (ties by the old order), and assembles the library conditions as pipeline_readings.py does
(formula-only's promoted candidates of the condition first). With w = 0 it reproduces the reading's places.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py development
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py choose --variant ll|score|std --why ...
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py stress
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py external
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term.py page

Writes pipeline/results/isomer_rank/mist_term.json (the record) and mist_term.md.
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

TREE = Path(os.environ.get("MIST_TERM_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
WORK = ROOT / "build" / "isomer_rank" / "mist_term"
CAPTURES = (WORK / "capture" / "runs", Path("/tmp/claude-1001/-home-dean-mass-spec/aad20408-a4ae-4883-aa43-4fe5c59ed357/scratchpad/loss/runs"))
FEATURES = WORK / "features"
EXPOSURE = Path(os.environ.get("MIST_EXPOSURE", "/home/dean/mass-spec-enumerate-and-score/build/isomer_search/exposure/exposure.parquet"))
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "mist_term.json"
PAGE = ROOT / "pipeline" / "results" / "isomer_rank" / "mist_term.md"
CUT = 25
CONDS = ("nolib", "twins", "noref")
FOLDS = ("0", "1", "2", "3", "4")
MEASURES = ("cos", "tani", "tani19", "ll", "ll3", "llconf")
TANI_THRESHOLD = 0.1879  # mist_msg_aug's calibrated bit threshold (legacy-pipeline/results/rankers/mist/README.md)
POOLINGS = ("pred", "score")
SCALES = ("raw", "std")
L2 = 1e-4


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------- the inputs

def candidate_table(ds: str) -> pd.DataFrame:
    """Every candidate of the default set's library-off run with its scorer values (a capture run), or, without one,
    each molecule's best 100 of ranked.parquet (shortlisted: the rows with a fragment term)."""
    for d in CAPTURES:
        p = d / f"{ds}_all.parquet"
        if p.exists():
            t = pq.read_table(p, columns=["molecule_id", "key", "formula_key", "annotated", "score", "shortlisted", "rank", "fragment", "analogue",
                                          "simulated", "prior", "raw_cosine", "raw_glacier", "raw_frag", "raw_loss", "raw_ana"]).to_pandas()
            t.attrs["source"] = str(p)
            return t.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)
    run = TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"
    rec = json.loads((run / "record.json").read_text())
    assert rec["config"]["weights_set"] == "ranker-glacier-fragments-analogues" and rec["input"].get("reference") is None, run
    t = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score", "fragment", "analogue", "promoted"]).to_pandas()
    assert not t.promoted.any()
    t["shortlisted"] = t.fragment.notna()
    t.attrs["source"] = str(run / "ranked.parquet")
    return t.drop(columns="promoted").sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


def molecules(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    e = pd.read_parquet(EXPOSURE, columns=["case_id", "dataset", "mist_seen", "mist_unknown"])
    e = e[e.dataset == ds].set_index("case_id")
    d["mist_seen"] = e.mist_seen.reindex(d.index)
    assert d.mist_seen.notna().all() and not e.mist_unknown.any(), ds
    d["mist_seen"] = d.mist_seen.astype(bool)
    return d


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


# ------------------------------------------------------------------------------------------------- the term

def _unpack(fp: list) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b"".join(fp), np.uint8).reshape(len(fp), -1), axis=1).astype(np.float32)


def measures(X: np.ndarray, P: np.ndarray) -> dict:
    """Each measure of the rows X (n, 4096 bits) against each observation's probabilities P (k, 4096): (n, k) arrays,
    and the same against the mean prediction: (n, 1)."""
    out = {}
    for pool, Q in (("score", P), ("pred", P.mean(0, keepdims=True))):
        Q = Q.astype(np.float64)
        Xd = X.astype(np.float64)
        xn = np.sqrt(Xd.sum(1))[:, None]
        qn = np.linalg.norm(Q, axis=1)[None, :]
        out[("cos", pool)] = (Xd @ Q.T) / np.where(xn * qn > 0, xn * qn, 1.0)
        for name, thr in (("tani", 0.5), ("tani19", TANI_THRESHOLD)):
            B = (Q > thr).astype(np.float64)
            inter = Xd @ B.T
            union = Xd.sum(1)[:, None] + B.sum(1)[None, :] - inter
            out[(name, pool)] = np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)
        for name, clip in (("ll", 1e-7), ("ll3", 1e-3)):
            p = np.clip(Q, clip, 1 - clip)
            lp, l1 = np.log(p), np.log1p(-p)
            out[(name, pool)] = Xd @ (lp - l1).T + l1.sum(1)[None, :]
        p = np.clip(Q, 1e-3, 1 - 1e-3)
        m = ((Q <= 0.1) | (Q >= 0.9)).astype(np.float64)
        lp, l1 = np.log(p) * m, np.log1p(-p) * m
        out[("llconf", pool)] = Xd @ (lp - l1).T + l1.sum(1)[None, :]
    return {k: v.mean(1) for k, v in out.items()}


def centre(v: np.ndarray, groups: np.ndarray, scale: str) -> np.ndarray:
    """v centred within each group (the formula's shortlisted rows); with "std" also divided by the group's standard
    deviation (0 for a group of one or of no spread)."""
    out = np.zeros_like(v)
    for g in np.unique(groups):
        s = groups == g
        x = v[s] - v[s].mean()
        if scale == "std":
            sd = v[s].std()
            x = x / sd if (s.sum() >= 2 and sd > 1e-9) else np.zeros_like(x)
        out[s] = x
    return out


def term_columns(ds: str, t: pd.DataFrame) -> pd.DataFrame:
    """The term's raw value of every variant on the shortlisted rows of `t` (NaN where the molecule has no prediction
    under the row's formula), and the observation counts."""
    fe = pd.read_parquet(FEATURES / f"{ds}_candidates.parquet")
    z = np.load(FEATURES / f"{ds}_predictions.npz")
    have = set(z.files)
    s = t[t.shortlisted][["molecule_id", "key", "formula_key"]].reset_index()
    s = s.merge(fe[["molecule_id", "key", "fp"]], on=["molecule_id", "key"], how="left", validate="one_to_one")
    vals = {(m, p): np.full(len(s), np.nan) for m in MEASURES for p in POOLINGS}
    for (mid, fk), g in s.groupby(["molecule_id", "formula_key"], sort=False):
        k = f"pred|{mid}|{int(fk)}"
        if k not in have or g.fp.isna().any():
            continue
        r = measures(_unpack(g.fp.tolist()), z[k])
        idx = g.index.to_numpy()
        for key, v in r.items():
            vals[key][idx] = v
    out = pd.DataFrame({f"{m}|{p}": vals[(m, p)] for m in MEASURES for p in POOLINGS})
    out.index = s["index"].to_numpy()
    return out


# ------------------------------------------------------------------------------------------------- the molecules

class Molecule:
    """One molecule's candidates (every candidate, or the best 100) with what the places and the fits need."""

    def __init__(self, mid, g: pd.DataFrame, terms: pd.DataFrame, acc: set, prom: dict):
        self.id = mid
        self.score = g.score.to_numpy(np.float64)
        self.n = len(g)
        self.short = g.shortlisted.to_numpy(bool)
        self.fk = g.formula_key.to_numpy()
        keys = g.key.to_numpy(object)
        self.keys = keys
        self.acc = np.array([k in acc for k in keys], bool)
        self.annotated = g.annotated.to_numpy(bool) if "annotated" in g else None
        self.raw = {c: g[c].to_numpy(np.float64) for c in ("raw_cosine", "raw_glacier", "raw_frag", "raw_loss", "raw_ana", "fragment", "analogue",
                                                           "simulated", "prior") if c in g}
        self.prom = {}
        for c in ("twins", "noref"):
            first = prom[c].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            fs = set(first)
            self.prom[c] = (len(first), pa_, np.array([k in fs for k in keys], bool))
        tv = terms.reindex(g.index)
        self.term_raw = {c: tv[c].to_numpy(np.float64) for c in terms.columns}
        self.has_term = bool(np.isfinite(tv.to_numpy()).any())
        self.cache = {}

    def term(self, variant: str) -> np.ndarray:
        """The centred term of `variant` ("measure|pooling|scale") on every row (0 off the shortlist and without a
        prediction)."""
        if variant in self.cache:
            return self.cache[variant]
        m, p, sc = variant.split("|")
        v = self.term_raw[f"{m}|{p}"]
        out = np.zeros(self.n)
        ok = self.short & np.isfinite(v)
        if ok.any():
            out[ok] = centre(v[ok], self.fk[ok], sc)
        self.cache[variant] = out
        return out

    def places(self, new: np.ndarray) -> dict:
        out = {}
        idx = np.arange(self.n)
        for cond in CONDS:
            if cond == "nolib":
                P, pa_, mask = 0, None, np.zeros(self.n, bool)
            else:
                P, pa_, mask = self.prom[cond]
            if pa_ is not None:
                out[cond] = float(pa_)
                continue
            cand = np.flatnonzero(self.acc & ~mask)
            if len(cand) == 0:
                out[cond] = np.nan
                continue
            keep = ~mask
            best = np.inf
            for a in cand:
                ahead = keep & ((new > new[a]) | ((new == new[a]) & (idx < a)))
                best = min(best, int(ahead.sum()))
            out[cond] = float(P + 1 + best)
        return out


class Empty:
    """A molecule without a candidate: no place in any condition, whatever the term."""
    has_term = False

    def __init__(self, mid):
        self.id = mid

    def places(self, new=None) -> dict:
        return {c: np.nan for c in CONDS}


def load(ds: str, only=None) -> tuple[pd.DataFrame, list, dict]:
    from pipeline.evaluation import catalog
    d = molecules(ds)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c) for c in ("twins", "noref")}
    t = candidate_table(ds)
    if only is not None:
        t = t[t.molecule_id.isin(only)]
    terms = term_columns(ds, t)
    mols = []
    for m, g in t.groupby("molecule_id", sort=True):
        mols.append(Molecule(m, g, terms, acc.get(m, set()), prom))
    seen = set(t.molecule_id)
    for m in d.index:
        if m not in seen and (only is None or m in only):  # no candidate (the isomer stage's fallback): counted at 0
            mols.append(Empty(m))
    obs = pd.read_parquet(FEATURES / f"{ds}_observations.parquet").set_index("molecule_id")
    d["positive_capable"] = obs.kept.reindex(d.index).fillna(0).gt(0)
    info = {"source": t.attrs.get("source"), "molecules": len(mols)}
    return d, mols, info


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


def reading(mols: list, d: pd.DataFrame, variant: str | None, w: float, joint: dict | None = None) -> pd.DataFrame:
    """Reciprocal ranks of every molecule (library conditions) under the new score; variant None: the default set."""
    rows = []
    for m in mols:
        if isinstance(m, Molecule):
            new = m.score.copy()
            if joint is not None:
                new = new_joint(m, variant, joint)
            elif variant is not None and w != 0:
                new = new + w * m.term(variant)
            pl = m.places(new)
        else:
            pl = m.places()
        reach = bool(d.at[m.id, "reachable"])
        rows.append((m.id, *[rr(pl[x]) if (reach or x == "nolib") else 0.0 for x in CONDS], pl["nolib"]))
    return pd.DataFrame(rows, columns=["molecule_id", *CONDS, "place_nolib"]).set_index("molecule_id")


def check_reproduction(d: pd.DataFrame, mols: list) -> dict:
    diff = 0
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        pl = m.places(m.score)
        for c in CONDS:
            ref = d.at[m.id, f"place_{BASE}_{c}"]
            mine = pl[c]
            beyond = np.isnan(mine) or mine > 100  # the reading holds each molecule's best 100 only
            if not ((beyond and (pd.isna(ref) or ref > 100)) or mine == ref):
                diff += 1
    return {"molecules": len(mols), "places_that_differ": diff}


# ------------------------------------------------------------------------------------------------- the fits

def comparison_set(m: Molecule):
    """The rows of the answer's comparison set (fit.comparison_sets): the shortlisted candidates of the answer's formula
    and class; None when the answer is not shortlisted or is alone in its set."""
    a = np.flatnonzero(m.acc & m.short)
    if len(a) != 1 or m.annotated is None:
        return None
    a = int(a[0])
    s = np.flatnonzero(m.short & (m.fk == m.fk[a]) & (m.annotated == m.annotated[a]))
    if len(s) < 2:
        return None
    return s, int(np.flatnonzero(s == a)[0])


def fit_weights(mols: list, variant: str, free: bool) -> dict:
    """The conditional log likelihood fit (fit.py's): the answer's log probability within its comparison set under a
    softmax of the offset plus the weighted terms, every set weighing the same, L2 1e-4. Held: the default set's score
    is the offset and only w is fitted; free: f, l and an are fitted with w (the offset is the score without them)."""
    from scipy.optimize import minimize
    Xs, offs, ans, lens = [], [], [], []
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        cs = comparison_set(m)
        if cs is None:
            continue
        s, a = cs
        cols = [m.term(variant)[s]]
        off = m.score[s]
        if free:
            cols = [m.raw["raw_frag"][s], m.raw["raw_loss"][s], m.raw["raw_ana"][s]] + cols
            off = off - np.nan_to_num(m.raw["fragment"][s]) - np.nan_to_num(m.raw["analogue"][s])
        X = np.nan_to_num(np.stack(cols, 1))
        Xs.append(X), offs.append(off), ans.append(a), lens.append(len(s))
    if not Xs:
        return {"sets": 0}
    X, off = np.concatenate(Xs), np.concatenate(offs)
    lens = np.array(lens)
    seg = np.r_[0, np.cumsum(lens)[:-1]]
    ai = seg + np.array(ans)
    wt = np.full(len(seg), 1.0 / len(seg))
    row_w = np.repeat(wt, lens)
    target = (X[ai] * wt[:, None]).sum(0)

    def loss(w):
        z = X @ w + off
        top = np.maximum.reduceat(z, seg)
        e = np.exp(z - np.repeat(top, lens))
        total = np.add.reduceat(e, seg)
        ll = (wt * (z[ai] - top - np.log(total))).sum()
        grad = target - X.T @ (row_w * e / np.repeat(total, lens))
        return -ll + L2 * (w @ w), -grad + 2 * L2 * w

    r = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    names = ["f", "l", "an", "w"] if free else ["w"]
    out = {n: float(x) for n, x in zip(names, r.x)}
    out["sets"] = int(len(seg))
    out["mean_log_probability"] = round(-float(loss(r.x)[0]), 4)
    out["mean_log_probability_at_0"] = round(-float(loss(np.zeros(X.shape[1]) if not free else np.r_[DEFAULT_FLA, 0.0])[0]), 4)
    return out


DEFAULT_FLA = np.array([3.0212, -0.1639, 2.2037])  # the default set's f, l and an (checked against weights.COMBINER in main)


def new_joint(m: Molecule, variant: str, joint: dict) -> np.ndarray:
    """The score with f, l and an replaced by the joint fit's and the term added. The capture's raw_frag, raw_loss and
    raw_ana are the stage's scorer values (centred by the stage): fragment = f raw_frag + l raw_loss, analogue = an raw_ana."""
    new = m.score - np.nan_to_num(m.raw["fragment"]) - np.nan_to_num(m.raw["analogue"])
    new = new + joint["f"] * np.nan_to_num(m.raw["raw_frag"]) + joint["l"] * np.nan_to_num(m.raw["raw_loss"]) + joint["an"] * np.nan_to_num(m.raw["raw_ana"])
    return new + joint["w"] * m.term(variant)


# ------------------------------------------------------------------------------------------------- inside the formula

def within_formula(mols: list, variants: list) -> dict:
    """Each term alone inside the answer's formula (the shortlisted candidates of the answer's formula, at least two):
    the answer's place (ties count half), the share first, and the Spearman correlation of the term with the ranker's
    cosine and with GLACIER's cosine over those candidates (the median over molecules)."""
    from scipy.stats import spearmanr
    res = {}
    cols = {"ranker cosine": "raw_cosine", "GLACIER cosine": "raw_glacier", "fragment": "raw_frag", "analogue": "raw_ana"}
    data = {k: [] for k in list(cols) + variants}
    corr = {v: {"ranker cosine": [], "GLACIER cosine": []} for v in variants}
    sizes = []
    for m in mols:
        if not isinstance(m, Molecule) or not m.has_term:
            continue
        a = np.flatnonzero(m.acc & m.short)
        if len(a) != 1:
            continue
        a = int(a[0])
        s = np.flatnonzero(m.short & (m.fk == m.fk[a]))
        if len(s) < 2:
            continue
        sizes.append(len(s))

        def place(v):
            v = np.nan_to_num(v[s], nan=-np.inf)
            va = v[np.flatnonzero(s == a)[0]]
            return 1 + float((v > va).sum()) + 0.5 * float((v == va).sum() - 1)
        for k, c in cols.items():
            data[k].append(place(m.raw[c]))
        for v in variants:
            tv = m.term(v)
            data[v].append(place(tv))
            for k, c in (("ranker cosine", "raw_cosine"), ("GLACIER cosine", "raw_glacier")):
                x, y = tv[s], m.raw[c][s]
                ok = np.isfinite(y)
                if ok.sum() >= 3 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0:
                    corr[v][k].append(spearmanr(x[ok], y[ok]).statistic)
    for k, pl in data.items():
        pl = np.array(pl)
        res[k] = {"molecules": int(len(pl)), "median_place": float(np.median(pl)) if len(pl) else None,
                  "share_first": round(float((pl == 1).mean()), 4) if len(pl) else None,
                  "mean_reciprocal_place": round(float((1 / pl).mean()), 4) if len(pl) else None}
        if k in corr:
            res[k]["spearman_median"] = {c: round(float(np.median(x)), 3) if x else None for c, x in corr[k].items()}
    res["_candidates_in_the_formula_median"] = float(np.median(sizes)) if sizes else None
    return res


# ------------------------------------------------------------------------------------------------- development

def variants_all() -> list:
    return [f"{m}|{p}|{s}" for m in MEASURES for p in POOLINGS for s in SCALES]


def dev_population():
    data, checks = {}, {}
    for ds in DEV:
        d = molecules(ds)
        sel = d.fold.isin(FOLDS)
        if ds == "public_natural_products":
            sel &= ~d.trained_on
        d, mols, info = load(ds, only=set(d.index[sel]))
        checks[ds] = {**check_reproduction(d, mols), **info}
        data[ds] = (d, mols)
        log(f"{ds}: {len(mols)} molecules, reproduction {checks[ds]}")
    return data, checks


def paired(b, n):
    from pipeline.results.isomer_rank.scripts.evaluation_refit import paired as p
    return p(np.asarray(b, float), np.asarray(n, float))


def subsets(d: pd.DataFrame, ids) -> dict:
    dd = d.loc[ids]
    pos = dd.positive_capable.to_numpy()
    seen = dd.mist_seen.to_numpy()
    return {"every": np.ones(len(dd), bool), "MIST never saw": ~seen, "MIST saw": seen, "positive-capable": pos,
            "positive-capable, MIST never saw": pos & ~seen}


def cmd_development(a) -> None:
    from pipeline.isomer_rank import weights as W
    st = W.COMBINER["ranker-glacier-fragments-analogues"]
    assert np.allclose([st["f"], st["l"], st["an"]], DEFAULT_FLA), "the default set's f, l and an changed"
    data, checks = dev_population()
    allm = [(ds, m) for ds, (d, mols) in data.items() for m in mols]
    dmap = {ds: d for ds, (d, _) in data.items()}
    unseen = [m for ds, m in allm if not dmap[ds].at[m.id, "mist_seen"]]
    seenm = [m for ds, m in allm if dmap[ds].at[m.id, "mist_seen"]]
    fold_of = {m.id: dmap[ds].at[m.id, "fold"] for ds, m in allm}
    rec = {"tree": str(TREE), "view": VIEW, "reproduction": checks, "population": {}, "variants": {}}
    if RECORD.exists():
        old = json.loads(RECORD.read_text())
        rec.update({k: old[k] for k in ("chosen", "external", "stress") if k in old})
    for ds, (d, mols) in data.items():
        ids = [m.id for m in mols]
        dd = d.loc[ids]
        rec["population"][ds] = {"molecules": len(ids), "MIST never saw": int((~dd.mist_seen).sum()), "positive-capable": int(dd.positive_capable.sum()),
                                 "positive-capable, MIST never saw": int((dd.positive_capable & ~dd.mist_seen).sum()),
                                 "comparison sets (fit), MIST never saw": int(sum(1 for m in mols if isinstance(m, Molecule) and not d.at[m.id, "mist_seen"] and m.has_term and comparison_set(m) is not None)),
                                 "comparison sets (fit), MIST saw": int(sum(1 for m in mols if isinstance(m, Molecule) and d.at[m.id, "mist_seen"] and m.has_term and comparison_set(m) is not None))}
    log(f"population {json.dumps(rec['population'])}")
    variants = variants_all()
    rec["within_formula"] = {"MIST never saw": within_formula(unseen, variants), "MIST saw": within_formula(seenm, variants)}
    log("within formula done")
    base = pd.concat([reading(mols, d, None, 0.0) for ds, (d, mols) in data.items()])
    pops = {"unseen": unseen, "all": unseen + seenm}
    ids = base.index
    dall = pd.concat([d for d, _ in data.values()]).loc[ids]

    def readings(new: pd.DataFrame) -> dict:
        out = {}
        for ds, (d, mols) in data.items():
            ii = [m.id for m in mols]
            out[ds] = {k: {c: paired(base.loc[ii, c].to_numpy()[s], new.loc[ii, c].to_numpy()[s]) for c in ("noref", "twins")} for k, s in subsets(d, ii).items()}
        out["pooled"] = {k: {c: paired(base.loc[ids, c].to_numpy()[s], new.loc[ids, c].to_numpy()[s]) for c in ("noref", "twins")} for k, s in subsets(dall, ids).items()}
        return out

    for v in variants:
        t0 = time.time()
        res = {"fit (MIST saw)": fit_weights(seenm, v, free=False)}
        for pop, pm in pops.items():
            fit = fit_weights(pm, v, free=False)
            w = fit["w"]
            new = pd.concat([reading(mols, d, v, w) for ds, (d, mols) in data.items()]).loc[ids]
            # cross-fitted: w fitted on the other folds' molecules of the fit population, read on the fold (every molecule)
            cross, wf = [], {}
            for f in FOLDS:
                fw = fit_weights([m for m in pm if fold_of[m.id] != f], v, free=False).get("w", 0.0)
                wf[f] = round(fw, 4)
                for ds, (d, mols) in data.items():
                    cross.append(reading([m for m in mols if fold_of[m.id] == f], d, v, fw))
            cross = pd.concat(cross).loc[ids]
            res[pop] = {"fit": fit, "at_w": readings(new), "cross_fitted": {"w_by_fold": wf, **readings(cross)["pooled"]}}
        rec["variants"][v] = res
        msg = []
        for pop in pops:
            r_, cf = res[pop], res[pop]["cross_fitted"]
            msg.append(f"[{pop}-fit w {r_['fit']['w']:.3f}: cross-fitted noref every {cf['every']['noref']['difference']:+.4f} {cf['every']['noref']['interval']}, "
                       f"MIST never saw {cf['MIST never saw']['noref']['difference']:+.4f} {cf['MIST never saw']['noref']['interval']}, "
                       f"MIST saw {cf['MIST saw']['noref']['difference']:+.4f}]")
        log(f"{v}: " + " ".join(msg) + f" ({time.time() - t0:.0f} s)")
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
    # the joint fit (f, l, an free with w) for the best three variants of each fit population by its cross-fitted noref gain
    rec["joint"] = {}
    for pop, pm in pops.items():
        order = sorted(variants, key=lambda v: -rec["variants"][v][pop]["cross_fitted"]["every" if pop == "all" else "MIST never saw"]["noref"]["difference"])
        rec[f"ranking_{pop}_fit"] = order
        rec["joint"][pop] = {}
        for v in order[:3]:
            j = fit_weights(pm, v, free=True)
            new = pd.concat([reading(mols, d, v, 0.0, joint=j) for ds, (d, mols) in data.items()]).loc[ids]
            rec["joint"][pop][v] = {"fit": j, **readings(new)["pooled"]}
            x = rec["joint"][pop][v]
            log(f"joint {pop} {v}: {json.dumps({k: round(y, 3) for k, y in j.items() if isinstance(y, float)})} noref every {x['every']['noref']['difference']:+.4f} "
                f"never saw {x['MIST never saw']['noref']['difference']:+.4f} saw {x['MIST saw']['noref']['difference']:+.4f}")
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    v = rec["variants"][a.variant]
    rec["chosen"] = {"variant": a.variant, "fit_population": a.fit, "w": round(float(v[a.fit]["fit"]["w"]), 4) if a.w is None else float(a.w), "why": a.why}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen {rec['chosen']}")


def _strata_reading(d, mols, v, w, strata_of) -> dict:
    b, n = reading(mols, d, None, 0.0), reading(mols, d, v, w)
    dd = d.loc[b.index]
    out = {}
    for lab, sel in strata_of(dd).items():
        out[lab] = {c: paired(b[c].to_numpy()[sel], n.loc[b.index, c].to_numpy()[sel]) for c in ("twins", "noref")}
    return out


def cmd_stress(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    d = molecules(STRESS)
    sel = d.fold.isin(FOLDS) & ~d.trained_on
    d, mols, info = load(STRESS, only=set(d.index[sel]))
    chk = check_reproduction(d, mols)

    def strata(dd):
        pos = dd.positive_capable.to_numpy()
        return {"every": np.ones(len(dd), bool), "annotated answers": (dd.klass == "annotated").to_numpy(),
                "PubChem-only answers": (dd.klass == "pubchem_only").to_numpy(),
                "PubChem-only answers, MIST never saw": ((dd.klass == "pubchem_only") & ~dd.mist_seen).to_numpy(),
                "annotated answers, MIST never saw": ((dd.klass == "annotated") & ~dd.mist_seen).to_numpy(), "positive-capable": pos}
    rec["stress"] = {"reproduction": {**chk, **info}, "variant": ch["variant"], "w": ch["w"], **_strata_reading(d, mols, ch["variant"], ch["w"], strata)}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec["stress"], default=float)[:3000])


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    first = rec.get("external")
    if first and not a.recount:
        raise SystemExit("the external check was read already: the first reading counts")
    if first and first["variant"] != ch["variant"]:
        raise SystemExit("a recount reads the variant of the first count only")
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "variant": ch["variant"], "w": ch["w"]}
    if first:  # bookkeeping: the same variant counted again after a correction; the first count is kept beside it
        rec["external"]["recount"] = {"why": a.why, "first_count": first.get("first_count", first)}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for ds in EXTERNAL:
        d, mols, info = load(ds)
        chk = check_reproduction(d, mols)

        def strata(dd, ds=ds):
            never = (~dd.trained_on & dd.reachable & dd.no_reference_left).to_numpy()
            pos = dd.positive_capable.to_numpy()
            ms = ~dd.mist_seen.to_numpy()
            out = {"whole dataset": np.ones(len(dd), bool), "whole dataset, MIST never saw": ms, "whole dataset, positive-capable": pos}
            if ds == "casmi2022_transfer":
                key = never & (dd.klass == "annotated").to_numpy()
                pub = never & (dd.klass == "pubchem_only").to_numpy()
                out = {"key row: never seen, no reference spectrum left, annotated answer": key,
                       "PubChem-only answers of the same stratum": pub,
                       "the whole stratum (never seen, no reference spectrum left)": never, **out,
                       "key row, positive-capable": key & pos, "key row, MIST never saw": key & ms,
                       "key row, positive-capable, MIST never saw": key & pos & ms,
                       "PubChem-only answers of the stratum, positive-capable": pub & pos,
                       "PubChem-only answers of the stratum, MIST never saw": pub & ms}
            return out
        rec["external"][ds] = {"reproduction": {**chk, **info}, **_strata_reading(d, mols, ch["variant"], ch["w"], strata)}
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
    key = rec["external"]["casmi2022_transfer"]["key row: never seen, no reference spectrum left, annotated answer"]["twins"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key["difference"], 4), round(0.409 + 0.57 * key["difference"], 4)]}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec["external"], default=float)[:4000])



def fmt(x: dict) -> str:
    if not x or not x.get("n"):
        return "no molecule"
    lo, hi = x["interval"]
    return f"{x['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products, never seen by the ranker", "pooled": "the three, pooled"}


def disp(v: str) -> str:
    """A variant's name for a table cell ("tani19|score|raw" -> "tani19, score, raw": a bare "|" would split the cell)."""
    return v.replace("|", ", ")


def cmd_page(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    v = rec["variants"][ch["variant"]]
    pop = rec["population"]
    wf = rec["within_formula"]
    L = [f"# MIST's predicted fingerprint as a ranking term (17 November 2026)", "", "**The result.** " + a.summary, ""]
    L += ["## The term", "",
          "MIST (`pipeline/mist`, the MIST 2026 release's `mist_msg_aug` checkpoint; public weights trained on public data, permitted by "
          "[other_data.md](../../../other_data.md), \"MIST 2026 release\") predicts 4,096 fingerprint bit probabilities from one [M+H]+ or [M+Na]+ "
          "spectrum under a precursor formula. For each of a molecule's shortlisted candidates (the default set's first 100 by the ranker's score) "
          "the term compares the prediction under the candidate's own formula with the candidate's binary Morgan fingerprint (radius 2, 4,096 bits, "
          "as MIST was trained), and is centred within the formula over its shortlisted candidates (the equal centring of the fragment and analogue "
          "terms). A molecule without a positive [M+H]+ or [M+Na]+ spectrum gets no term. The new score is the default set's score plus w times the "
          "term; every other weight is held.", "",
          "Variants (24): the measure (`cos` the cosine of the prediction and the bits; `tani` the Tanimoto of the bits predicted above 0.5; "
          "`tani19` the same above the checkpoint's calibrated threshold 0.1879; `ll` the Bernoulli log likelihood, clipped at 1e-7; `ll3` clipped "
          "at 1e-3; `llconf` over the bits predicted at p <= 0.1 or p >= 0.9), the pooling over the molecule's spectra (`pred` the mean prediction "
          "scored; `score` each spectrum scored, the scores averaged) and the scale (`raw` centred; `std` centred and divided by the standard "
          "deviation within the formula). w is fitted by fit.py's conditional log likelihood: the answer within its comparison set (the shortlisted "
          "candidates of its formula and class), the default set's score the offset, every set weighing the same, L2 1e-4.", "",
          "The harness (`scripts/mist_term.py`) re-orders every candidate of the default set's library-off run (the per-candidate capture of the "
          "loss decomposition, `scripts/mist_term_capture.py`; for GNPS timsTOF stress the run's best 100) and assembles the library conditions as "
          "`pipeline_readings.py` does. At w = 0 it gives every place of the reading in the branch `pubchem-only-share`: "
          f"{sum(x['places_that_differ'] for x in rec['reproduction'].values())} places differ over the "
          f"{sum(x['molecules'] for x in rec['reproduction'].values()):,} development molecules"
          + (f", {sum(rec['external'][d]['reproduction']['places_that_differ'] for d in EXTERNAL)} on the external check" if "external" in rec else "")
          + (f" and {rec['stress']['reproduction']['places_that_differ']} on the stress set" if "stress" in rec else "") + ".", "",
          "## Exposure: MIST saw most development molecules", "",
          "MIST was trained on MassSpecGym, which holds most of the development molecules (the exposure audit of the enumerate-and-score branch, "
          "`build/isomer_search/exposure/exposure.parquet`).", "",
          "| development molecules (folds 0 to 4) | molecules | MIST never saw | with a positive spectrum | both | comparison sets for the fit: MIST never saw / saw |",
          "|---|---:|---:|---:|---:|---|"]
    for ds, x in pop.items():
        L.append(f"| {NAMES[ds]} | {x['molecules']} | {x['MIST never saw']} | {x['positive-capable']} | {x['positive-capable, MIST never saw']} | "
                 f"{x['comparison sets (fit), MIST never saw']} / {x['comparison sets (fit), MIST saw']} |")
    tot = {k: sum(x[k] for x in pop.values()) for k in next(iter(pop.values()))}
    L.append(f"| total | {tot['molecules']} | {tot['MIST never saw']} | {tot['positive-capable']} | {tot['positive-capable, MIST never saw']} | "
             f"{tot['comparison sets (fit), MIST never saw']} / {tot['comparison sets (fit), MIST saw']} |")
    L += ["", f"{tot['comparison sets (fit), MIST never saw']} molecules that neither MIST nor the ranker saw can enter the fit: fewer than the 100 "
          "the enumerate-and-score design registered as the least population for a claim on unseen molecules. Both fits are read below.", "",
          "## Each measure alone inside the answer's formula", "",
          f"The answer's place among the shortlisted candidates of its formula (median {wf['MIST never saw']['_candidates_in_the_formula_median']:.0f} "
          "candidates when MIST never saw the molecule; ties count half), by each term alone, and the median over molecules of the term's Spearman "
          "correlation with the ranker's cosine and with GLACIER's cosine over those candidates (pooling `score`, the scale changes nothing inside a "
          "formula).", "",
          "| term | MIST never saw: median place | first | mean 1/place | Spearman with the ranker / GLACIER | MIST saw: median place | first | mean 1/place | Spearman |",
          "|---|---:|---:|---:|---|---:|---:|---:|---|"]
    u, s_ = wf["MIST never saw"], wf["MIST saw"]
    L.append(f"| (molecules) | {u['ranker cosine']['molecules']} | | | | {s_['ranker cosine']['molecules']} | | | |")
    for k in ["ranker cosine", "GLACIER cosine", "fragment", "analogue"] + [f"{m}|score|raw" for m in MEASURES] + ["cos|pred|raw", "ll|pred|raw"]:
        x, y = u[k], s_[k]
        sp = lambda z: f"{z['spearman_median']['ranker cosine']:.2f} / {z['spearman_median']['GLACIER cosine']:.2f}" if "spearman_median" in z else ""
        L.append(f"| {disp(k)} | {x['median_place']:g} | {x['share_first']:.3f} | {x['mean_reciprocal_place']:.3f} | {sp(x)} | {y['median_place']:g} | "
                 f"{y['share_first']:.3f} | {y['mean_reciprocal_place']:.3f} | {sp(y)} |")
    L += ["", "On the molecules MIST never saw, MIST's term alone places the answer about as well as the ranker's and GLACIER's cosines, and is only "
          "weakly correlated with them. On the molecules it saw it places the answer first more than half the time: it remembers them.", "",
          "## The full score on the development folds", "",
          "Each variant with w fitted on the development molecules MIST never saw (\"unseen fit\") and on every development molecule (\"all fit\"). "
          "Gains are MRR@25 under no reference (every reference spectrum of the molecule hidden), paired by molecule against the default set, "
          "cross-fitted by fold (w fitted on four folds, read on the fifth), with a 95 % bootstrap interval over molecules.", "",
          "| variant | unseen fit: w | gain, every molecule | gain, MIST never saw | all fit: w | gain, every molecule | gain, MIST never saw | gain, MIST saw |",
          "|---|---:|---|---|---:|---|---|---|"]
    for name in variants_all():
        x = rec["variants"][name]
        uu, aa = x["unseen"], x["all"]
        L.append(f"| {disp(name)}{' (chosen)' if name == ch['variant'] else ''} | {uu['fit']['w']:.3f} | {fmt(uu['cross_fitted']['every']['noref'])} | "
                 f"{fmt(uu['cross_fitted']['MIST never saw']['noref'])} | {aa['fit']['w']:.3f} | {fmt(aa['cross_fitted']['every']['noref'])} | "
                 f"{fmt(aa['cross_fitted']['MIST never saw']['noref'])} | {fmt(aa['cross_fitted']['MIST saw']['noref'])} |")
    L += ["", "Fitted on the molecules MIST never saw, every variant's w is negative (nil for the log likelihoods, whose scale is large), and the "
          "term then loses on the molecules MIST saw. Fitted on every molecule, w is large and the gain comes from the molecules MIST saw; on those "
          "it never saw, the gain is within noise of 0 either way. With f, l and an fitted together with w (the record's `joint`), no reading "
          "improves on the fits of w alone.", "",
          f"**The chosen variant**: `{disp(ch['variant'])}`, w = {ch['w']:g} (the all fit). Why: {ch['why']}.", "",
          "| molecules | n | no reference | board-like (twins hidden) |", "|---|---:|---|---|"]
    for ds in list(NAMES):
        for k in ("every", "MIST never saw", "MIST saw", "positive-capable, MIST never saw"):
            x = v["all"]["at_w"][ds][k]
            L.append(f"| {NAMES[ds]}, {k} | {x['noref']['n']} | {fmt(x['noref'])} | {fmt(x['twins'])} |")
    L += ["", "(At the full-population w, not cross-fitted; the cross-fitted rows are in the variants' table.)", ""]
    if "stress" in rec:
        st = rec["stress"]
        L += ["## The guard: GNPS timsTOF stress", "",
              "The development datasets hold one PubChem-only answer, so the chosen variant was also read, before the external check, on GNPS timsTOF "
              "stress's molecules of folds 0 to 4 that the ranker never saw (read, not fitted; from the run's best 100 per molecule):", "",
              "| GNPS timsTOF stress, never seen by the ranker | n | board-like | no reference |", "|---|---:|---|---|"]
        for k, x in st.items():
            if isinstance(x, dict) and "twins" in x:
                L.append(f"| {k} | {x['twins']['n']} | {fmt(x['twins'])} | {fmt(x['noref'])} |")
        L.append("")
    if "external" in rec and "casmi2022_transfer" in rec["external"]:
        ex = rec["external"]
        L += ["## The external check (read once)", "",
              f"The chosen variant at w = {ch['w']:g}, paired by molecule against the default set, board-like (twins hidden):", "",
              "| CASMI 2022 transfer | n | default set | with the term | difference | rise / fall |", "|---|---:|---:|---:|---|---|"]
        for lab, x in ex["casmi2022_transfer"].items():
            if isinstance(x, dict) and "twins" in x:
                y = x["twins"]
                L.append(f"| {lab} | {y['n']} | {y.get('base', float('nan')):.4f} | {y.get('new', float('nan')):.4f} | {fmt(y)} | {y.get('higher', 0)} / {y.get('lower', 0)} |")
        for lab, x in ex["casmi2017"].items():
            if isinstance(x, dict) and "twins" in x:
                y = x["twins"]
                L.append(f"| CASMI 2017, {lab} | {y['n']} | {y.get('base', float('nan')):.4f} | {y.get('new', float('nan')):.4f} | {fmt(y)} | {y.get('higher', 0)} / {y.get('lower', 0)} |")
        L += ["", f"The forecast: the board has moved by 0.26 to 0.57 of the key row's gain, so {ex['forecast']['range'][0]:.3f} to "
              f"{ex['forecast']['range'][1]:.3f} against 0.409; differences under 0.03 on the board are noise.", ""]
    L += a.tail.split("\\n") if a.tail else []
    PAGE.write_text("\n".join(L) + "\n")
    log(f"wrote {PAGE}")


SET = "ranker-glacier-fragments-analogues-mist"


def cmd_weights(a) -> None:
    """The named set SET: the default set's block (its weights and constants unchanged) with MIST's term at the chosen
    variant's w, written from the record (no number typed) by fit.write_weights_py; the default set stays the default."""
    from pipeline.isomer_rank import fingerprint_term, weights as W
    from pipeline.isomer_rank.fit import write_weights_py
    from pipeline.mist import CHECKPOINT_SHA256
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    m, p, sc = ch["variant"].split("|")
    if (m, p, sc) != ("tani19", "score", "raw"):
        raise SystemExit(f"the stage computes tani19|score|raw only (fingerprint_term.py), not {ch['variant']}")
    assert TANI_THRESHOLD == fingerprint_term.THRESHOLD
    base = "ranker-glacier-fragments-analogues"
    block = {k: v for k, v in W.COMBINER[base].items() if k != "provenance"}
    block.update({"mi": ch["w"], "mist_sha256": CHECKPOINT_SHA256, "mist_threshold": fingerprint_term.THRESHOLD, "mist_measure": fingerprint_term.MEASURE,
                  "mist_pooling": fingerprint_term.POOLING})
    fit = rec["variants"][ch["variant"]][ch["fit_population"]]["fit"]
    block["provenance"] = {
        "fitted_by": "pipeline/results/isomer_rank/scripts/mist_term.py development (MIST's term w by the conditional log likelihood of fit.py, "
                     f"the default set's score the offset, every other weight held as {base}'s)",
        "written_by": "pipeline/results/isomer_rank/scripts/mist_term.py weights (from the record: nothing fitted, no number typed)",
        "record": "pipeline/results/isomer_rank/mist_term.json", "date": time.strftime("%Y-%m-%d"), "extends_the_set": base,
        "variant": ch["variant"], "fit_population": ch["fit_population"], "comparison_sets": fit["sets"],
        "molecules": "the natural-product development datasets' molecules of folds 0 to 4 (Public natural products: those the ranker never saw), "
                     "whose answer is in the shortlist with at least one other candidate of its formula and class; MIST saw most of them, so w is inflated",
        "why": ch["why"], "decision": "none: a candidate set, not the default (the default set and its output are unchanged)"}
    write_weights_py({SET: block})
    log(f"wrote the set {SET}: mi {ch['w']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("development")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True)
    s.add_argument("--fit", choices=("unseen", "all"), required=True, help="the fit population whose w is taken")
    s.add_argument("--w", type=float)
    s.add_argument("--why", required=True)
    sub.add_parser("stress")
    sub.add_parser("weights")
    s = sub.add_parser("page")
    s.add_argument("--summary", required=True)
    s.add_argument("--tail", default="", help="more sections, as markdown (\\n for a new line)")
    s = sub.add_parser("external")
    s.add_argument("--recount", action="store_true", help="count the chosen variant again after a correction (the first count is kept)")
    s.add_argument("--why", default="")
    a = ap.parse_args()
    {"development": cmd_development, "choose": cmd_choose, "stress": cmd_stress, "external": cmd_external, "weights": cmd_weights, "page": cmd_page}[a.cmd](a)


if __name__ == "__main__":
    main()
