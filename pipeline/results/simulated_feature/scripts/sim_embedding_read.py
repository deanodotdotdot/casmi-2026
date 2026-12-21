"""The reading of the simulated-spectrum embedding term (17 November 2026; the embeddings: sim_embedding.py).

The term of a shortlisted candidate i of a molecule (its first 100 by the ranker's score, library off):

    term(i) = sum over the molecule's spectra s of w_s * cos(q_s, e_i(s)) / sum w_s

q_s the query spectrum's embedding by the ranker's spectrum tower (the cosine cache's query vectors), e_i(s) the same
tower's embedding of GLACIER's simulated [M+H]+ spectrum of candidate i, presented by the variant (sim_embedding.py:
energy 35 eV, `unknown` or the query's own; for a negative-mode spectrum the simulation as it is or moved by -2 protons
with the adduct token [M-H]-), w_s the ranker's adduct weights over the spectra with peaks ("ranker" pooling), or the
same over the spectra GLACIER's term compares only ("glacier"), or the cosine against the weighted mean of the query
embeddings ("mean"). A candidate outside the shortlist, or of a molecule without a spectrum the pooling reads, has no
term (0).

The new score is the default set's score (ranker-glacier-fragments-analogues) + db * cosine + dc * GLACIER's cosine
+ w * term (and in the control df * frag + dl * loss + dan * ana, equal-centred), the weights fitted by the conditional
log-likelihood of fit.py's evidence fit: a softmax over the answer's comparison set (the shortlisted candidates of the
answer's formula and class), the default score the offset, the molecules that neither the ranker nor GLACIER saw;
cross-fitted on folds 0 to 4. The harness reads the default set's every-candidate capture of each dataset (the loss
decomposition's capture.py, library off), adds the term, orders every candidate (ties by the default order) and
assembles the library conditions as pipeline_readings.py does (formula-only's promoted candidates first). With every
weight 0 it gives the reading's places.

  .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding_read.py development
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding_read.py guard
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding_read.py external
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.results.isomer_rank.scripts.evaluation_refit import paired  # noqa: E402
from pipeline.results.simulated_feature.scripts import sim_embedding as E  # noqa: E402

RESULTS = ROOT / "pipeline" / "results" / "simulated_feature"
RECORD = RESULTS / "sim_embedding.json"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
CUT = 25
CONDS = ("nolib", "twins", "noref")
SHORTLISTED = 100


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(E.TREE / ds / E.VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


def query(ds: str, ids: set) -> pd.DataFrame:
    """The molecule's query spectra in the cosine cache's order, with their embedding row, adduct weight, whether GLACIER's
    term compares them, their polarity and their energy list."""
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import contrastive as C
    from pipeline.isomer_rank import simulated as SIM
    s = E.query_table(ds)
    s["row"] = np.arange(len(s))
    rec = json.loads((E.COSINES / ds / "record.json").read_text())
    sp = pq.read_table(rec["spectra"]["path"], columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    assert len(sp) == len(s) and (sp.molecule_id.values == s.molecule_id.values).all(), ds
    s["comparable"] = [SIM.comparable(mz, it, p, norm_adduct(a)) is not None if norm_adduct(a) in SIM.FAMILY else False
                       for a, p, mz, it in zip(sp.adduct, sp.precursor_mz, sp.ms2_mzs, sp.ms2_normalized_intensities)]
    s["w"] = C.adduct_weights(s.adduct.tolist())
    s["negative"] = s.adduct.str.endswith("-")
    s["has_peaks"] = s.n_peaks > 0
    return s[s.molecule_id.isin(ids)].reset_index(drop=True)


VARIANTS = {  # name: (energy, negative-mode handling, pooling)
    "35 eV, as is, ranker pooling": ("mh35", "asis", "ranker"),
    "35 eV, negative moved, ranker pooling": ("mh35", "moved", "ranker"),
    "unknown energy, as is, ranker pooling": ("mhunk", "asis", "ranker"),
    "unknown energy, negative moved, ranker pooling": ("mhunk", "moved", "ranker"),
    "query's energy, as is, ranker pooling": ("qe", "asis", "ranker"),
    "query's energy, negative moved, ranker pooling": ("qe", "moved", "ranker"),
    "35 eV, as is, GLACIER's spectra": ("mh35", "asis", "glacier"),
    "35 eV, negative moved, GLACIER's spectra": ("mh35", "moved", "glacier"),
    "35 eV, as is, mean query": ("mh35", "asis", "mean"),
    "35 eV, negative moved, mean query": ("mh35", "moved", "mean"),
}


class Data:
    """One dataset's molecules: every candidate of the default set's capture (or the first 100 rows of its run, for a
    dataset without a capture), the shortlisted rows' embedding rows per job, the query vectors."""

    def __init__(self, ds: str, jobs: list[str]):
        from pipeline.evaluation import catalog
        self.ds = ds
        self.mol = E.molecules(ds)
        cand = pd.read_parquet(E.OUT / f"{ds}_candidates.parquet")
        self.ids = sorted(set(cand.molecule_id)) if len(cand) else []
        sel = set(E.selected(ds))
        self.ids_all = sorted(sel)
        cap = E.capture(ds)
        cols = ["molecule_id", "key", "formula_key", "annotated", "score", "rank", "shortlisted", "raw_cosine", "raw_glacier", "raw_frag", "raw_loss", "raw_ana", "fragment", "analogue", "simulated", "spectral"]
        if cap is not None:
            a = pq.read_table(cap, columns=cols, filters=[("molecule_id", "in", list(sel))]).to_pandas()
            self.exact = True
        else:  # the first 100 rows by the default score; the shortlisted rows among them are those with GLACIER's value
            a = pq.read_table(E.TREE / ds / E.VIEW / f"isomer_rank_{E.BASE}_nolib" / "ranked.parquet",
                              columns=["molecule_id", "key", "formula_key", "score", "rank", "simulated", "spectral", "fragment", "analogue"]).to_pandas()
            a = a[a.molecule_id.isin(sel)]
            a["shortlisted"] = a.simulated.notna()
            from pipeline.isomer_rank.combiner import resolve
            wt = resolve("ranker-glacier-fragments-analogues")
            a["raw_cosine"], a["raw_glacier"] = a.spectral / wt["b"], a.simulated / wt["c"]
            for k in ("raw_frag", "raw_loss", "raw_ana", "annotated"):
                a[k] = np.nan
            self.exact = False
        a = a.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)
        self.n_rows = len(a)
        cand = cand.reset_index().rename(columns={"index": "erow"})
        a = a.merge(cand[["molecule_id", "key", "erow"]], on=["molecule_id", "key"], how="left")
        assert not (a.shortlisted & a.erow.isna()).any(), f"{ds}: a shortlisted candidate without an embedding row"
        self.a = a
        self.acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        self.prom = {c: promoted(ds, c) for c in ("twins", "noref")}
        self.q = query(ds, sel)
        self.Q = np.load(E.COSINES / ds / "query_vectors.npy")
        z = np.load(E.OUT / f"{ds}_peaks.npz")
        self.job_rows = {j: z[j] for j in ("mh35", "mhunk", "neg35", "qe")}
        self.qe_energy = z["qe_energy"]
        self.energies = [tuple(e) for e in json.loads((E.OUT / f"{ds}_energies.json").read_text())]
        self.emb = {}
        for j in jobs:
            e = E.embeddings(ds, j)
            if e is not None:
                self.emb[j] = e
        self.n_cand = len(cand)

    def job_index(self, job: str) -> dict:
        """candidate row -> embedding row of the job (for qe: (candidate row, energy id) -> row)."""
        r = self.job_rows[job]
        if job == "qe":
            return {(int(i), int(e)): k for k, (i, e) in enumerate(zip(r, self.qe_energy))}
        return {int(i): k for k, i in enumerate(r)}

    def term(self, variant: tuple) -> np.ndarray | None:
        """The term of every row of self.a (0 off the shortlist); None when an embedding the variant needs is missing."""
        energy, neg, pool = variant
        need = {energy} | ({"neg35"} if neg == "moved" and self.q.negative.any() else set())
        if any(j not in self.emb for j in need):
            return None
        out = np.zeros(len(self.a))
        idx = {j: self.job_index(j) for j in need}
        q = self.q
        for m, g in self.a[self.a.shortlisted].groupby("molecule_id", sort=False):
            qs = q[q.molecule_id == m]
            use = qs.has_peaks.to_numpy() if qs.has_peaks.any() else np.ones(len(qs), bool)
            if pool == "glacier":
                use = qs.comparable.to_numpy()
            qs = qs[use]
            if len(qs) == 0:
                continue
            er = g.erow.to_numpy(np.int64)
            acc = np.zeros(len(g))
            for _, s in qs.iterrows():
                if s.negative and neg == "moved":
                    e = self.emb["neg35"][[idx["neg35"][i] for i in er]]
                elif energy == "qe":
                    eid = self.energies.index(tuple(s.energy))
                    e = self.emb["qe"][[idx["qe"][(i, eid)] for i in er]]
                else:
                    e = self.emb[energy][[idx[energy][i] for i in er]]
                acc += float(s.w) * (e @ self.Q[int(s.row)])
            den = float(qs.w.sum())
            if pool == "mean":
                den = float(np.linalg.norm((qs.w.to_numpy()[:, None] * self.Q[qs.row.to_numpy()]).sum(0)))
            out[g.index.to_numpy()] = acc / den
        return out


class Places:
    """Each molecule's candidates and what the places need, for scores given as arrays over self.a's rows."""

    def __init__(self, d: Data):
        self.d = d
        a = d.a
        self.groups = {}
        keys = a.key.to_numpy(object)
        mids = a.molecule_id.to_numpy(object)
        starts = np.flatnonzero(np.r_[True, mids[1:] != mids[:-1]])
        ends = np.r_[starts[1:], len(a)]
        for s, e in zip(starts, ends):
            m = mids[s]
            acc = d.acc.get(m, set())
            isacc = np.array([k in acc for k in keys[s:e]], bool)
            prom = {}
            for c in ("twins", "noref"):
                first = d.prom[c].get(m, [])
                pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
                fs = set(first)
                prom[c] = (len(first), pa_, np.array([k in fs for k in keys[s:e]], bool))
            self.groups[m] = (s, e, isacc, prom)

    def places(self, score: np.ndarray, ids=None) -> pd.DataFrame:
        rows = []
        for m in (self.d.ids_all if ids is None else ids):
            if m not in self.groups:
                rows.append((m, np.nan, np.nan, np.nan))
                continue
            s, e, isacc, prom = self.groups[m]
            sc = score[s:e]
            idx = np.arange(e - s)
            out = []
            for cond in CONDS:
                if cond == "nolib":
                    P, pa_, mask = 0, None, np.zeros(e - s, bool)
                else:
                    P, pa_, mask = prom[cond]
                if pa_ is not None:
                    out.append(float(pa_))
                    continue
                cand = np.flatnonzero(isacc & ~mask)
                if len(cand) == 0:
                    out.append(np.nan)
                    continue
                keep = ~mask
                best = min(int((keep & ((sc > sc[a_]) | ((sc == sc[a_]) & (idx < a_)))).sum()) for a_ in cand)
                out.append(float(P + 1 + best))
            rows.append((m, *out))
        return pd.DataFrame(rows, columns=["molecule_id", *CONDS]).set_index("molecule_id")


def rr(places: pd.DataFrame, d: Data) -> pd.DataFrame:
    out = pd.DataFrame(index=places.index)
    reach = d.mol.reachable.reindex(places.index).fillna(False).to_numpy()
    for c in CONDS:
        p = places[c].to_numpy()
        r = np.where(p <= CUT, 1.0 / np.where(p > 0, p, 1), 0.0)
        r[~(p <= CUT)] = 0.0
        if c != "nolib":
            r = np.where(reach, r, 0.0)
        out[c] = r
        out[f"hit_{c}"] = np.where((p <= CUT) & (reach if c != "nolib" else True), 1.0, 0.0)
    return out


def check_reproduction(d: Data, places: pd.DataFrame) -> dict:
    diff, n = 0, 0
    for m in places.index:
        for c in CONDS:
            ref = d.mol.at[m, f"place_{E.BASE}_{c}"]
            mine = places.at[m, c]
            n += 1
            same = (pd.isna(ref) or ref > 100) and (np.isnan(mine) or mine > 100) or mine == ref
            if d.exact is False and not (pd.isna(ref) or ref > 100):
                same = mine == ref
            diff += 0 if same else 1
    return {"molecules": len(places), "places_compared": n, "places_that_differ": diff}


# ---------------------------------------------------------------------------------------------------- the fit

def design(d: Data, term: np.ndarray) -> dict:
    a = d.a
    s = a.shortlisted.to_numpy()
    X = {"b": a.raw_cosine.fillna(0.0).to_numpy(np.float64),
         "c": np.where(s & a.simulated.notna().to_numpy(), a.raw_glacier.fillna(0.0).to_numpy(np.float64), 0.0),
         "w": term}
    if d.exact:
        X["f"], X["l"], X["an"] = (np.where(s, a[k].fillna(0.0).to_numpy(np.float64), 0.0) for k in ("raw_frag", "raw_loss", "raw_ana"))  # the scorers' values, centred
    return X


def comparison_sets(d: Data, eligible: set) -> pd.DataFrame:
    """The rows of each eligible molecule's comparison set: the shortlisted candidates of the answer's formula and class;
    a molecule whose answer is not shortlisted, or is alone in its set, has none."""
    a = d.a
    rows = []
    for m, g in a[a.shortlisted & a.molecule_id.isin(eligible)].groupby("molecule_id", sort=False):
        acc = d.acc.get(m, set())
        isans = g.key.isin(acc).to_numpy()
        if isans.sum() != 1:
            continue  # no answer shortlisted (or two keys accepted: none in these sets)
        r = g.iloc[int(np.flatnonzero(isans)[0])]
        s = g[(g.formula_key == r.formula_key) & (g.annotated == r.annotated)]
        if len(s) < 2:
            continue
        rows.append(pd.DataFrame({"molecule_id": m, "row": s.index.to_numpy(), "is_answer": s.key.isin(acc).to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["molecule_id", "row", "is_answer"])


def fit_cll(sets: list, names: list) -> dict:
    """The increments of the weights `names` maximising the mean log-probability of the answer within its set under a
    softmax of the default score plus the weighted terms (fit.py's Candidates.maximise)."""
    from pipeline.isomer_rank.fit import Candidates
    X = np.concatenate([np.column_stack([x[n] for n in names]) for x, _, _ in sets])
    off = np.concatenate([o for _, o, _ in sets])
    isans = np.concatenate([i for _, _, i in sets])
    mid = np.concatenate([np.full(len(i), k) for k, (_, _, i) in enumerate(sets)])
    seg = np.flatnonzero(np.r_[True, mid[1:] != mid[:-1]])
    lens = np.diff(np.r_[seg, len(mid)])
    ans = np.flatnonzero(isans)
    r = Candidates.maximise(X, off, ans, seg, lens, np.full(len(seg), 1.0 / len(seg)))
    return {n: float(x) for n, x in zip(names, r.x)} | {"sets": int(len(seg)), "converged": bool(r.success)}


def molecule_sets(d: Data, X: dict, eligible: set) -> dict:
    """{molecule: (X rows of its set by name, offset, is_answer)}."""
    cs = comparison_sets(d, eligible)
    out = {}
    sc = d.a.score.to_numpy(np.float64)
    for m, g in cs.groupby("molecule_id", sort=False):
        r = g.row.to_numpy()
        out[m] = ({n: v[r] for n, v in X.items()}, sc[r], g.is_answer.to_numpy())
    return out


FITS = {"b, c and w": ["b", "c", "w"], "w alone (b, c held)": ["w"], "control: b and c without the term": ["b", "c"], "control: b, c, w, f, l, an": ["b", "c", "w", "f", "l", "an"],
        "control without the term: b, c, f, l, an": ["b", "c", "f", "l", "an"]}


def eligible(d: Data) -> set:
    m = d.mol
    glacier_seen = m.in_massspecgym_any_split.fillna(False).astype(bool)
    return set(m.index[~m.trained_on & ~glacier_seen & m.fold.isin(["0", "1", "2", "3", "4"])])


def new_score(d: Data, X: dict, w: dict) -> np.ndarray:
    s = d.a.score.to_numpy(np.float64).copy()
    for n, v in w.items():
        if n in X and isinstance(v, float):
            s += v * X[n]
    return s


def within_formula(d: Data, term: np.ndarray, ids=None) -> dict:
    """The term alone among the shortlisted candidates of the answer's formula: the answer's place by each term (ties
    against the answer) and the rank correlation of the term with the ranker's and GLACIER's cosines there."""
    from scipy.stats import spearmanr
    a = d.a
    cols = {"the new term": term, "the ranker's cosine": a.raw_cosine.to_numpy(np.float64), "GLACIER's cosine": a.raw_glacier.to_numpy(np.float64),
            "the analogue term": a.raw_ana.to_numpy(np.float64)}
    pl = {k: [] for k in cols}
    sizes = []
    rho = {"ranker's cosine": [], "GLACIER's cosine": []}
    sel = a.shortlisted if ids is None else a.shortlisted & a.molecule_id.isin(set(ids))
    for m, g in a[sel].groupby("molecule_id", sort=False):
        acc = d.acc.get(m, set())
        isans = g.key.isin(acc).to_numpy()
        if isans.sum() != 1:
            continue
        r = g.iloc[int(np.flatnonzero(isans)[0])]
        s = g[g.formula_key == r.formula_key]
        if len(s) < 2:
            continue
        ix = s.index.to_numpy()
        ai = int(np.flatnonzero(s.key.isin(acc).to_numpy())[0])
        sizes.append(len(s))
        for k, v in cols.items():
            x = np.nan_to_num(v[ix], nan=0.0)
            pl[k].append(1 + int((x > x[ai]).sum()) + int(((x == x[ai]).sum()) - 1))
        if len(s) >= 5:
            t = term[ix]
            for k, c in (("ranker's cosine", cols["the ranker's cosine"]), ("GLACIER's cosine", cols["GLACIER's cosine"])):
                cc = np.nan_to_num(c[ix])
                if np.std(t) > 0 and np.std(cc) > 0:
                    rho[k].append(spearmanr(t, cc)[0])
    out = {"molecules": len(pl["the new term"])}
    for k, v in pl.items():
        v = np.asarray(v)
        out[k] = {"median_place": float(np.median(v)) if len(v) else None, "share_first": round(float((v == 1).mean()), 4) if len(v) else None,
                  "mrr": round(float((1 / v).mean()), 4) if len(v) else None}
    n = np.asarray(sizes, np.float64)
    if len(n):
        out["random order"] = {"median_set_size": float(np.median(n)), "share_first": round(float((1 / n).mean()), 4),
                               "mrr": round(float(np.mean([np.mean(1 / np.arange(1, k + 1)) for k in n.astype(int)])), 4)}
    out["spearman_median"] = {k: round(float(np.median(v)), 3) if v else None for k, v in rho.items()}
    out["spearman_sets"] = len(rho["ranker's cosine"])
    return out


def against_winner(d: Data, term: np.ndarray) -> dict:
    """Of the molecules whose answer is shortlisted but not first by the default score (library off), the share where a
    term scores the answer above the default's first candidate: the new term, the ranker's cosine, GLACIER's cosine."""
    a = d.a
    out = {"the new term": [], "the ranker's cosine": [], "GLACIER's cosine": []}
    for m, g in a[a.shortlisted].groupby("molecule_id", sort=False):
        isans = g.key.isin(d.acc.get(m, set())).to_numpy()
        if isans.sum() != 1:
            continue
        top, ans = g.index[int(np.argmax(g.score.to_numpy()))], g.index[int(np.flatnonzero(isans)[0])]
        if top == ans:
            continue
        out["the new term"].append(term[ans] > term[top])
        out["the ranker's cosine"].append(a.raw_cosine[ans] > a.raw_cosine[top])
        out["GLACIER's cosine"].append(np.nan_to_num(a.raw_glacier[ans]) > np.nan_to_num(a.raw_glacier[top]))
    return {"molecules": len(out["the new term"]), **{k: round(float(np.mean(v)), 4) if v else None for k, v in out.items()}}


# ---------------------------------------------------------------------------------------------------- the commands

def load_dev(jobs) -> dict:
    out = {}
    for ds in DEV:
        t0 = time.time()
        d = Data(ds, jobs)
        p = Places(d)
        base = p.places(d.a.score.to_numpy(np.float64))
        out[ds] = (d, p, base)
        log(f"{ds}: {len(d.ids_all)} molecules, {d.n_rows:,} rows, embeddings {sorted(d.emb)}, reproduction {check_reproduction(d, base)} ({time.time() - t0:.0f} s)")
    return out


def cmd_development(a) -> None:
    data = load_dev(["mh35", "mhunk", "neg35", "qe"])
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    rec["reproduction"] = {ds: check_reproduction(d, base) for ds, (d, p, base) in data.items()}
    rec["development"] = {}
    per = []
    for vname, v in VARIANTS.items():
        terms = {ds: d.term(v) for ds, (d, p, base) in data.items()}
        if any(t is None for ds, t in terms.items() if ds != "timsbench_plant_standards") or terms["enveda_natural_products"] is None:
            log(f"{vname}: embeddings missing, skipped")
            continue
        for ds in terms:
            if terms[ds] is None:
                terms[ds] = np.zeros(len(data[ds][0].a))
        t0 = time.time()
        res = {"variant": list(v), "within_formula": {}, "fits": {}}
        X = {ds: design(data[ds][0], terms[ds]) for ds in data}
        sets = {ds: molecule_sets(data[ds][0], X[ds], eligible(data[ds][0])) for ds in data}
        for ds in data:
            d = data[ds][0]
            neg = d.q.groupby("molecule_id").negative.any()
            gs = d.mol.in_massspecgym_any_split.fillna(False).astype(bool)
            res["within_formula"][ds] = {"every molecule": within_formula(d, terms[ds]),
                                         "positive mode only": within_formula(d, terms[ds], set(neg.index[~neg])),
                                         "with a negative-mode spectrum": within_formula(d, terms[ds], set(neg.index[neg])),
                                         "GLACIER never saw": within_formula(d, terms[ds], set(gs.index[~gs]))}
            res.setdefault("answer_above_the_default_first", {})[ds] = against_winner(d, terms[ds])
        for fname, names in FITS.items():
            full = fit_cll([s for ds in data for s in sets[ds].values()], names)
            by_fold, frames = {}, []
            for f in ["0", "1", "2", "3", "4"]:
                train = [s for ds in data for m, s in sets[ds].items() if data[ds][0].mol.at[m, "fold"] != f]
                wf = fit_cll(train, names)
                by_fold[f] = {k: round(x, 4) if isinstance(x, float) else x for k, x in wf.items()}
                for ds, (d, p, base) in data.items():
                    ids = [m for m in d.ids_all if d.mol.at[m, "fold"] == f]
                    if not ids:
                        continue
                    new = p.places(new_score(d, X[ds], wf), ids)
                    r0, r1 = rr(base.loc[ids], d), rr(new, d)
                    neg = d.q.groupby("molecule_id").negative.any().reindex(ids).fillna(False).to_numpy()
                    frames.append(pd.DataFrame({"dataset": ds, "molecule_id": ids, "fold": f, "klass": d.mol.klass.reindex(ids).to_numpy(), "negative": neg,
                                                "glacier_seen": d.mol.in_massspecgym_any_split.reindex(ids).fillna(False).astype(bool).to_numpy(),
                                                **{f"base_{c}": r0[c].to_numpy() for c in ("noref", "twins", "hit_noref", "hit_twins")},
                                                **{f"new_{c}": r1[c].to_numpy() for c in ("noref", "twins", "hit_noref", "hit_twins")}}))
            t = pd.concat(frames, ignore_index=True)
            t["variant"], t["fit"] = vname, fname
            per.append(t)
            rd = {}
            groups = {**{ds: t.dataset == ds for ds in data}, "pooled": pd.Series(True, index=t.index)}
            groups.update({f"{g} | GLACIER never saw": sel & ~t.glacier_seen for g, sel in list(groups.items())})
            groups.update({"Enveda | negative mode": (t.dataset == "enveda_natural_products") & t.negative,
                           "Enveda | positive mode only": (t.dataset == "enveda_natural_products") & ~t.negative,
                           "pooled | negative mode": t.negative, "pooled | positive mode only": ~t.negative})
            for g, sel in groups.items():
                sel = np.asarray(sel, bool)
                rd[g] = {c: paired(t.loc[sel, f"base_{c}"].to_numpy(), t.loc[sel, f"new_{c}"].to_numpy()) for c in ("noref", "twins")}
            res["fits"][fname] = {"all_folds": {k: round(x, 4) if isinstance(x, float) else x for k, x in full.items()}, "by_fold": by_fold, "cross_fitted": rd}
        rec["development"][vname] = res
        f0 = res["fits"]["b, c and w"]
        log(f"{vname} ({time.time() - t0:.0f} s): weights {f0['all_folds']}; Enveda noref {f0['cross_fitted']['enveda_natural_products']['noref'].get('difference')} "
            f"{f0['cross_fitted']['enveda_natural_products']['noref'].get('interval')}, twins {f0['cross_fitted']['enveda_natural_products']['twins'].get('difference')}; "
            f"pooled noref {f0['cross_fitted']['pooled']['noref'].get('difference')} {f0['cross_fitted']['pooled']['noref'].get('interval')}; "
            f"within formula {json.dumps(res['within_formula']['enveda_natural_products']['every molecule'])}")
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
    (ROOT / "build" / "simulated_feature" / "sim_embedding").mkdir(parents=True, exist_ok=True)
    pd.concat(per).to_parquet(E.OUT / "development_per_molecule.parquet")
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def read_one(ds: str, v: tuple, weights: dict, strata_of, control: dict | None = None) -> dict:
    """The paired reading of one dataset under `weights` against the default set, by stratum; with `control` (other
    weights) also that reading, and the difference between the two (what `weights` adds to `control`)."""
    d = Data(ds, sorted({v[0], "neg35"}))
    p = Places(d)
    base = p.places(d.a.score.to_numpy(np.float64))
    chk = check_reproduction(d, base)
    term = d.term(v)
    if term is None:
        raise SystemExit(f"{ds}: embeddings missing for {v}")
    X = design(d, term)
    new = p.places(new_score(d, X, weights))
    r0, r1 = rr(base, d), rr(new, d)
    out = {"reproduction": chk, "exact": d.exact}
    if control is not None:
        rc = rr(p.places(new_score(d, X, control)), d)
        out["control"] = {"weights": control, "board-like (twins hidden)": {}, "the term's own part (with it against the control)": {}}
        for s_, sel in strata_of(d, base.index).items():
            out["control"]["board-like (twins hidden)"][s_] = paired(r0.twins.to_numpy()[sel], rc.twins.to_numpy()[sel])
            out["control"]["the term's own part (with it against the control)"][s_] = paired(rc.twins.to_numpy()[sel], r1.twins.to_numpy()[sel])
    for cond, lab in (("twins", "board-like (twins hidden)"), ("noref", "no reference")):
        out[lab] = {}
        for s, sel in strata_of(d, base.index).items():
            x = paired(r0[cond].to_numpy()[sel], r1[cond].to_numpy()[sel])
            h = paired(r0[f"hit_{cond}"].to_numpy()[sel], r1[f"hit_{cond}"].to_numpy()[sel])
            out[lab][s] = {**x, "hit25": {k: h.get(k) for k in ("base", "new", "difference", "interval")}}
    by_mode = {}
    neg = d.q.groupby("molecule_id").negative.any().reindex(base.index).fillna(False).to_numpy().astype(bool)
    for lab, sel in (("negative mode", neg), ("positive mode only", ~neg)):
        by_mode[lab] = paired(r0.twins.to_numpy()[sel], r1.twins.to_numpy()[sel])
    out["by_mode_board_like"] = by_mode
    return out


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    res = rec["development"][a.variant]["fits"][a.fit]
    rec["chosen"] = {"variant": a.variant, "spec": rec["development"][a.variant]["variant"], "fit": a.fit, "weights": res["all_folds"], "why": a.why}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen {rec['chosen']}")


def weights_of(ch: dict) -> dict:
    return {k: float(v) for k, v in ch["weights"].items() if k in ("b", "c", "w", "f", "l", "an")}


def cmd_guard(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    ds = "gnps_timstof_stress"
    w = {k: v for k, v in weights_of(ch).items() if k in ("w", "b", "c")}  # no capture: the first 100 rows only; b and c from their columns

    def strata(d, idx):
        k = d.mol.klass.reindex(idx).to_numpy()
        return {"PubChem-only answers": k == "pubchem_only", "annotated answers": k == "annotated", "both": np.ones(len(idx), bool)}
    rec["guard"] = {"weights_applied": w, "rows": "the default set's first 100 rows of each molecule (no capture of every candidate): approximate",
                    **read_one(ds, tuple(ch["spec"]), w, strata,
                               control={k: float(v) for k, v in rec["development"][ch["variant"]]["fits"]["control: b and c without the term"]["all_folds"].items() if k in ("b", "c")})}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec["guard"], default=float)[:3000])


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    if "external" in rec and not a.again:
        raise SystemExit("the external check was read already: the first reading counts")
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "variant": ch["variant"], "weights": ch["weights"],
                       **({"note": "the first attempt (17:02) stopped with an error in the count by mode before it wrote or printed any number; "
                                   "the same variant and weights were read again"} if a.again else {})}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))

    def strata(d, idx):
        m = d.mol.reindex(idx)
        never = (~m.trained_on & m.reachable & m.no_reference_left).to_numpy()
        return {"key row: never seen, no reference spectrum left, annotated answer": never & (m.klass == "annotated").to_numpy(),
                "PubChem-only answers of the same stratum": never & (m.klass == "pubchem_only").to_numpy(),
                "the whole stratum (never seen, no reference spectrum left)": never}
    for ds in a.datasets:
        def st(d, idx, ds=ds):
            if ds == "casmi2022_transfer":
                return strata(d, idx)
            return {"whole dataset": np.ones(len(idx), bool)}
        ctl = None
        if a.control:  # a second reading, said so: the same fit without the term, so that the term's own part is read
            ctl = {k: float(v) for k, v in rec["development"][ch["variant"]]["fits"]["control: b and c without the term"]["all_folds"].items() if k in ("b", "c")}
        rec["external"][ds] = read_one(ds, tuple(ch["spec"]), weights_of(ch), st, control=ctl)
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
        log(f"{ds}: {json.dumps(rec['external'][ds]['board-like (twins hidden)'], default=float)}")
    c = rec["external"].get("casmi2022_transfer")
    if c:
        key = c["board-like (twins hidden)"]["key row: never seen, no reference spectrum left, annotated answer"]["difference"]
        pub = c["board-like (twins hidden)"]["PubChem-only answers of the same stratum"]["difference"]
        rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                       "range": [round(0.409 + 0.26 * key, 4), round(0.409 + 0.57 * key, 4)],
                                       "manager_regression": {"what": "0.44 x key-row change + 0.63 x PubChem-only-row change: the manager's regression over the ten scored "
                                                              "pipelines, not the repository's rule", "board_change": round(0.44 * key + 0.63 * pub, 4)}}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("development")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True)
    s.add_argument("--fit", default="b, c and w")
    s.add_argument("--why", required=True)
    sub.add_parser("guard")
    s = sub.add_parser("external")
    s.add_argument("--datasets", nargs="+", default=["casmi2022_transfer"])
    s.add_argument("--again", action="store_true")
    s.add_argument("--control", action="store_true", help="also read the control fit (b and c without the term), as a second reading")
    a = ap.parse_args()
    {"development": cmd_development, "choose": cmd_choose, "guard": cmd_guard, "external": cmd_external}[a.cmd](a)


if __name__ == "__main__":
    main()
