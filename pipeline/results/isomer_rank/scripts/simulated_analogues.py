"""Relatives of the query among GLACIER's simulated spectra of the annotated structures (17 November 2026).

The analogue term finds library spectra that match the query under a mass shift and credits each shortlisted
candidate for its structural closeness to those library molecules. This script asks the same of a second library: the
831,357 annotated structures without a measured spectrum, each with GLACIER's simulated [M+H]+ spectrum
(pipeline/isomer_rank/simulated_reference.py builds it in the reference file's format). One more term, beside the
existing analogue term (unchanged), read from the default set's existing runs.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py search [--reference NAME] [--threads 8]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py development [--reference NAME]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py choose --variant LABEL --why TEXT
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py guard
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/simulated_analogues.py external        (once)

search       the analogue search (analogue.AnalogueIndex, every constant as the stage's) of every molecule of the
             populations below against the simulated reference file; per molecule two lists of the 100 best simulated
             relatives by the entropy similarity: from its positive-mode spectra, and from its negative-mode spectra
             moved +2 protons (GLACIER's makeshift for a negative spectrum: the simulation moved -2 protons)
development  every variant, its weight s fitted with every other weight held, cross-fitted by fold on folds 0 to 4
choose       records the chosen variant (CHOICE_RULE, written before any reading)
guard        GNPS timsTOF stress, never seen by the ranker, folds 0 to 4: 150 PubChem-only and 150 annotated answers
             (seed 0); read, never fitted on
external     once: CASMI 2022 transfer and CASMI 2017, the chosen variant (pure relatives), and the same variant with the
             candidate's own key allowed at the same weight (the form development cannot read fairly)

The term, for each candidate c among a molecule's shortlisted candidates (the default set's first 100 by the ranker's
score, library off), over its simulated relatives j (entropy similarity s_j, at least 4 matched peaks, neutral masses
within 200 Da):

    T[c, j]  the Morgan Tanimoto (radius 2, 2,048 bits); for j of c's own key: 1 ("own key allowed") or 0 ("pure
             relatives": the candidate's own simulation is GLACIER's own evidence again)
    K(c)     max_j s_j^3 T[c, j] (or the mean of the 3 or 5 largest; or with the substructure credit of the
             analogue-variants branch on the 5 best relatives: T = 1 when c contains j (query heavier) or j contains c
             (query lighter))
    sim(c)   log((0.05 + K(c)) / (0.05 + the mean of K over c's formula among the shortlisted candidates)): the equal
             centring, as the default set's analogue term
    score(c) = the default score(c) + s * sim(c)

The places reproduce the default set's reading from its runs (branch pubchem-only-share): the library-off run's
scores, a condition's library hits being formula-only's promoted candidates under it (as the batch-analogues harness).

Development answers are library molecules and so never in the simulated set; CASMI 2022 transfer's annotated answers
without a library spectrum mostly are. Only the pure form can be read fairly on development.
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

TREE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
SPECTRA = Path("/home/dean/mass-spec/build/evaluation_runs")
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
OUT = ROOT / "build" / "isomer_rank" / "simulated_analogues"
REFS = ROOT / "build" / "isomer_rank" / "simulated_reference"
REFERENCE = os.environ.get("SIM_REFERENCE", "MH_35eV_top50")
STRUCTURES = REFS / "structures.parquet"
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "simulated_analogues.json"
PROTON = 1.00727646688
CONDS = ("nolib", "twins", "noref")
CUT = 25
EPS = 0.05
POWER = 3
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
FOLDS = ["0", "1", "2", "3", "4"]
GUARD_EACH = 150
DEPTH = 100


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def per_molecule(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["glacier_seen"] = d.in_massspecgym_any_split.fillna(False).astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def population(ds: str) -> list:
    d = per_molecule(ds)
    if ds in DEV:
        sel = d.fold.isin(FOLDS)
        if ds == "public_natural_products":
            sel &= ~d.trained_on
        return sorted(d.index[sel])
    if ds == STRESS:
        d = d[d.fold.isin(FOLDS) & ~d.trained_on]
        rng = np.random.default_rng(0)
        out = []
        for k in ("pubchem_only", "annotated"):
            ids = sorted(d.index[d.klass == k])
            out += [ids[i] for i in np.sort(rng.choice(len(ids), min(GUARD_EACH, len(ids)), replace=False))]
        return sorted(out)
    return sorted(d.index)


# ------------------------------------------------------------------------------------------------------- the search

def query(ds: str, ids) -> dict:
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import analogue as A
    sp = pd.read_parquet(SPECTRA / ds / VIEW / "spectra" / "spectra.parquet", columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"])
    sp = sp[sp.molecule_id.isin(set(ids))].copy()
    sp["adduct"] = [norm_adduct(x) for x in sp.adduct]
    return A.molecule_spectra(sp)


def moved(spec: tuple) -> tuple:
    """A negative-mode query spectrum moved +2 protons, read as [M+H]+ (its neutral mass unchanged)."""
    mz, it, prec, mass, sign = spec
    return (mz + 2 * PROTON, it, prec + 2 * PROTON, mass, 1)


def cmd_search(a) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from pipeline.isomer_rank import analogue as A
    ref = REFS / a.reference
    index = A.AnalogueIndex(ref, log=log)
    out = OUT / a.reference
    out.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        t0 = time.time()
        ids = population(ds)
        specs = query(ds, ids)

        def one(mid):
            sp = specs.get(mid, [])
            pos = [s for s in sp if s[4] > 0]
            neg = [moved(s) for s in sp if s[4] < 0]
            res = {}
            for mode, ss in (("positive", pos), ("negative", neg)):
                res[mode] = index.analogues([index.search(s) for s in ss], DEPTH) if ss else A.Analogues.empty()
            return mid, res, len(pos), len(neg)

        rows = []
        modes = {}
        with ThreadPoolExecutor(a.threads) as ex:
            for mid, res, npos, nneg in ex.map(one, ids):
                modes[mid] = (npos, nneg)
                for mode, an in res.items():
                    for k, s, c, e, m, d in zip(an.key, an.sim, an.cos, an.ent, an.matched, an.shift):
                        rows.append((mid, mode, k, s, c, m, d))
        t = pd.DataFrame(rows, columns=["molecule_id", "mode", "key", "sim", "cos", "matched", "shift"])
        t.to_parquet(out / f"{ds}.parquet", index=False)
        pd.DataFrame([(m, *v) for m, v in modes.items()], columns=["molecule_id", "positive_spectra", "negative_spectra"]).to_parquet(out / f"{ds}_modes.parquet", index=False)
        n = sum(len(v) for v in specs.values())
        log(f"{ds}: {len(ids)} molecules, {n} spectra searched, {t.molecule_id.nunique()} with a relative ({time.time() - t0:.0f} s, {(time.time() - t0) / max(n, 1) * 1000:.1f} ms a spectrum on {a.threads} threads)")


# ------------------------------------------------------------------------------------------------------ the molecules

def ranked(ds: str, ids) -> pd.DataFrame:
    import pyarrow.parquet as pq
    run = TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"
    rec = json.loads((run / "record.json").read_text())
    assert rec["config"]["weights_set"] == BASE.replace("_", "-") and rec["input"].get("reference") is None, run
    r = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score", "analogue", "fragment", "simulated",
                                                       "promoted", "prior", "formula", "spectral"], filters=[("molecule_id", "in", sorted(ids))]).to_pandas()
    assert not r.promoted.any()
    return r.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


def classes(ds: str, ids) -> dict:
    """{(molecule_id, key): annotated} from the run's candidates (score.annotated: any annotation flag)."""
    import pyarrow.parquet as pq
    from pipeline.isomer_rank import score
    t = pq.read_table(TREE / ds / VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", *score.ANNOTATION_FLAGS],
                      filters=[("molecule_id", "in", sorted(ids))]).to_pandas()
    ann = score.annotated({f: t[f].to_numpy() for f in score.ANNOTATION_FLAGS})
    return dict(zip(zip(t.molecule_id, t.key), ann))


def promoted(ds: str, cond: str, ids) -> dict:
    import pyarrow.parquet as pq
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"],
                      filters=[("promoted", "=", True)]).to_pandas()
    r = r[r.molecule_id.isin(set(ids))].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


class Molecule:
    """One molecule's rows of the default set's library-off run (its first 100 by the default score). `acc` the
    accepted keys (places and the fit only)."""

    def __init__(self, mid, g: pd.DataFrame, acc: set, prom: dict, fps: np.ndarray, valid: np.ndarray, ann: np.ndarray, an_weight: float, c_weight: float):
        self.id = mid
        self.score = g.score.to_numpy(np.float64)
        self.ranker_score = (g.prior + g.formula + g.spectral).to_numpy(np.float64)
        self.with_glacier = self.ranker_score + np.nan_to_num(g.simulated.to_numpy(np.float64))
        self.spectral = g.spectral.to_numpy(np.float64)
        self.ana = g.analogue.to_numpy(np.float64) / an_weight
        self.glacier = g.simulated.to_numpy(np.float64) / c_weight
        self.short = g.simulated.notna().to_numpy() | (g.analogue.to_numpy() != 0) | (g.fragment.to_numpy() != 0)
        self.fk = g.formula_key.to_numpy()
        self.n = len(g)
        self.keys = g.key.to_numpy(object)
        self.smiles = g.smiles.tolist()
        self.acc = np.array([k in acc for k in self.keys], bool)
        self.ann = ann
        self.prom = {}
        for c in ("twins", "noref"):
            first = prom[c].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            self.prom[c] = (len(first), pa_, np.array([k in set(first) for k in self.keys], bool))
        self.fps, self.valid = fps, valid & self.short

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
    n = 0

    def __init__(self, mid):
        self.id = mid

    def places(self, new) -> dict:
        return {c: np.nan for c in CONDS}


def weights() -> tuple[float, float]:
    from pipeline.isomer_rank import weights as W
    s = W.COMBINER[BASE.replace("_", "-")]
    g = W.COMBINER["ranker-glacier"]
    return float(s["an"]), float(g["c"])


_FP = {}


def fingerprint(s):
    from pipeline.isomer_rank import analogue as A
    if s not in _FP:
        _FP[s] = A.fingerprint(s) if isinstance(s, str) and s else None
    return _FP[s]


def load(ds: str, ids) -> tuple:
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import analogue as A
    d = per_molecule(ds)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c, ids) for c in ("twins", "noref")}
    r = ranked(ds, ids)
    cl = classes(ds, ids)
    an_w, c_w = weights()
    mols = {}
    for m, g in r.groupby("molecule_id", sort=True):
        f = [fingerprint(s) for s in g.smiles]
        valid = np.array([x is not None for x in f], bool)
        fps = np.stack([x if x is not None else np.zeros(A.N_FP_BYTES, np.uint8) for x in f])
        ann = np.array([bool(cl.get((m, k), False)) for k in g.key], bool)
        mols[m] = Molecule(m, g, acc.get(m, set()), prom, fps, valid, ann, an_w, c_w)
    for m in ids:
        if m not in mols:
            mols[m] = Empty(m)
    return d, [mols[m] for m in ids]


def check_reproduction(d: pd.DataFrame, mols: list) -> dict:
    diff = 0
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        pl = m.places(m.score)
        for c in CONDS:
            ref = d.at[m.id, f"place_{BASE}_{c}"]
            mine = pl[c]
            if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref):
                diff += 1
    return {"molecules": len(mols), "places_that_differ": diff}


# ----------------------------------------------------------------------------------------------------------- the term

class Relatives:
    """The simulated relatives of a dataset's molecules (the search's lists) and their fingerprints."""

    def __init__(self, ds: str, reference: str = REFERENCE):
        self.t = pd.read_parquet(OUT / reference / f"{ds}.parquet")
        self.by = {k: g for k, g in self.t.groupby(["molecule_id", "mode"], sort=False)}
        self.modes = pd.read_parquet(OUT / reference / f"{ds}_modes.parquet").set_index("molecule_id")

    def of(self, mid: str, modes: str) -> pd.DataFrame:
        """The molecule's relatives: `positive` (its positive-mode spectra only) or `both` (and its negative-mode
        spectra moved +2 protons; a key found in both: its best similarity)."""
        parts = [self.by.get((mid, "positive"))]
        if modes == "both":
            parts.append(self.by.get((mid, "negative")))
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            return None
        g = pd.concat(parts) if len(parts) > 1 else parts[0]
        if len(parts) > 1:
            g = g.assign(a=g["shift"].abs()).sort_values(["sim", "a"], ascending=[False, True], kind="stable").drop_duplicates("key").drop(columns="a")
        return g


_STRUCT = None


def structures():
    global _STRUCT
    if _STRUCT is None:
        from pipeline.isomer_rank import analogue as A
        _STRUCT = A.Structures(STRUCTURES)
    return _STRUCT


_SUB = {}


def substructure_credit(m: Molecule, rel_smiles: list, shifts: np.ndarray) -> np.ndarray:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    def mol(s):
        if s not in _SUB:
            _SUB[s] = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        return _SUB[s]
    out = np.zeros((m.n, len(rel_smiles)))
    for k, (sj, sh) in enumerate(zip(rel_smiles, shifts)):
        mj = mol(sj)
        if mj is None:
            continue
        for i in np.flatnonzero(m.valid):
            mi = mol(m.smiles[i])
            if mi is None:
                continue
            if sh > 0.02:
                out[i, k] = mi.HasSubstructMatch(mj)
            elif sh < -0.02:
                out[i, k] = mj.HasSubstructMatch(mi)
    return out


def raw_K(m: Molecule, g: pd.DataFrame | None, v: dict) -> np.ndarray:
    """K of every row of the molecule under variant v (0 for a row outside the shortlist or unreadable)."""
    from pipeline.isomer_rank import analogue as A
    if g is None or not isinstance(m, Molecule) or not m.valid.any():
        return np.zeros(getattr(m, "n", 0))
    g = g[g.sim >= v.get("min_sim", 0.0)]
    if len(g) == 0:
        return np.zeros(m.n)
    fps, found = structures().of(g.key.to_numpy())
    T = A.tanimoto(m.fps, fps)
    T[:, ~found] = 0.0
    same = m.keys[:, None] == g.key.to_numpy(object)[None, :]
    T = np.where(same, 1.0 if v["own"] else 0.0, T)
    if v.get("sub"):
        top = np.arange(min(v["sub"], len(g)))
        st = structures()
        smi = [st_smiles(k) for k in g.key.to_numpy()[top]]
        Sc = substructure_credit(m, smi, g["shift"].to_numpy()[top])
        if not v["own"]:
            Sc = np.where(same[:, top], 0.0, Sc)
        T[:, top] = np.maximum(T[:, top], Sc)
    T[~m.valid] = 0.0
    X = T * g.sim.to_numpy(np.float64)[None, :] ** v.get("power", POWER)
    pool = v.get("pool", 1)
    if pool == 1:
        return X.max(1)
    return -np.sort(-X, axis=1)[:, :pool].mean(1) if X.shape[1] >= 1 else np.zeros(m.n)


_SMILES = None


def st_smiles(k: str):
    global _SMILES
    if _SMILES is None:
        import pyarrow.parquet as pq
        t = pq.read_table(STRUCTURES, columns=["molecule_key", "smiles"]).to_pandas()
        _SMILES = dict(zip(t.molecule_key, t.smiles))
    return _SMILES.get(k)


def centred(K: np.ndarray, m: Molecule) -> np.ndarray:
    out = np.zeros(m.n)
    for k in np.unique(m.fk):
        v = np.flatnonzero((m.fk == k) & m.valid)
        if len(v):
            out[v] = np.log(EPS + K[v]) - np.log(EPS + K[v].mean())
    return out


VARIANTS = {
    "base: best relative": {"pool": 1},
    "threshold 0.5": {"pool": 1, "min_sim": 0.5},
    "threshold 0.7": {"pool": 1, "min_sim": 0.7},
    "mean of best 3": {"pool": 3},
    "mean of best 5": {"pool": 5},
    "threshold 0.5, mean of best 3": {"pool": 3, "min_sim": 0.5},
    "substructure credit on 5 best, mean of best 3": {"pool": 3, "sub": 5},
    "similarity to the first power": {"pool": 1, "power": 1},
}
MODES = ("positive", "both")
# The rule of choice (written before any variant was read): among the pure-relatives variants (own key excluded: the
# only form development reads fairly), each with the negative-mode spectra skipped ("positive") or moved +2 protons
# ("both"), the largest mean of four cross-fitted gains: Enveda natural products no reference and board-like, the three
# development datasets pooled no reference and board-like; within 0.0005 the simpler variant (fewer settings; positive
# before both). The chosen variant then meets the guard (GNPS timsTOF stress, never seen, folds 0 to 4, 150 PubChem-only
# and 150 annotated answers, board-like): a loss whose interval lies below 0 on either is a warning, reported; the
# variant is not changed after it. If no variant's mean gain is above 0.001, the best is still read once on the external
# check and reported as no gain.
CHOICE_RULE = ("among the pure-relatives variants, the largest mean of four cross-fitted gains (Enveda natural products no reference and board-like; "
               "the three development datasets pooled, no reference and board-like); within 0.0005 the simpler variant (positive before both); the "
               "guard read after the choice, a warning reported, the choice not changed")


def fit_s(mols: list, terms: list, l2: float = 1e-4) -> float:
    """s by the conditional log-likelihood of the answer among the shortlisted candidates of its formula and class
    (fit.py's comparison sets), the default score the offset, every other weight held."""
    from scipy.optimize import minimize_scalar
    sets = []
    for m, t in zip(mols, terms):
        if not isinstance(m, Molecule) or not (m.acc & m.short).any():
            continue
        a = int(np.flatnonzero(m.acc & m.short)[0])
        sel = (m.fk == m.fk[a]) & (m.ann == m.ann[a]) & m.short
        if sel.sum() < 2:
            continue
        sets.append((m.score[sel], t[sel], int(np.flatnonzero(np.flatnonzero(sel) == a)[0])))

    def loss(w):
        L = 0.0
        for o, x, a in sets:
            z = o + w * x
            mx = z.max()
            L -= z[a] - mx - np.log(np.exp(z - mx).sum())
        return L / max(len(sets), 1) + l2 * w * w
    r = minimize_scalar(loss, bounds=(-5.0, 30.0), method="bounded")
    return float(r.x)


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


def reading(mols: list, d: pd.DataFrame, terms: list, w_of: list) -> pd.DataFrame:
    rows = []
    for m, t, w in zip(mols, terms, w_of):
        reach = bool(d.at[m.id, "reachable"])
        b = m.places(m.score) if isinstance(m, Molecule) else {c: np.nan for c in CONDS}
        n = m.places(m.score + w * t) if isinstance(m, Molecule) else b
        rows.append((m.id, *[rr(b[x]) if (reach or x == "nolib") else 0.0 for x in CONDS], *[rr(n[x]) if (reach or x == "nolib") else 0.0 for x in CONDS],
                     b["nolib"], n["nolib"]))
    return pd.DataFrame(rows, columns=["molecule_id", *[f"base_{c}" for c in CONDS], *[f"new_{c}" for c in CONDS], "place_base", "place_new"]).set_index("molecule_id")


def alone(mols: list, terms: list) -> dict:
    """The term alone inside the answer's formula (shortlisted candidates): the answer's median place (ties count half)
    and the share first, over the molecules with a non-zero term; beside it the existing analogue term and GLACIER's
    cosine on the same molecules; and the median per-molecule Spearman correlation of the term with each over the
    shortlisted candidates."""
    from scipy.stats import spearmanr
    out = {}
    places = {"term": [], "analogue term": [], "GLACIER cosine": []}
    first = {k: [] for k in places}
    rho_a, rho_g = [], []
    for m, t in zip(mols, terms):
        if not isinstance(m, Molecule) or not np.any(t != 0):
            continue
        s = m.valid
        if np.std(t[s]) > 0 and np.std(m.ana[s]) > 0:
            rho_a.append(spearmanr(t[s], m.ana[s]).statistic)
        gl = np.nan_to_num(m.glacier)
        if np.std(t[s]) > 0 and np.std(gl[s]) > 0:
            rho_g.append(spearmanr(t[s], gl[s]).statistic)
        if not (m.acc & s).any():
            continue
        a = int(np.flatnonzero(m.acc & s)[0])
        sel = np.flatnonzero((m.fk == m.fk[a]) & s)
        if len(sel) < 2:
            continue
        for lab, x in (("term", t), ("analogue term", m.ana), ("GLACIER cosine", gl)):
            xs, xa = x[sel], x[a]
            places[lab].append(1 + (xs > xa).sum() + 0.5 * ((xs == xa).sum() - 1))
            first[lab].append(bool((xs < xa).sum() == len(sel) - 1))
    for lab in places:
        out[lab] = {"median_place": float(np.median(places[lab])) if places[lab] else None, "share_first": round(float(np.mean(first[lab])), 3) if first[lab] else None}
    out["molecules"] = len(places["term"])
    out["spearman_with_analogue_term_median"] = round(float(np.median(rho_a)), 3) if rho_a else None
    out["spearman_with_glacier_cosine_median"] = round(float(np.median(rho_g)), 3) if rho_g else None
    return out


def paired(base, new) -> dict:
    from pipeline.results.isomer_rank.scripts.evaluation_refit import paired as p
    return p(np.asarray(base, float), np.asarray(new, float))


def dev_data(reference: str) -> dict:
    out = {}
    for ds in DEV:
        ids = population(ds)
        d, mols = load(ds, ids)
        out[ds] = {"d": d, "pop": mols, "rel": Relatives(ds, reference), "check": check_reproduction(d, mols)}
        log(f"{ds}: {len(mols)} molecules, reproduction {out[ds]['check']}")
    return out


def terms_of(x: dict, v: dict, modes: str) -> list:
    return [centred(raw_K(m, x["rel"].of(m.id, modes), v), m) if isinstance(m, Molecule) else np.zeros(0) for m in x["pop"]]


def run_variant(data: dict, v: dict, modes: str, w_fixed: float | None = None) -> tuple:
    T = {ds: terms_of(x, v, modes) for ds, x in data.items()}
    mols = [m for ds in data for m in data[ds]["pop"]]
    terms = [t for ds in data for t in T[ds]]
    fold = np.array([data[ds]["d"].at[m.id, "fold"] for ds in data for m in data[ds]["pop"]])
    gseen = np.array([bool(data[ds]["d"].at[m.id, "glacier_seen"]) for ds in data for m in data[ds]["pop"]])
    if w_fixed is None:
        ws = {}
        for f in FOLDS:
            tr = (fold != f) & ~gseen  # fitted on the molecules GLACIER never saw, as fit.py --glacier-runs
            ws[f] = fit_s([m for m, k in zip(mols, tr) if k], [t for t, k in zip(terms, tr) if k])
        w_all = fit_s([m for m, k in zip(mols, ~gseen) if k], [t for t, k in zip(terms, ~gseen) if k])
        w_of = [ws[f] for f in fold]
    else:
        ws, w_all, w_of = {}, w_fixed, [w_fixed] * len(mols)
    frames, i = [], 0
    for ds, x in data.items():
        n = len(x["pop"])
        r = reading(x["pop"], x["d"], T[ds], w_of[i:i + n])
        r["dataset"] = ds
        r["klass"] = x["d"].klass.reindex(r.index).to_numpy()
        r["glacier_seen"] = x["d"].glacier_seen.reindex(r.index).to_numpy()
        frames.append(r)
        i += n
    return T, pd.concat(frames), {"s_by_fold": ws, "s_all": w_all}


def summarise(t: pd.DataFrame) -> dict:
    out = {}
    groups = {**{ds: t.dataset == ds for ds in t.dataset.unique()}, "pooled": pd.Series(True, index=t.index)}
    for g, sel in groups.items():
        out[g] = {}
        for lab, s2 in (("every", sel), ("GLACIER never saw", sel & ~t.glacier_seen.astype(bool))):
            out[g][lab] = {c: paired(t.loc[s2, f"base_{c}"], t.loc[s2, f"new_{c}"]) for c in ("noref", "twins")}
    return out


def score4(res: dict) -> float:
    r = res["reading"]
    return float(np.mean([r["enveda_natural_products"]["every"]["noref"]["difference"], r["enveda_natural_products"]["every"]["twins"]["difference"],
                          r["pooled"]["every"]["noref"]["difference"], r["pooled"]["every"]["twins"]["difference"]]))


def rec_read() -> dict:
    return json.loads(RECORD.read_text()) if RECORD.exists() else {}


def rec_write(rec: dict) -> None:
    RECORD.write_text(json.dumps(rec, indent=1, default=float) + "\n")


def cmd_development(a) -> None:
    rec = rec_read()
    data = dev_data(a.reference)
    rec["reproduction"] = {ds: x["check"] for ds, x in data.items()}
    dev = rec.setdefault("development", {}).setdefault(a.reference, {})
    names = a.variants or list(VARIANTS)
    for lab in names:
        for modes in (a.modes or MODES):
            t0 = time.time()
            v = {**VARIANTS[lab], "own": False}
            T, t, w = run_variant(data, v, modes)
            res = {"variant": v, "modes": modes, **w, "reading": summarise(t), "alone": {ds: alone(data[ds]["pop"], T[ds]) for ds in data},
                   "share_with_relative": {ds: round(float(np.mean([np.any(x != 0) for x in T[ds]])), 3) for ds in data}}
            res["mean_of_four"] = round(score4(res), 5)
            key = f"{lab} | {modes}"
            dev[key] = res
            rec_write(rec)
            t.assign(variant=key).to_parquet(OUT / a.reference / f"dev_{len(dev):02d}.parquet")
            p, e = res["reading"]["pooled"]["every"], res["reading"]["enveda_natural_products"]["every"]
            log(f"{key}: s {w['s_all']:.3f} by fold {[round(x, 2) for x in w['s_by_fold'].values()]}; mean of four {res['mean_of_four']:+.4f}; pooled noref "
                f"{p['noref']['difference']:+.4f} {p['noref']['interval']} twins {p['twins']['difference']:+.4f} {p['twins']['interval']}; Enveda noref "
                f"{e['noref']['difference']:+.4f} {e['noref']['interval']} twins {e['twins']['difference']:+.4f}; alone Enveda {res['alone']['enveda_natural_products']} "
                f"({time.time() - t0:.0f} s)")


def cmd_choose(a) -> None:
    rec = rec_read()
    res = rec["development"][a.reference][a.variant]
    rec["chosen"] = {"label": a.variant, "reference": a.reference, "variant": res["variant"], "modes": res["modes"], "s": res["s_all"], "rule": CHOICE_RULE,
                     "why": a.why, "mean_of_four": res["mean_of_four"]}
    rec_write(rec)
    log(f"chosen {a.variant}, s {res['s_all']:.4f}")


def read_dataset(ds: str, ids, v: dict, modes: str, s: float, reference: str) -> tuple:
    d, mols = load(ds, ids)
    chk = check_reproduction(d, mols)
    rel = Relatives(ds, reference)
    x = {"pop": mols, "rel": rel}
    T = terms_of(x, v, modes)
    t = reading(mols, d, T, [s] * len(mols))
    dd = d.loc[t.index]
    t["klass"] = dd.klass.to_numpy()
    t["never"] = (~dd.trained_on & dd.reachable & dd.no_reference_left).to_numpy()
    t["has_term"] = [bool(np.any(x != 0)) for x in T]
    md = rel.modes.reindex(t.index).fillna(0)
    t["mode"] = np.where((md.positive_spectra > 0) & (md.negative_spectra > 0), "both", np.where(md.positive_spectra > 0, "positive only", "negative only"))
    return t, chk, d, mols, T


def strata_reading(t: pd.DataFrame, strata: dict) -> dict:
    out = {}
    for c, lab in (("twins", "board-like (twins hidden)"), ("noref", "no reference")):
        out[lab] = {s: paired(t.loc[sel, f"base_{c}"], t.loc[sel, f"new_{c}"]) for s, sel in strata.items()}
    return out


def cmd_guard(a) -> None:
    rec = rec_read()
    ch = rec["chosen"]
    ids = population(STRESS)
    t, chk, *_ = read_dataset(STRESS, ids, {**ch["variant"], "own": False}, ch["modes"], ch["s"], ch["reference"])
    rec["guard"] = {"reproduction": chk, "molecules": len(ids), **strata_reading(t, {"every": pd.Series(True, index=t.index), "annotated": t.klass == "annotated",
                                                                                     "PubChem-only": t.klass == "pubchem_only"})}
    rec_write(rec)
    for k, x in rec["guard"]["board-like (twins hidden)"].items():
        log(f"guard board-like {k}: {x}")
    for k, x in rec["guard"]["no reference"].items():
        log(f"guard no reference {k}: {x}")


def answer_in_simulated(ds: str, ids) -> pd.Series:
    """Per molecule: whether any accepted answer key is among the simulated structures."""
    from pipeline.evaluation import catalog
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    keys = set(structures().keys.tolist())
    return pd.Series({m: bool(acc.get(m, set()) & keys) for m in ids})


def cmd_external(a) -> None:
    rec = rec_read()
    ch = rec["chosen"]
    if "external" in rec:
        raise SystemExit("the external check was read already: the first reading counts")
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": ch["label"], "s": ch["s"]}
    rec_write(rec)
    for ds in EXTERNAL:
        ids = population(ds)
        rec["external"][ds] = {}
        for form, own in (("pure relatives (chosen)", False), ("own key allowed (same s, read once beside it)", True)):
            t, chk, *_ = read_dataset(ds, ids, {**ch["variant"], "own": own}, ch["modes"], ch["s"], ch["reference"])
            t["answer_simulated"] = answer_in_simulated(ds, t.index).reindex(t.index).to_numpy()
            every = pd.Series(True, index=t.index)
            strata = {"whole dataset": every}
            if ds == "casmi2022_transfer":
                key = t.never & (t.klass == "annotated")
                strata = {"key row: never seen, no reference spectrum left, annotated answer": key,
                          "PubChem-only answers of the same stratum": t.never & (t.klass == "pubchem_only"),
                          "the whole stratum (never seen, no reference spectrum left)": t.never, **strata,
                          "key row, answer in the simulated set": key & t.answer_simulated, "key row, answer not in the simulated set": key & ~t.answer_simulated}
                for mode in ("positive only", "negative only", "both"):
                    strata[f"key row, {mode}"] = key & (t["mode"] == mode)
                    strata[f"PubChem-only of the stratum, {mode}"] = t.never & (t.klass == "pubchem_only") & (t["mode"] == mode)
            else:
                strata.update({"answer in the simulated set": t.answer_simulated, "answer not in the simulated set": ~t.answer_simulated})
                for mode in ("positive only", "negative only", "both"):
                    strata[mode] = t["mode"] == mode
            rec["external"][ds][form] = {"reproduction": chk, "share_with_term": round(float(t.has_term.mean()), 3), **strata_reading(t, strata)}
            t.to_parquet(OUT / f"external_{ds}_{'own' if own else 'pure'}.parquet")
            rec_write(rec)
            for k, x in rec["external"][ds][form]["board-like (twins hidden)"].items():
                log(f"{ds} [{form}] board-like {k}: {x}")
    c22 = rec["external"]["casmi2022_transfer"]["pure relatives (chosen)"]["board-like (twins hidden)"]
    key = c22["key row: never seen, no reference spectrum left, annotated answer"]["difference"]
    pub = c22["PubChem-only answers of the same stratum"]["difference"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key, 4), round(0.409 + 0.57 * key, 4)],
                                   "manager_regression (not the repository's rule)": {"formula": "0.44 * key-row change + 0.63 * PubChem-only change",
                                                                                      "change": round(0.44 * key + 0.63 * pub, 4)}}
    rec_write(rec)
    log(json.dumps(rec["external"]["forecast"]))


def fit_general(mols: list, X_of, offset_of, l2: float = 1e-4) -> np.ndarray:
    """Weights of the columns X_of(m) (rows x k) by the conditional log-likelihood of the answer among the shortlisted
    candidates of its formula and class, with the offset offset_of(m)."""
    from scipy.optimize import minimize
    sets = []
    for m in mols:
        if not isinstance(m, Molecule) or not (m.acc & m.short).any():
            continue
        a = int(np.flatnonzero(m.acc & m.short)[0])
        sel = (m.fk == m.fk[a]) & (m.ann == m.ann[a]) & m.short
        if sel.sum() < 2:
            continue
        sets.append((offset_of(m)[sel], X_of(m)[sel], int(np.flatnonzero(np.flatnonzero(sel) == a)[0])))
    k = sets[0][1].shape[1]

    def loss(w):
        L = 0.0
        for o, x, a in sets:
            z = o + x @ w
            mx = z.max()
            L -= z[a] - mx - np.log(np.exp(z - mx).sum())
        return L / len(sets) + l2 * (w @ w)
    r = minimize(loss, np.zeros(k), method="L-BFGS-B")
    return r.x, len(sets)


def cmd_diagnose(a) -> None:
    """Why the fitted weight is negative while the term alone places the answer well: the term alone inside the
    answer's formula and class; the weight fitted with no offset, with the analogue term taken out of the offset, and
    jointly with the analogue term; and the simulated set's membership of the answer and of its decoys."""
    rec = rec_read()
    data = dev_data(a.reference)
    an_w, _ = weights()
    members = set(structures().keys.tolist())
    out = {}
    for lab in a.variants:
        v = {**VARIANTS[lab], "own": False}
        T = {ds: terms_of(x, v, "positive") for ds, x in data.items()}
        mols = [m for ds in data for m in data[ds]["pop"]]
        terms = [t for ds in data for t in T[ds]]
        gseen = np.array([bool(data[ds]["d"].at[m.id, "glacier_seen"]) for ds in data for m in data[ds]["pop"]])
        fm = [m for m, g in zip(mols, gseen) if not g]
        tt = {id(m): t for m, t in zip(mols, terms)}
        res = {}
        res["s, offset the ranker's score (prior, formula, ranker cosine)"] = fit_general(fm, lambda m: tt[id(m)][:, None], lambda m: m.ranker_score)[0].tolist()
        res["s, offset the ranker's score and GLACIER's term"] = fit_general(fm, lambda m: tt[id(m)][:, None], lambda m: m.with_glacier)[0].tolist()
        res["s, offset the prior and formula only"] = fit_general(fm, lambda m: tt[id(m)][:, None], lambda m: m.ranker_score - m.spectral)[0].tolist()
        from scipy.stats import spearmanr
        rho = [spearmanr(t[m.valid], m.spectral[m.valid]).statistic for m, t in zip(mols, terms) if isinstance(m, Molecule) and m.valid.sum() > 2 and np.std(t[m.valid]) > 0]
        res["spearman with the ranker's cosine, median over molecules"] = round(float(np.nanmedian(rho)), 3)
        res["s with no offset (the term alone)"] = fit_general(fm, lambda m: tt[id(m)][:, None], lambda m: np.zeros(m.n))[0].tolist()
        res["s, offset the default score"] = fit_general(fm, lambda m: tt[id(m)][:, None], lambda m: m.score)[0].tolist()
        res["(an, s) jointly, offset without the analogue term"] = fit_general(fm, lambda m: np.column_stack([m.ana, tt[id(m)]]), lambda m: m.score - an_w * m.ana)[0].tolist()
        res["(an) alone, offset without the analogue term"] = fit_general(fm, lambda m: m.ana[:, None], lambda m: m.score - an_w * m.ana)[0].tolist()
        # inside the answer's formula and class: the answer's place by the term, and the membership
        pl, first, mem = [], [], {"answer in the set": 0, "answers": 0, "decoys": 0, "decoys in the set": 0}
        t_in, t_out, t_ans = [], [], []
        for m, t in zip(mols, terms):
            if not isinstance(m, Molecule) or not (m.acc & m.valid).any():
                continue
            a_ = int(np.flatnonzero(m.acc & m.valid)[0])
            sel = np.flatnonzero((m.fk == m.fk[a_]) & (m.ann == m.ann[a_]) & m.valid)
            if len(sel) < 2:
                continue
            xs, xa = t[sel], t[a_]
            pl.append(1 + (xs > xa).sum() + 0.5 * ((xs == xa).sum() - 1))
            first.append(bool((xs < xa).sum() == len(sel) - 1))
            mem["answers"] += 1
            mem["answer in the set"] += m.keys[a_] in members
            for i in sel:
                if i == a_:
                    continue
                mem["decoys"] += 1
                if m.keys[i] in members:
                    mem["decoys in the set"] += 1
                    t_in.append(t[i])
                else:
                    t_out.append(t[i])
            t_ans.append(xa)
        res["alone inside formula and class"] = {"molecules": len(pl), "median_place": float(np.median(pl)), "share_first": round(float(np.mean(first)), 3)}
        res["membership"] = {**mem, "term mean: answers": round(float(np.mean(t_ans)), 4), "term mean: decoys in the set": round(float(np.mean(t_in)), 4),
                             "term mean: decoys not in the set": round(float(np.mean(t_out)), 4) if t_out else None}
        out[lab] = res
        log(f"{lab}: {json.dumps(res)}")
    rec.setdefault("diagnosis", {})[a.reference] = out
    rec_write(rec)


def crossfit(data: dict, X_of, offset_of) -> tuple:
    """A general model, cross-fitted by fold on the molecules GLACIER never saw: new score = offset + X @ w on the
    shortlisted rows; read against the default score. Returns (reading table, weights by fold, weights on all)."""
    mols = [m for ds in data for m in data[ds]["pop"]]
    fold = np.array([data[ds]["d"].at[m.id, "fold"] for ds in data for m in data[ds]["pop"]])
    gseen = np.array([bool(data[ds]["d"].at[m.id, "glacier_seen"]) for ds in data for m in data[ds]["pop"]])
    ws = {f: fit_general([m for m, k in zip(mols, (fold != f) & ~gseen) if k], X_of, offset_of)[0] for f in FOLDS}
    w_all = fit_general([m for m, k in zip(mols, ~gseen) if k], X_of, offset_of)[0]
    frames, i = [], 0
    for ds, x in data.items():
        n = len(x["pop"])
        deltas = []
        for m, f in zip(x["pop"], fold[i:i + n]):
            if isinstance(m, Molecule):
                new = np.where(m.short, offset_of(m) + X_of(m) @ ws[f], m.score)
                deltas.append(new - m.score)
            else:
                deltas.append(np.zeros(0))
        r = reading(x["pop"], x["d"], deltas, [1.0] * n)
        r["dataset"] = ds
        r["klass"] = x["d"].klass.reindex(r.index).to_numpy()
        r["glacier_seen"] = x["d"].glacier_seen.reindex(r.index).to_numpy()
        frames.append(r)
        i += n
    return pd.concat(frames), {f: w.round(4).tolist() for f, w in ws.items()}, w_all.round(4).tolist()


def cmd_own_part(a) -> None:
    """The term's own part with GLACIER's weight free: (c) alone against (c, s), both cross-fitted, read against the
    default set; a diagnosis (changing c is the annotated/PubChem-only trade of other experiments, not this term)."""
    rec = rec_read()
    data = dev_data(a.reference)
    _, c_w = weights()
    out = {}
    for lab in a.variants:
        v = {**VARIANTS[lab], "own": False}
        T = {ds: terms_of(x, v, "positive") for ds, x in data.items()}
        tt = {id(m): t for ds in data for m, t in zip(data[ds]["pop"], T[ds])}
        g = lambda m: np.nan_to_num(m.glacier)  # noqa: E731
        off = lambda m: m.score - c_w * g(m)  # noqa: E731
        ctrl, wc, wca = crossfit(data, lambda m: g(m)[:, None], off)
        both, wb, wba = crossfit(data, lambda m: np.column_stack([g(m), tt[id(m)]]), off)
        res = {"c alone": {"w_all": wca, "reading": summarise(ctrl)}, "c and s": {"w_all": wba, "reading": summarise(both)}}
        x = both.join(ctrl[["new_noref", "new_twins"]], rsuffix="_ctrl")
        res["c and s against c alone"] = {c: paired(x[f"new_{c}_ctrl"], x[f"new_{c}"]) for c in ("noref", "twins")}
        e = x[x.dataset == "enveda_natural_products"]
        res["c and s against c alone, Enveda"] = {c: paired(e[f"new_{c}_ctrl"], e[f"new_{c}"]) for c in ("noref", "twins")}
        out[lab] = res
        log(f"{lab}: c alone {wca} pooled {res['c alone']['reading']['pooled']['every']}; c and s {wba} pooled {res['c and s']['reading']['pooled']['every']}; "
            f"term's own part pooled {res['c and s against c alone']}; Enveda {res['c and s against c alone, Enveda']}")
    rec.setdefault("own_part", {})[a.reference] = out
    rec_write(rec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("search")
    s.add_argument("--reference", default=REFERENCE)
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--datasets", nargs="+", default=list(DEV))
    d = sub.add_parser("development")
    d.add_argument("--reference", default=REFERENCE)
    d.add_argument("--variants", nargs="*", default=None)
    d.add_argument("--modes", nargs="*", default=None)
    c = sub.add_parser("choose")
    c.add_argument("--reference", default=REFERENCE)
    c.add_argument("--variant", required=True)
    c.add_argument("--why", required=True)
    g = sub.add_parser("diagnose")
    g.add_argument("--reference", default=REFERENCE)
    g.add_argument("--variants", nargs="+", default=["base: best relative", "mean of best 5"])
    o = sub.add_parser("own-part")
    o.add_argument("--reference", default=REFERENCE)
    o.add_argument("--variants", nargs="+", default=["base: best relative", "mean of best 5"])
    sub.add_parser("guard")
    sub.add_parser("external")
    a = ap.parse_args()
    {"search": cmd_search, "development": cmd_development, "choose": cmd_choose, "guard": cmd_guard, "external": cmd_external, "diagnose": cmd_diagnose, "own-part": cmd_own_part}[a.command](a)


if __name__ == "__main__":
    main()
