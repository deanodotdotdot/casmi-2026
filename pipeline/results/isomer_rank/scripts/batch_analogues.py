"""Analogues among the batch's own queries (17 November 2026): the premise, and a second-pass term read from the
default set's existing runs.

A test file is a batch of molecules from one laboratory's collection, and such collections hold series. When two queries
of a batch are spectral relatives (the analogue search's entropy similarity under a mass shift, at least 4 matched
peaks, the same polarity, neutral masses within 200 Da), their answers may be structural relatives. The ranking stage
ranks every molecule alone; this script asks whether another query's candidates help.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py pairs [--processes 7]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py premise
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py development
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py choose --variant NAME --why TEXT
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py diagnose
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py guard
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py external     (once)
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py set

pairs        every pair of molecules of a batch: the best entropy similarity over their spectra (this checkout's
             build/isomer_rank/batch_analogues/)
premise      the share of molecules with a batch relative, and how close the two answers are against random pairs of
             the batch (reads answers: a composition fact, not a rank; no rank of any variant is read)
development  every variant of the term on the development folds, its weight cross-fitted by fold
choose       records the chosen variant (CHOICE_RULE)
diagnose     the chosen variant: the ceiling (each relative's answer in place of its first candidate: a diagnosis, never
             a variant), a second iteration, the batch size
guard        GNPS timsTOF stress's never-seen molecules, PubChem-only and annotated answers (read, never fitted on)
external     once: the chosen variant on CASMI 2022 transfer and CASMI 2017
set          writes the named set ranker-glacier-fragments-analogues-batch from the record
additivity   the chosen variant on top of another set's runs (BATCH_TREE, BATCH_BASE), development folds only
stage-check  a stage run of that set against the harness, place by place

The batches: Enveda natural products (one batch, 171); each source library of Public natural products (its
`source_studies`); CASMI 2022 transfer and CASMI 2017, one batch per ionisation mode (a molecule's spectra of each
polarity meet only spectra of that polarity in any case); TIMS Bench plant standards (one batch, 17); GNPS timsTOF
stress: a sample of 400 never-seen molecules of folds 0 to 4 (seed 0); the public test file (400, answers unknown).
Pairs of two molecules of one identity group (the evaluation build's identity registry: several acquisitions of one
molecule under different ids) are left out.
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

TREE = Path(os.environ.get("BATCH_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
SPECTRA = Path("/home/dean/mass-spec/build/evaluation_runs")
TEST_SPECTRA = Path("/home/dean/mass-spec/build/kaggle/dry_glacier/out/spectra/spectra.parquet")
VIEW = "up_to_3_spectra"
OUT = ROOT / "build" / "isomer_rank" / "batch_analogues"
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "batch_analogues.json"
PAGE = ROOT / "pipeline" / "results" / "isomer_rank" / "batch_analogues.md"
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "casmi2022_transfer", "casmi2017",
            "gnps_timstof_stress", "test")
WINDOW_DA = 200.0
MIN_MATCHED = 4
STRESS_SAMPLE = 400


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------------ the batches

def per_molecule(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def batches(ds: str) -> dict[str, str]:
    """{molecule_id: batch label}. A batch of CASMI is one ionisation mode; a molecule measured in both modes is in both
    batches through its spectra (pairs form only between spectra of one polarity), so its label is the dataset's."""
    if ds == "test":
        t = pd.read_parquet(TEST_SPECTRA, columns=["molecule_id"])
        return {m: "test" for m in t.molecule_id.unique()}
    d = per_molecule(ds)
    if ds == "public_natural_products":
        return {m: s.split(";")[0].split(":")[0] + ":" + s for m, s in d.source_studies.fillna("").items()}
    if ds == "gnps_timstof_stress":  # every never-seen molecule of folds 0 to 4, in random batches of STRESS_SAMPLE
        sel = d[d.fold.isin(["0", "1", "2", "3", "4"]) & ~d.trained_on]
        ids = sorted(sel.index)
        order = np.random.default_rng(0).permutation(len(ids))
        return {ids[i]: f"sample{k // STRESS_SAMPLE}" for k, i in enumerate(order)}
    if ds == "casmi2017":
        return {m: s for m, s in d.source_studies.fillna("").items()}
    return {m: ds for m in d.index}


def identity(ds: str) -> dict[str, str]:
    """{case id: identity group} from the evaluation build's combined population (the identity registry's groups)."""
    if ds == "test":
        return {}
    g = sorted((ROOT.parent / "mass-spec" / "build" / "evaluation" / "_global").glob("*/combined_population.parquet"))[-1]
    c = pd.read_parquet(g, columns=["component_id", "case_ids"])
    out = {}
    for comp, ids in zip(c.component_id, c.case_ids):
        for i in str(ids).split(";"):
            out[i.strip()] = comp
    return out


def spectra(ds: str, ids) -> dict[str, list[tuple]]:
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import analogue as A
    path = TEST_SPECTRA if ds == "test" else SPECTRA / ds / VIEW / "spectra" / "spectra.parquet"
    sp = pd.read_parquet(path, columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"])
    sp = sp[sp.molecule_id.isin(set(ids))].copy()
    sp["adduct"] = [norm_adduct(x) for x in sp.adduct]
    return A.molecule_spectra(sp)


# ------------------------------------------------------------------------------------------------------ the pairs

def _prepare(specs):
    from pipeline.isomer_rank import analogue as A
    out = []
    for mz, it, prec, mass, sign in specs:
        w = np.sqrt(it)
        w = w / np.sqrt(w @ w)
        out.append((mz, w, prec, A._entropy_weights(it), mass, sign))
    return out


_G = {}


def _init(prep, ids, batch_of, group_of):
    _G.update(prep=prep, ids=ids, batch_of=batch_of, group_of=group_of)


def _pairs_of(i: int):
    """The best entropy similarity of molecule ids[i] with every later molecule of its batch (one row per pair)."""
    from pipeline.isomer_rank import analogue as A
    prep, ids, batch_of, group_of = _G["prep"], _G["ids"], _G["batch_of"], _G["group_of"]
    a = ids[i]
    rows = []
    sa = prep[a]
    if not sa:
        return rows
    for b in ids[i + 1:]:
        if batch_of[b] != batch_of[a]:
            continue
        sb = prep[b]
        best = None
        for (qm, qw, qp, qe, qmass, qs) in sa:
            for (rm, rw, rp, re, rmass, rs) in sb:
                if qs != rs or abs(qmass - rmass) > WINDOW_DA:
                    continue
                n = 2 * len(qm) * len(rm)
                c, e, m = A._modified_cosine(qm, qw, qp, qe, rm, rw, rp, re, A.TOL_DA, np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.float64),
                                             np.zeros(len(qm), np.bool_), np.zeros(len(rm), np.bool_))
                if m < MIN_MATCHED:
                    continue
                key = (e, -abs(qmass - rmass))
                if best is None or key > best[0]:
                    best = (key, float(e), float(c), int(m), float(qmass - rmass), int(qs))
        if best is not None:
            same = group_of.get(a) is not None and group_of.get(a) == group_of.get(b)
            rows.append((a, b, best[1], best[2], best[3], best[4], best[5], same))
    return rows


def cmd_pairs(a) -> None:
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        out = OUT / f"pairs_{ds}.parquet"
        if out.exists() and not a.force:
            log(f"{ds}: {out} exists")
            continue
        t0 = time.time()
        batch_of = batches(ds)
        ids = sorted(batch_of)
        sp = spectra(ds, ids)
        prep = {m: _prepare(sp.get(m, [])) for m in ids}
        group_of = identity(ds)
        with Pool(a.processes, initializer=_init, initargs=(prep, ids, batch_of, group_of)) as p:
            rows = [r for part in p.imap_unordered(_pairs_of, range(len(ids)), chunksize=8) for r in part]
        df = pd.DataFrame(rows, columns=["a", "b", "ent", "cos", "matched", "shift", "sign", "same_identity"])
        df["batch"] = [batch_of[x] for x in df.a]
        df.to_parquet(out)
        pd.Series(batch_of, name="batch").rename_axis("molecule_id").reset_index().to_parquet(OUT / f"batches_{ds}.parquet")
        log(f"{ds}: {len(ids)} molecules, {len(df):,} pairs with >= {MIN_MATCHED} matched peaks, {(df.ent >= 0.5).sum():,} at entropy >= 0.5 "
            f"({df.same_identity.sum()} of one identity group), {time.time() - t0:.0f} s")


def load_pairs(ds: str, keep_same: bool = False) -> pd.DataFrame:
    """Both directions of every pair (a the molecule, b its relative)."""
    p = pd.read_parquet(OUT / f"pairs_{ds}.parquet")
    if not keep_same:
        p = p[~p.same_identity]
    q = p.rename(columns={"a": "b", "b": "a"}).assign(shift=-p["shift"])
    return pd.concat([p, q[p.columns]], ignore_index=True)


# ------------------------------------------------------------------------------------------------------ the premise

def scaffold(smiles: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None
    s = MurckoScaffold.GetScaffoldForMol(m)
    return m, (s if s.GetNumAtoms() > 0 else None)


THRESHOLDS = (0.3, 0.5, 0.7)


def cmd_premise(a) -> None:
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import analogue as A
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    out = {}
    rng = np.random.default_rng(0)
    for ds in a.datasets:
        bt = pd.read_parquet(OUT / f"batches_{ds}.parquet").set_index("molecule_id").batch
        p = load_pairs(ds)
        n_same = int(pd.read_parquet(OUT / f"pairs_{ds}.parquet").same_identity.sum())
        res = {"molecules": int(len(bt)), "batches": {k: int(v) for k, v in bt.value_counts().items()}, "pairs_of_one_identity_left_out": n_same}
        best = p.sort_values("ent", ascending=False).drop_duplicates("a")
        for t in THRESHOLDS:
            res[f"share_with_relative_ent_ge_{t}"] = round(float((best.ent >= t).sum() / len(bt)), 4)
        res["share_with_relative_nonzero_shift_ent_ge_0.5"] = round(float(p[(p.ent >= 0.5) & (p["shift"].abs() > 0.02)].a.nunique() / len(bt)), 4)
        if ds != "test":
            ans = catalog.answers(ds).drop_duplicates("case_id").set_index("case_id").answer_smiles
            ids = [m for m in bt.index if m in ans.index]
            fps, mols, scafs = {}, {}, {}
            for m in ids:
                fps[m] = A.fingerprint(ans[m])
                mols[m], scafs[m] = scaffold(ans[m])
            ok = [m for m in ids if fps[m] is not None]

            def tan(x, y):
                return float(A.tanimoto(fps[x][None], fps[y][None])[0, 0])

            def contains(x, y):
                sx, sy = scafs[x], scafs[y]
                return bool((sy is not None and mols[x].HasSubstructMatch(sy)) or (sx is not None and mols[y].HasSubstructMatch(sx)))

            # random pairs of one batch, of the same identity rule
            rand = []
            by_batch = {b: [m for m in ok if bt[m] == b] for b in set(bt[ok])}
            for _ in range(4000):
                b = rng.choice([b for b, v in by_batch.items() if len(v) > 1])
                x, y = rng.choice(by_batch[b], 2, replace=False)
                rand.append((tan(x, y), contains(x, y)))
            rand = np.array(rand)
            r95 = float(np.quantile(rand[:, 0], 0.95))
            res["random_pairs"] = {"mean_tanimoto": round(float(rand[:, 0].mean()), 4), "median_tanimoto": round(float(np.median(rand[:, 0])), 4),
                                   "q95_tanimoto": round(r95, 4), "share_scaffold_contained": round(float(rand[:, 1].mean()), 4)}
            for t in THRESHOLDS:
                bb = best[(best.ent >= t) & best.a.isin(set(ok)) & best.b.isin(set(ok))]
                tt = np.array([tan(x, y) for x, y in zip(bb.a, bb.b)])
                cc = np.array([contains(x, y) for x, y in zip(bb.a, bb.b)])
                res[f"best_relative_ent_ge_{t}"] = {
                    "molecules": int(len(bb)), "mean_tanimoto": round(float(tt.mean()), 4) if len(tt) else None,
                    "median_tanimoto": round(float(np.median(tt)), 4) if len(tt) else None,
                    "share_scaffold_contained": round(float(cc.mean()), 4) if len(cc) else None,
                    "share_above_random_q95": round(float((tt > r95).mean()), 4) if len(tt) else None,
                    "share_of_all_molecules_with_relative_above_random_q95": round(float((tt > r95).sum() / len(bt)), 4),
                    "zero_shift_share": round(float((bb["shift"].abs() <= 0.02).mean()), 4) if len(bb) else None}
        out[ds] = res
        log(f"{ds}: " + json.dumps(res)[:1500])
    rec["premise"] = {**rec.get("premise", {}), **out}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


# ------------------------------------------------------------------------------------------------------ the harness
# The default set's library-off run of each dataset (its ranked.parquet: each molecule's first 100 by the default
# score, every term), re-ordered by the new score (ties by the old order); the library conditions put together as
# pipeline_readings.py does (formula-only's promoted candidates of the condition first). With w = 0 it gives the
# reading's places (checked). The reading in TREE is the default set's (branch pubchem-only-share).

BASE = os.environ.get("BATCH_BASE", "ranker_glacier_fragments_analogues")  # another base only for the additivity reading (cmd_additivity)
CONDS = ("nolib", "twins", "noref")
CUT = 25
EPS = 0.05
POWER = 3
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
N_RELATIVES = 10  # each molecule's best relatives by the entropy similarity
RELATIVE_AT = 0.5  # "a molecule with a batch relative" in the readings: its best relative's entropy similarity at least this


def ranked(ds: str, ids=None) -> pd.DataFrame:
    import pyarrow.parquet as pq
    run = TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"
    rec = json.loads((run / "record.json").read_text())
    c = rec["config"]
    assert c["weights_set"] == BASE.replace("__set", "").replace("_", "-") and abs(c["q"] - 1 / 3) < 1e-12 and not c.get("annotated_first", False), run
    assert rec["input"].get("reference") is None, f"{run}: not library off"
    filt = None if ids is None else [("molecule_id", "in", sorted(ids))]
    r = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score", "prior", "analogue", "fragment",
                                                       "promoted"], filters=filt).to_pandas()
    assert not r.promoted.any()
    return r.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


def promoted(ds: str, cond: str) -> dict:
    import pyarrow.parquet as pq
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"],
                      filters=[("promoted", "=", True)]).to_pandas()
    r = r.sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


class Molecule:
    """One molecule's shortlisted candidates (the default run's first 100) with what the places and the term need.
    No answer is read here except through `acc` (the accepted keys), used only for places and the fit."""

    def __init__(self, mid, g: pd.DataFrame, acc: set, prom: dict, fps: np.ndarray, valid: np.ndarray):
        self.id = mid
        self.score = g.score.to_numpy(np.float64)
        self.ana = g.analogue.to_numpy(np.float64)
        self.fk = g.formula_key.to_numpy()
        self.n = len(g)
        self.keys = g.key.to_numpy(object)
        self.smiles = g.smiles.tolist()
        self.acc = np.array([k in acc for k in self.keys], bool)
        self.prom = {}
        for c in ("twins", "noref"):
            first = prom[c].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            self.prom[c] = (len(first), pa_, np.array([k in set(first) for k in self.keys], bool))
        self.fps, self.valid = fps, valid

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
    def __init__(self, mid):
        self.id = mid
        self.n = 0
        self.score = np.zeros(0)

    def places(self, new) -> dict:
        return {c: np.nan for c in CONDS}


def load(ds: str, population=None):
    """(per_molecule, {id: Molecule} of the population and of every molecule of their batches, relatives table)."""
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import analogue as A
    d = per_molecule(ds)
    bt = pd.read_parquet(OUT / f"batches_{ds}.parquet").set_index("molecule_id").batch
    pop = set(bt.index) if population is None else set(population) & set(bt.index)
    need = set(bt.index[bt.isin(set(bt[list(pop)]))])
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c) for c in ("twins", "noref")}
    r = ranked(ds, need)
    fp_of = {}
    for s in r.smiles.unique():
        fp_of[s] = A.fingerprint(s)
    mols = {}
    for m, g in r.groupby("molecule_id", sort=True):
        f = [fp_of[s] for s in g.smiles]
        valid = np.array([x is not None for x in f], bool)
        fps = np.stack([x if x is not None else np.zeros(A.N_FP_BYTES, np.uint8) for x in f])
        mols[m] = Molecule(m, g, acc.get(m, set()) if m in pop else set(), prom, fps, valid)
    for m in pop:
        if m not in mols:
            mols[m] = Empty(m)
    p = load_pairs(ds)
    p = p[p.a.isin(set(mols)) & p.b.isin(set(mols))]
    p = p.assign(neg=-p.ent).sort_values(["a", "neg", "b"], kind="stable").drop(columns="neg").groupby("a").head(N_RELATIVES)
    return d, pop, mols, p


def softmax(x, t):
    z = x / t
    e = np.exp(z - z.max())
    return e / e.sum()


def closeness_matrix(ma: Molecule, mb: Molecule) -> np.ndarray:
    from pipeline.isomer_rank import analogue as A
    T = A.tanimoto(ma.fps, mb.fps)
    T = np.where(ma.keys[:, None] == mb.keys[None, :], 1.0, T)
    T[~ma.valid] = 0.0
    T[:, ~mb.valid] = 0.0
    return T


_SUB = {}


def substructure_credit(ma: Molecule, mb: Molecule, top: np.ndarray, shift: float) -> np.ndarray:
    """(len(ma), len(top)) 1 where the candidate of A contains B's candidate (A heavier) or is contained in it (A lighter),
    the substructure credit of the analogue-variants branch; 0 elsewhere."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    def mol(s):
        if s not in _SUB:
            _SUB[s] = Chem.MolFromSmiles(s)
        return _SUB[s]
    out = np.zeros((ma.n, len(top)))
    for k, j in enumerate(top):
        mj = mol(mb.smiles[j])
        if mj is None:
            continue
        for i in range(ma.n):
            mi = mol(ma.smiles[i])
            if mi is None:
                continue
            if shift > 0.02:
                out[i, k] = mi.HasSubstructMatch(mj)
            elif shift < -0.02:
                out[i, k] = mj.HasSubstructMatch(mi)
    return out


def centred(K: np.ndarray, m: Molecule) -> np.ndarray:
    out = np.zeros(m.n)
    for k in np.unique(m.fk):
        v = np.flatnonzero((m.fk == k) & m.valid)
        if len(v):
            out[v] = np.log(EPS + K[v]) - np.log(EPS + K[v].mean())
    return out


VARIANTS = {
    "expected T1, best": {"p": "softmax", "t": 1.0, "pool": "max"},
    "expected T1, mean of best 3": {"p": "softmax", "t": 1.0, "pool": "mean3"},
    "expected T3, best": {"p": "softmax", "t": 3.0, "pool": "max"},
    "expected T3, mean of best 3": {"p": "softmax", "t": 3.0, "pool": "mean3"},
    "first candidate, best": {"p": "first", "pool": "max"},
    "first candidate, mean of best 3": {"p": "first", "pool": "mean3"},
    "expected T1 + substructure credit on B's first 5, best": {"p": "softmax", "t": 1.0, "pool": "max", "sub": 5},
    "expected T1, best, not centred": {"p": "softmax", "t": 1.0, "pool": "max", "raw": True},
    "expected T1, mean of best 3, not centred": {"p": "softmax", "t": 1.0, "pool": "mean3", "raw": True},
    "first candidate, mean of best 3, not centred": {"p": "first", "pool": "mean3", "raw": True},
}
# The rule of choice, written after the first eight variants were read and before the last two: the largest mean of
# four cross-fitted gains (Enveda natural products no reference and board-like; the three datasets pooled, no
# reference and board-like); a tie (within 0.0005) goes to the simpler variant.
CHOICE_RULE = ("the largest mean of four cross-fitted gains: Enveda natural products no reference and board-like, the three development "
               "datasets pooled no reference and board-like; within 0.0005 the simpler variant")


class Terms:
    """The batch term of every molecule of a population, one variant at a time; caches the closeness matrices."""

    def __init__(self, mols: dict, rel: pd.DataFrame):
        self.mols, self.rel = mols, rel
        self.T = {}
        self.S = {}
        self.by_a = {a: g for a, g in rel.groupby("a", sort=False)}

    answer_fps: dict = {}

    def oracle(self, ma, b):
        from pipeline.isomer_rank import analogue as A
        f = self.answer_fps.get(b)
        if f is None:
            return np.zeros(ma.n)
        T = A.tanimoto(ma.fps, f[None])[:, 0]
        T[~ma.valid] = 0.0
        return T

    def term(self, a: str, v: dict, scores: dict | None = None, allowed: set | None = None) -> np.ndarray:
        """The term of molecule a's candidates. `scores` {id: score} replaces the default scores of the relatives (the
        second iteration); `allowed` restricts the relatives (the batch-size subsamples). Reads no answer of B."""
        ma = self.mols[a]
        if not isinstance(ma, Molecule) or a not in self.by_a:
            return np.zeros(ma.n)
        Ks = []
        for b, s, sh in zip(self.by_a[a].b, self.by_a[a].ent, self.by_a[a]["shift"]):
            if allowed is not None and b not in allowed:
                continue
            mb = self.mols.get(b)
            if not isinstance(mb, Molecule) or mb.n == 0:
                continue
            if (a, b) not in self.T:
                self.T[(a, b)] = closeness_matrix(ma, mb).astype(np.float32)
            T = self.T[(a, b)].astype(np.float64)
            sb = mb.score if scores is None else scores[b]
            if v["p"] == "oracle":  # the diagnosis only: B's answer itself (never a variant of the term)
                Ks.append(s ** POWER * self.oracle(ma, b))
                continue
            if v["p"] == "first":
                pb = np.zeros(mb.n)
                pb[int(np.argmax(sb))] = 1.0  # the first by score (ties: the earlier row, the run's order)
            else:
                pb = softmax(sb, v["t"])
            if v.get("sub"):
                top = np.argsort(-pb, kind="stable")[: v["sub"]]
                if (a, b, v["sub"]) not in self.S:
                    self.S[(a, b, v["sub"])] = substructure_credit(ma, mb, top, sh) if scores is None else None
                Sc = self.S[(a, b, v["sub"])]
                if Sc is None:
                    Sc = substructure_credit(ma, mb, top, sh)
                T2 = T.copy()
                T2[:, top] = np.maximum(T2[:, top], Sc)
                T = T2
            Ks.append(s ** POWER * (T @ pb))
        if not Ks:
            return np.zeros(ma.n)
        K = np.stack(Ks)
        if v["pool"] == "max":
            K = K.max(0)
        else:
            K = -np.sort(-K, axis=0)[:3].mean(0)
        return K if v.get("raw") else centred(K, ma)


def fit_w(mols: list, terms: list, l2: float = 1e-4) -> float:
    """w by the conditional log-likelihood of the answer among the shortlisted candidates of the answer's formula (the
    offset: the default score, every other weight held), as fit.py --fit fragments fits its weights (its comparison set
    is the answer's formula and class; here the formula: the run does not hold each candidate's class)."""
    from scipy.optimize import minimize_scalar
    sets = []
    for m, t in zip(mols, terms):
        if not isinstance(m, Molecule) or not m.acc.any():
            continue
        a = int(np.flatnonzero(m.acc)[0])
        sel = m.fk == m.fk[a]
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


def alone(mols: list, terms: list) -> dict:
    """The term alone inside the answer's formula, over the molecules with a non-zero term and an answer in the
    shortlist: the answer's place among the shortlisted candidates of its formula (ties count half), the share first,
    and the Spearman correlation of the term with the existing analogue term over the shortlist."""
    from scipy.stats import spearmanr
    places, first, rho = [], [], []
    for m, t in zip(mols, terms):
        if not isinstance(m, Molecule) or not np.any(t != 0):
            continue
        if np.std(t) > 0 and np.std(m.ana) > 0:
            rho.append(spearmanr(t, m.ana).statistic)
        if not m.acc.any():
            continue
        a = int(np.flatnonzero(m.acc)[0])
        sel = np.flatnonzero(m.fk == m.fk[a])
        x = t[sel]
        xa = t[a]
        pl = 1 + (x > xa).sum() + 0.5 * ((x == xa).sum() - 1)
        places.append(pl)
        first.append(bool((x < xa).sum() == len(sel) - 1))
    return {"molecules": len(places), "median_place": float(np.median(places)) if places else None, "share_first": round(float(np.mean(first)), 4) if first else None,
            "median_formula_size_note": "the answer's formula's shortlisted candidates", "spearman_with_analogue_term_median": round(float(np.median(rho)), 4) if rho else None}


FOLDS = ["0", "1", "2", "3", "4"]


def dev_data() -> dict:
    out = {}
    for ds in DEV:
        d = per_molecule(ds)
        sel = d.fold.isin(FOLDS)
        if ds == "public_natural_products":
            sel &= ~d.trained_on
        d, pop, mols, rel = load(ds, set(d.index[sel]))
        popl = [mols[m] for m in sorted(pop)]
        out[ds] = {"d": d, "pop": popl, "mols": mols, "terms": Terms(mols, rel), "check": check_reproduction(d, popl)}
        log(f"{ds}: {len(popl)} molecules, {sum(isinstance(m, Molecule) for m in popl)} with candidates, reproduction {out[ds]['check']}, "
            f"{rel.a.nunique()} with a relative")
    return out


def summarise(data: dict, t: pd.DataFrame) -> dict:
    from pipeline.results.isomer_rank.scripts.evaluation_refit import paired
    out = {}
    groups = {**{ds: t.dataset == ds for ds in data}, "pooled": pd.Series(True, index=t.index)}
    for g, sel in groups.items():
        out[g] = {}
        for lab, s2 in (("every", sel), ("with a relative", sel & t.has_relative), ("annotated", sel & (t.klass == "annotated")),
                        ("pubchem_only", sel & (t.klass == "pubchem_only"))):
            out[g][lab] = {c: paired(t.loc[s2, f"base_{c}"].to_numpy(), t.loc[s2, f"new_{c}"].to_numpy()) for c in ("noref", "twins")}
    return out


def run_variant(data: dict, v: dict, scores: dict | None = None, allowed: dict | None = None, w_fixed: float | None = None) -> tuple:
    """Terms of every development molecule, w cross-fitted by fold on the pooled development molecules (or w_fixed),
    and the reading. `scores` {ds: {id: score}}: the second iteration's relative scores."""
    T = {}
    for ds, x in data.items():
        T[ds] = [x["terms"].term(m.id, v, None if scores is None else scores[ds], None if allowed is None else allowed[ds].get(m.id, set()))
                 for m in x["pop"]]
    mols = [m for ds in data for m in data[ds]["pop"]]
    terms = [t for ds in data for t in T[ds]]
    fold = np.array([data[ds]["d"].at[m.id, "fold"] for ds in data for m in data[ds]["pop"]])
    ws = {}
    if w_fixed is None:
        for f in FOLDS:
            tr = fold != f
            ws[f] = fit_w([m for m, k in zip(mols, tr) if k], [t for t, k in zip(terms, tr) if k])
        w_all = fit_w(mols, terms)
        w_of = [ws[f] for f in fold]
    else:
        w_all = w_fixed
        w_of = [w_fixed] * len(mols)
    frames = []
    i = 0
    for ds, x in data.items():
        n = len(x["pop"])
        r = reading(x["pop"], x["d"], T[ds], w_of[i:i + n])
        r["dataset"] = ds
        r["klass"] = x["d"].klass.reindex(r.index).to_numpy()
        r["fold"] = x["d"].fold.reindex(r.index).to_numpy()
        best = x["terms"].rel.groupby("a").ent.max()
        r["has_relative"] = best.reindex(r.index).fillna(0).to_numpy() >= RELATIVE_AT
        frames.append(r)
        i += n
    t = pd.concat(frames)
    return T, t, {"w_by_fold": ws, "w_all": w_all}


def cmd_development(a) -> None:
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    data = dev_data()
    rec["reproduction"] = {ds: x["check"] for ds, x in data.items()}
    rec["development"] = rec.get("development", {})
    names = a.variants or list(VARIANTS)
    for lab in names:
        t0 = time.time()
        v = VARIANTS[lab]
        T, t, w = run_variant(data, v)
        res = {"variant": v, **w, "reading": summarise(data, t),
               "alone": {ds: alone(data[ds]["pop"], T[ds]) for ds in data},
               "existing_analogue_term_alone": {ds: alone(data[ds]["pop"], [m.ana if isinstance(m, Molecule) else np.zeros(0) for m in data[ds]["pop"]]) for ds in data},
               "share_with_relative": {ds: round(float(t[t.dataset == ds].has_relative.mean()), 4) for ds in data}}
        rec["development"][lab] = res
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
        t.assign(variant=lab).to_parquet(OUT / f"dev_{lab.replace(' ', '_').replace(',', '').replace('+', 'plus').replace(chr(39), '')}.parquet")
        p = res["reading"]["pooled"]["every"]
        e = res["reading"]["enveda_natural_products"]["every"]
        log(f"{lab}: w {w['w_all']:.3f} by fold {[round(x, 2) for x in w['w_by_fold'].values()]}; pooled noref {p['noref']['difference']:+.4f} "
            f"{p['noref']['interval']} twins {p['twins']['difference']:+.4f}; Enveda noref {e['noref']['difference']:+.4f} {e['noref']['interval']} twins "
            f"{e['twins']['difference']:+.4f}; with a relative pooled noref {res['reading']['pooled']['with a relative']['noref']['difference']:+.4f} "
            f"(n {res['reading']['pooled']['with a relative']['noref']['n']}); alone {res['alone']['enveda_natural_products']} ana alone "
            f"{res['existing_analogue_term_alone']['enveda_natural_products']} ({time.time() - t0:.0f} s)")


CHOSEN = "first candidate, mean of best 3"


def cmd_diagnose(a) -> None:
    """For the chosen variant: the oracle (B's answer in place of B's candidates: the ceiling, never a variant), the
    second iteration, the batch-size subsamples, and the size of the answer's formula in the shortlist."""
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import analogue as A
    rec = json.loads(RECORD.read_text())
    data = dev_data()
    v = VARIANTS[CHOSEN]
    out = {"variant": CHOSEN}
    # the size of the answer's formula among the shortlisted candidates
    sizes = [int((m.fk == m.fk[np.flatnonzero(m.acc)[0]]).sum()) for ds in data for m in data[ds]["pop"] if isinstance(m, Molecule) and m.acc.any()]
    out["answer_formula_shortlisted_candidates_median"] = float(np.median(sizes))
    # the oracle
    for ds, x in data.items():
        ans = catalog.answers(ds).drop_duplicates("case_id").set_index("case_id").answer_smiles
        x["terms"].answer_fps = {m: A.fingerprint(ans[m]) for m in x["mols"] if m in ans.index}
    T, t, w = run_variant(data, {**v, "p": "oracle"})
    orc = {"w": w, "reading": summarise(data, t), "alone": {ds: alone(data[ds]["pop"], T[ds]) for ds in data}}
    out["oracle (diagnosis: B's answer; never a variant)"] = orc
    log(f"oracle: w {w['w_all']:.2f} pooled {json.dumps(orc['reading']['pooled']['every'])} Enveda {json.dumps(orc['reading']['enveda_natural_products']['every'])} "
        f"alone {orc['alone']['enveda_natural_products']}")
    for ds, x in data.items():
        x["terms"].answer_fps = {}
    log(f"oracle: {json.dumps(out['oracle (diagnosis: B s answer; never a variant)'.replace(' s ', chr(39) + 's ')]['reading']['pooled']['every'])} "
        f"alone {out['oracle (diagnosis: B' + chr(39) + 's answer; never a variant)']['alone']['enveda_natural_products']}")
    # the first iteration, then the second: each relative's score is its default score plus w times its own term
    T1, t1, w1 = run_variant(data, v)
    out["first iteration"] = {"w": w1, "reading": summarise(data, t1)}
    scores = {}
    for ds, x in data.items():
        scores[ds] = {m: (mo.score + w1["w_all"] * x["terms"].term(m, v)) if isinstance(mo, Molecule) else None for m, mo in x["mols"].items()}
    T2, t2, w2 = run_variant(data, v, scores=scores)
    out["second iteration"] = {"w": w2, "w_of_the_first_used_for_the_relatives": w1["w_all"], "reading": summarise(data, t2)}
    p2 = out["second iteration"]["reading"]["pooled"]["every"]
    log(f"second iteration: pooled noref {p2['noref']['difference']:+.4f} twins {p2['twins']['difference']:+.4f}; Enveda "
        f"{out['second iteration']['reading']['enveda_natural_products']['every']['noref']['difference']:+.4f}")
    # the batch size: each batch split at random (seeds 0 to 4) into batches of at most n molecules; every population
    # molecule read, its relatives only those of its own smaller batch; w held at the chosen variant's
    out["batch_size"] = {}
    for n in (25, 50, 100, 171, 400):
        res = []
        for seed in range(5):
            allowed = {}
            for ds, x in data.items():
                bt = pd.read_parquet(OUT / f"batches_{ds}.parquet").set_index("molecule_id").batch
                al = {}
                for b, g in bt.groupby(bt):
                    ids = list(np.random.default_rng(seed).permutation(sorted(g.index)))
                    for k in range(0, len(ids), n):
                        chunk = set(ids[k:k + n])
                        for m in chunk:
                            al[m] = chunk
                allowed[ds] = al
            T3, t3, _ = run_variant(data, v, allowed=allowed, w_fixed=w1["w_all"])
            rel_at = []
            for ds, x in data.items():
                for m in x["pop"]:
                    g = x["terms"].by_a.get(m.id)
                    rel_at.append(bool(g is not None and ((g.ent >= RELATIVE_AT) & g.b.isin(allowed[ds].get(m.id, set()))).any()))
            e = t3[t3.dataset == "enveda_natural_products"]
            res.append({"noref": float((t3.new_noref - t3.base_noref).mean()), "twins": float((t3.new_twins - t3.base_twins).mean()),
                        "enveda_noref": float((e.new_noref - e.base_noref).mean()), "enveda_twins": float((e.new_twins - e.base_twins).mean()),
                        "share_with_relative_at_0.5": float(np.mean(rel_at))})
        out["batch_size"][str(n)] = {k: round(float(np.mean([r[k] for r in res])), 4) for k in res[0]}
        log(f"batch size {n}: {out['batch_size'][str(n)]}")
    rec["diagnosis"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def read_dataset(ds: str, population, v: dict, w: float) -> tuple[pd.DataFrame, dict]:
    d, pop, mols, rel = load(ds, population)
    popl = [mols[m] for m in sorted(pop)]
    chk = check_reproduction(d, popl)
    terms = Terms(mols, rel)
    T = [terms.term(m.id, v) for m in popl]
    t = reading(popl, d, T, [w] * len(popl))
    dd = d.loc[t.index]
    best = rel.groupby("a").ent.max()
    t["has_relative"] = best.reindex(t.index).fillna(0).to_numpy() >= RELATIVE_AT
    t["klass"] = dd.klass.to_numpy()
    t["never"] = (~dd.trained_on & dd.reachable & dd.no_reference_left).to_numpy()
    log(f"{ds}: {len(popl)} molecules, reproduction {chk}, with a relative at {RELATIVE_AT}: {t.has_relative.mean():.3f}")
    return t, chk


def strata_reading(t: pd.DataFrame, strata: dict) -> dict:
    from pipeline.results.isomer_rank.scripts.evaluation_refit import paired
    out = {}
    for c, lab in (("twins", "board-like (twins hidden)"), ("noref", "no reference")):
        out[lab] = {}
        for s, sel in strata.items():
            out[lab][s] = paired(t.loc[sel, f"base_{c}"].to_numpy(), t.loc[sel, f"new_{c}"].to_numpy())
            sel2 = sel & t.has_relative
            out[lab][s + ", with a batch relative"] = paired(t.loc[sel2, f"base_{c}"].to_numpy(), t.loc[sel2, f"new_{c}"].to_numpy())
    return out


def cmd_guard(a) -> None:
    """The guard of the protocol's added section: GNPS timsTOF stress, never seen, folds 0 to 4, in random batches of
    400; PubChem-only and annotated answers. Read before the external check; never fitted on."""
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    d = per_molecule(STRESS)
    pop = set(d.index[d.fold.isin(FOLDS) & ~d.trained_on])
    t, chk = read_dataset(STRESS, pop, VARIANTS[ch["label"]], ch["w"])
    out = {"reproduction": chk, "share_with_relative": round(float(t.has_relative.mean()), 4),
           **strata_reading(t, {"every": pd.Series(True, index=t.index), "annotated": t.klass == "annotated", "PubChem-only": t.klass == "pubchem_only"})}
    rec["guard"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for k, x in out["board-like (twins hidden)"].items():
        log(f"guard board-like {k}: {x}")
    for k, x in out["no reference"].items():
        log(f"guard no reference {k}: {x}")


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    rec["chosen"] = {"label": a.variant, "variant": VARIANTS[a.variant], "w": rec["development"][a.variant]["w_all"], "rule": CHOICE_RULE, "why": a.why}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen {a.variant}, w {rec['chosen']['w']:.4f}")


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    if "external" in rec:
        raise SystemExit("the external check was read already: the first reading counts")
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": ch["label"], "w": ch["w"]}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for ds in EXTERNAL:
        t, chk = read_dataset(ds, None, VARIANTS[ch["label"]], ch["w"])
        strata = {"whole dataset": pd.Series(True, index=t.index)}
        if ds == "casmi2022_transfer":
            strata = {"key row: never seen, no reference spectrum left, annotated answer": t.never & (t.klass == "annotated"),
                      "PubChem-only answers of the same stratum": t.never & (t.klass == "pubchem_only"),
                      "the whole stratum (never seen, no reference spectrum left)": t.never, **strata}
        rec["external"][ds] = {"reproduction": chk, "share_with_relative": round(float(t.has_relative.mean()), 4), **strata_reading(t, strata)}
        t.to_parquet(OUT / f"external_{ds}.parquet")
        for k, x in rec["external"][ds]["board-like (twins hidden)"].items():
            log(f"{ds} board-like {k}: {x}")
    c22 = rec["external"]["casmi2022_transfer"]["board-like (twins hidden)"]
    key = c22["key row: never seen, no reference spectrum left, annotated answer"]["difference"]
    pub = c22["PubChem-only answers of the same stratum"]["difference"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key, 4), round(0.409 + 0.57 * key, 4)],
                                   "manager_regression (not the repository's rule)": {"formula": "0.44 * key-row change + 0.63 * PubChem-only change",
                                                                                      "change": round(0.44 * key + 0.63 * pub, 4)}}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec["external"]["forecast"]))


SET_NAME = "ranker-glacier-fragments-analogues-batch"


def cmd_set(a) -> None:
    """The named set: the default set's weights and constants as they are, and the batch weight ba of the chosen variant
    (fitted on the pooled development molecules, every other weight held), from the record. No number is typed."""
    from pipeline.isomer_rank import batch_term
    from pipeline.isomer_rank import weights as W
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    if ch["label"] != CHOSEN or "external" not in rec:
        raise SystemExit("the set is written for the chosen variant after its external check")
    base_name = "ranker-glacier-fragments-analogues"
    base = json.loads(W.set_file(base_name).read_text())
    block = {k: v for k, v in base.items() if k != "provenance"}
    block.update({"ba": round(float(ch["w"]), 4), "batch_eps": batch_term.EPS, "batch_rule": batch_term.RULE})
    ext = rec["external"]["casmi2022_transfer"]["board-like (twins hidden)"]
    block["provenance"] = {
        "fitted_by": "pipeline/results/isomer_rank/scripts/batch_analogues.py development (ba alone, by the conditional log-likelihood of the answer "
                     "among the shortlisted candidates of its formula in the default set's library-off runs; every other weight held)",
        "written_by": "pipeline/results/isomer_rank/scripts/batch_analogues.py set (from the record: no number typed)",
        "record": "pipeline/results/isomer_rank/batch_analogues.json", "date": "2026-11-17",
        "other_weights": f"{base_name}'s, unchanged (its provenance: weight_sets/{base_name}.json)",
        "molecules": "folds 0 to 4 of Enveda natural products and TIMS Bench plant standards, and the never-seen molecules of Public natural products "
                     "(batches: Enveda and TIMS Bench one each, Public natural products one per source library)",
        "w_by_fold": rec["development"][CHOSEN]["w_by_fold"],
        "external_check_casmi2022_transfer_board_like": {k: ext[k] for k in ("key row: never seen, no reference spectrum left, annotated answer",
                                                                            "PubChem-only answers of the same stratum", "whole dataset")},
        "decision": "a candidate set: not the default (pipeline/results/isomer_rank/batch_analogues.md)"}
    path = W.set_file(SET_NAME)
    path.write_text(json.dumps(block, indent=1) + "\n")
    log(f"wrote {path}: ba {block['ba']}")


def cmd_stage_check(a) -> None:
    """A stage run of the batch set (stage.py --weights ranker-glacier-fragments-analogues-batch) against the harness at
    the set's ba: the answer's place of every molecule within the first 25, library off (--no-library) or board-like
    (--hide the reading's hide_twins.parquet)."""
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import weights as W
    cond = a.condition
    w = float(W.COMBINER[SET_NAME]["ba"])
    d, pop, mols, rel = load(a.dataset, None)
    terms = Terms(mols, rel)
    v = VARIANTS[CHOSEN]
    run = pd.read_parquet(Path(a.run) / "ranked.parquet", columns=["molecule_id", "rank", "key"])
    acc = catalog.answers(a.dataset).groupby("case_id").metric_key.agg(set).to_dict()
    differ, rh, rs = 0, [], []
    for m in sorted(pop):
        mo = mols[m]
        if not isinstance(mo, Molecule):
            continue
        ph = mo.places(mo.score + w * terms.term(m, v))[cond]
        g = run[run.molecule_id == m]
        hit = g[g.key.isin(acc.get(m, set()))]
        ps = float(hit["rank"].min()) if len(hit) else np.nan
        if not ((np.isnan(ph) and np.isnan(ps)) or ph == ps) and (ph <= CUT or ps <= CUT):
            differ += 1
        reach = bool(d.at[m, "reachable"]) or cond == "nolib"
        rh.append(rr(ph) if reach else 0.0)
        rs.append(rr(ps) if reach else 0.0)
    log(f"{a.dataset} {cond}: {len(rh)} molecules, {differ} places within {CUT} differ; MRR@25 harness {np.mean(rh):.4f}, stage {np.mean(rs):.4f}")


def cmd_additivity(a) -> None:
    """The chosen variant at the set's ba on top of another set's runs (BATCH_TREE, BATCH_BASE: the integration branch's
    combined set), on the development folds of Enveda natural products and TIMS Bench plant standards only (its runs
    hold no other development dataset). Development only: no external dataset is read."""
    from pipeline.isomer_rank import weights as W
    global DEV
    DEV = ("enveda_natural_products", "timsbench_plant_standards")
    rec = json.loads(RECORD.read_text())
    data = dev_data()
    w = float(W.COMBINER[SET_NAME]["ba"])
    T, t, _ = run_variant(data, VARIANTS[CHOSEN], w_fixed=w)
    T2, t2, w2 = run_variant(data, VARIANTS[CHOSEN])
    out = {"tree": str(TREE), "base": BASE, "reproduction": {ds: x["check"] for ds, x in data.items()}, "ba_held": w, "reading_at_ba": summarise(data, t),
           "ba_refitted_on_this_base": w2, "reading_cross_fitted": summarise(data, t2)}
    rec.setdefault("additivity", {})[BASE] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for lab, r in (("ba held", out["reading_at_ba"]), ("refitted", out["reading_cross_fitted"])):
        for g in ("enveda_natural_products", "pooled"):
            x = r[g]["every"]
            log(f"{BASE} {lab} {g}: no reference {x['noref']['difference']:+.4f} {x['noref']['interval']} board-like {x['twins']['difference']:+.4f} {x['twins']['interval']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pairs")
    s.add_argument("--processes", type=int, default=7)
    s.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("premise")
    s.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    s = sub.add_parser("development")
    s.add_argument("--variants", nargs="+")
    sub.add_parser("diagnose")
    sub.add_parser("guard")
    sub.add_parser("set")
    sub.add_parser("additivity")
    s = sub.add_parser("stage-check")
    s.add_argument("--dataset", required=True, choices=DATASETS)
    s.add_argument("--run", required=True, help="a stage run's directory of the batch set on that dataset")
    s.add_argument("--condition", default="nolib", choices=("nolib", "twins"))
    sub.add_parser("external")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True, choices=list(VARIANTS))
    s.add_argument("--why", required=True)
    a = ap.parse_args()
    {"pairs": cmd_pairs, "premise": cmd_premise, "development": cmd_development, "diagnose": cmd_diagnose, "guard": cmd_guard, "external": cmd_external,
     "choose": cmd_choose, "set": cmd_set, "stage-check": cmd_stage_check, "additivity": cmd_additivity}[a.cmd](a)


if __name__ == "__main__":
    main()
