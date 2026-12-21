"""A pseudo-rare development view: the development answers given the documentation of rarer answers (branch exp-rare-view,
18 November 2026). Page: pipeline/results/isomer_rank/rare_view.md.

The development answers that the ranker never saw are well-documented compounds (76 % of the timsTOF answers are in 8 or
more COCONUT collections); CASMI 2022 transfer's key-row answers are not (13 %). This view keeps every development
molecule's spectra and candidates, and replaces only the ANSWER's documentation features by those of an answer drawn from a
target population; the competitors keep theirs. The features replaced, jointly from one drawn target answer:
  - the literature counts behind the prior's lambda term (pmid_count, patent_count),
  - npflag's flag (in_coconut or in_taxonomy),
  - npobt's column (the key in coconut_obtainable.parquet),
  - the graded supplier weight of the "sources" set (the key's weight in coconut_sources_weighted.parquet).
What stays the answer's own: its structure (hence NP-likeness and the class-share NP prior), its annotated class (every
target answer is annotated by the stage's own flags), and every spectral term (the ranker's cosine, GLACIER's, the
fragment, loss and analogue terms). The shortlist is drawn again from every candidate's values, as the stage would; a
candidate that enters it and was not in the base's real shortlist has no GLACIER, fragment or analogue term (it was not
simulated; combined.py's pseudo-PubChem-only view does the same).

Targets (features only, never rankings):
  T1  CASMI 2022 transfer's key-row answers (never seen, no reference spectrum left, annotated answer; 172)
  T2  the rare answers of Public natural products (source_prior.md's rare view, folds 0 to 4, no reference left; 387)
Several draws per molecule (DRAWS), a fixed seed. The mixture: 17.5 % plain view, 82.5 % pseudo-rare view, per molecule
(the archive's estimate of the hidden answers with a public spectrum is 16 % to 19 %).

  external     the recorded external differences, paired by molecule from the kept stage runs (no new reading)
  validate     the plain view, T1, T2 and the mixtures for every named set; the validation table
  fit          (step 3) the prior-side weights on the mixture view, out of fold
  rr SET       the per-molecule reciprocal ranks of a named set on every view (python: rare_view.rr_table(name))

Read-only on every build/ but this checkout's.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import combined as C  # noqa: E402

OUT = ROOT / "build" / "rare_view"
COMBINED = Path("/home/dean/mass-spec-exp-combined/build/combined")  # the captures of every base (read only)
COMBINED_RUNS = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")  # the sets' stage runs (read only)
SOURCES_RUNS = Path("/home/dean/mass-spec-exp-source-prior/build/evaluation_runs/branches/exp-source-prior")  # the sources set's (read only)
OBT_TABLE = ROOT / "build" / "isomer_rank" / "coconut_obtainable.parquet"  # copied from ship-obtainable's build
WEIGHTED_TABLE = ROOT / "build" / "isomer_rank" / "coconut_sources_weighted.parquet"  # copied from exp-source-prior's build
SOURCES_SET_FILE = OUT / "sources_set.json"  # exp-source-prior's weight_sets/...-sources.json, copied
T2_LIST = ROOT / "pipeline/results/isomer_rank/rare_view_t2_molecules.csv"  # source_prior_rare_view.csv, copied
RECORD = ROOT / "pipeline/results/isomer_rank/rare_view.json"
DRAWS = 8
SEED = 20261118
MIX_PLAIN = 0.175
VENDOR = C.NEW_SET + "-obtainable"
VENDOR_SIB = C.ANNOTATED_SET + "-obtainable"
SOURCES = C.NEW_SET + "-sources"
CONDITIONS = ("noref", "twins")  # the primary condition first: every reference of the answer hidden (the key row has none left)

# name: (set of weights, captured base, analogue form, cosine)
SETS = {
    "default": (C.DEFAULT, "b00", "default", "sim67"),
    "first set": (C.NEW_SET, "e11", "sub5_top3", "mean3"),
    "sibling": (C.ANNOTATED_SET, "e10", "sub5_top3", "mean3"),
    "vendor set": (VENDOR, "e11", "sub5_top3", "mean3"),
    "vendor sibling": (VENDOR_SIB, "e10", "sub5_top3", "mean3"),
    "sources set": (SOURCES, "e11", "sub5_top3", "mean3"),
    "ensemble alone": (C.ENSEMBLE, "b10", "default", "mean3"),
    "npflag alone": (C.NPFLAG, "b00", "default", "sim67"),
    "npshare alone": (C.NPSHARE, "b01", "default", "sim67"),
}
SETS2 = {"step C": (VENDOR + "-refit-c", "stepc+e11", "sub5_top3", "mean3")}  # the follow-up's: read with the union of captures
# (treatment, reference, recorded external key-row difference, its 95 % interval, where it was read)
PAIRS = [
    ("first set", "default", None, None, "exp-combined stage runs"),
    ("sibling", "default", None, None, "exp-combined stage runs"),
    ("vendor set", "first set", None, None, "exp-combined stage runs"),
    ("vendor sibling", "sibling", None, None, "exp-combined stage runs"),
    ("sources set", "vendor set", None, None, "exp-combined and exp-source-prior stage runs"),
    ("ensemble alone", "default", 0.0263, (0.0091, 0.0464), "ranker_ensemble.md"),
    ("npflag alone", "default", 0.0128, (0.0046, 0.0231), "annotated_subclass.md"),
    ("npshare alone", "default", 0.0004, (-0.0165, 0.0166), "structure_prior.md (form B before the shortlist)"),
]
RUN_COLUMN = {"default": ("ranker_glacier_fragments_analogues", COMBINED_RUNS), "first set": (C.treatment_label(C.NEW_SET), COMBINED_RUNS),
              "sibling": (C.treatment_label(C.ANNOTATED_SET), COMBINED_RUNS), "vendor set": (C.treatment_label(VENDOR), COMBINED_RUNS),
              "vendor sibling": (C.treatment_label(VENDOR_SIB), COMBINED_RUNS), "sources set": (C.treatment_label(SOURCES), SOURCES_RUNS)}


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def setup() -> None:
    """combined.py reads the captures from exp-combined (read only); the analogue harness's caches are this checkout's."""
    import analogue_variants_read as AVR
    from pipeline.isomer_rank import weights as W
    C.OUT = COMBINED
    OUT.mkdir(parents=True, exist_ok=True)
    AVR.CAPTURED = OUT
    if not (OUT / "library_flags.parquet").exists():
        shutil.copy(COMBINED / "library_flags.parquet", OUT / "library_flags.parquet")
    C.install(C.PROVISIONAL, C.provisional_block())
    if SOURCES not in W.COMBINER:
        block = json.loads(SOURCES_SET_FILE.read_text())
        C.install(SOURCES, {k: v for k, v in block.items() if k != "provenance"})
    if STEPC not in W.COMBINER:
        C.install(STEPC, {k: v for k, v in json.loads(STEPC_FILE.read_text()).items() if k != "provenance"})
    if RARE_SET not in W.COMBINER and RARE_SET_RECORD.exists():  # step 3's set, kept as a record (it names lambda: not a shipped set)
        C.install(RARE_SET, {k: v for k, v in json.loads(RARE_SET_RECORD.read_text()).items() if k != "provenance"})


# ------------------------------------------------------------------------------------------ the features and targets

@dataclass
class Feats:
    pmid: np.ndarray
    patent: np.ndarray
    flag: np.ndarray
    obt: np.ndarray
    g: np.ndarray
    ann: np.ndarray | None = None  # the annotated class, when a view changes it (the pseudo-PubChem-only view)

    def copy(self) -> "Feats":
        return Feats(*(np.array(x, copy=True) for x in (self.pmid, self.patent, self.flag, self.obt, self.g)),
                     None if self.ann is None else np.array(self.ann, copy=True))


def key_lookup(keys) -> tuple[np.ndarray, np.ndarray]:
    from pipeline.isomer_rank import annotation_kind
    obt = annotation_kind.obtainable(list(keys), OBT_TABLE)
    import pyarrow as pa
    import pyarrow.compute as pc
    t = pq.read_table(WEIGHTED_TABLE, columns=["key", "weight"])
    held = t.column("key").combine_chunks().cast(pa.string())
    w = t.column("weight").to_numpy().astype(np.float64)
    i = pc.index_in(pa.array(list(keys), pa.string()), value_set=held).fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64)
    return obt, np.where(i >= 0, w[np.maximum(i, 0)], 0.0)


def answer_features(ds: str, mols) -> pd.DataFrame:
    """One row per molecule: its first annotated answer row's documentation features (the stage's own class)."""
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import score as S
    import pyarrow.compute as pc
    path = C.TREE / ds / C.VIEW / "formula_to_isomer" / "candidates.parquet"
    cols = ["molecule_id", "key", "pmid_count", "patent_count", *S.ANNOTATION_FLAGS]
    c = pq.read_table(path, columns=list(dict.fromkeys(cols)), filters=pc.field("molecule_id").isin(list(mols))).to_pandas()
    c["row"] = np.arange(len(c))
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    c = c[[k in acc.get(m, ()) for m, k in zip(c.molecule_id, c.key)]]
    c = c.assign(annotated=c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1))
    a = c[c.annotated].sort_values("row").groupby("molecule_id").head(1).copy()
    a["flag"] = a.in_coconut.fillna(False).astype(bool) | a.in_taxonomy.fillna(False).astype(bool)
    a["obt"], a["g"] = key_lookup(a.key.to_numpy())
    a["pmid"] = a.pmid_count.fillna(0).to_numpy(np.float64)
    a["patent"] = a.patent_count.fillna(0).to_numpy(np.float64)
    return a[["molecule_id", "key", "pmid", "patent", "flag", "obt", "g"]].reset_index(drop=True)


def targets() -> dict:
    """T1 and T2: the target answers' features (features only)."""
    p = OUT / "targets.parquet"
    if p.exists():
        t = pd.read_parquet(p)
        return {k: g.drop(columns="target").reset_index(drop=True) for k, g in t.groupby("target")}
    d = C.molecules("casmi2022_transfer")
    key = dict(C.rows_of("casmi2022_transfer", d))["key row: never seen, no reference spectrum left, annotated answer"]
    t1 = answer_features("casmi2022_transfer", d.index[np.asarray(key)])
    lst = pd.read_csv(T2_LIST)
    t2 = answer_features("public_natural_products", lst.molecule_id.astype(str))
    log(f"targets: T1 {len(t1)} of {int(np.asarray(key).sum())} key-row molecules, T2 {len(t2)} of {len(lst)} listed (an annotated answer row)")
    pd.concat([t1.assign(target="T1"), t2.assign(target="T2")]).to_parquet(p, index=False)
    return {"T1": t1, "T2": t2}


def describe(df: pd.DataFrame) -> dict:
    return {"n": int(len(df)), "npobt": round(float(df.obt.mean()), 3), "npflag": round(float(df.flag.mean()), 3),
            "pmid_median": float(df.pmid.median()), "pmid_0": round(float((df.pmid == 0).mean()), 3),
            "g_median": round(float(df.g.median()), 3)}


# ------------------------------------------------------------------------------------------------ the views

class View:
    """One development dataset's every candidate (combined.Full) with npobt, the sources weight, the no-reference
    promoted order, and its molecules with an annotated answer."""

    def __init__(self, ds: str, mols):
        import analogue_variants_read as AVR
        self.ds = ds
        f = C.Full(ds, mols)
        self.f = f
        obt, g = key_lookup(f.key)
        self.real = Feats(f.pmid.astype(np.float64), f.patent.astype(np.float64), f.flag.astype(bool), obt, g)
        prom = AVR.promoted(ds, "noref")
        order = {(m, k): i for m, ks in prom.items() for i, k in enumerate(ks)}
        ids = f.mol_ids[f.mol]
        self.prom = {"twins": f.promoted_order,
                     "noref": np.array([order.get((m, k), 1e9) for m, k in zip(ids, f.key)], np.float64)}
        has_ann = np.zeros(f.n_mol, bool)
        np.logical_or.at(has_ann, f.mol[f.answer], f.ann[f.answer])
        self.population = has_ann  # per molecule: an annotated answer (the view's molecules)
        self.ans_rows = np.flatnonzero(f.answer)
        self.ans_mol = f.mol[self.ans_rows]

    def pseudo(self, target: pd.DataFrame, draw: int) -> Feats:
        """The answer rows' features replaced by one target answer's, drawn per molecule (seed SEED + draw)."""
        rng = np.random.default_rng(SEED + draw)
        j = rng.integers(0, len(target), self.f.n_mol)
        x = self.real.copy()
        sel = self.population[self.ans_mol]
        r, jm = self.ans_rows[sel], j[self.ans_mol[sel]]
        x.pmid[r], x.patent[r] = target.pmid.to_numpy()[jm], target.patent.to_numpy()[jm]
        x.flag[r], x.obt[r], x.g[r] = target.flag.to_numpy(bool)[jm], target.obt.to_numpy(bool)[jm], target.g.to_numpy()[jm]
        return x


@dataclass
class Cfg:
    """A set's prior-side weights, and its spectral weights (f, l, an) with its base and form."""
    name: str
    base: str
    form: str
    cos: str
    f: float
    l: float
    an: float
    lam: float
    nps: tuple | None = None
    npflag: float | None = None
    npobt: float | None = None
    weighted: bool = False
    extra: dict = field(default_factory=dict)
    b: float | None = None  # the cosine's weight when the set names its own (else its checkpoint set's)
    c: float | None = None  # GLACIER's weight: read only by a cfg on a union base ("stepc+e11", "e11+stepc")


def cfg_of(label: str) -> Cfg:
    from pipeline.isomer_rank import weights as W
    name, base, form, cos = SETS[label]
    w = W.COMBINER[name]
    return Cfg(name, base, form, cos, float(w["f"]), float(w["l"]), float(w["an"]), float(w.get("lambda", W.COMBINER["ranker"]["lambda"])),
               (float(w["np_annotated"]), float(w["np_pubchem_only"])) if "np_pubchem_only" in w else None,
               float(w["npflag"]) if "npflag" in w else None, float(w["npobt"]) if "npobt" in w else None, bool(w.get("npobt_weighted", False)),
               b=float(w["b"]) if "b" in w else None, c=float(w["c"]) if "c" in w else None)


def priors(v: View, x: Feats, c: Cfg) -> tuple[np.ndarray, np.ndarray]:
    """The stage's prior before the shortlist (class term, the class-share NP spread when the set has it, lambda times
    the literature) and the final prior (times npflag's and npobt's spreads, after the shortlist)."""
    from pipeline.isomer_rank import annotation_kind, score as S, structure_prior
    f = v.f
    ann = f.ann if x.ann is None else x.ann
    spread = None if c.nps is None else structure_prior.share_spread(f.mol, ann, f.np, c.nps[0], c.nps[1])
    p1 = S.prior(ann, f.mol, x.pmid, x.patent, c.lam, f.q, f.n_mol, spread=spread)
    if c.npflag is None and c.npobt is None:
        return p1, p1
    fs = np.ones(len(ann))
    if c.npflag is not None:
        fs = fs * annotation_kind.spread(ann, x.flag, c.npflag)
    if c.npobt is not None:
        fs = fs * (np.where(ann, np.exp(c.npobt * x.g), 1.0) if c.weighted else np.where(ann & x.obt, np.exp(c.npobt), 1.0))
    return p1, S.prior(ann, f.mol, x.pmid, x.patent, c.lam, f.q, f.n_mol, spread=fs if spread is None else spread * fs)


def b_of(cos: str) -> float:
    from pipeline.isomer_rank import weights as W
    return float(W.COMBINER["ranker"]["b"] if cos == "sim67" else W.COMBINER["ranker-mean-of-three"]["b"])


def read(v: View, x: Feats, c: Cfg, T: tuple[np.ndarray, np.ndarray]) -> dict:
    """Each molecule's reciprocal rank (MRR@25 terms) under both conditions: the shortlist drawn by prior + formula +
    b * cosine, the base's real shortlist's terms T on the rows both hold, the final prior's division after it."""
    f = v.f
    p1, p2 = priors(v, x, c)
    s1 = p1 + f.formula + (b_of(c.cos) if c.b is None else c.b) * f.cos[c.cos]
    perm = np.lexsort((f.row, f.formula_rank, -s1, f.mol))
    pm = f.mol[perm]
    pos = np.arange(len(perm)) - np.searchsorted(pm, pm)
    short = np.zeros(len(s1), bool)
    short[perm[pos < 100]] = True
    real_rows, Tv = T
    k = np.searchsorted(real_rows, f.row)
    k = np.minimum(k, len(real_rows) - 1)
    in_real = real_rows[k] == f.row
    t = np.where(short & in_real, Tv[k], 0.0)
    score = s1 + (p2 - p1) + t
    out = {}
    for cond in CONDITIONS:
        perm = np.lexsort((f.row, f.formula_rank, -score, v.prom[cond], f.mol))
        pm = f.mol[perm]
        place_of = np.empty(len(perm), np.int64)
        place_of[perm] = np.arange(len(perm)) - np.searchsorted(pm, pm) + 1
        place = np.full(f.n_mol, np.inf)
        np.minimum.at(place, f.mol[f.answer], place_of[f.answer])
        ok = (place <= C.CUT) & f.reach
        out[cond] = np.where(ok, 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)
    ins = np.zeros(f.n_mol, bool)
    np.logical_or.at(ins, f.mol[f.answer], short[f.answer])
    out["in_shortlist"] = ins.astype(float)
    return out


def read_fast(v: View, x: Feats, c: Cfg, T: tuple[np.ndarray, np.ndarray], conditions=CONDITIONS) -> dict:
    """read() without the two full sorts by condition: the shortlist from one argsort of a composite key (molecule,
    then s1 descending; an exact tie in s1 is broken arbitrarily instead of by formula_rank and row), and the answer's
    place by counting the rows ahead of the molecule's best answer row (exact). Checked against read() by `check-fast`."""
    f = v.f
    p1, p2 = priors(v, x, c)
    s1 = p1 + f.formula + (b_of(c.cos) if c.b is None else c.b) * f.cos[c.cos]
    lo, hi = float(np.min(s1)), float(np.max(s1))
    key = f.mol.astype(np.float64) * (hi - lo + 1.0) + (hi - s1)
    perm = np.argsort(key, kind="stable")
    pm = f.mol[perm]
    pos = np.arange(len(perm)) - np.searchsorted(pm, pm)
    short = np.zeros(len(s1), bool)
    short[perm[pos < 100]] = True
    real_rows, Tv = T
    k = np.minimum(np.searchsorted(real_rows, f.row), len(real_rows) - 1)
    in_real = real_rows[k] == f.row
    score = s1 + (p2 - p1) + np.where(short & in_real, Tv[k], 0.0)
    out = {}
    ar = np.flatnonzero(f.answer)
    for cond in conditions:
        pr = v.prom[cond]
        o = np.lexsort((f.row[ar], f.formula_rank[ar], -score[ar], pr[ar], f.mol[ar]))
        am = f.mol[ar][o]
        first = np.r_[True, am[1:] != am[:-1]]
        best = ar[o][first]
        bm = f.mol[best]
        P, S_, F, R = (np.full(f.n_mol, np.nan) for _ in range(4))
        P[bm], S_[bm], F[bm], R[bm] = pr[best], score[best], f.formula_rank[best], f.row[best]
        Pm, Sm, Fm, Rm = P[f.mol], S_[f.mol], F[f.mol], R[f.mol]
        less = (pr < Pm) | ((pr == Pm) & ((score > Sm) | ((score == Sm) & ((f.formula_rank < Fm) | ((f.formula_rank == Fm) & (f.row < Rm))))))
        place = np.full(f.n_mol, np.inf)
        place[bm] = 1 + np.bincount(f.mol, weights=less.astype(np.float64), minlength=f.n_mol)[bm]
        ok = (place <= C.CUT) & f.reach
        out[cond] = np.where(ok, 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)
    ins = np.zeros(f.n_mol, bool)
    np.logical_or.at(ins, f.mol[f.answer], short[f.answer])
    out["in_shortlist"] = ins.astype(float)
    return out


# --------------------------------------------------------------------------------------------- the harness, loaded

class Harness:
    def __init__(self, processes: int = 6, datasets=C.DEV):
        import analogue_variants_read as AVR
        setup()
        self.datasets = tuple(datasets)
        self.mols = {ds: C.dev_molecules(ds) for ds in self.datasets}
        self.views = {ds: View(ds, self.mols[ds]) for ds in self.datasets}
        log("views: " + ", ".join(f"{ds} {v.f.n_mol} molecules ({int(v.population.sum())} with an annotated answer), {len(v.f.row):,} rows"
                                  for ds, v in self.views.items()))
        self.targets = targets()
        self.data, self.K = {}, {}
        self.processes = processes
        self.AVR = AVR
        self.pseudo = {}  # (target, draw, ds): Feats

    def base(self, b: str, form: str):
        AVR = self.AVR
        if (b, form) not in self.K:
            if b not in self.data:
                self.data[b] = [C.Data(ds, b, self.mols[ds]) for ds in self.datasets]
            Ks = AVR.compute_K(self.data[b], {form: AVR.VARIANTS[form]}, self.processes)
            self.K[(b, form)] = {d.ds: AVR.ana_of(d.short, Ks[d.ds][0], Ks[d.ds][1][:, 0], AVR.EPS) for d in self.data[b]}
            log(f"base {b}, form {form}: analogue term computed")
        return self.data[b], self.K[(b, form)]

    def union(self, order: tuple) -> dict:
        """Per dataset, every row shortlisted in any of the captures named (e11: the vendor set's base; stepc: the step-C
        set's own capture, exp-annotated-refit), with its raw GLACIER, fragment, loss and analogue values (the substructure
        form in both), the first capture named giving a row held by both (their centrings differ a little)."""
        if not hasattr(self, "_union"):
            self._union = {}
        if order not in self._union:
            out = {}
            for ds in self.datasets:
                frames = []
                for src in order:
                    if src == "e11":
                        if "e11" not in self.data:
                            self.data["e11"] = [C.Data(x, "e11", self.mols[x]) for x in self.datasets]
                        r = next(x for x in self.data["e11"] if x.ds == ds).short
                    else:
                        r = pd.read_parquet(STEPC_CAPTURES / ds / "rows.parquet")
                        r = r[r.shortlisted & r.molecule_id.isin(set(self.mols[ds]))]
                    frames.append(r[["row", "raw_glacier", "raw_frag", "raw_loss", "raw_ana"]])
                u = pd.concat(frames, ignore_index=True).drop_duplicates("row", keep="first").sort_values("row")
                out[ds] = (u.row.to_numpy(), np.nan_to_num(u.raw_glacier.to_numpy()), u.raw_frag.to_numpy(), u.raw_loss.to_numpy(), u.raw_ana.to_numpy())
            self._union[order] = out
            log(f"union of {order}: " + ", ".join(f"{ds} {len(v[0]):,} rows" for ds, v in out.items()))
        return self._union[order]

    def T(self, c: Cfg, ds: str) -> tuple[np.ndarray, np.ndarray]:
        if "+" in c.base:
            rows, G, FR, LO, AN = self.union(tuple(c.base.split("+")))[ds]
            return rows, c.c * G + c.f * FR + c.l * LO + c.an * AN
        datas, ana = self.base(c.base, c.form)
        d = next(x for x in datas if x.ds == ds)
        s = d.short
        Tv = s.simulated.to_numpy() + c.f * s.raw_frag.to_numpy() + c.l * s.raw_loss.to_numpy() + c.an * ana[ds]
        rows = s.row.to_numpy()
        o = np.argsort(rows)
        return rows[o], Tv[o]

    def feats(self, view: str, draw: int, ds: str) -> Feats:
        if view == "plain":
            return self.views[ds].real
        k = (view, draw, ds)
        if k not in self.pseudo and view == "PO":  # the pseudo-PubChem-only view (structure_prior.md): the answer re-classed, no literature
            v = self.views[ds]
            x = v.real.copy()
            x.ann = v.f.ann & ~v.f.answer
            x.pmid[v.ans_rows], x.patent[v.ans_rows] = 0.0, 0.0
            self.pseudo[k] = x
        if k not in self.pseudo:
            self.pseudo[k] = self.views[ds].pseudo(self.targets[view], draw)
        return self.pseudo[k]

    def rr(self, c: Cfg, fast: bool = False) -> pd.DataFrame:
        """One row per molecule with an annotated answer: rr under the plain view, T1 and T2 (mean over the draws),
        and the mixtures, both conditions."""
        frames = []
        for ds in self.datasets:
            v = self.views[ds]
            T = self.T(c, ds)
            rd = read_fast if fast else read
            res = {"plain": rd(v, v.real, c, T), "PO": rd(v, self.feats("PO", 0, ds), c, T)}
            for tg in ("T1", "T2"):
                rs = [rd(v, self.feats(tg, k, ds), c, T) for k in range(DRAWS)]
                res[tg] = {cond: np.mean([r[cond] for r in rs], axis=0) for cond in (*CONDITIONS, "in_shortlist")}
            pop = v.population
            df = pd.DataFrame({"dataset": ds, "molecule_id": v.f.mol_ids[pop], "fold": v.f.fold[pop]})
            for view in ("plain", "T1", "T2", "PO"):
                for cond in (*CONDITIONS, "in_shortlist"):
                    df[f"{view}_{cond}"] = res[view][cond][pop]
            for tg in ("T1", "T2"):
                for cond in CONDITIONS:
                    df[f"mix{tg}_{cond}"] = MIX_PLAIN * df[f"plain_{cond}"] + (1 - MIX_PLAIN) * df[f"{tg}_{cond}"]
            for cond in CONDITIONS:
                df[f"obj_{cond}"] = W_T1 * df[f"T1_{cond}"] + W_PO * df[f"PO_{cond}"]
            frames.append(df)
        return pd.concat(frames, ignore_index=True)


def register(label: str, set_name: str, base: str = "e11", form: str = "sub5_top3", cos: str = "mean3") -> None:
    """Name another set of weights for rr_table: its captured base (b00 sim67 plain prior; b10 mean of three; b01 sim67 with
    the NP share before the shortlist; e11 mean of three with it; e10 the mean of three without it), its analogue form
    (default, sub5_top3) and cosine (sim67, mean3). The set must be in weight_sets/ (or installed with combined.install)."""
    SETS[label] = (set_name, base, form, cos)


def rr_table(label: str, processes: int = 6, harness: Harness | None = None, fast: bool = True) -> pd.DataFrame:
    """The per-molecule reciprocal ranks of a named set (a key of SETS, or a set name with its base) on the plain view,
    T1, T2 and the mixtures (columns <view>_<condition>; condition noref: every reference of the answer hidden, twins:
    board-like)."""
    h = harness or Harness(processes)
    return h.rr(cfg_of(label), fast=fast)


# ---------------------------------------------------------------------------------------------- the external record

def external_pairs() -> list:
    """Each pair's recorded external key-row difference (CASMI 2022 transfer, board-like, paired by molecule), from the
    kept stage runs where they exist, else the page that recorded it."""
    import analogue_variants_read as AVR
    ds = "casmi2022_transfer"
    d = C.molecules(ds)
    key = dict(C.rows_of(ds, d))["key row: never seen, no reference spectrum left, annotated answer"]
    ids = d.index[np.asarray(key)]
    reach = d.reachable.reindex(ids).to_numpy(bool)
    rr = {}
    for lab, (col, runs) in RUN_COLUMN.items():
        pm = pd.read_parquet(runs / ds / C.VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        rr[lab] = np.where(reach, C.rr_of(pm[f"place_{col}_twins"].reindex(ids).fillna(np.inf)), 0.0)
    pm = pd.read_parquet(SOURCES_RUNS / ds / C.VIEW / "per_molecule.parquet")
    pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
    same = int((np.where(reach, C.rr_of(pm["place_ranker_glacier_fragments_analogues_twins"].reindex(ids).fillna(np.inf)), 0.0) == rr["default"]).sum())
    out = []
    for t, r, diff, ci, src in PAIRS:
        if diff is None:
            dl = rr[t] - rr[r]
            lo, hi = AVR.boot(dl)
            diff, ci = round(float(dl.mean()), 4), (round(lo, 4), round(hi, 4))
            n_up, n_down = int((dl > 0).sum()), int((dl < 0).sum())
        else:
            n_up = n_down = None
        out.append({"pair": f"{t} minus {r}", "treatment": t, "reference": r, "external": diff, "lo": ci[0], "hi": ci[1],
                    "excludes_zero": bool(ci[0] > 0 or ci[1] < 0), "up": n_up, "down": n_down, "source": src})
    return out, {"key_row_molecules": int(len(ids)), "default_equal_in_both_trees": same}


# ------------------------------------------------------------------------------------------------- validation

VIEWS = ("plain", "T1", "T2", "mixT1", "mixT2")


def validate(a) -> None:
    h = Harness(a.processes)
    ext, ext_info = external_pairs()
    log("external: " + "; ".join(f"{e['pair']} {e['external']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}]" for e in ext))
    per = {}
    for lab in SETS:
        per[lab] = h.rr(cfg_of(lab))
        log(f"{lab}: read " + ", ".join(f"{v} {per[lab][f'{v}_noref'].mean():.4f}" for v in VIEWS))
    allp = pd.concat([df.assign(set=lab) for lab, df in per.items()], ignore_index=True)
    allp.to_parquet(OUT / "validate_per_molecule.parquet", index=False)
    # the reproduction check: the plain view's board-like reading against combined.py's recorded per-molecule reading
    rec = pd.read_parquet(COMBINED / "dev_per_molecule.parquet")
    check = {}
    for lab, conf in (("default", "default"), ("ensemble alone", "ensemble alone, as shipped"), ("npshare alone", "npshare alone, as shipped"),
                      ("npflag alone", "npflag alone, as shipped")):
        r = rec[rec.config == conf].set_index(["dataset", "molecule_id"])
        x = per[lab].set_index(["dataset", "molecule_id"])
        r = r.reindex(x.index)
        check[lab] = {"twins_equal": int(np.isclose(x.plain_twins, r.rr_twins).sum()), "noref_equal": int(np.isclose(x.plain_noref, r.rr_noref).sum()),
                      "molecules": int(len(x))}
    log(f"reproduction of combined.py's recorded per-molecule reading: {check}")
    rows = []
    for e in ext:
        x, y = per[e["treatment"]], per[e["reference"]]
        row = dict(e)
        for cond in CONDITIONS:
            for v in VIEWS:
                dl = (x[f"{v}_{cond}"] - y[f"{v}_{cond}"]).to_numpy()
                lo, hi = h.AVR.boot(dl)
                row[f"{v}_{cond}"] = {"diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4)}
        rows.append(row)
    summary = {}
    exv = np.array([r["external"] for r in rows])
    sig = np.array([r["excludes_zero"] for r in rows])
    for cond in CONDITIONS:
        for v in VIEWS:
            dv = np.array([r[f"{v}_{cond}"]["diff"] for r in rows])
            summary[f"{v}_{cond}"] = {"correlation": round(float(np.corrcoef(exv, dv)[0, 1]), 3), "mae": round(float(np.abs(exv - dv).mean()), 4),
                                      "signs_of_significant": f"{int((np.sign(dv[sig]) == np.sign(exv[sig])).sum())} of {int(sig.sum())}",
                                      "all_signs": bool((np.sign(dv[sig]) == np.sign(exv[sig])).all())}
    usable = {}
    for cond in CONDITIONS:
        for v in VIEWS[1:]:
            s = summary[f"{v}_{cond}"]
            usable[f"{v}_{cond}"] = bool(s["all_signs"] and s["mae"] < summary[f"plain_{cond}"]["mae"])
    out = {"rule": USABLE_RULE, "draws": DRAWS, "seed": SEED, "mix_plain": MIX_PLAIN, "external_info": ext_info,
           "targets": {k: describe(t) for k, t in h.targets.items()},
           "development_answers": {ds: describe(pd.DataFrame({"pmid": v.real.pmid[v.ans_rows], "flag": v.real.flag[v.ans_rows],
                                                             "obt": v.real.obt[v.ans_rows], "g": v.real.g[v.ans_rows]})) for ds, v in h.views.items()},
           "molecules": {ds: int(v.population.sum()) for ds, v in h.views.items()}, "reproduction": check,
           "levels": {lab: {f"{v}_{cond}": round(float(df[f"{v}_{cond}"].mean()), 4) for v in VIEWS for cond in CONDITIONS} for lab, df in per.items()},
           "in_shortlist": {lab: {v: round(float(df[f"{v}_in_shortlist"].mean()), 4) for v in ("plain", "T1", "T2")} for lab, df in per.items()},
           "pairs": rows, "summary": summary, "usable": usable}
    (OUT / "validate.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    log(json.dumps(summary, indent=1))
    log(f"usable: {usable}")


USABLE_RULE = ("Written before the validation was read (exp-rare-view, 18 November 2026): the view is usable if, on the primary condition "
               "(no reference left: every reference of the answer hidden, as CASMI 2022 transfer's key row has none), it gets the sign of every "
               "recorded external difference whose 95 % interval excludes zero, and its mean absolute error against the external column is below "
               "the plain view's. The board-like condition is reported for information.")


# ------------------------------------------------------------------------------------------------- step 3: the fit

PARAMS = ("npobt", "npflag", "lam", "np_annotated", "np_pubchem_only")  # the prior-side weights; f, l, an (and a, b, c) held at the vendor set's
GRID = {"lam": (-0.1, -0.05, -0.02, 0.0, 0.0143, 0.05, 0.1),
        "npflag": (0.0, 1.0, 2.0, 3.4012, 4.5, 6.0),
        "npobt": (0.0, 0.5, 1.0986, 1.6, 2.2, 3.0),
        "np_annotated": (0.0, 0.3, 0.5654, 0.9, 1.3),
        "np_pubchem_only": (0.0, 1.2, 2.47, 3.5)}
FIT_RULE = ("Written before any reading of step 3 (exp-rare-view, 18 November 2026): the prior-side weights (lambda, npflag, npobt, np_annotated, "
            "np_pubchem_only) are fitted by coordinate ascent over GRID from the vendor set's values (two passes at most; a tie within 1e-4 keeps the "
            "current value) on the mixture view (17.5 % plain, 82.5 % pseudo-rare under T1), MRR@25 with every reference of the answer hidden, "
            "pooled over the development molecules with an annotated answer; f, l, an held at the vendor set's. Each fold is read with the weights "
            "fitted on the other four. A new named set (the ascent on all five folds) is written only if the out-of-fold mixture view gains over "
            "the vendor set with a 95 % interval above zero; then it is read once on CASMI 2022 transfer and CASMI 2017. The same fit under T2 is "
            "reported on development only.")
_H: "Harness | None" = None
_T: dict = {}


def _point_cfg(p: tuple) -> Cfg:
    c = cfg_of("vendor set")
    w = dict(zip(PARAMS, p))
    c.npobt, c.npflag, c.lam = w["npobt"], w["npflag"], w["lam"]
    c.nps = (w["np_annotated"], w["np_pubchem_only"])
    return c


def _eval(args) -> tuple:
    """One point: per molecule, the mixture's reciprocal rank (no reference left) under T1 and T2, and the plain view's."""
    p = args
    c = _point_cfg(p)
    out = {"plain": [], "T1": [], "T2": []}
    for ds in _H.datasets:
        v = _H.views[ds]
        pop = v.population
        out["plain"].append(read_fast(v, v.real, c, _T[ds], ("noref",))["noref"][pop])
        for tg in ("T1", "T2"):
            out[tg].append(np.mean([read_fast(v, _H.feats(tg, k, ds), c, _T[ds], ("noref",))["noref"] for k in range(DRAWS)], axis=0)[pop])
    return p, {k: np.concatenate(x) for k, x in out.items()}


def fit(a) -> None:
    import multiprocessing as mp
    global _H, _T
    _H = Harness(a.processes)
    c0 = cfg_of("vendor set")
    for ds in _H.datasets:
        _T[ds] = _H.T(c0, ds)
        for tg in ("T1", "T2"):
            for k in range(DRAWS):
                _H.feats(tg, k, ds)
    meta = pd.concat([pd.DataFrame({"dataset": ds, "molecule_id": v.f.mol_ids[v.population], "fold": v.f.fold[v.population]})
                      for ds, v in _H.views.items()], ignore_index=True)
    fold = meta.fold.astype(str).to_numpy()
    start = (c0.npobt, c0.npflag, c0.lam, c0.nps[0], c0.nps[1])
    cache: dict = {}
    pool = mp.get_context("fork").Pool(a.processes)

    def need(points):
        todo = [p for p in dict.fromkeys(points) if p not in cache]
        for p, r in pool.imap_unordered(_eval, todo):
            cache[p] = r
        if todo:
            log(f"  {len(todo)} points read ({len(cache)} in all)")

    def mix(p, tg):
        r = cache[p]
        return MIX_PLAIN * r["plain"] + (1 - MIX_PLAIN) * r[tg]

    fits = {}
    for tg in ("T1", "T2"):
        runs = {k: list(start) for k in ("0", "1", "2", "3", "4", "all")}
        for _pass in range(2):
            moved = False
            for i, name in enumerate(PARAMS):
                pts = {k: [tuple(cur[:i] + [g] + cur[i + 1:]) for g in GRID[name]] for k, cur in runs.items()}
                need([p for v in pts.values() for p in v] + [tuple(cur) for cur in runs.values()])
                for k, cur in runs.items():
                    sel = fold != k if k != "all" else np.ones(len(fold), bool)
                    now = float(mix(tuple(cur), tg)[sel].mean())
                    best = max(pts[k], key=lambda p: float(mix(p, tg)[sel].mean()))
                    if float(mix(best, tg)[sel].mean()) > now + 1e-4:
                        runs[k] = list(best)
                        moved = True
                log(f"{tg} pass {_pass} {name}: " + "; ".join(f"{k} {dict(zip(PARAMS, v))[name]}" for k, v in runs.items()))
            if not moved:
                break
        oof = np.zeros(len(fold))
        oof_plain, oof_tg = np.zeros(len(fold)), np.zeros(len(fold))
        for k in ("0", "1", "2", "3", "4"):
            sel = fold == k
            p = tuple(runs[k])
            oof[sel] = mix(p, tg)[sel]
            oof_plain[sel], oof_tg[sel] = cache[p]["plain"][sel], cache[p][tg][sel]
        base = mix(start, tg)
        res = {}
        import analogue_variants_read as AVR
        for lab, x, y in (("mixture", oof, base), ("plain", oof_plain, cache[start]["plain"]), (tg, oof_tg, cache[start][tg])):
            dl = x - y
            lo, hi = AVR.boot(dl)
            res[lab] = {"fitted": round(float(x.mean()), 4), "vendor set": round(float(y.mean()), 4), "diff": round(float(dl.mean()), 4),
                        "lo": round(lo, 4), "hi": round(hi, 4), "up": int((dl > 0).sum()), "down": int((dl < 0).sum())}
            for ds in _H.datasets:
                s = meta.dataset.eq(ds).to_numpy()
                lo2, hi2 = AVR.boot(dl[s])
                res[f"{lab} | {ds}"] = {"diff": round(float(dl[s].mean()), 4), "lo": round(lo2, 4), "hi": round(hi2, 4), "n": int(s.sum())}
        fits[tg] = {"by_fold": {k: dict(zip(PARAMS, v)) for k, v in runs.items() if k != "all"}, "all_folds": dict(zip(PARAMS, runs["all"])),
                    "out_of_fold": res, "write": bool(res["mixture"]["lo"] > 0)}
        log(f"{tg}: all folds {fits[tg]['all_folds']}; out of fold {res['mixture']} plain {res['plain']} pseudo {res[tg]}")
    pool.close()
    out = {"rule": FIT_RULE, "start": dict(zip(PARAMS, start)), "grid": GRID, "draws": DRAWS, "fits": fits,
           "points_read": len(cache)}
    (OUT / "fit.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


RARE_SET = VENDOR + "-rare-view"
REFIT_ROOT = Path("/home/dean/mass-spec-exp-annotated-refit")  # branch exp-annotated-refit (read only)
STEPC = VENDOR + "-refit-c"
STEPC_FILE = REFIT_ROOT / "pipeline/isomer_rank/weight_sets" / f"{STEPC}.json"
STEPC_CAPTURES = REFIT_ROOT / "build/annotated_refit/captures" / f"S_{STEPC}"
STEPC_RUNS = REFIT_ROOT / "build/evaluation_runs/branches/exp-annotated-refit"
W_T1, W_PO = 0.65, 0.35  # the follow-up's objective: 0.65 x the T1 pseudo-rare view + 0.35 x the pseudo-PubChem-only view
RARE_SET_RECORD = ROOT / "pipeline/results/isomer_rank/rare_view_set.json"  # where the set was moved after its reading


def write_set(a) -> None:
    """weight_sets/<RARE_SET>.json, only when fit.json says the rule is met under T1: the vendor set's block entry for
    entry, with lambda, npflag, npobt, np_annotated and np_pubchem_only from the T1 fit on all five folds. No number typed.
    The stage reads it there (the external reading). After the reading it was moved to RARE_SET_RECORD: a set that
    extends another may not name lambda (test_isomer_rank.py, each number written once), so it is not a shipped set."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    if (OUT / "fit.json").exists():
        fitted = json.loads((OUT / "fit.json").read_text())["fits"]["T1"]
    else:  # the T1 fit is logged before the T2 fit runs: its line, parsed (fit.json, once written, must hold the same)
        import ast
        line = next(x for x in (OUT / "fit.log").read_text().splitlines() if " T1: all folds " in x)
        w_txt, rest = line.split(" T1: all folds ", 1)[1].split("; out of fold ", 1)
        mixture = ast.literal_eval(rest.split(" plain ", 1)[0])
        fitted = {"all_folds": ast.literal_eval(w_txt), "out_of_fold": {"mixture": mixture}, "write": bool(mixture["lo"] > 0)}
    if not fitted["write"]:
        raise SystemExit("the rule is not met under T1: no set is written")
    w = fitted["all_folds"]
    block = {k: v for k, v in json.loads(W.set_file(VENDOR).read_text()).items() if k != "provenance"}
    block.update({"lambda": w["lam"], "npflag": w["npflag"], "npobt": w["npobt"], "np_annotated": w["np_annotated"], "np_pubchem_only": w["np_pubchem_only"]})
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/rare_view.py write-set (no number typed)", "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_commit(), "page": "pipeline/results/isomer_rank/rare_view.md",
        "of": f"{VENDOR}, entry for entry, with the prior-side weights fitted on the mixture view (17.5 % plain, 82.5 % pseudo-rare under T1)",
        "rule": FIT_RULE, "out_of_fold": fitted["out_of_fold"]["mixture"],
        "caveat": "T1 draws the answers' documentation from CASMI 2022 transfer's key-row answers, so a reading on that dataset is not independent of the target",
        "decision": "a candidate set, not the default"}
    path = W.set_file(RARE_SET)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")


def external_read(a) -> None:
    """The written set read once on CASMI 2022 transfer and CASMI 2017 through the stage end to end (pipeline_readings.py
    --treatment-set, library off; this checkout's runs), board-like, paired by molecule against the default set (the same
    tree) and the vendor set (exp-combined's stage run), on the protocol's rows."""
    import analogue_variants_read as AVR
    from pipeline import paths as P
    setup()
    runs = P.runs_dir()
    res = {"set": RARE_SET, "runs": str(runs), "datasets": {}}
    for ds in ("casmi2022_transfer", "casmi2017"):
        pm = pd.read_parquet(runs / ds / C.VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        pv = pd.read_parquet(COMBINED_RUNS / ds / C.VIEW / "per_molecule.parquet")
        pv = pv.set_index("case_id") if "case_id" in pv.columns else pv
        d = C.molecules(ds)
        place = pm[f"place_{C.treatment_label(RARE_SET)}_twins"].reindex(d.index).fillna(np.inf)
        refs = {"default": pm["place_ranker_glacier_fragments_analogues_twins"].reindex(d.index).fillna(np.inf),
                "vendor set": pv[f"place_{C.treatment_label(VENDOR)}_twins"].reindex(d.index).fillna(np.inf)}
        same = int((C.rr_of(refs["default"]) == C.rr_of(pv["place_ranker_glacier_fragments_analogues_twins"].reindex(d.index).fillna(np.inf))).sum())
        rows = []
        for lab, sel in C.rows_of(ds, d):
            ids = d.index[np.asarray(sel)]
            reach = d.reachable.reindex(ids).to_numpy(bool)
            x = np.where(reach, C.rr_of(place.reindex(ids)), 0.0)
            for rname, ref in refs.items():
                y = np.where(reach, C.rr_of(ref.reindex(ids)), 0.0)
                lo, hi = AVR.boot(x - y)
                rows.append({"row": lab, "against": rname, "n": int(len(ids)), "reference": round(float(y.mean()), 4), "set": round(float(x.mean()), 4),
                             "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((x > y).sum()), "down": int((x < y).sum())})
                log(f"[{ds}] {lab:66s} vs {rname:10s} n {len(ids):4d} {y.mean():.4f} -> {x.mean():.4f} {x.mean() - y.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        res["datasets"][ds] = {"rows": rows, "default_equal_in_both_trees": {"equal": same, "molecules": int(len(d))}}
    key = next(r for r in res["datasets"]["casmi2022_transfer"]["rows"] if r["row"].startswith("key row") and r["against"] == "default")
    res["forecast"] = {"low": round(0.409 + 0.26 * key["diff"], 3), "high": round(0.409 + 0.57 * key["diff"], 3),
                       "rule": "the board has moved by 0.26 to 0.57 of the key row's gain against the default (board 0.409)"}
    res["not_independent"] = "T1 draws the development answers' documentation from CASMI 2022 transfer's key-row answers"
    (ROOT / "pipeline/results/isomer_rank/rare_view_external.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"forecast {res['forecast']}")


def stage_check(a) -> None:
    """The written set through the stage (this checkout's run of TIMS Bench plant standards) against the harness's plain
    view, board-like, molecule by molecule. The harness gives a shortlist entrant outside the vendor set's captured
    shortlist no GLACIER, fragment or analogue term, so a molecule may differ."""
    from pipeline import paths as P
    register("rare-view set", RARE_SET)
    h = Harness(1, datasets=("timsbench_plant_standards",))
    x = h.rr(cfg_of("rare-view set"), fast=True).set_index("molecule_id")
    pm = pd.read_parquet(P.runs_dir() / "timsbench_plant_standards" / C.VIEW / "per_molecule.parquet")
    pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
    st = pd.Series(C.rr_of(pm[f"place_{C.treatment_label(RARE_SET)}_twins"].reindex(x.index).fillna(np.inf)), index=x.index)
    reach = C.molecules("timsbench_plant_standards").reachable.reindex(x.index).to_numpy(bool)
    st = st.where(reach, 0.0)
    out = {"molecules": int(len(x)), "equal": int(np.isclose(st.to_numpy(), x.plain_twins.to_numpy()).sum()),
           "stage_mrr": round(float(st.mean()), 4), "harness_mrr": round(float(x.plain_twins.mean()), 4)}
    (ROOT / "pipeline/results/isomer_rank/rare_view_stage_check.json").write_text(json.dumps(out, indent=1) + "\n")
    log(f"stage check: {out}")


def table(a) -> None:
    d = json.loads((OUT / "validate.json").read_text())
    for cond in CONDITIONS:
        print(f"\ncondition {cond}")
        print("| pair | external, key row (172) | plain view | T1 | T2 | mixture T1 | mixture T2 |")
        print("|---|---|---|---|---|---|---|")
        for r in d["pairs"]:
            ext = f"{r['external']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
            print(f"| {r['pair']} | {ext} | " + " | ".join(f"{r[f'{v}_{cond}']['diff']:+.4f}" for v in VIEWS) + " |")
        s = d["summary"]
        print("| correlation | | " + " | ".join(f"{s[f'{v}_{cond}']['correlation']:+.2f}" for v in VIEWS) + " |")
        print("| mean absolute error | | " + " | ".join(f"{s[f'{v}_{cond}']['mae']:.4f}" for v in VIEWS) + " |")
        print("| signs of the significant | | " + " | ".join(s[f'{v}_{cond}']['signs_of_significant'] for v in VIEWS) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--processes", type=int, default=6)
    sub.add_parser("table")
    ft = sub.add_parser("fit")
    ft.add_argument("--processes", type=int, default=6)
    sub.add_parser("write-set")
    sub.add_parser("external-read")
    sub.add_parser("stage-check")
    for nm in ("write-set2", "external-read2", "guard2"):
        sub.add_parser(nm)
    for nm in ("followup-read", "fit2"):
        x = sub.add_parser(nm)
        x.add_argument("--processes", type=int, default=5)
    e = sub.add_parser("external")
    r = sub.add_parser("rr")
    r.add_argument("set", help=f"one of {list(SETS)}, or a set's name with --base, --form, --cos")
    r.add_argument("--base", default="e11")
    r.add_argument("--form", default="sub5_top3")
    r.add_argument("--cos", default="mean3")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--processes", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "validate":
        validate(a)
    elif a.cmd == "table":
        table(a)
    elif a.cmd == "fit":
        fit(a)
    elif a.cmd == "write-set":
        write_set(a)
    elif a.cmd == "external-read":
        external_read(a)
    elif a.cmd == "stage-check":
        stage_check(a)
    elif a.cmd == "followup-read":
        followup_read(a)
    elif a.cmd == "fit2":
        fit2(a)
    elif a.cmd == "write-set2":
        write_set2(a)
    elif a.cmd == "external-read2":
        external_read2(a)
    elif a.cmd == "guard2":
        guard2(a)
    elif a.cmd == "external":
        setup()
        ext, info = external_pairs()
        print(json.dumps(info))
        for x in ext:
            print(json.dumps(x))
    elif a.cmd == "rr":
        if a.set not in SETS:
            register(a.set, a.set, a.base, a.form, a.cos)
        rr_table(a.set, a.processes).to_parquet(a.out, index=False)
        log(f"wrote {a.out}")



# ------------------------------------------------------------------- follow-up (18 November, 12:35): step C, the joint fit

PARAMS2 = ("lam", "b", "c", "f", "l", "an", "npflag", "npobt", "np_annotated", "np_pubchem_only")
STEP2 = {"lam": 0.03, "b": 3.0, "c": 1.5, "f": 0.75, "l": 0.3, "an": 0.6, "npflag": 1.0, "npobt": 0.5, "np_annotated": 0.25, "np_pubchem_only": 0.6}
LOWER2 = {"b": 0.0, "c": 0.0, "npflag": 0.0, "npobt": 0.0, "np_annotated": 0.0, "np_pubchem_only": 0.0}  # a weight of 0 at least
FIT_DRAWS = 4  # the ascent reads T1 with draws 0 to 3; the out-of-fold reading uses all DRAWS
FIT2_RULE = ("Written before any reading of the joint fit (exp-rare-view, 18 November 2026, the manager's follow-up): every weight but a "
             "(lambda, b, c, f, l, an, npflag, npobt, np_annotated, np_pubchem_only) is fitted by coordinate ascent from the step-C set's "
             "weights, two passes at most, each weight on the grid start + k x STEP2 (k from -3 to 3, extended one step at a time while the "
             "best value lies on the grid's edge, up to 6 extensions, never below LOWER2); a tie within 1e-4 keeps the current value. The "
             "objective is 0.65 x the T1 pseudo-rare view (draws 0 to 3) + 0.35 x the pseudo-PubChem-only view, MRR@25 with every reference "
             "of the answer hidden, pooled over the 1,011 development molecules with an annotated answer; the terms of the shortlisted rows "
             "come from the step-C set's capture, else the vendor set's (e11); a candidate in neither gets no GLACIER, fragment or analogue "
             "term. Each fold is read with the weights fitted on the other four (all 8 draws). The fitted set (the ascent on all five folds) "
             "is written, as a full set without `extends`, only if out of fold on the objective it beats both the vendor set and the "
             "step-C set with 95 % intervals above zero; then it is read once on CASMI 2022 transfer and CASMI 2017 and on the guard. "
             "Otherwise nothing is written and nothing is read outside.")


def cfg2(p: tuple) -> Cfg:
    w = dict(zip(PARAMS2, p))
    return Cfg("joint fit", "stepc+e11", "sub5_top3", "mean3", w["f"], w["l"], w["an"], w["lam"], (w["np_annotated"], w["np_pubchem_only"]),
               w["npflag"], w["npobt"], False, b=w["b"], c=w["c"])


def start2() -> tuple:
    from pipeline.isomer_rank import weights as W
    w = W.COMBINER[STEPC]
    return tuple(round(float(x), 4) for x in (w["lambda"], w["b"], w["c"], w["f"], w["l"], w["an"], w["npflag"], w["npobt"], w["np_annotated"], w["np_pubchem_only"]))


def _eval2(p) -> tuple:
    c = cfg2(p)
    t1, po, entr = [], [], 0
    for ds in _H.datasets:
        v = _H.views[ds]
        T = _H.T(c, ds)
        pop = v.population
        po.append(read_fast(v, _H.feats("PO", 0, ds), c, T, ("noref",))["noref"][pop])
        t1.append(np.mean([read_fast(v, _H.feats("T1", k, ds), c, T, ("noref",))["noref"] for k in range(FIT_DRAWS)], axis=0)[pop])
    t1, po = np.concatenate(t1), np.concatenate(po)
    return p, W_T1 * t1 + W_PO * po


def followup_read(a) -> None:
    """Task 1 (development only): the step-C set, step C with lambda 0.0143, the vendor set and the default on the plain view,
    T1, the mixture under T1 and the pseudo-PubChem-only view; and the step-C pair added to the validation table."""
    import analogue_variants_read as AVR
    SETS.update(SETS2)
    h = Harness(a.processes)
    per = {lab: h.rr(cfg_of(lab), fast=True) for lab in ("default", "vendor set", "step C")}
    c = cfg_of("step C")
    c.lam = 0.0143
    per["step C, lambda 0.0143"] = h.rr(c, fast=True)
    c = cfg_of("vendor set")
    c.base = "e11+stepc"  # the vendor set on the union of captures: how much the union alone moves it
    c.c = float(__import__("pipeline.isomer_rank.weights", fromlist=["W"]).COMBINER[VENDOR]["c"])
    per["vendor set, union of captures"] = h.rr(c, fast=True)
    pd.concat([df.assign(set=k) for k, df in per.items()], ignore_index=True).to_parquet(OUT / "followup_per_molecule.parquet", index=False)
    cols = ("plain_noref", "T1_noref", "mixT1_noref", "PO_noref", "obj_noref", "plain_twins", "PO_twins")
    out = {"levels": {k: {col: round(float(df[col].mean()), 4) for col in cols} for k, df in per.items()}, "pairs": {}}
    for t in ("step C", "step C, lambda 0.0143"):
        for r in ("vendor set", "default"):
            row = {}
            for col in cols:
                dl = (per[t][col] - per[r][col]).to_numpy()
                lo, hi = AVR.boot(dl)
                row[col] = [round(float(dl.mean()), 4), round(lo, 4), round(hi, 4)]
            out["pairs"][f"{t} minus {r}"] = row
            log(f"{t} minus {r}: " + "; ".join(f"{k} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in row.items()))
    dl = (per["vendor set, union of captures"]["T1_noref"] - per["vendor set"]["T1_noref"]).to_numpy()
    out["vendor set: union minus its own base, T1"] = round(float(dl.mean()), 4)
    # the validation table with the step-C pair added (external +0.051 [+0.018, +0.085] against the vendor set, annotated_refit.md)
    d = json.loads((OUT / "validate.json").read_text())
    ext = [r["external"] for r in d["pairs"]] + [0.0510]
    sig = [r["excludes_zero"] for r in d["pairs"]] + [True]
    summ = {}
    for v in ("plain", "T1", "T2", "mixT1", "mixT2"):
        vals = [r[f"{v}_noref"]["diff"] for r in d["pairs"]]
        col = {"plain": "plain_noref", "T1": "T1_noref", "T2": "T2_noref", "mixT1": "mixT1_noref", "mixT2": "mixT2_noref"}[v]
        vals.append(round(float((per["step C"][col] - per["vendor set"][col]).mean()), 4))
        e, x = np.array(ext), np.array(vals)
        s_ = np.array(sig)
        summ[v] = {"step C minus vendor set": vals[-1], "correlation": round(float(np.corrcoef(e, x)[0, 1]), 3), "mae": round(float(np.abs(e - x).mean()), 4),
                   "signs": f"{int((np.sign(x[s_]) == np.sign(e[s_])).sum())} of {int(s_.sum())}"}
    out["validation_with_step_c"] = summ
    log(f"validation with the step-C pair: {summ}")
    (ROOT / "pipeline/results/isomer_rank/rare_view_followup.json").write_text(json.dumps(out, indent=1) + "\n")


def fit2(a) -> None:
    import multiprocessing as mp
    import analogue_variants_read as AVR
    global _H
    SETS.update(SETS2)
    _H = Harness(a.processes)
    for ds in _H.datasets:
        _H.feats("PO", 0, ds)
        for k in range(DRAWS):
            _H.feats("T1", k, ds)
    _H.union(("stepc", "e11"))
    meta = pd.concat([pd.DataFrame({"dataset": ds, "molecule_id": v.f.mol_ids[v.population], "fold": v.f.fold[v.population]})
                      for ds, v in _H.views.items()], ignore_index=True)
    fold = meta.fold.astype(str).to_numpy()
    s0 = start2()
    cache: dict = {}
    pool = mp.get_context("fork").Pool(a.processes)

    def need(points):
        todo = [p for p in dict.fromkeys(points) if p not in cache]
        for p, r in pool.imap_unordered(_eval2, todo):
            cache[p] = r
        if todo:
            log(f"  {len(todo)} points read ({len(cache)} in all)")

    def val(p, i, k):
        return round(s0[i] + k * STEP2[PARAMS2[i]], 4)

    def ok(i, k):
        lo = LOWER2.get(PARAMS2[i])
        return lo is None or val(None, i, k) >= lo - 1e-9

    runs = {k: {"k": [0] * len(PARAMS2)} for k in ("0", "1", "2", "3", "4", "all")}

    def point(ks):
        return tuple(val(None, i, kk) for i, kk in enumerate(ks))

    def score(p, k):
        sel = fold != k if k != "all" else np.ones(len(fold), bool)
        return float(cache[p][sel].mean())

    edges = {}
    for _pass in range(2):
        moved = False
        for i, name in enumerate(PARAMS2):
            span = {k: [kk for kk in range(r["k"][i] - 3, r["k"][i] + 4) if ok(i, kk)] for k, r in runs.items()}
            for ext in range(7):
                pts = {k: [point(r["k"][:i] + [kk] + r["k"][i + 1:]) for kk in span[k]] for k, r in runs.items()}
                need([p for v in pts.values() for p in v])
                again = False
                for k, r in runs.items():
                    best = max(span[k], key=lambda kk: score(point(r["k"][:i] + [kk] + r["k"][i + 1:]), k))
                    if ext < 6 and best == span[k][-1]:
                        span[k].append(best + 1)
                        again = True
                    elif ext < 6 and best == span[k][0] and ok(i, best - 1):
                        span[k].insert(0, best - 1)
                        again = True
                if not again:
                    break
            for k, r in runs.items():
                cur = point(r["k"])
                best = max(span[k], key=lambda kk: score(point(r["k"][:i] + [kk] + r["k"][i + 1:]), k))
                if score(point(r["k"][:i] + [best] + r["k"][i + 1:]), k) > score(cur, k) + 1e-4:
                    r["k"][i] = best
                    moved = True
                at_edge = best in (span[k][0], span[k][-1])
                edges[(k, name)] = {"edge": bool(at_edge), "bound": bool(not ok(i, best - 1))}
            log(f"pass {_pass} {name}: " + "; ".join(f"{k} {point(r['k'])[i]}" for k, r in runs.items()))
        if not moved:
            break
    pool.close()
    # the out-of-fold reading with all draws, against the vendor set and the step-C set
    fitted = {k: cfg2(point(r["k"])) for k, r in runs.items()}
    full = {k: _H.rr(c, fast=True) for k, c in fitted.items()}
    ref = {"vendor set": _H.rr(cfg_of("vendor set"), fast=True), "step C": _H.rr(cfg_of("step C"), fast=True)}
    oof = full["0"].copy()
    for k in ("0", "1", "2", "3", "4"):
        sel = (oof.fold.astype(str) == k).to_numpy()
        oof.loc[sel, :] = full[k].loc[sel, :].to_numpy()
    res = {}
    for rname, rdf in ref.items():
        for col in ("obj_noref", "T1_noref", "PO_noref", "plain_noref", "mixT1_noref", "plain_twins", "obj_twins"):
            dl = (oof[col].astype(float) - rdf[col]).to_numpy()
            lo, hi = AVR.boot(dl)
            res[f"{col} | vs {rname}"] = {"fitted": round(float(oof[col].astype(float).mean()), 4), "reference": round(float(rdf[col].mean()), 4),
                                          "diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                          "up": int((dl > 0).sum()), "down": int((dl < 0).sum())}
        log(f"out of fold vs {rname}: objective {res[f'obj_noref | vs {rname}']}")
    write = all(res[f"obj_noref | vs {r}"]["lo"] > 0 for r in ref)
    out = {"rule": FIT2_RULE, "start (step C)": dict(zip(PARAMS2, s0)), "step": STEP2, "lower": LOWER2, "fit_draws": FIT_DRAWS,
           "by_fold": {k: dict(zip(PARAMS2, point(r["k"]))) for k, r in runs.items() if k != "all"},
           "all_folds": dict(zip(PARAMS2, point(runs["all"]["k"]))),
           "edges_all_folds": {n: edges[("all", n)] for n in PARAMS2}, "edges_any_fold": {n: any(edges[(k, n)]["edge"] for k in runs) for n in PARAMS2},
           "out_of_fold": res, "write": bool(write), "points_read": len(cache)}
    (ROOT / "pipeline/results/isomer_rank/rare_view_fit2.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    pd.concat([oof.assign(set="joint fit, out of fold"), *[d.assign(set=k) for k, d in ref.items()]]).to_parquet(OUT / "fit2_per_molecule.parquet", index=False)
    log(f"all folds {out['all_folds']}; write {write}")


JOINT_SET = VENDOR + "-rare-joint"


def write_set2(a) -> None:
    """weight_sets/<JOINT_SET>.json, only when rare_view_fit2.json says the rule is met: a full set (no `extends`): the vendor
    set resolved over its base, every number copied from the two files, with the joint fit's weights on every fold. No
    number typed."""
    from pipeline.isomer_rank import combiner as CB, weights as W
    from pipeline.isomer_rank.reference import git_commit
    d = json.loads((ROOT / "pipeline/results/isomer_rank/rare_view_fit2.json").read_text())
    if not d["write"]:
        raise SystemExit("the rule is not met: no set is written")
    w = d["all_folds"]
    block = {k: v for k, v in CB.resolve(VENDOR).items() if k not in ("provenance", "base_provenance", "extends", "fitted_on")}
    block.update({"lambda": w["lam"], "b": w["b"], "c": w["c"], "f": w["f"], "l": w["l"], "an": w["an"], "npflag": w["npflag"], "npobt": w["npobt"],
                  "np_annotated": w["np_annotated"], "np_pubchem_only": w["np_pubchem_only"]})
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/rare_view.py write-set2 (no number typed)", "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_commit(), "page": "pipeline/results/isomer_rank/rare_view.md",
        "of": f"{VENDOR} resolved over ranker-mean-of-three (a full set: it names lambda and b), with every weight but a fitted on "
              "0.65 x the T1 pseudo-rare view + 0.35 x the pseudo-PubChem-only view, from the step-C set's weights",
        "rule": FIT2_RULE, "out_of_fold": {k: v for k, v in d["out_of_fold"].items() if k.startswith("obj_noref")},
        "caveat": "T1 draws the answers' documentation from CASMI 2022 transfer's key-row answers: a reading on that dataset is not independent",
        "decision": "a candidate set, not the default"}
    path = W.set_file(JOINT_SET)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")


def external_read2(a) -> None:
    """The joint set read once on CASMI 2022 transfer and CASMI 2017 (this checkout's runs), against the default (same tree),
    the vendor set (exp-combined's run) and the step-C set (exp-annotated-refit's run)."""
    import analogue_variants_read as AVR
    from pipeline import paths as P
    setup()
    runs = P.runs_dir()
    res = {"set": JOINT_SET, "runs": str(runs), "datasets": {}}
    for ds in ("casmi2022_transfer", "casmi2017"):
        d = C.molecules(ds)

        def pm_of(root):
            x = pd.read_parquet(root / ds / C.VIEW / "per_molecule.parquet")
            return x.set_index("case_id") if "case_id" in x.columns else x
        pm, pv, pc_ = pm_of(runs), pm_of(COMBINED_RUNS), pm_of(STEPC_RUNS)
        place = pm[f"place_{C.treatment_label(JOINT_SET)}_twins"].reindex(d.index).fillna(np.inf)
        refs = {"default": pm["place_ranker_glacier_fragments_analogues_twins"].reindex(d.index).fillna(np.inf),
                "vendor set": pv[f"place_{C.treatment_label(VENDOR)}_twins"].reindex(d.index).fillna(np.inf),
                "step C": pc_[f"place_{C.treatment_label(STEPC)}_twins"].reindex(d.index).fillna(np.inf)}
        same = {n: int((C.rr_of(refs["default"]) == C.rr_of(x["place_ranker_glacier_fragments_analogues_twins"].reindex(d.index).fillna(np.inf))).sum())
                for n, x in (("exp-combined", pv), ("exp-annotated-refit", pc_))}
        rows = []
        for lab, sel in C.rows_of(ds, d):
            ids = d.index[np.asarray(sel)]
            reach = d.reachable.reindex(ids).to_numpy(bool)
            x = np.where(reach, C.rr_of(place.reindex(ids)), 0.0)
            for rname, ref in refs.items():
                y = np.where(reach, C.rr_of(ref.reindex(ids)), 0.0)
                lo, hi = AVR.boot(x - y)
                rows.append({"row": lab, "against": rname, "n": int(len(ids)), "reference": round(float(y.mean()), 4), "set": round(float(x.mean()), 4),
                             "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((x > y).sum()), "down": int((x < y).sum())})
                log(f"[{ds}] {lab[:40]:40s} vs {rname:10s} n {len(ids):4d} {y.mean():.4f} -> {x.mean():.4f} {x.mean() - y.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        res["datasets"][ds] = {"rows": rows, "default_equal_in_the_other_trees": same}
    key = next(r for r in res["datasets"]["casmi2022_transfer"]["rows"] if r["row"].startswith("key row") and r["against"] == "default")
    res["forecast"] = {"low": round(0.409 + 0.26 * key["diff"], 3), "high": round(0.409 + 0.57 * key["diff"], 3)}
    (ROOT / "pipeline/results/isomer_rank/rare_view_external2.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"forecast {res['forecast']}")


def guard2(a) -> None:
    """The guard of the joint set (its capture through the stage, this checkout's build/combined/S_<set>) against the default's
    reading and the vendor set's and step C's own captures (exp-annotated-refit), board-like and with no reference left."""
    import analogue_variants_read as AVR
    setup()
    ds = "gnps_timstof_stress"
    caps = {"set": ROOT / "build/combined" / f"S_{JOINT_SET}" / ds / "rows.parquet",
            "vendor set": REFIT_ROOT / "build/annotated_refit/captures" / f"S_{VENDOR}" / ds / "rows.parquet",
            "step C": STEPC_CAPTURES / ds / "rows.parquet"}
    prom = {c: AVR.promoted(ds, c) for c in ("twins", "noref")}
    pl = {}
    for nm, p in caps.items():
        r = pd.read_parquet(p)
        out = {}
        for m, g in r.groupby("molecule_id"):
            g = g.sort_values(["total", "formula_rank", "row"], ascending=[False, True, True])
            ks, acc, rec = g.key.tolist(), set(g.key[g.accepted]), {}
            for c in ("twins", "noref"):
                pp = prom[c].get(m, [])
                pi = [i for i, k in enumerate(pp) if k in acc]
                if not acc:
                    rec[c] = np.inf
                elif pi:
                    rec[c] = pi[0] + 1
                else:
                    ps = set(pp)
                    rest = [k for k in ks if k not in ps]
                    j = next((i for i, k in enumerate(rest) if k in acc), None)
                    rec[c] = len(pp) + j + 1 if j is not None else np.inf
            out[m] = rec
        pl[nm] = pd.DataFrame(out).T
    d = C.molecules(ds).loc[sorted(pl["set"].index)]
    info = AVR.reading()
    info = info[info.dataset == ds].reindex(d.index)
    rows = []
    for c, lab in (("twins", "board-like"), ("noref", "no reference left")):
        refs = {"default": info[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf), "vendor set": pl["vendor set"][c].reindex(d.index).fillna(np.inf),
                "step C": pl["step C"][c].reindex(d.index).fillna(np.inf)}
        for k in ("pubchem_only", "annotated"):
            ids = d.index[d.klass.eq(k)]
            x = C.rr_of(pl["set"][c].reindex(ids).fillna(np.inf))
            for rn, ref in refs.items():
                y = C.rr_of(ref.reindex(ids))
                lo, hi = AVR.boot(x - y)
                rows.append({"answers": k, "condition": lab, "against": rn, "n": int(len(ids)), "reference": round(float(y.mean()), 4),
                             "set": round(float(x.mean()), 4), "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4)})
                log(f"guard {k:12s} {lab:18s} vs {rn:10s} n {len(ids)} {y.mean():.4f} -> {x.mean():.4f} {(x - y).mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    (ROOT / "pipeline/results/isomer_rank/rare_view_guard2.json").write_text(json.dumps({"set": JOINT_SET, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
