"""Which annotated candidates look like a standard the competition's host would have bought: COCONUT's sources
(collections, vendor catalogue numbers among the synonyms, the number of collections) as a prior inside the annotated
class, against the binary column npobt (branch exp-source-prior, 18 November 2026; page source_prior.md).

  table      COCONUT's sources by key: every collection, every catalogue-number prefix among the synonyms, a CAS number
             (data/coconut/coconut_csv-10-2026.csv read with pandas; nothing in data/ is executed)
  describe   for the answers of the development folds (Enveda natural products and TIMS Bench plant standards; Public
             natural products never seen), the share that carries each source against the share among the annotated
             candidates of the answer's formula that are not the answer
  dev        the variants, fixed in VARIANTS before any ranking metric was read, out of fold on folds 0 to 4
  write-set  the chosen variant as a named set of weights and its table of keys
  external   the chosen set's stage runs on CASMI 2022 transfer and CASMI 2017, paired against the default and the vendor set

Read-only on every build/ but this checkout's.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

COCONUT = Path("/home/dean/mass-spec/data/coconut/coconut_csv-10-2026.csv")
OUT = ROOT / "build" / "source_prior"
ENS = Path("/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble")
TREE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
VIEW = "up_to_3_spectra"
SUBSETS = ("public_natural_products", "gnps_timstof_stress")
TIMSTOF = ("enveda_natural_products", "timsbench_plant_standards")
DEV = TIMSTOF + ("public_natural_products",)
# a catalogue-number-like synonym: letters, an optional separator, digits (with an optional letter before them)
CODE = re.compile(r"^([A-Za-z]{1,8})[-_ ]?([A-Za-z]?\d{3,}[A-Za-z0-9-]*)$")
# the prefixes that are vendors' or screening collections' catalogue numbers (named before any ranking metric was read;
# coconut_fields.VENDOR's six and the commonest vendor prefixes of PubChem's depositors)
VENDOR_PREFIXES = {"AKOS": "AKos", "MFCD": "MDL number (catalogue compounds)", "HY": "MedChemExpress", "CS": "ChemScene",
                   "STK": "Vitas-M", "SMR": "NIH screening library", "MLS": "NIH screening library", "BRD": "Broad Institute",
                   "NCGC": "NCGC pharmaceutical collection", "EN": "Enamine", "TNP": "TargetMol natural products",
                   "BP": "BroadPharm / BioPurify", "BBL": "Bio-Byblos", "AS": "Asinex / AstaTech", "AC": "AbaChemScene / Accela",
                   "SY": "Shanghai Yuanye / Synthonix", "BCP": "BioChemPartner", "BS": "BioSynth", "FS": "Biosynth (FS)",
                   "KS": "Key Organics", "LS": "Lifechemicals", "AB": "abcr", "AM": "Ambeed", "CCG": "ChemDiv / CCG", "SR": "Tox21 / SR",
                   "SPECTRUM": "MicroSource Spectrum", "SPBIO": "MicroSource Spectrum", "SPECPLUS": "MicroSource Spectrum",
                   "BSPBIO": "MicroSource Spectrum", "PRESTW": "Prestwick", "NSC": "NCI DTP", "DIVK": "Diversity sets", "KBIO": "KBio sets",
                   "IDI": "IDI", "TCMDC": "TCAMS", "NC": "NC", "ST": "Specs / ST", "AE": "AE", "AKOS": "AKos", "SCHEMBL": None}
VENDOR_COLLECTIONS = {"InterBioScreen Ltd", "AnalytiCon Discovery NPs", "PhytoLab phyproof® Reference Substances", "Specs Natural Products",
                      "Indofine Chemical Company"}


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def split(s) -> list[str]:
    return [x for x in str(s).split("|") if x and x != "nan"] if isinstance(s, str) else []


def table(a) -> None:
    """COCONUT's sources by key (the competition key: the first InChIKey block; coconut_fields.py's join): the union of
    the collections of the rows of a key, the catalogue-number prefixes among their synonyms, any CAS number."""
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = pd.read_csv(COCONUT, usecols=["standard_inchi_key", "collections", "synonyms", "cas"], dtype=str, keep_default_na=False)
    d["key"] = d.standard_inchi_key.str.slice(0, 14)
    d = d[d.key.str.len() == 14]
    log(f"{len(d):,} rows read in {time.time() - t0:.0f} s")

    def prefixes(s):
        out = set()
        for x in split(s):
            m = CODE.match(x.strip())
            if m:
                out.add(m.group(1).upper())
        return out
    rows = pd.DataFrame({"key": d.key.to_numpy(), "coll": d.collections.map(lambda s: set(split(s))).to_numpy(),
                         "pre": d.synonyms.map(prefixes).to_numpy(), "cas": d.cas.str.strip().ne("").to_numpy()})
    g = rows.groupby("key").agg(coll=("coll", lambda x: set().union(*x)), pre=("pre", lambda x: set().union(*x)), cas=("cas", "any"))
    out = pd.DataFrame({"key": g.index.to_numpy(), "collections": g.coll.map(sorted).to_numpy(), "prefixes": g.pre.map(sorted).to_numpy(),
                        "cas": g.cas.to_numpy()})
    out["n_collections"] = out.collections.map(len)
    out.to_parquet(OUT / "coconut_sources.parquet")
    log(f"{len(out):,} keys written in {time.time() - t0:.0f} s")


def sources() -> pd.DataFrame:
    s = pd.read_parquet(OUT / "coconut_sources.parquet")
    s["vendors"] = s.prefixes.map(lambda p: sorted(x for x in p if VENDOR_PREFIXES.get(x)))
    s["vendor_coll"] = s.collections.map(lambda c: sorted(set(c) & VENDOR_COLLECTIONS))
    s["n_vendors"] = s.vendors.map(len) + s.vendor_coll.map(len)
    return s


def dev_molecules(ds: str) -> list:
    import analogue_variants_read as AVR
    info = AVR.reading()
    info = info[info.dataset == ds]
    return sorted(AVR.dev_molecules(info))


def candidates_dir(ds: str) -> Path:
    return ENS / "subsets" / ds / "formula_to_isomer" if ds in SUBSETS else TREE / ds / VIEW / "formula_to_isomer"


def annotated_candidates(ds: str, mols) -> pd.DataFrame:
    """Every annotated candidate of the molecules (all formulas), with the answer marked and the answer's formula."""
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import score as S
    import pyarrow.compute as pc
    t = pq.read_table(ENS / "runs" / "default" / f"{ds}.parquet", columns=["molecule_id", "row", "key", "formula_rank"],
                      filters=pc.field("molecule_id").isin(list(mols))).to_pandas()
    t["molecule_id"] = t.molecule_id.astype(str)
    c = pq.read_table(candidates_dir(ds) / "candidates.parquet", columns=list(S.ANNOTATION_FLAGS)).to_pandas()
    c = c.iloc[t.row.to_numpy()].reset_index(drop=True)
    t["annotated"] = c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1).to_numpy()
    t["npflag"] = (c.in_coconut.fillna(False).astype(bool) | c.in_taxonomy.fillna(False).astype(bool)).to_numpy()
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    t["answer"] = [k in acc.get(m, ()) for m, k in zip(t.molecule_id, t.key)]
    af = t[t.answer].groupby("molecule_id").formula_rank.min()
    t["answer_formula"] = t.formula_rank.to_numpy() == af.reindex(t.molecule_id).to_numpy()
    return t


def describe(a) -> None:
    from pipeline.isomer_rank import annotation_kind
    from pipeline import paths
    s = sources()
    obt = set(pq.read_table(paths.OUT / annotation_kind.TABLE, columns=["key"]).column("key").to_pylist())
    s["npobt"] = s.key.isin(obt)
    out = {}
    for name, dss in (("timsTOF standards (Enveda natural products + TIMS Bench plant standards)", TIMSTOF),
                      ("Public natural products, never seen", ("public_natural_products",))):
        parts = []
        for ds in dss:
            t = annotated_candidates(ds, dev_molecules(ds))
            parts.append(t.assign(dataset=ds))
        t = pd.concat(parts, ignore_index=True)
        t = t[t.annotated & t.answer_formula].merge(s, on="key", how="left")
        t["in_table"] = t.n_collections.notna()
        for c in ("collections", "prefixes", "vendors", "vendor_coll"):
            t[c] = t[c].map(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
        t["n_collections"] = t.n_collections.fillna(0).astype(int)
        t["n_vendors"] = t.n_vendors.fillna(0).astype(int)
        t["npobt"] = t.npobt.fillna(False).astype(bool)
        t["cas"] = t.cas.fillna(False).astype(bool)
        ans = t[t.answer].drop_duplicates("molecule_id")
        comp = t[~t.answer]
        n_mol_with_comp = comp.molecule_id.nunique()
        log(f"{name}: {len(ans)} answers annotated with the answer's formula; {len(comp):,} annotated competitors of the same formula in {n_mol_with_comp} molecules")

        def share(mask_a, mask_c):
            # answers: n of N; competitors: n of N, and the mean over molecules of the share among that molecule's competitors
            pm = comp.assign(m=mask_c).groupby("molecule_id").m.mean()
            return {"answers": int(mask_a.sum()), "answers_share": round(float(mask_a.mean()), 3), "competitors": int(mask_c.sum()),
                    "competitors_share": round(float(mask_c.mean()), 3), "competitors_share_per_molecule": round(float(pm.mean()), 3)}
        rec = {"answers": int(len(ans)), "competitors": int(len(comp)), "molecules_with_competitors": int(n_mol_with_comp), "rows": {}}
        rec["rows"]["in COCONUT's table"] = share(ans.in_table, comp.in_table)
        rec["rows"]["npflag (in_coconut or in_taxonomy)"] = share(ans.npflag, comp.npflag)
        rec["rows"]["npobt (2+ collections and obtainable)"] = share(ans.npobt, comp.npobt)
        rec["rows"]["CAS number"] = share(ans.cas, comp.cas)
        for k in range(0, 9):
            rec["rows"][f"collections = {k}" if k < 8 else "collections >= 8"] = share(
                (ans.n_collections == k) if k < 8 else (ans.n_collections >= 8), (comp.n_collections == k) if k < 8 else (comp.n_collections >= 8))
        for k in range(0, 5):
            rec["rows"][f"vendors = {k}" if k < 4 else "vendors >= 4"] = share(
                (ans.n_vendors == k) if k < 4 else (ans.n_vendors >= 4), (comp.n_vendors == k) if k < 4 else (comp.n_vendors >= 4))
        colls = pd.Series([c for cs in ans.collections for c in cs]).value_counts()
        for c in colls.index[:25]:
            rec["rows"][f"collection: {c}"] = share(ans.collections.map(lambda x, c=c: c in x), comp.collections.map(lambda x, c=c: c in x))
        for c in sorted(VENDOR_COLLECTIONS):
            k = f"collection: {c}"
            if k not in rec["rows"]:
                rec["rows"][k] = share(ans.collections.map(lambda x, c=c: c in x), comp.collections.map(lambda x, c=c: c in x))
        pres = pd.Series([p for ps in ans.prefixes for p in ps]).value_counts()
        for p in pres.index[:40]:
            rec["rows"][f"prefix: {p}" + (f" ({VENDOR_PREFIXES[p]})" if VENDOR_PREFIXES.get(p) else "")] = share(
                ans.prefixes.map(lambda x, p=p: p in x), comp.prefixes.map(lambda x, p=p: p in x))
        # coverage: how many answers carry the commonest vendor prefixes
        vp = pd.Series([p for ps in ans.vendors for p in ps]).value_counts()
        cov, covered = [], np.zeros(len(ans), bool)
        for p in vp.index[:8]:
            covered |= ans.vendors.map(lambda x, p=p: p in x).to_numpy()
            cov.append({"prefix": p, "vendor": VENDOR_PREFIXES[p], "answers": int(vp[p]), "cumulative": int(covered.sum())})
        rec["vendor_coverage"] = cov
        rec["any_vendor_prefix"] = share(ans.vendors.map(len) > 0, comp.vendors.map(len) > 0)
        out[name] = rec
        t.drop(columns=["collections", "prefixes", "vendors", "vendor_coll"]).to_parquet(OUT / f"describe_{dss[0]}.parquet")
    (OUT / "describe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for name, rec in out.items():
        print(f"\n## {name}: {rec['answers']} answers, {rec['competitors']:,} competitors in {rec['molecules_with_competitors']} molecules")
        print("| source | answers | answers share | competitors | competitors share | per molecule |")
        for k, v in rec["rows"].items():
            print(f"| {k} | {v['answers']} | {v['answers_share']:.3f} | {v['competitors']} | {v['competitors_share']:.3f} | {v['competitors_share_per_molecule']:.3f} |")
        print("coverage:", rec["vendor_coverage"])
        print("any vendor prefix:", rec["any_vendor_prefix"])


# ------------------------------------------------------------------------------------- the variants and the rule
# Written after the describe step and before any ranking metric of a variant was read (18 November 2026, 11:25 CET).
# Every variant replaces npobt's division inside the annotated class of the vendor set
# (ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable); everything else is that set's, as written.
# g(c) is a log-multiplier of an annotated candidate's share of its class (0 for a key not in COCONUT's table):
VENDOR_SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
ROUND1_SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before"  # the vendor set without npobt
DEFAULT = "ranker-glacier-fragments-analogues"
VARIANTS = {
    "a": "binary: g = log 3 if the key is in npobt's table (two or more collections and obtainable), else 0; no free weight (the vendor set)",
    "b": "graded by vendors: g = w * log(1 + n_vendors), n_vendors = the vendor prefixes (VENDOR_PREFIXES) among the key's synonyms plus "
         "its vendors' collections; one free weight",
    "c": "per source, shrunk: g = sum of w_s over the key's sources s (each vendor prefix of VENDOR_PREFIXES, each vendor's collection, "
         "each COCONUT collection), each w_s with a Gaussian prior of standard deviation 0.5 (L2 2 * w_s^2 on the summed log-likelihood)",
    "d": "graded by collections: g = w * log(1 + n_collections); one free weight",
}
# Correction (11:16, after the development reading of the four variants and before the guard and the external reading): c as written
# above counted COCONUT's spectral collections (GNPS, ReSpect, Spektraris NMR), which carry library membership and which
# coconut_fields.py had already left out for that reason (a development answer has a public spectrum by construction). Variant c is
# read without them; the variant as first written is kept as c0, for information only, and takes no part in the choice.
SPECTRAL = {"GNPS (Global Natural Products Social Molecular Networking)", "ReSpect", "Spektraris NMR"}
VARIANTS["c0"] = VARIANTS["c"] + " (as first written: the spectral collections counted; information only)"
VARIANTS["c"] = VARIANTS["c"].replace("each COCONUT collection", "each COCONUT collection but the spectral ones (GNPS, ReSpect, Spektraris NMR)")
FIT = ("The free weights: the conditional log-likelihood of the answer (its first accepted annotated row) among its molecule's annotated "
       "captured rows (the base's shortlist, 30 more, the answers), the offset the vendor set's final score without npobt; molecules: the "
       "timsTOF standards (Enveda natural products and TIMS Bench plant standards, folds 0 to 4, never seen); each fold read with the "
       "weights fitted on the other four (also for the Public natural products reading); L2 1e-4 for b and d.")
RULE = ("Written before any ranking metric of a variant was read. The comparison: out-of-fold MRR@25 (an unreachable answer 0), paired by "
        "molecule against variant a, on the timsTOF standards (Enveda natural products and TIMS Bench plant standards, folds 0 to 4; 185 "
        "molecules), in two conditions: board-like (twins hidden) and no reference left; 95 % bootstrap intervals over molecules (2,000). "
        "Variant a, the simplest, is chosen unless another variant beats it with an interval that excludes zero in at least one condition, "
        "and its point estimate in the other condition is not below zero, and on Public natural products never seen (the second view) it "
        "does not lose with an interval that excludes zero in either condition. When more than one qualifies: the larger no-reference "
        "gain on the timsTOF standards; within 0.002 of it, the fewer free weights (b and d before c).")


def cohort():
    """The captures and helpers of the combined experiment (read only)."""
    import combined as C
    import analogue_variants_read as AVR
    C.OUT = Path("/home/dean/mass-spec-exp-combined/build/combined")  # the captures: read only
    OUT.mkdir(parents=True, exist_ok=True)
    flags = OUT / "library_flags.parquet"
    if not flags.exists():
        import shutil
        shutil.copy(Path("/home/dean/mass-spec-exp-analogue-variants/build/analogue_variants/library_flags.parquet"), flags)
    AVR.CAPTURED = OUT  # library flags read (and appended) in this checkout only
    return C, AVR


class Sources:
    """Per key: npobt's binary column, the counts and the source indices (variant c)."""

    def __init__(self):
        from pipeline.isomer_rank import annotation_kind
        from pipeline import paths
        s = sources()
        self.names = sorted({p for p in VENDOR_PREFIXES if VENDOR_PREFIXES[p]}) + [f"collection: {c}" for c in sorted({c for cs in s.collections for c in cs})]
        idx = {n: i for i, n in enumerate(self.names)}
        self.spectral = np.array([n.removeprefix("collection: ") in SPECTRAL for n in self.names])
        self.src = [np.array([idx[p] for p in v] + [idx[f"collection: {c}"] for c in cs], np.int64) for v, cs in zip(s.vendors, s.collections)]
        self.key_index = pd.Series(np.arange(len(s)), index=s.key.to_numpy())
        self.n_vendors = s.n_vendors.to_numpy(np.float64)
        self.n_collections = s.n_collections.to_numpy(np.float64)
        obt = set(pq.read_table(paths.OUT / annotation_kind.TABLE, columns=["key"]).column("key").to_pylist())
        self.obt_keys = obt

    def at(self, keys) -> np.ndarray:
        """Each key's index in the table, -1 when it is not there."""
        return self.key_index.reindex(np.asarray(keys, object)).fillna(-1).to_numpy(np.int64)

    def columns(self, keys, variant: str):
        """The design of a variant on the keys: (n, k) for b and d, a sparse list for c; npobt for a."""
        i = self.at(keys)
        ok = i >= 0
        if variant == "a":
            return pd.Index(list(keys)).isin(self.obt_keys).astype(np.float64)[:, None]
        if variant == "b":
            return np.where(ok, np.log1p(self.n_vendors[np.maximum(i, 0)]), 0.0)[:, None]
        if variant == "d":
            return np.where(ok, np.log1p(self.n_collections[np.maximum(i, 0)]), 0.0)[:, None]
        X = np.zeros((len(i), len(self.names)))
        for r, j in enumerate(i):
            if j >= 0:
                X[r, self.src[j]] = 1.0
        if variant == "c":
            X[:, self.spectral] = 0.0  # no spectral collection: its weight stays 0 under the L2 prior
        return X

    def g(self, keys, variant: str, w: np.ndarray) -> np.ndarray:
        if variant not in ("c", "c0"):
            return self.columns(keys, variant) @ w
        if variant == "c" and np.any(w[self.spectral] != 0):
            raise ValueError("variant c gives a spectral collection a weight")
        per_key = np.array([w[s].sum() for s in self.src])
        i = self.at(keys)
        return np.where(i >= 0, per_key[np.maximum(i, 0)], 0.0)


def maximise(X, off, seg, lens, ans, l2) -> np.ndarray:
    """The conditional log-likelihood of the answers (one per segment), summed over segments, minus l2 * |w|^2."""
    from scipy.optimize import minimize
    target = X[ans].sum(0)

    def loss(w):
        z = X @ w + off
        top = np.maximum.reduceat(z, seg)
        e = np.exp(z - np.repeat(top, lens))
        tot = np.add.reduceat(e, seg)
        ll = (z[ans] - top - np.log(tot)).sum()
        p = e / np.repeat(tot, lens)
        return -ll + l2 * (w @ w), -(target - X.T @ p) + 2 * l2 * w

    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def prior_delta(f, nps, flw, g: np.ndarray | None) -> np.ndarray:
    """Over the Full rows: the final prior with npflag and the division g, minus the shortlist's prior."""
    from pipeline.isomer_rank import annotation_kind, score as S, structure_prior
    spread = structure_prior.share_spread(f.mol, f.ann, f.np, *nps)
    p1 = S.prior(f.ann, f.mol, f.pmid, f.patent, f.lam, f.q, f.n_mol, spread=spread)
    fs = annotation_kind.spread(f.ann, f.flag, flw)
    if g is not None:
        fs = fs * np.where(f.ann, np.exp(g), 1.0)
    p2 = S.prior(f.ann, f.mol, f.pmid, f.patent, f.lam, f.q, f.n_mol, spread=spread * fs)
    return p2 - p1


def raw_weights(variant: str, fold: str = "all") -> np.ndarray:
    if variant == "a":
        return np.array([np.log(3.0)])
    return np.array(json.loads((OUT / f"weights_{variant}_raw.json").read_text())["weights"][fold])


class Harness:
    """One development dataset: the vendor set's base (e11), its rows scored with the vendor set's f, l, an, and a
    division g inside the annotated class (after the shortlist)."""

    def __init__(self, ds: str, C, AVR, processes: int):
        from pipeline.isomer_rank import weights as W
        C.install(C.PROVISIONAL, C.provisional_block())
        self.C, self.AVR, self.ds = C, AVR, ds
        self.w = W.COMBINER[VENDOR_SET]
        self.mols = dev_molecules(ds)
        self.full = C.Full(ds, self.mols)
        self.data = C.Data(ds, "e11", self.mols)
        valid, k = AVR.compute_K([self.data], {f: AVR.VARIANTS[f] for f in C.FORMS}, processes)[ds]
        self.ana = AVR.ana_of(self.data.short, valid, k[:, 1], AVR.EPS)
        self.nps = (float(self.w["np_annotated"]), float(self.w["np_pubchem_only"]))
        self.flw = float(self.w["npflag"])
        self.fold = self.data.info.fold.astype(str)

    def prior_delta(self, g: np.ndarray | None) -> np.ndarray:
        return prior_delta(self.full, self.nps, self.flw, g)

    def rows(self, g: np.ndarray | None):
        """The captured rows with the final prior and the shortlisted rows' terms; their final scores."""
        import copy
        d = self.data
        delta = pd.Series(self.prior_delta(g), index=self.full.row)
        e = copy.copy(d)
        e.rows = d.rows.copy()
        dl = delta.reindex(e.rows.row.to_numpy()).to_numpy()
        e.rows["prior"] = e.rows.prior + dl
        e.rows["total"] = e.rows.total + dl
        e.short = e.rows[e.rows.shortlisted].reset_index(drop=True)
        return e

    def final_scores(self, e) -> np.ndarray:
        w = self.w
        total = e.rows.total.to_numpy().copy()
        s = e.short
        new = (s.prior + s.formula + s.spectral + s.simulated).to_numpy() + float(w["f"]) * s.raw_frag.to_numpy() + float(w["l"]) * s.raw_loss.to_numpy() + float(w["an"]) * self.ana
        total[np.flatnonzero(e.rows.shortlisted.to_numpy())] = new
        return total

    def places(self, g: np.ndarray | None) -> pd.DataFrame:
        e = self.rows(g)
        w = self.w
        return self.AVR.places(e, self.ana, {m: (float(w["f"]), float(w["l"]), float(w["an"])) for m in self.data.info.index}).reindex(self.data.info.index)

    def fit_sets(self, src: "Sources", variant: str):
        """The annotated captured rows of each molecule whose answer is among them: design, offset, segments."""
        e = self.rows(None)
        r = e.rows.assign(final=self.final_scores(e))
        r = r[r.annotated.astype(bool)]
        first = r[r.accepted.astype(bool)].groupby("molecule_id").row.min()
        r = r[r.molecule_id.isin(first.index)].sort_values(["molecule_id", "row"]).reset_index(drop=True)
        r["is_answer"] = r.row.to_numpy() == first.reindex(r.molecule_id).to_numpy()
        r = r[r.groupby("molecule_id").row.transform("size") >= 2].reset_index(drop=True)
        return r, src.columns(r.key.to_numpy(object), variant)


def oof_g(harness: dict, src: Sources, variant: str, fit_on: tuple) -> tuple[dict, dict]:
    """Each dataset's g over its Full rows, out of fold: the weights fitted on the timsTOF standards of the other four folds."""
    if variant == "a":
        w = np.array([np.log(3.0)])
        return {ds: src.g(h.full.key, "a", w) for ds, h in harness.items()}, {"all": w.tolist()}
    sets = {ds: harness[ds].fit_sets(src, variant) for ds in fit_on}
    l2 = 2.0 if variant in ("c", "c0") else 1e-4
    weights, out = {}, {ds: np.zeros(len(h.full.key)) for ds, h in harness.items()}
    for k in ("0", "1", "2", "3", "4", "all"):
        parts = []
        for ds, (r, X) in sets.items():
            fold = harness[ds].fold.reindex(r.molecule_id).to_numpy()
            keep = fold != k
            parts.append((r[keep], X[keep]))
        r = pd.concat([p[0] for p in parts], ignore_index=True)
        X = np.vstack([p[1] for p in parts])
        code = pd.factorize(r.molecule_id.astype(str) + "|" + r.get("dataset", pd.Series("", index=r.index)).astype(str))[0]
        seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        lens = np.diff(np.r_[seg, len(code)])
        ans = np.flatnonzero(r.is_answer.to_numpy())
        if len(ans) != len(seg):
            raise ValueError(f"{variant} fold {k}: {len(ans)} answers for {len(seg)} sets")
        w = maximise(X, r.final.to_numpy(np.float64), seg, lens, ans, l2)
        weights[k] = w
        if k == "all":
            continue
        for ds, h in harness.items():
            mol_fold = h.fold.reindex(h.full.mol_ids).to_numpy()
            rows = mol_fold[h.full.mol] == k
            gk = src.g(h.full.key[rows], variant, w)
            out[ds][rows] = gk
    summary = {k: (np.round(v, 4).tolist() if variant not in ("c", "c0") else {"n_nonzero": int((np.abs(v) > 0.05).sum()),
                                                                    "largest": sorted(((round(float(x), 3), src.names[i]) for i, x in enumerate(v)), reverse=True)[:12],
                                                                    "smallest": sorted(((round(float(x), 3), src.names[i]) for i, x in enumerate(v)))[:6]})
               for k, v in weights.items()}
    (OUT / f"weights_{variant}_raw.json").write_text(json.dumps({"names": src.names if variant in ("c", "c0") else [variant],
                                                                  "weights": {k: [float(x) for x in v] for k, v in weights.items()}}) + "\n")
    return out, summary


def dev(a) -> None:
    C, AVR = cohort()
    src = Sources()
    harness = {}
    for ds in DEV:
        harness[ds] = Harness(ds, C, AVR, a.processes)
        log(f"{ds}: {len(harness[ds].mols)} molecules, {len(harness[ds].full.key):,} candidates")
    # check: g = 0 is the round-1 set, g = a is the vendor set (combined.py dev-obtainable's reading)
    per = []
    info = AVR.reading()
    for v in ["none"] + list(a.variants):
        if v == "none":
            gs, summary = {ds: None for ds in DEV}, None
        else:
            gs, summary = oof_g(harness, src, v, TIMSTOF)
            log(f"variant {v}: weights {json.dumps(summary)[:600]}")
        for ds, h in harness.items():
            p = h.places(gs[ds])
            base = info[info.dataset == ds].reindex(p.index)
            per.append(pd.DataFrame({"dataset": ds, "molecule_id": p.index, "variant": v, "rr_twins": AVR.rr(p.twins.to_numpy()), "rr_noref": AVR.rr(p.noref.to_numpy()),
                                     "default_twins": AVR.rr(base.place_ranker_glacier_fragments_analogues_twins.fillna(np.inf).to_numpy()),
                                     "default_noref": AVR.rr(base.place_ranker_glacier_fragments_analogues_noref.fillna(np.inf).to_numpy())}))
        if summary is not None:
            (OUT / f"weights_{v}.json").write_text(json.dumps(summary, indent=1) + "\n")
    per = pd.concat(per, ignore_index=True)
    per.to_parquet(OUT / "dev_per_molecule.parquet")
    out = {"variants": VARIANTS, "fit": FIT, "rule": RULE, "rows": {}}
    scopes = {"timsTOF standards": TIMSTOF, "Enveda natural products": ("enveda_natural_products",),
              "TIMS Bench plant standards": ("timsbench_plant_standards",), "Public natural products never seen": ("public_natural_products",)}
    for v in per.variant.unique():
        for ref in ("a", "none", "default"):
            if v == ref or (ref == "a" and "a" not in set(per.variant)):
                continue
            for scope, dss in scopes.items():
                for cond in ("twins", "noref"):
                    x = per[(per.variant == v) & per.dataset.isin(dss)].set_index(["dataset", "molecule_id"])
                    if ref == "default":
                        y = x[f"default_{cond}"]
                    else:
                        y = per[(per.variant == ref) & per.dataset.isin(dss)].set_index(["dataset", "molecule_id"]).reindex(x.index)[f"rr_{cond}"]
                    dl = (x[f"rr_{cond}"] - y).to_numpy()
                    lo, hi = AVR.boot(dl)
                    out["rows"][f"{v} minus {ref} | {scope} | {cond}"] = {"n": int(len(dl)), "level": round(float(x[f'rr_{cond}'].mean()), 4),
                                                                          "diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                                                          "up": int((dl > 0).sum()), "down": int((dl < 0).sum())}
    (OUT / "dev.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, r in out["rows"].items():
        print(f"{k:70s} n {r['n']:4d} level {r['level']:.4f} {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] ({r['up']} up, {r['down']} down)")


CHOSEN = "c"  # the rule applied to dev.json (source_prior.md): c beats a in both conditions; b too, by less (no reference +0.0261 against +0.0481)


def guard(a) -> None:
    """The protocol's guard, read before the external check and never fitted on: GNPS timsTOF stress's never-seen molecules of
    folds 0 to 4 (the combined experiment's capture of the round-1 set through the stage, base final), the chosen variant and a
    (the vendor set) as the division g added to that set's final prior, against each other and the default set's reading."""
    C, AVR = cohort()
    from pipeline.isomer_rank import weights as W
    src = Sources()
    ds = "gnps_timstof_stress"
    r = pd.read_parquet(C.OUT / "final" / ds / "rows.parquet").sort_values(["molecule_id", "row"]).reset_index(drop=True)
    rec = json.loads((C.OUT / "final" / ds / "record.json").read_text())
    if rec.get("set") != ROUND1_SET:
        raise ValueError(f"the guard's capture is of {rec.get('set')}, not {ROUND1_SET}")
    d = C.molecules(ds)
    mols = sorted(set(r.molecule_id) & set(d.index[d.fold.isin(["0", "1", "2", "3", "4"]) & ~d.trained_on]))
    r = r[r.molecule_id.isin(mols)].reset_index(drop=True)
    d = d.loc[mols]
    f = C.Full(ds, mols)
    w = W.COMBINER[VENDOR_SET]
    nps, flw = (float(w["np_annotated"]), float(w["np_pubchem_only"])), float(w["npflag"])
    base = prior_delta(f, nps, flw, None)
    prom = {c: AVR.promoted(ds, c) for c in ("twins", "noref")}

    def places(total):
        out = {}
        for m, g in r.assign(total=total).groupby("molecule_id"):
            g = g.sort_values(["total", "formula_rank", "row"], ascending=[False, True, True])
            ks, acc = g.key.tolist(), set(g.key[g.accepted])
            rec_ = {}
            for c in ("twins", "noref"):
                p = prom[c].get(m, [])
                pi = [i for i, k in enumerate(p) if k in acc]
                if not acc:
                    rec_[c] = np.inf
                elif pi:
                    rec_[c] = pi[0] + 1
                else:
                    ps = set(p)
                    rest = [k for k in ks if k not in ps]
                    j = next((i for i, k in enumerate(rest) if k in acc), None)
                    rec_[c] = len(p) + j + 1 if j is not None else np.inf
            out[m] = rec_
        return pd.DataFrame(out).T.reindex(mols)

    pl = {"none": places(r.total.to_numpy())}
    for v in ("a", CHOSEN, "b"):
        g = src.g(f.key, v, raw_weights(v))
        delta = pd.Series(prior_delta(f, nps, flw, g) - base, index=f.row).reindex(r.row.to_numpy()).to_numpy()
        if np.isnan(delta).any():
            raise ValueError("rows without a prior change")
        pl[v] = places(r.total.to_numpy() + delta)
    info = AVR.reading()
    info = info[info.dataset == ds].reindex(mols)
    out = {"molecules": len(mols), "rows": []}
    for c, lab in (("twins", "board-like"), ("noref", "no reference left")):
        pl["default"] = pd.DataFrame({c: info[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf)}, index=mols)
        for k in ("pubchem_only", "annotated"):
            ids = d.index[d.klass.eq(k)]
            for v, ref in ((CHOSEN, "a"), (CHOSEN, "default"), ("a", "default"), ("b", "a")):
                x, y = C.rr_of(pl[v].loc[ids, c]), C.rr_of(pl[ref].loc[ids, c])
                lo, hi = AVR.boot(x - y)
                out["rows"].append({"answers": k, "condition": lab, "pair": f"{v} minus {ref}", "n": int(len(ids)), "level": round(float(x.mean()), 4),
                                    "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((x > y).sum()), "down": int((x < y).sum())})
                log(f"guard {k:13s} {lab:18s} {v} minus {ref:8s} n {len(ids)} {(x - y).mean():+.4f} [{lo:+.4f}, {hi:+.4f}] ({(x > y).sum()} up, {(x < y).sum()} down)")
    (OUT / "guard.json").write_text(json.dumps(out, indent=1) + "\n")


NEW_SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-sources"
WEIGHTED_TABLE = "isomer_rank/coconut_sources_weighted.parquet"  # annotation_kind.WEIGHTED_TABLE, under this checkout's build/ (pipeline/paths.py OUT)


def write_set(a) -> None:
    """The chosen variant as a named set (the vendor set's block entry for entry, npobt 1 and npobt_weighted) and its weighted
    table of keys (each key of COCONUT's table whose sources sum to a non-zero log-odds; the weights fitted on every
    timsTOF standard of folds 0 to 4). No number typed."""
    from pipeline import paths
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    import pyarrow as pa
    if CHOSEN != "c":
        raise ValueError("write-set writes the per-source variant only")
    src = Sources()
    w = raw_weights("c")
    s = sources()
    g = src.g(s.key.to_numpy(object), "c", w)
    keep = np.abs(g) >= 5e-5
    t = pa.table({"key": pa.array(s.key.to_numpy(object)[keep], pa.string()), "weight": pa.array(np.round(g[keep], 4).astype(np.float32))})
    out = paths.OUT / WEIGHTED_TABLE
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, out, compression="zstd")
    block = {k: v for k, v in json.loads(W.set_file(VENDOR_SET).read_text()).items() if k != "provenance"}
    block["npobt"] = 1.0
    block["npobt_weighted"] = True
    names = json.loads((OUT / "weights_c_raw.json").read_text())["names"]
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/source_prior.py write-set (no number typed)", "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_commit(), "page": "pipeline/results/isomer_rank/source_prior.md",
        "of": f"{VENDOR_SET}, entry for entry, but npobt: its binary column (log 3) replaced by the graded form",
        "npobt": "1, with npobt_weighted: an annotated candidate's share of its class multiplied by exp(weight), weight the table's (the sum of "
                 "the shrunk log-odds of the key's COCONUT sources: vendor catalogue-number prefixes among its synonyms, vendors' collections, "
                 "COCONUT collections but the spectral ones); annotation_kind.WEIGHTED_RULE",
        "table": f"{WEIGHTED_TABLE} under the built inputs or a checkout's build/ (name it with --obtainable): {t.num_rows:,} keys, "
                 f"{out.stat().st_size:,} bytes, built by source_prior.py write-set from data/coconut/coconut_csv-10-2026.csv",
        "fit": FIT, "variant": VARIANTS["c"], "rule": RULE,
        "source_weights": {n: round(float(x), 4) for n, x in zip(names, w) if abs(x) > 1e-6},
        "not_refitted": "f, l, an, b, c, the NP share and npflag are the vendor set's, not refitted around the graded column",
        "decision": "not proposed: read once on the external check (source_prior.md), it loses to the vendor set on CASMI 2022 transfer's key "
                    "row (-0.0494 [-0.0881, -0.0121]); kept so that the reading can be reproduced"}
    path = W.set_file(NEW_SET)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path} and {out} ({t.num_rows:,} keys, {out.stat().st_size:,} bytes)")


EXTERNAL_TREE_VENDOR = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")  # the vendor set's stage runs (read only)


def label(name: str) -> str:
    return name.replace("-", "_") + "__set"  # pipeline_readings.py's reading of a --treatment-set


def external(a) -> None:
    """The chosen set read once on CASMI 2022 transfer and CASMI 2017 through the stage end to end (pipeline_readings.py
    --treatment-set, library off), board-like (twins hidden), paired by molecule against the default set (the same tree) and
    against the vendor set (its stage run of combined.md's round 5), on the protocol's rows."""
    C, AVR = cohort()
    from pipeline import paths as P
    runs = P.runs_dir()
    res = {"set": NEW_SET, "runs": str(runs), "datasets": {}}
    for ds in ("casmi2022_transfer", "casmi2017"):
        pm = pd.read_parquet(runs / ds / VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        pv = pd.read_parquet(EXTERNAL_TREE_VENDOR / ds / VIEW / "per_molecule.parquet")
        pv = pv.set_index("case_id") if "case_id" in pv.columns else pv
        d = C.molecules(ds)
        place = pm[f"place_{label(NEW_SET)}_twins"].reindex(d.index).fillna(np.inf)
        refs = {"default": pm[f"place_{DEFAULT.replace('-', '_')}_twins"].reindex(d.index).fillna(np.inf),
                "vendor set": pv[f"place_{label(VENDOR_SET)}_twins"].reindex(d.index).fillna(np.inf)}
        same = int((C.rr_of(refs["default"]) == C.rr_of(pv[f"place_{DEFAULT.replace('-', '_')}_twins"].reindex(d.index).fillna(np.inf))).sum())
        rows = []
        for lab, sel in C.rows_of(ds, d):
            ids = d.index[np.asarray(sel)]
            reach = d.reachable.reindex(ids).to_numpy(bool)
            x = np.where(reach, C.rr_of(place.reindex(ids)), 0.0)
            for rname, ref in refs.items():
                y = np.where(reach, C.rr_of(ref.reindex(ids)), 0.0)
                lo, hi = AVR.boot(x - y)
                rows.append({"row": lab, "against": rname, "n": int(len(ids)), "reference": round(float(y.mean()), 4), "set": round(float(x.mean()), 4),
                             "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((x > y).sum()), "down": int((x < y).sum()),
                             "hit25_reference": round(float(((ref.reindex(ids) <= 25).to_numpy() & reach).mean()), 3),
                             "hit25_set": round(float(((place.reindex(ids) <= 25).to_numpy() & reach).mean()), 3)})
                log(f"[{ds}] {lab:66s} vs {rname:10s} n {len(ids):4d} {y.mean():.4f} -> {x.mean():.4f} {x.mean() - y.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
                    f"({rows[-1]['up']} up, {rows[-1]['down']} down)")
        res["datasets"][ds] = {"rows": rows, "default_equal_in_both_trees": {"equal": same, "molecules": int(len(d))}}
    key = next(r for r in res["datasets"]["casmi2022_transfer"]["rows"] if r["row"].startswith("key row") and r["against"] == "default")
    res["forecast"] = {"low": round(0.409 + 0.26 * key["diff"], 3), "high": round(0.409 + 0.57 * key["diff"], 3),
                       "rule": "the board has moved by 0.26 to 0.57 of the key row's gain against the default (board 0.409)"}
    log(f"forecast {res['forecast']}")
    (OUT / "external.json").write_text(json.dumps(res, indent=1) + "\n")


def stage_check(a) -> None:
    """The stage's board-like places of the set on TIMS Bench plant standards against the harness's (variant c with the
    weights fitted on every fold), molecule by molecule; and the vendor set's CASMI 2017 run through this branch's stage
    against round 5's, row for row."""
    C, AVR = cohort()
    from pipeline import paths as P
    ds = "timsbench_plant_standards"
    h = Harness(ds, C, AVR, 4)
    src = Sources()
    p = h.places(src.g(h.full.key, "c", raw_weights("c")))
    pm = pd.read_parquet(P.runs_dir() / ds / VIEW / "per_molecule.parquet")
    pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
    stage = pm[f"place_{label(NEW_SET)}_twins"].reindex(p.index).fillna(np.inf)
    differ = int((AVR.rr(p.twins.to_numpy()) != AVR.rr(stage.to_numpy())).sum())
    out = {"timsbench_plant_standards": {"molecules": int(len(p)), "board_like_places_that_differ": differ,
                                         "harness_mrr": round(float(AVR.rr(p.twins.to_numpy()).mean()), 4), "stage_mrr": round(float(AVR.rr(stage.to_numpy()).mean()), 4)}}
    log(f"stage against harness on {ds}: {out[ds]}")
    t = "isomer_rank_" + label(VENDOR_SET) + "_nolib"
    mine = OUT / "check_vendor" / "casmi2017" / VIEW / t / "ranked.parquet"
    theirs = EXTERNAL_TREE_VENDOR / "casmi2017" / VIEW / t / "ranked.parquet"
    if mine.exists():
        x, y = pd.read_parquet(mine), pd.read_parquet(theirs)
        out["vendor_set_casmi2017"] = {"rows": int(len(x)), "equal": bool(x.reset_index(drop=True).equals(y.reset_index(drop=True))),
                                       "columns": list(x.columns)}
        if not out["vendor_set_casmi2017"]["equal"]:
            common = [c for c in x.columns if c in y.columns]
            out["vendor_set_casmi2017"]["differing_columns"] = [c for c in common if not x[c].reset_index(drop=True).equals(y[c].reset_index(drop=True))]
        log(f"the vendor set through this branch's stage on CASMI 2017: {out['vendor_set_casmi2017']}")
    (OUT / "stage_check.json").write_text(json.dumps(out, indent=1) + "\n")


# ------------------------------------------------------------------ the follow-up: which population the hidden test resembles
# A development answer "has a public spectrum from another source" when the cleaned library holds a spectrum of its key
# (molecule_key) from a source other than its own dataset's (enveda-np-examples for Enveda natural products,
# tims_bench:plant_spikein_lib for TIMS Bench plant standards). Every timsTOF molecule has references left in the board-like
# view (its own source's spectra count there), so the split uses the sources instead.
OWN_SOURCE = {"enveda_natural_products": {"enveda-np-examples"}, "timsbench_plant_standards": {"tims_bench:plant_spikein_lib"}}
PUBLIC_SHARE = 0.175  # the middle of the archive's estimate of the hidden answers with a public spectrum (16 % to 19 %)


def public_keys(ds: str) -> set:
    c = pq.read_table(Path("/home/dean/mass-spec/build/clean/combined.parquet"), columns=["ingest_lib", "molecule_key"]).to_pandas()
    return set(c.molecule_key[~c.ingest_lib.isin(OWN_SOURCE[ds])])


def public_flags() -> pd.Series:
    """(dataset, molecule_id) -> whether the answer has a public spectrum from another source (folds 0 to 4)."""
    from pipeline.evaluation import catalog
    out = {}
    for ds in TIMSTOF:
        pub = public_keys(ds)
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        for m in dev_molecules(ds):
            out[(ds, m)] = bool(acc.get(m, set()) & pub)
    return pd.Series(out)


def describe2(a) -> None:
    from pipeline.evaluation import catalog
    import combined as C
    s = sources().set_index("key")
    pubf = public_flags()
    rows = {}
    parts = []
    for ds in TIMSTOF:
        t = pd.read_parquet(OUT / "describe_enveda_natural_products.parquet")
        t = t[t.dataset == ds]
        t["public"] = pubf.loc[ds].reindex(t.molecule_id).to_numpy()
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)

    def cols(keys):
        k = pd.Index(keys)
        pre = s.prefixes.reindex(k)
        ven = s.vendors.reindex(k)
        return pd.DataFrame({"npobt": k.isin(set(pq.read_table(ROOT / "build/isomer_rank/coconut_obtainable.parquet", columns=["key"]).column("key").to_pylist())),
                             "coll8": s.n_collections.reindex(k).fillna(0).to_numpy() >= 8, "vend4": s.n_vendors.reindex(k).fillna(0).to_numpy() >= 4,
                             "mce": pre.map(lambda x: isinstance(x, (list, np.ndarray)) and "HY" in list(x)).to_numpy(),
                             "anyvendor": ven.map(lambda x: isinstance(x, (list, np.ndarray)) and len(x) > 0).to_numpy()})

    def share(df, n):
        return {c: {"n": int(df[c].sum()), "share": round(float(df[c].mean()), 3)} for c in df.columns} | {"count": n}
    for lab, sel in (("with a public spectrum from another source", True), ("without one", False)):
        x = t[t.public == sel]
        ans = x[x.answer].drop_duplicates("molecule_id")
        iso = x[~x.answer]
        rows[f"timsTOF answers {lab}"] = share(cols(ans.key), int(len(ans)))
        rows[f"their annotated isomers ({lab})"] = share(cols(iso.key), int(len(iso)))
    # the split is empty (every timsTOF answer has a public spectrum from another source); the closest description the
    # development data allow: the timsTOF answers by the number of other public libraries that hold a spectrum of them, and
    # GNPS timsTOF stress's annotated answers (never seen, folds 0 to 4; described, never fitted) with and without a reference left
    c = pq.read_table(Path("/home/dean/mass-spec/build/clean/combined.parquet"), columns=["ingest_lib", "molecule_key"]).to_pandas()
    c["lib"] = c.ingest_lib.str.split(":").str[0]
    ans_all = t[t.answer].drop_duplicates("molecule_id")
    nlib = {}
    for ds in TIMSTOF:
        o = c[~c.ingest_lib.isin(OWN_SOURCE[ds])].groupby("molecule_key").lib.nunique()
        x = ans_all[ans_all.dataset == ds]
        nlib.update(dict(zip(x.molecule_id, o.reindex(x.key).fillna(0).astype(int).to_numpy())))
    ans_all = ans_all.assign(nlib=ans_all.molecule_id.map(nlib))
    for lab, lo, hi in (("in 1 to 4 other public libraries", 1, 4), ("in 5 to 6", 5, 6), ("in 7 or more", 7, 999)):
        x = ans_all[(ans_all.nlib >= lo) & (ans_all.nlib <= hi)]
        rows[f"timsTOF answers {lab}"] = share(cols(x.key), int(len(x)))
    g = C.molecules("gnps_timstof_stress")
    gi = g[g.fold.isin(["0", "1", "2", "3", "4"]) & ~g.trained_on & g.reachable & g.klass.eq("annotated")]
    gacc = catalog.answers("gnps_timstof_stress")
    for lab, sel in (("with a reference left", ~gi.no_reference_left), ("with no reference left", gi.no_reference_left)):
        ids_ = gi.index[sel.to_numpy()]
        x = gacc[gacc.case_id.isin(ids_)].drop_duplicates("case_id")
        rows[f"GNPS timsTOF stress annotated answers {lab}"] = share(cols(x.metric_key), int(len(x)))
    d = C.molecules("casmi2022_transfer")
    ids = d.index[~d.trained_on & d.reachable & d.no_reference_left & d.klass.eq("annotated")]
    acc = catalog.answers("casmi2022_transfer")
    acc = acc[acc.case_id.isin(ids)].drop_duplicates("case_id")
    rows["CASMI 2022 transfer key-row answers"] = share(cols(acc.metric_key), int(len(acc)))
    nmol = {"public": int(pubf.sum()), "molecules": int(len(pubf))}
    (OUT / "describe2.json").write_text(json.dumps({"definition": "a public spectrum from another source: the cleaned library holds a spectrum of the answer's key "
                                                    "from a source other than its own dataset's (OWN_SOURCE)", "molecules": nmol, "rows": rows}, indent=1) + "\n")
    print(nmol)
    print("| answers | n | npobt | 8+ collections | 4+ vendors | MedChemExpress | any vendor number |")
    for k, r in rows.items():
        print(f"| {k} | {r['count']} | " + " | ".join(f"{r[c]['n']} ({r[c]['share']:.0%})" for c in ("npobt", "coll8", "vend4", "mce", "anyvendor")) + " |")


# ----------------------------------------- the second follow-up: a rare-compound development view inside Public natural products
RARE_VIEW = ROOT / "pipeline/results/isomer_rank/source_prior_rare_view.csv"


def source_columns(keys) -> pd.DataFrame:
    """npobt, 8 or more collections, 4 or more vendors, MedChemExpress, any vendor number, by key (False outside COCONUT)."""
    s = sources().set_index("key")
    k = pd.Index(list(keys))
    obt = set(pq.read_table(ROOT / "build/isomer_rank/coconut_obtainable.parquet", columns=["key"]).column("key").to_pylist())
    pre, ven = s.prefixes.reindex(k), s.vendors.reindex(k)
    return pd.DataFrame({"npobt": k.isin(obt), "coll8": s.n_collections.reindex(k).fillna(0).to_numpy() >= 8,
                         "vend4": s.n_vendors.reindex(k).fillna(0).to_numpy() >= 4,
                         "mce": pre.map(lambda x: isinstance(x, (list, np.ndarray)) and "HY" in list(x)).to_numpy(),
                         "anyvendor": ven.map(lambda x: isinstance(x, (list, np.ndarray)) and len(x) > 0).to_numpy()})


def describe3(a) -> None:
    """Public natural products, folds 0 to 4, reachable annotated answers: with a reference left in the board-like view or
    none (CASMI 2022 transfer's key-row definition), never seen and seen by the ranker; their annotated isomers of the
    answer's formula; the no-reference molecules by source collection. Writes the rare-compound view's molecule list."""
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import score as S
    import combined as C
    import pyarrow.compute as pc
    ds = "public_natural_products"
    d = C.molecules(ds)
    d = d[d.fold.isin(["0", "1", "2", "3", "4"]) & d.reachable & d.klass.eq("annotated")]
    held = set(Path("/home/dean/mass-spec/legacy-pipeline/benchmark/frozen/final_slice_t1.txt").read_text().split())
    acc = catalog.answers(ds)
    acc = acc[acc.case_id.isin(d.index)]
    keyset = acc.groupby("case_id").metric_key.agg(set).to_dict()
    p = TREE / ds / VIEW / "formula_to_isomer" / "candidates.parquet"
    t = pq.read_table(p, columns=["molecule_id", "key", "formula_rank", *S.ANNOTATION_FLAGS], filters=pc.field("molecule_id").isin(list(d.index))).to_pandas()
    t["molecule_id"] = t.molecule_id.astype(str)
    t["annotated"] = t[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1)
    t["answer"] = [k in keyset.get(m, ()) for m, k in zip(t.molecule_id, t.key)]
    af = t[t.answer].groupby("molecule_id").formula_rank.min()
    t = t[t.annotated & (t.formula_rank.to_numpy() == af.reindex(t.molecule_id).to_numpy())]
    rows = {}

    def line(name, ids):
        x = t[t.molecule_id.isin(ids)]
        ans = x[x.answer].drop_duplicates("molecule_id")
        iso = x[~x.answer]
        ca, ci = source_columns(ans.key), source_columns(iso.key)
        rows[name] = {"answers": int(len(ans)), "isomers": int(len(iso)),
                      **{c: {"answers": round(float(ca[c].mean()), 3), "isomers": round(float(ci[c].mean()), 3), "answers_n": int(ca[c].sum())} for c in ca.columns}}
    groups = {"never seen, reference left": d.index[~d.trained_on & ~d.no_reference_left],
              "never seen, no reference left": d.index[~d.trained_on & d.no_reference_left],
              "seen by the ranker, no reference left": d.index[d.trained_on & d.no_reference_left],
              "no reference left, both": d.index[d.no_reference_left]}
    for k, ids in groups.items():
        line(k, ids)
    nr = d.loc[groups["no reference left, both"]]
    coll = nr.source_studies.fillna("").map(lambda x: x.split(";")[0].split(":")[0] + (":" + x.split(";")[0].split(":")[1] if ":" in x.split(";")[0] else ""))
    def family(x):
        x = x.lower()
        for f in ("tuebingen", "boku", "cyanomet", "cembio", "mona"):
            if f in x:
                return f
        return x or "unknown"
    fam = nr.source_studies.fillna("").map(family)
    for f, ids in fam.groupby(fam).groups.items():
        line(f"no reference left, {f}", list(ids))
    ck = C.molecules("casmi2022_transfer")
    cids = ck.index[~ck.trained_on & ck.reachable & ck.no_reference_left & ck.klass.eq("annotated")]
    cacc = catalog.answers("casmi2022_transfer")
    cacc = cacc[cacc.case_id.isin(cids)].drop_duplicates("case_id")
    cc = source_columns(cacc.metric_key)
    rows["CASMI 2022 transfer key row"] = {"answers": int(len(cacc)), **{c: {"answers": round(float(cc[c].mean()), 3), "answers_n": int(cc[c].sum())} for c in cc.columns}}
    view = pd.DataFrame({"dataset": ds, "molecule_id": nr.index, "fold": nr.fold.to_numpy(), "trained_on": nr.trained_on.to_numpy(),
                         "source": fam.to_numpy(), "in_held_out_list": [m in held for m in nr.index]})
    view.to_csv(RARE_VIEW, index=False)
    (OUT / "describe3.json").write_text(json.dumps({"rows": rows, "view": str(RARE_VIEW), "molecules": int(len(view))}, indent=1) + "\n")
    print("| answers | n | npobt | 8+ collections | 4+ vendors | MedChemExpress | any vendor number |")
    for k, r in rows.items():
        print(f"| {k} | {r['answers']} | " + " | ".join(f"{r[c]['answers']:.0%}" + (f" / {r[c]['isomers']:.0%}" if "isomers" in r[c] else "") for c in ("npobt", "coll8", "vend4", "mce", "anyvendor")) + " |")
    print("held-out list in the view:", int(view.in_held_out_list.sum()))


ROUND1_RUN = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/public_natural_products/up_to_3_spectra/"
                  "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before__set_nolib")  # the round-1 set through the stage (read only)
RARE_RULE = ("Written before any ranking metric on the rare-compound view was read (18 November 2026, 11:50 CET). The view: Public natural "
             "products, folds 0 to 4, reachable annotated answers with no reference left in the board-like view, seen and never seen by "
             "the ranker (source_prior_rare_view.csv). The score: the round-1 set's stage run (every term), its kept 100 rows per molecule "
             "re-ranked with each variant's division inside the annotated class (the division over every annotated candidate of the "
             "molecule, NP-likeness and npflag as the set's). Variants: (i) the vendor set (npobt log 3); (ii) npobt at log of this view's "
             "likelihood ratio (the answers' npobt share over the mean per-molecule share among their annotated isomers of the answer's "
             "formula), estimated on the other four folds; (iii) variant c refitted on this view, out of fold (the timsTOF fit's form, "
             "the round-1 score as the offset, L2 2). Board-like MRR@25 over the view's molecules, paired against (i), 95 % bootstrap "
             "intervals. (i) wins unless (ii) or (iii) beats it with an interval above zero; if both do, (ii) unless (iii) beats (ii) with "
             "an interval above zero.")


class Rare:
    """The rare-compound view's molecules: the round-1 set's kept rows and every annotated candidate's spread."""

    def __init__(self, processes: int):
        from pipeline.evaluation import catalog
        from pipeline.isomer_rank import score as S, structure_prior, weights as W
        import pyarrow.compute as pc
        import analogue_variants_read as AVR
        ds = "public_natural_products"
        v = pd.read_csv(RARE_VIEW)
        self.view = v.set_index("molecule_id")
        mols = list(v.molecule_id)
        w = W.COMBINER[ROUND1_SET]
        r = pq.read_table(ROUND1_RUN / "ranked.parquet", columns=["molecule_id", "rank", "key", "formula_rank", "score"],
                          filters=pc.field("molecule_id").isin(mols)).to_pandas()
        r["molecule_id"] = r.molecule_id.astype(str)
        self.rows = r.sort_values(["molecule_id", "rank"]).reset_index(drop=True)
        c = pq.read_table(TREE / ds / VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "smiles", "formula_rank", *S.ANNOTATION_FLAGS],
                          filters=pc.field("molecule_id").isin(mols)).to_pandas()
        c["molecule_id"] = c.molecule_id.astype(str)
        c["annotated"] = c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1)
        c["flag"] = c.in_coconut.fillna(False).astype(bool) | c.in_taxonomy.fillna(False).astype(bool)
        c = c[c.annotated].reset_index(drop=True)
        t0 = time.time()
        c["np"] = structure_prior.columns(c.smiles.tolist(), processes, sa=False)[:, 0]
        log(f"NP-likeness of {len(c):,} annotated candidates in {time.time() - t0:.0f} s")
        mol = pd.factorize(c.molecule_id)[0]
        sp = structure_prior.share_spread(mol, np.ones(len(c), bool), c.np.to_numpy(), float(w["np_annotated"]), float(w["np_pubchem_only"]))
        c["s"] = sp * np.where(c.flag, np.exp(float(w["npflag"])), 1.0)
        self.cands = c.drop(columns=list(S.ANNOTATION_FLAGS) + ["smiles"])
        acc = catalog.answers(ds)
        self.answers = acc[acc.molecule_id.isin(mols)] if "molecule_id" in acc.columns else acc[acc.case_id.isin(mols)]
        self.keyset = self.answers.groupby("case_id").metric_key.agg(set).to_dict()
        ann_keys = set(zip(c.molecule_id, c.key))
        self.rows["annotated"] = [(m, k) in ann_keys for m, k in zip(self.rows.molecule_id, self.rows.key)]
        self.rows["accepted"] = [k in self.keyset.get(m, ()) for m, k in zip(self.rows.molecule_id, self.rows.key)]
        self.prom = AVR.promoted(ds, "twins")
        self.fold = self.view.fold.astype(str)

    def delta(self, g_cand: np.ndarray, g_rows: np.ndarray) -> np.ndarray:
        """The kept rows' prior change: g - log(sum s e^g / sum s) over the molecule's annotated candidates; 0 for PubChem-only rows."""
        c = self.cands
        num = pd.Series(c.s.to_numpy() * np.exp(g_cand)).groupby(c.molecule_id.to_numpy()).sum()
        den = pd.Series(c.s.to_numpy()).groupby(c.molecule_id.to_numpy()).sum()
        lr = np.log(num / den).reindex(self.rows.molecule_id).to_numpy()
        return np.where(self.rows.annotated.to_numpy(), g_rows - lr, 0.0)

    def places(self, delta: np.ndarray) -> pd.Series:
        r = self.rows.assign(total=self.rows.score.to_numpy() + delta)
        out = {}
        for m, g in r.groupby("molecule_id", sort=False):
            g = g.sort_values(["total", "formula_rank", "rank"], ascending=[False, True, True])
            ks, acc = g.key.tolist(), self.keyset.get(m, set())
            p = self.prom.get(m, [])
            pi = [i for i, k in enumerate(p) if k in acc]
            if pi:
                out[m] = pi[0] + 1
                continue
            ps = set(p)
            rest = [k for k in ks if k not in ps]
            j = next((i for i, k in enumerate(rest) if k in acc), None)
            out[m] = len(p) + j + 1 if j is not None else np.inf
        return pd.Series(out).reindex(self.view.index).fillna(np.inf)


def rare(a) -> None:
    import combined as C
    C_, AVR = cohort()
    src = Sources()
    R = Rare(a.processes)
    obt_c = src.columns(R.cands.key.to_numpy(object), "a")[:, 0]
    obt_r = src.columns(R.rows.key.to_numpy(object), "a")[:, 0]
    # reproduction: no division is the round-1 set's own board-like place
    pm = pd.read_parquet(ROUND1_RUN.parent / "per_molecule.parquet")
    pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
    recorded = pm[f"place_{label(ROUND1_SET)}_twins"].reindex(R.view.index).fillna(np.inf)
    p0 = R.places(np.zeros(len(R.rows)))
    same = int((C.rr_of(p0) == C.rr_of(recorded)).sum())
    log(f"round-1 set reproduced on {same} of {len(p0)} molecules")
    # the likelihood ratio of npobt per fold (training folds), the answers' share over the mean per-molecule isomer share
    c = R.cands
    ans = c.assign(answer=[k in R.keyset.get(m, ()) for m, k in zip(c.molecule_id, c.key)])
    af = ans[ans.answer].groupby("molecule_id").formula_rank.min()
    same_f = ans.formula_rank.to_numpy() == af.reindex(ans.molecule_id).to_numpy()
    ans = ans.assign(npobt=obt_c.astype(bool))
    A = ans[ans.answer & same_f].drop_duplicates("molecule_id").set_index("molecule_id").npobt
    I = ans[~ans.answer & same_f].groupby("molecule_id").npobt.mean()
    w_ii, places = {}, {"i": R.places(R.delta(np.log(3) * obt_c, np.log(3) * obt_r))}
    d_ii = np.zeros(len(R.rows))
    fold_rows = R.fold.reindex(R.rows.molecule_id).to_numpy()
    fold_c = R.fold.reindex(c.molecule_id).to_numpy()
    g_c_ii, g_r_ii = np.zeros(len(c)), np.zeros(len(R.rows))
    for k in ("0", "1", "2", "3", "4", "all"):
        tr = R.fold[R.fold != k].index
        pa, pi = A.reindex(tr).dropna().mean(), I.reindex(tr).dropna().mean()
        w_ii[k] = float(np.log(pa / pi))
        if k != "all":
            g_c_ii[fold_c == k] = w_ii[k] * obt_c[fold_c == k]
            g_r_ii[fold_rows == k] = w_ii[k] * obt_r[fold_rows == k]
    places["ii"] = R.places(R.delta(g_c_ii, g_r_ii))
    # (iii) c refitted on the view, out of fold: annotated kept rows, the answer's first accepted annotated row
    r = R.rows[R.rows.annotated].copy()
    first = r[r.accepted].groupby("molecule_id")["rank"].min()
    r = r[r.molecule_id.isin(first.index)]
    r["is_answer"] = r["rank"].to_numpy() == first.reindex(r.molecule_id).to_numpy()
    r = r[r.groupby("molecule_id")["rank"].transform("size") >= 2].reset_index(drop=True)
    X = src.columns(r.key.to_numpy(object), "c")
    g_c_iii, g_r_iii, w_iii = np.zeros(len(c)), np.zeros(len(R.rows)), {}
    fr = R.fold.reindex(r.molecule_id).to_numpy()
    for k in ("0", "1", "2", "3", "4", "all"):
        keep = fr != k
        rr_ = r[keep]
        code = pd.factorize(rr_.molecule_id)[0]
        seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        lens = np.diff(np.r_[seg, len(code)])
        w = maximise(X[keep], rr_.score.to_numpy(np.float64), seg, lens, np.flatnonzero(rr_.is_answer.to_numpy()), 2.0)
        w_iii[k] = w
        if k != "all":
            g_c_iii[fold_c == k] = src.g(c.key.to_numpy(object)[fold_c == k], "c", w)
            g_r_iii[fold_rows == k] = src.g(R.rows.key.to_numpy(object)[fold_rows == k], "c", w)
    places["iii"] = R.places(R.delta(g_c_iii, g_r_iii))
    out = {"rule": RARE_RULE, "molecules": int(len(R.view)), "round1_reproduced": {"equal": same, "molecules": int(len(p0))},
           "npobt_weight_ii": {k: round(v, 4) for k, v in w_ii.items()},
           "c_refit_iii": {"fit_sets_all_folds": int(r.molecule_id.nunique()),
                           "largest": sorted(((round(float(x), 3), src.names[i]) for i, x in enumerate(w_iii["all"])), reverse=True)[:8]},
           "rows": {}}
    per = pd.DataFrame({k: C.rr_of(v) for k, v in places.items()}, index=R.view.index)
    per["trained_on"] = R.view.trained_on.to_numpy()
    per.to_parquet(OUT / "rare_per_molecule.parquet")
    for scope, sel in (("rare view", np.ones(len(per), bool)), ("never seen", ~per.trained_on.to_numpy(bool)), ("seen by the ranker", per.trained_on.to_numpy(bool))):
        for v, ref in (("ii", "i"), ("iii", "i"), ("iii", "ii")):
            dl = (per[v] - per[ref]).to_numpy()[sel]
            lo, hi = AVR.boot(dl)
            out["rows"][f"{v} minus {ref} | {scope}"] = {"n": int(sel.sum()), "level": round(float(per[v].to_numpy()[sel].mean()), 4), "reference": round(float(per[ref].to_numpy()[sel].mean()), 4),
                                                        "diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((dl > 0).sum()), "down": int((dl < 0).sum())}
    (OUT / "rare.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rule"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("table")
    sub.add_parser("describe")
    d = sub.add_parser("dev")
    d.add_argument("--variants", nargs="*", default=["a", "b", "c", "d", "c0"])
    d.add_argument("--processes", type=int, default=5)
    sub.add_parser("guard")
    sub.add_parser("write-set")
    sub.add_parser("external")
    sub.add_parser("stage-check")
    sub.add_parser("describe2")
    sub.add_parser("describe3")
    rp = sub.add_parser("rare")
    rp.add_argument("--processes", type=int, default=5)
    a = ap.parse_args()
    {"table": table, "describe": describe, "dev": dev, "guard": guard, "write-set": write_set, "external": external, "stage-check": stage_check, "describe2": describe2, "describe3": describe3, "rare": rare}[a.command](a)


if __name__ == "__main__":
    main()
