"""The isdb scorer (rankers/README.md's contract; results/rankers/isdb/README.md): the cosine of the molecule's measured
spectra against each candidate's ISDB spectrum, the CFM-ID 4 prediction of ISDB (the In Silico Spectral Database of
natural products, Zenodo 14887271, CC BY 4.0) for the LOTUS natural products, energy-summed (10, 20 and 40 eV).

The index (rankers/isdb/build_index.py; the dataset mass-spec-isdb, build/rankers/isdb/kaggle_dataset/ on the laptop):
isdb_spectra.parquet holds one [M+H]+ (polarity +1) and one [M-H]- (polarity -1) spectrum per metric key (the
competition scorer's key: stereochemistry removed, RDKit's canonical tautomer, InChIKey first block), and
isdb_tierA.parquet maps the pool's tier-A rows (candidate key -> metric key of the row's SMILES) onto it, so that
serving needs no RDKit to find a candidate's spectrum.

Which candidates: every candidate the list holds as tier A (MoleculeInput.tier_b == 0) whose key the map holds. **A row
the list holds as tier B gets NaN in every column**, whatever its key: ISDB covers LOTUS natural products, which are
tier-A pool rows by construction, so "has an ISDB spectrum" is a database-membership signal; a regrouped table's
retiered answer is a tier-B row and must look like one (rankers/README.md, "Regrouped training rows"), and a real
tier-B row never has a value at serving. The scorer refuses a MoleculeInput without tiers (as poolprior does).
Which spectra, by polarity (FAMILY): the [M+H]+ family against the [M+H]+ prediction ([M+H]+ itself, and as GLACIER's
proxies [M+NH4]+ below the [M+H]+ ion, [M-H2O+H]+ and [M-2H2O+H]+ below the precursor); the negative family against
the [M-H]- prediction ([M-H]- itself, [M+CH2O2-H]- and [M+Cl]- below the [M-H]- ion, the precursor minus HCOOH or
HCl, as glacier2 compares them, and [M-H2O-H]- below the precursor). [M+Na]+ and [M+K]+ get no value: ISDB has no
cationised prediction, and glacier keeps them out of its [M+H]+ family too.
Comparison: GLACIER's (predict.scorers.glacier._scorer.cosine): the measured spectrum as the pipeline cleaned it (never
cleaned again), its peaks at or above FLOOR (0.5 %) of the base peak and below the cut (the compared ion minus
BELOW_PRECURSOR, 1.5 Da), the MEASURED_TOP (60) strongest; the prediction's peaks below the same cut, the
SIMULATED_TOP (100) strongest; the cosine of sqrt intensities, peaks matched one to one, greedily by intensity
product, within max(0.01 Da, 15 ppm).
Columns (COLUMNS): over the molecule's comparable spectra with a prediction of their polarity, the mean (isdb_cos) and
the max (isdb_cos_max) of the cosine; the mean's rank (1 + the valued candidates above it), gap (the value minus the
best other valued candidate; 0 at a tie for the best) and z within the list's valued candidates (_rank, _gap, _z,
predict.scorers.poolprior.within_list: order-invariant), its rank within the valued candidates of the candidate's
heavy-atom composition (_frank); and the number of spectra compared (isdb_n). NaN where nothing is compared.
"""
from __future__ import annotations
from predict.paths import input_path


from pathlib import Path

import numpy as np

from clean.adducts import CL, HCOOH, NH4, PROTON
from predict.scorers import Context, MoleculeInput, Scorer, find_input
from predict.scorers.glacier._scorer import BELOW_PRECURSOR, FLOOR, MEASURED_TOP, Measured, composition, cosine
from predict.scorers.poolprior import within_list

ROOT = Path(__file__).resolve().parent.parent.parent
SPECTRA, TIER_A = "isdb_spectra.parquet", "isdb_tierA.parquet"
LOCAL_DIR = input_path("build/rankers/isdb/kaggle_dataset")
FAMILY = {"[M+H]+": 1, "[M+NH4]+": 1, "[M-H2O+H]+": 1, "[M-2H2O+H]+": 1,
          "[M-H]-": -1, "[M+CH2O2-H]-": -1, "[M+Cl]-": -1, "[M-H2O-H]-": -1}  # adduct -> the polarity of the prediction it is compared with
ION_LOSS = {"[M+NH4]+": NH4 - PROTON, "[M+CH2O2-H]-": HCOOH, "[M+Cl]-": CL + PROTON}  # precursor - this = the compared [M+H]+ / [M-H]- ion
COLUMNS = ("isdb_cos", "isdb_cos_max", "isdb_cos_rank", "isdb_cos_gap", "isdb_cos_z", "isdb_cos_frank", "isdb_n")


class Index:
    """The shipped index: (metric key, polarity) -> the prediction's peaks; candidate key -> metric key (tier-A rows)."""

    def __init__(self, spectra_path, tier_a_path):
        import pyarrow.parquet as pq
        t = pq.read_table(spectra_path, columns=["metric_key", "polarity", "mz", "intensity"])
        mz, it = t.column("mz").combine_chunks(), t.column("intensity").combine_chunks()
        self.offsets = np.asarray(mz.offsets.to_numpy(), np.int64)
        if not np.array_equal(self.offsets, np.asarray(it.offsets.to_numpy(), np.int64)):
            raise ValueError(f"{spectra_path}: m/z and intensity lists differ in length")
        self.mz = np.asarray(mz.values.to_numpy(), np.float32)  # CFM-ID's float32 values; widened exactly per lookup
        self.it = np.asarray(it.values.to_numpy(), np.float32)
        self.row = {(k, int(p)): i for i, (k, p) in enumerate(zip(t.column("metric_key").to_pylist(), t.column("polarity").to_pylist()))}
        m = pq.read_table(tier_a_path, columns=["candidate_key", "metric_key"])
        self.metric_key = dict(zip(m.column("candidate_key").to_pylist(), m.column("metric_key").to_pylist()))
        self.paths = (Path(spectra_path), Path(tier_a_path))

    def spectrum(self, metric_key: str, polarity: int):
        i = self.row.get((metric_key, polarity))
        if i is None:
            return None
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.mz[a:b].astype(np.float64), self.it[a:b].astype(np.float64)


def measured_of(mz, it, precursor_mz, adduct) -> tuple | None:
    """(polarity, Measured) of one cleaned row (the contract: never cleaned again), or None when not comparable."""
    pol = FAMILY.get(adduct) if isinstance(adduct, str) else None
    if pol is None or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")  # a cleaned row is sorted already
    mz, it = mz[o], it[o] / it.max()
    cut = float(precursor_mz) - ION_LOSS.get(adduct, 0.0) - BELOW_PRECURSOR
    keep = (it >= FLOOR) & (mz <= cut)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > MEASURED_TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:MEASURED_TOP])
        mz, it = mz[o], it[o]
    w = np.sqrt(it)
    return pol, Measured(adduct, float("nan"), cut, mz, w / np.linalg.norm(w))


def measured_spectra(rows) -> list[tuple]:
    out = []
    if rows is None or len(rows) == 0:
        return out
    for mz, it, p, a in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"], rows["adduct"]):
        m = measured_of(mz, it, p, a)
        if m is not None:
            out.append(m)
    return out


class IsdbScorer(Scorer):
    name = "isdb"
    columns = COLUMNS
    version = "1"

    def __init__(self):
        self.index: Index | None = None
        self.comp: dict = {}
        self.cos: dict = {}  # (molecule signature, metric key) -> per-spectrum cosines
        self.timing = {"cosines": 0, "valued_rows": 0, "tier_b_rows": 0}

    def prepare(self, ctx: Context) -> None:
        if self.index is None:
            sp = find_input(SPECTRA, LOCAL_DIR / SPECTRA)
            ta = find_input(TIER_A, LOCAL_DIR / TIER_A)
            if sp is None or ta is None:
                raise FileNotFoundError(f"{SPECTRA} / {TIER_A}: rankers/isdb/build_index.py writes {LOCAL_DIR}; on Kaggle attach mass-spec-isdb")
            self.index = Index(sp, ta)
            ctx.log(f"isdb: {len(self.index.row):,} predictions, {len(self.index.metric_key):,} tier-A keys from {sp.parent}")

    def cosines(self, sig, metric_key: str, spectra: list) -> np.ndarray:
        ck = (sig, metric_key)
        v = self.cos.get(ck)
        if v is None:  # a molecule's spectra are the same under every benchmark condition
            v = np.full(len(spectra), np.nan)
            for c, (pol, sp) in enumerate(spectra):
                sim = self.index.spectrum(metric_key, pol)
                if sim is not None:
                    v[c] = cosine(sp, *sim)
                    self.timing["cosines"] += 1
            self.cos[ck] = v
        return v

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        out = {}
        for m in molecules:
            n = len(m.keys)
            if m.tier_b is None:
                raise ValueError(f"{self.name} needs MoleculeInput.tier_b (each candidate's tier as the list holds it) for molecule {m.molecule_id}")
            tb = np.asarray(m.tier_b, np.float64)
            if tb.shape != (n,):
                raise ValueError(f"{self.name}: tier_b has shape {tb.shape} for {n} keys (molecule {m.molecule_id})")
            X = np.full((n, len(COLUMNS)), np.nan)
            self.timing["tier_b_rows"] += int((tb != 0).sum())
            spectra = measured_spectra(m.rows)
            if spectra and n:
                sig = (m.molecule_id, tuple((pol, sp.adduct, round(sp.cut, 6), len(sp.mz), float(sp.mz.sum())) for pol, sp in spectra))
                for i, key in enumerate(m.keys):
                    if tb[i] != 0:  # tier B as the list holds it (a retiered answer included), or an unknown tier: NaN
                        continue
                    mk = self.index.metric_key.get(key)
                    if mk is None:
                        continue
                    v = self.cosines(sig, mk, spectra)
                    k = int((~np.isnan(v)).sum())
                    if k:
                        X[i, 0], X[i, 1], X[i, 6] = np.nanmean(v), np.nanmax(v), k
                valued = np.flatnonzero(~np.isnan(X[:, 0]))
                self.timing["valued_rows"] += len(valued)
                if len(valued):
                    X[:, 2], X[:, 4], X[:, 3] = within_list(X[:, 0])
                    comps = []
                    for i in valued:
                        s = m.smiles[i]
                        if s not in self.comp:
                            self.comp[s] = composition(s)
                        comps.append(self.comp[s])
                    comps = np.array(comps, dtype=object)
                    vals = X[valued, 0]
                    for c in set(comps.tolist()):
                        g = comps == c
                        X[valued[g], 5] = 1 + (vals[g][None, :] > vals[g][:, None]).sum(axis=1)
            out[m.molecule_id] = X
        return out


SCORER = IsdbScorer()
