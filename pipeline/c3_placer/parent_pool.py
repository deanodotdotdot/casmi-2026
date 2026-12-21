"""The two-hop generator's spectral parent pool and its hybrid retrieval, built at run time (CPU, no new file).

A copy of the W16 Big 1 neural-editor pool and retrieval (branch rex-swarm/4-045659/w16-big1-neural-editor,
`pipeline/neural_editor/{pool,parent_retrieval,spectra}.py`), which produced the `parent_topk` table the Big 1B-SYM
pools and the placer's two-hop episodes were built from. Same arithmetic, same order; only the parts that are not
used at inference are left out: the Morgan-2048 fingerprints and the Class 3B congener filter (both need the answer,
so they are evaluation-only), and the saved files (the pool is built in memory from files every deep-reach profile
already ships).

Pool (~513k parents):
  * COCONUT parents with GLACIER v2 simulated spectra (`deep_reach_predicted_parent_store`,
    coconut_glacier_parents.parquet), the first row of each IK14 giving the parent, every row giving a spectrum;
  * reference-library parents that are not COCONUT parents (`RefParentIndex` with the e180-only keys excluded), up to
    3 measured spectra per polarity over singly charged monomer adducts.
Every spectrum keeps its 64 most intense peaks below the precursor - 1.5.

Retrieval per query (Tier 3A regime, hybrid ranking):
  prefilter  0.5 * (cosine of 0.1-Da binned sqrt fragments + cosine of binned neutral losses), max over spectra pairs
  modcos     exact modified cosine (0.01 Da) on the top 1,500 prefilter parents, max over same-polarity pairs
  hybrid     0.5 * modcos + 0.5 * prefilter, ties broken by more matched peaks
over parents within 200 Da of the query's neutral mass, with a spectrum, outside the query's shortlist and its
excluded keys (the hidden keys of the run's hide file).
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROTON = 1.007276
REF_ADDUCTS: tuple[str, ...] = (
    "[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M-H2O+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-",
)
MAX_REF_SPECTRA_PER_POL = 3
MAX_PEAKS = 64
BIN_WIDTH = 0.1
MAX_MZ = 2000.0
BELOW_PRECURSOR = 1.5
MASS_WINDOW_DA = 200.0
PREFETCH = 1500
TOP_OUT = 50
MOL_BATCH = 24
MAX_QUERY_SPECTRA_PER_CALL = 48  # caps the dense (pool spectra x query spectra) matrix; columns are independent


def usable_spectrum(r: Mapping[str, Any]) -> bool:
    """A query spectrum the retrieval and the scorers can read: a finite positive precursor m/z and at least one finite
    peak (1-D m/z and intensity arrays of one length). Anything else is skipped (never raised), so one odd spectrum
    cannot stop the run. The adduct is NOT required: the scorers infer a missing adduct, and retrieval already reads
    a missing or unknown adduct as a NaN neutral mass (that spectrum still adds peak scores; the mass window uses the
    median of the molecule's finite masses)."""
    try:
        prec = float(r.get("precursor_mz"))
        mz = np.asarray(r.get("ms2_mzs") if r.get("ms2_mzs") is not None else [], np.float64)
        it = np.asarray(r.get("ms2_normalized_intensities") if r.get("ms2_normalized_intensities") is not None else [],
                        np.float64)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(prec) and prec > 0) or mz.ndim != 1 or mz.size == 0 or mz.shape != it.shape:
        return False
    return bool(np.isfinite(mz).all() and np.isfinite(it).all())


def ik14(key: Any) -> str:
    return str(key or "").strip()[:14]


# ----------------------------------------------------------------------------- spectra (neural_editor/spectra.py)


def binned_matrices(mz: np.ndarray, it: np.ndarray, off: np.ndarray, prec: np.ndarray,
                    width: float = BIN_WIDTH) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Row-normalised sqrt-intensity CSR matrices of fragments and of neutral losses (precursor minus fragment)."""
    n = len(off) - 1
    lens = np.diff(off).astype(np.int64)
    rows = np.repeat(np.arange(n, dtype=np.int64), lens)
    mz = np.asarray(mz, np.float64)
    w = np.sqrt(np.clip(np.asarray(it, np.float64), 0.0, None))
    pr = np.asarray(prec, np.float64)[rows]
    keep = (mz > 0) & (mz < pr - BELOW_PRECURSOR) & (w > 0)
    nbins = int(MAX_MZ / width)
    fb = np.floor(mz / width).astype(np.int64)
    nl = pr - mz
    nb = np.floor(nl / width).astype(np.int64)
    kf = keep & (fb >= 0) & (fb < nbins)
    kn = keep & (nb >= 0) & (nb < nbins)
    F = sp.csr_matrix((w[kf], (rows[kf], fb[kf])), shape=(n, nbins), dtype=np.float32)
    N = sp.csr_matrix((w[kn], (rows[kn], nb[kn])), shape=(n, nbins), dtype=np.float32)
    for M in (F, N):
        M.sum_duplicates()
        norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        M.data /= np.repeat(norms, np.diff(M.indptr)).astype(np.float32)
    return F, N


def flatten(spectra: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mzs = [np.asarray(m, np.float64) for m, _ in spectra]
    its = [np.asarray(i, np.float64) for _, i in spectra]
    off = np.zeros(len(mzs) + 1, np.int64)
    off[1:] = np.cumsum([len(m) for m in mzs])
    if not mzs:
        return np.zeros(0), np.zeros(0), off
    return np.concatenate(mzs), np.concatenate(its), off


def modified_cosine(qmz, qit, qprec: float, pmz, pit, pprec: float, tol: float = 0.01) -> tuple[float, int]:
    """Exact modified cosine (shift = query precursor - parent precursor); peaks must be sorted by m/z."""
    from pipeline.formula_to_isomer.virtual_np_grounded import _modified_cosine_one

    mc, n = _modified_cosine_one(np.asarray(qmz, np.float64), np.asarray(qit, np.float64), float(qprec),
                                 np.asarray(pmz, np.float64), np.asarray(pit, np.float64), float(pprec),
                                 float(qprec) - float(pprec), float(tol), BELOW_PRECURSOR)
    return float(mc), int(n)


def query_neutral_mass(precursor_mz: float, adduct: str) -> float:
    from clean.adducts import ADDUCTS, norm_adduct

    a = norm_adduct(str(adduct)) if adduct else None
    if a is None or a not in ADDUCTS:
        return float("nan")
    z, n_m, shift = ADDUCTS[a]
    return (float(precursor_mz) * abs(z) - shift) / n_m


# ----------------------------------------------------------------------------- pool (neural_editor/pool.py)


def _top_peaks(mz: np.ndarray, it: np.ndarray, prec: float, k: int = MAX_PEAKS) -> tuple[np.ndarray, np.ndarray]:
    keep = (mz > 0) & (it > 0) & (mz < prec - 1.5)
    mz, it = mz[keep], it[keep]
    if len(mz) > k:
        o = np.argsort(-it, kind="stable")[:k]
        mz, it = mz[o], it[o]
    o = np.argsort(mz, kind="stable")
    return mz[o].astype(np.float32), it[o].astype(np.float32)


class ParentPool:
    """The in-memory pool: `parents` (ik14, smiles, formula_key, exact_mass, source, has_spectrum) and flat spectra."""

    def __init__(self, coconut_parquet: str | Path, pidx, ref, *, protected_ik14: Iterable[str] = (), log=print):
        import pyarrow.parquet as pq

        from pipeline.formula import rules

        t0 = time.time()
        pf = pq.ParquetFile(str(coconut_parquet))
        p_ik, p_smi, p_fk, p_em = [], [], [], []
        pid_of: dict[str, int] = {}
        spec_pid, spec_pol, spec_prec, spec_add, mzs, its = [], [], [], [], [], []
        adducts = ["[M+H]+", "[M-H]-"] + [a for a in REF_ADDUCTS if a not in ("[M+H]+", "[M-H]-")]
        acode = {a: i for i, a in enumerate(adducts)}
        cols = ["ik14", "smiles", "formula_key", "exact_mass", "polarity", "mz", "inten"]
        for b in pf.iter_batches(batch_size=65536, columns=cols):
            d = b.to_pydict()
            for ik, smi, fk, em, pol, mz, it in zip(d["ik14"], d["smiles"], d["formula_key"], d["exact_mass"],
                                                    d["polarity"], d["mz"], d["inten"]):
                ik = str(ik)[:14]
                if ik not in pid_of:  # drop_duplicates("ik14", keep="first")
                    pid_of[ik] = len(p_ik)
                    p_ik.append(ik)
                    p_smi.append(str(smi))
                    p_fk.append(int(fk))
                    p_em.append(float(em))
                pos = str(pol).strip() in ("pos", "+", "positive")
                prec = float(em) + PROTON if pos else float(em) - PROTON
                m, i = _top_peaks(np.asarray(mz, np.float64), np.asarray(it, np.float64), prec)
                if len(m) == 0:
                    continue
                spec_pid.append(pid_of[ik])
                spec_pol.append(1 if pos else -1)
                spec_prec.append(prec)
                spec_add.append(acode["[M+H]+" if pos else "[M-H]-"])
                mzs.append(m)
                its.append(i)
        n_coconut = len(p_ik)
        # Reference-library parents (the RefParentIndex already excludes the e180-only keys).
        ref_keys = [ik14(k) for k in pidx.keys]
        rr = pd.DataFrame({"ik14": ref_keys, "smiles": [str(s) for s in pidx.smiles],
                           "formula_key": np.asarray(pidx.formula_keys_all, np.uint64),
                           "ref_kidx": np.asarray(pidx.ref_key_idx, np.int64)}).drop_duplicates("ik14", keep="first")
        ro = rr[~rr["ik14"].isin(pid_of)].reset_index(drop=True)
        ro_mass = rules.mass_of(rules.unpack_keys(ro["formula_key"].to_numpy(np.uint64))).astype(np.float64)
        base = len(p_ik)
        for j, ik in enumerate(ro["ik14"].tolist()):
            pid_of[ik] = base + j
        p_ik += ro["ik14"].tolist()
        p_smi += ro["smiles"].tolist()
        p_fk += [int(x) for x in ro["formula_key"].tolist()]
        p_em += ro_mass.tolist()
        sp_key = np.asarray(ref.spectrum_key, np.int64)
        sp_add = np.asarray(ref.spectrum_adduct, np.int64)
        sp_prec = np.asarray(ref.spectrum_precursor_mz, np.float64)
        sp_start = np.asarray(ref.spectrum_peak_starts, np.int64)
        keep_codes = {ref.adduct_code[a]: a for a in REF_ADDUCTS if a in ref.adduct_code}
        want = dict(zip(ro["ref_kidx"].tolist(), (base + np.arange(len(ro))).tolist()))
        sel = np.flatnonzero(np.isin(sp_key, np.fromiter(want.keys(), np.int64))
                             & np.isin(sp_add, np.fromiter(keep_codes.keys(), np.int64)))
        n_by: dict[tuple[int, int], int] = {}
        for s in sel.tolist():
            pid = want[int(sp_key[s])]
            a = keep_codes[int(sp_add[s])]
            pol = 1 if a.endswith("+") else -1
            if n_by.get((pid, pol), 0) >= MAX_REF_SPECTRA_PER_POL:
                continue
            prec = float(sp_prec[s])
            m, i = _top_peaks(np.asarray(ref.peak_mz[sp_start[s]:sp_start[s + 1]], np.float64),
                              np.asarray(ref.peak_intensity[sp_start[s]:sp_start[s + 1]], np.float64), prec)
            if len(m) < 2:
                continue
            n_by[(pid, pol)] = n_by.get((pid, pol), 0) + 1
            spec_pid.append(pid)
            spec_pol.append(pol)
            spec_prec.append(prec)
            spec_add.append(acode[a])
            mzs.append(m)
            its.append(i)
        n = len(p_ik)
        self.ik14 = np.asarray(p_ik, dtype=object).astype(str)
        self.smiles = p_smi
        self.formula_key = np.asarray(p_fk, np.uint64)
        self.mass = np.asarray(p_em, np.float64)
        self.source = np.where(np.arange(n) < n_coconut, "coconut_glacier", "ref_measured")
        self.pid_of = pid_of
        self.spec_pid = np.asarray(spec_pid, np.int64)
        self.spec_pol = np.asarray(spec_pol, np.int8)
        self.spec_prec = np.asarray(spec_prec, np.float64)
        self.spec_off = np.zeros(len(mzs) + 1, np.int64)
        self.spec_off[1:] = np.cumsum([len(m) for m in mzs])
        self.mz = np.concatenate(mzs).astype(np.float32)
        self.it = np.concatenate(its).astype(np.float32)
        del mzs, its
        has = np.zeros(n, bool)
        has[self.spec_pid] = True
        prot = {ik14(k) for k in protected_ik14}
        self.n_protected = int(np.isin(self.ik14, np.asarray(sorted(prot))).sum()) if prot else 0
        if prot:
            has &= ~np.isin(self.ik14, np.asarray(sorted(prot)))
        self.has_spectrum = has
        order = np.argsort(self.spec_pid, kind="stable")
        self.spec_by_pid_order = order
        self.spec_by_pid_start = np.searchsorted(self.spec_pid[order], np.arange(n + 1))
        self.blocks = {pol: PolarityBlock(self, pol) for pol in (1, -1)}
        self.info = {"n_parents": int(n), "n_coconut": int(n_coconut), "n_ref_only": int(n - n_coconut),
                     "n_spectra": int(len(self.spec_pid)), "n_with_spectrum": int(has.sum()),
                     "n_protected_removed": self.n_protected, "seconds": round(time.time() - t0, 1)}
        log(f"  c3_placer two-hop: parent pool {self.info}")

    def spectra_of(self, pid: int) -> np.ndarray:
        a, b = int(self.spec_by_pid_start[pid]), int(self.spec_by_pid_start[pid + 1])
        return self.spec_by_pid_order[a:b]

    def peaks(self, s: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.spec_off[s]), int(self.spec_off[s + 1])
        return self.mz[a:b], self.it[a:b]


def _subset_flat(pool: ParentPool, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts = pool.spec_off[sel]
    lens = pool.spec_off[sel + 1] - starts
    off = np.zeros(len(sel) + 1, np.int64)
    off[1:] = np.cumsum(lens)
    idx = np.repeat(starts - off[:-1], lens) + np.arange(off[-1], dtype=np.int64)
    return pool.mz[idx], pool.it[idx], off


class PolarityBlock:
    """Binned pool matrices for one polarity, with rows sorted by parent id for a fast max-reduce to parents."""

    def __init__(self, pool: ParentPool, pol: int):
        sel = np.flatnonzero(pool.spec_pol == pol)
        sel = sel[np.argsort(pool.spec_pid[sel], kind="stable")]
        mz, it, off = _subset_flat(pool, sel)
        self.F, self.N = binned_matrices(mz, it, off, pool.spec_prec[sel])
        pids = pool.spec_pid[sel]
        self.seg = np.flatnonzero(np.r_[True, pids[1:] != pids[:-1]])
        self.pids = pids[self.seg]

    def parent_scores(self, Qf, Qn) -> np.ndarray:
        """(n_parents_in_block x n_queries) max prefilter score per parent."""
        S = self.F @ Qf.T.toarray()
        S += self.N @ Qn.T.toarray()
        S *= 0.5
        return np.maximum.reduceat(S, self.seg, axis=0)


# ----------------------------------------------------------------------------- retrieval (neural_editor/parent_retrieval.py)


def retrieve(pool: ParentPool, spectra_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
             exclude_ik14_by_mol: Mapping[str, set[str]], *, top_out: int = TOP_OUT) -> dict[str, list[dict[str, Any]]]:
    """Tier 3A hybrid Top-`top_out` parents per molecule, best first: the rows of `parent_topk` (regime tier3a,
    ranking hybrid). `spectra_by_mol` holds the query's spectra records (ms2_mzs, ms2_normalized_intensities,
    precursor_mz, adduct); `exclude_ik14_by_mol` its shortlist and excluded keys as IK14s."""
    spectra_by_mol = {m: [r for r in (v or []) if usable_spectrum(r)] for m, v in spectra_by_mol.items()}
    mids = [m for m in spectra_by_mol if spectra_by_mol[m]]
    recs = [(mi, r) for mi, m in enumerate(mids) for r in spectra_by_mol[m]]
    if not recs:
        return {}
    pol = np.array([1 if str(r["adduct"]).strip().endswith("+") else -1 for _, r in recs], np.int64)
    neutral = np.array([query_neutral_mass(r["precursor_mz"], r["adduct"]) for _, r in recs], np.float64)
    smol = np.array([mi for mi, _ in recs], np.int64)
    peaks = []
    for _, r in recs:
        mz = np.asarray(r["ms2_mzs"], np.float64)
        it = np.asarray(r["ms2_normalized_intensities"], np.float64)
        o = np.argsort(mz, kind="stable")
        peaks.append((mz[o], it[o]))
    qmz, qit, qoff = flatten(peaks)
    prec = np.array([float(r["precursor_mz"]) for _, r in recs], np.float64)
    QF, QN = binned_matrices(qmz, qit, qoff, prec)
    qmass = pd.Series(neutral).groupby(smol).median().reindex(range(len(mids))).to_numpy(np.float64)
    spec_by_mol: dict[int, list[int]] = {}
    for si, m in enumerate(smol.tolist()):
        spec_by_mol.setdefault(int(m), []).append(si)
    n_pool = len(pool.ik14)
    out: dict[str, list[dict[str, Any]]] = {}
    for b0 in range(0, len(mids), MOL_BATCH):
        mols = list(range(b0, min(len(mids), b0 + MOL_BATCH)))
        best = np.full((len(mols), n_pool), -1.0, np.float32)
        row_of = {m: j for j, m in enumerate(mols)}
        for p, blk in pool.blocks.items():
            sis = [si for m in mols for si in spec_by_mol.get(m, []) if int(pol[si]) == p]
            if not sis:
                continue
            for c0 in range(0, len(sis), MAX_QUERY_SPECTRA_PER_CALL):
                chunk = sis[c0:c0 + MAX_QUERY_SPECTRA_PER_CALL]
                ps = blk.parent_scores(QF[chunk], QN[chunk])
                for c, si in enumerate(chunk):
                    j = row_of[int(smol[si])]
                    cur = best[j, blk.pids]
                    np.maximum(cur, ps[:, c], out=cur)
                    best[j, blk.pids] = cur
                del ps
        for j, mi in enumerate(mols):
            out[mids[mi]] = _finish_query(pool, best[j], qmass[mi], exclude_ik14_by_mol.get(mids[mi], set()),
                                          [(int(pol[si]), float(prec[si]), qmz[qoff[si]:qoff[si + 1]],
                                            qit[qoff[si]:qoff[si + 1]]) for si in spec_by_mol.get(mi, [])], top_out)
    return out


def _finish_query(pool: ParentPool, s: np.ndarray, qmass: float, excl_ik14: set[str], qpols, top_out: int):
    s = s.copy()
    has = pool.has_spectrum
    s[~has] = -1.0
    excl = ~has
    for k in sorted(excl_ik14):
        p = pool.pid_of.get(ik14(k))
        if p is not None:
            excl[p] = True
    in_win = np.isfinite(qmass) & (np.abs(pool.mass - qmass) <= MASS_WINDOW_DA)
    eligible = (~excl) & in_win & (s > 0)
    cand = np.flatnonzero(eligible)
    if len(cand) > PREFETCH:
        cand = cand[np.argpartition(-s[cand], PREFETCH - 1)[:PREFETCH]]
    mc = np.zeros(len(cand), np.float32)
    nm = np.zeros(len(cand), np.int32)
    for c, pid in enumerate(cand.tolist()):
        bm, bn = 0.0, 0
        for ps in pool.spectra_of(pid).tolist():
            ppol = int(pool.spec_pol[ps])
            pm, pi = pool.peaks(ps)
            for qp, qpr, am, ai in qpols:
                if qp != ppol:
                    continue
                v, n = modified_cosine(am, ai, qpr, pm, pi, float(pool.spec_prec[ps]))
                if v > bm or (v == bm and n > bn):
                    bm, bn = v, n
        mc[c] = bm
        nm[c] = bn
    pre = s[cand]
    sc = 0.5 * mc + 0.5 * pre
    order = np.arange(len(cand))
    order = order[np.lexsort((-nm[order], -sc[order]))]
    rows = []
    for rank, o in enumerate(order[:top_out].tolist(), start=1):
        pid = int(cand[o])
        rows.append({"rank": rank, "pid": pid, "parent_ik14": str(pool.ik14[pid]),
                     "parent_source": str(pool.source[pid]), "parent_smiles": str(pool.smiles[pid]),
                     "parent_formula_key": int(pool.formula_key[pid]), "parent_neutral_mass": float(pool.mass[pid]),
                     "score_prefilter": float(pre[o]), "score_modcos": float(mc[o]), "n_matched": int(nm[o]),
                     "score_hybrid": float(0.5 * mc[o] + 0.5 * pre[o])})
    return rows
