"""`B_local` parents (Track Y3 Method B, "Top-25 parents by spectral rank among A parents"): curated 1-step biosynthetic
products of the query's best spectral parents, as a second condition-blind generator beside the seed edits.

The parent pool is Track Y3's (COCONUT 2.0 parents with GLACIER v2 simulated spectra plus reference-library parents
with measured spectra, protected and Enveda-180-only keys already dropped; `build/w16b_y3_precomp_bench/parent_pool/`,
built by Y3's `parents.py`). `Pool`, `binned`, `top_peaks`, `query_spectra` and `score_parents` are Y3's code line
for line. `blocal_products` is new: it ranks the A-parents (allowed parents with a curated-reaction route to a blind
formula) by the hybrid spectral score and enumerates products parent by parent until `n_parents` parents have produced
at least one product. That equals Y3's "enumerate everything, then keep products of the Top-25 local parents" slice.

The caller passes the blind formulas, the query spectra and the boolean `allowed` mask (the condition's parent
deletion). Nothing else about the query reaches this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

POOL_DIR = Path("/home/dean/mass-spec-6-0a5a15-w16b-y3-precomp-bench/build/w16b_y3_precomp_bench/parent_pool")
PROTON = 1.007276
MAX_PEAKS = 64
BIN_WIDTH = 0.1
MAX_MZ = 2000.0
N_BINS = int(MAX_MZ / BIN_WIDTH)
BELOW_PRECURSOR = 1.5
PREFETCH = 1500
A_MAX_PRODUCTS = 64
N_PARENTS = 25


def top_peaks(mz: np.ndarray, it: np.ndarray, prec: float, k: int = MAX_PEAKS) -> tuple[np.ndarray, np.ndarray]:
    keep = (mz > 0) & (it > 0) & (mz < prec - BELOW_PRECURSOR)
    mz, it = mz[keep], it[keep]
    if len(mz) > k:
        o = np.argsort(-it, kind="stable")[:k]
        mz, it = mz[o], it[o]
    o = np.argsort(mz, kind="stable")
    return mz[o].astype(np.float32), it[o].astype(np.float32)



class Pool:
    """Read-only pool with per-polarity binned fragment / neutral-loss matrices for the prefilter."""

    def __init__(self, pool_dir: Path = POOL_DIR, with_binned: bool = True):
        self.parents = pd.read_parquet(pool_dir / "parents.parquet")
        z = np.load(pool_dir / "spectra.npz", allow_pickle=False)
        self.spec_pid, self.spec_pol, self.spec_prec = z["spec_pid"], z["spec_pol"], z["spec_prec"]
        self.spec_off, self.mz, self.it = z["spec_off"], z["mz"], z["it"]
        self.fp = np.load(pool_dir / "fp2048.npy", allow_pickle=False)
        self.key = self.parents["key"].astype(str).to_numpy()
        self.smiles = self.parents["smiles"].astype(str).to_numpy()
        self.fk = self.parents["formula_key"].to_numpy(np.uint64)
        self.n = len(self.parents)
        order = np.argsort(self.spec_pid, kind="stable")
        self.spec_by_pid = order
        self.spec_start = np.searchsorted(self.spec_pid[order], np.arange(self.n + 1))
        fk_order = np.argsort(self.fk, kind="stable")
        self.fk_sorted = self.fk[fk_order]
        self.fk_order = fk_order
        self.blocks = {}
        if with_binned:
            for pol in (1, -1):
                sel = np.flatnonzero(self.spec_pol == pol)
                mz, it, off = self._subset(sel)
                F, N = binned(mz, it, off, self.spec_prec[sel])
                self.blocks[pol] = (sel, F.T.tocsr(), N.T.tocsr())

    def _subset(self, sel: np.ndarray):
        starts = self.spec_off[sel]
        lens = self.spec_off[sel + 1] - starts
        off = np.zeros(len(sel) + 1, np.int64)
        off[1:] = np.cumsum(lens)
        ix = np.repeat(starts - off[:-1], lens) + np.arange(off[-1], dtype=np.int64)
        return self.mz[ix], self.it[ix], off

    def by_formula(self, fk: int) -> np.ndarray:
        a = np.searchsorted(self.fk_sorted, np.uint64(fk), side="left")
        b = np.searchsorted(self.fk_sorted, np.uint64(fk), side="right")
        return self.fk_order[a:b]

    def spectra_of(self, pid: int) -> np.ndarray:
        return self.spec_by_pid[self.spec_start[pid]:self.spec_start[pid + 1]]


def binned(mz, it, off, prec, width: float = BIN_WIDTH):
    n = len(off) - 1
    lens = np.diff(off).astype(np.int64)
    rows = np.repeat(np.arange(n, dtype=np.int64), lens)
    mz = np.asarray(mz, np.float64)
    w = np.sqrt(np.clip(np.asarray(it, np.float64), 0.0, None))
    pr = np.asarray(prec, np.float64)[rows]
    keep = (mz > 0) & (mz < pr - BELOW_PRECURSOR) & (w > 0)
    fb = np.floor(mz / width).astype(np.int64)
    nb = np.floor((pr - mz) / width).astype(np.int64)
    kf = keep & (fb >= 0) & (fb < N_BINS)
    kn = keep & (nb >= 0) & (nb < N_BINS)
    F = sp.csr_matrix((w[kf], (rows[kf], fb[kf])), shape=(n, N_BINS), dtype=np.float32)
    N = sp.csr_matrix((w[kn], (rows[kn], nb[kn])), shape=(n, N_BINS), dtype=np.float32)
    for M in (F, N):
        M.sum_duplicates()
        norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        M.data /= np.repeat(norms, np.diff(M.indptr)).astype(np.float32)
    return F, N


def query_spectra(rows: pd.DataFrame) -> list[dict]:
    """The query's spectra (cohort query_spectra.parquet rows of one molecule) as peak arrays with polarity."""
    out = []
    for _, r in rows.iterrows():
        mz = np.asarray(r["ms2_mzs"], np.float64)
        it = np.asarray(r["ms2_normalized_intensities"], np.float64)
        prec = float(r["precursor_mz"])
        add = str(r["adduct"] or "")
        mode = str(r.get("ionization_mode") or "").lower()
        pol = 1 if (add.endswith("+") or mode.startswith("pos")) else -1
        m, i = top_peaks(mz, it, prec)
        if len(m) == 0:
            continue
        out.append({"mz": m.astype(np.float64), "it": i.astype(np.float64), "prec": prec, "pol": pol})
    return out


def score_parents(pool: Pool, qspec: list[dict], need_pids: np.ndarray, allowed: np.ndarray) -> dict:
    """Prefilter over the whole pool and exact modified cosine on (top PREFETCH prefilter parents) U need_pids.

    allowed: (n,) bool; excluded parents (Tier 3B) get no score and no rank. Returns per-pid arrays for the exact-scored
    set plus the global rank of every need_pid (hybrid rank inside the prefetch set, prefilter rank beyond it)."""
    from pipeline.formula_to_isomer.virtual_np_grounded import _modified_cosine_one
    pre = np.full(pool.n, -1.0, np.float32)
    for q in qspec:
        sel, FT, NT = pool.blocks[q["pol"]]
        F, N = binned(q["mz"], q["it"], np.array([0, len(q["mz"])]), np.array([q["prec"]]))
        sf = np.asarray((F @ FT).todense()).ravel() if F.nnz else np.zeros(len(sel), np.float32)
        sn = np.asarray((N @ NT).todense()).ravel() if N.nnz else np.zeros(len(sel), np.float32)
        s = 0.5 * (sf + sn)
        np.maximum.at(pre, pool.spec_pid[sel], s.astype(np.float32))
    pre[~allowed] = -1.0
    order = np.argsort(-pre, kind="stable")
    order = order[pre[order] > -1.0]
    top = order[:PREFETCH]
    exact = np.unique(np.concatenate([top, need_pids[allowed[need_pids]]])) if len(need_pids) else top
    modc = np.zeros(len(exact), np.float64)
    nmat = np.zeros(len(exact), np.int64)
    for j, pid in enumerate(exact.tolist()):
        best, bn = 0.0, 0
        for s in pool.spectra_of(pid).tolist():
            pol = int(pool.spec_pol[s])
            a, b = int(pool.spec_off[s]), int(pool.spec_off[s + 1])
            pm = pool.mz[a:b].astype(np.float64)
            pi = pool.it[a:b].astype(np.float64)
            pp = float(pool.spec_prec[s])
            for q in qspec:
                if q["pol"] != pol:
                    continue
                mc, n = _modified_cosine_one(q["mz"], q["it"], q["prec"], pm, pi, pp, q["prec"] - pp, 0.01,
                                             BELOW_PRECURSOR)
                if mc > best:
                    best, bn = float(mc), int(n)
        modc[j] = best
        nmat[j] = bn
    hyb = 0.5 * modc + 0.5 * np.maximum(pre[exact], 0.0)
    in_top = np.isin(exact, top)
    top_h = np.sort(hyb[in_top])[::-1]
    pre_rank = np.full(pool.n, pool.n + 1, np.int64)  # parents without a usable spectrum rank last
    pre_rank[order] = np.arange(1, len(order) + 1)
    glob = np.where(in_top, 1 + np.searchsorted(-top_h, -hyb, side="left"), pre_rank[exact])
    return {"pid": exact, "prefilter": pre[exact].astype(np.float64), "modcos": modc, "n_matched": nmat,
            "hybrid": hyb, "global_rank": glob.astype(np.int64), "in_prefetch": in_top}


if __name__ == "__main__":
    build_pool()


@dataclass
class ProvA:
    formula_key: int
    min_parent_rank: int
    parent_pids: set = field(default_factory=set)
    n_routes: int = 0
    best_modcos: float = 0.0
    best_n_matched: int = 0


def blocal_products(pool: Pool, qspec: list[dict], formula_keys, allowed: np.ndarray, n_parents: int = N_PARENTS,
                    max_products: int = A_MAX_PRODUCTS) -> tuple[dict[str, ProvA], dict]:
    """Products of the best `n_parents` producing A-parents. Returns (SMILES -> provenance, stats)."""
    from pipeline.formula import rules
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    routes: dict[int, list] = {}
    counts_of = {}
    for fk in formula_keys:
        cnt = rules.unpack_keys([int(fk)])[0].astype(np.int64)
        counts_of[int(fk)] = cnt
        for r in VNG.CURATED_REACTIONS:
            pfk = VNG.parent_formula_key(cnt, r.delta)
            if pfk is None:
                continue
            pids = pool.by_formula(pfk)
            for pid in pids[allowed[pids]].tolist():
                routes.setdefault(int(pid), []).append((int(fk), r))
    stats = {"a_candidate_parents": len(routes), "parents_tried": 0, "parents_producing": 0}
    if not routes or not qspec:
        return {}, stats
    cand = np.asarray(sorted(routes), np.int64)
    sc = score_parents(pool, qspec, cand, allowed)
    hyb = dict(zip(sc["pid"].tolist(), sc["hybrid"].tolist()))
    modc = dict(zip(sc["pid"].tolist(), sc["modcos"].tolist()))
    nmat = dict(zip(sc["pid"].tolist(), sc["n_matched"].tolist()))
    order = sorted(cand.tolist(), key=lambda p: (-hyb.get(p, -1.0), p))
    out: dict[str, ProvA] = {}
    rank = 0
    for pid in order:
        if rank >= n_parents:
            break
        stats["parents_tried"] += 1
        m = VNG._prepare_parent_mol(str(pool.smiles[pid]))
        if m is None:
            continue
        prods = []
        for fk, r in routes[pid]:
            for ps in VNG.apply_reaction_to_mol(m, r, counts_of[fk], max_products=max_products):
                prods.append((ps, fk))
        if not prods:
            continue
        rank += 1
        for ps, fk in prods:
            p = out.get(ps)
            if p is None:
                p = out[ps] = ProvA(formula_key=fk, min_parent_rank=rank)
            p.parent_pids.add(pid)
            p.n_routes += 1
            p.best_modcos = max(p.best_modcos, float(modc.get(pid, 0.0)))
            p.best_n_matched = max(p.best_n_matched, int(nmat.get(pid, 0)))
    stats["parents_producing"] = rank
    return out, stats
