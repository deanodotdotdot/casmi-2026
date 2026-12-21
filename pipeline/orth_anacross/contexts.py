"""Candidate contexts for F7-AnaCross scoring, shared by the S_sel / S_conf scorer (score_s_sel.py) and the production
scorer (prod_scorer.py), so both build relatives, slates, units and jobs with the same code.

A context is a candidate set (nodes = distinct stereo-free canonical SMILES, sorted), an exclusion set (names: keys
and ik14s that may never be a relative of any candidate of the set), a hidden-spectrum set (reference spectrum
positions no relative may use) and its query spectra. `Builder.add_context` searches each node's relatives
(retrieval.struct_topm: strict non-self, the exclusion removed from the allowed pool), resolves each relative's
representative visible spectrum, lays the nodes out in expander slates (slates.structure_slates_expander) and adds
one slate job per (query spectrum, slate). `Builder.stores` packs everything the model reads (train.Stores);
`potentials` turns the jobs' z values into each context's least-squares potential, averaged over its query spectra.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import retrieval as R
from pipeline.orth_anacross import slates as SL
from pipeline.orth_anacross.train import Stores


class Builder:
    """Accumulates the stores, the candidate rows, the units and the slate jobs of every context."""

    def __init__(self, rs: R.RefStructs, rsp: R.RefSpectra, ref_kidx: np.ndarray, allowed: np.ndarray,
                 node_chem: C.ChemTable, node_smiles: np.ndarray, n_proc: int) -> None:
        self.rs, self.rsp, self.ref_kidx, self.allowed = rs, rsp, ref_kidx, allowed
        self.nc, self.node_smiles, self.n_proc = node_chem, node_smiles, n_proc
        self.node_key = np.array([C.h64(s) if s else 0 for s in node_smiles], np.int64)
        self.node_bits = np.unpackbits(node_chem.fp["fp2"], axis=1).astype(bool)
        self.rel_of: dict[tuple, int] = {}
        self.rel_rows: list[tuple] = []  # (rs_row, ref_pos_pos, ref_pos_neg, nspec, e180)
        self.cand_rows: list[tuple[int, list[int]]] = []  # (node, [rel ids])
        self.search_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self.base_rows: dict[tuple, int] = {}
        self.units: dict[tuple[int, int], int] = {}
        self.jobs: list[list[int]] = []
        self.refs: list[tuple[int, int, int, int]] = []
        self.contexts: list[dict[str, Any]] = []
        self.rep_cache: dict[int, tuple[int, int, int, bool]] = {}
        self.search_seconds = 0.0

    # -- relatives

    def _search(self, nodes: Sequence[int], excl_names: frozenset) -> tuple[np.ndarray, np.ndarray]:
        key = (tuple(nodes), excl_names)
        if key not in self.search_cache:
            t = time.time()
            allowed = self.allowed.copy()
            allowed[self.rs.rows_of_names(excl_names)] = False
            nodes_a = np.asarray(nodes, np.int64)
            ids = np.array([self.rs.identity_codes(self.nc.ik14[n]) for n in nodes_a], np.int64).reshape(len(nodes_a), -1)
            mass = np.where(self.nc.ok[nodes_a], self.nc.mass[nodes_a], np.nan)
            rows, tt = R.struct_topm(self.rs, self.nc.fp["fp2"][nodes_a], mass, ids, allowed, m=C.N_STORE,
                                     threads=self.n_proc)
            self.search_cache[key] = (rows, tt)
            self.search_seconds += time.time() - t
        return self.search_cache[key]

    def _resolve(self, rs_row: int, hidden: np.ndarray | None) -> int:
        """Relative entry id of reference row rs_row under the hidden set; -1 when no visible usable spectrum."""
        k = int(self.ref_kidx[rs_row])
        if hidden is None:
            if k not in self.rep_cache:
                self.rep_cache[k] = (self.rsp.representative(k, 1), self.rsp.representative(k, -1),
                                     self.rsp.n_visible(k), self.rsp.e180_only(k))
            sp, sn, ns, e = self.rep_cache[k]
        else:
            sp, sn = self.rsp.representative(k, 1, hidden), self.rsp.representative(k, -1, hidden)
            ns, e = self.rsp.n_visible(k, hidden), self.rsp.e180_only(k, hidden)
        if sp < 0 and sn < 0:
            return -1
        t = (int(rs_row), int(sp), int(sn), int(ns), bool(e))
        if t not in self.rel_of:
            self.rel_of[t] = len(self.rel_rows)
            self.rel_rows.append(t)
        return self.rel_of[t]

    def cand_rows_for(self, nodes: Sequence[int], excl_names: frozenset, hidden: np.ndarray) -> list[int]:
        rows, _ = self._search(nodes, excl_names)
        hid_k = set(np.unique(self.rsp.spec_key[hidden]).tolist()) if len(hidden) else set()
        out = []
        for i, n in enumerate(nodes):
            rr = rows[i][rows[i] >= 0]
            affected = bool(hid_k) and any(int(self.ref_kidx[r]) in hid_k for r in rr)
            bkey = (int(n), excl_names)
            if not affected and bkey in self.base_rows:
                out.append(self.base_rows[bkey])
                continue
            rel = [e for e in (self._resolve(int(r), hidden if affected else None) for r in rr) if e >= 0]
            cid = len(self.cand_rows)
            self.cand_rows.append((int(n), rel))
            if not affected:
                self.base_rows[bkey] = cid
            out.append(cid)
        return out

    # -- contexts

    def add_context(self, kind: str, nodes: Sequence[int], excl_names: frozenset, hidden: np.ndarray,
                    queries: list[list[int]], meta: dict[str, Any], slates: list[np.ndarray] | None = None) -> int:
        nodes = sorted(set(int(n) for n in nodes), key=lambda n: (self.node_smiles[n], n))
        if slates is None:
            bits = self.node_bits[nodes].astype(np.float64)
            inter = bits @ bits.T
            cnt = bits.sum(1)
            T = np.where(cnt[:, None] + cnt[None, :] - inter > 0, inter / np.maximum(cnt[:, None] + cnt[None, :] - inter, 1), 1.0)
            slates, info = SL.structure_slates_expander(T)
        else:
            info = {"n_nodes": len(nodes), "reused": True}
        crow = self.cand_rows_for(nodes, excl_names, hidden)
        ci = len(self.contexts)
        for qi, specs in enumerate(queries):
            for si, s in enumerate(specs):
                for m, sl in enumerate(slates):
                    if len(nodes) < 2:
                        continue
                    us = []
                    for x in sl:
                        key = (int(s), crow[int(x)])
                        if key not in self.units:
                            self.units[key] = len(self.units)
                        us.append(self.units[key])
                    self.jobs.append(us)
                    self.refs.append((ci, qi, si, m))
        self.contexts.append({"kind": kind, "nodes": nodes, "slates": slates, "info": info, "queries": queries,
                              "cand_rows": crow, **meta})
        return ci

    # -- stores

    def stores(self, qspecs: list[dict[str, Any]], chem_cache: dict[int, Any] | None = None) -> tuple[Stores, dict[str, Any]]:
        """`chem_cache` {reference-structure row: chemistry record}: reused and filled (production scoring)."""
        rs_rows = sorted({t[0] for t in self.rel_rows})
        t = time.time()
        if chem_cache is None:
            rchem = C.ChemTable(C.parallel_chem(self.rs.smiles[rs_rows].astype(str).tolist(), processes=self.n_proc, include_smiles=False))
        else:
            todo = [r for r in rs_rows if r not in chem_cache]
            if todo:
                recs = C.parallel_chem(self.rs.smiles[todo].astype(str).tolist(), processes=self.n_proc, include_smiles=False)
                chem_cache.update(zip(todo, recs))
            rchem = C.ChemTable([chem_cache[r] for r in rs_rows])
        chem_s = time.time() - t
        rpos = {r: i for i, r in enumerate(rs_rows)}
        ref_positions = sorted({p for t_ in self.rel_rows for p in (t_[1], t_[2]) if p >= 0})
        ppos = {p: i for i, p in enumerate(ref_positions)}
        rspec = C.pack_spectra([self.rsp.record(p) for p in ref_positions]) if ref_positions else C.pack_spectra([])
        nr = len(self.rel_rows)
        ri = np.array([rpos[t_[0]] for t_ in self.rel_rows], np.int64) if nr else np.zeros(0, np.int64)
        keys = self.rs.keys[[t_[0] for t_ in self.rel_rows]].astype(str) if nr else np.zeros(0, str)
        iks = self.rs.ik14[[t_[0] for t_ in self.rel_rows]].astype(str) if nr else np.zeros(0, str)
        rel = {"mass": rchem.mass[ri], "elem": rchem.elem[ri],
               "idh": np.array([[C.h64(k[:14]), C.h64(i) if i else C.h64(k[:14])] for k, i in zip(keys, iks)], np.int64).reshape(nr, 2),
               "nspec": np.array([t_[3] for t_ in self.rel_rows], np.int32),
               "e180": np.array([t_[4] for t_ in self.rel_rows], bool),
               "sp_pos": np.array([ppos.get(t_[1], -1) for t_ in self.rel_rows], np.int32),
               "sp_neg": np.array([ppos.get(t_[2], -1) for t_ in self.rel_rows], np.int32)}
        nc = len(self.cand_rows)
        nodes = np.array([c[0] for c in self.cand_rows], np.int64)
        rel_idx = np.full((nc, C.N_STORE), -1, np.int32)
        for i, (_, rl) in enumerate(self.cand_rows):
            rel_idx[i, :len(rl)] = rl[:C.N_STORE]
        mi, si = np.nonzero(rel_idx >= 0)
        rel_T = np.zeros((nc, C.N_STORE, C.N_T), np.float16)
        if len(mi):
            rel_T[mi, si] = C.pair_tanimotos(self.nc, nodes[mi], rchem, ri[rel_idx[mi, si]]).astype(np.float16)
        cand = {"key": self.node_key[nodes], "mass": np.where(self.nc.ok[nodes], self.nc.mass[nodes], np.nan),
                "elem": self.nc.elem[nodes],
                "idh": np.array([[C.h64(self.nc.ik14[n]) if self.nc.ik14[n] else self.node_key[n]] * 2 for n in nodes], np.int64).reshape(nc, 2),
                "rel_idx": rel_idx, "rel_T": rel_T}
        q = C.pack_spectra(qspecs)
        info = {"n_relative_entries": nr, "n_relative_structures": len(rs_rows), "n_relative_spectra": len(ref_positions),
                "n_candidate_rows": nc, "relative_chemistry_seconds": round(chem_s, 1),
                "frac_candidate_rows_with_ge1_relative": float((rel_idx[:, 0] >= 0).mean()) if nc else None,
                "mean_relatives_per_candidate_row_capped8": float(np.minimum((rel_idx >= 0).sum(1), C.M_REL).mean()) if nc else None}
        return Stores(q, rspec, rel, cand), info

    def unit_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.units)
        uq = np.zeros(n, np.int64)
        uc = np.zeros(n, np.int64)
        for (s, c), u in self.units.items():
            uq[u], uc[u] = s, c
        K = max((len(j) for j in self.jobs), default=1)
        ju = np.full((len(self.jobs), K), -1, np.int64)
        for i, j in enumerate(self.jobs):
            ju[i, :len(j)] = j
        return uq, uc, ju


def potentials(
    B: Builder,
    z_out: np.ndarray,
    ctx_ids: Sequence[int],
    *,
    spec_weights: Sequence[float] | None = None,
    pool_mode: str = "linear",
    lse_tau: float = 1.0,
) -> dict[int, np.ndarray]:
    """{context: [n_queries, n_nodes] pooled over each query's spectra of the LS potential} (nan: query without
    spectra; 0: a context with one node). Default (`pool_mode="linear"`, `spec_weights=None`) is bit-exact uniform mean."""
    want = set(ctx_ids)
    zs: dict[tuple[int, int, int], dict[int, np.ndarray]] = {}
    for j, (ci, qi, si, m) in enumerate(B.refs):
        if ci in want:
            k = len(B.contexts[ci]["slates"][m])
            zs.setdefault((ci, qi, si), {})[m] = z_out[j, :k].astype(np.float64)
    w_all = None if spec_weights is None else np.asarray(spec_weights, dtype=np.float64)
    use_lse = str(pool_mode or "linear") == "lse"
    if use_lse:
        from pipeline.isomer_rank.contrastive import weighted_lse
    out = {}
    for ci in ctx_ids:
        c = B.contexts[ci]
        n = len(c["nodes"])
        res = np.full((len(c["queries"]), n), np.nan)
        for qi, specs in enumerate(c["queries"]):
            if not specs:
                continue
            if n < 2:
                res[qi] = 0.0
                continue
            phis = [SL.ls_potential(n, c["slates"], [zs[(ci, qi, si)][m] for m in range(len(c["slates"]))])
                    for si in range(len(specs))]
            if not use_lse and w_all is None:
                res[qi] = np.mean(phis, 0)
            else:
                mat = np.stack(phis, axis=0)
                w_q = np.ones(len(specs), dtype=np.float64) if w_all is None else np.array([float(w_all[int(s)]) for s in specs], dtype=np.float64)
                if use_lse:
                    # Skip degenerate non-finite/zero-std scans only when at least one informative scan exists;
                    # if all scans are identically zero (P3 blind check), weighted_lse returns exact 0.0.
                    is_ok = np.array([bool(np.all(np.isfinite(p)) and float(np.std(p)) > 1e-8) for p in phis], dtype=bool)
                    if is_ok.any():
                        res[qi] = weighted_lse(mat[is_ok], w_q[is_ok], float(lse_tau))
                    else:
                        res[qi] = weighted_lse(mat, w_q, float(lse_tau))
                else:
                    w_pos = np.maximum(w_q, 0.0)
                    den = float(w_pos.sum())
                    res[qi] = (w_pos[:, None] * mat).sum(axis=0) / den if den > 0.0 else np.mean(phis, 0)
        out[ci] = res
    return out
