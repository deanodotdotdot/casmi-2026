#!/usr/bin/env python3
"""Fast, mathematically bit-exact bundle packer for Wave 18 Class 2A Exp 3 (`w18-c2a-anacross-simrel`).

Optimizations (both 100% mathematically bit-exact, verified in `verify_parity.py`):
  1. Cached Global Top-32 `struct_topm` per pool (`base`, `ext`, `coco`) across all unique shortlisted nodes,
     with exact `struct_topm(m=16)` fallback whenever filtering `excl` leaves `< 16` hits on a saturated node.
  2. Exact context-level delta packing: every formula-group context is independent in `F7-AnaCross`, so derived
     arms (`arm_a1_extlib`, `arm_a2_bf_missing`, `arm_a2_bf_t060`, `arm_a2_union_top8`) only pack contexts whose
     resolved top-8 relative tuples differ from their parent arm, reusing parent potentials bit-identically on
     unchanged contexts. Pass `--no-delta` for full non-delta parity verification.

Also packs compact `S_sel` P1 (compat-null donor) + P2 (twin-swap) bundles and exports Arm B (`G2-ResTransfer`)
relative-link tables + `relatives_to_sim.parquet` + `cand_enveda_tims_to_sim.parquet`.

Strict locks:
  - is_dev04 == True (folds 0-4) and DEV_DATASETS only; S_sel read-time filtered (ZERO S_conf, ZERO external_check).
  - ZERO CASMI, ZERO sealed_1_3, ZERO external_check reads (enforced via retrieval.Manifest).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import retrieval as R
from pipeline.orth_anacross import scoring as SC
from pipeline.orth_anacross import slates as SL
from pipeline.orth_anacross.contexts import Builder
from pipeline.orth_anacross.train import Stores
from pipeline.paths import INPUTS, OUT
from pipeline.results.w18_c2a_anacross_simrel import common_w18 as W

DEFAULT_OUT = OUT / "w18_c2a_anacross_simrel" / "bundles"
ARM_B_DIR = OUT / "w18_c2a_anacross_simrel" / "arm_b"
GLOBAL_TOPM = 32

FULL_ARMS = ("base_full_all", "arm_a1_extlib", "arm_a2_bf_missing", "arm_a2_bf_t060", "arm_a2_union_top8")
PARENT_OF = {
    "base_full_all": None,
    "arm_a1_extlib": "base_full_all",
    "arm_a2_bf_missing": "arm_a1_extlib",
    "arm_a2_bf_t060": "arm_a1_extlib",
    "arm_a2_union_top8": "arm_a2_bf_t060",
}


def compute_recon_digest(meta_df: pd.DataFrame, layout_json_str: str) -> str:
    """Deterministic SHA-256 binding both sidecar files (meta parquet columns + layout JSON)."""
    h = hashlib.sha256()
    h.update(b"w18_anacross_recon/v1")
    cols = (
        "dataset", "molecule_id", "key", "orig_row", "formula_key", "is_answer",
        "source_bundle", "ctx_id", "node_pos", "cand_row", "parent_ctx_id", "parent_node_pos",
    )
    for c in cols:
        if c not in meta_df.columns:
            continue
        vals = meta_df[c].astype(str).tolist()
        h.update(f"|col:{c}:{len(vals)}|".encode())
        h.update("\x1f".join(vals).encode())
    h.update(b"|layout|")
    h.update(layout_json_str.encode("utf-8"))
    return h.hexdigest()


def compute_p1p2_recon_digest(layout_json_str: str) -> str:
    h = hashlib.sha256()
    h.update(b"w18_p1p2_recon/v1|")
    h.update(layout_json_str.encode("utf-8"))
    return h.hexdigest()


class GlobalTopMSearcher:
    """Global top-32 cache + exact per-molecule fallback for `R.struct_topm(..., m=C.N_STORE)`."""

    def __init__(
        self,
        name: str,
        rs: R.RefStructs,
        allowed: np.ndarray,
        nc: C.ChemTable,
        node_sig_sha: str,
        cache_path: Path | None,
        n_proc: int,
    ) -> None:
        self.name = name
        self.rs = rs
        self.allowed = allowed
        self.nc = nc
        self.n_proc = n_proc
        self.n_fallback_calls = 0
        self.n_fallback_nodes = 0
        self.n_cache_hits = 0

        loaded = False
        if cache_path is not None and cache_path.is_file():
            try:
                with open(cache_path, "rb") as fh:
                    z = np.load(fh, allow_pickle=False)
                if (
                    str(z["node_sig_sha"][0]) == node_sig_sha
                    and int(z["n_rs"][0]) == len(rs)
                    and int(z["n_allowed"][0]) == int(allowed.sum())
                    and int(z["m"][0]) == GLOBAL_TOPM
                ):
                    self.top_rows = z["rows"]
                    self.top_t = z["t"]
                    loaded = True
                    W.log(f"[top32:{name}] Loaded cached global top-{GLOBAL_TOPM} ({len(self.top_rows):,} nodes) from {cache_path.name}")
            except Exception:
                pass

        if not loaded:
            t0 = time.time()
            n = len(nc)
            ids = np.array([rs.identity_codes(nc.ik14[i]) for i in range(n)], np.int64).reshape(n, -1)
            mass = np.where(nc.ok, nc.mass, np.nan)
            W.log(f"[top32:{name}] Computing global top-{GLOBAL_TOPM} for {n:,} nodes vs {int(allowed.sum()):,} allowed refs (n_proc={n_proc})...")
            rows, tt = R.struct_topm(rs, nc.fp["fp2"], mass, ids, allowed, m=GLOBAL_TOPM, threads=n_proc)
            self.top_rows = rows.astype(np.int32)
            self.top_t = tt.astype(np.float32)
            W.log(f"[top32:{name}] Computed in {time.time() - t0:.1f}s")
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp.npz")
                np.savez(
                    tmp,
                    rows=self.top_rows,
                    t=self.top_t,
                    node_sig_sha=np.array([node_sig_sha]),
                    n_rs=np.array([len(rs)], np.int64),
                    n_allowed=np.array([int(allowed.sum())], np.int64),
                    m=np.array([GLOBAL_TOPM], np.int64),
                )
                os.replace(tmp, cache_path)

    def search_nodes(self, nodes: Sequence[int], excl_names: frozenset[str]) -> tuple[np.ndarray, np.ndarray]:
        """Exact `R.struct_topm(..., m=C.N_STORE)` under `excl_names` using global top-32 + exact fallback."""
        nodes_a = np.asarray(nodes, np.int64)
        k = len(nodes_a)
        m = C.N_STORE
        out_r = np.full((k, m), -1, np.int64)
        out_t = np.zeros((k, m), np.float64)
        if k == 0:
            return out_r, out_t

        id_space = self.rs.id_space
        excl_codes = {id_space[str(nm)] for nm in excl_names if nm and str(nm) in id_space}
        key_code = self.rs.key_code
        ik_code = self.rs.ik_code

        fallback_idx: list[int] = []
        for i, n in enumerate(nodes_a):
            gr = self.top_rows[n]
            gt = self.top_t[n]
            kept = 0
            for j in range(GLOBAL_TOPM):
                r = int(gr[j])
                if r < 0:
                    break
                if excl_codes and (int(key_code[r]) in excl_codes or int(ik_code[r]) in excl_codes):
                    continue
                out_r[i, kept] = r
                out_t[i, kept] = float(gt[j])
                kept += 1
                if kept >= m:
                    break
            if kept < m and int(gr[GLOBAL_TOPM - 1]) >= 0:
                fallback_idx.append(i)
            else:
                self.n_cache_hits += 1

        if fallback_idx:
            self.n_fallback_calls += 1
            self.n_fallback_nodes += len(fallback_idx)
            fb_nodes = nodes_a[fallback_idx]
            al = self.allowed.copy()
            al[self.rs.rows_of_names(excl_names)] = False
            ids = np.array([self.rs.identity_codes(self.nc.ik14[n]) for n in fb_nodes], np.int64).reshape(len(fb_nodes), -1)
            mass = np.where(self.nc.ok[fb_nodes], self.nc.mass[fb_nodes], np.nan)
            fb_r, fb_t = R.struct_topm(self.rs, self.nc.fp["fp2"][fb_nodes], mass, ids, al, m=m, threads=self.n_proc)
            for idx_loc, i in enumerate(fallback_idx):
                out_r[i] = fb_r[idx_loc]
                out_t[i] = fb_t[idx_loc]
        return out_r, out_t


class FastArmBuilder:
    """Unified builder supporting base, Arm A1 (`extlib`), and all Arm A2 COCONUT policies using
    `GlobalTopMSearcher` (100% bit-exact to naive `Builder` / `HybridRealCoconutBuilder`)."""

    def __init__(
        self,
        arm_name: str,
        rs_real: R.RefStructs,
        rsp_real: R.RefSpectra | W.ExpandedRefSpectra,
        ref_kidx_real: np.ndarray,
        searcher_real: GlobalTopMSearcher,
        coco: W.CoconutGlacierPool | None,
        searcher_coco: GlobalTopMSearcher | None,
        nc: C.ChemTable,
        node_smiles: np.ndarray,
        n_proc: int,
        *,
        coco_policy: str | None = None,
        coco_is_e180: bool = False,
        coco_nspec: int = 2,
    ) -> None:
        self.arm_name = arm_name
        self.rs = rs_real
        self.rsp = rsp_real
        self.ref_kidx = ref_kidx_real
        self.searcher_real = searcher_real
        self.coco = coco
        self.searcher_coco = searcher_coco
        self.nc = nc
        self.node_smiles = node_smiles
        self.n_proc = n_proc
        self.coco_policy = coco_policy
        self.coco_is_e180 = bool(coco_is_e180)
        self.coco_nspec = int(coco_nspec)

        self.node_key = np.array([C.h64(s) if s else 0 for s in node_smiles], np.int64)
        self.node_bits = np.unpackbits(nc.fp["fp2"], axis=1).astype(bool)

        self.rel_of: dict[tuple, int] = {}
        self.rel_rows: list[tuple] = []  # (is_coco, rs_row, sp_pos, sp_neg, nspec, is_e180)
        self.cand_rows: list[tuple[int, list[int]]] = []
        self.base_rows: dict[tuple, int] = {}
        self.units: dict[tuple[int, int], int] = {}
        self.jobs: list[list[int]] = []
        self.refs: list[tuple[int, int, int, int]] = []
        self.contexts: list[dict[str, Any]] = []
        self.rep_cache: dict[int, tuple[int, int, int, bool]] = {}

    def _resolve_real_tuple(self, rs_row: int, hidden: np.ndarray | None) -> tuple | None:
        k = int(self.ref_kidx[rs_row])
        if hidden is None:
            if k not in self.rep_cache:
                self.rep_cache[k] = (
                    self.rsp.representative(k, 1),
                    self.rsp.representative(k, -1),
                    self.rsp.n_visible(k),
                    self.rsp.e180_only(k),
                )
            sp, sn, ns, e = self.rep_cache[k]
        else:
            sp = self.rsp.representative(k, 1, hidden)
            sn = self.rsp.representative(k, -1, hidden)
            ns = self.rsp.n_visible(k, hidden)
            e = self.rsp.e180_only(k, hidden)
        if sp < 0 and sn < 0:
            return None
        return (False, int(rs_row), int(sp), int(sn), int(ns), bool(e))

    def _resolve_coco_tuple(self, coco_row: int) -> tuple | None:
        assert self.coco is not None
        hp = 1 if self.coco.pos_row[coco_row] >= 0 else -1
        hn = 1 if self.coco.neg_row[coco_row] >= 0 else -1
        if hp < 0 and hn < 0:
            return None
        return (True, int(coco_row), hp, hn, self.coco_nspec, self.coco_is_e180)

    def resolve_node_rel_tuples(
        self,
        nodes: Sequence[int],
        excl_names: frozenset[str],
        hidden: np.ndarray,
    ) -> list[list[tuple]]:
        """Compute exact resolved relative tuples per node (first M_REL=8 used by model, up to N_STORE stored)."""
        rows_r, tt_r = self.searcher_real.search_nodes(nodes, excl_names)
        if self.coco_policy is not None and self.searcher_coco is not None:
            rows_c, tt_c = self.searcher_coco.search_nodes(nodes, excl_names)
        else:
            rows_c, tt_c = None, None

        hid_k = set(np.unique(self.rsp.spec_key[hidden]).tolist()) if len(hidden) else set()
        out_tuples: list[list[tuple]] = []

        for i in range(len(nodes)):
            valid_r = rows_r[i] >= 0
            rr = rows_r[i][valid_r]
            tr = tt_r[i][valid_r]
            affected = bool(hid_k) and any(int(self.ref_kidx[int(r)]) in hid_k for r in rr)
            h_use = hidden if affected else None

            real_pairs: list[tuple[float, tuple]] = []
            for r_val, t_val in zip(rr, tr):
                tup = self._resolve_real_tuple(int(r_val), h_use)
                if tup is not None:
                    real_pairs.append((float(t_val), tup))

            if self.coco_policy is None:
                # Base or Arm A1: store up to N_STORE real relatives in Tanimoto order (first M_REL=8 used by model)
                out_tuples.append([tup for _, tup in real_pairs[: C.N_STORE]])
                continue

            assert rows_c is not None and tt_c is not None
            valid_c = rows_c[i] >= 0
            rc = rows_c[i][valid_c]
            tc = tt_c[i][valid_c]
            coco_pairs: list[tuple[float, tuple]] = []
            for c_val, t_val in zip(rc, tc):
                tup = self._resolve_coco_tuple(int(c_val))
                if tup is not None:
                    coco_pairs.append((float(t_val), tup))

            n_real = len(real_pairs)
            max_t_real = real_pairs[0][0] if n_real else 0.0
            if self.coco_policy == "backfill_only_missing":
                chosen = [tup for _, tup in (coco_pairs[: C.M_REL] if n_real == 0 else real_pairs[: C.M_REL])]
            elif self.coco_policy == "backfill_below_t060":
                if max_t_real >= 0.60:
                    chosen = [tup for _, tup in real_pairs[: C.M_REL]]
                    if len(chosen) < C.M_REL:
                        chosen += [tup for _, tup in coco_pairs[: C.M_REL - len(chosen)]]
                else:
                    merged = [(t, 0, idx, tup) for idx, (t, tup) in enumerate(real_pairs)] + [
                        (t, 1, idx, tup) for idx, (t, tup) in enumerate(coco_pairs)
                    ]
                    merged.sort(key=lambda x: (-x[0], x[1], x[2]))
                    chosen = [x[3] for x in merged[: C.M_REL]]
            elif self.coco_policy == "union_top8":
                merged = [(t, 0, idx, tup) for idx, (t, tup) in enumerate(real_pairs)] + [
                    (t, 1, idx, tup) for idx, (t, tup) in enumerate(coco_pairs)
                ]
                merged.sort(key=lambda x: (-x[0], x[1], x[2]))
                chosen = [x[3] for x in merged[: C.M_REL]]
            else:
                raise ValueError(f"Unknown coco_policy {self.coco_policy!r}")
            out_tuples.append(chosen)
        return out_tuples

    def context_signature(self, node_rel_tuples: list[list[tuple]]) -> tuple:
        """Exact top-M_REL signature determining model outputs for a context (since candidate_relatives uses first M_REL=8)."""
        return tuple(tuple(tlist[: C.M_REL]) for tlist in node_rel_tuples)

    def add_context_from_tuples(
        self,
        kind: str,
        nodes: list[int],
        node_rel_tuples: list[list[tuple]],
        queries: list[list[int]],
        meta: dict[str, Any],
        slates: list[np.ndarray],
    ) -> int:
        crow: list[int] = []
        for n, tlist in zip(nodes, node_rel_tuples):
            rids = []
            for t in tlist:
                if t not in self.rel_of:
                    self.rel_of[t] = len(self.rel_rows)
                    self.rel_rows.append(t)
                rids.append(self.rel_of[t])
            bkey = (int(n), tuple(rids))
            if bkey in self.base_rows:
                crow.append(self.base_rows[bkey])
            else:
                cid = len(self.cand_rows)
                self.cand_rows.append((int(n), rids))
                self.base_rows[bkey] = cid
                crow.append(cid)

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
        self.contexts.append({
            "kind": kind,
            "nodes": nodes,
            "slates": slates,
            "queries": queries,
            "cand_rows": crow,
            **meta,
        })
        return ci

    def compute_slates(self, nodes: list[int]) -> list[np.ndarray]:
        bits = self.node_bits[nodes].astype(np.float64)
        inter = bits @ bits.T
        cnt = bits.sum(1)
        T = np.where(cnt[:, None] + cnt[None, :] - inter > 0, inter / np.maximum(cnt[:, None] + cnt[None, :] - inter, 1), 1.0)
        slates, _ = SL.structure_slates_expander(T)
        return slates

    def build_stores(
        self,
        qspecs: list[dict[str, Any]],
        chem_cache: dict[tuple[bool, int], Any],
    ) -> tuple[Stores, dict[str, Any], np.ndarray]:
        t0 = time.time()
        uniq_structs = sorted({(bool(t[0]), int(t[1])) for t in self.rel_rows})
        todo_real = [r for is_c, r in uniq_structs if (not is_c) and ((False, r) not in chem_cache)]
        todo_coco = [r for is_c, r in uniq_structs if is_c and ((True, r) not in chem_cache)]
        if todo_real:
            recs = C.parallel_chem(self.rs.smiles[todo_real].astype(str).tolist(), processes=self.n_proc, include_smiles=False)
            for r, rec in zip(todo_real, recs):
                chem_cache[(False, r)] = rec
        if todo_coco:
            assert self.coco is not None
            recs = C.parallel_chem(
                self.coco.rs.smiles[todo_coco].astype(str).tolist(), processes=self.n_proc, include_smiles=False
            )
            for r, rec in zip(todo_coco, recs):
                chem_cache[(True, r)] = rec
        rchem = C.ChemTable([chem_cache[k] for k in uniq_structs])
        chem_s = time.time() - t0
        spos = {k: i for i, k in enumerate(uniq_structs)}

        real_positions = sorted({p for t_ in self.rel_rows if not t_[0] for p in (t_[2], t_[3]) if p >= 0})
        coco_rows_needed = sorted({int(t_[1]) for t_ in self.rel_rows if t_[0]})
        coco_recs = self.coco.load_spectra_records(coco_rows_needed, top_k=C.MAX_R_PEAKS) if (self.coco and coco_rows_needed) else {}

        spec_list: list[dict[str, Any]] = []
        real_ppos: dict[int, int] = {}
        for p in real_positions:
            real_ppos[p] = len(spec_list)
            spec_list.append(self.rsp.record(p))
        coco_ppos: dict[tuple[int, int], int] = {}
        for cr in coco_rows_needed:
            for sg in (1, -1):
                rec = coco_recs.get((cr, sg))
                if rec is not None:
                    coco_ppos[(cr, sg)] = len(spec_list)
                    spec_list.append(rec)
        rspec = C.pack_spectra(spec_list) if spec_list else C.pack_spectra([])

        nr = len(self.rel_rows)
        ri = np.array([spos[(bool(t_[0]), int(t_[1]))] for t_ in self.rel_rows], np.int64) if nr else np.zeros(0, np.int64)
        keys = np.array(
            [str(self.coco.rs.keys[t_[1]] if t_[0] else self.rs.keys[t_[1]]) for t_ in self.rel_rows], dtype=object
        ) if nr else np.zeros(0, dtype=object)
        iks = np.array(
            [str(self.coco.rs.ik14[t_[1]] if t_[0] else self.rs.ik14[t_[1]]) for t_ in self.rel_rows], dtype=object
        ) if nr else np.zeros(0, dtype=object)
        sp_pos = np.array(
            [coco_ppos.get((int(t_[1]), 1), -1) if t_[0] else real_ppos.get(int(t_[2]), -1) for t_ in self.rel_rows],
            np.int32,
        ) if nr else np.zeros(0, np.int32)
        sp_neg = np.array(
            [coco_ppos.get((int(t_[1]), -1), -1) if t_[0] else real_ppos.get(int(t_[3]), -1) for t_ in self.rel_rows],
            np.int32,
        ) if nr else np.zeros(0, np.int32)
        is_coco_arr = np.array([bool(t_[0]) for t_ in self.rel_rows], bool) if nr else np.zeros(0, bool)

        rel = {
            "mass": rchem.mass[ri],
            "elem": rchem.elem[ri],
            "idh": np.array(
                [[C.h64(k[:14]), C.h64(i) if i else C.h64(k[:14])] for k, i in zip(keys, iks)], np.int64
            ).reshape(nr, 2),
            "nspec": np.array([t_[4] for t_ in self.rel_rows], np.int32),
            "e180": np.array([t_[5] for t_ in self.rel_rows], bool),
            "sp_pos": sp_pos,
            "sp_neg": sp_neg,
        }
        nc_rows = len(self.cand_rows)
        nodes_arr = np.array([c[0] for c in self.cand_rows], np.int64) if nc_rows else np.zeros(0, np.int64)
        rel_idx = np.full((nc_rows, C.N_STORE), -1, np.int32)
        for i, (_, rl) in enumerate(self.cand_rows):
            rel_idx[i, : len(rl)] = rl[: C.N_STORE]
        mi, si = np.nonzero(rel_idx >= 0)
        rel_T = np.zeros((nc_rows, C.N_STORE, C.N_T), np.float16)
        if len(mi):
            rel_T[mi, si] = C.pair_tanimotos(self.nc, nodes_arr[mi], rchem, ri[rel_idx[mi, si]]).astype(np.float16)
        cand = {
            "key": self.node_key[nodes_arr],
            "mass": np.where(self.nc.ok[nodes_arr], self.nc.mass[nodes_arr], np.nan),
            "elem": self.nc.elem[nodes_arr],
            "idh": np.array(
                [[C.h64(self.nc.ik14[n]) if self.nc.ik14[n] else self.node_key[n]] * 2 for n in nodes_arr], np.int64
            ).reshape(nc_rows, 2),
            "rel_idx": rel_idx,
            "rel_T": rel_T,
        }
        q = C.pack_spectra(qspecs)
        info = {
            "n_relative_entries": nr,
            "n_relative_entries_coco": int(is_coco_arr.sum()),
            "n_relative_entries_real": int((~is_coco_arr).sum()),
            "n_relative_structures": len(uniq_structs),
            "n_relative_spectra": len(spec_list),
            "n_candidate_rows": nc_rows,
            "relative_chemistry_seconds": round(chem_s, 1),
        }
        return Stores(q, rspec, rel, cand), info, is_coco_arr

    def unit_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.units)
        uq = np.zeros(n, np.int64)
        uc = np.zeros(n, np.int64)
        for (s, c), u in self.units.items():
            uq[u], uc[u] = s, c
        K = max((len(j) for j in self.jobs), default=1)
        ju = np.full((len(self.jobs), K), -1, np.int64)
        for i, j in enumerate(self.jobs):
            ju[i, : len(j)] = j
        return uq, uc, ju


def save_arm_bundle(
    name: str,
    B: FastArmBuilder,
    qspecs: list[dict[str, Any]],
    row_meta: list[dict[str, Any]],
    out_dir: Path,
    chem_cache: dict[tuple[bool, int], Any],
    *,
    is_p1p2: bool = False,
    parent_bundle: str | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    st, sinfo, is_coco_arr = B.build_stores(qspecs, chem_cache)
    uq, uc, ju = B.unit_arrays()
    n_jobs = int(len(ju))

    # Attach retrieval quality stats to row_meta (only for full-shortlist bundles)
    if not is_p1p2:
        rel_idx = st.cand["rel_idx"][:, : C.M_REL]
        rel_t2 = st.cand["rel_T"][:, : C.M_REL, 1].astype(np.float32) if len(rel_idx) else np.zeros((0, C.M_REL), np.float32)
        valid_rel = rel_idx >= 0
        is_coco_mat = np.where(valid_rel, is_coco_arr[np.maximum(rel_idx, 0)], False) if len(is_coco_arr) else np.zeros_like(valid_rel)
        n_rel_tot = valid_rel.sum(axis=1).astype(np.int16)
        n_rel_coco = is_coco_mat.sum(axis=1).astype(np.int16)
        max_t_all = np.where(valid_rel, rel_t2, 0.0).max(axis=1).astype(np.float32) if len(rel_idx) else np.zeros(0, np.float32)
        for rec in row_meta:
            cid = rec["cand_row"]
            if cid >= 0:
                rec["n_rel_total"] = int(n_rel_tot[cid])
                rec["n_rel_coco"] = int(n_rel_coco[cid])
                rec["max_rel_tanimoto"] = float(max_t_all[cid])
            else:
                rec["n_rel_total"] = -1
                rec["n_rel_coco"] = -1
                rec["max_rel_tanimoto"] = -1.0

    ctx_layout = {
        "parent_bundle": parent_bundle,
        "refs": np.asarray(B.refs, np.int64).tolist(),
        "contexts": [
            {
                "ci": ci,
                "kind": cx["kind"],
                "nodes": [int(x) for x in cx["nodes"]],
                "slates": [[int(x) for x in sl] for sl in cx["slates"]],
                "n_queries": len(cx["queries"]),
                "n_specs_per_q": [len(qs) for qs in cx["queries"]],
                "meta": {k: cx[k] for k in ("ds", "mid", "fk", "g", "donor", "dataset", "cand_keys", "cand_node", "query_mols") if k in cx},
            }
            for ci, cx in enumerate(B.contexts)
        ],
    }
    layout_json_str = json.dumps(ctx_layout, sort_keys=True, separators=(",", ":"))
    if is_p1p2:
        recon_digest = compute_p1p2_recon_digest(layout_json_str)
        meta_path = None
        n_rows = 0
    else:
        meta_df = pd.DataFrame(row_meta)
        recon_digest = compute_recon_digest(meta_df, layout_json_str)
        meta_path = out_dir / f"{name}_meta.parquet"
        meta_df.to_parquet(meta_path, index=False)
        n_rows = int(len(meta_df))

    digest = SC.bundle_digest(name, n_jobs, uq, uc, ju, st, recon_digest=recon_digest)
    extra = {
        "population": np.array([name]),
        "n_real_jobs": np.array([n_jobs], np.int64),
        "bundle_digest": np.array([digest]),
        "recon_digest": np.array([recon_digest]),
    }
    bundle_path = out_dir / f"{name}.npz"
    SC.save_bundle(bundle_path, st, uq, uc, ju, extra=extra)
    layout_path = out_dir / f"{name}_layout.json"
    layout_path.write_text(layout_json_str)

    info = {
        "name": name,
        "parent_bundle": parent_bundle,
        "bundle_path": str(bundle_path),
        "bundle_bytes": int(bundle_path.stat().st_size),
        "bundle_digest": digest,
        "recon_digest": recon_digest,
        "meta_path": str(meta_path) if meta_path else None,
        "layout_path": str(layout_path),
        "n_rows": n_rows,
        "n_contexts_packed": int(len(B.contexts)),
        "n_units": int(len(uq)),
        "n_jobs": n_jobs,
        **sinfo,
        "pack_seconds": round(time.time() - t0, 1),
    }
    W.log(
        f"Saved {name:22s}: {info['n_contexts_packed']:6,} ctx, {info['n_units']:7,} units, "
        f"{info['n_jobs']:6,} jobs, {info['bundle_bytes']/1e6:6.1f} MB "
        f"(coco_rel={info['n_relative_entries_coco']:,}, real_rel={info['n_relative_entries_real']:,}, {info['pack_seconds']}s)"
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arm-b-dir", type=Path, default=ARM_B_DIR)
    ap.add_argument("--arms", nargs="+", default=list(FULL_ARMS), choices=FULL_ARMS)
    ap.add_argument("--coco-is-e180", action="store_true", help="Set rel_is_e180=True for COCONUT GLACIER v2 relatives")
    ap.add_argument("--no-delta", action="store_true", help="Pack all contexts in every arm (for parity testing)")
    ap.add_argument("--skip-p1p2", action="store_true", help="Skip packing S_sel P1/P2 bundles")
    ap.add_argument("--skip-arm-b-export", action="store_true", help="Skip exporting Arm B relative tables")
    ap.add_argument("--max-molecules", type=int, default=None, help="Limit molecules (0-CU parity test)")
    ap.add_argument("--n-proc", type=int, default=4)
    args = ap.parse_args()

    n_proc = max(1, min(6, int(args.n_proc)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.arm_b_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    man = W.make_manifest()
    W.log("Loading pools (base, Arm A1 real+extlib, Arm A2 COCONUT-839k GLACIER v2)...")
    pools = W.load_real_and_extlib_pools(man, n_proc=n_proc)
    coco = W.CoconutGlacierPool.load(man, pools["rs_ext"], n_proc=n_proc)

    W.log("Loading read-time filtered dev04_cube molecules and shortlist...")
    mols, cands = W.load_dev04_molecules_and_shortlist(man, max_molecules=args.max_molecules)
    mols_by_ds: dict[str, set[str]] = {}
    for ds, mid in zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)):
        mols_by_ds.setdefault(ds, set()).add(mid)

    # Also load S_sel universe (read-time filtered, ZERO S_conf, ZERO external_check!)
    U_sel = None
    if not args.skip_p1p2 and args.max_molecules is None:
        U_sel = OS.load_dev04_universe(population="sel", exclude_inspected=True)
        assert U_sel.population == "sel" and U_sel.provenance["n_external_check_rows_loaded"] == 0
        for ds, mid in zip(U_sel.mol_dataset, U_sel.molecules["molecule_id"].astype(str)):
            mols_by_ds.setdefault(str(ds), set()).add(str(mid))
        W.log(f"Loaded S_sel universe: {U_sel.n_molecules:,} molecules, {len(U_sel.rows):,} same-formula rows")

    hides_pos, hides_keys = W.load_hides_dev04(man, pools["ref"], mols_by_ds, mode="noref")
    qspecs_map = W.load_query_spectra_dev04(man, mols_by_ds)

    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[tuple[str, str], list[int]] = {}
    for k in sorted(qspecs_map):
        spec_ids[k] = list(range(len(qspecs), len(qspecs) + len(qspecs_map[k])))
        qspecs += qspecs_map[k]

    # Collect all unique SMILES across dev04 shortlist (+ S_sel rows + stereo-stripped S_sel rows)
    uniq_smi_set = set(cands["smiles"].dropna().astype(str))
    if U_sel is not None:
        uniq_smi_set |= set(U_sel.rows["smiles"].dropna().astype(str))
    uniq_smi = sorted(uniq_smi_set)
    W.log(f"Computing stereo-free chemistry for {len(uniq_smi):,} unique SMILES (n_proc={n_proc})...")
    recs = C.parallel_chem(uniq_smi, processes=n_proc, include_smiles=True)
    smi_to_rec = {s: r for s, r in zip(uniq_smi, recs) if r is not None}
    rec_of: dict[str, dict] = {}
    for r in smi_to_rec.values():
        rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])
    node_sig_sha = hashlib.sha256("\n".join(node_smiles.tolist()).encode("utf-8")).hexdigest()

    cands["node"] = np.array(
        [node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in cands["smiles"].astype(str)],
        np.int64,
    )

    # Build/load global top-32 caches (only cache for full dev04 runs, not tiny max_molecules runs)
    use_cache = args.max_molecules is None
    s_base = GlobalTopMSearcher(
        "base", pools["rs_base"], pools["allowed_base"], nc, node_sig_sha,
        W.CACHE_DIR / "global_top32_base.npz" if use_cache else None, n_proc,
    )
    s_ext = GlobalTopMSearcher(
        "ext", pools["rs_ext"], pools["allowed_ext"], nc, node_sig_sha,
        W.CACHE_DIR / "global_top32_ext.npz" if use_cache else None, n_proc,
    )
    s_coco = GlobalTopMSearcher(
        "coco", coco.rs, coco.allowed, nc, node_sig_sha,
        W.CACHE_DIR / "global_top32_coco.npz" if use_cache else None, n_proc,
    )

    # Instantiate builders for each requested arm
    builders: dict[str, FastArmBuilder] = {}
    for arm in args.arms:
        if arm == "base_full_all":
            builders[arm] = FastArmBuilder(
                arm, pools["rs_base"], pools["rsp_base"], pools["ref_kidx_base"], s_base,
                None, None, nc, node_smiles, n_proc, coco_policy=None,
            )
        elif arm == "arm_a1_extlib":
            builders[arm] = FastArmBuilder(
                arm, pools["rs_ext"], pools["rsp_ext"], pools["ref_kidx_ext"], s_ext,
                None, None, nc, node_smiles, n_proc, coco_policy=None,
            )
        else:
            pol_map = {
                "arm_a2_bf_missing": "backfill_only_missing",
                "arm_a2_bf_t060": "backfill_below_t060",
                "arm_a2_union_top8": "union_top8",
            }
            builders[arm] = FastArmBuilder(
                arm, pools["rs_ext"], pools["rsp_ext"], pools["ref_kidx_ext"], s_ext,
                coco, s_coco, nc, node_smiles, n_proc,
                coco_policy=pol_map[arm], coco_is_e180=bool(args.coco_is_e180),
            )

    # Iterate through all dev04_cube non-singleton formula contexts ONCE, computing slates once and
    # resolving all arms cleanly with exact delta-context reuse!
    empty = np.zeros(0, np.int64)
    row_metas: dict[str, list[dict[str, Any]]] = {a: [] for a in args.arms}
    ctx_sigs: dict[str, dict[tuple[str, str, str], tuple]] = {a: {} for a in args.arms}
    ctx_id_map: dict[str, dict[tuple[str, str, str], tuple[str, int]]] = {a: {} for a in args.arms}
    full_shortlist_excl: dict[tuple[str, str], frozenset[str]] = {}

    # Arm B relative links (per shortlisted row of dev04_cube): base + ext top-8 measured relatives (T >= 0.35)
    arm_b_node_links_rows: list[tuple] = []  # (dataset, molecule_id, key, orig_row, node, rs_row_list, t_list, sp_pos_list, sp_neg_list, e180_list)
    arm_b_rel_pos_needed: set[int] = set()
    arm_b_rel_neg_needed: set[int] = set()
    arm_b_env_tims_nodes: set[int] = set()

    n_mols = cands.groupby(["dataset", "molecule_id"], sort=False).ngroups
    W.log(f"Building contexts for {len(args.arms)} arms across {n_mols:,} molecules (delta={not args.no_delta}, coco_is_e180={args.coco_is_e180})...")
    t_ctx = time.time()
    slate_helper = builders[args.arms[0]]

    for m_i, ((ds, mid), g) in enumerate(cands.groupby(["dataset", "molecule_id"], sort=False), 1):
        if m_i % 500 == 0:
            W.log(f"  Contexts: {m_i:,}/{n_mols:,} mols ({time.time() - t_ctx:.1f}s)")
        ds_s, mid_s = str(ds), str(mid)
        sids = spec_ids.get((ds_s, mid_s), [])
        if not sids:
            continue
        q_pols = {int(qspecs[s]["polarity"]) for s in sids}
        nn = g["node"].to_numpy(dtype=np.int64)
        valid_nodes = sorted(set(nn[nn >= 0].tolist()))
        excl_base = frozenset({str(k) for k in g["key"].astype(str) if k} | {nc.ik14[n] for n in valid_nodes if nc.ik14[n]})
        excl_ext = excl_base | hides_keys.get((ds_s, mid_s), frozenset())
        full_shortlist_excl[(ds_s, mid_s)] = excl_ext
        hidden = hides_pos.get((ds_s, mid_s), empty)

        if ds_s in ("enveda_natural_products", "timsbench_plant_standards"):
            arm_b_env_tims_nodes.update(valid_nodes)

        # Export Arm B measured-relative links across ALL shortlisted rows (even singletons, using ext pool!)
        if not args.skip_arm_b_export and valid_nodes:
            r_ext, t_ext = s_ext.search_nodes(valid_nodes, excl_ext)
            hid_k_ext = set(np.unique(pools["rsp_ext"].spec_key[hidden]).tolist()) if len(hidden) else set()
            node_b_info: dict[int, tuple[list[int], list[float], list[int], list[int], list[bool]]] = {}
            for ui, n_val in enumerate(valid_nodes):
                rr_l, tt_l, sp_l, sn_l, e_l = [], [], [], [], []
                for rv, tv in zip(r_ext[ui], t_ext[ui]):
                    if rv < 0 or float(tv) < 0.45:
                        continue
                    r_int = int(rv)
                    k_idx = int(pools["ref_kidx_ext"][r_int])
                    h_use = hidden if (hid_k_ext and k_idx in hid_k_ext) else None
                    sp_p = pools["rsp_ext"].representative(k_idx, 1, h_use)
                    sp_n = pools["rsp_ext"].representative(k_idx, -1, h_use)
                    if sp_p < 0 and sp_n < 0:
                        continue
                    rr_l.append(r_int)
                    tt_l.append(float(tv))
                    sp_l.append(int(sp_p))
                    sn_l.append(int(sp_n))
                    e_l.append(bool(pools["rsp_ext"].e180_only(k_idx, h_use)))
                    if 1 in q_pols or 0 in q_pols:
                        if sp_p >= 0:
                            arm_b_rel_pos_needed.add(r_int)
                    if 2 in q_pols:
                        if sp_n >= 0:
                            arm_b_rel_neg_needed.add(r_int)
                    if len(rr_l) >= C.M_REL:
                        break
                node_b_info[n_val] = (rr_l, tt_l, sp_l, sn_l, e_l)
            for r_row in g.itertuples(index=False):
                n_val = int(r_row.node)
                if n_val >= 0:
                    rr_l, tt_l, sp_l, sn_l, e_l = node_b_info[n_val]
                    if rr_l:
                        arm_b_node_links_rows.append((
                            ds_s, mid_s, str(r_row.key), int(r_row.orig_row), n_val,
                            rr_l, tt_l, sp_l, sn_l, e_l,
                        ))

        fk_arr = g["formula_key"].astype(str).to_numpy()
        for fk in sorted(set(fk_arr.tolist())):
            sub = g[fk_arr == fk]
            sub_nn = sub["node"].to_numpy(dtype=np.int64)
            nodes = sorted(set(sub_nn[sub_nn >= 0].tolist()), key=lambda n: (node_smiles[n], n))
            if len(nodes) < 2:
                continue
            slates = slate_helper.compute_slates(nodes)
            pos_of = {n: idx for idx, n in enumerate(nodes)}
            ckey = (ds_s, mid_s, fk)

            # Resolve every arm in topological order (base -> a1 -> a2_bf_missing / a2_bf_t060 -> a2_union)
            for arm in args.arms:
                B = builders[arm]
                excl_use = excl_base if arm == "base_full_all" else excl_ext
                tuples = B.resolve_node_rel_tuples(nodes, excl_use, hidden)
                sig = B.context_signature(tuples)
                ctx_sigs[arm][ckey] = sig

                par = PARENT_OF[arm]
                reuse_from: tuple[str, int] | None = None
                if (not args.no_delta) and par is not None and par in ctx_sigs and ckey in ctx_sigs[par]:
                    if sig == ctx_sigs[par][ckey]:
                        reuse_from = ctx_id_map[par][ckey]

                if reuse_from is not None:
                    src_b, src_ci = reuse_from
                    ctx_id_map[arm][ckey] = (src_b, src_ci)
                    for r in sub.itertuples(index=False):
                        n = int(r.node)
                        if n >= 0 and n in pos_of:
                            p = pos_of[n]
                            row_metas[arm].append({
                                "dataset": ds_s,
                                "molecule_id": mid_s,
                                "key": str(r.key),
                                "orig_row": int(r.orig_row),
                                "formula_key": fk,
                                "is_answer": bool(r.is_answer),
                                "source_bundle": src_b,
                                "ctx_id": -1,
                                "node_pos": -1,
                                "cand_row": -1,
                                "parent_ctx_id": int(src_ci),
                                "parent_node_pos": int(p),
                            })
                else:
                    ci = B.add_context_from_tuples("prod", nodes, tuples, [sids], {"ds": ds_s, "mid": mid_s, "fk": fk}, slates)
                    ctx_id_map[arm][ckey] = (arm, ci)
                    cx = B.contexts[ci]
                    for r in sub.itertuples(index=False):
                        n = int(r.node)
                        if n >= 0 and n in pos_of:
                            p = pos_of[n]
                            row_metas[arm].append({
                                "dataset": ds_s,
                                "molecule_id": mid_s,
                                "key": str(r.key),
                                "orig_row": int(r.orig_row),
                                "formula_key": fk,
                                "is_answer": bool(r.is_answer),
                                "source_bundle": arm,
                                "ctx_id": int(ci),
                                "node_pos": int(p),
                                "cand_row": int(cx["cand_rows"][p]),
                                "parent_ctx_id": -1,
                                "parent_node_pos": -1,
                            })

    W.log(
        f"Global top-32 cache stats: "
        f"base(hits={s_base.n_cache_hits:,}, fb_nodes={s_base.n_fallback_nodes:,}) | "
        f"ext(hits={s_ext.n_cache_hits:,}, fb_nodes={s_ext.n_fallback_nodes:,}) | "
        f"coco(hits={s_coco.n_cache_hits:,}, fb_nodes={s_coco.n_fallback_nodes:,})"
    )

    chem_cache: dict[tuple[bool, int], Any] = {}
    bundle_infos: dict[str, Any] = {}
    for arm in args.arms:
        bundle_infos[arm] = save_arm_bundle(
            arm, builders[arm], qspecs, row_metas[arm], args.out_dir, chem_cache,
            is_p1p2=False, parent_bundle=PARENT_OF[arm],
        )

    # ---------------- Compact S_sel P1 (compat-null donor) & P2 (twin-swap) bundles ----------------
    if U_sel is not None:
        W.log("Packing compact S_sel P1 (donor) + P2 (twin) bundles for complete orth_s0_scorecard...")
        u_rows = U_sel.rows
        u_smi = u_rows["smiles"].astype(str).to_numpy()
        u_node = np.array([node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in u_smi], np.int64)
        # Verify P3 stereo invariance on S_sel right here
        u_harn = np.array([OS.strip_stereo(s) for s in u_smi], dtype=object)
        diff_h = sorted({h for s, h in zip(u_smi, u_harn) if h not in smi_to_rec})
        if diff_h:
            h_recs = C.parallel_chem(diff_h, processes=n_proc, include_smiles=True)
            for s, r in zip(diff_h, h_recs):
                if r is not None:
                    smi_to_rec[s] = r
        u_node_h = np.array([node_of.get(smi_to_rec[s]["smiles"], -1) if s in smi_to_rec else -1 for s in u_harn], np.int64)
        n_stereo_changed_nodes = int((u_node != u_node_h).sum())
        W.log(f"S_sel P3 stereo invariance check: rows whose harness-stripped SMILES maps to different node = {n_stereo_changed_nodes}")

        u_keys = u_rows["key"].astype(str).to_numpy()
        mol_keys = list(zip(U_sel.mol_dataset, U_sel.molecules["molecule_id"].astype(str)))
        gidx = {k: i for i, k in enumerate(mol_keys)}
        donors = OS.build_compat_null_donors(U_sel)
        ans_idx = U_sel.answer_idx

        p1p2_arms = [a for a in ("base_full_all", "arm_a1_extlib", "arm_a2_bf_t060", "arm_a2_union_top8") if a in args.arms]
        p1p2_builders: dict[str, FastArmBuilder] = {}
        for arm in p1p2_arms:
            src_b = builders[arm]
            p1p2_builders[arm] = FastArmBuilder(
                f"p1p2_{arm}", src_b.rs, src_b.rsp, src_b.ref_kidx, src_b.searcher_real,
                src_b.coco, src_b.searcher_coco, nc, node_smiles, n_proc,
                coco_policy=src_b.coco_policy, coco_is_e180=src_b.coco_is_e180,
            )

        # Build P1 donor contexts
        for r in donors.dropna(subset=["donor_molecule_id"]).itertuples(index=False):
            g = gidx[(str(r.dataset), str(r.molecule_id))]
            dk = (str(r.dataset), str(r.donor_molecule_id))
            if not spec_ids.get(dk):
                continue
            a, z = int(U_sel.group_ptr[g]), int(U_sel.group_ptr[g + 1])
            nn = u_node[a:z]
            nodes = sorted(set(nn[nn >= 0].tolist()), key=lambda n: (node_smiles[n], n))
            if len(nodes) < 2:
                continue
            slates = slate_helper.compute_slates(nodes)
            same_f_excl = frozenset(set(u_keys[a:z].tolist()) | {nc.ik14[n] for n in nodes if nc.ik14[n]})
            excl_base = full_shortlist_excl.get(mol_keys[g], frozenset()) | same_f_excl
            excl_ext = excl_base | hides_keys.get(mol_keys[g], frozenset()) | hides_keys.get(dk, frozenset())
            hid = np.union1d(hides_pos.get(mol_keys[g], empty), hides_pos.get(dk, empty))
            for arm in p1p2_arms:
                B = p1p2_builders[arm]
                tuples = B.resolve_node_rel_tuples(nodes, excl_base if arm == "base_full_all" else excl_ext, hid)
                B.add_context_from_tuples("donor", nodes, tuples, [spec_ids[dk]], {"g": g, "donor": str(r.donor_molecule_id)}, slates)

        # Build P2 twin contexts
        tm = pd.DataFrame({
            "dataset": U_sel.mol_dataset,
            "molecule_id": U_sel.molecules["molecule_id"].astype(str).to_numpy(),
            "formula_key": u_rows["formula_key"].to_numpy()[ans_idx],
            "answer_key": u_keys[ans_idx],
            "answer_node": u_node[ans_idx],
        })
        for (ds, _), grp in tm.groupby(["dataset", "formula_key"], sort=True):
            if len(grp) < 2:
                continue
            grp = grp.sort_values("molecule_id")
            first = grp.drop_duplicates("answer_key")
            first = first[first["answer_node"] >= 0]
            if len(first) < 2:
                continue
            queries = [(str(mid), spec_ids.get((str(ds), str(mid)), [])) for mid in grp["molecule_id"]]
            queries = [q for q in queries if q[1]]
            if not queries:
                continue
            nodes = sorted(set(first["answer_node"].astype(int).tolist()), key=lambda n: (node_smiles[n], n))
            slates = slate_helper.compute_slates(nodes)
            hid = np.unique(np.concatenate([hides_pos.get((str(ds), m), empty) for m in grp["molecule_id"].astype(str)] + [empty]))
            excl_base = frozenset(set(first["answer_key"].astype(str)) | {nc.ik14[n] for n in nodes if nc.ik14[n]})
            h_all = frozenset().union(*(hides_keys.get((str(ds), m), frozenset()) for m in grp["molecule_id"].astype(str)))
            excl_ext = excl_base | h_all
            meta_t = {
                "dataset": str(ds),
                "cand_keys": first["answer_key"].astype(str).tolist(),
                "cand_node": first["answer_node"].astype(int).tolist(),
                "query_mols": [m for m, _ in queries],
            }
            for arm in p1p2_arms:
                B = p1p2_builders[arm]
                tuples = B.resolve_node_rel_tuples(nodes, excl_base if arm == "base_full_all" else excl_ext, hid)
                B.add_context_from_tuples("twin", nodes, tuples, [s for _, s in queries], meta_t, slates)

        for arm in p1p2_arms:
            bname = f"p1p2_{arm}"
            bundle_infos[bname] = save_arm_bundle(
                bname, p1p2_builders[arm], qspecs, [], args.out_dir, chem_cache, is_p1p2=True,
            )

    # ---------------- Arm B Exports ----------------
    arm_b_info: dict[str, Any] = {}
    if not args.skip_arm_b_export:
        all_rel_rows = sorted(arm_b_rel_pos_needed | arm_b_rel_neg_needed)
        rel_sim_df = pd.DataFrame({
            "rs_row": np.asarray(all_rel_rows, np.int64),
            "key": [str(pools["rs_ext"].keys[r]) for r in all_rel_rows],
            "smiles": [str(pools["rs_ext"].smiles[r]) for r in all_rel_rows],
            "need_pos": [r in arm_b_rel_pos_needed for r in all_rel_rows],
            "need_neg": [r in arm_b_rel_neg_needed for r in all_rel_rows],
        })
        rel_sim_path = args.arm_b_dir / "relatives_to_sim.parquet"
        rel_sim_df.to_parquet(rel_sim_path, index=False)

        # Export Enveda + TIMS Bench shortlisted candidate structures for exact Mechanism B2 over-prediction test
        et_nodes = sorted(arm_b_env_tims_nodes)
        et_df = pd.DataFrame({
            "node": np.asarray(et_nodes, np.int64),
            "ik14": [str(nc.ik14[n]) for n in et_nodes],
            "smiles": [str(node_smiles[n]) for n in et_nodes],
        })
        et_path = args.arm_b_dir / "cand_enveda_tims_to_sim.parquet"
        et_df.to_parquet(et_path, index=False)

        # Save dev04 Arm B relative links parquet
        links_df = pd.DataFrame(
            arm_b_node_links_rows,
            columns=["dataset", "molecule_id", "key", "orig_row", "node", "rs_rows", "tanimotos", "sp_pos", "sp_neg", "is_e180"],
        )
        links_path = args.arm_b_dir / "dev04_rel_links.parquet"
        links_df.to_parquet(links_path, index=False)

        arm_b_info = {
            "relatives_to_sim_path": str(rel_sim_path),
            "n_unique_relatives_t45": len(all_rel_rows),
            "n_need_pos": len(arm_b_rel_pos_needed),
            "n_need_neg": len(arm_b_rel_neg_needed),
            "cand_enveda_tims_path": str(et_path),
            "n_enveda_tims_unique_nodes": len(et_nodes),
            "dev04_rel_links_path": str(links_path),
            "n_link_rows": len(links_df),
        }
        W.log(
            f"Exported Arm B inputs: {len(all_rel_rows):,} unique T>=0.45 relatives "
            f"(pos={len(arm_b_rel_pos_needed):,}, neg={len(arm_b_rel_neg_needed):,}), "
            f"{len(et_nodes):,} Enveda+TIMS candidate nodes, {len(links_df):,} link rows"
        )

    man_dict = man.to_json()
    manifest_out = {
        "schema": "w18_c2a_pack_manifest/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "external_check_read": 0,
        "locked_paths_opened": int(man_dict.get("n_locked_paths_opened", 0)),
        "coco_is_e180": bool(args.coco_is_e180),
        "delta_packing": not bool(args.no_delta),
        "max_molecules": args.max_molecules,
        "s_sel_stereo_changed_nodes": n_stereo_changed_nodes if U_sel is not None else None,
        "bundles": bundle_infos,
        "arm_b": arm_b_info,
        "total_seconds": round(time.time() - t0, 1),
    }
    mp = args.out_dir / "pack_manifest.json"
    mp.write_text(json.dumps(manifest_out, indent=2) + "\n")
    W.log(f"DONE packing {len(bundle_infos)} bundles in {manifest_out['total_seconds']}s -> {mp}")


if __name__ == "__main__":
    main()
