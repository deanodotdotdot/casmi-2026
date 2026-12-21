#!/usr/bin/env python3
"""Pack F7-AnaCross evaluation bundles for Wave 16 Experiment 4A (0 CU local CPU).

Produces compact numeric .npz bundles (allow_pickle=False, with scoring.bundle_digest)
and sidecar metadata parquets under `build/w16_anacross_audit/bundles/`:
  - full_all:      true full-shortlist (prod_scorer.py exact semantics) across dev04, shipped all-relatives
  - full_real:     true full-shortlist across dev04, real-only relatives (e180 excluded)
  - full_fallback: true full-shortlist across dev04, real-first + e180-fallback (< 8 real)
  - sconf_real:    exact S_conf (881 mols, answer-formula K_sameF >= 2), real-only relatives
  - sconf_fallback: exact S_conf (881 mols, answer-formula K_sameF >= 2), real-first + e180-fallback

Strict locks:
  - is_dev04 == True (folds 0-4) and DEV_DATASETS only.
  - ZERO CASMI, ZERO sealed_1_3, ZERO external_check reads (enforced via retrieval.Manifest).
  - <= 6 CPU processes, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.isomer_rank import REFERENCE_DIR
from pipeline.isomer_rank import analogue as A
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import retrieval as R
from pipeline.orth_anacross import scoring as SC
from pipeline.orth_anacross.contexts import Builder
from pipeline.paths import INPUTS, OUT

ASSET_DIR = INPUTS / "orth_anacross"
REF_STRUCTS = ASSET_DIR / "ref_structs_v1.parquet"
REF_META = ASSET_DIR / "ref_meta.npz"
DEFAULT_OUT = OUT / "w16_anacross_audit" / "bundles"
ALL_BUNDLES = ("full_all", "full_real", "full_fallback", "sconf_real", "sconf_fallback")


def log(msg: str) -> None:
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"[{time.strftime('%H:%M:%S')} | {rss_gb:.2f}GB] {msg}", flush=True)


def make_real_only_rsp(rsp: R.RefSpectra) -> R.RefSpectra:
    """Shallow copy of RefSpectra with all e180 spectra masked unusable (sign = 0)."""
    r2 = copy.copy(rsp)
    r2.sign = np.where(rsp.is_e180, 0, rsp.sign).astype(np.int8)
    r2._rep_cache = {}
    return r2


class FallbackBuilder(Builder):
    """Builder that fills up to M_REL=8 slots with real-only relatives first, and only
    backfills remaining slots (< 8) from e180-only relatives."""

    def __init__(
        self,
        rs: R.RefStructs,
        rsp_all: R.RefSpectra,
        rsp_real: R.RefSpectra,
        ref_kidx: np.ndarray,
        allowed_all: np.ndarray,
        allowed_real: np.ndarray,
        node_chem: C.ChemTable,
        node_smiles: np.ndarray,
        n_proc: int,
    ) -> None:
        super().__init__(rs, rsp_all, ref_kidx, allowed_all, node_chem, node_smiles, n_proc)
        self.rsp_real = rsp_real
        self.allowed_real = allowed_real
        self.search_cache_real: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self.rep_cache_real: dict[int, tuple[int, int, int, bool]] = {}

    def _search_real(self, nodes: Sequence[int], excl_names: frozenset) -> tuple[np.ndarray, np.ndarray]:
        key = (tuple(nodes), excl_names)
        if key not in self.search_cache_real:
            t = time.time()
            allowed = self.allowed_real.copy()
            allowed[self.rs.rows_of_names(excl_names)] = False
            nodes_a = np.asarray(nodes, np.int64)
            ids = np.array([self.rs.identity_codes(self.nc.ik14[n]) for n in nodes_a], np.int64).reshape(
                len(nodes_a), -1
            )
            mass = np.where(self.nc.ok[nodes_a], self.nc.mass[nodes_a], np.nan)
            rows, tt = R.struct_topm(
                self.rs, self.nc.fp["fp2"][nodes_a], mass, ids, allowed, m=C.N_STORE, threads=self.n_proc
            )
            self.search_cache_real[key] = (rows, tt)
            self.search_seconds += time.time() - t
        return self.search_cache_real[key]

    def _resolve_real(self, rs_row: int, hidden: np.ndarray | None) -> int:
        k = int(self.ref_kidx[rs_row])
        if hidden is None:
            if k not in self.rep_cache_real:
                self.rep_cache_real[k] = (
                    self.rsp_real.representative(k, 1),
                    self.rsp_real.representative(k, -1),
                    self.rsp_real.n_visible(k),
                    False,
                )
            sp, sn, ns, e = self.rep_cache_real[k]
        else:
            sp = self.rsp_real.representative(k, 1, hidden)
            sn = self.rsp_real.representative(k, -1, hidden)
            ns = self.rsp_real.n_visible(k, hidden)
            e = False
        if sp < 0 and sn < 0:
            return -1
        t = (int(rs_row), int(sp), int(sn), int(ns), bool(e))
        if t not in self.rel_of:
            self.rel_of[t] = len(self.rel_rows)
            self.rel_rows.append(t)
        return self.rel_of[t]

    def cand_rows_for(self, nodes: Sequence[int], excl_names: frozenset, hidden: np.ndarray) -> list[int]:
        rows_r, _ = self._search_real(nodes, excl_names)
        rows_a, _ = self._search(nodes, excl_names)
        hid_k = set(np.unique(self.rsp.spec_key[hidden]).tolist()) if len(hidden) else set()
        out = []
        for i, n in enumerate(nodes):
            rr_r = rows_r[i][rows_r[i] >= 0]
            rr_a = rows_a[i][rows_a[i] >= 0]
            affected = bool(hid_k) and (
                any(int(self.ref_kidx[r]) in hid_k for r in rr_r)
                or any(int(self.ref_kidx[r]) in hid_k for r in rr_a)
            )
            bkey = (int(n), excl_names)
            if not affected and bkey in self.base_rows:
                out.append(self.base_rows[bkey])
                continue
            rel: list[int] = []
            seen_rs: set[int] = set()
            for r in rr_r:
                r_int = int(r)
                e = self._resolve_real(r_int, hidden if affected else None)
                if e >= 0:
                    rel.append(e)
                    seen_rs.add(r_int)
                    if len(rel) >= C.M_REL:
                        break
            if len(rel) < C.M_REL:
                for r in rr_a:
                    r_int = int(r)
                    if r_int in seen_rs:
                        continue
                    e = self._resolve(r_int, hidden if affected else None)
                    if e >= 0:
                        rel.append(e)
                        seen_rs.add(r_int)
                        if len(rel) >= C.M_REL:
                            break
            cid = len(self.cand_rows)
            self.cand_rows.append((int(n), rel))
            if not affected:
                self.base_rows[bkey] = cid
            out.append(cid)
        return out


def make_manifest() -> R.Manifest:
    roots = [
        REFERENCE_DIR,
        REF_STRUCTS,
        REF_META,
        INPUTS / "dev04_cube",
        INPUTS / "evaluation",
        INPUTS / "evaluation_runs",
    ]
    return R.Manifest(allowed_roots=roots)


def load_hides_dev04(man: R.Manifest, ref, mols_by_ds: dict[str, set[str]]) -> dict[tuple[str, str], np.ndarray]:
    """Read hide_noref.parquet with read-time molecule_id predicate filtering (never unfiltered read_hide)."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for ds, ids in mols_by_ds.items():
        if not ids:
            continue
        p = INPUTS / "evaluation_runs" / ds / OS.QUERY_TIER / "hide_noref.parquet"
        t = man.read_parquet(
            p,
            columns=["molecule_id", "observation_key"],
            filters=[("molecule_id", "in", sorted(ids))],
        )
        if t.empty:
            continue
        mids = t["molecule_id"].astype(str).to_numpy()
        obs_keys = t["observation_key"].astype(str).tolist()
        pos = ref.spectra_of_observation_keys(obs_keys)
        ok = pos >= 0
        df_ok = pd.DataFrame({"molecule_id": mids[ok], "pos": pos[ok].astype(np.int64)})
        for mid, g in df_ok.groupby("molecule_id", sort=False):
            out[(ds, str(mid))] = np.unique(g["pos"].to_numpy(dtype=np.int64))
    return out


def load_query_spectra_dev04(
    man: R.Manifest, mols_by_ds: dict[str, set[str]]
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds, ids in mols_by_ds.items():
        if not ids:
            continue
        h = OS.DEV_DATASET_HASHES[ds]
        p = INPUTS / "evaluation" / ds / h / "queries" / f"{OS.QUERY_TIER}.parquet"
        q = man.read_parquet(
            p,
            columns=[
                "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
                "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
            ],
            filters=[("molecule_id", "in", sorted(ids))],
        )
        q = q.sort_values(["molecule_id", "spectrum_id"])
        for r in q.itertuples(index=False):
            rec = C.spectrum_record(
                r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz,
                r.adduct, r.ionization_mode, r.collision_energy_ev,
            )
            if len(rec["mz"]):
                out.setdefault((ds, str(r.molecule_id)), []).append(rec)
    return out


def compute_recon_digest(meta_df: pd.DataFrame, layout_json_str: str) -> str:
    """Deterministic SHA-256 binding both sidecar files (meta parquet columns + layout JSON)."""
    h = hashlib.sha256()
    h.update(b"w16_anacross_recon/v1")
    cols = ("dataset", "molecule_id", "key", "orig_row", "formula_key", "is_answer", "ctx_id", "node_pos", "cand_row")
    for c in cols:
        vals = meta_df[c].astype(str).tolist()
        h.update(f"|col:{c}:{len(vals)}|".encode())
        h.update("\x1f".join(vals).encode())
    h.update(b"|layout|")
    h.update(layout_json_str.encode("utf-8"))
    return h.hexdigest()


def save_bundle_and_meta(
    name: str,
    B: Builder,
    qspecs: list[dict[str, Any]],
    row_meta: list[dict[str, Any]],
    out_dir: Path,
    chem_cache: dict[int, Any],
) -> dict[str, Any]:
    t0 = time.time()
    st, sinfo = B.stores(qspecs, chem_cache=chem_cache)
    uq, uc, ju = B.unit_arrays()
    n_jobs = int(len(ju))

    # Extract per-cand-row retrieval quality features (from top-M_REL relatives in st.cand)
    rel_idx = st.cand["rel_idx"][:, : C.M_REL]
    rel_t2 = st.cand["rel_T"][:, : C.M_REL, 1].astype(np.float32)  # index 1 = T_r2
    rel_e180_arr = st.rel["e180"]  # bool per relative entry
    valid_rel = rel_idx >= 0
    is_e180_mat = np.where(valid_rel, rel_e180_arr[np.maximum(rel_idx, 0)], False)
    n_rel_tot = valid_rel.sum(axis=1).astype(np.int16)
    n_rel_e180 = is_e180_mat.sum(axis=1).astype(np.int16)
    n_rel_real = (n_rel_tot - n_rel_e180).astype(np.int16)
    max_t_all = np.where(valid_rel, rel_t2, 0.0).max(axis=1).astype(np.float32)
    max_t_real = np.where(valid_rel & (~is_e180_mat), rel_t2, 0.0).max(axis=1).astype(np.float32)

    # Attach candidate-row quality metrics to row_meta
    for rec in row_meta:
        cid = rec["cand_row"]
        if cid >= 0:
            rec["n_rel_total"] = int(n_rel_tot[cid])
            rec["n_rel_real"] = int(n_rel_real[cid])
            rec["n_rel_e180"] = int(n_rel_e180[cid])
            rec["max_rel_tanimoto"] = float(max_t_all[cid])
            rec["max_real_tanimoto"] = float(max_t_real[cid])
        else:
            rec["n_rel_total"] = 0
            rec["n_rel_real"] = 0
            rec["n_rel_e180"] = 0
            rec["max_rel_tanimoto"] = 0.0
            rec["max_real_tanimoto"] = 0.0

    # Save context layout for exact offline potential reconstruction
    ctx_layout = {
        "refs": np.asarray(B.refs, np.int64).tolist(),
        "contexts": [
            {
                "ci": ci,
                "nodes": [int(x) for x in cx["nodes"]],
                "slates": [[int(x) for x in sl] for sl in cx["slates"]],
                "n_specs": len(cx["queries"][0]) if cx["queries"] else 0,
            }
            for ci, cx in enumerate(B.contexts)
        ],
    }

    meta_df = pd.DataFrame(row_meta)
    layout_json_str = json.dumps(ctx_layout, sort_keys=True, separators=(",", ":"))
    recon_digest = compute_recon_digest(meta_df, layout_json_str)

    digest = SC.bundle_digest(name, n_jobs, uq, uc, ju, st, recon_digest=recon_digest)
    extra = {
        "population": np.array([name]),
        "n_real_jobs": np.array([n_jobs], np.int64),
        "bundle_digest": np.array([digest]),
        "recon_digest": np.array([recon_digest]),
    }
    bundle_path = out_dir / f"{name}.npz"
    SC.save_bundle(bundle_path, st, uq, uc, ju, extra=extra)
    meta_path = out_dir / f"{name}_meta.parquet"
    meta_df.to_parquet(meta_path, index=False)
    layout_path = out_dir / f"{name}_layout.json"
    layout_path.write_text(layout_json_str)

    # Sanity stats
    e180_in_store = int(st.rel["e180"].sum())
    info = {
        "name": name,
        "bundle_path": str(bundle_path),
        "bundle_bytes": int(bundle_path.stat().st_size),
        "bundle_digest": digest,
        "recon_digest": recon_digest,
        "meta_path": str(meta_path),
        "layout_path": str(layout_path),
        "n_rows": int(len(meta_df)),
        "n_contexts": int(len(B.contexts)),
        "n_units": int(len(uq)),
        "n_jobs": n_jobs,
        "n_relative_entries": int(sinfo["n_relative_entries"]),
        "n_e180_relative_entries_in_store": e180_in_store,
        "frac_cand_rows_ge1_rel": sinfo["frac_candidate_rows_with_ge1_relative"],
        "mean_rel_per_cand_row_capped8": sinfo["mean_relatives_per_candidate_row_capped8"],
        "search_seconds": round(B.search_seconds, 1),
        "pack_seconds": round(time.time() - t0, 1),
    }
    log(
        f"Saved {name}: {info['n_contexts']:,} ctx, {info['n_units']:,} units, {info['n_jobs']:,} jobs, "
        f"{info['bundle_bytes']/1e6:.1f} MB, e180_entries={e180_in_store:,} ({info['pack_seconds']}s)"
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--bundles", nargs="+", default=list(ALL_BUNDLES), choices=ALL_BUNDLES)
    ap.add_argument("--max-molecules", type=int, default=None, help="Limit molecules per bundle (0-CU parity test)")
    ap.add_argument("--n-proc", type=int, default=6)
    args = ap.parse_args()

    n_proc = max(1, min(6, int(args.n_proc)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    man = make_manifest()
    log("Loading reference, RefStructs, RefSpectra (ref_meta.npz)...")
    rs = R.RefStructs.load(man, REF_STRUCTS)
    ref = R.open_reference(man, REFERENCE_DIR)
    man.record(REF_META, "npz")
    rsp_all = R.RefSpectra(ref, ref_meta_npz=REF_META, log=lambda *_: None)
    rsp_real = make_real_only_rsp(rsp_all)
    ref_kidx = np.array([rsp_all.key_index.get(str(k), -1) for k in rs.keys], np.int64)

    n_usable_all = np.diff(np.r_[0, np.cumsum(rsp_all.sign != 0)][rsp_all.key_start])
    n_usable_real = np.diff(np.r_[0, np.cumsum(rsp_real.sign != 0)][rsp_real.key_start])
    readable = np.array([isinstance(s, str) and bool(s) for s in rs.smiles]) & np.isfinite(rs.mass) & (rs.pop > 0)
    allowed_all = readable & (ref_kidx >= 0) & (n_usable_all[np.maximum(ref_kidx, 0)] > 0)
    allowed_real = readable & (ref_kidx >= 0) & (n_usable_real[np.maximum(ref_kidx, 0)] > 0)

    # Load dev04_cube with STRICT read-time predicate filtering (is_dev04 == True, fold in 0..4, DEV_DATASETS)
    cube = INPUTS / "dev04_cube"
    ds_list = sorted(DC.DEV_DATASETS)
    mols = man.read_parquet(
        cube / "molecules.parquet",
        filters=[
            ("is_dev04", "==", True),
            ("fold", "in", ["0", "1", "2", "3", "4"]),
            ("dataset", "in", ds_list),
        ],
    ).reset_index(drop=True)
    if args.max_molecules is not None:
        env_m = mols[mols["dataset"] == "enveda_natural_products"].sort_values("molecule_id").head(max(1, args.max_molecules - 2))
        tims_m = mols[mols["dataset"] == "timsbench_plant_standards"].sort_values("molecule_id").head(min(2, args.max_molecules))
        mols = pd.concat([env_m, tims_m], ignore_index=True).head(args.max_molecules)
    dev_pairs = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))

    # Also load S_conf universe if requested (needed so we include S_conf molecule IDs in shortlist read-time filter)
    need_sconf = any(b.startswith("sconf_") for b in args.bundles)
    U_conf = None
    sconf_pairs: set[tuple[str, str]] = set()
    if need_sconf:
        U_conf = OS.load_dev04_universe(population="all", exclude_inspected=True).restrict("conf")
        assert U_conf.provenance["n_external_check_rows_loaded"] == 0
        if args.max_molecules is not None:
            keep = np.zeros(U_conf.n_molecules, bool)
            keep[: min(args.max_molecules, U_conf.n_molecules)] = True
            U_conf = U_conf.subset(keep, U_conf.population)
        sconf_pairs = set(zip(U_conf.mol_dataset.tolist(), U_conf.molecules["molecule_id"].astype(str).tolist()))

    # Read-time filtered shortlisted candidates (verified dataset + molecule_id predicates)
    want_pairs = dev_pairs | sconf_pairs
    want_mids = sorted({m for _, m in want_pairs})
    cands_raw = man.read_parquet(
        cube / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist", "is_answer"],
        filters=[
            ("in_shortlist", "==", True),
            ("dataset", "in", ds_list),
            ("molecule_id", "in", want_mids),
        ],
    )
    cands_all_want = cands_raw[
        [p in want_pairs for p in zip(cands_raw["dataset"].astype(str), cands_raw["molecule_id"].astype(str))]
    ].reset_index(drop=True)
    del cands_raw
    cands = cands_all_want[
        [p in dev_pairs for p in zip(cands_all_want["dataset"].astype(str), cands_all_want["molecule_id"].astype(str))]
    ].reset_index(drop=True)

    # Collect all unique SMILES across full-shortlist + S_conf (including full-shortlist rows of S_conf mols)
    uniq_smi_set = set(cands_all_want["smiles"].dropna().astype(str))
    if U_conf is not None:
        uniq_smi_set |= set(U_conf.rows["smiles"].dropna().astype(str))
    uniq_smi = sorted(uniq_smi_set)
    log(f"Computing stereo-free chemistry for {len(uniq_smi):,} unique SMILES (n_proc={n_proc})...")
    recs = C.parallel_chem(uniq_smi, processes=n_proc)
    smi_to_rec = {s: r for s, r in zip(uniq_smi, recs) if r is not None}
    rec_of: dict[str, dict] = {}
    for r in smi_to_rec.values():
        rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])

    # Load hides & query spectra for all needed molecules
    mols_by_ds: dict[str, set[str]] = {}
    for ds, mid in dev_pairs:
        mols_by_ds.setdefault(ds, set()).add(mid)
    if U_conf is not None:
        for ds, mid in zip(U_conf.mol_dataset, U_conf.molecules["molecule_id"].astype(str)):
            mols_by_ds.setdefault(str(ds), set()).add(str(mid))
    hides = load_hides_dev04(man, ref, mols_by_ds)
    qspecs_map = load_query_spectra_dev04(man, mols_by_ds)

    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[tuple[str, str], list[int]] = {}
    for k in sorted(qspecs_map):
        spec_ids[k] = list(range(len(qspecs), len(qspecs) + len(qspecs_map[k])))
        qspecs += qspecs_map[k]

    empty = np.zeros(0, np.int64)
    chem_cache: dict[int, Any] = {}
    search_cache_all: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    search_cache_real: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    bundle_infos: dict[str, Any] = {}

    # Pre-build full-shortlist exclusion set per (dataset, molecule_id) for strict cross-set exclusion (incl. S_conf!)
    cands_all_want_node = np.array(
        [node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in cands_all_want["smiles"].astype(str)],
        np.int64,
    )
    cands_all_want["node"] = cands_all_want_node
    full_shortlist_excl: dict[tuple[str, str], frozenset] = {}
    for (ds, mid), g in cands_all_want.groupby(["dataset", "molecule_id"], sort=False):
        nn = g["node"].to_numpy(dtype=np.int64)
        valid_n = sorted(set(nn[nn >= 0].tolist()))
        full_shortlist_excl[(str(ds), str(mid))] = frozenset(
            {str(k) for k in g["key"].astype(str) if k} | {nc.ik14[n] for n in valid_n if nc.ik14[n]}
        )
    del cands_all_want

    # Pre-map candidate nodes for full shortlist
    cand_node = np.array(
        [node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in cands["smiles"].astype(str)],
        np.int64,
    )
    cands["node"] = cand_node

    # ---------------- Full-shortlist bundles ----------------
    for bname in ("full_all", "full_real", "full_fallback"):
        if bname not in args.bundles:
            continue
        log(f"Building {bname} across {cands.groupby(['dataset','molecule_id']).ngroups} molecules...")
        if bname == "full_all":
            B = Builder(rs, rsp_all, ref_kidx, allowed_all, nc, node_smiles, n_proc)
            B.search_cache = search_cache_all
        elif bname == "full_real":
            B = Builder(rs, rsp_real, ref_kidx, allowed_real, nc, node_smiles, n_proc)
            B.search_cache = search_cache_real
        else:
            B = FallbackBuilder(rs, rsp_all, rsp_real, ref_kidx, allowed_all, allowed_real, nc, node_smiles, n_proc)
            B.search_cache = search_cache_all
            B.search_cache_real = search_cache_real

        row_meta: list[dict[str, Any]] = []
        for m_i, ((ds, mid), g) in enumerate(cands.groupby(["dataset", "molecule_id"], sort=False), 1):
            if m_i % 500 == 0:
                log(f"  {bname}: {m_i} mols ({len(B.contexts)} ctx, {len(B.jobs)} jobs, search={B.search_seconds:.1f}s)")
            ds_s, mid_s = str(ds), str(mid)
            sids = spec_ids.get((ds_s, mid_s), [])
            if not sids:
                continue
            nn = g["node"].to_numpy(dtype=np.int64)
            valid_nodes = sorted(set(nn[nn >= 0].tolist()))
            excl = frozenset(
                {str(k) for k in g["key"].astype(str) if k} | {nc.ik14[n] for n in valid_nodes if nc.ik14[n]}
            )
            hidden = hides.get((ds_s, mid_s), empty)
            fk_arr = g["formula_key"].astype(str).to_numpy()
            for fk in sorted(set(fk_arr.tolist())):
                sub = g[fk_arr == fk]
                sub_nn = sub["node"].to_numpy(dtype=np.int64)
                nodes = sorted(set(sub_nn[sub_nn >= 0].tolist()))
                if len(nodes) < 2:
                    continue
                ci = B.add_context("prod", nodes, excl, hidden, [sids], {"ds": ds_s, "mid": mid_s, "fk": fk})
                cx = B.contexts[ci]
                pos_of = {n: idx for idx, n in enumerate(cx["nodes"])}
                for r in sub.itertuples(index=False):
                    n = int(r.node)
                    if n >= 0 and n in pos_of:
                        p = pos_of[n]
                        row_meta.append({
                            "dataset": ds_s,
                            "molecule_id": mid_s,
                            "key": str(r.key),
                            "orig_row": int(r.orig_row),
                            "formula_key": fk,
                            "is_answer": bool(r.is_answer),
                            "ctx_id": ci,
                            "node_pos": p,
                            "cand_row": int(cx["cand_rows"][p]),
                        })
        bundle_infos[bname] = save_bundle_and_meta(bname, B, qspecs, row_meta, args.out_dir, chem_cache)
        del B

    # ---------------- S_conf bundles ----------------
    if U_conf is not None:
        u_rows = U_conf.rows
        u_node = np.array(
            [node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in u_rows["smiles"].astype(str)],
            np.int64,
        )
        u_keys = u_rows["key"].astype(str).to_numpy()
        u_orig = u_rows["orig_row"].to_numpy(dtype=np.int64)
        u_ans = u_rows["is_answer"].to_numpy(dtype=bool)
        u_mol_ds = U_conf.mol_dataset
        u_mol_id = U_conf.molecules["molecule_id"].astype(str).to_numpy()

        for bname in ("sconf_real", "sconf_fallback"):
            if bname not in args.bundles:
                continue
            log(f"Building {bname} across {U_conf.n_molecules} S_conf molecules...")
            if bname == "sconf_real":
                B = Builder(rs, rsp_real, ref_kidx, allowed_real, nc, node_smiles, n_proc)
            else:
                B = FallbackBuilder(rs, rsp_all, rsp_real, ref_kidx, allowed_all, allowed_real, nc, node_smiles, n_proc)

            row_meta = []
            for g_idx in range(U_conf.n_molecules):
                a, z = int(U_conf.group_ptr[g_idx]), int(U_conf.group_ptr[g_idx + 1])
                ds_s, mid_s = str(u_mol_ds[g_idx]), str(u_mol_id[g_idx])
                sids = spec_ids.get((ds_s, mid_s), [])
                if not sids:
                    continue
                nn = u_node[a:z]
                nodes = sorted(set(nn[nn >= 0].tolist()))
                if len(nodes) < 2:
                    continue
                # Strict full-shortlist cross-set exclusion (union of full shortlist + same-formula rows)
                same_f_excl = frozenset(set(u_keys[a:z].tolist()) | {nc.ik14[n] for n in nodes if nc.ik14[n]})
                excl = full_shortlist_excl.get((ds_s, mid_s), frozenset()) | same_f_excl
                hidden = hides.get((ds_s, mid_s), empty)
                ci = B.add_context("real", nodes, excl, hidden, [sids], {"g": g_idx})
                cx = B.contexts[ci]
                pos_of = {n: idx for idx, n in enumerate(cx["nodes"])}
                for idx_r in range(a, z):
                    n = int(u_node[idx_r])
                    if n >= 0 and n in pos_of:
                        p = pos_of[n]
                        row_meta.append({
                            "dataset": ds_s,
                            "molecule_id": mid_s,
                            "key": str(u_keys[idx_r]),
                            "orig_row": int(u_orig[idx_r]),
                            "formula_key": "",
                            "is_answer": bool(u_ans[idx_r]),
                            "ctx_id": ci,
                            "node_pos": p,
                            "cand_row": int(cx["cand_rows"][p]),
                        })
            bundle_infos[bname] = save_bundle_and_meta(bname, B, qspecs, row_meta, args.out_dir, chem_cache)
            del B

    man_dict = man.to_json()
    manifest_out = {
        "schema": "w16_anacross_pack_manifest/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "external_check_read": 0,
        "opened_files_count": len(man_dict.get("files", [])),
        "refused_paths": list(man.refused),
        "opened_manifest": man_dict,
        "max_molecules": args.max_molecules,
        "bundles": bundle_infos,
        "total_seconds": round(time.time() - t0, 1),
    }
    mp = args.out_dir / "pack_manifest.json"
    mp.write_text(json.dumps(manifest_out, indent=2) + "\n")
    log(f"DONE packing {len(bundle_infos)} bundles in {manifest_out['total_seconds']}s -> {mp}")


if __name__ == "__main__":
    main()
