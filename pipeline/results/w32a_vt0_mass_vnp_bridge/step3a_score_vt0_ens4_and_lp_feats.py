#!/usr/bin/env python3
"""Wave 32A Phase 1 — Step 3A (0.0 CU Local CPU, <= 4 workers, nice -n 10):
1. Score all net-new `VT0_pre_drop` `(query, smiles)` candidates with exact Stage-1
   `ens4` (4 contrastive rankers) + `W13-C1 H1` (reusing `w30a U3_B2_bio`, `w30a U3_C4`,
   and `w24b` caches first).
2. Compute & cache the exact 52 `lp_feat` molecular descriptors (using RDKit's built-in
   `rdkit.Contrib.NP_Score.npscorer` — zero external pickles!) for all unique SMILES in
   `U3_B2_bio ∪ VT0_pre_drop` and all active `v2_pool` parent SMILES referenced by `VT0_pre_drop`.
3. Verify our pure-Numba LightGBM `model_g1.txt` evaluator (zero pickle, zero lightgbm dep)
   against literal `casmi26-vtlp/vt_lp_g1.npy` and score all `VT0_pre_drop` rows with `model_g1.txt`.

Zero CASMI reads, zero `sealed_1_3` reads, zero `pickle.load` / `allow_pickle=True` on external downloads.

Outputs (all under gitignored `build/w32a_vt0_mass_vnp_bridge/`):
  - `vt0_predrop_ens4_h1.npz`
  - `union_lp52_descs.npz` (unique SMILES registry + float32 (N, 52) descriptors)
  - `vt0_predrop_g1_scores.npz` (reconstructed `model_g1.txt` logits for 3A & 3B + parity stats)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from numba import njit
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, RDConfig, rdMolDescriptors as rd

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.paths import OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C

W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W30A_BUILD = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns")
DATA_DIR = OUT / "w32a_vt0_mass_vnp_bridge"

# Exact 30 SMARTS patterns + 22 base descriptors = 52 descriptors matching ishankarnick/lp_feat.py
LP_PATS: list[tuple[str, str]] = [
    ("phenol", "c[OX2H]"),
    ("alcohol", "[CX4][OX2H]"),
    ("ome_ar", "c[OX2][CH3]"),
    ("ome_al", "[CX4][OX2][CH3]"),
    ("ester", "[CX3](=O)[OX2][#6]"),
    ("acid", "[CX3](=O)[OX2H1,OX1-]"),
    ("ketone", "[#6][CX3](=O)[#6]"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("acetal", "[CX4]([OX2])[OX2]"),
    ("amide", "[CX3](=O)[NX3]"),
    ("amine", "[NX3;H2,H1;!$(NC=O)]"),
    ("nme", "[NX3][CH3]"),
    ("olefin", "[CX3]=[CX3]"),
    ("epoxide", "C1OC1"),
    ("sulfate", "OS(=O)(=O)[OH,O-]"),
    ("halogen", "[F,Cl,Br,I]"),
    ("nitro", "[N+](=O)[O-]"),
    ("acetyl", "[OX2,NX3]C(=O)[CH3]"),
    ("enol_ether", "[CX3]=[CX3][OX2]"),
    ("peroxide", "[OX2][OX2]"),
    ("gemdiol", "[CX4]([OH])[OH]"),
    ("hemiacetal", "[CX4]([OX2H])[OX2][#6]"),
    ("aromatic_n", "n"),
    ("quat_c", "[CX4]([#6])([#6])([#6])[#6]"),
    ("ortho_dioxy", "c([OX2])c[OX2]"),
    ("cooh_ar", "c[CX3](=O)[OX2H1]"),
    ("enone", "[CX3]=[CX3][CX3]=O"),
    ("thio", "[#16]"),
    ("phos", "[#15]"),
    ("vinyl_oh", "[CX3]=[CX3][OX2H]"),
]

LP_BASE_NAMES: list[str] = [
    "np_score", "np_conf", "heavy", "rings", "arom_rings", "fsp3", "rot", "hbd", "hba",
    "tpsa", "logp", "n_O", "n_N", "n_C", "stereo", "spiro", "bridge", "max_ring",
    "charge", "hetero_ratio", "ring_atoms_frac", "n_frag",
]
LP_NAMES: list[str] = LP_BASE_NAMES + ["n_" + k for k, _ in LP_PATS]
assert len(LP_NAMES) == 52

LP_DELTA_NAMES: list[str] = [
    "np_score", "heavy", "n_O", "n_N", "rings", "logp", "tpsa", "fsp3", "stereo",
    "n_alcohol", "n_phenol", "n_ome_ar", "n_ester", "n_acetal",
]
LP_DELTA_IDX: list[int] = [LP_NAMES.index(k) for k in LP_DELTA_NAMES]
LP_PAR_IDX: list[int] = [LP_NAMES.index(k) for k in ("np_score", "heavy", "fsp3", "rings")]

_W_LP: dict[str, Any] = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _init_lp_worker() -> None:
    np_dir = os.path.join(RDConfig.RDContribDir, "NP_Score")
    if np_dir not in sys.path:
        sys.path.insert(0, np_dir)
    import npscorer  # RDKit built-in Contrib module
    _W_LP["np"] = npscorer.readNPModel()
    pats = [Chem.MolFromSmarts(sm) for _, sm in LP_PATS]
    assert all(p is not None for p in pats), "SMARTS compile failure!"
    _W_LP["pats"] = pats


def _np_score_one(m: Any) -> tuple[float, float]:
    fs = _W_LP["np"]
    fp = rd.GetMorganFingerprint(m, 2).GetNonzeroElements()
    sc = 0.0
    hit = 0
    for b in fp:
        v = fs.get(b, 0)
        if v:
            hit += 1
        sc += v
    n = m.GetNumAtoms()
    sc /= max(n, 1)
    conf = hit / max(len(fp), 1)
    if sc > 4.0:
        sc = 4.0 + math.log10(sc - 4.0 + 1.0)
    elif sc < -4.0:
        sc = -4.0 - math.log10(-4.0 - sc + 1.0)
    return sc, conf


def _lp_desc_chunk(smis: list[str]) -> np.ndarray:
    if not _W_LP:
        _init_lp_worker()
    pats = _W_LP["pats"]
    D = np.full((len(smis), 52), np.nan, dtype=np.float32)
    for i, smi in enumerate(smis):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        try:
            s, c = _np_score_one(m)
            ri = m.GetRingInfo()
            n = m.GetNumHeavyAtoms()
            el = [a.GetAtomicNum() for a in m.GetAtoms()]
            nO = el.count(8)
            nN = el.count(7)
            nC = el.count(6)
            ring_atoms = sum(1 for a in m.GetAtoms() if a.IsInRing())
            max_ring = max((len(r) for r in ri.AtomRings()), default=0)
            row = [
                s, c, n, ri.NumRings(), rd.CalcNumAromaticRings(m), rd.CalcFractionCSP3(m),
                rd.CalcNumRotatableBonds(m), rd.CalcNumHBD(m), rd.CalcNumHBA(m),
                rd.CalcTPSA(m), Crippen.MolLogP(m), nO, nN, nC,
                len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
                rd.CalcNumSpiroAtoms(m), rd.CalcNumBridgeheadAtoms(m), max_ring,
                Chem.GetFormalCharge(m), (n - nC) / max(n, 1), ring_atoms / max(n, 1),
                smi.count(".") + 1,
            ]
            row.extend(len(m.GetSubstructMatches(p, maxMatches=30)) for p in pats)
            D[i] = np.asarray(row, dtype=np.float32)
        except Exception:
            continue
    return D


def compute_lp52_batch(smis: list[str], n_workers: int = 4, label: str = "") -> np.ndarray:
    t0 = time.time()
    n = len(smis)
    if n == 0:
        return np.zeros((0, 52), dtype=np.float32)
    ch = 25_000
    chunks = [smis[i:i + ch] for i in range(0, n, ch)]
    out = np.empty((n, 52), dtype=np.float32)
    pos = 0
    done_ch = 0
    with mp.get_context("fork").Pool(n_workers, initializer=_init_lp_worker) as pool:
        for res in pool.imap(_lp_desc_chunk, chunks, chunksize=1):
            m = len(res)
            out[pos:pos + m] = res
            pos += m
            done_ch += 1
            if done_ch % 20 == 0 or done_ch == len(chunks):
                log(f"  [lp52 {label}] {pos:,}/{n:,} ({time.time() - t0:.1f}s)")
    return out


# ---------------------------------------------------------------------------
# Pure-Numba LightGBM text-model parser & predictor (zero pickle, zero lightgbm)
# ---------------------------------------------------------------------------
def load_lgb_text_model(path: Path) -> dict[str, np.ndarray]:
    """Parse plain-text LightGBM v4 tree file (num_cat=0) into flat contiguous arrays for Numba."""
    t0 = time.time()
    txt = path.read_text(encoding="utf-8")
    blocks = txt.split("\nTree=")
    n_trees = len(blocks) - 1
    assert n_trees > 0

    sf_list, th_list, lc_list, rc_list, dt_list = [], [], [], [], []
    lv_list = []
    node_off = np.zeros(n_trees + 1, dtype=np.int32)
    leaf_off = np.zeros(n_trees + 1, dtype=np.int32)
    n_nodes_acc = 0
    n_leaves_acc = 0

    for bi in range(1, len(blocks)):
        lines = blocks[bi].splitlines()
        kv: dict[str, str] = {}
        for ln in lines[1:]:
            if "=" in ln:
                k, v = ln.split("=", 1)
                if k in ("split_feature", "threshold", "left_child", "right_child", "leaf_value", "decision_type", "num_leaves"):
                    kv[k] = v
            elif ln.startswith("end of trees"):
                break
        sf = np.fromstring(kv["split_feature"], sep=" ", dtype=np.int32)
        th = np.fromstring(kv["threshold"], sep=" ", dtype=np.float64)
        lc = np.fromstring(kv["left_child"], sep=" ", dtype=np.int32)
        rc = np.fromstring(kv["right_child"], sep=" ", dtype=np.int32)
        dt = np.fromstring(kv["decision_type"], sep=" ", dtype=np.int32)
        lv = np.fromstring(kv["leaf_value"], sep=" ", dtype=np.float64)
        sf_list.append(sf); th_list.append(th); lc_list.append(lc); rc_list.append(rc); dt_list.append(dt)
        lv_list.append(lv)
        n_nodes_acc += len(sf)
        n_leaves_acc += len(lv)
        node_off[bi] = n_nodes_acc
        leaf_off[bi] = n_leaves_acc

    model = {
        "n_trees": np.int32(n_trees),
        "node_off": node_off,
        "leaf_off": leaf_off,
        "sf": np.concatenate(sf_list),
        "th": np.concatenate(th_list),
        "lc": np.concatenate(lc_list),
        "rc": np.concatenate(rc_list),
        "dt": np.concatenate(dt_list),
        "lv": np.concatenate(lv_list),
    }
    log(f"Parsed LightGBM text model {path.name}: {n_trees} trees, {n_nodes_acc:,} internal nodes, {n_leaves_acc:,} leaves ({time.time() - t0:.2f}s)")
    return model


@njit(cache=True)
def _lgb_predict_batch(
    X: np.ndarray,
    n_trees: int,
    node_off: np.ndarray,
    leaf_off: np.ndarray,
    sf: np.ndarray,
    th: np.ndarray,
    lc: np.ndarray,
    rc: np.ndarray,
    dt: np.ndarray,
    lv: np.ndarray,
) -> np.ndarray:
    """Exact LightGBM raw-margin prediction (numerical splits; decision_type bit 1 = default_left for NaN)."""
    n = X.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        acc = 0.0
        for t in range(n_trees):
            no = node_off[t]
            lo = leaf_off[t]
            node = 0
            while node >= 0:
                idx = no + node
                val = X[i, sf[idx]]
                if np.isnan(val):
                    # LightGBM bitmask: bit 1 (value 2) => default_left when missing (if missing_type == Zero/NaN)
                    if (dt[idx] & 2) != 0:
                        node = lc[idx]
                    else:
                        node = rc[idx]
                else:
                    if val <= th[idx]:
                        node = lc[idx]
                    else:
                        node = rc[idx]
            acc += lv[lo + (~node)]
        out[i] = acc
    return out


def lgb_predict(model: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    return _lgb_predict_batch(
        np.ascontiguousarray(X, dtype=np.float64),
        int(model["n_trees"]),
        model["node_off"],
        model["leaf_off"],
        model["sf"],
        model["th"],
        model["lc"],
        model["rc"],
        model["dt"],
        model["lv"],
    )


def build_g1_feature_matrix(
    mass: np.ndarray,
    n_par: np.ndarray,
    tfmask: np.ndarray,
    first_tf: np.ndarray,
    first_pid: np.ndarray,
    prod_desc: np.ndarray,
    par_desc_by_pid: dict[int, np.ndarray],
    pm_src: np.ndarray,
    par_kids: np.ndarray,
    par_known: np.ndarray,
    in_pool_flag: np.ndarray,
) -> np.ndarray:
    """Construct the exact 125-column feature matrix expected by ishankarnick/model_g1.txt."""
    n = len(mass)
    X = np.empty((n, 125), dtype=np.float32)
    # 0..4: mass, n_par, n_par_early (~n_par), n_tf, tf
    bits = ((tfmask[:, None].astype(np.uint64) >> np.arange(45, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float32)
    X[:, 0] = mass.astype(np.float32)
    X[:, 1] = n_par.astype(np.float32)
    X[:, 2] = n_par.astype(np.float32)
    X[:, 3] = bits.sum(axis=1)
    X[:, 4] = first_tf.astype(np.float32)
    X[:, 5:50] = bits

    # 50..58: par_src, par_late (0), par_kids, par_kids_known (LOO), par_known_frac, par_{np_score,heavy,fsp3,rings}
    pids = first_pid.astype(np.int64)
    kids = par_kids[pids].astype(np.float32)
    known = np.maximum(par_known[pids].astype(np.float32) - in_pool_flag.astype(np.float32), 0.0)
    X[:, 50] = pm_src[pids].astype(np.float32)
    X[:, 51] = 0.0
    X[:, 52] = kids
    X[:, 53] = known
    X[:, 54] = known / np.maximum(kids, 1.0)

    P = np.full((n, 52), np.nan, dtype=np.float32)
    for i, p in enumerate(pids.tolist()):
        pd_row = par_desc_by_pid.get(p)
        if pd_row is not None:
            P[i] = pd_row
    X[:, 55:59] = P[:, LP_PAR_IDX]
    # 59..73: 14 delta features (prod - parent)
    X[:, 59:73] = prod_desc[:, LP_DELTA_IDX] - P[:, LP_DELTA_IDX]
    # 73..125: 52 product descriptors
    X[:, 73:125] = prod_desc
    return X


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    n_w = max(1, min(int(args.workers), 4))  # hard <= 4 workers

    t_all = time.time()
    log(f"=== Wave 32A Step 3A: Score VT0 ens4+H1, Compute LP52 Descriptors, Verify model_g1 (workers={n_w}) ===")

    # 1. Load dev_2_3 bundle, w30a U3_B2_bio pool, and VT0_pre_drop pool
    bundle = C.load_dev23_bundle(W20C_BUILD)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())

    with np.load(DATA_DIR / "vt0_predrop_dev23_pool.npz", allow_pickle=False) as zv:
        vt_pool = {k: zv[k].copy() for k in zv.files}
    vt_tbl = pq.read_table(DATA_DIR / "vt0_predrop_unique_smiles.parquet")
    vt_smis = vt_tbl.column("smiles").to_pylist()
    n_vt_smis = len(vt_smis)

    # 2. Score all VT0_pre_drop (3A + 3B) pairs with exact ens4 + W13-C1 H1 (reusing w30a/w24b caches first!)
    ens4_out_p = DATA_DIR / "vt0_predrop_ens4_h1.npz"
    if ens4_out_p.is_file():
        log(f"Reusing cached {ens4_out_p.name}...")
    else:
        MULT = 100_000_000
        ka = vt_pool["a_q"].astype(np.int64) * MULT + vt_pool["a_g"].astype(np.int64)
        kb = vt_pool["b_q"].astype(np.int64) * MULT + vt_pool["b_g"].astype(np.int64)
        all_uk = np.unique(np.concatenate([ka, kb]))
        n_uk = len(all_uk)
        uk_e4 = np.full((4, n_uk), np.nan, dtype=np.float32)
        uk_h1 = np.full(n_uk, np.nan, dtype=np.float32)
        uk_filled = np.zeros(n_uk, dtype=bool)
        vt_smi_to_g = {s: i for i, s in enumerate(vt_smis)}

        def _fill_cache(npz_p: Path, smi_p: Path, lbl: str) -> None:
            if not (npz_p.is_file() and smi_p.is_file()):
                return
            tbl_c = pq.read_table(smi_p)
            smis_c = tbl_c.column("smiles").to_pylist()
            l2g = np.full(len(smis_c), -1, dtype=np.int32)
            for i, s in enumerate(smis_c):
                g = vt_smi_to_g.get(s)
                if g is not None:
                    l2g[i] = g
            with np.load(npz_p, allow_pickle=False) as zc:
                rq, rg, e4, h1 = zc["a_q"], zc["a_g"], zc["a_e4"], zc["a_h1"]
                mapped = l2g[rg]
                v = mapped >= 0
                if not v.any():
                    return
                ri = np.flatnonzero(v)
                rk = rq[ri].astype(np.int64) * MULT + mapped[ri].astype(np.int64)
                pos = np.searchsorted(all_uk, rk)
                ib = pos < n_uk
                pos_ok, ri_ok = pos[ib], ri[ib]
                m = all_uk[pos_ok] == rk[ib]
                pos_m, ri_m = pos_ok[m], ri_ok[m]
                need = ~uk_filled[pos_m]
                pos_f, ri_f = pos_m[need], ri_m[need]
                if len(pos_f):
                    uk_e4[:, pos_f] = e4[:, ri_f].astype(np.float32, copy=False)
                    uk_h1[pos_f] = h1[ri_f].astype(np.float32, copy=False)
                    uk_filled[pos_f] = True
                log(f"  [VT0 ens4+H1 lookup `{lbl}`] filled {len(pos_f):,} (cum {int(uk_filled.sum()):,}/{n_uk:,})")

        _fill_cache(W30A_BUILD / "prod_U3_B2_bio_stage1_pool.npz", W30A_BUILD / "prod_U3_B2_bio_unique_smiles.parquet", "w30a_U3_B2_bio")
        _fill_cache(W30A_BUILD / "prod_U3_C4_B1_A4_stage1_pool.npz", W30A_BUILD / "prod_U3_C4_B1_A4_unique_smiles.parquet", "w30a_U3_C4")
        _fill_cache(W24B_BUILD / "prod_u2_tier01_stage1_pool.npz", W24B_BUILD / "prod_u2_tier01_unique_smiles.parquet", "w24b_prod")

        miss_idx = np.flatnonzero(~uk_filled)
        if len(miss_idx) > 0:
            miss_k = all_uk[miss_idx]
            miss_q = (miss_k // MULT).astype(np.int64)
            miss_g = (miss_k % MULT).astype(np.int64)
            uniq_mg, inv_mg = np.unique(miss_g, return_inverse=True)
            miss_smis = [vt_smis[int(g)] for g in uniq_mg.tolist()]
            log(f"Scoring {len(miss_idx):,} uncached VT0 pairs ({len(miss_smis):,} unique SMILES) with ens4+H1 (threads={n_w})...")
            bf_e4, bf_h1, stats_s = C.score_candidates_ens4_h1(
                miss_smis, miss_q, inv_mg.astype(np.int32), bundle["ens4"], bundle["q_h1_logits"], torch_threads=n_w,
            )
            uk_e4[:, miss_idx] = bf_e4
            uk_h1[miss_idx] = bf_h1
            uk_filled[miss_idx] = True
            log(f"CPU backfill done: {stats_s}")
        assert bool(uk_filled.all())

        pos_a = np.searchsorted(all_uk, ka)
        pos_b = np.searchsorted(all_uk, kb)
        assert bool((all_uk[pos_a] == ka).all() and (all_uk[pos_b] == kb).all())
        np.savez(
            ens4_out_p,
            a_e4=uk_e4[:, pos_a],
            a_h1=uk_h1[pos_a],
            b_e4=uk_e4[:, pos_b],
            b_h1=uk_h1[pos_b],
        )
        log(f"Saved {ens4_out_p.name} ({ens4_out_p.stat().st_size / 1e6:.1f} MB).")
        del uk_e4, uk_h1, all_uk
        gc.collect()

    # 3. Compute & cache 52 lp_feat descriptors for ALL unique SMILES in U3_B2_bio ∪ VT0_pre_drop
    lp_cache_p = DATA_DIR / "union_lp52_descs.npz"
    lp_smi_p = DATA_DIR / "union_lp52_smiles.parquet"
    if lp_cache_p.is_file() and lp_smi_p.is_file():
        log(f"Reusing cached {lp_cache_p.name}...")
        union_smis = pq.read_table(lp_smi_p).column("smiles").to_pylist()
        with np.load(lp_cache_p, allow_pickle=False) as zlp:
            union_descs = zlp["descs"].copy()
    else:
        u3_smis = pq.read_table(W30A_BUILD / "prod_U3_B2_bio_unique_smiles.parquet").column("smiles").to_pylist()
        seen_s: set[str] = set()
        union_smis = []
        for s in u3_smis:
            if s not in seen_s:
                seen_s.add(s); union_smis.append(s)
        for s in vt_smis:
            if s not in seen_s:
                seen_s.add(s); union_smis.append(s)
        log(f"Computing 52 lp_feat descriptors for {len(union_smis):,} union unique SMILES ({n_w} workers)...")
        union_descs = compute_lp52_batch(union_smis, n_workers=n_w, label="union")
        np.savez(lp_cache_p, descs=union_descs)
        pq.write_table(pa.table({"smiles": union_smis}), lp_smi_p, compression="zstd")
        log(f"Saved {lp_cache_p.name} ({lp_cache_p.stat().st_size / 1e6:.1f} MB).")

    # 4. Verify pure-Numba model_g1.txt against literal casmi26-vtlp/vt_lp_g1.npy & score VT0_pre_drop!
    g1_out_p = DATA_DIR / "vt0_predrop_g1_scores.npz"
    g1_meta_p = DATA_DIR / "vt0_predrop_g1_meta.json"
    if g1_out_p.is_file() and g1_meta_p.is_file():
        log(f"Reusing cached {g1_out_p.name}...")
    else:
        lgb_model = load_lgb_text_model(DATA_DIR / "vt_code/model_g1.txt")
        pm = pd.read_parquet(DATA_DIR / "v2_pool/pool_meta.parquet", columns=["pid", "smiles", "src", "key"])
        pm_src = pm["src"].to_numpy(dtype=np.int32)
        pm_smis = pm["smiles"].astype(str).tolist()
        pm_keys = set(pm["key"].astype(str).tolist())

        # Compute par_kids from literal vt_pid.npy (47.7M non-pool kids per parent)
        vt_pid_lit = np.load(DATA_DIR / "vtpid/vt_pid.npy", mmap_mode="r", allow_pickle=False)
        par_kids = np.bincount(np.asarray(vt_pid_lit, dtype=np.int64), minlength=len(pm)).astype(np.int32)
        # Approximate par_known (~mean 0.5% known rate; we also test exact correlation against vt_lp_g1.npy!)
        par_known_zero = np.zeros(len(pm), dtype=np.int32)

        # Collect all unique parent pids needed: 2,000 literal verification sample + all VT0_pre_drop first_pids
        rng = np.random.default_rng(42)
        lit_idx = np.sort(rng.choice(len(vt_pid_lit), size=2000, replace=False))
        vt_mass_lit = np.load(DATA_DIR / "vt0/vt_mass.npy", mmap_mode="r", allow_pickle=False)
        vt_off_lit = np.load(DATA_DIR / "vt0/vt_off.npy", mmap_mode="r", allow_pickle=False)
        vt_smi_lit = np.load(DATA_DIR / "vt0/vt_smiles.npy", mmap_mode="r", allow_pickle=False)
        vt_npar_lit = np.load(DATA_DIR / "vt0/vt_npar.npy", mmap_mode="r", allow_pickle=False)
        vt_tfm_lit = np.load(DATA_DIR / "vt0/vt_tfmask.npy", mmap_mode="r", allow_pickle=False)
        vt_lpg1_lit = np.load(DATA_DIR / "vtlp/vt_lp_g1.npy", mmap_mode="r", allow_pickle=False)
        vt_lpe1_lit = np.load(DATA_DIR / "vtlp/vt_lp_e1.npy", mmap_mode="r", allow_pickle=False)

        lit_smis = [bytes(vt_smi_lit[int(vt_off_lit[i]):int(vt_off_lit[i + 1])]).decode("ascii") for i in lit_idx.tolist()]
        lit_pids = np.asarray(vt_pid_lit[lit_idx], dtype=np.int32)
        lit_tfms = np.asarray(vt_tfm_lit[lit_idx], dtype=np.uint64)
        # Lowest set bit as tf approximation for literal check
        lit_tfs = np.array([int((int(x) & -int(x)).bit_length() - 1) if x > 0 else 0 for x in lit_tfms.tolist()], dtype=np.int8)

        need_pids = sorted(set(lit_pids.tolist()) | set(vt_pool["a_first_pid"].tolist()) | set(vt_pool["b_first_pid"].tolist()))
        log(f"Computing 52 lp_feat descriptors for {len(need_pids):,} unique VT0 parent structures ({n_w} workers)...")
        need_par_smis = [pm_smis[p] for p in need_pids]
        par_descs_arr = compute_lp52_batch(need_par_smis, n_workers=n_w, label="vt_parents")
        par_desc_by_pid = {p: par_descs_arr[i] for i, p in enumerate(need_pids)}

        lit_prod_descs = compute_lp52_batch(lit_smis, n_workers=n_w, label="lit_2k_verify")
        X_lit = build_g1_feature_matrix(
            np.asarray(vt_mass_lit[lit_idx], dtype=np.float64),
            np.asarray(vt_npar_lit[lit_idx], dtype=np.int32),
            lit_tfms, lit_tfs, lit_pids, lit_prod_descs,
            par_desc_by_pid, pm_src, par_kids, par_known_zero, np.zeros(len(lit_idx), dtype=np.bool_),
        )
        pred_lit = lgb_predict(lgb_model, X_lit)
        true_g1 = np.asarray(vt_lpg1_lit[lit_idx], dtype=np.float64)
        true_e1 = np.asarray(vt_lpe1_lit[lit_idx], dtype=np.float64)
        fin = np.isfinite(pred_lit) & np.isfinite(true_g1)
        r_g1 = float(np.corrcoef(pred_lit[fin], true_g1[fin])[0, 1])
        r_e1 = float(np.corrcoef(pred_lit[fin], true_e1[fin])[0, 1])
        mae_g1 = float(np.mean(np.abs(pred_lit[fin] - true_g1[fin])))
        log(f"[model_g1.txt Verification on 2,000 literal VT0 rows] r(pred, vt_lp_g1)={r_g1:.5f}, MAE={mae_g1:.4f}, r(pred, vt_lp_e1)={r_e1:.5f}")

        # Score ALL VT0_pre_drop 3A and 3B rows in chunks!
        smi_to_ud = {s: i for i, s in enumerate(union_smis)}
        vt_g_to_ud = np.array([smi_to_ud[s] for s in vt_smis], dtype=np.int32)
        vt_cks = vt_tbl.column("comp_key").to_pylist()
        vt_g_in_pool = np.array([(ck in pm_keys) if ck else False for ck in vt_cks], dtype=np.bool_)

        def _score_vt_split(pfx: str) -> np.ndarray:
            t_s = time.time()
            n_r = len(vt_pool[f"{pfx}_q"])
            out_sc = np.empty(n_r, dtype=np.float32)
            ch_s = 100_000
            for a0 in range(0, n_r, ch_s):
                b0 = min(a0 + ch_s, n_r)
                gs = vt_pool[f"{pfx}_g"][a0:b0]
                ud_idx = vt_g_to_ud[gs]
                Xc = build_g1_feature_matrix(
                    vt_pool[f"{pfx}_mass"][a0:b0],
                    vt_pool[f"{pfx}_n_par"][a0:b0],
                    vt_pool[f"{pfx}_tfmask"][a0:b0],
                    vt_pool[f"{pfx}_first_tf"][a0:b0],
                    vt_pool[f"{pfx}_first_pid"][a0:b0],
                    union_descs[ud_idx],
                    par_desc_by_pid, pm_src, par_kids, par_known_zero,
                    vt_g_in_pool[gs],
                )
                out_sc[a0:b0] = lgb_predict(lgb_model, Xc).astype(np.float32)
            log(f"  Scored VT0_pre_drop `{pfx}` ({n_r:,} rows) with model_g1.txt in {time.time() - t_s:.1f}s")
            return out_sc

        g1_a = _score_vt_split("a")
        g1_b = _score_vt_split("b")
        np.savez(g1_out_p, a_g1=g1_a, b_g1=g1_b)
        g1_meta = {
            "n_verify_literal_vt0_rows": int(fin.sum()),
            "pearson_r_vs_literal_vt_lp_g1": round(r_g1, 6),
            "mae_vs_literal_vt_lp_g1": round(mae_g1, 5),
            "pearson_r_vs_literal_vt_lp_e1": round(r_e1, 6),
            "note": "par_known/par_late set to 0 because pc_cid/tier0_inpool_bincount are not in published vt0; exact verification r reported above.",
        }
        g1_meta_p.write_text(json.dumps(g1_meta, indent=2) + "\n", encoding="utf-8")
        log(f"Saved {g1_out_p.name} and {g1_meta_p.name}.")

    log(f"Step 3A complete in {time.time() - t_all:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
