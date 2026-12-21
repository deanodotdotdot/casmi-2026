#!/usr/bin/env python3
"""Step 2 (W19A): Precompute blind query inputs, consensus spectra, production `ens4`
(`lse_v1`) query embeddings, and production `W13-C1 H1` FP5286 query logits for
canonical `boardsim_ac dev_2_3` (`n = 1,175`).

Hard zero-leakage guarantees:
  - 0 CASMI reads (`BAD.assert_no_casmi`).
  - 0 `sealed_1_3` reads (`BAD.validate_split_lock("dev_2_3")` + immediate `filter_manifest_by_split`).
  - 0 `final_slice_t1.txt` overlap (`assert 0`).
  - 0 oracle formula / 0 oracle exact mass:
      * Blind neutral mass `M_q` computed strictly from observed query spectra
        (`median(neutral_mass(precursor_mz, adduct))`).
      * `W13-C1 H1` uses strictly the blind top-1 surviving formula from
        `build/dev04_cube/base_candidates.parquet` (`formula_rank asc, formula_llr_fix3 desc`),
        NEVER the true formula.

Outputs under `build/w19a_mass_vnp/`:
  - `queries_dev23.parquet`
  - `query_consensus.npz` (`allow_pickle=False`)
  - `query_ens4_embs.npz` (`allow_pickle=False`)
  - `query_w13c1_h1.npz` (`allow_pickle=False`)
  - `step2_stats.json`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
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

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.evaluation import boardsim_ac_data as BAD, catalog, judge as J
from pipeline.formula import rules, stage as fstage
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import combiner, contrastive
from pipeline.paths import INPUTS, OUT
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w19a_mass_vnp.step1_build_parents_and_lib import (
    ADDUCT_TO_IDX,
    BIN_SCALE,
    CONSENSUS_ADDUCTS,
    PREC_STRIP_DA,
    TOP_K_PEAKS,
)
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

OUT_DIR = OUT / "w19a_mass_vnp"
W13C1_CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
BASE_CANDS_PQ = INPUTS / "dev04_cube" / "base_candidates.parquet"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_canonical_dev23_manifest() -> pd.DataFrame:
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    man_full = read_board_manifest()
    dev23 = BAD.filter_manifest_by_split(man_full, split="dev_2_3", sealed_confirm_locked=False)
    del man_full
    BAD.assert_no_casmi(dev23["dataset"].astype(str).unique().tolist())
    assert (dev23["board_split"] == "dev_2_3").all(), "LEAK: non-dev_2_3 row survived split filter!"

    prim = (
        dev23[(dev23["in_primary_pool"] == True) & (dev23["is_dev04"] == True)]  # noqa: E712
        .sort_values(["dataset", "molecule_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert len(prim) == 1175, f"Expected canonical n=1,175 dev_2_3 queries, got {len(prim)}"
    assert prim["fold"].astype(str).isin({"0", "1", "2", "3", "4"}).all(), "Unexpected fold in dev_2_3!"

    prot_keys = BAD.load_final_slice_t1_keys()
    all_keys: set[str] = set(prim["primary_key"].astype(str))
    for csv_k in prim["accepted_keys_csv"].astype(str):
        if csv_k:
            all_keys.update(k.strip() for k in csv_k.split(",") if k.strip())
    assert len(all_keys & prot_keys) == 0, "LEAK: final_slice_t1 key in dev_2_3 manifest!"

    prim["query_idx"] = np.arange(len(prim), dtype=np.int32)
    return prim


def attach_blind_top1_formula_and_true_fkeys(prim: pd.DataFrame) -> pd.DataFrame:
    """Attach blind top-1 surviving formula (strictly from `base_candidates.parquet`
    ordered by `formula_rank asc, formula_llr_fix3 desc`) and truth formula_key for
    exact-match evaluation verification ONLY."""
    ds_list = sorted(prim["dataset"].astype(str).unique().tolist())
    BAD.assert_no_casmi(ds_list)
    bc = pq.read_table(
        BASE_CANDS_PQ,
        columns=["dataset", "molecule_id", "formula_key", "formula_rank", "formula_llr_fix3"],
        filters=[("dataset", "in", ds_list)],
    ).to_pandas()
    bc = bc.merge(prim[["dataset", "molecule_id"]], on=["dataset", "molecule_id"], how="inner")
    top_f = (
        bc.sort_values(
            ["dataset", "molecule_id", "formula_rank", "formula_llr_fix3"],
            ascending=[True, True, True, False],
            kind="mergesort",
        )
        .drop_duplicates(["dataset", "molecule_id"], keep="first")
        .reset_index(drop=True)
    )
    fk_arr = top_f["formula_key"].to_numpy(dtype=np.uint64)
    top_f["blind_top1_formula"] = rules.formula_strings(rules.unpack_keys(fk_arr))
    top_f = top_f.rename(
        columns={
            "formula_key": "blind_top1_formula_key",
            "formula_rank": "blind_top1_formula_rank",
        }
    )

    out = prim.merge(
        top_f[["dataset", "molecule_id", "blind_top1_formula", "blind_top1_formula_key", "blind_top1_formula_rank"]],
        on=["dataset", "molecule_id"],
        how="left",
        validate="one_to_one",
    )
    assert out["blind_top1_formula"].notna().all(), "Missing blind top-1 formula on dev_2_3 query!"
    out["blind_top1_formula_key"] = out["blind_top1_formula_key"].astype(np.uint64)
    out["blind_top1_formula_rank"] = out["blind_top1_formula_rank"].astype(np.int32)

    # Also compute true formula_key (for fast exact-match recall verification ONLY, NEVER retrieval!)
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    true_fks: list[int] = []
    plain_iks: list[str] = []
    for smi, fstr in zip(out["primary_smiles"].astype(str), out["formula"].astype(str)):
        fk_val = 0
        ik_val = ""
        mol = VNG._prepare_parent_mol(smi)
        if mol is not None:
            c = VNG._mol_neutral_counts(mol)
            if c is not None:
                fk_val = int(rules.pack_keys(c.reshape(1, -1))[0])
            try:
                ik_val = Chem.MolToInchiKey(mol)[:14]
            except Exception:
                ik_val = ""
        if fk_val == 0 and fstr:
            parsed = rules.parse_formula(fstr)
            if parsed is not None:
                fk_val = int(rules.pack_keys(parsed.reshape(1, -1))[0])
        true_fks.append(fk_val)
        plain_iks.append(ik_val)
    out["true_formula_key"] = np.asarray(true_fks, dtype=np.uint64)
    out["primary_plain_ik14"] = plain_iks
    return out


def load_query_spectra_up16(prim: pd.DataFrame) -> list[dict[str, Any]]:
    """Load exact `up_to_16_spectra` scans (`conditional=True` for TIMS-Bench),
    matching production `0.501` `lse_v1` evaluation."""
    pair_to_qi = {
        (str(d), str(m)): int(qi)
        for d, m, qi in zip(prim["dataset"], prim["molecule_id"], prim["query_idx"])
    }
    scans: list[dict[str, Any]] = []
    for ds in sorted(prim["dataset"].astype(str).unique().tolist()):
        BAD.assert_no_casmi([ds])
        ids = sorted(prim.loc[prim["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        p16 = catalog.query_path(ds, "up_to_16_spectra", conditional=(ds == "timsbench_plant_standards"))
        BAD.assert_no_casmi([p16])
        cols = [
            "molecule_id",
            "spectrum_id",
            "adduct",
            "precursor_mz",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "instrument_type",
            "collision_energy_ev",
            "ionization_mode",
        ]
        qdf = pq.read_table(p16, columns=cols, filters=[("molecule_id", "in", ids)]).to_pandas()
        qdf = qdf.sort_values(["molecule_id", "spectrum_id"], kind="mergesort").reset_index(drop=True)

        for r in qdf.itertuples(index=False):
            mid = str(r.molecule_id)
            qi = pair_to_qi[(ds, mid)]
            ad = norm_adduct(r.adduct)
            if ad not in ADDUCTS:
                continue
            try:
                pmz = float(r.precursor_mz)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(pmz) and pmz > 0.0):
                continue
            mz_a = np.asarray(r.ms2_mzs if r.ms2_mzs is not None else [], dtype=np.float64)
            it_a = np.asarray(r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [], dtype=np.float64)
            ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
            mz_a, it_a = mz_a[ok], it_a[ok]
            if len(mz_a) > 1 and (np.diff(mz_a) < 0.0).any():
                o = np.argsort(mz_a, kind="stable")
                mz_a, it_a = mz_a[o], it_a[o]
            scans.append(
                {
                    "query_idx": qi,
                    "dataset": ds,
                    "molecule_id": mid,
                    "spectrum_id": str(r.spectrum_id),
                    "adduct": ad,
                    "precursor_mz": pmz,
                    "neutral_mass": float(fstage.neutral_mass(pmz, ad)),
                    "mz": mz_a,
                    "it": it_a,
                    "instrument_type": r.instrument_type,
                    "collision_energy_ev": r.collision_energy_ev,
                    "ionization_mode": r.ionization_mode,
                }
            )
    # Sort strictly by (query_idx, spectrum_id) so each query's scans are contiguous
    scans.sort(key=lambda s: (s["query_idx"], s["spectrum_id"]))
    return scans


def compute_blind_masses_and_consensus(
    prim: pd.DataFrame,
    scans: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    n_q = len(prim)
    nm_by_q: list[list[float]] = [[] for _ in range(n_q)]
    bins_acc: dict[tuple[int, int], dict[int, float]] = {}
    precs_acc: dict[tuple[int, int], list[float]] = defaultdict(list)

    for s in scans:
        qi = int(s["query_idx"])
        nm = float(s["neutral_mass"])
        if math.isfinite(nm) and nm > 0.0:
            nm_by_q[qi].append(nm)
        aid = ADDUCT_TO_IDX.get(s["adduct"])
        if aid is None:
            continue
        pmz = float(s["precursor_mz"])
        mz_a = s["mz"]
        it_a = s["it"]
        if len(mz_a) == 0:
            continue
        ok = mz_a < (pmz - PREC_STRIP_DA)
        if not ok.any():
            continue
        mz_f = mz_a[ok]
        w = np.sqrt(it_a[ok])
        wn = float(np.linalg.norm(w))
        if not math.isfinite(wn) or wn <= 0.0:
            continue
        w /= wn
        b_ids = np.rint(mz_f * BIN_SCALE).astype(np.int64)
        kp = (qi, aid)
        d = bins_acc.get(kp)
        if d is None:
            d = {}
            bins_acc[kp] = d
        for bi, wi in zip(b_ids.tolist(), w.tolist()):
            d[bi] = d.get(bi, 0.0) + wi
        precs_acc[kp].append(pmz)

    blind_mq = np.empty(n_q, dtype=np.float64)
    n_specs = np.empty(n_q, dtype=np.int32)
    for qi in range(n_q):
        nms = nm_by_q[qi]
        assert len(nms) > 0, f"Query {qi} has zero usable neutral mass spectra!"
        blind_mq[qi] = float(np.median(nms))
        n_specs[qi] = len(nms)

    out_df = prim.copy()
    out_df["blind_neutral_mass"] = blind_mq
    out_df["n_up16_spectra"] = n_specs
    # Diagnostic only: signed ppm error of true mass relative to blind M_q
    true_m = out_df["exact_mass"].to_numpy(dtype=np.float64)
    rel_ppm = (true_m - blind_mq) / blind_mq * 1e6

    # Build compact CSR query_consensus.npz
    sorted_pairs = sorted(bins_acc.keys())
    n_entries = len(sorted_pairs)
    entry_query_idx = np.empty(n_entries, dtype=np.int32)
    entry_adduct_id = np.empty(n_entries, dtype=np.uint8)
    entry_prec_mz = np.empty(n_entries, dtype=np.float64)
    entry_n_spec = np.empty(n_entries, dtype=np.int32)
    query_offsets = np.zeros(n_q + 1, dtype=np.int64)
    peak_offsets = np.empty(n_entries + 1, dtype=np.int64)
    mz_chunks: list[np.ndarray] = []
    it_chunks: list[np.ndarray] = []
    p_cur = 0

    for ei, (qi, aid) in enumerate(sorted_pairs):
        entry_query_idx[ei] = qi
        entry_adduct_id[ei] = aid
        query_offsets[qi + 1] += 1
        ps = precs_acc[(qi, aid)]
        entry_prec_mz[ei] = float(np.median(ps))
        entry_n_spec[ei] = len(ps)

        d = bins_acc[(qi, aid)]
        if len(d) > TOP_K_PEAKS:
            items = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_K_PEAKS]
            items.sort(key=lambda kv: kv[0])
        else:
            items = sorted(d.items(), key=lambda kv: kv[0])
        bmz = np.array([b / BIN_SCALE for b, _ in items], dtype=np.float32)
        bit = np.array([v for _, v in items], dtype=np.float32)
        norm = float(np.linalg.norm(bit))
        if norm > 0.0:
            bit /= np.float32(norm)
        peak_offsets[ei] = p_cur
        p_cur += len(bmz)
        mz_chunks.append(bmz)
        it_chunks.append(bit)

    peak_offsets[n_entries] = p_cur
    np.cumsum(query_offsets, out=query_offsets)
    peak_mz = np.concatenate(mz_chunks) if mz_chunks else np.zeros(0, dtype=np.float32)
    peak_it = np.concatenate(it_chunks) if it_chunks else np.zeros(0, dtype=np.float32)
    adducts_arr = np.array([a.encode("ascii") for a in CONSENSUS_ADDUCTS], dtype="|S16")

    out_npz = OUT_DIR / "query_consensus.npz"
    np.savez_compressed(
        out_npz,
        adduct_names=adducts_arr,
        query_offsets=query_offsets,
        entry_query_idx=entry_query_idx,
        entry_adduct_id=entry_adduct_id,
        entry_prec_mz=entry_prec_mz,
        entry_n_spec=entry_n_spec,
        peak_offsets=peak_offsets,
        peak_mz=peak_mz,
        peak_it=peak_it,
    )
    with np.load(out_npz, allow_pickle=False) as chk:
        assert len(chk["peak_mz"]) == p_cur

    n_q_with_cons = int((np.diff(query_offsets) > 0).sum())
    per_ds_ppm: dict[str, Any] = {}
    for ds in sorted(out_df["dataset"].unique()):
        m_ds = (out_df["dataset"] == ds).to_numpy()
        e_ds = rel_ppm[m_ds]
        per_ds_ppm[ds] = {
            "n": int(m_ds.sum()),
            "median_ppm_true_minus_blind": round(float(np.median(e_ds)), 3),
            "q05": round(float(np.quantile(e_ds, 0.05)), 3),
            "q10": round(float(np.quantile(e_ds, 0.10)), 3),
            "q90": round(float(np.quantile(e_ds, 0.90)), 3),
            "q95": round(float(np.quantile(e_ds, 0.95)), 3),
            "cov_m5_p4": round(float(((e_ds >= -5.0) & (e_ds <= 4.0)).mean()), 4),
            "cov_m5_p5": round(float(((e_ds >= -5.0) & (e_ds <= 5.0)).mean()), 4),
            "cov_m6_p5": round(float(((e_ds >= -6.0) & (e_ds <= 5.0)).mean()), 4),
            "cov_m6_p6": round(float(((e_ds >= -6.0) & (e_ds <= 6.0)).mean()), 4),
        }

    stats = {
        "n_queries": int(n_q),
        "n_up16_scans": int(len(scans)),
        "n_queries_with_consensus": int(n_q_with_cons),
        "n_consensus_entries": int(n_entries),
        "n_consensus_peaks": int(p_cur),
        "overall_ppm_true_minus_blind": {
            "median": round(float(np.median(rel_ppm)), 3),
            "q05": round(float(np.quantile(rel_ppm, 0.05)), 3),
            "q10": round(float(np.quantile(rel_ppm, 0.10)), 3),
            "q90": round(float(np.quantile(rel_ppm, 0.90)), 3),
            "q95": round(float(np.quantile(rel_ppm, 0.95)), 3),
            "cov_m5_p4": round(float(((rel_ppm >= -5.0) & (rel_ppm <= 4.0)).mean()), 4),
            "cov_m5_p5": round(float(((rel_ppm >= -5.0) & (rel_ppm <= 5.0)).mean()), 4),
            "cov_m6_p5": round(float(((rel_ppm >= -6.0) & (rel_ppm <= 5.0)).mean()), 4),
            "cov_m6_p6": round(float(((rel_ppm >= -6.0) & (rel_ppm <= 6.0)).mean()), 4),
        },
        "per_dataset_ppm": per_ds_ppm,
        "seconds": round(time.time() - t0, 2),
    }
    log(
        f"Saved {out_npz.name}: {n_q_with_cons}/{n_q} queries with consensus spectra "
        f"({n_entries:,} entries, {p_cur:,} peaks); overall cov [-5,+4]={stats['overall_ppm_true_minus_blind']['cov_m5_p4']:.4f}, "
        f"[-5,+5]={stats['overall_ppm_true_minus_blind']['cov_m5_p5']:.4f}"
    )
    return out_df, stats


def precompute_ens4_query_embeddings(
    scans: list[dict[str, Any]],
    n_queries: int,
    *,
    threads: int = 16,
) -> dict[str, Any]:
    """Encode all query scans across all 4 production `ens4` checkpoints using
    exact `lse_v1` adduct weights (`formate_equal`, `unknown=0.5`, `tau=0.10`)."""
    t0 = time.time()
    torch.set_num_threads(threads)
    wset = combiner.resolve(J.ENS4_WEIGHT_SET)
    files = list(wset["ranker_files"])
    shas = list(wset["ranker_sha256s"])
    lse_cfg = contrastive.lse_v1_params("lse_v1")

    mzs = [s["mz"] for s in scans]
    its = [s["it"] for s in scans]
    precs = [s["precursor_mz"] for s in scans]
    adducts = [s["adduct"] for s in scans]
    insts = [s["instrument_type"] for s in scans]
    eners = [s["collision_energy_ev"] for s in scans]

    spec_mol = np.array([s["query_idx"] for s in scans], dtype=np.int32)
    spec_has_peaks = np.array([len(s["mz"]) > 0 for s in scans], dtype=bool)
    spec_weight = contrastive.adduct_weights(
        adducts,
        table=str(lse_cfg["adduct_weights"]),
        default=float(lse_cfg["unknown_adduct_weight"]),
    ).astype(np.float32)

    mol_spec_offsets = np.zeros(n_queries + 1, dtype=np.int64)
    np.add.at(mol_spec_offsets[1:], spec_mol, 1)
    np.cumsum(mol_spec_offsets, out=mol_spec_offsets)

    q_embs = np.empty((len(files), len(scans), 1024), dtype=np.float32)
    spec_finite = np.empty((len(files), len(scans)), dtype=bool)
    per_ckpt_secs: dict[str, float] = {}

    for ci, (fn, sha) in enumerate(zip(files, shas)):
        tc = time.time()
        rk = contrastive.Ranker(
            RANKER_DIR / fn,
            threads=threads,
            expected_sha256=sha,
            device="cpu",
            log=log,
        )
        vecs = rk.embed_spectra(mzs, its, precs, adducts, insts, eners, batch_size=128)
        q_embs[ci] = vecs
        fin = np.isfinite(vecs).all(axis=1)
        spec_finite[ci] = fin
        per_ckpt_secs[fn] = round(time.time() - tc, 2)
        log(f"  ens4[{ci}] {fn}: embedded {len(scans):,} scans in {per_ckpt_secs[fn]}s (finite={int(fin.sum())}/{len(scans)})")
        del rk

    # Verify every query has >=1 finite spectrum on every checkpoint
    n_missing_q = 0
    for qi in range(n_queries):
        a, b = int(mol_spec_offsets[qi]), int(mol_spec_offsets[qi + 1])
        if b <= a or not all(spec_finite[ci, a:b].any() for ci in range(len(files))):
            n_missing_q += 1
    assert n_missing_q == 0, f"{n_missing_q} queries lack finite ens4 embeddings!"

    out_npz = OUT_DIR / "query_ens4_embs.npz"
    np.savez_compressed(
        out_npz,
        q_embs=q_embs,
        spec_mol=spec_mol,
        spec_weight=spec_weight,
        spec_has_peaks=spec_has_peaks,
        spec_finite=spec_finite,
        mol_spec_offsets=mol_spec_offsets,
        lse_tau=np.float64(lse_cfg["ens4_tau"]),
        ranker_files=np.array([f.encode("ascii") for f in files], dtype="|S64"),
        ranker_sha256s=np.array([h.encode("ascii") for h in shas], dtype="|S64"),
    )
    with np.load(out_npz, allow_pickle=False) as chk:
        assert chk["q_embs"].shape == (4, len(scans), 1024)

    stats = {
        "ranker_files": files,
        "lse_tau": float(lse_cfg["ens4_tau"]),
        "adduct_weights": str(lse_cfg["adduct_weights"]),
        "unknown_adduct_weight": float(lse_cfg["unknown_adduct_weight"]),
        "n_scans": int(len(scans)),
        "n_queries": int(n_queries),
        "n_queries_missing_emb": int(n_missing_q),
        "per_ckpt_seconds": per_ckpt_secs,
        "npz_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
        "seconds": round(time.time() - t0, 2),
    }
    log(f"Saved {out_npz.name} ({stats['npz_mb']} MB) in {stats['seconds']}s")
    return stats


def precompute_w13c1_h1_logits(
    prim: pd.DataFrame,
    scans: list[dict[str, Any]],
    *,
    threads: int = 16,
) -> dict[str, Any]:
    """Compute production `W13-C1 H1` FP5286 query logits using strictly the blind
    top-1 surviving formula from `base_candidates.parquet` and `formate_equal` weights."""
    t0 = time.time()
    torch.set_num_threads(threads)
    n_q = len(prim)
    lse_cfg = contrastive.lse_v1_params("lse_v1")

    mol_specs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in scans:
        mol_specs[int(s["query_idx"])].append(
            {
                "mzs": s["mz"],
                "intensities": s["it"],
                "precursor_mz": float(s["precursor_mz"]),
                "adduct": s["adduct"],
                "polarity": s["ionization_mode"],
                "collision_energy_ev": s["collision_energy_ev"],
            }
        )
    # Strictly BLIND top-1 surviving formula (NEVER true formula!)
    mol_formulas = {
        int(qi): str(f)
        for qi, f in zip(prim["query_idx"], prim["blind_top1_formula"])
    }

    sr = SubformulaRankerScorer(W13C1_CKPT, device="cpu", spec_batch_size=128, use_amp=False)
    enc = sr.encode_molecule_spectra(
        mol_specs,
        mol_formulas,
        infer_missing_adduct=True,
        adduct_weights_table=str(lse_cfg["adduct_weights"]),
        unknown_adduct_weight=float(lse_cfg["unknown_adduct_weight"]),
    )
    fp_logits = np.zeros((n_q, 5286), dtype=np.float64)
    valid = np.zeros(n_q, dtype=bool)
    for qi in range(n_q):
        item = enc.get(qi)
        if item is not None:
            v = np.asarray(item["mean_fp_logits"], dtype=np.float64)
            if v.shape == (5286,) and np.isfinite(v).all():
                fp_logits[qi] = v
                valid[qi] = True

    n_valid = int(valid.sum())
    assert n_valid == n_q, f"Expected all {n_q} queries to have finite W13-C1 H1 logits, got {n_valid}"

    out_npz = OUT_DIR / "query_w13c1_h1.npz"
    np.savez_compressed(out_npz, fp_logits=fp_logits, valid=valid)
    with np.load(out_npz, allow_pickle=False) as chk:
        assert chk["fp_logits"].shape == (n_q, 5286)

    # Diagnostic only: how often blind top-1 surviving formula happened to equal true formula
    n_top1_eq_true = int((prim["blind_top1_formula"].astype(str) == prim["formula"].astype(str)).sum())
    stats = {
        "checkpoint": str(W13C1_CKPT),
        "formula_source": "blind_top1_surviving_from_base_candidates",
        "adduct_weights": str(lse_cfg["adduct_weights"]),
        "unknown_adduct_weight": float(lse_cfg["unknown_adduct_weight"]),
        "n_queries": int(n_q),
        "n_valid_fp_logits": int(n_valid),
        "diagnostic_blind_top1_matches_true_formula": int(n_top1_eq_true),
        "diagnostic_blind_top1_formula_acc": round(n_top1_eq_true / max(1, n_q), 4),
        "npz_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
        "seconds": round(time.time() - t0, 2),
    }
    log(
        f"Saved {out_npz.name}: {n_valid}/{n_q} finite FP5286 logits ({stats['npz_mb']} MB) in {stats['seconds']}s "
        f"(diag blind top-1 formula acc={n_top1_eq_true}/{n_q})"
    )
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prim = load_canonical_dev23_manifest()
    prim = attach_blind_top1_formula_and_true_fkeys(prim)
    log(f"Loaded canonical boardsim_ac dev_2_3 manifest: n={len(prim)} queries across {prim['dataset'].value_counts().to_dict()}")

    scans = load_query_spectra_up16(prim)
    log(f"Loaded {len(scans):,} up_to_16 query spectra for {len(prim)} queries")

    prim, cons_stats = compute_blind_masses_and_consensus(prim, scans)
    q_pq = OUT_DIR / "queries_dev23.parquet"
    pq.write_table(pa.Table.from_pandas(prim, preserve_index=False), q_pq, compression="zstd")
    log(f"Saved {q_pq.name} ({len(prim)} rows)")

    ens4_stats = precompute_ens4_query_embeddings(scans, len(prim), threads=args.threads)
    w13_stats = precompute_w13c1_h1_logits(prim, scans, threads=args.threads)

    summary = {
        "schema_version": "w19a_step2_stats/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_used": 0,
        "final_slice_t1_overlap": 0,
        "oracle_formula_used": False,
        "oracle_mass_used": False,
        "n_queries": int(len(prim)),
        "counts_by_dataset": {str(k): int(v) for k, v in prim["dataset"].value_counts().items()},
        "counts_by_stratum_source": {str(k): int(v) for k, v in prim["stratum_source"].value_counts().items()},
        "counts_by_fold": {str(k): int(v) for k, v in prim["fold"].value_counts().items()},
        "blind_mass_and_consensus": cons_stats,
        "ens4": ens4_stats,
        "w13c1_h1": w13_stats,
        "total_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "step2_stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"Step 2 COMPLETE in {summary['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
