#!/usr/bin/env python3
"""Step 1 (W19A): Build leak-free clean parent pool, COCONUT->COCONUT rxn log-odds,
and compact CSR consensus library spectra (`allow_pickle=False`).

Hard zero-leakage guarantees:
  - 0 CASMI reads (`BAD.assert_no_casmi`).
  - 0 `sealed_1_3` reads.
  - 0 `final_slice_t1.txt` / protected keys (`BAD.load_final_slice_t1_keys()`, 579 keys)
    in BOTH `clean_parents.parquet` (checked on `comp_key` and `ik14`) and
    `lib_consensus.npz`.
  - Empirical reaction log-odds computed strictly on COCONUT->COCONUT transitions
    (5,000 sampled clean COCONUT parents; zero eval reads).

Outputs under `build/w19a_mass_vnp/`:
  - `clean_parents.parquet`
  - `rxn_logodds.json`
  - `lib_consensus.npz` (`allow_pickle=False`)
  - `step1_stats.json`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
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

from clean.adducts import norm_adduct
from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.paths import INPUTS, OUT

COCO_PARQUET = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
OUT_DIR = OUT / "w19a_mass_vnp"

# Canonical adducts for consensus library spectra ([M+FA-H]- normalizes to [M+CH2O2-H]-).
# Includes [M+K]+ and [M+Cl]- (<1.5 MB extra) to cover alkali/chloride timsTOF scans too.
CONSENSUS_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M+CH2O2-H]-",
    "[M+K]+",
    "[M+Cl]-",
)
ADDUCT_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(CONSENSUS_ADDUCTS)}

MIN_PARENT_MASS = 50.0
MAX_PARENT_MASS = 2000.0
TOP_K_PEAKS = 60
BIN_SCALE = 100.0  # 0.01 Da bins
PREC_STRIP_DA = 1.5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Worker: validate combined.parquet unique structures -> exact neutral fk + mass
# ---------------------------------------------------------------------------

def _validate_combined_chunk(
    rows: list[tuple[str, str, str]],
) -> list[tuple[str, str, str, int, float]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str, str, int, float]] = []
    for mk, ik14, smi in rows:
        if not smi or not mk or "." in smi:
            continue
        mol = VNG._prepare_parent_mol(smi)
        if mol is None:
            continue
        counts = VNG._mol_neutral_counts(mol)
        if counts is None or not rules.valid(counts.reshape(1, -1))[0]:
            continue
        fk = int(rules.pack_keys(counts.reshape(1, -1))[0])
        mass = float(rules.mass_of(counts.reshape(1, -1))[0])
        if not (MIN_PARENT_MASS <= mass <= MAX_PARENT_MASS):
            continue
        if not VNG._is_simulable_mol(mol):
            continue
        # Plain IK14 fallback from RDKit if missing
        ik = ik14 if (isinstance(ik14, str) and len(ik14) == 14) else ""
        if not ik:
            try:
                ik = Chem.MolToInchiKey(mol)[:14]
            except Exception:
                ik = mk
        out.append((mk, ik, smi, fk, mass))
    return out


def build_clean_parents(
    prot_keys: frozenset[str],
    *,
    n_workers: int = 16,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    BAD.assert_no_casmi([COCO_PARQUET, COMBINED_PARQUET])
    log("Loading COCONUT 2.0 unmeasured parents...")
    coco = pq.read_table(
        COCO_PARQUET,
        columns=["ik14", "smiles", "formula_key", "polarity"],
    ).to_pandas()
    coco = coco[coco["polarity"] == "pos"].drop_duplicates("ik14", keep="first").reset_index(drop=True)
    n_coco_raw = len(coco)

    # Exact neutral monoisotopic mass from neutral formula_key (fixes +1.007 Da charged-cation offsets!)
    coco_fk = coco["formula_key"].to_numpy(dtype=np.uint64)
    coco_mass = rules.mass_of(rules.unpack_keys(coco_fk)).astype(np.float64)
    coco_smis = coco["smiles"].astype(str).tolist()
    coco_ik14 = coco["ik14"].astype(str).tolist()

    log(f"Computing exact competition_keys for {n_coco_raw:,} COCONUT parents ({n_workers} C++ threads)...")
    t_ck = time.time()
    coco_ck_raw = fast_chem.batch_competition_keys(coco_smis, n_threads=n_workers)
    n_coco_ck_none = sum(1 for x in coco_ck_raw if not x)
    coco_ck = [ck if ck else ik for ck, ik in zip(coco_ck_raw, coco_ik14)]
    log(f"  computed {n_coco_raw:,} COCONUT comp_keys in {time.time() - t_ck:.1f}s (fallback_to_ik14={n_coco_ck_none})")

    coco_df = pd.DataFrame(
        {
            "comp_key": coco_ck,
            "ik14": coco_ik14,
            "smiles": coco_smis,
            "formula_key": coco_fk,
            "exact_mass": coco_mass,
            "in_coconut": True,
            "in_lib": False,
        }
    )
    # Exclude protected keys on BOTH comp_key and ik14
    coco_banned = coco_df["comp_key"].isin(prot_keys) | coco_df["ik14"].isin(prot_keys)
    n_coco_banned = int(coco_banned.sum())
    coco_df = coco_df.loc[~coco_banned].drop_duplicates("comp_key", keep="first").reset_index(drop=True)
    log(f"  clean COCONUT unique comp_keys: {len(coco_df):,} (dropped protected={n_coco_banned})")

    log("Loading unique structures from build/clean/combined.parquet...")
    comb_raw = pq.read_table(
        COMBINED_PARQUET,
        columns=["molecule_key", "inchikey14", "normalized_smiles"],
    ).to_pandas()
    # Filter protected keys BEFORE deduplicating so no protected alias slips in
    comb_ok = (
        comb_raw["molecule_key"].notna()
        & comb_raw["normalized_smiles"].notna()
        & (~comb_raw["molecule_key"].astype(str).isin(prot_keys))
        & (~comb_raw["inchikey14"].astype(str).isin(prot_keys))
    )
    n_comb_prot_rows = int((~comb_ok).sum())
    comb_u = (
        comb_raw.loc[comb_ok, ["molecule_key", "inchikey14", "normalized_smiles"]]
        .drop_duplicates("molecule_key", keep="first")
        .reset_index(drop=True)
    )
    del comb_raw
    n_comb_u = len(comb_u)
    log(f"  validating {n_comb_u:,} unique combined.parquet structures on {n_workers} workers...")

    pairs = list(
        zip(
            comb_u["molecule_key"].astype(str).tolist(),
            comb_u["inchikey14"].astype(str).tolist(),
            comb_u["normalized_smiles"].astype(str).tolist(),
        )
    )
    chunk_sz = max(1, (len(pairs) + n_workers * 8 - 1) // (n_workers * 8))
    chunks = [pairs[i : i + chunk_sz] for i in range(0, len(pairs), chunk_sz)]
    valid_comb: list[tuple[str, str, str, int, float]] = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn")) as ex:
        for res in ex.map(_validate_combined_chunk, chunks):
            valid_comb.extend(res)

    comb_df = pd.DataFrame(
        valid_comb,
        columns=["comp_key", "ik14", "smiles", "formula_key", "exact_mass"],
    )
    comb_df["formula_key"] = comb_df["formula_key"].astype(np.uint64)
    comb_df["exact_mass"] = comb_df["exact_mass"].astype(np.float64)
    comb_df["in_coconut"] = False
    comb_df["in_lib"] = True
    # Double-check protected exclusion after RDKit IK14 recomputation
    comb_banned = comb_df["comp_key"].isin(prot_keys) | comb_df["ik14"].isin(prot_keys)
    n_comb_banned_post = int(comb_banned.sum())
    comb_df = comb_df.loc[~comb_banned].drop_duplicates("comp_key", keep="first").reset_index(drop=True)
    log(f"  clean combined valid structures: {len(comb_df):,} / {n_comb_u:,} (post-dropped protected={n_comb_banned_post})")

    # Union & deduplicate by comp_key, preferring COCONUT SMILES when present
    lib_comp_set = set(comb_df["comp_key"].tolist())
    coco_comp_set = set(coco_df["comp_key"].tolist())
    overlap_set = coco_comp_set & lib_comp_set

    coco_df["in_lib"] = coco_df["comp_key"].isin(lib_comp_set)
    comb_only = comb_df.loc[~comb_df["comp_key"].isin(coco_comp_set)].copy()

    parents = pd.concat([coco_df, comb_only], ignore_index=True)
    parents = parents.sort_values(["exact_mass", "comp_key"], kind="mergesort").reset_index(drop=True)

    # Hard zero-leakage assertions
    assert len(parents) == parents["comp_key"].nunique(), "Duplicate comp_key in clean_parents!"
    assert int(parents["comp_key"].isin(prot_keys).sum()) == 0, "LEAK: protected comp_key in clean_parents!"
    assert int(parents["ik14"].isin(prot_keys).sum()) == 0, "LEAK: protected ik14 in clean_parents!"

    out_pq = OUT_DIR / "clean_parents.parquet"
    pq.write_table(
        pa.Table.from_pandas(parents, preserve_index=False),
        out_pq,
        compression="zstd",
    )
    sz_mb = out_pq.stat().st_size / (1024 * 1024)
    stats = {
        "n_coconut_raw": int(n_coco_raw),
        "n_coconut_clean": int(len(coco_df)),
        "n_coconut_ck_fallback": int(n_coco_ck_none),
        "n_coconut_dropped_protected": int(n_coco_banned),
        "n_combined_unique_raw": int(n_comb_u),
        "n_combined_valid": int(len(comb_df)),
        "n_combined_dropped_protected_rows": int(n_comb_prot_rows),
        "n_combined_dropped_protected_post": int(n_comb_banned_post),
        "n_overlap_coco_lib": int(len(overlap_set)),
        "n_total_clean_parents": int(len(parents)),
        "n_in_coconut": int(parents["in_coconut"].sum()),
        "n_in_lib": int(parents["in_lib"].sum()),
        "final_slice_t1_overlap_comp_key": 0,
        "final_slice_t1_overlap_ik14": 0,
        "parquet_bytes": int(out_pq.stat().st_size),
        "parquet_mb": round(sz_mb, 2),
        "seconds": round(time.time() - t0, 2),
    }
    log(
        f"Saved {out_pq.name}: {len(parents):,} clean parents "
        f"(coco={stats['n_in_coconut']:,}, lib={stats['n_in_lib']:,}, overlap={len(overlap_set):,}), "
        f"{sz_mb:.2f} MB in {stats['seconds']}s"
    )
    return parents, stats


# ---------------------------------------------------------------------------
# Worker: empirical COCONUT->COCONUT reaction route log-odds (zero eval reads)
# ---------------------------------------------------------------------------

_COCO_KEY_SET: frozenset[str] = frozenset()


def _init_logodds_worker(coco_keys: frozenset[str]) -> None:
    global _COCO_KEY_SET
    _COCO_KEY_SET = coco_keys


def _logodds_worker(chunk: list[tuple[str, int]]) -> dict[str, tuple[int, int, int]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    rxns = VNG.CURATED_REACTIONS
    deltas = [np.asarray(r.delta, dtype=np.int64) for r in rxns]
    coco_keys = _COCO_KEY_SET

    fired = [0] * len(rxns)
    n_prod = [0] * len(rxns)
    n_hit = [0] * len(rxns)

    for smi, fk in chunk:
        pmol = VNG._prepare_parent_mol(smi)
        if pmol is None:
            continue
        pc = rules.unpack_keys([fk])[0]
        for ri, r in enumerate(rxns):
            tc = pc + deltas[ri]
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue
            prods = VNG.apply_reaction_to_mol(pmol, r, tc, max_products=16)
            if not prods:
                continue
            fired[ri] += 1
            n_prod[ri] += len(prods)
            for psmi in prods:
                m = Chem.MolFromSmiles(psmi)
                if m is None:
                    continue
                try:
                    pik = Chem.MolToInchiKey(m)[:14]
                except Exception:
                    continue
                if pik in coco_keys:
                    n_hit[ri] += 1

    return {rxns[i].name: (fired[i], n_prod[i], n_hit[i]) for i in range(len(rxns))}


def compute_rxn_logodds(
    parents: pd.DataFrame,
    *,
    n_sample: int = 5000,
    seed: int = 20261212,
    n_workers: int = 16,
) -> dict[str, Any]:
    t0 = time.time()
    coco_only = parents.loc[parents["in_coconut"] == True].reset_index(drop=True)  # noqa: E712
    coco_keys = frozenset(coco_only["ik14"].tolist()) | frozenset(coco_only["comp_key"].tolist())

    rng = np.random.default_rng(seed)
    n_take = min(n_sample, len(coco_only))
    sel = rng.choice(len(coco_only), size=n_take, replace=False)
    sel.sort()
    sampled = list(
        zip(
            coco_only["smiles"].iloc[sel].tolist(),
            coco_only["formula_key"].iloc[sel].to_numpy(dtype=np.uint64).tolist(),
        )
    )
    log(f"Computing empirical COCONUT->COCONUT rxn log-odds on {n_take:,} sampled clean COCONUT parents ({n_workers} workers)...")

    chunk_sz = max(1, (len(sampled) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [sampled[i : i + chunk_sz] for i in range(0, len(sampled), chunk_sz)]
    totals: dict[str, list[int]] = {r.name: [0, 0, 0] for r in VNG.CURATED_REACTIONS}
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=get_context("fork"),
        initializer=_init_logodds_worker,
        initargs=(coco_keys,),
    ) as ex:
        for part in ex.map(_logodds_worker, chunks):
            for rname, (f_c, p_c, h_c) in part.items():
                totals[rname][0] += f_c
                totals[rname][1] += p_c
                totals[rname][2] += h_c

    tot_prods = sum(v[1] for v in totals.values())
    tot_hits = sum(v[2] for v in totals.values())
    p_bg = (tot_hits + 1.0) / (tot_prods + 2.0)
    logit_bg = math.log(p_bg / max(1e-12, 1.0 - p_bg))

    per_rxn: dict[str, Any] = {}
    logodds_map: dict[str, float] = {}
    for r in VNG.CURATED_REACTIONS:
        f_c, p_c, h_c = totals[r.name]
        p_r = (h_c + 1.0) / (p_c + 2.0)
        raw_lo = math.log(p_r / max(1e-12, 1.0 - p_r))
        centered_lo = raw_lo - logit_bg
        logodds_map[r.name] = round(centered_lo, 6)
        per_rxn[r.name] = {
            "category": r.category,
            "n_parents_fired": int(f_c),
            "n_products": int(p_c),
            "n_coco_hits": int(h_c),
            "hit_rate": round(h_c / max(1, p_c), 6),
            "smoothed_rate": round(p_r, 6),
            "raw_logodds": round(raw_lo, 6),
            "logodds": round(centered_lo, 6),
        }

    payload = {
        "schema_version": "w19a_rxn_logodds/v1",
        "seed": int(seed),
        "n_coconut_parents_pool": int(len(coco_only)),
        "n_sampled_parents": int(n_take),
        "total_products": int(tot_prods),
        "total_coco_hits": int(tot_hits),
        "background_hit_rate": round(p_bg, 6),
        "background_logit": round(logit_bg, 6),
        "seconds": round(time.time() - t0, 2),
        "logodds": logodds_map,
        "reactions": per_rxn,
    }
    out_json = OUT_DIR / "rxn_logodds.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    top5 = sorted(logodds_map.items(), key=lambda kv: -kv[1])[:5]
    bot5 = sorted(logodds_map.items(), key=lambda kv: kv[1])[:5]
    log(
        f"Saved {out_json.name}: total_prods={tot_prods:,}, coco_hits={tot_hits:,} "
        f"({100 * tot_hits / max(1, tot_prods):.2f}%), {payload['seconds']}s"
    )
    log(f"  top-5 rxn logodds: {top5}")
    log(f"  bot-5 rxn logodds: {bot5}")
    return payload


# ---------------------------------------------------------------------------
# Consensus library spectra builder (`lib_consensus.npz`, allow_pickle=False)
# ---------------------------------------------------------------------------

def build_lib_consensus(
    prot_keys: frozenset[str],
    valid_lib_comp_keys: set[str],
) -> dict[str, Any]:
    t0 = time.time()
    BAD.assert_no_casmi([COMBINED_PARQUET])
    log("Building compact CSR consensus library spectra from build/clean/combined.parquet...")

    pf = pq.ParquetFile(COMBINED_PARQUET)
    cols = [
        "molecule_key",
        "inchikey14",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    # Accumulate per (comp_key, adduct_id): [dict[bin_int -> float_sum], list[prec_mz]]
    bins_acc: dict[tuple[str, int], dict[int, float]] = {}
    precs_acc: dict[tuple[str, int], list[float]] = defaultdict(list)

    n_rows_seen = 0
    n_rows_adduct_kept = 0
    n_rows_prot_dropped = 0
    n_rows_used = 0

    for rg in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(rg, columns=cols)
        mks = tbl.column("molecule_key").to_pylist()
        iks = tbl.column("inchikey14").to_pylist()
        adds = tbl.column("adduct").to_pylist()
        precs = tbl.column("precursor_mz").to_numpy(zero_copy_only=False)
        mzs_col = tbl.column("ms2_mzs").to_pylist()
        its_col = tbl.column("ms2_normalized_intensities").to_pylist()
        n_rows_seen += len(mks)

        for mk, ik, ad, pmz, mz_l, it_l in zip(mks, iks, adds, precs, mzs_col, its_col):
            if mk is None or ad is None:
                continue
            if mk in prot_keys or (ik is not None and ik in prot_keys):
                n_rows_prot_dropped += 1
                continue
            if mk not in valid_lib_comp_keys:
                continue
            ad_norm = norm_adduct(ad)
            aid = ADDUCT_TO_IDX.get(ad_norm)
            if aid is None:
                continue
            n_rows_adduct_kept += 1
            if pmz is None or not math.isfinite(float(pmz)) or float(pmz) <= 0.0:
                continue
            if not mz_l or not it_l:
                continue
            mz_a = np.asarray(mz_l, dtype=np.float64)
            it_a = np.asarray(it_l, dtype=np.float64)
            cut = float(pmz) - PREC_STRIP_DA
            ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (mz_a < cut) & (it_a > 0.0)
            if not ok.any():
                continue
            mz_a = mz_a[ok]
            w = np.sqrt(it_a[ok])
            wn = float(np.linalg.norm(w))
            if not math.isfinite(wn) or wn <= 0.0:
                continue
            w /= wn
            b_ids = np.rint(mz_a * BIN_SCALE).astype(np.int64)
            key_pair = (mk, aid)
            d = bins_acc.get(key_pair)
            if d is None:
                d = {}
                bins_acc[key_pair] = d
            for bi, wi in zip(b_ids.tolist(), w.tolist()):
                d[bi] = d.get(bi, 0.0) + wi
            precs_acc[key_pair].append(float(pmz))
            n_rows_used += 1

        if (rg + 1) % 10 == 0 or rg + 1 == pf.metadata.num_row_groups:
            log(
                f"  rg {rg + 1}/{pf.metadata.num_row_groups}: rows={n_rows_seen:,}, "
                f"used={n_rows_used:,}, entries={len(bins_acc):,} ({time.time() - t0:.1f}s)"
            )

    # Sort deterministically by (comp_key, adduct_id) and pack flat CSR arrays
    sorted_pairs = sorted(bins_acc.keys())
    unique_keys = sorted({kp[0] for kp in sorted_pairs})
    key_to_idx = {k: i for i, k in enumerate(unique_keys)}

    # Assert zero protected key overlap
    assert len(set(unique_keys) & prot_keys) == 0, "LEAK: protected key in lib_consensus!"

    n_keys = len(unique_keys)
    n_entries = len(sorted_pairs)
    entry_key_idx = np.empty(n_entries, dtype=np.int32)
    entry_adduct_id = np.empty(n_entries, dtype=np.uint8)
    entry_prec_mz = np.empty(n_entries, dtype=np.float64)
    entry_n_spec = np.empty(n_entries, dtype=np.int32)
    peak_offsets = np.empty(n_entries + 1, dtype=np.int64)
    key_offsets = np.zeros(n_keys + 1, dtype=np.int64)

    mz_chunks: list[np.ndarray] = []
    it_chunks: list[np.ndarray] = []
    p_cur = 0
    for ei, kp in enumerate(sorted_pairs):
        mk, aid = kp
        ki = key_to_idx[mk]
        entry_key_idx[ei] = ki
        entry_adduct_id[ei] = aid
        key_offsets[ki + 1] += 1
        ps = precs_acc[kp]
        entry_prec_mz[ei] = float(np.median(ps))
        entry_n_spec[ei] = len(ps)

        d = bins_acc[kp]
        if len(d) > TOP_K_PEAKS:
            # Keep top-60 bins by summed intensity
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
    np.cumsum(key_offsets, out=key_offsets)

    peak_mz = np.concatenate(mz_chunks) if mz_chunks else np.zeros(0, dtype=np.float32)
    peak_it = np.concatenate(it_chunks) if it_chunks else np.zeros(0, dtype=np.float32)
    comp_keys_arr = np.array([k.encode("ascii") for k in unique_keys], dtype="|S14")
    adducts_arr = np.array([a.encode("ascii") for a in CONSENSUS_ADDUCTS], dtype="|S16")

    out_npz = OUT_DIR / "lib_consensus.npz"
    np.savez_compressed(
        out_npz,
        comp_keys=comp_keys_arr,
        adduct_names=adducts_arr,
        key_offsets=key_offsets,
        entry_key_idx=entry_key_idx,
        entry_adduct_id=entry_adduct_id,
        entry_prec_mz=entry_prec_mz,
        entry_n_spec=entry_n_spec,
        peak_offsets=peak_offsets,
        peak_mz=peak_mz,
        peak_it=peak_it,
    )
    # Verify allow_pickle=False reload
    with np.load(out_npz, allow_pickle=False) as chk:
        assert len(chk["comp_keys"]) == n_keys
        assert len(chk["peak_mz"]) == p_cur

    sz_mb = out_npz.stat().st_size / (1024 * 1024)
    adduct_counts = {
        CONSENSUS_ADDUCTS[i]: int((entry_adduct_id == i).sum())
        for i in range(len(CONSENSUS_ADDUCTS))
    }
    stats = {
        "n_rows_seen": int(n_rows_seen),
        "n_rows_prot_dropped": int(n_rows_prot_dropped),
        "n_rows_adduct_kept": int(n_rows_adduct_kept),
        "n_rows_used": int(n_rows_used),
        "n_unique_lib_keys": int(n_keys),
        "n_consensus_entries": int(n_entries),
        "n_total_peaks": int(p_cur),
        "mean_peaks_per_entry": round(p_cur / max(1, n_entries), 2),
        "adduct_entry_counts": adduct_counts,
        "final_slice_t1_overlap": 0,
        "npz_bytes": int(out_npz.stat().st_size),
        "npz_mb": round(sz_mb, 2),
        "seconds": round(time.time() - t0, 2),
    }
    log(
        f"Saved {out_npz.name}: {n_keys:,} unique lib keys, {n_entries:,} (key, adduct) entries, "
        f"{p_cur:,} peaks ({stats['mean_peaks_per_entry']} peaks/entry), {sz_mb:.2f} MB in {stats['seconds']}s"
    )
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--logodds-sample", type=int, default=5000)
    ap.add_argument("--reuse-parents", action="store_true", help="Reuse existing build/w19a_mass_vnp/clean_parents.parquet")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prot_keys = BAD.load_final_slice_t1_keys()
    log(f"Loaded {len(prot_keys)} protected/final_slice_t1 keys (0 CASMI reads)")

    parents_pq = OUT_DIR / "clean_parents.parquet"
    if args.reuse_parents and parents_pq.is_file():
        parents = pq.read_table(parents_pq).to_pandas()
        assert int(parents["comp_key"].isin(prot_keys).sum()) == 0
        assert int(parents["ik14"].isin(prot_keys).sum()) == 0
        p_stats = {
            "reused_existing": True,
            "n_total_clean_parents": int(len(parents)),
            "n_in_coconut": int(parents["in_coconut"].sum()),
            "n_in_lib": int(parents["in_lib"].sum()),
            "n_overlap_coco_lib": int((parents["in_coconut"] & parents["in_lib"]).sum()),
            "final_slice_t1_overlap_comp_key": 0,
            "final_slice_t1_overlap_ik14": 0,
            "parquet_bytes": int(parents_pq.stat().st_size),
            "parquet_mb": round(parents_pq.stat().st_size / (1024 * 1024), 2),
        }
        log(f"Reused clean_parents.parquet: {len(parents):,} clean parents ({p_stats['parquet_mb']} MB)")
    else:
        parents, p_stats = build_clean_parents(prot_keys, n_workers=args.workers)
    lo_payload = compute_rxn_logodds(parents, n_sample=args.logodds_sample, n_workers=args.workers)
    valid_lib_keys = set(parents.loc[parents["in_lib"] == True, "comp_key"].tolist())  # noqa: E712
    lib_stats = build_lib_consensus(prot_keys, valid_lib_keys)

    total_mb = p_stats["parquet_mb"] + lib_stats["npz_mb"]
    summary = {
        "schema_version": "w19a_step1_stats/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "n_protected_keys_banned": int(len(prot_keys)),
        "clean_parents": p_stats,
        "rxn_logodds_summary": {
            "n_sampled_parents": lo_payload["n_sampled_parents"],
            "total_products": lo_payload["total_products"],
            "total_coco_hits": lo_payload["total_coco_hits"],
            "background_hit_rate": lo_payload["background_hit_rate"],
            "seconds": lo_payload["seconds"],
        },
        "lib_consensus": lib_stats,
        "total_parents_plus_lib_mb": round(total_mb, 2),
        "total_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "step1_stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(
        f"Step 1 COMPLETE in {summary['total_seconds']}s: "
        f"parents+lib total size = {total_mb:.2f} MB (target < 150 MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
