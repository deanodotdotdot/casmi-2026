"""Zero-leakage multi-adduct + timsTOF training data builder for Wave B (ICEBERG 2.1).

Reads strictly from shared read-only INPUTS (`build/clean/combined.parquet`, frozen ban lists,
identity registry, evaluation answer keys ONLY — NEVER CASMI spectra — and `build/pool/pool.parquet`)
and writes strictly to this worktree's `build/iceberg_timstof/data/` under `paths.lock()`.

Outputs (all < 1.2 GB total):
  - `banned_keys_iceberg.txt` + `.json`: superset zero-leakage exclusion keys (full key & 14-char block)
  - `train_spectra.parquet`: zstd-compressed float32 multi-adduct spectra with whole-formula 2% val split
  - `isomer_decoys.parquet`: exact-formula zero-leakage decoy isomers for Stage-3 contrastive training
  - `manifest.json`: per-adduct, per-instrument, split counts, SHA-256s, and zero-leakage proof

Usage:
  .venv/bin/python -I pipeline/results/iceberg_timstof/scripts/prepare_data.py [--processes 16]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import norm_adduct  # noqa: E402
from clean.chem import normalize as chem_normalize  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation.identity import load_protected  # noqa: E402
from pipeline.iceberg._chem import (  # noqa: E402
    EXTENDED_ADDUCTS,
    TARGET_ADDUCTS,
    form_from_smi,
    normalize_iceberg_instrument,
    simulable_smiles,
)
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402

MAIN = INPUTS.parent
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
POOL_PARQUET = INPUTS / "pool" / "pool.parquet"
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
IDENTITY_REGISTRY = INPUTS / "evaluation" / "_global" / "8d5c71a42914082d" / "identity_registry.parquet"
ALL_MOLECULES = INPUTS / "evaluation" / "_global" / "8d5c71a42914082d" / "all_molecules.parquet"
PLACEHOLDER_ANSWERS = MAIN / "build" / "predict" / "placeholder_answers.parquet"

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
KEEP_ADDUCTS = frozenset(EXTENDED_ADDUCTS)
MAX_PEAKS = 100
VAL_MOD = 50  # 2% whole-formula validation split
MAX_DECOYS_PER_FORMULA = 48
SEED_SPLIT = "iceberg_timstof_val_v1"

OUT_DIR_DEFAULT = OUT / "iceberg_timstof" / "data"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read_key_lines(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        ln.strip()
        for ln in path.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }


def build_superset_ban_list() -> tuple[set[str], set[str], dict[str, Any]]:
    """Build superset zero-leakage ban set (full keys & 14-char blocks) WITHOUT reading any CASMI spectra."""
    banned_full: set[str] = set()
    sources: dict[str, Any] = {}

    # 1. Frozen exclude_keys.txt & exclude_alias_keys.txt
    for fname in ("exclude_keys.txt", "exclude_alias_keys.txt"):
        p = FROZEN_DIR / fname
        ks = _read_key_lines(p)
        banned_full |= ks
        sources[fname] = {"path": str(p), "sha256": sha256_file(p) if p.is_file() else None, "keys": len(ks)}

    # 2. Frozen held-out list final_slice_t1.txt + aliases
    prot = load_protected(FROZEN_DIR)
    prot_ks = {str(k).strip() for k in prot["keys"] if isinstance(k, str) and str(k).strip()}
    banned_full |= prot_ks
    sources["final_slice_t1.txt"] = {
        "path": str(FROZEN_DIR / "final_slice_t1.txt"),
        "sha256": sha256_file(FROZEN_DIR / "final_slice_t1.txt"),
        "keys": len(prot_ks),
    }

    # 3. Identity registry protected / CASMI / Enveda / TIMS Bench groups
    reg_ks: set[str] = set()
    if IDENTITY_REGISTRY.is_file():
        reg = pq.read_table(IDENTITY_REGISTRY, columns=["key", "datasets", "protected_group"]).to_pandas()
        ds_s = reg["datasets"].astype(str)
        mask = reg["protected_group"].astype(bool) | ds_s.str.contains(
            "casmi2022_transfer|casmi2017|enveda_natural_products|timsbench_plant_standards",
            case=False,
        )
        reg_ks = {str(k).strip() for k in reg.loc[mask, "key"].dropna() if str(k).strip()}
    banned_full |= reg_ks
    sources["identity_registry"] = {"keys": len(reg_ks)}

    # 4. CASMI 2022 transfer & CASMI 2017 answer keys ONLY (NEVER spectra!) + external_check fold in dev
    casmi_ks: set[str] = set()
    for ds in EXTERNAL_DATASETS:
        ans = catalog.answers(ds)
        ds_ks: set[str] = set()
        for col in ("metric_key", "plain_ik14"):
            if col in ans.columns:
                for v in ans[col].dropna():
                    s = str(v).strip()
                    if s:
                        ds_ks.add(s)
        casmi_ks |= ds_ks
        sources[f"answers:{ds}"] = {"keys": len(ds_ks)}

    ext_dev_ks: set[str] = set()
    for ds in DEV_DATASETS:
        pop = catalog.population(ds)
        ext_ids = set(pop.loc[pop["fold"].astype(str) == "external_check", "case_id"].tolist())
        if not ext_ids:
            continue
        ans = catalog.answers(ds)
        sub = ans[ans["case_id"].isin(ext_ids)]
        for col in ("metric_key", "plain_ik14"):
            if col in sub.columns:
                for v in sub[col].dropna():
                    s = str(v).strip()
                    if s:
                        ext_dev_ks.add(s)
    casmi_ks |= ext_dev_ks
    banned_full |= casmi_ks
    sources["dev_external_check_fold"] = {"keys": len(ext_dev_ks)}

    # 5. ALL unseen dev primary-denominator evaluation answers (both catalog population and all_molecules.parquet)
    unseen_dev_ks: set[str] = set()
    if ALL_MOLECULES.is_file():
        every = pd.read_parquet(ALL_MOLECULES, columns=["source_dataset", "molecule_id", "trained_on"])
    else:
        every = None
    for ds in DEV_DATASETS:
        pop = catalog.population(ds)
        pop_p = pop[pop["in_primary_denominator"].astype(bool)]
        tr = (
            pop_p["in_cleaned_reference"].astype(bool)
            & ~pop_p["in_legacy_tier1"].astype(bool)
            & ~pop_p["in_legacy_tier2"].astype(bool)
        )
        unseen_ids = set(pop_p.loc[~tr, "case_id"].tolist())
        if every is not None:
            unseen_ids |= set(
                every.loc[(every["source_dataset"] == ds) & (~every["trained_on"].astype(bool)), "molecule_id"].tolist()
            )
        ans = catalog.answers(ds)
        sub = ans[ans["case_id"].isin(unseen_ids)]
        for col in ("metric_key", "plain_ik14"):
            if col in sub.columns:
                for v in sub[col].dropna():
                    s = str(v).strip()
                    if s:
                        unseen_dev_ks.add(s)
        sr_path = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache") / f"{ds}.parquet"
        if sr_path.is_file():
            sr_tbl = pq.read_table(sr_path, columns=["key", "is_answer"]).to_pandas()
            for v in sr_tbl.loc[sr_tbl["is_answer"].astype(bool), "key"].dropna():
                s = str(v).strip()
                if s:
                    unseen_dev_ks.add(s)
    banned_full |= unseen_dev_ks
    sources["dev_unseen_answers"] = {"keys": len(unseen_dev_ks)}

    # 6. Placeholder test answers (400 molecules)
    ph_ks: set[str] = set()
    if PLACEHOLDER_ANSWERS.is_file():
        ph = pd.read_parquet(PLACEHOLDER_ANSWERS)
        for s in ph["smiles"].dropna():
            res = chem_normalize(str(s))
            if res is not None:
                ph_ks.add(res["molecule_key"])
                ph_ks.add(res["inchikey14"])
    banned_full |= ph_ks
    sources["placeholder_answers"] = {"keys": len(ph_ks)}

    banned_14 = {k[:14] for k in banned_full if len(k) >= 14}
    meta = {
        "total_full_keys": len(banned_full),
        "total_14char_blocks": len(banned_14),
        "sources": sources,
    }
    return banned_full, banned_14, meta


def assert_zero_leakage(
    name: str,
    keys: list[str] | np.ndarray,
    banned_full: set[str],
    banned_14: set[str],
    ik14s: list[str] | np.ndarray | None = None,
) -> dict[str, int]:
    """Hard runtime zero-leakage assertion on both full molecule_key and 14-char InChIKey block."""
    hit_full = 0
    hit_k14 = 0
    for k in keys:
        ks = str(k)
        if ks in banned_full:
            hit_full += 1
        if len(ks) >= 14 and ks[:14] in banned_14:
            hit_k14 += 1
    hit_ik14 = 0
    if ik14s is not None:
        for ik in ik14s:
            s = str(ik) if ik is not None else ""
            if len(s) >= 14 and s[:14] in banned_14:
                hit_ik14 += 1
    if hit_full or hit_k14 or hit_ik14:
        raise RuntimeError(
            f"ZERO-LEAKAGE VIOLATION in {name}: full={hit_full}, key14={hit_k14}, ik14={hit_ik14}"
        )
    return {"checked": int(len(keys) + (len(ik14s) if ik14s is not None else 0)), "hit_full": 0, "hit_key14": 0, "hit_ik14": 0}


def _init_worker() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _check_smiles_chunk(smis: list[str]) -> list[tuple[str, str | None, int, str | None, bool]]:
    from rdkit import Chem

    out = []
    for s in smis:
        canon = simulable_smiles(s, adduct="[M+H]+")
        if canon is None:
            out.append((s, None, 0, None, False))
            continue
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            out.append((s, None, 0, None, False))
            continue
        natoms = int(mol.GetNumAtoms())
        form = form_from_smi(canon)
        elems = {a.GetSymbol() for a in mol.GetAtoms()}
        cho = bool(elems) and elems <= {"C", "H", "O"}
        out.append((s, canon, natoms, form, cho))
    return out


def _formula_is_val(formula: str) -> bool:
    h = hashlib.blake2b(f"{SEED_SPLIT}:{formula}".encode(), digest_size=8).digest()
    return (int.from_bytes(h, "big") % VAL_MOD) == 0


def _resolve_ce(ce_val: Any) -> tuple[float, bool]:
    if ce_val is None:
        return float("nan"), True
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        vals = [float(x) for x in ce_val if x is not None and np.isfinite(float(x)) and float(x) > 0.0]
        if len(vals) == 1:
            return vals[0], False
        return float("nan"), True
    try:
        fv = float(ce_val)
        return (fv, False) if (np.isfinite(fv) and fv > 0.0) else (float("nan"), True)
    except (TypeError, ValueError):
        return float("nan"), True


def _clean_peaks(mzs: Any, its: Any, prec_mz: float) -> tuple[list[float], list[float]] | None:
    if mzs is None or its is None or len(mzs) == 0:
        return None
    mz_a = np.asarray(mzs, dtype=np.float64)
    it_a = np.asarray(its, dtype=np.float64)
    if len(mz_a) != len(it_a):
        return None
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0.0) & (mz_a > 10.0) & (mz_a <= prec_mz + 0.05)
    mz_a, it_a = mz_a[ok], it_a[ok]
    if len(mz_a) == 0:
        return None
    mx = float(it_a.max())
    if mx <= 0.0:
        return None
    it_a = it_a / mx
    if len(mz_a) > MAX_PEAKS:
        keep = np.sort(np.argsort(-it_a, kind="stable")[:MAX_PEAKS])
        mz_a, it_a = mz_a[keep], it_a[keep]
    else:
        o = np.argsort(mz_a, kind="stable")
        mz_a, it_a = mz_a[o], it_a[o]
    return mz_a.astype(np.float32).tolist(), it_a.astype(np.float32).tolist()


def build_isomer_decoys(
    train_formulas: set[str],
    train_mols_by_form: dict[str, list[tuple[str, str]]],
    banned_full: set[str],
    banned_14: set[str],
    val_formulas: set[str],
    out_path: Path,
    processes: int,
) -> dict[str, Any]:
    """Build compact exact-formula zero-leakage decoy isomer table for Stage-3 contrastive training."""
    t0 = time.monotonic()
    # Start with train molecules themselves (already verified simulable & zero-leakage)
    by_form: dict[str, dict[str, str]] = {}
    for f, pairs in train_mols_by_form.items():
        if f in val_formulas:
            continue
        d = by_form.setdefault(f, {})
        for mk, smi in pairs:
            if mk not in d and len(d) < MAX_DECOYS_PER_FORMULA:
                d[mk] = smi

    # Top up formulas with < MAX_DECOYS_PER_FORMULA from non-banned pool.parquet structures
    need_forms = {f for f, d in by_form.items() if len(d) < MAX_DECOYS_PER_FORMULA}
    if POOL_PARQUET.is_file() and need_forms:
        log(f"Scanning {POOL_PARQUET} for additional zero-leakage exact-formula decoys ({len(need_forms):,} formulas)...")
        pf = pq.ParquetFile(POOL_PARQUET)
        schema_names = set(pf.schema_arrow.names)
        f_col = "molecular_formula" if "molecular_formula" in schema_names else "formula"
        k_col = "molecule_key" if "molecule_key" in schema_names else "key"
        s_col = "normalized_smiles" if "normalized_smiles" in schema_names else "smiles"
        if {f_col, k_col, s_col} <= schema_names:
            cand_raw: list[tuple[str, str, str]] = []
            for rg in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg, columns=[f_col, k_col, s_col])
                for fm, mk, smi in zip(
                    tbl.column(f_col).to_pylist(),
                    tbl.column(k_col).to_pylist(),
                    tbl.column(s_col).to_pylist(),
                ):
                    if fm not in need_forms or not mk or not smi:
                        continue
                    mks = str(mk)
                    if mks in banned_full or (len(mks) >= 14 and mks[:14] in banned_14):
                        continue
                    d = by_form[fm]
                    if mks in d or len(d) >= MAX_DECOYS_PER_FORMULA:
                        continue
                    cand_raw.append((fm, mks, str(smi)))
                    d[mks] = ""  # reserve slot
                    if len(d) >= MAX_DECOYS_PER_FORMULA:
                        need_forms.discard(fm)
                if not need_forms:
                    break

            # Validate reserved pool SMILES in parallel
            if cand_raw:
                uniq_pool_smis = sorted({x[2] for x in cand_raw})
                chunks = [uniq_pool_smis[i : i + 2000] for i in range(0, len(uniq_pool_smis), 2000)]
                smi_map: dict[str, str | None] = {}
                if processes > 1 and len(chunks) > 1:
                    with get_context("spawn").Pool(min(processes, len(chunks)), initializer=_init_worker) as pool:
                        for part in pool.imap_unordered(_check_smiles_chunk, chunks, chunksize=1):
                            for raw_s, canon, _na, _fm, _cho in part:
                                smi_map[raw_s] = canon
                else:
                    _init_worker()
                    for ch in chunks:
                        for raw_s, canon, _na, _fm, _cho in _check_smiles_chunk(ch):
                            smi_map[raw_s] = canon
                for fm, mks, raw_s in cand_raw:
                    c = smi_map.get(raw_s)
                    if c is not None:
                        by_form[fm][mks] = c
                    else:
                        by_form[fm].pop(mks, None)

    rows_f, rows_k, rows_s = [], [], []
    for fm in sorted(by_form):
        d = {k: v for k, v in by_form[fm].items() if v}
        if len(d) < 2:
            continue
        for k, s in sorted(d.items()):
            rows_f.append(fm)
            rows_k.append(k)
            rows_s.append(s)

    assert_zero_leakage("isomer_decoys", rows_k, banned_full, banned_14)
    assert not (set(rows_f) & val_formulas), "ZERO-LEAKAGE VIOLATION: val formula found in isomer_decoys"

    tbl_out = pa.table(
        {
            "formula": pa.array(rows_f, pa.string()),
            "molecule_key": pa.array(rows_k, pa.string()),
            "iceberg_smiles": pa.array(rows_s, pa.string()),
        }
    )
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(tbl_out, tmp, compression="zstd")
    tmp.replace(out_path)
    dt = round(time.monotonic() - t0, 1)
    stats = {
        "path": str(out_path),
        "bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
        "formulas_with_decoys": len(set(rows_f)),
        "total_rows": len(rows_k),
        "seconds": dt,
    }
    log(f"Wrote {out_path} ({stats['total_rows']:,} decoys across {stats['formulas_with_decoys']:,} formulas, {stats['bytes']/1e6:.1f} MB, {dt}s)")
    return stats


def build_dataset(out_dir: Path, processes: int = 16, limit_row_groups: int | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        log("Step 1/4: Building superset zero-leakage ban list (ZERO CASMI spectra reads)...")
        banned_full, banned_14, ban_meta = build_superset_ban_list()
        ban_txt = out_dir / "banned_keys_iceberg.txt"
        ban_txt.write_text("\n".join(sorted(banned_full)) + "\n")
        (out_dir / "banned_keys_iceberg.json").write_text(json.dumps(ban_meta, indent=2) + "\n")
        log(f"  Banned {ban_meta['total_full_keys']:,} full keys ({ban_meta['total_14char_blocks']:,} 14-char blocks)")

        log("Step 2/4: Collecting unique candidate SMILES from non-banned combined.parquet rows...")
        pf = pq.ParquetFile(COMBINED_PARQUET)
        n_rg = pf.metadata.num_row_groups if limit_row_groups is None else min(int(limit_row_groups), pf.metadata.num_row_groups)
        uniq_smis: set[str] = set()
        smi_links: dict[str, set[str]] = collections.defaultdict(set)
        raw_total = 0
        dropped_banned = 0
        dropped_adduct = 0

        for rg in range(n_rg):
            tbl = pf.read_row_group(rg, columns=["molecule_key", "inchikey14", "adduct", "normalized_smiles"])
            raw_total += tbl.num_rows
            for mk, ik14, ad, smi in zip(
                tbl.column("molecule_key").to_pylist(),
                tbl.column("inchikey14").to_pylist(),
                tbl.column("adduct").to_pylist(),
                tbl.column("normalized_smiles").to_pylist(),
            ):
                na = norm_adduct(ad)
                if na not in KEEP_ADDUCTS:
                    dropped_adduct += 1
                    continue
                mks = str(mk) if mk is not None else ""
                iks = str(ik14) if ik14 is not None else ""
                if (
                    not mks
                    or mks in banned_full
                    or (len(mks) >= 14 and mks[:14] in banned_14)
                    or (len(iks) >= 14 and iks[:14] in banned_14)
                ):
                    dropped_banned += 1
                    continue
                if isinstance(smi, str) and smi:
                    uniq_smis.add(smi)
                    smi_links[smi].add(f"K:{mks}")
                    if len(mks) >= 14:
                        smi_links[smi].add(f"B:{mks[:14]}")
                    if len(iks) >= 14:
                        smi_links[smi].add(f"B:{iks[:14]}")

        log(
            f"  Scanned {raw_total:,} rows: dropped_adduct={dropped_adduct:,}, dropped_banned={dropped_banned:,}, "
            f"unique candidate SMILES={len(uniq_smis):,}"
        )

        log(f"Step 3/4: Validating {len(uniq_smis):,} SMILES with simulable_smiles() on {processes} workers...")
        sorted_smis = sorted(uniq_smis)
        chunks = [sorted_smis[i : i + 2000] for i in range(0, len(sorted_smis), 2000)]
        smi_meta: dict[str, tuple[str, int, str, bool]] = {}
        if processes > 1 and len(chunks) > 1:
            with get_context("spawn").Pool(min(processes, len(chunks)), initializer=_init_worker) as pool:
                for part in pool.imap_unordered(_check_smiles_chunk, chunks, chunksize=1):
                    for raw_s, canon, natoms, form, cho in part:
                        if canon is not None and form is not None:
                            smi_meta[raw_s] = (canon, natoms, form, cho)
        else:
            _init_worker()
            for ch in chunks:
                for raw_s, canon, natoms, form, cho in _check_smiles_chunk(ch):
                    if canon is not None and form is not None:
                        smi_meta[raw_s] = (canon, natoms, form, cho)
        log(f"  Valid simulable SMILES: {len(smi_meta):,} / {len(uniq_smis):,} ({len(smi_meta)/max(len(uniq_smis),1):.1%})")

        # Build connected-component split over (formula, molecule_key, 14-char block) so train & val have
        # strictly ZERO overlap across formulas, full molecule_keys, AND 14-char InChIKey blocks!
        parent: dict[str, str] = {}

        def _uf_find(x: str) -> str:
            r = x
            while parent.get(r, r) != r:
                r = parent[r]
            while parent.get(x, x) != r:
                nxt = parent.get(x, x)
                parent[x] = r
                x = nxt
            return r

        def _uf_union(a: str, b: str) -> None:
            ra, rb = _uf_find(a), _uf_find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        for raw_s, (_canon, _nat, form, _cho) in smi_meta.items():
            f_node = f"F:{form}"
            parent.setdefault(f_node, f_node)
            for tag in smi_links.get(raw_s, ()):
                parent.setdefault(tag, tag)
                _uf_union(f_node, tag)

        comp_min_formula: dict[str, str] = {}
        for raw_s, (_canon, _nat, form, _cho) in smi_meta.items():
            root = _uf_find(f"F:{form}")
            prev = comp_min_formula.get(root)
            if prev is None or form < prev:
                comp_min_formula[root] = form

        formula_split: dict[str, str] = {}
        for raw_s, (_canon, _nat, form, _cho) in smi_meta.items():
            if form not in formula_split:
                canon_f = comp_min_formula[_uf_find(f"F:{form}")]
                formula_split[form] = "val" if _formula_is_val(canon_f) else "train"
        del smi_links, parent, comp_min_formula

        log("Step 4/4: Writing compact float32 train_spectra.parquet + zero-leakage verification...")
        out_parquet = out_dir / "train_spectra.parquet"
        tmp_parquet = out_parquet.with_suffix(".parquet.tmp")
        schema = pa.schema(
            [
                ("molecule_key", pa.string()),
                ("inchikey14", pa.string()),
                ("iceberg_smiles", pa.string()),
                ("formula", pa.string()),
                ("natoms", pa.int16()),
                ("cho_only", pa.bool_()),
                ("adduct", pa.string()),
                ("instrument", pa.string()),
                ("ingest_lib", pa.string()),
                ("precursor_mz", pa.float32()),
                ("ce_ev", pa.float32()),
                ("ce_is_merged", pa.bool_()),
                ("split", pa.string()),
                ("mz", pa.list_(pa.float32())),
                ("intensity", pa.list_(pa.float32())),
            ]
        )

        read_cols = [
            "molecule_key",
            "inchikey14",
            "normalized_smiles",
            "adduct",
            "instrument_class",
            "instrument_type",
            "ingest_lib",
            "precursor_mz",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ]
        writer = pq.ParquetWriter(tmp_parquet, schema, compression="zstd")
        adduct_split_counts: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"train": 0, "val": 0, "timstof_train": 0, "timstof_val": 0})
        inst_counts: collections.Counter = collections.Counter()
        lib_counts: collections.Counter = collections.Counter()
        train_keys_seen: set[str] = set()
        val_keys_seen: set[str] = set()
        train_k14_seen: set[str] = set()
        val_k14_seen: set[str] = set()
        all_ik14_seen: set[str] = set()
        train_formulas: set[str] = set()
        val_formulas: set[str] = set()
        train_mols_by_form: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
        total_written = 0
        dropped_unsim = 0
        dropped_peaks = 0

        try:
            for rg in range(n_rg):
                tbl = pf.read_row_group(rg, columns=read_cols)
                buf: dict[str, list[Any]] = {f.name: [] for f in schema}
                for mk, ik14, smi, ad, icls, itype, lib, pmz, ce, mzs, its in zip(
                    *(tbl.column(c).to_pylist() for c in read_cols)
                ):
                    na = norm_adduct(ad)
                    if na not in KEEP_ADDUCTS:
                        continue
                    mks = str(mk) if mk is not None else ""
                    iks = str(ik14) if ik14 is not None else ""
                    if (
                        not mks
                        or mks in banned_full
                        or (len(mks) >= 14 and mks[:14] in banned_14)
                        or (len(iks) >= 14 and iks[:14] in banned_14)
                    ):
                        continue
                    meta_s = smi_meta.get(smi) if isinstance(smi, str) else None
                    if meta_s is None:
                        dropped_unsim += 1
                        continue
                    if pmz is None or not np.isfinite(float(pmz)) or not (50.0 <= float(pmz) <= 1500.0):
                        dropped_peaks += 1
                        continue
                    pmz_f = float(pmz)
                    cleaned = _clean_peaks(mzs, its, pmz_f)
                    if cleaned is None:
                        dropped_peaks += 1
                        continue
                    canon, natoms, form, cho = meta_s
                    ce_ev, ce_merged = _resolve_ce(ce)
                    inst = normalize_iceberg_instrument(
                        icls if (icls and str(icls).lower() != "unknown") else itype,
                        timstof_conditioning=True,
                    )
                    if lib and ("enveda" in str(lib).lower() or "tims" in str(lib).lower()):
                        inst = "timsTOF"
                    sp = formula_split[form]

                    buf["molecule_key"].append(mks)
                    buf["inchikey14"].append(iks)
                    buf["iceberg_smiles"].append(canon)
                    buf["formula"].append(form)
                    buf["natoms"].append(natoms)
                    buf["cho_only"].append(cho)
                    buf["adduct"].append(na)
                    buf["instrument"].append(inst)
                    buf["ingest_lib"].append(str(lib or "unknown"))
                    buf["precursor_mz"].append(np.float32(pmz_f))
                    buf["ce_ev"].append(np.float32(ce_ev))
                    buf["ce_is_merged"].append(ce_merged)
                    buf["split"].append(sp)
                    buf["mz"].append(cleaned[0])
                    buf["intensity"].append(cleaned[1])

                    total_written += 1
                    adduct_split_counts[na][sp] += 1
                    if inst == "timsTOF":
                        adduct_split_counts[na][f"timstof_{sp}"] += 1
                    inst_counts[inst] += 1
                    lib_counts[str(lib or "unknown")] += 1
                    if iks:
                        all_ik14_seen.add(iks)
                    if sp == "val":
                        val_keys_seen.add(mks)
                        if len(mks) >= 14:
                            val_k14_seen.add(mks[:14])
                        if len(iks) >= 14:
                            val_k14_seen.add(iks[:14])
                        val_formulas.add(form)
                    else:
                        if mks not in train_keys_seen:
                            train_mols_by_form[form].append((mks, canon))
                        train_keys_seen.add(mks)
                        if len(mks) >= 14:
                            train_k14_seen.add(mks[:14])
                        if len(iks) >= 14:
                            train_k14_seen.add(iks[:14])
                        train_formulas.add(form)

                if buf["molecule_key"]:
                    writer.write_table(pa.table(buf, schema=schema))
        finally:
            writer.close()
        tmp_parquet.replace(out_parquet)

        # Hard runtime zero-leakage assertions!
        leak_train = assert_zero_leakage("train_keys", sorted(train_keys_seen), banned_full, banned_14)
        leak_val = assert_zero_leakage("val_keys", sorted(val_keys_seen), banned_full, banned_14)
        leak_ik14 = assert_zero_leakage("all_ik14", [], banned_full, banned_14, ik14s=sorted(all_ik14_seen))
        assert not (train_formulas & val_formulas), "ZERO-LEAKAGE VIOLATION: formula overlap between train and val!"
        assert not (train_keys_seen & val_keys_seen), "ZERO-LEAKAGE VIOLATION: molecule_key overlap between train and val!"
        assert not (train_k14_seen & val_k14_seen), "ZERO-LEAKAGE VIOLATION: 14-char block overlap between train and val!"

        # Build zero-leakage exact-formula isomer decoys for Stage 3
        decoy_stats = build_isomer_decoys(
            train_formulas,
            train_mols_by_form,
            banned_full,
            banned_14,
            val_formulas,
            out_dir / "isomer_decoys.parquet",
            processes=processes,
        )

        dt = round(time.monotonic() - t0, 1)
        manifest = {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": dt,
            "train_spectra_parquet": {
                "path": str(out_parquet),
                "bytes": int(out_parquet.stat().st_size),
                "sha256": sha256_file(out_parquet),
                "rows": total_written,
            },
            "isomer_decoys_parquet": decoy_stats,
            "ban_list": ban_meta,
            "zero_leakage_audit": {
                "train_keys": leak_train,
                "val_keys": leak_val,
                "all_ik14": leak_ik14,
                "train_val_formula_overlap": 0,
                "train_val_key_overlap": 0,
                "train_val_k14_overlap": 0,
            },
            "counts": {
                "raw_rows_scanned": raw_total,
                "dropped_adduct": dropped_adduct,
                "dropped_banned": dropped_banned,
                "dropped_unsimulable": dropped_unsim,
                "dropped_peaks": dropped_peaks,
                "total_written": total_written,
                "train_unique_molecules": len(train_keys_seen),
                "val_unique_molecules": len(val_keys_seen),
                "train_unique_formulas": len(train_formulas),
                "val_unique_formulas": len(val_formulas),
            },
            "by_adduct": {k: dict(adduct_split_counts[k]) for k in sorted(adduct_split_counts)},
            "by_instrument": dict(inst_counts.most_common()),
            "top_libraries": dict(lib_counts.most_common(15)),
            "target_adducts": list(TARGET_ADDUCTS),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        log(
            f"DONE in {dt}s: {total_written:,} rows ({out_parquet.stat().st_size/1e6:.1f} MB), "
            f"train_mols={len(train_keys_seen):,}, val_mols={len(val_keys_seen):,}, 0 leakage!"
        )
        return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT_DIR_DEFAULT), help="Output directory under worktree build/")
    ap.add_argument("--processes", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--limit-row-groups", type=int, default=None, help="Optional row-group cap for quick tests")
    a = ap.parse_args()
    build_dataset(Path(a.out), processes=a.processes, limit_row_groups=a.limit_row_groups)


if __name__ == "__main__":
    main()
