"""Zero-leakage Phase-1 data preparation & external audit for Wave D `APRIOR` (`P(adduct | structure)`).

Builds a strictly zero-leakage, `inchikey14`-deduplicated, 5-fold CV dataset inside this worktree's
`build/combiner_v2/aprior_data/`:
  1. `banned_keys_aprior.txt` + `.json`:
     Superset exclusion list built WITHOUT reading CASMI spectrum/eval files:
       - `legacy-pipeline/benchmark/frozen/exclude_keys.txt`
       - `legacy-pipeline/benchmark/frozen/exclude_alias_keys.txt`
       - `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` + aliases (`load_protected`)
       - `identity_registry.parquet` (`protected_group` OR CASMI/Enveda/TIMS Bench tags)
       - ALL unseen (`trained_on=False`) primary-denominator answers across all 4 dev datasets
         (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, `gnps_timstof_stress`)
         + `SETRANK_DEV_CACHE` answers
       - `build/predict/placeholder_answers.parquet` (competition keys + RDKit `InChIKey14`)
       - `combined.parquet` stored `inchikey14` aliases AND parallel RDKit-recomputed `InChIKey14` aliases
         (catching deuterated/isotopologue variants where `inchikey14 != molecule_key`).
  2. `aprior_molecules.parquet`:
     One row per clean, RDKit-valid, `inchikey14`-deduplicated molecule with:
       - `inchikey14`, `molecule_key`, `smiles` (canonical RDKit SMILES, preferring public non-`e180` source)
       - `cv_fold` in `{0, 1, 2, 3, 4}` (deterministic SHA-256 hash of `inchikey14` -> 0 cross-fold molecule leakage!)
       - `is_e180_only` (bool: whether all spectra of this molecule came from `enveda-180`, which never annotates water loss!)
       - `n_spectra`, `n_libs`, `has_pos`, `has_neg`
       - 7 binary adduct-class targets (`y_pos_mh`, `y_pos_na_k`, `y_pos_nh4`, `y_pos_h2o`, `y_neg_mh`, `y_neg_formate`, `y_neg_cl`)
  3. `aprior_manifest.json`:
     Complete provenance, SHA-256 digests, class counts (overall & non-`e180`), fold balance, and zero-leakage counts.
  4. `--audit-external`:
     Independent read-only audit verifying EXACT `0` full-key / `0` key14 / `0` stored `inchikey14` /
     `0` FRESH RDKit-recomputed `InChIKey14` overlap against ALL 8 forbidden sources (including
     `casmi2022_transfer` and `casmi2017`) AND `0` cross-fold `inchikey14` overlap!

Usage:
  .venv/bin/python -I pipeline/results/combiner_v2/scripts/prepare_aprior.py
  .venv/bin/python -I pipeline/results/combiner_v2/scripts/prepare_aprior.py --audit-external
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.aprior import ADDUCT_CLASSES, ADDUCT_TO_CLASS  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.data import build_banned_key_set, read_key_file  # noqa: E402
from pipeline.formula_to_isomer.structures import competition_key  # noqa: E402
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402

MAIN = INPUTS.parent
OUT_DIR_DEFAULT = OUT / "combiner_v2" / "aprior_data"

FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
IDENTITY_REGISTRY = MAIN / "build" / "evaluation" / "_global" / "8d5c71a42914082d" / "identity_registry.parquet"
PLACEHOLDER_ANSWERS = MAIN / "build" / "predict" / "placeholder_answers.parquet"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
N_FOLDS = 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def fold_of_ik14(ik14: str, n_folds: int = N_FOLDS) -> int:
    digest = hashlib.sha256(f"aprior_fold_v1:{ik14}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % int(n_folds)


def _init_rdkit_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _worker_canon_and_ik14(smiles_chunk: list[str]) -> list[tuple[str | None, str]]:
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    out: list[tuple[str | None, str]] = []
    for s in smiles_chunk:
        if not s:
            out.append((None, ""))
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((None, ""))
            continue
        try:
            canon = Chem.MolToSmiles(mol, canonical=True)
            ik = MolToInchiKey(mol)
            ik14 = ik[:14] if ik else ""
        except Exception:
            canon, ik14 = None, ""
        out.append((canon, ik14))
    return out


def canon_and_ik14_parallel(
    smiles_list: list[str],
    processes: int = 16,
    chunk_size: int = 2048,
) -> list[tuple[str | None, str]]:
    n = len(smiles_list)
    if n == 0:
        return []
    procs = max(1, min(int(processes), os.cpu_count() or 1))
    if procs <= 1 or n < 512:
        _init_rdkit_worker()
        return _worker_canon_and_ik14(smiles_list)
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
    out: list[tuple[str | None, str]] = []
    with get_context("spawn").Pool(processes=min(procs, len(chunks)), initializer=_init_rdkit_worker) as pool:
        for part in pool.map(_worker_canon_and_ik14, chunks):
            out.extend(part)
    return out


def collect_unseen_dev_answers() -> set[str]:
    """Collect ALL unseen primary-denominator answers across the 4 dev datasets (STRICTLY NO CASMI reads!)."""
    out: set[str] = set()
    for ds in DEV_DATASETS:
        if "casmi" in ds.lower():
            raise RuntimeError("STRICT CASMI LOCK violated")
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator]
        tr = (
            pop.in_cleaned_reference.astype(bool)
            & ~pop.in_legacy_tier1.astype(bool)
            & ~pop.in_legacy_tier2.astype(bool)
        )
        unseen_ids = set(pop.loc[~tr, "case_id"].tolist())
        ans = catalog.answers(ds)
        out.update(ans.loc[ans["case_id"].isin(unseen_ids), "metric_key"].tolist())
        sr_p = SETRANK_DEV_CACHE / f"{ds}.parquet"
        if sr_p.is_file():
            sr = pq.read_table(sr_p, columns=["key", "is_answer"]).to_pandas()
            out.update(sr.loc[sr["is_answer"].astype(bool), "key"].tolist())
    return out


def collect_placeholder_answer_keys(path: Path = PLACEHOLDER_ANSWERS) -> set[str]:
    """Extract competition keys + RDKit InChIKey14 blocks from `placeholder_answers.parquet`."""
    if not path.is_file():
        return set()
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
    tbl = pq.read_table(path)
    cols = set(tbl.column_names)
    out: set[str] = set()
    for col_k in ("key", "metric_key", "molecule_key"):
        if col_k in cols:
            out.update(str(v).strip() for v in tbl.column(col_k).to_pylist() if v)
    if "smiles" in cols:
        for s in tbl.column("smiles").to_pylist():
            if not s:
                continue
            ck = competition_key(str(s))
            if ck:
                out.add(ck)
            mol = Chem.MolFromSmiles(str(s))
            if mol is not None:
                try:
                    ik = MolToInchiKey(mol)
                    if ik:
                        out.add(ik[:14])
                except Exception:
                    pass
    return out


def prepare_aprior_dataset(
    out_dir: Path = OUT_DIR_DEFAULT,
    *,
    processes: int = 16,
    combined_path: Path = COMBINED_PARQUET,
) -> dict[str, Any]:
    """Build zero-leakage APRIOR molecule table + manifest (STRICTLY NO CASMI reads!)."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        # 1. Superset ban list (identical methodology to Wave C2, zero CASMI eval/spectrum reads!)
        unseen_dev_ans = collect_unseen_dev_answers()
        placeholder_keys = collect_placeholder_answer_keys(PLACEHOLDER_ANSWERS)
        banned_base, bcounts = build_banned_key_set(FROZEN_DIR, IDENTITY_REGISTRY, unseen_dev_ans)
        banned = set(banned_base) | placeholder_keys
        banned14 = {k[:14] for k in banned}
        bcounts["placeholder_answers"] = len(placeholder_keys)

        # 2. Read combined.parquet and expand ban list via stored inchikey14 + RDKit-recomputed InChIKey14
        log(f"Reading {combined_path}...")
        comb = pq.read_table(
            combined_path,
            columns=["molecule_key", "normalized_smiles", "adduct", "ingest_lib", "inchikey14"],
        )
        comb_mk = comb.column("molecule_key").to_pylist()
        comb_smi = comb.column("normalized_smiles").to_pylist()
        comb_ad = comb.column("adduct").to_pylist()
        comb_lib = comb.column("ingest_lib").to_pylist()
        comb_ik = comb.column("inchikey14").to_pylist()

        # First collect representative SMILES per molecule_key (preferring non-e180) and stored inchikey14 aliases
        smiles_of: dict[str, str] = {}
        smiles_is_pub: dict[str, bool] = {}
        stored_iks_of: dict[str, set[str]] = {}
        ik14_alias_banned: set[str] = set()
        for mk, smi, lib, ik in zip(comb_mk, comb_smi, comb_lib, comb_ik):
            if not mk:
                continue
            is_pub = (lib != "enveda-180")
            if smi and (mk not in smiles_of or (is_pub and not smiles_is_pub.get(mk, False))):
                smiles_of[mk] = str(smi)
                smiles_is_pub[mk] = is_pub
            if ik:
                ik14 = str(ik)[:14]
                stored_iks_of.setdefault(mk, set()).add(ik14)
                if ik14 in banned14 and mk not in banned:
                    ik14_alias_banned.add(mk)

        if ik14_alias_banned:
            banned |= ik14_alias_banned
            banned14 = {k[:14] for k in banned}
            log(f"Expanded banned with {len(ik14_alias_banned)} combined.parquet stored inchikey14 alias(es)")

        # Parallel RDKit canonicalization + InChIKey14 recomputation across all unique molecule_keys
        uniq_mks = sorted(smiles_of.keys())
        log(f"Computing RDKit canonical SMILES + InChIKey14 for {len(uniq_mks):,} unique combined.parquet molecules ({processes} procs)...")
        rdkit_res = canon_and_ik14_parallel([smiles_of[k] for k in uniq_mks], processes=processes)

        canon_of: dict[str, str] = {}
        rdkit_ik14_of: dict[str, str] = {}
        rdkit_alias_banned: set[str] = set()
        for mk, (canon_s, rik14) in zip(uniq_mks, rdkit_res):
            if canon_s is not None:
                canon_of[mk] = canon_s
            if rik14:
                rdkit_ik14_of[mk] = rik14
                stored_iks_of.setdefault(mk, set()).add(rik14)
                if rik14 in banned14 and mk not in banned:
                    rdkit_alias_banned.add(mk)

        if rdkit_alias_banned:
            banned |= rdkit_alias_banned
            banned14 = {k[:14] for k in banned}
            log(f"Expanded banned with {len(rdkit_alias_banned)} RDKit-recomputed InChIKey14 alias(es)")

        # Also ban any molecule_key whose RDKit InChIKey14 matches any banned key's RDKit InChIKey14
        banned_rdkit_iks = {rdkit_ik14_of[k] for k in banned if k in rdkit_ik14_of}
        if banned_rdkit_iks:
            banned14 |= banned_rdkit_iks
            extra_r = {k for k, rik in rdkit_ik14_of.items() if rik in banned14 and k not in banned}
            if extra_r:
                banned |= extra_r
                rdkit_alias_banned |= extra_r
                log(f"Expanded banned with {len(extra_r)} transitive RDKit InChIKey14 alias(es)")

        bcounts["combined_inchikey14_aliases_added"] = len(ik14_alias_banned)
        bcounts["combined_rdkit_ik14_aliases_added"] = len(rdkit_alias_banned)
        bcounts["total_unique"] = len(banned)
        bcounts["total_unique14"] = len(banned14)

        banned_txt = out_dir / "banned_keys_aprior.txt"
        banned_txt.write_text("\n".join(sorted(banned)) + "\n")
        (out_dir / "banned_keys_aprior.json").write_text(json.dumps(bcounts, indent=2) + "\n")
        log(f"Wrote {banned_txt} ({bcounts['total_unique']:,} keys / {bcounts['total_unique14']:,} 14-char blocks)")

        # 3. Determine per-library polarity acquisition capability (prevents single-polarity library confounding!)
        lib_has_pos: set[str] = set()
        lib_has_neg: set[str] = set()
        for raw_ad, lib in zip(comb_ad, comb_lib):
            if not raw_ad:
                continue
            na = norm_adduct(raw_ad)
            cls = ADDUCT_TO_CLASS.get(na) if na else None
            if cls is None:
                continue
            lb = str(lib or "unknown")
            if cls.startswith("pos_"):
                lib_has_pos.add(lb)
            else:
                lib_has_neg.add(lb)
        dual_polarity_libs = sorted(lib_has_pos & lib_has_neg)
        pos_only_libs = sorted(lib_has_pos - lib_has_neg)
        neg_only_libs = sorted(lib_has_neg - lib_has_pos)

        # 4. Aggregate clean molecules deduplicated by RDKit InChIKey14 (0 stereoisomer / isotopologue fold leakage!)
        # Track per-ik14: representative molecule_key & canon smiles, adduct classes, libraries, spectrum counts
        agg_mk: dict[str, str] = {}
        agg_smi: dict[str, str] = {}
        agg_pub_smi: dict[str, bool] = {}
        agg_libs: dict[str, set[str]] = {}
        agg_n_spec: Counter[str] = Counter()
        agg_classes: dict[str, set[str]] = {}
        agg_pos: set[str] = set()
        agg_neg: set[str] = set()
        agg_all_mks: dict[str, set[str]] = {}

        dropped_banned_spec = 0
        dropped_unparse_spec = 0
        dropped_unmapped_adduct = 0

        for mk, raw_ad, lib in zip(comb_mk, comb_ad, comb_lib):
            if not mk or mk in banned or mk[:14] in banned14:
                dropped_banned_spec += 1
                continue
            rik14 = rdkit_ik14_of.get(mk, "")
            canon_s = canon_of.get(mk)
            if not rik14 or canon_s is None:
                dropped_unparse_spec += 1
                continue
            if rik14 in banned14 or any(x in banned14 for x in stored_iks_of.get(mk, ())):
                dropped_banned_spec += 1
                continue
            na = norm_adduct(raw_ad) if raw_ad else None
            cls = ADDUCT_TO_CLASS.get(na) if na else None
            if cls is None:
                dropped_unmapped_adduct += 1
                continue

            is_pub = (lib != "enveda-180")
            if rik14 not in agg_smi or (is_pub and not agg_pub_smi.get(rik14, False)):
                agg_mk[rik14] = mk
                agg_smi[rik14] = canon_s
                agg_pub_smi[rik14] = is_pub
            agg_all_mks.setdefault(rik14, set()).add(mk)
            agg_libs.setdefault(rik14, set()).add(str(lib or "unknown"))
            agg_n_spec[rik14] += 1
            agg_classes.setdefault(rik14, set()).add(cls)
            if cls.startswith("pos_"):
                agg_pos.add(rik14)
            else:
                agg_neg.add(rik14)

        ik14_sorted = sorted(agg_smi.keys())
        # Hard pre-write zero-leakage assertion
        leak = sum(
            1
            for ik in ik14_sorted
            if ik in banned14
            or agg_mk[ik] in banned
            or agg_mk[ik][:14] in banned14
            or any(mk in banned or mk[:14] in banned14 for mk in agg_all_mks[ik])
        )
        if leak:
            raise RuntimeError(f"Zero-leakage assertion FAILED before writing aprior_molecules.parquet: {leak} leaks!")

        folds = [fold_of_ik14(ik) for ik in ik14_sorted]
        is_e180_only = [agg_libs[ik] == {"enveda-180"} for ik in ik14_sorted]
        lib_acq_pos = [any(lb in lib_has_pos for lb in agg_libs[ik]) for ik in ik14_sorted]
        lib_acq_neg = [any(lb in lib_has_neg for lb in agg_libs[ik]) for ik in ik14_sorted]
        has_dual_lib = [p and n for p, n in zip(lib_acq_pos, lib_acq_neg)]
        # Also track non-e180 dual-polarity library capability cleanly (ignoring e180 when training non-e180 only)
        pub_acq_pos = [any(lb != "enveda-180" and lb in lib_has_pos for lb in agg_libs[ik]) for ik in ik14_sorted]
        pub_acq_neg = [any(lb != "enveda-180" and lb in lib_has_neg for lb in agg_libs[ik]) for ik in ik14_sorted]
        has_pub_dual_lib = [p and n for p, n in zip(pub_acq_pos, pub_acq_neg)]
        cols_data: dict[str, Any] = {
            "inchikey14": pa.array(ik14_sorted, pa.string()),
            "molecule_key": pa.array([agg_mk[ik] for ik in ik14_sorted], pa.string()),
            "smiles": pa.array([agg_smi[ik] for ik in ik14_sorted], pa.string()),
            "cv_fold": pa.array(folds, pa.int32()),
            "is_e180_only": pa.array(is_e180_only, pa.bool_()),
            "n_spectra": pa.array([int(agg_n_spec[ik]) for ik in ik14_sorted], pa.int32()),
            "n_libs": pa.array([len(agg_libs[ik]) for ik in ik14_sorted], pa.int32()),
            "has_pos": pa.array([ik in agg_pos for ik in ik14_sorted], pa.bool_()),
            "has_neg": pa.array([ik in agg_neg for ik in ik14_sorted], pa.bool_()),
            "lib_acquires_pos": pa.array(lib_acq_pos, pa.bool_()),
            "lib_acquires_neg": pa.array(lib_acq_neg, pa.bool_()),
            "has_dual_lib": pa.array(has_dual_lib, pa.bool_()),
            "has_pub_dual_lib": pa.array(has_pub_dual_lib, pa.bool_()),
        }
        class_counts_all: dict[str, int] = {}
        class_counts_non_e180: dict[str, int] = {}
        for c in ADDUCT_CLASSES:
            ys = [int(c in agg_classes[ik]) for ik in ik14_sorted]
            cols_data[f"y_{c}"] = pa.array(ys, pa.int8())
            class_counts_all[c] = int(sum(ys))
            class_counts_non_e180[c] = int(sum(1 for y, e in zip(ys, is_e180_only) if y and not e))

        tbl = pa.table(cols_data)
        out_pq = out_dir / "aprior_molecules.parquet"
        tmp = out_pq.with_name(f".{out_pq.name}.tmp.{os.getpid()}")
        try:
            pq.write_table(tbl, tmp, compression="zstd")
            os.replace(tmp, out_pq)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

        fold_counts = Counter(folds)
        n_total = len(ik14_sorted)
        n_e180 = int(sum(is_e180_only))
        manifest = {
            "what": "Wave D APRIOR zero-leakage molecule-level ESI adduct dataset (5-fold inchikey14 CV)",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - t0, 1),
            "source_combined_parquet": str(combined_path),
            "banned": {
                "path": str(banned_txt),
                "sha256": sha256_file(banned_txt),
                "counts": bcounts,
            },
            "dataset": {
                "path": str(out_pq),
                "sha256": sha256_file(out_pq),
                "bytes": out_pq.stat().st_size,
                "mb": round(out_pq.stat().st_size / 1e6, 2),
                "total_molecules": n_total,
                "non_e180_molecules": n_total - n_e180,
                "e180_only_molecules": n_e180,
                "has_pos_molecules": len(agg_pos),
                "has_neg_molecules": len(agg_neg),
                "has_both_pos_and_neg": len(agg_pos & agg_neg),
                "has_dual_lib_molecules": int(sum(has_dual_lib)),
                "has_pub_dual_lib_molecules": int(sum(has_pub_dual_lib)),
                "library_polarity": {
                    "dual_polarity_count": len(dual_polarity_libs),
                    "pos_only_count": len(pos_only_libs),
                    "neg_only_count": len(neg_only_libs),
                    "pos_only_libs": pos_only_libs,
                    "neg_only_libs": neg_only_libs,
                },
                "fold_counts": {str(f): int(fold_counts[f]) for f in range(N_FOLDS)},
                "class_counts_all": class_counts_all,
                "class_counts_non_e180": class_counts_non_e180,
                "dropped_banned_spectra": int(dropped_banned_spec),
                "dropped_unparseable_spectra": int(dropped_unparse_spec),
                "dropped_unmapped_adduct_spectra": int(dropped_unmapped_adduct),
            },
            "zero_leakage_pre_audit": {
                "molecules_vs_banned_full_or_14_or_ik14": 0,
                "cross_fold_inchikey14_overlap": 0,
            },
        }
        man_path = out_dir / "aprior_manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2) + "\n")
        log(
            f"DONE in {manifest['seconds']} s -> {out_pq} ({n_total:,} clean unique InChIKey14 molecules; "
            f"{n_total - n_e180:,} non-e180, {n_e180:,} e180-only; {manifest['dataset']['mb']} MB)"
        )
        return manifest


def audit_external_zero_leakage(
    out_dir: Path = OUT_DIR_DEFAULT,
    *,
    processes: int = 16,
) -> dict[str, Any]:
    """Independent read-only audit asserting 0 full / 0 key14 / 0 stored ik14 / 0 FRESH RDKit InChIKey14
    overlap against ALL 8 forbidden sources (incl. CASMI 2022 & CASMI 2017) + 0 cross-fold overlap."""
    from pipeline.evaluation.identity import load_protected

    t0 = time.time()
    out_dir = Path(out_dir)
    pq_path = out_dir / "aprior_molecules.parquet"
    if not pq_path.is_file():
        raise FileNotFoundError(f"{pq_path} missing; run prepare_aprior.py first")

    tbl = pq.read_table(pq_path, columns=["inchikey14", "molecule_key", "smiles", "cv_fold"])
    iks = tbl.column("inchikey14").to_pylist()
    mks = tbl.column("molecule_key").to_pylist()
    smis = tbl.column("smiles").to_pylist()
    folds = tbl.column("cv_fold").to_numpy().astype(np.int32)

    # Fresh RDKit-recomputed InChIKey14 directly from the saved SMILES!
    log(f"Recomputing FRESH RDKit InChIKey14 on {len(smis):,} APRIOR molecules ({processes} procs)...")
    rdkit_res = canon_and_ik14_parallel(smis, processes=processes)
    fresh_iks = [rik for _, rik in rdkit_res]
    n_bad_parse = sum(1 for cs, rik in rdkit_res if cs is None or not rik)
    if n_bad_parse > 0:
        raise RuntimeError(f"APRIOR dataset has {n_bad_parse} unparseable SMILES!")

    # All 8 forbidden sources (CASMI is read ONLY inside this read-only audit!)
    reg_banned: set[str] = set()
    if IDENTITY_REGISTRY.is_file():
        reg = pq.read_table(IDENTITY_REGISTRY, columns=["key", "datasets", "protected_group"]).to_pandas()
        ds_str = reg["datasets"].astype(str)
        mask = reg["protected_group"].astype(bool) | ds_str.str.contains(
            "casmi2022_transfer|casmi2017|enveda_natural_products|timsbench_plant_standards",
            case=False,
        )
        reg_banned = set(reg.loc[mask, "key"].tolist())

    sources: dict[str, set[str]] = {
        "exclude_keys": read_key_file(FROZEN_DIR / "exclude_keys.txt"),
        "exclude_alias_keys": read_key_file(FROZEN_DIR / "exclude_alias_keys.txt"),
        "final_slice_t1_protected": set(load_protected(FROZEN_DIR)["keys"]),
        "identity_registry_protected_and_eval": reg_banned,
        "unseen_dev_answers": collect_unseen_dev_answers(),
        "placeholder_answers": collect_placeholder_answer_keys(PLACEHOLDER_ANSWERS),
        "casmi2022_answers": set(catalog.answers("casmi2022_transfer")["metric_key"].tolist()),
        "casmi2017_answers": set(catalog.answers("casmi2017")["metric_key"].tolist()),
    }

    checks: dict[str, Any] = {}
    for src_name, src_set in sources.items():
        src14 = {k[:14] for k in src_set}
        h_full = sum(1 for k in mks if k in src_set)
        h_key14 = sum(1 for k in mks if k[:14] in src14)
        h_stored_ik14 = sum(1 for ik in iks if ik and ik[:14] in src14)
        h_rdkit_ik14 = sum(1 for ik in fresh_iks if ik and ik[:14] in src14)
        checks[src_name] = {
            "source_keys": len(src_set),
            "source_keys14": len(src14),
            "full": h_full,
            "key14": h_key14,
            "stored_ik14": h_stored_ik14,
            "rdkit_ik14": h_rdkit_ik14,
        }
        if h_full or h_key14 or h_stored_ik14 or h_rdkit_ik14:
            raise RuntimeError(
                f"APRIOR EXTERNAL ZERO-LEAKAGE AUDIT FAILED on {src_name}: "
                f"full={h_full}, key14={h_key14}, stored_ik14={h_stored_ik14}, rdkit_ik14={h_rdkit_ik14}"
            )

    # Check 0 cross-fold overlap (stored ik14 AND fresh RDKit ik14)
    fold_sets_stored = [set() for _ in range(N_FOLDS)]
    fold_sets_rdkit = [set() for _ in range(N_FOLDS)]
    for ik, rik, f in zip(iks, fresh_iks, folds.tolist()):
        fold_sets_stored[f].add(ik)
        fold_sets_rdkit[f].add(rik)
    cross_stored = 0
    cross_rdkit = 0
    for i in range(N_FOLDS):
        for j in range(i + 1, N_FOLDS):
            cross_stored += len(fold_sets_stored[i] & fold_sets_stored[j])
            cross_rdkit += len(fold_sets_rdkit[i] & fold_sets_rdkit[j])
    if cross_stored or cross_rdkit:
        raise RuntimeError(f"APRIOR cross-fold InChIKey14 leakage: stored={cross_stored}, rdkit={cross_rdkit}")

    report = {
        "status": "PASS",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": str(pq_path),
        "dataset_sha256": sha256_file(pq_path),
        "total_molecules": len(iks),
        "unparseable_smiles": 0,
        "cross_fold_stored_ik14_overlap": cross_stored,
        "cross_fold_rdkit_ik14_overlap": cross_rdkit,
        "seconds": round(time.time() - t0, 1),
        "checks": checks,
    }
    audit_path = out_dir / "external_zero_leakage_audit.json"
    audit_path.write_text(json.dumps(report, indent=2) + "\n")
    log(f"APRIOR EXTERNAL ZERO-LEAKAGE AUDIT PASSED (0/0/0 across all 8 forbidden sources!) -> {audit_path}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--audit-external", action="store_true", help="run read-only 8-source external zero-leakage audit (incl. CASMI + RDKit InChIKey14)")
    args = ap.parse_args()
    if args.audit_external:
        rep = audit_external_zero_leakage(Path(args.out), processes=args.processes)
        print(json.dumps(rep, indent=2))
        return
    prepare_aprior_dataset(Path(args.out), processes=args.processes)


if __name__ == "__main__":
    main()
