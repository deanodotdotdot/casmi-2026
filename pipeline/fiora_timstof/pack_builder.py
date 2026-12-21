"""Leak-free IK14-disjoint REAL-spectra-only pack builder for FIORA-timsTOF v2 (0 CU, CPU only).

Ingests ONLY clean real measured MS/MS spectra from permitted public & competition sources:
  - `$INPUTS/clean/combined.parquet` (filtered to all 10 competition adducts, zero NIST)
  - `$INPUTS/track1_w9g_metasci_timstof/metasci_clean.parquet` (CC0 Bruker timsTOF Pro 2)
  - `$INPUTS/w14_t27_extlib_gapfill/extlib_gapfill_0iso.parquet` (CC0 GNPS multiplex real spectra)
Zero simulated spectra and zero NIST spectra are ever read or included.

Strict anti-leakage guarantees (zero CASMI / `sealed_1_3` reads):
  1. Standard IK14-disjoint split matching GLACIER v2, FLARE v1/v2, ranker_ens4, and W13-C1 v2:
     exact 15,953-key ban union (`collect_banned_keys(include_dev04=False)` + protected
     `final_slice_t1` keys + `metric_key` & `plain_ik14` of all 4 dev04 datasets).
  2. Fresh RDKit stereo-free canonicalization + fresh RDKit `InChIKey[:14]` re-check
     against all 15,953 banned keys (asserts `0` overlap).
  3. NO benzene/flavone/steroid Murcko-scaffold ban by default (`--exclude-dev-murcko` opt-in only),
     preserving natural-product fragmentation physics while maintaining 0 identity overlap.
  4. 5% held-out internal `IK14`-disjoint validation split (asserts `0` train/val IK14 overlap).

Outputs in `--out` (default `build/w18b_c2a_fiora_ik14_v2/pack/`):
  - `molecules.parquet`: `(mol_idx, canonical_smiles, ik14, murcko, mol_mass, is_val, has_non_e180, has_e180)`
  - `spectra.npz`: compact CSR peak arrays + stepped CE (`ce_kind`, `ce_min`, `ce_ev`, `ce_max`, `ce_known`)
  - `manifest.json`: full audit record (opened paths + SHA-256, 0 CASMI reads, 0 IK14 overlap)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import identity as ID  # noqa: E402
from pipeline.fiora_timstof.chemistry import (  # noqa: E402
    ADDUCTS,
    COMPETITION_ADDUCTS,
    INSTRUMENTS,
    MAX_ATOMS,
    adduct_id,
    ce_features,
    instrument_id,
    strip_stereo,
)
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEV_DATASETS: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
EXPECTED_BAN_CANONICAL = 15330
EXPECTED_BAN_FULL = 15953
MAX_PEAKS_PER_SPEC = 48
MIN_PEAK_REL = 0.005
MAX_MOL_MASS = 1500.0
VAL_FRACTION = 0.05


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_path(path: Path) -> Path:
    s = str(path).lower()
    if "casmi" in s or "sealed_1_3" in s:
        raise PermissionError(f"STRICT LOCK: refused reading forbidden path {path}")
    return path


def _hash01(s: str) -> float:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") / float(1 << 64)


def _mol_worker(smiles_chunk: list[str]) -> list[tuple[str, str | None, str, str, float, int]]:
    """Worker: stereo-free canonical SMILES, fresh RDKit IK14, Murcko scaffold, exact mass, n_atoms."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str | None, str, str, float, int]] = []
    for raw in smiles_chunk:
        canon = strip_stereo(raw)
        if canon is None:
            out.append((raw, None, "", "", 0.0, 0))
            continue
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            out.append((raw, None, "", "", 0.0, 0))
            continue
        na = mol.GetNumAtoms()
        mass = float(Descriptors.ExactMolWt(mol))
        if na < 2 or na > MAX_ATOMS or not (40.0 <= mass <= MAX_MOL_MASS):
            out.append((raw, None, "", "", mass, na))
            continue
        try:
            ik14 = (Chem.MolToInchiKey(mol) or "")[:14]
        except Exception:
            ik14 = ""
        try:
            murcko = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or ""
        except Exception:
            murcko = ""
        out.append((raw, canon, ik14, murcko, mass, na))
    return out


def _build_ban_and_dev_scaffolds(opened: list[dict[str, Any]]) -> tuple[set[str], set[str], dict[str, Any]]:
    """Build the exact 15,953-key ban union + dev04 Murcko diagnostic set (0 CASMI reads)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    frozen = ROOT / "legacy-pipeline/benchmark/frozen"
    for fname in ("final_slice_t1.txt", "tier1.json", "alias_keys_t1.json", "exclude_keys.txt", "exclude_alias_keys.txt"):
        p = _guard_path(frozen / fname)
        opened.append({"path": str(p), "role": "ban_source", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})

    banned, st = collect_banned_keys(ROOT, include_dev04=False)
    prot = ID.load_protected(frozen)
    assert set(prot["keys"]) <= banned, "protected keys missing from banned set"

    metric: set[str] = set()
    plain: set[str] = set()
    dev_smiles: set[str] = set()
    for ds, h in DEV_DATASETS.items():
        p = _guard_path(INPUTS / "evaluation" / ds / h / "answers.parquet")
        opened.append({"path": str(p), "role": "dev04_ban_answers", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})
        a = pq.read_table(p, columns=["metric_key", "plain_ik14", "answer_smiles"]).to_pandas()
        metric |= set(a["metric_key"].dropna().astype(str))
        plain |= set(a["plain_ik14"].dropna().astype(str))
        dev_smiles |= set(a["answer_smiles"].dropna().astype(str))

    canonical = banned | metric
    full_ban = canonical | plain
    assert len(canonical) == EXPECTED_BAN_CANONICAL, f"Expected {EXPECTED_BAN_CANONICAL}, got {len(canonical)}"
    assert len(full_ban) == EXPECTED_BAN_FULL, f"Expected {EXPECTED_BAN_FULL}, got {len(full_ban)}"

    dev_murcko: set[str] = set()
    for s in dev_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or ""
            if sc:
                dev_murcko.add(sc)

    ban_stats = {
        **st,
        "protected_keys": prot["n_keys"],
        "dev04_metric_keys": len(metric),
        "canonical_total": len(canonical),
        "applied_full_ban_keys": len(full_ban),
        "dev04_unique_answer_smiles": len(dev_smiles),
        "dev04_nonempty_murcko_scaffolds": len(dev_murcko),
        "casmi_files_read": 0,
    }
    return full_ban, dev_murcko, ban_stats


def _filter_top_peaks(mzs: Any, ints: Any, top_k: int = MAX_PEAKS_PER_SPEC) -> tuple[np.ndarray, np.ndarray]:
    if mzs is None or ints is None:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float16)
    m = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(ints, dtype=np.float64)
    n = min(len(m), len(it))
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float16)
    m, it = m[:n], it[:n]
    ok = np.isfinite(m) & np.isfinite(it) & (m >= 20.0) & (m <= 2000.0) & (it > 0.0)
    m, it = m[ok], it[ok]
    if len(it) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float16)
    mx = float(it.max())
    if mx <= 0.0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float16)
    it = it / mx
    keep = it >= MIN_PEAK_REL
    m, it = m[keep], it[keep]
    if len(it) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float16)
    if len(it) > top_k:
        idx = np.argsort(-it, kind="stable")[:top_k]
        m, it = m[idx], it[idx]
    order = np.argsort(m, kind="stable")
    return m[order].astype(np.float32), it[order].astype(np.float16)


def build_pack(
    out_dir: Path,
    *,
    n_proc: int = 12,
    exclude_dev_murcko: bool = False,
    max_spectra_per_mol_adduct: int = 12,
    max_e180_per_mol_adduct: int = 4,
    max_e180_rows: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opened: list[dict[str, Any]] = []

    _log("Building exact 15,953-key ban union (standard IK14-disjoint split, 0 CASMI reads)...")
    full_ban, dev_murcko, ban_stats = _build_ban_and_dev_scaffolds(opened)
    b14 = {k[:14] for k in full_ban if len(k) >= 14}
    _log(
        f"  ban={len(full_ban):,} keys, exclude_dev_murcko={exclude_dev_murcko} "
        f"(dev04 non-empty Murcko scaffolds={len(dev_murcko):,})"
    )

    # Load ALL 3 clean real measured spectrum libraries (zero NIST, zero simulated)
    allowed_adducts = set(COMPETITION_ADDUCTS)
    dfs: list[pd.DataFrame] = []

    def _load_std_table(path: Path, source_tag: str, force_inst: str | None = None) -> None:
        p = _guard_path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing required real-spectra source: {p}")
        opened.append({"path": str(p), "role": f"real_spectra:{source_tag}", "bytes": p.stat().st_size, "sha256": _sha256_file(p)})
        cols = [
            "ingest_lib", "normalized_smiles", "inchikey14", "molecule_key",
            "instrument_class", "instrument_type", "adduct", "precursor_mz",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
        ]
        pf = pq.ParquetFile(p)
        kept_chunks = []
        n_read = 0
        n_kept = 0
        for rg in range(pf.metadata.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            n_read += len(df)
            # Guard against any NIST rows ever sneaking into an input file
            lib_lower = df["ingest_lib"].fillna("").astype(str).str.lower()
            assert not lib_lower.str.contains("nist").any(), f"NIST spectrum detected in {p}!"
            m_add = df["adduct"].isin(allowed_adducts)
            df = df.loc[m_add]
            if df.empty:
                continue
            mk = df["molecule_key"].fillna("").astype(str)
            ik = df["inchikey14"].fillna("").astype(str)
            not_banned = ~((mk.isin(full_ban)) | (mk.str[:14].isin(b14)) | (ik.isin(full_ban)) | (ik.str[:14].isin(b14)))
            df = df.loc[not_banned]
            if df.empty:
                continue
            df = df.loc[df["normalized_smiles"].notna() & (df["num_peaks"] >= 1)]
            if df.empty:
                continue
            if force_inst is not None:
                df = df.copy()
                df["instrument_class"] = force_inst
            df["source_tag"] = source_tag
            kept_chunks.append(df)
            n_kept += len(df)
        if kept_chunks:
            dfs.append(pd.concat(kept_chunks, ignore_index=True))
        _log(f"  {source_tag}: read={n_read:,}, pre-filtered kept={n_kept:,}")

    _load_std_table(INPUTS / "clean" / "combined.parquet", "combined")
    _load_std_table(INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet", "metasci", force_inst="timsTOF")
    _load_std_table(INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet", "extlib_gapfill")

    raw_df = pd.concat(dfs, ignore_index=True)
    _log(f"Total pre-filtered real spectra: {len(raw_df):,}, unique raw SMILES: {raw_df['normalized_smiles'].nunique():,}")

    # Stereo-free canonicalization + fresh RDKit IK14 audit in parallel
    uniq_smiles = sorted(raw_df["normalized_smiles"].astype(str).unique())
    chunk_sz = max(1, (len(uniq_smiles) + n_proc * 4 - 1) // (n_proc * 4))
    chunks = [uniq_smiles[i : i + chunk_sz] for i in range(0, len(uniq_smiles), chunk_sz)]
    _log(f"Canonicalizing & auditing {len(uniq_smiles):,} unique structures on {n_proc} workers...")
    mol_info: dict[str, tuple[str, str, str, float]] = {}  # raw_smi -> (canon, ik14, murcko, mass)
    n_invalid = 0
    n_ik_drop = 0
    n_murcko_drop = 0
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for res in ex.map(_mol_worker, chunks):
            for raw, canon, ik14, murcko, mass, _na in res:
                if canon is None or not ik14:
                    n_invalid += 1
                    continue
                if ik14 in full_ban or ik14[:14] in b14:
                    n_ik_drop += 1
                    continue
                if exclude_dev_murcko and murcko and murcko in dev_murcko:
                    n_murcko_drop += 1
                    continue
                mol_info[raw] = (canon, ik14, murcko, mass)

    _log(
        f"Structure audit done: kept_raw={len(mol_info):,}, dropped_invalid={n_invalid:,}, "
        f"dropped_rdkit_ik14={n_ik_drop:,}, dropped_dev04_murcko={n_murcko_drop:,}"
    )

    # Deduplicate molecules by canonical stereo-free SMILES and assign 5% IK14-disjoint val split!
    canon_to_mol: dict[str, tuple[int, str, str, float, bool]] = {}  # canon -> (mol_idx, ik14, murcko, mass, is_val)
    raw_to_mol_idx: dict[str, int] = {}
    for raw, (canon, ik14, murcko, mass) in mol_info.items():
        if canon not in canon_to_mol:
            is_val = _hash01(f"fiora_timstof_v2|ik14|{ik14}") < VAL_FRACTION
            canon_to_mol[canon] = (len(canon_to_mol), ik14, murcko, mass, is_val)
        raw_to_mol_idx[raw] = canon_to_mol[canon][0]

    # Filter spectra to audited molecules
    raw_df["mol_idx"] = raw_df["normalized_smiles"].map(raw_to_mol_idx)
    raw_df = raw_df.dropna(subset=["mol_idx"]).copy()
    raw_df["mol_idx"] = raw_df["mol_idx"].astype(np.int32)
    raw_df["is_e180"] = (raw_df["ingest_lib"].astype(str) == "enveda-180").to_numpy(dtype=np.bool_)

    # Cap redundant spectra per (mol_idx, adduct, is_e180) so no single molecule dominates
    if max_spectra_per_mol_adduct > 0:
        rng = np.random.default_rng(20261211)
        perm = rng.permutation(len(raw_df))
        raw_df = raw_df.iloc[perm].reset_index(drop=True)
        grp_rank = raw_df.groupby(["mol_idx", "adduct", "is_e180"]).cumcount().to_numpy()
        cap_per_row = np.where(
            raw_df["is_e180"].to_numpy(),
            min(max_e180_per_mol_adduct, max_spectra_per_mol_adduct),
            max_spectra_per_mol_adduct,
        )
        raw_df = raw_df.loc[grp_rank < cap_per_row].reset_index(drop=True)

    if max_e180_rows is not None and max_e180_rows > 0:
        e180_idx = np.flatnonzero(raw_df["is_e180"].to_numpy())
        if len(e180_idx) > max_e180_rows:
            rng = np.random.default_rng(20261212)
            drop_idx = rng.choice(e180_idx, size=len(e180_idx) - max_e180_rows, replace=False)
            keep_mask = np.ones(len(raw_df), dtype=np.bool_)
            keep_mask[drop_idx] = False
            raw_df = raw_df.loc[keep_mask].reset_index(drop=True)

    # Build molecules dataframe and HARD-ASSERT zero IK14 overlap with ban union and train/val!
    mol_rows = [
        (idx, canon, ik14, murcko, mass, is_val)
        for canon, (idx, ik14, murcko, mass, is_val) in canon_to_mol.items()
    ]
    mol_rows.sort(key=lambda r: r[0])
    mols_df = pd.DataFrame(mol_rows, columns=["mol_idx", "canonical_smiles", "ik14", "murcko", "mol_mass", "is_val"])

    final_ik_overlap = int(mols_df["ik14"].isin(b14).sum())
    final_murcko_overlap = int((mols_df["murcko"].isin(dev_murcko) & (mols_df["murcko"] != "")).sum())
    train_ik = set(mols_df.loc[~mols_df["is_val"], "ik14"])
    val_ik = set(mols_df.loc[mols_df["is_val"], "ik14"])
    tv_ik_overlap = len(train_ik & val_ik)
    assert final_ik_overlap == 0, f"LEAKAGE: final_ik_overlap={final_ik_overlap}"
    assert tv_ik_overlap == 0, f"LEAKAGE: train_val_ik14_overlap={tv_ik_overlap}"
    if exclude_dev_murcko:
        assert final_murcko_overlap == 0, f"LEAKAGE: final_murcko_overlap={final_murcko_overlap}"
    _log(
        f"ANTI-LEAKAGE VERIFIED: unique_mols={len(mols_df):,} (val={int(mols_df['is_val'].sum()):,}), "
        f"ik14_overlap_with_ban=0, train_val_ik14_overlap=0, shared_dev04_murcko_mols={final_murcko_overlap:,}"
    )

    mol_is_val = mols_df["is_val"].to_numpy(dtype=np.bool_)
    raw_df["is_val"] = mol_is_val[raw_df["mol_idx"].to_numpy()]

    _log(f"Packing {len(raw_df):,} cleaned real spectra into CSR arrays...")
    n_spec = len(raw_df)
    m_list: list[np.ndarray] = []
    i_list: list[np.ndarray] = []
    keep_rows: list[int] = []

    mol_idx_arr = raw_df["mol_idx"].to_numpy(dtype=np.int32)
    add_arr = np.array([adduct_id(a) for a in raw_df["adduct"]], dtype=np.int8)
    inst_arr = np.array(
        [instrument_id(ic, it) for ic, it in zip(raw_df["instrument_class"], raw_df["instrument_type"])],
        dtype=np.int8,
    )
    ce_k_arr = np.zeros(n_spec, dtype=np.int8)
    ce_min_arr = np.zeros(n_spec, dtype=np.float32)
    ce_v_arr = np.zeros(n_spec, dtype=np.float32)
    ce_max_arr = np.zeros(n_spec, dtype=np.float32)
    ce_kn_arr = np.zeros(n_spec, dtype=np.bool_)
    for idx, ce in enumerate(raw_df["collision_energy_ev"]):
        ck, cmin, cmean, cmax, ckn = ce_features(ce)
        ce_k_arr[idx] = ck
        ce_min_arr[idx] = cmin
        ce_v_arr[idx] = cmean
        ce_max_arr[idx] = cmax
        ce_kn_arr[idx] = ckn

    prec_arr = raw_df["precursor_mz"].fillna(0.0).to_numpy(dtype=np.float32)
    is_e180_arr = raw_df["is_e180"].to_numpy(dtype=np.bool_)
    is_val_arr = raw_df["is_val"].to_numpy(dtype=np.bool_)
    is_timstof_np_arr = (inst_arr == 1) & (~is_e180_arr)

    mzs_col = raw_df["ms2_mzs"].tolist()
    its_col = raw_df["ms2_normalized_intensities"].tolist()
    for idx in range(n_spec):
        pm, pi = _filter_top_peaks(mzs_col[idx], its_col[idx], MAX_PEAKS_PER_SPEC)
        if len(pm) == 0:
            continue
        m_list.append(pm)
        i_list.append(pi)
        keep_rows.append(idx)

    keep_idx = np.asarray(keep_rows, dtype=np.int64)
    n_final = len(keep_idx)
    peak_ptr = np.zeros(n_final + 1, dtype=np.int64)
    for k, pm in enumerate(m_list):
        peak_ptr[k + 1] = peak_ptr[k] + len(pm)
    peak_mz = np.concatenate(m_list).astype(np.float32) if m_list else np.zeros(0, dtype=np.float32)
    peak_int = np.concatenate(i_list).astype(np.float16) if i_list else np.zeros(0, dtype=np.float16)

    # Record per-molecule source flags (`has_non_e180`, `has_e180`) for exact exposure_did audits!
    kept_mols = mol_idx_arr[keep_idx]
    kept_e180 = is_e180_arr[keep_idx]
    has_non_e180 = np.zeros(len(mols_df), dtype=np.bool_)
    has_e180 = np.zeros(len(mols_df), dtype=np.bool_)
    has_non_e180[kept_mols[~kept_e180]] = True
    has_e180[kept_mols[kept_e180]] = True
    mols_df["has_non_e180"] = has_non_e180
    mols_df["has_e180"] = has_e180

    # Write molecules.parquet & spectra.npz (zero pickle!)
    mols_path = out_dir / "molecules.parquet"
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), mols_path, compression="zstd")

    spec_path = out_dir / "spectra.npz"
    np.savez_compressed(
        spec_path,
        peak_ptr=peak_ptr,
        peak_mz=peak_mz,
        peak_int=peak_int,
        mol_idx=kept_mols,
        adduct=add_arr[keep_idx],
        instrument=inst_arr[keep_idx],
        ce_kind=ce_k_arr[keep_idx],
        ce_min=ce_min_arr[keep_idx],
        ce_ev=ce_v_arr[keep_idx],
        ce_max=ce_max_arr[keep_idx],
        ce_known=ce_kn_arr[keep_idx],
        prec_mz=prec_arr[keep_idx],
        is_e180=kept_e180,
        is_timstof_np=is_timstof_np_arr[keep_idx],
        is_val=is_val_arr[keep_idx],
    )

    add_kept = add_arr[keep_idx]
    inst_kept = inst_arr[keep_idx]
    val_kept = is_val_arr[keep_idx]
    ce_k_kept = ce_k_arr[keep_idx]
    src_counts = raw_df.iloc[keep_idx]["source_tag"].value_counts().to_dict()

    manifest = {
        "schema_version": "fiora_timstof_pack/v2",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.time() - t0, 2),
        "real_spectra_only": True,
        "zero_simulated_spectra": True,
        "zero_nist": True,
        "casmi_files_read": 0,
        "exclude_dev_murcko": exclude_dev_murcko,
        "val_split_mode": "ik14_disjoint_5pct",
        "anti_leakage": {
            **ban_stats,
            "dropped_invalid_rdkit": n_invalid,
            "dropped_rdkit_ik14_recheck": n_ik_drop,
            "dropped_dev04_murcko": n_murcko_drop,
            "final_ik14_overlap_with_ban": final_ik_overlap,
            "train_val_ik14_overlap": tv_ik_overlap,
            "shared_dev04_nonempty_murcko_mols": final_murcko_overlap,
        },
        "counts": {
            "unique_molecules": int(len(mols_df)),
            "train_molecules": int((~mols_df["is_val"]).sum()),
            "train_non_e180_molecules": int((~mols_df["is_val"] & mols_df["has_non_e180"]).sum()),
            "val_molecules": int(mols_df["is_val"].sum()),
            "total_spectra": int(n_final),
            "train_spectra": int((~val_kept).sum()),
            "val_spectra": int(val_kept.sum()),
            "e180_spectra": int(kept_e180.sum()),
            "non_e180_spectra": int((~kept_e180).sum()),
            "timstof_non_e180_spectra": int(is_timstof_np_arr[keep_idx].sum()),
            "stepped_ce_spectra": int((ce_k_kept == 2).sum()),
            "single_ce_spectra": int((ce_k_kept == 1).sum()),
            "missing_ce_spectra": int((ce_k_kept == 0).sum()),
            "total_peaks": int(len(peak_mz)),
            "mean_peaks_per_spectrum": round(float(len(peak_mz) / max(n_final, 1)), 2),
        },
        "by_source": {str(k): int(v) for k, v in src_counts.items()},
        "by_adduct": {ADDUCTS[i]: int((add_kept == i).sum()) for i in range(len(ADDUCTS))},
        "by_instrument": {INSTRUMENTS[i]: int((inst_kept == i).sum()) for i in range(len(INSTRUMENTS))},
        "files": {
            "molecules.parquet": {"bytes": mols_path.stat().st_size, "sha256": _sha256_file(mols_path)},
            "spectra.npz": {"bytes": spec_path.stat().st_size, "sha256": _sha256_file(spec_path)},
        },
        "opened_paths": opened,
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    _log(
        f"Pack written to {out_dir} in {time.time() - t0:.1f}s: "
        f"{len(mols_df):,} mols, {n_final:,} real spectra "
        f"(non_e180={int((~kept_e180).sum()):,}, e180={int(kept_e180.sum()):,}; "
        f"molecules.parquet {mols_path.stat().st_size/1e6:.1f} MB, spectra.npz {spec_path.stat().st_size/1e6:.1f} MB)"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build leak-free IK14-disjoint REAL-spectra pack for FIORA-timsTOF v2.")
    ap.add_argument("--out", type=Path, default=OUT / "w18b_c2a_fiora_ik14_v2" / "pack")
    ap.add_argument("--n-proc", type=int, default=12)
    ap.add_argument("--exclude-dev-murcko", action="store_true")
    ap.add_argument("--max-per-mol-adduct", type=int, default=12)
    ap.add_argument("--max-e180-per-mol-adduct", type=int, default=4)
    ap.add_argument("--max-e180-rows", type=int, default=0)
    args = ap.parse_args(argv)
    build_pack(
        args.out,
        n_proc=args.n_proc,
        exclude_dev_murcko=args.exclude_dev_murcko,
        max_spectra_per_mol_adduct=args.max_per_mol_adduct,
        max_e180_per_mol_adduct=args.max_e180_per_mol_adduct,
        max_e180_rows=(args.max_e180_rows if args.max_e180_rows > 0 else None),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
