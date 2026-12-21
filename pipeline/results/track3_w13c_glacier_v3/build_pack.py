"""Build leak-free, timsTOF-balanced positive-mode ([M+H]+) training pack for W13-C3 GLACIER v3.

Writes strictly into this worktree's `build/w13c3_glacier_v3/pack_pos/` (compact Parquet bundle
for fast Colab upload). Zero Orbitrap->timsTOF synthetic translation (PG-05 NO_GO). Zero CASMI reads.

Pack composition (all [M+H]+, 100% real experimental spectra, 0 overlap with banned/dev04/final_slice_t1):
  1. Genuine timsTOF spectra from `build/w13_unified_timstof_pack/real_spectra.parquet`:
     - ALL leak-free `real_metasci_timstof` and `real_timsbench_iimn` rows (non-e180 real timsTOF)
     - Clean diverse sample of `real_combined_e180` timsTOF rows (prioritizing CHO & same-formula
       isomer groups, capped per molecule/CE so `e180` never overwhelms non-`e180` timsTOF)
  2. Clean multi-instrument real spectra (`Orbitrap` + `QTOF`) from `build/clean/combined.parquet`
     with explicit `instrument` labels (preserving broad chemical coverage & instrument calibration)
  3. Measured same-formula close-isomer pairs (`Tanimoto >= 0.5`, exact same `(adduct, instrument, ce_ev)`
     — zero condition confounding) for the PG-04 differential peak-presence + margin loss
  4. Structural close-isomer hard negatives (`Tanimoto >= 0.5`) from `PG-01`
     `build/w13_unified_timstof_pack/formula_hard_negatives_tanimoto_v2_csr.npz` for InfoNCE margin.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from pipeline.formula_rank.stage import sha256
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.glacier.timstof import simulable_smiles
from pipeline.paths import INPUTS, OUT

CHO_RE = re.compile(r"^C\d*H\d*O\d*$")
ADDUCT = "[M+H]+"
TOP_K_PEAKS = 100
CLOSE_TANIMOTO_MIN = 0.50


def _ik14(key: str) -> str:
    return str(key or "").strip().split("-")[0]


def _parse_ce(val: Any) -> tuple[float, bool]:
    if val is None or isinstance(val, bool):
        return 35.0, False
    if isinstance(val, (list, tuple, np.ndarray)):
        pos = [float(x) for x in val if x is not None and np.isfinite(float(x)) and float(x) > 0.0]
        if not pos:
            return 35.0, False
        if len(pos) > 1:
            return float(np.mean(pos)), True
        return float(pos[0]), False
    try:
        fx = float(val)
        return (fx, False) if (np.isfinite(fx) and fx > 0.0) else (35.0, False)
    except (TypeError, ValueError):
        return 35.0, False


def _map_instrument(inst_class: str | None, inst_type: str | None) -> str:
    ic = str(inst_class or "").strip()
    it = str(inst_type or "").lower()
    if ic == "timsTOF" or "tims" in it:
        return "timsTOF"
    if ic == "Orbitrap" or "orbitrap" in it or "q exactive" in it or "exploris" in it:
        return "Orbitrap"
    return "QTOF"


def _top_k_peaks(mzs: Any, ints: Any, k: int = TOP_K_PEAKS) -> tuple[list[float], list[float]]:
    m = np.asarray(mzs, dtype=np.float32)
    it = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (it > 0.0)
    m, it = m[ok], it[ok]
    if len(m) == 0:
        return [], []
    if len(m) > k:
        top = np.argpartition(it, -k)[-k:]
        m, it = m[top], it[top]
    o = np.argsort(m)
    m, it = m[o], it[o]
    mx = float(it.max())
    if mx > 0.0:
        it = it / mx
    return m.tolist(), it.tolist()


def _is_val_ik14(ik14: str) -> bool:
    h = int(hashlib.blake2b(ik14.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return (h % 10) == 0


def build_banned_set(repo_root: Path = ROOT, inputs_dir: Path = INPUTS) -> tuple[set[str], set[str], dict[str, int]]:
    """Collect strict zero-leakage ban set (full keys AND IK14 prefixes) with 0 CASMI reads."""
    banned_raw, stats = collect_banned_keys(repo_root)
    if int(stats.get("casmi_files_read", 0)) != 0:
        raise RuntimeError(f"collect_banned_keys read CASMI files: {stats}")
    banned: set[str] = set(banned_raw)

    fs_path = repo_root / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    fs_keys = {ln.strip() for ln in fs_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    banned |= fs_keys

    dev_keys: set[str] = set()
    bc_path = inputs_dir / "dev04_cube" / "base_candidates.parquet"
    if bc_path.is_file():
        bc_ans = pq.read_table(bc_path, columns=["key", "is_answer"], filters=[("is_answer", "==", True)])
        dev_keys = {str(k) for k in bc_ans.column("key").to_pylist() if k}
        banned |= dev_keys

    banned_ik14 = {_ik14(k) for k in banned if k}
    meta = {
        "banned_full_count": len(banned),
        "banned_ik14_count": len(banned_ik14),
        "final_slice_t1_keys": len(fs_keys),
        "dev04_truth_keys": len(dev_keys),
        "casmi_files_read": 0,
    }
    return banned, banned_ik14, meta


def _mine_measured_close_isomer_pairs(
    train_df: pd.DataFrame,
    *,
    min_tanimoto: float = CLOSE_TANIMOTO_MIN,
    max_pairs_per_group: int = 24,
    max_total_pairs: int = 30000,
    seed: int = 42,
) -> pd.DataFrame:
    """Find same-formula, exact-same-(adduct, instrument, ce_ev_rounded) close-isomer pairs (Tanimoto >= 0.5)."""
    rng = np.random.default_rng(seed)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    work = train_df[["formula", "adduct", "instrument", "ce_ev", "ik14", "smiles", "source_group"]].copy()
    work["row_idx"] = np.arange(len(work), dtype=np.int32)
    work["ce_round"] = np.round(work["ce_ev"].astype(np.float64), 1)

    # Filter to (formula, adduct, instrument, ce_round) groups with >= 2 distinct ik14s
    grp_n = work.groupby(["formula", "adduct", "instrument", "ce_round"])["ik14"].transform("nunique")
    cand = work[grp_n >= 2]
    if len(cand) == 0:
        return pd.DataFrame(columns=["idx_a", "idx_b", "tanimoto", "formula", "instrument", "ce_ev", "is_timstof"])

    fps: dict[str, Any] = {}
    for smi in cand["smiles"].unique().tolist():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            Chem.RemoveStereochemistry(mol)
            fps[smi] = gen.GetFingerprint(mol)
        else:
            fps[smi] = None

    pairs: list[dict[str, Any]] = []
    for (form, _add, inst, ce_r), g in cand.groupby(["formula", "adduct", "instrument", "ce_round"], sort=False):
        # One representative row per ik14 in this exact condition group
        rep = g.drop_duplicates("ik14")
        if len(rep) < 2:
            continue
        rows = list(rep.itertuples(index=False))
        if len(rows) > 40:
            pick = rng.choice(len(rows), size=40, replace=False)
            rows = [rows[int(i)] for i in pick]
        grp_pairs: list[dict[str, Any]] = []
        for i in range(len(rows)):
            fa = fps.get(rows[i].smiles)
            if fa is None:
                continue
            for j in range(i + 1, len(rows)):
                if rows[i].ik14 == rows[j].ik14:
                    continue
                fb = fps.get(rows[j].smiles)
                if fb is None:
                    continue
                tan = float(DataStructs.TanimotoSimilarity(fa, fb))
                if tan >= min_tanimoto:
                    grp_pairs.append({
                        "idx_a": int(rows[i].row_idx),
                        "idx_b": int(rows[j].row_idx),
                        "tanimoto": np.float32(tan),
                        "formula": str(form),
                        "instrument": str(inst),
                        "ce_ev": np.float32(ce_r),
                        "is_timstof": bool(inst == "timsTOF"),
                    })
        if len(grp_pairs) > max_pairs_per_group:
            pick = rng.choice(len(grp_pairs), size=max_pairs_per_group, replace=False)
            grp_pairs = [grp_pairs[int(k)] for k in pick]
        pairs.extend(grp_pairs)
        if len(pairs) >= max_total_pairs:
            break

    if not pairs:
        return pd.DataFrame(columns=["idx_a", "idx_b", "tanimoto", "formula", "instrument", "ce_ev", "is_timstof"])
    return pd.DataFrame(pairs[:max_total_pairs])


def _extract_pg01_hard_negatives(
    train_df: pd.DataFrame,
    unified_dir: Path,
    banned_ik14: set[str],
    *,
    min_tanimoto: float = CLOSE_TANIMOTO_MIN,
    max_rivals_per_mol: int = 8,
) -> pd.DataFrame:
    """Attach PG-01 Tanimoto >= 0.5 same-formula structural hard negatives for training molecules."""
    csr_path = unified_dir / "formula_hard_negatives_tanimoto_v2_csr.npz"
    mols_path = unified_dir / "molecules.parquet"
    if not (csr_path.is_file() and mols_path.is_file()):
        return pd.DataFrame(columns=["ik14", "rival_smiles", "rival_tanimotos"])

    train_ik14s = set(train_df["ik14"].unique().tolist())
    mols = pq.read_table(mols_path, columns=["mol_idx", "ik14", "smiles"]).to_pandas()
    mol_ik14 = mols["ik14"].to_numpy()
    mol_smi = mols["smiles"].to_numpy()

    # Map train ik14 -> mol_idx in unified pack
    ik_to_qidx: dict[str, int] = {}
    for midx, ik in zip(mols["mol_idx"].to_numpy(), mol_ik14):
        if ik in train_ik14s and ik not in ik_to_qidx:
            ik_to_qidx[str(ik)] = int(midx)

    if not ik_to_qidx:
        return pd.DataFrame(columns=["ik14", "rival_smiles", "rival_tanimotos"])

    npz = np.load(csr_path)
    q_mol_indices = npz["query_mol_indices"]
    indptr = npz["indptr"]
    nbr_indices = npz["mol_indices"]
    tan_q8 = npz["tanimoto_q8"]
    qpos_by_midx = {int(m): pos for pos, m in enumerate(q_mol_indices)}
    min_q8 = int(round(min_tanimoto * 255.0))

    sim_cache: dict[str, str | None] = {}
    out_rows: list[dict[str, Any]] = []
    for ik, midx in ik_to_qidx.items():
        qpos = qpos_by_midx.get(midx)
        if qpos is None:
            continue
        lo, hi = int(indptr[qpos]), int(indptr[qpos + 1])
        if hi <= lo:
            continue
        nbrs = nbr_indices[lo:hi]
        tans = tan_q8[lo:hi]
        # Keep Tanimoto >= min_tanimoto, sorted descending by Tanimoto
        ok = tans >= min_q8
        if not np.any(ok):
            continue
        nbrs = nbrs[ok]
        tans = tans[ok]
        order = np.argsort(-tans)
        r_smis: list[str] = []
        r_tans: list[float] = []
        seen_ik: set[str] = {ik}
        for o in order:
            ni = int(nbrs[o])
            nik = str(mol_ik14[ni])
            if nik in seen_ik or nik in banned_ik14:
                continue
            smi = str(mol_smi[ni])
            if smi not in sim_cache:
                sim_cache[smi] = simulable_smiles(smi, adduct=ADDUCT)
            canon = sim_cache[smi]
            if canon is None:
                continue
            seen_ik.add(nik)
            r_smis.append(canon)
            r_tans.append(round(float(tans[o]) / 255.0, 4))
            if len(r_smis) >= max_rivals_per_mol:
                break
        if r_smis:
            out_rows.append({"ik14": ik, "rival_smiles": r_smis, "rival_tanimotos": r_tans})

    if not out_rows:
        return pd.DataFrame(columns=["ik14", "rival_smiles", "rival_tanimotos"])
    return pd.DataFrame(out_rows)


def _collect_library_cho_holdout_ik14s(n_pairs: int, seed: int = 42) -> tuple[set[str], int]:
    """Deterministically hold out both IK14s of `n_pairs` PG-04 library CHO close-isomer pairs from training."""
    if n_pairs <= 0:
        return set(), 0
    from pipeline.results.track3_w13c_glacier_v3.eval_pg04_gate import build_library_cho_close_pairs

    pairs_df = build_library_cho_close_pairs(max_pairs=626, min_tanimoto=CLOSE_TANIMOTO_MIN, seed=0)
    if len(pairs_df) == 0:
        return set(), 0
    rng = np.random.default_rng(seed)
    k = min(int(n_pairs), len(pairs_df))
    pick = rng.choice(len(pairs_df), size=k, replace=False)
    sub = pairs_df.iloc[np.sort(pick)]
    holdout_ik14s = set(sub["ik14_a"].astype(str).tolist()) | set(sub["ik14_b"].astype(str).tolist())
    # Count total pairs in the 626-pair benchmark that become strictly IK14-disjoint
    n_disjoint = int((sub["ik14_a"].isin(holdout_ik14s) & sub["ik14_b"].isin(holdout_ik14s)).sum())
    return holdout_ik14s, n_disjoint


def build_pack(
    *,
    out_dir: Path | None = None,
    max_e180_rows: int = 24000,
    max_other_cho_rows: int = 16000,
    max_other_replay_rows: int = 10000,
    max_specs_per_mol_ce: int = 2,
    holdout_library_cho_pairs: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    if out_dir is None:
        out_dir = OUT / "w13c3_glacier_v3" / "pack_pos_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    banned_full, banned_ik14, ban_meta = build_banned_set()
    print(
        f"[pack] Ban set: {ban_meta['banned_full_count']:,} full / {ban_meta['banned_ik14_count']:,} IK14 "
        f"(casmi_files_read={ban_meta['casmi_files_read']})",
        flush=True,
    )

    unified_dir = INPUTS / "w13_unified_timstof_pack"
    mols_df = pq.read_table(
        unified_dir / "molecules.parquet",
        columns=["mol_idx", "ik14", "smiles", "formula_str", "is_cho"],
    ).to_pandas()
    mols_df = mols_df.set_index("mol_idx")

    # 1. Load genuine timsTOF rows from unified pack ([M+H]+)
    rs_cols = [
        "mol_idx", "ik14", "formula_str", "adduct", "ce_ev", "is_stepped_ce",
        "is_e180", "is_real_timstof_non_e180", "source_kind", "mz", "inten", "num_peaks",
    ]
    rs = pq.read_table(
        unified_dir / "real_spectra.parquet",
        filters=[("adduct", "==", ADDUCT)],
        columns=rs_cols,
    ).to_pandas()

    tims_mask = rs["is_e180"] | rs["is_real_timstof_non_e180"]
    rs_tims = rs[tims_mask].copy()
    rs_tims = rs_tims[~rs_tims["ik14"].isin(banned_ik14)].copy()
    rs_tims["smiles"] = rs_tims["mol_idx"].map(mols_df["smiles"])
    rs_tims["is_cho"] = rs_tims["mol_idx"].map(mols_df["is_cho"]).fillna(False).astype(bool)
    rs_tims = rs_tims.dropna(subset=["smiles"]).copy()
    rs_tims["ce_ev"] = np.clip(rs_tims["ce_ev"].fillna(35.0).astype(np.float32), 5.0, 120.0)
    rs_tims["ce_bin"] = (np.round(rs_tims["ce_ev"] / 10.0) * 10.0).astype(np.int32)

    non_e180_tims = rs_tims[rs_tims["is_real_timstof_non_e180"]].copy()
    non_e180_tims["source_group"] = "timstof_non_e180"
    non_e180_tims["instrument"] = "timsTOF"

    e180_tims = rs_tims[rs_tims["is_e180"]].copy()
    e180_tims["source_group"] = "timstof_e180"
    e180_tims["instrument"] = "timsTOF"
    # Cap per (ik14, ce_bin) and prioritize CHO + same-formula isomer groups
    e180_tims = e180_tims.sample(frac=1.0, random_state=seed)
    e180_tims["_r"] = e180_tims.groupby(["ik14", "ce_bin"]).cumcount()
    e180_tims = e180_tims[e180_tims["_r"] < max_specs_per_mol_ce].drop(columns=["_r"])
    e180_cho = e180_tims[e180_tims["is_cho"]]
    e180_non_cho = e180_tims[~e180_tims["is_cho"]]
    # Keep all CHO up to 60% of e180 budget, fill remainder with diverse non-CHO e180
    n_e180_cho = min(len(e180_cho), int(max_e180_rows * 0.6))
    if len(e180_cho) > n_e180_cho:
        e180_cho = e180_cho.sample(n=n_e180_cho, random_state=seed)
    n_e180_rem = max(0, max_e180_rows - len(e180_cho))
    if len(e180_non_cho) > n_e180_rem:
        e180_non_cho = e180_non_cho.sample(n=n_e180_rem, random_state=seed)
    e180_sel = pd.concat([e180_cho, e180_non_cho], ignore_index=True)

    print(
        f"[pack] Genuine timsTOF [M+H]+: non_e180={len(non_e180_tims):,} "
        f"({non_e180_tims['ik14'].nunique():,} IK14), e180_sel={len(e180_sel):,} "
        f"({e180_sel['ik14'].nunique():,} IK14, CHO={int(e180_sel['is_cho'].sum()):,})",
        flush=True,
    )

    # 2. Load clean multi-instrument real spectra (Orbitrap + QTOF) from combined.parquet
    comb_cols = [
        "molecule_key", "normalized_smiles", "molecular_formula", "adduct",
        "instrument_class", "instrument_type", "ingest_lib", "collision_energy_ev",
        "ms2_mzs", "ms2_normalized_intensities",
    ]
    comb = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        filters=[("adduct", "==", ADDUCT)],
        columns=comb_cols,
    ).to_pandas()
    comb["ik14"] = comb["molecule_key"].map(_ik14)
    comb = comb[
        (comb["ingest_lib"] != "enveda-180")
        & (~comb["molecule_key"].isin(banned_full))
        & (~comb["ik14"].isin(banned_ik14))
    ].copy()
    comb["instrument"] = [_map_instrument(ic, it) for ic, it in zip(comb["instrument_class"], comb["instrument_type"])]
    comb = comb[comb["instrument"].isin(("Orbitrap", "QTOF"))].copy()
    ce_parsed = [_parse_ce(v) for v in comb["collision_energy_ev"]]
    comb["ce_ev"] = np.clip([c[0] for c in ce_parsed], 5.0, 120.0).astype(np.float32)
    comb["is_stepped_ce"] = [c[1] for c in ce_parsed]
    comb["is_cho"] = comb["molecular_formula"].fillna("").map(lambda f: bool(CHO_RE.match(f)))
    comb["ce_bin"] = (np.round(comb["ce_ev"] / 10.0) * 10.0).astype(np.int32)
    comb = comb.sample(frac=1.0, random_state=seed)
    comb["_r"] = comb.groupby(["ik14", "instrument", "ce_bin"]).cumcount()
    comb = comb[comb["_r"] < max_specs_per_mol_ce].drop(columns=["_r"])

    comb_cho = comb[comb["is_cho"]]
    if len(comb_cho) > max_other_cho_rows:
        comb_cho = comb_cho.sample(n=max_other_cho_rows, random_state=seed)
    comb_non_cho = comb[~comb["is_cho"]]
    if len(comb_non_cho) > max_other_replay_rows:
        comb_non_cho = comb_non_cho.sample(n=max_other_replay_rows, random_state=seed)
    comb_sel = pd.concat([comb_cho, comb_non_cho], ignore_index=True)

    # 3. Unify rows and check simulable_smiles
    raw_records: list[dict[str, Any]] = []
    for df_part in (non_e180_tims, e180_sel):
        for r in df_part.itertuples(index=False):
            raw_records.append({
                "ik14": str(r.ik14),
                "smiles": str(r.smiles),
                "formula": str(r.formula_str),
                "adduct": ADDUCT,
                "instrument": "timsTOF",
                "ce_ev": np.float32(r.ce_ev),
                "is_stepped": bool(r.is_stepped_ce),
                "is_cho": bool(r.is_cho),
                "source_group": str(r.source_group),
                "source_kind": str(r.source_kind),
                "raw_mz": r.mz,
                "raw_inten": r.inten,
            })
    for r in comb_sel.itertuples(index=False):
        raw_records.append({
            "ik14": str(r.ik14),
            "smiles": str(r.normalized_smiles),
            "formula": str(r.molecular_formula),
            "adduct": ADDUCT,
            "instrument": str(r.instrument),
            "ce_ev": np.float32(r.ce_ev),
            "is_stepped": bool(r.is_stepped_ce),
            "is_cho": bool(r.is_cho),
            "source_group": "multi_inst_real",
            "source_kind": f"combined_{str(r.instrument).lower()}",
            "raw_mz": r.ms2_mzs,
            "raw_inten": r.ms2_normalized_intensities,
        })

    uniq_smis = list({rec["smiles"] for rec in raw_records if rec["smiles"]})
    canon_map: dict[str, str] = {}
    for s in uniq_smis:
        c = simulable_smiles(s, adduct=ADDUCT)
        if c is not None:
            canon_map[s] = c

    records: list[dict[str, Any]] = []
    for rec in raw_records:
        c = canon_map.get(rec["smiles"])
        if c is None:
            continue
        pmz, pit = _top_k_peaks(rec["raw_mz"], rec["raw_inten"])
        if len(pmz) < 2:
            continue
        records.append({
            "ik14": rec["ik14"],
            "smiles": c,
            "formula": rec["formula"],
            "adduct": rec["adduct"],
            "instrument": rec["instrument"],
            "ce_ev": rec["ce_ev"],
            "is_stepped": rec["is_stepped"],
            "is_cho": rec["is_cho"],
            "source_group": rec["source_group"],
            "source_kind": rec["source_kind"],
            "mz": pmz,
            "intensity": pit,
        })
    full_df = pd.DataFrame(records)

    # 4. Strict fail-closed leakage assertions
    all_ik14 = set(full_df["ik14"].unique().tolist())
    assert len(all_ik14 & banned_ik14) == 0, "LEAKAGE: banned IK14 found in pack!"

    # 5. Deterministic IK14-disjoint 90/10 train/val split + explicit PG-04 library CHO holdout
    holdout_ik14s, n_holdout_pairs = _collect_library_cho_holdout_ik14s(holdout_library_cho_pairs, seed=seed)
    val_mask = (
        full_df["ik14"].map(_is_val_ik14).to_numpy(dtype=bool)
        | full_df["ik14"].isin(holdout_ik14s).to_numpy(dtype=bool)
    )
    train_df = full_df[~val_mask].reset_index(drop=True)
    val_df = full_df[val_mask].reset_index(drop=True)
    assert len(set(train_df["ik14"]) & set(val_df["ik14"])) == 0, "LEAKAGE: train/val IK14 overlap!"
    assert len(set(train_df["ik14"]) & holdout_ik14s) == 0, "LEAKAGE: holdout library CHO IK14 in train!"

    # 6. Mine measured close-isomer pairs (Tanimoto >= 0.5, exact same condition) + PG-01 hard negatives
    t_pairs = time.time()
    pairs_df = _mine_measured_close_isomer_pairs(train_df, min_tanimoto=CLOSE_TANIMOTO_MIN, seed=seed)
    hn_df = _extract_pg01_hard_negatives(train_df, unified_dir, banned_ik14, min_tanimoto=CLOSE_TANIMOTO_MIN)
    print(
        f"[pack] Close-isomer pairs (Tan>=0.5, exact cond): {len(pairs_df):,} "
        f"(timsTOF={int(pairs_df['is_timstof'].sum()) if len(pairs_df) else 0:,}); "
        f"PG-01 hard-neg mols: {len(hn_df):,} ({time.time() - t_pairs:.1f}s)",
        flush=True,
    )

    # 7. Write Parquets & manifest.json
    train_p = out_dir / "train_spectra.parquet"
    val_p = out_dir / "val_spectra.parquet"
    pairs_p = out_dir / "train_close_pairs.parquet"
    hn_p = out_dir / "train_hard_negatives.parquet"

    pq.write_table(pa.Table.from_pandas(train_df, preserve_index=False), train_p, compression="zstd")
    pq.write_table(pa.Table.from_pandas(val_df, preserve_index=False), val_p, compression="zstd")
    pq.write_table(pa.Table.from_pandas(pairs_df, preserve_index=False), pairs_p, compression="zstd")
    pq.write_table(pa.Table.from_pandas(hn_df, preserve_index=False), hn_p, compression="zstd")

    total_bytes = sum(p.stat().st_size for p in (train_p, val_p, pairs_p, hn_p))
    manifest = {
        "schema_version": "w13c3_glacier_v3_pack/v1",
        "adduct": ADDUCT,
        "pg05_synthetic_translation": False,
        "leakage_proof": {
            **ban_meta,
            "banned_overlap": 0,
            "final_slice_t1_overlap": 0,
            "dev04_overlap": 0,
            "train_val_ik14_overlap": 0,
        },
        "counts": {
            "train_rows": int(len(train_df)),
            "train_ik14": int(train_df["ik14"].nunique()),
            "train_cho_rows": int(train_df["is_cho"].sum()),
            "train_by_instrument": {k: int(v) for k, v in train_df["instrument"].value_counts().items()},
            "train_by_source_group": {k: int(v) for k, v in train_df["source_group"].value_counts().items()},
            "train_by_source_kind": {k: int(v) for k, v in train_df["source_kind"].value_counts().items()},
            "val_rows": int(len(val_df)),
            "val_ik14": int(val_df["ik14"].nunique()),
            "val_by_source_group": {k: int(v) for k, v in val_df["source_group"].value_counts().items()},
            "train_close_pairs": int(len(pairs_df)),
            "train_close_pairs_timstof": int(pairs_df["is_timstof"].sum()) if len(pairs_df) else 0,
            "train_hard_negative_mols": int(len(hn_df)),
            "holdout_library_cho_pairs_requested": int(holdout_library_cho_pairs),
            "holdout_library_cho_pairs_disjoint": int(n_holdout_pairs),
            "holdout_library_cho_ik14s": int(len(holdout_ik14s)),
        },
        "files": {
            p.name: {"path": str(p), "bytes": int(p.stat().st_size), "sha256": sha256(p)}
            for p in (train_p, val_p, pairs_p, hn_p)
        },
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[pack] Done in {manifest['seconds']}s: {manifest['total_mb']} MB | "
        f"train={manifest['counts']['train_rows']:,} | val={manifest['counts']['val_rows']:,}",
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--max-e180-rows", type=int, default=24000)
    ap.add_argument("--max-other-cho-rows", type=int, default=16000)
    ap.add_argument("--max-other-replay-rows", type=int, default=10000)
    ap.add_argument("--holdout-library-cho-pairs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    build_pack(
        out_dir=args.out_dir,
        max_e180_rows=args.max_e180_rows,
        max_other_cho_rows=args.max_other_cho_rows,
        max_other_replay_rows=args.max_other_replay_rows,
        holdout_library_cho_pairs=args.holdout_library_cho_pairs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
