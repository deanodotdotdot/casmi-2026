"""Zero-leakage dual-polarity training pack & dev04 scoring pack builder for SubformulaStoichModel.

Builds two strictly audited packs inside the worktree's `build/track3_subformula_stoich/`
(NEVER writing to `/home/dean/mass-spec/build/` and NEVER reading any CASMI files!):

1. `train_pack/`:
   - Superset ban list (`exclude_keys.txt`, `exclude_alias_keys.txt`, `final_slice_t1.txt` + aliases,
     `identity_registry.parquet`, ALL unseen dev answers across the 4 dev datasets, ALL `dev04_cube`
     answer keys) enforced on BOTH full keys AND 14-char InChIKey prefixes.
   - Real spectra from `build/clean/combined.parquet` (pos + neg, all 10 test adducts, upweighting
     CHO 3x, real timsTOF 3x, negative mode 2x).
   - Production `GLACIER v2` simulated spectra from BOTH `build/glacier_v2/simulations_pos` (`[M+H]+`)
     AND `build/glacier_v2/simulations_neg` (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`).
   - Large-scale simulated COCONUT diversity from `build/glacier/simulations` (`[M+H]+`, 20/35/60 eV)
     so training never collapses onto a small real-only CHO subset.
   - Strictly 14-char-disjoint internal validation panel (`val_panel.parquet`) containing BOTH
     `[M+H]+` AND `[M-H]-` (plus dual-polarity CHO/CHNO/timsTOF molecules) with real same-formula
     isomer decoys.
   - Same-formula isomer pools (`isomer_pools.parquet`, `strip_stereo=False`) scrubbed of all banned
     and val keys.
   - `leakage_audit.json` (also written to `pipeline/results/track3_subformula_stoich/leakage_audit.json`).
   - `feature_parity_report.json` verifying 100% of active input feature columns have `std > 1e-4`
     and reporting train-vs-`dev04_cube` feature parity.

2. `dev04_eval_pack/` (4 dev datasets ONLY — ZERO CASMI):
   - `shortlist.parquet` with causal formula-stage Rank-1 `parent_formula` (decoded from
     `base_candidates.parquet` minimum `formula_rank` — zero oracle!).
   - `spectra.parquet` and `manifest.json`.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track3_subformula_stoich/prepare_pack.py
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct, polarity as adduct_polarity  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    build_banned_key_set,
    verify_banned_keys_cover_holdouts,
)
from pipeline.formula.rules import formula_string, pack_keys, parse_formula, unpack_keys  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402
from pipeline.spectra.subformula import (  # noqa: E402
    DEFAULT_MAX_PEAKS,
    DEFAULT_TOL_PPM,
    PEAK_FEATURE_NAMES,
    PEAK_TOKEN_DIM,
    featurize_spectrum_subformula,
    parse_ce_ev,
)

MAIN = INPUTS.parent
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
GLACIER_V2_POS_DIR = INPUTS / "glacier_v2" / "simulations_pos"
GLACIER_V2_NEG_DIR = INPUTS / "glacier_v2" / "simulations_neg"
GLACIER_V1_SIM_DIR = INPUTS / "glacier" / "simulations"

OUT_PACK_DEFAULT = OUT / "track3_subformula_stoich" / "train_pack"
OUT_DEV04_DEFAULT = OUT / "track3_subformula_stoich" / "dev04_eval_pack"
RESULTS_DIR = ROOT / "pipeline" / "results" / "track3_subformula_stoich"
AUDIT_COMMIT_DEFAULT = RESULTS_DIR / "leakage_audit.json"
PARITY_COMMIT_DEFAULT = RESULTS_DIR / "feature_parity_report.json"

TARGET_ADDUCTS: frozenset[str] = frozenset({
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Cl]-",
    "[M-H2O-H]-",
})
_FORMULA_EL_RE = re.compile(r"[A-Z][a-z]?")
SEED = 20261202


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def element_class_of(formula: Any) -> str:
    if not isinstance(formula, str) or not formula:
        return "unknown"
    els = set(_FORMULA_EL_RE.findall(formula))
    if not els:
        return "unknown"
    if els <= {"C", "H", "O"}:
        return "CHO"
    if els <= {"C", "H", "N", "O"}:
        return "CHNO"
    return "other"


def smiles_to_formula(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


def trim_peaks(mzs: Any, ints: Any, max_peaks: int = DEFAULT_MAX_PEAKS) -> tuple[list[float], list[float]]:
    """Keep top-`max_peaks` finite positive peaks sorted by m/z ascending."""
    m = np.asarray(mzs, dtype=np.float64).reshape(-1)
    v = np.asarray(ints, dtype=np.float64).reshape(-1)
    n = min(m.shape[0], v.shape[0])
    if n == 0:
        return [], []
    m = m[:n]
    v = v[:n]
    ok = np.isfinite(m) & np.isfinite(v) & (m > 0.0) & (v > 0.0)
    if not ok.any():
        return [], []
    m = m[ok]
    v = v[ok]
    if m.shape[0] > max_peaks:
        idx = np.argpartition(v, -max_peaks)[-max_peaks:]
        m = m[idx]
        v = v[idx]
    order = np.argsort(m, kind="mergesort")
    m = m[order]
    v = v[order]
    mx = float(v.max())
    if mx > 0.0:
        v = v / mx
    return m.astype(np.float32).tolist(), v.astype(np.float32).tolist()


def collect_dev_and_cube_exclusion_keys() -> tuple[set[str], dict[str, int]]:
    """Collect ALL unseen dev primary-denominator answers AND all dev04_cube answers (NO CASMI reads!)."""
    dev_unseen: set[str] = set()
    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator]
        tr = (
            pop.in_cleaned_reference.astype(bool)
            & ~pop.in_legacy_tier1.astype(bool)
            & ~pop.in_legacy_tier2.astype(bool)
        )
        unseen_ids = set(pop.loc[~tr, "case_id"].tolist())
        ans = catalog.answers(ds)
        dev_unseen.update(ans.loc[ans["case_id"].isin(unseen_ids), "metric_key"].astype(str).tolist())

    cube_ans: set[str] = set()
    bc_path = DEV04_CUBE / "base_candidates.parquet"
    if bc_path.is_file():
        bc = pq.read_table(bc_path, columns=["key", "is_answer"]).to_pandas()
        cube_ans.update(bc.loc[bc["is_answer"].astype(bool), "key"].astype(str).tolist())

    all_dev = dev_unseen | cube_ans
    return all_dev, {"dev_unseen_answers": len(dev_unseen), "dev04_cube_answers": len(cube_ans), "union": len(all_dev)}


def build_strict_banned_set() -> tuple[set[str], set[str], dict[str, Any]]:
    dev_keys, dev_counts = collect_dev_and_cube_exclusion_keys()
    banned, counts = build_banned_key_set(FROZEN_DIR, dev_unseen_answer_keys=dev_keys, require_identity_registry=True)
    verify_res = verify_banned_keys_cover_holdouts(banned, frozen_dir=FROZEN_DIR)
    banned14 = {k[:14] for k in banned if len(k) >= 14}
    return banned, banned14, {**counts, **dev_counts, "holdout_verification": verify_res}


def load_real_spectra(
    banned: set[str],
    banned14: set[str],
    *,
    max_real_mols: int = 80000,
    max_spectra_per_mol: int = 4,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load leak-free real positive + negative spectra from `build/clean/combined.parquet`."""
    log(f"Reading real spectra from {COMBINED_PARQUET}...")
    cols = [
        "molecule_key",
        "inchikey14",
        "normalized_smiles",
        "molecular_formula",
        "adduct",
        "instrument_type",
        "precursor_mz",
        "collision_energy_ev",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "ingest_lib",
    ]
    tbl = pq.read_table(COMBINED_PARQUET, columns=cols)
    df = tbl.to_pandas()
    log(f"  loaded {len(df):,} raw real spectra")

    # Filter adduct, formula, SMILES, and strict zero-leakage
    df["adduct_canon"] = df["adduct"].map(lambda x: norm_adduct(x) if isinstance(x, str) else None)
    df = df[df["adduct_canon"].isin(TARGET_ADDUCTS)].copy()
    df["molecule_key"] = df["molecule_key"].astype(str)
    df["k14"] = df["molecule_key"].str.slice(0, 14)
    df["ik14"] = df["inchikey14"].astype(str).str.slice(0, 14)

    keep_leak = (
        ~df["molecule_key"].isin(banned)
        & ~df["k14"].isin(banned14)
        & ~df["ik14"].isin(banned14)
        & df["normalized_smiles"].notna()
        & (df["normalized_smiles"].astype(str).str.len() > 1)
        & df["molecular_formula"].notna()
    )
    df = df[keep_leak].copy()
    df["el_class"] = df["molecular_formula"].map(element_class_of)
    df = df[df["el_class"] != "unknown"].copy()
    df["is_tims"] = df["instrument_type"].astype(str).str.lower().str.contains("tims", na=False)
    df["pol"] = df["adduct_canon"].map(lambda a: 1 if adduct_polarity(a) == "positive" else -1)
    log(f"  after leak + adduct filter: {len(df):,} spectra across {df['k14'].nunique():,} unique k14")

    # Prioritize non-enveda-180, CHO, negative-mode, and timsTOF molecules if capping max_real_mols
    mol_meta = (
        df.groupby("k14", sort=False)
        .agg(
            molecule_key=("molecule_key", "first"),
            smiles=("normalized_smiles", "first"),
            formula=("molecular_formula", "first"),
            el_class=("el_class", "first"),
            has_neg=("pol", lambda s: bool((s < 0).any())),
            has_pos=("pol", lambda s: bool((s > 0).any())),
            is_tims=("is_tims", "any"),
            non_e180=("ingest_lib", lambda s: bool((s.astype(str) != "enveda-180").any())),
        )
        .reset_index()
    )
    if len(mol_meta) > max_real_mols:
        prio = (
            mol_meta["non_e180"].astype(int) * 4
            + (mol_meta["el_class"] == "CHO").astype(int) * 2
            + mol_meta["has_neg"].astype(int) * 2
            + mol_meta["is_tims"].astype(int) * 2
        ).to_numpy(dtype=np.float64)
        noise = rng.random(len(mol_meta)) * 0.5
        keep_idx = np.argsort(-(prio + noise))[:max_real_mols]
        mol_meta = mol_meta.iloc[keep_idx].reset_index(drop=True)

    keep_k14 = set(mol_meta["k14"].tolist())
    df = df[df["k14"].isin(keep_k14)].copy()

    # Cap spectra per molecule while preserving both polarities + diverse CEs
    spec_rows: list[dict[str, Any]] = []
    grouped = df.groupby("k14", sort=False)
    for k14, g in grouped:
        if len(g) > max_spectra_per_mol:
            pos_g = g[g["pol"] > 0]
            neg_g = g[g["pol"] < 0]
            picks = []
            if len(pos_g) > 0 and len(neg_g) > 0:
                n_pos = max(1, max_spectra_per_mol // 2)
                n_neg = max_spectra_per_mol - n_pos
                picks.append(pos_g.sample(n=min(len(pos_g), n_pos), random_state=int(rng.integers(1 << 30))))
                picks.append(neg_g.sample(n=min(len(neg_g), n_neg), random_state=int(rng.integers(1 << 30))))
                g = pd.concat(picks, ignore_index=True)
            else:
                g = g.sample(n=max_spectra_per_mol, random_state=int(rng.integers(1 << 30)))

        for r in g.itertuples(index=False):
            mzs, ints = trim_peaks(r.ms2_mzs, r.ms2_normalized_intensities)
            if len(mzs) < 2:
                continue
            w = 1.0
            if r.el_class == "CHO":
                w *= 3.0
            if r.is_tims:
                w *= 3.0
            if r.pol < 0:
                w *= 2.0
            spec_rows.append({
                "k14": str(k14),
                "molecule_key": str(r.molecule_key),
                "formula": str(r.molecular_formula),
                "adduct": str(r.adduct_canon),
                "polarity": int(r.pol),
                "precursor_mz": float(r.precursor_mz) if r.precursor_mz is not None and math.isfinite(float(r.precursor_mz)) else 0.0,
                "collision_energy_ev": float(parse_ce_ev(r.collision_energy_ev, 35.0)),
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": ints,
                "source": "real_timstof" if r.is_tims else "real_other",
                "is_simulated": False,
                "sample_weight": float(w),
            })

    spec_df = pd.DataFrame(spec_rows)
    valid_k14 = set(spec_df["k14"].unique().tolist())
    mol_meta = mol_meta[mol_meta["k14"].isin(valid_k14)].copy()
    mol_meta["source"] = "real"
    log(
        f"  kept {len(spec_df):,} real spectra ({(spec_df['polarity'] > 0).sum():,} pos, "
        f"{(spec_df['polarity'] < 0).sum():,} neg) across {len(mol_meta):,} molecules"
    )
    return mol_meta, spec_df


def load_glacier_sim_store(
    sim_dir: Path,
    source_label: str,
    banned: set[str],
    banned14: set[str],
    *,
    max_spectra: int,
    rng: np.random.Generator,
    prioritize_cho: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load leak-free simulated spectra from a GLACIER v1/v2 parquet store."""
    files = sorted(sim_dir.rglob("*.parquet"))
    if not files or max_spectra <= 0:
        return pd.DataFrame(), pd.DataFrame()
    log(f"Loading simulated spectra from {sim_dir} ({len(files)} files, cap={max_spectra:,})...")

    # Shuffle files deterministically for balanced coverage
    order = rng.permutation(len(files))
    mol_seen: dict[str, dict[str, Any]] = {}
    spec_rows: list[dict[str, Any]] = []
    formula_cache: dict[str, str | None] = {}

    for fi in order:
        if len(spec_rows) >= max_spectra:
            break
        f = files[int(fi)]
        try:
            t = pq.read_table(
                f,
                columns=["molecule_key", "smiles", "adduct", "energy", "mz", "intensity", "error"],
            ).to_pandas()
        except Exception:
            continue
        if len(t) == 0:
            continue
        if "error" in t.columns:
            t = t[t["error"].fillna("") == ""]
        t["molecule_key"] = t["molecule_key"].astype(str)
        t["k14"] = t["molecule_key"].str.slice(0, 14)
        t = t[~t["molecule_key"].isin(banned) & ~t["k14"].isin(banned14)]
        if len(t) == 0:
            continue

        # Subsample rows per shard if needed
        if len(t) > 6000 and len(spec_rows) + len(t) > max_spectra * 1.5:
            t = t.sample(n=6000, random_state=int(rng.integers(1 << 30)))

        for r in t.itertuples(index=False):
            if len(spec_rows) >= max_spectra:
                break
            add = norm_adduct(r.adduct) if isinstance(r.adduct, str) else None
            if add not in TARGET_ADDUCTS:
                continue
            smi = str(r.smiles)
            form = formula_cache.get(smi)
            if smi not in formula_cache:
                form = smiles_to_formula(smi)
                formula_cache[smi] = form
            if not form or parse_formula(form) is None:
                continue
            el = element_class_of(form)
            if el == "unknown":
                continue
            if prioritize_cho and el != "CHO" and rng.random() > 0.35:
                continue
            mzs, ints = trim_peaks(r.mz, r.intensity)
            if len(mzs) < 3:
                continue
            pol = 1 if adduct_polarity(add) == "positive" else -1
            w = 1.5 if el == "CHO" else 0.8
            if pol < 0:
                w *= 2.0
            k14 = str(r.k14)
            spec_rows.append({
                "k14": k14,
                "molecule_key": str(r.molecule_key),
                "formula": form,
                "adduct": add,
                "polarity": int(pol),
                "precursor_mz": 0.0,
                "collision_energy_ev": float(parse_ce_ev(r.energy, 35.0)),
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": ints,
                "source": source_label,
                "is_simulated": True,
                "sample_weight": float(w),
            })
            if k14 not in mol_seen:
                mol_seen[k14] = {
                    "k14": k14,
                    "molecule_key": str(r.molecule_key),
                    "smiles": smi,
                    "formula": form,
                    "el_class": el,
                    "source": source_label,
                }

    mol_df = pd.DataFrame(list(mol_seen.values()))
    spec_df = pd.DataFrame(spec_rows)
    if len(spec_df) > 0:
        log(
            f"  [{source_label}] kept {len(spec_df):,} sim spectra "
            f"({(spec_df['polarity'] > 0).sum():,} pos, {(spec_df['polarity'] < 0).sum():,} neg) "
            f"across {len(mol_df):,} molecules"
        )
    return mol_df, spec_df


def build_isomer_pools(
    formulas: set[str],
    banned: set[str],
    banned14: set[str],
    val_k14: set[str],
    *,
    max_per_formula: int = 48,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Build leak-free same-formula isomer pools (`strip_stereo=False`) for dynamic hard-negative training."""
    log(f"Building same-formula isomer pools for {len(formulas):,} formulas...")
    idx = Index()
    rows: list[dict[str, str]] = []
    for form in sorted(formulas):
        arr = parse_formula(form)
        if arr is None:
            continue
        try:
            fkey = int(pack_keys(arr[None, :])[0])
        except ValueError:
            continue
        tbl = idx.entries(fkey)
        if tbl.num_rows == 0:
            continue
        keys_col = tbl.column("key").to_pylist()
        smis_col = tbl.column("smiles").to_pylist()
        # Scrub banned keys, banned14, and val_k14!
        clean_cands = [
            (str(k), str(s))
            for k, s in zip(keys_col, smis_col)
            if s and str(k) not in banned and str(k)[:14] not in banned14 and str(k)[:14] not in val_k14
        ]
        if not clean_cands:
            continue
        if len(clean_cands) > max_per_formula:
            pick = rng.choice(len(clean_cands), size=max_per_formula, replace=False)
            clean_cands = [clean_cands[int(i)] for i in pick]
        for k, s in clean_cands:
            rows.append({"formula": form, "key": k, "smiles": s})
    pool_df = pd.DataFrame(rows)
    log(f"  isomer_pools: {len(pool_df):,} structures across {pool_df['formula'].nunique() if len(pool_df) else 0:,} formulas")
    return pool_df


def build_dev04_eval_pack(out_dev04: Path) -> dict[str, Any]:
    """Build compact `dev04_eval_pack/` from `dev04_cube` (4 dev datasets ONLY — ZERO CASMI!)."""
    out_dev04.mkdir(parents=True, exist_ok=True)
    base = pq.read_table(
        DEV04_CUBE / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "formula_rank", "in_shortlist"],
    ).to_pandas()
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())

    # Causal formula-stage Rank-1 parent formula per (dataset, molecule_id)
    sl = base[base["in_shortlist"].astype(bool)].copy()
    sl["molecule_id"] = sl["molecule_id"].astype(str)
    sl["dataset"] = sl["dataset"].astype(str)

    top_f = (
        sl.sort_values(["dataset", "molecule_id", "formula_rank", "orig_row"], kind="mergesort")
        .drop_duplicates(["dataset", "molecule_id"])
    )
    fkeys = top_f["formula_key"].to_numpy(dtype=np.uint64)
    fcounts = unpack_keys(fkeys)
    fstrs = [formula_string(row) for row in fcounts]
    parent_map = dict(zip(zip(top_f["dataset"], top_f["molecule_id"]), fstrs))
    sl["parent_formula"] = [parent_map[(d, m)] for d, m in zip(sl["dataset"], sl["molecule_id"])]

    shortlist_out = sl[["dataset", "molecule_id", "key", "orig_row", "smiles", "parent_formula"]].copy()
    pq.write_table(
        pa.Table.from_pandas(shortlist_out, preserve_index=False),
        out_dev04 / "shortlist.parquet",
        compression="zstd",
    )

    spec_parts: list[pd.DataFrame] = []
    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        mids = set(shortlist_out.loc[shortlist_out["dataset"] == ds, "molecule_id"].tolist())
        if not mids:
            continue
        sp = pq.read_table(
            DC._spectra_parquet_for(ds),
            columns=["molecule_id", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        ).to_pandas()
        sp["molecule_id"] = sp["molecule_id"].astype(str)
        sp = sp[sp["molecule_id"].isin(mids)].copy()
        rows = []
        for r in sp.itertuples(index=False):
            mzs, ints = trim_peaks(r.ms2_mzs, r.ms2_normalized_intensities)
            if len(mzs) == 0:
                continue
            rows.append({
                "dataset": ds,
                "molecule_id": r.molecule_id,
                "parent_formula": parent_map.get((ds, r.molecule_id), ""),
                "adduct": norm_adduct(r.adduct) or str(r.adduct),
                "precursor_mz": float(r.precursor_mz) if r.precursor_mz is not None and math.isfinite(float(r.precursor_mz)) else 0.0,
                "collision_energy_ev": float(parse_ce_ev(r.collision_energy_ev, 35.0)),
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": ints,
            })
        if rows:
            spec_parts.append(pd.DataFrame(rows))

    dev_spec_df = pd.concat(spec_parts, ignore_index=True)
    pq.write_table(
        pa.Table.from_pandas(dev_spec_df, preserve_index=False),
        out_dev04 / "spectra.parquet",
        compression="zstd",
    )

    manifest = {
        "datasets": list(DC.DEV_DATASETS),
        "casmi_files_read": 0,
        "n_shortlist_rows": int(len(shortlist_out)),
        "n_unique_smiles": int(shortlist_out["smiles"].nunique()),
        "n_spectra": int(len(dev_spec_df)),
        "n_pos_spectra": int(sum(1 for a in dev_spec_df["adduct"] if norm_adduct(a) and adduct_polarity(norm_adduct(a)) == "positive")),
        "n_neg_spectra": int(sum(1 for a in dev_spec_df["adduct"] if norm_adduct(a) and adduct_polarity(norm_adduct(a)) == "negative")),
        "shortlist_sha256": sha256_file(out_dev04 / "shortlist.parquet"),
        "spectra_sha256": sha256_file(out_dev04 / "spectra.parquet"),
    }
    (out_dev04 / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"Built dev04_eval_pack: {manifest['n_shortlist_rows']:,} rows, {manifest['n_spectra']:,} spectra")
    return manifest


def compute_feature_parity(
    train_spec_df: pd.DataFrame,
    dev04_spec_df: pd.DataFrame,
    *,
    sample_n: int = 2000,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Verify 100% of active input feature columns have std > 1e-4 & measure train vs dev04 shift."""
    def _featurize_sample(df: pd.DataFrame, n_max: int) -> tuple[np.ndarray, dict[str, float]]:
        if len(df) > n_max:
            idx = rng.choice(len(df), size=n_max, replace=False)
            sub = df.iloc[idx]
        else:
            sub = df
        all_rows: list[np.ndarray] = []
        tot_p = tot_m = 0.0
        int_m = 0.0
        for r in sub.itertuples(index=False):
            form = getattr(r, "formula", None) or getattr(r, "parent_formula", "")
            tok, msk, st = featurize_spectrum_subformula(
                r.ms2_mzs, r.ms2_normalized_intensities, form, r.adduct, r.precursor_mz, r.collision_energy_ev
            )
            if msk.any():
                all_rows.append(tok[msk])
            tot_p += st["n_peaks"]
            tot_m += st["n_matched"]
            int_m += st["int_matched"]
        mat = np.concatenate(all_rows, axis=0) if all_rows else np.zeros((1, PEAK_TOKEN_DIM), dtype=np.float32)
        return mat, {
            "n_spectra": int(len(sub)),
            "n_valid_peaks": int(mat.shape[0]),
            "peak_match_rate": round(tot_m / max(tot_p, 1.0), 4),
            "mean_int_match_rate": round(int_m / max(len(sub), 1), 4),
        }

    tr_mat, tr_cov = _featurize_sample(train_spec_df, sample_n)
    dv_mat, dv_cov = _featurize_sample(dev04_spec_df, sample_n)

    cols_report: dict[str, Any] = {}
    dead_cols: list[str] = []
    max_z_shift = 0.0
    for j, name in enumerate(PEAK_FEATURE_NAMES):
        tr_mu = float(np.mean(tr_mat[:, j]))
        tr_sd = float(np.std(tr_mat[:, j]))
        dv_mu = float(np.mean(dv_mat[:, j]))
        dv_sd = float(np.std(dv_mat[:, j]))
        z_shift = abs(dv_mu - tr_mu) / max(tr_sd, 1e-6)
        max_z_shift = max(max_z_shift, z_shift)
        if tr_sd <= 1e-4:
            dead_cols.append(name)
        cols_report[name] = {
            "train_mean": round(tr_mu, 5),
            "train_std": round(tr_sd, 5),
            "dev04_mean": round(dv_mu, 5),
            "dev04_std": round(dv_sd, 5),
            "abs_z_shift": round(z_shift, 4),
        }

    return {
        "all_train_cols_std_gt_1e4": len(dead_cols) == 0,
        "dead_train_cols": dead_cols,
        "max_abs_z_shift": round(max_z_shift, 4),
        "train_coverage": tr_cov,
        "dev04_coverage": dv_cov,
        "columns": cols_report,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build leak-free dual-polarity pack for SubformulaStoichModel.")
    ap.add_argument("--out-pack", type=Path, default=OUT_PACK_DEFAULT)
    ap.add_argument("--out-dev04", type=Path, default=OUT_DEV04_DEFAULT)
    ap.add_argument("--audit-json", type=Path, default=AUDIT_COMMIT_DEFAULT)
    ap.add_argument("--parity-json", type=Path, default=PARITY_COMMIT_DEFAULT)
    ap.add_argument("--max-real-mols", type=int, default=65000)
    ap.add_argument("--max-g2-pos", type=int, default=55000)
    ap.add_argument("--max-g2-neg", type=int, default=45000)
    ap.add_argument("--max-g1-coconut", type=int, default=75000)
    ap.add_argument("--n-val-mols", type=int, default=1000)
    ap.add_argument("--max-isomers-per-formula", type=int, default=48)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(int(args.seed))
    args.out_pack.mkdir(parents=True, exist_ok=True)
    args.audit_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Strict zero-leakage ban list (ZERO CASMI)
    banned, banned14, ban_stats = build_strict_banned_set()
    log(f"Built strict ban set: {len(banned):,} keys, {len(banned14):,} 14-char prefixes (casmi_files_read=0)")

    # 2. Load Real + GLACIER v2 pos + GLACIER v2 neg + GLACIER COCONUT simulated spectra
    real_mols, real_specs = load_real_spectra(banned, banned14, max_real_mols=args.max_real_mols, rng=rng)
    g2p_mols, g2p_specs = load_glacier_sim_store(
        GLACIER_V2_POS_DIR, "glacier_v2_pos", banned, banned14, max_spectra=args.max_g2_pos, rng=rng, prioritize_cho=True
    )
    g2n_mols, g2n_specs = load_glacier_sim_store(
        GLACIER_V2_NEG_DIR, "glacier_v2_neg", banned, banned14, max_spectra=args.max_g2_neg, rng=rng, prioritize_cho=False
    )
    g1_mols, g1_specs = load_glacier_sim_store(
        GLACIER_V1_SIM_DIR, "glacier_v1_coconut", banned, banned14, max_spectra=args.max_g1_coconut, rng=rng, prioritize_cho=True
    )

    all_specs = pd.concat([df for df in (real_specs, g2p_specs, g2n_specs, g1_specs) if len(df) > 0], ignore_index=True)
    all_mols = pd.concat(
        [df[["k14", "molecule_key", "smiles", "formula", "el_class", "source"]] for df in (real_mols, g2p_mols, g2n_mols, g1_mols) if len(df) > 0],
        ignore_index=True,
    ).drop_duplicates("k14", keep="first").reset_index(drop=True)

    # 3. Split strictly 14-char-disjoint internal validation panel (balanced CHO/CHNO, pos+neg, real+sim)
    spec_pol_summary = all_specs.groupby("k14").agg(
        has_pos=("polarity", lambda s: bool((s > 0).any())),
        has_neg=("polarity", lambda s: bool((s < 0).any())),
        has_real=("is_simulated", lambda s: bool((~s).any())),
        has_tims=("source", lambda s: bool((s == "real_timstof").any())),
    ).reset_index()
    all_mols = all_mols.merge(spec_pol_summary, on="k14", how="inner")

    # Select val molecules prioritizing real CHO + dual-pol + neg + timsTOF
    val_pool_cand = all_mols[all_mols["has_real"]].copy()
    val_cho_neg = val_pool_cand[(val_pool_cand["el_class"] == "CHO") & val_pool_cand["has_neg"]]["k14"].tolist()
    val_cho_pos = val_pool_cand[(val_pool_cand["el_class"] == "CHO") & val_pool_cand["has_pos"] & ~val_pool_cand["has_neg"]]["k14"].tolist()
    val_chno = val_pool_cand[val_pool_cand["el_class"] == "CHNO"]["k14"].tolist()
    val_sim_neg = all_mols[~all_mols["has_real"] & all_mols["has_neg"]]["k14"].tolist()

    def _pick(lst: list[str], n: int) -> list[str]:
        if len(lst) <= n:
            return list(lst)
        idx = rng.choice(len(lst), size=n, replace=False)
        return [lst[int(i)] for i in idx]

    val_k14_list = (
        _pick(val_cho_neg, int(args.n_val_mols * 0.35))
        + _pick(val_cho_pos, int(args.n_val_mols * 0.35))
        + _pick(val_chno, int(args.n_val_mols * 0.20))
        + _pick(val_sim_neg, int(args.n_val_mols * 0.10))
    )
    val_k14 = set(val_k14_list)

    all_mols["is_val"] = all_mols["k14"].isin(val_k14)
    all_specs["is_val"] = all_specs["k14"].isin(val_k14)

    # 4. Build leak-free same-formula isomer pools (strictly excluding banned + val_k14)
    all_formulas = set(all_mols["formula"].unique().tolist())
    pool_df = build_isomer_pools(
        all_formulas,
        banned,
        banned14,
        val_k14,
        max_per_formula=args.max_isomers_per_formula,
        rng=rng,
    )

    # 5. Build val_panel.parquet (each val molecule with up to 31 same-formula decoys from pool_df)
    pool_by_form: dict[str, list[str]] = collections.defaultdict(list)
    for r in pool_df.itertuples(index=False):
        pool_by_form[r.formula].append(r.smiles)

    val_mols_df = all_mols[all_mols["is_val"]].copy()
    val_rows: list[dict[str, Any]] = []
    for r in val_mols_df.itertuples(index=False):
        decoys = [s for s in pool_by_form.get(r.formula, []) if s != r.smiles]
        if len(decoys) < 3:
            continue
        if len(decoys) > 31:
            pick = rng.choice(len(decoys), size=31, replace=False)
            decoys = [decoys[int(i)] for i in pick]
        val_rows.append({
            "k14": r.k14,
            "molecule_key": r.molecule_key,
            "formula": r.formula,
            "el_class": r.el_class,
            "has_pos": bool(r.has_pos),
            "has_neg": bool(r.has_neg),
            "has_tims": bool(r.has_tims),
            "answer_smiles": r.smiles,
            "decoy_smiles": decoys,
        })
    val_panel_df = pd.DataFrame(val_rows)

    # 6. Write train_pack parquets
    pq.write_table(pa.Table.from_pandas(all_mols, preserve_index=False), args.out_pack / "molecules.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(all_specs, preserve_index=False), args.out_pack / "spectra.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(pool_df, preserve_index=False), args.out_pack / "isomer_pools.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(val_panel_df, preserve_index=False), args.out_pack / "val_panel.parquet", compression="zstd")

    # 7. Build dev04_eval_pack
    dev04_manifest = build_dev04_eval_pack(args.out_dev04)
    dev04_spec_df = pq.read_table(args.out_dev04 / "spectra.parquet").to_pandas()

    # 8. Strict Leakage Audit (0 full-key, 0 14-char overlap, 0 train/val overlap, 0 CASMI)
    train_k14 = set(all_mols.loc[~all_mols["is_val"], "k14"].tolist())
    pool_k14 = set(pool_df["key"].astype(str).str.slice(0, 14).tolist()) if len(pool_df) else set()
    leakage_hits = {
        "train_mols_in_banned": int(all_mols["molecule_key"].isin(banned).sum()),
        "train_mols_in_banned14": int(all_mols["k14"].isin(banned14).sum()),
        "train_specs_in_banned14": int(all_specs["k14"].isin(banned14).sum()),
        "isomer_pools_in_banned": int(pool_df["key"].isin(banned).sum()) if len(pool_df) else 0,
        "isomer_pools_in_banned14": int(len(pool_k14 & banned14)),
        "train_val_k14_overlap": int(len(train_k14 & val_k14)),
        "pool_val_k14_overlap": int(len(pool_k14 & val_k14)),
    }
    if any(v != 0 for v in leakage_hits.values()):
        raise RuntimeError(f"LEAKAGE DETECTED: {leakage_hits}")

    train_specs = all_specs[~all_specs["is_val"]]
    val_specs = all_specs[all_specs["is_val"]]
    audit = {
        "schema": "subformula_stoich_pack/v1",
        "casmi_files_read": 0,
        "leakage_hits": leakage_hits,
        "ban_set": {
            "n_banned_keys": len(banned),
            "n_banned_14": len(banned14),
            "holdout_verified": bool(ban_stats.get("holdout_verification", {}).get("ok", True)),
        },
        "counts": {
            "train_molecules": int(len(train_k14)),
            "train_cho_molecules": int((all_mols[~all_mols["is_val"]]["el_class"] == "CHO").sum()),
            "train_spectra_total": int(len(train_specs)),
            "train_spectra_pos": int((train_specs["polarity"] > 0).sum()),
            "train_spectra_neg": int((train_specs["polarity"] < 0).sum()),
            "train_spectra_real": int((~train_specs["is_simulated"]).sum()),
            "train_spectra_sim": int(train_specs["is_simulated"].sum()),
            "train_spectra_by_source": {str(k): int(v) for k, v in train_specs["source"].value_counts().items()},
            "val_molecules": int(len(val_panel_df)),
            "val_spectra_pos": int((val_specs["polarity"] > 0).sum()),
            "val_spectra_neg": int((val_specs["polarity"] < 0).sum()),
            "isomer_pool_structures": int(len(pool_df)),
            "isomer_pool_formulas": int(pool_df["formula"].nunique()) if len(pool_df) else 0,
        },
        "dev04_eval_pack": dev04_manifest,
    }
    (args.out_pack / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    args.audit_json.write_text(json.dumps(audit, indent=2) + "\n")

    # 9. Feature Parity Report (train_pack vs dev04_cube)
    log("Computing train_pack vs dev04_cube feature parity report...")
    parity = compute_feature_parity(train_specs, dev04_spec_df, sample_n=2000, rng=rng)
    (args.out_pack / "feature_parity_report.json").write_text(json.dumps(parity, indent=2) + "\n")
    args.parity_json.write_text(json.dumps(parity, indent=2) + "\n")
    if not parity["all_train_cols_std_gt_1e4"]:
        raise RuntimeError(f"Dead input feature columns detected: {parity['dead_train_cols']}")

    log(f"DONE! Leakage hits = 0; all 20 peak token cols std > 1e-4; max_abs_z_shift = {parity['max_abs_z_shift']}")
    log(f"Audit -> {args.audit_json}")
    log(f"Parity -> {args.parity_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
