"""Canonical, modular, read-only Dev-Fold (`0–4`) Feature Cube builder & loader (`dev04_cube/v1`).

Provides a single self-contained, SHA-256-verified feature cube for fast (< 3 s fast canary,
< 10 s full dev04) multi-agent evaluation without fragile cross-worktree path dependencies.

HARD CASMI LOCK:
  - Accepts ONLY `DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards",
    "public_natural_products", "gnps_timstof_stress")`.
  - Refuses ANY dataset containing `"casmi"` or outside `DEV_DATASETS`.
  - Flags `fold == "external_check"` molecules (`32` rows) so they are excluded from all dev `0–4`
    metrics and fitting.

MODULAR CHANNEL ARCHITECTURE (supports `wave_d_s4`, `v3.1`, and future checkpoints):
  - `manifest.json`: schema version, exact row/molecule counts, SHA-256 of every artifact.
  - `molecules.parquet`: per-molecule metadata, `neutral_mass`, `is_light_le348`, `element_class`, adducts, regime,
    `in_fast_canary` (435 stratified dev04 molecules).
  - `base_candidates.parquet`: 396,292 candidate rows strictly aligned on `(dataset, molecule_id, key, orig_row)`.
  - `channels/<name>.parquet`: drop-in aligned 396,292-row score tables (e.g. `ranker_ens4`,
    `glacier_v2`, `iceberg_backfill`, `flare_v1_v2`, `ranker_v31`, `flare_v31`, `aprior`, etc.).
  - `baselines/<name>.{json,parquet}`: frozen per-molecule reference metrics (`wave_d_s4`, `v3.1`, ...).

Usage:
  .venv/bin/python -I pipeline/evaluation/dev04_cube.py build [--out DIR] [--threads 12] [--with-v31]
  .venv/bin/python -I pipeline/evaluation/dev04_cube.py register-channel --cube DIR --name ID --parquet PATH
  .venv/bin/python -I pipeline/evaluation/dev04_cube.py verify [--cube DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean.adducts import norm_adduct
from pipeline.evaluation import catalog
from pipeline.flare import scorer as flare_scorer
from pipeline.iceberg import scorer as iceberg_scorer
from pipeline.isomer_rank import meta_reranker as MR
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import stage as rank_stage
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import DEV04_CUBE, INPUTS, OUT

SCHEMA_VERSION = "dev04_cube/v1"
LIGHT_MASS_CUTOFF_DA = 348.0
KEY_COLS: tuple[str, ...] = ("dataset", "molecule_id", "key", "orig_row")

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
NA_K_ADDUCTS: frozenset[str] = frozenset({"[M+Na]+", "[M+K]+"})
FORMATE_CL_ADDUCTS: frozenset[str] = frozenset({"[M+CH2O2-H]-", "[M+Cl]-"})

DEFAULT_SHARED_CUBE = DEV04_CUBE
DEFAULT_OUT_CUBE = OUT / "dev04_cube"

# Default upstream local sources used ONLY during `build` (never required at load/judge time!)
DEFAULT_SETRANK_CACHE = INPUTS / "setrank" / "dev_cache"
DEFAULT_FORENSIC_DIR = INPUTS / "dev04_cube_sources" / "forensic_0cu"
DEFAULT_V31_EVAL_DIR = INPUTS / "dev04_cube_sources" / "v31_eval"
DEFAULT_V3_SUBMIT_DIR = INPUTS / "dev04_cube_sources" / "v3_eval"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assert_no_casmi(names: Sequence[Any]) -> None:
    """Hard CASMI lock: refuse any dataset name containing 'casmi' or outside DEV_DATASETS."""
    for x in names:
        s = str(x)
        if "casmi" in s.lower() or s not in DEV_DATASETS:
            raise ValueError(f"STRICT CASMI LOCK violated: dataset {s!r} is not in DEV_DATASETS {DEV_DATASETS}")


# The answer's element class. "CHO" is carbon, hydrogen and oxygen only; "CHNO" is those and nitrogen; "other" holds any
# other element (sulfur, phosphorus, a halogen); "unknown" is a molecule with no formula on record.
ELEMENT_CLASSES: tuple[str, ...] = ("CHO", "CHNO", "other", "unknown")
_FORMULA_ELEMENT_RE = re.compile(r"[A-Z][a-z]?")
_catalog_formulas: dict[str, dict[str, Any]] = {}


def element_class_of(formula: Any) -> str:
    """The element class (`ELEMENT_CLASSES`) of a neutral formula such as `C25H34O6`."""
    if not isinstance(formula, str):
        return "unknown"
    elements = set(_FORMULA_ELEMENT_RE.findall(formula))
    if not elements:
        return "unknown"
    if elements <= {"C", "H", "O"}:
        return "CHO"
    if elements <= {"C", "H", "N", "O"}:
        return "CHNO"
    return "other"


def _catalog_formula_map(dataset: str) -> dict[str, Any]:
    """`{molecule_id: formula of the primary answer}` for one development dataset, from the evaluation catalog; empty
    when the catalog does not hold the dataset (a synthetic test cube, a checkout without `build/evaluation`)."""
    if dataset not in _catalog_formulas:
        try:
            assert_no_casmi([dataset])
            pop = catalog.population(dataset)
            id_col = "molecule_id" if "molecule_id" in pop.columns else "case_id"
            _catalog_formulas[dataset] = dict(zip(pop[id_col].astype(str), pop["formula"]))
        except Exception:
            _catalog_formulas[dataset] = {}
    return _catalog_formulas[dataset]


def molecule_element_classes(molecules: pd.DataFrame) -> np.ndarray:
    """Each molecule's answer element class, aligned to `molecules`: the cube's own `element_class` column when it has
    one, else read from the evaluation catalog's formula of the primary answer (the cube installed on 1 December 2026
    was built before the column existed). A molecule the catalog does not hold is "unknown"."""
    if "element_class" in molecules.columns:
        return molecules["element_class"].astype(str).to_numpy()
    ds_arr = molecules["dataset"].astype(str).to_numpy()
    mid_arr = molecules["molecule_id"].astype(str).to_numpy()
    classes = np.array([element_class_of(_catalog_formula_map(d).get(m)) for d, m in zip(ds_arr, mid_arr)], dtype=object)
    if len(classes) and (classes == "unknown").all():
        print(
            "WARNING: no molecule has an element class (the cube has no `element_class` column and the evaluation catalog "
            "holds none of its molecules), so the judge's element-class slices (np_cho, np_chno, ...) are empty.",
            file=sys.stderr,
        )
    return classes


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _validate_safe_name(name: str, *, kind: str = "name") -> str:
    s = str(name).strip()
    if not s or ".." in s or not _SAFE_NAME_RE.match(s):
        raise ValueError(f"invalid {kind} {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}$ with no '..'")
    return s


def _check_within_dir(root: Path, child: Path) -> Path:
    r_root = root.resolve()
    r_child = child.resolve()
    try:
        r_child.relative_to(r_root)
    except ValueError as exc:
        raise ValueError(f"path escapes cube root {r_root}: {child}") from exc
    return r_child


def _check_not_readonly_inputs(target: Path) -> None:
    """Prevent a worktree from writing into the main checkout's shared `INPUTS` (`AGENTS.md`)."""
    if INPUTS.resolve() != OUT.resolve():
        try:
            target.resolve().relative_to(INPUTS.resolve())
        except ValueError:
            return
        raise PermissionError(f"refusing to write inside shared read-only INPUTS from worktree: {target}")


def resolve_cube_dir(cube_dir: str | Path | None = None) -> Path:
    """Resolve the dev04 cube directory: explicit arg -> worktree `OUT/dev04_cube` -> shared `INPUTS/dev04_cube`."""
    if cube_dir is not None:
        return Path(cube_dir).expanduser().resolve()
    if (DEFAULT_OUT_CUBE / "manifest.json").is_file():
        return DEFAULT_OUT_CUBE
    if (DEFAULT_SHARED_CUBE / "manifest.json").is_file():
        return DEFAULT_SHARED_CUBE
    return DEFAULT_SHARED_CUBE


def _candidates_parquet_for(ds: str) -> Path:
    assert_no_casmi([ds])
    for root in (INPUTS / "evaluation_runs", INPUTS / "evaluation_runs_sim67"):
        p = root / ds / "up_to_3_spectra" / "formula_to_isomer" / "candidates.parquet"
        if p.is_file():
            return p
    raise FileNotFoundError(f"candidates.parquet not found in INPUTS for dev dataset {ds!r}")


def _spectra_parquet_for(ds: str) -> Path:
    assert_no_casmi([ds])
    p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    if not p.is_file():
        raise FileNotFoundError(f"spectra.parquet not found for dev dataset {ds!r}: {p}")
    return p


def _stratified_fast_canary_mask(meta: pd.DataFrame, n_per_large_ds: int = 125, seed: int = 20261201) -> np.ndarray:
    """Deterministic stratified fast-tier mask (`~435` unseen dev04 molecules):
    100% of `enveda_natural_products` + 100% of `timsbench_plant_standards` +
    up to `n_per_large_ds` stratified by `(is_light_le348, pubchem_only)` from each of
    `public_natural_products` and `gnps_timstof_stress`, strictly excluding `external_check`."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(meta), dtype=bool)
    is_dev04 = meta["fold"].astype(str).to_numpy() != "external_check"
    ds_arr = meta["dataset"].astype(str).to_numpy()
    light_arr = meta["is_light_le348"].to_numpy(dtype=bool)
    pub_arr = meta["pubchem_only"].to_numpy(dtype=bool)

    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        mask |= is_dev04 & (ds_arr == ds)

    for ds in ("public_natural_products", "gnps_timstof_stress"):
        elig = np.flatnonzero(is_dev04 & (ds_arr == ds))
        if len(elig) <= n_per_large_ds:
            mask[elig] = True
            continue
        # Proportional stratified sample over the 4 (light, pubchem_only) cells
        strata: list[np.ndarray] = []
        for l_val in (True, False):
            for p_val in (False, True):
                idx = elig[(light_arr[elig] == l_val) & (pub_arr[elig] == p_val)]
                if len(idx):
                    strata.append(idx)
        quotas = [max(1, int(round(n_per_large_ds * len(s) / len(elig)))) for s in strata]
        # Adjust rounding drift deterministically
        while sum(quotas) > n_per_large_ds:
            j = int(np.argmax(quotas))
            quotas[j] -= 1
        while sum(quotas) < n_per_large_ds:
            j = int(np.argmax([len(s) - q for s, q in zip(strata, quotas)]))
            quotas[j] += 1
        for s, q in zip(strata, quotas):
            q_clamped = min(q, len(s))
            chosen = rng.choice(s, size=q_clamped, replace=False)
            mask[chosen] = True
    return mask


def verify_key_alignment(base_keys: pd.DataFrame, chan_df: pd.DataFrame, name: str) -> None:
    """Verify a channel DataFrame aligns 1:1 on `(dataset, molecule_id, key, orig_row)`."""
    missing = [c for c in KEY_COLS if c not in chan_df.columns]
    if missing:
        raise ValueError(f"channel {name!r} missing required key columns: {missing}")
    if len(chan_df) != len(base_keys):
        raise ValueError(f"channel {name!r} row count {len(chan_df)} != base {len(base_keys)}")
    for col in KEY_COLS:
        a = base_keys[col].to_numpy()
        b = chan_df[col].to_numpy()
        if col == "orig_row":
            ok = bool((a.astype(np.int64) == b.astype(np.int64)).all())
        else:
            ok = bool((a.astype(str) == b.astype(str)).all())
        if not ok:
            raise ValueError(f"channel {name!r} alignment mismatch on column {col!r}")


def _compute_iceberg_backfill(
    base_df: pd.DataFrame,
    out_path: Path,
    *,
    processes: int = 4,
    threads: int = 8,
    log=print,
) -> pd.DataFrame:
    """Compute `ICEBERG 2.1 timsTOF` hybrid scores on all shortlisted rows lacking GLACIER coverage."""
    ckpt = INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"ICEBERG checkpoint missing: {ckpt}")
    n_total = len(base_df)
    ic_vals = np.full(n_total, np.nan, dtype=np.float64)

    off = 0
    for ds in DEV_DATASETS:
        sub = base_df[base_df["dataset"] == ds]
        n = len(sub)
        sl_mask = sub["in_shortlist"].to_numpy(dtype=bool) & (~sub["has_glacier"].to_numpy(dtype=bool))
        if int(sl_mask.sum()) > 0:
            idx_local = np.flatnonzero(sl_mask)
            mols_sub = sub["molecule_id"].iloc[idx_local].astype(str).to_numpy()
            uniq_mols = sorted(set(mols_sub.tolist()))
            mp = {m: i for i, m in enumerate(uniq_mols)}
            mol_arr = np.array([mp[m] for m in mols_sub], dtype=np.int64)
            short_arr = np.arange(len(idx_local), dtype=np.int64)
            smis = sub["smiles"].iloc[idx_local].astype(str).tolist()
            spec_p = _spectra_parquet_for(ds)
            log(f"  [ICEBERG backfill] {ds}: {len(idx_local)} rows across {len(uniq_mols)} molecules...")
            sc, _ = iceberg_scorer.score_shortlist(
                ckpt,
                spec_p,
                uniq_mols,
                mol_arr,
                short_arr,
                smis,
                mode="ensemble",
                instrument="timsTOF",
                metric="hybrid",
                entropy_weight=0.5,
                energy_match=True,
                null_energy="merge204060",
                max_nodes=100,
                device="cpu",
                threads=threads,
                processes=processes,
                log=log,
            )
            ic_vals[off + idx_local] = sc
        off += n

    chan_df = base_df[list(KEY_COLS)].copy()
    chan_df["iceberg_hybrid"] = ic_vals
    _atomic_write_parquet(out_path, chan_df)
    return chan_df


def _compute_flare_v1_v2(
    base_df: pd.DataFrame,
    out_path: Path,
    *,
    flare_cache_dir: Path | bool = False,
    threads: int = 12,
    processes: int = 12,
    log=print,
) -> pd.DataFrame:
    """Compute `FLARE v1` (`legacy`, `combined`) and `FLARE v2 ema` (`formate_equal`, `combined`)
    for all shortlisted dev `0–4` rows in one shared-featurization pass per dataset, optionally
    warming the SHA-256 FLARE score cache simultaneously."""
    ckpt_v1 = INPUTS / "flare" / "flare_v1_last.pt"
    ckpt_v2 = INPUTS / "flare" / "flare_v2_ema.pt"
    for p in (ckpt_v1, ckpt_v2):
        if not p.is_file():
            raise FileNotFoundError(f"FLARE checkpoint missing: {p}")

    n_total = len(base_df)
    f1_vals = np.full(n_total, np.nan, dtype=np.float64)
    f2_vals = np.full(n_total, np.nan, dtype=np.float64)
    part_dir = out_path.parent / ".flare_v1_v2_parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    off = 0
    for ds in DEV_DATASETS:
        sub = base_df[base_df["dataset"] == ds]
        n = len(sub)
        part_p = part_dir / f"{ds}.parquet"
        if part_p.is_file():
            pdf = pq.read_table(part_p).to_pandas()
            if len(pdf) == n and (pdf["orig_row"].to_numpy(np.int64) == sub["orig_row"].to_numpy(np.int64)).all():
                f1_vals[off : off + n] = pdf["flare_v1_score_legacy"].to_numpy(np.float64)
                f2_vals[off : off + n] = pdf["flare_v2_score_fe"].to_numpy(np.float64)
                log(f"  [FLARE v1+v2] {ds}: loaded resumable part ({n:,} rows)")
                off += n
                continue

        sl_idx = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        mols_all = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols_all)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        smis_sl = sub["smiles"].iloc[sl_idx].astype(str).tolist()
        spec_p = _spectra_parquet_for(ds)
        spec_sha = file_sha256(spec_p)
        spectra = rank_stage.read_spectra(spec_p, mols_all, ranker_columns=True)

        t0 = time.monotonic()
        log(f"  [FLARE v1+v2] {ds}: scoring {len(sl_idx):,} shortlisted rows ({len(set(smis_sl)):,} uniq SMILES)...")
        res = flare_scorer.score_shortlist_multi(
            [ckpt_v1, ckpt_v2],
            mol_arr,
            sl_idx.astype(np.int64),
            smis_sl,
            spectra,
            len(mols_all),
            adduct_weights_tables=["legacy", "formate_equal"],
            flare_mode="combined",
            device="cpu",
            threads=threads,
            processes=processes,
            molecules=mols_all,
            spectra_path=spec_p,
            spectra_sha256=spec_sha,
            cache_dir=flare_cache_dir,
            log=log,
        )
        ds_f1 = np.full(n, np.nan, dtype=np.float64)
        ds_f2 = np.full(n, np.nan, dtype=np.float64)
        ds_f1[sl_idx] = res[0]["flare_score"]
        ds_f2[sl_idx] = res[1]["flare_score"]
        f1_vals[off : off + n] = ds_f1
        f2_vals[off : off + n] = ds_f2

        pdf = sub[list(KEY_COLS)].copy()
        pdf["flare_v1_score_legacy"] = ds_f1
        pdf["flare_v2_score_fe"] = ds_f2
        _atomic_write_parquet(part_p, pdf)
        log(f"  [FLARE v1+v2] {ds}: done in {time.monotonic() - t0:.1f}s")
        off += n

    chan_df = base_df[list(KEY_COLS)].copy()
    chan_df["flare_v1_score_legacy"] = f1_vals
    chan_df["flare_v2_score_fe"] = f2_vals
    _atomic_write_parquet(out_path, chan_df)
    shutil.rmtree(part_dir, ignore_errors=True)
    return chan_df


def _build_lib_e180(
    base_df: pd.DataFrame,
    e180_keys_path: Path,
    v31_lib_cache: Path | None = None,
    log=print,
) -> pd.DataFrame:
    """Load precomputed `dev_lib_e180_cache.parquet` if aligned, else compute cleanly via Reference."""
    if v31_lib_cache is not None and v31_lib_cache.is_file():
        lc = pq.read_table(v31_lib_cache).to_pandas()
        aligned = (
            len(lc) == len(base_df)
            and (lc["dataset"].astype(str).to_numpy() == base_df["dataset"].astype(str).to_numpy()).all()
            and (lc["orig_row"].to_numpy(np.int64) == base_df["orig_row"].to_numpy(np.int64)).all()
            and ("molecule_id" not in lc.columns or (lc["molecule_id"].astype(str).to_numpy() == base_df["molecule_id"].astype(str).to_numpy()).all())
            and ("key" not in lc.columns or (lc["key"].astype(str).to_numpy() == base_df["key"].astype(str).to_numpy()).all())
        )
        if aligned:
            log(f"  [lib_e180] reusing aligned cache {v31_lib_cache}")
            return lc[["e180_mask", "lib_noref_off", "lib_noref_hg", "lib_twins_off", "lib_twins_hg"]].reset_index(drop=True)

    log("  [lib_e180] computing noref/twins entropy library matches + e180 high_gate...")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    excl_keys = rank_score.load_excluded_keys(e180_keys_path)
    parts = []
    for ds in DEV_DATASETS:
        sub = base_df[base_df["dataset"] == ds]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        keys_pa = pa.array(sub["key"].astype(str).tolist(), type=pa.string())
        key_index = ref.key_index(keys_pa)
        e180_mask = rank_score.mask_excluded_keys(keys_pa, excl_keys)
        spec = rank_stage.read_spectra(_spectra_parquet_for(ds), mols)
        ds_out: dict[str, np.ndarray] = {"e180_mask": e180_mask.astype(bool)}
        for hk in ("noref", "twins"):
            hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{hk}.parquet"
            hidden, _ = rank_stage.read_hide(hide_p, mols, ref)
            l_off, _, _, _ = rank_stage.library_matches(
                ref, mol_arr, key_index, spec, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, min_matched_peaks=2,
            )
            l_hg, _, _, _ = rank_stage.library_matches(
                ref, mol_arr, key_index, spec, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, min_matched_peaks=2,
                per_candidate_min_matched=np.where(e180_mask, 4, 2).astype(np.int64),
            )
            ds_out[f"lib_{hk}_off"] = l_off.astype(np.float64)
            ds_out[f"lib_{hk}_hg"] = l_hg.astype(np.float64)
        parts.append(pd.DataFrame(ds_out))
    return pd.concat(parts, ignore_index=True)


def build_cube(
    out_dir: Path,
    *,
    setrank_cache: Path = DEFAULT_SETRANK_CACHE,
    forensic_dir: Path = DEFAULT_FORENSIC_DIR,
    v31_eval_dir: Path | None = DEFAULT_V31_EVAL_DIR,
    v3_submit_dir: Path | None = DEFAULT_V3_SUBMIT_DIR,
    with_v31: bool = True,
    skip_flare: bool = False,
    warm_flare_cache: Path | bool = False,
    threads: int = 12,
    processes: int = 12,
    log=print,
) -> dict[str, Any]:
    """Build a complete self-contained modular `dev04_cube/v1` under `out_dir`."""
    _check_not_readonly_inputs(out_dir)
    assert_no_casmi(DEV_DATASETS)
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    chan_dir = out_dir / "channels"
    chan_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baselines").mkdir(parents=True, exist_ok=True)

    log(f"Building dev04_cube/v1 -> {out_dir}")
    meta = pq.read_table(setrank_cache / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())

    # 1. Assemble base_candidates.parquet + enrich molecule metadata (neutral_mass, adducts, regime)
    cand_parts: list[pd.DataFrame] = []
    mol_mass_map: dict[tuple[str, str], float] = {}
    mol_formula_map: dict[tuple[str, str], Any] = {}
    mol_adducts_map: dict[tuple[str, str], list[str]] = {}
    mol_n_spec_map: dict[tuple[str, str], int] = {}
    mol_mean_peaks_map: dict[tuple[str, str], float] = {}

    f3_df = pq.read_table(forensic_dir / "fix3_formula_llr_dev.parquet").to_pandas()
    fv2_df = pq.read_table(forensic_dir / "frag_v2_dev.parquet").to_pandas()

    for ds in DEV_DATASETS:
        df = pq.read_table(setrank_cache / f"{ds}.parquet").to_pandas()
        cand_p = _candidates_parquet_for(ds)
        cands = pq.read_table(cand_p, columns=["molecule_id", "key", "smiles"]).to_pandas()
        orig = df["orig_row"].to_numpy(np.int64)
        sub_c = cands.iloc[orig].reset_index(drop=True)
        if not (sub_c["molecule_id"].astype(str).to_numpy() == df["molecule_id"].astype(str).to_numpy()).all():
            raise ValueError(f"orig_row molecule_id mismatch on {ds}")
        if not (sub_c["key"].astype(str).to_numpy() == df["key"].astype(str).to_numpy()).all():
            raise ValueError(f"orig_row key mismatch on {ds}")

        # Molecule-level neutral mass from evaluation catalog (`case_id`, `exact_mass`),
        # falling back to formula/molecules.parquet `consensus_mass` if needed.
        pop = catalog.population(ds)
        id_col = "molecule_id" if "molecule_id" in pop.columns else "case_id"
        mass_col = "exact_mass" if "exact_mass" in pop.columns else "monoisotopic_mass"
        for m_id, m_val in zip(pop[id_col].astype(str), pop[mass_col].to_numpy(np.float64)):
            if np.isfinite(m_val):
                mol_mass_map[(ds, m_id)] = float(m_val)
        if "formula" in pop.columns:
            for m_id, m_formula in zip(pop[id_col].astype(str), pop["formula"]):
                mol_formula_map[(ds, m_id)] = m_formula
        fm_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula" / "molecules.parquet"
        if fm_p.is_file():
            fmdf = pq.read_table(fm_p, columns=["molecule_id", "consensus_mass"]).to_pandas()
            for m_id, m_val in zip(fmdf["molecule_id"].astype(str), fmdf["consensus_mass"].to_numpy(np.float64)):
                if (ds, m_id) not in mol_mass_map and np.isfinite(m_val):
                    mol_mass_map[(ds, m_id)] = float(m_val)

        # Observed adducts and peak statistics from spectra.parquet
        sp = pq.read_table(_spectra_parquet_for(ds), columns=["molecule_id", "adduct", "ms2_mzs"]).to_pandas()
        for m_id, grp in sp.groupby("molecule_id", sort=False):
            ads = [norm_adduct(str(a)) or str(a).strip() for a in grp["adduct"].tolist()]
            key_dm = (ds, str(m_id))
            mol_adducts_map[key_dm] = ads
            mol_n_spec_map[key_dm] = int(len(grp))
            mol_mean_peaks_map[key_dm] = float(np.mean([len(x) if x is not None else 0 for x in grp["ms2_mzs"]]))

        part = pd.DataFrame({
            "dataset": ds,
            "molecule_id": df["molecule_id"].astype(str),
            "key": df["key"].astype(str),
            "orig_row": orig,
            "smiles": sub_c["smiles"].astype(str),
            "formula_key": df["formula_key"].to_numpy(np.uint64),
            "formula_rank": df["formula_rank"].to_numpy(np.int64),
            "in_shortlist": df["in_shortlist"].to_numpy(bool),
            "has_ref": df["has_ref"].to_numpy(bool),
            "has_glacier": df["has_glacier"].to_numpy(bool),
            "is_answer": df["is_answer"].to_numpy(bool),
            "pfs": df["pfs"].to_numpy(np.float64),
            "prior": df["prior"].to_numpy(np.float64),
            "formula_llr_legacy": df["formula_llr"].to_numpy(np.float64),
            "raw_frag_water": df["raw_frag_water"].to_numpy(np.float64),
            "raw_loss": df["raw_loss"].to_numpy(np.float64),
            "ana": df["ana"].to_numpy(np.float64),
            "raw_ana": df["raw_ana"].to_numpy(np.float64),
            "lib_twins_exact": df["lib_twins_exact"].to_numpy(np.float64),
            "lib_twins_any": df["lib_twins_any"].to_numpy(np.float64),
            "lib_noref_exact": df["lib_noref_exact"].to_numpy(np.float64),
            "lib_noref_any": df["lib_noref_any"].to_numpy(np.float64),
        })
        cand_parts.append(part)

    base_df = pd.concat(cand_parts, ignore_index=True)
    # Attach Fix 3 formula_llr and frag_v2 with strict alignment checks
    if len(f3_df) != len(base_df) or not (f3_df["dataset"].astype(str).to_numpy() == base_df["dataset"].to_numpy()).all():
        raise ValueError("fix3_formula_llr_dev.parquet alignment mismatch")
    verify_key_alignment(base_df[list(KEY_COLS)], fv2_df, "frag_v2_dev")
    base_df["formula_llr_fix3"] = f3_df["fix3_formula_llr"].to_numpy(np.float64)
    base_df["raw_frag_v2"] = fv2_df["raw_frag_v2"].to_numpy(np.float64)
    base_df["raw_loss_v2"] = fv2_df["raw_loss_v2"].to_numpy(np.float64)

    # Attach e180 library cache
    e180_keys_p = INPUTS / "isomer_rank" / "e180_only_keys.npy"
    if not e180_keys_p.is_file():
        e180_keys_p = forensic_dir / "e180_only_keys.npy"
    v31_lib_p = (v31_eval_dir / "dev_lib_e180_cache.parquet") if v31_eval_dir else None
    lib_df = _build_lib_e180(base_df, e180_keys_p, v31_lib_cache=v31_lib_p, log=log)
    for col in lib_df.columns:
        base_df[col] = lib_df[col].to_numpy()

    # Build enriched molecules.parquet
    dm_keys = list(zip(meta["dataset"].astype(str).tolist(), meta["molecule_id"].astype(str).tolist()))
    meta_out = meta.copy()
    meta_out["fold"] = meta_out["fold"].astype(str)
    meta_out["is_dev04"] = meta_out["fold"] != "external_check"
    meta_out["neutral_mass"] = [mol_mass_map.get(k, np.nan) for k in dm_keys]
    meta_out["is_light_le348"] = np.isfinite(meta_out["neutral_mass"]) & (meta_out["neutral_mass"] <= LIGHT_MASS_CUTOFF_DA)
    meta_out["element_class"] = [element_class_of(mol_formula_map.get(k)) for k in dm_keys]
    meta_out["adducts_csv"] = [",".join(sorted(set(mol_adducts_map.get(k, ())))) for k in dm_keys]
    meta_out["regime"] = [MR.classify_regime(mol_adducts_map.get(k, ())) for k in dm_keys]
    meta_out["has_non_mh"] = [any(a != "[M+H]+" for a in mol_adducts_map.get(k, ())) for k in dm_keys]
    meta_out["has_na_k"] = [any(a in NA_K_ADDUCTS for a in mol_adducts_map.get(k, ())) for k in dm_keys]
    meta_out["has_formate_cl"] = [any(a in FORMATE_CL_ADDUCTS for a in mol_adducts_map.get(k, ())) for k in dm_keys]
    meta_out["n_spectra"] = [mol_n_spec_map.get(k, 0) for k in dm_keys]
    meta_out["mean_peaks"] = [mol_mean_peaks_map.get(k, 0.0) for k in dm_keys]
    meta_out["in_fast_canary"] = _stratified_fast_canary_mask(meta_out)

    base_p = out_dir / "base_candidates.parquet"
    mol_p = out_dir / "molecules.parquet"
    _atomic_write_parquet(base_p, base_df)
    _atomic_write_parquet(mol_p, meta_out)
    log(f"  wrote base_candidates.parquet ({len(base_df):,} rows) & molecules.parquet ({len(meta_out):,} mols, {int(meta_out['in_fast_canary'].sum())} fast canary)")

    # 2. Materialize modular channels
    channels_meta: dict[str, dict[str, Any]] = {}
    base_keys = base_df[list(KEY_COLS)]

    def _save_chan(name: str, df_c: pd.DataFrame, source: str) -> None:
        verify_key_alignment(base_keys, df_c, name)
        dest = chan_dir / f"{name}.parquet"
        _atomic_write_parquet(dest, df_c)
        channels_meta[name] = {
            "path": f"channels/{name}.parquet",
            "sha256": file_sha256(dest),
            "columns": [c for c in df_c.columns if c not in KEY_COLS],
            "source": source,
        }
        log(f"  channel {name!r}: {len(channels_meta[name]['columns'])} score cols -> {dest.name}")

    # 2a. ranker_ens4
    rk4 = pq.read_table(forensic_dir / "ranker_4ckpt_dev.parquet").to_pandas()
    _save_chan("ranker_ens4", rk4, str(forensic_dir / "ranker_4ckpt_dev.parquet"))

    # 2b. glacier_v2
    g2r = pq.read_table(forensic_dir / "glacier_v2_rich_dev.parquet").to_pandas()
    _save_chan("glacier_v2", g2r, str(forensic_dir / "glacier_v2_rich_dev.parquet"))

    # 2c. iceberg_backfill (fast live CPU computation on ~3,800 Na/K-only rows)
    ic_p = chan_dir / "iceberg_backfill.parquet"
    ic_df = _compute_iceberg_backfill(base_df, ic_p, processes=min(4, processes), threads=min(8, threads), log=log)
    channels_meta["iceberg_backfill"] = {
        "path": "channels/iceberg_backfill.parquet",
        "sha256": file_sha256(ic_p),
        "columns": ["iceberg_hybrid"],
        "source": f"live:{INPUTS / 'iceberg' / 'iceberg_timstof_inten_best.pt'}",
    }

    # 2d. flare_v1_v2 (optional --skip-flare for instant dry runs)
    if not skip_flare:
        fl_p = chan_dir / "flare_v1_v2.parquet"
        _compute_flare_v1_v2(
            base_df,
            fl_p,
            flare_cache_dir=warm_flare_cache,
            threads=threads,
            processes=processes,
            log=log,
        )
        channels_meta["flare_v1_v2"] = {
            "path": "channels/flare_v1_v2.parquet",
            "sha256": file_sha256(fl_p),
            "columns": ["flare_v1_score_legacy", "flare_v2_score_fe"],
            "source": "live:flare_v1_last.pt+flare_v2_ema.pt",
        }

    # 2e. Optional v3.1 channels + locked combiner JSONs (self-contained inside dev04_cube/)
    combiners_meta: dict[str, dict[str, Any]] = {}
    if with_v31:
        if v31_eval_dir is not None:
            r31_p = v31_eval_dir / "dev_scores" / "v31_all4_multi_inst" / "ranker_v3_scores.parquet"
            if r31_p.is_file():
                _save_chan("ranker_v31", pq.read_table(r31_p).to_pandas(), str(r31_p))
            f31_p = v31_eval_dir / "dev_scores" / "v31_all4_multi_inst" / "flare_v3_scores.parquet"
            if f31_p.is_file():
                _save_chan("flare_v31", pq.read_table(f31_p).to_pandas(), str(f31_p))
            final_v31 = v31_eval_dir / "final_v31"
            if final_v31.is_dir():
                comb_dir = out_dir / "combiners"
                comb_dir.mkdir(parents=True, exist_ok=True)
                for src_j in sorted(final_v31.glob("combiner_v3_*.json")):
                    dst_j = comb_dir / src_j.name
                    shutil.copy2(src_j, dst_j)
                    combiners_meta[src_j.name] = {
                        "path": f"combiners/{src_j.name}",
                        "sha256": file_sha256(dst_j),
                        "source": str(src_j),
                    }
        if v3_submit_dir is not None:
            fv2_ss_p = v3_submit_dir / "dev_scores" / "flareV2_ss" / "flare_v3_scores.parquet"
            if fv2_ss_p.is_file():
                _save_chan("flare_v2_ss", pq.read_table(fv2_ss_p).to_pandas(), str(fv2_ss_p))

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "built_utc": _utc_now(),
        "strict_dev_only_no_casmi": True,
        "datasets": list(DEV_DATASETS),
        "n_rows": int(len(base_df)),
        "n_molecules_total": int(len(meta_out)),
        "n_molecules_dev04": int(meta_out["is_dev04"].sum()),
        "n_molecules_fast_canary": int(meta_out["in_fast_canary"].sum()),
        "light_mass_cutoff_da": LIGHT_MASS_CUTOFF_DA,
        "files": {
            "molecules.parquet": {"sha256": file_sha256(mol_p), "rows": int(len(meta_out))},
            "base_candidates.parquet": {"sha256": file_sha256(base_p), "rows": int(len(base_df))},
        },
        "channels": channels_meta,
        "combiners": combiners_meta,
        "baselines": {},
        "build_seconds": round(time.monotonic() - t0, 2),
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    log(f"Built dev04_cube/v1 in {manifest['build_seconds']}s ({len(channels_meta)} channels).")
    return manifest


def build_lib_t1a_channel(
    cube_dir: Path,
    *,
    profile: str = "wave_d_s4_t1a",
    channel_name: str = "lib_t1a",
    register: bool = True,
    out_parquet: Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Compute the Track 1A safer library similarity channel (`lib_noref_t1a`, `lib_twins_t1a`)
    using production `library_match.library_matches` and register it into `cube_dir`."""
    from pipeline import config as CFG
    from pipeline.isomer_rank import library_match as LM
    from pipeline.isomer_rank.cosine import BELOW_PRECURSOR

    cdir = resolve_cube_dir(cube_dir)
    if register:
        _check_not_readonly_inputs(cdir)
    cfg = CFG.PipelineConfig.from_profile(profile)
    base = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=[*KEY_COLS, "e180_mask"],
    ).to_pandas()
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    n_rows = len(base)
    lib_noref = np.full(n_rows, np.nan, dtype=np.float32)
    lib_twins = np.full(n_rows, np.nan, dtype=np.float32)
    min_m = int(cfg.library_min_matched)
    e180_mm = int(cfg.e180_high_gate_min_matched)

    ds_col = base["dataset"].astype(str).to_numpy()
    for ds in DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        keys = sub["key"].astype(str).tolist()
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        key_index = ref.key_index(keys)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)

        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = rank_stage.read_spectra(rank_stage.resolve(run_dir / "spectra"), mols)
        for mode, out_arr in (("noref", lib_noref), ("twins", lib_twins)):
            hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
            vals, _, _, _ = LM.library_matches(
                ref,
                mol_arr,
                key_index,
                spec,
                hidden,
                log=lambda *a: None,
                metric=str(cfg.library_metric),
                cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=min_m,
                adduct_floor=float(cfg.lib_floor),
                per_candidate_min_matched=per_cand_mm,
                polarity_blend=float(cfg.library_polarity_blend),
            )
            out_arr[ds_idx] = np.asarray(vals, dtype=np.float32)
        log(f"[dev04_cube] built {channel_name} for {ds}: {len(mols)} mols, {len(ds_idx)} rows")

    chan_df = base[list(KEY_COLS)].copy()
    chan_df["lib_noref_t1a"] = lib_noref
    chan_df["lib_twins_t1a"] = lib_twins

    if out_parquet is not None:
        _atomic_write_parquet(Path(out_parquet), chan_df)
    if register:
        with tempfile.TemporaryDirectory(prefix="lib_t1a_") as td:
            tmp_p = Path(td) / f"{channel_name}.parquet"
            _atomic_write_parquet(tmp_p, chan_df)
            return register_channel(
                cdir,
                channel_name,
                tmp_p,
                source=f"profile:{profile} (min_matched={min_m}, polarity_blend={cfg.library_polarity_blend})",
            )
    return {
        "name": channel_name,
        "rows": int(n_rows),
        "out_parquet": str(out_parquet) if out_parquet is not None else None,
        "columns": ["lib_noref_t1a", "lib_twins_t1a"],
    }


def register_channel(
    cube_dir: Path,
    name: str,
    parquet_path: Path,
    *,
    source: str | None = None,
) -> dict[str, Any]:
    """Drop in a new aligned 396,292-row score channel into an existing writable `dev04_cube/`."""
    _check_not_readonly_inputs(cube_dir)
    name = _validate_safe_name(name, kind="channel name")
    manifest_p = cube_dir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"manifest.json not found in {cube_dir}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    base_keys = pq.read_table(cube_dir / "base_candidates.parquet", columns=list(KEY_COLS)).to_pandas()
    chan_df = pq.read_table(parquet_path).to_pandas()
    verify_key_alignment(base_keys, chan_df, name)

    dest = _check_within_dir(cube_dir / "channels", cube_dir / "channels" / f"{name}.parquet")
    _atomic_write_parquet(dest, chan_df)
    info = {
        "path": f"channels/{name}.parquet",
        "sha256": file_sha256(dest),
        "columns": [c for c in chan_df.columns if c not in KEY_COLS],
        "source": source or str(parquet_path),
        "registered_utc": _utc_now(),
    }
    manifest.setdefault("channels", {})[name] = info
    _atomic_write_json(manifest_p, manifest)
    return info


def verify_cube(cube_dir: Path) -> dict[str, Any]:
    """Verify manifest integrity, SHA-256 hashes, zero CASMI leakage, and 1:1 channel alignment."""
    manifest_p = cube_dir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"manifest.json not found in {cube_dir}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {manifest.get('schema_version')!r}")
    assert_no_casmi(manifest.get("datasets", ()))

    for fname, meta_f in manifest["files"].items():
        fp = _check_within_dir(cube_dir, cube_dir / fname)
        if not fp.is_file():
            raise FileNotFoundError(f"missing cube file: {fp}")
        got = file_sha256(fp)
        if got != meta_f["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {fname}: {got} != {meta_f['sha256']}")

    mol_df = pq.read_table(cube_dir / "molecules.parquet", columns=["dataset", "fold"]).to_pandas()
    assert_no_casmi(mol_df["dataset"].unique().tolist())
    base_keys = pq.read_table(cube_dir / "base_candidates.parquet", columns=list(KEY_COLS)).to_pandas()
    assert_no_casmi(base_keys["dataset"].unique().tolist())
    if len(base_keys) != int(manifest["n_rows"]):
        raise ValueError(f"row count mismatch: {len(base_keys)} != {manifest['n_rows']}")

    for cname, cinfo in manifest.get("channels", {}).items():
        cp = _check_within_dir(cube_dir, cube_dir / cinfo["path"])
        if not cp.is_file():
            raise FileNotFoundError(f"missing channel {cname!r}: {cp}")
        got = file_sha256(cp)
        if got != cinfo["sha256"]:
            raise ValueError(f"SHA-256 mismatch on channel {cname!r}: {got} != {cinfo['sha256']}")
        cdf = pq.read_table(cp, columns=list(KEY_COLS)).to_pandas()
        verify_key_alignment(base_keys, cdf, cname)

    for jname, jinfo in manifest.get("combiners", {}).items():
        jp = _check_within_dir(cube_dir, cube_dir / jinfo["path"])
        if not jp.is_file():
            raise FileNotFoundError(f"missing combiner {jname!r}: {jp}")
        got = file_sha256(jp)
        if got != jinfo["sha256"]:
            raise ValueError(f"SHA-256 mismatch on combiner {jname!r}: {got} != {jinfo['sha256']}")

    for bname, binfo in manifest.get("baselines", {}).items():
        jp = _check_within_dir(cube_dir, cube_dir / binfo["json"])
        if not jp.is_file():
            raise FileNotFoundError(f"missing baseline json {bname!r}: {jp}")
        got_j = file_sha256(jp)
        if got_j != binfo["json_sha256"]:
            raise ValueError(f"SHA-256 mismatch on baseline json {bname!r}: {got_j} != {binfo['json_sha256']}")
        bmeta = json.loads(jp.read_text(encoding="utf-8"))
        pp = _check_within_dir(cube_dir, cube_dir / bmeta["per_mol_parquet"])
        if not pp.is_file():
            raise FileNotFoundError(f"missing baseline parquet {bname!r}: {pp}")
        got_p = file_sha256(pp)
        if got_p != binfo["per_mol_sha256"]:
            raise ValueError(f"SHA-256 mismatch on baseline parquet {bname!r}: {got_p} != {binfo['per_mol_sha256']}")

    return {
        "ok": True,
        "cube_dir": str(cube_dir),
        "n_rows": len(base_keys),
        "n_molecules_dev04": int((mol_df["fold"].astype(str) != "external_check").sum()),
        "channels": sorted(manifest.get("channels", {}).keys()),
        "combiners": sorted(manifest.get("combiners", {}).keys()),
        "baselines": sorted(manifest.get("baselines", {}).keys()),
    }


def load_cube(
    cube_dir: str | Path | None = None,
    *,
    channels: Sequence[str] | None = None,
    verify_hashes: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load `manifest`, `molecules`, `base_candidates`, and requested (or all) `channels`."""
    cdir = resolve_cube_dir(cube_dir)
    if verify_hashes:
        verify_cube(cdir)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    assert_no_casmi(manifest.get("datasets", ()))
    molecules = pq.read_table(cdir / "molecules.parquet").to_pandas()
    base = pq.read_table(cdir / "base_candidates.parquet").to_pandas()
    avail = manifest.get("channels", {})
    want = list(avail.keys()) if channels is None else list(channels)
    loaded_chans: dict[str, pd.DataFrame] = {}
    for cname in want:
        if cname not in avail:
            raise KeyError(f"channel {cname!r} not in cube {cdir} (available: {sorted(avail)})")
        cp = _check_within_dir(cdir, cdir / avail[cname]["path"])
        loaded_chans[cname] = pq.read_table(cp).to_pandas()
    return manifest, molecules, base, loaded_chans


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build, extend, and verify the canonical dev04 feature cube.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Build a fresh dev04_cube/v1 directory")
    pb.add_argument("--out", type=Path, default=DEFAULT_OUT_CUBE)
    pb.add_argument("--setrank-cache", type=Path, default=DEFAULT_SETRANK_CACHE)
    pb.add_argument("--forensic-dir", type=Path, default=DEFAULT_FORENSIC_DIR)
    pb.add_argument("--v31-eval-dir", type=Path, default=DEFAULT_V31_EVAL_DIR)
    pb.add_argument("--v3-submit-dir", type=Path, default=DEFAULT_V3_SUBMIT_DIR)
    pb.add_argument("--no-v31", action="store_true", help="Do not import optional v3.1 channels")
    pb.add_argument("--skip-flare", action="store_true", help="Skip live FLARE v1+v2 computation")
    pb.add_argument("--warm-flare-cache", type=Path, default=None, help="Optional FLARE disk cache dir to populate during build")
    pb.add_argument("--threads", type=int, default=12)
    pb.add_argument("--processes", type=int, default=12)

    pr = sub.add_parser("register-channel", help="Register a new aligned 396,292-row channel parquet")
    pr.add_argument("--cube", type=Path, required=True)
    pr.add_argument("--name", required=True)
    pr.add_argument("--parquet", type=Path, required=True)
    pr.add_argument("--source", default=None)

    pt = sub.add_parser("build-lib-t1a", help="Compute and register the Track 1A safer library channel (lib_t1a)")
    pt.add_argument("--cube", type=Path, required=True)
    pt.add_argument("--profile", default="wave_d_s4_t1a")
    pt.add_argument("--name", default="lib_t1a")
    pt.add_argument("--out-parquet", type=Path, default=None)
    pt.add_argument("--no-register", action="store_true")

    pv = sub.add_parser("verify", help="Verify manifest, SHA-256 hashes, CASMI lock, and row alignment")
    pv.add_argument("--cube", type=Path, default=None)

    args = p.parse_args(argv)
    if args.cmd == "build":
        build_cube(
            args.out,
            setrank_cache=args.setrank_cache,
            forensic_dir=args.forensic_dir,
            v31_eval_dir=None if args.no_v31 else args.v31_eval_dir,
            v3_submit_dir=None if args.no_v31 else args.v3_submit_dir,
            with_v31=not args.no_v31,
            skip_flare=args.skip_flare,
            warm_flare_cache=args.warm_flare_cache if args.warm_flare_cache is not None else False,
            threads=args.threads,
            processes=args.processes,
        )
        return 0
    if args.cmd == "register-channel":
        info = register_channel(args.cube, args.name, args.parquet, source=args.source)
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "build-lib-t1a":
        info = build_lib_t1a_channel(
            args.cube,
            profile=args.profile,
            channel_name=args.name,
            register=not args.no_register,
            out_parquet=args.out_parquet,
        )
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "verify":
        res = verify_cube(resolve_cube_dir(args.cube))
        print(json.dumps(res, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
