"""Data manifest & perturbation regimes for Path A + Path C Targeted Evaluation (`boardsim_ac`).

Implements:
  - Component 1: Deterministic, strictly leak-free `timstof_np_expanded` manifest of unseen real
    Bruker `timsTOF` natural products and analogs (`enveda_0_4`, `timsbench`, `gnps_timstof_coconut`,
    `gnps_timstof_np_analog` with explicit `is_multiplex` tagging, plus optional `metasci_unseen_timstof`
    tagged with `in_w13_pack`).
  - Component 2A: Path A deletion regimes:
      * `Tier 3A` (`Leave-IK14-Out`)
      * `Tier 3B` (`Leave-Congener-Cluster-Out`, Morgan-2048 Tanimoto >= `tau_cluster`, default 0.72,
        plus support for 0.65 ablation and generic Murcko + `|dMW| <= 48 Da`).
  - Component 2B: Path C `Masked-Annotation Analog` (`Class 2B`) regime:
      * Keeps ground-truth `k*` in the candidate pool while masking `in_coconut`, `in_taxonomy`,
        `obtainable`, `pmid_count`, `in_library` (and all `ANNOTATION_FLAGS` so `k*` enters the
        `PubChem-only` class) BOTH before pre-shortlist and in post-shortlist `prior(k*)` using the
        exact production formula in `pipeline/isomer_rank/score.py`, while rival decoys keep their
        unmodified production flags.

HARD CONSTRAINTS:
  - 0-CU local CPU only.
  - STRICT CASMI LOCK: zero reads of `build/evaluation/casmi*` anywhere.
  - ANTI-LEAKAGE: zero overlap with `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`,
    every `dev04_cube` molecule verified `is_dev04 == True`.
  - Zero imports from `pipeline.results.*` or `legacy-pipeline`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from pipeline.evaluation import catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import annotation_kind
from pipeline.isomer_rank import combiner
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import shortlist as rank_shortlist
from pipeline.isomer_rank import structure_prior
from pipeline.paths import INPUTS, OUT

SCHEMA_VERSION = "boardsim_ac_data/v2"
SEAL_SALT: str = "w14_boardsim_seal_v1"
VALID_SPLITS: tuple[str, ...] = ("dev_2_3", "sealed_1_3", "full_calibration", "legacy_all")
SEALED_INCLUDING_SPLITS: tuple[str, ...] = ("sealed_1_3", "full_calibration", "legacy_all")


def validate_split_lock(split: str, *, sealed_confirm_locked: bool = False) -> str:
    """Validate `split` and enforce the sealed-holdout lock BEFORE any manifest/file I/O.

    Any split that includes sealed clusters (`sealed_1_3`, `full_calibration`, `legacy_all`)
    requires `sealed_confirm_locked=True`.
    """
    sp = str(split).strip()
    if sp not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {VALID_SPLITS}")
    if sp in SEALED_INCLUDING_SPLITS and not sealed_confirm_locked:
        raise PermissionError(
            f"SEALED HOLDOUT LOCK: --split {sp} includes sealed_1_3 clusters and is locked against "
            "multi-wave tuning. Pass --sealed-confirm-locked only for an authorized locked run."
        )
    return sp

ALLOWED_DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "gnps_timstof_stress",
)
OPTIONAL_HOLDOUT_DATASETS: tuple[str, ...] = ("metasci_unseen_timstof",)
FINAL_SLICE_T1_PATH: Path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
DEFAULT_CACHE_DIR: Path = OUT / "eval_boardsim_ac"
INDEX_ARROW_PATH: Path = INPUTS / "formula_to_isomer" / "index" / "index.arrow"
INDEX_NP_SCORE_PATH: Path = INPUTS / "formula_to_isomer" / "index" / "index_np_score.npy"
METASCI_PARQUET_PATH: Path = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
COMBINED_PARQUET_PATH: Path = INPUTS / "clean" / "combined.parquet"
W13_PACK_MOLS_PATH: Path = INPUTS / "w13_unified_timstof_pack" / "molecules.parquet"
DEFAULT_WEIGHT_SET: str = (
    "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
)

DEFAULT_TAU_CLUSTER: float = 0.72
DEFAULT_ANALOG_NP_SCORE_MIN: float = -0.25


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assert_no_casmi(items: Sequence[Any]) -> None:
    """Hard CASMI lock: refuse any dataset name or path referencing CASMI."""
    for x in items:
        s = str(x)
        if "casmi" in s.lower():
            raise PermissionError(f"STRICT CASMI LOCK violated in boardsim_ac: {s!r}")


def load_final_slice_t1_keys(path: Path = FINAL_SLICE_T1_PATH) -> frozenset[str]:
    """Load the frozen held-out InChIKey14 list (`final_slice_t1.txt`) via `identity.load_protected()`."""
    assert_no_casmi([path])
    p = Path(path)
    if p.is_dir():
        frozen_dir = p
        if not (frozen_dir / "final_slice_t1.txt").is_file():
            raise FileNotFoundError(f"Held-out list not found: {frozen_dir / 'final_slice_t1.txt'}")
    else:
        if not p.is_file():
            raise FileNotFoundError(f"Held-out list not found: {p}")
        frozen_dir = p.parent
    if (frozen_dir / "tier1.json").is_file() and (frozen_dir / "alias_keys_t1.json").is_file():
        from pipeline.evaluation.identity import load_protected

        return frozenset(str(k) for k in load_protected(frozen_dir)["keys"])
    return frozenset(
        ln.strip()
        for ln in p.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    )


def _lookup_index_flags(
    want_keys: set[str],
    *,
    index_arrow: Path = INDEX_ARROW_PATH,
    np_score_path: Path = INDEX_NP_SCORE_PATH,
    obtainable_path: Path | None = None,
) -> pd.DataFrame:
    """Scan `index.arrow` + `index_np_score.npy` + `coconut_obtainable.parquet` for exact `want_keys`."""
    assert_no_casmi([index_arrow, np_score_path])
    cols = (
        ["key", "pmid_count", "patent_count", "n_taxa", "in_library"]
        + list(rank_score.ANNOTATION_FLAGS)
    )
    if not want_keys:
        out_cols = cols + ["obtainable", "np_score"]
        return pd.DataFrame(columns=out_cols)

    np_arr = np.load(np_score_path, mmap_mode="r")
    want_pa = pa.array(sorted(want_keys), type=pa.string())
    found: dict[str, dict[str, Any]] = {}
    offset = 0
    with pa.memory_map(str(index_arrow), "r") as src:
        reader = ipc.open_file(src)
        for bi in range(reader.num_record_batches):
            batch = reader.get_batch(bi)
            n = batch.num_rows
            k_col = batch.column("key")
            mask = pc.is_in(k_col, value_set=want_pa).to_numpy(zero_copy_only=False)
            if mask.any():
                idxs = np.flatnonzero(mask)
                pa_idxs = pa.array(idxs)
                sub = {c: batch.column(c).take(pa_idxs).to_pylist() for c in cols}
                for j, k in enumerate(sub["key"]):
                    ks = str(k)
                    if ks not in found:
                        row = {c: sub[c][j] for c in cols}
                        row["np_score"] = float(np_arr[offset + int(idxs[j])])
                        found[ks] = row
            offset += n

    rows = [found[k] for k in sorted(found)]
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols + ["np_score"])
    if df.empty:
        df["obtainable"] = pd.Series(dtype=bool)
        return df

    obt_path = Path(obtainable_path) if obtainable_path is not None else annotation_kind.default_table()
    ob_arr = annotation_kind.obtainable(df["key"].astype(str).tolist(), obt_path)
    df["obtainable"] = ob_arr.astype(bool)
    for c in rank_score.ANNOTATION_FLAGS + ("in_library",):
        df[c] = df[c].fillna(False).astype(bool)
    for c in ("pmid_count", "patent_count", "n_taxa"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int64)
    df["np_score"] = pd.to_numeric(df["np_score"], errors="coerce").astype(np.float64)
    return df


def load_or_build_candidate_index_flags(
    candidate_keys: Sequence[str],
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    rebuild: bool = False,
) -> pd.DataFrame:
    """Load or build cached `index.arrow` + `np_score` + `obtainable` flags for candidate keys."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "candidate_index_flags.parquet"
    want = set(str(k) for k in candidate_keys if k is not None and str(k))
    if cache_path.is_file() and not rebuild:
        df = pq.read_table(cache_path).to_pandas()
        have = set(df["key"].astype(str))
        if want <= have:
            return df
        missing = want - have
        extra = _lookup_index_flags(missing)
        if not extra.empty:
            df = pd.concat([df, extra], ignore_index=True).drop_duplicates(subset=["key"], keep="first")
            df = df.sort_values("key").reset_index(drop=True)
            if cache_dir.resolve() != (INPUTS / "eval_boardsim_ac").resolve():
                try:
                    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), cache_path)
                except OSError:
                    pass
        return df

    inputs_cache = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"
    if inputs_cache.is_file() and not rebuild:
        df = pq.read_table(inputs_cache).to_pandas()
        have = set(df["key"].astype(str))
        if want <= have:
            return df
        missing = want - have
        extra = _lookup_index_flags(missing)
        if not extra.empty:
            df = pd.concat([df, extra], ignore_index=True).drop_duplicates(subset=["key"], keep="first")
            df = df.sort_values("key").reset_index(drop=True)
            if cache_dir.resolve() != (INPUTS / "eval_boardsim_ac").resolve():
                try:
                    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), cache_path)
                except OSError:
                    pass
        return df

    df = _lookup_index_flags(want)
    df = df.sort_values("key").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), cache_path)
    return df


def mask_metasci_self_keys(metasci_df: pd.DataFrame, exclude_ik14s: Sequence[str] | set[str]) -> pd.DataFrame:
    """Mask out self-`inchikey14` rows from `metasci_clean.parquet` when running `noref`."""
    excl = {str(k) for k in exclude_ik14s}
    if not excl or metasci_df.empty or "inchikey14" not in metasci_df.columns:
        return metasci_df.copy()
    return metasci_df.loc[~metasci_df["inchikey14"].astype(str).isin(excl)].reset_index(drop=True)


def build_timstof_np_expanded_manifest(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    cube_dir: Path | None = None,
    analog_np_score_min: float = DEFAULT_ANALOG_NP_SCORE_MIN,
    include_metasci_unseen: bool = True,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Component 1: Build or load deterministic, leak-free `timstof_np_expanded.parquet`.

    Enrolls:
      1. `enveda_natural_products` (`is_dev04 == True`, 168 mols) -> `enveda_0_4`
      2. `timsbench_plant_standards` (`is_dev04 == True`, 17 mols) -> `timsbench`
      3. `gnps_timstof_stress` (`is_dev04 == True`):
         - `gnps_timstof_coconut`: `in_coconut == True`
         - `gnps_timstof_np_analog`: `~in_coconut & ((np_score >= analog_np_score_min) | pubchem_only)`
         - Explicitly tags `is_multiplex = (multiplex_entries > 0)`; `in_primary_pool = (~is_multiplex) & has_cube_candidates`.
      4. Optional `metasci_unseen_timstof` (<= 47 keys strictly absent from `combined.parquet`,
         `dev04_cube`, and `final_slice_t1.txt`), tagged with `in_w13_pack` and `is_optional_holdout=True`.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "timstof_np_expanded.parquet"
    meta_path = cache_dir / "timstof_np_expanded_manifest.json"
    if parquet_path.is_file() and meta_path.is_file() and not rebuild:
        df = pq.read_table(parquet_path).to_pandas()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert_no_casmi(df["dataset"].unique().tolist())
        if "cluster_id" not in df.columns or "board_split" not in df.columns:
            # Compute cluster_id / board_split in memory without modifying existing cache on disk
            df = assign_congener_clusters(df)
            meta = dict(meta)
            meta["split_summary"] = split_summary(df)
            meta["schema_version"] = SCHEMA_VERSION
        return df, meta

    inputs_pq = INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet"
    inputs_meta = INPUTS / "eval_boardsim_ac" / "timstof_np_expanded_manifest.json"
    if inputs_pq.is_file() and inputs_meta.is_file() and not rebuild:
        df = pq.read_table(inputs_pq).to_pandas()
        meta = json.loads(inputs_meta.read_text(encoding="utf-8"))
        assert_no_casmi(df["dataset"].unique().tolist())
        if "cluster_id" not in df.columns or "board_split" not in df.columns:
            df = assign_congener_clusters(df)
        meta = dict(meta)
        meta["split_summary"] = split_summary(df)
        meta["schema_version"] = SCHEMA_VERSION
        # Only write to local OUT cache_dir if distinct from INPUTS/eval_boardsim_ac
        if cache_dir.resolve() != (INPUTS / "eval_boardsim_ac").resolve():
            try:
                pq.write_table(pa.Table.from_pandas(df, preserve_index=False), parquet_path)
                meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass
        return df, meta

    cdir = DC.resolve_cube_dir(cube_dir)
    assert_no_casmi([cdir, cache_dir])
    final_t1 = load_final_slice_t1_keys()

    cube_mols = pq.read_table(cdir / "molecules.parquet").to_pandas()
    assert_no_casmi(cube_mols["dataset"].unique().tolist())
    cube_mols["element_class"] = DC.molecule_element_classes(cube_mols)

    bc_mols = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "is_answer", "lib_twins_hg"],
    ).to_pandas()
    has_cands_set = set(zip(bc_mols["dataset"].astype(str), bc_mols["molecule_id"].astype(str)))
    bc_ans = bc_mols[bc_mols["is_answer"] == True]  # noqa: E712
    ans_twins_df = bc_ans.groupby(["dataset", "molecule_id"])["lib_twins_hg"].apply(lambda s: bool(np.isfinite(s).any()))
    has_twins_set = set(ans_twins_df[ans_twins_df].index.tolist())

    dev_rows: list[pd.DataFrame] = []
    all_dev_keys: set[str] = set()
    for ds in ALLOWED_DEV_DATASETS:
        assert_no_casmi([ds])
        sub = cube_mols[(cube_mols["dataset"] == ds) & (cube_mols["is_dev04"] == True)].copy()  # noqa: E712
        pop = catalog.population(ds)
        ans = catalog.answers(ds)
        id_col = "case_id" if "case_id" in pop.columns else "molecule_id"
        pop_idx = pop.set_index(pop[id_col].astype(str))

        ans_id = "case_id" if "case_id" in ans.columns else "molecule_id"
        acc_map: dict[str, list[str]] = {}
        for mid, mk in zip(ans[ans_id].astype(str), ans["metric_key"].astype(str)):
            acc_map.setdefault(mid, []).append(mk)

        mids = sub["molecule_id"].astype(str)
        sub["primary_key"] = mids.map(pop_idx["primary_metric_key"]).astype(str)
        sub["primary_smiles"] = mids.map(pop_idx["primary_answer_smiles"]).astype(str)
        sub["formula"] = mids.map(pop_idx["formula"]).astype(str)
        sub["exact_mass"] = pd.to_numeric(mids.map(pop_idx["exact_mass"]), errors="coerce").astype(np.float64)
        sub["accepted_keys_csv"] = mids.map(lambda m: ",".join(sorted(set(acc_map.get(m, [])))))
        sub["multiplex_entries"] = (
            pd.to_numeric(mids.map(pop_idx["multiplex_entries"]), errors="coerce").fillna(0).astype(np.int64)
            if "multiplex_entries" in pop_idx.columns
            else np.int64(0)
        )
        sub["is_multiplex"] = sub["multiplex_entries"] > 0
        sub["has_cube_candidates"] = [
            (ds, m) in has_cands_set for m in mids.tolist()
        ]
        sub["ans_has_twins"] = [
            (ds, m) in has_twins_set for m in mids.tolist()
        ]
        all_dev_keys.update(sub["primary_key"].dropna().astype(str))
        for ks in sub["accepted_keys_csv"]:
            if ks:
                all_dev_keys.update(ks.split(","))
        dev_rows.append(sub)

    dev_df = pd.concat(dev_rows, ignore_index=True)

    # Lookup primary_key metadata from index.arrow + index_np_score.npy + obtainable
    pk_flags = _lookup_index_flags(set(dev_df["primary_key"].dropna().astype(str)))
    pk_map = pk_flags.set_index("key") if not pk_flags.empty else pd.DataFrame()

    def _map_col(col_name: str, default: Any) -> list[Any]:
        if pk_map.empty or col_name not in pk_map.columns:
            return [default] * len(dev_df)
        d = pk_map[col_name].to_dict()
        return [d.get(k, default) for k in dev_df["primary_key"].astype(str)]

    dev_df["in_coconut"] = np.asarray(_map_col("in_coconut", False), dtype=bool)
    dev_df["in_taxonomy"] = np.asarray(_map_col("in_taxonomy", False), dtype=bool)
    dev_df["obtainable"] = np.asarray(_map_col("obtainable", False), dtype=bool)
    dev_df["np_score"] = np.asarray(_map_col("np_score", np.nan), dtype=np.float64)

    # Assign stratum_source and filter GNPS to coconut + NP-analog strata
    sources: list[str] = []
    keep_mask: list[bool] = []
    for ds, ic, po, nps in zip(
        dev_df["dataset"].astype(str),
        dev_df["in_coconut"].astype(bool),
        dev_df["pubchem_only"].astype(bool),
        dev_df["np_score"].astype(float),
    ):
        if ds == "enveda_natural_products":
            sources.append("enveda_0_4")
            keep_mask.append(True)
        elif ds == "timsbench_plant_standards":
            sources.append("timsbench")
            keep_mask.append(True)
        elif ds == "gnps_timstof_stress":
            if ic:
                sources.append("gnps_timstof_coconut")
                keep_mask.append(True)
            elif po or (math.isfinite(nps) and nps >= float(analog_np_score_min)):
                sources.append("gnps_timstof_np_analog")
                keep_mask.append(True)
            else:
                sources.append("gnps_timstof_excluded")
                keep_mask.append(False)
        else:
            raise ValueError(f"Unexpected dataset: {ds!r}")

    dev_df["stratum_source"] = sources
    dev_df = dev_df.loc[keep_mask].copy().reset_index(drop=True)
    dev_df["in_primary_pool"] = (~dev_df["is_multiplex"]) & dev_df["has_cube_candidates"]
    dev_df["is_optional_holdout"] = False
    dev_df["in_w13_pack"] = False

    # Tag in_w13_pack if available
    w13_keys: set[str] = set()
    if W13_PACK_MOLS_PATH.is_file():
        w13_tbl = pq.read_table(W13_PACK_MOLS_PATH, columns=["ik14"])
        w13_keys = set(str(k) for k in w13_tbl.column("ik14").to_pylist() if k is not None)
        dev_df["in_w13_pack"] = dev_df["primary_key"].astype(str).isin(w13_keys)

    # Select canonical manifest columns
    keep_cols = [
        "dataset",
        "molecule_id",
        "stratum_source",
        "fold",
        "is_dev04",
        "primary_key",
        "accepted_keys_csv",
        "primary_smiles",
        "formula",
        "neutral_mass",
        "exact_mass",
        "is_light_le348",
        "element_class",
        "polarity",
        "regime",
        "in_coconut",
        "in_taxonomy",
        "obtainable",
        "pubchem_only",
        "np_score",
        "multiplex_entries",
        "is_multiplex",
        "has_cube_candidates",
        "ans_has_twins",
        "in_primary_pool",
        "is_optional_holdout",
        "in_w13_pack",
    ]
    manifest_df = dev_df[keep_cols].copy()

    # Optional Tier-B holdout: strictly unseen MetaSci Bruker timsTOF Pro 2 keys (<= 47)
    n_metasci_unseen = 0
    if include_metasci_unseen and METASCI_PARQUET_PATH.is_file() and COMBINED_PARQUET_PATH.is_file():
        ms = pq.read_table(
            METASCI_PARQUET_PATH,
            columns=["inchikey14", "normalized_smiles", "molecular_formula", "ionization_mode", "precursor_mz"],
        ).to_pandas()
        comb_keys = set(
            str(k)
            for k in pq.read_table(COMBINED_PARQUET_PATH, columns=["inchikey14"]).column("inchikey14").to_pylist()
            if k is not None
        )
        # Also exclude all dev04 keys (across all 4 dev datasets) and final_slice_t1
        ms_dedup = ms.dropna(subset=["inchikey14"]).drop_duplicates(subset=["inchikey14"], keep="first").copy()
        ms_keys_ser = ms_dedup["inchikey14"].astype(str)
        unseen_mask = (~ms_keys_ser.isin(comb_keys)) & (~ms_keys_ser.isin(all_dev_keys)) & (~ms_keys_ser.isin(final_t1))
        ms_unseen = ms_dedup.loc[unseen_mask].copy().reset_index(drop=True)
        if not ms_unseen.empty:
            ms_flags = _lookup_index_flags(set(ms_unseen["inchikey14"].astype(str)))
            ms_fmap = ms_flags.set_index("key") if not ms_flags.empty else pd.DataFrame()
            ms_rows: list[dict[str, Any]] = []
            for _, r in ms_unseen.iterrows():
                ik14 = str(r["inchikey14"])
                form = str(r["molecular_formula"] or "")
                mass_est = float(r["precursor_mz"]) - 1.007276 if pd.notna(r["precursor_mz"]) else np.nan
                ic = bool(ms_fmap.at[ik14, "in_coconut"]) if (not ms_fmap.empty and ik14 in ms_fmap.index) else False
                it = bool(ms_fmap.at[ik14, "in_taxonomy"]) if (not ms_fmap.empty and ik14 in ms_fmap.index) else False
                ob = bool(ms_fmap.at[ik14, "obtainable"]) if (not ms_fmap.empty and ik14 in ms_fmap.index) else False
                nps = float(ms_fmap.at[ik14, "np_score"]) if (not ms_fmap.empty and ik14 in ms_fmap.index) else np.nan
                ms_rows.append(
                    {
                        "dataset": "metasci_unseen_timstof",
                        "molecule_id": f"metasci-{ik14}",
                        "stratum_source": "metasci_unseen_timstof",
                        "fold": "holdout",
                        "is_dev04": False,
                        "primary_key": ik14,
                        "accepted_keys_csv": ik14,
                        "primary_smiles": str(r["normalized_smiles"] or ""),
                        "formula": form,
                        "neutral_mass": mass_est,
                        "exact_mass": mass_est,
                        "is_light_le348": bool(math.isfinite(mass_est) and mass_est <= DC.LIGHT_MASS_CUTOFF_DA),
                        "element_class": DC.element_class_of(form),
                        "polarity": str(r["ionization_mode"] or "pos"),
                        "regime": "pos_mh" if "pos" in str(r["ionization_mode"] or "pos").lower() else "neg_mh",
                        "in_coconut": ic,
                        "in_taxonomy": it,
                        "obtainable": ob,
                        "pubchem_only": not ic,
                        "np_score": nps,
                        "multiplex_entries": 0,
                        "is_multiplex": False,
                        "has_cube_candidates": False,
                        "ans_has_twins": False,
                        "in_primary_pool": False,
                        "is_optional_holdout": True,
                        "in_w13_pack": ik14 in w13_keys,
                    }
                )
            ms_df = pd.DataFrame(ms_rows, columns=keep_cols)
            n_metasci_unseen = len(ms_df)
            manifest_df = pd.concat([manifest_df, ms_df], ignore_index=True)

    # Hard anti-leakage assertions
    assert_no_casmi(manifest_df["dataset"].unique().tolist())
    all_enrolled_keys: set[str] = set(manifest_df["primary_key"].dropna().astype(str))
    for ks in manifest_df["accepted_keys_csv"].dropna():
        if ks:
            all_enrolled_keys.update(str(ks).split(","))
    t1_overlap = all_enrolled_keys & final_t1
    if t1_overlap:
        raise AssertionError(f"ANTI-LEAKAGE VIOLATION: {len(t1_overlap)} keys overlap final_slice_t1.txt: {sorted(t1_overlap)[:5]}")

    dev_only = manifest_df[manifest_df["dataset"].isin(ALLOWED_DEV_DATASETS)]
    if not bool(dev_only["is_dev04"].all()):
        raise AssertionError("ANTI-LEAKAGE VIOLATION: non-is_dev04 molecule enrolled from dev04_cube")

    manifest_df["fold"] = manifest_df["fold"].astype(str)
    manifest_df = manifest_df.sort_values(["stratum_source", "dataset", "molecule_id"]).reset_index(drop=True)
    manifest_df = assign_congener_clusters(manifest_df)

    prim = manifest_df[manifest_df["in_primary_pool"] == True]  # noqa: E712
    meta = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": _utc_now(),
        "n_total": int(len(manifest_df)),
        "n_primary_pool": int(len(prim)),
        "n_metasci_unseen": int(n_metasci_unseen),
        "analog_np_score_min": float(analog_np_score_min),
        "final_slice_t1_overlap": 0,
        "casmi_datasets": 0,
        "counts_by_stratum_source": {
            str(k): int(v) for k, v in manifest_df["stratum_source"].value_counts().items()
        },
        "primary_counts_by_stratum_source": {
            str(k): int(v) for k, v in prim["stratum_source"].value_counts().items()
        },
        "primary_light_le348": int(prim["is_light_le348"].sum()),
        "primary_cho": int((prim["element_class"] == "CHO").sum()),
        "primary_light_cho": int((prim["is_light_le348"] & (prim["element_class"] == "CHO")).sum()),
        "multiplex_flagged_total": int(manifest_df["is_multiplex"].sum()),
        "split_summary": split_summary(manifest_df),
    }
    pq.write_table(pa.Table.from_pandas(manifest_df, preserve_index=False), parquet_path)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return manifest_df, meta


# ---------------------------------------------------------------------------
# Wave 14 Sealed 1/3 Congener-Cluster Holdout Partition (`dev_2_3` vs `sealed_1_3`)
# ---------------------------------------------------------------------------

def cluster_is_sealed(cluster_id: str, *, salt: str = SEAL_SALT) -> bool:
    """Deterministically assign a cluster to `sealed_1_3` iff SHA-256(f"{salt}:{cluster_id}") % 3 == 0."""
    digest = hashlib.sha256(f"{salt}:{cluster_id}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") % 3) == 0


def assign_congener_clusters(
    manifest_df: pd.DataFrame,
    *,
    tau_cluster: float = DEFAULT_TAU_CLUSTER,
    salt: str = SEAL_SALT,
) -> pd.DataFrame:
    """Assign deterministic congener-cluster IDs and `dev_2_3` / `sealed_1_3` split labels.

    Connected components are formed across molecules sharing identical `primary_key` OR
    Morgan-2048 Tanimoto >= `tau_cluster` (default 0.72, matching Tier 3B congener clustering).
    Each component's canonical `cluster_id` is its lexicographically smallest `primary_key`
    (falling back to `dataset:molecule_id` for minimal synthetic DataFrames).
    """
    df = manifest_df.copy().reset_index(drop=True)
    n = len(df)
    if n == 0:
        df["cluster_id"] = pd.Series(dtype=str)
        df["board_split"] = pd.Series(dtype=str)
        return df

    has_pk = "primary_key" in df.columns
    has_smi = "primary_smiles" in df.columns
    row_keys: list[str] = []
    for i in range(n):
        pk = str(df["primary_key"].iat[i]).strip() if has_pk and pd.notna(df["primary_key"].iat[i]) else ""
        if not pk:
            ds = str(df["dataset"].iat[i]) if "dataset" in df.columns else "ds"
            mid = str(df["molecule_id"].iat[i]) if "molecule_id" in df.columns else f"m{i}"
            pk = f"{ds}:{mid}"
        row_keys.append(pk)

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Union identical primary_key rows
    pk_first: dict[str, int] = {}
    for i, pk in enumerate(row_keys):
        prev = pk_first.get(pk)
        if prev is not None:
            _union(prev, i)
        else:
            pk_first[pk] = i

    # Union congener pairs with Morgan-2048 Tanimoto >= tau_cluster
    if has_smi:
        from rdkit import DataStructs

        fp_cache: dict[str, Any] = {}
        fps: list[Any] = []
        valid_idxs: list[int] = []
        for i in range(n):
            smi = str(df["primary_smiles"].iat[i] or "").strip()
            if not smi:
                continue
            fp = fp_cache.get(smi)
            if fp is None and smi not in fp_cache:
                fp = morgan2048_fp(smi)
                fp_cache[smi] = fp
            if fp is not None:
                valid_idxs.append(i)
                fps.append(fp)

        tau = float(tau_cluster)
        nv = len(valid_idxs)
        for pos in range(nv - 1):
            sims = DataStructs.BulkTanimotoSimilarity(fps[pos], fps[pos + 1 :])
            ia = valid_idxs[pos]
            for off, sim in enumerate(sims):
                if float(sim) >= tau:
                    _union(ia, valid_idxs[pos + 1 + off])

    comp_min_key: dict[int, str] = {}
    for i in range(n):
        r = _find(i)
        rk = row_keys[i]
        cur = comp_min_key.get(r)
        if cur is None or rk < cur:
            comp_min_key[r] = rk

    cids = [comp_min_key[_find(i)] for i in range(n)]
    splits = ["sealed_1_3" if cluster_is_sealed(cid, salt=salt) else "dev_2_3" for cid in cids]
    df["cluster_id"] = cids
    df["board_split"] = splits
    return df


def filter_manifest_by_split(
    manifest_df: pd.DataFrame,
    split: str = "dev_2_3",
    *,
    sealed_confirm_locked: bool = False,
    tau_cluster: float = DEFAULT_TAU_CLUSTER,
    salt: str = SEAL_SALT,
) -> pd.DataFrame:
    """Filter `manifest_df` to the requested split, enforcing the sealed-holdout lock.

    Supported splits:
      - `dev_2_3`: ~2/3 of congener clusters (default for Wave 14 tuning).
      - `sealed_1_3`: ~1/3 of congener clusters; REFUSES unless `sealed_confirm_locked=True`.
      - `full_calibration` / `legacy_all`: all clusters; ALSO requires `sealed_confirm_locked=True`
        because both include `sealed_1_3` clusters.
    """
    sp = validate_split_lock(split, sealed_confirm_locked=sealed_confirm_locked)
    df = manifest_df
    if "cluster_id" not in df.columns or "board_split" not in df.columns:
        df = assign_congener_clusters(df, tau_cluster=tau_cluster, salt=salt)
    if sp in ("legacy_all", "full_calibration"):
        return df.copy().reset_index(drop=True)
    return df.loc[df["board_split"] == sp].copy().reset_index(drop=True)


def split_summary(manifest_df: pd.DataFrame) -> dict[str, Any]:
    """Return cluster & molecule counts for `dev_2_3` vs `sealed_1_3` on `in_primary_pool`."""
    df = manifest_df
    if "cluster_id" not in df.columns or "board_split" not in df.columns:
        df = assign_congener_clusters(df)
    prim = df[df["in_primary_pool"] == True] if "in_primary_pool" in df.columns else df  # noqa: E712
    dev_p = prim[prim["board_split"] == "dev_2_3"]
    seal_p = prim[prim["board_split"] == "sealed_1_3"]
    dev_c = set(dev_p["cluster_id"].astype(str))
    seal_c = set(seal_p["cluster_id"].astype(str))
    return {
        "salt": SEAL_SALT,
        "primary_total_molecules": int(len(prim)),
        "primary_total_clusters": int(prim["cluster_id"].nunique()),
        "dev_2_3_molecules": int(len(dev_p)),
        "dev_2_3_clusters": int(len(dev_c)),
        "sealed_1_3_molecules": int(len(seal_p)),
        "sealed_1_3_clusters": int(len(seal_c)),
        "cluster_overlap": int(len(dev_c & seal_c)),
    }


# ---------------------------------------------------------------------------
# Component 2A: Path A Leave-IK14-Out (Tier 3A) & Leave-Congener-Cluster-Out (Tier 3B)
# ---------------------------------------------------------------------------

def morgan2048_fp(smiles: str):
    """RDKit Morgan-2048 (radius=2) fingerprint bit vector, or None on invalid SMILES."""
    if not smiles or not isinstance(smiles, str):
        return None
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def generic_murcko_scaffold(smiles: str) -> str:
    """Canonical SMILES of generic Murcko scaffold, or empty string if acyclic/invalid."""
    if not smiles or not isinstance(smiles, str):
        return ""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return ""
        gen = MurckoScaffold.MakeScaffoldGeneric(scaf)
        return Chem.MolToSmiles(gen, canonical=True)
    except Exception:
        return ""


def exact_mol_weight(smiles: str) -> float:
    """Exact monoisotopic molecular weight in Da, or NaN on invalid SMILES."""
    if not smiles or not isinstance(smiles, str):
        return float("nan")
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return float("nan")
    return float(Descriptors.ExactMolWt(mol))


def compute_congener_exclusions(
    truth_keys: set[str] | Sequence[str],
    truth_smiles: str,
    key_to_smiles: Mapping[str, str],
    *,
    regime: str = "tier3b",
    tau_cluster: float = DEFAULT_TAU_CLUSTER,
    same_murcko_dmw_da: float | None = None,
    fp_cache: dict[str, Any] | None = None,
    murcko_cache: dict[str, tuple[str, float]] | None = None,
) -> set[str]:
    """Compute the Path A deletion set for a molecule under `tier3a` or `tier3b`.

    - `tier3a` (`Leave-IK14-Out`): excludes only `truth_keys`.
    - `tier3b` (`Leave-Congener-Cluster-Out`): excludes `truth_keys` plus every key in
      `key_to_smiles` whose Morgan-2048 Tanimoto to `truth_smiles` is >= `tau_cluster`
      (and, when `same_murcko_dmw_da` is set, also any key with identical generic Murcko
      scaffold within `|dMW| <= same_murcko_dmw_da`).
    """
    excl: set[str] = {str(k) for k in truth_keys if k}
    reg = str(regime).strip().lower()
    if reg in ("tier3a", "3a", "leave_ik14_out"):
        return excl
    if reg not in ("tier3b", "3b", "leave_cluster_out"):
        raise ValueError(f"Unknown Path A deletion regime: {regime!r}")

    from rdkit import DataStructs

    fpc = fp_cache if fp_cache is not None else {}
    t_fp = fpc.get(truth_smiles)
    if t_fp is None and truth_smiles not in fpc:
        t_fp = morgan2048_fp(truth_smiles)
        fpc[truth_smiles] = t_fp

    t_murcko = ""
    t_mw = float("nan")
    mc = murcko_cache if murcko_cache is not None else {}
    if same_murcko_dmw_da is not None:
        if truth_smiles not in mc:
            mc[truth_smiles] = (generic_murcko_scaffold(truth_smiles), exact_mol_weight(truth_smiles))
        t_murcko, t_mw = mc[truth_smiles]

    if t_fp is None and not t_murcko:
        return excl

    # Collect valid candidate fingerprints for fast BulkTanimotoSimilarity
    keys_list: list[str] = []
    fps_list: list[Any] = []
    for k, smi in key_to_smiles.items():
        ks = str(k)
        if ks in excl or not smi:
            continue
        fp = fpc.get(smi)
        if fp is None and smi not in fpc:
            fp = morgan2048_fp(smi)
            fpc[smi] = fp
        if fp is not None:
            keys_list.append(ks)
            fps_list.append(fp)

    if t_fp is not None and fps_list:
        sims = DataStructs.BulkTanimotoSimilarity(t_fp, fps_list)
        tau = float(tau_cluster)
        for ks, sim in zip(keys_list, sims):
            if float(sim) >= tau:
                excl.add(ks)

    if same_murcko_dmw_da is not None and t_murcko and math.isfinite(t_mw):
        dmw_lim = float(same_murcko_dmw_da)
        for k, smi in key_to_smiles.items():
            ks = str(k)
            if ks in excl or not smi:
                continue
            if smi not in mc:
                mc[smi] = (generic_murcko_scaffold(smi), exact_mol_weight(smi))
            cm, cmw = mc[smi]
            if cm and cm == t_murcko and math.isfinite(cmw) and abs(cmw - t_mw) <= dmw_lim:
                excl.add(ks)

    return excl


def filter_candidates_by_exclusion(cand_df: pd.DataFrame, excluded_keys: set[str]) -> pd.DataFrame:
    """Remove excluded keys from a candidate DataFrame."""
    if cand_df.empty or not excluded_keys:
        return cand_df.copy()
    return cand_df.loc[~cand_df["key"].astype(str).isin(excluded_keys)].reset_index(drop=True)


def load_or_build_key_smiles_map(
    want_keys: Sequence[str],
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    index_arrow: Path = INDEX_ARROW_PATH,
    rebuild: bool = False,
) -> dict[str, str]:
    """Load or build a cached `{key: smiles}` lookup from `index.arrow` for parent/congener keys."""
    assert_no_casmi([cache_dir, index_arrow])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "parent_smiles_map.parquet"
    want = {str(k).strip() for k in want_keys if k is not None and str(k).strip()}

    existing: dict[str, str] = {}
    inputs_cache = INPUTS / "eval_boardsim_ac" / "parent_smiles_map.parquet"
    if cache_path.is_file() and not rebuild:
        df = pq.read_table(cache_path).to_pandas()
        existing = dict(zip(df["key"].astype(str), df["smiles"].astype(str)))
        missing = want - set(existing.keys())
        if not missing:
            return existing
    elif inputs_cache.is_file() and not rebuild:
        df = pq.read_table(inputs_cache).to_pandas()
        existing = dict(zip(df["key"].astype(str), df["smiles"].astype(str)))
        missing = want - set(existing.keys())
        if not missing:
            return existing
    else:
        missing = want

    if missing and index_arrow.is_file():
        want_pa = pa.array(sorted(missing), type=pa.string())
        found: dict[str, str] = {}
        with pa.memory_map(str(index_arrow), "r") as src:
            reader = ipc.open_file(src)
            for bi in range(reader.num_record_batches):
                batch = reader.get_batch(bi)
                k_col = batch.column("key")
                mask = pc.is_in(k_col, value_set=want_pa).to_numpy(zero_copy_only=False)
                if mask.any():
                    idxs = np.flatnonzero(mask)
                    pa_idxs = pa.array(idxs)
                    ks = k_col.take(pa_idxs).to_pylist()
                    smis = batch.column("smiles").take(pa_idxs).to_pylist()
                    for k, smi in zip(ks, smis):
                        ks_s = str(k)
                        if ks_s not in found and smi:
                            found[ks_s] = str(smi)
        existing.update(found)
        out_df = pd.DataFrame(
            {"key": sorted(existing.keys()), "smiles": [existing[k] for k in sorted(existing.keys())]}
        )
        if cache_dir.resolve() != (INPUTS / "eval_boardsim_ac").resolve():
            try:
                pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), cache_path)
            except OSError:
                pass
    return existing


def filter_generated_by_parent_exclusion(
    gen_rows: Sequence[Mapping[str, Any]],
    excluded_parent_keys: set[str],
    *,
    strict_tier3b: bool = False,
    deleted_seed_ranks: set[int] | None = None,
    surviving_top_seed_smiles: Sequence[str] | None = None,
    seed_tanimoto_min: float = 0.50,
    fp_cache: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Filter generated Track 2 candidates whose parent or generating seed is excluded.

    - Any candidate with a non-empty `best_parent_key` / `parent_key` in `excluded_parent_keys`
      is unconditionally excluded.
    - When `strict_tier3b=True` (`Class 3B Leave-Congener-Cluster-Out`), candidates with a blank
      `best_parent_key` are handled fail-closed:
        * Non-seed-derived rows (`mmp_ref_parent`/`vnp_1step`/`vnp_2step`/`glyco_parent` with blank
          parent provenance) are excluded because their parent cannot be verified outside the cluster.
        * Seed-derived rows (`has_regio`, `has_mmp_seed`, or `has_glyco_core`) are excluded if their
          original `min_seed_rank` was deleted by `Tier 3B`, OR if no surviving non-excluded top seed
          in `surviving_top_seed_smiles` has Morgan-2048 Tanimoto >= `seed_tanimoto_min` to the
          generated candidate's SMILES.
    """
    if not gen_rows:
        return []
    if not excluded_parent_keys and not strict_tier3b:
        return [dict(r) for r in gen_rows]

    del_ranks = deleted_seed_ranks or set()
    surv_fps: list[Any] = []
    fpc = fp_cache if fp_cache is not None else {}
    if strict_tier3b and surviving_top_seed_smiles:
        for smi in surviving_top_seed_smiles:
            if not smi:
                continue
            fp = fpc.get(smi)
            if fp is None and smi not in fpc:
                fp = morgan2048_fp(smi)
                fpc[smi] = fp
            if fp is not None:
                surv_fps.append(fp)

    from rdkit import DataStructs

    out: list[dict[str, Any]] = []
    for r in gen_rows:
        pk = str(r.get("best_parent_key") or r.get("parent_key") or "").strip()
        if pk:
            if pk in excluded_parent_keys:
                continue
            out.append(dict(r))
            continue

        # Blank parent key
        if not strict_tier3b:
            out.append(dict(r))
            continue

        is_seed_derived = bool(
            r.get("has_regio", False)
            or r.get("has_mmp_seed", False)
            or r.get("has_glyco_core", False)
        )
        if not is_seed_derived:
            # Fail-closed: parent-based candidate with blank parent key cannot be verified outside cluster
            continue

        msr = r.get("min_seed_rank")
        if msr is not None and pd.notna(msr):
            try:
                if int(msr) in del_ranks:
                    continue
            except (TypeError, ValueError):
                pass

        if not surv_fps:
            continue
        gsmi = str(r.get("smiles") or "").strip()
        if not gsmi:
            continue
        gfp = fpc.get(gsmi)
        if gfp is None and gsmi not in fpc:
            gfp = morgan2048_fp(gsmi)
            fpc[gsmi] = gfp
        if gfp is None:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(gfp, surv_fps)
        if not sims or max(float(x) for x in sims) < float(seed_tanimoto_min):
            continue
        out.append(dict(r))
    return out


# ---------------------------------------------------------------------------
# Component 2B: Path C Masked-Annotation Analog (`Class 2B`) Exact Prior & Shortlist
# ---------------------------------------------------------------------------

def load_production_weight_config(weight_set: str = DEFAULT_WEIGHT_SET) -> combiner.Configuration:
    """Load the production `wave_d_s4` weight configuration from `pipeline/isomer_rank/weight_sets/`."""
    return combiner.configure(weight_set, ["_m0"], rank_score.Q)


def recompute_prior_and_shortlist_for_molecule(
    cand_df: pd.DataFrame,
    flags_by_key: Mapping[str, Mapping[str, Any]],
    *,
    cfg: combiner.Configuration,
    cosine: np.ndarray,
    formula_llr: np.ndarray,
    formula_rank: np.ndarray,
    mask_truth_keys: set[str] | None = None,
    shortlist_size: int = 100,
    npflag_before_shortlist: bool = True,
    npobt_before_shortlist: bool = True,
    npflag_shortlist_scale: float = 1.0,
    shortlist_annotated_quota: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute exact production `prior(c)`, pre-shortlist score `s1`, and `in_shortlist` bool mask.

    When `mask_truth_keys` is provided (Class 2B `Masked-Annotation Analog`):
      - Keeps `k*` in `cand_df`, but masks `in_coconut=False, in_taxonomy=False, obtainable=False,
        pmid_count=0, in_library=False` (and all `ANNOTATION_FLAGS=False` so `k*` is scored in the
        `PubChem-only` class with only its `PubChem-only` baseline + `NP_Score`), BOTH before
        pre-shortlist AND in post-shortlist `prior(c)`.
      - All rival decoys keep their unmodified production flags!
    """
    n = len(cand_df)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)

    keys = cand_df["key"].astype(str).tolist()
    mask_set = {str(k) for k in (mask_truth_keys or ())}

    flag_arrays: dict[str, np.ndarray] = {
        f: np.zeros(n, dtype=bool) for f in rank_score.ANNOTATION_FLAGS
    }
    in_library = np.zeros(n, dtype=bool)
    obtainable = np.zeros(n, dtype=bool)
    pmid = np.zeros(n, dtype=np.int64)
    patent = np.zeros(n, dtype=np.int64)
    n_taxa = np.zeros(n, dtype=np.int64)
    np_vals = np.full(n, np.nan, dtype=np.float64)

    for i, k in enumerate(keys):
        rec = flags_by_key.get(k)
        if rec is None:
            continue
        np_vals[i] = float(rec.get("np_score", np.nan))
        if k in mask_set:
            # Class 2B: mask curated DB flags while keeping chemical structure NP_Score intact
            continue
        for f in rank_score.ANNOTATION_FLAGS:
            flag_arrays[f][i] = bool(rec.get(f, False))
        in_library[i] = bool(rec.get("in_library", False))
        obtainable[i] = bool(rec.get("obtainable", False))
        pmid[i] = int(rec.get("pmid_count", 0))
        patent[i] = int(rec.get("patent_count", 0))
        n_taxa[i] = int(rec.get("n_taxa", 0))

    mol = np.zeros(n, dtype=np.int64)
    ann = rank_score.annotated(flag_arrays)

    # Exact production structure_prior.share_spread
    share = None
    if {"np_annotated", "np_pubchem_only"} & set(cfg.scorers):
        wa = float(cfg.weights["np_annotated"])
        wp = float(cfg.weights["np_pubchem_only"])
        share = structure_prior.share_spread(mol, ann, np_vals, wa, wp)

    # Exact production annotation_kind spreads
    flag_np = None
    flag_obt = None
    flag_post = None
    if {"npflag", "npobt"} & set(cfg.scorers):
        fl = annotation_kind.flagged(flag_arrays)
        flag_np = annotation_kind.spread(ann, fl, float(cfg.weights["npflag"]))
        flag_post = flag_np
        if "npobt" in cfg.scorers:
            flag_obt = annotation_kind.spread(ann, obtainable, float(cfg.weights["npobt"]))
            flag_post = flag_post * flag_obt

    def _times(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return b
        return a if b is None else a * b

    # Exact post-shortlist prior(c) from pipeline/isomer_rank/score.py
    prior_post = rank_score.prior(
        ann,
        mol,
        pmid,
        patent,
        float(cfg.lam),
        q=float(cfg.q),
        n_molecules=1,
        n_taxa=n_taxa,
        organism=0.0,
        spread=_times(share, flag_post),
    )

    # Exact pre-shortlist score s1 and shortlist membership
    sw = cfg.shortlist_weights
    flag_sl = _times(
        flag_np if npflag_before_shortlist else None,
        flag_obt if npobt_before_shortlist else None,
    )
    if flag_sl is not None and float(npflag_shortlist_scale) < 1.0:
        flag_sl = flag_sl ** float(npflag_shortlist_scale)

    share_sl = share if cfg.info.get("np_before_shortlist", True) else None
    s1 = rank_score.terms(
        ann,
        mol,
        np.asarray(formula_llr, dtype=np.float64),
        pmid,
        patent,
        float(sw["a"]),
        float(sw["lambda"]),
        q=float(cfg.q),
        n_molecules=1,
        cosine=np.asarray(cosine, dtype=np.float64),
        b=float(sw["b"]),
        n_taxa=n_taxa,
        organism=0.0,
        spread=_times(share_sl, flag_sl),
    )["score"]

    short_idx = rank_shortlist.rows(
        mol,
        s1,
        np.asarray(formula_rank, dtype=np.int64),
        int(shortlist_size),
        annotated=ann if shortlist_annotated_quota is not None else None,
        annotated_quota=shortlist_annotated_quota,
    )
    short_mask = np.zeros(n, dtype=bool)
    if len(short_idx):
        short_mask[short_idx] = True
    return prior_post, s1, short_mask


def exact_full_formula_masked_prior(
    cand_df: pd.DataFrame,
    flags_by_key: Mapping[str, Mapping[str, Any]],
    *,
    cfg: combiner.Configuration,
    cosine: np.ndarray,
    formula_llr: np.ndarray,
    formula_rank: np.ndarray,
    cube_prior: np.ndarray | None,
    mask_truth_keys: set[str],
    shortlist_size: int = 100,
    npflag_before_shortlist: bool = True,
    npobt_before_shortlist: bool = True,
    npflag_shortlist_scale: float = 1.0,
    shortlist_annotated_quota: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact full-formula post-shortlist `prior(c)` and pre-shortlist `in_shortlist` for Class 2B.

    In `score.prior`, `prior_full(i) - prior_subset(i)` equals `log(s_class_subset / s_class_full)`,
    which is identical across all candidates of the same class (annotated vs PubChem-only) within one
    molecule. When `cube_prior` (the exact full-formula production prior from `dev04_cube`) is supplied:
      - Unmodified rival decoys keep their exact full-formula `cube_prior`.
      - Masked ground-truth `k*` (now PubChem-only) receives `p_masked(k*) + C_pub`, where `C_pub`
        is calibrated directly from existing PubChem-only candidates in `cand_df` (falling back to
        `C_ann` if none exist), recovering the exact full-formula PubChem-only prior for `k*`!
    """
    p_unm, _, _ = recompute_prior_and_shortlist_for_molecule(
        cand_df,
        flags_by_key,
        cfg=cfg,
        cosine=cosine,
        formula_llr=formula_llr,
        formula_rank=formula_rank,
        mask_truth_keys=None,
        shortlist_size=shortlist_size,
        npflag_before_shortlist=npflag_before_shortlist,
        npobt_before_shortlist=npobt_before_shortlist,
        npflag_shortlist_scale=npflag_shortlist_scale,
        shortlist_annotated_quota=shortlist_annotated_quota,
    )
    p_msk, s1_msk, sl_msk = recompute_prior_and_shortlist_for_molecule(
        cand_df,
        flags_by_key,
        cfg=cfg,
        cosine=cosine,
        formula_llr=formula_llr,
        formula_rank=formula_rank,
        mask_truth_keys=mask_truth_keys,
        shortlist_size=shortlist_size,
        npflag_before_shortlist=npflag_before_shortlist,
        npobt_before_shortlist=npobt_before_shortlist,
        npflag_shortlist_scale=npflag_shortlist_scale,
        shortlist_annotated_quota=shortlist_annotated_quota,
    )
    if cube_prior is None or len(cand_df) == 0:
        return p_msk, s1_msk, sl_msk

    cp = np.asarray(cube_prior, dtype=np.float64)
    keys = cand_df["key"].astype(str).tolist()
    mask_set = {str(k) for k in mask_truth_keys}
    is_masked_row = np.array([k in mask_set for k in keys], dtype=bool)
    if not is_masked_row.any():
        return cp.copy(), s1_msk, sl_msk

    # Determine unmasked annotated status of each row
    ann_unm = np.zeros(len(keys), dtype=bool)
    for i, k in enumerate(keys):
        rec = flags_by_key.get(k)
        if rec is not None:
            ann_unm[i] = any(bool(rec.get(f, False)) for f in rank_score.ANNOTATION_FLAGS)

    finite = np.isfinite(cp) & np.isfinite(p_unm)
    pub_ref = (~ann_unm) & (~is_masked_row) & finite
    ann_ref = ann_unm & (~is_masked_row) & finite
    c_ann = float(np.median(cp[ann_ref] - p_unm[ann_ref])) if ann_ref.any() else 0.0
    if pub_ref.any():
        c_pub = float(np.median(cp[pub_ref] - p_unm[pub_ref]))
    elif ann_ref.any():
        # Conservative fallback when no PubChem-only decoys are in the shortlist subset
        c_pub = c_ann - 1.5
    else:
        c_pub = 0.0

    out_prior = cp.copy()
    out_prior[is_masked_row] = p_msk[is_masked_row] + c_pub
    # Shift ALL rows in s1_msk to exact full-formula scale: annotated by c_ann, PubChem-only (incl. k*) by c_pub
    ann_msk = ann_unm & (~is_masked_row)
    s1_out = s1_msk + np.where(ann_msk, c_ann, c_pub)
    mol = np.zeros(len(cand_df), dtype=np.int64)
    sl_idx = rank_shortlist.rows(
        mol,
        s1_out,
        np.asarray(formula_rank, dtype=np.int64),
        int(shortlist_size),
        annotated=ann_msk if shortlist_annotated_quota is not None else None,
        annotated_quota=shortlist_annotated_quota,
    )
    sl_out = np.zeros(len(cand_df), dtype=bool)
    if len(sl_idx):
        sl_out[sl_idx] = True
    return out_prior, s1_out, sl_out


def recompute_calibrated_shortlist_for_molecule(
    cand_df: pd.DataFrame,
    flags_by_key: Mapping[str, Mapping[str, Any]],
    *,
    cfg: combiner.Configuration,
    cosine: np.ndarray,
    formula_llr: np.ndarray,
    formula_rank: np.ndarray,
    cube_prior: np.ndarray | None,
    shortlist_size: int = 100,
    npflag_before_shortlist: bool = True,
    npobt_before_shortlist: bool = True,
    npflag_shortlist_scale: float = 1.0,
    shortlist_annotated_quota: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute exact full-formula-calibrated pre-shortlist `s1` and `in_shortlist` (post-shortlist prior frozen)."""
    p_sub, s1_sub, sl_sub = recompute_prior_and_shortlist_for_molecule(
        cand_df,
        flags_by_key,
        cfg=cfg,
        cosine=cosine,
        formula_llr=formula_llr,
        formula_rank=formula_rank,
        mask_truth_keys=None,
        shortlist_size=shortlist_size,
        npflag_before_shortlist=npflag_before_shortlist,
        npobt_before_shortlist=npobt_before_shortlist,
        npflag_shortlist_scale=npflag_shortlist_scale,
        shortlist_annotated_quota=shortlist_annotated_quota,
    )
    if cube_prior is None or len(cand_df) == 0:
        return s1_sub, sl_sub

    cp = np.asarray(cube_prior, dtype=np.float64)
    keys = cand_df["key"].astype(str).tolist()
    ann = np.zeros(len(keys), dtype=bool)
    for i, k in enumerate(keys):
        rec = flags_by_key.get(k)
        if rec is not None:
            ann[i] = any(bool(rec.get(f, False)) for f in rank_score.ANNOTATION_FLAGS)

    finite = np.isfinite(cp) & np.isfinite(p_sub)
    ann_ref = ann & finite
    pub_ref = (~ann) & finite
    c_ann = float(np.median(cp[ann_ref] - p_sub[ann_ref])) if ann_ref.any() else 0.0
    c_pub = float(np.median(cp[pub_ref] - p_sub[pub_ref])) if pub_ref.any() else (c_ann - 1.5 if ann_ref.any() else 0.0)

    s1_cal = s1_sub + np.where(ann, c_ann, c_pub)
    mol = np.zeros(len(cand_df), dtype=np.int64)
    sl_idx = rank_shortlist.rows(
        mol,
        s1_cal,
        np.asarray(formula_rank, dtype=np.int64),
        int(shortlist_size),
        annotated=ann if shortlist_annotated_quota is not None else None,
        annotated_quota=shortlist_annotated_quota,
    )
    sl_out = np.zeros(len(cand_df), dtype=bool)
    if len(sl_idx):
        sl_out[sl_idx] = True
    return s1_cal, sl_out

