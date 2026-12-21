"""Deliverable 1: Build the deterministic stratified 100-query hard Class 3B cohort (`queries_100.parquet`).

Stratification (fixed seed, strictly `is_dev04 == True`, folds 0-4, 0 CASMI, 0 sealed_1_3, 0 protected keys):
  - Stratum A (n = 40): boardsim dev_2_3 with T < 0.45 (prioritizing unsolved misses from Z8 miss_table)
  - Stratum B (n = 30): boardsim dev_2_3 with 0.45 <= T < 0.60
  - Stratum C (n = 15): boardsim dev_2_3 with 0.60 <= T < 0.72
  - Stratum D (n = 15): Enveda natural products Class 3B (T < 0.72, prioritizing unsolved misses + hard T < 0.65,
                        preserving dev04 positive/negative ion mode coverage)

Usage:
    nice -n 10 .venv/bin/python -I pipeline/haystack_recog/cohort.py
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.haystack_recog import common as C  # noqa: E402

ALLOWED_DATASETS = frozenset({"gnps_timstof_stress", "enveda_natural_products", "timsbench_plant_standards"})
STRATUM_TARGETS = {
    "A_t_lt_0.45": 40,
    "B_0.45_0.60": 30,
    "C_0.60_0.72": 15,
    "D_enveda": 15,
}


def _select_prioritized(
    df: pd.DataFrame,
    n_target: int,
    rng: np.random.Generator,
    priority_cols: list[str],
    neg_target: int | None = None,
) -> pd.DataFrame:
    """Deterministically select `n_target` rows, prioritizing specified boolean flags (True first)
    and optionally matching a target count of `has_neg == True` rows."""
    if len(df) < n_target:
        raise ValueError(f"Requested {n_target} rows but only {len(df)} available")
    work = df.copy()
    work["_rand"] = rng.random(len(work))
    sort_cols = priority_cols + ["max_pool_t_tier3b", "_rand"]
    ascending = [False] * len(priority_cols) + [True, True]
    work = work.sort_values(sort_cols, ascending=ascending, kind="mergesort")

    if neg_target is not None:
        neg_df = work[work["has_neg"].astype(bool)]
        pos_only_df = work[~work["has_neg"].astype(bool)]
        n_neg = min(neg_target, len(neg_df))
        n_pos = n_target - n_neg
        chosen = pd.concat([neg_df.head(n_neg), pos_only_df.head(n_pos)], ignore_index=True)
    else:
        chosen = work.head(n_target).copy()
    return chosen.drop(columns=["_rand"])


def build_cohort(seed: int = C.DEFAULT_SEED, out_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    out_path = out_path or (C.WORK / "queries_100.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load read-only peer sources
    et = pd.read_parquet(C.EVAL_TRUTH)
    eq = pd.read_parquet(C.EVAL_PACK_QUERIES)
    mt = pd.read_parquet(C.Z8_MISS_TABLE, columns=["query_id", "primary_wall", "gen_max_t", "n_heavy"])
    bq = pd.read_parquet(
        C.PLACER_QUERIES,
        columns=["dataset", "molecule_id", "condition", "has_pos", "has_neg", "adduct", "n_spectra", "anchor_sealed", "truth_in_known"],
    )
    bq3b = bq[bq["condition"] == C.CONDITION].drop_duplicates(["dataset", "molecule_id"])
    dev04 = pd.read_parquet(
        C.DEV04_MOLECULES_PATH,
        columns=["dataset", "molecule_id", "fold", "is_dev04", "neutral_mass", "has_pos", "has_neg", "polarity"],
    ).drop_duplicates(["dataset", "molecule_id"])

    m = et.merge(eq, on=["query_id", "dataset", "molecule_id"], how="inner")
    m = m.merge(
        dev04[["dataset", "molecule_id", "is_dev04", "neutral_mass", "has_pos", "has_neg", "polarity"]],
        on=["dataset", "molecule_id"],
        how="left",
    )
    m = m.merge(
        bq3b[["dataset", "molecule_id", "adduct", "n_spectra", "anchor_sealed", "truth_in_known"]],
        on=["dataset", "molecule_id"],
        how="left",
    )
    m = m.merge(mt, on="query_id", how="left")
    m["in_z8_miss"] = m["primary_wall"].notna()

    # Strict data locks
    assert set(m["dataset"]).issubset(ALLOWED_DATASETS), f"Unexpected datasets: {set(m['dataset']) - ALLOWED_DATASETS}"
    m = m[m["is_dev04"].fillna(False).astype(bool)].copy()
    m["fold"] = pd.to_numeric(m["fold"], errors="coerce")
    m = m[m["fold"].isin([0, 1, 2, 3, 4])].copy()
    m["fold"] = m["fold"].astype(int)
    m = m[~m["anchor_sealed"].fillna(False).astype(bool)].copy()
    m = m[m["max_pool_t_tier3b"] < C.TAU].copy()

    # Canonicalize truth_smiles identically to decoys and verify exact formula & competition_key
    m["truth_smiles_canon"] = [C.canonical_nostereo_smiles(s) for s in m["truth_smiles"]]
    m = m[m["truth_smiles_canon"].notna()].copy()
    m["truth_formula_rdkit"] = [C.mol_formula(s) for s in m["truth_smiles_canon"]]
    m = m[m["truth_formula_rdkit"] == m["truth_formula"]].copy()
    m["truth_key"] = C.batch_competition_keys(m["truth_smiles_canon"].tolist(), n_threads=C.MAX_CPU_WORKERS)
    m = m[m["truth_key"].notna()].copy()
    m["formula_key"] = [C.formula_key_of(f) for f in m["truth_formula"]]

    # Exclude protected held-out keys via identity.load_protected()
    prot_keys = C.load_protected_keys()
    m = m[~m["truth_key"].isin(prot_keys)].copy()

    # Verify exact molecular weight matches neutral_mass within 0.05 Da (when neutral_mass available)
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    exact_masses = []
    for s in m["truth_smiles_canon"]:
        mol = Chem.MolFromSmiles(s)
        exact_masses.append(float(Descriptors.ExactMolWt(mol)))
    m["exact_mass"] = exact_masses
    mass_ok = m["neutral_mass"].isna() | ((m["exact_mass"] - m["neutral_mass"]).abs() <= 0.05)
    m = m[mass_ok].copy()

    m["has_neg"] = m["has_neg"].fillna(False).astype(bool)
    m["has_pos"] = m["has_pos"].fillna(True).astype(bool)

    # Strata selection
    boardsim = m[(m["dataset"] == "gnps_timstof_stress") & m["in_dev_2_3"].astype(bool)]
    enveda = m[m["dataset"] == "enveda_natural_products"].copy()
    enveda["is_hard_enveda"] = enveda["max_pool_t_tier3b"] < 0.65

    # Match Enveda dev04 has_neg rate (~37.5% -> 6 of 15)
    enveda_neg_rate = float(enveda["has_neg"].mean()) if len(enveda) else 0.0
    enveda_neg_target = int(round(STRATUM_TARGETS["D_enveda"] * enveda_neg_rate))

    s_a = _select_prioritized(
        boardsim[boardsim["max_pool_t_tier3b"] < 0.45],
        STRATUM_TARGETS["A_t_lt_0.45"],
        rng,
        priority_cols=["in_z8_miss"],
    ).assign(stratum="A_t_lt_0.45")

    s_b = _select_prioritized(
        boardsim[(boardsim["max_pool_t_tier3b"] >= 0.45) & (boardsim["max_pool_t_tier3b"] < 0.60)],
        STRATUM_TARGETS["B_0.45_0.60"],
        rng,
        priority_cols=["in_z8_miss"],
    ).assign(stratum="B_0.45_0.60")

    s_c = _select_prioritized(
        boardsim[(boardsim["max_pool_t_tier3b"] >= 0.60) & (boardsim["max_pool_t_tier3b"] < C.TAU)],
        STRATUM_TARGETS["C_0.60_0.72"],
        rng,
        priority_cols=["in_z8_miss"],
    ).assign(stratum="C_0.60_0.72")

    s_d = _select_prioritized(
        enveda,
        STRATUM_TARGETS["D_enveda"],
        rng,
        priority_cols=["in_z8_miss", "is_hard_enveda"],
        neg_target=enveda_neg_target,
    ).assign(stratum="D_enveda")

    cohort = pd.concat([s_a, s_b, s_c, s_d], ignore_index=True)
    cohort = cohort.sort_values(["stratum", "query_id"]).reset_index(drop=True)
    assert len(cohort) == 100, f"Expected 100 queries, got {len(cohort)}"
    assert cohort["query_id"].nunique() == 100
    assert cohort["truth_key"].isin(prot_keys).sum() == 0

    # Training-exposure metadata flags (so every score table can report strictly unexposed subsets)
    rs = pq.read_table(C.REF_STRUCTS_PATH, columns=["key", "ik14"]).to_pandas()
    ref_keys = set(rs["key"].astype(str)) | set(rs["ik14"].dropna().astype(str))
    db_keys = C.load_index_db_keys(cohort["formula_key"].unique())

    cohort["truth_in_ref_structs"] = cohort["truth_key"].isin(ref_keys)
    cohort["truth_in_index_db"] = cohort["truth_key"].isin(db_keys)
    cohort["truth_in_known_3b"] = cohort["truth_in_known"].fillna(False).astype(bool)
    # In this repository's 5-fold dev04 CV, GLACIER v2 / FLARE v2 / W13-C1 / F7-AnaCross are trained
    # excluding the molecule's Class 3B congener cluster (and for F7-AnaCross, excluding all T >= 0.72
    # reference relatives at inference). We explicitly flag `truth_in_ref_structs` and `fold` so downstream
    # analysis can slice both full cohort and strictly `~truth_in_ref_structs` molecules.
    cohort["strictly_unexposed_ref"] = ~cohort["truth_in_ref_structs"]

    keep_cols = [
        "query_id",
        "dataset",
        "molecule_id",
        "stratum",
        "fold",
        "cluster_id",
        "in_dev_2_3",
        "is_dev04",
        "has_pos",
        "has_neg",
        "polarity",
        "adduct",
        "n_spectra",
        "truth_formula",
        "formula_key",
        "exact_mass",
        "neutral_mass",
        "truth_smiles",
        "truth_smiles_canon",
        "truth_key",
        "max_pool_t_tier3b",
        "in_z8_miss",
        "primary_wall",
        "truth_in_ref_structs",
        "truth_in_index_db",
        "truth_in_known_3b",
        "strictly_unexposed_ref",
    ]
    cohort = cohort[keep_cols]
    cohort.to_parquet(out_path, index=False)

    summary = {
        "seed": seed,
        "n_queries": int(len(cohort)),
        "strata": cohort["stratum"].value_counts().to_dict(),
        "datasets": cohort["dataset"].value_counts().to_dict(),
        "folds": {str(k): int(v) for k, v in cohort["fold"].value_counts().sort_index().items()},
        "has_pos": int(cohort["has_pos"].sum()),
        "has_neg": int(cohort["has_neg"].sum()),
        "enveda_has_neg": int(cohort.loc[cohort["stratum"] == "D_enveda", "has_neg"].sum()),
        "in_z8_miss_by_stratum": cohort.groupby("stratum")["in_z8_miss"].sum().astype(int).to_dict(),
        "strictly_unexposed_ref": int(cohort["strictly_unexposed_ref"].sum()),
        "truth_in_ref_structs": int(cohort["truth_in_ref_structs"].sum()),
        "protected_key_overlap": 0,
        "seconds": round(time.time() - t0, 2),
    }
    C.dump_json(C.RESULTS / "cohort_summary.json", summary)
    C.log(f"Built 100-query cohort: {summary['strata']} | has_neg={summary['has_neg']} | unexposed_ref={summary['strictly_unexposed_ref']}")
    return cohort, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=C.WORK / "queries_100.parquet")
    a = ap.parse_args(argv)
    build_cohort(seed=a.seed, out_path=a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
