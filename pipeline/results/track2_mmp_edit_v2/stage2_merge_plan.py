"""Phase 1, step 6: the Colab session for the `mmp_edit` v2 Stage-2 pairs of the four cases, and the check of its output.

`four_cases.py select` writes, per dev04 dataset, the union of the `(molecule_id, key)` pairs of the four cases
(Condition A and B, `noref` and `twins`; `k = 8` of the v2 rows that the installed Reach v2 `live` pool lacks)
in `build/track2_mmp_edit_v2/stage2_candidates_all/<DS>_union.parquet`, and the pairs that the installed
Stage-2 score table (`INPUTS/track2_reach_v2/score_cache/<DS>_stage2_scores.parquet`) does not hold yet in
`<DS>.parquet`. This script merges the four `<DS>.parquet` tables into one candidates table and one spectra
table for ONE Colab session (`mmp-v2-all`), or for two sessions of equal size when the table passes
`MAX_PAIRS_PER_SESSION` pairs, and splits the scores back by dataset afterwards.

Steps:

* `build`: merge the tables, check them, and write the zero-CU plan (`colab_batch_score.build_plan`, which
  never calls the `colab` CLI). Checks: molecule ids unique across datasets, pairs unique, candidates and
  spectra split back without loss, every candidate molecule has a spectrum, no pair to score is already in
  the installed score table, every pair of every case pool is either to be scored or already scored, and
  every row of the reviewed Condition B `noref` table (25,455 rows, SHA-256 `REVIEWED_CANDIDATES_SHA256`) is
  accounted for: to be scored, already scored, or no longer selected because Phase 2 subtracts the `live`
  pool instead of the benchmark v1 pool. Writes, in this checkout's
  `build/track2_mmp_edit_v2/stage2_merged_all/`, `candidates.parquet` (molecule_id, key, smiles),
  `spectra.parquet` and `molecule_dataset.parquet` (one `session_<i>/` folder per session when there are
  two), and here `stage2_colab_plan_all.json` and `stage2_merge_check.json` (with the compute-unit estimate,
  upload and VM set-up counted).
* `verify-split`: after the coordinator's Colab run, check each session's `scores.parquet` and
  `scores.record.json` against its candidates table, with the installed ingest's rules
  (`run_phase2_eval.run_ingest`: every dense score finite on every row, a GLACIER v2 or ICEBERG value on every
  row, TF32 off, the same profile, scorers and checkpoint SHA-256 values as the installed manifest); check that
  the sessions score every pair of the table exactly once, and that every pair of the four cases' union and of
  every case pool has a score in the installed table or in this run. Then write this run's scores by dataset in the harness's column names,
  `build/track2_mmp_edit_v2/stage2_scores/<DS>.parquet`, and the Phase 2 score cache,
  `build/track2_mmp_edit_v2/phase2_cache/<DS>_stage2_scores.parquet`: a copy of the installed rows plus this
  run's rows (`run_phase2_eval.STAGE2_COLS`). Writes `stage2_scores_verify.json` here. Exits 1 when a run
  failed or is partial.

Folds 0-4 only (the tables hold no other molecule); ZERO reads of CASMI 2022 transfer or CASMI 2017; no GPU.

Run: `.venv/bin/python -I pipeline/results/track2_mmp_edit_v2/stage2_merge_plan.py build`
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEV04 = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
MODES = ("noref", "twins")
RES_DIR = Path(__file__).resolve().parent

# The Colab session(s) (reviewed before any GPU is allocated)
SESSION = "mmp-v2-all"
PROFILE = "wave_d_s4_t1a"      # same scoring assets as `wave_d_s4`; matches the shipped Reach v2 baseline
GPU = "L4"
FALLBACK_GPU = "T4"            # no A100 fallback: it would raise the worst case to 11 CU
TIMEOUT_SECONDS = 3300         # colab_client's hard cap; the remote job alone (see `cu_estimate`)
MAX_CU_BUDGET = 2.2            # >= 3,300 s on L4 at 2.33 CU/h = 2.136 CU (the remote job only)
MAX_PAIRS_PER_SESSION = 60_000
CU_PER_HOUR = {"L4": 2.33, "T4": 1.2}

# Throughput and overhead assumptions of the compute-unit estimate (`cu_estimate`).
# Measured: `deep_reach_wide` scored 28,592 pairs per T4 session in about 23 billed minutes (0.46 CU) and its
# CASMI run 10,781 pairs on one T4 in 538 s, with the same five scorers: about 0.047 s per pair on T4.
T4_SECONDS_PER_PAIR = 0.047
REMOTE_FIXED_SECONDS = 60      # model loading inside the remote job
# Upload (2.55 GB of checkpoints and inputs, 24 MB chunks, 4 workers) and VM set-up (pip, directories,
# code bundle) are billed but not bounded by `--timeout-seconds`. Expected: 15 MB/s and 3 min of set-up.
# Worst case: 3 MB/s and 6 min of set-up and teardown. No upload speed of this account is on record.
UPLOAD_MB_PER_S_EXPECTED = 15.0
UPLOAD_MB_PER_S_WORST = 3.0
SETUP_SECONDS_EXPECTED = 180
SETUP_SECONDS_WORST = 360

# The reviewed Condition B `noref` table (pre-run PASS on f83ab4d7): every row must be accounted for.
REVIEWED_CANDIDATES_SHA256 = "1f4d6ca0c1713bad4e406d08328037011abfe3938f15945f5f2004403b85ab93"
REVIEWED_ROWS = 25_455

KEY_COLS = ("molecule_id", "key")
# The installed ingest's rules (`run_phase2_eval.run_ingest` at 6cf292aa), applied to this run: every row
# carries a finite value in each dense column, and a finite GLACIER v2 or ICEBERG value. The harness skips a
# pair with a non-finite combined score without a message, so a looser check would lose pairs silently.
DENSE_SCORE_COLS = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1_score", "flare_v2_score")
MIN_FINITE = 1.0
# GLACIER can leave unsimulable rows empty and ICEBERG fills Na/K rows only, but each row needs one of the two.
SPARSE_SCORE_COLS = ("glacier_v2_hybrid", "iceberg_hybrid")
MAX_FAILED_FRACTION = 0.001
# The provenance the installed ingest required of every shard (`check_shard_provenance`, `run_ingest`).
SCORERS_REQUIRED = frozenset({"ens4", "glacier_v2", "flare_v1", "flare_v2", "iceberg"})
# The harness's ingest renames (`run_phase2_eval.RENAME`), so the split files drop into its score cache.
# The harness's Stage-2 score columns (`run_phase2_eval.STAGE2_COLS`).
STAGE2_COLS = (
    "molecule_id", "key", "smiles",
    "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
    "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf",
)
HARNESS_RENAME = {
    "glacier_v2_hybrid": "glacier_v2",
    "flare_v1_score": "flare_v1",
    "flare_v2_score": "flare_v2",
    "iceberg_hybrid": "iceberg_bf",
}


# --------------------------------------------------------------------------- pure functions (unit-tested)

def merge_tables(tables: Mapping[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge per-dataset `(molecule_id, key, smiles)` tables into one, with a `molecule_id -> dataset` map.

    Raises `ValueError` when a molecule_id occurs in more than one dataset or a `(molecule_id, key)` pair
    occurs twice, because then the scores could not be split back without loss."""
    owner: dict[str, str] = {}
    parts: list[pd.DataFrame] = []
    for ds, df in tables.items():
        sub = df[["molecule_id", "key", "smiles"]].astype(str)
        if sub.duplicated(subset=list(KEY_COLS)).any():
            raise ValueError(f"{ds}: duplicate (molecule_id, key) pairs")
        for m in sub["molecule_id"].unique():
            if m in owner and owner[m] != ds:
                raise ValueError(f"molecule_id {m!r} occurs in {owner[m]} and {ds}")
            owner[m] = ds
        parts.append(sub)
    cand = pd.concat(parts, ignore_index=True).sort_values(list(KEY_COLS), kind="mergesort").reset_index(drop=True)
    mol_map = pd.DataFrame(sorted(owner.items()), columns=["molecule_id", "dataset"])
    return cand, mol_map


def split_by_dataset(df: pd.DataFrame, mol_map: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split a table keyed by molecule_id back into datasets. Raises `ValueError` on an unmapped molecule."""
    ds_of = dict(zip(mol_map["molecule_id"].astype(str), mol_map["dataset"].astype(str)))
    mids = df["molecule_id"].astype(str)
    unmapped = sorted(set(mids) - set(ds_of))
    if unmapped:
        raise ValueError(f"{len(unmapped)} molecule_id(s) not in the dataset map, e.g. {unmapped[:3]}")
    lab = mids.map(ds_of)
    return {ds: df[lab == ds].reset_index(drop=True) for ds in sorted(set(lab))}


def check_lossless(originals: Mapping[str, pd.DataFrame], splits: Mapping[str, pd.DataFrame]) -> list[str]:
    """Errors (empty = lossless) comparing per-dataset originals with the split-back tables on `(molecule_id, key, smiles)`."""
    errs: list[str] = []
    if set(originals) != set(splits):
        errs.append(f"datasets differ: {sorted(set(originals) ^ set(splits))}")
    for ds in sorted(set(originals) & set(splits)):
        a = originals[ds][["molecule_id", "key", "smiles"]].astype(str)
        b = splits[ds][["molecule_id", "key", "smiles"]].astype(str)
        if len(a) != len(b):
            errs.append(f"{ds}: {len(a)} rows in, {len(b)} rows back")
        sa = set(map(tuple, a.to_numpy().tolist()))
        sb = set(map(tuple, b.to_numpy().tolist()))
        if sa != sb:
            errs.append(f"{ds}: {len(sa - sb)} rows lost, {len(sb - sa)} rows added")
    return errs


def check_subset(old: pd.DataFrame, new: pd.DataFrame) -> dict[str, Any]:
    """Is every `(molecule_id, key, smiles)` row of `old` a row of `new`? Counts for the record."""
    a = old[["molecule_id", "key", "smiles"]].astype(str)
    b = new[["molecule_id", "key", "smiles"]].astype(str)
    rows_new = set(map(tuple, b.to_numpy().tolist()))
    pairs_new = set(zip(b["molecule_id"], b["key"]))
    rows_old = list(map(tuple, a.to_numpy().tolist()))
    found = sum(1 for r in rows_old if r in rows_new)
    pair_found = sum(1 for r in rows_old if (r[0], r[1]) in pairs_new)
    return {
        "old_rows": len(rows_old),
        "old_rows_unique": len(set(rows_old)),
        "found_with_same_smiles": found,
        "pairs_found": pair_found,
        "pairs_found_with_other_smiles": pair_found - found,
        "missing": len(rows_old) - pair_found,
        "is_exact_subset": found == len(rows_old) and len(set(rows_old)) == len(rows_old),
    }


def account_reviewed(old: pd.DataFrame, to_score: set[tuple[str, str]], installed: set[tuple[str, str]],
                     union: set[tuple[str, str]]) -> dict[str, Any]:
    """Where each reviewed `(molecule_id, key)` row went. `lost` (in the union, yet neither to be scored nor
    already scored) must be 0; `not_selected` rows left the union because the subtraction changed."""
    pairs = list(zip(old["molecule_id"].astype(str), old["key"].astype(str)))
    return {
        "rows": len(pairs),
        "to_score": sum(1 for q in pairs if q in to_score),
        "already_scored_installed": sum(1 for q in pairs if q in installed and q not in to_score),
        "not_selected": sum(1 for q in pairs if q not in union and q not in to_score and q not in installed),
        "lost": sum(1 for q in pairs if q in union and q not in to_score and q not in installed),
    }


def split_sessions(cand: pd.DataFrame, n: int) -> list[pd.DataFrame]:
    """Split the candidates into `n` sessions of near-equal size; all pairs of one molecule stay in one session.

    Greedy: molecules by pair count, largest first (ties by molecule id), each to the lightest session."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n == 1:
        return [cand.reset_index(drop=True)]
    cnt = cand.groupby("molecule_id").size().reset_index(name="n").sort_values(["n", "molecule_id"], ascending=[False, True], kind="mergesort")
    loads = [0] * n
    of: dict[str, int] = {}
    for mid, c in zip(cnt["molecule_id"], cnt["n"]):
        s = int(np.argmin(loads))
        of[str(mid)] = s
        loads[s] += int(c)
    lab = cand["molecule_id"].astype(str).map(of)
    return [cand[lab == s].sort_values(list(KEY_COLS), kind="mergesort").reset_index(drop=True) for s in range(n)]


def session_names(n: int) -> list[str]:
    return [SESSION] if n == 1 else [f"{SESSION}-{i}" for i in range(1, n + 1)]


def n_sessions_for(n_pairs: int) -> int:
    return 1 if n_pairs <= MAX_PAIRS_PER_SESSION else 2


def cu_estimate(n_pairs: int, upload_mb: float, timeout_seconds: int) -> dict[str, Any]:
    """Expected and worst-case compute units of one session, with upload and VM set-up counted.

    The remote job is bounded by `timeout_seconds` (and `--max-cu-budget` checks only that part). Upload and
    set-up are billed too but are not bounded by the runner, so their worst case is an assumption."""
    remote_t4 = REMOTE_FIXED_SECONDS + T4_SECONDS_PER_PAIR * n_pairs
    over_exp = SETUP_SECONDS_EXPECTED + upload_mb / UPLOAD_MB_PER_S_EXPECTED
    over_worst = SETUP_SECONDS_WORST + upload_mb / UPLOAD_MB_PER_S_WORST
    out: dict[str, Any] = {
        "n_pairs": int(n_pairs),
        "remote_seconds_expected_t4": round(remote_t4, 1),
        "remote_seconds_bound": int(timeout_seconds),
        "remote_expected_fits_timeout_on_t4": bool(remote_t4 <= timeout_seconds),
        "remote_t4_margin": round(timeout_seconds / remote_t4, 2),
        "overhead_seconds_expected": round(over_exp, 1),
        "overhead_seconds_worst": round(over_worst, 1),
        "by_gpu": {},
    }
    for g, rate in CU_PER_HOUR.items():
        # L4 is assumed no slower than T4, so the T4 time is an upper estimate of the L4 remote time.
        exp_s = over_exp + min(remote_t4, timeout_seconds)
        worst_s = over_worst + timeout_seconds
        out["by_gpu"][g] = {
            "expected_cu": round(exp_s * rate / 3600.0, 3),
            "worst_case_cu_remote_only": round(timeout_seconds * rate / 3600.0, 3),
            "worst_case_cu": round(worst_s * rate / 3600.0, 3),
        }
    return out


def check_pairs(scores: pd.DataFrame, cand: pd.DataFrame) -> list[str]:
    """Errors (empty = exact) comparing the scored `(molecule_id, key, smiles)` rows with a candidates table."""
    errs: list[str] = []
    s = scores[["molecule_id", "key", "smiles"]].astype(str)
    c = cand[["molecule_id", "key", "smiles"]].astype(str)
    if s.duplicated(subset=list(KEY_COLS)).any():
        errs.append(f"{int(s.duplicated(subset=list(KEY_COLS)).sum())} duplicate (molecule_id, key) rows in the scores")
    want = set(zip(c["molecule_id"], c["key"]))
    got = set(zip(s["molecule_id"], s["key"]))
    if want - got:
        errs.append(f"partial run: {len(want - got)} of {len(want)} pairs have no score row")
    if got - want:
        errs.append(f"{len(got - want)} score rows are not in the candidates table")
    joined = c.merge(s, on=list(KEY_COLS), how="inner", suffixes=("", "_s"))
    if (joined["smiles"] != joined["smiles_s"]).any():
        errs.append(f"{int((joined['smiles'] != joined['smiles_s']).sum())} rows have another SMILES than the candidates table")
    return errs


def check_provenance(record: Mapping[str, Any], ref_checkpoints: Mapping[str, Any] | None) -> list[str]:
    """Errors (empty = the installed scores' provenance): the profile, every scorer, TF32 off, and the checkpoints.

    `ref_checkpoints` is the installed manifest's `checkpoints` ({name: {"sha256": ...}}); when given, the run's
    checkpoints must carry exactly the same names and SHA-256 values."""
    errs: list[str] = []
    if record.get("profile") != PROFILE:
        errs.append(f"record profile {record.get('profile')!r} is not {PROFILE!r}")
    missing = sorted(SCORERS_REQUIRED - set(record.get("scorers") or ()))
    if missing:
        errs.append(f"record scorers lack {missing}")
    tf32 = (record.get("parity_config") or {}).get("tf32_disabled")
    if tf32 is not True:
        errs.append(f"record parity_config.tf32_disabled is {tf32!r}, not True")
    ck = record.get("checkpoints") or {}
    if not ck:
        errs.append("record lists no checkpoints")
    elif ref_checkpoints is not None:
        got = {str(k): (v or {}).get("sha256") for k, v in ck.items()}
        want = {str(k): (v or {}).get("sha256") for k, v in ref_checkpoints.items()}
        if set(got) != set(want):
            errs.append(f"record checkpoints {sorted(got)} differ from the installed manifest's {sorted(want)}")
        else:
            bad = sorted(k for k in want if got[k] != want[k])
            if bad:
                errs.append(f"checkpoint SHA-256 differs from the installed manifest for {bad}")
    return errs


def check_record(record: Mapping[str, Any] | None, n_rows: int, cand_sha256: str,
                 ref_checkpoints: Mapping[str, Any] | None = None) -> list[str]:
    """Errors (empty = consistent) of a `scores.record.json` against the candidates table it should have scored,
    and against the provenance of the installed scores (`check_provenance`)."""
    if record is None:
        return ["scores.record.json is missing"]
    errs: list[str] = check_provenance(record, ref_checkpoints)
    out = record.get("output") or {}
    if int(out.get("n_rows", -1)) != n_rows:
        errs.append(f"record n_rows {out.get('n_rows')} != {n_rows}")
    rec_sha = (record.get("inputs") or {}).get("candidates_sha256")
    if not rec_sha:
        errs.append("record has no candidates_sha256: the scored table cannot be identified")
    elif rec_sha != cand_sha256:
        errs.append("record candidates_sha256 differs from the merged candidates table")
    counts = record.get("counts") or {}
    if "n_failed" not in counts:
        errs.append("record has no counts.n_failed")
    else:
        n_failed = int(counts["n_failed"])
        if n_failed > MAX_FAILED_FRACTION * n_rows:
            errs.append(f"record counts.n_failed = {n_failed} (> {MAX_FAILED_FRACTION:.1%} of rows)")
    return errs


def dataset_stats(scores: pd.DataFrame, mol_map: pd.DataFrame) -> tuple[list[str], dict[str, Any]]:
    """Per-dataset finite fractions of the score columns; errors for a dense column below `MIN_FINITE` (every row)
    and for rows with neither a GLACIER v2 nor an ICEBERG value (the installed ingest's rules)."""
    errs: list[str] = []
    stats: dict[str, Any] = {}
    try:
        parts = split_by_dataset(scores, mol_map)
    except ValueError as e:
        return [str(e)], stats
    for ds, df in parts.items():
        st: dict[str, Any] = {"rows": int(len(df)), "molecules": int(df["molecule_id"].nunique())}
        for c in (*DENSE_SCORE_COLS, *SPARSE_SCORE_COLS):
            if c in df.columns:
                v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
                frac = float(np.isfinite(v).mean()) if len(v) else 0.0
                st[f"finite_{c}"] = round(frac, 5)
                if c in DENSE_SCORE_COLS and frac < MIN_FINITE:
                    n_bad = int((~np.isfinite(v)).sum())
                    errs.append(f"{ds}: {c} non-finite in {n_bad} of {len(v)} rows (every row must be finite)")
        if all(c in df.columns for c in SPARSE_SCORE_COLS):
            g = pd.to_numeric(df[SPARSE_SCORE_COLS[0]], errors="coerce").to_numpy(np.float64)
            i = pd.to_numeric(df[SPARSE_SCORE_COLS[1]], errors="coerce").to_numpy(np.float64)
            n_none = int((~(np.isfinite(g) | np.isfinite(i))).sum())
            st["rows_without_glacier_or_iceberg"] = n_none
            if n_none:
                errs.append(f"{ds}: {n_none} rows have neither glacier_v2_hybrid nor iceberg_hybrid")
        else:
            errs.append(f"{ds}: scores lack {[c for c in SPARSE_SCORE_COLS if c not in df.columns]}")
        stats[ds] = st
    return errs, stats


def verify_scores(scores: pd.DataFrame, cand: pd.DataFrame, mol_map: pd.DataFrame,
                  record: Mapping[str, Any] | None, cand_sha256: str,
                  ref_checkpoints: Mapping[str, Any] | None = None) -> tuple[list[str], dict[str, Any]]:
    """Errors (empty = complete run) and per-dataset statistics of a Colab `scores.parquet` against its candidates table."""
    missing_cols = [c for c in (*KEY_COLS, "smiles", *DENSE_SCORE_COLS, *SPARSE_SCORE_COLS) if c not in scores.columns]
    if missing_cols:
        return [f"scores.parquet lacks columns {missing_cols}"], {}
    errs = check_pairs(scores, cand) + check_record(record, len(cand), cand_sha256, ref_checkpoints)
    e2, stats = dataset_stats(scores, mol_map)
    return errs + e2, stats


def check_pools_scored(scored: set[tuple[str, str]], pools: Mapping[str, pd.DataFrame]) -> list[str]:
    """Errors (empty = all scored): every `(molecule_id, key)` of every case pool table must have a score row."""
    errs: list[str] = []
    for name, df in sorted(pools.items()):
        for cond in sorted(set(df["condition"].astype(str))):
            sub = df[df["condition"].astype(str) == cond]
            pairs = set(zip(sub["molecule_id"].astype(str), sub["key"].astype(str)))
            miss = pairs - scored
            if miss:
                errs.append(f"{name} condition {cond}: {len(miss)} of {len(pairs)} pairs have no score")
    return errs


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(p)


def _write_parquet(p: Path, df: pd.DataFrame | pa.Table) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tbl = df if isinstance(df, pa.Table) else pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(tbl, tmp, compression="zstd")
    tmp.replace(p)


# --------------------------------------------------------------------------- steps

def _paths() -> dict[str, Path]:
    from pipeline.paths import OUT
    base = OUT / "track2_mmp_edit_v2"
    merged = base / "stage2_merged_all"
    return {
        "tables": base / "stage2_candidates_all",
        "pools": base / "score_cache" / "pools",
        "installed": _installed_dir(),
        "phase2_cache": base / "phase2_cache",
        "reviewed_cand": base / "stage2_merged" / "candidates.parquet",
        "merged": merged,
        "cand": merged / "candidates.parquet",
        "map": merged / "molecule_dataset.parquet",
        "scores_out": base / "stage2_scores_all",
        "split": base / "stage2_scores",
    }


def _installed_dir() -> Path:
    from pipeline.paths import INPUTS
    return INPUTS / "track2_reach_v2" / "score_cache"


def _installed_checkpoints(installed: Path) -> dict[str, Any]:
    """The installed score manifest's checkpoints ({name: {"sha256", "bytes"}}): the run must use the same ones."""
    man = json.loads((installed / "score_cache_manifest.json").read_text(encoding="utf-8"))
    ck = man.get("checkpoints") or {}
    if not ck:
        raise ValueError(f"{installed / 'score_cache_manifest.json'} lists no checkpoints")
    return dict(ck)


def _installed_pairs(installed: Path, ds: str) -> pd.DataFrame:
    return pq.read_table(installed / f"{ds}_stage2_scores.parquet").to_pandas()


def _union_tables(tables_dir: Path) -> dict[str, pd.DataFrame]:
    return {ds: pq.read_table(tables_dir / f"{ds}_union.parquet", columns=["molecule_id", "key", "smiles"]).to_pandas().astype(str)
            for ds in DEV04}


def _pool_tables(pools_dir: Path) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for ds in DEV04:
        for mode in MODES:
            p = pools_dir / f"{ds}_{mode}_mmp_v2.parquet"
            out[p.name] = pq.read_table(p, columns=["molecule_id", "condition", "key"]).to_pandas()
    return out


def coordinator_command(cand: Path, spectra: Path, out: Path, session: str) -> str:
    return (
        f"cd {ROOT} && .venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode colab "
        f"--candidates {cand} --spectra {spectra} --out {out} --profile {PROFILE} "
        f"--session {session} --gpu {GPU} --fallback-gpu {FALLBACK_GPU} "
        f"--timeout-seconds {TIMEOUT_SECONDS} --max-cu-budget {MAX_CU_BUDGET}"
    )


def _spectra_for(mol_map: pd.DataFrame, errs: list[str]) -> tuple[pa.Table, dict[str, int]]:
    """Each dataset's `up_to_3_spectra` rows of its own molecules, with the lossless checks."""
    from pipeline.isomer_rank import colab_batch_score as CBS
    from pipeline.paths import INPUTS

    parts = []
    spec_rows: dict[str, int] = {}
    for ds in DEV04:
        mids = sorted(mol_map.loc[mol_map["dataset"] == ds, "molecule_id"])
        if not mids:
            continue
        sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        CBS.enforce_casmi_lock(dataset=ds, spectra_path=sp)
        t = pq.read_table(sp, filters=[("molecule_id", "in", mids)])
        spec_rows[ds] = t.num_rows
        have = set(t.column("molecule_id").to_pylist())
        if set(mids) - have:
            errs.append(f"{ds}: {len(set(mids) - have)} candidate molecules have no spectrum")
        parts.append(t)
    spec = pa.concat_tables(parts, promote_options="default")
    spec_ids = pd.Series(spec.column("molecule_id").to_pylist(), dtype=str)
    if set(spec_ids) != set(mol_map["molecule_id"]):
        errs.append("the spectra table's molecules differ from the candidates table's molecules")
    ds_of = dict(zip(mol_map["molecule_id"], mol_map["dataset"]))
    for ds, n in spec_rows.items():
        back = int(spec_ids.map(ds_of).eq(ds).sum())
        if back != n:
            errs.append(f"{ds}: {n} spectra rows in, {back} back")
    return spec, spec_rows


def run_build() -> int:
    from pipeline.isomer_rank import colab_batch_score as CBS

    p = _paths()
    tables: dict[str, pd.DataFrame] = {}
    for ds in DEV04:
        CBS.enforce_casmi_lock(dataset=ds)
        tables[ds] = pq.read_table(p["tables"] / f"{ds}.parquet").to_pandas()
    cand, mol_map = merge_tables(tables)

    # Lossless split-back of the candidates (the scores keep these key columns)
    errs = check_lossless(tables, split_by_dataset(cand, mol_map))

    # The four cases' unions and the installed score table: the table to score is the union minus the scored pairs.
    unions = _union_tables(p["tables"])
    installed: set[tuple[str, str]] = set()
    installed_by_ds: dict[str, Any] = {}
    union_all: set[tuple[str, str]] = set()
    to_score = set(zip(cand["molecule_id"], cand["key"]))
    for ds in DEV04:
        ip = p["installed"] / f"{ds}_stage2_scores.parquet"
        ipairs = set(zip(*[_installed_pairs(p["installed"], ds)[c].astype(str) for c in KEY_COLS]))
        installed |= ipairs
        upairs = set(zip(unions[ds]["molecule_id"], unions[ds]["key"]))
        union_all |= upairs
        tpairs = set(zip(tables[ds]["molecule_id"].astype(str), tables[ds]["key"].astype(str)))
        if tpairs & ipairs:
            errs.append(f"{ds}: {len(tpairs & ipairs)} pairs to score are already in the installed score table")
        if tpairs | (upairs & ipairs) != upairs:
            errs.append(f"{ds}: the table to score is not the union minus the installed pairs")
        installed_by_ds[ds] = {"union_pairs": len(upairs), "dropped_already_scored": len(upairs & ipairs),
                               "to_score": len(tpairs), "installed_table": str(ip), "installed_sha256": sha256_file(ip)}

    # Every row of the reviewed Condition B noref table is accounted for.
    rev_sha = sha256_file(p["reviewed_cand"])
    if rev_sha != REVIEWED_CANDIDATES_SHA256:
        errs.append(f"the reviewed table {p['reviewed_cand']} has SHA-256 {rev_sha}, not {REVIEWED_CANDIDATES_SHA256}")
    reviewed = pq.read_table(p["reviewed_cand"]).to_pandas()
    acct = account_reviewed(reviewed, to_score, installed, union_all)
    acct.update({"reviewed_table": str(p["reviewed_cand"]), "reviewed_sha256": rev_sha})
    acct["exact_subset_of_table_to_score"] = check_subset(reviewed, cand)
    if acct["rows"] != REVIEWED_ROWS or acct["lost"]:
        errs.append(f"reviewed rows lost: {acct}")

    # Every pair of every case pool is to be scored or already scored.
    pools = _pool_tables(p["pools"])
    pool_errs = check_pools_scored(to_score | (union_all & installed), pools)
    errs += [f"a pool pair has no score and is not in the table: {e}" for e in pool_errs]
    pool_rows = {name: {c: int((df["condition"] == c).sum()) for c in ("A", "B")} for name, df in pools.items()}
    union_pairs = to_score

    n_sess = n_sessions_for(len(cand))
    parts = split_sessions(cand, n_sess)
    if sum(len(x) for x in parts) != len(cand) or set().union(*[set(zip(x["molecule_id"], x["key"])) for x in parts]) != union_pairs:
        errs.append("the sessions do not partition the union")
    if len(set().union(*[set(x["molecule_id"]) for x in parts])) != sum(x["molecule_id"].nunique() for x in parts):
        errs.append("a molecule is split between sessions")

    spec_all, spec_rows = _spectra_for(mol_map, errs)
    sess_specs = []
    for part in parts:
        mm = mol_map[mol_map["molecule_id"].isin(set(part["molecule_id"]))].reset_index(drop=True)
        sess_specs.append(_spectra_for(mm, errs) if n_sess > 1 else (spec_all, spec_rows))
    if errs:
        print("\n".join(errs), file=sys.stderr)
        return 1

    _write_parquet(p["cand"], cand)
    _write_parquet(p["map"], mol_map)
    _write_parquet(p["merged"] / "spectra.parquet", spec_all)
    files: dict[str, Any] = {}
    for k, fp in (("candidates", p["cand"]), ("spectra", p["merged"] / "spectra.parquet"), ("molecule_dataset", p["map"])):
        files[k] = {"path": str(fp), "bytes": fp.stat().st_size, "sha256": sha256_file(fp)}

    sessions: list[dict[str, Any]] = []
    plans: dict[str, Any] = {}
    for name, part, (spec, srows) in zip(session_names(n_sess), parts, sess_specs):
        if n_sess == 1:
            sdir, out_dir = p["merged"], p["scores_out"]
        else:
            sdir, out_dir = p["merged"] / f"session_{name.rsplit('-', 1)[1]}", p["scores_out"] / name
            _write_parquet(sdir / "candidates.parquet", part)
            _write_parquet(sdir / "spectra.parquet", spec)
        cp, sp = sdir / "candidates.parquet", sdir / "spectra.parquet"
        plan = CBS.build_plan(
            cp, out_dir, spectra_path=sp, profile=PROFILE, session=name,
            gpu=GPU, fallback_gpu=FALLBACK_GPU, timeout_seconds=TIMEOUT_SECONDS, max_cu_budget=MAX_CU_BUDGET,
        )
        plans[name] = plan
        est = cu_estimate(int(plan["n_rows"]), float(plan["total_upload_mb"]), TIMEOUT_SECONDS)
        sessions.append({
            "session": name,
            "candidates": str(cp), "candidates_bytes": cp.stat().st_size, "candidates_sha256": sha256_file(cp),
            "spectra": str(sp), "spectra_bytes": sp.stat().st_size, "spectra_sha256": sha256_file(sp),
            "scores_out": str(out_dir),
            "n_rows": plan["n_rows"], "n_molecules": plan["n_molecules"], "n_unique_smiles": plan["n_unique_smiles"],
            "spectra_rows_by_dataset": srows,
            "total_upload_mb": plan["total_upload_mb"],
            "plan_worst_case_cu_by_gpu": plan["cu_budget"]["worst_case_cu_by_gpu"],
            "estimate": est,
            "coordinator_command": coordinator_command(cp, sp, out_dir, name),
        })
    _write_json(RES_DIR / "stage2_colab_plan_all.json", plans[session_names(n_sess)[0]] if n_sess == 1 else plans)

    tot = {g: {k: round(sum(s["estimate"]["by_gpu"][g][k] for s in sessions), 3)
               for k in ("expected_cu", "worst_case_cu_remote_only", "worst_case_cu")} for g in CU_PER_HOUR}
    check = {
        "status": "PRE_RUN_REVIEW_NEEDED",
        "cases": ["noref_B", "noref_A", "twins_B", "twins_A"],
        "n_sessions": n_sess,
        "max_pairs_per_session": MAX_PAIRS_PER_SESSION,
        "profile": PROFILE,
        "gpu": GPU,
        "fallback_gpu": FALLBACK_GPU,
        "timeout_seconds": TIMEOUT_SECONDS,
        "max_cu_budget": MAX_CU_BUDGET,
        "n_rows": int(len(cand)),
        "n_molecules": int(cand["molecule_id"].nunique()),
        "n_unique_smiles": int(cand["smiles"].nunique()),
        "pairs_by_dataset": {ds: int(len(tables[ds])) for ds in DEV04},
        "molecules_by_dataset": {ds: int((mol_map["dataset"] == ds).sum()) for ds in DEV04},
        "spectra_rows_by_dataset": spec_rows,
        "pool_rows_by_table": pool_rows,
        "installed_baseline": installed_by_ds,
        "pairs_dropped_already_scored_total": int(sum(v["dropped_already_scored"] for v in installed_by_ds.values())),
        "union_pairs_total": int(sum(v["union_pairs"] for v in installed_by_ds.values())),
        "reviewed_rows": acct,
        "checks": {
            "molecule_ids_unique_across_datasets": True,
            "pairs_unique": True,
            "candidates_split_back_lossless": True,
            "spectra_split_back_lossless": True,
            "every_candidate_molecule_has_a_spectrum": True,
            "no_pair_to_score_is_already_scored": True,
            "table_is_union_minus_installed": True,
            "every_case_pool_pair_scored_or_to_score": True,
            "no_reviewed_row_lost": True,
            "sessions_partition_the_union_by_molecule": True,
        },
        "estimate_assumptions": {
            "t4_seconds_per_pair": T4_SECONDS_PER_PAIR,
            "remote_fixed_seconds": REMOTE_FIXED_SECONDS,
            "upload_mb_per_s_expected": UPLOAD_MB_PER_S_EXPECTED,
            "upload_mb_per_s_worst": UPLOAD_MB_PER_S_WORST,
            "setup_seconds_expected": SETUP_SECONDS_EXPECTED,
            "setup_seconds_worst": SETUP_SECONDS_WORST,
            "cu_per_hour": CU_PER_HOUR,
        },
        "estimate_total_by_gpu": tot,
        "sessions": sessions,
        "files": files,
        "after_the_run": f"cd {ROOT} && .venv/bin/python -I pipeline/results/track2_mmp_edit_v2/stage2_merge_plan.py verify-split",
        "casmi_files_read": 0,
    }
    _write_json(RES_DIR / "stage2_merge_check.json", check)
    print(json.dumps({k: v for k, v in check.items() if k not in ("files", "sessions")}, indent=2))
    for s in sessions:
        print(s["coordinator_command"])
    return 0


def run_verify_split(scores_dirs: Sequence[Path] | None = None, *, check: Mapping[str, Any] | None = None,
                     paths: Mapping[str, Path] | None = None, res_dir: Path = RES_DIR) -> int:
    """Verify every session's output, then split the union of the scores by dataset into the harness layout."""
    p = dict(paths or _paths())
    check = check if check is not None else json.loads((RES_DIR / "stage2_merge_check.json").read_text(encoding="utf-8"))
    sessions = list(check["sessions"])
    dirs = [Path(d) for d in scores_dirs] if scores_dirs else [Path(s["scores_out"]) for s in sessions]
    report: dict[str, Any] = {"scores_dirs": [str(d) for d in dirs], "sessions": {}}
    errs: list[str] = []
    cand = pq.read_table(p["cand"]).to_pandas().astype(str)
    mol_map = pq.read_table(p["map"]).to_pandas().astype(str)
    ref_ck = _installed_checkpoints(p["installed"])
    report["installed_checkpoints"] = {k: (v or {}).get("sha256") for k, v in sorted(ref_ck.items())}
    if len(dirs) != len(sessions):
        errs.append(f"{len(dirs)} score folders for {len(sessions)} sessions")
    parts: list[pd.DataFrame] = []
    for s, d in zip(sessions, dirs):
        name = str(s["session"])
        sc_p, rec_p = d / "scores.parquet", d / "scores.record.json"
        if not sc_p.is_file():
            errs.append(f"{name}: failed run: {sc_p} does not exist")
            continue
        cand_p = Path(s["candidates"])
        cand_s = pq.read_table(cand_p).to_pandas().astype(str)
        record = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.is_file() else None
        scores = pq.read_table(sc_p).to_pandas()
        e, stats = verify_scores(scores, cand_s, mol_map, record, sha256_file(cand_p), ref_ck)
        if record is not None and sha256_file(sc_p) != (record.get("output") or {}).get("scores_sha256"):
            e.append("scores.parquet SHA-256 differs from the record")
        errs += [f"{name}: {x}" for x in e]
        report["sessions"][name] = {
            "scores_sha256": sha256_file(sc_p), "record_sha256": sha256_file(rec_p) if rec_p.is_file() else None,
            "profile": (record or {}).get("profile"), "scorers": (record or {}).get("scorers"),
            "tf32_disabled": ((record or {}).get("parity_config") or {}).get("tf32_disabled"),
            "device": (record or {}).get("device"), "gpu_info": (record or {}).get("gpu_info"),
            "per_dataset": stats, "record_counts": (record or {}).get("counts"),
            "allocated_gpu": ((record or {}).get("colab") or {}).get("allocated_gpu"),
            "timing_s": (record or {}).get("timing_s"),
        }
        parts.append(scores)
    if not errs:
        allsc = pd.concat(parts, ignore_index=True)
        allsc["molecule_id"] = allsc["molecule_id"].astype(str)
        allsc["key"] = allsc["key"].astype(str)
        # The sessions together: every pair of the table to score exactly once.
        errs += [f"table: {x}" for x in check_pairs(allsc, cand)]
        e2, stats_all = dataset_stats(allsc, mol_map)
        errs += e2
        report["per_dataset"] = stats_all
    if not errs:
        # Every pair of the four cases (union and pool tables) has a score: installed, or from this run.
        installed = {ds: _installed_pairs(p["installed"], ds) for ds in DEV04}
        inst_pairs = {ds: set(zip(df["molecule_id"].astype(str), df["key"].astype(str))) for ds, df in installed.items()}
        run_pairs = set(zip(allsc["molecule_id"], allsc["key"]))
        scored_all = run_pairs.union(*inst_pairs.values())
        unions = _union_tables(p["tables"])
        split = split_by_dataset(allsc, mol_map)
        for ds in DEV04:
            have = inst_pairs[ds] | set(zip(split.get(ds, allsc.iloc[:0])["molecule_id"], split.get(ds, allsc.iloc[:0])["key"]))
            miss = set(zip(unions[ds]["molecule_id"], unions[ds]["key"])) - have
            if miss:
                errs.append(f"{ds}: {len(miss)} pairs of the four cases' union have no score (installed or this run)")
            dup = len(run_pairs & inst_pairs[ds])
            if dup:
                errs.append(f"{ds}: {dup} pairs were scored again although the installed table holds them")
        errs += check_pools_scored(scored_all, _pool_tables(p["pools"]))
        if not errs:
            files: dict[str, Any] = {}
            cache_files: dict[str, Any] = {}
            for ds in DEV04:
                df = split.get(ds, allsc.iloc[:0]).rename(columns=HARNESS_RENAME).sort_values(list(KEY_COLS), kind="mergesort").reset_index(drop=True)
                out = p["split"] / f"{ds}.parquet"
                _write_parquet(out, df)
                files[ds] = {"path": str(out), "rows": int(len(df)), "bytes": out.stat().st_size, "sha256": sha256_file(out)}
                # The Phase 2 score cache: a copy of the installed rows plus this run's rows, in the harness's columns.
                both = pd.concat([installed[ds][list(STAGE2_COLS)], df[list(STAGE2_COLS)]], ignore_index=True)
                both["molecule_id"] = both["molecule_id"].astype(str)
                both["key"] = both["key"].astype(str)
                if both.duplicated(subset=list(KEY_COLS)).any():
                    errs.append(f"{ds}: duplicate pairs in the Phase 2 score cache")
                    continue
                both = both.sort_values(list(KEY_COLS), kind="mergesort").reset_index(drop=True)
                cp = p["phase2_cache"] / f"{ds}_stage2_scores.parquet"
                _write_parquet(cp, both)
                cache_files[ds] = {"path": str(cp), "rows": int(len(both)), "installed_rows": int(len(installed[ds])),
                                   "run_rows": int(len(df)), "bytes": cp.stat().st_size, "sha256": sha256_file(cp)}
            report["split_files"] = files
            report["phase2_cache_files"] = cache_files
            report["column_rename"] = HARNESS_RENAME
    report.update({"ok": not errs, "errors": errs})
    _write_json(res_dir / "stage2_scores_verify.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("split_files", "phase2_cache_files")}, indent=2, default=str))
    return 0 if not errs else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    v = sub.add_parser("verify-split")
    v.add_argument("--scores-dir", type=Path, nargs="*", default=None, help="one output folder per session, in session order")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        return run_build()
    return run_verify_split(args.scores_dir)


if __name__ == "__main__":
    raise SystemExit(main())
