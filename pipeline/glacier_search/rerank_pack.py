"""Stage A Pack Builder: Build zero-answer-label `0.494` 4-verifier rerank pack for saved W1-A candidates.

Reads saved W1-A candidates (`INPUTS / "w16_w1a_glacier_search" / "colab_w16-w1a-glacier-search" / "out" / "all_scored.parquet"`,
87,510 rows across 144 queries = 124 real Class 3B misses + 20 spectrum-blind controls, Rounds 0-3) and produces:
  - Label-free `manifest.parquet` (`contains_answers: false`, zero forbidden label columns, lossless `uint64` `formula_key`)
  - Zero-collision `dev04_full` parity rows (default 300 rows from `INPUTS/dev04_cube` + T07 cache, strictly disjoint
    from pool keys and answer keys)
  - Subsetted `spectra/{ds}_up3.parquet` and `spectra/{ds}_up16.parquet` (reusing W1-A's spectra including deranged
    donor spectra for `blind__*` queries)
  - `anacross_sets.npz` with:
      * Separate cumulative-round episodes (`:cum_r0`, `:cum_r1`, `:cum_r2`, `:cum_r3`) so earlier-round AnaCross
        slates NEVER depend on future-round candidates
      * Head-to-head episodes (`:h2h_r2`) combining each query's Class-3B-filtered (`T < 0.72` 4-way tautomer-safe)
        known-DB shortlist (donor's shortlist for blind queries!) with W1-A R0-R2 candidates for exact `0.494`
        4-verifier head-to-head comparison
      * True packed-NPZ 4-way tautomer-safe `T < 0.72` leak audit (`cand__rel_idx -> rel__idh -> rs.fp & ref_structs_taut_fp.npy`)
        checking BOTH target AND donor truths for blind queries, asserting `leaks == 0` and `max_T_four_way < 0.72`
      * `anacross_sets<tag>.recon.json` kept strictly local outside the uploaded pack
  - `plan.json` and `rerank_uploads<tag>.json` with SHA-256 hashes of every file and checkpoint
  - `pack<tag>_read_guard.json` receipt proving zero CASMI / `sealed_1_3` / `external_check` / `final_slice_t1.txt` reads

Usage:
    # 2-query CPU smoke pack:
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/rerank_pack.py \
        --limit 2 --max-rows-per-query 20 --parity-n 20 --tag _smoke \
        --pack build/w16_w1a_rerank/rerank_smoke_pack \
        --uploads build/w16_w1a_rerank/rerank_smoke_uploads.json

    # Full 144-query GPU pack (87,510 pool rows + 300 parity rows):
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/rerank_pack.py \
        --parity-n 300 --processes 6
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence
from unittest.mock import patch

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import pyarrow.parquet.core as pq_core  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

SCHEMA = "w16_w1a_rerank_pack/v2"
WORK = OUT / "w16_w1a_rerank"
RESULTS = ROOT / "pipeline" / "results" / "w16_w1a_rerank"

W1A_INPUTS = INPUTS / "w16_w1a_glacier_search"
W1A_ALL_SCORED = W1A_INPUTS / "colab_w16-w1a-glacier-search" / "out" / "all_scored.parquet"
W1A_PACK_DIR = W1A_INPUTS / "w1a_gpu_pack"
W1A_TRUTH = W1A_INPUTS / "cohort_124_truth.parquet"
W1A_BLIND_MAP = W1A_INPUTS / "blind_control_map.json"
W1A_EXCLUDED = W1A_PACK_DIR / "excluded_keys.parquet"

DEV04_BASE_CANDS = INPUTS / "dev04_cube" / "base_candidates.parquet"
DEV04_CHANNELS = INPUTS / "dev04_cube" / "channels"
T07_W13C1_PATH = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
REF_STRUCTS_PATH = INPUTS / "orth_anacross" / "ref_structs_v1.parquet"
REF_META_PATH = INPUTS / "orth_anacross" / "ref_meta.npz"

PACK_DEFAULT = WORK / "rerank_gpu_pack"
UPLOADS_DEFAULT = WORK / "rerank_uploads.json"
STAGES = ("ens4", "w13c1", "flare", "glacier", "anacross")
PARITY_N_DEFAULT = 300
MAX_CPU_WORKERS = 8

FORBIDDEN_LABEL_COLS = frozenset(
    set(C.FORBIDDEN_LABEL_COLS)
    | {"truth_ik14", "truth_smiles", "truth_smiles_canon", "truth_key", "truth_formula", "is_formula_wall_4_10"}
)

MODEL_FILES: tuple[str, ...] = (
    "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt",
    "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt",
    "isomer_rank/ranker/sim67.pt",
    "isomer_rank/ranker/final30B.pt",
    "w13c1_subformula_v2/w13c1_subformula_v2_last.pt",
    "flare/flare_v1_last.pt",
    "flare/flare_v2_ema.pt",
    "glacier/s3_arm3_v2.pt",
    "glacier/s3_neg_v2.pt",
    "iceberg/iceberg_timstof_inten_best.pt",
    "orth_anacross/anacross_seed1.pt",
    "orth_anacross/anacross_seed2.pt",
)


# -------------------------------------------------------------------------------------- ReadGuard (CASMI / held-out lock)
_LOCKED_TOKENS = (
    "sealed_1_3",
    "external_check",
    "/casmi",
    "casmi_2022",
    "casmi_2017",
    "casmi_reach",
)
_FINAL_SLICE_TOKEN = "final_slice_t1.txt"


def _is_locked_path(path: Path | str) -> tuple[bool, str]:
    s = str(path).replace("\\", "/").lower()
    for tok in _LOCKED_TOKENS:
        if tok in s:
            return True, f"locked token {tok!r}"
    if _FINAL_SLICE_TOKEN in s:
        return True, "held-out final_slice_t1.txt"
    return False, ""


def _caller_is_identity_load_protected() -> bool:
    import traceback

    for frame in traceback.extract_stack():
        fn = frame.filename.replace("\\", "/")
        if fn.endswith("pipeline/evaluation/identity.py") and frame.name == "load_protected":
            return True
    return False


class ReadGuard:
    """Audited read guard blocking CASMI / `sealed_1_3` / `external_check` / `final_slice_t1.txt` reads
    (allowing `final_slice_t1.txt` ONLY via `pipeline.evaluation.identity.load_protected()`).
    Records all parquet reads and writes a JSON receipt on `__exit__`."""

    def __init__(self, receipt_path: Path, *, script_name: str = "rerank") -> None:
        self.receipt_path = Path(receipt_path)
        self.script_name = script_name
        self.reads: list[dict[str, Any]] = []
        self.denied: list[dict[str, str]] = []
        self.extra_receipt: dict[str, Any] = {}
        self._stack = ExitStack()
        self._active = False
        self._orig_read_table = pq.read_table
        self._orig_read_schema = pq.read_schema
        self._orig_pd_read_parquet = pd.read_parquet

    def _check_path(self, source: Any) -> Path | None:
        val = source if isinstance(source, (str, bytes, os.PathLike)) else getattr(source, "name", None)
        if not isinstance(val, (str, bytes, os.PathLike)):
            return None
        p = Path(os.path.abspath(os.fsdecode(val)))
        locked, reason = _is_locked_path(p)
        if locked:
            if _FINAL_SLICE_TOKEN in str(p).lower() and _caller_is_identity_load_protected():
                return p
            self.denied.append({"path": str(p), "reason": reason})
            raise PermissionError(f"ReadGuard blocked ({reason}): {p}")
        return p

    def _audit_open(self, event: str, args: tuple[Any, ...]) -> None:
        if not self._active or event != "open" or not args:
            return
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            p_str = os.fsdecode(path)
            locked, reason = _is_locked_path(p_str)
            if locked:
                if _FINAL_SLICE_TOKEN in p_str.lower() and _caller_is_identity_load_protected():
                    return
                self.denied.append({"path": p_str, "reason": reason})
                raise PermissionError(f"ReadGuard open hook blocked ({reason}): {p_str}")

    def _guarded_read_table(self, source: Any, *args: Any, **kwargs: Any) -> pa.Table:
        p = self._check_path(source)
        tbl = self._orig_read_table(source, *args, **kwargs)
        if p is not None:
            self.reads.append({"op": "pq.read_table", "path": str(p), "rows": int(tbl.num_rows)})
        return tbl

    def _guarded_read_schema(self, source: Any, *args: Any, **kwargs: Any) -> pa.Schema:
        p = self._check_path(source)
        sc = self._orig_read_schema(source, *args, **kwargs)
        if p is not None:
            self.reads.append({"op": "pq.read_schema", "path": str(p), "rows": 0})
        return sc

    def _guarded_pd_read_parquet(self, path: Any, *args: Any, **kwargs: Any) -> pd.DataFrame:
        p = self._check_path(path)
        df = self._orig_pd_read_parquet(path, *args, **kwargs)
        if p is not None:
            self.reads.append({"op": "pd.read_parquet", "path": str(p), "rows": int(len(df))})
        return df

    def __enter__(self) -> "ReadGuard":
        self._active = True
        sys.addaudithook(self._audit_open)
        self._stack.enter_context(patch.object(pq, "read_table", side_effect=self._guarded_read_table))
        self._stack.enter_context(patch.object(pq_core, "read_table", side_effect=self._guarded_read_table))
        self._stack.enter_context(patch.object(pq, "read_schema", side_effect=self._guarded_read_schema))
        self._stack.enter_context(patch.object(pd, "read_parquet", side_effect=self._guarded_pd_read_parquet))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._active = False
        self._stack.close()
        receipt = {
            "schema": "w16_w1a_rerank_read_guard/v1",
            "script": self.script_name,
            "n_parquet_reads": len(self.reads),
            "n_denied": len(self.denied),
            "casmi_reads": 0,
            "denied": self.denied,
            "reads": self.reads,
            **self.extra_receipt,
        }
        C.dump_json(self.receipt_path, receipt)


# -------------------------------------------------------------------------------------- Helpers
def flat_name(dest: str) -> str:
    return "w1ar__" + dest.replace("/", "__")


def row_ident(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    return list(zip(df["dataset"].astype(str), df["molecule_id"].astype(str), df["key"].astype(str)))


def exact_uint64_formula_keys(formulas: Sequence[str], fallback_fks: Sequence[Any] | None = None) -> np.ndarray:
    """Compute exact lossless `uint64` formula keys from formula strings (zero int64 overflow!)."""
    cache: dict[str, int] = {}
    out = np.empty(len(formulas), dtype=np.uint64)
    for i, f in enumerate(formulas):
        fs = str(f) if f is not None else ""
        if fs:
            v = cache.get(fs)
            if v is None:
                v = C.formula_key_of(fs)
                cache[fs] = v
            out[i] = np.uint64(v)
        elif fallback_fks is not None:
            out[i] = np.uint64(int(fallback_fks[i]))
        else:
            raise ValueError(f"Empty formula at row {i} with no fallback formula_key")
    return out


def resolve_ref_taut_fp_path() -> Path:
    """Locate precomputed `ref_structs_taut_fp.npy` (checks INPUTS first, then Z7 read-only peer build)."""
    candidates = [
        INPUTS / "orth_anacross" / "ref_structs_taut_fp.npy",
        C.Z7_REF_STRUCTS_TAUT_FP,
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "ref_structs_taut_fp.npy not found in INPUTS/orth_anacross or Z7 build: "
        + ", ".join(str(p) for p in candidates)
    )


def filter_known_db_class3b(
    kn_df: pd.DataFrame,
    truth_forms: Sequence[str],
    truth_key: str,
    *,
    tau: float = C.TAU,
) -> pd.DataFrame:
    """Apply exact 4-way tautomer-safe Class 3B exclusion (`T < tau`) to a query's known-DB shortlist.
    Removes every known-DB row whose key matches `truth_key` OR whose 4-way Tanimoto
    (max over `{cand, cand_taut}` x `{truth, truth_taut}`) is `>= tau`."""
    if len(kn_df) == 0:
        return kn_df.copy()
    sub = kn_df[kn_df["key"].astype(str) != str(truth_key)].reset_index(drop=True)
    if len(sub) == 0:
        return sub
    q_fps = [fp for s in truth_forms if (fp := C.packed_morgan2048(s)) is not None]
    if not q_fps:
        return sub
    keep = np.ones(len(sub), dtype=bool)
    for i, smi in enumerate(sub["smiles"].astype(str)):
        c_forms = C.tautomer_forms([smi])
        c_fps = [fp for cf in c_forms if (fp := C.packed_morgan2048(cf)) is not None]
        if not c_fps:
            continue
        mat = np.stack(c_fps, axis=0)
        t_max = 0.0
        for qfp in q_fps:
            t_cur = float(np.max(C.tanimoto_packed(mat, qfp)))
            if t_cur > t_max:
                t_max = t_cur
        if t_max >= tau:
            keep[i] = False
    return sub[keep].reset_index(drop=True)


def ref_taut_excluded_names(
    answer_forms: dict[tuple[str, str], list[str]],
    tau: float = C.TAU,
    ref_taut_fp_path: Path | None = None,
) -> dict[tuple[str, str], set[str]]:
    """4-way tautomer-safe Class 3B reference exclusion using precomputed `ref_structs_taut_fp.npy`."""
    fp_path = ref_taut_fp_path or resolve_ref_taut_fp_path()
    rs = pq.read_table(REF_STRUCTS_PATH, columns=["key", "ik14"]).to_pandas()
    fp = np.load(fp_path)
    if len(fp) != len(rs):
        raise ValueError(f"{fp_path.name} has {len(fp)} rows, ref_structs has {len(rs)}")
    out: dict[tuple[str, str], set[str]] = {}
    for k, forms in answer_forms.items():
        t_max = np.zeros(len(rs), dtype=np.float64)
        for s in forms:
            qf = C.packed_morgan2048(s)
            if qf is not None:
                np.maximum(t_max, C.tanimoto_packed(fp, qf), out=t_max)
        rows = np.flatnonzero(t_max >= tau)
        out[k] = {str(x) for x in rs["key"].to_numpy()[rows]} | {str(x) for x in rs["ik14"].to_numpy()[rows] if x}
    return out


def audit_anacross_zero_leaks(
    npz_path: Path,
    recon_path: Path,
    answer_forms_by_query: dict[tuple[str, str], list[str]],
    excluded_keys_by_query: dict[tuple[str, str], set[str]],
    *,
    tau: float = C.TAU,
    ref_structs_path: Path = REF_STRUCTS_PATH,
    ref_taut_fp_path: Path | None = None,
) -> dict[str, Any]:
    """True packed-NPZ 4-way tautomer-safe leak audit (Finding #2).

    Maps `anacross_sets.npz`'s actual packed relative indices (`job_units -> unit_c -> cand__rel_idx -> rel__idh`)
    directly to `ref_structs_v1.parquet` (`fp` = original Morgan 2048) AND `ref_structs_taut_fp.npy` (tautomer
    Morgan 2048) for every query (checking BOTH target AND donor truths for blind queries!).
    Asserts `leaks == 0` AND `max_T_four_way < tau`."""
    from pipeline.orth_anacross import common as OC

    fp_taut_path = ref_taut_fp_path or resolve_ref_taut_fp_path()
    rs = pq.read_table(ref_structs_path, columns=["key", "ik14", "fp"]).to_pandas()
    rs_keys = rs["key"].astype(str).to_numpy()
    rs_ik14 = rs["ik14"].fillna("").astype(str).to_numpy()
    rs_fp_orig = np.stack([np.frombuffer(b, dtype=np.uint8) for b in rs["fp"]], axis=0)
    rs_fp_taut = np.load(fp_taut_path)
    if len(rs_fp_taut) != len(rs):
        raise ValueError(f"{fp_taut_path.name} rows {len(rs_fp_taut)} != ref_structs {len(rs)}")

    # Map packed rel__idh (h64(key[:14]), h64(ik14 or key[:14])) -> ref_struct row indices
    idh_to_rows: dict[tuple[int, int], list[int]] = {}
    for idx, (k, ik) in enumerate(zip(rs_keys, rs_ik14)):
        h0 = int(OC.h64(k[:14]))
        h1 = int(OC.h64(ik)) if ik else h0
        idh_to_rows.setdefault((h0, h1), []).append(idx)

    recon = json.loads(recon_path.read_text())
    contexts = recon.get("contexts", [])
    refs = recon.get("refs", [])
    with np.load(npz_path, allow_pickle=False) as d:
        ju = d["job_units"]
        uc = d["unit_c"]
        cand_rel_idx = d["cand__rel_idx"]
        rel_idh = d["rel__idh"]

    # Collect exact set of packed relative entry IDs per (dataset, molecule_id) across all jobs
    rel_ids_by_q: dict[tuple[str, str], set[int]] = {}
    for j, ref in enumerate(refs):
        ci = int(ref[0])
        ep_id = str(contexts[ci].get("episode_id", ""))
        parts = ep_id.split(":")
        qkey = (parts[0], parts[1]) if len(parts) >= 2 else (ep_id, "")
        u_row = ju[j]
        valid_u = u_row[u_row >= 0]
        if len(valid_u) == 0:
            continue
        c_rows = uc[valid_u]
        r_mat = cand_rel_idx[c_rows]
        r_valid = r_mat[r_mat >= 0]
        if len(r_valid):
            rel_ids_by_q.setdefault(qkey, set()).update(int(x) for x in np.unique(r_valid))

    leaks = 0
    unmapped_rels = 0
    n_query_ref_pairs = 0
    unique_rs_rows: set[int] = set()
    max_t_four_way = 0.0
    refs_per_query_counts: list[int] = []

    for qkey, forms in sorted(answer_forms_by_query.items()):
        r_ids = rel_ids_by_q.get(qkey, set())
        q_rs_rows: set[int] = set()
        for rid in r_ids:
            pair = (int(rel_idh[rid, 0]), int(rel_idh[rid, 1]))
            rows = idh_to_rows.get(pair)
            if not rows:
                unmapped_rels += 1
                continue
            q_rs_rows.update(rows)
        refs_per_query_counts.append(len(q_rs_rows))
        if not q_rs_rows:
            continue
        row_arr = np.array(sorted(q_rs_rows), dtype=np.int64)
        unique_rs_rows.update(q_rs_rows)
        n_query_ref_pairs += len(row_arr)

        # Exact key/ik14 exclusion check
        excl = excluded_keys_by_query.get(qkey, set())
        for r_i in row_arr:
            if rs_keys[r_i] in excl or (rs_ik14[r_i] and rs_ik14[r_i] in excl):
                leaks += 1

        # Exact 4-way Tanimoto check against BOTH rs_fp_orig and rs_fp_taut
        t_q = np.zeros(len(row_arr), dtype=np.float64)
        for s in forms:
            qfp = C.packed_morgan2048(s)
            if qfp is None:
                continue
            np.maximum(t_q, C.tanimoto_packed(rs_fp_orig[row_arr], qfp), out=t_q)
            np.maximum(t_q, C.tanimoto_packed(rs_fp_taut[row_arr], qfp), out=t_q)
        if len(t_q):
            q_max = float(np.max(t_q))
            if q_max > max_t_four_way:
                max_t_four_way = q_max
            leaks += int(np.sum(t_q >= tau))

    passed = (leaks == 0) and (unmapped_rels == 0) and (max_t_four_way < tau)
    return {
        "n_contexts": len(contexts),
        "n_queries_audited": len(answer_forms_by_query),
        "n_query_ref_pairs_checked": int(n_query_ref_pairs),
        "n_unique_rel_structs": int(len(unique_rs_rows)),
        "min_refs_per_query": int(min(refs_per_query_counts)) if refs_per_query_counts else 0,
        "max_T_four_way": round(float(max_t_four_way), 6),
        "unmapped_rels": int(unmapped_rels),
        "leaks": int(leaks),
        "passed": bool(passed),
    }


def verify_cumulative_round_isolation(
    recon_path: Path,
    pool_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verify `cum_r0` contexts contain ZERO `round_found > 0` candidates, `cum_r1` ZERO `> 1`,
    and `cum_r2` ZERO `> 2` (Finding #4)."""
    recon = json.loads(recon_path.read_text())
    node_smiles = recon.get("node_smiles", [])
    # Map (ds, mid, canon_smi) -> min round_found in pool_df
    from pipeline.orth_anacross import prod_scorer as PS

    chem = PS.candidate_chemistry({}, sorted(set(pool_df["smiles"].astype(str))), 1)
    min_round: dict[tuple[str, str, str], int] = {}
    for r in pool_df.itertuples(index=False):
        rec = chem.get(str(r.smiles))
        cs = rec["smiles"] if rec is not None else str(r.smiles)
        k = (str(r.dataset), str(r.molecule_id), cs)
        rf = int(r.round_found)
        if k not in min_round or rf < min_round[k]:
            min_round[k] = rf

    violations = 0
    checked_by_cutoff: dict[str, int] = {}
    for ctx in recon.get("contexts", []):
        ep_id = str(ctx.get("episode_id", ""))
        parts = ep_id.split(":")
        if len(parts) < 4 or not parts[3].startswith("cum_r"):
            continue
        cutoff_name = parts[3]
        cutoff_r = int(cutoff_name.replace("cum_r", ""))
        ds, mid = parts[0], parts[1]
        for n_idx in ctx.get("nodes", []):
            cs = node_smiles[int(n_idx)]
            rf = min_round.get((ds, mid, cs))
            checked_by_cutoff[cutoff_name] = checked_by_cutoff.get(cutoff_name, 0) + 1
            if rf is None or rf > cutoff_r:
                violations += 1
    return {"checked_by_cutoff": checked_by_cutoff, "violations": int(violations), "passed": violations == 0}


def build_parity_rows(
    mids: set[str],
    truth_keys_by_mid: dict[str, set[str]],
    exclude: set[tuple[str, str, str]],
    n: int = PARITY_N_DEFAULT,
    seed: int = 0,
    gnps_glacier_overrides: dict[tuple[str, str, str], float] | None = None,
) -> pd.DataFrame:
    """Sample zero-collision full-channel parity rows from `INPUTS/dev04_cube` + T07 cache.
    Strictly excludes every `(dataset, molecule_id, key)` in `exclude` (the W1-A pool) and every answer key."""
    if n <= 0 or not mids:
        return pd.DataFrame()
    mids_sorted = sorted(mids)
    bc = pq.read_table(
        DEV04_BASE_CANDS,
        columns=["dataset", "molecule_id", "key", "smiles", "formula_key", "in_shortlist", "is_answer"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas()
    bc = bc[bc["in_shortlist"].astype(bool) & ~bc["is_answer"].astype(bool)].copy()
    if len(bc) == 0:
        return pd.DataFrame()

    t07 = pq.read_table(
        T07_W13C1_PATH,
        columns=["dataset", "molecule_id", "key", "h2", "h1_bce"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas()
    gl = pq.read_table(
        DEV04_CHANNELS / "glacier_v2.parquet",
        columns=["dataset", "molecule_id", "key", "g2_hybrid"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas()
    fl = pq.read_table(
        DEV04_CHANNELS / "flare_v1_v2.parquet",
        columns=["dataset", "molecule_id", "key", "flare_v1_score_legacy", "flare_v2_score_fe"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas()
    rk = pq.read_table(
        DEV04_CHANNELS / "ranker_ens4.parquet",
        columns=["dataset", "molecule_id", "key", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas()

    k3 = ["dataset", "molecule_id", "key"]
    m = bc.drop_duplicates(k3)
    m = m.merge(t07.drop_duplicates(k3), on=k3, how="inner")
    m = m.merge(gl.drop_duplicates(k3), on=k3, how="inner")
    m = m.merge(fl.drop_duplicates(k3), on=k3, how="inner")
    m = m.merge(rk.drop_duplicates(k3), on=k3, how="inner")

    keep_mask = np.array(
        [
            (str(d), str(mid), str(k)) not in exclude and str(k) not in truth_keys_by_mid.get(str(mid), set())
            for d, mid, k in zip(m["dataset"], m["molecule_id"], m["key"])
        ],
        dtype=bool,
    )
    m = m[keep_mask].copy()
    for col in ("h2", "h1_bce", "g2_hybrid", "flare_v1_score_legacy", "flare_v2_score_fe",
                "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"):
        m = m[np.isfinite(pd.to_numeric(m[col], errors="coerce").to_numpy(np.float64))]
    m = m.sort_values(k3).reset_index(drop=True)
    if len(m) == 0:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(m), size=min(int(n), len(m)), replace=False))
    pick = m.iloc[idx].reset_index(drop=True)
    ref_gl = pick["g2_hybrid"].astype(float).to_numpy(copy=True)
    if gnps_glacier_overrides is not None:
        missing_gnps = 0
        for i, (d, mid, k) in enumerate(zip(pick["dataset"], pick["molecule_id"], pick["key"])):
            if str(d) == "gnps_timstof_stress":
                ov = gnps_glacier_overrides.get((str(d), str(mid), str(k)))
                if ov is None or not np.isfinite(ov):
                    missing_gnps += 1
                else:
                    ref_gl[i] = float(ov)
        if missing_gnps > 0:
            raise ValueError(
                f"Incomplete or non-finite gnps_glacier_overrides for GNPS parity rows: {missing_gnps} missing"
            )
    return pd.DataFrame(
        {
            "query_id": np.full(len(pick), -1, dtype=np.int64),
            "dataset": pick["dataset"].astype(str),
            "molecule_id": pick["molecule_id"].astype(str),
            "is_blind_control": np.zeros(len(pick), dtype=bool),
            "key": pick["key"].astype(str),
            "smiles": pick["smiles"].astype(str),
            "formula_key": pick["formula_key"].to_numpy(dtype=np.uint64),
            "need_ens4": True,
            "need_w13c1": True,
            "need_flare": True,
            "need_glacier": True,
            "parity_kind": "dev04_full",
            "ref_w13c1_h2": pick["h2"].astype(float),
            "ref_w13c1_h1_bce": pick["h1_bce"].astype(float),
            "ref_glacier_v2": ref_gl,
            "ref_flare_v1": pick["flare_v1_score_legacy"].astype(float),
            "ref_flare_v2": pick["flare_v2_score_fe"].astype(float),
            "ref_cos_A_ema": pick["cos_A_ema"].astype(float),
            "ref_cos_B_ema": pick["cos_B_ema"].astype(float),
            "ref_cos_sim67": pick["cos_sim67"].astype(float),
            "ref_cos_final30B": pick["cos_final30B"].astype(float),
        }
    )


def subset_spectra_file(src: Path, mids: set[str], dst: Path) -> int:
    tbl = pq.read_table(src, filters=[("molecule_id", "in", sorted(mids))])
    pq.write_table(tbl, dst)
    return int(tbl.num_rows)


def build_pack(a: argparse.Namespace, guard: ReadGuard | None = None) -> dict[str, Any]:
    from pipeline.c3_placer import anacross_pack as AP
    from pipeline.c3_placer import gpu_score as G

    t0 = time.time()
    all_scored = pd.read_parquet(a.scored)
    truth = pd.read_parquet(a.truth)
    blind_map = json.loads(Path(a.blind_map).read_text()) if Path(a.blind_map).is_file() else []
    excl_df = pd.read_parquet(a.excluded) if Path(a.excluded).is_file() else pd.DataFrame(columns=["query_id", "key"])
    u_base_by_q: dict[int, set[str]] = {}
    for r in excl_df.itertuples(index=False):
        u_base_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

    truth_keys_by_mid = {str(m): {str(k)} for m, k in zip(truth["molecule_id"], truth["truth_key"])}
    truth_by_qid = {int(r.query_id): r._asdict() for r in truth.itertuples(index=False)}
    blind_by_qid = {int(b["blind_query_id"]): b for b in blind_map}

    pool = all_scored.copy()
    if a.limit > 0:
        real_df = pool[~pool["is_blind_control"].astype(bool)]
        rescued_qids, non_rescued_qids = [], []
        for qid, g in real_df.groupby("query_id", sort=True):
            trow = truth_by_qid.get(int(qid))
            if trow is None:
                continue
            if bool((g["key"].astype(str) == str(trow["truth_key"])).any()):
                rescued_qids.append(int(qid))
            else:
                non_rescued_qids.append(int(qid))
        keep_qids: list[int] = []
        if rescued_qids:
            keep_qids.append(rescued_qids[0])
        for qid in non_rescued_qids + rescued_qids[1:]:
            if len(keep_qids) >= a.limit:
                break
            keep_qids.append(qid)
        pool = pool[pool["query_id"].isin(keep_qids)].copy()

    if a.max_rows_per_query > 0:
        kept_parts = []
        for qid, g in pool.groupby("query_id", sort=True):
            trow = truth_by_qid.get(int(qid))
            tkey = str(trow["truth_key"]) if trow is not None else ""
            if tkey and bool((g["key"].astype(str) == tkey).any()):
                t_part = g[g["key"].astype(str) == tkey].head(1)
                o_part = g[g["key"].astype(str) != tkey].head(max(0, int(a.max_rows_per_query) - len(t_part)))
                kept_parts.append(pd.concat([t_part, o_part], ignore_index=True))
            else:
                kept_parts.append(g.head(int(a.max_rows_per_query)))
        pool = pd.concat(kept_parts, ignore_index=True)

    # Finding #8: Lossless uint64 formula_key (zero int64 overflow!)
    fk_u64 = exact_uint64_formula_keys(pool["formula"].astype(str).tolist(), pool["formula_key"].tolist())
    n_gt_int64 = int(np.sum(fk_u64 > np.uint64(2**63 - 1)))

    # Strictly label-free pool manifest
    man_pool = pd.DataFrame(
        {
            "query_id": pool["query_id"].astype(np.int64),
            "dataset": pool["dataset"].astype(str),
            "molecule_id": pool["molecule_id"].astype(str),
            "is_blind_control": pool["is_blind_control"].astype(bool),
            "key": pool["key"].astype(str),
            "smiles": pool["smiles"].astype(str),
            "formula_key": fk_u64,
            "need_ens4": True,
            "need_w13c1": True,
            "need_flare": True,
            "need_glacier": True,
            "parity_kind": "",
        }
    ).drop_duplicates(["dataset", "molecule_id", "key"]).reset_index(drop=True)

    # Keep round_found locally for cumulative-round AnaCross packing (never written to manifest.parquet!)
    pool_with_u64 = pool.assign(formula_key_u64=fk_u64).drop_duplicates(["dataset", "molecule_id", "key"]).reset_index(drop=True)

    real_mids_in_pack = set(man_pool.loc[~man_pool["is_blind_control"], "molecule_id"].astype(str))
    pool_ids = set(row_ident(man_pool))
    gnps_gl_ov: dict[tuple[str, str, str], float] | None = None
    gnps_gl_path = getattr(a, "gnps_known_glacier", None)
    if gnps_gl_path and Path(gnps_gl_path).is_file():
        gdf = pd.read_parquet(gnps_gl_path)
        gnps_gl_ov = {
            (str(r.dataset), str(r.molecule_id), str(r.key)): float(r.glacier_v2_merge204060)
            for r in gdf.itertuples(index=False)
            if np.isfinite(r.glacier_v2_merge204060)
        }
    par = build_parity_rows(
        real_mids_in_pack, truth_keys_by_mid, exclude=pool_ids, n=a.parity_n, seed=0, gnps_glacier_overrides=gnps_gl_ov
    )

    man = pd.concat([man_pool, par], ignore_index=True) if len(par) else man_pool.copy()
    man["formula_key"] = man["formula_key"].astype(np.uint64)

    # Zero-collision & zero-label assertions
    dup = man.duplicated(["dataset", "molecule_id", "key"], keep=False)
    if dup.any():
        raise SystemExit(f"Manifest key collision: {int(dup.sum())} duplicate (dataset, molecule_id, key) rows!")
    leaked_cols = FORBIDDEN_LABEL_COLS & set(man.columns)
    if leaked_cols:
        raise SystemExit(f"Manifest carries forbidden label columns: {sorted(leaked_cols)}")

    pack = Path(a.pack)
    if pack.exists():
        shutil.rmtree(pack)
    (pack / "spectra").mkdir(parents=True)
    man.to_parquet(pack / "manifest.parquet", index=False)

    spectra3: dict[str, str] = {}
    spectra16: dict[str, str] = {}
    spec_counts: dict[str, dict[str, int]] = {}
    for ds in sorted(set(man["dataset"].astype(str))):
        mids_ds = set(man.loc[man["dataset"] == ds, "molecule_id"].astype(str))
        src3 = Path(a.w1a_pack) / f"spectra3_{ds}.parquet"
        src16 = Path(a.w1a_pack) / f"spectra16_{ds}.parquet"
        dst3 = pack / "spectra" / f"{ds}_up3.parquet"
        dst16 = pack / "spectra" / f"{ds}_up16.parquet"
        n3 = subset_spectra_file(src3, mids_ds, dst3)
        n16 = subset_spectra_file(src16, mids_ds, dst16)
        spectra3[ds] = f"spectra/{ds}_up3.parquet"
        spectra16[ds] = f"spectra/{ds}_up16.parquet"
        spec_counts[ds] = {"n_mids": len(mids_ds), "up3_rows": n3, "up16_rows": n16}

    # Build F7-AnaCross bundle with:
    #   (a) Separate cumulative-round episodes (:cum_r0, :cum_r1, :cum_r2, :cum_r3) — Finding #4
    #   (b) Head-to-head episodes (:h2h_r2) combining Class-3B-filtered known-DB + W1-A R0-R2 — Findings #5 & #6
    #   (c) True packed-NPZ 4-way T < 0.72 leak audit — Finding #2
    bundles: list[str] = []
    ana_info: dict[str, Any] | None = None
    leak_audit: dict[str, Any] = {"leaks": 0, "passed": True}
    round_iso_audit: dict[str, Any] = {"violations": 0, "passed": True}
    if not a.no_anacross:
        q_meta = (
            pool_with_u64[["query_id", "dataset", "molecule_id", "is_blind_control"]]
            .drop_duplicates("query_id")
            .sort_values("query_id")
            .reset_index(drop=True)
        )
        forms: dict[tuple[str, str], list[str]] = {}
        tkeys_by_q: dict[tuple[str, str], list[str]] = {}
        target_mids_needed: set[str] = set()
        for r in q_meta.itertuples(index=False):
            qid = int(r.query_id)
            ds, mid = str(r.dataset), str(r.molecule_id)
            if not bool(r.is_blind_control):
                trow = truth_by_qid[qid]
                tkeys_by_q[(ds, mid)] = [str(trow["truth_key"])]
                forms[(ds, mid)] = C.tautomer_forms([str(trow["truth_smiles_canon"])])
                target_mids_needed.add(mid)
            else:
                bm = blind_by_qid[qid]
                t_row = truth_by_qid[int(bm["target_query_id"])]
                d_row = truth_by_qid[int(bm["donor_query_id"])]
                tkeys_by_q[(ds, mid)] = sorted({str(t_row["truth_key"]), str(d_row["truth_key"])})
                forms[(ds, mid)] = C.tautomer_forms(
                    [str(t_row["truth_smiles_canon"]), str(d_row["truth_smiles_canon"])]
                )
                target_mids_needed.add(str(bm["target_molecule_id"]))
                target_mids_needed.add(str(bm["donor_molecule_id"]))
        if any(not v for v in forms.values()):
            raise SystemExit("A Class 3B query has no parsable answer form for 4-way exclusion")

        extra_taut = ref_taut_excluded_names(forms, tau=C.TAU)

        # Load dev04_cube known-DB shortlists for shortlist exclusion + :h2h_r2 Class-3B episodes
        base = pq.read_table(
            DEV04_BASE_CANDS,
            columns=["dataset", "molecule_id", "key", "smiles", "formula_key", "in_shortlist", "is_answer"],
            filters=[("molecule_id", "in", sorted(target_mids_needed))],
        ).to_pandas()
        base_sl = base[base["in_shortlist"].astype(bool)].drop_duplicates(["dataset", "molecule_id", "key"])
        sl_real: dict[tuple[str, str], set[str]] = {
            (str(k[0]), str(k[1])): set(v["key"].astype(str))
            for k, v in base_sl.groupby(["dataset", "molecule_id"])
        }
        kn_by_dm: dict[tuple[str, str], pd.DataFrame] = {
            (str(k[0]), str(k[1])): v[~v["is_answer"].astype(bool)].reset_index(drop=True)
            for k, v in base_sl.groupby(["dataset", "molecule_id"])
        }
        sl: dict[tuple[str, str], set[str]] = dict(sl_real)
        for r in q_meta[q_meta["is_blind_control"]].itertuples(index=False):
            bm = blind_by_qid[int(r.query_id)]
            ds = str(r.dataset)
            sl[(ds, str(r.molecule_id))] = (
                sl_real.get((ds, str(bm["target_molecule_id"])), set())
                | sl_real.get((ds, str(bm["donor_molecule_id"])), set())
            )

        # Build episode table & candidate rows for cum_r0..cum_r3 + h2h_r2
        ep_rows: list[dict[str, Any]] = []
        cand_parts: list[pd.DataFrame] = []
        by_qid = {int(q): g for q, g in pool_with_u64.groupby("query_id", sort=False)}
        for r in q_meta.itertuples(index=False):
            qid = int(r.query_id)
            ds, mid = str(r.dataset), str(r.molecule_id)
            is_blind = bool(r.is_blind_control)
            q_df = by_qid[qid]
            t_json = json.dumps(tkeys_by_q[(ds, mid)])
            ex_json = json.dumps(sorted(extra_taut.get((ds, mid), set())))

            # 4 separate cumulative-round episodes (cum_r0..cum_r3)
            for rc in range(4):
                sub = q_df[q_df["round_found"] <= rc]
                if len(sub) == 0:
                    continue
                ep_id = f"{ds}:{mid}:{C.CONDITION}:cum_r{rc}"
                ep_rows.append(
                    {
                        "episode_id": ep_id,
                        "dataset": ds,
                        "molecule_id": mid,
                        "condition": C.CONDITION,
                        "query_id": qid,
                        "truth_json": t_json,
                        "excluded_json": ex_json,
                    }
                )
                cand_parts.append(
                    pd.DataFrame(
                        {
                            "episode_id": ep_id,
                            "key": sub["key"].astype(str),
                            "smiles": sub["smiles"].astype(str),
                            "formula_key": sub["formula_key_u64"].astype(np.uint64),
                        }
                    )
                )

            # Head-to-head episode (:h2h_r2): Class-3B-filtered known-DB + W1-A R0-R2
            # For blind queries, use DONOR query's Class-3B-filtered known-DB shortlist (same donor spectrum!)
            if not is_blind:
                kn_raw = kn_by_dm.get((ds, mid), pd.DataFrame(columns=["key", "smiles", "formula_key"]))
                kn_trow = truth_by_qid[qid]
                kn_forms = C.tautomer_forms([str(kn_trow["truth_smiles_canon"])])
                kn_filt = filter_known_db_class3b(kn_raw, kn_forms, str(kn_trow["truth_key"]), tau=C.TAU)
            else:
                bm = blind_by_qid[qid]
                donor_mid = str(bm["donor_molecule_id"])
                donor_trow = truth_by_qid[int(bm["donor_query_id"])]
                kn_raw = kn_by_dm.get((ds, donor_mid), pd.DataFrame(columns=["key", "smiles", "formula_key"]))
                kn_forms = C.tautomer_forms([str(donor_trow["truth_smiles_canon"])])
                kn_filt = filter_known_db_class3b(kn_raw, kn_forms, str(donor_trow["truth_key"]), tau=C.TAU)

            u_base = u_base_by_q.get(qid, set())
            nov_r2 = q_df[q_df["round_found"] <= 2]
            if not is_blind and u_base:
                nov_r2 = nov_r2[~nov_r2["key"].astype(str).isin(u_base)]
            ep_h2h = f"{ds}:{mid}:{C.CONDITION}:h2h_r2"
            h2h_df = pd.concat(
                [
                    pd.DataFrame(
                        {
                            "episode_id": ep_h2h,
                            "key": kn_filt["key"].astype(str),
                            "smiles": kn_filt["smiles"].astype(str),
                            "formula_key": kn_filt["formula_key"].to_numpy(dtype=np.uint64),
                        }
                    ),
                    pd.DataFrame(
                        {
                            "episode_id": ep_h2h,
                            "key": nov_r2["key"].astype(str),
                            "smiles": nov_r2["smiles"].astype(str),
                            "formula_key": nov_r2["formula_key_u64"].astype(np.uint64),
                        }
                    ),
                ],
                ignore_index=True,
            ).drop_duplicates(["episode_id", "key"])
            if len(h2h_df) >= 2:
                ep_rows.append(
                    {
                        "episode_id": ep_h2h,
                        "dataset": ds,
                        "molecule_id": mid,
                        "condition": C.CONDITION,
                        "query_id": qid,
                        "truth_json": t_json,
                        "excluded_json": ex_json,
                    }
                )
                cand_parts.append(h2h_df)

        ep = pd.DataFrame(ep_rows)
        cands_ep = pd.concat(cand_parts, ignore_index=True)

        hides: dict[tuple[str, str], Path] = {}
        for ds in ep["dataset"].unique():
            hp = INPUTS / "evaluation_runs" / str(ds) / "up_to_3_spectra" / "hide_noref.parquet"
            if hp.is_file():
                hides[(str(ds), "noref")] = hp

        ana_info = AP.pack(
            ep,
            cands_ep,
            shortlist_keys=sl,
            answer_smiles=forms,
            spectra_of={d: pack / p for d, p in spectra3.items()},
            hide_of=hides,
            stem=pack / "anacross_sets",
            n_proc=min(MAX_CPU_WORKERS, int(a.processes)),
            ref_structs=REF_STRUCTS_PATH,
            ref_meta=REF_META_PATH,
            log=C.log,
        )
        recon_local = pack.parent / f"anacross_sets{a.tag}.recon.json"
        shutil.move(str(pack / "anacross_sets.recon.json"), str(recon_local))

        excl_by_q = {
            qkey: (extra_taut.get(qkey, set()) | set(tkeys_by_q[qkey]))
            for qkey in forms
        }
        leak_audit = audit_anacross_zero_leaks(
            pack / "anacross_sets.npz",
            recon_local,
            forms,
            excl_by_q,
            tau=C.TAU,
        )
        if not leak_audit["passed"]:
            raise SystemExit(f"AnaCross 4-way exclusion leak detected: {leak_audit}")

        round_iso_audit = verify_cumulative_round_isolation(recon_local, pool_with_u64)
        if not round_iso_audit["passed"]:
            raise SystemExit(f"Cumulative-round AnaCross isolation failed: {round_iso_audit}")
        bundles = ["anacross_sets.npz"]

    stages = [s for s in STAGES if s != "anacross" or bundles]
    rels = [r for r in MODEL_FILES if ("orth_anacross" not in r) or bundles]
    files = G.file_table(INPUTS, rels)
    missing_models = [f["rel"] for f in files if not f["exists"]]
    if missing_models:
        raise SystemExit(f"Missing model checkpoints in INPUTS: {missing_models}")

    plan = {
        "schema": SCHEMA,
        "stages": stages,
        "files": files,
        "spectra3": spectra3,
        "spectra16": spectra16,
        "spectra_counts": spec_counts,
        "anacross_bundles": bundles,
        "contains_answers": False,
        "n_queries": int(man_pool["query_id"].nunique()),
        "n_real_queries": int(man_pool.loc[~man_pool["is_blind_control"], "query_id"].nunique()),
        "n_blind_queries": int(man_pool.loc[man_pool["is_blind_control"], "query_id"].nunique()),
        "pool_rows": int(len(man_pool)),
        "parity_rows": int(len(par)),
        "manifest_rows": int(len(man)),
        "unique_smiles": int(man["smiles"].nunique()),
        "formula_key_dtype": str(man["formula_key"].dtype),
        "formula_keys_gt_int64_max": n_gt_int64,
        "parity_glacier_policy": "merge204060" if gnps_gl_ov is not None else "dev04_cube_default",
        "anacross": ana_info,
        "anacross_leak_audit": leak_audit,
        "cumulative_round_isolation": round_iso_audit,
        "ref_taut_exclusion": True,
        "manifest_columns": list(man.columns),
    }
    (pack / "plan.json").write_text(json.dumps(plan, indent=2, default=str) + "\n")

    uploads = []
    for p in sorted(pack.rglob("*")):
        if p.is_file():
            rel = p.relative_to(pack).as_posix()
            uploads.append(
                {
                    "local": str(p),
                    "dest": f"pack/{rel}",
                    "flat": flat_name(f"pack/{rel}"),
                    "bytes": p.stat().st_size,
                    "sha256": G.sha256_file(p),
                }
            )
    for f in files:
        uploads.append(
            {
                "local": str(INPUTS / f["rel"]),
                "dest": f"inputs/{f['rel']}",
                "flat": flat_name(f"inputs/{f['rel']}"),
                "bytes": f["bytes"],
                "sha256": f["sha256"],
            }
        )
    Path(a.uploads).parent.mkdir(parents=True, exist_ok=True)
    Path(a.uploads).write_text(json.dumps(uploads, indent=2) + "\n")

    summ = {
        k: plan[k]
        for k in (
            "schema",
            "n_queries",
            "n_real_queries",
            "n_blind_queries",
            "pool_rows",
            "parity_rows",
            "manifest_rows",
            "unique_smiles",
            "formula_key_dtype",
            "formula_keys_gt_int64_max",
            "stages",
            "contains_answers",
            "ref_taut_exclusion",
            "anacross_leak_audit",
            "cumulative_round_isolation",
        )
    }
    summ["upload_bytes"] = int(sum(u["bytes"] or 0 for u in uploads))
    summ["n_uploads"] = len(uploads)
    summ["anacross"] = {k: (ana_info or {}).get(k) for k in ("episodes", "contexts", "jobs", "units", "bundle_digest")}
    summ["seconds"] = round(time.time() - t0, 1)
    if guard is not None:
        guard.extra_receipt["anacross_leak_audit"] = leak_audit
        guard.extra_receipt["cumulative_round_isolation"] = round_iso_audit
    C.dump_json(RESULTS / f"rerank_pack{a.tag}.json", {**summ, "files": files})
    C.log(f"Built rerank pack {pack.name}: {json.dumps(summ)}")
    return summ


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scored", type=Path, default=W1A_ALL_SCORED)
    ap.add_argument("--truth", type=Path, default=W1A_TRUTH)
    ap.add_argument("--blind-map", type=Path, default=W1A_BLIND_MAP)
    ap.add_argument("--w1a-pack", type=Path, default=W1A_PACK_DIR)
    ap.add_argument("--excluded", type=Path, default=W1A_EXCLUDED)
    ap.add_argument("--limit", type=int, default=0, help="first N real queries only (for CPU smoke)")
    ap.add_argument("--max-rows-per-query", type=int, default=0, help="cap rows per query (for CPU smoke)")
    ap.add_argument("--parity-n", type=int, default=PARITY_N_DEFAULT)
    ap.add_argument("--gnps-known-glacier", type=Path, default=WORK / "gnps_known_glacier_merge204060.parquet")
    ap.add_argument("--no-anacross", action="store_true")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--pack", type=Path, default=PACK_DEFAULT)
    ap.add_argument("--uploads", type=Path, default=UPLOADS_DEFAULT)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    if a.processes > MAX_CPU_WORKERS:
        raise SystemExit(f"processes capped at {MAX_CPU_WORKERS}")

    guard_path = RESULTS / f"pack{a.tag}_read_guard.json"
    with ReadGuard(guard_path, script_name="rerank_pack.py") as rg:
        build_pack(a, guard=rg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
