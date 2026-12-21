"""Shared paths, SHA-256 helpers, RemoteReadGuard, non-sealed eval pack builder, and input integrity auditing."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.paths import OUT, ROOT  # noqa: E402

WORK = OUT / "w16_o6_big1d_lift"
RESULTS = ROOT / "pipeline" / "results" / "w16_o6_big1d_lift"

# Frozen read-only upstream inputs (NEVER modified by this module).
BIG1D_BUILD = Path("/home/dean/mass-spec-4-045659-w16-big1d-denovo-gen/build/w16_big1d_denovo_gen")
CKPT_FULL_DEFAULT = BIG1D_BUILD / "v3" / "colab" / "best_val_lift.pt"
CKPT_SLIM_DEFAULT = BIG1D_BUILD / "v3_divdec" / "inputs" / "ckpt_best_val_lift.pt"
CKPT_RECORD_DEFAULT = BIG1D_BUILD / "v3" / "colab" / "best_val_lift.record.json"
HEALTH_GATE_DEFAULT = BIG1D_BUILD / "v3" / "colab" / "health_gate_best_val_lift.json"
UPSTREAM_INPUTS_MANIFEST = BIG1D_BUILD / "v3_divdec" / "inputs" / "inputs_manifest.json"
UPSTREAM_EVAL_PACK = BIG1D_BUILD / "eval_pack_shipped_top3"
UPSTREAM_PRIORITY = BIG1D_BUILD / "v3_divdec" / "inputs" / "priority.json"
UPSTREAM_STAGES = BIG1D_BUILD / "v3_divdec" / "inputs" / "stages.json"
EVAL_TRUTH_DEFAULT = BIG1D_BUILD / "eval_truth.parquet"
CE_GEN_DIR_DEFAULT = BIG1D_BUILD / "v3_divdec" / "scored" / "shipped_top3" / "gen"

# Track O6's own clean non-sealed pack & manifests (0 sealed clusters).
EVAL_PACK_DEFAULT = WORK / "eval_pack_nonsealed"
PRIORITY_DEFAULT = WORK / "priority_nonsealed.json"
STAGES_DEFAULT = WORK / "stages.json"
INPUTS_MANIFEST_DEFAULT = WORK / "inputs_manifest_nonsealed.json"

W1A_BUILD_DEFAULT = Path("/home/dean/mass-spec/build/w16_w1a_glacier_search")
W1A_COHORT_DEFAULT = W1A_BUILD_DEFAULT / "cohort_124_truth.parquet"
EXCLUDED_KEYS_DEFAULT = WORK / "excluded_keys_1175.parquet"
EXCLUDED_KEYS_MANIFEST_DEFAULT = WORK / "excluded_keys_1175_manifest.json"
W1A_ANALYSIS_DEFAULT = ROOT / "pipeline" / "results" / "w16_w1a_glacier_search" / "w1a_l4_analysis.json"
FROZEN_DIR = ROOT / "legacy-pipeline" / "benchmark" / "frozen"
HELD_OUT_PATH = FROZEN_DIR / "final_slice_t1.txt"

MAX_CPU_WORKERS = 6
DEFAULT_SEED = 20261207
ORDER_SEED = 20261207
EVAL_UPLOAD_FILES = ("rows.parquet", "queries.parquet", "spectra.npz", "manifest.json")

FORBIDDEN_REMOTE_TOKENS = (
    "casmi",
    "sealed_1_3",
    "final_slice_t1",
    "eval_truth",
    "truth_",
    "answer",
    "cohort_124_truth",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_cpu_limits(n_threads: int = MAX_CPU_WORKERS) -> int:
    """Cap thread counts for shared-host compliance (<= 6 workers)."""
    n = max(1, min(int(n_threads), MAX_CPU_WORKERS))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = str(n)
    return n


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def dump_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, p)


class RemoteReadGuard:
    """Fail-closed path guard ensuring zero CASMI / sealed_1_3 / truth / held-out file reads."""

    def __init__(self, forbidden_tokens: Sequence[str] = FORBIDDEN_REMOTE_TOKENS):
        self.forbidden_tokens = tuple(t.lower() for t in forbidden_tokens)
        self.checked_paths: list[str] = []
        self.blocked_paths: list[str] = []
        self.casmi_files_read: int = 0
        self.sealed_1_3_read: int = 0

    def check(self, path: str | Path) -> Path:
        p = Path(path)
        s = str(p).lower()
        name = p.name.lower()
        for tok in self.forbidden_tokens:
            if tok in name or f"/{tok}" in s or f"\\{tok}" in s:
                self.blocked_paths.append(str(p))
                if "casmi" in tok:
                    self.casmi_files_read += 1
                if "sealed_1_3" in tok:
                    self.sealed_1_3_read += 1
                raise PermissionError(f"RemoteReadGuard blocked forbidden path ({tok!r}): {p}")
        self.checked_paths.append(str(p))
        return p

    def summary(self) -> dict[str, Any]:
        return {
            "n_checked_paths": len(self.checked_paths),
            "n_blocked_paths": len(self.blocked_paths),
            "casmi_files_read": self.casmi_files_read,
            "sealed_1_3_read": self.sealed_1_3_read,
        }


def load_held_out_ids(path: Path = HELD_OUT_PATH) -> set[str]:
    if not path.is_file():
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def load_protected_keys(frozen_dir: Path = FROZEN_DIR) -> set[str]:
    """Load all 579 protected held-out competition keys via `pipeline.evaluation.identity.load_protected()`."""
    from pipeline.evaluation import identity

    prot = identity.load_protected(frozen_dir)
    return {str(k) for k in prot.get("keys", []) if k}


def load_excluded_keys(
    excluded_parquet: Path = EXCLUDED_KEYS_DEFAULT,
    manifest_path: Path | None = None,
) -> tuple[dict[int, set[str]], set[int]]:
    """Fail-closed loader for per-query 4-way excluded competition keys (`query_id -> set[key]`, `covered_qids`).

    Requires BOTH the parquet and its manifest, verifies parquet SHA-256 against the manifest,
    and verifies every covered query's exact row count matches `per_query_counts` in the manifest.
    """
    p = Path(excluded_parquet)
    if not p.is_file():
        raise FileNotFoundError(f"Missing required 4-way excluded_keys parquet: {p}")
    man_p = Path(manifest_path) if manifest_path is not None else p.with_name(p.stem + "_manifest.json")
    if not man_p.is_file():
        raise FileNotFoundError(f"Missing required 4-way excluded_keys manifest: {man_p}")

    man = json.loads(man_p.read_text(encoding="utf-8"))
    exp_sha = man.get("parquet_sha256")
    if not isinstance(exp_sha, str) or len(exp_sha) != 64:
        raise ValueError(f"Exclusion manifest {man_p} missing valid 64-char parquet_sha256")
    actual_sha = sha256_file(p)
    if actual_sha != exp_sha:
        raise ValueError(f"Exclusion parquet SHA-256 mismatch ({p}): got {actual_sha}, expected {exp_sha}")

    covered = {int(q) for q in man.get("covered_query_ids", [])}
    if not covered:
        raise ValueError(f"Exclusion manifest {man_p} lists 0 covered_query_ids")
    per_q_expected = man.get("per_query_counts")
    if not isinstance(per_q_expected, dict):
        raise ValueError(f"Exclusion manifest {man_p} missing required per_query_counts map")

    df = pd.read_parquet(p)
    exp_total = int(man.get("n_excluded_pairs_total", -1))
    if len(df) != exp_total:
        raise ValueError(f"Exclusion parquet row count mismatch ({p}): got {len(df)}, expected {exp_total}")

    out: dict[int, set[str]] = {q: set() for q in covered}
    actual_counts: dict[int, int] = {q: 0 for q in covered}
    for qid, key in zip(df["query_id"].astype(int), df["key"].astype(str)):
        qi = int(qid)
        if qi not in out:
            raise ValueError(f"Exclusion parquet contains unexpected query_id={qi} not in manifest covered_query_ids")
        out[qi].add(key)
        actual_counts[qi] += 1

    for q in sorted(covered):
        if str(q) not in per_q_expected:
            raise ValueError(f"Exclusion manifest missing per_query_counts entry for query_id={q}")
        exp_c = int(per_q_expected[str(q)])
        if actual_counts[q] != exp_c or len(out[q]) != exp_c:
            raise ValueError(
                f"Exclusion row-count mismatch for query_id={q}: parquet has {actual_counts[q]} rows "
                f"({len(out[q])} unique), manifest expects {exp_c}"
            )
    return out, covered


def _index_fk_worker(
    tasks: list[tuple[list[tuple[str, str]], list[tuple[int, str, list[str]]]]],
) -> tuple[list[tuple[int, str]], list[tuple[int, str]], int]:
    """Worker: compute exact 4-way tautomer-safe T < 0.72 exclusions per formula_key batch from index.arrow."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    from pipeline.glacier_search import common as GC

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    unmasked_pairs: list[tuple[int, str]] = []
    masked_pairs: list[tuple[int, str]] = []
    n_masked_open = 0

    for cand_rows, q_specs in tasks:
        q_parsed = [
            (qid, tkey, [DataStructs.CreateFromBitString(bs) for bs in q_bstrs])
            for qid, tkey, q_bstrs in q_specs
        ]
        by_key: dict[str, list[str]] = {}
        for k, s in cand_rows:
            by_key.setdefault(k, []).append(s)

        bv_cache: dict[str, Any] = {}
        taut_bv_cache: dict[str, Any] = {}
        for k, smis in by_key.items():
            for s in smis:
                if s and s not in bv_cache:
                    m = Chem.MolFromSmiles(s)
                    bv_cache[s] = gen.GetFingerprint(m) if m is not None else None

        for qid, tkey, q_bvs in q_parsed:
            for k, smis in by_key.items():
                if k == tkey:
                    masked_pairs.append((qid, k))
                    continue
                max_t = 0.0
                for s in smis:
                    bv = bv_cache.get(s)
                    if bv is None or not q_bvs:
                        continue
                    tr = max(DataStructs.TanimotoSimilarity(bv, qb) for qb in q_bvs)
                    if tr > max_t:
                        max_t = tr
                    if max_t >= GC.TAU:
                        break
                    if tr >= 0.35:
                        if s not in taut_bv_cache:
                            forms = GC.tautomer_forms([s])
                            if len(forms) > 1:
                                tm = Chem.MolFromSmiles(forms[-1])
                                taut_bv_cache[s] = gen.GetFingerprint(tm) if tm is not None else None
                            else:
                                taut_bv_cache[s] = None
                        tbv = taut_bv_cache[s]
                        if tbv is not None:
                            tt = max(DataStructs.TanimotoSimilarity(tbv, qb) for qb in q_bvs)
                            if tt > max_t:
                                max_t = tt
                            if max_t >= GC.TAU:
                                break
                if max_t >= GC.TAU:
                    masked_pairs.append((qid, k))
                    n_masked_open += 1
                else:
                    unmasked_pairs.append((qid, k))

    return unmasked_pairs, masked_pairs, n_masked_open


def build_excluded_keys_1175(
    *,
    eval_pack_dir: Path = EVAL_PACK_DEFAULT,
    eval_truth_path: Path = EVAL_TRUTH_DEFAULT,
    out_parquet: Path = EXCLUDED_KEYS_DEFAULT,
    out_manifest: Path = EXCLUDED_KEYS_MANIFEST_DEFAULT,
    n_threads: int = MAX_CPU_WORKERS,
) -> dict[str, Any]:
    """Build COMPLETE 4-way tautomer-safe Class-3B (`T < 0.72`) excluded competition keys for ALL 1,175 non-sealed queries.

    Fail-closed on missing reference sources (requires ALL of `index.arrow`, `dev04_cube/base_candidates.parquet`,
    and `PLACER_CANDS`):
      1. Full `index.arrow` scan across every query's blind formulas (`tier3b`), computing exact 4-way
         tautomer-safe Morgan-2048 Tanimoto to truth and excluding every in-DB key with `T < 0.72` (keeping
         `truth_key` and `T >= 0.72` masked congeners UNEXCLUDED).
      2. Union with `PLACER_CANDS` (`:B_tier3b`, `is_novel == False`) and `dev04_cube/base_candidates.parquet`
         strictly outside `masked_keys`.
    """
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    from pipeline.big1d_lift import tokenizer as T
    from pipeline.formula import rules as FR
    from pipeline.formula_to_isomer.structures import competition_key as _comp_key
    from pipeline.glacier_search import common as GC

    RDLogger.DisableLog("rdApp.*")
    set_cpu_limits(n_threads)

    for src_name, src_p in (
        ("index.arrow", GC.INDEX_ARROW_PATH),
        ("dev04_cube/base_candidates.parquet", GC.DEV04_BASE_CANDS_PATH),
        ("PLACER_CANDS", GC.PLACER_CANDS),
    ):
        if not Path(src_p).is_file():
            raise FileNotFoundError(f"Required exclusion reference source missing ({src_name}): {src_p}")

    qdf = pd.read_parquet(Path(eval_pack_dir) / "queries.parquet")
    rdf = pd.read_parquet(Path(eval_pack_dir) / "rows.parquet")
    tdf = pd.read_parquet(eval_truth_path)
    meta = qdf.merge(tdf[["query_id", "truth_smiles"]], on="query_id", how="inner")
    if len(meta) != len(qdf):
        raise ValueError(f"eval_truth mismatch: {len(meta)} != {len(qdf)}")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    r3b = rdf[rdf["regime"] == "tier3b"]
    q_to_fks: dict[int, list[int]] = {}
    all_fks: set[int] = set()
    for r in r3b.itertuples(index=False):
        fks: list[int] = []
        for f in list(r.blind_formulas)[:3]:
            cnt = T.parse_formula(str(f))
            if cnt is not None:
                fk = int(FR.pack_keys(np.asarray([cnt], dtype=np.int64))[0])
                fks.append(fk)
                all_fks.add(fk)
        q_to_fks[int(r.query_id)] = fks

    fk_to_qspecs: dict[int, list[tuple[int, str, list[str]]]] = {}
    tkey_by_q: dict[int, str] = {}
    dm_by_q: dict[int, tuple[str, str]] = {}
    for r in meta.itertuples(index=False):
        qid = int(r.query_id)
        dm_by_q[qid] = (str(r.dataset), str(r.molecule_id))
        tsmi = str(r.truth_smiles)
        tkey = str(_comp_key(tsmi) or "")
        tkey_by_q[qid] = tkey
        t_forms = GC.tautomer_forms([tsmi])
        q_bstrs: list[str] = []
        for tf in t_forms:
            m = Chem.MolFromSmiles(tf)
            if m is not None:
                q_bstrs.append(gen.GetFingerprint(m).ToBitString())
        for fk in q_to_fks.get(qid, ()):
            fk_to_qspecs.setdefault(fk, []).append((qid, tkey, q_bstrs))

    idx_rows = GC.load_index_db_rows(all_fks)
    by_fk: dict[int, list[tuple[str, str]]] = {}
    for fk, k, s in idx_rows:
        by_fk.setdefault(int(fk), []).append((str(k), str(s)))

    fk_items = [(by_fk.get(fk, []), qspecs) for fk, qspecs in fk_to_qspecs.items() if by_fk.get(fk)]
    fk_items.sort(key=lambda x: -len(x[0]))
    w = max(1, min(int(n_threads), MAX_CPU_WORKERS))
    buckets: list[list[tuple[list[tuple[str, str]], list[tuple[int, str, list[str]]]]]] = [[] for _ in range(w)]
    for i, item in enumerate(fk_items):
        buckets[i % w].append(item)
    nonempty = [b for b in buckets if b]

    unmasked_by_q: dict[int, set[str]] = {int(q): set() for q in meta["query_id"].tolist()}
    masked_by_q: dict[int, set[str]] = {
        int(q): ({tkey_by_q[int(q)]} if tkey_by_q[int(q)] else set()) for q in meta["query_id"].tolist()
    }
    n_masked_kept_open = 0

    if len(nonempty) > 1:
        with ProcessPoolExecutor(max_workers=len(nonempty), mp_context=mp.get_context("spawn")) as pool:
            for u_pairs, m_pairs, n_m in pool.map(_index_fk_worker, nonempty):
                n_masked_kept_open += n_m
                for qid, k in u_pairs:
                    unmasked_by_q[qid].add(k)
                for qid, k in m_pairs:
                    masked_by_q[qid].add(k)
    elif nonempty:
        u_pairs, m_pairs, n_m = _index_fk_worker(nonempty[0])
        n_masked_kept_open += n_m
        for qid, k in u_pairs:
            unmasked_by_q[qid].add(k)
        for qid, k in m_pairs:
            masked_by_q[qid].add(k)

    mids = sorted(set(meta["molecule_id"].astype(str)))
    placer_by_dm: dict[tuple[str, str], set[str]] = {}
    c_pl = pq.read_table(
        GC.PLACER_CANDS,
        columns=["episode_id", "dataset", "molecule_id", "key", "is_novel"],
        filters=[("molecule_id", "in", mids)],
    ).to_pandas()
    c_pl = c_pl[c_pl["episode_id"].astype(str).str.endswith(":" + GC.CONDITION) & ~c_pl["is_novel"].astype(bool)]
    for r in c_pl.itertuples(index=False):
        placer_by_dm.setdefault((str(r.dataset), str(r.molecule_id)), set()).add(str(r.key))

    base_by_dm: dict[tuple[str, str], set[str]] = {}
    c_base = pq.read_table(
        GC.DEV04_BASE_CANDS_PATH,
        columns=["dataset", "molecule_id", "key"],
        filters=[("molecule_id", "in", mids)],
    ).to_pandas()
    for r in c_base.itertuples(index=False):
        base_by_dm.setdefault((str(r.dataset), str(r.molecule_id)), set()).add(str(r.key))

    rows: list[dict[str, Any]] = []
    per_query_counts: dict[str, int] = {}
    covered_sorted = sorted(unmasked_by_q.keys())
    for qid in covered_sorted:
        dm = dm_by_q[qid]
        masked = masked_by_q[qid]
        final_excl = (unmasked_by_q[qid] | placer_by_dm.get(dm, set()) | base_by_dm.get(dm, set())) - masked
        per_query_counts[str(qid)] = len(final_excl)
        for k in sorted(final_excl):
            rows.append({"query_id": qid, "key": k})

    excl_df = pd.DataFrame(rows, columns=["query_id", "key"])
    out_parquet = Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    excl_df.to_parquet(out_parquet, index=False)

    counts_arr = np.asarray(list(per_query_counts.values()), dtype=np.int64)
    manifest = {
        "schema_version": "w16_o6_excluded_keys_1175/v2",
        "eval_pack_dir": str(eval_pack_dir),
        "sources": {
            "index_arrow": str(GC.INDEX_ARROW_PATH),
            "dev04_base_candidates": str(GC.DEV04_BASE_CANDS_PATH),
            "placer_cands": str(GC.PLACER_CANDS),
        },
        "index_arrow_rows_scanned": int(len(idx_rows)),
        "unique_blind_formula_keys": int(len(all_fks)),
        "parquet_path": str(out_parquet),
        "parquet_sha256": sha256_file(out_parquet),
        "n_covered_queries": len(covered_sorted),
        "n_queries_with_nonzero_exclusions": int(np.sum(counts_arr > 0)),
        "n_excluded_pairs_total": int(len(excl_df)),
        "n_masked_cluster_keys_kept_open": int(n_masked_kept_open),
        "median_excluded_per_query": float(np.median(counts_arr)) if len(counts_arr) else 0.0,
        "covered_query_ids": covered_sorted,
        "per_query_counts": per_query_counts,
    }
    dump_json(out_manifest, manifest)
    return manifest


def build_nonsealed_eval_pack(
    *,
    src_pack_dir: Path = UPSTREAM_EVAL_PACK,
    src_priority_path: Path = UPSTREAM_PRIORITY,
    src_stages_path: Path = UPSTREAM_STAGES,
    src_inputs_manifest: Path = UPSTREAM_INPUTS_MANIFEST,
    ckpt_slim_path: Path = CKPT_SLIM_DEFAULT,
    ckpt_full_path: Path = CKPT_FULL_DEFAULT,
    out_pack_dir: Path = EVAL_PACK_DEFAULT,
    out_priority_path: Path = PRIORITY_DEFAULT,
    out_stages_path: Path = STAGES_DEFAULT,
    out_manifest_path: Path = INPUTS_MANIFEST_DEFAULT,
) -> dict[str, Any]:
    """Derive a clean non-sealed eval pack (0 `cluster_is_sealed` queries) without modifying upstream files."""
    from pipeline.evaluation.boardsim_ac_data import cluster_is_sealed

    src_pack_dir = Path(src_pack_dir)
    out_pack_dir = Path(out_pack_dir)
    out_pack_dir.mkdir(parents=True, exist_ok=True)

    src_man = json.loads((src_pack_dir / "manifest.json").read_text(encoding="utf-8"))
    qdf = pd.read_parquet(src_pack_dir / "queries.parquet")
    rdf = pd.read_parquet(src_pack_dir / "rows.parquet")
    z = np.load(src_pack_dir / "spectra.npz", allow_pickle=False)
    mz, it, off, meta, prec = z["mz"], z["it"], z["off"], z["meta"], z["prec"]

    sealed_mask = qdf["cluster_id"].astype(str).map(cluster_is_sealed)
    n_sealed = int(sealed_mask.sum())
    sealed_by_ds = {str(k): int(v) for k, v in qdf.loc[sealed_mask, "dataset"].value_counts().items()}

    q_keep = qdf.loc[~sealed_mask].reset_index(drop=True)
    keep_qids = set(int(q) for q in q_keep["query_id"].tolist())
    r_keep = rdf[rdf["query_id"].isin(keep_qids)].reset_index(drop=True).copy()

    # Compact spectra.npz so ONLY spectra belonging to non-sealed queries are included.
    used_sids: list[int] = []
    seen_sids: set[int] = set()
    for row in r_keep.itertuples(index=False):
        for s in list(row.spec_ids):
            si = int(s)
            if si >= 0 and si not in seen_sids:
                seen_sids.add(si)
                used_sids.append(si)
        bs = int(row.best_spec)
        if bs >= 0 and bs not in seen_sids:
            seen_sids.add(bs)
            used_sids.append(bs)
    used_sids.sort()
    sid_map = {old: new for new, old in enumerate(used_sids)}

    r_keep["spec_ids"] = [np.asarray([sid_map[int(s)] for s in list(xs) if int(s) in sid_map], dtype=np.int64) for xs in r_keep["spec_ids"]]
    r_keep["best_spec"] = [sid_map.get(int(bs), -1) for bs in r_keep["best_spec"]]

    new_mzs, new_its, new_metas, new_precs = [], [], [], []
    new_off = np.zeros(len(used_sids) + 1, dtype=np.int64)
    for idx, old_sid in enumerate(used_sids):
        a, b = int(off[old_sid]), int(off[old_sid + 1])
        new_mzs.append(mz[a:b])
        new_its.append(it[a:b])
        new_metas.append(meta[old_sid])
        new_precs.append(prec[old_sid])
        new_off[idx + 1] = new_off[idx] + (b - a)

    np.savez(
        out_pack_dir / "spectra.npz",
        mz=np.concatenate(new_mzs).astype(np.float32) if new_mzs else np.zeros(0, np.float32),
        it=np.concatenate(new_its).astype(np.float32) if new_its else np.zeros(0, np.float32),
        off=new_off,
        meta=np.asarray(new_metas, dtype=np.int64).reshape(-1, 6),
        prec=np.asarray(new_precs, dtype=np.float64),
    )
    q_keep.to_parquet(out_pack_dir / "queries.parquet", index=False)
    r_keep.to_parquet(out_pack_dir / "rows.parquet", index=False)

    pack_files = {}
    for fn in ("queries.parquet", "rows.parquet", "spectra.npz"):
        fp = out_pack_dir / fn
        pack_files[fn] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}

    pack_manifest = {
        "schema_version": "w16_o6_nonsealed_eval_pack/v1",
        "formula_order": src_man.get("formula_order", "shipped_formula_llr_fix3"),
        "derived_from": str(src_pack_dir),
        "n_queries": int(len(q_keep)),
        "n_rows": int(len(r_keep)),
        "n_spectra": int(len(used_sids)),
        "sealed_clusters_removed": n_sealed,
        "sealed_removed_by_dataset": sealed_by_ds,
        "dataset_counts": {str(k): int(v) for k, v in q_keep["dataset"].value_counts().items()},
        "files": pack_files,
        "contains_answers": False,
        "casmi_files_read": 0,
        "sealed_1_3_rows_selected": 0,
    }
    dump_json(out_pack_dir / "manifest.json", pack_manifest)

    # Filter priority.json to non-sealed queries (preserving order) and copy stages.json
    src_prio = json.loads(Path(src_priority_path).read_text(encoding="utf-8"))
    prio_nonsealed = [int(q) for q in src_prio if int(q) in keep_qids]
    dump_json(out_priority_path, prio_nonsealed)

    stages_obj = json.loads(Path(src_stages_path).read_text(encoding="utf-8"))
    dump_json(out_stages_path, stages_obj)

    # Build Track O6's authoritative inputs_manifest_nonsealed.json (verifying upstream ckpt hashes first)
    up_man = json.loads(Path(src_inputs_manifest).read_text(encoding="utf-8"))
    up_lift = up_man["ckpts"]["best_val_lift"]
    full_sha = sha256_file(ckpt_full_path)
    slim_sha = sha256_file(ckpt_slim_path)
    if full_sha != up_lift["source_sha256"]:
        raise ValueError(f"Full checkpoint SHA-256 mismatch: {full_sha} != {up_lift['source_sha256']}")
    if slim_sha != up_lift["slim_ckpt"]["sha256"]:
        raise ValueError(f"Slim checkpoint SHA-256 mismatch: {slim_sha} != {up_lift['slim_ckpt']['sha256']}")

    inputs_manifest = {
        "schema_version": "w16_o6_nonsealed_inputs/v1",
        "ckpts": {
            "best_val_lift": {
                "source": str(ckpt_full_path),
                "source_sha256": full_sha,
                "step": int(up_lift["step"]),
                "slim_ckpt": {
                    "path": str(ckpt_slim_path),
                    "bytes": ckpt_slim_path.stat().st_size,
                    "sha256": slim_sha,
                },
            }
        },
        "priority": {
            "path": str(out_priority_path),
            "sha256": sha256_file(out_priority_path),
            "n_total": len(prio_nonsealed),
            "n_sealed_removed": len(src_prio) - len(prio_nonsealed),
        },
        "stages": {
            "path": str(out_stages_path),
            "sha256": sha256_file(out_stages_path),
            "stages": stages_obj,
        },
        "packs": {
            "nonsealed_shipped_top3": {
                "path": str(out_pack_dir),
                "n_queries": int(len(q_keep)),
                "sealed_clusters_removed": n_sealed,
                "files": {fn: sha256_file(out_pack_dir / fn) for fn in EVAL_UPLOAD_FILES},
            }
        },
    }
    dump_json(out_manifest_path, inputs_manifest)
    return inputs_manifest


def audit_checkpoint_and_inputs(
    *,
    record_path: Path = CKPT_RECORD_DEFAULT,
    health_gate_path: Path = HEALTH_GATE_DEFAULT,
    ckpt_full_path: Path = CKPT_FULL_DEFAULT,
    ckpt_slim_path: Path = CKPT_SLIM_DEFAULT,
    inputs_manifest_path: Path = INPUTS_MANIFEST_DEFAULT,
    eval_pack_dir: Path = EVAL_PACK_DEFAULT,
    held_out_path: Path = HELD_OUT_PATH,
    verify_tensor_equality: bool = False,
) -> dict[str, Any]:
    """Run model_health.py, verify checkpoint SHA-256s, and audit eval_pack for 0 CASMI / 0 cluster_is_sealed / 0 held-out."""
    from pipeline.evaluation.boardsim_ac_data import cluster_is_sealed

    guard = RemoteReadGuard()
    guard.check(record_path)
    guard.check(ckpt_full_path)
    guard.check(ckpt_slim_path)
    guard.check(eval_pack_dir)

    if not Path(inputs_manifest_path).is_file():
        raise FileNotFoundError(f"Missing inputs manifest: {inputs_manifest_path}")
    iman = json.loads(Path(inputs_manifest_path).read_text(encoding="utf-8"))

    # 1. Run pipeline/model_health.py
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(record_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    rec = json.loads(Path(record_path).read_text(encoding="utf-8"))
    health_pass = proc.returncode == 0 and proc.stdout.strip().startswith("PASS")
    cond_norms = rec.get("conditioning_norms", {})
    zero_cond = [k for k, v in cond_norms.items() if float(v) <= 0.0]
    min_rel_l2 = min((float(v) for v in rec.get("rel_l2", {}).values()), default=0.0)
    health_gate = json.loads(Path(health_gate_path).read_text(encoding="utf-8")) if Path(health_gate_path).is_file() else {}

    # 2. Verify SHA-256s against inputs manifest (fail-closed)
    full_sha = sha256_file(ckpt_full_path)
    slim_sha = sha256_file(ckpt_slim_path)
    iman_lift = iman.get("ckpts", {}).get("best_val_lift", {})
    full_sha_matches_manifest = bool(iman_lift.get("source_sha256")) and (full_sha == iman_lift.get("source_sha256"))
    slim_sha_matches_manifest = bool(iman_lift.get("slim_ckpt", {}).get("sha256")) and (
        slim_sha == iman_lift.get("slim_ckpt", {}).get("sha256")
    )

    tensor_audit: dict[str, Any] = {"checked": False}
    if verify_tensor_equality:
        import torch

        c_full = torch.load(ckpt_full_path, map_location="cpu", weights_only=False)
        c_slim = torch.load(ckpt_slim_path, map_location="cpu", weights_only=True)
        m_full, m_slim = c_full["model"], c_slim["model"]
        assert set(m_full.keys()) == set(m_slim.keys()), "full vs slim model key mismatch"
        max_diff = max((m_full[k].float() - m_slim[k].float()).abs().max().item() for k in m_full)
        tensor_audit = {
            "checked": True,
            "n_tensors": len(m_full),
            "full_step": int(c_full["step"]),
            "slim_step": int(c_slim["step"]),
            "slim_records_source_sha256": c_slim.get("source_sha256") == full_sha,
            "max_abs_diff": float(max_diff),
        }

    # 3. Audit eval_pack using real `cluster_is_sealed` + CASMI + held-out + manifest SHA-256s
    man_path = Path(eval_pack_dir) / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing eval pack manifest: {man_path}")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    pack_sha_ok = True
    pack_files: dict[str, dict[str, Any]] = {}
    pack_man_hashes = iman.get("packs", {}).get("nonsealed_shipped_top3", {}).get("files", {})
    for fn in EVAL_UPLOAD_FILES:
        fp = Path(eval_pack_dir) / fn
        guard.check(fp)
        h = sha256_file(fp)
        expected = man.get("files", {}).get(fn, {}).get("sha256") if fn != "manifest.json" else pack_man_hashes.get("manifest.json")
        ok = bool(expected) and (h == expected)
        if not ok:
            pack_sha_ok = False
        pack_files[fn] = {"bytes": fp.stat().st_size, "sha256": h, "matches_manifest": ok}

    qdf = pd.read_parquet(Path(eval_pack_dir) / "queries.parquet")
    rdf = pd.read_parquet(Path(eval_pack_dir) / "rows.parquet")
    held_out = load_held_out_ids(held_out_path)
    prot_keys = load_protected_keys(held_out_path.parent)
    mids = set(qdf["molecule_id"].astype(str))
    cids = set(qdf["cluster_id"].astype(str)) if "cluster_id" in qdf.columns else set()
    datasets = sorted(str(d) for d in qdf["dataset"].unique())
    folds = sorted(str(f) for f in qdf["fold"].unique())
    casmi_rows = int(sum(1 for d in qdf["dataset"].astype(str) if "casmi" in d.lower()))
    sealed_dataset_rows = int(sum(1 for d in qdf["dataset"].astype(str) if "sealed" in d.lower()))
    sealed_cluster_mask = qdf["cluster_id"].astype(str).map(cluster_is_sealed) if "cluster_id" in qdf.columns else pd.Series(dtype=bool)
    sealed_cluster_rows = int(sealed_cluster_mask.sum())
    held_out_overlap_mol = len(mids & held_out)
    held_out_overlap_cluster = len(cids & held_out)
    forbidden_cols = [
        c for c in list(qdf.columns) + list(rdf.columns)
        if any(tok in str(c).lower() for tok in ("truth", "answer", "smiles", "ik14"))
    ]

    leak_audit_pass = (
        man.get("contains_answers") is False
        and int(man.get("casmi_files_read", -1)) == 0
        and int(man.get("sealed_1_3_rows_selected", -1)) == 0
        and casmi_rows == 0
        and sealed_dataset_rows == 0
        and sealed_cluster_rows == 0
        and held_out_overlap_mol == 0
        and held_out_overlap_cluster == 0
        and len(forbidden_cols) == 0
        and pack_sha_ok
    )

    return {
        "schema_version": "w16_o6_model_health_and_leak_audit/v2",
        "pass": bool(
            health_pass
            and len(zero_cond) == 0
            and full_sha_matches_manifest
            and slim_sha_matches_manifest
            and leak_audit_pass
            and (not verify_tensor_equality or tensor_audit.get("max_abs_diff", 1.0) == 0.0)
        ),
        "model_health": {
            "pass": health_pass,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "global_step": int(rec.get("global_step", -1)),
            "n_params": int(rec.get("n_params", -1)),
            "min_rel_l2": min_rel_l2,
            "n_conditioning_norms": len(cond_norms),
            "zero_conditioning_norms": zero_cond,
            "conditioning_norms": cond_norms,
            "val_smiles_ce": float(rec.get("metrics", {}).get("val_smiles_ce", float("nan"))),
            "val_smiles_ce_spectrum_blind": float(rec.get("metrics", {}).get("val_smiles_ce_spectrum_blind", float("nan"))),
            "val_spectrum_lift_nats": float(rec.get("metrics", {}).get("val_spectrum_lift_nats", float("nan"))),
            "health_gate_pass": bool(health_gate.get("pass", False)),
            "casmi_files_read": int(rec.get("casmi_files_read", 0)),
        },
        "checkpoints": {
            "full_path": str(ckpt_full_path),
            "full_bytes": ckpt_full_path.stat().st_size,
            "full_sha256": full_sha,
            "full_matches_inputs_manifest": full_sha_matches_manifest,
            "slim_path": str(ckpt_slim_path),
            "slim_bytes": ckpt_slim_path.stat().st_size,
            "slim_sha256": slim_sha,
            "slim_matches_inputs_manifest": slim_sha_matches_manifest,
            "tensor_equality": tensor_audit,
        },
        "eval_pack_leak_audit": {
            "pass": leak_audit_pass,
            "eval_pack_dir": str(eval_pack_dir),
            "formula_order": man.get("formula_order"),
            "contains_answers": man.get("contains_answers"),
            "n_queries": int(len(qdf)),
            "n_rows": int(len(rdf)),
            "datasets": datasets,
            "dataset_counts": {str(k): int(v) for k, v in qdf["dataset"].value_counts().items()},
            "folds": folds,
            "casmi_rows": casmi_rows,
            "sealed_dataset_rows": sealed_dataset_rows,
            "sealed_cluster_rows": sealed_cluster_rows,
            "sealed_clusters_removed_at_build": int(man.get("sealed_clusters_removed", 0)),
            "protected_keys_loaded": len(prot_keys),
            "held_out_final_slice_t1_size": len(held_out),
            "held_out_overlap_molecule_id": held_out_overlap_mol,
            "held_out_overlap_cluster_id": held_out_overlap_cluster,
            "forbidden_columns": forbidden_cols,
            "manifest_casmi_files_read": int(man.get("casmi_files_read", -1)),
            "manifest_sealed_1_3_rows_selected": int(man.get("sealed_1_3_rows_selected", -1)),
            "files": pack_files,
        },
        "read_guard": guard.summary(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build non-sealed eval pack & run health/leak audit for Track O6.")
    ap.add_argument("cmd", choices=("build-nonsealed-pack", "build-excluded-keys", "audit"))
    ap.add_argument("--verify-tensors", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "build-nonsealed-pack":
        res = build_nonsealed_eval_pack()
        print(
            f"BUILT non-sealed pack: {res['packs']['nonsealed_shipped_top3']['n_queries']} queries "
            f"({res['packs']['nonsealed_shipped_top3']['sealed_clusters_removed']} sealed removed), "
            f"priority={res['priority']['n_total']}",
            flush=True,
        )
        if args.out_json:
            dump_json(args.out_json, res)
    elif args.cmd == "build-excluded-keys":
        res = build_excluded_keys_1175()
        print(
            f"BUILT 4-way excluded_keys: {res['n_covered_queries']} queries covered, "
            f"{res['n_queries_with_nonzero_exclusions']} nonzero, "
            f"{res['n_excluded_pairs_total']:,} pairs",
            flush=True,
        )
        if args.out_json:
            dump_json(args.out_json, res)
    else:
        res = audit_checkpoint_and_inputs(verify_tensor_equality=args.verify_tensors)
        if args.out_json:
            dump_json(args.out_json, res)
        print(
            f"AUDIT PASS={res['pass']} sealed_cluster_rows={res['eval_pack_leak_audit']['sealed_cluster_rows']} "
            f"n_queries={res['eval_pack_leak_audit']['n_queries']}",
            flush=True,
        )
        if not res["pass"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
