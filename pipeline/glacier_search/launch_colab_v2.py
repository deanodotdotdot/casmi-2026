"""W1-A v2 Colab GPU Pack Builder & Launcher (STOPPED at 0.0 CU until pre-GPU audit PASS).

Usage:
    # Build leak-free 144-query pack (0 answer labels, 4-way T<0.72 AnaCross exclusion) + dry-run (0.0 CU):
    .venv/bin/python -I pipeline/glacier_search/launch_colab_v2.py --build-pack --dry-run

    # Launch on Colab L4/A100 ONLY after fresh read-only reviewer PASS:
    .venv/bin/python -I pipeline/glacier_search/launch_colab_v2.py \
        --confirm-gpu-spend --reviewer-pass-record <file with VERDICT: PASS and audited commit>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.glacier_search import v2_engine as E  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

SESSION = "w16-w1a-v2-search"
PEER_SESSIONS = (
    "w16-w1a-glacier-search",
    "w16-w1a-rerank",
    "w16-haystack-recog",
    "w16-w1b-core-3piece",
    "w16b-z7-verifier",
    "w16-big1d-dn3-div",
    "w16-big1d-dn3",
    "w16-c3-placer-p4",
    "w16-c3-sub1-live",
)
GPUS = ("L4", "A100")
CU_CAP_DEFAULT = 12.0
CU_CAP_MAX = 16.0
MIN_CU_BALANCE_GUARD = 150.0
MAX_ACTIVE_SESSIONS = 6
TIMEOUT_MARGIN = 1.3
REMOTE_STOP_MARGIN_S = 600
REMOTE = "/content/w1a_v2"
JOB_PREFIX = "/content/job/w16_w1a_v2_search"

V1_PACK_DIR = INPUTS / "w16_w1a_glacier_search" / "w1a_gpu_pack"
V1_TRUTH_PATH = INPUTS / "w16_w1a_glacier_search" / "cohort_124_truth.parquet"
V1_BLIND_MAP_PATH = INPUTS / "w16_w1a_glacier_search" / "blind_control_map.json"

WORK_V2 = OUT / "w16_w1a_v2_search"
RESULTS_V2 = ROOT / "pipeline" / "results" / "w16_w1a_v2_search"
PACK_DEFAULT = WORK_V2 / "w1a_v2_gpu_pack"
UPLOADS_DEFAULT = WORK_V2 / "w1a_v2_uploads.json"

CODE_DIRS = (
    "pipeline/glacier_search",
    "pipeline/tier1_fast",
    "pipeline/fast_chem",
    "pipeline/c3_placer",
    "pipeline/subformula_ranker",
    "pipeline/flare",
    "pipeline/orth_anacross",
)
CODE_FILES = (
    "pipeline/gpu_accel.py",
    "pipeline/amp_utils.py",
    "pipeline/multi_gpu.py",
    "pipeline/evaluation/__init__.py",
    "pipeline/evaluation/orthogonal_scorecard.py",
    "pipeline/results/combiner_v2/combiner_v2.json",
)
GATED_PATHS = (
    "pipeline/glacier_search/v2_engine.py",
    "pipeline/glacier_search/v2_remote.py",
    "pipeline/glacier_search/launch_colab_v2.py",
    "pipeline/tier1_fast",
    "pipeline/fast_chem",
    "pipeline/gpu_accel.py",
)

# Conservative rate projections for 144 queries x ~950 rows/query (~136,800 rows) + Phase-2 FLARE v1 + AnaCross:
#   - Tier-1 C++20/OpenMP + Tier1FastScorer: ~1.2 s/query (10x faster than v1's 11.5 s/query!)
#   - Phase-1 GPU (GLACIER v2 + FLARE v2 + W13-C1, 2 rounds): ~0.011 s/row on L4, ~0.007 s/row on A100
#   - Phase-2 GPU (FLARE v1 + 2-seed AnaCross): ~300 s on L4, ~200 s on A100
RATES = {
    "L4": {"cpu_s_per_query": 1.5, "gpu_s_per_row": 0.011, "phase2_s": 360.0, "overhead_s": 1200.0},
    "A100": {"cpu_s_per_query": 1.2, "gpu_s_per_row": 0.007, "phase2_s": 240.0, "overhead_s": 1200.0},
}
RATE_SOURCES = {
    "L4": "W1-A v2 C++20/OpenMP Tier-1 (~1.5s/q) + L4 FP16 GLACIER+FLAREv2+W13 (0.011s/row) + Phase-2 FLAREv1+AnaCross (360s)",
    "A100": "W1-A v2 C++20/OpenMP Tier-1 (~1.2s/q) + A100 FP16 GLACIER+FLAREv2+W13 (0.007s/row) + Phase-2 FLAREv1+AnaCross (240s)",
}
VERDICT_LINE = r"^(?:\s*(?:@[\w.-]+|\[[\w -]+\]|[^\w\s@\[]+))*\s*VERDICT:\s*{}\b"


def check_session(name: str) -> str:
    s = str(name).strip()
    if s in PEER_SESSIONS:
        raise SystemExit(f"refusing a peer Colab session name: {s}")
    if not (s == SESSION or re.fullmatch(re.escape(SESSION) + r"-[a-z0-9]{1,12}", s)):
        raise SystemExit(f"refusing session {s!r}: must be {SESSION!r} or {SESSION}-<suffix>")
    return s


def check_review(path: Path | None, *, root: Path = ROOT) -> dict[str, Any]:
    if path is None or not Path(path).is_file():
        raise SystemExit("a GPU run needs --reviewer-pass-record <file> (pre-GPU reviewer record)")
    text = Path(path).read_text(errors="replace")
    if not re.search(VERDICT_LINE.format("PASS"), text, flags=re.M):
        raise SystemExit(f"{path}: no 'VERDICT: PASS' line")
    if re.search(VERDICT_LINE.format("BLOCKED"), text, flags=re.M):
        raise SystemExit(f"{path}: the record also says BLOCKED")
    git = ["git", "--no-optional-locks", "-C", str(root)]
    for sha in dict.fromkeys(re.findall(r"\b[0-9a-f]{8,40}\b", text)):
        r = subprocess.run([*git, "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"], capture_output=True, text=True)
        if r.returncode != 0:
            continue
        full = r.stdout.strip()
        d = subprocess.run([*git, "diff", "--quiet", full, "HEAD", "--", *GATED_PATHS])
        dirty = subprocess.run([*git, "diff", "--quiet", "HEAD", "--", *GATED_PATHS])
        if d.returncode == 0 and dirty.returncode == 0:
            return {"record": str(path), "commit": full, "sha256": C.sha256_file(Path(path))}
    raise SystemExit(f"{path}: no audited commit whose gated paths match clean HEAD")


def build_v2_pack(
    *,
    v1_pack_dir: Path = V1_PACK_DIR,
    truth_path: Path = V1_TRUTH_PATH,
    blind_map_path: Path = V1_BLIND_MAP_PATH,
    out_pack: Path = PACK_DEFAULT,
    uploads_path: Path = UPLOADS_DEFAULT,
    read_guard_out: Path | None = None,
    include_anacross: bool = True,
) -> dict[str, Any]:
    """Build leak-free `w1a_v2_gpu_pack` reusing `w1a_gpu_pack` + strict 4-way T<0.72 AnaCross exclusions."""
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.isomer_rank.reference import Reference
    from pipeline.orth_anacross import prod_scorer as AP
    from pipeline.orth_anacross import retrieval as R

    t0 = time.perf_counter()
    rg = E.ReadGuard(allow_protected_file=False)
    out_pack = Path(out_pack)
    out_pack.mkdir(parents=True, exist_ok=True)

    # 1. Copy base leak-free pack files from w1a_gpu_pack
    base_files = (
        "queries.parquet",
        "seeds_round0.parquet",
        "excluded_keys.parquet",
        "protected_keys.txt",
        "spectra3_enveda_natural_products.parquet",
        "spectra3_gnps_timstof_stress.parquet",
        "spectra16_enveda_natural_products.parquet",
        "spectra16_gnps_timstof_stress.parquet",
    )
    for fname in base_files:
        src = rg.check(v1_pack_dir / fname, kind="v1_pack_file")
        if not src.is_file():
            raise FileNotFoundError(f"Missing base pack file: {src}")
        shutil.copy2(src, out_pack / fname)

    v1_plan = json.loads(rg.check(v1_pack_dir / "plan.json", kind="v1_plan").read_text())
    if v1_plan.get("contains_answers") is not False:
        raise RuntimeError("Base v1 pack must have contains_answers: false")

    queries_df = pd.read_parquet(out_pack / "queries.parquet")
    excl_df = pd.read_parquet(out_pack / "excluded_keys.parquet")
    truth_df = pd.read_parquet(rg.check(truth_path, kind="local_truth_only"))
    blind_map = json.loads(rg.check(blind_map_path, kind="local_blind_map").read_text())

    # 2. Strict 4-way tautomer-safe T < 0.72 F7-AnaCross relative exclusion + noref hides
    anacross_audit: dict[str, Any] = {"checked": False}
    if include_anacross:
        ref_structs_path = rg.check(INPUTS / E.ANACROSS_REF_STRUCTS_REL, kind="anacross_ref_structs")
        taut_fp_path = rg.check(C.Z7_REF_STRUCTS_TAUT_FP, kind="anacross_ref_taut_fp")
        rs = R.RefStructs.from_parquet(ref_structs_path)
        taut_fp = np.load(taut_fp_path, mmap_mode="r")
        if taut_fp.shape != rs.fp.shape:
            raise RuntimeError(f"ref_structs_taut_fp shape {taut_fp.shape} != rs.fp shape {rs.fp.shape}")
        taut_pop = np.bitwise_count(taut_fp).sum(axis=1, dtype=np.int64)
        rs_pop = rs.pop

        excl_ubase_by_q: dict[int, set[str]] = {}
        for r in excl_df.itertuples(index=False):
            excl_ubase_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

        truth_by_q = {int(r.query_id): r._asdict() for r in truth_df.itertuples(index=False)}
        blind_to_target = {int(bm["blind_query_id"]): int(bm["target_query_id"]) for bm in blind_map}

        excl_rows: list[tuple[int, str]] = []
        n_total_congeners = 0
        n_leaks_after_exclusion = 0
        taut_only_caught = 0

        for qrow in queries_df.itertuples(index=False):
            qid = int(qrow.query_id)
            target_qid = blind_to_target.get(qid, qid)
            trow = truth_by_q.get(target_qid)
            names: set[str] = set(excl_ubase_by_q.get(qid, set()))
            if trow is not None:
                tkey = str(trow["truth_key"])
                tsmi = str(trow["truth_smiles_canon"])
                names.add(tkey)
                ans_forms = C.tautomer_forms([tsmi])
                ans_fps: list[np.ndarray] = []
                for af in ans_forms:
                    fp = C.packed_morgan2048(af)
                    if fp is not None:
                        ans_fps.append(fp)
                # Also add stereo-free ik14s of all answer tautomer forms
                from rdkit import Chem, RDLogger

                RDLogger.DisableLog("rdApp.*")
                for af in ans_forms:
                    m = Chem.MolFromSmiles(af)
                    if m is not None:
                        ik = Chem.MolToInchiKey(m)
                        if ik and len(ik) >= 14:
                            names.add(ik[:14])
                if not ans_fps:
                    raise RuntimeError(f"Could not compute answer FP for query {qid}")

                hit_raw = np.zeros(len(rs), dtype=bool)
                hit_taut = np.zeros(len(rs), dtype=bool)
                for qfp in ans_fps:
                    pq = int(np.bitwise_count(qfp).sum())
                    inter_r = np.bitwise_count(rs.fp & qfp[None, :]).sum(axis=1, dtype=np.int64)
                    union_r = rs_pop + pq - inter_r
                    t_r = np.where(union_r > 0, inter_r / np.maximum(union_r, 1), 0.0)
                    hit_raw |= t_r >= C.TAU

                    inter_t = np.bitwise_count(taut_fp & qfp[None, :]).sum(axis=1, dtype=np.int64)
                    union_t = taut_pop + pq - inter_t
                    t_t = np.where(union_t > 0, inter_t / np.maximum(union_t, 1), 0.0)
                    hit_taut |= t_t >= C.TAU

                hit_4way = hit_raw | hit_taut
                taut_only_caught += int((hit_taut & ~hit_raw).sum())
                cong_idx = np.flatnonzero(hit_4way)
                n_total_congeners += int(len(cong_idx))
                for idx_r in cong_idx:
                    names.add(str(rs.keys[idx_r]))
                    if rs.ik14[idx_r]:
                        names.add(str(rs.ik14[idx_r]))

                # Verify 0 leaks: NO unexcluded ref row may have 4-way T >= 0.72 or match truth_key
                excl_mask = np.zeros(len(rs), dtype=bool)
                ex_rows = rs.rows_of_names(names)
                if len(ex_rows):
                    excl_mask[ex_rows] = True
                leaks = int((hit_4way & ~excl_mask).sum())
                if leaks > 0:
                    n_leaks_after_exclusion += leaks

            for nm in sorted(x for x in names if x):
                excl_rows.append((qid, nm))

        if n_leaks_after_exclusion != 0:
            raise RuntimeError(f"4-way T<0.72 AnaCross audit failed with {n_leaks_after_exclusion} leaks!")

        ex_out_df = pd.DataFrame(excl_rows, columns=["query_id", "name"])
        ex_out_df.to_parquet(out_pack / "anacross_excluded_ref_keys.parquet", index=False)

        # Build noref hides per query
        reference = Reference(REFERENCE_DIR)
        hide_rows: list[tuple[int, int]] = []
        hide_cache: dict[str, dict[str, np.ndarray]] = {}
        for ds in sorted(set(queries_df["dataset"].astype(str))):
            hp = rg.check(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet", kind="hide_noref")
            mids = sorted(set(queries_df[queries_df["dataset"] == ds]["molecule_id"].astype(str)))
            h_map, _ = AP.read_hides({}, hp, reference, mids)
            hide_cache[ds] = h_map
        for qrow in queries_df.itertuples(index=False):
            qid = int(qrow.query_id)
            ds = str(qrow.dataset)
            mid = str(qrow.molecule_id)
            pos_set = set(int(x) for x in hide_cache.get(ds, {}).get(mid, []))
            if qid in blind_to_target and blind_to_target[qid] in truth_by_q:
                trow = truth_by_q[blind_to_target[qid]]
                t_ds, t_mid = str(trow["dataset"]), str(trow["molecule_id"])
                pos_set.update(int(x) for x in hide_cache.get(t_ds, {}).get(t_mid, []))
            for p in sorted(pos_set):
                hide_rows.append((qid, p))
        pd.DataFrame(hide_rows, columns=["query_id", "ref_pos"]).to_parquet(out_pack / "anacross_hides.parquet", index=False)

        anacross_audit = {
            "checked": True,
            "tau": float(C.TAU),
            "ref_structs_taut_fp": str(taut_fp_path),
            "n_queries_checked": int(len(queries_df)),
            "n_total_4way_congener_hits": int(n_total_congeners),
            "n_tautomer_only_congener_hits": int(taut_only_caught),
            "n_excluded_ref_name_rows": int(len(ex_out_df)),
            "n_hide_rows": int(len(hide_rows)),
            "n_leaks": int(n_leaks_after_exclusion),
        }

    # 3. Build file_table (models + orth_anacross + reference) with sizes & SHA-256s
    model_rels: list[str] = [
        *(rel for _, rel in C.ENS4_CKPTS),
        C.W13C1_CKPT_REL,
        C.GLACIER_POS_REL,
        C.GLACIER_NEG_REL,
        E.FLARE_V1_REL,
        E.FLARE_V2_REL,
    ]
    if include_anacross:
        model_rels.extend(
            [
                E.ANACROSS_SEED1_REL,
                E.ANACROSS_SEED2_REL,
                E.ANACROSS_REF_STRUCTS_REL,
                E.ANACROSS_REF_META_REL,
            ]
        )
        ref_dir = INPUTS / "isomer_rank" / "reference"
        for f in sorted(ref_dir.iterdir()):
            if f.is_file() and f.name != "dataset-metadata.json":
                model_rels.append(f"isomer_rank/reference/{f.name}")

    file_table: list[dict[str, Any]] = []
    for rel in model_rels:
        p = rg.check(INPUTS / rel, kind="model_or_ref")
        if not p.is_file():
            raise FileNotFoundError(f"Missing required model/reference file: {p}")
        file_table.append(
            {
                "rel": rel,
                "bytes": int(p.stat().st_size),
                "sha256": C.sha256_file(p),
                "exists": True,
            }
        )

    plan = {
        "schema": "w16_w1a_v2_search_pack/v1",
        "contains_answers": False,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_real_queries": int(v1_plan["n_real_queries"]),
        "n_blind_queries": int(v1_plan["n_blind_queries"]),
        "n_total_queries": int(v1_plan["n_total_queries"]),
        "n_round0_seeds": int(v1_plan["n_round0_seeds"]),
        "n_excluded_keys": int(v1_plan["n_excluded_keys"]),
        "n_protected_keys": int(v1_plan["n_protected_keys"]),
        "spectra3_files": v1_plan["spectra3_files"],
        "spectra16_files": v1_plan["spectra16_files"],
        "anacross_4way_audit": anacross_audit,
        "file_table": file_table,
    }
    C.dump_json(out_pack / "plan.json", plan)

    # 4. Build uploads manifest (pack files + inputs)
    uploads: list[dict[str, Any]] = []
    for f in sorted(out_pack.iterdir()):
        if f.is_file():
            uploads.append(
                {
                    "local": str(f.resolve()),
                    "dest": f"pack/{f.name}",
                    "bytes": int(f.stat().st_size),
                    "sha256": C.sha256_file(f),
                }
            )
    for item in file_table:
        p = (INPUTS / item["rel"]).resolve()
        uploads.append(
            {
                "local": str(p),
                "dest": f"inputs/{item['rel']}",
                "bytes": int(item["bytes"]),
                "sha256": str(item["sha256"]),
            }
        )
    C.dump_json(uploads_path, uploads)

    if read_guard_out is not None:
        rg.save(read_guard_out)

    C.log(
        f"Built W1-A v2 pack -> {out_pack} | uploads={len(uploads)} "
        f"({sum(u['bytes'] for u in uploads) / (1024**3):.2f} GB) | 4-way leaks={anacross_audit.get('n_leaks')} "
        f"({time.perf_counter() - t0:.1f}s)"
    )
    return plan


def check_pack(pack: Path, uploads_path: Path, *, rehash: bool = True) -> dict[str, Any]:
    import pyarrow.parquet as pq

    plan = json.loads((pack / "plan.json").read_text())
    if plan.get("contains_answers") is not False:
        raise SystemExit("plan.json must say contains_answers: false")
    for pq_name in ("queries.parquet", "seeds_round0.parquet", "anacross_excluded_ref_keys.parquet"):
        p_pq = pack / pq_name
        if not p_pq.is_file():
            continue
        cols = set(pq.read_schema(p_pq).names)
        leaked = cols & C.FORBIDDEN_LABEL_COLS
        if leaked:
            raise SystemExit(f"{pq_name} carries forbidden label columns: {sorted(leaked)}")
    audit = plan.get("anacross_4way_audit", {})
    if audit.get("checked") and int(audit.get("n_leaks", 1)) != 0:
        raise SystemExit(f"anacross_4way_audit reports {audit.get('n_leaks')} leaks!")

    uploads = json.loads(Path(uploads_path).read_text())
    bad = []
    for u in uploads:
        p = Path(u["local"])
        if not p.is_file():
            bad.append(f"missing {p}")
        elif p.stat().st_size != u["bytes"]:
            bad.append(f"size changed {p}")
        elif rehash and C.sha256_file(p) != u["sha256"]:
            bad.append(f"sha256 changed {p}")
    if bad:
        raise SystemExit("upload check failed: " + "; ".join(bad[:5]))
    return {
        "plan": plan,
        "uploads": uploads,
        "upload_bytes": int(sum(u["bytes"] for u in uploads)),
        "rehashed": bool(rehash),
    }


def projection(
    plan: dict[str, Any],
    gpu: str,
    *,
    r0_budget: int = 250,
    round_budget: int = 350,
    rounds: int = 2,
) -> dict[str, Any]:
    from pipeline.colab_client import APPROX_CU_PER_HR

    r = RATES[gpu]
    n_q = int(plan["n_total_queries"])
    rows_per_q = int(r0_budget) + int(rounds) * int(round_budget)
    est_rows = n_q * rows_per_q
    cpu_s = n_q * float(r["cpu_s_per_query"])
    gpu_s = est_rows * float(r["gpu_s_per_row"])
    phase2_s = float(r["phase2_s"])
    job_s = cpu_s + gpu_s + phase2_s + 120.0
    overhead_s = float(r["overhead_s"])
    total_s = job_s + overhead_s
    rate = float(APPROX_CU_PER_HR[gpu])
    return {
        "gpu": gpu,
        "n_total_queries": n_q,
        "rows_per_query": rows_per_q,
        "est_scored_rows": est_rows,
        "cpu_s": round(cpu_s, 1),
        "gpu_s": round(gpu_s, 1),
        "phase2_s": round(phase2_s, 1),
        "job_s": round(job_s, 1),
        "overhead_s": overhead_s,
        "total_s": round(total_s, 1),
        "cu_per_hr": rate,
        "projected_cu": round(total_s / 3600.0 * rate, 3),
        "rate_source": RATE_SOURCES[gpu],
    }


def ladder(
    plan: dict[str, Any],
    gpus: list[str],
    cap: float,
    prior_cu: float = 0.0,
    *,
    r0_budget: int = 250,
    round_budget: int = 350,
    rounds: int = 2,
) -> list[dict[str, Any]]:
    from pipeline.colab_client import APPROX_CU_PER_HR, MAX_LONG_TIMEOUT_SECONDS

    out = []
    for g in gpus:
        rate = float(APPROX_CU_PER_HR[g])
        p = projection(plan, g, r0_budget=r0_budget, round_budget=round_budget, rounds=rounds)
        overhead_s = float(p["overhead_s"])
        left = cap - prior_cu - 0.01
        session_s = int(max(0.0, left) / rate * 3600.0)
        timeout = int(min(session_s - overhead_s, MAX_LONG_TIMEOUT_SECONDS))
        budget = max(0, timeout - REMOTE_STOP_MARGIN_S)
        need = p["job_s"] * TIMEOUT_MARGIN
        ok = budget >= need and budget >= 900
        out.append(
            {
                **p,
                "session_s": session_s,
                "timeout_s": max(timeout, 0),
                "budget_s": budget,
                "needed_s": round(need, 1),
                "budget_margin": round(budget / max(p["job_s"], 1.0), 3),
                "overhead_cu": round(overhead_s / 3600.0 * rate, 4),
                "poll_budget_cu": round(max(timeout, 0) / 3600.0 * rate + 0.001, 4),
                "try": bool(ok),
                "reason": "fits"
                if ok
                else f"remote budget {budget}s < {round(need)}s needed ({TIMEOUT_MARGIN}x projected {p['job_s']}s job)",
            }
        )
    return out


def remote_command(
    budget_seconds: int,
    resume: bool,
    *,
    rounds: int = 2,
    r0_budget: int = 250,
    r1_keep: int | None = None,
    r2_keep: int | None = None,
    parents_per_round: int = 32,
    parents_top: int = 24,
    round_budget: int = 350,
    guide_mode: str = "fast_3verif",
    guide_w13_weight: float = 0.015,
    guide_weights: dict[str, float] | None = None,
    processes: int = 10,
    resume_phase1_fingerprint: str | None = None,
    run_id: str | None = None,
    remote: str = REMOTE,
) -> str:
    if guide_mode not in ("fast_3verif", "glacier_h2", "custom"):
        raise ValueError(
            f"Unsupported guide_mode={guide_mode!r}; expected one of ('fast_3verif', 'glacier_h2', 'custom') "
            "(full 0.494 4-verifier rerank always runs in Phase 2)."
        )
    if guide_mode == "custom" and not guide_weights:
        raise ValueError("guide_mode='custom' requires non-empty guide_weights")
    eff_r1 = int(r1_keep) if r1_keep is not None else int(round_budget)
    eff_r2 = int(r2_keep) if r2_keep is not None else int(round_budget)
    gw_flag = f" --guide-weights {shlex.quote(json.dumps(guide_weights, sort_keys=True))}" if guide_weights else ""
    rid_flag = f" --run-id {shlex.quote(str(run_id))}" if run_id else ""
    rp1_flag = ""
    if resume_phase1_fingerprint:
        rp1_clean = str(resume_phase1_fingerprint).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", rp1_clean):
            raise ValueError(f"resume_phase1_fingerprint must be 64-char hex SHA-256, got {resume_phase1_fingerprint!r}")
        rp1_flag = f" --resume-phase1-fingerprint {shlex.quote(rp1_clean)}"
    cmd = (
        f"cd /content/code && python -u -m pipeline.glacier_search.v2_remote "
        f"--pack {remote}/pack --inputs {remote}/inputs --out {remote}/out "
        f"--partial-tgz {remote}/out_partial.tgz "
        f"--device cuda --threads 8 --processes {int(processes)} --rounds {int(rounds)} "
        f"--r0-keep {int(r0_budget)} --r1-keep {eff_r1} --r2-keep {eff_r2} "
        f"--parents-per-round {int(parents_per_round)} --parents-top {int(parents_top)} "
        f"--guide-mode {shlex.quote(guide_mode)} --guide-w13-weight {float(guide_w13_weight)}"
        f"{gw_flag}{rp1_flag}{rid_flag} --budget-seconds {int(budget_seconds)}"
    )
    py = f"{{ {cmd}; }} 2>&1 | tee -a {remote}/out/w1a_v2_live.log"
    body = (
        "set -u -o pipefail\n"
        f"mkdir -p {remote}/out\n"
        + (f"tar xzf {remote}/resume.tgz -C {remote} || exit 3\n" if resume else "")
        + f"rm -f {remote}/.stop_sync\n"
        + f"( n=0; while [ ! -e {remote}/.stop_sync ]; do sleep 5; n=$((n+5)); if [ $n -ge 300 ]; then n=0; "
        f"tar czf {remote}/out_partial.tgz.tmp -C {remote} --exclude='*.tmp' out && mv {remote}/out_partial.tgz.tmp "
        f"{remote}/out_partial.tgz; fi; done ) &\n"
        "SYNC=$!\n"
        f"finish() {{ rc=$?; touch {remote}/.stop_sync; wait $SYNC 2>/dev/null; "
        f"tar czf {remote}/out.tgz -C {remote} --exclude='*.tmp' out; "
        f"sha256sum {remote}/out.tgz | awk '{{print $1}}' > {remote}/out.tgz.sha256; "
        f"exit $rc; }}\n"
        "trap finish EXIT\n"
        + py
        + "\n"
    )
    return "bash -c " + shlex.quote(body)


def remote_setup_script(
    upload_dests: list[str],
    remote_tarball: str = "/content/job_code.tar.gz",
    remote: str = REMOTE,
) -> str:
    dirs = sorted({"/content/code", "/content/job", f"{remote}/out"} | {str(Path(d).parent) for d in upload_dests})
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        f"for d in {dirs!r}:\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open({remote_tarball!r}, 'r:gz') as tf:\n"
        "    tf.extractall('/content/code')\n"
        "for rel in ('pipeline/glacier_search/v2_engine.py', 'pipeline/glacier_search/v2_remote.py',\n"
        "            'pipeline/tier1_fast/mutator.py', 'pipeline/tier1_fast/scorer.py',\n"
        "            'pipeline/gpu_accel.py', 'pipeline/evaluation/orthogonal_scorecard.py',\n"
        "            'pipeline/results/combiner_v2/combiner_v2.json'):\n"
        "    assert pathlib.Path('/content/code', rel).is_file(), rel\n"
        "pkgs = []\n"
        "for mod, pip_name in (('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow'), ('threadpoolctl', 'threadpoolctl')):\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        pkgs.append(pip_name)\n"
        "if pkgs:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], check=True, timeout=600)\n"
        "sys.path.insert(0, '/content/code')\n"
        "import rdkit, numba, pyarrow, torch\n"
        "assert torch.cuda.is_available(), 'no CUDA device'\n"
        "print('CODE_AND_DEPS_OK', rdkit.__version__, numba.__version__, pyarrow.__version__, "
        "torch.cuda.get_device_name(0), flush=True)\n"
    )


def start_watchdog(session: str, config: Path, seconds: int, log_path: Path) -> subprocess.Popen:
    from pipeline.colab_client import build_stop_cmd

    stop = " ".join(shlex.quote(x) for x in build_stop_cmd(session, config))
    script = f'sleep {int(seconds)}; echo "$(date -u +%FT%TZ) watchdog stop"; timeout 60 {stop}'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "ab")
    return subprocess.Popen(
        ["bash", "-c", script], stdin=subprocess.DEVNULL, stdout=fh, stderr=fh, start_new_session=True
    )


def cancel_watchdog(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def stop_colab_session(
    session: str,
    meta_dir: str | Path,
    *,
    run_cmd=None,
) -> bool:
    """Explicitly stop Colab session and return True ONLY when exit code == 0 (never swallows nonzero rc)."""
    from pipeline.colab_client import build_stop_cmd, session_config_path

    cfg = session_config_path(session, Path(meta_dir))
    cmd = build_stop_cmd(session, cfg)
    try:
        if run_cmd is not None:
            proc = run_cmd(cmd, timeout=45, check=False)
        else:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=45,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        rc = getattr(proc, "returncode", 1)
        if rc != 0:
            C.log(f"ERROR: stop_colab_session({session}) exited rc={rc}: {getattr(proc, 'stderr', '')[-300:]}")
            return False
        return True
    except Exception as exc:  # noqa: BLE001
        C.log(f"ERROR: stop_colab_session({session}) raised {type(exc).__name__}: {exc}")
        return False


def verify_downloaded_outputs(out_dir: Path, *, expected_run_id: str | None = None) -> dict[str, Any]:
    """Fail-closed SHA-256 & run_id verification of downloaded `out.tgz` and extracted output artifacts."""
    tgz = out_dir / "out.tgz"
    sha_file = out_dir / "out.tgz.sha256"
    if not tgz.is_file():
        raise RuntimeError(f"Missing downloaded output tarball: {tgz}")
    if not sha_file.is_file():
        raise RuntimeError(f"Missing downloaded SHA-256 manifest: {sha_file}")
    expected_tgz_sha = sha_file.read_text().strip().split()[0]
    actual_tgz_sha = C.sha256_file(tgz)
    if not expected_tgz_sha or actual_tgz_sha != expected_tgz_sha:
        raise RuntimeError(f"out.tgz SHA-256 mismatch: got {actual_tgz_sha}, expected {expected_tgz_sha}")

    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(out_dir, filter="data")

    st_path = out_dir / "out" / "status.json"
    if not st_path.is_file():
        raise RuntimeError(f"Missing extracted status.json: {st_path}")
    st = json.loads(st_path.read_text())
    if expected_run_id is not None and st.get("run_id") != expected_run_id:
        raise RuntimeError(
            f"Stale/mismatched downloaded archive: status run_id={st.get('run_id')!r} != expected {expected_run_id!r}"
        )
    out_shas = st.get("output_sha256")
    if not isinstance(out_shas, dict) or not out_shas:
        raise RuntimeError("Remote status.json missing output_sha256 manifest")
    for fname, exp_sha in out_shas.items():
        p = out_dir / "out" / fname
        if not p.is_file():
            raise RuntimeError(f"Missing extracted output file listed in output_sha256: {p}")
        got_sha = C.sha256_file(p)
        if got_sha != exp_sha:
            raise RuntimeError(f"Extracted {fname} SHA-256 mismatch: got {got_sha}, expected {exp_sha}")
    return st


def _git_blob_sha256(rev: str, rel_path: str, *, root: Path = ROOT) -> str:
    """Return SHA-256 hex digest of a file at a historical git commit (read-only, --no-optional-locks)."""
    proc = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), "show", f"{rev}:{rel_path}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Could not read git blob {rev}:{rel_path} (rc={proc.returncode}): {proc.stderr.decode(errors='replace')[:200]}"
        )
    return hashlib.sha256(proc.stdout).hexdigest()


def _sigterm(*_):
    raise KeyboardInterrupt("SIGTERM")


def main(argv: list[str] | None = None) -> int:
    from pipeline import colab_job as CJ
    from pipeline.colab_client import session_config_path

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-pack", action="store_true", help="Build leak-free w1a_v2_gpu_pack + uploads JSON")
    ap.add_argument("--dry-run", action="store_true", help="Verify pack & uploads, project CU, exit 0 (0.0 CU)")
    ap.add_argument("--confirm-gpu-spend", action="store_true", help="Required for any Colab GPU allocation")
    ap.add_argument("--reviewer-pass-record", type=Path, default=None)
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--pack", type=Path, default=PACK_DEFAULT)
    ap.add_argument("--uploads", type=Path, default=UPLOADS_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--resume-phase1-fingerprint", default=None, help="Optional 64-hex SHA-256 of compatible prior Phase-1 checkpoints when using --resume-from")
    ap.add_argument("--resume-source-commit", default="41bd230b", help="Git commit of the compatible prior Phase-1 run when using --resume-phase1-fingerprint")
    ap.add_argument("--gpus", default=",".join(GPUS))
    ap.add_argument("--cu-cap", type=float, default=CU_CAP_DEFAULT)
    ap.add_argument("--stall-timeout-seconds", type=int, default=1200)
    ap.add_argument("--processes", type=int, default=10, help="Pre-CUDA spawn fallback workers on Colab when native C++ is absent")
    ap.add_argument("--width-preset", default="default", choices=["default", "wide", "w2000", "ultra"])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--r0-budget", type=int, default=None)
    ap.add_argument("--r0-keep", type=int, default=None)
    ap.add_argument("--r1-keep", type=int, default=None)
    ap.add_argument("--r2-keep", type=int, default=None)
    ap.add_argument("--parents-per-round", type=int, default=None)
    ap.add_argument("--parents-top", type=int, default=None)
    ap.add_argument("--round-budget", type=int, default=None)
    ap.add_argument("--guide-mode", default="fast_3verif", choices=["fast_3verif", "glacier_h2", "custom"])
    ap.add_argument("--guide-w13-weight", type=float, default=0.015)
    ap.add_argument("--guide-weights", default=None, help="JSON dict or k=v,k=v weights when --guide-mode custom")
    ap.add_argument("--dryrun-out", type=Path, default=None, help="Dry-run JSON path (defaults to session-isolated path)")
    ap.add_argument("--run-out", type=Path, default=None, help="Run JSON path (defaults to session-isolated path)")
    ap.add_argument("--skip-rehash", action="store_true")
    a = ap.parse_args(argv)

    from pipeline.glacier_search import v2_remote as R2

    session = check_session(a.session)
    if a.cu_cap <= 0 or a.cu_cap > CU_CAP_MAX:
        raise SystemExit(f"--cu-cap must be in (0, {CU_CAP_MAX}], got {a.cu_cap}")

    wcfg = R2.resolve_width_config(a)
    r0_keep = wcfg["r0_keep"]
    r1_keep = wcfg["r1_keep"]
    r2_keep = wcfg["r2_keep"]
    parents_per_round = wcfg["parents_per_round"]
    parents_top = wcfg["parents_top"]
    avg_round_keep = (r1_keep + r2_keep) // 2

    guide_weights = E.parse_guide_weights(a.guide_weights)
    if a.guide_mode == "custom" and not guide_weights:
        raise SystemExit("--guide-mode custom requires --guide-weights")

    # Session-isolated remote root, job prefix, local out_dir, and summary JSON paths so parallel sessions never collide!
    sess_slug = session.replace("-", "_")
    remote_root = REMOTE if session == SESSION else f"/content/{sess_slug}"
    job_prefix = JOB_PREFIX if session == SESSION else f"/content/job/{sess_slug}"
    out_dir = Path(a.out_dir) if a.out_dir is not None else (WORK_V2 / f"colab_{session}")
    dryrun_out = (
        Path(a.dryrun_out)
        if a.dryrun_out is not None
        else (RESULTS_V2 / ("colab_dryrun_v2.json" if session == SESSION else f"colab_dryrun_{session}.json"))
    )
    run_out = (
        Path(a.run_out)
        if a.run_out is not None
        else (out_dir / f"colab_run_{session}.json")
    )

    if a.build_pack or (a.dry_run and not (a.pack / "plan.json").is_file()):
        build_v2_pack(
            out_pack=a.pack,
            uploads_path=a.uploads,
            read_guard_out=RESULTS_V2 / "build_pack_read_guard.json",
            include_anacross=True,
        )

    pack_info = check_pack(a.pack, a.uploads, rehash=not bool(a.skip_rehash))
    gpus = [g.strip().upper() for g in a.gpus.split(",") if g.strip()]
    for g in gpus:
        if g not in RATES:
            raise SystemExit(f"Unsupported GPU {g!r}; expected subset of {sorted(RATES)}")

    resume_p1_fp: str | None = None
    if a.resume_phase1_fingerprint:
        rp1 = str(a.resume_phase1_fingerprint).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", rp1):
            raise SystemExit(f"--resume-phase1-fingerprint must be 64-char hex SHA-256, got {a.resume_phase1_fingerprint!r}")
        resume_p1_fp = rp1

    meta_dir = out_dir / "colab_meta"
    ledger = out_dir / "colab_cu_ledger.jsonl"
    files = [(u["local"], f"{remote_root}/{u['dest']}") for u in pack_info["uploads"]]
    resume_summary: dict[str, Any] | None = None
    if a.resume_from:
        q_res_dir = Path(a.resume_from) / "queries"
        if not Path(a.resume_from).is_dir() or not q_res_dir.is_dir():
            raise SystemExit(f"--resume-from must be an extracted out/ directory containing queries/: {a.resume_from}")
        p1_options = R2.phase1_options_dict(
            rounds=a.rounds,
            r0_budget=r0_keep,
            parents_per_round=parents_per_round,
            parents_top=parents_top,
            diversity_tanimoto=0.75,
            round_budget=r1_keep,
            r1_keep=r1_keep,
            r2_keep=r2_keep,
            guide_mode=a.guide_mode,
            guide_w13_weight=a.guide_w13_weight,
            guide_weights=guide_weights,
            max_products_per_parent=300,
            crossover_parents=28,
            max_crossover_products=300,
            crossover_budget_s=0.30,
        )
        fp_kwargs: dict[str, Any] = {
            **p1_options,
            "rerank_top_k": 0,
            "skip_anacross": False,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path: Path | None = None
        with tempfile.TemporaryDirectory(prefix="v2_resume_code_") as td:
            td_p = Path(td)
            tmp_tb = td_p / "code.tar.gz"
            CJ.build_code_tarball(
                tmp_tb,
                root=ROOT,
                include_files=tuple(dict.fromkeys((*CJ.BUNDLE_INCLUDE_FILES, *CODE_FILES))),
                include_dirs=tuple(dict.fromkeys((*CJ.BUNDLE_INCLUDE_DIRS, *CODE_DIRS))),
            )
            code_ex = td_p / "code"
            code_ex.mkdir()
            with tarfile.open(tmp_tb, "r:gz") as tf_c:
                tf_c.extractall(code_ex, filter="data")
            comb_ex = code_ex / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

            if resume_p1_fp:
                code_overrides = {
                    rel: _git_blob_sha256(str(a.resume_source_commit), rel)
                    for rel in sorted(R2.ALLOWED_RESUME_CODE_OVERRIDE_FILES)
                }
                manifest = R2.build_resume_manifest(
                    Path(a.resume_from),
                    a.pack,
                    resume_phase1_fingerprint=resume_p1_fp,
                    p1_options=p1_options,
                    fingerprint_kwargs=fp_kwargs,
                    code_sha_overrides=code_overrides,
                    combiner_path=comb_ex,
                    code_root=code_ex,
                )
                manifest_path = out_dir / "resume_manifest.json"
                E.atomic_dump_json(manifest_path, manifest)
                resume_summary = {
                    "resume_from": str(a.resume_from),
                    "resume_source_commit": str(a.resume_source_commit),
                    "resume_phase1_fingerprint": resume_p1_fp,
                    "phase1_contract_sha256": manifest["phase1_contract_sha256"],
                    "n_verified_queries": int(manifest["n_queries"]),
                    "n_verified_rows": int(manifest["n_total_rows"]),
                    "manifest_path": str(manifest_path),
                    "manifest_sha256": C.sha256_file(manifest_path),
                }
                C.log(
                    f"Verified --resume-from {a.resume_from}: {manifest['n_queries']} queries "
                    f"({manifest['n_total_rows']:,} rows, contract={manifest['phase1_contract_sha256'][:12]}, "
                    f"p1_fp={resume_p1_fp[:12]})"
                )
            else:
                exact_fp = R2.compute_run_fingerprint(
                    a.pack,
                    **fp_kwargs,
                    combiner_path=comb_ex,
                    code_root=code_ex,
                )
                queries_df = pd.read_parquet(a.pack / "queries.parquet")
                q_info = {int(r.query_id): (str(r.dataset), str(r.molecule_id)) for r in queries_df.itertuples(index=False)}
                res_pqs = sorted(q_res_dir.glob("q_*.parquet"))
                n_rows_tot = 0
                for pq_p in res_pqs:
                    m_qid = re.fullmatch(r"q_(\d+)\.parquet", pq_p.name)
                    if not m_qid or int(m_qid.group(1)) not in q_info:
                        raise SystemExit(f"Unexpected or unknown checkpoint in {q_res_dir}: {pq_p.name}")
                    qid = int(m_qid.group(1))
                    ds_exp, mid_exp = q_info[qid]
                    df_q = R2.validate_resumed_query_checkpoint(
                        pq_p,
                        pq_p.with_suffix(".meta.json"),
                        expected_qid=qid,
                        expected_dataset=ds_exp,
                        expected_molecule_id=mid_exp,
                        accepted_fps={exact_fp},
                    )
                    n_rows_tot += len(df_q)
                resume_summary = {
                    "resume_from": str(a.resume_from),
                    "resume_phase1_fingerprint": None,
                    "exact_run_fingerprint": exact_fp,
                    "n_verified_queries": len(res_pqs),
                    "n_verified_rows": int(n_rows_tot),
                }
                C.log(f"Verified --resume-from {a.resume_from}: {len(res_pqs)} queries ({n_rows_tot:,} rows, exact fp)")

        resume_tgz = out_dir / "resume.tgz"
        with tarfile.open(resume_tgz, "w:gz") as tf:
            tf.add(a.resume_from, arcname="out")
            if manifest_path is not None:
                tf.add(manifest_path, arcname="out/resume_manifest.json")
        files.append((str(resume_tgz), f"{remote_root}/resume.tgz"))

    prior_cu = float(CJ.read_cumulative_cu(ledger))
    lad = ladder(
        pack_info["plan"],
        gpus,
        a.cu_cap,
        prior_cu=prior_cu,
        r0_budget=r0_keep,
        round_budget=avg_round_keep,
        rounds=a.rounds,
    )
    if not any(x["try"] for x in lad):
        raise SystemExit("no GPU of the ladder fits the CU cap; nothing was allocated")

    sample_cmd = remote_command(
        lad[0]["budget_s"],
        resume=bool(a.resume_from),
        rounds=a.rounds,
        r0_budget=r0_keep,
        r1_keep=r1_keep,
        r2_keep=r2_keep,
        parents_per_round=parents_per_round,
        parents_top=parents_top,
        round_budget=avg_round_keep,
        guide_mode=a.guide_mode,
        guide_w13_weight=a.guide_w13_weight,
        guide_weights=guide_weights,
        processes=a.processes,
        resume_phase1_fingerprint=resume_p1_fp,
        remote=remote_root,
    )
    dl_artifacts = [
        (f"{remote_root}/out.tgz", out_dir / "out.tgz"),
        (f"{remote_root}/out.tgz.sha256", out_dir / "out.tgz.sha256"),
    ]

    if a.dry_run:
        attempts = []
        for x in lad:
            if not x["try"]:
                continue
            rcmd_x = remote_command(
                x["budget_s"],
                resume=bool(a.resume_from),
                rounds=a.rounds,
                r0_budget=r0_keep,
                r1_keep=r1_keep,
                r2_keep=r2_keep,
                parents_per_round=parents_per_round,
                parents_top=parents_top,
                round_budget=avg_round_keep,
                guide_mode=a.guide_mode,
                guide_w13_weight=a.guide_w13_weight,
                guide_weights=guide_weights,
                processes=a.processes,
                resume_phase1_fingerprint=resume_p1_fp,
                remote=remote_root,
            )
            res = CJ.run_colab_job(
                session=session,
                remote_cmd=rcmd_x,
                out_dir=out_dir / "dry_run",
                gpu=x["gpu"],
                fallback_gpu=None,
                timeout_seconds=x["timeout_s"],
                stall_timeout_seconds=a.stall_timeout_seconds,
                max_cu_budget=x["poll_budget_cu"],
                hard_cumulative_cu_cap=a.cu_cap,
                startup_buffer_cu=x["overhead_cu"],
                min_cu=MIN_CU_BALANCE_GUARD,
                max_active_sessions=MAX_ACTIVE_SESSIONS,
                upload_files=files,
                download_artifacts=dl_artifacts,
                sync_checkpoints_during_poll=True,
                checkpoint_sync_paths=[(f"{remote_root}/out_partial.tgz", out_dir / "out_partial.tgz")],
                job_prefix=job_prefix,
                extra_include_files=CODE_FILES,
                extra_include_dirs=CODE_DIRS,
                remote_setup_script=remote_setup_script([d for _, d in files], remote=remote_root),
                dry_run=True,
            )
            attempts.append({k: v for k, v in res.items() if k not in ("tarball_path", "ledger_path")})

        dryrun_rec = {
            "schema": "w16_w1a_v2_colab_dryrun/v1",
            "dry_run": True,
            "compute_units_spent": 0.0,
            "session": session,
            "remote_root": remote_root,
            "job_prefix": job_prefix,
            "processes": int(a.processes),
            "widths": {"r0_keep": r0_keep, "r1_keep": r1_keep, "r2_keep": r2_keep, "parents_per_round": parents_per_round, "parents_top": parents_top},
            "pack_dir": str(a.pack),
            "uploads_path": str(a.uploads),
            "contains_answers": pack_info["plan"]["contains_answers"],
            "n_total_queries": int(pack_info["plan"]["n_total_queries"]),
            "n_upload_files": int(len(pack_info["uploads"])),
            "upload_bytes": int(pack_info["upload_bytes"]),
            "upload_gb": round(pack_info["upload_bytes"] / (1024**3), 3),
            "rehashed": bool(pack_info["rehashed"]),
            "anacross_4way_audit": pack_info["plan"].get("anacross_4way_audit", {}),
            "guide_mode": a.guide_mode,
            "guide_weights": guide_weights,
            "resume_summary": resume_summary,
            "cu_cap": float(a.cu_cap),
            "min_cu_balance_guard": float(MIN_CU_BALANCE_GUARD),
            "max_active_sessions": int(MAX_ACTIVE_SESSIONS),
            "config_path": str(session_config_path(session, meta_dir)),
            "ladder": lad,
            "attempts": attempts,
            "status": "dry_run_ok" if all(t.get("status") == "ok" for t in attempts) else "dry_run_failed",
            "remote_command_preview": sample_cmd[:400],
        }
        E.atomic_dump_json(dryrun_out, dryrun_rec)
        E.atomic_dump_json(out_dir / f"colab_dryrun_{session}.json", dryrun_rec)
        C.log(
            f"DRY-RUN {dryrun_rec['status']} (0.0 CU) -> {dryrun_out} | files={dryrun_rec['n_upload_files']} "
            f"({dryrun_rec['upload_gb']} GB) | 4-way leaks={dryrun_rec['anacross_4way_audit'].get('n_leaks')} "
            f"| L4 proj={lad[0]['projected_cu']} CU ({lad[0]['total_s']}s)"
        )
        return 0 if dryrun_rec["status"] == "dry_run_ok" else 1

    if not a.confirm_gpu_spend:
        raise SystemExit("Refusing Colab GPU allocation without --confirm-gpu-spend (use --dry-run for 0.0 CU check)")
    if a.skip_rehash:
        raise SystemExit("--skip-rehash is for dry runs only")
    review_info = check_review(a.reviewer_pass_record)

    signal.signal(signal.SIGTERM, _sigterm)
    chosen_ent = next(g for g in lad if g["try"])
    chosen_gpu = chosen_ent["gpu"]
    cfg = session_config_path(session, meta_dir)
    run_id = f"w1a_v2_{int(time.time())}_{os.getpid()}"
    rcmd = remote_command(
        int(chosen_ent["budget_s"]),
        resume=bool(a.resume_from),
        rounds=a.rounds,
        r0_budget=r0_keep,
        r1_keep=r1_keep,
        r2_keep=r2_keep,
        parents_per_round=parents_per_round,
        parents_top=parents_top,
        round_budget=avg_round_keep,
        guide_mode=a.guide_mode,
        guide_w13_weight=a.guide_w13_weight,
        guide_weights=guide_weights,
        processes=a.processes,
        resume_phase1_fingerprint=resume_p1_fp,
        run_id=run_id,
        remote=remote_root,
    )

    C.log(
        f"Launching Colab {chosen_gpu} session={session} run_id={run_id} | review_commit={review_info['commit'][:10]} "
        f"| budget_s={chosen_ent['budget_s']} | proj_cu={chosen_ent['projected_cu']}"
    )
    t_start = time.time()
    wd = start_watchdog(session, cfg, int(chosen_ent["session_s"]), out_dir / "watchdog.log")
    run_res: dict[str, Any] | None = None
    stop_ok = False
    try:
        run_res = CJ.run_colab_job(
            session=session,
            remote_cmd=rcmd,
            out_dir=out_dir,
            gpu=chosen_gpu,
            fallback_gpu=None,
            timeout_seconds=int(chosen_ent["timeout_s"]),
            stall_timeout_seconds=a.stall_timeout_seconds,
            max_cu_budget=float(chosen_ent["poll_budget_cu"]),
            hard_cumulative_cu_cap=float(a.cu_cap),
            startup_buffer_cu=float(chosen_ent["overhead_cu"]),
            min_cu=MIN_CU_BALANCE_GUARD,
            max_active_sessions=MAX_ACTIVE_SESSIONS,
            upload_files=files,
            download_artifacts=dl_artifacts,
            sync_checkpoints_during_poll=True,
            checkpoint_sync_paths=[(f"{remote_root}/out_partial.tgz", out_dir / "out_partial.tgz")],
            job_prefix=job_prefix,
            extra_include_files=CODE_FILES,
            extra_include_dirs=CODE_DIRS,
            remote_setup_script=remote_setup_script([d for _, d in files], remote=remote_root),
            dry_run=False,
        )
    finally:
        stop_ok = stop_colab_session(session, meta_dir)
        if stop_ok:
            cancel_watchdog(wd)
        else:
            C.log(f"CRITICAL: Colab session {session} stop failed; keeping watchdog armed!")

    # Fail immediately on failed job/download status BEFORE inspecting local disk archives!
    job_status = (run_res or {}).get("status")
    if job_status not in ("ok", "completed"):
        C.log(f"ERROR: Colab job returned non-success status={job_status!r}; refusing to trust local archive.")
        return 1

    st = verify_downloaded_outputs(out_dir, expected_run_id=run_id)
    wall_s = time.time() - t_start
    run_rec = {
        "schema": "w16_w1a_v2_colab_run/v1",
        "run_id": run_id,
        "session": session,
        "gpu": chosen_gpu,
        "stop_ok": bool(stop_ok),
        "review": review_info,
        "wall_seconds": round(wall_s, 1),
        "ledger_cu": float(CJ.read_cumulative_cu(ledger)),
        "out_dir": str(out_dir),
        "resume_summary": resume_summary,
        "job_result": {k: v for k, v in (run_res or {}).items() if k not in ("tarball_path", "ledger_path")},
        "remote_status": st,
    }
    E.atomic_dump_json(run_out, run_rec)
    E.atomic_dump_json(RESULTS_V2 / f"colab_run_{session}.json", run_rec)
    if not stop_ok:
        C.log(f"ERROR: Refusing exit 0 because stop_colab_session({session}) failed!")
        return 1
    if not st.get("complete"):
        raise SystemExit(f"remote run incomplete or parity failed: complete={st.get('complete')} parity_failed={st.get('parity_failed')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
