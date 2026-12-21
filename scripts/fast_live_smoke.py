#!/usr/bin/env python3
"""Reusable fast local live-pipeline smoke & OFF-parity harness (`scripts/fast_live_smoke.py`).

Enforces the AGENTS.md fast local verification rule mechanically:
  - Builds minimal non-sealed dev04 Cond A (`A_noref`) and Cond B (`B_tier3a`) slices from
    `$INPUTS/evaluation_runs/<dataset>/up_to_3_spectra` + `dev04_cube/base_candidates.parquet`
    (never touches CASMI, `sealed_1_3`, or `final_slice_t1.txt`).
  - Defaults to `n_tims=3, n_enveda=0` (or `n_enveda=2..3` when requested) and refuses `> 5`
    full `stage.py` runs or `> 3` molecules/dataset on CPU unless `--allow-slow-cpu` is set
    (or CUDA is available).
  - Supports:
      1. Bit-exact `0.0` OFF parity (`--check-off-parity`: compares `--main-repo` vs current repo
         on `--base-profile`, plus optional `--off-config` / `--off-set`).
      2. Unmocked Cond A zero-harm and Cond B live smoke comparing `--base-profile` vs `--profile`.
      3. Structured telemetry extraction (`c3_placer` status, deadline controller, generator rows)
         written to `<out>/smoke_summary.json`.

Usage:
  .venv/bin/python -I scripts/fast_live_smoke.py \\
      --profile w17_sub_bioactive_enz --base-profile w16_sub2_w1a_search \\
      --out build/fast_smoke_example --n-tims 3 --n-enveda 0 --check-off-parity
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import catalog
from pipeline.paths import INPUTS

ALLOWED_DATASETS = ("timsbench_plant_standards", "enveda_natural_products")
ALLOWED_CONDITIONS = ("A_noref", "B_tier3a")
CPU_MAX_MOLS_PER_DS = 3
CPU_MAX_RUNS = 5


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _choose_mids(
    ds: str,
    avail_mols: list[str],
    n: int,
    *,
    must: list[str] | None = None,
    seed: int = 20261210,
) -> list[str]:
    if n <= 0:
        return []
    avail_set = set(avail_mols)
    picked: list[str] = []
    for m in must or ():
        if m in avail_set and m not in picked:
            picked.append(m)
            if len(picked) >= n:
                return picked[:n]
    rest = [m for m in sorted(avail_mols) if m not in set(picked)]
    if ds == "timsbench_plant_standards":
        picked.extend(rest[: max(0, n - len(picked))])
    else:
        rng = np.random.default_rng(seed)
        need = min(len(rest), max(0, n - len(picked)))
        if need > 0:
            picked.extend(sorted(rng.choice(rest, size=need, replace=False).tolist()))
    return picked[:n]


def build_dev_trees(
    work_root: Path,
    *,
    n_tims: int = 3,
    n_enveda: int = 0,
    conditions: tuple[str, ...] = ("A_noref",),
    must_tims: list[str] | None = None,
    must_enveda: list[str] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Build compact non-sealed Cond A / Cond B trees under `work_root`."""
    counts = {"timsbench_plant_standards": n_tims, "enveda_natural_products": n_enveda}
    musts = {"timsbench_plant_standards": must_tims or [], "enveda_natural_products": must_enveda or []}
    answers_by_ds: dict[str, dict[str, str]] = {}
    chosen: dict[str, list[str]] = {}

    for ds, n in counts.items():
        if n <= 0:
            continue
        ans_df = pd.read_parquet(catalog.entry(ds)["answers"], columns=["case_id", "plain_ik14"])
        ans_map = {str(m): str(k) for m, k in zip(ans_df["case_id"], ans_df["plain_ik14"])}
        answers_by_ds[ds] = ans_map

        src = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        avail_mols = sorted(
            set(pd.read_parquet(src / "formula_to_isomer/molecules.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
            & set(ans_map.keys())
        )
        mids = _choose_mids(ds, avail_mols, n, must=musts[ds])
        chosen[ds] = mids

        flt = [("molecule_id", "in", mids)]
        cand = pq.read_table(src / "formula_to_isomer/candidates.parquet", filters=flt).to_pandas()
        cube = pq.read_table(
            INPUTS / "dev04_cube/base_candidates.parquet",
            columns=["dataset", "molecule_id", "key", "formula_llr_fix3"],
            filters=[("dataset", "==", ds), ("molecule_id", "in", mids)],
        ).to_pandas()
        f3 = {(str(m), str(k)): float(v) for m, k, v in zip(cube["molecule_id"], cube["key"], cube["formula_llr_fix3"])}
        in_cube = np.array([(str(m), str(k)) in f3 for m, k in zip(cand["molecule_id"], cand["key"])])
        cand = cand[in_cube].reset_index(drop=True)
        cand["formula_llr"] = np.nan_to_num(
            np.array([f3[(str(m), str(k))] for m, k in zip(cand["molecule_id"], cand["key"])], dtype=np.float64),
            nan=0.0,
        )
        mols = pq.read_table(src / "formula_to_isomer/molecules.parquet", filters=flt).to_pandas()
        forms = pq.read_table(src / "formula_to_isomer/formulas.parquet", filters=flt).to_pandas()
        spec = pq.read_table(src / "spectra/spectra.parquet", filters=flt)
        hide = pq.read_table(src / "hide_noref.parquet", filters=flt)
        p16 = Path(catalog.entry(ds)["dir"]) / "queries" / "up_to_16_spectra.parquet"
        spec16 = pq.read_table(p16, filters=flt) if p16.is_file() else None

        for cond in conditions:
            d = work_root / cond / ds
            (d / "formula_to_isomer").mkdir(parents=True, exist_ok=True)
            c = cand
            if cond == "B_tier3a":
                drop = np.array([str(k)[:14] == ans_map[str(m)][:14] for m, k in zip(cand["molecule_id"], cand["key"])])
                c = cand[~drop].reset_index(drop=True)
            m = mols.copy()
            m["n_candidates"] = m["molecule_id"].map(c.groupby("molecule_id").size()).fillna(0).astype(m["n_candidates"].dtype)
            c.to_parquet(d / "formula_to_isomer/candidates.parquet", index=False)
            m.to_parquet(d / "formula_to_isomer/molecules.parquet", index=False)
            forms.to_parquet(d / "formula_to_isomer/formulas.parquet", index=False)
            pq.write_table(spec, d / "spectra.parquet")
            if spec16 is not None:
                pq.write_table(spec16, d / "spectra_up16.parquet")
            pq.write_table(hide, d / "hide_noref.parquet")
            rec = json.loads((src / "formula_to_isomer/record.json").read_text())
            rec["input"]["spectra"] = str(d / "spectra.parquet")
            rec["input"]["spectra_sha256"] = _sha256(d / "spectra.parquet")
            (d / "formula_to_isomer/record.json").write_text(json.dumps(rec, indent=1) + "\n")
            emu = {
                mid: {
                    "exclude_parent": [ans_map[mid]],
                    "delete_known": [ans_map[mid]] if cond == "B_tier3a" else [],
                }
                for mid in mids
            }
            (d / "emulate.json").write_text(json.dumps(emu, indent=1) + "\n")

    return answers_by_ds, chosen


def _resolve_profile_c3_cfg(repo_root: Path, profile: str) -> Path | None:
    p = repo_root / "pipeline/profiles" / f"{profile}.json"
    if not p.is_file():
        return None
    prof = json.loads(p.read_text())
    raw = str((prof.get("options") or {}).get("c3_placer_config") or "").strip()
    if not raw:
        return None
    resolved = raw.replace("$ROOT", str(repo_root), 1).replace("$INPUTS", str(INPUTS), 1)
    cp = Path(resolved)
    return cp if cp.is_file() else None


def prepare_c3_cfg(
    base_cfg_path: Path | None,
    tree_dir: Path,
    suffix: str,
) -> Path | None:
    if base_cfg_path is None:
        return None
    cfg = json.loads(base_cfg_path.read_text())
    cfg["debug_dir"] = str(tree_dir / f"debug_{suffix}")
    cfg["emulate_file"] = str(tree_dir / "emulate.json")
    if (tree_dir / "spectra_up16.parquet").is_file():
        cfg["w13c1_spectra_file"] = str(tree_dir / "spectra_up16.parquet")
    gens = {k: dict(v) for k, v in (cfg.get("generators") or {}).items()}
    for g in gens.values():
        if g.get("enabled"):
            g["emulate_file"] = str(tree_dir / "emulate.json")
    cfg["generators"] = gens
    out_p = tree_dir / f"c3_cfg_{suffix}.json"
    out_p.write_text(json.dumps(cfg, indent=1) + "\n")
    return out_p


def compare_ranked_dirs(a_dir: Path, b_dir: Path) -> dict[str, Any]:
    """Compare `ranked.parquet` outputs bit-for-bit across all shared columns."""
    a_df = pd.read_parquet(a_dir / "ranked.parquet")
    b_df = pd.read_parquet(b_dir / "ranked.parquet")
    same_shape = (a_df.shape == b_df.shape) and (list(a_df.columns) == list(b_df.columns))
    if not same_shape:
        return {"all_equal": False, "reason": f"shape/columns mismatch: {a_df.shape} vs {b_df.shape}"}
    max_num_diff = 0.0
    mismatches: dict[str, Any] = {}
    for col in a_df.columns:
        sa, sb = a_df[col], b_df[col]
        if pd.api.types.is_numeric_dtype(sa):
            va = sa.to_numpy(dtype=np.float64, copy=False)
            vb = sb.to_numpy(dtype=np.float64, copy=False)
            both_nan = np.isnan(va) & np.isnan(vb)
            eq = both_nan | (va == vb)
            if not bool(np.all(eq)):
                diff = float(np.nanmax(np.abs(np.where(both_nan, 0.0, va - vb))))
                max_num_diff = max(max_num_diff, diff)
                mismatches[col] = {"n_diff": int(np.sum(~eq)), "max_abs_diff": diff}
        else:
            if not sa.astype(str).equals(sb.astype(str)):
                n_diff = int((sa.astype(str) != sb.astype(str)).sum())
                mismatches[col] = {"n_diff": n_diff}
    return {
        "all_equal": len(mismatches) == 0,
        "rows": int(len(a_df)),
        "max_abs_diff": max_num_diff,
        "mismatches": mismatches,
    }


def score_ranked(ranked_path: Path, ans_map: dict[str, str], mids: list[str]) -> dict[str, Any]:
    df = pd.read_parquet(ranked_path, columns=["molecule_id", "rank", "key", "source"])
    mrrs, h1, h3, h25 = [], [], [], []
    per_mol = {}
    for mid in mids:
        sub = df[df["molecule_id"].astype(str) == mid].sort_values("rank")
        truth = ans_map[mid][:14]
        rnk, src = None, None
        for i, (k, s) in enumerate(zip(sub["key"].astype(str), sub["source"].astype(str)), start=1):
            if k[:14] == truth:
                rnk, src = i, s
                break
        rr = (1.0 / rnk) if (rnk is not None and rnk <= 25) else 0.0
        mrrs.append(rr)
        h1.append(1.0 if rnk == 1 else 0.0)
        h3.append(1.0 if (rnk is not None and rnk <= 3) else 0.0)
        h25.append(1.0 if (rnk is not None and rnk <= 25) else 0.0)
        per_mol[mid] = {"rank": rnk, "rr": rr, "source": src}
    return {
        "n": len(mids),
        "mrr": round(float(np.mean(mrrs)), 6) if mrrs else 0.0,
        "hit1": round(float(np.mean(h1)), 6) if h1 else 0.0,
        "hit3": round(float(np.mean(h3)), 6) if h3 else 0.0,
        "hit25": round(float(np.mean(h25)), 6) if h25 else 0.0,
        "per_mol": per_mol,
    }


def extract_telemetry(out_dir: Path) -> dict[str, Any]:
    rec_p = out_dir / "record.json"
    if not rec_p.is_file():
        return {}
    rec = json.loads(rec_p.read_text())
    c3 = (rec.get("deep_reach") or {}).get("c3_placer") or {}
    other = (c3.get("generator_info") or {}).get("other") or {}
    return {
        "c3_placer_failed": c3.get("failed"),
        "routed_executed": other.get("routed_executed"),
        "stopped_by_deadline": other.get("stopped_by_deadline"),
        "other_rows": other.get("rows"),
        "other_rows_scored": other.get("rows_scored"),
        "other_counts": other.get("counts"),
        "coconut_telemetry": other.get("coconut_telemetry"),
    }


def plan_jobs(
    *,
    repo_root: Path,
    main_repo: Path,
    trees_root: Path,
    datasets: list[str],
    conditions: tuple[str, ...],
    profile: str,
    base_profile: str,
    check_off_parity: bool,
    extra_sets: list[str],
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    if check_off_parity and datasets:
        ds0 = datasets[0]
        cond0 = conditions[0]
        tdir = trees_root / cond0 / ds0
        jobs.append({
            "name": f"parity_main_{ds0}_{cond0}",
            "role": "parity_main",
            "ds": ds0,
            "cond": cond0,
            "repo_root": main_repo,
            "tree_dir": tdir,
            "out_dir": tdir / "out_parity_main",
            "profile": base_profile,
            "extra_sets": [],
        })
        jobs.append({
            "name": f"parity_branch_{ds0}_{cond0}",
            "role": "parity_branch",
            "ds": ds0,
            "cond": cond0,
            "repo_root": repo_root,
            "tree_dir": tdir,
            "out_dir": tdir / "out_parity_branch",
            "profile": base_profile,
            "extra_sets": [],
        })

    for cond in conditions:
        for ds in datasets:
            tdir = trees_root / cond / ds
            # Reuse parity_branch output as baseline when base_profile + cond + ds match!
            reuse_base = check_off_parity and (ds == datasets[0]) and (cond == conditions[0])
            if not reuse_base and profile != base_profile:
                jobs.append({
                    "name": f"base_{ds}_{cond}",
                    "role": "base",
                    "ds": ds,
                    "cond": cond,
                    "repo_root": repo_root,
                    "tree_dir": tdir,
                    "out_dir": tdir / "out_base",
                    "profile": base_profile,
                    "extra_sets": [],
                })
            jobs.append({
                "name": f"cand_{ds}_{cond}",
                "role": "cand",
                "ds": ds,
                "cond": cond,
                "repo_root": repo_root,
                "tree_dir": tdir,
                "out_dir": tdir / "out_cand",
                "profile": profile,
                "extra_sets": list(extra_sets),
            })
    return jobs


def enforce_cpu_guardrail(
    *,
    n_tims: int,
    n_enveda: int,
    n_jobs: int,
    allow_slow_cpu: bool,
    has_cuda: bool | None = None,
) -> None:
    if allow_slow_cpu:
        return
    if has_cuda is None:
        has_cuda = _has_cuda()
    if has_cuda:
        return
    if n_tims > CPU_MAX_MOLS_PER_DS or n_enveda > CPU_MAX_MOLS_PER_DS:
        raise ValueError(
            f"AGENTS.md fast local verification cap exceeded on CPU: "
            f"n_tims={n_tims}, n_enveda={n_enveda} (max {CPU_MAX_MOLS_PER_DS} mols/dataset on CPU). "
            f"Use <= {CPU_MAX_MOLS_PER_DS} molecules on CPU, run >= 10-mol checks on GPU, "
            f"or pass --allow-slow-cpu explicitly."
        )
    if n_jobs > CPU_MAX_RUNS:
        raise ValueError(
            f"AGENTS.md fast local verification cap exceeded on CPU: "
            f"{n_jobs} stage.py runs planned (max {CPU_MAX_RUNS} runs on CPU). "
            f"Trim datasets/conditions, run on GPU, or pass --allow-slow-cpu explicitly."
        )


def _run_stage_job(job: dict[str, Any], *, processes: int) -> dict[str, Any]:
    repo_root = Path(job["repo_root"])
    tdir = Path(job["tree_dir"])
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = tdir / f"{job['name']}.log"

    c3_base = _resolve_profile_c3_cfg(repo_root, job["profile"])
    c3_cfg = prepare_c3_cfg(c3_base, tdir, job["name"])

    cmd = [
        sys.executable,
        "-I",
        str(repo_root / "pipeline/isomer_rank/stage.py"),
        "--candidates",
        str(tdir / "formula_to_isomer"),
        "--spectra",
        str(tdir / "spectra.parquet"),
        "--out",
        str(out_dir),
        "--hide",
        str(tdir / "hide_noref.parquet"),
        "--profile",
        job["profile"],
        "--processes",
        str(processes),
    ]
    if c3_cfg is not None:
        cmd += ["--set", f"c3_placer_config={c3_cfg}"]
    for kv in job.get("extra_sets") or ():
        cmd += ["--set", kv]

    env = {
        **os.environ,
        "OMP_NUM_THREADS": str(processes),
        "MKL_NUM_THREADS": str(processes),
        "TORCH_NUM_THREADS": str(processes),
        "OPENBLAS_NUM_THREADS": "1",
    }
    t0 = time.time()
    with open(log_path, "w") as fh:
        rc = subprocess.run(cmd, cwd=str(repo_root), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    elapsed = round(time.time() - t0, 2)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_gb = round(ru.ru_maxrss / (1024.0 * 1024.0), 2)
    if rc != 0:
        tail = log_path.read_text()[-2500:]
        raise RuntimeError(f"stage.py failed (rc={rc}) for {job['name']}:\n{tail}")
    return {"name": job["name"], "seconds": elapsed, "peak_rss_gb": peak_gb, "out_dir": str(out_dir)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fast 2-3 molecule local live stage.py smoke & OFF-parity harness.")
    ap.add_argument("--profile", required=True, help="Candidate profile name under pipeline/profiles/.")
    ap.add_argument("--base-profile", default="w16_sub2_w1a_search", help="Baseline profile name.")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for dev trees, logs, and smoke_summary.json.")
    ap.add_argument("--repo-root", type=Path, default=ROOT, help="Candidate checkout root (default: this repo).")
    ap.add_argument("--main-repo", type=Path, default=Path("/home/dean/mass-spec"), help="Main checkout root for OFF parity.")
    ap.add_argument("--n-tims", type=int, default=3, help="TIMS Bench molecules to include (default: 3).")
    ap.add_argument("--n-enveda", type=int, default=0, help="Enveda molecules to include (default: 0).")
    ap.add_argument("--conditions", default="A_noref", help="Comma-separated conditions from A_noref,B_tier3a.")
    ap.add_argument("--must-tims", default="", help="Comma-separated TIMS Bench molecule_ids to pin.")
    ap.add_argument("--must-enveda", default="", help="Comma-separated Enveda molecule_ids to pin.")
    ap.add_argument("--check-off-parity", action="store_true", help="Compare main-repo vs repo-root on base-profile.")
    ap.add_argument("--set", dest="extra_sets", action="append", default=[], help="Extra KEY=VALUE sets for candidate runs.")
    ap.add_argument("--processes", type=int, default=8, help="Worker processes/threads per stage.py run.")
    ap.add_argument("--parallel", type=int, default=2, help="Max concurrent stage.py jobs.")
    ap.add_argument("--allow-slow-cpu", action="store_true", help="Override CPU cap (>3 mols/ds or >5 runs).")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan and CPU guardrails without running stage.py.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    conditions = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    for c in conditions:
        if c not in ALLOWED_CONDITIONS:
            raise ValueError(f"Unsupported condition {c!r}; allowed: {ALLOWED_CONDITIONS}")
    datasets: list[str] = []
    if args.n_tims > 0:
        datasets.append("timsbench_plant_standards")
    if args.n_enveda > 0:
        datasets.append("enveda_natural_products")
    if not datasets:
        raise ValueError("Select at least one molecule via --n-tims or --n-enveda.")

    trees_root = args.out / "trees"
    jobs = plan_jobs(
        repo_root=args.repo_root.resolve(),
        main_repo=args.main_repo.resolve(),
        trees_root=trees_root,
        datasets=datasets,
        conditions=conditions,
        profile=args.profile,
        base_profile=args.base_profile,
        check_off_parity=bool(args.check_off_parity),
        extra_sets=list(args.extra_sets),
    )
    enforce_cpu_guardrail(
        n_tims=args.n_tims,
        n_enveda=args.n_enveda,
        n_jobs=len(jobs),
        allow_slow_cpu=bool(args.allow_slow_cpu),
    )

    plan_payload = {
        "profile": args.profile,
        "base_profile": args.base_profile,
        "n_tims": args.n_tims,
        "n_enveda": args.n_enveda,
        "conditions": list(conditions),
        "check_off_parity": bool(args.check_off_parity),
        "n_jobs": len(jobs),
        "jobs": [
            {"name": j["name"], "role": j["role"], "ds": j["ds"], "cond": j["cond"], "profile": j["profile"]}
            for j in jobs
        ],
    }
    if args.dry_run:
        print(json.dumps(plan_payload, indent=2))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    must_tims = [x.strip() for x in args.must_tims.split(",") if x.strip()]
    must_enveda = [x.strip() for x in args.must_enveda.split(",") if x.strip()]
    answers_by_ds, chosen = build_dev_trees(
        trees_root,
        n_tims=args.n_tims,
        n_enveda=args.n_enveda,
        conditions=conditions,
        must_tims=must_tims,
        must_enveda=must_enveda,
    )

    t0 = time.time()
    metas: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.parallel))) as ex:
        futs = {ex.submit(_run_stage_job, j, processes=args.processes): j for j in jobs}
        for fut, j in futs.items():
            m = fut.result()
            metas[j["name"]] = m
            print(f"[fast_live_smoke] done {j['name']}: {m['seconds']}s (peak_rss={m['peak_rss_gb']} GB)", flush=True)

    summary: dict[str, Any] = {
        **plan_payload,
        "chosen_mids": chosen,
        "total_seconds": round(time.time() - t0, 2),
        "runs": metas,
    }

    if args.check_off_parity:
        ds0, cond0 = datasets[0], conditions[0]
        tdir = trees_root / cond0 / ds0
        cmp = compare_ranked_dirs(tdir / "out_parity_main", tdir / "out_parity_branch")
        summary["off_parity"] = cmp
        if not cmp["all_equal"]:
            (args.out / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            raise AssertionError(f"Bit-exact OFF parity failed: {cmp}")

    scores: dict[str, Any] = {}
    for cond in conditions:
        for ds in datasets:
            tdir = trees_root / cond / ds
            mids = chosen[ds]
            ans_map = answers_by_ds[ds]
            cand_out = tdir / "out_cand"
            base_out = tdir / "out_parity_branch" if (args.check_off_parity and ds == datasets[0] and cond == conditions[0]) else (tdir / "out_base")
            entry: dict[str, Any] = {
                "cand": score_ranked(cand_out / "ranked.parquet", ans_map, mids),
                "cand_telemetry": extract_telemetry(cand_out),
            }
            if (base_out / "ranked.parquet").is_file():
                base_sc = score_ranked(base_out / "ranked.parquet", ans_map, mids)
                entry["base"] = base_sc
                r1_lost = [
                    mid
                    for mid in mids
                    if base_sc["per_mol"][mid]["rank"] == 1 and entry["cand"]["per_mol"][mid]["rank"] != 1
                ]
                entry["rank1_lost_mids"] = r1_lost
                entry["rank1_harm_count"] = len(r1_lost)
            scores[f"{ds}:{cond}"] = entry
    summary["scores"] = scores

    out_json = args.out / "smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[fast_live_smoke] PASS in {summary['total_seconds']}s -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
