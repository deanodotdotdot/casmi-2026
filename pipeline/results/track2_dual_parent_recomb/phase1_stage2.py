"""Stage-2 scoring of the dual-parent candidates kept by the pre-filter (Phase 1, Deep Research Idea #29).

`prepare --cut K` writes, per dataset, the unique (molecule, key, SMILES) candidates that the FLARE v2 + ens4
pre-filter keeps at cut size K in any of noref/twins x Condition A/B (folds 0 to 4), less every (molecule, key) pair
that the installed Reach v2 Stage-2 table (`build/track2_reach_v2/score_cache/`, main checkout, read-only) already
holds, and counts them. At 10,000 or
fewer in all, `local --cut K` scores them on CPU through the `wave_d_s4_t1a` stack with
`pipeline/isomer_rank/colab_batch_score.py --mode local` (ens4, GLACIER v2, FLARE v1, FLARE v2, ICEBERG backfill; 4
processes, 1 thread each, under `nice -n 10`, no shared simulation store). Above 10,000, `prepare` writes one
combined candidates table and spectra table for ONE Colab session and runs only `--mode plan`; the coordinator
allocates the GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline.formula_to_isomer import dual_parent_recomb_gen as DPR
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
P1 = OUT / "track2_dual_parent_recomb" / "phase1"
ST2 = OUT / "track2_dual_parent_recomb" / "stage2"
DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
MODES = ("noref", "twins")
CONDS = ("A", "B")
RAW_CAP = 64
LOCAL_SCORE_CAP = 10_000
SCORERS = "ens4,glacier_v2,flare_v1,flare_v2,iceberg"
PROFILE = "wave_d_s4_t1a"
# The installed Reach v2 Stage-2 tables (read-only, main checkout): their pairs are never scored again.
INSTALLED_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
# The checkpoints the installed tables were scored with (their CPU top-up passed the same paths); the SHA-256 values
# in our scoring record are checked against the installed manifest after the run.
_CK = {
    "ens4": [INPUTS / "isomer_rank/ranker" / n for n in
             ("ranker_v2_v2_A_best_ema.pt", "ranker_v2_v2_B_best_ema.pt", "sim67.pt", "final30B.pt")],
    "glacier_pos": INPUTS / "glacier/s3_arm3_v2.pt", "glacier_neg": INPUTS / "glacier/s3_neg_v2.pt",
    "flare_v1": INPUTS / "flare/flare_v1_last.pt", "flare_v2": INPUTS / "flare/flare_v2_ema.pt",
    "iceberg": INPUTS / "iceberg/iceberg_timstof_inten_best.pt",
}
CKPT_ARGS = [
    "--ranker-ckpts", ",".join(str(p) for p in _CK["ens4"]),
    "--glacier-pos-ckpt", str(_CK["glacier_pos"]), "--glacier-neg-ckpt", str(_CK["glacier_neg"]),
    "--flare-v1-ckpt", str(_CK["flare_v1"]), "--flare-v2-ckpt", str(_CK["flare_v2"]), "--iceberg-ckpt", str(_CK["iceberg"]),
]
STAGE2_RENAME = {"glacier_v2_hybrid": "glacier_v2", "flare_v1_score": "flare_v1", "flare_v2_score": "flare_v2",
                 "iceberg_hybrid": "iceberg_bf"}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kept_candidates(ds: str, cut: int) -> pd.DataFrame:
    """The unique candidates the pre-filter keeps at `cut` in any mode and condition (rows of folds 0-4 only)."""
    e = pd.read_parquet(P1 / "scores" / f"{ds}_stage1_ens4.parquet")
    f = pd.read_parquet(P1 / "scores" / f"{ds}_stage1_flare2.parquet")
    ens4 = {(a, b): float(v) for a, b, v in zip(e["molecule_id"], e["smiles"], e["score"])}
    fl2 = {(a, b): float(v) for a, b, v in zip(f["molecule_id"], f["smiles"], f["score"])}
    out: dict[tuple[str, str], dict] = {}
    for mode in MODES:
        for cond in CONDS:
            g = json.loads((P1 / "gen" / f"{ds}_{mode}_{cond}.json").read_text())
            raw = {m: rr[:RAW_CAP] for m, rr in g["rows"].items()}
            kept = DPR.prefilter_dual_parent(raw, ens4, fl2, cap=int(cut))
            for m, rr in kept.items():
                for r in rr:
                    k = (str(m), str(r["key"]))
                    rec = out.setdefault(k, {"molecule_id": k[0], "key": k[1], "smiles": str(r["smiles"]),
                                             "formula_key": int(r["formula_key"]), "where": []})
                    rec["where"].append(f"{mode}/{cond}")
    df = pd.DataFrame(sorted(out.values(), key=lambda r: (r["molecule_id"], r["key"])))
    if not df.empty:
        df["where"] = df["where"].map(lambda x: ",".join(x))
    return df


def installed_pairs(ds: str) -> set[tuple[str, str]]:
    """(molecule_id, key) pairs that the installed Reach v2 Stage-2 table already scored (read-only)."""
    p = INSTALLED_CACHE / f"{ds}_stage2_scores.parquet"
    t = pd.read_parquet(p, columns=["molecule_id", "key"]).astype(str)
    return set(zip(t["molecule_id"], t["key"]))


def run_prepare(cut: int) -> dict:
    ST2.mkdir(parents=True, exist_ok=True)
    counts = {}
    kept_all = {}
    already = {}
    files = {}
    frames = []
    for ds in DEV_DATASETS:
        if not (P1 / "scores" / f"{ds}_stage1_ens4.parquet").is_file():
            continue
        df_all = kept_candidates(ds, cut)
        have = installed_pairs(ds)
        hit = [(m, k) in have for m, k in zip(df_all["molecule_id"], df_all["key"])] if len(df_all) else []
        df = df_all.loc[[not h for h in hit]].reset_index(drop=True) if len(df_all) else df_all
        p = ST2 / f"{ds}_k{cut}_candidates.parquet"
        df.to_parquet(p, index=False)
        kept_all[ds] = int(len(df_all))
        already[ds] = int(sum(hit))
        counts[ds] = int(len(df))
        files[str(p)] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
        frames.append(df.assign(dataset=ds))
    total = int(sum(counts.values()))
    rec = {"cut": cut, "kept_pairs_by_dataset": kept_all, "already_scored_by_installed_table": already,
           "installed_cache": str(INSTALLED_CACHE),
           "installed_tables_sha256": {ds: _sha256(INSTALLED_CACHE / f"{ds}_stage2_scores.parquet") for ds in kept_all},
           "pairs_by_dataset": counts, "total_pairs": total, "local_score_cap": LOCAL_SCORE_CAP,
           "decision": "local" if total <= LOCAL_SCORE_CAP else "plan", "files": files}
    if total > LOCAL_SCORE_CAP:
        allc = pd.concat(frames, ignore_index=True)
        cp = ST2 / f"all_k{cut}_candidates.parquet"
        allc[["molecule_id", "key", "smiles"]].to_parquet(cp, index=False)
        sp_frames = []
        for ds in counts:
            sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            s = pd.read_parquet(sp)
            sp_frames.append(s[s["molecule_id"].astype(str).isin(set(allc.loc[allc["dataset"] == ds, "molecule_id"]))])
        spp = ST2 / f"all_k{cut}_spectra.parquet"
        pd.concat(sp_frames, ignore_index=True).to_parquet(spp, index=False)
        plan_out = ST2 / f"all_k{cut}_plan"
        cmd = [str(ROOT / ".venv/bin/python"), "-I", str(ROOT / "pipeline/isomer_rank/colab_batch_score.py"), "--mode", "plan",
               "--candidates", str(cp), "--spectra", str(spp), "--out", str(plan_out), "--profile", PROFILE,
               "--scorers", SCORERS, "--session", "dual-parent-recomb-1"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        (ST2 / f"all_k{cut}_plan.stdout.json").write_text(r.stdout)
        rec["plan_command"] = " ".join(cmd)
        rec["plan_returncode"] = r.returncode
        rec["files"][str(cp)] = {"bytes": cp.stat().st_size, "sha256": _sha256(cp)}
        rec["files"][str(spp)] = {"bytes": spp.stat().st_size, "sha256": _sha256(spp)}
    (ST2 / f"prepare_k{cut}.json").write_text(json.dumps(rec, indent=1) + "\n")
    _log(json.dumps({k: v for k, v in rec.items() if k != "files"}))
    return rec


def _score_dirs(ds: str, cut: int) -> list[tuple[Path, Path]]:
    """(output dir, candidates file) of each scoring run of a dataset: one whole-dataset run, or its shards."""
    out = ST2 / f"{ds}_k{cut}_out"
    if (out / "scores.parquet").is_file():
        return [(out, ST2 / f"{ds}_k{cut}_candidates.parquet")]
    return [(d, ST2 / f"{ds}_k{cut}_shards" / f"{d.name}_candidates.parquet")
            for d in sorted(out.glob("shard_*")) if d.is_dir()]


def check_scored(cut: int) -> dict:
    """Each local run scored exactly its candidates, with the installed tables' checkpoints and parity config; the runs
    of a dataset together cover its candidates file once. Writes `{ds}_k{cut}_scores.parquet` (all runs)."""
    rec = json.loads((ST2 / f"prepare_k{cut}.json").read_text())
    man = json.loads((INSTALLED_CACHE / "score_cache_manifest.json").read_text())
    want_ck = {k: v["sha256"] for k, v in man["checkpoints"].items()}
    out = {}
    for ds, n in rec["pairs_by_dataset"].items():
        if n == 0:
            continue
        runs = []
        parts = []
        for d, cand_p in _score_dirs(ds, cut):
            r = json.loads((d / "scores.record.json").read_text())
            sha = _sha256(d / "scores.parquet")
            if sha != r["output"]["scores_sha256"]:
                raise SystemExit(f"{d}: scores SHA-256 differs from its record")
            if _sha256(cand_p) != r["inputs"]["candidates_sha256"]:
                raise SystemExit(f"{d}: it scored another candidates file than {cand_p}")
            got_ck = {k: v.get("sha256") for k, v in (r.get("checkpoints") or {}).items()}
            if got_ck != want_ck:
                raise SystemExit(f"{d}: checkpoints differ from the installed manifest: {got_ck} vs {want_ck}")
            if not (r.get("parity_config") or {}).get("tf32_disabled"):
                raise SystemExit(f"{d}: TF32 not disabled")
            if sorted(r.get("scorers") or []) != sorted(SCORERS.split(",")):
                raise SystemExit(f"{d}: scorers {r.get('scorers')}")
            sc = pd.read_parquet(d / "scores.parquet").rename(columns=STAGE2_RENAME)
            c = pd.read_parquet(cand_p)
            if set(zip(sc["molecule_id"].astype(str), sc["key"].astype(str))) != set(zip(c["molecule_id"].astype(str), c["key"].astype(str))):
                raise SystemExit(f"{d}: scored pairs differ from its candidates file")
            parts.append(sc)
            runs.append({"dir": str(d), "scores_sha256": sha, "rows": int(len(sc)), "candidates_sha256": r["inputs"]["candidates_sha256"],
                         "timing_s": r.get("timing_s"), "device": r.get("device"), "processes": (r.get("runtime_limits") or {}).get("processes")})
        if not parts:
            raise SystemExit(f"[{ds}] not scored")
        sc = pd.concat(parts, ignore_index=True)
        sc["molecule_id"] = sc["molecule_id"].astype(str)
        sc["key"] = sc["key"].astype(str)
        if sc.duplicated(["molecule_id", "key"]).any():
            raise SystemExit(f"[{ds}] a pair was scored by two runs")
        cand = pd.read_parquet(ST2 / f"{ds}_k{cut}_candidates.parquet")
        if set(zip(sc["molecule_id"], sc["key"])) != set(zip(cand["molecule_id"].astype(str), cand["key"].astype(str))):
            raise SystemExit(f"[{ds}] the runs do not cover the candidates file exactly")
        sc = sc.sort_values(["molecule_id", "key"]).reset_index(drop=True)
        allp = ST2 / f"{ds}_k{cut}_scores.parquet"
        sc.to_parquet(allp, index=False)
        out[ds] = {"scores": str(allp), "bytes": allp.stat().st_size, "sha256": _sha256(allp), "rows": int(len(sc)),
                   "runs": runs, "glacier_finite": int(sc["glacier_v2"].notna().sum()),
                   "iceberg_finite": int(sc["iceberg_bf"].notna().sum())}
    (ST2 / f"scored_k{cut}.json").write_text(json.dumps({"cut": cut, "checkpoints_sha256": want_ck, "datasets": out}, indent=1) + "\n")
    _log(json.dumps({ds: {k: v for k, v in o.items() if k != "runs"} for ds, o in out.items()})[:2000])
    return out


def _shard_tasks(cut: int, rec: dict, shard_pairs: int) -> list[tuple[str, Path, Path]]:
    """Split each unscored dataset's candidates by molecule into shards of about `shard_pairs` pairs."""
    tasks = []
    for ds, n in rec["pairs_by_dataset"].items():
        if n == 0 or (ST2 / f"{ds}_k{cut}_out" / "scores.parquet").is_file():
            continue
        cand = pd.read_parquet(ST2 / f"{ds}_k{cut}_candidates.parquet")
        sdir = ST2 / f"{ds}_k{cut}_shards"
        sdir.mkdir(parents=True, exist_ok=True)
        groups: list[list[str]] = [[]]
        size = 0
        for mid, cnt in cand.groupby("molecule_id", sort=True).size().items():
            if size >= shard_pairs:
                groups.append([])
                size = 0
            groups[-1].append(str(mid))
            size += int(cnt)
        for i, mids in enumerate(groups):
            name = f"shard_{i:02d}"
            cp = sdir / f"{name}_candidates.parquet"
            sub = cand[cand["molecule_id"].astype(str).isin(set(mids))][["molecule_id", "key", "smiles"]]
            if not cp.is_file():
                sub.to_parquet(cp, index=False)
            od = ST2 / f"{ds}_k{cut}_out" / name
            if not (od / "scores.parquet").is_file():
                tasks.append((ds, cp, od))
    return tasks


def run_local(cut: int, jobs: int, shard_pairs: int) -> None:
    """Score the new pairs on CPU: `jobs` concurrent single-process, single-thread runs of `colab_batch_score.py
    --mode local` over molecule shards (`jobs` <= the CPU budget's cores), each under `nice -n 10`."""
    rec = json.loads((ST2 / f"prepare_k{cut}.json").read_text())
    if rec["total_pairs"] > LOCAL_SCORE_CAP:
        raise SystemExit(f"{rec['total_pairs']} pairs > {LOCAL_SCORE_CAP}: local scoring is not allowed; use the plan")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "NUMBA_NUM_THREADS": "1"}
    tasks = _shard_tasks(cut, rec, shard_pairs)
    _log(f"{len(tasks)} shard runs, {jobs} at a time")
    running: list[tuple[subprocess.Popen, str, float]] = []
    t_all = time.time()
    while tasks or running:
        while tasks and len(running) < jobs:
            ds, cp, od = tasks.pop(0)
            od.parent.mkdir(parents=True, exist_ok=True)
            cmd = ["nice", "-n", "10", str(ROOT / ".venv/bin/python"), "-I", str(ROOT / "pipeline/isomer_rank/colab_batch_score.py"),
                   "--mode", "local", "--candidates", str(cp), "--dataset", ds, "--out", str(od), "--profile", PROFILE,
                   "--scorers", SCORERS, "--device", "cpu", "--processes", "1", "--threads", "1", "--no-local-stores",
                   "--flare-mol-batch-size", "256", *CKPT_ARGS]
            lf = (od.parent / f"{od.name}.log").open("w")
            running.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT), f"{ds}/{od.name}", time.time()))
            _log(f"start {ds}/{od.name}")
        time.sleep(5)
        still = []
        for p, name, t0 in running:
            rc = p.poll()
            if rc is None:
                still.append((p, name, t0))
            elif rc != 0:
                for q, _, _ in still + [x for x in running if x[0] is not p]:
                    q.kill()
                raise SystemExit(f"local scoring failed for {name} (rc={rc})")
            else:
                _log(f"done {name} in {time.time() - t0:.0f} s")
        running = still
    _log(f"all shard runs done in {time.time() - t_all:.0f} s")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("prepare", "local", "check"))
    ap.add_argument("--cut", type=int, required=True)
    ap.add_argument("--jobs", type=int, default=4, help="concurrent single-process scoring runs (at most 4)")
    ap.add_argument("--shard-pairs", type=int, default=400, help="pairs per molecule shard")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        run_prepare(a.cut)
    elif a.cmd == "local":
        if not 1 <= a.jobs <= 4:
            raise SystemExit("--jobs must be 1 to 4")
        run_local(a.cut, a.jobs, a.shard_pairs)
        check_scored(a.cut)
    else:
        check_scored(a.cut)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
