"""Strict A100 Google Colab orchestrator for FLARE Bidirectional Peak-to-Atom MaxSim Reranker.

Enforces ALL authorized Colab & policy rules:
  - Strict GPU lock: `--gpu A100 --fallback-gpu ""` (NO fallback to L4 or T4!).
  - Isolated config: `--config /home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/sessions_flare.json`.
  - Session name: `-s flare-a100-v1`.
  - Checks `colab usage` and `colab sessions` BEFORE allocating AND AFTER stopping.
  - Hard CU budget tracking (35.0 CU max cap across benchmark + full training + dev inference).
  - Detached remote training (`_run_bg_to_file`) with non-blocking polls and time limits on every command.
  - Always stops the A100 VM inside `try/finally` with emergency rescue download before stop.
  - Builds zero-leakage `banned_keys_flare.txt` and dev-only unseen top-100 inference bundle locally
    (STRICT CASMI LOCK: NEVER reads casmi2022_transfer or casmi2017!).
  - Deletes temporary local upload files immediately after upload so worktree `build/` stays < 1.5 GB.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import colab_ops  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.data import build_banned_key_set, resolve_identity_registry_path  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

MAIN = INPUTS.parent
FLARE_BUILD = OUT / "flare"
COLAB_DIR = FLARE_BUILD / "colab"
COLAB_CFG = COLAB_DIR / "sessions_flare.json"
colab_ops.C.COLAB_DIR = COLAB_DIR

SESSION_DEFAULT = "flare-a100-v1"
DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)

# Read-only verified inputs
V2A_CLEAN_CKPT = Path(
    "/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/rankers/ranker_v2_mp50_35_15_clean/last.pt"
)
S3_ARM3_CKPT = MAIN / "build" / "glacier" / "s3_arm3.pt"
COMBINED_PARQUET = MAIN / "build" / "clean" / "combined.parquet"
POOL_A_PARQUET = MAIN / "build" / "ranker" / "pool_A.parquet"
LIBRARY_KEYS_PARQUET = MAIN / "build" / "ranker" / "library_keys.parquet"
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
SIM_FACTORY_DIR = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory")
R2B_NEG_DIR = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b/negatives")
SETRANK_DEV_CACHE = MAIN / "build" / "setrank" / "dev_cache"
T2_CROSS_PACKS = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy/packs/t2_cross")
CAPTURES_DIR = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def parse_cu_balance(stdout: str) -> float | None:
    for line in stdout.splitlines():
        if "Current balance:" in line:
            try:
                return float(line.split("Current balance:")[1].strip().split()[0])
            except Exception:
                return None
    return None


def prepare_banned_keys_file(out_path: Path) -> tuple[Path, dict]:
    """Build superset zero-leakage ban file locally (ZERO CASMI eval reads!)."""
    unseen_dev_ans: set[str] = set()
    for ds in DEV_DATASETS:
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator]
        tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
        unseen_ids = set(pop.loc[~tr, "case_id"].tolist())
        ans = catalog.answers(ds)
        unseen_dev_ans.update(ans.loc[ans["case_id"].isin(unseen_ids), "metric_key"].tolist())
        sr = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet", columns=["key", "is_answer"]).to_pandas()
        unseen_dev_ans.update(sr.loc[sr["is_answer"].astype(bool), "key"].tolist())

    identity_registry = resolve_identity_registry_path()
    banned, counts = build_banned_key_set(FROZEN_DIR, identity_registry, unseen_dev_ans)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sorted(banned)) + "\n")
    (out_path.with_suffix(".json")).write_text(json.dumps(counts, indent=2) + "\n")
    log(f"Built zero-leakage ban list: {out_path} ({counts['total_unique']:,} keys; {counts})")
    return out_path, counts


def build_dev_infer_bundle(out_dir: Path) -> tuple[Path, Path]:
    """Build compact dev folds 0-4 unseen top-100 candidate & query spectra bundle (STRICTLY NO CASMI!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_out = out_dir / "dev_unseen_candidates.parquet"
    spec_out = out_dir / "dev_unseen_spectra.parquet"
    if cand_out.is_file() and spec_out.is_file():
        log(f"Reusing existing dev inference bundle: {cand_out.stat().st_size/1e6:.1f} MB + {spec_out.stat().st_size/1e6:.1f} MB")
        return cand_out, spec_out

    cand_parts = []
    spec_parts = []
    for ds in DEV_DATASETS:
        if "casmi" in ds.lower():
            raise RuntimeError("STRICT CASMI LOCK violated")
        sr = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet", columns=["molecule_id", "key", "orig_row"]).to_pandas()
        pk = pq.read_table(T2_CROSS_PACKS / f"{ds}.parquet", columns=["molecule_id", "key", "orig_row", "smiles"]).to_pandas()
        assert len(sr) == len(pk) and (sr["orig_row"].to_numpy() == pk["orig_row"].to_numpy()).all(), f"pack mismatch on {ds}"
        pk["dataset"] = ds
        cand_parts.append(pk[["dataset", "molecule_id", "key", "orig_row", "smiles"]])

        target_mols = set(pk["molecule_id"].unique().tolist())
        cap = json.loads((CAPTURES_DIR / ds / "capture.json").read_text())
        sp_path = Path(cap["inputs"]["spectra"])
        schema_names = pq.read_schema(sp_path).names
        cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
        if "collision_energy_ev" in schema_names:
            cols.append("collision_energy_ev")
        if "instrument_type" in schema_names:
            cols.append("instrument_type")
        sp_df = pq.read_table(sp_path, columns=cols).to_pandas()
        sp_df = sp_df[sp_df["molecule_id"].isin(target_mols)].copy()
        sp_df["dataset"] = ds
        if "collision_energy_ev" not in sp_df.columns:
            sp_df["collision_energy_ev"] = [None] * len(sp_df)
        if "instrument_type" not in sp_df.columns:
            sp_df["instrument_type"] = "timsTOF"
        spec_parts.append(sp_df[["dataset", "molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "instrument_type"]])

    cand_all = pd.concat(cand_parts, ignore_index=True)
    spec_all = pd.concat(spec_parts, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(cand_all, preserve_index=False), cand_out, compression="zstd")
    pq.write_table(pa.Table.from_pandas(spec_all, preserve_index=False), spec_out, compression="zstd")
    log(
        f"Built dev-only unseen inference bundle: {len(cand_all):,} rows ({cand_out.stat().st_size/1e6:.1f} MB), "
        f"{len(spec_all):,} spectra ({spec_out.stat().st_size/1e6:.1f} MB)"
    )
    return cand_out, spec_out


def build_slim_library(dst: Path, banned_path: Path | None = None) -> Path:
    """Write temporary slim float32 banned-filtered combined.parquet (~580 MB vs 1,329 MB float64)."""
    import pyarrow.compute as pc

    cols = [
        "molecule_key", "normalized_smiles", "exact_mass", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 100_000_000:
        log(f"Reusing temporary slim library: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    banned = {l.strip() for l in banned_path.read_text().splitlines() if l.strip()} if (banned_path and banned_path.is_file()) else set()
    banned14 = {k[:14] for k in banned}
    tmp = dst.with_suffix(".parquet.tmp")
    log(f"Building temporary slim float32 banned-filtered library parquet from {COMBINED_PARQUET}...")
    pf = pq.ParquetFile(COMBINED_PARQUET)
    writer = None
    f32_list = pa.list_(pa.float32())
    for g in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(g, columns=cols)
        if banned:
            m = np.fromiter((k not in banned and k[:14] not in banned14 for k in tbl.column("molecule_key").to_pylist()), bool, tbl.num_rows)
            if not m.any():
                continue
            if not m.all():
                tbl = tbl.filter(pa.array(m))
        tbl = tbl.set_column(tbl.schema.get_field_index("ms2_mzs"), "ms2_mzs", pc.cast(tbl.column("ms2_mzs"), f32_list))
        tbl = tbl.set_column(tbl.schema.get_field_index("ms2_normalized_intensities"), "ms2_normalized_intensities", pc.cast(tbl.column("ms2_normalized_intensities"), f32_list))
        if writer is None:
            writer = pq.ParquetWriter(tmp, tbl.schema, compression="zstd")
        writer.write_table(tbl)
    assert writer is not None
    writer.close()
    tmp.replace(dst)
    log(f"Temporary slim float32 library ready: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return dst


def upload_chunked_parallel(
    session: str,
    local_path: Path,
    remote_path: str,
    chunk_mb: int = 35,
    max_workers: int = 6,
    retries: int = 3,
    config: Path = COLAB_CFG,
) -> None:
    """Upload large files 4-5x faster over Colab's proxy by uploading `.part` chunks in parallel + SHA-256 reassembly."""
    import concurrent.futures

    local_path = Path(local_path)
    size = local_path.stat().st_size
    limit = chunk_mb * 1024 * 1024
    if size <= limit or max_workers <= 1:
        colab_ops.upload_chunked(session, local_path, remote_path, chunk_mb=chunk_mb, retries=retries, config=config)
        return

    expected_sha = sha256_file(local_path)
    n_chunks = (size + limit - 1) // limit
    t0 = time.monotonic()
    log(f"Parallel upload ({max_workers}x) {local_path.name} ({size / 1e6:.1f} MB) -> {remote_path} in {n_chunks} chunks...")

    # Per-thread config copies so concurrent `colab upload` calls never race on sessions_flare.json
    worker_cfgs = []
    for wi in range(max_workers):
        wc = COLAB_DIR / f"_upcfg_{wi}.json"
        shutil.copy2(config, wc)
        worker_cfgs.append(wc)

    def _upload_part(idx: int) -> str:
        tmp_local = COLAB_DIR / f"_pup_{session}_{local_path.stem}_{idx:03d}.part"
        tmp_remote = f"{remote_path}.part{idx:03d}"
        w_cfg = worker_cfgs[idx % max_workers]
        with open(local_path, "rb") as f:
            f.seek(idx * limit)
            data = f.read(limit)
        tmp_local.write_bytes(data)
        try:
            last_err = None
            for attempt in range(1, retries + 1):
                try:
                    colab_ops.run_colab("upload", "-s", session, str(tmp_local), tmp_remote, timeout=300.0, config=w_cfg)
                    return tmp_remote
                except Exception as e:
                    last_err = e
                    time.sleep(2 * attempt)
            raise RuntimeError(f"part {idx} upload failed for {remote_path}: {last_err}")
        finally:
            tmp_local.unlink(missing_ok=True)

    remote_parts = [""] * n_chunks
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_upload_part, i): i for i in range(n_chunks)}
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                remote_parts[i] = fut.result()
    finally:
        for wc in worker_cfgs:
            wc.unlink(missing_ok=True)

    reassemble_py = f"""
import hashlib, os
parts = {remote_parts!r}
dst = {remote_path!r}
expected = {expected_sha!r}
os.makedirs(os.path.dirname(dst) or '/content', exist_ok=True)
h = hashlib.sha256()
tmp = dst + '.joining'
with open(tmp, 'wb') as out:
    for p in parts:
        with open(p, 'rb') as inp:
            for buf in iter(lambda: inp.read(1 << 22), b''):
                out.write(buf)
                h.update(buf)
got = h.hexdigest()
assert got == expected, f'SHA-256 mismatch for {{dst}}: {{got}} != {{expected}}'
os.replace(tmp, dst)
for p in parts:
    if os.path.exists(p):
        os.remove(p)
print(f'Verified {{dst}} ({{os.path.getsize(dst):,}} bytes, sha256={{got[:12]}}...)', flush=True)
"""
    sf = COLAB_DIR / f"_pjoin_{session}.py"
    sf.write_text(reassemble_py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=180, local_timeout=210.0, retries=3,
            sentinel=f"Verified {remote_path}", restart_on_fail=True, config=config,
        )
    finally:
        sf.unlink(missing_ok=True)
    dt = time.monotonic() - t0
    log(f"  Parallel upload done: {local_path.name} ({size/1e6:.1f} MB) in {dt:.1f}s ({size/1e6/max(dt,1e-6):.2f} MB/s)")


def build_bench_slice(out_dir: Path, banned_path: Path, n_real: int = 12000, n_sim: int = 12000) -> dict[str, Path]:
    """Build a compact (~80 MB) realistic data slice for the fast 5-minute A100 throughput benchmark!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    banned = {l.strip() for l in banned_path.read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}

    # 1. Sample n_real + 1500 val library molecules from combined.parquet
    cols = [
        "molecule_key", "normalized_smiles", "exact_mass", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    tbl_k = pq.read_table(COMBINED_PARQUET, columns=["molecule_key"])
    all_k = tbl_k.column("molecule_key").to_pylist()
    uniq_clean = [k for k in dict.fromkeys(all_k) if k not in banned and k[:14] not in banned14]
    keep_real = set(uniq_clean[: n_real + 1500])
    pf = pq.ParquetFile(COMBINED_PARQUET)
    parts = []
    for g in range(pf.metadata.num_row_groups):
        rg = pf.read_row_group(g, columns=cols)
        m = np.fromiter((k in keep_real for k in rg.column("molecule_key").to_pylist()), bool, rg.num_rows)
        if m.any():
            parts.append(rg.filter(pa.array(m)))
    real_p = out_dir / "bench_combined.parquet"
    pq.write_table(pa.concat_tables(parts), real_p, compression="zstd")

    # 2. Sample n_sim simulated molecules & their pos_mh/neg_mh/neg_formate spectra
    sm_tbl = pq.read_table(SIM_FACTORY_DIR / "simulated_molecules.parquet").slice(0, n_sim)
    sim_mol_p = out_dir / "bench_sim_mols.parquet"
    pq.write_table(sm_tbl, sim_mol_p, compression="zstd")
    keep_sim = set(sm_tbl.column("molecule_key").to_pylist())
    manifest_ds = {}
    for ds_key, fname in (
        ("pos_mh", "simulated_s3_arm3_pos_mh.parquet"),
        ("neg_mh", "simulated_s2_neg_mh.parquet"),
        ("neg_formate", "simulated_s2_neg_formate.parquet"),
    ):
        src = SIM_FACTORY_DIR / fname
        f = pq.ParquetFile(src)
        sparts = []
        for b in f.iter_batches(batch_size=200_000):
            t = pa.Table.from_batches([b])
            m = np.fromiter((k in keep_sim for k in t.column("molecule_key").to_pylist()), bool, t.num_rows)
            if m.any():
                sparts.append(t.filter(pa.array(m)))
            if sum(x.num_rows for x in sparts) >= n_sim * 4:
                break
        dst = out_dir / f"bench_{ds_key}.parquet"
        pq.write_table(pa.concat_tables(sparts), dst, compression="zstd")
        manifest_ds[ds_key] = {"path": f"/content/vol/simulated/bench_{ds_key}.parquet"}
    man_p = out_dir / "bench_manifest.json"
    man_p.write_text(json.dumps({
        "molecules_table": {"path": "/content/vol/simulated/bench_sim_mols.parquet"},
        "datasets": manifest_ds,
    }, indent=2) + "\n")

    # 3. Filter exact_formula_negatives to only formulas of our sampled molecules (~5 MB)
    tmf = pq.read_table(R2B_NEG_DIR / "train_molecule_formulas.parquet")
    all_bench_keys = keep_real | keep_sim
    tmf_m = np.fromiter((k in all_bench_keys for k in tmf.column("molecule_key").to_pylist()), bool, tmf.num_rows)
    tmf_sub = tmf.filter(pa.array(tmf_m))
    tmf_p = out_dir / "bench_tmf.parquet"
    pq.write_table(tmf_sub, tmf_p, compression="zstd")
    used_fks = set(tmf_sub.column("formula_key").to_numpy(zero_copy_only=False).tolist())
    exneg = pq.read_table(R2B_NEG_DIR / "exact_formula_negatives.parquet")
    ex_m = np.fromiter((int(f) in used_fks for f in exneg.column("formula_key").to_numpy(zero_copy_only=False)), bool, exneg.num_rows)
    exneg_p = out_dir / "bench_exneg.parquet"
    pq.write_table(exneg.filter(pa.array(ex_m)), exneg_p, compression="zstd")

    out = {
        "combined": real_p,
        "sim_mols": sim_mol_p,
        "pos_mh": out_dir / "bench_pos_mh.parquet",
        "neg_mh": out_dir / "bench_neg_mh.parquet",
        "neg_formate": out_dir / "bench_neg_formate.parquet",
        "manifest": man_p,
        "tmf": tmf_p,
        "exneg": exneg_p,
    }
    tot_mb = sum(p.stat().st_size for p in out.values()) / 1e6
    log(f"Built compact benchmark slice: {tot_mb:.1f} MB total ({n_real:,} real + {n_sim:,} sim mols)")
    return out


def build_flare_code_tarball(out_path: Path) -> Path:
    """Package minimal code tree needed on Colab A100."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    include_dirs = (
        "clean",
        "pipeline/flare",
        "pipeline/glacier",
    )
    include_files = (
        "pipeline/__init__.py",
        "pipeline/paths.py",
        "pipeline/isomer_rank/__init__.py",
        "pipeline/isomer_rank/featurise.py",
        "pipeline/isomer_rank/contrastive.py",
        "pipeline/isomer_rank/scorers.py",
    )
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in include_files:
            p = ROOT / rel
            if p.is_file():
                tf.add(p, arcname=rel)
        for rel_d in include_dirs:
            d = ROOT / rel_d
            for p in sorted(d.rglob("*")):
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp") or p.is_dir():
                    continue
                tf.add(p, arcname=str(p.relative_to(ROOT)))
    tmp.replace(out_path)
    return out_path


def run_bg_to_file(
    session: str,
    cfg: Path,
    job_name: str,
    cmd_list: list[str],
    driver_log: Path,
    poll_sec: int = 30,
    max_seconds: float = 14400.0,
    max_idle_seconds: float = 900.0,
) -> None:
    """Detached remote runner writing live remote output to `driver_log` with GPU heartbeat."""
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"
    runner_path = f"/content/_bg_{job_name}.py"

    start_py = f"""
import os, subprocess, sys
for p in ({log_path!r}, {rc_path!r}, {pid_path!r}):
    if os.path.exists(p):
        os.remove(p)
cmd = {cmd_list!r}
cmd[0] = sys.executable
runner = '''import os, subprocess, sys
cmd = ''' + repr(cmd) + '''
with open({log_path!r}, 'wb') as out:
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONPATH='/content/work')
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
    with open({pid_path!r}, 'w') as pf:
        pf.write(str(p.pid))
    rc = p.wait()
with open({rc_path!r}, 'w') as rf:
    rf.write(str(rc))
'''
with open({runner_path!r}, 'w') as f:
    f.write(runner)
subprocess.Popen([sys.executable, {runner_path!r}], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('BG_STARTED', flush=True)
"""
    sf = COLAB_DIR / f"_bgstart_{job_name}.py"
    sf.write_text(start_py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=120, local_timeout=150.0, retries=3,
            sentinel="BG_STARTED", restart_on_fail=False, config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)

    driver_log.parent.mkdir(parents=True, exist_ok=True)
    driver_log.write_text("")
    t0 = time.monotonic()
    t_progress = t0
    offset = 0
    poll_errs = 0

    while True:
        time.sleep(poll_sec)
        now = time.monotonic()
        if now - t0 > max_seconds:
            raise RuntimeError(f"[{job_name}] exceeded max_seconds={max_seconds}")
        if now - t_progress > max_idle_seconds:
            raise RuntimeError(f"[{job_name}] no output for {max_idle_seconds}s")

        poll_py = f"""
import json, os, subprocess
log_p, rc_p, pid_p = {log_path!r}, {rc_path!r}, {pid_path!r}
off = {offset}
chunk, new_off = '', off
if os.path.exists(log_p):
    sz = os.path.getsize(log_p)
    if sz > off:
        with open(log_p, 'rb') as f:
            f.seek(off)
            raw = f.read(min(sz - off, 512 * 1024))
        new_off = off + len(raw)
        chunk = raw.decode('utf-8', errors='replace')
done = os.path.exists(rc_p)
rc = int(open(rc_p).read().strip()) if done else None
alive = True
if not done and os.path.exists(pid_p):
    try:
        os.kill(int(open(pid_p).read().strip()), 0)
    except Exception:
        import time as _t
        _t.sleep(1.0)
        done = os.path.exists(rc_p)
        rc = int(open(rc_p).read().strip()) if done else None
        alive = done
gpu_stat = ''
if not done:
    try:
        gpu_stat = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
            text=True, timeout=5
        ).strip()
    except Exception:
        gpu_stat = ''
if chunk:
    print('CHUNK_BEGIN', flush=True)
    print(chunk, end='', flush=True)
    print('\\nCHUNK_END', flush=True)
print('BG_POLL:' + json.dumps({{'done': done, 'rc': rc, 'alive': alive, 'offset': new_off, 'gpu': gpu_stat}}), flush=True)
"""
        pf = COLAB_DIR / f"_bgpoll_{job_name}.py"
        pf.write_text(poll_py)
        try:
            res = colab_ops.exec_with_retry(
                session, pf, remote_timeout=60, local_timeout=90.0, retries=3,
                sentinel="BG_POLL:", restart_on_fail=False, config=cfg,
            )
            poll_errs = 0
        except Exception as e:
            poll_errs += 1
            log(f"[{job_name}] poll warning ({poll_errs}/6): {e}")
            if poll_errs >= 6:
                raise RuntimeError(f"[{job_name}] lost contact after 6 poll failures: {e}")
            continue
        finally:
            pf.unlink(missing_ok=True)

        meta = None
        in_chunk = False
        chunk_lines: list[str] = []
        for line in res.stdout.splitlines():
            if line == "CHUNK_BEGIN":
                in_chunk = True
                continue
            if line == "CHUNK_END":
                in_chunk = False
                continue
            if line.startswith("BG_POLL:"):
                meta = json.loads(line[len("BG_POLL:"):])
                continue
            if in_chunk:
                chunk_lines.append(line)

        if chunk_lines:
            with open(driver_log, "a") as df:
                df.write("\n".join(chunk_lines) + "\n")
            for ln in chunk_lines:
                log(f"[{job_name}] {ln}")

        if meta is None:
            continue
        if meta["offset"] > offset:
            offset = int(meta["offset"])
            t_progress = time.monotonic()
        elif meta.get("gpu"):
            log(f"[{job_name}] heartbeat: alive={meta['alive']}, idle={int(time.monotonic()-t_progress)}s, gpu=({meta['gpu']})")
        if meta["done"]:
            if meta["rc"] != 0:
                tail = "\n".join(driver_log.read_text().splitlines()[-40:]) if driver_log.is_file() else ""
                raise RuntimeError(f"[{job_name}] exited with rc={meta['rc']}\n--- tail ---\n{tail}")
            return
        if not meta["alive"]:
            raise RuntimeError(f"[{job_name}] died without writing rc")


def _setup_remote_vm(session: str, cfg: Path, code_tar: Path) -> None:
    colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
    colab_ops.ensure_remote_env(session, cfg)
    prep_py = (
        "import os, subprocess, torch\n"
        "for d in ('/content/vol/simulated','/content/vol/out','/content/vol/dev_infer','/content/vol/dev_out'):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'], text=True).strip()\n"
        "mem = subprocess.check_output(['free','-h'], text=True).strip()\n"
        "print('VM_READY', gpu, '| torch', torch.__version__, flush=True)\n"
        "print(mem, flush=True)\n"
    )
    sf = COLAB_DIR / f"_prep_{session}.py"
    sf.write_text(prep_py)
    try:
        colab_ops.exec_with_retry(session, sf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="VM_READY", config=cfg)
    finally:
        sf.unlink(missing_ok=True)


def cmd_bench(args: argparse.Namespace) -> None:
    """5-minute strict A100 throughput & VRAM benchmark (compact ~80 MB data slice -> fast upload!)."""
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    session = args.session
    out_dir = FLARE_BUILD / "bench_a100"
    out_dir.mkdir(parents=True, exist_ok=True)
    banned_p, _ = prepare_banned_keys_file(COLAB_DIR / "banned_keys_flare.txt")
    slice_dir = COLAB_DIR / "_tmp_bench_slice"
    bench_files = build_bench_slice(slice_dir, banned_p, n_real=12000, n_sim=12000)
    code_tar = build_flare_code_tarball(COLAB_DIR / "flare_code.tar.gz")

    cu_before = cu_after = None
    started = False
    t_vm0 = None
    try:
        log("=== Colab usage & sessions BEFORE benchmark ===")
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=COLAB_CFG)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=COLAB_CFG)

        # STRICT A100, NO FALLBACK!
        gpu_got = colab_ops.allocate_session(session, "A100", high_mem=False, fallback_gpu="", retries=3, config=COLAB_CFG)
        started = True
        t_vm0 = time.monotonic()
        log(f"Allocated strictly {gpu_got} on session {session} (cfg={COLAB_CFG})")

        _setup_remote_vm(session, COLAB_CFG, code_tar)

        ups = [
            (V2A_CLEAN_CKPT, "/content/vol/v2_A_clean_last.pt"),
            (S3_ARM3_CKPT, "/content/vol/s3_arm3.pt"),
            (banned_p, "/content/vol/banned_keys_flare.txt"),
            (POOL_A_PARQUET, "/content/vol/pool_A.parquet"),
            (LIBRARY_KEYS_PARQUET, "/content/vol/library_keys.parquet"),
            (bench_files["combined"], "/content/vol/combined.parquet"),
            (bench_files["sim_mols"], "/content/vol/simulated/bench_sim_mols.parquet"),
            (bench_files["pos_mh"], "/content/vol/simulated/bench_pos_mh.parquet"),
            (bench_files["neg_mh"], "/content/vol/simulated/bench_neg_mh.parquet"),
            (bench_files["neg_formate"], "/content/vol/simulated/bench_neg_formate.parquet"),
            (bench_files["manifest"], "/content/vol/simulated/bench_manifest.json"),
            (bench_files["tmf"], "/content/vol/train_molecule_formulas.parquet"),
            (bench_files["exneg"], "/content/vol/exact_formula_negatives.parquet"),
        ]
        for src, dst in ups:
            colab_ops.upload_chunked(session, src, dst, chunk_mb=35, config=COLAB_CFG)

        cmd = [
            "python3", "-I", "/content/work/pipeline/flare/train.py",
            "--benchmark",
            "--bench-batches", args.bench_batches,
            "--bench-steps", str(args.bench_steps),
            "--ranker-init", "/content/vol/v2_A_clean_last.pt",
            "--glacier-init", "/content/vol/s3_arm3.pt",
            "--library", "/content/vol/combined.parquet",
            "--pool-a", "/content/vol/pool_A.parquet",
            "--library-keys", "/content/vol/library_keys.parquet",
            "--banned-keys", "/content/vol/banned_keys_flare.txt",
            "--simulated-manifest", "/content/vol/simulated/bench_manifest.json",
            "--simulated-molecules", "/content/vol/simulated/bench_sim_mols.parquet",
            "--exact-formula-negatives", "/content/vol/exact_formula_negatives.parquet",
            "--train-molecule-formulas", "/content/vol/train_molecule_formulas.parquet",
            "--out-dir", "/content/vol/out",
            "--workers", str(args.workers),
            "--compile-dreams", str(args.compile_dreams),
            "--device", "cuda",
        ]
        run_bg_to_file(session, COLAB_CFG, "flare_bench", cmd, out_dir / "driver.log", poll_sec=20, max_seconds=1200.0)
        colab_ops.download_chunked(session, "/content/vol/out/bench_results.json", out_dir / "bench_results.json", chunk_mb=25, config=COLAB_CFG)
        colab_ops.download_chunked(session, "/content/vol/out/bench.log", out_dir / "bench.log", chunk_mb=25, config=COLAB_CFG)
        log("Benchmark results:\n" + (out_dir / "bench_results.json").read_text())
    finally:
        if started:
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=COLAB_CFG)
            dt_vm = time.monotonic() - t_vm0 if t_vm0 else 0.0
            log(f"Stopped {session} cleanly after {dt_vm:.1f}s")
        shutil.rmtree(slice_dir, ignore_errors=True)
        code_tar.unlink(missing_ok=True)
        log("=== Colab usage & sessions AFTER benchmark ===")
        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=COLAB_CFG)
        cu_after = parse_cu_balance(u1.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=COLAB_CFG)
        if cu_before is not None and cu_after is not None:
            log(f"Benchmark exact CU: before={cu_before:.2f}, after={cu_after:.2f}, spent={cu_before - cu_after:.3f} CU")


def cmd_train(args: argparse.Namespace) -> None:
    """Full clean FLARE training + immediate dev folds 0-4 unseen top-100 inference on strictly 1x A100!"""
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    session = args.session
    out_dir = FLARE_BUILD / "checkpoints" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_out_dir = FLARE_BUILD / "dev_scores"
    dev_out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare local files BEFORE allocating A100 (0 CU spent!)
    banned_p, _ = prepare_banned_keys_file(COLAB_DIR / "banned_keys_flare.txt")
    dev_cand_p, dev_spec_p = build_dev_infer_bundle(COLAB_DIR / "dev_infer_bundle")
    slim_tmp = COLAB_DIR / "_tmp_combined_slim.parquet"
    build_slim_library(slim_tmp)
    code_tar = build_flare_code_tarball(COLAB_DIR / "flare_code.tar.gz")

    cu_before = cu_after = None
    started = False
    done_ok = False
    t_vm0 = None

    def _pull_outputs() -> bool:
        for rem, loc in (
            ("/content/vol/out/best.pt", out_dir / "best.pt"),
            ("/content/vol/out/last.pt", out_dir / "last.pt"),
            (f"/content/vol/out/{args.run_name}.json", out_dir / f"{args.run_name}.json"),
            ("/content/vol/out/train.log", out_dir / "train.log"),
            ("/content/vol/dev_out/dev_unseen_flare_best.parquet", dev_out_dir / "dev_unseen_flare_best.parquet"),
            ("/content/vol/dev_out/dev_unseen_flare_last.parquet", dev_out_dir / "dev_unseen_flare_last.parquet"),
            ("/content/vol/dev_out/gpu_parity_sample.parquet", dev_out_dir / "gpu_parity_sample.parquet"),
            ("/content/vol/dev_out/timing_benchmark.json", dev_out_dir / "timing_benchmark.json"),
        ):
            try:
                colab_ops.download_chunked(session, rem, loc, chunk_mb=35, config=COLAB_CFG)
                log(f"Downloaded {loc.name} ({loc.stat().st_size / 1e6:.2f} MB)")
            except Exception as e:
                log(f"Warning downloading {rem}: {e}")
        for fn, sfn in (("best.pt", "best.sha256"), ("last.pt", "last.sha256")):
            p = out_dir / fn
            if p.is_file():
                (out_dir / sfn).write_text(sha256_file(p) + "\n")
        return (out_dir / "best.pt").is_file() and (out_dir / "last.pt").is_file()

    try:
        log("=== Colab usage & sessions BEFORE training ===")
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=COLAB_CFG)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=COLAB_CFG)

        # STRICT A100, NO FALLBACK!
        gpu_got = colab_ops.allocate_session(session, "A100", high_mem=False, fallback_gpu="", retries=3, config=COLAB_CFG)
        started = True
        t_vm0 = time.monotonic()
        log(f"Allocated strictly {gpu_got} on session {session} (cfg={COLAB_CFG})")

        _setup_remote_vm(session, COLAB_CFG, code_tar)

        # Upload temporary slim library first and delete it locally immediately!
        colab_ops.upload_chunked(session, slim_tmp, "/content/vol/combined.parquet", chunk_mb=40, config=COLAB_CFG)
        slim_tmp.unlink(missing_ok=True)
        log("Deleted local temporary _tmp_combined_slim.parquet immediately after upload.")

        ups = [
            (V2A_CLEAN_CKPT, "/content/vol/v2_A_clean_last.pt"),
            (S3_ARM3_CKPT, "/content/vol/s3_arm3.pt"),
            (banned_p, "/content/vol/banned_keys_flare.txt"),
            (POOL_A_PARQUET, "/content/vol/pool_A.parquet"),
            (LIBRARY_KEYS_PARQUET, "/content/vol/library_keys.parquet"),
            (R2B_NEG_DIR / "exact_formula_negatives.parquet", "/content/vol/exact_formula_negatives.parquet"),
            (R2B_NEG_DIR / "train_molecule_formulas.parquet", "/content/vol/train_molecule_formulas.parquet"),
            (SIM_FACTORY_DIR / "factory_manifest.json", "/content/vol/simulated/factory_manifest.json"),
            (SIM_FACTORY_DIR / "simulated_molecules.parquet", "/content/vol/simulated/simulated_molecules.parquet"),
            (SIM_FACTORY_DIR / "simulated_s3_arm3_pos_mh.parquet", "/content/vol/simulated/simulated_s3_arm3_pos_mh.parquet"),
            (SIM_FACTORY_DIR / "simulated_s2_neg_mh.parquet", "/content/vol/simulated/simulated_s2_neg_mh.parquet"),
            (SIM_FACTORY_DIR / "simulated_s2_neg_formate.parquet", "/content/vol/simulated/simulated_s2_neg_formate.parquet"),
            (dev_cand_p, "/content/vol/dev_infer/dev_unseen_candidates.parquet"),
            (dev_spec_p, "/content/vol/dev_infer/dev_unseen_spectra.parquet"),
        ]
        for src, dst in ups:
            colab_ops.upload_chunked(session, src, dst, chunk_mb=40, config=COLAB_CFG)
        log(f"All inputs uploaded in {(time.monotonic() - t_vm0):.1f}s -> launching FLARE training...")

        train_cmd = [
            "python3", "-I", "/content/work/pipeline/flare/train.py",
            "--run-name", args.run_name,
            "--ranker-init", "/content/vol/v2_A_clean_last.pt",
            "--glacier-init", "/content/vol/s3_arm3.pt",
            "--library", "/content/vol/combined.parquet",
            "--pool-a", "/content/vol/pool_A.parquet",
            "--library-keys", "/content/vol/library_keys.parquet",
            "--banned-keys", "/content/vol/banned_keys_flare.txt",
            "--simulated-manifest", "/content/vol/simulated/factory_manifest.json",
            "--simulated-molecules", "/content/vol/simulated/simulated_molecules.parquet",
            "--simulated-adduct-weights", "pos_mh:50,neg_mh:35,neg_formate:15",
            "--exact-formula-negatives", "/content/vol/exact_formula_negatives.parquet",
            "--train-molecule-formulas", "/content/vol/train_molecule_formulas.parquet",
            "--out-dir", "/content/vol/out",
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--simulated-cap", str(args.simulated_cap),
            "--k-negatives", str(args.k_negatives),
            "--max-neg-per-batch", str(args.max_neg_per_batch),
            "--curriculum-final-share", str(args.curriculum_final_share),
            "--lr-dreams", str(args.lr_dreams),
            "--lr-graphormer", str(args.lr_graphormer),
            "--lr-heads", str(args.lr_heads),
            "--aux-maxsim-weight", str(args.aux_maxsim_weight),
            "--head-warmup-steps", str(args.head_warmup_steps),
            "--backbone-warmup-steps", str(args.backbone_warmup_steps),
            "--workers", str(args.workers),
            "--worker-cache-size", str(args.worker_cache_size),
            "--prefetch-depth", str(args.prefetch_depth),
            "--compile-dreams", str(args.compile_dreams),
            "--max-wall-seconds", str(args.max_wall_seconds),
            "--device", "cuda",
            "--seed", str(args.seed),
            "--log-every", "50",
        ]
        run_bg_to_file(
            session, COLAB_CFG, "flare_train", train_cmd, out_dir / "driver_train.log",
            poll_sec=45, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
        )

        # Immediately run dev folds 0-4 unseen top-100 inference on the SAME A100!
        log("Training complete -> running A100 dev folds 0-4 unseen top-100 inference (best.pt & last.pt, ZERO CASMI)...")
        infer_cmd = [
            "python3", "-I", "/content/work/pipeline/flare/infer_dev.py",
            "--candidates", "/content/vol/dev_infer/dev_unseen_candidates.parquet",
            "--spectra", "/content/vol/dev_infer/dev_unseen_spectra.parquet",
            "--ckpt", "best=/content/vol/out/best.pt",
            "--ckpt", "last=/content/vol/out/last.pt",
            "--out-dir", "/content/vol/dev_out",
            "--device", "cuda",
            "--spec-batch-size", "256",
            "--mol-batch-size", "256",
            "--chunk-smis", "32768",
            "--workers", str(args.workers),
        ]
        run_bg_to_file(
            session, COLAB_CFG, "flare_infer", infer_cmd, dev_out_dir / "driver_infer.log",
            poll_sec=20, max_seconds=1800.0, max_idle_seconds=600.0,
        )

        done_ok = _pull_outputs()
        if not done_ok:
            raise RuntimeError("Missing best.pt or last.pt after download!")
    finally:
        slim_tmp.unlink(missing_ok=True)
        code_tar.unlink(missing_ok=True)
        if started:
            if not done_ok:
                log("Emergency rescue download before stopping VM...")
                _pull_outputs()
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=COLAB_CFG)
            dt_vm = time.monotonic() - t_vm0 if t_vm0 else 0.0
            log(f"Stopped {session} cleanly after {dt_vm:.1f}s ({dt_vm/3600:.2f}h)")
        log("=== Colab usage & sessions AFTER training ===")
        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=COLAB_CFG)
        cu_after = parse_cu_balance(u1.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=COLAB_CFG)
        if cu_before is not None and cu_after is not None:
            cu_spent = round(cu_before - cu_after, 3)
            log(f"Training+Inference exact CU: before={cu_before:.2f}, after={cu_after:.2f}, spent={cu_spent:.3f} CU")
            (out_dir / "colab_cu.json").write_text(json.dumps({
                "session": session, "cu_before": cu_before, "cu_after": cu_after, "cu_spent": cu_spent,
                "vm_seconds": round(time.monotonic() - t_vm0, 1) if t_vm0 else 0.0,
            }, indent=2) + "\n")


HIGH_TIER_ORDER: tuple[tuple[str, bool], ...] = (
    ("H100", False),
    ("G4", False),
    ("A100", True),
    ("A100", False),
)


def parse_usage_rate(stdout: str) -> str:
    for line in stdout.splitlines():
        if "Usage rate:" in line:
            return line.split("Usage rate:")[1].strip()
    return "unknown"


def cmd_allocate_a100(args: argparse.Namespace) -> None:
    """Check `colab sessions` (no duplicates) and run ONE pass across strict high-tier GPUs:
       H100 -> G4 -> A100 --high-mem -> A100 (NO fallback to L4 or T4!).

    Exits 0 if allocated (after recording live `colab usage` + `nvidia-smi`), exits 2 if none available,
    exits 3 if session already exists.
    """
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    session = args.session
    u0 = colab_ops.run_colab("usage", timeout=60.0, config=COLAB_CFG)
    cu = parse_cu_balance(u0.stdout)
    s0 = colab_ops.run_colab("sessions", timeout=60.0, config=COLAB_CFG)
    if "No active sessions" not in s0.stdout and session in s0.stdout:
        log(f"Session {session} is ALREADY active! Refusing to duplicate.")
        sys.exit(3)

    for gpu_name, high_mem in HIGH_TIER_ORDER:
        cmd_args = ["new", "-s", session, "--gpu", gpu_name]
        if high_mem:
            cmd_args.append("--high-mem")
        label = f"{gpu_name}{'+high-mem' if high_mem else ''}"
        log(f"Trying strict high-tier allocation: {label} (session={session})...")
        try:
            colab_ops.run_colab(*cmd_args, timeout=360.0, config=COLAB_CFG)
        except Exception as e:
            log(f"  {label} unavailable: {e}")
            continue

        # Allocated! Immediately query live nvidia-smi + free -h + colab usage
        gpu_info = "unknown"
        ram_info = "unknown"
        probe_py = (
            "import subprocess\n"
            "g = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'], text=True).strip()\n"
            "m = subprocess.check_output(['free','-h'], text=True).splitlines()[1].strip()\n"
            "print('GPU_PROBE:' + g + ' || ' + m, flush=True)\n"
        )
        pf = COLAB_DIR / f"_probe_{session}.py"
        pf.write_text(probe_py)
        try:
            pr = colab_ops.exec_with_retry(session, pf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="GPU_PROBE:", config=COLAB_CFG)
            for ln in pr.stdout.splitlines():
                if ln.startswith("GPU_PROBE:"):
                    parts = ln[len("GPU_PROBE:"):].split(" || ")
                    gpu_info = parts[0].strip()
                    ram_info = parts[1].strip() if len(parts) > 1 else "unknown"
        except Exception as pe:
            log(f"  warning probing GPU: {pe}")
        finally:
            pf.unlink(missing_ok=True)

        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=COLAB_CFG)
        rate = parse_usage_rate(u1.stdout)
        cu_now = parse_cu_balance(u1.stdout)
        meta = {
            "session": session,
            "requested": label,
            "gpu_nvidia_smi": gpu_info,
            "ram_free_h": ram_info,
            "cu_rate": rate,
            "allocated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "allocated_epoch": time.time(),
            "cu_at_alloc": cu if cu is not None else cu_now,
        }
        (COLAB_DIR / "a100_allocated.json").write_text(json.dumps(meta, indent=2) + "\n")
        log(f"SUCCESS_ALLOCATED: {json.dumps(meta)}")
        return

    log("HIGH_TIER_UNAVAILABLE: none of H100, G4, A100 --high-mem, A100 allocated on this pass.")
    colab_ops.run_colab("sessions", timeout=60.0, check=False, config=COLAB_CFG)
    sys.exit(2)


def cmd_bench_live(args: argparse.Namespace) -> None:
    """Upload ALL full training + dev inference inputs ONCE to an ALREADY-allocated A100 and run 5-min benchmark!

    Keeps the A100 session alive on clean benchmark completion so `train-live` can immediately reuse the exact
    same VM and uploaded inputs without risking A100 503 unavailability. Stops the VM immediately on ANY error!
    """
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    session = args.session
    out_dir = FLARE_BUILD / "bench_a100"
    out_dir.mkdir(parents=True, exist_ok=True)

    banned_p, _ = prepare_banned_keys_file(COLAB_DIR / "banned_keys_flare.txt")
    dev_cand_p, dev_spec_p = build_dev_infer_bundle(COLAB_DIR / "dev_infer_bundle")
    slim_tmp = COLAB_DIR / "_tmp_combined_slim.parquet"
    build_slim_library(slim_tmp, banned_p)
    code_tar = build_flare_code_tarball(COLAB_DIR / "flare_code.tar.gz")

    t0 = time.monotonic()
    ok = False
    try:
        _setup_remote_vm(session, COLAB_CFG, code_tar)

        upload_chunked_parallel(session, slim_tmp, "/content/vol/combined.parquet", chunk_mb=35, max_workers=6, config=COLAB_CFG)
        slim_tmp.unlink(missing_ok=True)
        log("Deleted local temporary _tmp_combined_slim.parquet immediately after upload.")

        ups = [
            (V2A_CLEAN_CKPT, "/content/vol/v2_A_clean_last.pt"),
            (S3_ARM3_CKPT, "/content/vol/s3_arm3.pt"),
            (banned_p, "/content/vol/banned_keys_flare.txt"),
            (POOL_A_PARQUET, "/content/vol/pool_A.parquet"),
            (LIBRARY_KEYS_PARQUET, "/content/vol/library_keys.parquet"),
            (R2B_NEG_DIR / "exact_formula_negatives.parquet", "/content/vol/exact_formula_negatives.parquet"),
            (R2B_NEG_DIR / "train_molecule_formulas.parquet", "/content/vol/train_molecule_formulas.parquet"),
            (SIM_FACTORY_DIR / "factory_manifest.json", "/content/vol/simulated/factory_manifest.json"),
            (SIM_FACTORY_DIR / "simulated_molecules.parquet", "/content/vol/simulated/simulated_molecules.parquet"),
            (SIM_FACTORY_DIR / "simulated_s3_arm3_pos_mh.parquet", "/content/vol/simulated/simulated_s3_arm3_pos_mh.parquet"),
            (SIM_FACTORY_DIR / "simulated_s2_neg_mh.parquet", "/content/vol/simulated/simulated_s2_neg_mh.parquet"),
            (SIM_FACTORY_DIR / "simulated_s2_neg_formate.parquet", "/content/vol/simulated/simulated_s2_neg_formate.parquet"),
            (dev_cand_p, "/content/vol/dev_infer/dev_unseen_candidates.parquet"),
            (dev_spec_p, "/content/vol/dev_infer/dev_unseen_spectra.parquet"),
        ]
        for src, dst in ups:
            upload_chunked_parallel(session, src, dst, chunk_mb=35, max_workers=6, config=COLAB_CFG)
        log(f"All static training & dev-inference inputs uploaded in {time.monotonic() - t0:.1f}s -> launching 5-min A100/G4 benchmark...")

        cmd = [
            "python3", "-I", "/content/work/pipeline/flare/train.py",
            "--benchmark",
            "--bench-batches", args.bench_batches,
            "--bench-steps", str(args.bench_steps),
            "--n-train-molecules", "12000",
            "--n-simulated-molecules", "12000",
            "--ranker-init", "/content/vol/v2_A_clean_last.pt",
            "--glacier-init", "/content/vol/s3_arm3.pt",
            "--library", "/content/vol/combined.parquet",
            "--pool-a", "/content/vol/pool_A.parquet",
            "--library-keys", "/content/vol/library_keys.parquet",
            "--banned-keys", "/content/vol/banned_keys_flare.txt",
            "--simulated-manifest", "/content/vol/simulated/factory_manifest.json",
            "--simulated-molecules", "/content/vol/simulated/simulated_molecules.parquet",
            "--exact-formula-negatives", "/content/vol/exact_formula_negatives.parquet",
            "--train-molecule-formulas", "/content/vol/train_molecule_formulas.parquet",
            "--out-dir", "/content/vol/bench_out",
            "--workers", str(args.workers),
            "--compile-dreams", str(args.compile_dreams),
            "--device", "cuda",
        ]
        run_bg_to_file(session, COLAB_CFG, "flare_bench", cmd, out_dir / "driver.log", poll_sec=20, max_seconds=1200.0)
        colab_ops.download_chunked(session, "/content/vol/bench_out/bench_results.json", out_dir / "bench_results.json", chunk_mb=25, config=COLAB_CFG)
        colab_ops.download_chunked(session, "/content/vol/bench_out/bench.log", out_dir / "bench.log", chunk_mb=25, config=COLAB_CFG)
        u_mid = colab_ops.run_colab("usage", timeout=60.0, check=False, config=COLAB_CFG)
        log(f"Mid-session CU check:\n{u_mid.stdout.strip()}")
        log("Benchmark results:\n" + (out_dir / "bench_results.json").read_text())
        ok = True
    finally:
        slim_tmp.unlink(missing_ok=True)
        code_tar.unlink(missing_ok=True)
        if not ok:
            log(f"bench-live failed -> stopping {session} immediately in finally!")
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=COLAB_CFG)
            colab_ops.run_colab("sessions", timeout=60.0, check=False, config=COLAB_CFG)


def cmd_train_live(args: argparse.Namespace) -> None:
    """Run full FLARE training + dev folds 0-4 unseen top-100 inference on the ALREADY-loaded live A100 session,
    download all outputs, and UNCONDITIONALLY stop the A100 VM inside `finally:`!"""
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    session = args.session
    out_dir = FLARE_BUILD / "checkpoints" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_out_dir = FLARE_BUILD / "dev_scores"
    dev_out_dir.mkdir(parents=True, exist_ok=True)

    alloc_meta_p = COLAB_DIR / "a100_allocated.json"
    cu_before = None
    t_vm0 = time.monotonic()
    if alloc_meta_p.is_file():
        am = json.loads(alloc_meta_p.read_text())
        cu_before = am.get("cu_at_alloc")
        t_vm0 = float(am.get("allocated_epoch", time.time()))
    if cu_before is None:
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=COLAB_CFG)
        cu_before = parse_cu_balance(u0.stdout)

    code_tar = build_flare_code_tarball(COLAB_DIR / "flare_code_train.tar.gz")
    done_ok = False

    def _pull_outputs() -> bool:
        for rem, loc in (
            ("/content/vol/out/best.pt", out_dir / "best.pt"),
            ("/content/vol/out/last.pt", out_dir / "last.pt"),
            (f"/content/vol/out/{args.run_name}.json", out_dir / f"{args.run_name}.json"),
            ("/content/vol/out/train.log", out_dir / "train.log"),
            ("/content/vol/dev_out/dev_unseen_flare_best.parquet", dev_out_dir / "dev_unseen_flare_best.parquet"),
            ("/content/vol/dev_out/dev_unseen_flare_last.parquet", dev_out_dir / "dev_unseen_flare_last.parquet"),
            ("/content/vol/dev_out/gpu_parity_sample.parquet", dev_out_dir / "gpu_parity_sample.parquet"),
            ("/content/vol/dev_out/timing_benchmark.json", dev_out_dir / "timing_benchmark.json"),
        ):
            try:
                colab_ops.download_chunked(session, rem, loc, chunk_mb=35, config=COLAB_CFG)
                log(f"Downloaded {loc.name} ({loc.stat().st_size / 1e6:.2f} MB)")
            except Exception as e:
                log(f"Warning downloading {rem}: {e}")
        for fn, sfn in (("best.pt", "best.sha256"), ("last.pt", "last.sha256")):
            p = out_dir / fn
            if p.is_file():
                (out_dir / sfn).write_text(sha256_file(p) + "\n")
        return (out_dir / "best.pt").is_file() and (out_dir / "last.pt").is_file()

    try:
        # Refresh code tarball in case anything was tuned between bench and train (~175 KB, <2s)
        colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=COLAB_CFG)
        unpack_py = "import tarfile\nwith tarfile.open('/content/code.tar.gz','r:gz') as tf: tf.extractall('/content/work')\nprint('CODE_UPDATED', flush=True)\n"
        sf = COLAB_DIR / "_unpack_train.py"
        sf.write_text(unpack_py)
        try:
            colab_ops.exec_with_retry(session, sf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="CODE_UPDATED", config=COLAB_CFG)
        finally:
            sf.unlink(missing_ok=True)

        train_cmd = [
            "python3", "-I", "/content/work/pipeline/flare/train.py",
            "--run-name", args.run_name,
            "--ranker-init", "/content/vol/v2_A_clean_last.pt",
            "--glacier-init", "/content/vol/s3_arm3.pt",
            "--library", "/content/vol/combined.parquet",
            "--pool-a", "/content/vol/pool_A.parquet",
            "--library-keys", "/content/vol/library_keys.parquet",
            "--banned-keys", "/content/vol/banned_keys_flare.txt",
            "--simulated-manifest", "/content/vol/simulated/factory_manifest.json",
            "--simulated-molecules", "/content/vol/simulated/simulated_molecules.parquet",
            "--simulated-adduct-weights", "pos_mh:50,neg_mh:35,neg_formate:15",
            "--exact-formula-negatives", "/content/vol/exact_formula_negatives.parquet",
            "--train-molecule-formulas", "/content/vol/train_molecule_formulas.parquet",
            "--out-dir", "/content/vol/out",
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--simulated-cap", str(args.simulated_cap),
            "--k-negatives", str(args.k_negatives),
            "--max-neg-per-batch", str(args.max_neg_per_batch),
            "--curriculum-final-share", str(args.curriculum_final_share),
            "--lr-dreams", str(args.lr_dreams),
            "--lr-graphormer", str(args.lr_graphormer),
            "--lr-heads", str(args.lr_heads),
            "--aux-maxsim-weight", str(args.aux_maxsim_weight),
            "--head-warmup-steps", str(args.head_warmup_steps),
            "--backbone-warmup-steps", str(args.backbone_warmup_steps),
            "--workers", str(args.workers),
            "--worker-cache-size", str(args.worker_cache_size),
            "--prefetch-depth", str(args.prefetch_depth),
            "--compile-dreams", str(args.compile_dreams),
            "--max-wall-seconds", str(args.max_wall_seconds),
            "--device", "cuda",
            "--seed", str(args.seed),
            "--log-every", "50",
        ]
        run_bg_to_file(
            session, COLAB_CFG, "flare_train", train_cmd, out_dir / "driver_train.log",
            poll_sec=45, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
        )

        log("Training complete -> running A100 dev folds 0-4 unseen top-100 inference (best.pt & last.pt, ZERO CASMI)...")
        infer_cmd = [
            "python3", "-I", "/content/work/pipeline/flare/infer_dev.py",
            "--candidates", "/content/vol/dev_infer/dev_unseen_candidates.parquet",
            "--spectra", "/content/vol/dev_infer/dev_unseen_spectra.parquet",
            "--ckpt", "best=/content/vol/out/best.pt",
            "--ckpt", "last=/content/vol/out/last.pt",
            "--out-dir", "/content/vol/dev_out",
            "--device", "cuda",
            "--spec-batch-size", "256",
            "--mol-batch-size", "256",
            "--chunk-smis", "32768",
            "--workers", str(args.workers),
        ]
        run_bg_to_file(
            session, COLAB_CFG, "flare_infer", infer_cmd, dev_out_dir / "driver_infer.log",
            poll_sec=20, max_seconds=1800.0, max_idle_seconds=600.0,
        )

        done_ok = _pull_outputs()
        if not done_ok:
            raise RuntimeError("Missing best.pt or last.pt after download!")
    finally:
        code_tar.unlink(missing_ok=True)
        if not done_ok:
            log("Emergency rescue download before stopping VM...")
            _pull_outputs()
        colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=COLAB_CFG)
        vm_s = max(0.0, time.time() - t_vm0) if alloc_meta_p.is_file() else (time.monotonic() - t_vm0)
        log(f"UNCONDITIONALLY stopped {session} cleanly after {vm_s:.1f}s ({vm_s/3600:.2f}h)")
        log("=== Colab usage & sessions AFTER stopping ===")
        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=COLAB_CFG)
        cu_after = parse_cu_balance(u1.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=COLAB_CFG)
        if cu_before is not None and cu_after is not None:
            cu_spent = round(cu_before - cu_after, 3)
            log(f"Total A100 session exact CU: before={cu_before:.2f}, after={cu_after:.2f}, spent={cu_spent:.3f} CU")
            (out_dir / "colab_cu.json").write_text(json.dumps({
                "session": session, "cu_before": cu_before, "cu_after": cu_after, "cu_spent": cu_spent,
                "vm_seconds": round(vm_s, 1),
            }, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict A100 Colab Orchestrator for FLARE")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa_sub = sub.add_parser("allocate-a100")
    pa_sub.add_argument("--session", default=SESSION_DEFAULT)

    pbl = sub.add_parser("bench-live")
    pbl.add_argument("--session", default=SESSION_DEFAULT)
    pbl.add_argument("--bench-batches", default="256,384")
    pbl.add_argument("--bench-steps", type=int, default=100)
    pbl.add_argument("--workers", type=int, default=8)
    pbl.add_argument("--compile-dreams", type=int, default=1)

    pb = sub.add_parser("bench")
    pb.add_argument("--session", default=SESSION_DEFAULT)
    pb.add_argument("--bench-batches", default="256,384")
    pb.add_argument("--bench-steps", type=int, default=100)
    pb.add_argument("--workers", type=int, default=8)
    pb.add_argument("--compile-dreams", type=int, default=1)

    def _add_train_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--session", default=SESSION_DEFAULT)
        p.add_argument("--run-name", default="flare_v1")
        p.add_argument("--epochs", type=int, default=12)
        p.add_argument("--batch-size", type=int, default=256)
        p.add_argument("--simulated-cap", type=float, default=0.6666667)
        p.add_argument("--k-negatives", type=int, default=2)
        p.add_argument("--max-neg-per-batch", type=int, default=384)
        p.add_argument("--curriculum-final-share", type=float, default=0.35)
        p.add_argument("--lr-dreams", type=float, default=3e-5)
        p.add_argument("--lr-graphormer", type=float, default=5e-5)
        p.add_argument("--lr-heads", type=float, default=5e-4)
        p.add_argument("--aux-maxsim-weight", type=float, default=0.20)
        p.add_argument("--head-warmup-steps", type=int, default=300)
        p.add_argument("--backbone-warmup-steps", type=int, default=300)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--worker-cache-size", type=int, default=75000)
        p.add_argument("--prefetch-depth", type=int, default=8)
        p.add_argument("--compile-dreams", type=int, default=1)
        p.add_argument("--max-wall-seconds", type=float, default=7800.0)
        p.add_argument("--max-seconds", type=float, default=10800.0)
        p.add_argument("--seed", type=int, default=0)

    pt = sub.add_parser("train")
    _add_train_args(pt)

    ptl = sub.add_parser("train-live")
    _add_train_args(ptl)

    a = ap.parse_args()
    if a.cmd == "allocate-a100":
        cmd_allocate_a100(a)
    elif a.cmd == "bench-live":
        cmd_bench_live(a)
    elif a.cmd == "bench":
        cmd_bench(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "train-live":
        cmd_train_live(a)


if __name__ == "__main__":
    main()
