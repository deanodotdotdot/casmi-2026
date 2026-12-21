"""Remote Colab bootstrap: install exact deps and download competition, public 0.532, and our datasets."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
ORIG_ROOT = Path("/content/orig")
COMP_DIR = ORIG_ROOT / "comp"
PUB_DIR = ORIG_ROOT / "pub"
OURS_DIR = ORIG_ROOT / "ours"

PUBLIC_DATASETS = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "sanpier/catalogue-experiment-saner",
    "taeyangg4/casmi26-extlib-gnps-full",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "taeyangg4/casmi26-fr3to25-clean",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "cosmorin/casmi26-neon-3neural-scorers",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "jnliang/casmi26-scorer-v10-fwdfrag",
    "jnliang/casmi26-scorer-v11-isomercross",
    "bgunshui/casmi26-scorer-v2-model",
    "jnliang/casmi26-scorer-v7-crossphys",
    "jnliang/casmi26-scorer-v7-xinst",
    "ishankarnick/casmi-scorer-x1full",
    "ishankarnick/casmi26-vt0",
    "ishankarnick/casmi26-vtlp",
    "ishankarnick/casmi26-vtpid",
    "ahmedberatozer/casmi26-glacier",
    "ahmedberatozer/casmi26-iceberg",
    "jnliang/casmi26-scorer-v9-fwdfrag",
    "metric/rdkit-2026-3-3-wheel",
]

# Download selectively from casmi26-pubchem-popularity-prior (80.2 GB total, of which 68 GB is unused fingerprints-*.bin!)
PUBCHEM_PRIOR_DS = "dmitriigluzdov/casmi26-pubchem-popularity-prior"

OUR_DATASETS = [
    "deanodotdotdot/mass-spec-isomer-index",
    "deanodotdotdot/mass-spec-reference-spectra",
    "deanodotdotdot/mass-spec-pipeline-code-w18c-sub2-grand3",
    "deanodotdotdot/mass-spec-ranker-w18c-sub2-grand3",
    "deanodotdotdot/mass-spec-analogue-structures",
    "deanodotdotdot/mass-spec-coconut-obtainable",
]


def log(msg: str) -> None:
    print(f"[bootstrap {time.time()-T0:6.1f}s] {msg}", flush=True)


def run_cmd(cmd: list[str], check: bool = True, retries: int = 2) -> subprocess.CompletedProcess:
    last_exc = None
    for attempt in range(retries + 1):
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode == 0:
            return res
        last_exc = RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\nSTDOUT: {res.stdout[-500:]}\nSTDERR: {res.stderr[-500:]}"
        )
        if attempt < retries:
            time.sleep(3 * (attempt + 1))
    if check:
        raise last_exc
    return res


def download_dataset(ref: str, dst_parent: Path) -> tuple[str, str]:
    slug = ref.split("/")[1]
    dst = dst_parent / slug
    marker = dst / ".download_complete"
    if marker.is_file():
        return ref, "cached"
    dst.mkdir(parents=True, exist_ok=True)
    res = run_cmd(["kaggle", "datasets", "download", "-d", ref, "-p", str(dst), "--unzip", "-q"], check=False, retries=1)
    if res.returncode != 0:
        # Fallback: per-file download (handles Kaggle bulk-zip 404 quirk on certain multi-file datasets)
        log(f"Bulk download failed for {ref}, falling back to per-file download...")
        all_files: list[str] = []
        page_token = None
        for _ in range(10):
            cmd = ["kaggle", "datasets", "files", "-d", ref, "--page-size", "200"]
            if page_token:
                cmd += ["--page-token", page_token]
            fr = run_cmd(cmd)
            next_tok = None
            for line in fr.stdout.splitlines():
                if line.startswith("Next Page Token ="):
                    next_tok = line.split("=", 1)[1].strip()
                    continue
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    fn = parts[0]
                    if slug == "casmi26-fold-safe-fpnet" and fn in ("fpnet_fold1.pt", "fpnet_fold2.pt", "fpnet_fold3.pt", "fpnet_fold4.pt"):
                        continue
                    all_files.append(fn)
            if not next_tok:
                break
            page_token = next_tok
        for fn in sorted(set(all_files)):
            target = dst / fn
            if target.is_file() and target.stat().st_size > 0:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            run_cmd(["kaggle", "datasets", "download", "-d", ref, "-f", fn, "-p", str(target.parent), "-q"], retries=3)
            zpath = target.parent / (target.name + ".zip")
            if zpath.is_file():
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(target.parent)
                zpath.unlink(missing_ok=True)
    marker.write_text("ok\n")
    return ref, "downloaded"


def download_pubchem_prior_selective() -> None:
    """Download every file in casmi26-pubchem-popularity-prior EXCEPT the 68 GB unused fingerprints-*.bin."""
    slug = PUBCHEM_PRIOR_DS.split("/")[1]
    dst = PUB_DIR / slug
    marker = dst / ".download_complete"
    if marker.is_file():
        log(f"{PUBCHEM_PRIOR_DS}: cached")
        return
    dst.mkdir(parents=True, exist_ok=True)
    # Enumerate all files via kaggle CLI pagination
    all_files: list[str] = []
    page_token = None
    for _ in range(10):
        cmd = ["kaggle", "datasets", "files", "-d", PUBCHEM_PRIOR_DS, "--page-size", "200"]
        if page_token:
            cmd += ["--page-token", page_token]
        res = run_cmd(cmd)
        next_tok = None
        for line in res.stdout.splitlines():
            if line.startswith("Next Page Token ="):
                next_tok = line.split("=", 1)[1].strip()
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                fn = parts[0]
                if fn.startswith("fingerprints-") and fn.endswith(".bin"):
                    continue
                if fn in ("pc_cid.npy", "pc_lmesh.npy", "pc_lpatent.npy", "pc_n_depositors.npy", "pc_n_vendors.npy"):
                    continue
                all_files.append(fn)
        if not next_tok:
            break
        page_token = next_tok

    all_files = sorted(set(all_files))
    log(f"Downloading {len(all_files)} selective files from {PUBCHEM_PRIOR_DS} (skipping 68 GB fingerprints-*.bin)...")

    # Flatten any accidentally double-nested subdirs from earlier download
    for sub in ("casmi26-pubchem-tier", "scripts"):
        nested = dst / sub / sub
        if nested.is_dir():
            for p in nested.iterdir():
                dest = dst / sub / p.name
                if not dest.exists():
                    shutil.move(str(p), str(dest))
            shutil.rmtree(nested, ignore_errors=True)

    def _dl_one(fn: str) -> str:
        target = dst / fn
        if target.is_file() and target.stat().st_size > 0:
            return fn
        target.parent.mkdir(parents=True, exist_ok=True)
        run_cmd(["kaggle", "datasets", "download", "-d", PUBCHEM_PRIOR_DS, "-f", fn, "-p", str(dst), "-q"], retries=3)
        for zcand in (dst / (fn + ".zip"), target.parent / (target.name + ".zip"), dst / (target.name + ".zip")):
            if zcand.is_file():
                with zipfile.ZipFile(zcand) as zf:
                    zf.extractall(zcand.parent)
                zcand.unlink(missing_ok=True)
        if not target.is_file():
            # Move if landed flat in dst
            flat = dst / target.name
            if flat.is_file():
                shutil.move(str(flat), str(target))
        if not target.is_file():
            raise FileNotFoundError(f"Expected {target} after downloading {fn}")
        return fn

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_dl_one, fn) for fn in all_files]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            fn = f.result()
            done += 1
            if done % 15 == 0 or done == len(all_files) or "pc_smiles" in fn or "pc_mass" in fn or "pc_ik14" in fn:
                log(f"  pubchem prior {done}/{len(all_files)} (latest: {fn})")
    marker.write_text("ok\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ours", action="store_true", help="Skip downloading deanodotdotdot/* datasets (public0532-only VM)")
    args = ap.parse_args()

    log(f"Python {sys.version.split()[0]} | cwd={os.getcwd()}")
    log("Hardware check:")
    for cmd in (["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], ["df", "-h", "/content"], ["nproc"]):
        res = subprocess.run(cmd, text=True, capture_output=True)
        log(f"  {' '.join(cmd)} -> {res.stdout.strip()}")

    # Ensure Kaggle CLI >= 2.0 (needed for OAuth credentials.json) + scientific deps
    log("Installing/upgrading kaggle>=2.0, lightgbm, numba, pyarrow, scikit-learn, scipy, joblib...")
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "kaggle", "lightgbm", "numba", "pyarrow", "scikit-learn", "scipy", "joblib", "IPython"])
    kv = run_cmd(["kaggle", "--version"]).stdout.strip()
    log(f"Kaggle CLI: {kv}")

    for d in (COMP_DIR, PUB_DIR, OURS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Competition train.parquet
    tr_path = COMP_DIR / "train.parquet"
    if not tr_path.is_file():
        log("Downloading competition train.parquet (3.0 GB)...")
        run_cmd(["kaggle", "competitions", "download", "-c", "enveda-CASMI26-molecule-id-mass-spectra", "-f", "train.parquet", "-p", str(COMP_DIR), "-q"], retries=3)
        zp = COMP_DIR / "train.parquet.zip"
        if zp.is_file():
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(COMP_DIR)
            zp.unlink(missing_ok=True)
        assert tr_path.is_file(), f"Missing {tr_path}"
        log(f"train.parquet ready: {tr_path.stat().st_size / 1e9:.2f} GB")
    else:
        log("train.parquet cached")

    # 2. popwenman/casmi26-scorer-train-v80 kernel output
    v80_dir = PUB_DIR / "casmi26-scorer-train-v80"
    if not (v80_dir / ".download_complete").is_file():
        log("Downloading popwenman/casmi26-scorer-train-v80 kernel output...")
        v80_dir.mkdir(parents=True, exist_ok=True)
        run_cmd(["kaggle", "kernels", "output", "popwenman/casmi26-scorer-train-v80", "-p", str(v80_dir)], retries=3)
        (v80_dir / ".download_complete").write_text("ok\n")
        log(f"v80 files: {[str(p.relative_to(v80_dir)) for p in v80_dir.rglob('*') if p.is_file()][:10]}")
    else:
        log("v80 cached")

    # 3. Parallel download of 23 public datasets (+ 6 our datasets unless --skip-ours)
    jobs = [(ref, PUB_DIR) for ref in PUBLIC_DATASETS]
    if not args.skip_ours:
        jobs += [(ref, OURS_DIR) for ref in OUR_DATASETS]
    log(f"Downloading {len(jobs)} datasets in parallel (skip_ours={args.skip_ours})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_dataset, ref, parent): ref for ref, parent in jobs}
        done = 0
        for f in concurrent.futures.as_completed(futs):
            ref, status = f.result()
            done += 1
            log(f"  [{done:2d}/{len(jobs)}] {ref} -> {status}")

    # 4. Selective PubChem popularity prior download (skip 68 GB fingerprints-*.bin)
    download_pubchem_prior_selective()

    # 5. Install official RDKit 2026.03.3 wheel matching current Python version
    pytag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whls = sorted(PUB_DIR.glob(f"rdkit-2026-3-3-wheel/rdkit-*{pytag}*.whl"))
    if not whls:
        whls = sorted(OURS_DIR.rglob(f"rdkit-*{pytag}*.whl"))
    if whls:
        log(f"Installing RDKit wheel: {whls[0]}")
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--force-reinstall", str(whls[0])])
    else:
        log(f"No matching wheel for {pytag}; installing rdkit==2026.3.3 from pip")
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "rdkit==2026.3.3"])
    import rdkit
    log(f"RDKit verified: {rdkit.__version__}")

    # Verify disk usage
    res = subprocess.run(["df", "-h", "/content"], text=True, capture_output=True)
    log("Disk after bootstrap:\n" + res.stdout.strip())
    log("BOOTSTRAP_COMPLETE")


if __name__ == "__main__":
    main()
