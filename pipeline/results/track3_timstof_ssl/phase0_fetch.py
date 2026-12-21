"""Phase 0 of #14a: list the queue's four MassIVE sets and download the files that hold MS2 spectra.

Listing: the GNPS2 dataset cache (datasetcache.gnps2.org), which indexes every file of a MassIVE deposit with its size.
Download: MassIVE's HTTPS file endpoint (`ProteoSAFe/DownloadResultFile`), one file at a time, with a generic client
name and no other header. MassIVE's server answers 429 (too many requests) to bursts, so the script waits between
files and backs off on 429.

Only the two files of a Bruker `.d` run that hold the spectra are taken: `analysis.tdf` (SQLite: frames, PASEF
precursors, calibration) and `analysis.tdf_bin` (the compressed frames). The other files of a `.d` folder (DataAnalysis
results, background images, methods) are not read by any open reader and are left out.

Every file lands in its own run folder under `build/track3_timstof_ssl/massive/<MSV>/`, a folder this script makes and
nothing else writes. The record (`phase0_downloads.json`) gives each file's URL, expected and received size and
SHA-256. A file already on disk with the expected size is checked again (SHA-256) and not downloaded twice.

Untrusted data: this script only writes bytes to disk and hashes them. Readers of the files run with `python -I`.

    .venv/bin/python -I pipeline/results/track3_timstof_ssl/phase0_fetch.py list
    .venv/bin/python -I pipeline/results/track3_timstof_ssl/phase0_fetch.py fetch --dataset MSV000090327 --max-gb 10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "build" / "track3_timstof_ssl" / "massive"
RECORD_DIR = Path(__file__).resolve().parent
USER_AGENT = "generic-client/1.0"
CACHE_SQL = "https://datasetcache.gnps2.org/datasette/database.json"
DOWNLOAD = "https://massive.ucsd.edu/ProteoSAFe/DownloadResultFile"
QUEUE_SETS = ("MSV000087844", "MSV000102724", "MSV000090327", "MSV000098263")
TOTAL_CAP_GB = 60.0
SPECTRUM_FILES = ("analysis.tdf", "analysis.tdf_bin")


def _get(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https hosts
        return r.read()


def list_dataset(msv: str) -> list[dict]:
    q = urllib.parse.urlencode({
        "sql": f"select filepath, size, collection from filename where dataset = '{msv}' order by filepath",
        "_shape": "array", "_size": "max"})
    return json.loads(_get(f"{CACHE_SQL}?{q}"))


def summarise(msv: str, rows: list[dict]) -> dict:
    exts: dict[str, int] = {}
    runs: dict[str, dict] = {}
    for r in rows:
        p = r["filepath"]
        name = p.rsplit("/", 1)[-1]
        ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
        exts[ext] = exts.get(ext, 0) + 1
        parts = p.split("/")
        d_idx = [i for i, x in enumerate(parts) if x.endswith(".d")]
        if d_idx and len(parts) > d_idx[0] + 1:
            run = "/".join(parts[: d_idx[0] + 1])
            info = runs.setdefault(run, {"bytes": 0, "files": 0, "spectrum_files": {}})
            info["bytes"] += int(r["size"])
            info["files"] += 1
            if len(parts) == d_idx[0] + 2 and parts[-1] in SPECTRUM_FILES + ("analysis.baf", "analysis.tsf", "analysis.tsf_bin"):
                info["spectrum_files"][parts[-1]] = int(r["size"])
    kinds = {"tdf": 0, "baf": 0, "tsf": 0, "other": 0}
    for info in runs.values():
        sf = info["spectrum_files"]
        if "analysis.tdf_bin" in sf:
            kinds["tdf"] += 1
        elif "analysis.baf" in sf:
            kinds["baf"] += 1
        elif "analysis.tsf_bin" in sf:
            kinds["tsf"] += 1
        else:
            kinds["other"] += 1
    peak_files = [r for r in rows if r["filepath"].lower().endswith((".mzml", ".mzxml", ".mgf"))]
    return {
        "dataset": msv,
        "n_files": len(rows),
        "bytes": int(sum(int(r["size"]) for r in rows)),
        "extensions": dict(sorted(exts.items())),
        "n_raw_runs": len(runs),
        "raw_run_formats": kinds,
        "raw_run_bytes_total": int(sum(v["bytes"] for v in runs.values())),
        "tdf_spectrum_bytes_total": int(sum(sum(v["spectrum_files"].get(f, 0) for f in SPECTRUM_FILES)
                                            for v in runs.values() if "analysis.tdf_bin" in v["spectrum_files"])),
        "peak_files": [{"filepath": r["filepath"], "size": int(r["size"])} for r in peak_files],
        "runs": {k: v for k, v in sorted(runs.items())},
    }


def cmd_list(args) -> int:
    out = {"source": CACHE_SQL, "user_agent": USER_AGENT, "listed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "datasets": {}}
    for msv in QUEUE_SETS:
        rows = list_dataset(msv)
        s = summarise(msv, rows)
        out["datasets"][msv] = s
        print(f"{msv}: {s['n_files']} files, {s['bytes'] / 1e9:.2f} GB; raw runs {s['n_raw_runs']} {s['raw_run_formats']}; "
              f"TDF spectrum files {s['tdf_spectrum_bytes_total'] / 1e9:.2f} GB; peak files {len(s['peak_files'])}")
        time.sleep(1.0)
    path = RECORD_DIR / "phase0_listing.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")
    return 0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, expected: int, max_tries: int = 12) -> None:
    tmp = dst.with_name(dst.name + ".part")
    delay = 15.0
    for attempt in range(1, max_tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:  # noqa: S310
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
            got = tmp.stat().st_size
            if got != expected:
                raise OSError(f"size {got} != expected {expected}")
            tmp.replace(dst)
            return
        except urllib.error.HTTPError as e:
            msg = f"HTTP {e.code}"
        except (OSError, urllib.error.URLError) as e:
            msg = str(e)
        tmp.unlink(missing_ok=True)
        print(f"  try {attempt} failed ({msg}); waiting {delay:.0f} s", flush=True)
        time.sleep(delay)
        delay = min(delay * 1.6, 300.0)
    raise RuntimeError(f"could not download {url}")


def cmd_fetch(args) -> int:
    msv = args.dataset
    listing = json.loads((RECORD_DIR / "phase0_listing.json").read_text())
    runs = listing["datasets"][msv]["runs"]
    record_path = RECORD_DIR / "phase0_downloads.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"user_agent": USER_AGENT, "files": []}
    done = {(f["dataset"], f["run"], f["file"]): f for f in record["files"]}
    total_before = sum(f["bytes"] for f in record["files"])
    chosen = []
    for run, info in runs.items():
        sf = info["spectrum_files"]
        if not all(f in sf for f in SPECTRUM_FILES):
            continue
        name = run.rsplit("/", 1)[-1]
        if any(name.lower().startswith(p) for p in args.skip_prefix):
            continue
        chosen.append((sum(sf[f] for f in SPECTRUM_FILES), run, sf))
    chosen.sort()
    budget = args.max_gb * 1e9
    used = 0
    root = OUT / msv
    root.mkdir(parents=True, exist_ok=True)
    for size, run, sf in chosen:
        if used + size > budget:
            print(f"stop: the next run would pass {args.max_gb} GB for {msv}")
            break
        if total_before + used + size > TOTAL_CAP_GB * 1e9:
            print(f"stop: the next run would pass the total cap of {TOTAL_CAP_GB} GB")
            break
        run_dir = root / run.rsplit("/", 1)[-1]
        run_dir.mkdir(parents=True, exist_ok=True)
        for fname in SPECTRUM_FILES:
            key = (msv, run, fname)
            dst = run_dir / fname
            expected = int(sf[fname])
            url = f"{DOWNLOAD}?" + urllib.parse.urlencode({"forceDownload": "true", "file": f"f.{msv}/{run}/{fname}"})
            if key in done and dst.exists() and dst.stat().st_size == expected:
                continue
            if not (dst.exists() and dst.stat().st_size == expected):
                t0 = time.time()
                _download(url, dst, expected)
                print(f"{run.rsplit('/', 1)[-1]}/{fname}: {expected / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)
                time.sleep(args.pause)
            entry = {"dataset": msv, "run": run, "file": fname, "url": url, "bytes": expected,
                     "sha256": _sha256(dst), "path": str(dst.relative_to(ROOT))}
            record["files"] = [f for f in record["files"] if (f["dataset"], f["run"], f["file"]) != key] + [entry]
            done[key] = entry
            record_path.write_text(json.dumps(record, indent=1) + "\n")
        used += size
    tot = sum(f["bytes"] for f in record["files"])
    print(f"{msv}: {sum(1 for f in record['files'] if f['dataset'] == msv)} files; all downloads {tot / 1e9:.2f} GB")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    f = sub.add_parser("fetch")
    f.add_argument("--dataset", required=True, choices=QUEUE_SETS)
    f.add_argument("--max-gb", type=float, default=10.0)
    f.add_argument("--pause", type=float, default=4.0)
    f.add_argument("--skip-prefix", nargs="*", default=["blank"])
    args = ap.parse_args(argv)
    return {"list": cmd_list, "fetch": cmd_fetch}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
