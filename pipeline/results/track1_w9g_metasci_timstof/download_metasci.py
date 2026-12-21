"""Step 1: Processed-only download of MSV000101494 (MetaSci Bruker timsTOF Pro 2 Standards, CC0 1.0).

Downloads ONLY:
- annotation .csv files from /v12/MSV000101494/search/Search Engine Files/
- processed MetaboScape .mgf peak-list files from /v12/MSV000101494/peak/Peak List Files/

Enforces a hard <= 2 GB cap, refuses any .d raw directory, writes exclusively inside
this worktree's build/metasci_msv000101494/raw_exports/, and records full file-level
SHA-256 + byte-size + CC0 1.0 provenance in pipeline/results/track1_w9g_metasci_timstof/PROVENANCE.json.
"""
from __future__ import annotations

import ftplib
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402

FTP_HOST = "massive-ftp.ucsd.edu"
ACCESSION = "MSV000101494"
REMOTE_DIRS = {
    "search": ("/v12/MSV000101494/search/Search Engine Files", ".csv"),
    "peak": ("/v12/MSV000101494/peak/Peak List Files", ".mgf"),
}
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB hard cap
RAW_OUT = OUT / "metasci_msv000101494" / "raw_exports"
RESULTS_DIR = Path(__file__).resolve().parent
PROVENANCE_PATH = RESULTS_DIR / "PROVENANCE.json"


def _connect() -> ftplib.FTP_TLS:
    ftp = ftplib.FTP_TLS(FTP_HOST, timeout=60)
    ftp.login()
    ftp.prot_p()
    return ftp


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_list_line(line: str) -> tuple[bool, int, str] | None:
    parts = line.split(None, 8)
    if len(parts) < 9:
        return None
    perms, _, _, _, size_s, _, _, _, name = parts
    is_dir = perms.startswith("d")
    try:
        size = int(size_s)
    except ValueError:
        size = -1
    return is_dir, size, name


def main() -> None:
    t0 = time.time()
    RAW_OUT.mkdir(parents=True, exist_ok=True)

    ftp = _connect()
    manifest: list[dict] = []
    planned_total = 0
    for kind, (remote_dir, ext) in REMOTE_DIRS.items():
        ftp.cwd(remote_dir)
        lines: list[str] = []
        ftp.retrlines("LIST", lines.append)
        for line in lines:
            parsed = _parse_list_line(line)
            if parsed is None:
                continue
            is_dir, size, name = parsed
            if is_dir or ".d" in Path(name).suffixes:
                continue
            if not name.lower().endswith(ext):
                continue
            if "/" in name or "\\" in name or ".." in name:
                raise RuntimeError(f"Unsafe filename on FTP: {name!r}")
            if size > 0:
                planned_total += size
            manifest.append({
                "kind": kind,
                "remote_dir": remote_dir,
                "filename": name,
                "remote_path": f"{remote_dir}/{name}",
                "remote_size": size,
            })

    manifest.sort(key=lambda r: (r["kind"], r["filename"]))
    n_csv = sum(1 for r in manifest if r["kind"] == "search")
    n_mgf = sum(1 for r in manifest if r["kind"] == "peak")
    print(
        f"Planned download: {len(manifest)} files ({n_csv} CSV, {n_mgf} MGF), "
        f"total remote size = {planned_total / (1024**2):.2f} MiB"
    )
    if planned_total > MAX_TOTAL_BYTES:
        ftp.quit()
        raise RuntimeError(
            f"Planned download {planned_total} bytes exceeds hard 2 GiB cap ({MAX_TOTAL_BYTES})"
        )

    cumulative_bytes = 0
    records: list[dict] = []
    cur_dir = None

    for idx, item in enumerate(manifest, 1):
        sub = RAW_OUT / item["kind"]
        sub.mkdir(parents=True, exist_ok=True)
        dst = sub / item["filename"]
        if not dst.is_file() or (item["remote_size"] > 0 and dst.stat().st_size != item["remote_size"]):
            for attempt in range(4):
                try:
                    if cur_dir != item["remote_dir"]:
                        ftp.cwd(item["remote_dir"])
                        cur_dir = item["remote_dir"]
                    tmp = dst.with_suffix(dst.suffix + ".part")
                    with tmp.open("wb") as f:
                        ftp.retrbinary("RETR " + item["filename"], f.write)
                    tmp.replace(dst)
                    break
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(f"Failed downloading {item['remote_path']}: {exc}") from exc
                    time.sleep(2 * (attempt + 1))
                    try:
                        ftp.quit()
                    except Exception:
                        pass
                    ftp = _connect()
                    cur_dir = None

        sz = dst.stat().st_size
        cumulative_bytes += sz
        if cumulative_bytes > MAX_TOTAL_BYTES:
            ftp.quit()
            raise RuntimeError(
                f"Downloaded {cumulative_bytes} bytes exceeds hard 2 GiB cap ({MAX_TOTAL_BYTES})"
            )

        records.append({
            "kind": item["kind"],
            "relative_path": f"{item['kind']}/{item['filename']}",
            "ftp_path": item["remote_path"],
            "bytes": sz,
            "sha256": _sha256_file(dst),
        })
        if idx % 50 == 0 or idx == len(manifest):
            print(f"  [{idx}/{len(manifest)}] cumulative={cumulative_bytes / (1024**2):.2f} MiB")

    try:
        ftp.quit()
    except Exception:
        pass

    # Verify zero .d directories exist under RAW_OUT
    dot_d = [str(p) for p in RAW_OUT.rglob("*") if p.name.endswith(".d")]
    if dot_d:
        raise RuntimeError(f"Forbidden .d paths found under {RAW_OUT}: {dot_d[:5]}")

    provenance = {
        "schema_version": "metasci_msv000101494_provenance/v1",
        "accession": ACCESSION,
        "title": "MetaSci Library Bruker Pro 2 TIMSqTOF",
        "repository": f"ftp://{FTP_HOST}/v12/{ACCESSION}/",
        "lab": "Aristotle University of Thessaloniki",
        "instrument": "Bruker timsTOF Pro 2",
        "license": "CC0 1.0",
        "license_verified_in": "other_data.md#L400-L410",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "raw_d_dirs_downloaded": 0,
        "max_bytes_cap": MAX_TOTAL_BYTES,
        "counts": {
            "total_files": len(records),
            "csv_files": sum(1 for r in records if r["kind"] == "search"),
            "mgf_files": sum(1 for r in records if r["kind"] == "peak"),
            "total_bytes": cumulative_bytes,
            "csv_bytes": sum(r["bytes"] for r in records if r["kind"] == "search"),
            "mgf_bytes": sum(r["bytes"] for r in records if r["kind"] == "peak"),
        },
        "files": records,
    }
    PROVENANCE_PATH.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done in {provenance['elapsed_s']}s: {provenance['counts']['csv_files']} CSVs "
        f"({provenance['counts']['csv_bytes']/1e6:.2f} MB) + {provenance['counts']['mgf_files']} MGFs "
        f"({provenance['counts']['mgf_bytes']/1e6:.2f} MB) = {cumulative_bytes/1e6:.2f} MB total."
    )


if __name__ == "__main__":
    main()
