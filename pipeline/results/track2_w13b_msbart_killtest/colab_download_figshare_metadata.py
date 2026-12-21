"""Stage-0B 0-GPU Colab CPU downloader for Figshare 30393544 (MS-BART CC-BY-4.0).

Because Figshare's Cloudflare R2 presigned URLs expire in 10 seconds (`X-Amz-Expires=10`)
and this Linux host's IP is blocked by Figshare WAF (HTTP 403), this stdlib-only script
runs inside a 0-GPU Colab CPU session (`0 CU`), follows each 10s R2 redirect immediately
in-process, verifies every file's MD5 against Figshare `computed_md5`, and writes files
keyed by `<id>_<filename>` into `--out-dir`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

DEFAULT_ARTICLE_ID = 30393544


def _download_and_verify_md5(url: str, dest: Path, expected_md5: str, *, timeout_s: float = 120.0) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.md5()
    n_bytes = 0
    req = urllib.request.Request(url, headers={"Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            h.update(chunk)
            n_bytes += len(chunk)
    got_md5 = h.hexdigest()
    if expected_md5 and got_md5 != expected_md5:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"MD5 mismatch for {dest.name}: got {got_md5}, expected {expected_md5}")
    tmp.replace(dest)
    return n_bytes, got_md5


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download Figshare 30393544 metadata (and optional weights) with MD5 verify.")
    ap.add_argument("--article-id", type=int, default=DEFAULT_ARTICLE_ID)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--include-weights", action="store_true", help="Also download model.safetensors / pytorch_model.bin.")
    ap.add_argument("--include-small-tsvs", action="store_true", help="Also download TSVs <= 20 MB.")
    ap.add_argument("--ids", type=str, default="", help="Optional comma-separated explicit Figshare file IDs to download.")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    req = urllib.request.Request(
        f"https://api.figshare.com/v2/articles/{int(args.article_id)}",
        headers={"Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        article = json.loads(resp.read().decode("utf-8"))

    explicit_ids = {int(x.strip()) for x in args.ids.split(",") if x.strip()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[dict[str, Any]] = []
    for f in sorted(article.get("files") or [], key=lambda x: int(x["id"])):
        fid = int(f["id"])
        name = str(f["name"])
        size = int(f["size"])
        md5 = str(f.get("computed_md5") or "")
        dl_url = str(f.get("download_url") or "")
        if not dl_url:
            continue

        is_meta = (not name.endswith(".tsv")) and (not name.endswith(".ckpt")) and size <= 2_000_000
        is_weight = name in ("model.safetensors", "pytorch_model.bin")
        is_small_tsv = name.endswith(".tsv") and size <= 20_000_000
        want = (
            (fid in explicit_ids)
            if explicit_ids
            else (is_meta or (args.include_weights and is_weight) or (args.include_small_tsvs and is_small_tsv))
        )
        if not want:
            continue

        dest = out_dir / f"{fid}_{name}"
        if dest.is_file() and dest.stat().st_size == size:
            got_md5 = hashlib.md5(dest.read_bytes()).hexdigest()
            if not md5 or got_md5 == md5:
                downloaded.append({"id": fid, "filename": name, "path": str(dest), "size": size, "md5": got_md5, "cached": True})
                continue

        n_b, got_md5 = _download_and_verify_md5(dl_url, dest, md5)
        downloaded.append({"id": fid, "filename": name, "path": str(dest), "size": n_b, "md5": got_md5, "cached": False})

    manifest = {
        "schema_version": "w13b_figshare_download/v1",
        "article_id": int(args.article_id),
        "n_downloaded": len(downloaded),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "files": downloaded,
    }
    (out_dir / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
