"""Stage-0 Figshare 30393544 (MS-BART CC-BY-4.0) metadata & signed S3 URL resolver.

Minimal, fail-closed, stdlib-only script (hard <= 30s timeout, zero writes outside
stdout or explicit `--out-json`). Queries `https://api.figshare.com/v2/articles/30393544`
and resolves each file's redirect (`max_redirects=0`) to capture its signed S3 URL,
matching the pattern in `build/np67_figshare/run_download.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_ARTICLE_ID = 30393544
MAX_HARD_TIMEOUT_S = 30.0


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Stop immediately on 301/302/303/307/308 (`max_redirects=0`) and expose Location."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _build_no_redirect_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_NoRedirectHandler())


def _resolve_signed_url(download_url: str, *, timeout_s: float) -> dict[str, Any]:
    """Perform a single non-redirecting request (`max_redirects=0`) to capture S3 Location."""
    opener = _build_no_redirect_opener()
    for method in ("HEAD", "GET"):
        headers = {"Accept": "*/*"}
        if method == "GET":
            headers["Range"] = "bytes=0-0"
        req = urllib.request.Request(download_url, headers=headers, method=method)
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                loc = resp.headers.get("Location")
                return {
                    "status": int(resp.status),
                    "signed_url": loc or resp.geturl(),
                    "method": method,
                }
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                loc = exc.headers.get("Location") if exc.headers else None
                if loc:
                    return {
                        "status": int(exc.code),
                        "signed_url": str(loc),
                        "method": method,
                    }
            if method == "HEAD" and exc.code in (405, 501):
                continue
            return {
                "status": int(exc.code),
                "signed_url": None,
                "error": f"HTTP {exc.code}: {exc.reason}",
                "method": method,
            }
    return {"status": 0, "signed_url": None, "error": "unreachable"}


def fetch_article_urls(
    article_id: int = DEFAULT_ARTICLE_ID,
    *,
    timeout_s: float = MAX_HARD_TIMEOUT_S,
    api_base: str = "https://api.figshare.com/v2/articles",
) -> dict[str, Any]:
    """Fetch Figshare article metadata and resolve signed S3 URLs with hard deadline."""
    hard_timeout = min(float(timeout_s), MAX_HARD_TIMEOUT_S)
    if hard_timeout <= 0.0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s}")
    t0 = time.monotonic()
    deadline = t0 + hard_timeout

    url = f"{api_base.rstrip('/')}/{int(article_id)}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    rem = max(0.5, deadline - time.monotonic())
    with urllib.request.urlopen(req, timeout=min(15.0, rem)) as resp:
        article = json.loads(resp.read().decode("utf-8"))

    lic = article.get("license") or {}
    files_out: list[dict[str, Any]] = []
    for f in article.get("files") or []:
        rem = deadline - time.monotonic()
        if rem <= 0.5:
            raise TimeoutError(f"Hard deadline ({hard_timeout:.1f}s) exceeded while resolving file URLs")
        dl_url = str(f.get("download_url") or "")
        resolved = _resolve_signed_url(dl_url, timeout_s=min(10.0, rem)) if dl_url else {
            "status": 0,
            "signed_url": None,
            "error": "missing download_url",
        }
        files_out.append({
            "id": int(f["id"]),
            "filename": str(f["name"]),
            "size": int(f["size"]),
            "computed_md5": str(f.get("computed_md5") or ""),
            "download_url": dl_url,
            "signed_url": resolved.get("signed_url"),
            "resolve_status": resolved.get("status"),
            "resolve_error": resolved.get("error"),
        })

    return {
        "schema_version": "w13b_figshare_urls/v1",
        "article_id": int(article_id),
        "title": str(article.get("title") or ""),
        "doi": str(article.get("doi") or ""),
        "license_name": str(lic.get("name") or ""),
        "license_url": str(lic.get("url") or ""),
        "n_files": len(files_out),
        "n_resolved": sum(1 for x in files_out if x["signed_url"]),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "files": files_out,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Resolve Figshare 30393544 metadata & signed S3 URLs.")
    ap.add_argument("--article-id", type=int, default=DEFAULT_ARTICLE_ID)
    ap.add_argument("--timeout", type=float, default=MAX_HARD_TIMEOUT_S, help="Hard timeout in seconds (<= 30s).")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path (default: stdout only).")
    args = ap.parse_args(argv)

    try:
        result = fetch_article_urls(args.article_id, timeout_s=args.timeout)
    except Exception as exc:  # noqa: BLE001
        err = {
            "schema_version": "w13b_figshare_urls/v1",
            "article_id": int(args.article_id),
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(err, indent=2), file=sys.stderr)
        return 1

    payload = json.dumps(result, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(args.out_json.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(args.out_json)
    else:
        sys.stdout.write(payload)

    return 0 if result["n_files"] > 0 and result["n_resolved"] == result["n_files"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
