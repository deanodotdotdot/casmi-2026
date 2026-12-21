#!/usr/bin/env python3
"""Audit and prepare static Colab training packs for private Kaggle Dataset hosting (0 CU, dry-run default).

Audits `w13_unified_timstof_pack` and `w14_t25_iceberg_alkali_pack` (sizes, SHA-256 digests,
`INSTALLED.json` parity, `banned_keys` leakage check via `pipeline.evaluation.identity.load_protected()`,
and Kaggle `dataset-metadata.json` payload).

SAFETY INVARIANT (`AGENTS.md`):
  - `--dry-run` is ON by default.
  - This script NEVER creates or uploads a Kaggle dataset automatically. Passing `--execute`
    without explicit user approval refuses to run and prints the required approval notice.
  - Zero CASMI files are read (`casmi_files_read == 0`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import sha256_file  # noqa: E402
from pipeline.evaluation.identity import load_protected  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

SCHEMA_VERSION = "colab_static_pack_audit/v1"
DEFAULT_FROZEN_DIR = ROOT / "legacy-pipeline" / "benchmark" / "frozen"

# Candidate molecule/InChIKey columns to check against protected banned_keys
KEY_COLUMNS: tuple[str, ...] = (
    "molecule_key",
    "metric_key",
    "inchikey14",
    "ik14",
    "plain_ik14",
    "inchikey",
    "clean_molecule_key",
)

DEFAULT_PACK_SPECS: tuple[dict[str, str], ...] = (
    {
        "name": "w13_unified_timstof_pack",
        "dir_name": "w13_unified_timstof_pack",
        "kaggle_slug": "mass-spec-w13-unified-timstof-pack",
        "title": "Mass Spec W13 Unified timsTOF Training Pack (Private)",
    },
    {
        "name": "w14_t25_iceberg_alkali_pack",
        "dir_name": "w14_t25_iceberg_alkali_pack",
        "kaggle_slug": "mass-spec-w14-t25-iceberg-alkali-pack",
        "title": "Mass Spec W14 T25 ICEBERG Alkali Pack (Private)",
    },
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_installed_sha_map(pack_dir: Path) -> dict[str, str]:
    """Read expected SHA-256 digests from `INSTALLED.json` if present (supports list or dict schema)."""
    inst_path = pack_dir / "INSTALLED.json"
    if not inst_path.is_file():
        return {}
    raw = json.loads(inst_path.read_text(encoding="utf-8"))
    files_obj = raw.get("files")
    out: dict[str, str] = {}
    if isinstance(files_obj, list):
        for item in files_obj:
            if isinstance(item, Mapping) and item.get("path") and item.get("sha256"):
                fname = Path(str(item["path"])).name
                out[fname] = str(item["sha256"]).lower()
    elif isinstance(files_obj, Mapping):
        for fname, item in files_obj.items():
            if isinstance(item, Mapping) and item.get("sha256"):
                out[str(fname)] = str(item["sha256"]).lower()
    return out


def check_parquet_banned_keys(parquet_path: Path, banned_keys: set[str]) -> dict[str, Any]:
    """Scan all key columns in `parquet_path` against `banned_keys` (returns hit count and checked cols)."""
    pf = pq.ParquetFile(parquet_path)
    schema_cols = list(pf.schema_arrow.names)
    checked_cols = [c for c in KEY_COLUMNS if c in schema_cols]
    hits: set[str] = set()
    n_rows = int(pf.metadata.num_rows) if pf.metadata is not None else 0
    if checked_cols and n_rows > 0:
        for batch in pf.iter_batches(batch_size=65536, columns=checked_cols):
            for col_name in checked_cols:
                arr = batch.column(col_name)
                for val in arr.to_pylist():
                    if not isinstance(val, str) or not val:
                        continue
                    k = val.strip()
                    if k in banned_keys or (len(k) >= 14 and k[:14] in banned_keys):
                        hits.add(k[:14])
    return {
        "file": parquet_path.name,
        "n_rows": n_rows,
        "checked_columns": checked_cols,
        "n_banned_hits": len(hits),
        "sample_banned_hits": sorted(hits)[:10],
    }


def build_kaggle_dataset_metadata(
    *,
    kaggle_owner: str,
    kaggle_slug: str,
    title: str,
    subtitle: str = "Immutable private training pack for Colab GPU runs",
) -> dict[str, Any]:
    owner = str(kaggle_owner).strip() or "<KAGGLE_USERNAME>"
    slug = str(kaggle_slug).strip()
    if not slug:
        raise ValueError("kaggle_slug must be non-empty")
    return {
        "title": str(title),
        "id": f"{owner}/{slug}",
        "subtitle": str(subtitle),
        "isPrivate": True,
        "licenses": [{"name": "other"}],
    }


def audit_static_pack(
    pack_dir: Path,
    *,
    name: str,
    kaggle_owner: str,
    kaggle_slug: str,
    title: str,
    banned_keys: set[str],
    compute_sha256: bool = True,
) -> dict[str, Any]:
    """Audit one static pack directory: file sizes, SHA-256s, INSTALLED.json parity, banned_keys, Kaggle metadata."""
    pack_dir = Path(pack_dir)
    if not pack_dir.is_dir():
        return {
            "name": name,
            "pack_dir": str(pack_dir),
            "exists": False,
            "ok": False,
            "error": f"Pack directory not found: {pack_dir}",
            "kaggle_metadata": build_kaggle_dataset_metadata(
                kaggle_owner=kaggle_owner,
                kaggle_slug=kaggle_slug,
                title=title,
            ),
        }

    installed_manifest_present = (pack_dir / "INSTALLED.json").is_file()
    installed_shas = _extract_installed_sha_map(pack_dir)
    files_audit: list[dict[str, Any]] = []
    sha_mismatches: list[dict[str, str]] = []
    parquet_checks: list[dict[str, Any]] = []
    total_bytes = 0
    total_banned_hits = 0
    present_names: set[str] = set()

    for fp in sorted(pack_dir.iterdir()):
        if not fp.is_file():
            continue
        present_names.add(fp.name)
        sz = int(fp.stat().st_size)
        total_bytes += sz
        digest = sha256_file(fp) if compute_sha256 else None
        expected_inst = installed_shas.get(fp.name)
        sha_match: bool | None = None
        if expected_inst is not None and digest is not None:
            sha_match = digest.lower() == expected_inst.lower()
            if not sha_match:
                sha_mismatches.append({
                    "file": fp.name,
                    "expected_installed_sha256": expected_inst,
                    "actual_sha256": digest,
                })
        files_audit.append({
            "name": fp.name,
            "size_bytes": sz,
            "size_mb": round(sz / (1024 * 1024), 3),
            "sha256": digest,
            "installed_sha_match": sha_match,
        })
        if fp.suffix == ".parquet":
            pchk = check_parquet_banned_keys(fp, banned_keys)
            parquet_checks.append(pchk)
            total_banned_hits += int(pchk["n_banned_hits"])

    installed_missing_files = sorted(fname for fname in installed_shas if fname not in present_names)
    metadata = build_kaggle_dataset_metadata(
        kaggle_owner=kaggle_owner,
        kaggle_slug=kaggle_slug,
        title=title,
    )
    ok = (
        installed_manifest_present
        and len(files_audit) > 0
        and len(installed_missing_files) == 0
        and len(sha_mismatches) == 0
        and total_banned_hits == 0
    )
    return {
        "name": name,
        "pack_dir": str(pack_dir),
        "exists": True,
        "ok": ok,
        "installed_manifest_present": installed_manifest_present,
        "installed_missing_files": installed_missing_files,
        "n_files": len(files_audit),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "total_gb": round(total_bytes / (1024**3), 3),
        "n_banned_hits": total_banned_hits,
        "installed_sha_mismatches": sha_mismatches,
        "files": files_audit,
        "parquet_banned_checks": parquet_checks,
        "kaggle_metadata": metadata,
    }


def run_prepare_static_packs(
    *,
    pack_specs: Sequence[Mapping[str, Any]] | None = None,
    inputs_dir: Path = INPUTS,
    frozen_dir: Path = DEFAULT_FROZEN_DIR,
    kaggle_owner: str = "<KAGGLE_USERNAME>",
    dry_run: bool = True,
    compute_sha256: bool = True,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Audit static packs in dry-run mode (NEVER creates or uploads a Kaggle dataset)."""
    if not dry_run:
        raise RuntimeError(
            "Refusing --execute: AGENTS.md requires explicit user approval before creating or "
            "uploading any Kaggle dataset. Run with --dry-run (the default) to audit sizes, "
            "SHA-256 digests, banned_keys, and dataset-metadata.json."
        )

    protected = load_protected(Path(frozen_dir))
    banned_keys = set(protected["keys"])
    specs = list(pack_specs) if pack_specs is not None else [
        {**spec, "pack_dir": Path(inputs_dir) / spec["dir_name"]}
        for spec in DEFAULT_PACK_SPECS
    ]

    packs_report: list[dict[str, Any]] = []
    for spec in specs:
        packs_report.append(
            audit_static_pack(
                Path(spec["pack_dir"]),
                name=str(spec["name"]),
                kaggle_owner=kaggle_owner,
                kaggle_slug=str(spec["kaggle_slug"]),
                title=str(spec["title"]),
                banned_keys=banned_keys,
                compute_sha256=compute_sha256,
            )
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": _utc_now(),
        "dry_run": True,
        "kaggle_network_mutations": 0,
        "casmi_files_read": 0,
        "protected_n_ids": int(protected["n_ids"]),
        "protected_n_keys": int(protected["n_keys"]),
        "all_ok": all(bool(p.get("ok")) for p in packs_report),
        "packs": packs_report,
    }
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Audit static Colab training packs for private Kaggle hosting (0 CU, --dry-run default ON)."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Audit sizes, SHA-256s, banned_keys, and Kaggle metadata without touching Kaggle (default ON).",
    )
    mode.add_argument(
        "--execute",
        dest="dry_run",
        action="store_false",
        help="Guarded: refuses to create/upload Kaggle datasets without explicit user approval (AGENTS.md).",
    )
    ap.add_argument("--inputs-dir", type=Path, default=INPUTS, help="Root build/ inputs directory.")
    ap.add_argument("--frozen-dir", type=Path, default=DEFAULT_FROZEN_DIR, help="Frozen holdout directory for load_protected().")
    ap.add_argument("--kaggle-owner", type=str, default="<KAGGLE_USERNAME>", help="Kaggle username/owner for dataset-metadata.json.")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 hashing for a quick size + banned_keys check.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write audit report JSON.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    report = run_prepare_static_packs(
        inputs_dir=args.inputs_dir,
        frozen_dir=args.frozen_dir,
        kaggle_owner=args.kaggle_owner,
        dry_run=bool(args.dry_run),
        compute_sha256=not bool(args.skip_sha256),
        out_json=args.out_json,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
