"""Structured experiment summary registry (`experiment_summary/v1`) and Markdown doc renderer.

Provides a machine-validated JSON schema for experiment outcomes under `pipeline/results/<experiment>/summary.json`,
deterministic Markdown renderers for `HISTORY.md` and roadmap outcome tables, and marker-bounded syncing
(`<!-- BEGIN AUTO-SUMMARIES -->` / `<!-- END AUTO-SUMMARIES -->`) so hand-written documentation is never clobbered.

Usage:
  .venv/bin/python -I pipeline/results/summary_registry.py validate
  .venv/bin/python -I pipeline/results/summary_registry.py render-history
  .venv/bin/python -I pipeline/results/summary_registry.py render-roadmap
  .venv/bin/python -I pipeline/results/summary_registry.py write-template --out pipeline/results/<exp>/summary.json --id <id> --branch <branch> --track <track> --title "<title>"
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "pipeline" / "results"

SCHEMA_VERSION = "experiment_summary/v1"
VALID_VERDICTS: tuple[str, ...] = ("KEEP", "DROP", "INCONCLUSIVE", "INFRA")

BEGIN_MARKER = "<!-- BEGIN AUTO-SUMMARIES -->"
END_MARKER = "<!-- END AUTO-SUMMARIES -->"

REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "id",
    "date_utc",
    "branch",
    "track",
    "title",
    "verdict",
    "hypothesis",
    "outcome",
    "metrics",
    "record_path",
    "commit",
    "merged",
)
OPTIONAL_KEYS: tuple[str, ...] = (
    "graveyard_id",
    "profile",
    "submission_id",
    "notes",
)
ALLOWED_KEYS: frozenset[str] = frozenset(REQUIRED_KEYS + OPTIONAL_KEYS)

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z)?$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")


def validate_summary(
    data: Mapping[str, Any],
    *,
    root: Path = ROOT,
    check_paths: bool = True,
) -> list[str]:
    """Validate one `experiment_summary/v1` mapping. Returns a list of human-readable errors (empty = valid)."""
    errors: list[str] = []
    if not isinstance(data, Mapping):
        return [f"summary must be a JSON object, got {type(data).__name__}"]

    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        errors.append(f"missing required keys: {', '.join(missing)}")

    unknown = sorted(set(data.keys()) - ALLOWED_KEYS)
    if unknown:
        errors.append(f"unknown keys: {', '.join(unknown)}")

    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}, got {data.get('schema_version')!r}")

    exp_id = data.get("id")
    if not isinstance(exp_id, str) or not _ID_RE.fullmatch(exp_id):
        errors.append(f"id must match {_ID_RE.pattern!r}, got {exp_id!r}")

    date_utc = data.get("date_utc")
    if not isinstance(date_utc, str) or not _DATE_RE.fullmatch(date_utc):
        errors.append(f"date_utc must be YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ, got {date_utc!r}")

    for field in ("branch", "track", "title", "hypothesis", "outcome", "record_path"):
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{field} must be a non-empty string, got {val!r}")

    verdict = data.get("verdict")
    if verdict not in VALID_VERDICTS:
        errors.append(f"verdict must be one of {VALID_VERDICTS}, got {verdict!r}")

    metrics = data.get("metrics")
    if not isinstance(metrics, Mapping):
        errors.append(f"metrics must be a JSON object, got {type(metrics).__name__}")
    elif verdict in ("KEEP", "DROP", "INCONCLUSIVE") and not metrics:
        errors.append(f"metrics must be non-empty for verdict {verdict!r}")

    commit = data.get("commit")
    if not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit):
        errors.append(f"commit must be a 7-40 char lowercase hex SHA, got {commit!r}")

    merged = data.get("merged")
    if not isinstance(merged, bool):
        errors.append(f"merged must be a boolean, got {merged!r}")

    for opt in ("graveyard_id", "profile", "submission_id", "notes"):
        if opt in data and data[opt] is not None:
            if not isinstance(data[opt], str) or not data[opt].strip():
                errors.append(f"{opt} must be a non-empty string or null, got {data[opt]!r}")

    record_path = data.get("record_path")
    if check_paths and isinstance(record_path, str) and record_path.strip():
        rp = Path(record_path)
        if rp.is_absolute():
            errors.append(f"record_path must be repo-relative, got {record_path!r}")
        elif not (root / rp).exists():
            errors.append(f"record_path does not exist under {root}: {record_path!r}")

    return errors


def discover_summaries(results_dir: Path | None = None) -> list[tuple[Path, dict[str, Any]]]:
    """Discover and load all experiment `summary.json` files at `<results_dir>/<experiment>/summary.json`."""
    base = RESULTS_DIR if results_dir is None else Path(results_dir)
    if not base.exists():
        return []
    found: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(base.glob("*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        found.append((path, data))
    found.sort(key=lambda item: (str(item[1].get("date_utc", "")), str(item[1].get("id", "")), str(item[0])))
    return found


def _format_metrics_inline(metrics: Mapping[str, Any], *, max_items: int = 5) -> str:
    parts: list[str] = []
    for k, v in list(metrics.items())[:max_items]:
        if isinstance(v, float):
            parts.append(f"`{k}={v:+.4f}`" if k.startswith(("delta_", "net_", "h_", "g_")) else f"`{k}={v:.4f}`")
        else:
            parts.append(f"`{k}={v}`")
    return ", ".join(parts) if parts else "—"


def render_history_markdown(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Render structured summaries as concise Markdown entries (newest first) for `HISTORY.md`."""
    ordered = sorted(
        summaries,
        key=lambda s: (str(s.get("date_utc", "")), str(s.get("id", ""))),
        reverse=True,
    )
    if not ordered:
        return "_No structured experiment summaries recorded._\n"
    blocks: list[str] = []
    for s in ordered:
        date_short = str(s["date_utc"])[:10]
        merged_tag = "merged" if s.get("merged") else "unmerged"
        gy = f" · graveyard: `{s['graveyard_id']}`" if s.get("graveyard_id") else ""
        prof = f" · profile: `{s['profile']}`" if s.get("profile") else ""
        sub = f" · submission: `{s['submission_id']}`" if s.get("submission_id") else ""
        lines = [
            f"### {date_short} — {s['title']} (`{s['id']}`)",
            f"- **Track:** {s['track']} · **Verdict:** `{s['verdict']}` ({merged_tag}) · **Branch:** `{s['branch']}` · **Commit:** `{s['commit']}`{prof}{sub}{gy}",
            f"- **Hypothesis:** {s['hypothesis']}",
            f"- **Outcome:** {s['outcome']}",
            f"- **Key metrics:** {_format_metrics_inline(s.get('metrics', {}), max_items=8)}",
            f"- **Record:** `{s['record_path']}`",
        ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def render_roadmap_rows(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Render structured summaries as a Markdown table of roadmap outcome rows."""
    ordered = sorted(
        summaries,
        key=lambda s: (str(s.get("date_utc", "")), str(s.get("id", ""))),
    )
    header = [
        "| ID | Date | Track | Verdict | Merged | Key Metrics | Record |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in ordered:
        date_short = str(s["date_utc"])[:10]
        merged = "yes" if s.get("merged") else "no"
        metrics_str = _format_metrics_inline(s.get("metrics", {}), max_items=4)
        row = (
            f"| `{s['id']}` | {date_short} | {s['track']} | **`{s['verdict']}`** | {merged} "
            f"| {metrics_str} | `{s['record_path']}` |"
        )
        header.append(row)
    return "\n".join(header) + "\n"


def sync_marked_section(
    doc_path: Path,
    rendered: str,
    *,
    begin_marker: str = BEGIN_MARKER,
    end_marker: str = END_MARKER,
) -> bool:
    """Replace ONLY the content between `begin_marker` and `end_marker` in `doc_path`.

    Raises `ValueError` if either marker is missing, duplicated, or out of order, so hand-written
    documents are never clobbered. Returns `True` if `doc_path` was updated, `False` if unchanged.
    """
    path = Path(doc_path)
    text = path.read_text(encoding="utf-8")
    n_begin = text.count(begin_marker)
    n_end = text.count(end_marker)
    if n_begin != 1 or n_end != 1:
        raise ValueError(
            f"{path}: expected exactly one {begin_marker!r} (found {n_begin}) and one {end_marker!r} (found {n_end})"
        )
    start_idx = text.index(begin_marker)
    end_idx = text.index(end_marker)
    if end_idx <= start_idx:
        raise ValueError(f"{path}: {end_marker!r} appears before {begin_marker!r}")

    body = rendered.rstrip("\n")
    replacement = f"{begin_marker}\n{body}\n{end_marker}"
    new_text = text[:start_idx] + replacement + text[end_idx + len(end_marker):]
    if new_text == text:
        return False
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_path = tmp_f.name
            tmp_f.write(new_text)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)
    return True


def make_template(
    *,
    exp_id: str,
    branch: str,
    track: str,
    title: str,
    verdict: str = "INCONCLUSIVE",
    record_path: str | None = None,
    commit: str = "0000000",
    merged: bool = False,
) -> dict[str, Any]:
    """Build a valid starter `experiment_summary/v1` dictionary."""
    return {
        "schema_version": SCHEMA_VERSION,
        "id": exp_id,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "branch": branch,
        "track": track,
        "title": title,
        "verdict": verdict,
        "hypothesis": "State the testable hypothesis and target weakness.",
        "outcome": "State the judge verdict, paired difference, and decision.",
        "metrics": {"np_0_4_noref_delta": 0.0},
        "record_path": record_path or f"pipeline/results/{exp_id}/README.md",
        "commit": commit,
        "merged": bool(merged),
        "graveyard_id": None,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Validate and render experiment_summary/v1 records.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate summary.json files (default: all under pipeline/results/)")
    p_val.add_argument("paths", nargs="*", type=Path, help="Optional explicit summary.json paths to validate")
    p_val.add_argument("--results-dir", type=Path, default=None, help="Override discovery root (default pipeline/results/)")
    p_val.add_argument("--no-check-paths", action="store_true", help="Skip checking record_path existence on disk")

    p_hist = sub.add_parser("render-history", help="Render Markdown history entries from summary.json files")
    p_hist.add_argument("--results-dir", type=Path, default=None)
    p_hist.add_argument("--out", type=Path, default=None, help="Optional output file path")
    p_hist.add_argument("--sync", type=Path, default=None, help="Sync into marked section of an existing Markdown doc")

    p_road = sub.add_parser("render-roadmap", help="Render Markdown roadmap outcome rows from summary.json files")
    p_road.add_argument("--results-dir", type=Path, default=None)
    p_road.add_argument("--out", type=Path, default=None, help="Optional output file path")
    p_road.add_argument("--sync", type=Path, default=None, help="Sync into marked section of an existing Markdown doc")

    p_tpl = sub.add_parser("write-template", help="Write a starter experiment_summary/v1 JSON template")
    p_tpl.add_argument("--out", type=Path, required=True)
    p_tpl.add_argument("--id", dest="exp_id", required=True)
    p_tpl.add_argument("--branch", required=True)
    p_tpl.add_argument("--track", required=True)
    p_tpl.add_argument("--title", required=True)
    p_tpl.add_argument("--verdict", choices=VALID_VERDICTS, default="INCONCLUSIVE")
    p_tpl.add_argument("--record-path", default=None)
    p_tpl.add_argument("--commit", default="0000000")
    p_tpl.add_argument("--merged", action="store_true")
    p_tpl.add_argument("--overwrite", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.cmd == "validate":
        if args.paths:
            items = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in args.paths]
        else:
            items = discover_summaries(args.results_dir)
        if not items:
            print("No summary.json files found.", file=sys.stderr)
            return 1
        failed = 0
        for path, data in items:
            errs = validate_summary(data, check_paths=not args.no_check_paths)
            if errs:
                failed += 1
                print(f"FAIL {path}:", file=sys.stderr)
                for e in errs:
                    print(f"  - {e}", file=sys.stderr)
            else:
                print(f"OK   {path} ({data['id']} | {data['verdict']})")
        return 1 if failed else 0

    if args.cmd in ("render-history", "render-roadmap"):
        items = discover_summaries(args.results_dir)
        for path, data in items:
            errs = validate_summary(data, check_paths=False)
            if errs:
                print(f"FAIL {path}: {'; '.join(errs)}", file=sys.stderr)
                return 1
        summaries = [data for _, data in items]
        rendered = render_history_markdown(summaries) if args.cmd == "render-history" else render_roadmap_rows(summaries)
        if args.sync is not None:
            changed = sync_marked_section(args.sync, rendered)
            print(f"{'updated' if changed else 'unchanged'}: {args.sync}")
        elif args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
            print(f"wrote {args.out}")
        else:
            sys.stdout.write(rendered)
        return 0

    if args.cmd == "write-template":
        if args.out.exists() and not args.overwrite:
            print(f"refusing to overwrite existing {args.out} without --overwrite", file=sys.stderr)
            return 1
        tpl = make_template(
            exp_id=args.exp_id,
            branch=args.branch,
            track=args.track,
            title=args.title,
            verdict=args.verdict,
            record_path=args.record_path,
            commit=args.commit,
            merged=args.merged,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(tpl, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
