"""Read a replay kernel's downloaded outputs (gap-public): the Kaggle log and the reports the notebook writes. Parses
JSON and text only; nothing downloaded is executed, imported or unpickled.

  /home/dean/mass-spec/.venv/bin/python -I rankers/gap_public/parse_log.py OUTPUT_DIR [KERNEL_LOG]
writes OUTPUT_DIR/log_summary.json and OUTPUT_DIR/kernel_log.txt (the log as plain text) and prints the summary.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

KEYS = re.compile(r"REPLAY COMP|OURS|ENSEMBLE|BUNDLE|Fast commit|SUBMISSION READY|EXPERIMENT:|V8 |mass prior|RR |LOTUS|"
                  r"Documentation Prior|InChIKey14|Final layer|Tail rescue|skipped|restored|failed|Traceback|Error|"
                  r"E004_PREFLIGHT|RERUN|V43_EXECUTION_RECEIPT|EXPORTED|NEURAL|OUTSIDERS|V1 rebuilt|Exact V2|done in|"
                  r"merge stats|RANK2|engine lists|pubchem lists|errors \d+|ICE|GLACIER|budget|time guard|"
                  r"▶|✓|в–¶|вњ“", re.I)


def kernel_text(path: Path) -> list[tuple[float, str, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        events = json.loads(raw)
        return [(float(e.get("time", 0.0)), str(e.get("stream_name", "")), str(e.get("data", ""))) for e in events]
    except json.JSONDecodeError:
        return [(0.0, "text", line + "\n") for line in raw.splitlines()]


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        return {"unreadable": repr(exc)}


def main() -> None:
    out = Path(sys.argv[1])
    log = Path(sys.argv[2]) if len(sys.argv) > 2 else next(iter(sorted(out.glob("*.log"), key=lambda p: -p.stat().st_size)))
    ev = kernel_text(log)
    text = "".join(f"[{t:9.1f} {s[:3]}] {d}" if d.endswith("\n") else f"[{t:9.1f} {s[:3]}] {d}\n" for t, s, d in ev)
    (out / "kernel_log.txt").write_text(text)
    key_lines = [f"{t:9.1f} {d.strip()[:400]}" for t, s, d in ev if KEYS.search(d)]
    pipeline_log = out / "submission_pipeline.log"
    cells = {}
    pl_keys = []
    if pipeline_log.is_file():
        for line in pipeline_log.read_text(errors="replace").splitlines():
            m = re.match(r"^PIPELINE CELL (\d+) (START|DONE)", line)
            if m:
                cells.setdefault(int(m.group(1)), []).append(m.group(2))
            elif KEYS.search(line) and len(line) < 2000:
                pl_keys.append(line.strip()[:400])
    reports = {}
    for name in ("execution_receipt.json", "v43_execution_receipt.json", "merge_report.json", "v8_report.json",
                 "spectral_parallax_report.json", "provenance_tournament_report.json"):
        p = out / name
        if p.is_file():
            r = read_json(p)
            if name == "v43_execution_receipt.json" and isinstance(r, dict):
                r = {k: v for k, v in r.items() if k not in ("processed_ids",)}
            reports[name] = r
    summary = {
        "kernel_log": str(log), "events": len(ev), "last_event_seconds": max((t for t, _, _ in ev), default=None),
        "pipeline_cells": {str(k): v for k, v in sorted(cells.items())},
        "pipeline_cells_started_not_done": [k for k, v in sorted(cells.items()) if "DONE" not in v],
        "key_lines": key_lines, "pipeline_key_lines": pl_keys[:400], "reports": reports,
    }
    (out / "log_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\n".join(key_lines))
    print("pipeline cells:", len(cells), "not done:", summary["pipeline_cells_started_not_done"])
    for k, v in reports.items():
        print(k, json.dumps(v, default=str)[:1500])


if __name__ == "__main__":
    main()
