"""Assemble results/gap/public/run.json (gap-public) from the working files under build/gap_public/: the author's
notebook as pulled, the patch, the stripping record, the kernels as Kaggle registered them, the datasets attached,
the observed push and completion times, and what each run's log says about its stages. Parses JSON and text only.

  /home/dean/mass-spec/.venv/bin/python -I rankers/gap_public/build_record.py RUNS.json OUT.json
RUNS.json: {"smoke": {"out": dir, "kernel": slug, "version": n, "pushed": iso, "complete_observed": iso,
                      "running_last_seen": iso, "status": str}, "full": {...}, "retries": [...]}.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "build" / "gap_public"
STAGE = re.compile(r"^(?:▶|в–¶) (.+)$")
DONE = re.compile(r"^\s+(?:✓|вњ“)\s+([\d.]+) min\s+(.+?)\s+([\d,]+) s$")
FLAG = re.compile(r"skipp|restor|fail|Traceback|disabled|rejected|refus|time_budget_exceeded\": true|timed_out\": [1-9]|"
                  r"off after an error|check failed|not found|NOT RUN|budget", re.I)
BENIGN = re.compile(r"Tautomer enumeration stopped|NbConvertApp|Debugger warning|frozen modules|PYDEVD|SyntaxWarning|"
                    r"\"timed_out\": 0|\"failed\": 0|skipped_library|skipped_group|skipped_frozen|skipped_short")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def log_events(path: Path) -> list[tuple[float, str]]:
    ev = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    out = []
    for e in ev:
        for line in str(e.get("data", "")).splitlines():
            out.append((float(e.get("time", 0.0)), line))
    return out


def run_summary(d: dict) -> dict:
    out = W / d["out"]
    log = out / f"{d['kernel'].split('/')[-1]}.log"
    ev = log_events(log)
    stages, cells, flags = [], [], []
    for t, line in ev:
        s = line.strip()
        m = STAGE.match(s)
        if m:
            stages.append({"stage": m.group(1).replace("В·", "·"), "started_s": round(t, 1)})
        m = DONE.match(line)
        if m:
            cells.append({"pipeline_step": m.group(2).replace("В·", "·"), "at_min": float(m.group(1)),
                          "seconds": int(m.group(3).replace(",", ""))})
        if s.startswith("done in") and stages:
            stages[-1]["done_at_s"] = round(t, 1)
            stages[-1]["took"] = s[len("done in "):]
        if FLAG.search(s) and not BENIGN.search(s):
            flags.append({"t_s": round(t, 1), "line": s[:600]})
    key = [s.strip()[:1200] for _, s in ev if re.match(r"\s*(REPLAY COMP|OURS|ENSEMBLE|SUBMISSION READY|EXPERIMENT:|V8 |LOTUS|"
                                                         r"Documentation Prior|InChIKey14|Final layer|V1 rebuilt|Exact V2|OUTSIDERS|"
                                                         r"NEURAL|PARALLAX|engine lists|pubchem lists|merge stats|errors \d+)", s)]
    pl = out / "submission_pipeline.log"
    pl_lines = pl.read_text(errors="replace").splitlines() if pl.is_file() else []
    pl_key = [s[:1500] for s in pl_lines if re.match(r"(E004_PREFLIGHT|RERUN |V43_EXECUTION_RECEIPT|EXPORTED|ICE meta|GL meta|"
                                                      r"ICE rerank|GL rerank|N1_CHALLENGER|ICE input|v29 GLACIER|merge stats)", s)]
    pl_flags = [s[:600] for s in pl_lines if FLAG.search(s) and not BENIGN.search(s)]
    cells_seen = {}
    for s in pl_lines:
        m = re.match(r"^PIPELINE CELL (\d+) (START|DONE)", s)
        if m:
            cells_seen.setdefault(m.group(1), []).append(m.group(2))
    reports = {}
    for name in ("execution_receipt.json", "merge_report.json", "v8_report.json", "spectral_parallax_report.json",
                 "frozen_run_info.json", "run_manifest.json", "neural_candidate_features.parquet.errors.json",
                 "outsider_neural_features.parquet.errors.json"):
        p = out / name
        if p.is_file():
            reports[name] = json.loads(p.read_text())
    v43 = out / "v43_execution_receipt.json"
    if v43.is_file():
        r = json.loads(v43.read_text())
        reports["v43_execution_receipt.json"] = {k: r.get(k) for k in (
            "version", "method", "source_notebook_sha256", "output_rows", "input_molecules", "processed_molecules",
            "scoring_rerun", "placeholder_rows", "main_errors", "main_lists", "engine2_lists", "pubchem_lists",
            "engine2_nonempty", "pubchem_nonempty", "merge", "train", "test", "processed_test", "submission",
            "elapsed_seconds", "notebook_elapsed_seconds", "mounted_datasets")}
        reports["v43_execution_receipt.json"]["stage_status"] = {k: {x: v.get(x) for x in ("status", "n_mols", "n_mols_scored", "n_cands", "n_scored", "seconds")}
                                                                 for k, v in (r.get("stages") or {}).items() if isinstance(v, dict)}
    sub = out / "submission.csv"
    rows = sub.read_text().splitlines()[1:] if sub.is_file() else []
    lists = [r.split(",", 1)[1].split(";") for r in rows]
    placeholder = sum(1 for l in lists if set(l) <= {"CCO"} or all(re.fullmatch(r"C+O", s) for s in l))
    session = max(t for t, _ in ev)
    er, v43r = reports.get("execution_receipt.json", {}), reports.get("v43_execution_receipt.json", {})
    timing = {"start_utc": d["pushed"], "start_note": "kernel pushed (a push starts the run; the session log begins at 0 s)",
              "end_utc": d.get("complete_observed"), "end_note": "first status poll that answered COMPLETE; the poll "
              f"before it ({d.get('running_last_seen')}) answered RUNNING",
              "session_seconds": round(session, 1), "session_hms": f"{int(session // 3600)}:{int(session % 3600 // 60):02d}:{int(session % 60):02d}"}
    full_path = {"is_full_run": er.get("is_full_run"), "processed_molecules": er.get("processed_molecules"),
                 "scoring_rerun_path": v43r.get("scoring_rerun"), "placeholder_rows": v43r.get("placeholder_rows"),
                 "input_molecules": v43r.get("input_molecules"), "main_errors": v43r.get("main_errors"),
                 "submission_rows": len(rows), "submission_rows_that_are_dummy_lists": placeholder,
                 "pipeline_cells_not_done": [k for k, v in cells_seen.items() if "DONE" not in v],
                 "rerun_line": next((s for s in pl_key if s.startswith("RERUN ")), None)}
    return {
        "timing": timing, "full_path_evidence": full_path,
        "kernel": d["kernel"], "version": d["version"], "status": d.get("status"), "pushed_utc": d["pushed"],
        "running_last_seen_utc": d.get("running_last_seen"), "complete_observed_utc": d.get("complete_observed"),
        "session_seconds_last_log_event": round(max(t for t, _ in ev), 1), "kernel_log": log.name,
        "kernel_log_sha256": sha(log), "submission_sha256": sha(sub) if sub.is_file() else None,
        "submission_rows": len(rows), "submission_placeholder_rows": placeholder,
        "submission_list_lengths": {"min": min(map(len, lists)) if lists else None, "max": max(map(len, lists)) if lists else None},
        "stages": stages, "pipeline_steps": cells, "pipeline_cells_started": len(cells_seen),
        "pipeline_cells_not_done": [k for k, v in cells_seen.items() if "DONE" not in v],
        "key_lines": key, "pipeline_key_lines": pl_key, "flags_kernel_log": flags, "flags_pipeline_log": pl_flags[:200],
        "reports": reports,
    }


def main() -> None:
    runs = json.loads(Path(sys.argv[1]).read_text())
    author_meta = json.loads((W / "pull_rr/kernel-metadata.json").read_text())
    nb = next((W / "pull_rr").glob("*.ipynb"))
    patch = json.loads((W / "kernel_src/patch.json").read_text())
    strip = json.loads((W / "inputs/strip.json").read_text())
    doc = {
        "what": "gap-public: Roman Rozen's public notebook run privately on Kaggle on our 609 GLACIER-clean would-be A and B dev "
                "molecules, class-2 condition (their structures stripped from train.parquet)",
        "notebook": {"kernel": author_meta["id"], "id_no": author_meta["id_no"], "title": author_meta["title"],
                     "pulled_utc": (W / "pull_rr/pull_time.txt").read_text().strip(), "pull": "kaggle kernels pull -m",
                     "file": nb.name, "bytes": nb.stat().st_size, "sha256": sha(nb), "metadata": author_meta,
                     "version_note": "the CLI's pull gives the author's current version without a version number; it is "
                                     "identified by the file's sha256 (the same bytes the manager pulled at 15:33 UTC)"},
        "why_this_notebook": runs.get("why_this_notebook"),
        "patch": {"frozen_sha256": patch["frozen_sha256"], "frozen_bytes": patch["frozen_bytes"],
                  "cells_changed": patch["cells_changed"], "patched_notebook_sha256": patch["patched_notebook"]["sha256"],
                  "outer_diff": patch["outer_diff"], "frozen_diff": patch["frozen_diff"]},
        "kernels": {k: json.loads((W / f"check_{k}/kernel-metadata.json").read_text()) for k in ("smoke", "full")
                    if (W / f"check_{k}/kernel-metadata.json").is_file()},
        "datasets": {"public": json.loads((W / "public_datasets.json").read_text()),
                     "ours": runs.get("our_datasets"),
                     "public_note": "attached without a version, i.e. each one's current version; every one was last "
                                    "updated before the author's last commit run (2026-11-05), so these are the versions "
                                    "that run could attach"},
        "inputs": {k: v for k, v in strip.items() if k != "sets"} | {
            "sets": {k: {x: y for x, y in v.items()} for k, v in strip["sets"].items()}},
        "runs": {k: run_summary(v) for k, v in runs.items() if k in ("smoke", "full") and (W / v["out"]).is_dir()},
        "retries": runs.get("retries", []),
    }
    Path(sys.argv[2]).write_text(json.dumps(doc, indent=1, default=str))
    for k, r in doc["runs"].items():
        print(k, r["status"], r["session_seconds_last_log_event"], "rows", r["submission_rows"], "placeholder", r["submission_placeholder_rows"])
        for s in r["stages"]:
            print("  ", s)
        print("  flags:", json.dumps(r["flags_kernel_log"], indent=0)[:3000])
        print("  pipeline flags:", json.dumps(r["flags_pipeline_log"][:40], indent=0)[:3000])


if __name__ == "__main__":
    main()
