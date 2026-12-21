"""The CASMI 2022 read of the scope-500 candidates (results/benchmark/casmi2022/scope500_rule.md): A
(combined3_regroup_top500) and B (combined3_regroup_top500_poolstruct), whichever were adopted and served
(build/rankers/scope500/casmi/submissions/<variant>_served.csv), scored with the competition's scorer per group of
benchmark/casmi2022.py and paired against the two controls' recorded served reads over the same molecules: S1
(merge_rerank_combined3_regroup_top300) and S (merge_rerank_combined3_regroup_top300_poolstruct), each re-scored and
checked equal to its recorded per-molecule file before pairing. Writes results/benchmark/casmi2022/scope500_reads.{json,md}
and <variant>_served.per_molecule.csv for the new reads, and appends the read to reads.log.

  .venv/bin/python -I rankers/scope500/casmi_reads.py [--processes 8] [--render]
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import casmi2022 as CZ  # noqa: E402
from rankers.common import ROOT, git_commit  # noqa: E402

S1 = "merge_rerank_combined3_regroup_top300"
CONTROLS = {"S1": (S1, ROOT / "build" / "rankers" / "casmi2022" / "submissions" / f"{S1}_served.csv"),
            "S": (f"{S1}_poolstruct", ROOT / "build" / "rankers" / "poolprior" / "casmi" / "submissions" / f"{S1}_poolstruct_served.csv")}
CANDIDATES = {"A": "merge_rerank_combined3_regroup_top500", "B": "merge_rerank_combined3_regroup_top500_poolstruct"}
COUNTERPART = {"A": "S1", "B": "S"}  # the dev rule's pair
MINE = ROOT / "build" / "rankers" / "scope500" / "casmi" / "submissions"
FIRST = ("new", "new, would-be A", "new, would-be B")


def scored(path: Path, answers: pd.DataFrame, processes: int) -> tuple[dict, pd.DataFrame]:
    from benchmark.scorer import score
    from predict.submission import read_submission
    s, per = score(read_submission(path), answers, slices=(), processes=processes)
    per = per.merge(answers, on="molecule_id", how="left")
    return s, per


def main() -> None:
    from benchmark.scorer import bootstrap_ci, paired_difference, summary
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--render", action="store_true", help="rewrite scope500_reads.md from the saved JSON (no scoring, no log line)")
    a = ap.parse_args()
    if a.render:
        doc = json.loads((CZ.OUT / "scope500_reads.json").read_text())
        (CZ.OUT / "scope500_reads.md").write_text(markdown(doc))
        return
    t0 = time.time()
    answers = pd.read_parquet(CZ.ANSWERS)
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    groups = CZ.groups_of(answers)
    ordered = list(FIRST) + [g for g in groups if g not in FIRST]
    pers, controls = {}, {}
    for short, (variant, sub) in CONTROLS.items():  # the recorded reads, re-scored and checked
        rec = pd.read_csv(CZ.OUT / f"{variant}_served.per_molecule.csv", dtype={"molecule_id": str})
        _, per = scored(sub, answers, a.processes)
        m = per[["molecule_id", "rr"]].merge(rec[["molecule_id", "rr"]], on="molecule_id", suffixes=("", "_recorded"))
        if len(m) != len(rec) or not np.allclose(m["rr"], m["rr_recorded"]):
            raise SystemExit(f"{short}'s re-scored submission differs from its recorded per-molecule file")
        pers[short] = per
        controls[short] = {"variant": variant, "recorded_read": str((CZ.OUT / f"{variant}_served.per_molecule.csv").relative_to(ROOT)), "rescored_equal": True,
                           "submission_csv": str(sub.relative_to(ROOT)), "submission_md5": hashlib.md5(sub.read_bytes()).hexdigest()}
    reads, variants, timing = {}, {}, {}
    present = {}
    for short, variant in CANDIDATES.items():
        path = MINE / f"{variant}_served.csv"
        if not path.exists():
            continue
        present[short] = variant
        s, per = scored(path, answers, a.processes)
        per.to_csv(CZ.OUT / f"{variant}_served.per_molecule.csv", index=False)
        pers[short] = per
        rec = json.loads(path.with_suffix(".json").read_text())
        variants[short] = {"variant": variant, "model": rec["variant"]["rerank"]["model"], "submission": rec["variant"]["submission"][:80],
                           "scorers": rec["variant"]["rerank"]["extra"], "top": rec["variant"]["rerank"].get("top"), "keep": rec["variant"]["rerank"].get("keep"),
                           "submission_csv": str(path.relative_to(ROOT)), "submission_md5": hashlib.md5(path.read_bytes()).hexdigest()}
        timing[short] = {"total_s": rec["total_s"], "rerank": rec["stages_s"].get("rerank"), "n_molecules": rec["n_molecules"], "guesses_mean": rec["guesses_mean"]}
    if not present:
        raise SystemExit(f"no candidate submission under {MINE}: run the pipeline's casmi_<variant> stage first")
    for short in list(CONTROLS) + list(present):
        out = {}
        for name in ordered:
            ids = set(answers.loc[groups[name], "molecule_id"])
            sub = pers[short][pers[short]["molecule_id"].isin(ids)]
            if len(sub) == 0:
                continue
            g = summary(sub)
            g["mrr_ci95"] = list(bootstrap_ci(sub["rr"].to_numpy()))
            out[name] = g
        reads[short] = out
    paired = {}
    for short in present:
        paired[short] = {}
        for ctrl in CONTROLS:
            paired[short][ctrl] = {}
            for name in ordered:
                ids = set(answers.loc[groups[name], "molecule_id"])
                x, y = pers[short][pers[short]["molecule_id"].isin(ids)], pers[ctrl][pers[ctrl]["molecule_id"].isin(ids)]
                if len(x):
                    paired[short][ctrl][name] = paired_difference(x, y)
    doc = {"rule": "results/benchmark/casmi2022/scope500_rule.md", "condition": "served", "controls": controls, "candidates": variants, "counterpart": {s: COUNTERPART[s] for s in present},
           "timing": timing, "groups_first": list(FIRST), "reads": reads, "paired": paired, "answers": str(CZ.ANSWERS.relative_to(ROOT)),
           "git_commit": git_commit(), "seconds": round(time.time() - t0, 1), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (CZ.OUT / "scope500_reads.json").write_text(json.dumps(doc, indent=1) + "\n")
    (CZ.OUT / "scope500_reads.md").write_text(markdown(doc))
    with open(CZ.OUT / "reads.log", "a") as f:
        f.write(f"{doc['finished_utc']}\t{doc['git_commit']}\tthe read of scope500_rule.md: {', '.join(f'{s} ({v})' for s, v in present.items())} served on the 496 molecules of "
                f"build/rankers/casmi2022/queries.parquet through predict/run.py (rankers/scope500_pipeline.sh casmi_<variant>), paired against the recorded served reads of S1 and "
                f"poolstruct (re-scored and checked equal); one run per model\tresults/benchmark/casmi2022/scope500_reads.{{json,md}}, "
                f"{', '.join(v + '_served.per_molecule.csv' for v in present.values())}\n")
    print((CZ.OUT / "scope500_reads.md").read_text())


def markdown(doc: dict) -> str:
    names = {"S1": "S1 (300)", "S": "S: poolstruct (300)", "A": "A: top500", "B": "B: top500 + poolstruct"}
    cols = [c for c in ("S1", "S", "A", "B") if c in doc["reads"]]
    lines = ["# CASMI 2022: the scope-500 candidates against S1 and poolstruct (`rankers/scope500/casmi_reads.py`; the rule `scope500_rule.md`)", "",
             f"Code {doc['git_commit']}; condition `served`; MRR@25 [95 % bootstrap] / hit@1 / hit@25 / formula of the top guess. S1 and S are their recorded "
             f"reads (re-scored, equal). The first three groups are the rule's; hit@25 on new would-be B is the recall line.", "",
             "| group | n | " + " | ".join(names[c] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name in doc["reads"]["S1"]:
        cells = []
        for c in cols:
            g = doc["reads"][c].get(name)
            cells.append("" if g is None else f"{g['mrr']:.3f} [{g['mrr_ci95'][0]:.3f}, {g['mrr_ci95'][1]:.3f}] / {g['hit@1']:.3f} / {g['hit@25']:.3f} / {g['formula_top1']:.3f}")
        lines.append(f"| {name} | {doc['reads']['S1'][name]['n']} | " + " | ".join(cells) + " |")
    for ctrl in ("S1", "S"):
        pairs = [c for c in doc["paired"] if ctrl in doc["paired"][c]]
        if not pairs:
            continue
        lines += ["", f"Paired differences against {names[ctrl]} over the same molecules (difference [95 %], share of resamples above 0)"
                  + (" (the dev rule's pair for " + ", ".join(c for c in pairs if doc["counterpart"].get(c) == ctrl) + ")" if any(doc["counterpart"].get(c) == ctrl for c in pairs) else "") + ":", "",
                  "| group | n | " + " | ".join(f"{names[c]} - {names[ctrl]}" for c in pairs) + " |", "|---|---|" + "---|" * len(pairs)]
        for name in doc["reads"]["S1"]:
            cells = []
            for c in pairs:
                p = doc["paired"][c][ctrl].get(name)
                cells.append("" if p is None else f"{p['difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] {p['share_positive']:.3f}")
            n = doc["paired"][pairs[0]][ctrl].get(name, {}).get("n", "")
            lines.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "Timing (`build/rankers/scope500/casmi/submissions/<variant>_served.json`, 496 molecules, 8 processes): " +
              "; ".join(f"{names[c]} {t['total_s']} s (GLACIER {t['rerank'].get('extra_glacier_s')} s)" for c, t in doc["timing"].items()), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
