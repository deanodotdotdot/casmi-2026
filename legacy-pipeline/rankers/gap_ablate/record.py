"""gap-ablate: collect the finished ablation screens into results/gap/ablate/ (run once, after run.py).

For every finished family (build/quickscreen/ablate_<family>/screen.json) it copies fit.json, screen.json and screen.md
into results/gap/ablate/<family>/, copies the manager's random-column control at the same rounds
(MASS_SPEC_INPUT_ROOT/build/quickscreen/null_random_r720) beside them, and writes record.json and table.md: the
ablated-minus-base differences on the five groups, the refs-0 subsets, the expected board delta at p2B 0.2 and the
test-like board delta, all taken from the screens. One reading is added here from the screens' per-molecule reciprocal
ranks (evaluation/result.json): the same paired differences over the molecules WITH other reference spectra
(`refs != "0"`), bootstrapped as the screen does its refs-0 subsets (quickscreen.boot_mean: 2,000 resamples over
molecules, seed 0), so the two kinds of molecule can be set side by side. Only `molecule_id` and `refs` are read from
the answers table, as the screen itself does.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/gap_ablate/record.py --started 2026-11-06T15:07:52Z
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers import quickscreen as Q  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
SCREENS = ROOT / "build/quickscreen"
CONTROL = INPUT / "build/quickscreen/null_random_r720"
BASE = INPUT / "build/quickscreen/base"
ORDER = ("documentation", "tier", "ranker", "mass_window", "fragments", "glacier", "analogue", "poolstruct")
ALWAYS = ("order_score", "s4_rank", "lib_best_cosine", "lib_mean_cosine", "lib_matching_share", "lib_n_rows",
          "lib_rank", "lib_above_cutoff", "n_spectra", "positive_share")
CLASS2 = ("class2_A", "class2_B", "regrouped_kept", "regrouped_resampled")
TABLE = [("groups", "class1_refs", "class 1, refs >= 1"), ("groups", "class2_A", "class 2 would-be A"),
         ("groups", "class2_B", "class 2 would-be B"), ("groups", "regrouped_kept", "regrouped kept"),
         ("groups", "regrouped_resampled", "regrouped resampled"), ("refs0", "class2_A_refs0", "A, refs 0"),
         ("refs0", "regrouped_kept_refs0", "regrouped kept, refs 0"),
         ("refs0", "regrouped_resampled_refs0", "regrouped resampled, refs 0")]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(src: Path, results: Path, name: str) -> dict:
    dst = results / name
    if dst.exists():
        raise SystemExit(f"{dst} exists: completed evidence is never overwritten")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return {"file": name, "from": str(src), "sha256": sha256(dst)}


def reading(d: np.ndarray, base_rr: np.ndarray) -> dict:
    return {"n": int(len(d)), "base_mrr": round(float(base_rr.mean()), 4), "delta": round(float(d.mean()), 4),
            "ci95": Q.boot_mean([(d, 1.0)]), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}


def row(screen_dir: Path, refs: dict) -> dict:
    """One arm's readings: the screen's own numbers, plus the with-references split from its per-molecule file."""
    screen = json.loads((screen_dir / "screen.json").read_text())
    per = json.loads((screen_dir / "evaluation/result.json").read_text())["per_molecule"]
    out = {"groups": screen["groups"], "refs0": {k: v for k, v in screen["test_like"].items() if k != "board"},
           "with_refs": {}, "expected_board_p2b_0.2": screen["expected_board"]["mean"]["0.2"],
           "expected_board": screen["expected_board"],
           "test_like_board": {k: screen["test_like"]["board"][k] for k in ("delta", "ci95")}}
    d, zero, mols = {}, {}, {}
    for g in Q.GROUPS:
        pm = pd.DataFrame(per[g])
        mols[g] = pm["molecule_id"].astype(str).to_numpy()
        d[g] = (pm["candidate_rr"] - pm["baseline_rr"]).to_numpy(np.float64)
        zero[g] = np.array([refs.get(m) == "0" for m in mols[g]])
        if g == "class1_refs":
            if zero[g].any():
                raise SystemExit("class1_refs holds a molecule without references")
            continue
        again = reading(d[g][zero[g]], pm["baseline_rr"].to_numpy()[zero[g]])
        mine = screen["test_like"][g + "_refs0"]
        if (again["n"], again["delta"], again["ci95"]) != (mine["n"], mine["delta"], mine["ci95"]):
            raise SystemExit(f"{screen_dir.name} {g}: the refs-0 reading is not reproduced from the per-molecule file")
        out["with_refs"][g + "_refs1"] = reading(d[g][~zero[g]], pm["baseline_rr"].to_numpy()[~zero[g]])
    if not np.array_equal(mols["regrouped_kept"], mols["regrouped_resampled"]):
        raise SystemExit("the two regrouped tables list different molecules")
    both = (d["regrouped_kept"] + d["regrouped_resampled"]) / 2.0
    z = zero["regrouped_kept"]
    out["regrouped_mean"] = {"refs0": {"n": int(z.sum()), "delta": round(float(both[z].mean()), 4), "ci95": Q.boot_mean([(both[z], 1.0)])},
                             "refs1": {"n": int((~z).sum()), "delta": round(float(both[~z].mean()), 4), "ci95": Q.boot_mean([(both[~z], 1.0)])}}
    a1 = d["class2_A"][~zero["class2_A"]]
    out["with_refs_board"] = {
        "definition": f"{Q.P1} x class1_refs + {Q.P2A} x class2_A (refs >= 1) + {Q.P2B} x mean of the two regrouped tables (refs >= 1)",
        "delta": round(Q.P1 * float(d["class1_refs"].mean()) + Q.P2A * float(a1.mean()) + Q.P2B * float(both[~z].mean()), 4),
        "ci95": Q.boot_mean([(d["class1_refs"], Q.P1), (a1, Q.P2A), (both[~z], Q.P2B)])}
    return out


def cell(r: dict) -> str:
    text = f"{r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
    return f"**{text}**" if r["ci95"][0] > 0 or r["ci95"][1] < 0 else text


def tables(doc: dict) -> str:
    rows = [(name, f"{name} ({r['n_columns']})", r) for name, r in doc["families"].items()]
    rows.append(("control", "random column added (control)", doc["null_control"]))
    first = next(iter(doc["families"].values()))
    head = ["arm (columns dropped)"] + [f"{label} (n {first[part][g]['n']})" for part, g, label in TABLE] + ["expected board, p2B 0.2", "test-like board"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, label, r in rows:
        lines.append("| " + " | ".join([label] + [cell(r[part][g]) for part, g, _ in TABLE] + [cell(r["expected_board_p2b_0.2"]), cell(r["test_like_board"])]) + " |")
    w = first["with_refs"]
    head = ["arm", f"A, refs 0 (n {first['refs0']['class2_A_refs0']['n']})", f"A, refs >= 1 (n {w['class2_A_refs1']['n']})",
            f"B, refs 0 (n {first['refs0']['class2_B_refs0']['n']})", f"B, refs >= 1 (n {w['class2_B_refs1']['n']})",
            f"regrouped (mean of the two tables), refs 0 (n {first['regrouped_mean']['refs0']['n']})",
            f"regrouped, refs >= 1 (n {first['regrouped_mean']['refs1']['n']})", "test-like board", "with-references board"]
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, label, r in rows:
        lines.append("| " + " | ".join([label, cell(r["refs0"]["class2_A_refs0"]), cell(r["with_refs"]["class2_A_refs1"]),
                                        cell(r["refs0"]["class2_B_refs0"]), cell(r["with_refs"]["class2_B_refs1"]),
                                        cell(r["regrouped_mean"]["refs0"]), cell(r["regrouped_mean"]["refs1"]),
                                        cell(r["test_like_board"]), cell(r["with_refs_board"])]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--started", required=True, help="the experiment's start (UTC, ISO)")
    ap.add_argument("--results", default=str(ROOT / "results/gap/ablate"), help="where the record goes")
    a = ap.parse_args()
    results = Path(a.results).resolve()
    if (results / "record.json").exists():
        raise SystemExit(f"{results / 'record.json'} exists: completed evidence is never overwritten")
    refs = pd.read_parquet(INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    base_fit = json.loads((BASE / "fit.json").read_text())
    done = [n for n in ORDER if (SCREENS / f"ablate_{n}/screen.json").exists()]
    if not done:
        raise SystemExit("no finished family")
    files, families = [], {}
    for name in done:
        src = SCREENS / f"ablate_{name}"
        files += [copy(src / n, results, f"{name}/{n}") for n in ("fit.json", "screen.json", "screen.md")]
        fit = json.loads((src / "fit.json").read_text())
        if fit["rounds"] != base_fit["rounds"] or fit["threads"] != base_fit["threads"] or fit["new_columns"]:
            raise SystemExit(f"{name}: not fitted at the base arm's rounds and threads")
        if set(fit["features"]) | set(fit["dropped"]) != set(base_fit["features"]) or not set(ALWAYS) <= set(fit["features"]):
            raise SystemExit(f"{name}: the arm's columns are not the base arm's minus the family")
        families[name] = {"columns": [f for f in base_fit["features"] if f in set(fit["dropped"])], "n_columns": len(fit["dropped"]),
                          "features_left": len(fit["features"]), "rounds": fit["rounds"], "threads": fit["threads"],
                          "base_gain_share_listed": round(sum(base_fit["gain_share"].get(c, 0.0) for c in fit["dropped"]), 5),
                          "fit_seconds": fit["seconds"], **row(src, refs)}
    files += [copy(CONTROL / n, results, f"null_random_r720/{n}") for n in ("fit.json", "screen.json", "screen.md")]
    control_fit = json.loads((CONTROL / "fit.json").read_text())
    control = {"what": "the manager's control: one random column ADDED to the base arm's 92, fitted at the same 720 rounds and 8 threads",
               "n_columns": 0, "rounds": control_fit["rounds"], "threads": control_fit["threads"], **row(CONTROL, refs)}
    any_row = next(iter(families.values()))
    doc = {
        "what": "gap-ablate: single-family ablations of the champion's 92 re-ranker columns, quick screen against the shared base",
        "question": "For each family of the champion's columns, what do the dev groups, and the refs-0 subsets in particular, "
                    "lose or gain when the trees are refitted without it?",
        "started_utc": a.started, "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_revision": "0da49d6",
        "design": {"arm": "rankers/quickscreen.py fit --drop <family's columns> (no blocks), then read; one family per arm, run one after another",
                   "difference": "ablated arm minus base arm, paired over molecules; a negative value means the trees lose without the family",
                   "rounds": base_fit["rounds"], "threads": base_fit["threads"],
                   "base": {"path": str(BASE), "fit_sha256": sha256(BASE / "fit.json"), "model_sha256": sha256(BASE / "model.json")},
                   "bootstrap": {"resamples": Q.BOOT, "seed": Q.SEED, "unit": "molecule"},
                   "always_kept": list(ALWAYS),
                   "base_gain_share_listed": "the family's share of the base arm's total gain, summed over those of its columns among the "
                                             "25 highest-gain columns that the base arm's fit.json lists (a lower bound)"},
        "families_finished": done, "families_not_run": [n for n in ORDER if n not in done],
        "base_mrr": {**{g: {"n": r["n"], "mrr": r["base_mrr"]} for part in ("groups", "refs0", "with_refs") for g, r in any_row[part].items()}},
        "families": families, "null_control": control, "files": files,
        "added_reading": "with_refs, regrouped_mean and with_refs_board are computed here from each screen's evaluation/result.json "
                         "(per-molecule reciprocal ranks) with the screen's own bootstrap; the refs-0 readings recomputed the same "
                         "way equal the screen's (checked for every arm)",
        "decisions": [
            "The table's three refs-0 class-2 subsets are the ones the test-like board is built from (would-be A, regrouped kept, "
            "regrouped resampled); the would-be-B refs-0 reading is in the second table and in refs0.",
            "The expected board delta is the screen's headline (regrouped term: the mean of the two tables) at p2B 0.2.",
            "No combined ablation and no second pass, as the brief fixes; nothing here is tuned on the dev readings.",
        ],
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / "table.md").write_text(tables(doc))
    (results / "record.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(tables(doc))
    print(f"{len(done)} of {len(ORDER)} families recorded -> {results / 'record.json'}")


if __name__ == "__main__":
    main()
