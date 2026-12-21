"""The quick screen's paired differences by the molecule's number of query spectra and by [M+Na]+ (pc-votes).

Reads a screen's evaluation/result.json (per-molecule reciprocal ranks of candidate and base) and splits every group by
n_spec (1, 2-3, 4+; the tier-1 query file's spectra per molecule, checked against results/public_compare/per_molecule.csv
where that table has the molecule) and by whether one of the molecule's spectra is [M+Na]+. Per cell: n, the paired
difference, its 95 % interval (molecules resampled, 2,000, seed 0: rankers.quickscreen.boot_mean), better / worse; and
per split the board delta 0.19 x class1_refs + 0.28 x class2_A + 0.16 x the mean of the two regrouped tables.

  python -I rankers/pc_votes/subgroups.py --screen build/quickscreen/votes --out results/pc/votes/subgroups.json \
      [--control /home/dean/mass-spec/build/quickscreen/null_random_r720]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.quickscreen import GROUPS, boot_mean  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
QUERIES = INPUT / "build/benchmark/tier1_queries.parquet"
COMPARE = ROOT / "results/public_compare/per_molecule.csv"
W = {"class1_refs": 0.19, "class2_A": 0.28, "regrouped": 0.16}


def molecule_facts() -> tuple[pd.DataFrame, dict]:
    q = pd.read_parquet(QUERIES, columns=["molecule_id", "adduct"])
    q["molecule_id"] = q["molecule_id"].astype(str)
    f = q.groupby("molecule_id").agg(n_spec=("adduct", "size"), na=("adduct", lambda a: bool((a.astype(str) == "[M+Na]+").any())))
    c = pd.read_csv(COMPARE, usecols=["molecule_id", "n_spec", "adducts"]).set_index("molecule_id")
    both = f.index.intersection(c.index)
    check = {"compare_molecules": int(len(c)), "in_both": int(len(both)),
             "n_spec_equal": int((f.loc[both, "n_spec"].to_numpy() == c.loc[both, "n_spec"].to_numpy()).sum()),
             "na_equal": int((f.loc[both, "na"].to_numpy() == c.loc[both, "adducts"].astype(str).str.contains(r"\[M\+Na\]\+", regex=True).to_numpy()).sum())}
    f["bin"] = np.where(f["n_spec"] == 1, "1", np.where(f["n_spec"] <= 3, "2-3", "4+"))
    return f, check


def split(result: dict, facts: pd.DataFrame) -> dict:
    d = {}
    for g in GROUPS:
        pm = pd.DataFrame(result["per_molecule"][g])
        pm["molecule_id"] = pm["molecule_id"].astype(str)
        pm["d"] = pm["candidate_rr"] - pm["baseline_rr"]
        d[g] = pm.join(facts, on="molecule_id")
        assert d[g]["n_spec"].notna().all(), g
    out = {}
    cells = [("n_spec", b) for b in ("1", "2-3", "4+")] + [("na", True), ("na", False)]
    for col, val in cells:
        name = f"n_spec {val}" if col == "n_spec" else ("with [M+Na]+" if val else "without [M+Na]+")
        key = "bin" if col == "n_spec" else "na"
        cell = {}
        sub = {g: d[g][d[g][key] == val] for g in GROUPS}
        for g in GROUPS:
            x = sub[g]["d"].to_numpy(np.float64)
            cell[g] = {"n": int(len(x)), "delta": round(float(x.mean()), 4) if len(x) else None, "ci95": boot_mean([(x, 1.0)]) if len(x) else None,
                       "better": int((x > 0).sum()), "worse": int((x < 0).sum())}
        rk, rr = sub["regrouped_kept"].set_index("molecule_id")["d"], sub["regrouped_resampled"].set_index("molecule_id")["d"]
        reg = ((rk + rr.reindex(rk.index)) / 2.0).to_numpy(np.float64)
        parts = [(sub["class1_refs"]["d"].to_numpy(np.float64), W["class1_refs"]), (sub["class2_A"]["d"].to_numpy(np.float64), W["class2_A"]), (reg, W["regrouped"])]
        parts = [p for p in parts if len(p[0])]
        cell["board"] = {"definition": "0.19 x class1_refs + 0.28 x class2_A + 0.16 x mean of the two regrouped tables, within the split",
                         "delta": round(float(sum(w * x.mean() for x, w in parts)), 4), "ci95": boot_mean(parts)}
        out[name] = cell
    return out


def table(doc: dict, label: str) -> list[str]:
    lines = [f"### {label}", "", "| split | " + " | ".join(GROUPS) + " | board (0.16) |", "|---|" + "---|" * (len(GROUPS) + 1)]
    for name, cell in doc.items():
        row = [f"{cell[g]['delta']:+.4f} [{cell[g]['ci95'][0]:+.4f}, {cell[g]['ci95'][1]:+.4f}] n {cell[g]['n']}" if cell[g]["n"] else "-" for g in GROUPS]
        b = cell["board"]
        lines.append(f"| {name} | " + " | ".join(row) + f" | {b['delta']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
    return lines + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen", required=True)
    ap.add_argument("--control")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    facts, check = molecule_facts()
    doc = {"what": "rankers/pc_votes/subgroups.py: paired candidate - base by n_spec and [M+Na]+", "facts_check": check,
           "screen": a.screen, "candidate": split(json.loads((Path(a.screen) / "evaluation/result.json").read_text()), facts)}
    lines = table(doc["candidate"], f"candidate ({a.screen})")
    if a.control and (Path(a.control) / "evaluation/result.json").exists():
        doc["control"] = a.control
        doc["control_split"] = split(json.loads((Path(a.control) / "evaluation/result.json").read_text()), facts)
        lines += table(doc["control_split"], f"random-column control ({a.control})")
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    Path(a.out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps(check))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
