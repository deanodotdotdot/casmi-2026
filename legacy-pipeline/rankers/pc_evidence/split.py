"""pc-evidence: the quick screen's paired differences split at npeaks < 25 (results/public_compare/per_molecule.csv).

Reads the candidate read's evaluation/result.json (per-molecule reciprocal ranks of candidate and base) and reports,
per group, the paired mean difference on the few-peak molecules, on the rest, and few minus rest, with molecule
bootstrap intervals (2,000 resamples, seed 0, each part resampled independently: rankers.quickscreen.boot_mean).

  python -I rankers/pc_evidence/split.py --read build/quickscreen/pc_evidence --out results/pc/evidence/split.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.quickscreen import GROUPS, boot_mean  # noqa: E402

CUT = 25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    result = json.loads((a.read / "evaluation/result.json").read_text())
    pc = pd.read_csv(ROOT / "results/public_compare/per_molecule.csv", usecols=["molecule_id", "npeaks", "refs"])
    npeaks = dict(zip(pc.molecule_id.astype(str), pc.npeaks))
    refs = dict(zip(pc.molecule_id.astype(str), pc.refs.astype(str)))
    doc = {"what": "candidate - base paired reciprocal-rank differences split at npeaks < 25",
           "npeaks_source": "results/public_compare/per_molecule.csv", "read": str(a.read), "groups": {}}
    lines = ["| group | few-peak n | few-peak delta [95 %] | rest n | rest delta [95 %] | few - rest [95 %] |",
             "|---|---|---|---|---|---|"]
    for g in GROUPS:
        pm = pd.DataFrame(result["per_molecule"][g])
        mol = pm["molecule_id"].astype(str)
        known = mol.isin(npeaks.keys()).to_numpy()  # class1_refs reads 5 molecules outside the 609: left out here
        pm, mol = pm[known], mol[known]
        d = (pm["candidate_rr"] - pm["baseline_rr"]).to_numpy(np.float64)
        few = (mol.map(npeaks) < CUT).to_numpy()
        r0 = (mol.map(refs) == "0").to_numpy()
        entry = {"left_out_not_in_table": int((~known).sum())}
        for name, mask in (("few", few), ("rest", ~few), ("few_refs0", few & r0)):
            entry[name] = {"n": int(mask.sum()), "delta": round(float(d[mask].mean()), 4) if mask.any() else None,
                           "ci95": boot_mean([(d[mask], 1.0)]) if mask.any() else None,
                           "better": int((d[mask] > 0).sum()), "worse": int((d[mask] < 0).sum())}
        entry["few_minus_rest"] = {"delta": round(float(d[few].mean() - d[~few].mean()), 4),
                                   "ci95": boot_mean([(d[few], 1.0), (d[~few], -1.0)])}
        doc["groups"][g] = entry
        f, r, x = entry["few"], entry["rest"], entry["few_minus_rest"]
        lines.append(f"| {g} | {f['n']} | {f['delta']:+.4f} [{f['ci95'][0]:+.4f}, {f['ci95'][1]:+.4f}] | {r['n']} | "
                     f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | "
                     f"{x['delta']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] |")
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
