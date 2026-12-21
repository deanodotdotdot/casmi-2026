"""pc-formula's own evidence beside the quick screen (the public-comparison round, 7 November 2026).

1. The screen's per-molecule rr differences (candidate - base) split by whether P's leader has the answer's composition
   (results/public_compare/per_molecule.csv, `our_first_same_comp`: False, True, missing), per group, with a bootstrap
   over molecules (2,000 resamples, seed 0) and better / worse counts.
2. The formula decision directly: per list, whether the arm's first guess (labtools.evaluate.score_frame's serving
   order, rank 1) has the answer's composition, base against candidate, over the lists whose answer is in the table.
   The answer's composition is read through `is_answer` (scoring only).

  python -I rankers/pc_formula/analyze.py --screen build/quickscreen/pc_formula --out results/pc/formula/analysis.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
GROUPS = {"class1_refs": ("ordinary", "class1"), "class2_A": ("ordinary", "class2"), "class2_B": ("ordinary", "class2"),
          "regrouped_kept": ("kept", "class2"), "regrouped_resampled": ("resampled", "class2")}


def boot(d: np.ndarray) -> list[float]:
    if len(d) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), size=(2000, len(d)))].mean(axis=1)
    return [round(float(x), 4) for x in np.percentile(m, [2.5, 97.5])]


def summary(d: np.ndarray) -> dict:
    return {"n": int(len(d)), "delta": round(float(d.mean()), 4) if len(d) else None, "ci95": boot(d),
            "better": int((d > 0).sum()), "worse": int((d < 0).sum())}


def main() -> None:
    from labtools.evaluate import Inputs, metric_keys, model_details, score_frame
    from rankers.quickscreen import spec
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", required=True)
    ap.add_argument("--base", default=str(INPUT / "build/quickscreen/base"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    screen, base = Path(a.screen).resolve(), Path(a.base).resolve()
    result = json.loads((screen / "evaluation/result.json").read_text())
    pc = pd.read_csv(ROOT / "results/public_compare/per_molecule.csv").set_index("molecule_id")
    flag = pc["our_first_same_comp"].map({True: "p_leader_same_comp", False: "p_leader_other_comp"}).fillna("p_leader_unknown")
    doc = {"what": "rankers/pc_formula/analyze.py", "screen": str(screen), "base": str(base), "split": {}, "leader_formula": {}}
    for g in GROUPS:
        pm = pd.DataFrame(result["per_molecule"][g])
        d = (pm["candidate_rr"] - pm["baseline_rr"]).to_numpy(float)
        f = pm["molecule_id"].map(flag).fillna("not_in_compare").to_numpy()
        doc["split"][g] = {k: summary(d[f == k]) for k in sorted(set(f))}

    # 2. the formula decision: the composition of each arm's first guess
    suite = json.loads((ROOT / "suites/dev-v2-top300.json").read_text())
    inputs = Inputs(INPUT)
    keys = metric_keys(suite, inputs)
    keep = set(result["selection"]["molecule_ids"])
    specs = {"candidate": spec(screen.name, screen / "model.json", {v: screen / "tables" / f"{v}.parquet" for v in ("ordinary", "kept", "resampled")}),
             "base": spec("quickscreen-base", base / "model.json", {v: base / "tables" / f"{v}.parquet" for v in ("ordinary", "kept", "resampled")})}
    details = {k: model_details(s, inputs) for k, s in specs.items()}
    leaders = {}
    for variant in ("ordinary", "kept", "resampled"):
        df = pd.read_parquet(inputs.path(suite["tables"][variant]))
        df["molecule_id"] = df["molecule_id"].astype(str)
        df["_metric_key"] = df["candidate_key"].map(keys)
        df = df[df["molecule_id"].isin(keep) & df["condition"].isin(["class1", "class2"])].copy().reset_index(drop=True)
        ans = df[df["is_answer"]].drop_duplicates(["condition", "molecule_id"]).set_index(["condition", "molecule_id"])["composition"]
        out = {}
        for arm, s in specs.items():
            r = score_frame(df, s, variant, inputs, suite["scope"], details[arm])
            first = df.loc[r == 1, ["condition", "molecule_id", "composition"]].drop_duplicates(["condition", "molecule_id"])
            out[arm] = first.set_index(["condition", "molecule_id"])["composition"]
        leaders[variant] = (ans, out)
    for g, (variant, cond) in GROUPS.items():
        ans, out = leaders[variant]
        mols = [m for m in pd.DataFrame(result["per_molecule"][g])["molecule_id"] if (cond, m) in ans.index]
        idx = pd.MultiIndex.from_tuples([(cond, m) for m in mols])
        right = {arm: (out[arm].reindex(idx).to_numpy() == ans.reindex(idx).to_numpy()).astype(float) for arm in out}
        d = right["candidate"] - right["base"]
        doc["leader_formula"][g] = {"n_answer_in_table": len(mols), "base_right_formula": int(right["base"].sum()),
                                    "candidate_right_formula": int(right["candidate"].sum()),
                                    "paired_share_delta": round(float(d.mean()), 4), "ci95": boot(d),
                                    "gained": int((d > 0).sum()), "lost": int((d < 0).sum())}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
