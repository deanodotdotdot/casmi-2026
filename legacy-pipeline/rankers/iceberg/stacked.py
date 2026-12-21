"""Rule 3's read (results/rankers/iceberg/README.md): an exported model with ICEBERG's columns against S1's exported model,
both on the `_top300` tables, paired by molecule over the GLACIER-clean dev molecules, through rankers/scope.py's
`compare` (the realistic readings of rankers/realistic.py and the expected board delta with the regrouped term the mean of
the kept and resampled tables), its own rule not applied; Rule 3 is applied here. Pairs for information (not the rule) are
read the same way and written beside it.

  .venv/bin/python -I rankers/iceberg/stacked.py --pair combined3_regroup_top300_iceberg combined3_regroup_top300 --rule \
      [--pair <a> <b> ...] [--model LABEL=PATH ...] --name stacked

The unregistered export of the stacked run lives in build/rankers/iceberg/models/ (EXPORTS), not predict/, so that it does
not ship in code.zip; its label is read from there unless --model names another file. Other labels are read from
predict/rerank_model_<label>.json, as rankers/scope.py compare reads them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, dump, log  # noqa: E402

OUT = RESULTS / "iceberg"
EXPORTS = {"combined3_regroup_top300_iceberg": BUILD / "iceberg" / "models" / "rerank_model_combined3_regroup_top300_iceberg.json"}  # unregistered
P2B, LOSS = "0.2", -0.03


def rule3(pair: dict, name: str) -> dict:
    import rankers.realistic as RL
    p = pair["realistic"]["paired"][name]
    b = pair["boards"]["mean of kept and resampled"][P2B]
    wa, c1 = p[RL.CLASS2A]["difference"], p[RL.CLASS1]["difference"]
    out = {"board at p2B 0.2 > 0 with its interval above 0": {"delta": b["delta"], "ci95": b["ci95"], "holds": b["delta"] > 0 and b["ci95"][0] > 0},
           "would-be A class 2 >= -0.03": {"difference": wa, "holds": wa >= LOSS},
           "class 1 (refs >= 1) >= -0.03": {"difference": c1, "holds": c1 >= LOSS}}
    out["adopted"] = all(v["holds"] for v in out.values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A", "B"), help="exported model labels (both read at TOP 300)")
    ap.add_argument("--rule", action="store_true", help="apply Rule 3 to the first pair")
    ap.add_argument("--keep-ids", default=str(BUILD / "regroup" / "dev_glacier_clean.txt"))
    ap.add_argument("--name", default="stacked")
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=PATH", help="read LABEL's model from PATH (rankers/scope.py compare --model)")
    a = ap.parse_args()
    from rankers import scope as SC
    for label, path in EXPORTS.items():
        SC.MODEL_FILES[label] = path.resolve()
    for spec in a.model:
        label, path = spec.split("=", 1)
        SC.MODEL_FILES[label] = Path(path).resolve()
    doc = SC.compare([(x, 300, y, 300) for x, y in a.pair], a.keep_ids, rules=False)
    doc["command"] = " ".join(["rankers/iceberg/stacked.py", *sys.argv[1:]])
    md = SC.compare_markdown(doc).replace("# Paired readings, no rule applied (rankers/scope.py compare)", "# ICEBERG's stacked test against S1 (rankers/iceberg/stacked.py)")
    if a.rule:
        first = f"{a.pair[0][0]}@top300 - {a.pair[0][1]}@top300"
        doc["rule3"] = {"pair": first, **rule3(doc["pairs"][first], first)}
        L = ["", "## Rule 3 (results/rankers/iceberg/README.md), on the first pair", "", "| condition | value | holds |", "|---|---|---|"]
        for k, v in doc["rule3"].items():
            if isinstance(v, dict):
                val = f"{v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" if "delta" in v else f"{v['difference']:+.4f}"
                L.append(f"| {k} | {val} | {'yes' if v['holds'] else 'no'} |")
        L += ["", f"**Adopted: {'yes' if doc['rule3']['adopted'] else 'no'}.**"]
        md += "\n".join(L) + "\n"
    dump(doc, OUT / f"{a.name}.json")
    (OUT / f"{a.name}.md").write_text(md + "\n")
    print(md)
    log(f"wrote {OUT / (a.name + '.json')}")


if __name__ == "__main__":
    main()
