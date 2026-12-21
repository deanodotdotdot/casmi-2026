"""glacier2's stacked variants read against S1's exported model (results/rankers/glacier2/README.md, "The stacked
test"): rankers/scope.py's compare (each model on its own scope's tier-1 tables, paired by molecule over the
GLACIER-clean dev molecules; class 1 over refs >= 1, would-be A and B, the regrouped kept and resampled tables, the
expected board delta with the regrouped term their per-molecule mean), written to results/rankers/glacier2/<name>.json
and .md. The pre-registered rule is compare's amended rule ("rule_amended": the board at p2B 0.2 above zero with its
interval, would-be A and class 1 >= -0.03), which is exactly glacier2's.

  .venv/bin/python -I rankers/glacier2/compare.py --pair combined3_regroup_top300_glacier2 300 combined3_regroup_top300 300 --name compare_s1

The unregistered export of variant (ii) lives in build/rankers/glacier2/models/ (EXPORTS), not predict/, so that it does
not ship in code.zip (moved at review); its label is read from there unless --model names another file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, dump  # noqa: E402

EXPORTS = {"combined3_regroup_top300_glacier2r": BUILD / "glacier2" / "models" / "rerank_model_combined3_regroup_top300_glacier2r.json"}  # unregistered


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", nargs=4, action="append", required=True, metavar=("A", "TOP_A", "B", "TOP_B"))
    ap.add_argument("--keep-ids", default=str(BUILD / "regroup" / "dev_glacier_clean.txt"))
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    from rankers import scope as SC
    for label, path in EXPORTS.items():
        SC.MODEL_FILES[label] = path.resolve()
    pairs = [(x, None if int(tx) == 100 else int(tx), y, None if int(ty) == 100 else int(ty)) for x, tx, y, ty in a.pair]
    for spec in a.model:
        label, _, path = spec.partition("=")
        SC.MODEL_FILES[label] = Path(path).resolve()
    doc = SC.compare(pairs, a.keep_ids, rules=True)
    doc["command"] = " ".join(["rankers/glacier2/compare.py", *sys.argv[1:]])
    doc["rule_note"] = "glacier2's rule is 'rule_amended'; 'rule' is the scope branch's first rule, reported by compare for the record"
    out = RESULTS / "glacier2"
    dump(doc, out / f"{a.name}.json")
    md = SC.compare_markdown(doc)
    (out / f"{a.name}.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
