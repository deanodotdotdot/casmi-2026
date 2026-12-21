"""Register the class-3 channel's variant (results/rankers/class3/README.md, "Registration"): a copy of the base variant
(poolstruct, merge_rerank_combined3_regroup_top300_poolstruct: S1's recipe with the structure priors) with a rerank.class3
block (the channel's model, moved from build/rankers/class3/models/ into predict/class3/, and the rule chosen on tier 2),
its `submission` string beginning "NOT A SUBMISSION CANDIDATE: do not submit". Every other variant byte-identical.

  .venv/bin/python -I rankers/class3/register.py --label c3 --reason "<the readings>" [--temporary]
`--temporary` writes the variant without moving the model (its path absolute) for an end-to-end run of an unadopted
candidate; such a merge_params.json is never committed.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from rankers.class3.common import BUILD, RESULTS  # noqa: E402

BASE = "merge_rerank_combined3_regroup_top300_poolstruct"
PARAMS = ROOT / "predict" / "merge_params.json"


def variant_name(label: str) -> str:
    return f"{BASE}_class3_{label}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--temporary", action="store_true")
    args = ap.parse_args()
    rule = json.loads((RESULTS / f"rule_{args.label}.json").read_text())["chosen"]["rule"]
    src = BUILD / "models" / f"channel_{args.label}.json"
    if args.temporary:
        model = str(src)
    else:
        dst = ROOT / "predict" / "class3" / f"channel_{args.label}.json"
        shutil.copy(src, dst)
        model = f"class3/{dst.name}"
    params = json.loads(PARAMS.read_text())
    v = copy.deepcopy(params["variants"][BASE])
    v["submission"] = (f"NOT A SUBMISSION CANDIDATE: do not submit (results/rankers/class3/README.md). The base variant {BASE} with the class-3 "
                       f"channel (predict/class3/: candidates edited from the analogue search's library relatives, inserted at slots "
                       f"{rule['slots']} after the pool's leader when the channel's P reaches {rule['threshold']}"
                       f"{', no library hit at the cutoff' if rule.get('gate_library', True) else ''}). {args.reason}")
    v["rerank"]["class3"] = {"model": model, "slots": rule["slots"], "threshold": rule["threshold"], "gate_library": rule.get("gate_library", True),
                             "relatives": 20, "max_candidates": 300, "pairs": True}
    variants = {}
    for k, x in params["variants"].items():  # right after its base, so that every later variant keeps its place in the file
        if k == variant_name(args.label):
            continue
        variants[k] = x
        if k == BASE:
            variants[variant_name(args.label)] = v
    params["variants"] = variants
    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
    print(f"registered {variant_name(args.label)}{' (temporary: never commit)' if args.temporary else ''}")


if __name__ == "__main__":
    main()
