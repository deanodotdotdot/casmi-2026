"""The stacked test's adoption rule (results/rankers/frag3/README.md, written before the read) applied to a
rankers/scope.py compare record: for the pair (S1 + frag3) - S1, adopted if the expected board delta at p2B 0.2 (p1 0.19,
p2A 0.28, the regrouped term the mean of the kept and the resampled tables, joint bootstrap) is above zero with its 95 %
interval above zero, and the would-be-A and class-1 (refs >= 1) differences are both >= -0.03.

  .venv/bin/python -I rankers/frag3/verdict.py --compare results/rankers/frag3/compare_s1.json \
      --pair "combined3_regroup_top300_frag3@top300 - combined3_regroup_top300@top300" --out results/rankers/frag3/verdict.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import dump  # noqa: E402

P2B, LOSS = "0.2", -0.03


def verdict(doc: dict, pair: str) -> dict:
    import rankers.realistic as RL
    v = doc["pairs"][pair]
    p = v["realistic"]["paired"][pair]
    board = v["boards"].get("mean of kept and resampled")
    if board is None:
        raise SystemExit("the compare record has no board with the mean of the kept and the resampled tables")
    b = board[P2B]
    rule = {"board at p2B 0.2 > 0, interval above 0": {"delta": b["delta"], "ci95": b["ci95"], "holds": b["delta"] > 0 and b["ci95"][0] > 0},
            "would-be A class2 >= -0.03": {"difference": p[RL.CLASS2A]["difference"], "ci95": p[RL.CLASS2A]["ci95"], "holds": p[RL.CLASS2A]["difference"] >= LOSS},
            "class 1 (refs >= 1) >= -0.03": {"difference": p[RL.CLASS1]["difference"], "ci95": p[RL.CLASS1]["ci95"], "holds": p[RL.CLASS1]["difference"] >= LOSS}}
    res = v["secondary"].get("regrouped, counts resampled (not in the rule)")
    return {"compare": doc.get("command"), "git_commit": doc.get("git_commit"), "pair": pair, "a": v["a"], "b": v["b"], "rule": rule,
            "adopted": all(r["holds"] for r in rule.values()),
            "readings": {k: p[k] for k in (RL.CLASS1, RL.CLASS2A, "class2, would-be B", RL.REGROUPED)} | ({"regrouped, resampled": res["paired"]} if res else {}),
            "boards": board, "boards_kept": v["boards"].get("kept"), "boards_resampled": v["boards"].get("resampled")}


def choose(doc: dict, pairs: list[str]) -> dict:
    """The second iteration's rule over several candidates (results/rankers/frag3/README.md): each pair's verdict; of the
    adopted ones the highest board delta at p2B 0.2 wins, a tie (equal at four decimals) broken at 0.3."""
    each = {p: verdict(doc, p) for p in pairs}
    passed = [p for p, v in each.items() if v["adopted"]]
    key = lambda p: (round(each[p]["boards"]["0.2"]["delta"], 4), round(each[p]["boards"]["0.3"]["delta"], 4))  # noqa: E731
    winner = max(passed, key=key) if passed else None
    return {"compare": doc.get("command"), "git_commit": doc.get("git_commit"), "candidates": each, "passed": passed, "winner": winner,
            "boards_by_share": {p: {k: each[p]["boards"][k] for k in ("0", "0.1", "0.2", "0.3")} for p in pairs}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compare", required=True)
    ap.add_argument("--pair", required=True, action="append", help="a pair of the compare record; several: the second iteration's choice")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cmp = json.loads(Path(a.compare).read_text())
    if len(a.pair) == 1:
        doc = verdict(cmp, a.pair[0])
        dump(doc, Path(a.out))
        print(json.dumps({"rule": doc["rule"], "adopted": doc["adopted"]}, indent=1))
        return
    doc = choose(cmp, a.pair)
    dump(doc, Path(a.out))
    print(json.dumps({"rules": {p: (v["rule"], v["adopted"]) for p, v in doc["candidates"].items()}, "winner": doc["winner"]}, indent=1))


if __name__ == "__main__":
    main()
