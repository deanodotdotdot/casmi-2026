"""The record of frag3's score tables at the submitted scope (results/rankers/frag3/README.md, "Score tables"): per
table its path, md5, rows, molecules and the seconds of its manifest (rankers/score.py), plus the per-fold loss tables'
md5s.

  .venv/bin/python -I rankers/frag3/tables.py --out results/rankers/frag3/score_tables.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import ROOT, dump, git_commit, score_path  # noqa: E402
from rankers.folds import loss_table, md5  # noqa: E402

TABLES = [(1, False, None), (1, True, None), (1, True, "resample"), (2, False, None), (2, True, "resample")]


def record(path: Path) -> dict:
    man = json.loads(path.with_suffix(".json").read_text())
    return {"path": str(path.relative_to(ROOT)), "md5": md5(path), "rows": man["rows"], "molecules": man["molecules"],
            "seconds": round(sum(man["seconds"].values()), 1), "version": man["version"], "git_commit": man["git_commit"],
            **({"fold": man["fold"]} if "fold" in man else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--scorer", default="frag3", help="frag3, or the second iteration's frag3a and frag3r")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = {"git_commit": git_commit(), "scorer": a.scorer, "top": a.top, "tables": {}, "fold_tables": {}, "loss_tables": {}}
    for tier, retier, variant in TABLES:
        p = score_path(a.scorer, tier, retier, None, variant, top=a.top)
        if p.exists():
            doc["tables"][p.stem] = record(p)
        if tier == 2:
            for k in range(5):
                q = score_path(a.scorer, tier, retier, None, variant, fold=k, top=a.top)
                if q.exists():
                    doc["fold_tables"][q.stem] = record(q)
    shipped = ROOT / "predict" / "scorers" / "frag3_losses.json"
    doc["loss_tables"]["shipped"] = {"path": str(shipped.relative_to(ROOT)), "md5": md5(shipped)}
    for k in range(5):
        p = loss_table(k, "frag3")
        doc["loss_tables"][f"fold{k}"] = {"path": str(p.relative_to(ROOT)), "md5": md5(p)}
    for name in ("tables", "fold_tables"):
        doc[f"{name}_rows"] = sum(v["rows"] for v in doc[name].values())
    dump(doc, Path(a.out))
    print(json.dumps({k: (v["rows"], v["seconds"], v["md5"]) for k, v in {**doc["tables"], **doc["fold_tables"]}.items()}, indent=1))


if __name__ == "__main__":
    main()
