"""The score tables of the two selection scorers (predict/scorers/poolevid.py, poolstruct.py) derived from poolprior's:
the same rows, the group's columns renamed with the selection's prefix, written to build/rankers/<selection>/ beside a
manifest naming the source table and its md5. Scoring the selections through rankers/score.py would compute exactly
these values (tests/test_poolprior.py checks the equality on a sample); deriving them costs seconds instead of hours.

  .venv/bin/python -I rankers/poolprior/derive.py --top 300 [--tables t1 t1_retier t1_retier_resample t2 t2_retier_resample]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import pandas as pd  # noqa: E402

from predict.scorers import load  # noqa: E402
from rankers.common import BUILD, dump, git_commit, log, write_atomic  # noqa: E402

SELECTIONS = ("poolevid", "poolstruct")
TABLES = ("t1", "t1_retier", "t1_retier_resample", "t2", "t2_retier_resample")


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def derive(table: str, top: int | None) -> dict:
    suffix = "" if top is None or top == 100 else f"_top{top}"
    src = BUILD / "poolprior" / f"scores_{table}{suffix}.parquet"
    if not src.exists():
        raise SystemExit(f"{src} is missing: score it first (rankers/score.py --scorer poolprior)")
    full = load("poolprior")
    df = pd.read_parquet(src)
    rec = {"source": str(src), "source_md5": md5(src), "rows": len(df)}
    for sel in SELECTIONS:
        s = load(sel)
        base = [c[len(sel) + 1:] for c in s.columns]
        src_cols = [f"poolprior_{b}" for b in base]
        missing = [c for c in src_cols if c not in df.columns]
        if missing:
            raise SystemExit(f"{src} lacks {missing}")
        out = df[["condition", "molecule_id", "candidate_key"] + src_cols].rename(columns=dict(zip(src_cols, s.columns)))
        path = BUILD / sel / f"scores_{table}{suffix}.parquet"
        write_atomic(out, path)
        man = {"scorer": sel, "version": s.version, "columns": list(s.columns), "table": f"{table}{suffix}", "rows": len(out),
               "molecules": int(out["molecule_id"].nunique()), "derived_from": {"scorer": "poolprior", "version": full.version, "file": str(src), "md5": rec["source_md5"]},
               "git_commit": git_commit(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        dump(man, path.with_suffix(".json"))
        rec[sel] = {"file": str(path), "md5": md5(path), "columns": len(s.columns)}
        log(f"wrote {path}: {len(out):,} rows, {len(s.columns)} columns")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--tables", nargs="+", default=list(TABLES))
    ap.add_argument("--out", default=None, help="a JSON record of the derived files (default build/rankers/poolprior/derived_tables.json)")
    a = ap.parse_args()
    rec = {t: derive(t, a.top) for t in a.tables}
    out = Path(a.out) if a.out else BUILD / "poolprior" / "derived_tables.json"
    dump({"top": a.top, "tables": rec, "git_commit": git_commit()}, out)
    print(json.dumps({t: {k: v for k, v in r.items() if k != "source"} for t, r in rec.items()}, indent=1))


if __name__ == "__main__":
    main()
