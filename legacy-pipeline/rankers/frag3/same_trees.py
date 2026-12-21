"""Two exported re-rank models compared part by part (results/rankers/frag3/README.md, the controls): equal trees,
features, base score and objective mean the same model; the XGBoost config and the meta are listed where they differ.

  .venv/bin/python -I rankers/frag3/same_trees.py A.json B.json --out results/rankers/frag3/control_i2_trees.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import dump  # noqa: E402


def diff(x, y, path="", out=None):
    out = [] if out is None else out
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            diff(x.get(k), y.get(k), f"{path}/{k}", out)
    elif x != y:
        out.append({"path": path, "a": str(x)[:80], "b": str(y)[:80]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, B = json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text())
    parts = {k: A.get(k) == B.get(k) for k in sorted(set(A) | set(B)) if k not in ("config", "meta")}
    doc = {"a": a.a, "b": a.b, "md5": {p: hashlib.md5(Path(p).read_bytes()).hexdigest() for p in (a.a, a.b)},
           "equal": parts, "same_model": all(parts.values()), "config_differs": diff(A.get("config"), B.get("config")),
           "meta_differs": diff(A.get("meta"), B.get("meta"))}
    dump(doc, Path(a.out))
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
