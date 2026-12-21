"""The spectral export at a chosen beta (results/rankers/gate/rules.md, fix 2): a copy of the export with meta.prior_beta
set, under build/rankers/gate/models/, so that every reader of exports (rankers/scope.py compare --model,
rankers/casmidiag/read_casmi.py --model) serves it with exactly predict.prior's formula at that beta, and
rankers/gate/register.py can register it. The trees, the features and the prior are the source export's, byte for byte
in their JSON values; the record names the source and its md5.

  .venv/bin/python -I rankers/gate/at_beta.py --source build/rankers/gate/models/rerank_model_spectral_top300.json --beta 0.1 \\
      --label spectral_top300_prior
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, ROOT  # noqa: E402


def at_beta(source: Path, beta: float, label: str) -> dict:
    doc = json.loads(source.read_text())
    meta = doc.get("meta", {})
    if meta.get("prior") is None:
        raise SystemExit(f"{source} has no documentation prior")
    src_md5 = hashlib.md5(source.read_bytes()).hexdigest()
    doc["meta"] = {**meta, "prior_beta": float(beta), "prior_beta_source": {"export": str(source.relative_to(ROOT)) if source.is_absolute() else str(source),
                                                                             "md5": src_md5, "rule": "results/rankers/gate/rules.md"}}
    out = BUILD / "gate" / "models" / f"rerank_model_{label}.json"
    out.write_text(json.dumps(doc) + "\n")
    return {"export": str(out.relative_to(ROOT)), "md5": hashlib.md5(out.read_bytes()).hexdigest(), "beta": float(beta), "source": str(source), "source_md5": src_md5}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    src = Path(a.source)
    print(json.dumps(at_beta(src if src.is_absolute() else ROOT / src, a.beta, a.label), indent=1))


if __name__ == "__main__":
    main()
