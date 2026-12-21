"""What isdb would cost a Kaggle kernel (results/rankers/isdb/README.md): the dataset's size, the index's load time and
peak memory measured here, and the scoring time of the CASMI feature table (391 molecules at the submitted scope, about
the hidden test's 400) from its score manifest; projected to Kaggle's 4 CPUs at 6 times the laptop (the factor the
GLACIER and frag2 kernels showed, results/rankers/glacier/README.md).

  .venv/bin/python -I rankers/isdb/kernel_cost.py      # results/rankers/isdb/kernel_cost.json
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, dump, git_commit  # noqa: E402

FACTOR = 6.0


def main() -> None:
    from predict.scorers import isdb as I
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.time()
    idx = I.Index(I.LOCAL_DIR / I.SPECTRA, I.LOCAL_DIR / I.TIER_A)
    load_s = time.time() - t
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    man = json.loads((I.LOCAL_DIR / "isdb_manifest.json").read_text())
    casmi = json.loads((BUILD / "isdb" / "scores_casmi_top300.json").read_text())
    score_s = sum(casmi["seconds"].values())
    doc = {"dataset_bytes": man["dataset_bytes"], "index_load_seconds": round(load_s, 2), "index_load_peak_gb": round(peak / 1e9, 2),
           "process_before_load_gb": round(before / 1e9, 2), "predictions": len(idx.row), "tier_a_keys": len(idx.metric_key),
           "casmi_table": {"molecules": casmi["molecules"], "rows": casmi["rows"], "score_seconds": score_s, "scorer_timing": casmi.get("scorer_timing")},
           "kaggle_projection_seconds": round(FACTOR * (load_s + score_s), 1), "factor": FACTOR, "git_commit": git_commit()}
    dump(doc, RESULTS / "isdb" / "kernel_cost.json")
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
