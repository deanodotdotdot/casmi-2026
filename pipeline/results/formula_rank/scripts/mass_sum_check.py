"""How a hetero vector's mass depends on the way it is summed (pipeline/results/formula_rank/scorer_rank.md, "The compiled pass").

Until revision 4 the scorer took the masses of a formula's hetero vectors as a matrix product, A @ masses. The linear
algebra library computes that product in its own order and splits it over its threads, so its last bit is the
library's and the machine's. This check draws random hetero boxes and compares, mass by mass: the product under the
library's default threads against the product under one thread, and the product against the sum the scorer now takes
(element by element, in HETERO's order). Writes <results>/mass_sum_check.json.

  .venv/bin/python -I pipeline/results/formula_rank/scripts/mass_sum_check.py [--boxes 600] [--results DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from pipeline.formula_rank import score as S  # noqa: E402


def main() -> None:
    from threadpoolctl import threadpool_info, threadpool_limits
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boxes", type=int, default=600)
    ap.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    vectors = threads_differ = sum_differs = 0
    largest = 0.0
    for _ in range(a.boxes):
        k = int(rng.integers(1, 9))
        het = sorted(rng.choice(8, k, replace=False).tolist())
        shape = tuple(int(x) + 1 for x in rng.integers(1, 9 if k > 4 else 30, k))
        if np.prod(shape) > 2_000_000:
            continue
        A = np.indices(shape, dtype=np.int64).reshape(len(het), -1).T
        product = A @ S._HET_MASS[het]
        with threadpool_limits(1):
            one = A @ S._HET_MASS[het]
        ordered = np.zeros(len(A))
        for j, e in enumerate(het):
            ordered = ordered + A[:, j] * S._HET_MASS[e]
        vectors += len(A)
        threads_differ += int((product != one).sum())
        sum_differs += int((product != ordered).sum())
        largest = max(largest, float(np.abs(product - ordered).max()))
    out = {"boxes": a.boxes, "hetero_vectors": vectors, "libraries": [{k: d.get(k) for k in ("internal_api", "version", "num_threads", "threading_layer")} for d in threadpool_info()],
           "product_default_threads_against_one_thread": {"masses_that_differ": threads_differ},
           "product_against_ordered_sum": {"masses_that_differ": sum_differs, "share": sum_differs / vectors, "largest_difference_da": largest}}
    path = Path(a.results) / "mass_sum_check.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{vectors:,} hetero vectors in {a.boxes} boxes; libraries {out['libraries']}")
    print(f"  the product under the default threads against one thread: {threads_differ} masses differ")
    print(f"  the product against the ordered sum: {sum_differs:,} masses differ ({100 * sum_differs / vectors:.1f} %), by at most {largest:.2g} Da")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
