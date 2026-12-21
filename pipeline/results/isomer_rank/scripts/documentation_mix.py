"""How well documented the known structures are, by where they are listed: the share of the index's entries with no
PubMed record, a few, tens, or a hundred and more (`pmid_count` of build/formula_to_isomer/index/index.arrow), for the
populations a test molecule without a public spectrum could be drawn from. The dev answers are all library molecules
and far better documented than these; prior_baseline.py reads this record to re-weight its readings to them.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/documentation_mix.py [--index build/formula_to_isomer/index]

Reads the index's flag and count columns only (no structure, no spectrum, no answer). Populations, all without the
library flag (`in_library`: a reference spectrum of the structure is in the cleaned reference table):
  coconut_no_library       listed in COCONUT
  biological_no_library    any biological annotation other than the library flag (COCONUT, a PubChem organism or
                           pathway link, PubChemLite, ChEBI, NORMAN, or a metabolite-database identifier)
  pubchem_only             no flag at all: in PubChem and nowhere else
and, for comparison, library: the entries with the library flag.

Writes pipeline/results/isomer_rank/documentation_mix.json: per population its entries, the share in each stratum of
STRATA, the share with a PubChemLite patent count above zero, and the index's record (rows, commit).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from pipeline.formula_to_isomer import INDEX_DIR  # noqa: E402
from pipeline.formula_to_isomer.index import FLAGS  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1]
STRATA = {"0": (0, 0), "1-9": (1, 9), "10-99": (10, 99), "100+": (100, np.iinfo(np.int32).max)}  # by pmid_count, inclusive
OTHER_FLAGS = [f for f in FLAGS if f != "in_library"]


def stratum(pmid: np.ndarray) -> np.ndarray:
    """The index of each count's stratum in STRATA's order."""
    return np.searchsorted(np.array([1, 10, 100]), pmid, side="right")


def mix(index_dir=INDEX_DIR) -> dict:
    t0 = time.time()
    index = Index(index_dir)
    t = index.table
    col = {c: t.column(c).to_numpy(zero_copy_only=False) for c in ["pmid_count", "patent_count", *FLAGS]}
    other = np.zeros(t.num_rows, bool)
    for f in OTHER_FLAGS:
        other |= col[f]
    library = col["in_library"]
    populations = {"coconut_no_library": col["in_coconut"] & ~library, "biological_no_library": other & ~library,
                   "pubchem_only": ~other & ~library, "library": library}
    s = stratum(col["pmid_count"])
    out = {}
    for name, m in populations.items():
        n = int(m.sum())
        counts = np.bincount(s[m], minlength=len(STRATA))
        out[name] = {"entries": n, "share_by_pmid_stratum": {k: round(float(c) / n, 4) for k, c in zip(STRATA, counts)},
                     "share_with_a_patent_count": round(float((col["patent_count"][m] > 0).mean()), 4),
                     "share_in_pubchemlite": round(float(col["in_pubchemlite"][m].mean()), 4)}
    record = {"index": {"path": str(index_dir), "rows": int(t.num_rows), "git_commit": index.record.get("git_commit")},
              "strata": "pmid_count: " + ", ".join(STRATA), "populations": out,
              "patent_count_outside_pubchemlite": int(((col["patent_count"] > 0) & ~col["in_pubchemlite"]).sum()),
              "seconds": round(time.time() - t0, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "documentation_mix.json").write_text(json.dumps(record, indent=1) + "\n")
    for name, p in out.items():
        print(f"{name:24s} {p['entries']:11,} entries; pmid_count {p['share_by_pmid_stratum']}; with a patent count {p['share_with_a_patent_count']:.3f}")
    print(f"entries with a patent count outside PubChemLite: {record['patent_count_outside_pubchemlite']:,}")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default=str(INDEX_DIR))
    mix(ap.parse_args().index)


if __name__ == "__main__":
    main()
