"""pc-isoweights: per-molecule training weights for the quick screen (the public-comparison round, 7 November 2026).

Weight 2.0 for every tier-2 training molecule whose class-2 ordinary list (the bundle's candidates_t2_ordinary,
condition class2) holds at least five candidates of the answer's composition, other than the answer, within
s4_rank <= 10; 1.0 otherwise. The answer is identified through is_answer on tier 2 only, for this weighting; nothing
else reads it. Lists with several answer rows (alias keys) exclude every answer row and take the answers'
compositions; lists without an answer row get 1.0. Writes weights.parquet (molecule_id, weight) and counts.json.

  python -I rankers/pc_isoweights/weights.py --out build/pc_isoweights
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BUNDLE = INPUT / "build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df"
TOP, MIN_ISOMERS, HIGH = 10, 5, 2.0


def main() -> None:
    from labtools.artifacts import file_hash
    from labtools.stages.common import ids
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = BUNDLE / "candidates_t2_ordinary/candidates.parquet"
    d = pd.read_parquet(src, columns=["condition", "molecule_id", "candidate_key", "s4_rank", "composition", "is_answer"])
    d = d[d.condition == "class2"]
    allowed = ids(BUNDLE / "policy/train_ids.txt") - ids(BUNDLE / "policy/train_exclude_ids.txt")
    d = d[d.molecule_id.isin(allowed)]
    comps = d[d.is_answer].groupby("molecule_id").composition.agg(set)
    top = d[(d.s4_rank <= TOP) & ~d.is_answer]
    top = top[[c in comps.get(m, set()) for m, c in zip(top.molecule_id, top.composition)]]
    n_iso = top.groupby("molecule_id").size().reindex(sorted(d.molecule_id.unique()), fill_value=0)
    w = pd.DataFrame({"molecule_id": n_iso.index, "n_isomers_top10": n_iso.values})
    w["weight"] = (w.n_isomers_top10 >= MIN_ISOMERS).map({True: HIGH, False: 1.0})
    w[["molecule_id", "weight"]].to_parquet(out / "weights.parquet", index=False)
    n_high = int((w.weight == HIGH).sum())
    counts = {"source": str(src), "source_sha256": file_hash(src), "rule": f"weight {HIGH} if >= {MIN_ISOMERS} non-answer candidates "
              f"of the answer's composition with s4_rank <= {TOP} in the class2 ordinary list, else 1.0",
              "training_molecules": len(w), "molecules_without_answer_row": int((~w.molecule_id.isin(comps.index)).sum()),
              "weight_2": n_high, "weight_1": int(len(w) - n_high),
              "share_of_training_weight_molecule_level": round(HIGH * n_high / (HIGH * n_high + len(w) - n_high), 4),
              "isomers_top10_histogram": {int(k): int(v) for k, v in w.n_isomers_top10.value_counts().sort_index().items()},
              "below_60": n_high < 60, "weights_sha256": file_hash(out / "weights.parquet")}
    (out / "counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
