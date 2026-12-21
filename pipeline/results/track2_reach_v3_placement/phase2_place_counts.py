"""Generated candidates admitted per place, for every Phase 2 variant (read from the ranked dirs the judge read).

For each variant, condition (A: answer present, B: answer deleted), mode (noref, twins) and dataset, counts the
generated candidates at each place 1 to 25, the molecules with at least one, and how many of them are the answer.
A generated candidate at place 1 would break the design: the script records that count on its own.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/phase2_place_counts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

VARIANTS_DIR = OUT / "track2_reach_v3_placement" / "variants"
CUT = 25


def main() -> int:
    _, _, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    out: dict[str, dict] = {}
    for vdir in sorted(p for p in VARIANTS_DIR.iterdir() if p.is_dir()):
        rec: dict[str, dict] = {}
        for cond in ("cond_a", "cond_b"):
            for mode in ("noref", "twins"):
                for ds in DC.DEV_DATASETS:
                    rp = vdir / cond / mode / ds / "ranked.parquet"
                    if not rp.is_file():
                        continue
                    df = pq.read_table(rp).to_pandas()
                    if "is_generated" not in df.columns:
                        continue
                    g = df[df["is_generated"].fillna(False).astype(bool) & (df["rank"] <= CUT)]
                    per_place = {int(k): int(v) for k, v in g["rank"].value_counts().sort_index().items()}
                    is_ans = [str(k) in truth.get(str(m), set()) for m, k in zip(g["molecule_id"], g["key"])]
                    rec[f"{cond}/{mode}/{ds}"] = {
                        "n_molecules": int(df["molecule_id"].nunique()),
                        "generated_in_top25": int(len(g)),
                        "molecules_with_generated": int(g["molecule_id"].nunique()),
                        "generated_answers_in_top25": int(sum(is_ans)),
                        "per_place": per_place,
                        "at_place_1": per_place.get(1, 0),
                    }
        out[vdir.name] = rec
    bad = {v: k for v, r in out.items() for k, x in r.items() if x["at_place_1"]}
    res = {"variants": out, "generated_at_place_1": bad}
    DC._atomic_write_json(HERE / "phase2_place_counts.json", res)
    print(f"{len(out)} variants; generated candidates at place 1: {bad or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
