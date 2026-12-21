"""Scored candidate tables of the Phase-2 ablation ladder from the scored full table (CPU, 0 CU).

One-hop rows come first in every episode and two-hop rows before de novo rows, each source de-duplicated only against
the rows above it, so `p2_reach` and `p2_twohop` are exact row subsets of `p2_full`. This script cuts them out of
`cands_p2_full_scored.parquet` and checks, row for row, that they equal the built `cands_p2_reach` / `cands_p2_twohop`
tables (episode, key, SMILES, source, answer flag). Scores are per (dataset, molecule_id, key) and identical across
the three sets, except AnaCross: its potentials come from the full set's contexts (a context also holds the de novo
rows), which is disclosed in the README.

    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/make_ladder.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
LADDER = {"p2_reach": ("known", "reach1hop"), "p2_twohop": ("known", "reach1hop", "twohop")}
ID = ["episode_id", "key", "smiles", "source", "is_truth"]


def main() -> int:
    full = pd.read_parquet(OUT_DIR / "cands_p2_full_scored.parquet")
    rec = {}
    for tag, srcs in LADDER.items():
        q = pd.read_parquet(OUT_DIR / f"queries_{tag}.parquet")
        built, _ = EP.check_source_symmetry(q, pd.read_parquet(OUT_DIR / f"cands_{tag}.parquet"))
        sub = full[full.source.isin(srcs)].sort_values(["episode_id", "slot"], kind="stable").copy()
        sub["slot"] = sub.groupby("episode_id").cumcount()
        a = built.sort_values(["episode_id", "slot"], kind="stable")[ID].reset_index(drop=True)
        b = sub[ID].reset_index(drop=True)
        if not a.equals(b):
            raise SystemExit(f"{tag}: the cut of the scored full table differs from the built table")
        sub = sub.drop(columns=[c for c in ("_cond",) if c in sub.columns])
        sub.to_parquet(OUT_DIR / f"cands_{tag}_scored.parquet", index=False)
        nov = sub[sub.is_novel.astype(bool)]
        rec[tag] = {"rows": int(len(sub)), "identical_to_built": True,
                    "generated_missing": {c: int(nov[c].isna().sum()) for c in
                                          ("w13c1_h2", "glacier_v2", "sp_neural", "ranker_z", "anacross_pot")}}
    (HERE / "ladder_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
