"""Documentation relative to the same-formula group: the five quick-screen blocks (pc-popgroup, 7 November 2026).

Six columns per row, computed within each list (condition, molecule_id) over the rows of the same `composition`, from
the table's own `pop` as it stands in that table (in the two "resampled" tables the retiered answers already carry a
donor's counts in `pop`, so these columns inherit that substitution):

  docg_n      the group's size            docg_n_doc  the group's rows with pop > 0
  docg_max    the group's maximum pop     docg_rel    pop - docg_max (0 for the group's leader)
  docg_rank   rank of pop in the group, descending, average ties (1 = most documented)
  docg_share  exp(pop) / sum over the group of exp(pop) (pop = log1p(count): one pseudo-count per candidate)

NaN only where pop is NaN. The columns read neither `is_answer` nor the order of the rows (asserted below by
recomputing on a shuffled copy).

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/pc_popgroup/blocks.py --out build/pc_popgroup/blocks
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", Path(__file__).resolve().parents[2])).resolve()
BUNDLE = INPUT / "build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df"
TABLES = {
    "t2_ordinary": BUNDLE / "candidates_t2_ordinary/candidates.parquet",
    "t2_resampled": BUNDLE / "candidates_t2_resampled/candidates.parquet",
    "t1_ordinary": INPUT / "build/merge/rerank_t1_top300.parquet",
    "t1_kept": INPUT / "build/merge/rerank_t1_retier_top300.parquet",
    "t1_resampled": INPUT / "build/merge/rerank_t1_retier_resample_top300.parquet",
}
KEY = ["condition", "molecule_id", "candidate_key"]
COLS = ["docg_n", "docg_n_doc", "docg_max", "docg_rel", "docg_rank", "docg_share"]


def columns(df: pd.DataFrame) -> pd.DataFrame:
    """The six columns for a frame with KEY, `composition` and `pop` (no other column is read)."""
    d = df[KEY + ["composition", "pop"]].copy()
    pop = d["pop"].astype(np.float64)
    g = d.assign(pop=pop).groupby(["condition", "molecule_id", "composition"], sort=False)["pop"]
    out = d[KEY].copy()
    out["docg_n"] = g.transform("size").astype(np.float64)
    gk = [d["condition"], d["molecule_id"], d["composition"]]
    out["docg_n_doc"] = (pop > 0).astype(np.float64).groupby(gk, sort=False).transform("sum")
    out["docg_max"] = g.transform("max")
    out["docg_rel"] = pop - out["docg_max"]
    out["docg_rank"] = g.rank(method="average", ascending=False)
    w = np.exp(pop)
    out["docg_share"] = w / w.groupby(gk, sort=False).transform("sum")
    na = pop.isna().to_numpy()
    out.loc[na, COLS] = np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, path in TABLES.items():
        df = pd.read_parquet(path, columns=KEY + ["composition", "pop"])  # is_answer is never loaded
        for c in KEY:
            df[c] = df[c].astype(str)
        assert not df.duplicated(KEY).any(), name
        b = columns(df)
        # order independence: recompute on a shuffled copy and compare by key
        s = columns(df.sample(frac=1.0, random_state=0)).set_index(KEY).loc[b.set_index(KEY).index]
        assert np.allclose(s[COLS].to_numpy(), b[COLS].to_numpy(), equal_nan=True), name
        v = b[COLS].to_numpy()
        assert not np.isinf(v).any(), name
        assert (np.isnan(v).any(axis=1) == df["pop"].isna().to_numpy()).all(), name
        b.to_parquet(out / f"{name}.parquet", index=False)
        summary[name] = {
            "rows": int(len(b)), "pop_nan": int(df["pop"].isna().sum()),
            "mean_group_size": float(b["docg_n"].mean()),
            "share_rows_in_group_gt1": float((b["docg_n"] > 1).mean()),
            "share_rows_group_all_undocumented": float((b["docg_n_doc"] == 0).mean()),
        }
        print(name, summary[name], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
