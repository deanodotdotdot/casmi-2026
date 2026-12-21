"""Re-apply canonical cohort flags to saved per-target results (no recompute) after the split fix in
common.load_dev_targets(): drops the old `timstof_np_expanded` cohort, sets `boardsim_dev_2_3` from the canonical
whole-manifest congener split, removes rows (and 1-step pool files) of molecules that are no longer targets
(GNPS timsTOF stress molecules outside canonical dev_2_3, i.e. sealed_1_3). Per-target hit flags do not depend on
cohort membership, so they are kept as computed.

Usage: .venv/bin/python -I pipeline/results/w16_big2_db_coverage/reflag_cohorts.py full_v2 twostep_full_enveda40
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import pandas as pd  # noqa: E402


def main() -> None:
    tg = C.load_dev_targets()
    flags = tg.set_index("molecule_id")[list(C.COHORTS) + ["public_np_0_4"]]
    stats = {}
    for tag in sys.argv[1:]:
        p = C.WORK / f"derivative_recall_{tag}.parquet"
        df = pd.read_parquet(p)
        n0 = len(df)
        drop_cols = [c for c in ("timstof_np_expanded", *flags.columns) if c in df.columns]
        df = df.drop(columns=drop_cols)
        df = df[df["molecule_id"].isin(flags.index)].join(flags, on="molecule_id").reset_index(drop=True)
        df.to_parquet(p, index=False)
        stats[tag] = {"rows_before": n0, "rows_after": len(df), "rows_dropped_sealed": n0 - len(df),
                      **{c: int(df[c].sum()) for c in C.COHORTS}}
    pools = C.WORK / "pools_1step"
    removed = 0
    if pools.is_dir():
        for f in pools.glob("*/*.parquet"):
            if f.stem not in flags.index:
                f.unlink()
                removed += 1
    stats["pool_files_removed_sealed"] = removed
    C.write_json(C.RES_DIR / "reflag_cohorts.json", stats)
    C.log(str(stats))


if __name__ == "__main__":
    main()
