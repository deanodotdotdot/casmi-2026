"""Build shortlist-only z-score calibrated 50/50 ensemble (`T07 + T29`) dev04 scores parquet (`0 CU`).

Recomputes per-molecule z-scores strictly over `in_shortlist` candidates for BOTH `T07`
(`w13c1_v2_dev04_scores_t07.parquet`) and `T29` (`t29_ema_dev04_scores.parquet`) before
averaging `0.5 * z_T07 + 0.5 * z_T29`, so both checkpoints share the exact same shortlist-only
calibration basis (no all-candidate vs shortlist z-score mismatch).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation.dev04_cube import assert_no_casmi  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.scorer import _zscore_1d  # noqa: E402

DEFAULT_T07 = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
DEFAULT_T29 = OUT / "w14_t29_w13c1_dpo_cho" / "t29_ema_dev04_scores.parquet"
DEFAULT_OUT = OUT / "w14_t29_w13c1_dpo_cho" / "t07_t29_ens50_dev04_scores.parquet"


def _zscore_by_mol(df: pd.DataFrame, col: str) -> np.ndarray:
    out = np.zeros(len(df), dtype=np.float64)
    vals = df[col].to_numpy(dtype=np.float64)
    for _, idx in df.groupby(["dataset", "molecule_id"], sort=False).indices.items():
        out[idx] = _zscore_1d(vals[idx])
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--t07", type=Path, default=DEFAULT_T07)
    ap.add_argument("--t29", type=Path, default=DEFAULT_T29)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t07 = pq.read_table(args.t07, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]).to_pandas()
    t29 = pq.read_table(args.t29, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]).to_pandas()
    assert_no_casmi(t07["dataset"].unique().tolist())
    assert_no_casmi(t29["dataset"].unique().tolist())

    # T29 parquet contains strictly the 334,208 dev04 shortlist rows; inner-align T07 to the exact same shortlist!
    m = t29.merge(
        t07,
        on=["dataset", "molecule_id", "key", "orig_row"],
        suffixes=("_t29", "_t07"),
        how="left",
    )
    z_h2_t07 = _zscore_by_mol(m, "h2_t07")
    z_h1_t07 = _zscore_by_mol(m, "h1_bce_t07")
    z_h2_t29 = _zscore_by_mol(m, "h2_t29")
    z_h1_t29 = _zscore_by_mol(m, "h1_bce_t29")

    ens_h2 = 0.5 * z_h2_t07 + 0.5 * z_h2_t29
    ens_h1 = 0.5 * z_h1_t07 + 0.5 * z_h1_t29

    out_df = m[["dataset", "molecule_id", "key", "orig_row"]].copy()
    out_df["h2"] = ens_h2
    out_df["h1_bce"] = ens_h1
    out_df["z_h2"] = _zscore_by_mol(out_df, "h2")
    out_df["z_h1_bce"] = _zscore_by_mol(out_df, "h1_bce")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), args.out, compression="zstd")
    meta = {
        "out": str(args.out),
        "rows": len(out_df),
        "sha256": _sha256_file(args.out),
        "zscore_basis": "shortlist_only_both_checkpoints",
        "casmi_files_read": 0,
    }
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
