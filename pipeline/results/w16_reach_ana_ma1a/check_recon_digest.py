"""Fail-closed check of the reconstruction sidecar digest (CPU, 0 CU).

On a 4-molecule pack (`score_reach_anacross.py pack --limit-per-ds 1 --variants noref_A noref_B_co072 --tag rtcheck`):
the untouched sidecars must pass `verified_sidecars`; three tampered copies (pool rows reordered, one known-key row
dropped, one reconstruction array changed) must each be refused, and `run_finalize` must refuse a tampered stem
before it reads any score.

    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/check_recon_digest.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.orth_anacross import scoring as SC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w16_reach_ana_ma1a import score_reach_anacross as SRA  # noqa: E402

PACK = OUT / "w16_reach_ana_ma1a" / "ana_packs" / "rtcheck"


def _copy(stem: Path, name: str) -> Path:
    dst = PACK / "tamper" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    for suf in ("_bundle.npz", "_recon.npz", "_rows.parquet", "_known_keys.parquet"):
        shutil.copy(f"{stem}{suf}", f"{dst}{suf}")
    return dst


def _refused(fn) -> bool:
    """True only when the call is refused by the sidecar digest check itself."""
    try:
        fn()
    except ValueError as exc:
        return "sidecar digest" in str(exc)
    return False


def main() -> int:
    stem = PACK / "sample"
    rd = str(SC.bundle_identity(Path(f"{stem}_bundle.npz"))["recon_digest"])
    out = {"recon_digest": rd, "untouched_passes": not _refused(lambda: SRA.verified_sidecars(stem, rd))}
    t = _copy(stem, "rows_reordered")
    rows = pq.read_table(f"{t}_rows.parquet").to_pandas()
    pq.write_table(pa.Table.from_pandas(rows.iloc[::-1].reset_index(drop=True), preserve_index=False), f"{t}_rows.parquet")
    out["rows_reordered_refused"] = _refused(lambda: SRA.verified_sidecars(t, rd))
    t = _copy(stem, "known_row_dropped")
    kk = pq.read_table(f"{t}_known_keys.parquet").to_pandas()
    pq.write_table(pa.Table.from_pandas(kk.iloc[1:].reset_index(drop=True), preserve_index=False), f"{t}_known_keys.parquet")
    out["known_row_dropped_refused"] = _refused(lambda: SRA.verified_sidecars(t, rd))
    t = _copy(stem, "recon_changed")
    rec = dict(np.load(f"{t}_recon.npz", allow_pickle=False))
    rec["ctx_nodes"] = rec["ctx_nodes"][::-1].copy()
    np.savez_compressed(f"{t}_recon.npz", **rec)
    out["recon_array_changed_refused"] = _refused(lambda: SRA.verified_sidecars(t, rd))
    out["finalize_refuses_tampered_stem"] = _refused(
        lambda: SRA.run_finalize([t], PACK / "tamper" / "no_scores", PACK / "tamper" / "x.parquet", PACK / "tamper" / "x.json", {}))
    out["all_pass"] = bool(out["untouched_passes"] and out["rows_reordered_refused"] and out["known_row_dropped_refused"]
                           and out["recon_array_changed_refused"] and out["finalize_refuses_tampered_stem"])
    (Path(__file__).resolve().parent / "recon_digest_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
