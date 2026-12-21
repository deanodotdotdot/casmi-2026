"""Export MA-0B's 1,311 excluded `mol_idx` (3-key identity mask) to a small SHA-checked JSON for the MA-1A trainer.

Source: the dual-reviewed MA-0B allowlist `sampler_allowlist.parquet` (one row per unified-pack molecule, column
`allowed`). The script refuses to run unless the source file's SHA-256 equals the reviewed digest, and it refuses to
write unless the counts are exactly 11 banned-group + 1,300 duplicate-group exclusions.

The output (`pipeline/subformula_ranker/w13_ma0b_excluded_mol_idx.json`) lets Colab apply the mask on top of the
already-uploaded static packs with no pack re-upload. `load_excluded_mol_idx()` re-checks the embedded list digest.

    .venv/bin/python -I pipeline/results/w15_ma1a_lite/export_ma0b_exclusions.py \
        --allowlist /home/dean/mass-spec-6-513da9-ma0b-hygiene/build/w15_ma0b_hygiene/sampler_allowlist.parquet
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.subformula_ranker.multiview_data import (  # noqa: E402
    EXCLUSION_FILE,
    MA0B_ALLOWLIST_SHA256,
    excluded_list_sha256,
)

EXPECTED_COUNTS = {"banned_identity_group": 11, "duplicate_identity_group": 1300}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--allowlist", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=EXCLUSION_FILE)
    args = ap.parse_args(argv)

    digest = _sha256(args.allowlist)
    if digest != MA0B_ALLOWLIST_SHA256:
        raise SystemExit(f"allowlist SHA-256 {digest} != reviewed {MA0B_ALLOWLIST_SHA256}; refusing to export")
    tbl = pq.read_table(args.allowlist, columns=["mol_idx", "allowed", "exclusion_reason"])
    mol = tbl["mol_idx"].to_numpy().astype(np.int64)
    if not np.array_equal(mol, np.arange(mol.size)):
        raise SystemExit("allowlist mol_idx is not the dense 0..N-1 unified-pack index")
    allowed = tbl["allowed"].to_numpy(zero_copy_only=False).astype(bool)
    reasons = np.asarray(tbl["exclusion_reason"].to_pylist(), dtype=object)
    excluded = mol[~allowed]
    counts: dict[str, int] = {}
    for r in reasons[~allowed]:
        counts[str(r)] = counts.get(str(r), 0) + 1
    if counts != EXPECTED_COUNTS:
        raise SystemExit(f"exclusion counts {counts} != expected {EXPECTED_COUNTS}")
    banned = sorted(int(m) for m, r in zip(excluded, reasons[~allowed]) if r == "banned_identity_group")
    ids = sorted(int(x) for x in excluded)
    payload = {
        "schema_version": "w13_ma0b_excluded_mol_idx/v1",
        "source": "MA-0B sampler_allowlist.parquet (3-key identity: IK14, RDKit standardized, competition tautomer)",
        "source_sha256": digest,
        "n_molecules_total": int(mol.size),
        "n_excluded": len(ids),
        "exclusion_counts": counts,
        "banned_group_mol_idx": banned,
        "mol_idx_sha256": excluded_list_sha256(ids),
        "mol_idx": ids,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=None, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in ("mol_idx", "banned_group_mol_idx")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
