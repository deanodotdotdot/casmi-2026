"""Mine the leak-free COCONUT 2.0 `mmp_edit` v2 library (Deep Research Idea #19).

v2 = v1 + (a) heteroatom/aromatic cut pattern, exact heavy-atom counts, wider R-groups, lower pair floor,
larger top-K caps; (b) environment-conditioned endocyclic ring edits; (c) two-cut linker swaps.

Leakage guard: `collect_banned_keys()` (dev04 answers of all four dev datasets, every fold,
`final_slice_t1.txt`, `exclude_keys.txt`, `exclude_alias_keys.txt`) is removed from COCONUT before
any mining step. ZERO reads of CASMI 2022 transfer or CASMI 2017.

Writes the library to this checkout's `build/track2_mmp_edit_v2/coconut_mmp_lib_v2.json` and a summary
to `pipeline/results/track2_mmp_edit_v2/mmp_v2_library_summary.json`.

Run: `SWARM_MAX_CORES=5 nice -n 10 .venv/bin/python -I pipeline/results/track2_mmp_edit_v2/mine_v2_library.py --processes 5`
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.paths import OUT

RES_DIR = Path(__file__).resolve().parent
LIB_NAME = "coconut_mmp_lib_v2.json"

# v2 mining parameters (Idea #19 (a): pattern, max_r_heavy=28, min_pair_count=2, top_k_delta0_swap=5000)
MINE_PARAMS = dict(
    cut_pattern=MEG.V2_CUT_PATTERN,
    exact_heavy=True,
    max_r_heavy=28,
    max_cut_bonds=40,
    min_pair_count=2,
    max_mols_per_context=120,
    top_k_delta0_swap=5000,
    top_k_r_swap=15000,
    top_k_h_add=3000,
    top_k_r_del=3000,
    mine_ring_edits=True,
    ring_min_pair_count=2,
    mine_two_cut=True,
    two_cut_max_core_heavy=8,
    two_cut_max_cut_bonds=24,
    two_cut_min_pair_count=2,
    two_cut_max_mols_per_context=60,
    top_k_two_cut_delta0=2000,
    top_k_two_cut=4000,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--max-coconut-mols", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT / "track2_mmp_edit_v2")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    banned, ban_stats = MEG.collect_banned_keys()
    assert ban_stats["casmi_files_read"] == 0
    print(f"Banned keys: {len(banned):,} ({ban_stats})", flush=True)

    apply_defaults = asdict(MEG.MMPApplyConfig())
    lib = MEG.mine_coconut_mmp_library(
        banned_keys=banned,
        ban_stats=ban_stats,
        max_coconut_mols=args.max_coconut_mols,
        processes=int(args.processes),
        apply_defaults=apply_defaults,
        **MINE_PARAMS,
    )
    lib_path = out_dir / LIB_NAME
    blob = json.dumps(lib, separators=(",", ":"), sort_keys=False).encode("utf-8")
    lib_path.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    print(f"Wrote {lib_path} ({len(blob):,} bytes, sha256 {sha})", flush=True)

    by_type: dict[str, list[dict]] = {}
    for t in lib["transforms"]:
        by_type.setdefault(t["type"], []).append(t)
    zero = [0] * len(lib["transforms"][0]["delta"]) if lib["transforms"] else []
    ring_by_op = Counter(t["r1"] for t in by_type.get("ring_edit", []))
    summary = {
        "library_path": str(lib_path),
        "library_bytes": len(blob),
        "library_sha256": sha,
        "version": lib["version"],
        "cut_pattern": lib["cut_pattern"],
        "exact_heavy": lib["exact_heavy"],
        "apply_defaults": lib["apply_defaults"],
        "mine_params": MINE_PARAMS,
        "provenance": lib["provenance"],
        "counts": lib["counts"],
        "ring_edit_env_keys_by_op": dict(ring_by_op),
        "casmi_files_read": 0,
        "top_20_delta0_swaps": [t for t in by_type.get("r_swap", []) if t["delta"] == zero][:20],
        "top_20_nonzero_r_swaps": [t for t in by_type.get("r_swap", []) if t["delta"] != zero][:20],
        "top_20_h_adds": by_type.get("h_add", [])[:20],
        "top_20_r_dels": by_type.get("r_del", [])[:20],
        "top_30_ring_edits": by_type.get("ring_edit", [])[:30],
        "top_20_two_cut": by_type.get("two_cut", [])[:20],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (RES_DIR / "mmp_v2_library_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("counts", "ring_edit_env_keys_by_op", "elapsed_sec")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
