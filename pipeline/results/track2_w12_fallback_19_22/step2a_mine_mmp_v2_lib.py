"""Step 2a (0-CU): Mine leak-free COCONUT 2.0 `mmp_edit` v2 library into worktree build/
using exact Idea #19 `MINE_PARAMS`. Zero writes to main/build/ or archived result dirs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.paths import OUT

WORK_DIR = OUT / "track2_w12_fallback_19_22"
LIB_PATH = WORK_DIR / "coconut_mmp_lib_v2.json"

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
    ap.add_argument("--processes", type=int, default=min(20, max(4, int(os.environ.get("SWARM_MAX_CORES", "20")))))
    args = ap.parse_args()

    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if LIB_PATH.is_file():
        print(f"Already exists: {LIB_PATH} ({LIB_PATH.stat().st_size:,} bytes)", flush=True)
        return 0

    banned, ban_stats = MEG.collect_banned_keys()
    assert ban_stats["casmi_files_read"] == 0
    print(f"[{time.strftime('%H:%M:%S')}] Mining coconut_mmp_lib_v2.json with {args.processes} procs (banned={len(banned):,})...", flush=True)
    lib = MEG.mine_coconut_mmp_library(
        banned_keys=banned,
        ban_stats=ban_stats,
        processes=int(args.processes),
        apply_defaults=asdict(MEG.MMPApplyConfig()),
        **MINE_PARAMS,
    )
    blob = json.dumps(lib, separators=(",", ":"), sort_keys=False).encode("utf-8")
    tmp = LIB_PATH.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(LIB_PATH)
    sha = hashlib.sha256(blob).hexdigest()
    print(
        f"[{time.strftime('%H:%M:%S')}] Wrote {LIB_PATH} ({len(blob):,} bytes, sha256={sha}, "
        f"counts={lib['counts']}, elapsed={time.time() - t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
