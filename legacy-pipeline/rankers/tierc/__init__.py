"""Tier C: the GNPS multiplex synthesis libraries' structures in no pool row, as a third pool tier
(results/rankers/tierc/README.md; the probe and the design: results/rankers/class3pool/README.md). Paths only; nothing
heavy is imported here. VARIANT is not registered on main (rankers/tierc/register.py; experiments/tierc.md)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "rankers" / "tierc"  # the branch's build directory of 4 November 2026 (historical: new work writes a
#   private build/lab/ namespace, POLICY.md "Ownership and integration")
RESULTS = ROOT / "results" / "rankers" / "tierc"
PROBE = ROOT / "build" / "rankers" / "class3pool" / "structures_filtered_pool.parquet"  # rankers/class3pool/probe.py's keyed structures
DATASET = BUILD / "kaggle_dataset"  # the Kaggle dataset mass-spec-tierc: the serving table and its manifest
SERVING = DATASET / "tierc.parquet"  # the 72,256 structures in range in no pool row (what the kernel reads)
BENCHMARK = BUILD / "tierc_benchmark.parquet"  # the serving rows plus the 1,204 library-only twins (the benchmark's class 3)
MANIFEST = DATASET / "tierc_manifest.json"
TAG = "tierc"  # the benchmark tables' tag: build/merge/rerank_<table>_top300_tierc.parquet, caches under build/rankers/tierc/
TOP = 300
VARIANT = "merge_rerank_combined3_regroup_top300_poolstruct_tierc"  # P's recipe plus tier C
BASE = "merge_rerank_combined3_regroup_top300_poolstruct"  # P (kernel v16, public 0.404)
BASE_LABEL = "combined3_regroup_top300_poolstruct"
DEV_IDS = BUILD / "dev_ids.txt"  # tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)
