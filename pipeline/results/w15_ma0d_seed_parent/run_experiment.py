"""Run one fixed MA-0D treatment against the common nested w14_full baseline."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def monitor_rss():
    while True:
        try:
            line = next(s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmRSS:"))
            rss_kb = int(line.split()[1])
            if rss_kb > 24 * 1024 * 1024:
                print(f"MA-0D RSS guard: {rss_kb} KiB exceeds 24 GiB; terminating", file=sys.stderr, flush=True)
                os._exit(137)
        except (OSError, StopIteration):
            pass
        time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("same", "cross"), required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, choices=range(1, 13), default=6)
    args = ap.parse_args()
    os.environ["MA0D_THREADS"] = str(args.threads)
    threading.Thread(target=monitor_rss, daemon=True).start()
    from pipeline.results.w15_ma0d_seed_parent import run_nested_oof as evaluator
    evaluator.strict_io.install_read_guards()
    from pipeline.results.w15_ma0d_seed_parent.parent_feature_factory import ParentFeatureFactory
    from pipeline.paths import OUT
    evaluator.WORK_DIR = OUT / "w15_ma0d_seed_parent" / f"nested_{args.arm}"
    factory = ParentFeatureFactory(cross_adduct=args.arm == "cross", threads=args.threads)
    argv = ["--tag", args.arm]
    if args.smoke:
        argv.append("--smoke")
    try:
        code = evaluator.main(argv, row_patch_fn=factory, patch_arms=("ma0d",))
        if not args.smoke:
            from pipeline.results.w15_ma0d_seed_parent.audit_parent_coverage import ALLOWED_DATASETS, load_dev_molecules, read_pool
            mols = load_dev_molecules(ALLOWED_DATASETS)
            for ds in ALLOWED_DATASETS:
                mids = mols.loc[mols.dataset == ds, "molecule_id"].astype(str).tolist()
                for mode in ("noref_live", "twins_live", "noref_v3"):
                    pool = read_pool(ds, mode, mids, "B")
                    print("MA-0D exporting raw Condition-B DD", ds, mode, len(pool), "rows", flush=True)
                    for mid, grp in pool.groupby("molecule_id", sort=False):
                        factory(grp.to_dict("records"), dataset=ds, molecule_id=str(mid),
                            context=f"coverage:{mode}:B", parent_exclusions=frozenset())
                    print("MA-0D exported", ds, mode, flush=True)
        return code
    finally:
        factory.write_record(evaluator.RES_DIR / f"parent_feature_record_{args.arm}.json")


if __name__ == "__main__":
    raise SystemExit(main())
