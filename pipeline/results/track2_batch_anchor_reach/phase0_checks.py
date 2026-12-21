"""Checks on phase0_headroom.py's result (Deep Research Idea #23, Phase 0). Writes phase0_checks.json.

  1. The static-parent test is not broken: a query's OWN answer must not be a visible static parent for itself in
     `noref` (the hide list removes the answer's own reference spectra), while it may be in `twins`. Also counts, per
     mode, how many folds 0-4 members' true structures are RefParentIndex parents at all (the dev sets are built from
     library spectra, so nearly all are).
  2. The realistic rescues (c) are really in the Reach v2 Stage-1 pool: for each rescued query (rule lib_or_p90,
     modified cosine >= 0.55), the pool row of the answer key in Condition B, its sources, and whether the pool's
     best parent is the same structure as the batch anchor that produced the answer.
  3. Labels are read only to count.

  NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/track2_batch_anchor_reach/phase0_checks.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase0_headroom", HERE / "phase0_headroom.py")
P0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P0)


def main() -> int:
    from pipeline.evaluation import catalog
    from pipeline.evaluation import judge as J
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank.library_match import read_hide
    from pipeline.isomer_rank.reference import Reference
    from pipeline.paths import INPUTS

    _, molecules, base = P0.load_cube_frames()
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    sp = P0.StaticParents(ref, pidx)

    out: dict = {"check_1_static_parent_test": {}, "check_2_rescues_in_pool": {}}
    for ds in P0.NP_DATASETS:
        mdf = molecules[molecules["dataset"].astype(str) == ds]
        all_mols = sorted(mdf["molecule_id"].astype(str).tolist())
        pos = {m: i for i, m in enumerate(all_mols)}
        dev = [m for m in all_mols if str(mdf.set_index("molecule_id").at[m, "fold"]) != "external_check"]
        truth = J._load_truth_keys([ds], base=base[base["dataset"].astype(str) == ds])
        rec: dict = {"molecules_folds_0_4": len(dev),
                     "true_structure_is_refparent": int(sum(1 for m in dev if truth.get(m, set()) & sp.keyset))}
        for mode in P0.MODES:
            codes, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet",
                                 all_mols, ref)
            hidden = np.sort(codes)
            own_visible = sum(1 for m in dev if any(sp.visible(k, pos[m], hidden) for k in truth.get(m, set())))
            rec[f"{mode}_own_answer_visible_to_itself"] = int(own_visible)
        out["check_1_static_parent_test"][ds] = rec
        _ = catalog

    resc_p = HERE / "phase0_rescues.csv"
    resc = pd.read_csv(resc_p)
    resc = resc[(resc["rule"] == "lib_or_p90") & (np.isclose(resc["link_min"], 0.55))
                & resc["dataset"].isin(P0.NP_DATASETS)]
    for mode in P0.MODES:
        r = resc[resc["mode"] == mode]
        n_q = r["molecule_id"].nunique()
        srcs: Counter = Counter()
        same_parent = 0
        in_pool = 0
        for ds in sorted(r["dataset"].unique()):
            pool = pq.read_table(P0.POOL_DIR / f"{ds}_{mode}_live.parquet").to_pandas()
            pool = pool[pool["condition"] == "B"]
            truth = J._load_truth_keys([ds], base=base[base["dataset"].astype(str) == ds])
            for q, g in r[r["dataset"] == ds].groupby("molecule_id"):
                pr = pool[(pool["molecule_id"] == q) & pool["key"].isin(truth.get(q, set()))]
                if pr.empty:
                    continue
                in_pool += 1
                for s in str(pr.iloc[0]["sources"]).split(","):
                    srcs[s] += 1
                if set(pr["best_parent_key"].astype(str)) & set(g["anchor_key"].astype(str)):
                    same_parent += 1
        out["check_2_rescues_in_pool"][mode] = {
            "rescued_np_queries": int(n_q), "answer_in_pool_B": int(in_pool),
            "pool_best_parent_is_the_anchor_structure": int(same_parent),
            "pool_sources_of_the_answer_row": dict(srcs.most_common()),
        }
    (HERE / "phase0_checks.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
