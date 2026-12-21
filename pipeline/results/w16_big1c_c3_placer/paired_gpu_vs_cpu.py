"""Paired per-molecule difference of the GPU-feature reading (gpu_phase1) against the CPU-feature reading (cpu_phase0),
full arm, each mode, from the saved OOF probabilities and each outer fold's chosen policy (CPU, no refit).

    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/paired_gpu_vs_cpu.py
    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/paired_gpu_vs_cpu.py \
        cpu_phase0:full cpu_p2_reach:p2_reach paired_reach_order.json      # B minus A, per molecule

A reading is `tag:episodes`; the candidate table is `cands_<episodes>.parquet` (`cands_full_scored.parquet` for
`gpu_phase1`). Both readings cover the same molecules and the same replayed base, so the per-molecule difference of
their new MRR is the paired effect.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.c3_placer import placement as P  # noqa: E402
from pipeline.c3_placer import schema as S  # noqa: E402
from pipeline.c3_placer import train as T  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
W = BAC.BOARD_WEIGHT_PRESETS[BAC.PRIMARY_BOARD_WEIGHT_PRESET]
ANCH = {"enveda_natural_products": "enveda_0_4", "timsbench_plant_standards": "timsbench"}


def load(spec: str) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    tag, eps = spec.split(":")
    q = pd.read_parquet(OUT_DIR / f"queries_{eps}.parquet")
    c = pd.read_parquet(OUT_DIR / f"cands_{eps}.parquet")
    c, _ = EP.check_source_symmetry(q, c)
    q = T.assign_folds(EP.refresh_query_counts(q, c))
    if tag.startswith("gpu_"):  # GPU-feature readings train on the scored table
        c = pd.read_parquet(OUT_DIR / f"cands_{eps}_scored.parquet")
    return tag, q, c


def rows_for(tag: str, c: pd.DataFrame, q: pd.DataFrame) -> dict[str, list[dict]]:
    rep = json.loads((HERE / f"oof_report_{tag}.json").read_text())
    o = pd.read_parquet(OUT_DIR / f"oof_{tag}.parquet")
    o = o[o["arm"] == "full"]
    modes = [m for m in T.SELECT_MODES if m in rep["full"]]  # v1 reports hold the first three only
    res = {"queries": q, "oof_probs": {e: np.array(json.loads(p)) for e, p in zip(o["episode_id"], o["probs"])},
           "oof_admit": dict(zip(o["episode_id"], o["p_admit"])),
           "chosen": {int(f): {m: rep["full"][m]["chosen"][f] for m in modes} for f in rep["full"]["rank4plus"]["chosen"]}}
    return {m: T.apply_chosen(res, c, m) for m in modes}


def main(argv: list[str]) -> int:
    sa, sb, name = argv if argv else ("cpu_phase0:full", "gpu_phase1:full", "paired_gpu_vs_cpu.json")
    ta, qa, ca = load(sa)
    tb, qb, cb = load(sb)
    a, b = rows_for(ta, ca, qa), rows_for(tb, cb, qb)
    tot = sum(W.values())
    out = {}
    for m in [m for m in T.SELECT_MODES if m in a and m in b]:
        ka = {(r["molecule_id"], r["condition"]): r for r in a[m]}
        kb = {(r["molecule_id"], r["condition"]): r for r in b[m]}
        keys = sorted(set(ka) & set(kb))
        mols = sorted({k[0] for k in keys})
        per = {mid: 0.0 for mid in mols}
        clus = {}
        for k in keys:
            per[k[0]] += W[S.COND_TO_STRATUM[k[1]]] / tot * (kb[k]["mrr_new"] - ka[k]["mrr_new"])
            clus[k[0]] = ka[k]["cluster_id"]
        d = np.array([per[x] for x in mols])
        mm, lo, hi = P.paired_cluster_bootstrap(d, [clus[x] for x in mols])
        res = {"weighted_m6_sub1": {"n": len(mols), "diff": mm, "ci95": [lo, hi]}}
        for cond in S.CONDITIONS:
            kk = [k for k in keys if k[1] == cond]
            d = np.array([kb[k]["mrr_new"] - ka[k]["mrr_new"] for k in kk])
            mm, lo, hi = P.paired_cluster_bootstrap(d, [ka[k]["cluster_id"] for k in kk])
            res[cond] = {"n": len(kk), "diff": mm, "ci95": [lo, hi]}
        for ds, name_ in ANCH.items():
            for lab, cond in (("cond_a", "A_noref"), ("cond_b", "B_tier3a"), ("cluster_out", "B_tier3b")):
                kk = [k for k in keys if k[1] == cond and ka[k]["dataset"] == ds]
                d = np.array([kb[k]["mrr_new"] - ka[k]["mrr_new"] for k in kk])
                mm, lo, hi = P.paired_cluster_bootstrap(d, [ka[k]["cluster_id"] for k in kk])
                res[f"{name_}/{lab}"] = {"n": len(kk), "diff": mm, "ci95": [lo, hi]}
        out[m] = res
        print(m, json.dumps({k: (round(v["diff"], 6), [round(x, 4) for x in v["ci95"]]) for k, v in res.items()}))
    (HERE / name).write_text(json.dumps({"a": sa, "b": sb, "b_minus_a": out}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
