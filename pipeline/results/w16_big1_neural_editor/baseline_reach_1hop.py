"""Baseline: does the shipped 1-hop Reach live pool (condition B, `noref`) contain the answer, per editor query?

Uses the W14 T03 M1 helper `compute_strict_tier3b_live_filter` unchanged (answer-out = Class 3A; strict Tier 3B
cluster-out with `strict_tier3b=True` = Class 3B), on the editor's 1,242 queries. Writes
`build/w16_big1_neural_editor/baseline_reach_1hop.parquet` (dataset, molecule_id, reach_hit_3a, reach_hit_3b) and
`baseline_reach_1hop.json` here.

Read boundary: the helper loads the whole dev04 cube (`DC.load_cube`) and whole live-pool tables. Here both are
replaced, for this process only, by readers with read-time predicates on the dev fold 0-4 molecule IDs (the cube's
`is_dev04` rows), so no external-check or other non-dev row is read. The first Phase-0 run (commit 4262bd04) used the
unfiltered loaders; `--check-against` compares this run's per-query hits with that saved table.

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1_neural_editor/baseline_reach_1hop.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.neural_editor import common as C
from pipeline.results.w14_t03_diag_funnel_m1_m2_m10 import m1_common as M1


def _id_filter(ids_by_ds: dict[str, list[str]], datasets) -> list[list[tuple]]:
    return [[("dataset", "==", ds), ("molecule_id", "in", ids_by_ds[ds])] for ds in datasets if ids_by_ds.get(ds)]


def filtered_load_cube(ids_by_ds: dict[str, list[str]]):
    """`DC.load_cube` with read-time predicates: dev fold 0-4 molecules only. Base and channel tables are row-aligned
    files filtered by the same predicate, so their alignment is kept."""

    def load_cube(cube_dir=None, *, channels=None, verify_hashes=False):
        cdir = DC.resolve_cube_dir(cube_dir)
        manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        DC.assert_no_casmi(manifest.get("datasets", ()))
        mols = pq.read_table(cdir / "molecules.parquet",
                             filters=[("is_dev04", "==", True), ("fold", "in", list(C.DEV_FOLDS))]).to_pandas()
        flt = _id_filter(ids_by_ds, sorted(ids_by_ds))
        base = pq.read_table(cdir / "base_candidates.parquet", filters=flt).to_pandas()
        avail = manifest.get("channels", {})
        chans = {}
        for cname in (list(avail) if channels is None else list(channels)):
            ch = pq.read_table(DC._check_within_dir(cdir, cdir / avail[cname]["path"]), filters=flt).to_pandas()
            if len(ch) != len(base) or not (ch["key"].astype(str).to_numpy() == base["key"].astype(str).to_numpy()).all():
                raise ValueError(f"channel {cname} lost row alignment under the filter")
            chans[cname] = ch
        assert mols["fold"].astype(str).isin(C.DEV_FOLDS).all()
        return manifest, mols, base, chans

    return load_cube


class _FilteredPQ:
    """Stands in for `pyarrow.parquet` inside the helper: live-pool reads get a molecule-ID predicate."""

    def __init__(self, ids: list[str]):
        self._ids = ids

    def read_table(self, path, *args, **kwargs):
        # Per-molecule tables (live pools) get the predicate; key -> SMILES lookup tables have no molecule rows.
        if "filters" not in kwargs and "molecule_id" in pq.read_schema(path).names:
            kwargs["filters"] = [("molecule_id", "in", self._ids)]
        return pq.read_table(path, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(pq, name)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-against", type=Path, default=None, help="saved per-query table to compare with")
    a = ap.parse_args(argv)
    t0 = time.time()
    q = C.load_query_set()
    datasets = sorted(q["dataset"].unique().tolist())
    for ds in datasets:
        C.assert_allowed_dataset(ds)
    ids_by_ds = C.dev04_ids_by_dataset()
    targets = pd.DataFrame({
        "molecule_id": q["molecule_id"], "answer_smiles": q["truth_smiles"],
        "truth_ik14_csv": [",".join(t) for t in q["truth_ik14"]],
    })
    DC.load_cube = filtered_load_cube(ids_by_ds)  # this process only; the helper calls DC.load_cube itself
    M1.pq = _FilteredPQ(sorted({m for ds in datasets for m in ids_by_ds.get(ds, [])}))
    _, _, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth_keys = {m: set(k) | set(i) for m, k, i in zip(q["molecule_id"], q["truth_keys"], q["truth_ik14"])}
    ao, co, _ = M1.compute_strict_tier3b_live_filter(datasets, targets, base, truth_keys)
    out = q[["dataset", "molecule_id", "in_dev_2_3", "in_enveda_tims_0_4"]].copy()
    out["reach_hit_3a"] = out["molecule_id"].isin(ao)
    out["reach_hit_3b"] = out["molecule_id"].isin(co)
    summ = {"seconds": round(time.time() - t0, 1), "casmi_files_read": 0, "read_time_dev04_filters": True}
    if a.check_against is not None:
        old = pd.read_parquet(a.check_against)
        m = out.merge(old, on=["dataset", "molecule_id"], suffixes=("", "_old"))
        summ["check_against"] = {"rows": int(len(m)), "rows_expected": int(len(out)),
                                 "same_3a": bool((m["reach_hit_3a"] == m["reach_hit_3a_old"]).all()),
                                 "same_3b": bool((m["reach_hit_3b"] == m["reach_hit_3b_old"]).all())}
    out.to_parquet(C.WORK / "baseline_reach_1hop.parquet", index=False)
    for name, msk in (("boardsim_dev_2_3", out["in_dev_2_3"]), ("enveda_0_4", out["dataset"] == C.ENVEDA),
                      ("timsbench_0_4", out["dataset"] == C.TIMSBENCH)):
        s = out[msk]
        summ[name] = {"n": int(len(s)), "reach_hit_3a": round(float(s["reach_hit_3a"].mean()), 4),
                      "reach_hit_3b": round(float(s["reach_hit_3b"].mean()), 4),
                      "n_reach_hit_3a": int(s["reach_hit_3a"].sum()), "n_reach_hit_3b": int(s["reach_hit_3b"].sum())}
    (Path(__file__).parent / "baseline_reach_1hop.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
