"""Live parity / anchor inputs: a subset of `dev_2_3` molecules as stand-alone ranking-stage inputs (CPU, 0 CU).

For each chosen molecule of Enveda natural products / TIMS Bench plant standards (and optionally GNPS timsTOF stress),
writes one input tree per condition under build/w16_c3_sub1_live/dev_<tag>/<condition>/:
  formula_to_isomer/{candidates,molecules,formulas}.parquet + record.json, spectra.parquet, hide_noref.parquet
from the main checkout's evaluation runs (`up_to_3_spectra`, the view the dev04 cube and the offline placer episodes
were built from), restricted to the cube's rows with the cube's Fix 3 formula LLR (NaN -> 0), as the offline replay
ranks them. Conditions:
  A_noref   the candidates as they are; every reference spectrum of the molecule hidden (`hide_noref`);
  B_tier3a  as A_noref, with the answer's keys (the offline episode's `excluded_json`) deleted from the candidates:
            the live emulation of the offline Class 3A condition (the answer is not in the database).
Each tree also gets `emulate.json` for the two-hop generator's parity runs (`live_twohop.py`, `emulate_file`): the
answer kept out of the parents, and (B_tier3a) the deleted keys out of the index's known set.

Molecules come only from the offline placer's `dev_2_3` episode table (folds 0-4, `is_dev04`; no `sealed_1_3`, no
CASMI, no external check), and every evaluation-run read is filtered to them. The answer keys are used only to delete
rows (the condition), never as a ranking input.

    .venv/bin/python -I pipeline/results/w16_c3_sub1_live/make_dev_subset.py --tag p8 --n-enveda 5 --n-tims 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402

OFFLINE = Path("/home/dean/mass-spec-4-045659-w16-big1c-c3-placer/build/w16_big1c_c3_placer")
DATASETS = {"enveda": "enveda_natural_products", "tims": "timsbench_plant_standards", "gnps": "gnps_timstof_stress"}
CONDITIONS = ("A_noref", "B_tier3a")


def answers_ik14(ds: str) -> dict[str, list[str]]:
    """molecule_id -> [answer ik14] from the dataset's answers table (dev datasets only; never CASMI)."""
    a = pd.read_parquet(catalog.entry(ds)["answers"], columns=["case_id", "plain_ik14"])
    return {str(m): [str(k)] for m, k in zip(a.case_id, a.plain_ik14)}


def stratified(q: pd.DataFrame, ds: str, n: int, must: list[str], seed: int = 20261208) -> list[str]:
    """`must` first, then half Class 3 molecules (B_tier3a truth among the generated rows), half the rest, each
    drawn with a fixed seed."""
    b = q[(q.dataset == ds) & (q.condition == "B_tier3a")]
    c3 = sorted(set(b.loc[b.truth_in_novel.astype(bool), "molecule_id"]) - set(must))
    rest = sorted(set(q.loc[q.dataset == ds, "molecule_id"]) - set(c3) - set(must))
    rng = np.random.default_rng(seed)
    k = max(0, n - len(must))
    k3 = min(len(c3), (k + 1) // 2)
    out = list(must) + list(rng.choice(c3, k3, replace=False)) + list(rng.choice(rest, min(len(rest), k - k3), replace=False))
    return [str(x) for x in out]


def pick(q: pd.DataFrame, ds: str, n: int, ids: list[str] | None) -> list[str]:
    if ids:
        known = set(pd.read_parquet(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra/formula_to_isomer/molecules.parquet",
                                    columns=["molecule_id"]).molecule_id)
        return [m for m in ids if m in known]
    b = q[(q.dataset == ds) & (q.condition == "B_tier3a")]
    a = q[(q.dataset == ds) & (q.condition == "A_noref")]
    first = sorted(b.loc[b.truth_in_novel.astype(bool), "molecule_id"])
    rest = sorted(set(a.loc[a.n_novel > 0, "molecule_id"]) - set(first))
    return (first[: (n + 1) // 2] + rest)[:n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p8")
    ap.add_argument("--n-enveda", type=int, default=5)
    ap.add_argument("--n-tims", type=int, default=3)
    ap.add_argument("--n-gnps", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="every dev_2_3 molecule of the chosen datasets with n > 0")
    ap.add_argument("--ids", default="", help="comma-separated molecule ids (overrides the pick)")
    ap.add_argument("--all-tims", action="store_true", help="all 17 TIMS Bench molecules (answers table for those "
                    "outside the offline episode set)")
    ap.add_argument("--stratified-enveda", type=int, default=0, help="seeded stratified Enveda pick of this size")
    ap.add_argument("--must", default="", help="comma-separated Enveda ids always in the stratified pick")
    ap.add_argument("--emulate-only", action="store_true", help="write only each tree's emulate.json")
    a = ap.parse_args(argv)
    q = pd.read_parquet(OFFLINE / "queries_p2_reach.parquet",
                        columns=["dataset", "molecule_id", "condition", "truth_in_novel", "n_novel", "excluded_json",
                                 "truth_json", "fold"])
    assert q.fold.astype(str).isin(["0", "1", "2", "3", "4"]).all()
    ids = [x for x in a.ids.split(",") if x]
    chosen: dict[str, list[str]] = {}
    for short, n in (("enveda", a.n_enveda), ("tims", a.n_tims), ("gnps", a.n_gnps)):
        if n <= 0 and not a.all:
            continue
        ds = DATASETS[short]
        chosen[ds] = (sorted(set(q.loc[q.dataset == ds, "molecule_id"])) if a.all and n > 0 else pick(q, ds, n, ids))
        if short == "tims" and a.all_tims:
            chosen[ds] = pick(q, ds, 0, sorted(answers_ik14(ds)))  # the 17 of the evaluation run
        if short == "enveda" and a.stratified_enveda:
            chosen[ds] = stratified(q, ds, a.stratified_enveda, [x for x in a.must.split(",") if x])
    out_root = OUT / "w16_c3_sub1_live" / f"dev_{a.tag}"
    manifest = {"tag": a.tag, "molecules": chosen, "conditions": list(CONDITIONS), "trees": {}}
    for ds, mids in chosen.items():
        if not mids:
            continue
        src = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flt = [("molecule_id", "in", mids)]
        cand = pq.read_table(src / "formula_to_isomer/candidates.parquet", filters=flt).to_pandas()
        # The cube's Fix 3 formula LLR (the current formula stage, `window5_prior_ppm`; NaN -> 0 as the cube replay
        # reads it) replaces the run's legacy LLR, so the trees rank like the cube the offline episodes came from.
        cube = pq.read_table(INPUTS / "dev04_cube/base_candidates.parquet",
                             columns=["dataset", "molecule_id", "key", "formula_llr_fix3", "formula_llr_legacy"],
                             filters=[("dataset", "==", ds), ("molecule_id", "in", mids)]).to_pandas()
        # The cube holds each molecule's Stage-1 rows (the shortlist and its neighbourhood); the offline replay ranks
        # only those, so the trees keep only them too.
        f3 = {(m, k): v for m, k, v in zip(cube.molecule_id.astype(str), cube.key.astype(str), cube.formula_llr_fix3)}
        in_cube = np.array([(m, k) in f3 for m, k in zip(cand.molecule_id.astype(str), cand.key.astype(str))])
        n_full = len(cand)
        cand = cand[in_cube].reset_index(drop=True)
        assert len(cand) == len(cube), (len(cand), len(cube))
        cand["formula_llr"] = np.nan_to_num(np.array([f3[(m, k)] for m, k in zip(cand.molecule_id.astype(str),
                                                                                  cand.key.astype(str))], np.float64), nan=0.0)
        p16 = Path(catalog.entry(ds)["dir"]) / "queries" / "up_to_16_spectra.parquet"
        spec16 = pq.read_table(p16, filters=flt) if p16.is_file() else None
        mols = pq.read_table(src / "formula_to_isomer/molecules.parquet", filters=flt).to_pandas()
        forms = pq.read_table(src / "formula_to_isomer/formulas.parquet", filters=flt).to_pandas()
        spec = pq.read_table(src / "spectra/spectra.parquet", filters=flt)
        hide = pq.read_table(src / "hide_noref.parquet", filters=flt)
        excl = {m: set(json.loads(x)) for m, x in q.loc[(q.dataset == ds) & (q.condition == "B_tier3a"),
                                                         ["molecule_id", "excluded_json"]].itertuples(index=False)}
        truth = {m: sorted(json.loads(x)) for m, x in q.loc[(q.dataset == ds) & (q.condition == "A_noref"),
                                                            ["molecule_id", "truth_json"]].itertuples(index=False)}
        ans = answers_ik14(ds)
        for m in mids:  # molecules outside the offline episode set: the answer's ik14 (= excluded_json offline)
            if m not in truth:
                truth[m] = ans[m]
                excl[m] = set(ans[m])
        manifest.setdefault("outside_offline_set", {})[ds] = sorted(set(mids) - set(q.loc[q.dataset == ds, "molecule_id"]))
        for cond in CONDITIONS:
            d = out_root / cond / ds
            (d / "formula_to_isomer").mkdir(parents=True, exist_ok=True)
            if a.emulate_only:
                emu = {m: {"exclude_parent": truth.get(m, []),
                           "delete_known": sorted(excl.get(m, set())) if cond == "B_tier3a" else []} for m in mids}
                (d / "emulate.json").write_text(json.dumps(emu, indent=1) + "\n")
                continue
            c = cand
            if cond == "B_tier3a":
                drop = cand.apply(lambda r: r["key"] in excl.get(r["molecule_id"], set()), axis=1)
                c = cand[~drop.to_numpy()]
            c = c.reset_index(drop=True)
            m = mols.copy()
            m["n_candidates"] = m["molecule_id"].map(c.groupby("molecule_id").size()).fillna(0).astype(m["n_candidates"].dtype)
            c.to_parquet(d / "formula_to_isomer/candidates.parquet", index=False)
            m.to_parquet(d / "formula_to_isomer/molecules.parquet", index=False)
            forms.to_parquet(d / "formula_to_isomer/formulas.parquet", index=False)
            pq.write_table(spec, d / "spectra.parquet")
            if spec16 is not None:  # the offline W13-C1 (T07) cache's spectra, for the placer's W13-C1 rescoring
                pq.write_table(spec16, d / "spectra_up16.parquet")
            # The ranking stage checks the chain: the record names the subset spectra file (same rows, filtered).
            rec = json.loads((src / "formula_to_isomer/record.json").read_text())
            rec["input"]["spectra_full"], rec["input"]["spectra_sha256_full"] = rec["input"].get("spectra"), rec["input"].get("spectra_sha256")
            rec["input"]["spectra"], rec["input"]["spectra_sha256"] = str(d / "spectra.parquet"), sha256(d / "spectra.parquet")
            (d / "formula_to_isomer/record.json").write_text(json.dumps(rec, indent=1) + "\n")
            pq.write_table(hide, d / "hide_noref.parquet")
            # Two-hop emulation of the offline condition (parity runs only): the answer is never a parent (as in
            # the offline parent retrieval), and B_tier3a takes the deleted keys out of the known set too.
            emu = {m: {"exclude_parent": truth.get(m, []),
                       "delete_known": sorted(excl.get(m, set())) if cond == "B_tier3a" else []} for m in mids}
            (d / "emulate.json").write_text(json.dumps(emu, indent=1) + "\n")
            manifest["trees"][f"{cond}/{ds}"] = {"molecules": len(mids), "candidates": int(len(c)),
                                                 "candidates_before_cube_restriction": int(n_full),
                                                 "deleted_answer_rows": int(len(cand) - len(c))}
    if a.emulate_only:
        return 0
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
