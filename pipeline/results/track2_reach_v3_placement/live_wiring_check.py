"""The wiring check of the kept change: the live isomer-ranking stage run with the new profile and with Reach v2.

`run` runs `pipeline/isomer_rank/stage.py` (the live stage, Condition A: the answer is a candidate) on one evaluation
dataset in `noref` with one profile, from the evaluation runs' own candidates (the 10 ppm formula window of Phase 2 and
of the frozen baselines), into `build/track2_reach_v3_placement/live/<profile>/<dataset>_noref/`. The new profile names
the specialist at its install path in the main checkout; until the merge installs it, `--specialist-dir` passes the copy
in this worktree's `build/` (`--set deep_reach_specialist_dir=...`).

`compare` reads the four runs (Reach v2 and Reach v3, TIMS Bench plant standards and Enveda natural products) and writes
`live_wiring_check.json` here: per dataset (Enveda: folds 0 to 4 only), the generated candidates at place 1, place 1
against the Reach v2 run, generated candidates per molecule, admissions per place, non-finite scores, seconds per
molecule of the deep-reach post-stage, and the agreement of the admissions with the Phase 2 harness given the same
specialist and policy (`harness_dirs` from `shipped_policy_reading.py`, and `live_v1_frozen_reachv2` for Reach v2).

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/live_wiring_check.py run --profile P --dataset D [--specialist-dir DIR]
    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/live_wiring_check.py compare
    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/live_wiring_check.py same

`same` compares the TIMS Bench run of the new profile with the same run made again on the final code (the stage CLI
with `--out build/track2_reach_v3_placement/live_final_code/<profile>/timsbench_plant_standards_noref`) and writes
`live_wiring_check_final_code.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

LIVE_DIR = OUT / "track2_reach_v3_placement" / "live"
EVAL_DIR = OUT / "track2_reach_v3_placement"
V2, V3 = "wave_d_s4_t1a_v2_t1c_reach_v2", "wave_d_s4_t1a_v2_t1c_reach_v3"
DATASETS = ("timsbench_plant_standards", "enveda_natural_products")
CUT = 25
GEN_PREFIXES = ("local_spec_", "deep_reach_")


def run_dir(profile: str, ds: str) -> Path:
    return LIVE_DIR / profile / f"{ds}_noref"


def cmd_run(a: argparse.Namespace) -> int:
    ev = INPUTS / "evaluation_runs" / a.dataset / "up_to_3_spectra"
    out = run_dir(a.profile, a.dataset)
    cmd = [sys.executable, "-I", str(WT / "pipeline" / "isomer_rank" / "stage.py"),
           "--candidates", str(ev / "formula_to_isomer"), "--spectra", str(ev / "spectra"), "--out", str(out),
           "--profile", a.profile, "--hide", str(ev / "hide_noref.parquet"),
           "--processes", str(a.processes), "--threads", str(a.threads)]
    if a.specialist_dir:
        cmd += ["--set", f"deep_reach_specialist_dir={a.specialist_dir}"]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    (out / "wiring_run.json").write_text(json.dumps({"cmd": cmd[1:], "wall_s": round(time.time() - t0, 1)}, indent=1) + "\n")
    return 0


def _is_gen(df: pd.DataFrame) -> np.ndarray:
    return df["source"].astype(str).str.startswith(GEN_PREFIXES).to_numpy()


def _gen_by_mol(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    g = df[_is_gen(df) & (df["rank"] <= CUT)]
    out: dict[str, dict[str, int]] = {}
    for m, k, r in zip(g["molecule_id"].astype(str), g["key"].astype(str), g["rank"].astype(int)):
        out.setdefault(m, {})[k] = r
    return out


def _agreement(live: dict[str, dict[str, int]], ref: dict[str, dict[str, int]], mols: list[str]) -> dict:
    same_keys = same_places = 0
    n_live = n_ref = n_both = 0
    for m in mols:
        a, b = live.get(m, {}), ref.get(m, {})
        n_live += len(a)
        n_ref += len(b)
        n_both += len(set(a) & set(b))
        same_keys += set(a) == set(b)
        same_places += a == b
    return {"molecules": len(mols), "admitted_live": n_live, "admitted_harness": n_ref, "admitted_in_both": n_both,
            "molecules_same_admitted_keys": same_keys, "molecules_same_keys_and_places": same_places}


def cmd_compare(_a: argparse.Namespace) -> int:
    from pipeline.evaluation import dev04_cube as DC

    _, molecules, _, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))
    res: dict[str, dict] = {}
    for ds in DATASETS:
        runs = {p: pq.read_table(run_dir(p, ds) / "ranked.parquet").to_pandas() for p in (V2, V3)}
        recs = {p: json.loads((run_dir(p, ds) / "record.json").read_text(encoding="utf-8")) for p in (V2, V3)}
        mols = sorted({str(m) for m in runs[V2]["molecule_id"]} & {str(m) for m in runs[V3]["molecule_id"]})
        if ds == "enveda_natural_products":
            mols = [m for m in mols if fold.get(m) in ("0", "1", "2", "3", "4")]
        mset = set(mols)
        out: dict[str, dict] = {"molecules": len(mols)}
        top1 = {}
        for p, df in runs.items():
            d = df[df["molecule_id"].astype(str).isin(mset)]
            gen = _is_gen(d)
            top = d[d["rank"] <= CUT]
            gtop = top[_is_gen(top)]
            per_mol = gtop.groupby("molecule_id").size()
            dr = recs[p].get("deep_reach", {})
            n_all = int(recs[p]["deep_reach"].get("n_molecules", 0) or 0) if isinstance(dr, dict) else 0
            top1[p] = {str(m): str(k) for m, k in zip(d.loc[d["rank"] == 1, "molecule_id"], d.loc[d["rank"] == 1, "key"])}
            out[p] = {
                "generated_at_place_1": int(((d["rank"] == 1) & gen).sum()),
                "generated_in_top25": int(len(gtop)),
                "molecules_with_generated": int(len(per_mol)),
                "max_generated_per_molecule": int(per_mol.max()) if len(per_mol) else 0,
                "admissions_per_place": {int(k): int(v) for k, v in gtop["rank"].value_counts().sort_index().items()},
                "non_finite_scores": int((~np.isfinite(d["score"].to_numpy(np.float64))).sum()),
                "generated_with_nonzero_prior": int((d.loc[gen, "prior"].abs() > 0).sum()) if "prior" in d else None,
                "deep_reach_seconds_all_molecules": float(dr.get("seconds", float("nan"))),
                "deep_reach_seconds_per_molecule": round(float(dr.get("seconds", float("nan"))) / max(1, df["molecule_id"].nunique()), 2),
                "stage_total_seconds": float(recs[p].get("timing_s", {}).get("total", float("nan"))),
                "n_molecules_in_run": int(df["molecule_id"].nunique()),
                "deep_reach_policy": dr.get("policy"),
                "specialist_dir": dr.get("specialist_dir"),
                "n_deep_reach_admitted_all_molecules": dr.get("n_admitted"),
                "_n_all": n_all,
            }
            out[p].pop("_n_all")
        out["place_1_identical_v3_vs_v2"] = all(top1[V3].get(m) == top1[V2].get(m) for m in mols)
        out["place_1_differs_molecules"] = sorted(m for m in mols if top1[V3].get(m) != top1[V2].get(m))
        # Agreement with the Phase 2 harness given the same specialist and policy (Condition A, noref).
        for p, hname in ((V2, "live_v1_frozen_reachv2"), (V3, "shipped_production_spec")):
            hp = (EVAL_DIR / "variants" / hname / "cond_a" / "noref" / ds / "ranked.parquet")
            if not hp.is_file():
                hp = EVAL_DIR / "shipped_policy" / hname / "cond_a" / "noref" / ds / "ranked.parquet"
            if hp.is_file():
                h = pq.read_table(hp).to_pandas()
                h = h.rename(columns={"is_generated": "_g"}) if "is_generated" in h else h
                hg = h[h["_g"].fillna(False).astype(bool) & (h["rank"] <= CUT)] if "_g" in h else h.iloc[0:0]
                ref = {}
                for m, k, r in zip(hg["molecule_id"].astype(str), hg["key"].astype(str), hg["rank"].astype(int)):
                    ref.setdefault(m, {})[k] = r
                live = _gen_by_mol(runs[p][runs[p]["molecule_id"].astype(str).isin(mset)])
                hmols = sorted(mset & {str(m) for m in h["molecule_id"]})
                out[p]["agreement_with_harness"] = {"harness_variant": hname, **_agreement(live, ref, hmols),
                                                    "harness_admissions_per_place": {int(k): int(v) for k, v in hg[hg["molecule_id"].astype(str).isin(mset)]["rank"].value_counts().sort_index().items()}}
        res[ds] = out
    checks = {
        "no_generated_at_place_1": all(res[ds][V3]["generated_at_place_1"] == 0 for ds in DATASETS),
        "place_1_identical_to_reach_v2": all(res[ds]["place_1_identical_v3_vs_v2"] for ds in DATASETS),
        "at_most_2_generated_per_molecule": all(res[ds][V3]["max_generated_per_molecule"] <= 2 for ds in DATASETS),
        "no_non_finite_score": all(res[ds][p]["non_finite_scores"] == 0 for ds in DATASETS for p in (V2, V3)),
    }
    payload = {"checks": checks, "all_passed": all(checks.values()), "datasets": res,
               "note": "Condition A (answer present), noref; candidates from the evaluation runs (10 ppm window); Enveda reported on folds 0 to 4."}
    (HERE / "live_wiring_check.json").write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(checks), "all_passed:", payload["all_passed"])
    return 0 if payload["all_passed"] else 1


def cmd_same(_a: argparse.Namespace) -> int:
    """The TIMS Bench run of the new profile, made again on the final code, against the run of `compare`."""
    first = run_dir(V3, "timsbench_plant_standards")
    final = OUT / "track2_reach_v3_placement" / "live_final_code" / V3 / "timsbench_plant_standards_noref"
    ra, rb = (pq.read_table(d / "ranked.parquet").to_pandas() for d in (first, final))
    da, db = (json.loads((d / "record.json").read_text(encoding="utf-8"))["deep_reach"] for d in (first, final))
    out = {"first": str(first.relative_to(OUT)), "final_code": str(final.relative_to(OUT)), "rows": [len(ra), len(rb)],
           "ranked_identical": bool(list(ra.columns) == list(rb.columns) and ra.equals(rb)),
           "deep_reach_record_differences_besides_seconds": sorted(k for k in set(da) | set(db) if k != "seconds" and da.get(k) != db.get(k))}
    (HERE / "live_wiring_check_final_code.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out))
    return 0 if out["ranked_identical"] and not out["deep_reach_record_differences_besides_seconds"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--profile", required=True, choices=(V2, V3))
    r.add_argument("--dataset", required=True, choices=DATASETS)
    r.add_argument("--specialist-dir", default=None)
    r.add_argument("--processes", type=int, default=3)
    r.add_argument("--threads", type=int, default=1)
    sub.add_parser("compare")
    sub.add_parser("same")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "compare": cmd_compare, "same": cmd_same}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
