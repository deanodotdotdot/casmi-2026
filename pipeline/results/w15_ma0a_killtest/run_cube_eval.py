"""MA-0A full-stack dev04 cube readings (strict fold 0..4 path + official judge.py receipts), 0 CU.

All readings are paired, molecule by molecule, against the exact `w14_full` cube stack with the shipped T07 cache
(`cube_hook.apply_ma0a` defaults: t1a_v2_t1c + T08 mol_top1_pubchem 0.02/0.35 + T27, locked on the pure spectral
term `extract_shortlist_spectral_base`, MA0A_SPBASE=fix3), 10,000-resample bootstrap.

  A1  no-GLACIER route (#102): nested out-of-fold choice of `w_no_glacier` over the grid below, on the 4 other folds
      (objective: mean MRR@25 of the fold's no-GLACIER molecules over noref/twins/nolib; ties keep T08).
  A2  pooling variants b / c / d (from `build_variants.py`) and the full-stack oracle `d_oracle_stack` (per molecule the
      best final rank over a_flat and view_00..view_15) through the same stack, paired against `a_flat` (flat
      pooling rebuilt from the same per-view scores); `a_flat` vs the shipped T07 cache is reported as rebuild noise.
  A3  view-depth variants v3 / v6 / v9 against `a_flat` (= all views) and against v3.

Writes `cube_readings.json` and official `judge_*.json` receipts (judge.py cube --tier dev04 --hook ..., run through
`judge_dev_only.py` so the judge's own cube reads keep only folds 0..4). `--judge-only` redoes only the receipts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w15_ma0a_killtest import ma0a_eval as E  # noqa: E402
from pipeline.results.w15_ma0a_killtest import read_guard  # noqa: E402

RES = Path(__file__).resolve().parent
VAR = OUT / "w15_ma0a_killtest" / "variants"
GRID: list[float | None] = [None, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00]
A2 = ["b_formate_equal", "c_rel_h1", "c_rel_both", "d_oracle", "d_oracle_single", "d_maxv"]
A3 = ["v3", "v6", "v9"]
HOOK = "pipeline.results.w15_ma0a_killtest.cube_hook:apply_ma0a"


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ov(scores: str | None = None, w_ng: float | None = None, by_fold: dict | None = None) -> dict[str, str | None]:
    return {
        "MA0A_SCORES_PARQUET": str(VAR / f"{scores}.parquet") if scores else None,
        "MA0A_W_NOGLACIER": None if w_ng is None else repr(float(w_ng)),
        "MA0A_W_NOGLACIER_BY_FOLD": json.dumps(by_fold) if by_fold else None,
        "MA0A_W_BASE": "0.02", "MA0A_W_PUB": "0.35", "MA0A_H1_FRAC": "0.25", "MA0A_ENABLE_T27": "1", "MA0A_SPBASE": "fix3",
    }


def run_judge(tag: str, overrides: dict[str, str | None]) -> dict[str, Any]:
    envv = os.environ.copy()
    for k, v in overrides.items():
        if v is None:
            envv.pop(k, None)
        else:
            envv[k] = v
    envv["OMP_NUM_THREADS"] = "1"
    out = RES / f"judge_{tag}_dev04.json"
    # judge_dev_only.py: judge.py in its own process with every cube read limited to folds 0..4 inside the read
    cmd = [str(ROOT / ".venv/bin/python"), "-I", str(RES / "judge_dev_only.py"), "cube", "--tier", "dev04",
           "--baseline", "wave_d_s4_t1a", "--preset", "wave_d_s4_t1a", "--hook", HOOK, "--boot", "2000", "--no-log",
           "--out-json", str(out)]
    cp = subprocess.run(cmd, env=envv, capture_output=True, text=True, check=False)
    if cp.returncode != 0:
        raise RuntimeError(f"judge failed for {tag}: {cp.stderr[-2000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def judge_receipts(chosen: dict) -> dict[str, Any]:
    receipts: dict[str, Any] = {}
    jobs = {"w14_full_t07": ov(), "A1_oof": ov(None, None, {f: chosen[f] for f in E.DEV_FOLDS}),
            **{n: ov(n) for n in ["a_flat"] + A2 + A3}}
    for tag, o in jobs.items():
        j = run_judge(tag, o)
        guard = json.loads((RES / f"judge_{tag}_dev04.json.guard.json").read_text(encoding="utf-8"))
        receipts[tag] = {"file": f"judge_{tag}_dev04.json", "verdict": j["verdict"], "guard_cube_reads": guard["cube_reads"],
                         "noref": {s: j["report"]["noref"][s].get("variant") for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "np_0_4", "dev_pubchem_only", "dev_0_4")}}
        _log(f"judge {tag}: {receipts[tag]['noref']}")
    return receipts


def main() -> int:
    t0 = time.monotonic()
    read_guard.install()  # fold 0..4 molecule ids pushed into every parquet read of this process; trace saved
    if "--judge-only" in sys.argv:
        rec = json.loads((RES / "cube_readings.json").read_text(encoding="utf-8"))
        rec["judge_receipts"] = judge_receipts(rec["A1"]["chosen_w_by_outer_fold"])
        (RES / "cube_readings.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        _log(f"receipts rewritten in {time.monotonic() - t0:.1f}s")
        return 0
    cube = E.load_cube_dev04()
    mols = cube[0]
    masks = E.slice_masks(mols)
    folds = mols["fold"].astype(str).to_numpy()
    base_cands = cube[1]
    sl = base_cands[base_cands["in_shortlist"].astype(bool)]
    hg = sl.groupby(["dataset", "molecule_id"])["has_glacier"].any()
    ng_pairs = {k for k, v in hg.items() if not v}
    ng_mask = np.array([(d, m) in ng_pairs for d, m in zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str))])
    out: dict[str, Any] = {"schema": "w15_ma0a_cube/v1", "locks": E.LOCKS, "stack": "w14_full dev04 cube form: wave_d_s4_t1a + t1a_v2_t1c + T07 W13-C1 + T08 mol_top1_pubchem (w_base 0.02, w_pub 0.35, h1_frac 0.25, stdR 1.0) + T27 extlib gap-fill"}

    _log("baseline (shipped T07 cache)")
    pm_base = E.score_variant(cube, ov())
    from pipeline.results.w15_ma0a_killtest import cube_hook as H
    t08_w_ng: dict[str, float] = {}
    for k, st in H.LAST_STATS.items():
        if k.endswith(":noref"):
            t08_w_ng.update(st.get("t08_weight_no_glacier", {}))
    pm_aflat = E.score_variant(cube, ov("a_flat"))
    same = {m: bool(np.array_equal(pm_base[f"rr_{m}"].to_numpy(), pm_aflat[f"rr_{m}"].to_numpy(), equal_nan=True)) for m in E.MODES}
    out["a_flat_vs_t07_identical_rr"] = same
    out["baseline_means"] = {m: {s: float(np.nan_to_num(pm_base[f"rr_{m}"].to_numpy())[masks[s]].mean()) for s in E.REPORT_SLICES} for m in E.MODES}
    _log(f"a_flat == T07 per-molecule: {same}; baseline noref enveda {out['baseline_means']['noref']['enveda_0_4']:.6f}")

    # ---------------- A1 ----------------
    ng_info = mols.loc[ng_mask, ["dataset", "adducts_csv", "regime", "fold"]]
    a1: dict[str, Any] = {
        "n_no_glacier": int(ng_mask.sum()),
        "by_dataset": ng_info["dataset"].value_counts().to_dict(),
        "by_adducts": ng_info["adducts_csv"].value_counts().to_dict(),
        "by_regime": ng_info["regime"].value_counts().to_dict(),
        "by_fold": ng_info["fold"].astype(str).value_counts().to_dict(),
        "t08_weight_noref_by_molecule": t08_w_ng,
        "n_t08_w_pub": int(sum(1 for w in t08_w_ng.values() if w == 0.35)),
        "n_t08_w_base": int(sum(1 for w in t08_w_ng.values() if w == 0.02)),
        "comparison_to_t11_focused_arm": {
            "t11": "graveyard #107, pipeline/results/w14_t11_regime_nak_slot: pre-T07 scores (w13c1_v2_dev04_scores.parquet), baseline wave_d_s4_t1a_v2_t1c with uniform w=0.015, grid {0.10..0.50}, augment_iceberg",
            "here": "T07 scores, baseline w14_full cube form (T08 0.02/0.35 + T27), one pre-declared grid GRID (declared before any reading), one nested-OOF reading; no h1_frac search",
        },
        "grid": [("T08" if w is None else w) for w in GRID],
    }
    pm_grid = {}
    for w in GRID:
        pm_grid["T08" if w is None else w] = pm_base if w is None else E.score_variant(cube, ov(None, w))
    # untouched check: has_glacier molecules identical for every grid point
    a1["has_glacier_untouched"] = all(
        np.array_equal(pm_grid[k][f"rr_{m}"].to_numpy()[~ng_mask], pm_base[f"rr_{m}"].to_numpy()[~ng_mask], equal_nan=True)
        for k in pm_grid for m in E.MODES)
    grid_means = {str(k): {m: float(np.nan_to_num(pm[f"rr_{m}"].to_numpy())[ng_mask].mean()) for m in E.MODES} for k, pm in pm_grid.items()}
    a1["no_glacier_mrr_by_grid_in_sample"] = grid_means
    chosen: dict[str, Any] = {}
    for f in E.DEV_FOLDS:
        tr = ng_mask & (folds != f)
        best_k, best_v = "T08", -1.0
        for k, pm in pm_grid.items():
            v = float(np.mean([np.nan_to_num(pm[f"rr_{m}"].to_numpy())[tr].mean() for m in E.MODES]))
            if v > best_v + 1e-12:
                best_k, best_v = k, v
        chosen[f] = None if best_k == "T08" else float(best_k)
    a1["chosen_w_by_outer_fold"] = chosen
    oof = {}
    for m in E.MODES:
        arr = pm_base[f"rr_{m}"].to_numpy().copy()
        for f in E.DEV_FOLDS:
            k = "T08" if chosen[f] is None else chosen[f]
            sel = folds == f
            arr[sel] = pm_grid[k][f"rr_{m}"].to_numpy()[sel]
        oof[f"rr_{m}"] = arr
    import pandas as pd
    pm_oof = pd.DataFrame(oof, index=pm_base.index)
    masks_ng = {**masks, "no_glacier": ng_mask}
    a1["oof_vs_w14_full"] = {}
    for m in E.MODES:
        rb = pm_base[f"rr_{m}"].to_numpy()
        rv = pm_oof[f"rr_{m}"].to_numpy()
        a1["oof_vs_w14_full"][m] = {s: E.paired(rb[masks_ng[s]], rv[masks_ng[s]])
                                    for s in (*E.REPORT_SLICES, "no_glacier")}
    out["A1"] = a1
    _log(f"A1 chosen {chosen}; noref no_glacier {a1['oof_vs_w14_full']['noref']['no_glacier']['diff']:+.6f} {a1['oof_vs_w14_full']['noref']['no_glacier']['ci95']}")

    # ---------------- A2 ----------------
    a2: dict[str, Any] = {}
    pms: dict[str, Any] = {"a_flat": pm_aflat}
    for name in A2 + A3:
        pms[name] = E.score_variant(cube, ov(name))
    # Primary comparison: against a_flat (the same per-view decomposition, flat pooling), so only pooling differs.
    # a_flat vs the shipped T07 cache is the rebuild noise (float32 cache vs recomputed means; ties may flip).
    a2["_a_flat_vs_t07_rebuild_noise"] = E.compare_cube(mols, pm_base, pm_aflat)
    for name in A2:
        a2[name] = E.compare_cube(mols, pm_aflat, pms[name])
        a2[name]["_vs_t07_cache"] = {m: {s: E.paired(pm_base[f"rr_{m}"].to_numpy()[masks[s]], pms[name][f"rr_{m}"].to_numpy()[masks[s]])
                                         for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_pubchem_only")} for m in E.MODES}
        _log(f"A2 {name:16s} noref enveda {a2[name]['noref']['enveda_0_4']['diff']:+.6f} {a2[name]['noref']['enveda_0_4']['ci95']} np {a2[name]['noref']['np_0_4']['diff']:+.6f} pub {a2[name]['noref']['dev_pubchem_only']['diff']:+.6f}")
    # Full-stack oracle (label-using): per molecule and mode, the best FINAL reciprocal rank over a_flat and each
    # single-view cache view_00..view_15 (view k where the molecule has it, flat otherwise), each run through the
    # whole stack. This bounds every per-molecule choice of one view or flat pooling, judged on the final ranks.
    views = sorted(p.stem for p in VAR.glob("view_*.parquet"))
    pm_views = {v: E.score_variant(cube, ov(v)) for v in views}
    orc = {}
    for m in E.MODES:
        stack = np.vstack([np.nan_to_num(pm_aflat[f"rr_{m}"].to_numpy(), nan=0.0)]
                          + [np.nan_to_num(pm_views[v][f"rr_{m}"].to_numpy(), nan=0.0) for v in views])
        orc[f"rr_{m}"] = stack.max(axis=0)
    pm_orc = pd.DataFrame(orc, index=pm_aflat.index)
    pms["d_oracle_stack"] = pm_orc
    a2["d_oracle_stack"] = E.compare_cube(mols, pm_aflat, pm_orc)
    a2["d_oracle_stack"]["_views"] = views
    _log(f"A2 d_oracle_stack noref enveda {a2['d_oracle_stack']['noref']['enveda_0_4']['diff']:+.6f} {a2['d_oracle_stack']['noref']['enveda_0_4']['ci95']}")
    out["A2"] = a2

    # ---------------- A3 ----------------
    a3: dict[str, Any] = {"vs_all": {}, "vs_v3": {}}
    for name in A3:
        a3["vs_all"][name] = E.compare_cube(mols, pm_aflat, pms[name])
    for name in ("v6", "v9", "a_flat"):
        a3["vs_v3"]["all" if name == "a_flat" else name] = E.compare_cube(mols, pms["v3"], pms[name])
    out["A3"] = a3

    # per-molecule table for reviewers
    pm_tab = pd.DataFrame({"dataset": mols["dataset"].astype(str).to_numpy(), "molecule_id": mols["molecule_id"].astype(str).to_numpy(),
                           "fold": folds, "no_glacier": ng_mask})
    for nm, pm in {"w14_full": pm_base, "A1_oof": pm_oof, **pms}.items():
        for m in E.MODES:
            pm_tab[f"{nm}__rr_{m}"] = pm[f"rr_{m}"].to_numpy()
    pm_tab.to_parquet(OUT / "w15_ma0a_killtest" / "cube_per_mol.parquet", index=False)

    # ---------------- official judge receipts (through judge_dev_only.py) ----------------
    receipts = judge_receipts(chosen)
    out["judge_receipts"] = receipts
    read_guard.dump(RES / "cube_read_trace.json")
    out["read_guard"] = {k: v for k, v in read_guard.summary().items() if k != "paths"}
    out["wall_seconds"] = round(time.monotonic() - t0, 1)
    (RES / "cube_readings.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _log(f"done in {out['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
