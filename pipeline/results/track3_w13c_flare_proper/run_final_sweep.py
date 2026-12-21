"""Full #304 official dev04_cube sweep (solo FLARE-v1 slot + 5th-ch + 6-ch joint W13-C1+W13-C2) + boardsim_ac.

ZERO CASMI reads (`DC.assert_no_casmi`), exact `stdR == 1.0000`, `0%` prior shrinkage, `weight >= 0`.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/home/dean/mass-spec-exp-w13c-flare-v3-proper")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.track3_w13c_flare_proper.cube_hook import _variance_locked_blend_1d  # noqa: E402
from pipeline.subformula_ranker.scorer import apply_variance_locked_blend as apply_c1_varlock  # noqa: E402

B1_GRID: tuple[float, ...] = (0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.35, 0.50, 0.65, 1.00)
W5_GRID: tuple[float, ...] = (0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.10)
KEY_STRATA: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "np_0_4",
    "np_cho",
    "gnps_0_4",
    "dev_0_4",
    "dev_pubchem_only",
)
W13C1_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
W13C2_SCORES_PQ = ROOT / "build" / "track3_w13c_flare_proper" / "eval_final" / "w13c2_final_dev04_scores.parquet"


def _per_mol_zscore(x: np.ndarray, m: np.ndarray, n_mol: int) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    mf, xf = m[fin], x[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    mu = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    diff = xf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = (cnt >= 2.0) & (sd > 1e-12)
    out[fin] = np.where(ok[mf], diff / np.where(ok[mf], sd[mf], 1.0), 0.0)
    return out


def variance_matched_blend(ref: np.ndarray, new: np.ndarray, m: np.ndarray, n_mol: int, alpha: float) -> np.ndarray:
    z_ref = _per_mol_zscore(ref, m, n_mol)
    z_new = _per_mol_zscore(new, m, n_mol)
    both = np.isfinite(z_ref) & np.isfinite(z_new)
    raw = np.where(both, (1.0 - alpha) * z_ref + alpha * z_new, np.where(np.isfinite(z_ref), z_ref, z_new))
    fin = np.isfinite(raw) & np.isfinite(ref)
    if not fin.any():
        return ref.copy()
    mf = m[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0
    rf = ref[fin]
    r_mean = np.bincount(mf, weights=rf, minlength=n_mol) / np.maximum(cnt, 1.0)
    r_diff = rf - r_mean[mf]
    r_std = np.sqrt(np.maximum(np.bincount(mf, weights=r_diff * r_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))
    xf = raw[fin]
    x_mean = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    x_diff = xf - x_mean[mf]
    x_std = np.sqrt(np.maximum(np.bincount(mf, weights=x_diff * x_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))
    ok = valid & (r_std > 1e-12) & (x_std > 1e-12)
    scale = np.where(ok, r_std / np.where(ok, x_std, 1.0), 1.0)
    matched = np.where(ok[mf], r_mean[mf] + x_diff * scale[mf], rf)
    out = ref.copy()
    out[fin] = matched
    return out


def clone_cube_writable(src_cube: Path, dst_cube: Path) -> Path:
    if dst_cube.exists():
        shutil.rmtree(dst_cube)
    shutil.copytree(src_cube, dst_cube)
    for p in [dst_cube] + list(dst_cube.rglob("*")):
        try:
            p.chmod(p.stat().st_mode | 0o200 | (0o100 if p.is_dir() else 0))
        except OSError:
            pass
    return dst_cube


def compare_two(
    base_pm: pd.DataFrame,
    cand_pm: pd.DataFrame,
    molecules: pd.DataFrame,
    *,
    n_boot: int = 2000,
) -> dict[str, Any]:
    rep = J.compare_per_molecule(
        molecules, base_pm, cand_pm, tier="dev04", modes=("noref", "twins", "nolib"), n_boot=n_boot
    )
    out: dict[str, Any] = {}
    strict_pass = True
    for mode in ("noref", "twins", "nolib"):
        sm = rep[mode]
        out[mode] = {}
        for st in KEY_STRATA:
            if st in sm:
                r = sm[st]
                out[mode][st] = {
                    "diff": round(float(r["diff"]), 4),
                    "ci": [round(float(r["ci95"][0]), 4), round(float(r["ci95"][1]), 4)],
                    "base": round(float(r["base"]), 4),
                    "var": round(float(r["variant"]), 4),
                    "n": int(r["n"]),
                    "better": int(r.get("better", 0)),
                    "worse": int(r.get("worse", 0)),
                }
        if out[mode]["enveda_0_4"]["diff"] < -1e-9 or out[mode]["timsbench"]["diff"] < -1e-9:
            strict_pass = False
    out["strict_pass_env_tims_all3"] = strict_pass
    return out


def fmt_line(tag: str, cmp: dict[str, Any]) -> str:
    nr, tw, nl = cmp["noref"], cmp["twins"], cmp["nolib"]
    p = "PASS" if cmp["strict_pass_env_tims_all3"] else "FAIL"
    return (
        f"{tag:22s} [{p}] "
        f"env={nr['enveda_0_4']['diff']:+.4f}/{tw['enveda_0_4']['diff']:+.4f}/{nl['enveda_0_4']['diff']:+.4f} "
        f"tims={nr['timsbench']['diff']:+.4f}/{tw['timsbench']['diff']:+.4f}/{nl['timsbench']['diff']:+.4f} "
        f"np04={nr['np_0_4']['diff']:+.4f}{nr['np_0_4']['ci']} "
        f"cho={nr['np_cho']['diff']:+.4f} gnps={nr['gnps_0_4']['diff']:+.4f} "
        f"dev={nr['dev_0_4']['diff']:+.4f} pub={nr['dev_pubchem_only']['diff']:+.4f}{nr['dev_pubchem_only']['ci']}"
    )


def main() -> int:
    t0 = time.monotonic()
    eval_dir = W13C2_SCORES_PQ.parent
    DC.assert_no_casmi(list(DC.DEV_DATASETS))
    _, molecules, base, chans = DC.load_cube(
        DEV04_CUBE, channels=["flare_v1_v2", "ranker_ens4", "glacier_v2", "iceberg_backfill", "lib_t1a"]
    )
    sc2 = pq.read_table(W13C2_SCORES_PQ).to_pandas()
    assert len(sc2) == len(base) and (sc2["orig_row"].to_numpy() == base["orig_row"].to_numpy()).all()

    fl1 = chans["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)
    v3_comb = sc2["score_combined"].to_numpy(dtype=np.float64)
    v3_ms = sc2["score_maxsim"].to_numpy(dtype=np.float64)
    mol_keys = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    mol_idx, _ = pd.factorize(mol_keys)
    n_mol = int(mol_idx.max()) + 1

    # Register FLARE-v1 slot blend columns in a writable clone cube
    chan_cols: dict[str, Any] = {
        "dataset": base["dataset"],
        "molecule_id": base["molecule_id"],
        "key": base["key"],
        "orig_row": base["orig_row"],
    }
    for b1 in B1_GRID:
        tag = f"{int(round(b1 * 100)):03d}"
        chan_cols[f"fl1_comb_b{tag}"] = variance_matched_blend(fl1, v3_comb, mol_idx, n_mol, b1).astype(np.float32)
        chan_cols[f"fl1_ms_b{tag}"] = variance_matched_blend(fl1, v3_ms, mol_idx, n_mol, b1).astype(np.float32)

    chans["w13c2_final"] = pd.DataFrame(chan_cols)

    from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
    from pipeline.results.track3_w13c_flare_proper.cube_hook import apply_w13c2_varlock

    spec_t1a = J.preset_arrangement("wave_d_s4_t1a", cube_dir=DEV04_CUBE)

    # Baseline 1: wave_d_s4_t1a_v2_t1c
    print("[1/4] Scoring baseline wave_d_s4_t1a_v2_t1c & baseline + W13-C1 v2 (w=0.015, h1=0.25)...", flush=True)
    res_t1c = J.score_arrangement_on_cube(
        molecules, base, chans, spec_t1a, tier="dev04", modes=("noref", "twins", "nolib"), hook=apply_t1a_v2_t1c, cube_dir=DEV04_CUBE
    )

    os.environ["W13C1_SCORES_PARQUET"] = str(W13C1_SCORES_PQ)
    os.environ["W13C1_WEIGHT"] = "0.015"
    os.environ["W13C1_H1_FRAC"] = "0.25"
    os.environ["W13C2_SCORES_PARQUET"] = str(W13C2_SCORES_PQ)
    os.environ["W13C2_WEIGHT"] = "0.0"
    res_c1 = J.score_arrangement_on_cube(
        molecules, base, chans, spec_t1a, tier="dev04", modes=("noref", "twins", "nolib"), hook=apply_w13c2_varlock, cube_dir=DEV04_CUBE
    )
    cmp_c1 = compare_two(res_t1c, res_c1, molecules)
    print(fmt_line("W13-C1_v2 (w=0.015)", cmp_c1), flush=True)

    # (a1) Solo W13-C2 in FLARE v1 slot on wave_d_s4_t1a_v2_t1c
    print("\n[2/4] Solo W13-C2 in FLARE-v1 slot (combined & maxsim) vs wave_d_s4_t1a_v2_t1c:", flush=True)
    solo_fl1: dict[str, Any] = {}
    for mode_tag in ("comb", "ms"):
        for b1 in B1_GRID:
            btag = f"{int(round(b1 * 100)):03d}"
            vname = f"fl1_{mode_tag}_b{btag}"
            sp = {**spec_t1a, "flare_v1_col": ["w13c2_final", vname]}
            r = J.score_arrangement_on_cube(
                molecules, base, chans, sp, tier="dev04", modes=("noref", "twins", "nolib"), hook=apply_t1a_v2_t1c, cube_dir=DEV04_CUBE
            )
            cmp = compare_two(res_t1c, r, molecules)
            solo_fl1[vname] = cmp
            print(fmt_line(vname, cmp), flush=True)

    # (a2) Solo W13-C2 as 5th channel into sp_sl on wave_d_s4_t1a_v2_t1c
    print("\n[3/4] Solo W13-C2 as 5th spectral channel (combined & maxsim) vs wave_d_s4_t1a_v2_t1c:", flush=True)
    solo_5ch: dict[str, Any] = {}
    os.environ["W13C1_WEIGHT"] = "0.0"
    for mode_tag, c2_mode in (("comb", "combined"), ("ms", "maxsim")):
        os.environ["W13C2_MODE"] = c2_mode
        for w in W5_GRID:
            os.environ["W13C2_WEIGHT"] = str(w)
            vname = f"ch5_{mode_tag}_w{int(round(w * 1000)):03d}"
            r = J.score_arrangement_on_cube(
                molecules, base, chans, spec_t1a, tier="dev04", modes=("noref", "twins", "nolib"), hook=apply_w13c2_varlock, cube_dir=DEV04_CUBE
            )
            cmp = compare_two(res_t1c, r, molecules)
            solo_5ch[vname] = cmp
            print(fmt_line(vname, cmp), flush=True)

    # Pick best strictly-PASS solo configs (highest np_0_4 + dev_pubchem_only + dev_0_4 noref among strict_pass)
    def _rank_key(item):
        _, c = item
        return (
            1 if c["strict_pass_env_tims_all3"] else 0,
            c["noref"]["np_0_4"]["diff"] + 0.5 * c["noref"]["dev_pubchem_only"]["diff"] + 0.5 * c["noref"]["dev_0_4"]["diff"],
        )

    best_fl1_name, best_fl1_cmp = max(solo_fl1.items(), key=_rank_key)
    best_5ch_name, best_5ch_cmp = max(solo_5ch.items(), key=_rank_key)
    print(f"\nBest strict-PASS solo FL1: {best_fl1_name} (PASS={best_fl1_cmp['strict_pass_env_tims_all3']})", flush=True)
    print(f"Best strict-PASS solo 5CH: {best_5ch_name} (PASS={best_5ch_cmp['strict_pass_env_tims_all3']})", flush=True)

    # (b) 6-channel joint: W13-C1 v2 (w=0.015, h1=0.25) + W13-C2 (both FL1-slot candidates AND 5CH candidates)
    print("\n[4/4] 6-channel joint W13-C1 v2 (w=0.015) + W13-C2 (vs t1c AND incremental vs t1c+W13-C1):", flush=True)
    joint_results: dict[str, Any] = {}
    os.environ["W13C1_WEIGHT"] = "0.015"
    os.environ["W13C1_H1_FRAC"] = "0.25"

    fl1_joint_cands = sorted({best_fl1_name, "fl1_comb_b003", "fl1_comb_b005", "fl1_comb_b008", "fl1_comb_b010", "fl1_comb_b015", "fl1_comb_b020", "fl1_comb_b035", "fl1_comb_b050", "fl1_comb_b100"})
    os.environ["W13C2_WEIGHT"] = "0.0"
    for vname in fl1_joint_cands:
        sp = {**spec_t1a, "flare_v1_col": ["w13c2_final", vname]}
        r = J.score_arrangement_on_cube(
            molecules, base, chans, sp, tier="dev04", modes=("noref", "twins", "nolib"), hook=apply_w13c2_varlock, cube_dir=DEV04_CUBE
        )
        c_t1c = compare_two(res_t1c, r, molecules)
        c_inc = compare_two(res_c1, r, molecules)
        jname = f"joint_c1+{vname}"
        joint_results[jname] = {"vs_t1c": c_t1c, "vs_c1": c_inc}
        print(fmt_line(jname + " (vs t1c)", c_t1c), flush=True)
        print(fmt_line(jname + " (vs c1) ", c_inc), flush=True)

    for w in (0.01, 0.015, 0.02, 0.03, 0.05):
        os.environ["W13C2_MODE"] = "combined"
        os.environ["W13C2_WEIGHT"] = str(w)
        r = J.score_arrangement_on_cube(
            molecules, base, chans, spec_t1a, tier="dev04", modes=("noref", "twins", "nolib"), hook=apply_w13c2_varlock, cube_dir=DEV04_CUBE
        )
        c_t1c = compare_two(res_t1c, r, molecules)
        c_inc = compare_two(res_c1, r, molecules)
        jname = f"joint_c1+5ch_w{int(round(w * 1000)):03d}"
        joint_results[jname] = {"vs_t1c": c_t1c, "vs_c1": c_inc}
        print(fmt_line(jname + " (vs t1c)", c_t1c), flush=True)
        print(fmt_line(jname + " (vs c1) ", c_inc), flush=True)

    sweep_report = {
        "schema_version": "w13c2_final_dev04_sweep/v1",
        "casmi_files_read": 0,
        "w13c1_v2_vs_t1c": cmp_c1,
        "solo_fl1_slot": solo_fl1,
        "solo_5ch": solo_5ch,
        "joint_6ch": joint_results,
        "best_solo_fl1": best_fl1_name,
        "best_solo_5ch": best_5ch_name,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (eval_dir / "final_dev04_sweep.json").write_text(json.dumps(sweep_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full dev04 sweep -> {eval_dir / 'final_dev04_sweep.json'} in {sweep_report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
