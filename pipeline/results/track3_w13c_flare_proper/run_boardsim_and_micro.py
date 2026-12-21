"""Micro-weight boundary check + full `boardsim_ac` (20 x 400) evaluation for `W13-C2` (`#304`).

ZERO CASMI reads, 0-CU local CPU, exact `stdR == 1.0000`, `0%` prior shrinkage, `weight >= 0`.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/home/dean/mass-spec-exp-w13c-flare-v3-proper")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import virtual_np_stage as VNS  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.track3_w13c_flare_proper.cube_hook import _variance_locked_blend_1d  # noqa: E402
from pipeline.subformula_ranker.scorer import apply_variance_locked_blend as apply_c1_varlock  # noqa: E402

W13C1_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
W13C2_SCORES_PQ = ROOT / "build" / "track3_w13c_flare_proper" / "eval_final" / "w13c2_final_dev04_scores.parquet"
OUT_JSON = ROOT / "build" / "track3_w13c_flare_proper" / "eval_final" / "boardsim_and_micro.json"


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


def align_parquet_to_base(base: pd.DataFrame, pq_path: Path, cols: list[str]) -> dict[str, np.ndarray]:
    df = pd.read_parquet(pq_path, columns=["dataset", "molecule_id", "key", "orig_row"] + cols)
    key_df = base[["dataset", "molecule_id", "key", "orig_row"]].copy()
    key_df["_row_idx"] = np.arange(len(key_df), dtype=np.int64)
    merged = key_df.merge(df, on=["dataset", "molecule_id", "key", "orig_row"], how="left")
    merged = merged.sort_values("_row_idx")
    return {c: merged[c].to_numpy(dtype=np.float64) for c in cols}


def run_micro_dev04_check() -> dict[str, Any]:
    print("=== [1/2] Micro-weight boundary check on dev04_cube (0 CASMI) ===", flush=True)
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, chans = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"]
    )
    modes = ("noref", "twins", "nolib")

    from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
    from pipeline.results.track3_w13c_flare_proper.cube_hook import apply_w13c2_varlock

    base_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=modes, hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )

    c2_arrs = align_parquet_to_base(base, W13C2_SCORES_PQ, ["score_combined", "z_combined"])
    fl1_orig = chans["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)
    # Build molecule integer IDs across entire base for variance_matched_blend
    ds_mid = base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)
    mol_codes, uniques = pd.factorize(ds_mid, sort=False)
    n_mol_all = len(uniques)

    results: dict[str, Any] = {}

    def eval_variant(name: str, hook, chans_use=chans) -> dict[str, Any]:
        pm = J.score_arrangement_on_cube(
            molecules, base, chans_use, spec, tier="dev04", modes=modes, hook=hook, cube_dir=cube_dir
        )
        cmp = J.compare_per_molecule(molecules, base_pm, pm, tier="dev04", modes=modes, n_boot=2000)
        env_nr = float(cmp["noref"]["enveda_0_4"]["diff"])
        env_tw = float(cmp["twins"]["enveda_0_4"]["diff"])
        env_nl = float(cmp["nolib"]["enveda_0_4"]["diff"])
        tb_nr = float(cmp["noref"]["timsbench"]["diff"])
        tb_tw = float(cmp["twins"]["timsbench"]["diff"])
        tb_nl = float(cmp["nolib"]["timsbench"]["diff"])
        ok = bool(min(env_nr, env_tw, env_nl, tb_nr, tb_tw, tb_nl) >= -1e-9)
        np_d = cmp["noref"]["np_0_4"]
        gnps_d = cmp["noref"]["gnps_0_4"]
        dev_d = cmp["noref"]["dev_0_4"]
        pub_d = cmp["noref"]["dev_pubchem_only"]
        tag = "PASS" if ok else "FAIL"
        print(
            f"  {name:24s} [{tag}] env={env_nr:+.4f}/{env_tw:+.4f}/{env_nl:+.4f} "
            f"tims={tb_nr:+.4f}/{tb_tw:+.4f}/{tb_nl:+.4f} "
            f"np04={np_d['diff']:+.4f} gnps={gnps_d['diff']:+.4f} "
            f"dev={dev_d['diff']:+.4f} pub={pub_d['diff']:+.4f} [{pub_d['ci95'][0]:+.4f},{pub_d['ci95'][1]:+.4f}]",
            flush=True,
        )
        out = {
            "strict_pass": ok,
            "enveda_0_4": {m: {"diff": float(cmp[m]["enveda_0_4"]["diff"]), "ci95": [float(x) for x in cmp[m]["enveda_0_4"]["ci95"]]} for m in modes},
            "timsbench": {m: {"diff": float(cmp[m]["timsbench"]["diff"]), "ci95": [float(x) for x in cmp[m]["timsbench"]["ci95"]]} for m in modes},
            "np_0_4_noref": {"diff": float(np_d["diff"]), "ci95": [float(x) for x in np_d["ci95"]]},
            "gnps_0_4_noref": {"diff": float(gnps_d["diff"]), "ci95": [float(x) for x in gnps_d["ci95"]]},
            "dev_0_4_noref": {"diff": float(dev_d["diff"]), "ci95": [float(x) for x in dev_d["ci95"]]},
            "dev_pubchem_only_noref": {"diff": float(pub_d["diff"]), "ci95": [float(x) for x in pub_d["ci95"]]},
        }
        results[name] = out
        return out

    os.environ["W13C2_SCORES_PARQUET"] = str(W13C2_SCORES_PQ)
    os.environ["W13C2_MODE"] = "combined"
    os.environ["W13C1_SCORES_PARQUET"] = str(W13C1_SCORES_PQ)
    os.environ["W13C1_H1_FRAC"] = "0.25"

    # 1. Solo FL1 micro-weights
    os.environ["W13C1_WEIGHT"] = "0.0"
    os.environ["W13C2_WEIGHT"] = "0.0"
    for b1 in (0.005, 0.01, 0.02):
        chans_b = {k: (v.copy() if k == "flare_v1_v2" else v) for k, v in chans.items()}
        chans_b["flare_v1_v2"]["flare_v1_score_legacy"] = variance_matched_blend(
            fl1_orig, c2_arrs["score_combined"], mol_codes, n_mol_all, b1
        )
        eval_variant(f"fl1_comb_b{int(round(b1 * 1000)):03d}", apply_t1a_v2_t1c, chans_use=chans_b)

    # 2. Solo 5th-channel micro-weights
    for w in (0.002, 0.005, 0.008):
        os.environ["W13C1_WEIGHT"] = "0.0"
        os.environ["W13C2_WEIGHT"] = str(w)
        eval_variant(f"ch5_comb_w{int(round(w * 1000)):03d}", apply_w13c2_varlock)

    # 3. Joint C1 (w=0.015) + FL1 micro-weights
    os.environ["W13C1_WEIGHT"] = "0.015"
    os.environ["W13C2_WEIGHT"] = "0.0"
    for b1 in (0.005, 0.01, 0.02):
        chans_b = {k: (v.copy() if k == "flare_v1_v2" else v) for k, v in chans.items()}
        chans_b["flare_v1_v2"]["flare_v1_score_legacy"] = variance_matched_blend(
            fl1_orig, c2_arrs["score_combined"], mol_codes, n_mol_all, b1
        )
        eval_variant(f"joint_c1+fl1_b{int(round(b1 * 1000)):03d}", apply_w13c2_varlock, chans_use=chans_b)

    # 4. Joint C1 (w=0.015) + 5th-ch micro-weights
    os.environ["W13C1_WEIGHT"] = "0.015"
    for w in (0.002, 0.005, 0.008):
        os.environ["W13C2_WEIGHT"] = str(w)
        eval_variant(f"joint_c1+5ch_w{int(round(w * 1000)):03d}", apply_w13c2_varlock)

    return results


def build_variant_sp_by_ds(
    ctx: BAC.BoardSimContext,
    c1_arrs: dict[str, np.ndarray],
    c2_arrs: dict[str, np.ndarray],
    *,
    c1_weight: float = 0.0,
    c1_h1_frac: float = 0.25,
    c2_fl1_b1: float = 0.0,
    c2_ch5_w: float = 0.0,
) -> dict[tuple[str, str], np.ndarray]:
    """Compute exact variance-locked `sp_all` for every primary-pool `(ds, mid)` in `ctx`."""
    chans_use = ctx.cube_chans
    if c2_fl1_b1 > 0.0:
        chans_use = {k: (v.copy() if k == "flare_v1_v2" else v) for k, v in ctx.cube_chans.items()}
        fl1_orig = chans_use["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)
        ds_mid = ctx.cube_base["dataset"].astype(str) + "::" + ctx.cube_base["molecule_id"].astype(str)
        mol_codes, uniques = pd.factorize(ds_mid, sort=False)
        chans_use["flare_v1_v2"]["flare_v1_score_legacy"] = variance_matched_blend(
            fl1_orig, c2_arrs["score_combined"], mol_codes, len(uniques), c2_fl1_b1
        )

    sp_by_mol: dict[tuple[str, str], np.ndarray] = {}
    for ds in BAD.ALLOWED_DEV_DATASETS:
        BAD.assert_no_casmi([ds])
        if c2_fl1_b1 > 0.0:
            kn = VNS.compute_wave_d_s4_known_for_dataset(ds, ctx.cube_mols, ctx.cube_base, chans_use, tier="dev04")
            sp_ds = kn["sp_all"].copy()
            mol_arr = kn["mol_arr"]
            n_mol = len(kn["mols"])
        else:
            kn = ctx.known_by_ds[ds]
            sp_ds = kn["sp_all"].copy()
            mol_arr = kn["mol_arr"]
            n_mol = len(kn["mols"])

        ds_idx = np.flatnonzero(ctx.cube_base["dataset"].astype(str).to_numpy() == ds)
        sub_base = ctx.cube_base.iloc[ds_idx]
        short_ds = sub_base["in_shortlist"].to_numpy(dtype=bool)
        sl_idx = np.flatnonzero(short_ds)

        if c1_weight > 0.0 and len(sl_idx) > 0:
            z_h2 = np.nan_to_num(c1_arrs["z_h2"][ds_idx][sl_idx], nan=0.0)
            z_h1 = np.nan_to_num(c1_arrs["z_h1_bce"][ds_idx][sl_idx], nan=0.0)
            sp_ds[sl_idx], _ = apply_c1_varlock(
                sp_ds[sl_idx], z_h2, z_h1, mol_arr[sl_idx], n_mol, weight=c1_weight, h1_frac=c1_h1_frac
            )

        if c2_ch5_w > 0.0 and len(sl_idx) > 0:
            z_c2 = c2_arrs["z_combined"][ds_idx][sl_idx]
            sp_ds[sl_idx] = _variance_locked_blend_1d(
                sp_ds[sl_idx], z_c2, mol_arr[sl_idx], n_mol, weight=c2_ch5_w
            )

        mids_ds = sub_base["molecule_id"].astype(str).to_numpy()
        # Map to primary pool molecules in ctx.mol_cands
        tmp_df = pd.DataFrame({"molecule_id": mids_ds, "sp_new": sp_ds})
        prim_mids = {m for d, m in ctx.mol_cands.keys() if d == ds}
        tmp_df = tmp_df[tmp_df["molecule_id"].isin(prim_mids)]
        for mid, grp in tmp_df.groupby("molecule_id", sort=False):
            sp_by_mol[(ds, str(mid))] = grp["sp_new"].to_numpy(dtype=np.float64)
    return sp_by_mol


def run_boardsim(micro_results: dict[str, Any]) -> dict[str, Any]:
    print("\n=== [2/2] Running boardsim_ac (20 x 400 on reach_v4_shift_p59_fb, 0 CASMI) ===", flush=True)
    t0 = time.time()
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    boards = BAC.sample_virtual_boards(manifest_df, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    ctx = BAC.BoardSimContext(manifest_df, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True)
    bdn_pairs: dict[str, Any] = {}

    spec_base = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb", historical_lb=0.492)

    # Save exact original (sp_all, tot_base, sp_plus_f)
    orig_cols: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k, df in ctx.mol_cands.items():
        orig_cols[k] = (
            df["sp_all"].to_numpy(dtype=np.float64).copy(),
            df["tot_base"].to_numpy(dtype=np.float64).copy(),
            df["sp_plus_f"].to_numpy(dtype=np.float64).copy(),
        )

    c1_arrs = align_parquet_to_base(ctx.cube_base, W13C1_SCORES_PQ, ["z_h2", "z_h1_bce"])
    c2_arrs = align_parquet_to_base(ctx.cube_base, W13C2_SCORES_PQ, ["score_combined", "z_combined"])

    def restore_base() -> None:
        for k, (sp0, tot0, spf0) in orig_cols.items():
            df = ctx.mol_cands[k]
            df["sp_all"] = sp0.copy()
            df["tot_base"] = tot0.copy()
            df["sp_plus_f"] = spf0.copy()

    def apply_sp_map(sp_map: dict[tuple[str, str], np.ndarray]) -> None:
        for k, (sp0, tot0, _) in orig_cols.items():
            sp_new = sp_map[k]
            df = ctx.mol_cands[k]
            df["sp_all"] = sp_new
            df["tot_base"] = tot0 + (sp_new - sp0)
            df["sp_plus_f"] = sp_new + df["formula"].to_numpy(dtype=np.float64)

    variants: list[tuple[str, dict[str, Any]]] = [
        ("reach_v4_shift_p59_fb", dict(c1_weight=0.0, c2_fl1_b1=0.0, c2_ch5_w=0.0)),
        ("w13c1_v2_w015", dict(c1_weight=0.015, c2_fl1_b1=0.0, c2_ch5_w=0.0)),
        ("pass_solo_5ch_w008", dict(c1_weight=0.0, c2_fl1_b1=0.0, c2_ch5_w=0.008)),
        ("pass_joint_c1+fl1_b020", dict(c1_weight=0.015, c2_fl1_b1=0.02, c2_ch5_w=0.0)),
        ("solo_w13c2_fl1_b010", dict(c1_weight=0.0, c2_fl1_b1=0.10, c2_ch5_w=0.0)),
        ("solo_w13c2_fl1_b050", dict(c1_weight=0.0, c2_fl1_b1=0.50, c2_ch5_w=0.0)),
        ("solo_w13c2_5ch_w050", dict(c1_weight=0.0, c2_fl1_b1=0.0, c2_ch5_w=0.05)),
        ("joint_c1+fl1_b010", dict(c1_weight=0.015, c2_fl1_b1=0.10, c2_ch5_w=0.0)),
        ("joint_c1+5ch_w050", dict(c1_weight=0.015, c2_fl1_b1=0.0, c2_ch5_w=0.05)),
    ]

    evals: dict[str, dict[str, Any]] = {}
    for name, cfg in variants:
        restore_base()
        if any(v > 0.0 for v in cfg.values()):
            sp_map = build_variant_sp_by_ds(ctx, c1_arrs, c2_arrs, **cfg)
            apply_sp_map(sp_map)
        spec_v = BAC.replace(spec_base, name=name)
        res = BAC.evaluate_profile_across_boards(ctx, boards, spec_v, precomputed_bdn_pairs=bdn_pairs)
        evals[name] = res
        ps = res["per_stratum"]
        print(
            f"  [boardsim] {name:26s} mean={res['mean_mrr']:.4f} "
            f"C1={ps['Class1_twins']:.4f} C2A={ps['Class2A_coconut']:.4f} "
            f"C2B={ps['Class2B_unannot']:.4f} C3A={ps['Class3A_1hop']:.4f} "
            f"C3B={ps['Class3B_cluster']:.4f} ({res['seconds']:.1f}s)",
            flush=True,
        )

    restore_base()

    base_res = evals["reach_v4_shift_p59_fb"]
    c1_res = evals["w13c1_v2_w015"]
    vs_base: dict[str, Any] = {}
    vs_c1: dict[str, Any] = {}
    print("\n--- Paired deltas vs reach_v4_shift_p59_fb ---", flush=True)
    for name, res in evals.items():
        if name == "reach_v4_shift_p59_fb":
            continue
        cmp = BAC.compare_profiles(res, base_res, n_boot=2000)
        vs_base[name] = cmp
        ov = cmp["overall"]
        c2b = cmp["by_stratum"]["Class2B_unannot"]
        c2a = cmp["by_stratum"]["Class2A_coconut"]
        c1 = cmp["by_stratum"]["Class1_twins"]
        print(
            f"  {name:26s} vs base: overall={ov['delta']:+.4f} [{ov['ci_lo']:+.4f},{ov['ci_hi']:+.4f}] "
            f"C1={c1['delta']:+.4f} C2A={c2a['delta']:+.4f} "
            f"C2B={c2b['delta']:+.4f} [{c2b['ci_lo']:+.4f},{c2b['ci_hi']:+.4f}]",
            flush=True,
        )

    print("\n--- Incremental paired deltas vs w13c1_v2_w015 ---", flush=True)
    for name, res in evals.items():
        if name in ("reach_v4_shift_p59_fb", "w13c1_v2_w015"):
            continue
        cmp = BAC.compare_profiles(res, c1_res, n_boot=2000)
        vs_c1[name] = cmp
        ov = cmp["overall"]
        c2b = cmp["by_stratum"]["Class2B_unannot"]
        c2a = cmp["by_stratum"]["Class2A_coconut"]
        print(
            f"  {name:26s} vs C1:   overall={ov['delta']:+.4f} [{ov['ci_lo']:+.4f},{ov['ci_hi']:+.4f}] "
            f"C2A={c2a['delta']:+.4f} C2B={c2b['delta']:+.4f} [{c2b['ci_lo']:+.4f},{c2b['ci_hi']:+.4f}]",
            flush=True,
        )

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "profiles": {k: BAC.strip_private_arrays(v) for k, v in evals.items()},
        "vs_reach_v4_shift_p59_fb": vs_base,
        "vs_w13c1_v2_w015": vs_c1,
    }


def main() -> int:
    micro = {} if "--skip-micro" in sys.argv else run_micro_dev04_check()
    boardsim = run_boardsim(micro)
    payload = {"micro_dev04": micro, "boardsim_ac": boardsim}
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
