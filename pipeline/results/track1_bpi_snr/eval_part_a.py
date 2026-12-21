"""Part A: 5-Fold OOF Evaluation of BPI SNR-Weighted Multi-Spectrum Pooling on dev04_cube.

Re-pools per-spectrum score matrices from `OUT/track1_bpi_snr/per_spec/*.npz` using
`pipeline/isomer_rank/bpi_snr.py` (`sigmoid`, `log_power`, `rel_power`; `global` &
`within_polarity`), keeping frozen `combiner_v2` weights (`0%` shrinkage, frozen priors).

Runs:
  1. Exact parity check (`mode="none"`) -> must match frozen `wave_d_s4_t1a` to 0.0000.
  2. Sweep across pre-specified BPI SNR configs on `dev04_cube`.
  3. Strict 5-fold OOF selection on `np_0_4` (`noref`, folds 0-4, never fit on GNPS).
  4. Saves OOF-selected channels & prints full paired bootstrap diffs vs `wave_d_s4_t1a`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import bpi_snr as B
from pipeline.paths import INPUTS, OUT


def build_config_grid() -> list[tuple[str, B.BpiSnrConfig]]:
    grid: list[tuple[str, B.BpiSnrConfig]] = [
        ("identity", B.BpiSnrConfig(mode="none")),
    ]
    for scope in ("global", "within_polarity"):
        tag = "g" if scope == "global" else "wp"
        # Sigmoid SNR floor
        for tau in (3.5, 4.0, 4.5, 5.0):
            for temp in (0.5, 1.0):
                for floor in (0.1, 0.25, 0.5):
                    name = f"sig_{tag}_t{tau}_T{temp}_f{floor}"
                    grid.append((name, B.BpiSnrConfig(mode="sigmoid", tau=tau, temp=temp, floor=floor, scope=scope)))
        # Power-log
        for alpha in (0.25, 0.5, 1.0, 1.5, 2.0):
            name = f"logp_{tag}_a{alpha}"
            grid.append((name, B.BpiSnrConfig(mode="log_power", alpha=alpha, b0=1000.0, scope=scope)))
        # Relative power (scale-invariant)
        for alpha in (0.05, 0.10, 0.15, 0.25, 0.50):
            name = f"relp_{tag}_a{alpha}"
            grid.append((name, B.BpiSnrConfig(mode="rel_power", alpha=alpha, min_rel=1e-3, scope=scope)))
    return grid


def load_per_spec_caches(cache_dir: Path, datasets: list[str]) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    loaded: dict[str, dict[str, dict[str, np.ndarray]]] = {"ranker": {}, "flare": {}, "glacier": {}}
    for ds in datasets:
        for key, suffix in (("ranker", "ranker_ens4"), ("flare", "flare_v1_v2"), ("glacier", "glacier_v2")):
            p = cache_dir / f"{ds}__{suffix}.npz"
            if p.is_file():
                z = np.load(p, allow_pickle=True)
                loaded[key][ds] = {k: z[k] for k in z.files}
    return loaded


def repool_channels(
    base_channels: dict[str, pd.DataFrame],
    caches: dict[str, dict[str, dict[str, np.ndarray]]],
    cfg: B.BpiSnrConfig,
    *,
    apply_to: tuple[str, ...] = ("ranker", "flare", "glacier"),
) -> dict[str, pd.DataFrame]:
    """Return a shallow-copied channel dict with re-pooled columns for `cfg`."""
    chans = {k: v for k, v in base_channels.items()}

    if "ranker" in apply_to and caches["ranker"]:
        rk_df = base_channels["ranker_ens4"].copy()
        for col_name in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"):
            arr = rk_df[col_name].to_numpy(dtype=np.float64, copy=True)
            for ds, z in caches["ranker"].items():
                grows = z["global_rows"]
                mol_idx = z["mol_idx"]
                flat = z[f"{col_name}__flat"]
                offsets = z[f"{col_name}__offsets"]
                ns_arr = z[f"{col_name}__ns"]
                nc_arr = z[f"{col_name}__nc"]
                spu_flat = z[f"{col_name}__spu_flat"]
                spu_off = z[f"{col_name}__spu_off"]
                w_all = z["w_formate_equal"]
                bpi_all = z["spec_bpi"]
                pol_all = z["spec_pol"]
                n_mols = len(ns_arr)
                # Row positions inside grows grouped by mol_idx (extract_per_spec preserves sorted mol_idx groups? check!)
                # Wait: in extract_per_spec, row_by_mol[m] = np.flatnonzero(mol_idx == m)
                order = np.argsort(mol_idx, kind="stable")
                counts = np.bincount(mol_idx, minlength=n_mols)
                r_off = np.r_[0, np.cumsum(counts)]
                for m in range(n_mols):
                    ns = int(ns_arr[m])
                    nc = int(nc_arr[m])
                    if ns == 0 or nc == 0:
                        continue
                    rr_local = order[r_off[m] : r_off[m + 1]]
                    mat = flat[offsets[m] : offsets[m + 1]].reshape(ns, nc)
                    sp_u = spu_flat[spu_off[m] : spu_off[m + 1]]
                    pooled = B.pool_per_spectrum_scores(
                        mat, w_all[sp_u], bpi_all[sp_u], cfg, polarities=pol_all[sp_u], capped=False
                    )
                    arr[grows[rr_local]] = pooled
            rk_df[col_name] = arr
        chans["ranker_ens4"] = rk_df

    if "flare" in apply_to and caches["flare"]:
        fl_df = base_channels["flare_v1_v2"].copy()
        for col_name in ("flare_v1_score_legacy", "flare_v2_score_fe"):
            arr = fl_df[col_name].to_numpy(dtype=np.float64, copy=True)
            for ds, z in caches["flare"].items():
                grows = z["global_rows"]
                mol_idx = z["mol_idx"]
                flat = z[f"{col_name}__flat"]
                offsets = z[f"{col_name}__offsets"]
                ns_arr = z[f"{col_name}__ns"]
                nc_arr = z[f"{col_name}__nc"]
                spu_flat = z[f"{col_name}__spu_flat"]
                spu_off = z[f"{col_name}__spu_off"]
                w_all = z[f"{col_name}__w"]
                bpi_all = z["spec_bpi"]
                pol_all = z["spec_pol"]
                n_mols = len(ns_arr)
                order = np.argsort(mol_idx, kind="stable")
                counts = np.bincount(mol_idx, minlength=n_mols)
                r_off = np.r_[0, np.cumsum(counts)]
                for m in range(n_mols):
                    ns = int(ns_arr[m])
                    nc = int(nc_arr[m])
                    if ns == 0 or nc == 0:
                        continue
                    rr_local = order[r_off[m] : r_off[m + 1]]
                    mat = flat[offsets[m] : offsets[m + 1]].reshape(ns, nc)
                    sp_u = spu_flat[spu_off[m] : spu_off[m + 1]]
                    pooled = B.pool_per_spectrum_scores(
                        mat, w_all[sp_u], bpi_all[sp_u], cfg, polarities=pol_all[sp_u], capped=False
                    )
                    arr[grows[rr_local]] = pooled
            fl_df[col_name] = arr
        chans["flare_v1_v2"] = fl_df

    if "glacier" in apply_to and caches["glacier"]:
        g2_df = base_channels["glacier_v2"].copy()
        arr = g2_df["g2_hybrid"].to_numpy(dtype=np.float64, copy=True)
        for ds, z in caches["glacier"].items():
            grows = z["global_rows"]
            mol_idx = z["mol_idx"]
            flat = z["g2_hybrid__flat"]
            offsets = z["g2_hybrid__offsets"]
            ns_arr = z["g2_hybrid__ns"]
            nc_arr = z["g2_hybrid__nc"]
            bpi_flat = z["g_bpi_flat"]
            pol_flat = z["g_pol_flat"]
            bpi_off = z["g_bpi_off"]
            n_mols = len(ns_arr)
            order = np.argsort(mol_idx, kind="stable")
            counts = np.bincount(mol_idx, minlength=n_mols)
            r_off = np.r_[0, np.cumsum(counts)]
            for m in range(n_mols):
                ns = int(ns_arr[m])
                nc = int(nc_arr[m])
                if ns == 0 or nc == 0:
                    continue
                rr_local = order[r_off[m] : r_off[m + 1]]
                mat = flat[offsets[m] : offsets[m + 1]].reshape(ns, nc)
                bpi_m = bpi_flat[bpi_off[m] : bpi_off[m + 1]]
                pol_m = pol_flat[bpi_off[m] : bpi_off[m + 1]]
                pooled_id = B.pool_per_spectrum_scores(
                    mat, np.ones(ns, dtype=np.float64), bpi_m, B.BpiSnrConfig(mode="none"), polarities=pol_m, capped=False
                )
                pooled = B.pool_per_spectrum_scores(
                    mat, np.ones(ns, dtype=np.float64), bpi_m, cfg, polarities=pol_m, capped=False
                )
                # Apply pure re-pooling delta on top of dev04_cube g2_hybrid so CPU-vs-GPU fp32 jitter cancels exactly
                fin = np.isfinite(pooled) & np.isfinite(pooled_id)
                if fin.any():
                    arr[grows[rr_local[fin]]] = arr[grows[rr_local[fin]]] + (pooled[fin] - pooled_id[fin])
        g2_df["g2_hybrid"] = arr
        chans["glacier_v2"] = g2_df

    return chans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=OUT / "track1_bpi_snr" / "per_spec")
    ap.add_argument("--datasets", nargs="+", default=list(DC.DEV_DATASETS))
    ap.add_argument("--apply-to", nargs="+", default=["ranker", "flare", "glacier"])
    ap.add_argument("--out-json", type=Path, default=ROOT / "pipeline" / "results" / "track1_bpi_snr" / "part_a_sweep.json")
    ap.add_argument("--save-oof-channels", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    cube_dir = INPUTS / "dev04_cube"
    manifest, mols_df, base_df, base_chans = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    base_pm = J._load_frozen_baseline(cube_dir, manifest, "wave_d_s4_t1a")
    assert base_pm is not None, "frozen wave_d_s4_t1a baseline missing"
    slices = J.build_slice_masks(mols_df, tier="dev04")

    caches = load_per_spec_caches(args.cache_dir, args.datasets)
    print(
        f"[Part A] Loaded caches: ranker={list(caches['ranker'])}, "
        f"flare={list(caches['flare'])}, glacier={list(caches['glacier'])}"
    )

    grid = build_config_grid()
    np_mask = slices["np_0_4"]
    env_mask = slices["enveda_0_4"]
    tb_mask = slices["timsbench"]
    pub_mask = slices["public_np_0_4"]
    gnps_mask = slices["gnps_0_4"]
    folds = mols_df["fold"].astype(str).to_numpy()
    base_rr_noref = base_pm["rr_noref"].to_numpy(dtype=np.float64)

    all_pms: dict[str, pd.DataFrame] = {}
    sweep_rows: list[dict[str, Any]] = []

    for name, cfg in grid:
        chans = repool_channels(base_chans, caches, cfg, apply_to=tuple(args.apply_to))
        pm = J.score_arrangement_on_cube(mols_df, base_df, chans, spec, tier="dev04", modes=("noref", "twins", "nolib"), cube_dir=cube_dir)
        all_pms[name] = pm
        rr = pm["rr_noref"].to_numpy(dtype=np.float64)
        fin = np.isfinite(rr) & np.isfinite(base_rr_noref)
        d_np = float(np.mean(rr[np_mask & fin] - base_rr_noref[np_mask & fin]))
        d_env = float(np.mean(rr[env_mask & fin] - base_rr_noref[env_mask & fin]))
        d_tb = float(np.mean(rr[tb_mask & fin] - base_rr_noref[tb_mask & fin]))
        d_pub = float(np.mean(rr[pub_mask & fin] - base_rr_noref[pub_mask & fin]))
        d_gnps = float(np.mean(rr[gnps_mask & fin] - base_rr_noref[gnps_mask & fin]))
        row = {
            "name": name,
            "cfg": cfg.to_dict(),
            "d_np_0_4_noref": round(d_np, 6),
            "d_enveda_0_4_noref": round(d_env, 6),
            "d_timsbench_noref": round(d_tb, 6),
            "d_public_np_0_4_noref": round(d_pub, 6),
            "d_gnps_0_4_noref": round(d_gnps, 6),
        }
        sweep_rows.append(row)
        if name == "identity":
            print(f"  [PARITY] identity d_np={d_np:+.6f} d_env={d_env:+.6f} d_tb={d_tb:+.6f} d_gnps={d_gnps:+.6f}")
            assert abs(d_np) < 1e-9 and abs(d_env) < 1e-9 and abs(d_tb) < 1e-9, f"identity parity failed: {row}"

    # Sort by d_np_0_4_noref descending and print top 10
    top10 = sorted(sweep_rows, key=lambda r: r["d_np_0_4_noref"], reverse=True)[:10]
    print("\n=== Top 10 In-Sample on np_0_4 (noref) ===")
    for r in top10:
        print(
            f"  {r['name']:24s} np_0_4={r['d_np_0_4_noref']:+.4f} env={r['d_enveda_0_4_noref']:+.4f} "
            f"tb={r['d_timsbench_noref']:+.4f} pub={r['d_public_np_0_4_noref']:+.4f} gnps={r['d_gnps_0_4_noref']:+.4f}"
        )

    # Strict 5-fold OOF selection on np_0_4 (noref, folds 0..4, NEVER fit on GNPS)
    oof_pm = base_pm.copy()
    oof_choices: dict[str, str] = {}
    for f in ("0", "1", "2", "3", "4"):
        tr_mask = np_mask & (folds != f) & np.isfinite(base_rr_noref)
        best_name = "identity"
        best_val = -1e9
        for name, _ in grid:
            rr = all_pms[name]["rr_noref"].to_numpy(dtype=np.float64)
            m_ok = tr_mask & np.isfinite(rr)
            val = float(np.mean(rr[m_ok] - base_rr_noref[m_ok]))
            if val > best_val + 1e-12:
                best_val = val
                best_name = name
        oof_choices[f] = best_name
        val_mask = (folds == f)
        for col in oof_pm.columns:
            if col in all_pms[best_name].columns:
                oof_pm.loc[val_mask, col] = all_pms[best_name].loc[val_mask, col]

    print(f"\n=== Strict 5-Fold OOF Selection on np_0_4 (noref) ===")
    print("  Fold choices:", oof_choices)

    report = J.compare_per_molecule(mols_df, base_pm, oof_pm, tier="dev04", modes=("noref", "twins", "nolib"))
    verdict, reasons = J.decide_verdict(report, tier="dev04")
    print(f"\n  OOF Verdict: {verdict} | reasons: {reasons}")
    for sl in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "np_cho", "np_chno", "np_both_polarities", "np_light_le348", "dev_pubchem_only"):
        if sl not in report:
            continue
        r_nr = report[sl]["noref"]
        r_tw = report[sl]["twins"]
        r_nl = report[sl]["nolib"]
        print(
            f"  {sl:20s} (n={r_nr['n']:4d}) | "
            f"noref {r_nr['diff']:+.4f} [{r_nr['ci_lo']:+.4f},{r_nr['ci_hi']:+.4f}] | "
            f"twins {r_tw['diff']:+.4f} [{r_tw['ci_lo']:+.4f},{r_tw['ci_hi']:+.4f}] | "
            f"nolib {r_nl['diff']:+.4f} [{r_nl['ci_lo']:+.4f},{r_nl['ci_hi']:+.4f}]"
        )

    out_payload = {
        "apply_to": list(args.apply_to),
        "cached_datasets": {k: sorted(v.keys()) for k, v in caches.items()},
        "oof_choices": oof_choices,
        "verdict": verdict,
        "reasons": reasons,
        "oof_report": report,
        "top10_in_sample": top10,
        "all_configs": sweep_rows,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\n[Part A] Wrote {args.out_json} in {time.monotonic()-t0:.1f}s")


if __name__ == "__main__":
    main()
