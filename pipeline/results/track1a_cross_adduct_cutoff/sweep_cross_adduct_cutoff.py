"""Wave 6 Experiment W6-A (Track 1A): 0-CU CPU kill-test & 5-fold OOF sweep of
asymmetric `cross_adduct_cutoff` on `dev04_cube` (dev folds 0-4 ONLY; zero CASMI read).

Evaluates `cross_adduct_cutoff` in [None, 0.78, 0.80, 0.82, 0.83, 0.84, 0.86, 0.88, inf] on:
  1. `wave_d_s4_t1a` (official `dev04_cube` baseline)
  2. `wave_d_s4_t1a_v2` (`min_linear_cosine=0.50`, `light_cutoff=0.80 <= 350 Da`)
  3. `wave_d_s4_t1a_v2_t1c` (`t1a_v2` + Track 1C `batch_delta_net` `RECOMMENDED_CONFIG`)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS

CUTOFF_GRID: list[float | None] = [None, 0.78, 0.80, 0.82, 0.83, 0.84, 0.86, 0.88, float("inf")]
KEY_SLICES: list[str] = [
    "np_0_4",
    "enveda_0_4",
    "enveda_light_le348",
    "timsbench",
    "public_np_0_4",
    "gnps_0_4",
    "dev_0_4",
    "np_cho",
    "np_chno",
    "np_both_polarities",
    "dev_pubchem_only",
]


def _cutoff_label(val: float | None) -> str:
    if val is None:
        return "base"
    if math.isinf(val):
        return "inf"
    return f"{val:.2f}"


def _precompute_library_cache(
    base: pd.DataFrame,
    ref: Reference,
) -> tuple[dict[tuple[str, str, float], dict[str, Any]], set[str]]:
    """Precompute production `library_matches` (with `exact_blended`) per (ds, mode, min_linear_cosine)
    and return `has_ref_twins` molecule IDs."""
    cache: dict[tuple[str, str, float], dict[str, Any]] = {}
    has_ref_mids: set[str] = set()

    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        sub = base[base["dataset"] == ds].reset_index(drop=True)
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        key_index = ref.key_index(sub["key"].astype(str).tolist())
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = read_spectra(resolve(run_dir / "spectra"), mols)

        # has_ref_twins: answer has any visible reference spectrum under twins hide (mm=1, pb=1.0)
        hidden_tw, _ = LM.read_hide(run_dir / "hide_twins.parquet", mols, ref)
        lib_any_tw, _, _, _ = LM.library_matches(
            ref, mol_arr, key_index, spec, hidden_tw, log=lambda *a: None,
            metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
            min_matched_peaks=1, polarity_blend=1.0,
        )
        for ci in np.flatnonzero(is_ans & np.isfinite(lib_any_tw)):
            has_ref_mids.add(mols[mol_arr[ci]])

        per_cand_mm = np.full(len(mol_arr), 4, dtype=np.int64)
        for mode in ("noref", "twins"):
            hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
            for mlc in (0.0, 0.50):
                ex_out: dict[str, Any] = {}
                lib, _, _, _ = LM.library_matches(
                    ref, mol_arr, key_index, spec, hidden, log=lambda *a: None,
                    metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                    min_matched_peaks=4, adduct_floor=0.50,
                    exact_out=ex_out, per_candidate_min_matched=per_cand_mm,
                    polarity_blend=0.75, min_linear_cosine=mlc,
                )
                cache[(ds, mode, mlc)] = {
                    "lib": lib,
                    "lib_exact_blended": ex_out["exact_blended"],
                    "lib_exact_raw": ex_out["exact"],
                    "spec": spec,
                    "mol_arr": mol_arr,
                    "e180_mask": e180_mask,
                    "mols": mols,
                    "is_ans": is_ans,
                }
    return cache, has_ref_mids


def _diagnostic_cross_adduct_counts(
    cache: dict[tuple[str, str, float], dict[str, Any]],
    mols_df: pd.DataFrame,
) -> dict[str, Any]:
    """Count promoted candidates and molecules relying on cross-adduct fallback."""
    dev_mids = set(mols_df[mols_df["fold"].astype(str) != "external_check"]["molecule_id"].astype(str))
    diag: dict[str, Any] = {}
    for stack_name, mlc, light_cut in (("t1a", 0.0, None), ("t1a_v2", 0.50, 0.80)):
        diag[stack_name] = {}
        for mode in ("noref", "twins"):
            per_ds: dict[str, Any] = {}
            tot_cands = 0
            tot_mols = 0
            tot_ans_cands = 0
            for ds in DC.DEV_DATASETS:
                entry = cache[(ds, mode, mlc)]
                lib = entry["lib"]
                ex = entry["lib_exact_blended"]
                eff_base = LM.effective_library_cutoff(
                    0.75, entry["mol_arr"], entry["spec"],
                    e180_mask=entry["e180_mask"], e180_high_gate_cutoff=0.90,
                    light_cutoff=light_cut, light_precursor_mz=350.0,
                )
                in_dev = np.array([entry["mols"][mi] in dev_mids for mi in entry["mol_arr"]], dtype=bool)
                promoted = in_dev & np.isfinite(lib) & (lib >= eff_base)
                exact_passes = np.isfinite(ex) & (ex >= eff_base)
                cross_rel = promoted & (~exact_passes)
                n_c = int(cross_rel.sum())
                n_m = int(len(set(entry["mols"][mi] for mi in entry["mol_arr"][cross_rel])))
                n_ans = int((cross_rel & entry["is_ans"]).sum())
                vals = lib[cross_rel]
                per_ds[ds] = {
                    "cross_reliant_promoted_candidates": n_c,
                    "cross_reliant_promoted_molecules": n_m,
                    "cross_reliant_promoted_answers": n_ans,
                    "sim_quantiles": (
                        [round(float(q), 4) for q in np.quantile(vals, [0.0, 0.25, 0.5, 0.75, 1.0])]
                        if n_c > 0 else []
                    ),
                }
                tot_cands += n_c
                tot_mols += n_m
                tot_ans_cands += n_ans
            diag[stack_name][mode] = {
                "total_candidates": tot_cands,
                "total_molecules": tot_mols,
                "total_answer_candidates": tot_ans_cands,
                "by_dataset": per_ds,
            }
    return diag


def _make_hook(
    cache: dict[tuple[str, str, float], dict[str, Any]],
    *,
    mlc: float,
    light_cutoff: float | None,
    cross_adduct_cutoff: float | None,
    use_t1c: bool,
):
    def _hook(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
        DC.assert_no_casmi([ds])
        mode = ctx["mode"]
        tot = ctx["tot"]
        if mode == "nolib":
            if use_t1c:
                return BDN.cube_hook_recommended(ds, ctx)
            return tot, None, ctx["lib_cut"]
        entry = cache[(ds, mode, mlc)]
        lib = entry["lib"]
        ex = entry["lib_exact_blended"]
        eff_cut = LM.effective_library_cutoff(
            0.75,
            entry["mol_arr"],
            entry["spec"],
            e180_mask=entry["e180_mask"],
            e180_high_gate_cutoff=0.90,
            light_cutoff=light_cutoff,
            light_precursor_mz=350.0,
            cross_adduct_cutoff=cross_adduct_cutoff,
            lib_exact=(ex if cross_adduct_cutoff is not None else None),
        )
        if use_t1c:
            ctx_next = dict(ctx)
            ctx_next["tot"] = tot
            ctx_next["lib_sim"] = lib
            ctx_next["lib_cut"] = eff_cut
            return BDN.cube_hook_recommended(ds, ctx_next)
        return tot, lib, eff_cut

    return _hook


def _has_ref_twins_stats(
    mols_df: pd.DataFrame,
    pm_base: pd.DataFrame,
    pm_var: pd.DataFrame,
    has_ref_mids: set[str],
    n_boot: int = 10_000,
) -> dict[str, Any]:
    mids = mols_df["molecule_id"].astype(str).tolist()
    pm_b_i = pm_base.set_index("molecule_id").reindex(mids)
    pm_v_i = pm_var.set_index("molecule_id").reindex(mids)
    b = pm_b_i["rr_twins"].to_numpy(dtype=np.float64)
    v = pm_v_i["rr_twins"].to_numpy(dtype=np.float64)
    pb = pm_b_i["place_twins"].to_numpy(dtype=np.float64)
    pv = pm_v_i["place_twins"].to_numpy(dtype=np.float64)
    masks = J.build_slice_masks(mols_df, tier="dev04")
    hr = np.array([m in has_ref_mids for m in mids], dtype=bool)
    out: dict[str, Any] = {}
    for sl in ("np_0_4", "enveda_0_4", "public_np_0_4", "dev_0_4"):
        m = masks[sl] & hr
        st = J.paired_boot(b[m], v[m], pb[m], pv[m], n_boot=n_boot, seed=J.BOOT_SEED)
        out[sl] = {
            "n": int(m.sum()),
            "base": round(st["base"], 6),
            "variant": round(st["variant"], 6),
            "diff": round(st["diff"], 6),
            "ci95": [round(st["ci95"][0], 6), round(st["ci95"][1], 6)],
            "better": int(st["better"]),
            "worse": int(st["worse"]),
        }
    return out


def _oof_select(
    mols_df: pd.DataFrame,
    pm_by_cut: dict[str, pd.DataFrame],
    has_ref_mids: set[str],
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """5-fold OOF selection over `CUTOFF_GRID` on dev04 folds 0-4.
    For each held-out fold f, select cutoff on the other 4 folds maximizing `np_0_4 noref`
    subject to `np_0_4 twins >= -0.0015` and `np_0_4 has_ref_twins >= -0.0020` (falling back
    to `base` if none passes or none improves)."""
    mids = mols_df["molecule_id"].astype(str).tolist()
    folds = mols_df["fold"].astype(str).to_numpy()
    masks = J.build_slice_masks(mols_df, tier="dev04")
    np_mask = masks["np_0_4"]
    hr_mask = np_mask & np.array([m in has_ref_mids for m in mids], dtype=bool)

    base_df = pm_by_cut["base"].set_index("molecule_id").reindex(mids)
    oof_df = base_df.copy()
    fold_choices: dict[str, Any] = {}

    candidate_labels = [_cutoff_label(c) for c in CUTOFF_GRID if c is not None]
    for f in ("0", "1", "2", "3", "4"):
        train_m = (folds != f) & (folds != "external_check")
        val_m = folds == f
        best_lbl = "base"
        best_gain = 0.0
        for lbl in candidate_labels:
            vdf = pm_by_cut[lbl].set_index("molecule_id").reindex(mids)
            tr_np = train_m & np_mask
            tr_hr = train_m & hr_mask
            d_noref = float((vdf["rr_noref"].to_numpy() - base_df["rr_noref"].to_numpy())[tr_np].mean())
            d_twins = float((vdf["rr_twins"].to_numpy() - base_df["rr_twins"].to_numpy())[tr_np].mean())
            d_hr = float((vdf["rr_twins"].to_numpy() - base_df["rr_twins"].to_numpy())[tr_hr].mean())
            if d_twins >= -0.0015 and d_hr >= -0.0020 and d_noref > best_gain + 1e-12:
                best_gain = d_noref
                best_lbl = lbl
        fold_choices[f] = {"selected": best_lbl, "train_np_noref_diff": round(best_gain, 6)}
        chosen_df = pm_by_cut[best_lbl].set_index("molecule_id").reindex(mids)
        oof_df.loc[val_m] = chosen_df.loc[val_m]

    oof_reset = oof_df.reset_index()
    base_reset = base_df.reset_index()
    cmp = J.compare_per_molecule(mols_df, base_reset, oof_reset, tier="dev04", modes=J.LIB_MODES, n_boot=n_boot)
    hr_stats = _has_ref_twins_stats(mols_df, base_reset, oof_reset, has_ref_mids, n_boot=n_boot)
    verdict, reasons = J.decide_verdict(cmp, tier="dev04")
    return {
        "fold_choices": fold_choices,
        "verdict": verdict,
        "reasons": list(reasons),
        "modes": cmp,
        "has_ref_twins": hr_stats,
    }


def main() -> None:
    t0 = time.monotonic()
    cdir = DC.resolve_cube_dir(None)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    need_chans = sorted(set(J.needed_channels_for_spec(spec)))
    _, mols_df, base_df, channels = DC.load_cube(cdir, channels=need_chans)
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    print("[1/4] Precomputing production library_matches (exact + cross-adduct) on dev04...")
    cache, has_ref_mids = _precompute_library_cache(base_df, ref)
    print(f"      Done in {time.monotonic() - t0:.1f}s (has_ref_twins molecules: {len(has_ref_mids)})")

    print("[2/4] Diagnostic counts of cross-adduct-reliant promoted candidates...")
    diag = _diagnostic_cross_adduct_counts(cache, mols_df)
    for st in ("t1a", "t1a_v2"):
        for mode in ("noref", "twins"):
            d = diag[st][mode]
            print(
                f"  {st:6s} {mode:5s}: {d['total_candidates']:3d} cands / {d['total_molecules']:3d} mols "
                f"(answers={d['total_answer_candidates']})"
            )
            for ds, row in d["by_dataset"].items():
                if row["cross_reliant_promoted_candidates"] > 0:
                    print(
                        f"      {ds:28s}: cands={row['cross_reliant_promoted_candidates']:3d}, "
                        f"mols={row['cross_reliant_promoted_molecules']:3d}, "
                        f"ans={row['cross_reliant_promoted_answers']:2d}, q={row['sim_quantiles']}"
                    )

    stacks = [
        ("wave_d_s4_t1a", 0.0, None, False),
        ("wave_d_s4_t1a_v2", 0.50, 0.80, False),
        ("wave_d_s4_t1a_v2_t1c", 0.50, 0.80, True),
    ]
    results: dict[str, Any] = {
        "schema_version": "w6a_cross_adduct_sweep/v1",
        "cutoff_grid": [_cutoff_label(c) for c in CUTOFF_GRID],
        "diagnostic": diag,
        "stacks": {},
    }

    print("\n[3/4] Running cutoff sweep + 5-fold OOF across all 3 stacks...")
    for stack_name, mlc, light_cut, use_t1c in stacks:
        print(f"\n=== Stack: {stack_name} (mlc={mlc}, light={light_cut}, t1c={use_t1c}) ===")
        pm_by_cut: dict[str, pd.DataFrame] = {}
        for cut in CUTOFF_GRID:
            lbl = _cutoff_label(cut)
            hook = _make_hook(cache, mlc=mlc, light_cutoff=light_cut, cross_adduct_cutoff=cut, use_t1c=use_t1c)
            pm_by_cut[lbl] = J.score_arrangement_on_cube(
                mols_df, base_df, channels, spec, tier="dev04", modes=J.LIB_MODES, hook=hook, cube_dir=cdir,
            )

        base_pm = pm_by_cut["base"]
        sweep_rows: dict[str, Any] = {}
        print(
            f"  {'cut':>4s} | {'np_noref':>9s} {'env_noref':>9s} {'env_l':>8s} {'tims':>7s} {'cho':>8s} {'bp':>8s} | "
            f"{'np_tw':>8s} {'hr_np':>8s} {'env_tw':>8s} | {'verdict':>12s}"
        )
        for cut in CUTOFF_GRID:
            if cut is None:
                continue
            lbl = _cutoff_label(cut)
            cmp = J.compare_per_molecule(mols_df, base_pm, pm_by_cut[lbl], tier="dev04", modes=J.LIB_MODES, n_boot=10_000)
            hr = _has_ref_twins_stats(mols_df, base_pm, pm_by_cut[lbl], has_ref_mids, n_boot=10_000)
            verdict, reasons = J.decide_verdict(cmp, tier="dev04")
            sweep_rows[lbl] = {
                "verdict": verdict,
                "reasons": list(reasons),
                "modes": cmp,
                "has_ref_twins": hr,
            }
            nr = cmp["noref"]
            tw = cmp["twins"]
            print(
                f"  {lbl:>4s} | {nr['np_0_4']['diff']:+9.4f} {nr['enveda_0_4']['diff']:+9.4f} "
                f"{nr['enveda_light_le348']['diff']:+8.4f} {nr['timsbench']['diff']:+7.4f} "
                f"{nr['np_cho']['diff']:+8.4f} {nr['np_both_polarities']['diff']:+8.4f} | "
                f"{tw['np_0_4']['diff']:+8.4f} {hr['np_0_4']['diff']:+8.4f} {tw['enveda_0_4']['diff']:+8.4f} | "
                f"{verdict:>12s}"
            )

        oof = _oof_select(mols_df, pm_by_cut, has_ref_mids, n_boot=10_000)
        nr_o = oof["modes"]["noref"]
        tw_o = oof["modes"]["twins"]
        hr_o = oof["has_ref_twins"]
        print(
            f"  {'OOF':>4s} | {nr_o['np_0_4']['diff']:+9.4f} {nr_o['enveda_0_4']['diff']:+9.4f} "
            f"{nr_o['enveda_light_le348']['diff']:+8.4f} {nr_o['timsbench']['diff']:+7.4f} "
            f"{nr_o['np_cho']['diff']:+8.4f} {nr_o['np_both_polarities']['diff']:+8.4f} | "
            f"{tw_o['np_0_4']['diff']:+8.4f} {hr_o['np_0_4']['diff']:+8.4f} {tw_o['enveda_0_4']['diff']:+8.4f} | "
            f"{oof['verdict']:>12s}"
        )
        print(f"  OOF fold choices: {oof['fold_choices']}")

        results["stacks"][stack_name] = {
            "sweep": sweep_rows,
            "oof": oof,
        }

    out_path = Path(__file__).resolve().parent / "sweep_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[4/4] Wrote {out_path} in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
