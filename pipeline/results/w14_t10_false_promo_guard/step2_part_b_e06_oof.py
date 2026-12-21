#!/usr/bin/env python3
"""Wave 14 T10 — Step 2B: `E06` Dual-Family Marginal `[eff_cut, 0.85)` Veto Strict 5-Fold Nested OOF (0 CU).

Tests zero-prior dual-family disagreement strictly on marginal promotions `[eff_cut, 0.85)`:
  `shortlist_z(w13c1_h2) < -tau_w13` AND `shortlist_z(glacier_v2) < -tau_g2`
  (NEVER touches `lib_sim >= 0.85`! Exact `0%` prior shrinkage; zero candidate-prior features!)
comparing:
  - `unpromote`: set vetoed marginal `lib_sim = NaN` before ordering
  - `soft_rank2`: demote vetoed Rank-1 marginal hit to Rank 2 (swap Rank 1 & Rank 2)

Baseline: `wave_d_s4_t1a_v2_t1c` + live `W13-C1` (`weight=0.015, h1_frac=0.25`, variance-locked)
on `dev04_cube` (`DEV_DATASETS`, `noref` + `twins`).

Strict safety gates required to KEEP Part B:
  - `public_np` (`np_0_4`) `twins` delta >= -0.0005
  - `enveda_0_4` `twins` delta == +0.0000
  - `timsbench` `twins` delta == +0.0000
  - Positive `noref` gain on `dev04` without regressing `enveda_0_4` or `timsbench`.

Hard rules: 0 CU, `casmi_files_read = 0`, `sealed_1_3` NOT read.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.results.w14_t10_false_promo_guard import false_promo_guard as FPG
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.subformula_ranker import scorer as SR_SCORER

OUT_DIR = Path(__file__).resolve().parent
W13C1_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _mrr_per_mol(
    mol_arr: np.ndarray,
    n_mol: int,
    perm: np.ndarray,
    is_answer: np.ndarray,
    cut: int = CUT,
) -> np.ndarray:
    rr = np.zeros(n_mol, dtype=np.float64)
    if len(perm) == 0:
        return rr
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol), side="left")
    ends = np.searchsorted(pm, np.arange(n_mol), side="right")
    ans_p = is_answer[perm]
    for m in range(n_mol):
        s, e = int(starts[m]), int(ends[m])
        if s >= e:
            continue
        hi = min(e, s + cut)
        hits = np.nonzero(ans_p[s:hi])[0]
        if len(hits):
            rr[m] = 1.0 / float(int(hits[0]) + 1)
    return rr


def _load_w13c1_raw() -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    df = pq.read_table(W13C1_PQ, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"]).to_pandas()
    DC.assert_no_casmi(df["dataset"].unique().tolist())
    out: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for (ds, mid), grp in df.groupby(["dataset", "molecule_id"], sort=False):
        d: dict[str, tuple[float, float]] = {}
        for k, h2, h1 in zip(
            grp["key"].astype(str),
            grp["h2"].to_numpy(dtype=np.float64),
            grp["h1_bce"].to_numpy(dtype=np.float64),
        ):
            if k not in d or (math.isfinite(h2) and (not math.isfinite(d[k][0]) or h2 > d[k][0])):
                d[k] = (float(h2), float(h1))
        out[(str(ds), str(mid))] = d
    return out


def build_dev04_state() -> dict[str, Any]:
    """Build exact per-dataset (noref, twins) baseline arrays matching wave_d_s4_t1a_v2_t1c + W13-C1."""
    cube_dir = INPUTS / "dev04_cube"
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(mols_df["dataset"].unique().tolist())
    mols_dev04 = mols_df[mols_df["is_dev04"].astype(bool)].copy().reset_index(drop=True)
    assert (mols_dev04["fold"].astype(str) != "external_check").all()
    base_df = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    DC.assert_no_casmi(base_df["dataset"].unique().tolist())
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}
    g2_df = channels["glacier_v2"]
    w13_lookup = _load_w13c1_raw()

    ref = Reference(INPUTS / "isomer_rank" / "reference")
    cfg_v2 = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")

    # Capture per-(dataset, mode) arrays from judge's exact scoring hook
    captured: dict[tuple[str, str], dict[str, Any]] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        mode = str(ctx["mode"])
        mols = list(ctx["mols"])
        n_mol = len(mols)
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sub = ctx["candidates"]
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        keys = sub["key"].astype(str).tolist()
        in_sl = sub["in_shortlist"].to_numpy(dtype=bool)

        # 1. Exact t1a_v2 library scores & effective cutoff
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp_path = resolve(run_dir / "spectra")
        sp = read_spectra(sp_path, mols)
        key_index = ref.key_index(keys)
        hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
        min_m = int(cfg_v2.library_min_matched)
        e180_mm = int(cfg_v2.e180_high_gate_min_matched)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        lib_v2, _, _, _ = LM.library_matches(
            ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
            metric=str(cfg_v2.library_metric), cross_adduct=bool(cfg_v2.library_cross_adduct),
            below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
            adduct_floor=float(cfg_v2.lib_floor), per_candidate_min_matched=per_cand_mm,
            polarity_blend=float(cfg_v2.library_polarity_blend),
            min_linear_cosine=float(cfg_v2.library_min_linear_cosine),
        )
        eff_cut = LM.effective_library_cutoff(
            float(cfg_v2.library_cutoff), mol_arr, sp,
            e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg_v2.e180_high_gate_cutoff),
            light_cutoff=cfg_v2.library_light_cutoff, light_precursor_mz=float(cfg_v2.library_light_precursor_mz),
        )

        # 2. Attach raw W13-C1 (h2, h1_bce) and raw GLACIER v2 (g2_hybrid)
        n = len(sub)
        h2_raw = np.full(n, np.nan, dtype=np.float64)
        h1_raw = np.full(n, np.nan, dtype=np.float64)
        for i, (m_i, k) in enumerate(zip(mol_arr, keys)):
            wm = w13_lookup.get((ds, mols[int(m_i)]))
            if wm is not None:
                v = wm.get(k)
                if v is not None:
                    h2_raw[i], h1_raw[i] = v[0], v[1]

        # Match g2_hybrid by (molecule_id, orig_row)
        g2_ds = g2_df[g2_df["dataset"] == ds]
        g2_map = {
            (str(m), int(r)): float(v)
            for m, r, v in zip(g2_ds["molecule_id"], g2_ds["orig_row"], g2_ds["g2_hybrid"])
        }
        g2_raw = np.array(
            [g2_map.get((str(m), int(r)), np.nan) for m, r in zip(sub["molecule_id"], sub["orig_row"])],
            dtype=np.float64,
        )

        # 3. Apply W13-C1 variance-locked blend (weight=0.015, h1_frac=0.25) on shortlisted candidates
        tot = np.asarray(ctx["tot"], dtype=np.float64).copy()
        sp_col = np.asarray(ctx["sp"], dtype=np.float64).copy() if "sp" in ctx and ctx["sp"] is not None else None
        sl_idx = np.nonzero(in_sl)[0]
        if len(sl_idx) > 0:
            z_h2_all, _ = FPG.compute_shortlist_z_per_mol(mol_arr, n_mol, h2_raw, in_shortlist=in_sl)
            z_h1_all, _ = FPG.compute_shortlist_z_per_mol(mol_arr, n_mol, h1_raw, in_shortlist=in_sl)
            if sp_col is not None:
                sp_sl_new, _ = SR_SCORER.apply_variance_locked_blend(
                    sp_col[sl_idx], z_h2_all[sl_idx], z_h1_all[sl_idx],
                    mol_arr[sl_idx], n_mol, weight=0.015, h1_frac=0.25,
                )
                tot[sl_idx] = tot[sl_idx] + (sp_sl_new - sp_col[sl_idx])
        else:
            z_h2_all = np.zeros(n, dtype=np.float64)

        # 4. Apply Track 1C Batch Delta Network
        ctx_c = dict(ctx)
        ctx_c["tot"] = tot
        ctx_c["lib_sim"] = lib_v2
        ctx_c["lib_cut"] = eff_cut
        tot_bdn, lib_bdn, cut_bdn = BDN.cube_hook_recommended(ds, ctx_c)

        # Precompute shortlist z-scores for W13-C1 H2 and GLACIER v2
        z_h2, valid_h2 = FPG.compute_shortlist_z_per_mol(mol_arr, n_mol, h2_raw, in_shortlist=in_sl)
        z_g2, valid_g2 = FPG.compute_shortlist_z_per_mol(mol_arr, n_mol, g2_raw, in_shortlist=in_sl)

        captured[(ds, mode)] = {
            "mols": mols,
            "n_mol": n_mol,
            "mol_arr": mol_arr,
            "tot": np.nan_to_num(np.asarray(tot_bdn, dtype=np.float64), nan=-1e9),
            "frank": sub["formula_rank"].to_numpy(dtype=np.int32),
            "is_answer": sub["is_answer"].to_numpy(dtype=bool),
            "in_shortlist": in_sl,
            "lib_sim": np.asarray(lib_bdn, dtype=np.float64),
            "eff_cut": np.asarray(cut_bdn, dtype=np.float64),
            "h2_raw": h2_raw,
            "g2_raw": g2_raw,
            "z_h2": z_h2,
            "valid_h2": valid_h2,
            "z_g2": z_g2,
            "valid_g2": valid_g2,
        }
        return tot_bdn, lib_bdn, cut_bdn

    _log("Scoring dev04_cube baseline (wave_d_s4_t1a_v2_t1c + W13-C1) for noref & twins...")
    judge.score_arrangement_on_cube(
        mols_df, base_df, channels, spec, tier="dev04", modes=("noref", "twins"),
        hook=_capture_hook, cube_dir=cube_dir,
    )
    return {"mols_df": mols_dev04, "captured": captured}


def eval_cell_on_state(
    state: dict[str, Any],
    *,
    veto_mode: str,
    tau_w13: float | None,
    tau_g2: float | None,
) -> dict[str, np.ndarray]:
    """Return per-molecule RR arrays keyed by `(dataset, mode)`."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for (ds, mode), d in state["captured"].items():
        mol_arr = d["mol_arr"]
        n_mol = d["n_mol"]
        tot = d["tot"]
        frank = d["frank"]
        lib_sim = d["lib_sim"]
        eff_cut = d["eff_cut"]

        if tau_w13 is None and tau_g2 is None:
            perm, _ = rank_score.order(mol_arr, tot, frank, lib_sim, eff_cut)
        else:
            fin_lib = np.isfinite(lib_sim)
            marginal = fin_lib & (lib_sim >= eff_cut) & (lib_sim < FPG.MARGINAL_PROMO_UPPER)
            fail = np.ones(len(lib_sim), dtype=bool)
            if tau_w13 is not None:
                fail &= d["valid_h2"] & (d["z_h2"] < -float(tau_w13))
            if tau_g2 is not None:
                fail &= d["valid_g2"] & (d["z_g2"] < -float(tau_g2))
            veto_mask = marginal & fail
            if veto_mode == "unpromote":
                lib_use = lib_sim.copy()
                lib_use[veto_mask] = np.nan
                perm, _ = rank_score.order(mol_arr, tot, frank, lib_use, eff_cut)
            elif veto_mode == "soft_rank2":
                perm, prom = rank_score.order(mol_arr, tot, frank, lib_sim, eff_cut)
                perm, _ = FPG.apply_soft_rank2_demotion(mol_arr, n_mol, perm, prom, veto_mask)
            else:
                raise ValueError(veto_mode)

        out[(ds, mode)] = _mrr_per_mol(mol_arr, n_mol, perm, d["is_answer"])
    return out


def summarize_vs_base(
    mols_df: pd.DataFrame,
    state: dict[str, Any],
    base_rr: dict[tuple[str, str], np.ndarray],
    cand_rr: dict[tuple[str, str], np.ndarray],
    fold_mask_fn=None,
) -> dict[str, float]:
    """Compute MRR deltas on enveda_0_4, timsbench, np_0_4 (public_np), gnps_0_4, all_dev04."""
    # Map (dataset, molecule_id) -> fold
    fold_map = {
        (str(d), str(m)): int(f)
        for d, m, f in zip(mols_df["dataset"], mols_df["molecule_id"], mols_df["fold"])
    }
    res: dict[str, float] = {}
    for mode in ("noref", "twins"):
        by_ds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ds in DC.DEV_DATASETS:
            if (ds, mode) not in base_rr:
                continue
            mids = state["captured"][(ds, mode)]["mols"]
            f_arr = np.array([fold_map.get((ds, m), -1) for m in mids], dtype=np.int64)
            is_d04 = f_arr >= 0
            keep = is_d04 if fold_mask_fn is None else (is_d04 & fold_mask_fn(f_arr))
            if not np.any(keep):
                continue
            by_ds[ds] = (base_rr[(ds, mode)][keep], cand_rr[(ds, mode)][keep])

        def _delta(ds_list: list[str]) -> float:
            b = np.concatenate([by_ds[d][0] for d in ds_list if d in by_ds])
            c = np.concatenate([by_ds[d][1] for d in ds_list if d in by_ds])
            return float(np.mean(c - b)) if len(b) else 0.0

        res[f"enveda_0_4_{mode}"] = _delta(["enveda_natural_products"])
        res[f"timsbench_{mode}"] = _delta(["timsbench_plant_standards"])
        res[f"public_np_{mode}"] = _delta(["public_natural_products"])
        res[f"gnps_0_4_{mode}"] = _delta(["gnps_timstof_stress"])
        res[f"all_dev04_{mode}"] = _delta(list(DC.DEV_DATASETS))
    return res


def main() -> int:
    t0 = time.time()
    state = build_dev04_state()
    mols_df = state["mols_df"]
    base_rr = eval_cell_on_state(state, veto_mode="unpromote", tau_w13=None, tau_g2=None)

    # Diagnostic: count marginal promotions on enveda_0_4 and public_np
    diag_counts: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
        for mode in ("noref", "twins"):
            d = state["captured"][(ds, mode)]
            lib, cut = d["lib_sim"], d["eff_cut"]
            prom = np.isfinite(lib) & (lib >= cut)
            marg = prom & (lib < FPG.MARGINAL_PROMO_UPPER)
            hi = prom & (lib >= FPG.MARGINAL_PROMO_UPPER)
            diag_counts[f"{ds}_{mode}"] = {
                "n_prom_cands": int(prom.sum()),
                "n_marginal_cands": int(marg.sum()),
                "n_high_ge085_cands": int(hi.sum()),
            }

    # Build grid: dual-family + single-family ablations across unpromote and soft_rank2
    grid: list[tuple[str, float | None, float | None]] = []
    taus = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    for vmode in ("unpromote", "soft_rank2"):
        for tw in taus:
            for tg in taus:
                grid.append((vmode, tw, tg))
        # Single-family ablations
        for tw in taus:
            grid.append((vmode, tw, None))
        for tg in taus:
            grid.append((vmode, None, tg))

    _log(f"Evaluating {len(grid)} E06 cells on dev04_cube (noref + twins)...")
    cell_rrs: list[dict[tuple[str, str], np.ndarray]] = []
    fixed_table: list[dict[str, Any]] = []
    for vmode, tw, tg in grid:
        rr = eval_cell_on_state(state, veto_mode=vmode, tau_w13=tw, tau_g2=tg)
        cell_rrs.append(rr)
        s = summarize_vs_base(mols_df, state, base_rr, rr)
        passes_twins = (
            s["public_np_twins"] >= -0.0005 - 1e-12
            and s["enveda_0_4_twins"] >= -1e-12
            and s["timsbench_twins"] >= -1e-12
        )
        fixed_table.append(
            {
                "mode": vmode,
                "tau_w13": tw,
                "tau_g2": tg,
                "passes_twins_gate": bool(passes_twins),
                **{k: round(v, 6) for k, v in s.items()},
            }
        )

    # Strict 5-fold nested OOF selection:
    # For each mode family (unpromote, soft_rank2, both), pick best cell on train folds (f != test_f)
    # satisfying twins safety on train folds (public_np_twins >= -0.0005, enveda_0_4_twins >= 0,
    # timsbench_twins >= 0) maximizing all_dev04_noref + enveda_0_4_noref (fallback to no-op if none > 0).
    fold_map = {
        (str(d), str(m)): int(f)
        for d, m, f in zip(mols_df["dataset"], mols_df["molecule_id"], mols_df["fold"])
    }
    nested_oof: dict[str, Any] = {}
    for family_name, allowed_modes in (
        ("unpromote_dual", ("unpromote",)),
        ("soft_rank2_dual", ("soft_rank2",)),
        ("either_dual", ("unpromote", "soft_rank2")),
    ):
        oof_rr = {k: v.copy() for k, v in base_rr.items()}
        chosen_per_fold = []
        for test_f in range(5):
            best_idx = -1
            best_obj = 0.0
            for idx, (vmode, tw, tg) in enumerate(grid):
                if vmode not in allowed_modes or tw is None or tg is None:
                    continue
                s_tr = summarize_vs_base(
                    mols_df, state, base_rr, cell_rrs[idx], fold_mask_fn=lambda fa, tf=test_f: fa != tf
                )
                safe_tr = (
                    s_tr["public_np_twins"] >= -0.0005 - 1e-12
                    and s_tr["enveda_0_4_twins"] >= -1e-12
                    and s_tr["timsbench_twins"] >= -1e-12
                    and s_tr["enveda_0_4_noref"] >= -1e-12
                    and s_tr["timsbench_noref"] >= -1e-12
                )
                if not safe_tr:
                    continue
                obj = s_tr["public_np_noref"] + 2.0 * s_tr["enveda_0_4_noref"]
                if obj > best_obj + 1e-9:
                    best_obj = obj
                    best_idx = idx
            if best_idx >= 0:
                vmode, tw, tg = grid[best_idx]
                chosen_per_fold.append({"fold": test_f, "mode": vmode, "tau_w13": tw, "tau_g2": tg, "train_obj": round(best_obj, 6)})
                for (ds, mode), arr in cell_rrs[best_idx].items():
                    mids = state["captured"][(ds, mode)]["mols"]
                    f_arr = np.array([fold_map.get((ds, m), -1) for m in mids], dtype=np.int64)
                    mask = f_arr == test_f
                    oof_rr[(ds, mode)][mask] = arr[mask]
            else:
                chosen_per_fold.append({"fold": test_f, "mode": "noop", "tau_w13": None, "tau_g2": None, "train_obj": 0.0})
        s_oof = summarize_vs_base(mols_df, state, base_rr, oof_rr)
        passes_oof = (
            s_oof["public_np_twins"] >= -0.0005 - 1e-12
            and s_oof["enveda_0_4_twins"] >= -1e-12
            and s_oof["timsbench_twins"] >= -1e-12
            and s_oof["enveda_0_4_noref"] >= -1e-12
            and s_oof["timsbench_noref"] >= -1e-12
            and (s_oof["public_np_noref"] > 0.0005 or s_oof["enveda_0_4_noref"] > 0.0005)
        )
        nested_oof[family_name] = {
            "passes_gate": bool(passes_oof),
            "deltas": {k: round(v, 6) for k, v in s_oof.items()},
            "chosen_per_fold": chosen_per_fold,
        }

    # Sort passing fixed cells by public_np_noref desc
    passing_fixed = [r for r in fixed_table if r["passes_twins_gate"]]
    passing_fixed.sort(key=lambda r: -(r["public_np_noref"] + 2.0 * r["enveda_0_4_noref"]))
    best_overall = sorted(fixed_table, key=lambda r: -(r["public_np_noref"] + 2.0 * r["enveda_0_4_noref"]))[:10]

    part_b_verdict = "KEEP" if any(v["passes_gate"] for v in nested_oof.values()) else "DROP"

    report = {
        "experiment": "w14_t10_part_b_e06_dual_family_marginal_veto",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "marginal_upper": FPG.MARGINAL_PROMO_UPPER,
        "part_b_verdict": part_b_verdict,
        "diagnostic_counts": diag_counts,
        "nested_oof": nested_oof,
        "top10_passing_twins_fixed_cells": passing_fixed[:10],
        "top10_all_fixed_cells": best_overall,
        "n_cells_total": len(fixed_table),
        "n_cells_passing_twins": len(passing_fixed),
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = OUT_DIR / "part_b_e06_oof.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} in {report['elapsed_s']}s | Part B Verdict: {part_b_verdict}")
    for fam, info in nested_oof.items():
        d = info["deltas"]
        _log(
            f"  Nested OOF [{fam}] pass={info['passes_gate']}: "
            f"env_nr={d['enveda_0_4_noref']:+.5f}, tims_nr={d['timsbench_noref']:+.5f}, "
            f"np_nr={d['public_np_noref']:+.5f} | "
            f"env_tw={d['enveda_0_4_twins']:+.5f}, tims_tw={d['timsbench_twins']:+.5f}, "
            f"np_tw={d['public_np_twins']:+.5f}"
        )
    if passing_fixed:
        _log("Top 5 passing-twins fixed cells:")
        for r in passing_fixed[:5]:
            _log(
                f"  {r['mode']} w13={r['tau_w13']} g2={r['tau_g2']}: "
                f"env_nr={r['enveda_0_4_noref']:+.5f}, np_nr={r['public_np_noref']:+.5f}, "
                f"gnps_nr={r['gnps_0_4_noref']:+.5f} | "
                f"env_tw={r['enveda_0_4_twins']:+.5f}, tims_tw={r['timsbench_twins']:+.5f}, np_tw={r['public_np_twins']:+.5f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
