"""Post-simulation evaluation of W11-#61 (`best.pt` vs paired `s3_arm3_v2.pt` baseline) under
the 4 December 2026 User Ruling:
  1. Pure 100% swap (`w11_swap`)
  2. Gate #4 calibrated 50/50 blend (`w11_blend50`, plus raw 50/50)
  3. Strict 5-fold OOF non-negative low-weight (`w in [0.0, 0.25]`) additive channel (`w11_oof_add`)
  4. Strict 5-fold OOF CHO-gated & heavy-CHO (`>348 Da`) regime-gated channels (`w11_oof_cho_regime`)
All evaluated with exact 0% per-molecule shrinkage, frozen priors, 10,000-rep paired bootstrap CIs,
on BOTH `wave_d_s4_t1a` and `wave_d_s4_t1a_v2_t1c`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import judge
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.paths import INPUTS
from pipeline.results.track1_w9d_analogue_prior.common import (
    Dev04T1Av2T1CHarness,
    paired_diff,
    summarize_against_base,
)

G2_COLS = ("g2_pos_cos", "g2_pos_ent", "g2_cos", "g2_ent", "g2_hybrid")
SLICES = ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "np_cho", "np_chno", "dev_pubchem_only", "dev_0_4")
MODES = ("noref", "twins", "nolib")


def _extract_rr(df: pd.DataFrame, mols_df: pd.DataFrame, mode: str) -> np.ndarray:
    col = f"rr_{mode}"
    return df.set_index("molecule_id")[col].reindex(mols_df["molecule_id"]).fillna(0.0).to_numpy(dtype=np.float64)


def _is_cho_smiles_mask(base_df: pd.DataFrame) -> np.ndarray:
    """Leak-free candidate-level CHO indicator: True iff candidate SMILES has only C, H, O atoms."""
    from rdkit import Chem

    cache: dict[str, bool] = {}
    out = np.zeros(len(base_df), dtype=bool)
    for i, s in enumerate(base_df["smiles"].astype(str).tolist()):
        v = cache.get(s)
        if v is None:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                v = False
            else:
                v = all(a.GetAtomicNum() in (1, 6, 8) for a in mol.GetAtoms())
            cache[s] = v
        out[i] = v
    return out


def _blend_channel(
    g2_base: pd.DataFrame,
    g2_w11: pd.DataFrame,
    w: float,
    *,
    row_mask: np.ndarray | None = None,
    std_calibrate: bool = True,
    cal_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Create blended `glacier_v2` channel: `base + w * (w11_cal - base)` on `row_mask` (or all rows)."""
    out = g2_base.copy()
    if w == 0.0:
        return out
    for col in G2_COLS:
        vb = g2_base[col].to_numpy(dtype=np.float64)
        vw = g2_w11[col].to_numpy(dtype=np.float64)
        valid = np.isfinite(vb) & np.isfinite(vw)
        if std_calibrate:
            cm = valid if cal_mask is None else (valid & cal_mask)
            if cm.sum() >= 10:
                mb, sb = float(np.mean(vb[cm])), float(np.std(vb[cm]))
                mw, sw = float(np.mean(vw[cm])), float(np.std(vw[cm]))
                if sw > 1e-8 and sb > 1e-8:
                    vw_eff = (vw - mw) * (sb / sw) + mb
                else:
                    vw_eff = vw
            else:
                vw_eff = vw
        else:
            vw_eff = vw
        use = valid if row_mask is None else (valid & row_mask)
        blended = np.where(use, vb + float(w) * (vw_eff - vb), vb)
        out[col] = blended
    return out


def _score_both_stacks(
    mols_df: pd.DataFrame,
    base_df: pd.DataFrame,
    channels_cube: dict[str, pd.DataFrame],
    g2_df: pd.DataFrame,
    spec: Any,
    cube_dir: Path,
    v2_hook: Any,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    ch = dict(channels_cube)
    ch["glacier_v2"] = g2_df
    df_t1a = judge.score_arrangement_on_cube(mols_df, base_df, ch, spec, tier="dev04", modes=MODES, cube_dir=cube_dir)
    df_v2 = judge.score_arrangement_on_cube(mols_df, base_df, ch, spec, tier="dev04", modes=MODES, hook=v2_hook, cube_dir=cube_dir)
    rr_t1a = {m: _extract_rr(df_t1a, mols_df, m) for m in MODES}
    rr_v2 = {m: _extract_rr(df_v2, mols_df, m) for m in MODES}
    return rr_t1a, rr_v2


def _summarize_t1a(cand_rr: dict[str, np.ndarray], base_rr: dict[str, np.ndarray], masks: dict[str, np.ndarray]) -> dict[str, Any]:
    return {
        mode: {sl: paired_diff(cand_rr[mode], base_rr[mode], masks[sl]) for sl in SLICES}
        for mode in MODES
    }


def _select_oof(
    grid_rr: dict[Any, dict[str, np.ndarray]],
    base_rr: dict[str, np.ndarray],
    mols_df: pd.DataFrame,
    masks: dict[str, np.ndarray],
    *,
    tims_floor: float = -0.0010,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Strict 5-fold OOF selection on `fold` (0..4) maximizing `np_0_4` `noref` MRR@25 subject to `timsbench >= tims_floor`."""
    folds = mols_df["fold"].astype(str).to_numpy()
    np_mask = masks["np_0_4"]
    tb_mask = masks["timsbench"]
    oof_rr = {m: base_rr[m].copy() for m in MODES}
    chosen_by_fold: dict[str, Any] = {}

    for f in ("0", "1", "2", "3", "4"):
        tr = folds != f
        te = folds == f
        best_key = None
        best_gain = -1e9
        for key, rr in grid_rr.items():
            np_tr = np_mask & tr
            tb_tr = tb_mask & tr
            g_np = float(np.mean(rr["noref"][np_tr] - base_rr["noref"][np_tr])) if np_tr.any() else 0.0
            g_tb = float(np.mean(rr["noref"][tb_tr] - base_rr["noref"][tb_tr])) if tb_tr.any() else 0.0
            if g_tb < tims_floor:
                continue
            if g_np > best_gain:
                best_gain = g_np
                best_key = key
        if best_key is None:
            best_key = next(iter(grid_rr.keys()))
        chosen_by_fold[f] = {"selected": str(best_key), "train_np_0_4_gain": round(best_gain, 6)}
        for m in MODES:
            oof_rr[m][te] = grid_rr[best_key][m][te]

    # Molecules outside folds 0..4 (if any, e.g. timsbench fold='tims' or similar) use modal fold weight
    non_04 = ~np.isin(folds, ["0", "1", "2", "3", "4"])
    if non_04.any():
        # Majority vote across the 5 folds
        from collections import Counter
        modal_str = Counter(v["selected"] for v in chosen_by_fold.values()).most_common(1)[0][0]
        modal_key = next(k for k in grid_rr.keys() if str(k) == modal_str)
        chosen_by_fold["non_0_4_modal"] = str(modal_key)
        for m in MODES:
            oof_rr[m][non_04] = grid_rr[modal_key][m][non_04]

    return oof_rr, chosen_by_fold


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate W11-#61 swap, 50/50 blend, OOF additive, and OOF CHO-regime channels")
    ap.add_argument("--base-channel", required=True)
    ap.add_argument("--w11-channel", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base_df = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels_cube = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}
    masks = judge.build_slice_masks(mols_df, tier="dev04")

    g2_base = pq.read_table(args.base_channel).to_pandas()
    g2_w11 = pq.read_table(args.w11_channel).to_pandas()

    harness = Dev04T1Av2T1CHarness()

    def v2_hook(ds: str, ctx: dict[str, Any]):
        cached = harness.cache[(ds, ctx["mode"])]
        ctx2 = dict(ctx)
        ctx2["lib_sim"] = cached["lib"]
        ctx2["lib_cut"] = cached["eff_cut"]
        return BDN.cube_hook_recommended(ds, ctx2)

    # Baseline (paired s3_arm3_v2)
    base_t1a_rr, base_v2_rr = _score_both_stacks(mols_df, base_df, channels_cube, g2_base, spec, cube_dir, v2_hook)

    # Leak-free candidate-level CHO and heavy-CHO (>348 Da) masks
    shortlist_mask = base_df["in_shortlist"].to_numpy(dtype=bool)
    cho_row_mask = _is_cho_smiles_mask(base_df)
    mol_heavy = (~mols_df["is_light_le348"].to_numpy(dtype=bool))
    heavy_by_mid = dict(zip(mols_df["molecule_id"].astype(str), mol_heavy.tolist()))
    heavy_row_mask = base_df["molecule_id"].astype(str).map(heavy_by_mid).fillna(False).to_numpy(dtype=bool)
    heavy_cho_row_mask = cho_row_mask & heavy_row_mask

    # Pre-score fixed weights for global, CHO-only, and heavy-CHO (>348 Da) regimes
    global_weights = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 1.00)
    grid_global_t1a: dict[float, dict[str, np.ndarray]] = {0.0: base_t1a_rr}
    grid_global_v2: dict[float, dict[str, np.ndarray]] = {0.0: base_v2_rr}
    sweep_global_v2: dict[str, Any] = {}

    for w in global_weights[1:]:
        g2_b = _blend_channel(g2_base, g2_w11, w, std_calibrate=True, cal_mask=shortlist_mask)
        rt1a, rv2 = _score_both_stacks(mols_df, base_df, channels_cube, g2_b, spec, cube_dir, v2_hook)
        grid_global_t1a[w] = rt1a
        grid_global_v2[w] = rv2
        s_v2 = summarize_against_base(rv2, base_v2_rr, harness.masks, harness.has_ref_mask, modes=MODES)
        sweep_global_v2[f"w={w:.2f}"] = {
            "np_0_4_noref": s_v2["noref"]["np_0_4"],
            "enveda_0_4_noref": s_v2["noref"]["enveda_0_4"],
            "timsbench_noref": s_v2["noref"]["timsbench"],
            "np_cho_noref": s_v2["noref"]["np_cho"],
            "np_chno_noref": s_v2["noref"]["np_chno"],
            "dev_0_4_noref": s_v2["noref"]["dev_0_4"],
        }
        print(
            f"[global cal w={w:.2f}] v2 noref: np={s_v2['noref']['np_0_4']['diff']:+.4f} "
            f"env={s_v2['noref']['enveda_0_4']['diff']:+.4f} tb={s_v2['noref']['timsbench']['diff']:+.4f} "
            f"cho={s_v2['noref']['np_cho']['diff']:+.4f} chno={s_v2['noref']['np_chno']['diff']:+.4f}",
            flush=True,
        )

    # Also evaluate raw (uncalibrated) 50/50 blend and raw 100% swap for Gate #4 comparison
    g2_blend50_raw = _blend_channel(g2_base, g2_w11, 0.50, std_calibrate=False)
    b50raw_t1a, b50raw_v2 = _score_both_stacks(mols_df, base_df, channels_cube, g2_blend50_raw, spec, cube_dir, v2_hook)
    swap_raw_t1a, swap_raw_v2 = _score_both_stacks(mols_df, base_df, channels_cube, g2_w11, spec, cube_dir, v2_hook)

    # Strict 5-fold OOF low-weight additive channel (w in [0.0, 0.25])
    add_grid_t1a = {w: grid_global_t1a[w] for w in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)}
    add_grid_v2 = {w: grid_global_v2[w] for w in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)}
    oof_add_t1a, oof_add_folds_t1a = _select_oof(add_grid_t1a, base_t1a_rr, mols_df, masks)
    oof_add_v2, oof_add_folds_v2 = _select_oof(add_grid_v2, base_v2_rr, mols_df, masks)

    # CHO-gated and heavy-CHO (>348 Da) regime-gated grids
    regime_grid_t1a: dict[tuple[str, float], dict[str, np.ndarray]] = {("none", 0.0): base_t1a_rr}
    regime_grid_v2: dict[tuple[str, float], dict[str, np.ndarray]] = {("none", 0.0): base_v2_rr}
    sweep_regime_v2: dict[str, Any] = {}
    for rname, rmask in (("cho_only", cho_row_mask), ("heavy_cho_348", heavy_cho_row_mask)):
        for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 1.00):
            g2_r = _blend_channel(g2_base, g2_w11, w, row_mask=rmask, std_calibrate=True, cal_mask=shortlist_mask)
            rt1a, rv2 = _score_both_stacks(mols_df, base_df, channels_cube, g2_r, spec, cube_dir, v2_hook)
            regime_grid_t1a[(rname, w)] = rt1a
            regime_grid_v2[(rname, w)] = rv2
            s_v2 = summarize_against_base(rv2, base_v2_rr, harness.masks, harness.has_ref_mask, modes=MODES)
            sweep_regime_v2[f"{rname}_w={w:.2f}"] = {
                "np_0_4_noref": s_v2["noref"]["np_0_4"],
                "enveda_0_4_noref": s_v2["noref"]["enveda_0_4"],
                "timsbench_noref": s_v2["noref"]["timsbench"],
                "np_cho_noref": s_v2["noref"]["np_cho"],
                "np_chno_noref": s_v2["noref"]["np_chno"],
            }
            print(
                f"[{rname:13s} w={w:.2f}] v2 noref: np={s_v2['noref']['np_0_4']['diff']:+.4f} "
                f"env={s_v2['noref']['enveda_0_4']['diff']:+.4f} tb={s_v2['noref']['timsbench']['diff']:+.4f} "
                f"cho={s_v2['noref']['np_cho']['diff']:+.4f}",
                flush=True,
            )

    oof_cho_t1a, oof_cho_folds_t1a = _select_oof(regime_grid_t1a, base_t1a_rr, mols_df, masks)
    oof_cho_v2, oof_cho_folds_v2 = _select_oof(regime_grid_v2, base_v2_rr, mols_df, masks)

    out = {
        "arms": {
            "w11_swap_raw": {
                "vs_wave_d_s4_t1a": _summarize_t1a(swap_raw_t1a, base_t1a_rr, masks),
                "vs_wave_d_s4_t1a_v2_t1c": summarize_against_base(swap_raw_v2, base_v2_rr, harness.masks, harness.has_ref_mask, modes=MODES),
            },
            "w11_swap_cal": {
                "vs_wave_d_s4_t1a": _summarize_t1a(grid_global_t1a[1.00], base_t1a_rr, masks),
                "vs_wave_d_s4_t1a_v2_t1c": summarize_against_base(grid_global_v2[1.00], base_v2_rr, harness.masks, harness.has_ref_mask, modes=MODES),
            },
            "w11_blend50_cal": {
                "vs_wave_d_s4_t1a": _summarize_t1a(grid_global_t1a[0.50], base_t1a_rr, masks),
                "vs_wave_d_s4_t1a_v2_t1c": summarize_against_base(grid_global_v2[0.50], base_v2_rr, harness.masks, harness.has_ref_mask, modes=MODES),
            },
            "w11_blend50_raw": {
                "vs_wave_d_s4_t1a": _summarize_t1a(b50raw_t1a, base_t1a_rr, masks),
                "vs_wave_d_s4_t1a_v2_t1c": summarize_against_base(b50raw_v2, base_v2_rr, harness.masks, harness.has_ref_mask, modes=MODES),
            },
            "w11_oof_add": {
                "folds_t1a": oof_add_folds_t1a,
                "folds_v2": oof_add_folds_v2,
                "vs_wave_d_s4_t1a": _summarize_t1a(oof_add_t1a, base_t1a_rr, masks),
                "vs_wave_d_s4_t1a_v2_t1c": summarize_against_base(oof_add_v2, base_v2_rr, harness.masks, harness.has_ref_mask, modes=MODES),
            },
            "w11_oof_cho_regime": {
                "folds_t1a": oof_cho_folds_t1a,
                "folds_v2": oof_cho_folds_v2,
                "vs_wave_d_s4_t1a": _summarize_t1a(oof_cho_t1a, base_t1a_rr, masks),
                "vs_wave_d_s4_t1a_v2_t1c": summarize_against_base(oof_cho_v2, base_v2_rr, harness.masks, harness.has_ref_mask, modes=MODES),
            },
        },
        "sweeps_v2_noref": {
            "global_cal": sweep_global_v2,
            "cho_regime_cal": sweep_regime_v2,
        },
        "seconds": round(time.time() - t0, 1),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[eval-blends-oof] Wrote {out_p} in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
