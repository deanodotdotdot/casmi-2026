"""Sweep clean, interpretable, zero-shrinkage OOF regime combiner hypotheses on dev04_cube."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.evaluation import judge as J
from pipeline.results.track1_regime_combiner import regime_combiner as RC

OUT_DIR = Path(__file__).resolve().parent
OOF_DIR = OUT_DIR / "oof_configs"

BASE4 = ["ranker", "glacier", "flare_v1", "flare_v2"]
RK4_7 = ["cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "glacier", "flare_v1", "flare_v2"]

EXPERIMENTS: list[dict[str, Any]] = [
    # A. 4-channel regime schemes (global_scale)
    {"name": "A1_np_global", "channels": BASE4, "regime_scheme": "global", "norm_mode": "global_scale"},
    {"name": "A2_adduct5", "channels": BASE4, "regime_scheme": "adduct5", "norm_mode": "global_scale", "context_l2_lambda": 2.0},
    {"name": "A3_polarity", "channels": BASE4, "regime_scheme": "polarity", "norm_mode": "global_scale", "context_l2_lambda": 2.0},
    {"name": "A4_polarity_lowl2", "channels": BASE4, "regime_scheme": "polarity", "norm_mode": "global_scale", "context_l2_lambda": 0.5},
    {"name": "A5_pred_cho", "channels": BASE4, "regime_scheme": "pred_cho", "norm_mode": "global_scale", "context_l2_lambda": 1.0},
    {"name": "A6_pol_x_cho", "channels": BASE4, "regime_scheme": "polarity_x_pred_cho", "norm_mode": "global_scale", "context_l2_lambda": 2.0},
    {"name": "A7_light_heavy", "channels": BASE4, "regime_scheme": "light_heavy", "norm_mode": "global_scale", "context_l2_lambda": 1.0},
    # B. Per-query normalization (4 channels)
    {"name": "B1_zscore_global", "channels": BASE4, "regime_scheme": "global", "norm_mode": "per_query_zscore"},
    {"name": "B2_zscore_damped_global", "channels": BASE4, "regime_scheme": "global", "norm_mode": "per_query_zscore_damped", "damping_alpha": 0.5},
    {"name": "B3_rankgauss_global", "channels": BASE4, "regime_scheme": "global", "norm_mode": "per_query_rank_gauss"},
    {"name": "B4_zscore_damped_pol", "channels": BASE4, "regime_scheme": "polarity", "norm_mode": "per_query_zscore_damped", "damping_alpha": 0.5, "context_l2_lambda": 2.0},
    {"name": "B5_zscore_damped_cho", "channels": BASE4, "regime_scheme": "pred_cho", "norm_mode": "per_query_zscore_damped", "damping_alpha": 0.5, "context_l2_lambda": 1.0},
    # C. Per-checkpoint ens4 ranker channels (7 channels)
    {"name": "C1_rk4_global", "channels": RK4_7, "regime_scheme": "global", "norm_mode": "global_scale"},
    {"name": "C2_rk4_polarity", "channels": RK4_7, "regime_scheme": "polarity", "norm_mode": "global_scale", "context_l2_lambda": 2.0},
    {"name": "C3_rk4_pred_cho", "channels": RK4_7, "regime_scheme": "pred_cho", "norm_mode": "global_scale", "context_l2_lambda": 1.0},
    {"name": "C4_rk4_zdamped_pol", "channels": RK4_7, "regime_scheme": "polarity", "norm_mode": "per_query_zscore_damped", "damping_alpha": 0.5, "context_l2_lambda": 2.0},
    # D. GLACIER sub-channel fusion
    {"name": "D1_g2ent_global", "channels": ["ranker", "g2_ent", "flare_v1", "flare_v2"], "regime_scheme": "global", "norm_mode": "global_scale"},
    {"name": "D2_g2ent_hyb_global", "channels": ["ranker", "glacier", "g2_ent", "flare_v1", "flare_v2"], "regime_scheme": "global", "norm_mode": "global_scale"},
    {"name": "D3_g2ent_hyb_polarity", "channels": ["ranker", "glacier", "g2_ent", "flare_v1", "flare_v2"], "regime_scheme": "polarity", "norm_mode": "global_scale", "context_l2_lambda": 2.0},
    {"name": "D4_rk4_g2ent_hyb_pol", "channels": ["cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "glacier", "g2_ent", "flare_v1", "flare_v2"], "regime_scheme": "polarity", "norm_mode": "global_scale", "context_l2_lambda": 2.0},
    {"name": "D5_g2all_global", "channels": ["ranker", "glacier", "g2_cos", "g2_ent", "g2_fwd_cov", "flare_v1", "flare_v2"], "regime_scheme": "global", "norm_mode": "global_scale"},
]


def _check_oof_shrinkage(bundle: dict[str, Any], oof_cfgs: dict[str, Any], regime_scheme: str) -> float:
    data = RC._extract_np_shortlist_data(bundle, regime_scheme)
    folds = data["folds"]
    mol_short = data["mol_short"]
    n_mol = data["n_mol"]
    wave_d_sp = data["wave_d_sp"]
    new_sp = wave_d_sp.copy()
    idx_all = np.arange(len(mol_short), dtype=np.int64)
    for f_val, cfg_f in oof_cfgs.items():
        sp_f, _ = RC.apply_regime_combiner(
            cfg_f, mol_short, idx_all, n_mol, data["ch_vals"], wave_d_sp, data["regimes"],
        )
        mask = (folds == f_val)[mol_short]
        new_sp[mask] = sp_f[mask]
    std_b = RC.scv2.mean_within_mol_std(wave_d_sp, mol_short, n_mol)
    std_n = RC.scv2.mean_within_mol_std(new_sp, mol_short, n_mol)
    return round(100.0 * (1.0 - std_n / std_b), 4)


def main() -> int:
    t0 = time.monotonic()
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    bundle = RC.load_cube_bundle()
    base_pm = J._load_frozen_baseline(bundle["cube_dir"], bundle["manifest"], "wave_d_s4")
    assert base_pm is not None, "wave_d_s4 frozen baseline missing from dev04_cube"

    base_spec = J.preset_arrangement("wave_d_s4", cube_dir=bundle["cube_dir"])
    rows: list[dict[str, Any]] = []

    hdr = (
        f"{'Variant':<24s} {'Verdict':<12s} {'NP04':>7s} {'NP_CHO':>7s} {'CHO_CI_lo':>9s} "
        f"{'NP_CHNO':>8s} {'Enveda':>7s} {'TimsB':>7s} {'PubCh':>7s} {'Twins':>7s} {'NoLib':>7s} {'Shrk%':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for exp in EXPERIMENTS:
        name = exp["name"]
        oof_cfgs = RC.fit_oof_combiners(
            bundle,
            channels=exp["channels"],
            regime_scheme=exp["regime_scheme"],
            norm_mode=exp["norm_mode"],
            damping_alpha=float(exp.get("damping_alpha", 0.5)),
            l2_prior_lambda=float(exp.get("l2_prior_lambda", 0.02)),
            context_l2_lambda=float(exp.get("context_l2_lambda", 2.0)),
            min_regime_mols=int(exp.get("min_regime_mols", 25)),
        )
        oof_path = OOF_DIR / f"{name}.json"
        oof_path.write_text(json.dumps(oof_cfgs, indent=2) + "\n", encoding="utf-8")

        # Seed hook cache with our already-loaded bundle for fast sweep
        RC._HOOK_CACHE[str(oof_path.resolve())] = {"oof_cfgs": oof_cfgs, "bundle": bundle}

        spec = dict(base_spec)
        spec["hook_oof_json"] = str(oof_path)
        var_pm = J.score_arrangement_on_cube(
            bundle["molecules"],
            bundle["base"],
            bundle["channels"],
            spec,
            tier="dev04",
            modes=J.LIB_MODES,
            hook=RC.judge_hook,
            cube_dir=bundle["cube_dir"],
        )
        report = J.compare_per_molecule(
            bundle["molecules"],
            base_pm,
            var_pm,
            tier="dev04",
            modes=J.LIB_MODES,
            n_boot=2000,
        )
        verdict, reasons = J.decide_verdict(report, tier="dev04", require_twins=True)
        oof_shrk = _check_oof_shrinkage(bundle, oof_cfgs, exp["regime_scheme"])

        nr = report["noref"]
        tw = report["twins"]
        nl = report["nolib"]
        row = {
            "name": name,
            "verdict": verdict,
            "reasons": reasons,
            "channels": exp["channels"],
            "regime_scheme": exp["regime_scheme"],
            "norm_mode": exp["norm_mode"],
            "oof_shrinkage_pct": oof_shrk,
            "train_max_abs_shrinkage_pct": round(max(abs(c["train_shrinkage_pct"]) for c in oof_cfgs.values()), 6),
            "np_0_4": nr["np_0_4"]["diff"],
            "np_0_4_ci": nr["np_0_4"]["ci95"],
            "np_cho": nr["np_cho"]["diff"],
            "np_cho_ci": nr["np_cho"]["ci95"],
            "np_chno": nr["np_chno"]["diff"],
            "enveda_0_4": nr["enveda_0_4"]["diff"],
            "timsbench": nr["timsbench"]["diff"],
            "dev_pubchem_only": nr["dev_pubchem_only"]["diff"],
            "np_0_4_twins": tw["np_0_4"]["diff"],
            "np_0_4_nolib": nl["np_0_4"]["diff"],
            "np_cho_nolib": nl["np_cho"]["diff"],
            "track3_gate_pass": bool(
                verdict == "KEEP"
                and nr["np_cho"]["diff"] >= 0.010
                and nr["np_cho"]["ci95"][0] > 0.0
                and nr["np_chno"]["diff"] >= -0.005
                and nr["enveda_0_4"]["diff"] >= 0.0
                and nr["timsbench"]["diff"] >= 0.0
            ),
            "oof_json": str(oof_path.relative_to(ROOT)),
            "fold0_global_weights": oof_cfgs["0"]["global_weights"],
        }
        rows.append(row)
        print(
            f"{name:<24s} {verdict:<12s} {row['np_0_4']:+7.4f} {row['np_cho']:+7.4f} {row['np_cho_ci'][0]:+9.4f} "
            f"{row['np_chno']:+8.4f} {row['enveda_0_4']:+7.4f} {row['timsbench']:+7.4f} {row['dev_pubchem_only']:+7.4f} "
            f"{row['np_0_4_twins']:+7.4f} {row['np_0_4_nolib']:+7.4f} {oof_shrk:+6.2f}"
        )

    out_path = OUT_DIR / "ablation_sweep.json"
    out_path.write_text(json.dumps({"elapsed_s": round(time.monotonic() - t0, 2), "results": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {len(rows)} ablation results to {out_path} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
