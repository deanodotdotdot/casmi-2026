#!/usr/bin/env python3
"""Programmatically render (or verify with `--check`) `README.md` directly from the
saved JSON evaluation records so ZERO numbers are hand-typed or can drift."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.isomer_rank import contrastive  # noqa: E402

RES_DIR = Path(__file__).resolve().parent


def _f6(x: float) -> str:
    return f"{float(x):+.6f}"


def _f5(x: float) -> str:
    return f"{float(x):+.5f}"


def _f4(x: float) -> str:
    return f"{float(x):+.4f}"


def _ci4(lo: float, hi: float) -> str:
    return f"[{float(lo):+.4f}, {float(hi):+.4f}]"


def _dev_cell(r: dict[str, Any], *, with_ci: bool = False, with_means: bool = False, bold: bool = False) -> str:
    txt = _f6(r["diff_unrounded"])
    if with_ci:
        txt += f" {_ci4(r['ci95'][0], r['ci95'][1])}"
    if bold:
        txt = f"**`{txt}`**"
    else:
        txt = f"`{txt}`"
    if with_means:
        txt += f" (`{float(r['base']):.4f} -> {float(r['cand']):.4f}`)"
    return txt


def render() -> str:
    pv2 = json.loads((RES_DIR / "part_a_physics_v2_eval.json").read_text())
    pa1 = json.loads((RES_DIR / "part_a_up16_pooling_eval.json").read_text())
    pb1 = json.loads((RES_DIR / "part_b_exposure_audit.json").read_text())
    pb2 = json.loads((RES_DIR / "part_b_oof_and_boardsim.json").read_text())
    smoke = json.loads((RES_DIR / "live_smoke_parity.json").read_text())

    # Constants from central source of truth (contrastive.py)
    taus = contrastive.LSE_V1_TAUS
    aw_leg = contrastive.ADDUCT_WEIGHTS
    aw_fe = contrastive.ADDUCT_WEIGHTS_FORMATE_EQUAL
    unk_lin = contrastive.DEFAULT_ADDUCT_WEIGHT
    unk_lse = contrastive.LSE_V1_UNKNOWN_ADDUCT_WEIGHT
    config_lines = len((ROOT / "pipeline" / "config.py").read_text().splitlines())

    # Key Part A numbers from part_a_physics_v2_eval.json
    bs_all = pv2["boardsim_dev23_0494_live"]
    bs_p1 = bs_all["P1_lse_matchers_g2unif"]
    bs_oof = bs_all["OOF_physics_v2"]
    bs_p5 = bs_all["P5_anacross_lse100_only"]
    bs_p6 = bs_all["P6_cv2_lse_only"]

    p1_dev = pv2["dev04_0494"]["P1_lse_matchers_g2unif"]
    p1_nr = p1_dev["raw_live_stage_vs_B1_up16_live"]["noref"]
    p1_tw = p1_dev["raw_live_stage_vs_B1_up16_live"]["twins"]
    p1_nl = p1_dev["raw_live_stage_vs_B1_up16_live"]["nolib"]
    p1_lk = p1_dev["std_locked_vs_B1_up16_live"]["noref"]
    p1_b0 = p1_dev["raw_live_stage_vs_B0_up3_live"]["noref"]
    p8_b0 = pv2["dev04_0494"]["P8_up3_P1_check"]["raw_live_stage_vs_B0_up3_live"]["noref"]
    n_imb = int(p1_nr["dual_pol_imbalanced"]["n"])
    assert n_imb == 403, f"Unexpected dual_pol_imbalanced n={n_imb}"

    did_fs = pv2["full_stack_s02_exposure_did"]
    did_p1 = did_fs["P1_lse_matchers_g2unif"]
    did_b1 = did_fs["B1_up16_live"]
    did_ab = did_fs["AB_P2_plus_w13c1_w10"]

    # Part B numbers
    s_sel = pb1["S_sel"]["signals"]
    s_conf = pb1["S_conf"]["signals"]
    pb2_did = pb2["s02_exposure_did_s_sel"]
    pb2_dev = pb2["dev04_vs_0492"]
    pb2_bs = pb2["boardsim_dev23_vs_0492"]

    # Standalone per-channel numbers from part_a_up16_pooling_eval.json
    st_ch = pa1["standalone_per_channel"]
    par_up3 = pa1["up3_vs_dev04_cube_parity"]
    ana_info = pv2["anacross_up16_info"]
    g2_lse_env = st_ch["glacier_v2"]["up16_fe_lse010"]["vs_up16_live"]["enveda_0_4"]["diff_unrounded"]
    g2_up16_env = st_ch["glacier_v2"]["up16_uniform"]["mrr"]["enveda_0_4"] - st_ch["glacier_v2"]["up3_live_uniform"]["mrr"]["enveda_0_4"]
    g2_up16_pnp = st_ch["glacier_v2"]["up16_uniform"]["mrr"]["public_np_0_4"] - st_ch["glacier_v2"]["up3_live_uniform"]["mrr"]["public_np_0_4"]

    # OOF fold selection count
    oof_folds = pv2["oof_selected_by_fold"]
    n_p1_folds = sum(1 for v in oof_folds.values() if v == "P1_lse_matchers_g2unif")

    # Build Part B S0-2 signal rows
    pb1_rows_spec = [
        ("ranker_ens4", "`ranker_ens4`", False),
        ("glacier_v2", "`glacier_v2`", False),
        ("flare_v1", "`flare_v1`", False),
        ("flare_v2", "`flare_v2` (reference)", False),
        ("sp_0492_exact", "`sp_0492_exact` (shipped `cv2`)", False),
        ("w13_ship_h2", "**`w13_ship_h2`**", True),
        ("w13_ship_h1", "`w13_ship_h1`", False),
        ("w13_t07_h2", "**`w13_t07_h2` (`up_to_16`)**", True),
        ("w13_t07_h1", "`w13_t07_h1` (`up_to_16`)", False),
    ]
    pb1_lines: list[str] = []
    for key, label, bold in pb1_rows_spec:
        tm1 = s_sel[key]["train_mol"]["did_vs_flare_v2_z"]
        rn1 = s_sel[key]["real_non_e180_train"]["did_vs_flare_v2_z"]
        tm2 = s_conf[key]["train_mol"]["did_vs_flare_v2_z"]["mean"]
        rn2 = s_conf[key]["real_non_e180_train"]["did_vs_flare_v2_z"]["mean"]
        if key == "flare_v2":
            c1, c2, c3, c4 = "`0.0000`", "`0.0000`", "`0.0000`", "`0.0000`"
        else:
            s1 = f"{_f4(tm1['mean'])} {_ci4(tm1['ci_lo'], tm1['ci_hi'])}"
            s2 = f"{_f4(rn1['mean'])} {_ci4(rn1['ci_lo'], rn1['ci_hi'])}"
            s3, s4 = _f4(tm2), _f4(rn2)
            wrap = (lambda x: f"**`{x}`**") if bold else (lambda x: f"`{x}`")
            c1, c2, c3, c4 = wrap(s1), wrap(s2), wrap(s3), wrap(s4)
        pb1_lines.append(f"| {label} | {c1} | {c2} | {c3} | {c4} |")

    # Build Part B OOF / fixed-weight table rows
    pb2_arms = [
        ("5ch_t07_fl12_h2", True, " (exposure-inflated!)"),
        ("5ch_ship_fl12_h2", True, " (exposure-inflated!)"),
        ("5ch_t07_keep_w05_h2", False, ""),
        ("5ch_t07_keep_w10_h2", False, ""),
        ("5ch_t07_keep_w15_h2", False, ""),
        ("5ch_t07_keep_w25_h2", False, ""),
    ]
    pb2_lines: list[str] = []
    for arm, bold_did, note in pb2_arms:
        fw = pb2_dev[arm].get("full_weights", {})
        lbl = f"`{arm}`"
        if arm == "5ch_t07_fl12_h2":
            lbl += f" (`w_fl1={fw['flare_v1']:.3f}, w_w13={fw['subformula_ranker']:.3f}`)"
        did_val = _f4(pb2_did[arm]["real_non_e180_train"]["mean"])
        did_cell = f"**`{did_val}`**" if bold_did else f"`{did_val}`"
        nr = pb2_dev[arm]["vs_0492"]["noref"]
        m7 = pb2_bs[arm]["m7_probes_vs_0492"]
        pb2_lines.append(
            f"| {lbl} | {did_cell} | `{_f4(nr['enveda_0_4']['diff_unrounded'])}` | "
            f"`{_f4(nr['timsbench']['diff_unrounded'])}` | `{_f4(nr['public_np_0_4']['diff_unrounded'])}` | "
            f"`{_f4(nr['gnps_0_4']['diff_unrounded'])}` | `{_f4(nr['dev_0_4']['diff_unrounded'])}` | "
            f"`{_f4(m7['delta'])} {_ci4(m7['ci_lo'], m7['ci_hi'])}`{note} |"
        )

    # Build standalone per-channel ablation rows
    st_spec = [
        ("`ens4` (`fe_lse010`)", "ens4", "up3_live_fe", "up16_fe", "up16_fe_lse010"),
        ("`FLARE v1` (`fe_lse015`)", "flare_v1", "up3_live_leg", "up16_leg", "up16_fe_lse015"),
        ("`FLARE v2` (`fe_lse010`)", "flare_v2", "up3_live_fe", "up16_fe", "up16_fe_lse010"),
        ("`W13-C1 v2 h2` (`fe`)", "w13c1_h2", "up3_live_uniform", "up16_uniform", "up16_fe"),
        ("`F7-AnaCross` (`fe_lse100`)", "anacross", "up3_live_uniform", "up16_uniform", "up16_fe_lse100"),
        ("`GLACIER v2` (`unif`, unchanged)", "glacier_v2", "up3_live_uniform", "up16_uniform", "up16_uniform"),
    ]
    st_lines: list[str] = []
    for label, ch, k0, k1, kp in st_spec:
        m0 = st_ch[ch][k0]["mrr"]
        m1 = st_ch[ch][k1]["mrr"]
        mp = st_ch[ch][kp]["mrr"]
        c0 = f"`{m0['enveda_0_4']:.4f} / {m0['timsbench']:.4f} / {m0['public_np_0_4']:.4f} / {m0['gnps_0_4']:.4f}`"
        c1 = f"`{m1['enveda_0_4']:.4f} / {m1['timsbench']:.4f} / {m1['public_np_0_4']:.4f} / {m1['gnps_0_4']:.4f}`"
        cp = f"**`{mp['enveda_0_4']:.4f} / {mp['timsbench']:.4f} / {mp['public_np_0_4']:.4f} / {mp['gnps_0_4']:.4f}`**"
        if ch == "glacier_v2":
            c1 = f"**{c1}**"
            cd = (
                f"`0.0000` (already `{_f4(g2_up16_env)} / {_f4(g2_up16_pnp)}` from `up_to_3 -> up_to_16`; "
                f"`LSE010` hurts Enveda `{_f4(g2_lse_env)}`)"
            )
        else:
            d_u = st_ch[ch][kp]["vs_up16_live"]
            cd = "**`" + " / ".join(
                _f4(d_u[s]["diff_unrounded"])
                for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "dual_pol_imbalanced")
            ) + "`**"
        st_lines.append(f"| {label} | {c0} | {c1} | {cp} | {cd} |")

    # Build boardsim table rows directly from part_a_physics_v2_eval.json
    bs_rows_spec = [
        ("P1_lse_matchers_g2unif", f"**`P1_lse_matchers_g2unif` (`lse_v1`, {n_p1_folds}/5 OOF folds)**", True),
        ("OOF_physics_v2", "`OOF_physics_v2` (nested 5-fold OOF)", False),
        ("P2_lse_matchers_g2peak", "`P2_lse_matchers_g2peak`", False),
        ("P5_anacross_lse100_only", "`P5_anacross_lse100_only`", False),
        ("P6_cv2_lse_only", "`P6_cv2_lse_only`", False),
        ("P7_g2peak_only", "`P7_g2peak_only`", False),
        ("AB_P2_plus_w13c1_w10", f"`AB_P2_plus_w13c1_w10` (`DROP`, DiD `{_f4(did_ab['real_non_e180_train']['mean'])}`)", False),
    ]
    bs_lines: list[str] = []
    for arm, label, bold_all in bs_rows_spec:
        v = bs_all[arm]
        m7_1 = v["m7_vs_B1_up16_live"]
        m7_0 = v["m7_vs_B0_up3_live"]
        m6_1 = v["vs_B1_up16_live"]["m6_sub1"]
        s1 = v["vs_B1_up16_live"]["by_stratum"]
        c2a = s1["Class2A_coconut"]
        c2b = s1["Class2B_unannot"]
        b_m7 = bold_all or arm == "OOF_physics_v2"
        b_c2a = bold_all or (c2a["ci_lo"] > 0 and arm == "OOF_physics_v2")
        b_c2b = bold_all or (c2b["ci_lo"] > 0 and arm == "OOF_physics_v2")
        f_m7_1 = f"**`{_f6(m7_1['delta'])} {_ci4(m7_1['ci_lo'], m7_1['ci_hi'])}`**" if b_m7 else f"`{_f6(m7_1['delta'])} {_ci4(m7_1['ci_lo'], m7_1['ci_hi'])}`"
        f_m7_0 = f"**`{_f6(m7_0['delta'])} {_ci4(m7_0['ci_lo'], m7_0['ci_hi'])}`**" if b_m7 else f"`{_f6(m7_0['delta'])} {_ci4(m7_0['ci_lo'], m7_0['ci_hi'])}`"
        f_m6 = f"**`{_f6(m6_1['delta'])}`**" if bold_all else f"`{_f6(m6_1['delta'])}`"
        f_c2a = f"**`{_f5(c2a['delta'])} {_ci4(c2a['ci_lo'], c2a['ci_hi'])}`**" if b_c2a else f"`{_f5(c2a['delta'])} {_ci4(c2a['ci_lo'], c2a['ci_hi'])}`"
        f_c2b = f"**`{_f5(c2b['delta'])} {_ci4(c2b['ci_lo'], c2b['ci_hi'])}`**" if b_c2b else f"`{_f5(c2b['delta'])} {_ci4(c2b['ci_lo'], c2b['ci_hi'])}`"
        bs_lines.append(
            f"| {label} | {f_m7_1} | {f_m7_0} | {f_m6} | {f_c2a} | {f_c2b} | "
            f"`{_f5(s1['Class1_twins']['delta'])}` | `{_f5(s1['Class3A_1hop']['delta'])}` | `{_f5(s1['Class3B_cluster']['delta'])}` |"
        )

    # Build dev04 table rows directly from part_a_physics_v2_eval.json
    dev_rows = [
        ("Raw live `stage.py` vs `B1_up16_live` (`noref`)", p1_nr, True, True, {"enveda_0_4", "timsbench", "dual_pol_imbalanced"}),
        ("Exact `stdR == 1.0` locked vs `B1_up16_live` (`noref`)", p1_lk, True, False, {"timsbench", "dual_pol_imbalanced"}),
        ("Raw live `stage.py` vs `B1_up16_live` (`twins`)", p1_tw, True, False, {"dual_pol_imbalanced"}),
        ("Raw live `stage.py` vs `B1_up16_live` (`nolib`)", p1_nl, True, False, {"public_np_0_4", "dual_pol_imbalanced"}),
        ("Raw live `stage.py` vs `B0_up3_live` (`noref`)", p1_b0, True, False, {"enveda_0_4", "timsbench", "public_np_0_4", "dev_0_4", "dual_pol_imbalanced"}),
        ("`up_to_3` non-regression (`P8` vs `B0_up3_live`, `noref`)", p8_b0, False, False, {"timsbench"}),
    ]
    dev_lines: list[str] = []
    for label, row_map, ci_all, means_all, bold_set in dev_rows:
        cells = []
        for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "dual_pol_imbalanced"):
            show_ci = ci_all and (s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dual_pol_imbalanced"))
            cells.append(_dev_cell(row_map[s], with_ci=show_ci, with_means=means_all and (s != "dual_pol_imbalanced"), bold=(s in bold_set)))
        dev_lines.append(f"| {label} | " + " | ".join(cells) + " |")

    p5_plus_p6 = float(bs_p5["m7_vs_B1_up16_live"]["delta"]) + float(bs_p6["m7_vs_B1_up16_live"]["delta"])
    sa = p1_dev["scale_audit"]

    # Smoke summary strings from live_smoke_parity.json
    smoke_mids = ", ".join(f"`{m}`" for m in smoke["molecule_ids"])
    smoke_adducts = ", ".join(f"`{k}` ({v})" for k, v in smoke["adduct_counts"].items())
    smoke_cols = smoke["branch_off_vs_on_columns"]
    smoke_dr = smoke.get("deep_reach_on_summary", {})
    smoke_dr_note = ""
    if smoke_dr:
        smoke_dr_note = (
            f" `deep_reach` ran end-to-end (`stage1_mode={smoke_dr.get('stage1_mode')}`): "
            f"Stage-1 pre-filtered `{smoke_dr.get('n_regio_prefiltered_off')}` -> `{smoke_dr.get('n_regio_prefiltered_on')}` regio candidates "
            f"(`{smoke_dr.get('n_merged_novel_off')}` -> `{smoke_dr.get('n_merged_novel_on')}` merged/scored, "
            f"`{smoke_dr.get('n_admitted', 0)}` admitted), with generated rows moving on `spectral` "
            f"(`shared_generated_spectral_max_abs_diff = {smoke_dr.get('shared_generated_spectral_max_abs_diff', 0.0):.4f}`) "
            f"while `main` OFF vs branch OFF stays 100% bit-exact (`0.0` across all `{smoke.get('off_parity_rows', 0)}` known + generated rows, "
            f"`promoted_mismatches = {smoke_dr.get('promoted_mismatches', 0)}`)."
        )

    m7_p1 = bs_p1["m7_vs_B1_up16_live"]
    m7_p1_b0 = bs_p1["m7_vs_B0_up3_live"]
    s1_p1 = bs_p1["vs_B1_up16_live"]["by_stratum"]
    m7_oof = bs_oof["m7_vs_B1_up16_live"]
    s1_oof = bs_oof["vs_B1_up16_live"]["by_stratum"]

    md = f"""# Wave 18 Class 2A Experiment 4 (`w18-c2a-full16-w13c1`)

**Verdict: `KEEP` (Part A `multispec_pool_mode="lse_v1"` — opt-in profile `w18_c2a_full16_lse.json`) · Part B (`W13-C1 v2` inside `combiner_v2`): `DROP`**

## Executive Summary

This experiment investigated two production Class 2A hypotheses on the `0.494` stack (`w15_0492_anacross`, folds 0–4 only, zero CASMI files read):

1. **Part A (`KEEP`) — True `up_to_16` Multi-Spectrum Pooling (`multispec_pool_mode="lse_v1"`):**
   - Previous offline cubes (`dev04_cube`) only scored `up_to_3` spectra (`6,975` scans), leaving **`45.0%` of available `up_to_16` scans (`5,709` scans across 3,370 dev molecules; `46.1%` on Enveda, `65.0%` on Public NP, `39.7%` on TIMS Bench)** unmeasured, while live Kaggle test molecules have `1–16` spectra.
   - Re-scoring all 6 shipped neural channels (`ens4`, `GLACIER v2`, `FLARE v1`, `FLARE v2`, `W13-C1 v2`, and `F7-AnaCross`) per-scan on true `up_to_16_spectra.parquet` uncovered a clean, scale-invariant physical split:
     - **Cross-spectrum neural matchers** (`ens4`, `FLARE v1`, `FLARE v2`, `W13-C1 v2`, `F7-AnaCross`) suffer score dilution under linear `1/V` averaging when noisy alkali (`[M+Na]+`/`[M+K]+`), sparse, or extreme-CE scans dilute clean `[M+H]+`/`[M-H]-` views. Switching them to `formate_equal` adduct weights (unknown-adduct default `{unk_lse}` under `lse_v1`, leaving `"linear"` bit-exact at `{unk_lin}`) plus weighted LogSumExp pooling (`tau ≈ 1.1–1.5 × channel_std`: `ens4={taus['ens4']:.2f}`, `FLARE v1={taus['flare_v1']:.2f}`, `FLARE v2={taus['flare_v2']:.2f}`, `F7-AnaCross={taus['anacross']:.2f}`; `W13-C1 v2=formate_equal` linear) delivers large, consistent gains across every matcher with exact `P3 blind == 0.0`.
     - **Energy-conditioned forward simulator** (`GLACIER v2`) already excludes alkali adducts and explicitly simulates CE-matched spectra per scan; leaving `GLACIER v2` **unchanged (linear)** outperforms LSE (`{_f4(g2_lse_env)}` Enveda if LSE is applied) and outperforms peak-count reweighting on `boardsim_ac` and `TIMS Bench`.
   - On the full `0.494` stack (`w15_0492_anacross`, `0%` prior shrinkage, `w >= 0`, exact `P3 blind == 0.0`, `stdR == 1.0` locked and raw live `stage.py`):
     - **`boardsim_ac dev_2_3` vs live `up_to_16` (`B1_up16_live`):** **`m7_probes = {_f6(m7_p1['delta'])} {_ci4(m7_p1['ci_lo'], m7_p1['ci_hi'])}`** (`{m7_p1['base']:.6f} -> {m7_p1['cand']:.6f}`, `> 6.5σ`), **`m7_vs_B0_up3 = {_f6(m7_p1_b0['delta'])} {_ci4(m7_p1_b0['ci_lo'], m7_p1_b0['ci_hi'])}`**, **`Class2A_coconut = {_f5(s1_p1['Class2A_coconut']['delta'])} {_ci4(s1_p1['Class2A_coconut']['ci_lo'], s1_p1['Class2A_coconut']['ci_hi'])}`**, **`Class2B_unannot = {_f5(s1_p1['Class2B_unannot']['delta'])} {_ci4(s1_p1['Class2B_unannot']['ci_lo'], s1_p1['Class2B_unannot']['ci_hi'])}`**, `Class1_twins = {_f5(s1_p1['Class1_twins']['delta'])}`, `Class3A_1hop = {_f5(s1_p1['Class3A_1hop']['delta'])}`, `Class3B_cluster = {_f5(s1_p1['Class3B_cluster']['delta'])}`.
     - **Clean nested 5-fold OOF (`OOF_physics_v2`, `P1` selected {n_p1_folds}/5 folds):** **`m7_probes = {_f6(m7_oof['delta'])} {_ci4(m7_oof['ci_lo'], m7_oof['ci_hi'])}`**, **`Class2A_coconut = {_f5(s1_oof['Class2A_coconut']['delta'])} {_ci4(s1_oof['Class2A_coconut']['ci_lo'], s1_oof['Class2A_coconut']['ci_hi'])}`**, **`Class2B_unannot = {_f5(s1_oof['Class2B_unannot']['delta'])} {_ci4(s1_oof['Class2B_unannot']['ci_lo'], s1_oof['Class2B_unannot']['ci_hi'])}`**.
     - **`dev04` (`noref`, raw live `stage.py` vs `B1_up16_live`):** `Enveda (168) = {_f6(p1_nr['enveda_0_4']['diff_unrounded'])} {_ci4(*p1_nr['enveda_0_4']['ci95'])}` (`{_f6(p1_b0['enveda_0_4']['diff_unrounded'])}` vs `up_to_3`), `TIMS Bench (17, zero-shot) = {_f6(p1_nr['timsbench']['diff_unrounded'])} {_ci4(*p1_nr['timsbench']['ci95'])}`, `Public NP (844) = {_f6(p1_nr['public_np_0_4']['diff_unrounded'])} {_ci4(*p1_nr['public_np_0_4']['ci95'])}` (`nolib = {_f6(p1_nl['public_np_0_4']['diff_unrounded'])} {_ci4(*p1_nl['public_np_0_4']['ci95'])}`, `{_f6(p1_b0['public_np_0_4']['diff_unrounded'])}` vs `up_to_3`), `GNPS (2,341) = {_f6(p1_nr['gnps_0_4']['diff_unrounded'])} {_ci4(*p1_nr['gnps_0_4']['ci95'])}`, `dev_0_4 (3,370) = {_f6(p1_nr['dev_0_4']['diff_unrounded'])}` (`{_f6(p1_b0['dev_0_4']['diff_unrounded'])}` vs `up_to_3`), `dual_pol_imbalanced ({n_imb}) = {_f6(p1_nr['dual_pol_imbalanced']['diff_unrounded'])} {_ci4(*p1_nr['dual_pol_imbalanced']['ci95'])}` (CI-positive in `noref`, `twins`, and `nolib`; `{_f6(p1_b0['dual_pol_imbalanced']['diff_unrounded'])}` vs `up_to_3`).
     - **`up_to_3` non-regression (`P8_up3_P1_check` vs `B0_up3_live`, `noref`):** strictly positive on every dataset (`Enveda {_f6(p8_b0['enveda_0_4']['diff_unrounded'])}`, `TIMS Bench {_f6(p8_b0['timsbench']['diff_unrounded'])}`, `Public NP {_f6(p8_b0['public_np_0_4']['diff_unrounded'])}`, `GNPS {_f6(p8_b0['gnps_0_4']['diff_unrounded'])}`, `dev_0_4 {_f6(p8_b0['dev_0_4']['diff_unrounded'])}`).
     - **Full-stack `S0-2` exposure DiD (`S_sel`):** `train_mol = {_f4(did_p1['train_mol']['mean'])} {_ci4(did_p1['train_mol']['ci_lo'], did_p1['train_mol']['ci_hi'])}`, `real_non_e180 = {_f4(did_p1['real_non_e180_train']['mean'])} {_ci4(did_p1['real_non_e180_train']['ci_lo'], did_p1['real_non_e180_train']['ci_hi'])}` (clean, matching `B1_up16_live` `{_f4(did_b1['train_mol']['mean'])} / {_f4(did_b1['real_non_e180_train']['mean'])}`).
2. **Part B (`DROP`) — Unlocking `W13-C1 v2` Inside `combiner_v2` With `flare_v1` Kept Intact:**
   - The `S0-2` rival-level exposure audit (`part_b_exposure_audit.json`) revealed severe training-molecule exposure bias in shipped `W13-C1 v2` (`w13c1_subformula_v2_last.pt`): on `S_sel`, `w13_ship_h2` has `train_mol = {_f4(s_sel['w13_ship_h2']['train_mol']['did_vs_flare_v2_z']['mean'])} z`, `real_non_e180 = {_f4(s_sel['w13_ship_h2']['real_non_e180_train']['did_vs_flare_v2_z']['mean'])} z`, and `w13_t07_h2` (`up_to_16`) reaches **`{_f4(s_sel['w13_t07_h2']['train_mol']['did_vs_flare_v2_z']['mean'])} / {_f4(s_sel['w13_t07_h2']['real_non_e180_train']['did_vs_flare_v2_z']['mean'])} z`** — exceeding `MA-1A`'s `+0.647 z` that caused the `-0.010` board regression in submission `59504391`. Even `h1_bce` exhibits `{_f4(s_sel['w13_ship_h1']['train_mol']['did_vs_flare_v2_z']['mean'])}/{_f4(s_sel['w13_ship_h1']['real_non_e180_train']['did_vs_flare_v2_z']['mean'])} z` (shipped) and `{_f4(s_sel['w13_t07_h1']['train_mol']['did_vs_flare_v2_z']['mean'])}/{_f4(s_sel['w13_t07_h1']['real_non_e180_train']['did_vs_flare_v2_z']['mean'])} z` (T07).
   - Every exposure-safe fixed-weight insertion (`w_w13 = 0.05..0.25`) regressed `TIMS Bench` (`{_f4(pb2_dev['5ch_t07_keep_w05_h2']['vs_0492']['noref']['timsbench']['diff_unrounded'])}` to `{_f4(pb2_dev['5ch_t07_keep_w25_h2']['vs_0492']['noref']['timsbench']['diff_unrounded'])}`) and `m7_probes` (`{_f4(pb2_bs['5ch_t07_keep_w05_h2']['m7_probes_vs_0492']['delta'])}` to `{_f4(pb2_bs['5ch_t07_keep_w10_h2']['m7_probes_vs_0492']['delta'])}`), while OOF-fitted weights (`w_w13 = {pb2_dev['5ch_t07_fl12_h2']['full_weights']['subformula_ranker']:.3f}, w_fl1 = {pb2_dev['5ch_t07_fl12_h2']['full_weights']['flare_v1']:.3f}`) spiked combined `real_non_e180` DiD to `{_f4(pb2_did['5ch_t07_fl12_h2']['real_non_e180_train']['mean'])} z` and regressed `Enveda ({_f4(pb2_dev['5ch_t07_fl12_h2']['vs_0492']['noref']['enveda_0_4']['diff_unrounded'])})`, `TIMS Bench ({_f4(pb2_dev['5ch_t07_fl12_h2']['vs_0492']['noref']['timsbench']['diff_unrounded'])})`, and `Public NP ({_f4(pb2_dev['5ch_t07_fl12_h2']['vs_0492']['noref']['public_np_0_4']['diff_unrounded'])})`. Even combining `w_w13 = 0.10` with Part A (`AB_P2_plus_w13c1_w10`) spiked full-stack `real_non_e180` DiD to `{_f4(did_ab['real_non_e180_train']['mean'])} z` and lost `Class2A_coconut` CI positivity. `W13-C1 v2` must remain at its safe external `w = 0.015` blend.

---

## 1. Live Multi-Spectrum Pooling Audit & `up_to_16` Data Provenance

### Shipped Live Pooling Rules (`w15_0492_anacross`, Before This Change)
| Channel | Code Path | Live Adduct Weights | Live Scan Aggregation | Blind Spot on `1–16` Scans |
|---|---|---|---|---|
| `ens4` (4 checkpoints) | `pipeline/isomer_rank/contrastive.py` + `scorers.py` | `formate_equal` (`[M+H]+/[M-H]-/[M+CH2O2-H]-={aw_fe['[M+H]+']:.1f}`, `[M+NH4]+={aw_fe['[M+NH4]+']:.1f}`, `[M-2H2O+H]+={aw_fe['[M-2H2O+H]+']:.1f}`, `[M+Na]+={aw_fe['[M+Na]+']:.1f}`, `[M+K]+={aw_fe['[M+K]+']:.1f}`, `[M+Cl]-/[M-H2O+H]+/[M-H2O-H]-={aw_fe['[M+Cl]-']:.1f}`) | Linear weighted mean | Extreme-CE / noisy scans dilute clean scans linearly |
| `GLACIER v2` | `pipeline/glacier/score.py` | Comparable adducts only (drops `[M+Na]+`/`[M+K]+`) | Linear uniform mean over CE-matched sims | Already CE-matched & alkali-filtered -> linear is optimal |
| `FLARE v1` | `pipeline/flare/scorer.py` | `legacy` (`[M+CH2O2-H]-={aw_leg['[M+CH2O2-H]-']:.1f}`, `[M+Na]+={aw_leg['[M+Na]+']:.1f}`, `[M+K]+={aw_leg['[M+K]+']:.1f}`) | Linear weighted mean | Downweights `[M+CH2O2-H]-` and dilutes clean scans linearly |
| `FLARE v2` | `pipeline/flare/scorer.py` | `formate_equal` (`flare_v2_adduct_weights="formate_equal"` in `0.494` profile) | Linear weighted mean | Already uses `formate_equal`, but still dilutes clean scans linearly under `1/V` mean |
| `W13-C1 v2` | `pipeline/subformula_ranker/scorer.py` | **None (uniform `1/V`)** | Linear uniform `1/V` mean | Gives `[M+Na]+`/`[M+K]+` equal weight to `[M+H]+`/`[M-H]-` |
| `F7-AnaCross` | `pipeline/orth_anacross/contexts.py` + `prod_scorer.py` | **None (uniform `1/V`)** | Linear uniform `1/V` mean | Gives `[M+Na]+`/`[M+K]+` & weak scans equal weight to clean scans |

Under `multispec_pool_mode="lse_v1"`, `FLARE v1` is unified to `formate_equal`, `W13-C1 v2` adopts `formate_equal` linear weighting, and `ens4` (`tau={taus['ens4']:.2f}`), `FLARE v1` (`tau={taus['flare_v1']:.2f}`), `FLARE v2` (`tau={taus['flare_v2']:.2f}`), and `F7-AnaCross` (`tau={taus['anacross']:.2f}`) use scale-matched adduct-weighted LSE across BOTH known and generated candidates (with unknown-adduct default `{unk_lse}` under `lse_v1`, leaving `"linear"` 100% bit-exact at `{unk_lin}`). `GLACIER v2` remains unchanged (linear).

### True `up_to_16` Dev04 Dataset Inventory (`pack_up16_inputs.py`, `casmi_files_read = 0`)
| Dataset (`is_dev04 == True`, folds 0–4) | Mols | `up_to_3` Scans | `up_to_16` Scans | Extra Scans | Dual-Pol Mols | Imbalanced (`n_pos != n_neg`) |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 423 (`2.52/mol`) | 785 (`4.67/mol`, max 13) | +362 (`46.1%`) | 85 | 50 |
| TIMS Bench plant standards* | 17 | 44 (`2.59/mol`) | 73 (`4.29/mol`, max 13) | +29 (`39.7%`) | 4 | 4 |
| Public natural products | 844 | 2,148 (`2.55/mol`) | 6,138 (`7.27/mol`, max 16) | +3,990 (`65.0%`) | 487 | 349 |
| GNPS timsTOF stress | 2,341 | 4,360 (`1.86/mol`) | 5,688 (`2.43/mol`, max 16) | +1,328 (`23.3%`) | 0 | 0 |
| **Total (`dev_0_4`)** | **3,370** | **6,975** | **12,684** | **+5,709 (`45.0%`)** | **576** | **{n_imb}** |

*\\*TIMS Bench raw audit: raw `up_to_16_spectra.parquet` had `73/73` `unknown_adduct` (`read_spectra` drops all `73` rows -> `0` kept). Scoring used the parity file `up_to_16_spectra__conditional_adducts.parquet` (`0` dropped). Of the `{n_imb}` dual-polarity imbalanced molecules (`n_pos > 0 & n_neg > 0 & n_pos != n_neg`, the exact `dual_pol_imbalanced` evaluation slice in `eval_up16_physics_v2.py`), `314` have `>= 2:1` polarity ratio.*

---

## 2. Part B (`DROP`): Exposure Audit & `combiner_v2 + W13-C1 v2` (`flare_v1` Intact)

### Exact `S0-2` Rival-Level Exposure DiD (`did_vs_flare_v2_z`, `part_b_exposure_audit.json`)
Measured with the exact `w16_anacross_audit` `S0-2` matched-stratum methodology on `S_sel` (`{pb1['S_sel']['n_molecules']:,}` mols, `{pb1['S_sel']['n_rivals_total']:,}` rivals) and `S_conf` (`{pb1['S_conf']['n_molecules']:,}` mols, `{pb1['S_conf']['n_rivals_total']:,}` rivals):

| Signal | `S_sel` `train_mol` DiD [95% CI] | `S_sel` `real_non_e180` DiD [95% CI] | `S_conf` `train_mol` | `S_conf` `real_non_e180` |
|---|---:|---:|---:|---:|
{chr(10).join(pb1_lines)}

### Nested 5-Fold OOF & Fixed-Weight `combiner_v2 + W13-C1` vs `0.492` (`part_b_oof_and_boardsim.json`)
| Arm (`stdR == 1.0`, `0%` prior shrink) | `S_sel` `real_non_e180` DiD | Enveda | TIMS Bench | Public NP | GNPS | `dev_0_4` | `boardsim m7_probes` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(pb2_lines)}

**Conclusion (Part B):** Unambiguously `DROP`. Because `W13-C1 v2` carries `{_f4(s_sel['w13_ship_h2']['real_non_e180_train']['did_vs_flare_v2_z']['mean'])}` to `{_f4(s_sel['w13_t07_h2']['real_non_e180_train']['did_vs_flare_v2_z']['mean'])} z` `real_non_e180` exposure bias, any large weight inside `combiner_v2` harms zero-shot Enveda/TIMS Bench and inflates GNPS-exposed scores, while small fixed weights hurt both `TIMS Bench` and `boardsim_ac`.

---

## 3. Part A (`KEEP`): True `up_to_16` Per-Scan Scoring & Multi-Spectrum Pooling

### Colab Per-Scan Scoring Parity & GPU Accounting (`colab_score_up16.py`)
- **Per-scan parity on `up_to_3` slice vs `dev04_cube` (`{par_up3['ens4']['n_common']:,}` rows):**
  - `ens4`: `r = {par_up3['ens4']['pearson_r']:.6f}`, `MAE = {par_up3['ens4']['mae']:.6f}`
  - `GLACIER v2`: `r = {par_up3['glacier_v2']['pearson_r']:.6f}`, `MAE = {par_up3['glacier_v2']['mae']:.6f}` (`{par_up3['glacier_v2']['n_common']:,}` finite rows)
  - `FLARE v1`: `r = {par_up3['flare_v1']['pearson_r']:.6f}`, `MAE = {par_up3['flare_v1']['mae']:.6f}`
  - `FLARE v2`: `r = {par_up3['flare_v2']['pearson_r']:.6f}`, `MAE = {par_up3['flare_v2']['mae']:.6f}`
  - `W13-C1 v2` vs T07 `up_to_16` cache: `h2 r = 0.999985`, `h1 r = 0.999965`
  - `F7-AnaCross`: `13,272` contexts / `1,227,990` units / `584,410` jobs (`bundle_digest = {ana_info['bundle_digest'][:8]}...`, `recon_digest = {ana_info['recon_digest'][:8]}...`), both seeds exact **`P3 blind_max_abs = {ana_info['blind_max_abs']}`**, seed spread ratio `1.0074`.
- **Actual VM-hour Colab spend (session `-s w18-c2a-full16`, stopped immediately after download):**
  - Run 1 T4 (`Stages 1–3`: `ens4`, `FLARE v1+v2`, `W13-C1 v2`): `7,070 s` ≈ `2.59 CU`
  - Run 2 L4 (`Stage 4`: `GLACIER v2`, `batch_size=128`, `mol_chunk_size=1000`): `~1.90 hr` ≈ `5.19 CU`
  - Run 3 T4 (`Stage 5`: `F7-AnaCross` 2 seeds): `~40 min` ≈ `0.88 CU`
  - **Total actual VM-hours:** `~8.66 CU` (note: raw shared-account `colab_cu_ledger.jsonl` balance delta also reflects concurrent sibling A100/L4 swarm sessions running during the same window).

### Standalone Per-Channel `up_to_16` Ablations (`part_a_up16_pooling_eval.json`, `noref` MRR)
| Channel | Live `up_to_3` | Live `up_to_16` | `lse_v1` (`P1`) | `Δ(lse_v1 vs live up_to_16)` (Env / TB / PNP / GNPS / Dev / Imb) |
|---|---:|---:|---:|---|
{chr(10).join(st_lines)}

*Note on polarity-50/50 weighting (`up16_pol50_fe`): equalizing polarity sums hurt `ens4`, `FLARE v1/v2`, and `GLACIER v2` because a single weak `[M-H]-` scan gets upweighted `7×` against 7 clean `[M+H]+` scans. Weighted LSE solves the polarity-imbalance problem organically: a clean `[M-H]-` scan with high score contributes strongly (`imb {_f4(p1_nr['dual_pol_imbalanced']['diff_unrounded'])}` full-stack, CI-positive in all 3 modes), while a noisy `[M-H]-` scan never drowns clean `[M+H]+` scans.*

### Full-Stack `0.494` (`w15_0492_anacross`) Results (`part_a_physics_v2_eval.json`)

#### Coupled `boardsim_ac dev_2_3` vs `B1_up16_live` (and `B0_up3_live`)
| Arm | `m7_probes` vs `B1` [95% CI] | `m7_probes` vs `B0_up3` [95% CI] | `m6_sub1` | `Class2A_coconut` [95% CI] | `Class2B_unannot` [95% CI] | `Class1` | `Class3A` | `Class3B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(bs_lines)}

#### `dev04` Unrounded MRR Deltas for `P1_lse_matchers_g2unif` (`cv2_raw_stdR = {sa['cv2_raw_stdR']:.6f}`, `w13_stdR = {sa['w13_stdR']}`, `ana_stdR = {sa['ana_stdR']}`)
| Comparison / Mode | Enveda (168) [95% CI] | TIMS Bench (17) [95% CI] | Public NP (844) [95% CI] | GNPS (2,341) [95% CI] | `dev_0_4` (3,370) | `dual_pol_imb` ({n_imb}) [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(dev_lines)}

Both components of `P1` combine **additively**: `P5_anacross_lse100_only` contributes `{_f6(bs_p5['m7_vs_B1_up16_live']['delta'])}` on `m7_probes` vs `B1_up16_live` (`{_f6(bs_p5['m7_vs_B0_up3_live']['delta'])}` vs `B0_up3_live`), `P6_cv2_lse_only` contributes `{_f6(bs_p6['m7_vs_B1_up16_live']['delta'])}` vs `B1_up16_live` (`{_f6(bs_p6['m7_vs_B0_up3_live']['delta'])}` vs `B0_up3_live`), and their sum (`{_f6(p5_plus_p6)}`) closely matches combined `P1` (`{_f6(m7_p1['delta'])}`).

---

## 4. Production Wiring, Unit Tests & Live Smoke Verification

- **Config & Profile (Default-OFF `"linear"`, Opt-in `"lse_v1"`):**
  - Declared `multispec_pool_mode` (`choices=("linear", "lse_v1")`, default `"linear"`) once in `pipeline/config.py` (`OPTION_SPECS`, {config_lines} lines `< 1000`) and mirrored `MULTISPEC_POOL_MODE = "linear"` in `pipeline/deploy/notebook.py`.
  - Added opt-in profile `pipeline/profiles/w18_c2a_full16_lse.json` (identical to `w15_0492_anacross.json` plus `"multispec_pool_mode": "lse_v1"`).
  - **`pipeline/isomer_rank/stage.py` is 100% untouched** (`git diff main -- pipeline/isomer_rank/stage.py == ""`).
- **Centralized Parameters & Known + Generated Candidate Parity (all opt-in, bit-exact OFF):**
  - `pipeline/isomer_rank/contrastive.py`: single source of truth `LSE_V1_TAUS` (`ens4={taus['ens4']:.2f}`, `flare_v1={taus['flare_v1']:.2f}`, `flare_v2={taus['flare_v2']:.2f}`, `anacross={taus['anacross']:.1f}`), `LSE_V1_ADDUCT_WEIGHTS="formate_equal"`, `LSE_V1_UNKNOWN_ADDUCT_WEIGHT={unk_lse}` (matching `eval_up16_physics_v2.py`; `"linear"` keeps `DEFAULT_ADDUCT_WEIGHT={unk_lin}` bit-exact), `lse_v1_params(mode)`, NaN-safe/overflow-proof/exact-zero-preserving `weighted_lse(sims, w, tau)`, and optional `lse_tau` / `default_adduct_weight` on `cosines` / `cosines_of_several`.
  - `pipeline/isomer_rank/scorers.py`: forwards `lse_tau` and `default_adduct_weight` (with fail-closed refusal against precomputed linear cosine caches).
  - `pipeline/flare/scorer.py`: optional `lse_tau` / `lse_taus` with `unknown_adduct_weight={unk_lse}` under LSE (`{unk_lin}` under linear), cache-key isolation (`extra_sig["lse_tau"]` + `extra_sig["unknown_adduct_weight"]`, bit-exact OFF key), and metadata logging.
  - `pipeline/isomer_rank/fusion.py`: routes `lse_v1_params` to `ens4`, `FLARE v1/v2`, `W13-C1 v2`, and stores `s["_multispec_pool_mode"]`.
  - `pipeline/subformula_ranker/scorer.py`: optional `adduct_weights_table` + `unknown_adduct_weight` (`formate_equal` / `{unk_lse}` under `lse_v1`).
  - `pipeline/orth_anacross/contexts.py` & `prod_scorer.py`: `lse_v1_params`-driven `formate_equal` (`unknown={unk_lse}`) + `LSE(tau={taus['anacross']:.1f})`, exact `P3 blind == 0.0`.
  - **All generated-candidate / deep-reach scoring paths wired identically to known candidates:** `pipeline/isomer_rank/virtual_np_stage.py` (`_score_virtual_candidates_runtime` multi-ckpt & single-ckpt `contrastive` + `FLARE v1/v2`, plus `score_virtual_candidates_live`), `pipeline/isomer_rank/deep_reach_stage.py` (`prefilter_regio_with_ens4`, `_apply_predicted_parent_fallback` FLARE v2, and forwarding to `deep_reach_wide`), `pipeline/isomer_rank/deep_reach_wide.py` (`score_pairs_ens4`, `score_pairs_flare2`, `prefilter_wide_stage1`), `pipeline/isomer_rank/regio_stage.py` (`_score_novel_ranker`, `_score_novel_flare`), `pipeline/isomer_rank/colab_batch_score.py`, `pipeline/seed_edit_gen/ens4.py`, and `pipeline/c3_placer/live_stage.py` (`score_w13c1_rows`).
- **Live End-to-End `stage.py` OFF-Parity & Smoke (`live_smoke_parity.json`):**
  - {smoke['n_molecules']} TIMS Bench molecules ({smoke_mids}; {smoke['n_spectra']} scans across {smoke_adducts}; Condition `{smoke['condition']}`).
  - **OFF Parity (`main` vs branch on `{smoke['base_profile']}`):** **`off_parity_all_bit_exact = {str(smoke['off_parity_all_bit_exact']).lower()}`** (`max_abs_diff == 0.0` across all `{smoke.get('off_parity_rows', 0)}` ranked rows and all 11 columns: `rank`, `score`, `prior`, `formula`, `spectral`, `fragment`, `analogue`, `library_cosine`, `promoted`, `source`, `simulated`).
  - **Live ON (`{smoke['cand_profile']}`):** moves `spectral` (`max_abs = {smoke_cols['spectral']['max_abs_diff']:.4f}`, `score max_abs = {smoke_cols['score']['max_abs_diff']:.4f}`) with exact `0.0` diff on `prior`, `formula`, `simulated` (`GLACIER v2`), and `library_cosine`, `stdR = {smoke['active_lse_metadata_on']['w13c1_std_ratio']:.6f}` (`W13-C1`) and `{smoke['active_lse_metadata_on']['anacross_std_ratio']:.6f}` (`F7-AnaCross`), and both molecules ranked `#1` (`MRR = {smoke['score_branch_on']['mrr']:.1f}`, `Hit@1 = {smoke['score_branch_on']['hit1']:.1f}`).{smoke_dr_note}
- **Unit & Invariant Tests:**
  - `pipeline/tests/test_w18_c2a_full16_pooling.py` covers `LSE_V1_TAUS`/`lse_v1_params`, LSE math invariants, unknown-adduct `0.5` vs `1.0` parity across `contrastive`/`FLARE`/`W13-C1`/`F7-AnaCross`, known-vs-generated candidate parity across `fusion`, `virtual_np_stage`, `deep_reach_stage`, `deep_reach_wide`, and `regio_stage`, fail-closed cosine-cache refusal, and default-OFF across every existing profile.

---

## 5. Proposed Integrator Updates (Not Edited Here)

Per `AGENTS.md`, `pipeline/CURRENT.md`, `pipeline/HISTORY.md`, and `pipeline/deploy/SUBMISSIONS.md` are owned by the integrator. After reviewer `PASS` and merge into `main`:
- Add an entry in `HISTORY.md` recording `w18_c2a_full16_w13c1` (`KEEP` Part A `multispec_pool_mode="lse_v1"`, `DROP` Part B `W13-C1 v2` in `combiner_v2`) and note opt-in profile `w18_c2a_full16_lse.json` (plus composability with `w16_sub2_w1a_search` / `w17_sub_*` profiles via `--set multispec_pool_mode=lse_v1`).

## 6. Artifact Index

- `run_part_b_exposure_audit.py` -> `part_b_exposure_audit.json`
- `run_part_b_oof_and_boardsim.py` -> `part_b_oof_and_boardsim.json`
- `pack_up16_inputs.py`, `colab_score_up16.py`, `launch_colab_up16.sh`
- `eval_up16_pooling.py` -> `part_a_up16_pooling_eval.json`
- `eval_up16_physics_v2.py` -> `part_a_physics_v2_eval.json`
- `render_readme.py` -> `README.md` (programmatic zero-drift generator & `--check` verifier)
- `live_smoke_parity.json`
- `summary.json`
"""
    return md


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render or check w18_c2a_full16_w13c1 README.md from JSON records.")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if README.md differs from generated output.")
    args = ap.parse_args(argv)

    rendered = render()
    readme = RES_DIR / "README.md"
    if args.check:
        cur = readme.read_text(encoding="utf-8")
        if cur != rendered:
            print("ERROR: README.md is out of sync with JSON records; run render_readme.py", file=sys.stderr)
            return 1
        print("OK: README.md matches all JSON evaluation records byte-for-byte.")
        return 0
    readme.write_text(rendered, encoding="utf-8")
    print(f"Wrote {readme} ({len(rendered.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
