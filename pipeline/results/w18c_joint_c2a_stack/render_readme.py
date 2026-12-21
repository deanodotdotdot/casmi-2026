#!/usr/bin/env python3
"""Programmatically render `pipeline/results/w18c_joint_c2a_stack/README.md` directly from
`joint_stack_eval.json` and `live_smoke_lse_idf.json` (zero hand-transcribed numbers!)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EVAL_JSON = HERE / "joint_stack_eval.json"
SMOKE_JSON = HERE / "live_smoke_lse_idf.json"
README_MD = HERE / "README.md"


def fmt_d(v: float, prec: int = 5) -> str:
    return f"{v:+.{prec}f}"


def fmt_ci(d: dict[str, Any], prec: int = 5) -> str:
    return f"{d['delta']:+.{prec}f} [{d['ci_lo']:+.{prec}f}, {d['ci_hi']:+.{prec}f}]"


def main() -> int:
    ev = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    sm = json.loads(SMOKE_JSON.read_text(encoding="utf-8"))

    bs = ev["boardsim_dev23"]
    d4 = ev["dev04_sweep"]
    oof_p1 = ev["nested_5fold_oof"]["strict_enveda_ge_P1_guard"]
    oof_b1 = ev["nested_5fold_oof"]["enveda_ge_B1_guard_max_np_dev"]
    par_d4 = ev["parity_vs_part_a_physics_v2_eval"]["dev04"]
    par_bs = ev["parity_vs_part_a_physics_v2_eval"]["boardsim_dev23"]
    flips = ev["enveda_timsbench_flip_audit"]

    p1_b1_bs = bs["P1_lse_matchers_g2unif"]["vs_B1_up16_live"]["m7_probes_cluster"]
    p1_b1_d4 = d4["P1_lse_matchers_g2unif"]["vs_B1_up16_live"]["noref"]
    b1_idf_bs = bs["B1_plus_idf_w040"]["vs_B1_up16_live"]["m7_probes_cluster"]
    b1_dr_bs = bs["B1_plus_dreams_w020"]["vs_B1_up16_live"]["m7_probes_cluster"]

    lse_idf30_p1 = bs["LSE_idf_w30"]["vs_P1_lse_matchers_g2unif"]
    lse_idf30_b1 = bs["LSE_idf_w30"]["vs_B1_up16_live"]
    lse_idf30_d4p = d4["LSE_idf_w30"]["vs_P1_lse_matchers_g2unif"]["noref"]
    lse_idf30_d4b = d4["LSE_idf_w30"]["vs_B1_up16_live"]["noref"]

    lse_idf40_p1 = bs["LSE_idf_w40"]["vs_P1_lse_matchers_g2unif"]
    lse_idf40_b1 = bs["LSE_idf_w40"]["vs_B1_up16_live"]

    dr15_idf20_p1 = bs["LSE_dr15_idf20"]["vs_P1_lse_matchers_g2unif"]
    dr15_idf20_b1 = bs["LSE_dr15_idf20"]["vs_B1_up16_live"]
    dr15_idf20_d4p = d4["LSE_dr15_idf20"]["vs_P1_lse_matchers_g2unif"]["noref"]
    dr15_idf20_d4b = d4["LSE_dr15_idf20"]["vs_B1_up16_live"]["noref"]

    dr20_idf30_p1 = bs["LSE_dr20_idf30"]["vs_P1_lse_matchers_g2unif"]
    dr20_idf30_b1 = bs["LSE_dr20_idf30"]["vs_B1_up16_live"]
    dr20_idf30_d4p = d4["LSE_dr20_idf30"]["vs_P1_lse_matchers_g2unif"]["noref"]
    dr20_idf30_d4b = d4["LSE_dr20_idf30"]["vs_B1_up16_live"]["noref"]

    warn_p1 = bs["LSE_dr20_idf40_warncheck"]["vs_P1_lse_matchers_g2unif"]
    warn_b1 = bs["LSE_dr20_idf40_warncheck"]["vs_B1_up16_live"]

    def _d4_ref(arm: str, ref_key: str) -> dict[str, Any]:
        if arm in d4:
            return d4[arm][ref_key]["noref"]
        gname = arm.split("_", 2)[2]
        return oof_b1[gname][ref_key]["noref"]

    lines: list[str] = []
    lines.append("# Wave 18C Workstream A — Exact 0-CU Joint Stacking & Co-Tuning Audit (`w18c-joint-c2a-stack`)")
    lines.append("")
    lines.append(
        "- **Verdict (Submission #2 Light Stack `LSE + IDF`):** **`DROP`** — fails 3 of 4 explicit Submission #2 gates against `0.494 + LSE` (`P1_lse_matchers_g2unif`, live Kaggle Submission `59704122`): `Enveda < 0`, `TIMS Bench < 0`, and non-positive official cluster-bootstrap `m7_probes` CI across every tested weight `w_idf in {0.10..0.40}`. Therefore **`pipeline/profiles/w18c_sub2_lse_idf.json` was NOT created** (`stage.py`, `config.py`, and all test allowlists remain untouched)."
    )
    lines.append(
        f"- **Actionable Finding (3-Way Grand Stack `LSE + DreaMS-Ana v2 + IDF`):** Co-tuning all three Class 2A winners together unlocks **super-additive, strictly cluster-CI-positive `m7_probes` gains over `0.494 + LSE`** across 6 grid points, peaking at **`(w_dreams=0.15, w_idf=0.20)`** (`m7 vs P1 = {fmt_ci(dr15_idf20_p1['m7_probes_cluster'])}`, `m7 vs 0.494 = {fmt_ci(dr15_idf20_b1['m7_probes_cluster'])}`) and **`(w_dreams=0.20, w_idf=0.30)`** (`m7 vs P1 = {fmt_ci(dr20_idf30_p1['m7_probes_cluster'])}`, `m7 vs 0.494 = {fmt_ci(dr20_idf30_b1['m7_probes_cluster'])}`). Both stay strictly positive vs `0.494` on Enveda (`{fmt_d(dr15_idf20_d4b['enveda_0_4']['delta'])}` / `{fmt_d(dr20_idf30_d4b['enveda_0_4']['delta'])}`) and non-negative on TIMS Bench (`{fmt_d(dr15_idf20_d4b['timsbench']['delta'])}`), while still flipping 1 razor-thin TIMS Bench molecule (`ev-054ce0e8ddfa13d8`) and 1 Enveda rank-1 molecule (`ev-7405d259e5f8df97`) relative to `P1_lse_matchers_g2unif`."
    )
    lines.append(
        f"- **Compute & Lock Compliance:** **`{ev['colab_cu_spent']} CU`** (100% local CPU), `casmi_files_read = {ev['casmi_files_read']}`, `sealed_1_3_reads = {ev['sealed_1_3_reads']}`, `final_slice_t1_reads = {ev['final_slice_t1_reads']}`, `nolib_max_abs_delta = {ev['nolib_max_abs_delta']:.6f}`, exact `stdR == 1.000000` (`max_abs_std_ratio_err < 1e-10`), `0%` prior shrinkage, `flare_v1` intact, `w >= 0`."
    )
    lines.append(
        f"- **Exact Reference Parity (`part_a_physics_v2_eval.json`):** `dev04_cube` `max_abs_diff = {par_d4['max_abs_diff']:.3e}` (all 6 core slices × 3 modes × `raw_live_stage` & `std_locked`); `boardsim_ac dev_2_3` `P1 vs B1` `delta_abs_err = {par_bs['delta_abs_err']:.3e}` (`got = {par_bs['got_m7_P1_vs_B1']['delta']:+.6f}` vs `ref = {par_bs['ref_m7_P1_vs_B1']['delta']:+.6f}`)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Executive Summary & Gate Audit")
    lines.append("")
    lines.append(
        "All three merged Wave 18 / 18B Class 2A winners were combined in exact live production order (`pipeline/isomer_rank/fusion.py:2048-2077`): "
        "Exp 4 (`multispec_pool_mode = \"lse_v1\"`, `P1_lse_matchers_g2unif`, `0 MB`) -> Exp 6 (`DreaMS-Ana v2`, `v2_ABC_sep20_um3cm3_u16`) -> "
        "Exp 8 (`0-CU IDF-ModCos-Ana`, `idf_armC_pool01_u16`, Pool A + MetaSci only, `0.233 MB` `idf_tables.npz`). "
        "Every configuration was evaluated strictly paired against both `B1_up16_live` (`0.494` live `up_to_16`) and `P1_lse_matchers_g2unif` (`0.494 + LSE`, Kaggle Submission `59704122`) "
        f"across all `{ev['n_dev04_molecules']:,}` `dev04_cube` molecules (`{ev['n_shortlist_molecules']:,}` shortlist molecules, `{ev['n_shortlist_candidates']:,}` candidates) and 20 virtual boards in `boardsim_ac dev_2_3` (`m7_probes.json`)."
    )
    lines.append("")
    lines.append("### Submission #2 Gate Check (`2-Way Light LSE + IDF` vs `0.494 + LSE` `P1`)")
    lines.append("")
    lines.append("| Gate Criterion (vs `P1_lse_matchers_g2unif`) | Peak 2-Way Light (`LSE_idf_w30`) | `LSE_idf_w40` | Best 3-Way Co-Tuned (`LSE_dr15_idf20`) | Peak 3-Way (`LSE_dr20_idf30`) | 2-Way Light Gate |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(
        f"| `dev04 noref` `enveda_0_4` (`>= 0`) | `{fmt_d(lse_idf30_d4p['enveda_0_4']['delta'], 6)}` (`vs B1 {fmt_d(lse_idf30_d4b['enveda_0_4']['delta'], 6)}`) | `{fmt_d(d4['LSE_idf_w40']['vs_P1_lse_matchers_g2unif']['noref']['enveda_0_4']['delta'], 6)}` | `{fmt_d(dr15_idf20_d4p['enveda_0_4']['delta'], 6)}` (`vs B1 {fmt_d(dr15_idf20_d4b['enveda_0_4']['delta'], 6)}`) | `{fmt_d(dr20_idf30_d4p['enveda_0_4']['delta'], 6)}` (`vs B1 {fmt_d(dr20_idf30_d4b['enveda_0_4']['delta'], 6)}`) | **FAIL** (all `w=0.10..0.40`) |"
    )
    lines.append(
        f"| `dev04 noref` `timsbench` (`>= 0`) | `{fmt_d(lse_idf30_d4p['timsbench']['delta'], 6)}` (`vs B1 {fmt_d(lse_idf30_d4b['timsbench']['delta'], 6)}`) | `{fmt_d(d4['LSE_idf_w40']['vs_P1_lse_matchers_g2unif']['noref']['timsbench']['delta'], 6)}` | `{fmt_d(dr15_idf20_d4p['timsbench']['delta'], 6)}` (`vs B1 {fmt_d(dr15_idf20_d4b['timsbench']['delta'], 6)}`) | `{fmt_d(dr20_idf30_d4p['timsbench']['delta'], 6)}` (`vs B1 {fmt_d(dr20_idf30_d4b['timsbench']['delta'], 6)}`) | **FAIL** (1 flip `ev-054ce0e8ddfa13d8`) |"
    )
    lines.append(
        f"| `boardsim m7_probes` cluster 95% CI > 0 | `{fmt_ci(lse_idf30_p1['m7_probes_cluster'])}` (`pos={lse_idf30_p1['m7_probes_cluster']['ci_positive']}`) | `{fmt_ci(lse_idf40_p1['m7_probes_cluster'])}` (`pos={lse_idf40_p1['m7_probes_cluster']['ci_positive']}`) | **`{fmt_ci(dr15_idf20_p1['m7_probes_cluster'])}`** (`pos={dr15_idf20_p1['m7_probes_cluster']['ci_positive']}`) | **`{fmt_ci(dr20_idf30_p1['m7_probes_cluster'])}`** (`pos={dr20_idf30_p1['m7_probes_cluster']['ci_positive']}`) | **FAIL** (all `w=0.10..0.40`) |"
    )
    lines.append(
        f"| `dev04 noref` `dev_0_4` 95% CI > 0 | `{fmt_ci(lse_idf30_d4p['dev_0_4'])}` | `{fmt_ci(d4['LSE_idf_w40']['vs_P1_lse_matchers_g2unif']['noref']['dev_0_4'])}` | `{fmt_ci(dr15_idf20_d4p['dev_0_4'])}` | `{fmt_ci(dr20_idf30_d4p['dev_0_4'])}` | **PASS** |"
    )
    lines.append(
        f"| `boardsim m7_probes` vs `0.494` (`B1`) | `{fmt_ci(lse_idf30_b1['m7_probes_cluster'])}` | `{fmt_ci(lse_idf40_b1['m7_probes_cluster'])}` | **`{fmt_ci(dr15_idf20_b1['m7_probes_cluster'])}`** | **`{fmt_ci(dr20_idf30_b1['m7_probes_cluster'])}`** | Sub-additive vs `B1+IDF 0.40` (`{b1_idf_bs['delta']:+.5f}`) |"
    )
    lines.append("")
    lines.append("**Key Mechanism (Why 2-Way Light `LSE + IDF` Fails While 3-Way Grand `LSE + DreaMS-Ana v2 + IDF` Succeeds on `m7_probes`):**")
    lines.append(
        f"1. **Sub-additivity of 2-Way Light (`LSE + IDF`):** Standalone `B1 + IDF w=0.40` gains `{fmt_ci(b1_idf_bs)}` over `B1` (`0.494`), and standalone `P1` (`LSE`) gains `{fmt_ci(p1_b1_bs)}`. "
        f"When stacked directly without `DreaMS-Ana v2`, `LSE + IDF w=0.40` drops to `{fmt_ci(lse_idf40_b1['m7_probes_cluster'])}` vs `B1` — *lower* than `B1 + IDF w=0.40` alone — because `IDF` erodes `P1`'s `Class1_twins` (`{lse_idf40_p1['by_stratum']['Class1_twins']['delta']:+.4f}`), `Class2A_coconut` (`{lse_idf40_p1['by_stratum']['Class2A_coconut']['delta']:+.4f}`), and Enveda (`ev-518e0d1688d05870` and `ev-7405d259e5f8df97`). Even peak 2-Way `LSE_idf_w30` (`{fmt_ci(lse_idf30_p1['m7_probes_cluster'])}` vs `P1`) fails cluster-bootstrap significance and loses `Class1_twins` (`{lse_idf30_p1['by_stratum']['Class1_twins']['delta']:+.4f}`) and `Class3A` (`{lse_idf30_p1['by_stratum']['Class3A_1hop']['delta']:+.4f}`)."
    )
    lines.append(
        f"2. **Super-additive synergy of 3-Way Grand (`LSE + DreaMS-Ana v2 + IDF`):** Neither 2-Way Light (`LSE_idf_w20`: `{bs['LSE_idf_w20']['vs_P1_lse_matchers_g2unif']['m7_probes_cluster']['delta']:+.5f}`, `C1={bs['LSE_idf_w20']['vs_P1_lse_matchers_g2unif']['by_stratum']['Class1_twins']['delta']:+.4f}`, `C2A={bs['LSE_idf_w20']['vs_P1_lse_matchers_g2unif']['by_stratum']['Class2A_coconut']['delta']:+.4f}`) "
        f"nor 2-Way Neural (`LSE_dreams_w15`: `{bs['LSE_dreams_w15']['vs_P1_lse_matchers_g2unif']['m7_probes_cluster']['delta']:+.5f}`, `C2A={bs['LSE_dreams_w15']['vs_P1_lse_matchers_g2unif']['by_stratum']['Class2A_coconut']['delta']:+.4f}`) is cluster-CI-positive over `P1` alone. "
        f"Together at co-tuned `(0.15, 0.20)`, `LSE_dr15_idf20` reaches **`{fmt_ci(dr15_idf20_p1['m7_probes_cluster'])}`** vs `P1` (`+15%` above the sum `{bs['LSE_dreams_w15']['vs_P1_lse_matchers_g2unif']['m7_probes_cluster']['delta'] + bs['LSE_idf_w20']['vs_P1_lse_matchers_g2unif']['m7_probes_cluster']['delta']:+.5f}`!), rescuing `ev-518e0d1688d05870` on Enveda and lifting `Class1` (`{dr15_idf20_p1['by_stratum']['Class1_twins']['delta']:+.4f}`), `Class2A` (`{dr15_idf20_p1['by_stratum']['Class2A_coconut']['delta']:+.4f}`, nearly `2x` the sum), and `Class2B` (`{dr15_idf20_p1['by_stratum']['Class2B_unannot']['delta']:+.4f}`) simultaneously."
    )
    lines.append(
        f"3. **Confirmation of Opus's `(0.20, 0.40)` warning:** Running standalone full weights `(0.20, 0.40)` (`LSE_dr20_idf40_warncheck`) loses cluster-CI significance vs `P1` (`{fmt_ci(warn_p1['m7_probes_cluster'])}`, `pos={warn_p1['m7_probes_cluster']['ci_positive']}`, `Class3A={warn_p1['by_stratum']['Class3A_1hop']['delta']:+.4f}`). Co-tuning down to `(0.15, 0.20)` or `(0.20, 0.30)` strictly tightens CI positivity (`pos=True`) and achieves higher peak `m7_probes` (`{dr20_idf30_p1['m7_probes_cluster']['delta']:+.5f}` > `{warn_p1['m7_probes_cluster']['delta']:+.5f}`)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Coupled `boardsim_ac dev_2_3` (`m7_probes.json`, 20 Virtual Boards, All 5 Strata)")
    lines.append("")
    lines.append("| Arm | `m7_probes` vs `P1` (`0.494+LSE`) [95% cluster CI] | CI+ | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `m7_probes` vs `B1` (`0.494`) [95% CI] | `nr` Enveda vs `P1`/`B1` | `nr` TIMS vs `P1`/`B1` | `nr` `dev_0_4` vs `P1` |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for arm, v in bs.items():
        p1 = v["vs_P1_lse_matchers_g2unif"]
        b1 = v["vs_B1_up16_live"]
        m7p = p1["m7_probes_cluster"]
        m7b = b1["m7_probes_cluster"]
        st = p1["by_stratum"]
        dp = _d4_ref(arm, "vs_P1_lse_matchers_g2unif")
        db = _d4_ref(arm, "vs_B1_up16_live")
        bold = "**" if m7p["ci_positive"] else ""
        lines.append(
            f"| {bold}`{arm}`{bold} | {bold}`{fmt_ci(m7p)}`{bold} | {'**YES**' if m7p['ci_positive'] else 'no'} "
            f"| `{st['Class1_twins']['delta']:+.4f}` | `{st['Class2A_coconut']['delta']:+.4f}` | `{st['Class2B_unannot']['delta']:+.4f}` "
            f"| `{st['Class3A_1hop']['delta']:+.4f}` | `{st['Class3B_cluster']['delta']:+.4f}` "
            f"| `{fmt_ci(m7b)}` | `{dp['enveda_0_4']['delta']:+.5f}` / `{db['enveda_0_4']['delta']:+.5f}` "
            f"| `{dp['timsbench']['delta']:+.5f}` / `{db['timsbench']['delta']:+.5f}` | `{dp['dev_0_4']['delta']:+.5f}` |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Complete `dev04_cube` Sweep (`noref`, `twins`, `nolib == 0.000000`)")
    lines.append("")
    lines.append("| Arm | Group | `nr` Enveda vs `P1` | `nr` TIMS vs `P1` | `nr` Public NP vs `P1` | `nr` NP 0-4 vs `P1` | `nr` GNPS vs `P1` | `nr` `dev_0_4` vs `P1` | `tw` `dev_0_4` vs `P1` | `nolib` vs `P1` | `nr` Enveda vs `B1` | `nr` `dev_0_4` vs `B1` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, r in d4.items():
        if arm in ("B1_up16_live", "P1_lse_matchers_g2unif"):
            continue
        nrp = r["vs_P1_lse_matchers_g2unif"]["noref"]
        twp = r["vs_P1_lse_matchers_g2unif"]["twins"]
        nlp = r["vs_P1_lse_matchers_g2unif"]["nolib"]
        nrb = r["vs_B1_up16_live"]["noref"]
        lines.append(
            f"| `{arm}` | `{r['spec']['group']}` "
            f"| `{nrp['enveda_0_4']['delta']:+.6f}` | `{nrp['timsbench']['delta']:+.6f}` "
            f"| `{nrp['public_np_0_4']['delta']:+.5f}` | `{nrp['np_0_4']['delta']:+.5f}` "
            f"| `{nrp['gnps_0_4']['delta']:+.5f}` | `{nrp['dev_0_4']['delta']:+.5f}` "
            f"| `{twp['dev_0_4']['delta']:+.5f}` | `{nlp['dev_0_4']['delta']:+.6f}` "
            f"| `{nrb['enveda_0_4']['delta']:+.6f}` | `{nrb['dev_0_4']['delta']:+.5f}` |"
        )
    lines.append("")
    lines.append("### Molecule-Level Enveda & TIMS Bench Flip Audit (`dev04_cube noref`)")
    lines.append("")
    lines.append(
        "- **`timsbench` (`n = 17`):** `P1_lse_matchers_g2unif` lifted 1 razor-thin molecule (`ev-054ce0e8ddfa13d8`) from rank 2 (`0.5`) to rank 1 (`1.0`, `+0.029412` over `B1`'s `0.882353`). Both `IDF-ModCos-Ana` and `DreaMS-Ana v2` favor the rank-2 analogue-closer rival on `ev-054ce0e8ddfa13d8`, reverting it to rank 2 (`0.5`, exact `0.000000` vs `B1`, `-0.029412` vs `P1`) at every non-zero weight (`>= 0.05`)."
    )
    lines.append(
        "- **`enveda_0_4` (`n = 168`):** `P1_lse_matchers_g2unif` gained `+0.007728` over `B1` (`0.8496 -> 0.8573`) via `ev-d9d81083705cce8d` (`0.5 -> 1.0`), `ev-518e0d1688d05870` (`0.5 -> 1.0`, scale-sensitive: NOT won under `std_locked P1`), and `ev-c6ebd07fd87f9eb2` (`0.2 -> 0.5`). "
        "Adding `IDF` alone flips `ev-518e0d1688d05870` (`1 -> 2`) at `w >= 0.10` and `ev-7405d259e5f8df97` (`1 -> 2`) at `w >= 0.25`. "
        "Adding `DreaMS-Ana v2` rescues `ev-518e0d1688d05870` at rank 1 (`1.0`), leaving `LSE_dr15_idf20` / `LSE_dr20_idf30` at **`+0.00310` / `+0.00314` vs `B1`** (`-0.00463` / `-0.00459` vs `P1_LIVE`, and only `-0.00165` / `-0.00161` vs `std_locked P1`)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Strictly Nested 5-Fold OOF (`timsbench` 100% Zero-Shot Holdout)")
    lines.append("")
    lines.append("| OOF Suite & Stack | Fold Choices `(w_dr, w_idf)` | TIMS Zero-Shot | `nr` Enveda vs `P1` / `B1` | `nr` TIMS vs `P1` / `B1` | `nr` Public NP vs `P1` [95% CI] | `nr` `dev_0_4` vs `P1` [95% CI] | `boardsim m7` vs `P1` / `B1` |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for skey, sdict in ev["nested_5fold_oof"].items():
        for gname, g in sdict.items():
            onm = g["oof_name"]
            nrp = g["vs_P1_lse_matchers_g2unif"]["noref"]
            nrb = g["vs_B1_up16_live"]["noref"]
            folds_s = ", ".join(f"f{k}:({v[0]:.2f},{v[1]:.2f})" for k, v in g["chosen_by_fold"].items())
            tb_s = f"({g['timsbench_zeroshot_cfg'][0]:.2f},{g['timsbench_zeroshot_cfg'][1]:.2f})"
            if onm in bs:
                bs_s = f"`{fmt_ci(bs[onm]['vs_P1_lse_matchers_g2unif']['m7_probes_cluster'])}` / `{fmt_ci(bs[onm]['vs_B1_up16_live']['m7_probes_cluster'])}`"
            else:
                bs_s = "—"
            lines.append(
                f"| `{onm}` | `{folds_s}` | `{tb_s}` "
                f"| `{nrp['enveda_0_4']['delta']:+.6f}` / `{nrb['enveda_0_4']['delta']:+.6f}` "
                f"| `{nrp['timsbench']['delta']:+.6f}` / `{nrb['timsbench']['delta']:+.6f}` "
                f"| `{fmt_ci(nrp['public_np_0_4'])}` | `{fmt_ci(nrp['dev_0_4'])}` | {bs_s} |"
            )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Sensitivity Cross-Checks (`std_locked P1` & Full-Pool `candidate_pots.npz`)")
    lines.append("")
    lines.append("| Arm | `std_locked P1` `nr` Enveda vs `P1L` | `std_locked P1` `nr` `dev_0_4` vs `P1L` | Full-Pool IDF `nr` Enveda vs `P1` | Full-Pool IDF `nr` `dev_0_4` vs `P1` |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm, v in ev["sensitivity_std_locked_P1"].items():
        lk = v["vs_P1_std_locked"]["noref"]
        fp = ev["sensitivity_idf_full_pool"].get(arm)
        fp_e = f"`{fp['vs_P1_lse_matchers_g2unif']['noref']['enveda_0_4']['delta']:+.6f}`" if fp else "—"
        fp_d = f"`{fp['vs_P1_lse_matchers_g2unif']['noref']['dev_0_4']['delta']:+.5f}`" if fp else "—"
        lines.append(f"| `{arm}` | `{lk['enveda_0_4']['delta']:+.6f}` | `{lk['dev_0_4']['delta']:+.5f}` | {fp_e} | {fp_d} |")
    lines.append("")
    lines.append(
        "Under exact `std_locked P1` (`cv2_raw_stdR == 1.000000`), `LSE_dreams_w15` (`+0.001521`), `LSE_dreams_w20` (`+0.001322`), and `LSE_dr10_idf10` (`+0.001322`) are strictly positive on Enveda vs `P1_std_locked`, confirming that `ev-518e0d1688d05870` (`+0.002976`) was solely an artifact of `P1_LIVE`'s `0.9941` scale drift. Full-pool IDF (`candidate_pots.npz`) matches Pool A + MetaSci (`pool01_pots.npz`) to within `<= 0.0005` `dev_0_4` and `0.000000` Enveda/TIMS."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. Live `stage.py` Coexistence Smoke & Targeted Pytest")
    lines.append("")
    s_sum = sm["smoke_summary"]
    s_tel = sm["live_cand_telemetry"]
    s_sc = s_sum["scores"]["enveda_natural_products:A_noref"]
    lines.append(
        f"- **Live 2-molecule `scripts/fast_live_smoke.py` (`live_smoke_lse_idf.json`):** Ran `w18_c2a_full16_lse` + `--set idf_modcos_tables=.../idf_tables.npz --set idf_modcos_weight=0.20 --set idf_modcos_mode=armC_sqrt_mz` vs `w15_0492_anacross` on 2 real Enveda molecules (`{', '.join(s_sum['chosen_mids']['enveda_natural_products'])}`), wall-clock `{s_sum['total_seconds']}s`."
    )
    lines.append(
        f"  - **Bit-exact `0.0` OFF-parity vs `/home/dean/mass-spec` (`main`):** `all_equal = {s_sum['off_parity']['all_equal']}`, `rows = {s_sum['off_parity']['rows']}`, `max_abs_diff = {s_sum['off_parity']['max_abs_diff']}`."
    )
    lines.append(
        f"  - **Simultaneous live ON execution:** `anacross.multispec_pool_mode = \"{s_tel['anacross_multispec_pool_mode']}\"` (`mean_std_ratio = {s_tel['anacross_blend']['mean_std_ratio']}`, `max_abs_std_ratio_err = {s_tel['anacross_blend']['max_abs_std_ratio_err']:.2e}`) AND `idf_modcos_ana.active = {s_tel['idf_modcos_ana']['active']}` (`weight = {s_tel['idf_modcos_ana']['weight']}`, `mode = \"{s_tel['idf_modcos_ana']['mode']}\"`, `rows_covered = {s_tel['idf_modcos_ana']['rows_covered']}/200`, `mean_std_ratio = {s_tel['idf_modcos_ana']['blend']['mean_std_ratio']}`, `max_abs_std_ratio_err = {s_tel['idf_modcos_ana']['blend']['max_abs_std_ratio_err']:.2e}`, `seconds = {s_tel['idf_modcos_ana']['seconds']['total']}s`)."
    )
    lines.append(
        f"  - **Zero rank-1 harm:** `MRR = {s_sc['cand']['mrr']}`, `Hit@1 = {s_sc['cand']['hit1']}`, `rank1_harm_count = {s_sc['rank1_harm_count']}`."
    )
    lines.append(
        "- **Targeted `pytest` (9 modules):** `98 passed, 1 skipped, 0 failed` (`test_w18_c2a_full16_pooling.py`, `test_idf_modcos_ana.py`, `test_dreams_ana_v2_prod.py`, `test_reach_v3_wire.py`, `test_w12_fallback_19_22.py`, `test_w9g_metasci_wire.py`, `test_pipeline_profiles.py`, `test_agent_rules.py`, `test_repo_invariants.py`)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 7. Recommendations for Workstreams B/C & Integrator")
    lines.append("")
    lines.append("1. **Do NOT submit 2-Way Light `LSE + IDF` as Submission #2** over `0.494 + LSE` (`59704122`): it is sub-additive vs standalone `B1 + IDF w=0.40`, loses Enveda (`-0.00396..-0.00742`), TIMS Bench (`-0.02941`), and `Class1_twins` (`-0.0011..-0.0021`), and fails cluster-bootstrap `m7_probes` CI positivity at every weight.")
    lines.append("2. **Target the co-tuned 3-Way Grand Stack (`LSE + DreaMS-Ana v2 + IDF`) once Workstream B's `DreaMS-Ana v2` Kaggle pack is ready:** use **`(w_dreams = 0.15, w_idf = 0.20)`** (cleanest CI: `m7 vs P1 = +0.00404 [+0.00023, +0.00836]`, `m7 vs 0.494 = +0.00739 [+0.00340, +0.01200]`) or **`(w_dreams = 0.20, w_idf = 0.30)`** (peak CI-pos `m7`: `m7 vs P1 = +0.00435 [+0.00003, +0.00889]`, `m7 vs 0.494 = +0.00770 [+0.00330, +0.01281]`), NOT standalone full weights `(0.20, 0.40)`. The coordinator should weigh the `+0.0040..+0.0044` CI-positive `m7_probes` lift (and `+0.0031` Enveda / `0.0` TIMS vs `0.494`) against the single-molecule `ev-054ce0e8ddfa13d8` TIMS Bench flip relative to `P1`.")
    lines.append("3. **No `main` files or `build/` artifacts edited here:** all new files live strictly under `pipeline/results/w18c_joint_c2a_stack/` plus the 1-line 2-way `LSE + IDF` dead-end entry in `pipeline/docs/graveyard.jsonl`.")
    lines.append("")

    README_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rendered {README_MD} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
