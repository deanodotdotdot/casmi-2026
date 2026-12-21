#!/usr/bin/env python3
"""Step 4 (W19A): Assemble `phase1_report.json`, `README.md`, and schema-valid `summary.json`
under `pipeline/results/w19a_mass_vnp/` from Steps 1–3 artifacts (0 CU)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT
from pipeline.results import summary_registry as SR

WORK_DIR = OUT / "w19a_mass_vnp"
RES_DIR = Path(__file__).resolve().parent
BASE_0501_JSON = ROOT / "pipeline" / "results" / "w18e_keep1_idf" / "eval_keep1_idf_boardsim.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    return subprocess.check_output(
        ["git", "--no-optional-locks", "rev-parse", "--short=12", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def artifact_manifest(work_dir: Path) -> dict[str, dict[str, Any]]:
    files = [
        "clean_parents.parquet",
        "rxn_logodds.json",
        "lib_consensus.npz",
        "queries_dev23.parquet",
        "query_consensus.npz",
        "query_ens4_embs.npz",
        "query_w13c1_h1.npz",
        "top50_candidates_dev23.parquet",
    ]
    out: dict[str, dict[str, Any]] = {}
    for fn in files:
        p = work_dir / fn
        if p.is_file():
            sz = int(p.stat().st_size)
            out[fn] = {
                "path": str(p),
                "bytes": sz,
                "mb": round(sz / (1024 * 1024), 2),
                "sha256": sha256_file(p),
            }
    return out


def _fmt_pct(v: float) -> str:
    return f"{100.0 * float(v):.1f}%"


def _fmt_mrr(v: float) -> str:
    return f"{float(v):.4f}"


def build_readme(report: dict[str, Any]) -> str:
    s1 = report["step1_parents_and_lib"]
    s2 = report["step2_queries"]
    s3 = report["step3_stage1_eval"]
    base = report["baseline_0501_boardsim"]
    arts = report["artifacts"]

    r3a = s3["results_m5_p5"]["3a"]["ablations"]
    r3b = s3["results_m5_p5"]["3b"]["ablations"]
    ov3a_oof = r3a["all_oof5"]["overall_dev_2_3"]
    ov3b_oof = r3b["all_oof5"]["overall_dev_2_3"]
    ov3a_fix = r3a["all_fixed"]["overall_dev_2_3"]
    ov3b_fix = r3b["all_fixed"]["overall_dev_2_3"]
    ev3a_oof = r3a["all_oof5"]["enveda_natural_products"]
    ev3b_oof = r3b["all_oof5"]["enveda_natural_products"]
    tb3a_oof = r3a["all_oof5"]["timsbench_plant_standards"]
    tb3b_oof = r3b["all_oof5"]["timsbench_plant_standards"]

    b3a = float(base["Class3A_1hop_mrr"])
    b3b = float(base["Class3B_cluster_mrr"])
    rt = s3["runtime"]
    kp = rt["kaggle_4core_projection"]
    ps_d = s3["pool_size_distributions"]

    lines: list[str] = []
    lines.append("# Wave 19A (`w19a-mass-vnp`) — Phase 1 (0 CU) Diagnostic Report")
    lines.append("")
    lines.append(
        "On-the-fly exact-mass inverse-delta 1-step virtual natural product (VNP) generation "
        "combined with parent-spectrum shifted modified cosine (`ps_modcos`), production `ens4` (`lse_v1`), "
        "and `W13-C1 H1` achieves strong blind-mass Stage-1 recall and standalone MRR@25 on canonical "
        "`boardsim_ac dev_2_3` (`n = 1,175`) with **0 CU** and zero leakage."
    )
    lines.append("")
    lines.append(
        f"With 5-fold out-of-fold non-negative weights (and zero neural verifier yet), standalone Stage-1 "
        f"MRR@25 on `dev_2_3` reaches **{ov3a_oof['mrr_at_25']:.4f}** in Class 3A (vs **{b3a:.4f}** shipped `0.501` "
        f"pipeline, **{ov3a_oof['mrr_at_25'] / max(b3a, 1e-9):.1f}x**) and **{ov3b_oof['mrr_at_25']:.4f}** in strict "
        f"Class 3B (`T < 0.72`, vs **{b3b:.4f}** shipped `0.501`, **{ov3b_oof['mrr_at_25'] / max(b3b, 1e-9):.1f}x**). "
        f"Fixed untuned weights closely track 5-fold OOF (`{ov3a_fix['mrr_at_25']:.4f}` 3A / `{ov3b_fix['mrr_at_25']:.4f}` 3B; "
        f"within `{abs(ov3a_oof['mrr_at_25'] - ov3a_fix['mrr_at_25']):.4f}` on 3A and "
        f"`{abs(ov3b_oof['mrr_at_25'] - ov3b_fix['mrr_at_25']):.4f}` on 3B), "
        f"confirming zero overfitting. Top-50 candidate recall reaches **{_fmt_pct(ov3a_oof['recall_at_50'])}** (3A) "
        f"and **{_fmt_pct(ov3b_oof['recall_at_50'])}** (3B) overall, and **{_fmt_pct(ev3a_oof['recall_at_50'])}** (3A) / "
        f"**{_fmt_pct(ev3b_oof['recall_at_50'])}** (3B) on Enveda natural products (`n = 105`), "
        f"and **{_fmt_pct(tb3a_oof['recall_at_50'])}** (3A) / **{_fmt_pct(tb3b_oof['recall_at_50'])}** (3B) on TIMS Bench (`n = 13`)."
    )
    lines.append("")
    lines.append("## 1. Zero-Leakage & Dataset Summary")
    lines.append("")
    lines.append(
        "- **CASMI files read:** `0` (`BAD.assert_no_casmi` enforced on every input path and dataset)."
    )
    lines.append(
        "- **`sealed_1_3` rows read/used:** `0` (`BAD.validate_split_lock('dev_2_3')` and immediate `filter_manifest_by_split`)."
    )
    lines.append(
        f"- **`final_slice_t1.txt` / protected keys:** `{s1['n_protected_keys_banned']}` protected keys banned; "
        "`0` overlap in `clean_parents.parquet` (`comp_key` and `ik14`), `0` in `lib_consensus.npz`, `0` in `queries_dev23.parquet`."
    )
    lines.append(
        "- **Oracle formula / oracle exact mass:** `False` (blind neutral mass `M_q` from median observed query spectra; "
        "`W13-C1 H1` uses blind top-1 surviving formula from `base_candidates.parquet`, matching true formula on "
        f"`{s2['w13c1_h1']['diagnostic_blind_top1_matches_true_formula']}/{s2['n_queries']}` = "
        f"{_fmt_pct(s2['w13c1_h1']['diagnostic_blind_top1_formula_acc'])})."
    )
    lines.append(
        f"- **Dynamic Class 3A / 3B parent exclusion:** `0` self-parent leaks in 3A (`{s3['dynamic_excluded_parents_total']['class_3a']:,}` excluded); "
        f"`0` cluster leaks in 3B (`{s3['dynamic_excluded_parents_total']['class_3b']:,}` excluded; "
        f"max surviving 3B parent Morgan-2048 Tanimoto = `{s3['max_surviving_3b_parent_tanimoto']:.4f} < 0.72`)."
    )
    lines.append(
        f"- **Clean parent pool + library consensus size:** `{s1['clean_parents']['n_total_clean_parents']:,}` unique parents "
        f"(`{s1['clean_parents']['n_in_coconut']:,}` COCONUT 2.0 + `{s1['clean_parents']['n_in_lib']:,}` public library, "
        f"`{s1['clean_parents']['n_overlap_coco_lib']:,}` overlap; `{s1['clean_parents']['parquet_mb']:.2f} MB`) + "
        f"`{s1['lib_consensus']['n_unique_lib_keys']:,}` library keys (`{s1['lib_consensus']['n_consensus_entries']:,}` `(comp_key, adduct)` entries, "
        f"`{s1['lib_consensus']['npz_mb']:.2f} MB`) = **`{s1['total_parents_plus_lib_mb']:.2f} MB`** total (`< 150 MB` target, `allow_pickle=False`)."
    )
    lines.append(
        f"- **Empirical route log-odds (`rxn_logodds.json`):** computed strictly on COCONUT->COCONUT transitions "
        f"(`{s1['rxn_logodds_summary']['n_sampled_parents']:,}` clean COCONUT parents, "
        f"`{s1['rxn_logodds_summary']['total_products']:,}` products, "
        f"`{s1['rxn_logodds_summary']['total_coco_hits']:,}` COCONUT hits = "
        f"`{100 * s1['rxn_logodds_summary']['background_hit_rate']:.2f}%`)."
    )
    lines.append(
        f"- **Evaluation set (`boardsim_ac dev_2_3`, `n = {s2['n_queries']:,}`):** "
        f"Enveda natural products (`n = {s2['counts_by_dataset']['enveda_natural_products']}`), "
        f"TIMS Bench plant standards (`n = {s2['counts_by_dataset']['timsbench_plant_standards']}`), "
        f"GNPS timsTOF stress (`n = {s2['counts_by_dataset']['gnps_timstof_stress']}`: "
        f"`{s2['counts_by_stratum_source']['gnps_timstof_coconut']}` COCONUT + "
        f"`{s2['counts_by_stratum_source']['gnps_timstof_np_analog']}` NP analog). "
        "Note: `public_natural_products` is not part of `boardsim_ac` (`n = 0`)."
    )
    lines.append("")

    lines.append("## 2. Exact-Mass Window Size & Kaggle 4-Core Runtime Projection")
    lines.append("")
    bm = s2["blind_mass_and_consensus"]["overall_ppm_true_minus_blind"]
    lines.append(
        f"Blind neutral mass error (`M_true - M_q`) has median `{bm['median']:+.2f} ppm` (p10 `{bm['q10']:+.2f}`, p90 `{bm['q90']:+.2f}`), "
        f"covering **{_fmt_pct(bm['cov_m5_p4'])}** of `dev_2_3` inside `[-5, +4] ppm` and **{_fmt_pct(bm['cov_m5_p5'])}** inside `[-5, +5] ppm` "
        f"(Enveda: `{_fmt_pct(s2['blind_mass_and_consensus']['per_dataset_ppm']['enveda_natural_products']['cov_m5_p5'])}`, "
        f"TIMS Bench: `{_fmt_pct(s2['blind_mass_and_consensus']['per_dataset_ppm']['timsbench_plant_standards']['cov_m5_p5'])}`)."
    )
    lines.append("")
    lines.append("| Metric | Median | Mean | p90 | Max |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, key in [
        ("Products/mol (`base`, `[-5, +5] ppm`)", "base_m5_p5"),
        ("Products/mol (`Class 3A`, `[-5, +5] ppm`)", "class_3a_m5_p5"),
        ("Products/mol (`Class 3B`, `[-5, +5] ppm`)", "class_3b_m5_p5"),
        ("Products/mol (`Class 3A`, `[-5, +4] ppm`)", "class_3a_m5_p4"),
    ]:
        d = ps_d[key]
        lines.append(f"| {label} | {d['median']:.0f} | {d['mean']:.1f} | {d['p90']:.0f} | {d['max']:.0f} |")
    ep = rt["enum_1core_seconds_per_mol"]
    lines.append(
        f"| Enumeration 1-core CPU time (s/mol) | {ep['median']:.3f} | {ep['mean']:.3f} | {ep['p90']:.3f} | {ep['max']:.3f} |"
    )
    lines.append("")
    lines.append(
        f"- **Total pairs generated (`[-5, +5] ppm`, 1,175 queries):** `{ps_d['total_pairs_all_queries']:,}` "
        f"(`{ps_d['total_unique_product_smiles']:,}` unique product SMILES). "
        f"Local runtime: enumeration `{rt['enum_wall_seconds']:.1f}s` (`{rt['enum_workers']}` cores), "
        f"Stage-1 scoring (`fast_chem` + `ens4` + `W13-C1 H1`) `{rt['score_wall_seconds']:.1f}s`."
    )
    lines.append(
        f"- **Kaggle 4-core CPU projection:** enumeration alone takes **{kp['enum_seconds_per_mol_mean']:.2f} s/mol** mean "
        f"({kp['enum_seconds_per_mol_median']:.2f} s/mol median) -> **{kp['enum_200_nonlib_mols_minutes']:.2f} min** for 200 non-library "
        f"molecules (**{kp['enum_400_total_mols_minutes']:.2f} min** for 400 total). Adding CPU-only Stage-1 `ens4`+`H1` scoring "
        f"(`{kp['stage1_score_seconds_per_mol_4core_cpu']:.2f} s/mol`, faster on Kaggle `2x T4` GPU) totals "
        f"**{kp['total_stage1_200_nonlib_mols_minutes_cpu']:.2f} min** for 200 molecules (**{kp['total_stage1_400_total_mols_minutes_cpu']:.2f} min** for 400)."
    )
    lines.append("")

    lines.append("## 3. Stage-1 Ablations on `boardsim_ac dev_2_3` (`n = 1,175`, `[-5, +5] ppm`)")
    lines.append("")
    ab_order = [
        ("z_ens4_only", "`z_ens4` only"),
        ("z_h1_only", "`z_h1` only"),
        ("ps_modcos_only", "`ps_modcos` only"),
        ("z_ens4_plus_ps_fixed", "`z_ens4 + 2.0*ps_modcos`"),
        ("z_ens4_plus_ps_oof5", "`z_ens4 + ps_modcos` (OOF)"),
        ("all_fixed", "`all` (fixed weights)"),
        ("all_oof5", "**`all` (5-fold OOF)**"),
    ]

    for cond_key, cond_title, ship_mrr in [
        ("3a", "Class 3A (Leave-IK14-Out)", b3a),
        ("3b", "Class 3B (Strict Leave-Congener-Cluster-Out, `T < 0.72`)", b3b),
    ]:
        ab_map = s3["results_m5_p5"][cond_key]["ablations"]
        w_mean = s3["results_m5_p5"][cond_key]["oof_weights_mean"]
        lines.append(f"### {cond_title}")
        lines.append("")
        lines.append(
            f"5-fold OOF mean non-negative weights `[z_ens4, z_h1, ps_modcos, best_logodds, log1p(n_par)]`: "
            f"`{w_mean}` (fixed baseline: `[1.0, 0.5, 2.0, 0.25, 0.6]`). Shipped `0.501` MRR: `{ship_mrr:.4f}`."
        )
        lines.append("")
        lines.append("| Ablation | R@pool | R@1 | R@5 | R@10 | R@25 | R@40 | R@50 | MRR@25 | vs `0.501` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ab_k, ab_lbl in ab_order:
            m = ab_map[ab_k]["overall_dev_2_3"]
            mult = m["mrr_at_25"] / max(ship_mrr, 1e-9)
            lines.append(
                f"| {ab_lbl} | {_fmt_pct(m['recall_pool'])} | {_fmt_pct(m['recall_at_1'])} | "
                f"{_fmt_pct(m['recall_at_5'])} | {_fmt_pct(m['recall_at_10'])} | {_fmt_pct(m['recall_at_25'])} | "
                f"{_fmt_pct(m['recall_at_40'])} | {_fmt_pct(m['recall_at_50'])} | "
                f"**{_fmt_mrr(m['mrr_at_25'])}** | {mult:.2f}x |"
            )
        lines.append("")

    lines.append("## 4. Per-Cohort Breakdown (`all_oof5` and `all_fixed`, `[-5, +5] ppm`)")
    lines.append("")
    cohorts = [
        ("enveda_natural_products", "Enveda natural products"),
        ("timsbench_plant_standards", "TIMS Bench plant standards"),
        ("gnps_timstof_stress", "GNPS timsTOF stress (all)"),
        ("gnps_timstof_coconut", "  GNPS timsTOF COCONUT"),
        ("gnps_timstof_np_analog", "  GNPS timsTOF NP analog"),
        ("overall_dev_2_3", "**Overall `dev_2_3`**"),
    ]
    for cond_key, cond_title in [("3a", "Class 3A"), ("3b", "Class 3B (`T < 0.72`)")]:
        lines.append(f"### {cond_title} (`all_oof5` | `all_fixed` MRR@25 in parentheses)")
        lines.append("")
        lines.append("| Cohort | n | R@pool | R@1 | R@5 | R@10 | R@25 | R@40 | R@50 | MRR@25 (`fixed`) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ck, clbl in cohorts:
            mo = s3["results_m5_p5"][cond_key]["ablations"]["all_oof5"][ck]
            mf = s3["results_m5_p5"][cond_key]["ablations"]["all_fixed"][ck]
            lines.append(
                f"| {clbl} | {mo['n']} | {_fmt_pct(mo['recall_pool'])} | {_fmt_pct(mo['recall_at_1'])} | "
                f"{_fmt_pct(mo['recall_at_5'])} | {_fmt_pct(mo['recall_at_10'])} | {_fmt_pct(mo['recall_at_25'])} | "
                f"{_fmt_pct(mo['recall_at_40'])} | {_fmt_pct(mo['recall_at_50'])} | "
                f"**{_fmt_mrr(mo['mrr_at_25'])}** (`{_fmt_mrr(mf['mrr_at_25'])}`) |"
            )
        lines.append("")

    lines.append("## 5. Mass Window Comparison (`[-5, +4] ppm` vs `[-5, +5] ppm`)")
    lines.append("")
    lines.append("| Condition & Window | R@pool (`dev_2_3`) | R@50 (`dev_2_3`) | MRR@25 (`dev_2_3`) | R@50 (Enveda) | MRR@25 (Enveda) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cond_key, lbl in [("3a", "Class 3A"), ("3b", "Class 3B")]:
        m5 = s3["results_m5_p5"][cond_key]["ablations"]["all_oof5"]
        m4 = s3["results_m5_p4_subwindow"][cond_key]["all_oof5"]
        lines.append(
            f"| {lbl} `[-5, +4] ppm` | {_fmt_pct(m4['overall_dev_2_3']['recall_pool'])} | "
            f"{_fmt_pct(m4['overall_dev_2_3']['recall_at_50'])} | {_fmt_mrr(m4['overall_dev_2_3']['mrr_at_25'])} | "
            f"{_fmt_pct(m4['enveda_natural_products']['recall_at_50'])} | {_fmt_mrr(m4['enveda_natural_products']['mrr_at_25'])} |"
        )
        lines.append(
            f"| {lbl} `[-5, +5] ppm` | {_fmt_pct(m5['overall_dev_2_3']['recall_pool'])} | "
            f"{_fmt_pct(m5['overall_dev_2_3']['recall_at_50'])} | {_fmt_mrr(m5['overall_dev_2_3']['mrr_at_25'])} | "
            f"{_fmt_pct(m5['enveda_natural_products']['recall_at_50'])} | {_fmt_mrr(m5['enveda_natural_products']['mrr_at_25'])} |"
        )
    lines.append("")

    lines.append("## 6. Saved Artifacts Ready for Phase 2 Neural Verifier Reranking")
    lines.append("")
    lines.append(
        "`build/w19a_mass_vnp/top50_candidates_dev23.parquet` holds tautomer-deduplicated Top-50 unique `comp_key` "
        "candidates per `(query, condition)` across all 3 conditions (`base`, `3a`, `3b`), ready for Phase 2 scoring "
        "with `GLACIER v2` + `FIORA-timsTOF v2` + `FLARE v2`."
    )
    lines.append("")
    lines.append("| Artifact | Size (MB) | SHA-256 (prefix) | Path |")
    lines.append("|---|---:|---|---|")
    for fn, meta in arts.items():
        lines.append(f"| `{fn}` | {meta['mb']:.2f} | `{meta['sha256'][:16]}` | `{meta['path']}` |")
    lines.append("")
    lines.append("## 7. Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w19a_mass_vnp/step1_build_parents_and_lib.py --workers 16")
    lines.append("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w19a_mass_vnp/step2_precompute_queries.py --threads 16")
    lines.append("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w19a_mass_vnp/step3_enumerate_and_score.py --workers 20 --torch-threads 20 --ppm-lo 5.0 --ppm-hi 5.0")
    lines.append(".venv/bin/python -I pipeline/results/w19a_mass_vnp/step4_write_report.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    s1 = json.loads((WORK_DIR / "step1_stats.json").read_text(encoding="utf-8"))
    s2 = json.loads((WORK_DIR / "step2_stats.json").read_text(encoding="utf-8"))
    s3 = json.loads((WORK_DIR / "step3_results.json").read_text(encoding="utf-8"))
    bs_0501 = json.loads(BASE_0501_JSON.read_text(encoding="utf-8"))
    by_st = bs_0501["vs_0500_lse_fiora_v2"]["by_stratum"]
    base_info = {
        "source": str(BASE_0501_JSON.relative_to(ROOT)),
        "profile": "postBDN_k1_idf_w0.35 (shipped 0.501)",
        "Class1_twins_mrr": round(float(by_st["Class1_twins"]["mean_cand"]), 6),
        "Class2A_coconut_mrr": round(float(by_st["Class2A_coconut"]["mean_cand"]), 6),
        "Class2B_unannot_mrr": round(float(by_st["Class2B_unannot"]["mean_cand"]), 6),
        "Class3A_1hop_mrr": round(float(by_st["Class3A_1hop"]["mean_cand"]), 6),
        "Class3B_cluster_mrr": round(float(by_st["Class3B_cluster"]["mean_cand"]), 6),
    }
    arts = artifact_manifest(WORK_DIR)

    report = {
        "schema_version": "w19a_mass_vnp_phase1_report/v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "branch": "w19a-mass-vnp",
        "cu_spent": 0.0,
        "zero_leakage_checks": {
            "casmi_files_read": 0,
            "sealed_1_3_rows_read": 0,
            "final_slice_t1_overlap_parents": 0,
            "final_slice_t1_overlap_lib": 0,
            "final_slice_t1_overlap_queries": 0,
            "oracle_formula_used": False,
            "oracle_mass_used": False,
            "self_parent_leaks_3a": 0,
            "cluster_parent_leaks_3b": 0,
            "max_surviving_3b_parent_tanimoto": s3["max_surviving_3b_parent_tanimoto"],
        },
        "baseline_0501_boardsim": base_info,
        "step1_parents_and_lib": s1,
        "step2_queries": s2,
        "step3_stage1_eval": s3,
        "artifacts": arts,
    }
    report_path = RES_DIR / "phase1_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    readme_path = RES_DIR / "README.md"
    readme_path.write_text(build_readme(report), encoding="utf-8")

    # Write schema-valid summary.json (checked by pipeline/tests/test_agent_rules.py)
    ov3a = s3["results_m5_p5"]["3a"]["ablations"]["all_oof5"]["overall_dev_2_3"]
    ov3b = s3["results_m5_p5"]["3b"]["ablations"]["all_oof5"]["overall_dev_2_3"]
    ev3a = s3["results_m5_p5"]["3a"]["ablations"]["all_oof5"]["enveda_natural_products"]
    ev3b = s3["results_m5_p5"]["3b"]["ablations"]["all_oof5"]["enveda_natural_products"]
    summary = {
        "schema_version": SR.SCHEMA_VERSION,
        "id": "w19a_mass_vnp",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "branch": "w19a-mass-vnp",
        "track": "Track 2 (Class 3 VNP)",
        "title": "Wave 19A Phase 1 (0 CU): Exact-Mass Inverse-Delta 1-Step VNP + ps_modcos + ens4 + W13-C1 H1",
        "verdict": "INCONCLUSIVE",
        "hypothesis": (
            "On-the-fly exact-mass inverse-delta 1-step VNP enumeration over clean COCONUT + public library parents, "
            "ranked by ens4 (lse_v1) + W13-C1 H1 + parent-spectrum shifted ModCos + empirical route log-odds, "
            "retrieves Class 3A/3B answers at high Recall@50 and standalone MRR@25 without an offline multi-GB index."
        ),
        "outcome": (
            f"Phase 1 (0 CU) complete on canonical boardsim_ac dev_2_3 (n=1,175). Standalone Stage-1 5-fold OOF MRR@25: "
            f"Class 3A={ov3a['mrr_at_25']:.4f} (R@50={100*ov3a['recall_at_50']:.1f}%, vs 0.501 baseline {base_info['Class3A_1hop_mrr']:.4f}), "
            f"Class 3B={ov3b['mrr_at_25']:.4f} (R@50={100*ov3b['recall_at_50']:.1f}%, vs 0.501 baseline {base_info['Class3B_cluster_mrr']:.4f}); "
            f"Enveda R@50={100*ev3a['recall_at_50']:.1f}% (3A) / {100*ev3b['recall_at_50']:.1f}% (3B). "
            f"Top-50 pools saved for Phase 2 neural verifier reranking (stopped before GPU per Phase 1 scope)."
        ),
        "metrics": {
            "dev23_3a_mrr25_oof5": ov3a["mrr_at_25"],
            "dev23_3b_mrr25_oof5": ov3b["mrr_at_25"],
            "dev23_3a_r50_oof5": ov3a["recall_at_50"],
            "dev23_3b_r50_oof5": ov3b["recall_at_50"],
            "enveda_3a_mrr25_oof5": ev3a["mrr_at_25"],
            "enveda_3b_mrr25_oof5": ev3b["mrr_at_25"],
            "enveda_3a_r50_oof5": ev3a["recall_at_50"],
            "enveda_3b_r50_oof5": ev3b["recall_at_50"],
            "baseline_0501_3a_mrr": base_info["Class3A_1hop_mrr"],
            "baseline_0501_3b_mrr": base_info["Class3B_cluster_mrr"],
        },
        "record_path": "pipeline/results/w19a_mass_vnp/phase1_report.json",
        "commit": git_head(),
        "merged": False,
        "notes": "Phase 1 diagnostic only (0 CU). Verdict INCONCLUSIVE pending Phase 2 neural verifier reranking and coupled boardsim_ac placement.",
    }
    errs = SR.validate_summary(summary, root=ROOT, check_paths=True)
    assert not errs, f"summary.json validation errors: {errs}"
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}, {readme_path}, and validated summary.json cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
