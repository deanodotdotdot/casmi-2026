"""Compute Stage 0 baseline / diagnostics and Stage 1 gate comparison reports with 2,000-draw cluster bootstrap CIs.

Reads:
  - `gate/molecules.parquet` (strata: group, molecule_key, nearest_train_tanimoto, cho_only, is_glycoside)
  - `baseline_dir/{scores_spectra,scores_molecules,scores_proxy,sim_record,parity_cpu}.parquet/json`
  - optional `candidate_dir/...` for paired Stage 1 gate evaluation

Writes:
  - JSON summary (`gate_summary.json`)
  - Markdown report (`stage0_baseline.md` or `stage1_<name>_gate.md`)
  - Per-held-out-spectrum explained intensity handoff file (`explained_intensity_per_spectrum.parquet`)

Usage:
  # Stage 0 baseline & diagnostics report:
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/evaluate_gate.py \
      --gate build/simulator_timstof/gate \
      --baseline build/simulator_timstof/stage0/baseline \
      --out-md pipeline/results/simulator_timstof/stage0_baseline.md \
      --out-json build/simulator_timstof/stage0/stage0_summary.json \
      --table-record build/simulator_timstof/table/record.json \
      --profile-json build/simulator_timstof/stage0/trial/profile.json

  # Stage 1 paired comparison against Stage 0 baseline:
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/evaluate_gate.py \
      --gate build/simulator_timstof/gate \
      --baseline build/simulator_timstof/stage0/baseline \
      --candidate build/simulator_timstof/stage1/arm1_eval \
      --candidate-name "Stage 1 Arm 1 (no water outputs)" \
      --out-md pipeline/results/simulator_timstof/stage1_arm1_gate.md \
      --out-json build/simulator_timstof/stage1/arm1_gate.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

STRATA_SPECS = (
    ("all", lambda m: np.ones(len(m), dtype=bool)),
    ("tan_lt_0.50", lambda m: m["nearest_train_tanimoto"].to_numpy() < 0.50),
    ("tan_lt_0.40", lambda m: m["nearest_train_tanimoto"].to_numpy() < 0.40),
    ("tan_ge_0.50", lambda m: m["nearest_train_tanimoto"].to_numpy() >= 0.50),
    ("cho_only", lambda m: m["cho_only"].to_numpy(dtype=bool)),
    ("glycoside", lambda m: m["is_glycoside"].to_numpy(dtype=bool)),
)


def _fmt_mean(s: dict) -> str:
    if s["n"] == 0 or not np.isfinite(s["mean"]):
        return "—"
    return f"{s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]"


def _fmt_paired(s: dict) -> str:
    if s["n"] == 0 or not np.isfinite(s["diff"]):
        return "—"
    return f"{s['baseline']:.4f} -> {s['candidate']:.4f} ({s['diff']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}])"


def aggregate_spectra_to_molecules(spec_df: pd.DataFrame) -> pd.DataFrame:
    """Average spectrum-level metrics per (gate_mol_id, group, eval_setting), plus pooled Group A single-energy."""
    num_cols = [
        c for c in spec_df.columns
        if c not in ("gate_mol_id", "group", "spectrum_id", "eval_setting", "instrument_used")
    ]
    per_set = spec_df.groupby(["gate_mol_id", "group", "eval_setting"], as_index=False)[num_cols].mean()

    # Also create pooled "own_all_single" for Group A (averaging across 20/40/60 eV spectra per molecule)
    ga_single = spec_df[(spec_df["group"] == "group_a") & (spec_df["eval_setting"].isin(("own_20eV", "own_40eV", "own_60eV")))]
    if len(ga_single):
        pooled = ga_single.groupby(["gate_mol_id", "group"], as_index=False)[num_cols].mean()
        pooled["eval_setting"] = "own_single_pooled"
        per_set = pd.concat([per_set, pooled], ignore_index=True)
    return per_set


def pool_group_a_separation(mol_sep_df: pd.DataFrame) -> pd.DataFrame:
    """Add pooled Group A single-energy separation row (`own_single_pooled`) by averaging across 20/40/60 eV."""
    ga_s = mol_sep_df[(mol_sep_df["group"] == "group_a") & (mol_sep_df["eval_setting"].isin(("own_20eV", "own_40eV", "own_60eV")))]
    if len(ga_s) == 0:
        return mol_sep_df
    num_cols = [c for c in mol_sep_df.columns if c not in ("gate_mol_id", "group", "eval_setting", "rival_set")]
    pooled = ga_s.groupby(["gate_mol_id", "group", "rival_set"], as_index=False)[num_cols].mean()
    pooled["eval_setting"] = "own_single_pooled"
    return pd.concat([mol_sep_df, pooled], ignore_index=True)


def evaluate_single(mols_df: pd.DataFrame, run_dir: Path) -> dict:
    """Compute Stage 0 baseline & fixed-fragment diagnostic summaries for one simulation run."""
    spec_df = pd.read_parquet(run_dir / "scores_spectra.parquet")
    mol_sep_df = pool_group_a_separation(pd.read_parquet(run_dir / "scores_molecules.parquet"))
    proxy_df = pd.read_parquet(run_dir / "scores_proxy.parquet")
    mol_spec_df = aggregate_spectra_to_molecules(spec_df)

    meta_cols = ["gate_mol_id", "molecule_key", "nearest_train_tanimoto", "cho_only", "is_glycoside"]
    m_spec = mol_spec_df.merge(mols_df[meta_cols], on="gate_mol_id", how="left")
    m_sep = mol_sep_df.merge(mols_df[meta_cols], on="gate_mol_id", how="left")
    m_proxy = proxy_df.merge(mols_df[meta_cols], on="gate_mol_id", how="left") if len(proxy_df) else pd.DataFrame()

    out = {"closeness_and_coverage": {}, "separation": {}, "stage0_diagnostics": {}, "proxy_non_mh": {}}

    for (grp, setting), g in m_spec.groupby(["group", "eval_setting"]):
        key = f"{grp}::{setting}"
        out["closeness_and_coverage"][key] = {}
        out["stage0_diagnostics"][key] = {}
        for sname, sfn in STRATA_SPECS:
            sub = g[sfn(g)]
            if len(sub) == 0:
                continue
            cl = sub["molecule_key"].to_numpy()
            out["closeness_and_coverage"][key][sname] = {
                "n": int(len(sub)),
                "cos_term": C.single_summary(sub["cos_term"].to_numpy(), cl),
                "cos_full": C.single_summary(sub["cos_full"].to_numpy(), cl),
                "prec_intensity_share": C.single_summary(sub["prec_intensity_share"].to_numpy(), cl),
                "cov_fwd_term": C.single_summary(sub["cov_fwd_term"].to_numpy(), cl),
                "cov_rev_term": C.single_summary(sub["cov_rev_term"].to_numpy(), cl),
                "cov_fwd_full": C.single_summary(sub["cov_fwd_full"].to_numpy(), cl),
                "cov_rev_full": C.single_summary(sub["cov_rev_full"].to_numpy(), cl),
            }
            if sub["oracle_base_term"].notna().any():
                out["stage0_diagnostics"][key][sname] = {
                    "n": int(len(sub)),
                    "cov_prop_base_term": C.single_summary(sub["cov_prop_base_term"].to_numpy(), cl),
                    "cov_prop_water_term": C.single_summary(sub["cov_prop_water_term"].to_numpy(), cl),
                    "cov_prop_base_full": C.single_summary(sub["cov_prop_base_full"].to_numpy(), cl),
                    "cov_prop_water_full": C.single_summary(sub["cov_prop_water_full"].to_numpy(), cl),
                    "oracle_base_term": C.single_summary(sub["oracle_base_term"].to_numpy(), cl),
                    "oracle_water_term": C.single_summary(sub["oracle_water_term"].to_numpy(), cl),
                    "oracle_base_full": C.single_summary(sub["oracle_base_full"].to_numpy(), cl),
                    "oracle_water_full": C.single_summary(sub["oracle_water_full"].to_numpy(), cl),
                }

    for (grp, setting, rset), g in m_sep.groupby(["group", "eval_setting", "rival_set"]):
        key = f"{grp}::{setting}::{rset}"
        out["separation"][key] = {}
        for sname, sfn in STRATA_SPECS:
            sub = g[sfn(g)]
            if len(sub) == 0:
                continue
            cl = sub["molecule_key"].to_numpy()
            rec = {
                "n": int(len(sub)),
                "win_rate_term": C.single_summary(sub["win_rate_term"].to_numpy(), cl),
                "mrr25_term": C.single_summary(sub["mrr25_term"].to_numpy(), cl),
                "win_rate_full": C.single_summary(sub["win_rate_full"].to_numpy(), cl),
                "mrr25_full": C.single_summary(sub["mrr25_full"].to_numpy(), cl),
            }
            if "oracle_base_win_term" in sub.columns and sub["oracle_base_win_term"].notna().any():
                rec.update({
                    "oracle_base_win_term": C.single_summary(sub["oracle_base_win_term"].to_numpy(), cl),
                    "oracle_base_mrr25_term": C.single_summary(sub["oracle_base_mrr25_term"].to_numpy(), cl),
                    "oracle_water_win_term": C.single_summary(sub["oracle_water_win_term"].to_numpy(), cl),
                    "oracle_water_mrr25_term": C.single_summary(sub["oracle_water_mrr25_term"].to_numpy(), cl),
                    "oracle_base_win_full": C.single_summary(sub["oracle_base_win_full"].to_numpy(), cl),
                    "oracle_base_mrr25_full": C.single_summary(sub["oracle_base_mrr25_full"].to_numpy(), cl),
                    "oracle_water_win_full": C.single_summary(sub["oracle_water_win_full"].to_numpy(), cl),
                    "oracle_water_mrr25_full": C.single_summary(sub["oracle_water_mrr25_full"].to_numpy(), cl),
                })
            out["separation"][key][sname] = rec

    if len(m_proxy):
        for (grp, rset), g in m_proxy.groupby(["group", "rival_set"]):
            key = f"{grp}::{rset}"
            cl = g["molecule_key"].to_numpy()
            out["proxy_non_mh"][key] = {
                "n": int(len(g)),
                "ans_cos_proxy": C.single_summary(g["ans_cos_proxy"].to_numpy(), cl),
                "win_rate_proxy": C.single_summary(g["win_rate_proxy"].to_numpy(), cl),
                "mrr25_proxy": C.single_summary(g["mrr25_proxy"].to_numpy(), cl),
            }

    return out


def evaluate_paired(mols_df: pd.DataFrame, base_dir: Path, cand_dir: Path) -> dict:
    """Compute paired molecule-by-molecule differences (candidate - baseline) with 95% cluster bootstrap CIs."""
    b_spec = aggregate_spectra_to_molecules(pd.read_parquet(base_dir / "scores_spectra.parquet"))
    c_spec = aggregate_spectra_to_molecules(pd.read_parquet(cand_dir / "scores_spectra.parquet"))
    b_sep = pool_group_a_separation(pd.read_parquet(base_dir / "scores_molecules.parquet"))
    c_sep = pool_group_a_separation(pd.read_parquet(cand_dir / "scores_molecules.parquet"))
    b_prx = pd.read_parquet(base_dir / "scores_proxy.parquet")
    c_prx = pd.read_parquet(cand_dir / "scores_proxy.parquet")

    meta_cols = ["gate_mol_id", "molecule_key", "nearest_train_tanimoto", "cho_only", "is_glycoside"]
    m_spec = b_spec.merge(c_spec, on=["gate_mol_id", "group", "eval_setting"], suffixes=("_b", "_c")).merge(
        mols_df[meta_cols], on="gate_mol_id", how="left"
    )
    m_sep = b_sep.merge(c_sep, on=["gate_mol_id", "group", "eval_setting", "rival_set"], suffixes=("_b", "_c")).merge(
        mols_df[meta_cols], on="gate_mol_id", how="left"
    )
    m_prx = (
        b_prx.merge(c_prx, on=["gate_mol_id", "group", "rival_set"], suffixes=("_b", "_c")).merge(
            mols_df[meta_cols], on="gate_mol_id", how="left"
        )
        if (len(b_prx) and len(c_prx))
        else pd.DataFrame()
    )

    out = {"closeness_and_coverage": {}, "separation": {}, "proxy_non_mh": {}}
    for (grp, setting), g in m_spec.groupby(["group", "eval_setting"]):
        key = f"{grp}::{setting}"
        out["closeness_and_coverage"][key] = {}
        for sname, sfn in STRATA_SPECS:
            sub = g[sfn(g)]
            if len(sub) == 0:
                continue
            cl = sub["molecule_key"].to_numpy()
            out["closeness_and_coverage"][key][sname] = {
                "n": int(len(sub)),
                "cos_term": C.paired_summary(sub["cos_term_b"], sub["cos_term_c"], cl),
                "cos_full": C.paired_summary(sub["cos_full_b"], sub["cos_full_c"], cl),
                "cov_fwd_term": C.paired_summary(sub["cov_fwd_term_b"], sub["cov_fwd_term_c"], cl),
                "cov_rev_term": C.paired_summary(sub["cov_rev_term_b"], sub["cov_rev_term_c"], cl),
                "cov_fwd_full": C.paired_summary(sub["cov_fwd_full_b"], sub["cov_fwd_full_c"], cl),
                "cov_rev_full": C.paired_summary(sub["cov_rev_full_b"], sub["cov_rev_full_c"], cl),
            }

    for (grp, setting, rset), g in m_sep.groupby(["group", "eval_setting", "rival_set"]):
        key = f"{grp}::{setting}::{rset}"
        out["separation"][key] = {}
        for sname, sfn in STRATA_SPECS:
            sub = g[sfn(g)]
            if len(sub) == 0:
                continue
            cl = sub["molecule_key"].to_numpy()
            out["separation"][key][sname] = {
                "n": int(len(sub)),
                "win_rate_term": C.paired_summary(sub["win_rate_term_b"], sub["win_rate_term_c"], cl),
                "mrr25_term": C.paired_summary(sub["mrr25_term_b"], sub["mrr25_term_c"], cl),
                "win_rate_full": C.paired_summary(sub["win_rate_full_b"], sub["win_rate_full_c"], cl),
                "mrr25_full": C.paired_summary(sub["mrr25_full_b"], sub["mrr25_full_c"], cl),
            }

    if len(m_prx):
        for (grp, rset), g in m_prx.groupby(["group", "rival_set"]):
            key = f"{grp}::{rset}"
            cl = g["molecule_key"].to_numpy()
            out["proxy_non_mh"][key] = {
                "n": int(len(g)),
                "ans_cos_proxy": C.paired_summary(g["ans_cos_proxy_b"], g["ans_cos_proxy_c"], cl),
                "win_rate_proxy": C.paired_summary(g["win_rate_proxy_b"], g["win_rate_proxy_c"], cl),
                "mrr25_proxy": C.paired_summary(g["mrr25_proxy_b"], g["mrr25_proxy_c"], cl),
            }

    return out


def render_stage0_markdown(summary: dict, table_rec: dict | None, gate_rec: dict | None, sim_rec: dict | None, parity_rec: dict | None, prof_rec: dict | None) -> str:
    lines = [
        "# Stage 0 Baseline, Timing Trial and Fixed-Fragment Diagnostics",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Git commit: `{C.git_commit()}`",
        "",
        "## 1. Provenance, Counts and Timing",
        "",
    ]
    if table_rec:
        lines.append(f"- **Combined table:** `{table_rec['inputs']['combined_parquet']['path']}` (SHA-256 `{table_rec['inputs']['combined_parquet']['sha256'][:16]}...`)")
        lines.append(f"- **Published GLACIER checkpoint:** `{table_rec['inputs']['glacier_ckpt']['path']}` (SHA-256 `{table_rec['inputs']['glacier_ckpt']['sha256']}`)")
        sp = table_rec["splits"]
        lines.append(
            f"- **Splits (whole-formula separated, zero leakage):** train `{sp['train']['rows']:,}` spectra (`{sp['train']['molecules']:,}` mols, `{sp['train']['cho_only_molecules']:,}` C,H,O-only, `{sp['train']['heavy_gt70_molecules']:,}` >70 heavy atoms); "
            f"val `{sp['val']['rows']:,}` spectra (`{sp['val']['molecules']:,}` mols); "
            f"Group A `{sp['group_a']['molecules']:,}` mols; Group A-CHO `{sp['group_a_cho']['molecules']:,}` mols."
        )
    if prof_rec:
        lines.append(
            f"- **Stage 0 GPU training trial ({prof_rec.get('gpu_name')}):** `{prof_rec['seconds_per_step_mean']:.4f}` s/step "
            f"(`{prof_rec['spectra_per_second']:.1f}` spectra/s), peak VRAM `{prof_rec['peak_vram_mb']}` MB, "
            f"`_dag.unique_rows` share `{prof_rec['dag_unique_rows_share']:.1%}` (cache recommended: `{prof_rec['recommend_frag_cache']}`)."
        )
    if sim_rec:
        st = sim_rec["simulation_timing"]
        lines.append(
            f"- **Baseline GPU gate simulations ({st.get('gpu_name')}):** `{st['simulations']:,}` simulations in `{st['seconds']}` s "
            f"(`{st['simulations_per_second']:.1f}` sims/s, peak VRAM `{st['peak_vram_mb']}` MB)."
        )
    if parity_rec:
        lines.append(
            f"- **200-molecule CPU parity check ({parity_rec['threads']} threads):** "
            f"`{parity_rec['same_peak_positions']}/{parity_rec['compared']}` exact peak positions, "
            f"max intensity diff `{parity_rec['max_intensity_diff_where_positions_agree']}`, "
            f"min GPU-CPU cosine `{parity_rec['min_gpu_cpu_cosine']}`, "
            f"CPU speed `{parity_rec['cpu_simulations_per_second_1proc']}` sims/s (1 proc)."
        )

    lines += [
        "",
        "## 2. Published Simulator Baseline: Closeness, Precursor Share and Coverage (All Strata = `all`)",
        "",
        "| Group & setting | n | Term cosine (`<=prec-1.5`) | Full cosine (`<=prec+0.05`) | Precursor intensity share | Forward cov (term) | Reverse cov (term) |",
        "|---|---:|---|---|---|---|---|",
    ]
    for key, strata in sorted(summary["closeness_and_coverage"].items()):
        s = strata.get("all")
        if not s:
            continue
        lines.append(
            f"| `{key}` | {s['n']} | {_fmt_mean(s['cos_term'])} | {_fmt_mean(s['cos_full'])} | "
            f"{_fmt_mean(s['prec_intensity_share'])} | {_fmt_mean(s['cov_fwd_term'])} | {_fmt_mean(s['cov_rev_term'])} |"
        )

    lines += [
        "",
        "## 3. Published Simulator Baseline: Separation (Hard Top-50, Random 50, Shortlist)",
        "",
        "| Group & setting & rival set | n | Win rate (term) | MRR@25 (term) | Win rate (full) | MRR@25 (full) |",
        "|---|---:|---|---|---|---|",
    ]
    for key, strata in sorted(summary["separation"].items()):
        s = strata.get("all")
        if not s:
            continue
        lines.append(
            f"| `{key}` | {s['n']} | {_fmt_mean(s['win_rate_term'])} | {_fmt_mean(s['mrr25_term'])} | "
            f"{_fmt_mean(s['win_rate_full'])} | {_fmt_mean(s['mrr25_full'])} |"
        )

    lines += [
        "",
        "## 4. Stage 0 Step 4 Fixed-Fragment Diagnostics (Answer-Only Ceiling & Answer-Oracle vs Baseline-Rivals)",
        "",
        "### 4a. Answer-Only Closeness Ceiling & Proposed-Mass Coverage (Base vs Base + `-H2O`/`-2H2O`)",
        "",
        "| Group & setting | n | Baseline term cos | Ceiling base (term) | Ceiling +H2O/2H2O (term) | Ceiling base (full) | Ceiling +H2O/2H2O (full) | Prop cov base (term) | Prop cov +H2O/2H2O (term) |",
        "|---|---:|---|---|---|---|---|---|---|",
    ]
    for key, strata in sorted(summary["stage0_diagnostics"].items()):
        d = strata.get("all")
        c = summary["closeness_and_coverage"].get(key, {}).get("all")
        if not d or not c:
            continue
        lines.append(
            f"| `{key}` | {d['n']} | {_fmt_mean(c['cos_term'])} | {_fmt_mean(d['oracle_base_term'])} | "
            f"{_fmt_mean(d['oracle_water_term'])} | {_fmt_mean(d['oracle_base_full'])} | {_fmt_mean(d['oracle_water_full'])} | "
            f"{_fmt_mean(d['cov_prop_base_term'])} | {_fmt_mean(d['cov_prop_water_term'])} |"
        )

    lines += [
        "",
        "### 4b. Answer-Oracle vs Baseline-Rivals Separation (NOT Symmetric Rival Oracle)",
        "",
        "| Group & setting & rival set | n | Baseline win (term) | Oracle-base win (term) | Oracle+water win (term) | Baseline MRR@25 | Oracle-base MRR@25 | Oracle+water MRR@25 |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    for key, strata in sorted(summary["separation"].items()):
        s = strata.get("all")
        if not s or "oracle_base_win_term" not in s:
            continue
        lines.append(
            f"| `{key}` | {s['n']} | {_fmt_mean(s['win_rate_term'])} | {_fmt_mean(s['oracle_base_win_term'])} | "
            f"{_fmt_mean(s['oracle_water_win_term'])} | {_fmt_mean(s['mrr25_term'])} | "
            f"{_fmt_mean(s['oracle_base_mrr25_term'])} | {_fmt_mean(s['oracle_water_mrr25_term'])} |"
        )

    if summary["proxy_non_mh"]:
        lines += [
            "",
            "## 5. Non-`[M+H]+` Proxy Diagnostic (Baseline)",
            "",
            "| Group & rival set | n | Answer proxy cos | Win rate | MRR@25 |",
            "|---|---:|---|---|---|",
        ]
        for key, s in sorted(summary["proxy_non_mh"].items()):
            lines.append(f"| `{key}` | {s['n']} | {_fmt_mean(s['ans_cos_proxy'])} | {_fmt_mean(s['win_rate_proxy'])} | {_fmt_mean(s['mrr25_proxy'])} |")

    lines.append("")
    return "\n".join(lines)


def render_stage1_markdown(title: str, paired: dict, cand_sim_rec: dict | None, cand_parity: dict | None) -> str:
    lines = [
        f"# {title}",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Git commit: `{C.git_commit()}`",
        "",
    ]
    if cand_sim_rec:
        st = cand_sim_rec["simulation_timing"]
        lines.append(
            f"- **Candidate checkpoint:** `{cand_sim_rec['checkpoint']}` (SHA-256 `{cand_sim_rec['checkpoint_sha256'][:16]}...`) | "
            f"GPU speed `{st['simulations_per_second']:.1f}` sims/s ({st.get('gpu_name')})"
        )
    if cand_parity:
        lines.append(
            f"- **200-molecule CPU parity check:** `{cand_parity['same_peak_positions']}/{cand_parity['compared']}` exact peak positions, "
            f"min GPU-CPU cosine `{cand_parity['min_gpu_cpu_cosine']}`, CPU speed `{cand_parity['cpu_simulations_per_second_1proc']}` sims/s (1 proc)."
        )

    lines += [
        "",
        "## 1. Closeness & Coverage (Paired Candidate minus Published Baseline, 95% Cluster Bootstrap CI)",
        "",
        "| Group & setting | Stratum | n | Term cosine (`<=prec-1.5`) | Full cosine (`<=prec+0.05`) | Fwd cov (term) | Rev cov (term) |",
        "|---|---|---:|---|---|---|---|",
    ]
    for key, strata in sorted(paired["closeness_and_coverage"].items()):
        for sname in ("all", "tan_lt_0.50", "tan_lt_0.40", "cho_only", "glycoside"):
            s = strata.get(sname)
            if not s or s["n"] == 0:
                continue
            lines.append(
                f"| `{key}` | `{sname}` | {s['n']} | {_fmt_paired(s['cos_term'])} | {_fmt_paired(s['cos_full'])} | "
                f"{_fmt_paired(s['cov_fwd_term'])} | {_fmt_paired(s['cov_rev_term'])} |"
            )

    lines += [
        "",
        "## 2. Separation (Paired Candidate minus Published Baseline, Hard Top-50 / Random 50 / Shortlist)",
        "",
        "| Group & setting & rival set | Stratum | n | Win rate (term) | MRR@25 (term) | Win rate (full) | MRR@25 (full) |",
        "|---|---|---:|---|---|---|---|",
    ]
    for key, strata in sorted(paired["separation"].items()):
        for sname in ("all", "tan_lt_0.50", "tan_lt_0.40", "cho_only", "glycoside"):
            s = strata.get(sname)
            if not s or s["n"] == 0:
                continue
            lines.append(
                f"| `{key}` | `{sname}` | {s['n']} | {_fmt_paired(s['win_rate_term'])} | {_fmt_paired(s['mrr25_term'])} | "
                f"{_fmt_paired(s['win_rate_full'])} | {_fmt_paired(s['mrr25_full'])} |"
            )

    if paired["proxy_non_mh"]:
        lines += [
            "",
            "## 3. Non-`[M+H]+` Proxy Diagnostic (Paired Candidate minus Baseline)",
            "",
            "| Group & rival set | n | Answer proxy cos | Win rate | MRR@25 |",
            "|---|---:|---|---|---|",
        ]
        for key, s in sorted(paired["proxy_non_mh"].items()):
            lines.append(
                f"| `{key}` | {s['n']} | {_fmt_paired(s['ans_cos_proxy'])} | {_fmt_paired(s['win_rate_proxy'])} | {_fmt_paired(s['mrr25_proxy'])} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gate", default=str(C.GATE_DIR))
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", default=None)
    ap.add_argument("--candidate-name", default="Stage 1 Candidate")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--table-record", default=None)
    ap.add_argument("--profile-json", default=None)
    args = ap.parse_args()

    gate_dir = Path(args.gate)
    base_dir = Path(args.baseline)
    mols_df = pd.read_parquet(gate_dir / "molecules.parquet")

    # Save per-held-out-spectrum explained intensity handoff file (Section 2 requirement)
    target_dir = Path(args.candidate) if args.candidate else base_dir
    spec_df = pd.read_parquet(target_dir / "scores_spectra.parquet")
    handoff_cols = [
        c for c in (
            "gate_mol_id", "group", "spectrum_id", "eval_setting", "instrument_used",
            "cos_term", "cos_full", "cov_fwd_term", "cov_rev_term", "cov_fwd_full", "cov_rev_full",
            "cov_prop_base_term", "cov_prop_water_term", "prec_intensity_share",
        )
        if c in spec_df.columns
    ]
    pq.write_table(
        pa.Table.from_pandas(spec_df[handoff_cols], preserve_index=False),
        target_dir / "explained_intensity_per_spectrum.parquet",
        compression="zstd",
    )

    if args.candidate is None:
        summary = evaluate_single(mols_df, base_dir)
        table_rec = json.loads(Path(args.table_record).read_text()) if args.table_record and Path(args.table_record).exists() else None
        gate_rec = json.loads((gate_dir / "record.json").read_text()) if (gate_dir / "record.json").exists() else None
        sim_rec = json.loads((base_dir / "sim_record.json").read_text()) if (base_dir / "sim_record.json").exists() else None
        parity_rec = json.loads((base_dir / "parity_cpu.json").read_text()) if (base_dir / "parity_cpu.json").exists() else None
        prof_rec = json.loads(Path(args.profile_json).read_text()) if args.profile_json and Path(args.profile_json).exists() else None
        md = render_stage0_markdown(summary, table_rec, gate_rec, sim_rec, parity_rec, prof_rec)
        C.write_json(summary, Path(args.out_json))
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md)
        C.log(f"Wrote Stage 0 report -> {args.out_md}")
    else:
        cand_dir = Path(args.candidate)
        paired = evaluate_paired(mols_df, base_dir, cand_dir)
        cand_sim_rec = json.loads((cand_dir / "sim_record.json").read_text()) if (cand_dir / "sim_record.json").exists() else None
        cand_parity = json.loads((cand_dir / "parity_cpu.json").read_text()) if (cand_dir / "parity_cpu.json").exists() else None
        md = render_stage1_markdown(args.candidate_name, paired, cand_sim_rec, cand_parity)
        C.write_json(paired, Path(args.out_json))
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md)
        C.log(f"Wrote Stage 1 gate report -> {args.out_md}")


if __name__ == "__main__":
    main()
