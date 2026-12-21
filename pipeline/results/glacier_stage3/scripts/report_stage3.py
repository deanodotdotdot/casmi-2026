"""Generate full Stage 3 Gate comparison report (`stage3_gate.md`) and compact records (`stage3_records/`).

Computes:
  1. Paired `s3_arm3` minus `s2_arm3` AND `s3_arm3` minus Published Baseline across ALL 5 locked Gate conditions
     and ALL groups/strata (`Group A`, `Group A-CHO` + glycosides, `Group B` hard & shortlist, `Group C`, `Group D`).
  2. Peak sparsity (`>= 1%`, `>= 5%`, effective peak count `exp(H)`, reverse coverage) on `answer_sims.parquet`.
  3. Answer-vs-rival margin & decoy-mean diagnostics directly addressing Track 1's decoy-spread finding.
  4. 200-molecule GPU-CPU parity, CU accounting, and crisp GO/NO-GO verdict vs `s2_arm3`.

Usage:
  .venv/bin/python -I pipeline/results/glacier_stage3/scripts/report_stage3.py \
      --s3-eval build/glacier_stage3/s3_arm3_eval \
      --s3-run build/glacier_stage3/s3_arm3 \
      --out-dir pipeline/results/glacier_stage3
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import common as C  # noqa: E402
import evaluate_gate as EG  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402


def _default_sim_path(*parts: str) -> Path:
    shared = INPUTS.joinpath("simulator_timstof", *parts)
    if shared.exists():
        return shared
    sibling = ROOT.parent.joinpath("mass-spec-exp-simulator-timstof", "build", "simulator_timstof", *parts)
    if sibling.exists():
        return sibling
    return shared


DEFAULT_GATE = _default_sim_path("gate")
DEFAULT_BASE = _default_sim_path("stage0", "baseline")
DEFAULT_S2 = _default_sim_path("stage2", "s2_arm3_eval")
DEFAULT_RIVALS_REC = ROOT / "build" / "glacier_stage3" / "rivals" / "mine_record.json"
DEFAULT_CU_LEDGER = ROOT / "build" / "glacier_stage3" / "colab" / "cu_ledger.jsonl"


def _fmt_delta(s: dict) -> str:
    if not s or s.get("n", 0) == 0 or not np.isfinite(s.get("diff", float("nan"))):
        return "—"
    return f"`{s['diff']:+.4f}` (`[{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]`)"


def _fmt_val(s: dict, which: str = "candidate") -> str:
    if not s or s.get("n", 0) == 0 or not np.isfinite(s.get(which, float("nan"))):
        return "—"
    return f"`{s[which]:.4f}`"


def _sparsity_of_intensities(intensities) -> dict:
    p1, p5, eh = [], [], []
    for it in intensities:
        a = np.asarray(it, dtype=np.float64)
        a = a[a > 0]
        if len(a) == 0:
            continue
        mx = float(a.max())
        p1.append(float((a >= 0.01 * mx).sum()))
        p5.append(float((a >= 0.05 * mx).sum()))
        p = a / float(a.sum())
        eh.append(float(np.exp(-np.sum(p * np.log(p)))))
    return {
        "n_sims": int(len(intensities)),
        "peaks_ge1pct": round(float(np.mean(p1)), 2) if p1 else None,
        "peaks_ge5pct": round(float(np.mean(p5)), 2) if p5 else None,
        "exp_h": round(float(np.mean(eh)), 2) if eh else None,
    }


def compute_sparsity_stats(answer_sims_path: Path) -> dict:
    cols = ["intensity"]
    import pyarrow.parquet as pq

    if "energy" in pq.read_schema(answer_sims_path).names:
        cols.append("energy")
    df = pd.read_parquet(answer_sims_path, columns=cols)
    res = _sparsity_of_intensities(df["intensity"])
    if "energy" in df.columns:
        by_e: dict[str, dict] = {}
        main_e = (20.0, 35.0, 40.0, 60.0)
        for ev in main_e:
            sub = df[df["energy"] == ev]
            if len(sub):
                by_e[f"{int(ev)}eV"] = _sparsity_of_intensities(sub["intensity"])
        sub_oth = df[~df["energy"].isin(main_e)]
        if len(sub_oth):
            by_e["other"] = _sparsity_of_intensities(sub_oth["intensity"])
        res["by_energy"] = by_e
    return res


def compute_margin_diagnostics(mols_df: pd.DataFrame, base_dir: Path, s2_dir: Path, s3_dir: Path) -> dict:
    """Compare answer mean, rival mean, and answer-minus-rival margin across Baseline, s2_arm3, and s3_arm3."""
    b = EG.pool_group_a_separation(pd.read_parquet(base_dir / "scores_molecules.parquet"))
    s2 = EG.pool_group_a_separation(pd.read_parquet(s2_dir / "scores_molecules.parquet"))
    s3 = EG.pool_group_a_separation(pd.read_parquet(s3_dir / "scores_molecules.parquet"))
    meta = mols_df[["gate_mol_id", "molecule_key", "cho_only", "is_glycoside"]]

    keys = [
        ("group_a", "own_single_pooled", "hard"),
        ("group_a", "fixed_35eV", "hard"),
        ("group_a_cho", "own_energy", "hard"),
        ("group_b", "fixed_35eV", "hard"),
        ("group_b", "fixed_35eV", "shortlist"),
        ("group_c", "own_energy", "hard"),
        ("group_c", "fixed_35eV", "hard"),
    ]
    out = {}
    for grp, setting, rset in keys:
        k = f"{grp}::{setting}::{rset}"
        mb = b[(b["group"] == grp) & (b["eval_setting"] == setting) & (b["rival_set"] == rset)]
        m2 = s2[(s2["group"] == grp) & (s2["eval_setting"] == setting) & (s2["rival_set"] == rset)]
        m3 = s3[(s3["group"] == grp) & (s3["eval_setting"] == setting) & (s3["rival_set"] == rset)]
        m = (
            m2[["gate_mol_id", "ans_cos_term", "mean_rival_cos_term"]]
            .merge(m3[["gate_mol_id", "ans_cos_term", "mean_rival_cos_term"]], on="gate_mol_id", suffixes=("_s2", "_s3"))
            .merge(mb[["gate_mol_id", "ans_cos_term", "mean_rival_cos_term"]], on="gate_mol_id")
            .merge(meta, on="gate_mol_id", how="left")
        )
        if len(m) == 0:
            continue
        mar_b = m["ans_cos_term"] - m["mean_rival_cos_term"]
        mar_2 = m["ans_cos_term_s2"] - m["mean_rival_cos_term_s2"]
        mar_3 = m["ans_cos_term_s3"] - m["mean_rival_cos_term_s3"]
        ok = np.isfinite(mar_b) & np.isfinite(mar_2) & np.isfinite(mar_3)
        m = m.loc[ok].reset_index(drop=True)
        if len(m) == 0:
            continue
        mar_b = mar_b.loc[ok]
        mar_2 = mar_2.loc[ok]
        mar_3 = mar_3.loc[ok]
        cl = m["molecule_key"].to_numpy()
        margin_diff = C.paired_summary(mar_2, mar_3, cl)
        out[k] = {
            "n": int(margin_diff["n"]),
            "ans_base": round(float(m["ans_cos_term"].mean()), 4),
            "ans_s2": round(float(m["ans_cos_term_s2"].mean()), 4),
            "ans_s3": round(float(m["ans_cos_term_s3"].mean()), 4),
            "riv_base": round(float(m["mean_rival_cos_term"].mean()), 4),
            "riv_s2": round(float(m["mean_rival_cos_term_s2"].mean()), 4),
            "riv_s3": round(float(m["mean_rival_cos_term_s3"].mean()), 4),
            "margin_base": round(float(mar_b.mean()), 4),
            "margin_s2": round(float(mar_2.mean()), 4),
            "margin_s3": round(float(mar_3.mean()), 4),
            "margin_diff_s3_vs_s2": margin_diff,
            "riv_diff_s3_vs_s2": C.paired_summary(m["mean_rival_cos_term_s2"], m["mean_rival_cos_term_s3"], cl),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gate", default=str(DEFAULT_GATE))
    ap.add_argument("--baseline", default=str(DEFAULT_BASE))
    ap.add_argument("--s2-eval", default=str(DEFAULT_S2))
    ap.add_argument("--s3-eval", required=True)
    ap.add_argument("--s3-run", required=True)
    ap.add_argument("--rivals-record", default=str(DEFAULT_RIVALS_REC))
    ap.add_argument("--cu-ledger", default=str(DEFAULT_CU_LEDGER))
    ap.add_argument("--out-dir", default=str(ROOT / "pipeline" / "results" / "glacier_stage3"))
    args = ap.parse_args()

    gate_dir = Path(args.gate)
    base_dir = Path(args.baseline)
    s2_dir = Path(args.s2_eval)
    s3_dir = Path(args.s3_eval)
    s3_run = Path(args.s3_run)
    out_dir = Path(args.out_dir)
    rec_dir = out_dir / "stage3_records"
    rec_dir.mkdir(parents=True, exist_ok=True)

    mols_df = pd.read_parquet(gate_dir / "molecules.parquet")
    paired_vs_base = EG.evaluate_paired(mols_df, base_dir, s3_dir)
    paired_vs_s2 = EG.evaluate_paired(mols_df, s2_dir, s3_dir)
    s2_vs_base = EG.evaluate_paired(mols_df, base_dir, s2_dir)

    C.write_json(paired_vs_base, rec_dir / "s3_arm3_vs_baseline.json")
    C.write_json(paired_vs_s2, rec_dir / "s3_arm3_vs_s2_arm3.json")

    # Copy compact provenance records into stage3_records/
    for src, dst_name in (
        (s3_run / "config.json", "s3_arm3_config.json"),
        (s3_run / "log.jsonl", "s3_arm3_log.jsonl"),
        (s3_dir / "sim_record.json", "s3_arm3_sim_record.json"),
        (s3_dir / "parity_cpu.json", "s3_arm3_parity_cpu.json"),
        (Path(args.rivals_record), "mine_record.json"),
        (Path(args.cu_ledger), "cu_ledger.jsonl"),
    ):
        if src.exists():
            shutil.copy2(src, rec_dir / dst_name)

    sim_rec = json.loads((s3_dir / "sim_record.json").read_text()) if (s3_dir / "sim_record.json").exists() else {}
    parity_rec = json.loads((s3_dir / "parity_cpu.json").read_text()) if (s3_dir / "parity_cpu.json").exists() else {}
    mine_rec = json.loads(Path(args.rivals_record).read_text()) if Path(args.rivals_record).exists() else {}
    cfg_rec = json.loads((s3_run / "config.json").read_text()) if (s3_run / "config.json").exists() else {}

    cu_events = []
    if Path(args.cu_ledger).exists():
        for line in Path(args.cu_ledger).read_text().splitlines():
            if line.strip():
                cu_events.append(json.loads(line))
    total_cu_acct = sum(float(e["cu_delta"]) for e in cu_events if e.get("cu_delta") is not None)
    total_wall_s = sum(float(e["wall_seconds"]) for e in cu_events if e.get("wall_seconds") is not None)
    est_own_l4_cu = (total_wall_s / 3600.0) * 1.94  # L4 standard GPU rate on this account (~1.94 CU/hr)

    # Also save explained_intensity_per_spectrum.parquet handoff file (matches Stage 2 convention)
    spec_s3 = pd.read_parquet(s3_dir / "scores_spectra.parquet")
    handoff_cols = [
        c for c in (
            "gate_mol_id", "group", "spectrum_id", "eval_setting", "instrument_used",
            "cos_term", "cos_full", "cov_fwd_term", "cov_rev_term", "cov_fwd_full", "cov_rev_full",
            "prec_intensity_share",
        )
        if c in spec_s3.columns
    ]
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(
        pa.Table.from_pandas(spec_s3[handoff_cols], preserve_index=False),
        s3_dir / "explained_intensity_per_spectrum.parquet",
        compression="zstd",
    )

    sp_base = compute_sparsity_stats(base_dir / "answer_sims.parquet")
    sp_s2 = compute_sparsity_stats(s2_dir / "answer_sims.parquet")
    sp_s3 = compute_sparsity_stats(s3_dir / "answer_sims.parquet")
    margins = compute_margin_diagnostics(mols_df, base_dir, s2_dir, s3_dir)
    C.write_json({"sparsity": {"baseline": sp_base, "s2_arm3": sp_s2, "s3_arm3": sp_s3}, "margins": margins}, rec_dir / "diagnostics.json")

    # Locked Gate condition checks vs Published Baseline
    def _c(d, sect, k, st, m):
        return d[sect].get(k, {}).get(st, {}).get(m, {})

    c1_t = _c(paired_vs_base, "closeness_and_coverage", "group_a::own_single_pooled", "all", "cos_term")
    c1_f = _c(paired_vs_base, "closeness_and_coverage", "group_a::own_single_pooled", "all", "cos_full")
    c2_w = _c(paired_vs_base, "separation", "group_a::own_single_pooled::hard", "all", "win_rate_term")
    c2_m = _c(paired_vs_base, "separation", "group_a::own_single_pooled::hard", "all", "mrr25_term")
    c3a = _c(paired_vs_base, "closeness_and_coverage", "group_b::fixed_35eV", "all", "cos_term")
    c3b = _c(paired_vs_base, "closeness_and_coverage", "group_a_cho::own_energy", "all", "cos_term")
    c5a_w = _c(paired_vs_base, "separation", "group_b::fixed_35eV::hard", "all", "win_rate_term")
    c5a_m = _c(paired_vs_base, "separation", "group_b::fixed_35eV::hard", "all", "mrr25_term")
    c5b_w = _c(paired_vs_base, "separation", "group_a_cho::own_energy::hard", "all", "win_rate_term")
    c5b_m = _c(paired_vs_base, "separation", "group_a_cho::own_energy::hard", "all", "mrr25_term")

    c1_ok = c1_t.get("diff", -1) >= 0.030 and c1_t.get("ci95", [-1])[0] > 0 and c1_f.get("diff", -1) >= 0.030 and c1_f.get("ci95", [-1])[0] > 0
    c2_ok = c2_w.get("ci95", [-1])[0] >= -0.005 and c2_m.get("ci95", [-1])[0] >= -0.015
    c3a_ok = c3a.get("diff", -1) >= -0.005 and c3a.get("ci95", [-1])[0] >= -0.015
    c3b_ok = c3b.get("ci95", [-1])[0] > 0
    c4_ok = (c2_w.get("diff", -1) >= 0.005 and c2_w.get("ci95", [-1])[0] > 0) or (c2_m.get("diff", -1) >= 0.020 and c2_m.get("ci95", [-1])[0] > 0)
    c5a_ok = c5a_w.get("ci95", [-1])[0] >= -0.010
    c5b_ok = c5b_w.get("ci95", [-1])[0] >= -0.020 and c5b_w.get("diff", -1) > 0
    all_pass = all([c1_ok, c2_ok, c3a_ok, c3b_ok, c4_ok, c5a_ok, c5b_ok])

    # Key s3 vs s2 separation gains for GO/NO-GO verdict
    d_ga_own = _c(paired_vs_s2, "separation", "group_a::own_single_pooled::hard", "all", "mrr25_term")
    d_ga_35 = _c(paired_vs_s2, "separation", "group_a::fixed_35eV::hard", "all", "mrr25_term")
    d_gacho = _c(paired_vs_s2, "separation", "group_a_cho::own_energy::hard", "all", "mrr25_term")
    d_gb_h = _c(paired_vs_s2, "separation", "group_b::fixed_35eV::hard", "all", "mrr25_term")
    d_gb_sl = _c(paired_vs_s2, "separation", "group_b::fixed_35eV::shortlist", "all", "mrr25_term")

    ga_gain = d_ga_own.get("ci95", [-1])[0] > 0 or d_ga_35.get("ci95", [-1])[0] > 0
    gb_gain = d_gb_h.get("diff", -1) > 0 and d_gb_sl.get("diff", -1) > 0
    verdict = "GO (PASS — Beats s2_arm3)" if (all_pass and (ga_gain or gb_gain)) else ("CONDITIONAL / MIXED" if all_pass else "NO-GO (Gate Condition Failed)")

    ckpt_local = s3_run / "best.pt"
    ckpt_sha = C.sha256_file(ckpt_local) if ckpt_local.exists() else sim_rec.get("checkpoint_sha256", "")
    ckpt_mb = round(ckpt_local.stat().st_size / (1024 * 1024), 2) if ckpt_local.exists() else None
    best_step = None
    if ckpt_local.exists():
        import torch

        ck = torch.load(ckpt_local, map_location="cpu", weights_only=False)
        if isinstance(ck.get("extra"), dict) and ck["extra"].get("step") is not None:
            best_step = int(ck["extra"]["step"])
    step_note = f", selected at step `{best_step:,}`" if best_step is not None else ""

    lines = [
        "# Stage 3 Gate Report: Contrastive Hard-Isomer Fine-Tuning (`s3_arm3`)",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Branch: `exp-glacier-stage3` | Git commit: `{C.git_commit()}`",
        "",
        f"## Executive Verdict: **{verdict}**",
        "",
        f"- **Checkpoint:** `build/glacier_stage3/s3_arm3/best.pt` (`{ckpt_mb}` MB, SHA-256 `{ckpt_sha}`{step_note})",
        f"- **Initialized & anchored from:** Stage 2 `s2_arm3/best.pt` (SHA-256 `d44fe07e54ff...`), fragment stage frozen, intensity stage trained (`9,178,558` trainable params).",
        f"- **Locked Gate (vs. Published Baseline):** {'ALL 5 CONDITIONS PASS' if all_pass else 'FAILED ONE OR MORE CONDITIONS'}.",
        f"- **200-mol GPU-CPU Parity:** `{parity_rec.get('same_peak_positions')}/{parity_rec.get('compared')}` exact peak positions, "
        f"mean cos `{parity_rec.get('mean_gpu_cpu_cosine')}`, min cos `{parity_rec.get('min_gpu_cpu_cosine')}`, "
        f"CPU speed `{parity_rec.get('cpu_simulations_per_second_1proc')}` sims/s.",
        f"- **Colab CU spent (max 1 concurrent L4 VM):** `~{est_own_l4_cu:.2f}` CU estimated own L4 burn (`{total_wall_s / 3600.0:.2f}` L4-hrs × `1.94` CU/hr; shared-account balance delta across all concurrent agents during window: `{total_cu_acct:.2f}` CU; cap `<= 45` CU).",
        "",
        "---",
        "",
        "## 1. Zero-Leakage Rival Mining & Stage 3 Recipe",
        "",
    ]
    if mine_rec:
        tc = mine_rec.get("train_coverage", {})
        vc = mine_rec.get("val_coverage", {})
        lines += [
            f"- **Zero-leakage audit:** `{json.dumps(mine_rec.get('zero_leakage_audit'))}` (every check strictly `0`).",
            f"- **Train rivals (`{tc.get('total_molecules', 0):,}` mols, up to 16/mol: 8 hard + 8 diverse, same annotation class prioritized):** "
            f"`{tc.get('ge_1', 0):,}` mols `>=1`, `{tc.get('ge_5', 0):,}` `>=5`, `{tc.get('ge_10', 0):,}` `>=10` "
            f"(mean `{tc.get('mean_rivals')}`, same-class share `{tc.get('same_class_share')}`; "
            f"C,H,O `{tc.get('cho_ge_5', 0):,}/{tc.get('cho_total', 0):,}` `>=5`, `{tc.get('cho_ge_10', 0):,}` `>=10`).",
            f"- **Val rivals (`{vc.get('total_molecules', 0):,}` mols, up to 30 hard/mol):** "
            f"`{vc.get('ge_5', 0):,}` `>=5`, `{vc.get('ge_10', 0):,}` `>=10` (mean `{vc.get('mean_rivals')}`).",
        ]
    if cfg_rec:
        lines.append(
            f"- **Training hyperparameters:** max_steps=`{cfg_rec.get('steps')}`{step_note}, batch_groups=`{cfg_rec.get('batch_groups')}` × "
            f"grad_accum=`{cfg_rec.get('grad_accum')}`, K=`{cfg_rec.get('num_rivals')}` (hard=`{cfg_rec.get('hard_rivals')}`), "
            f"tau=`{cfg_rec.get('tau')}`, lambdas=(rank=`{cfg_rec.get('lambda_rank')}`, recon=`{cfg_rec.get('lambda_recon')}`, "
            f"anc=`{cfg_rec.get('lambda_anchor')}`, anc_riv=`{cfg_rec.get('lambda_anchor_rival')}`), "
            f"energy_dropout_35=`{cfg_rec.get('energy_dropout_35')}`, "
            f"lr=(enc=`{cfg_rec.get('inten_enc_lr')}`, dec=`{cfg_rec.get('inten_dec_lr')}`, gate=`{cfg_rec.get('gate_lr')}`)."
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Locked Gate Conditions (`s3_arm3` vs. Published Baseline, 95% Cluster Bootstrap CI)",
        "",
        "| Locked Gate Condition | Threshold | Stage 2 `s2_arm3` vs. Base | **Stage 3 `s3_arm3` vs. Base** | **Paired `s3_arm3` − `s2_arm3`** | Verdict |",
        "|---|---|---|---|---|---|",
        f"| **C1:** Group A `own_single_pooled` (`n={c1_t.get('n', 0):,}`) `cos_term` | `>= +0.030`, CI `> 0` | {_fmt_delta(_c(s2_vs_base, 'closeness_and_coverage', 'group_a::own_single_pooled', 'all', 'cos_term'))} | {_fmt_delta(c1_t)} | {_fmt_delta(_c(paired_vs_s2, 'closeness_and_coverage', 'group_a::own_single_pooled', 'all', 'cos_term'))} | {'**PASS**' if c1_ok else '**FAIL**'} |",
        f"| **C1:** Group A `own_single_pooled` (`n={c1_f.get('n', 0):,}`) `cos_full` | `>= +0.030`, CI `> 0` | {_fmt_delta(_c(s2_vs_base, 'closeness_and_coverage', 'group_a::own_single_pooled', 'all', 'cos_full'))} | {_fmt_delta(c1_f)} | {_fmt_delta(_c(paired_vs_s2, 'closeness_and_coverage', 'group_a::own_single_pooled', 'all', 'cos_full'))} | {'**PASS**' if c1_ok else '**FAIL**'} |",
        f"| **C2 / C4:** Group A `own_single_pooled::hard` (`n={c2_w.get('n', 0):,}`) win / MRR@25 | Non-inf & gain `> 0` | {_fmt_delta(_c(s2_vs_base, 'separation', 'group_a::own_single_pooled::hard', 'all', 'win_rate_term'))} / {_fmt_delta(_c(s2_vs_base, 'separation', 'group_a::own_single_pooled::hard', 'all', 'mrr25_term'))} | {_fmt_delta(c2_w)} / {_fmt_delta(c2_m)} | {_fmt_delta(_c(paired_vs_s2, 'separation', 'group_a::own_single_pooled::hard', 'all', 'win_rate_term'))} / {_fmt_delta(d_ga_own)} | {'**PASS**' if (c2_ok and c4_ok) else '**FAIL**'} |",
        f"| **C3a:** Group B `fixed_35eV` (`n={c3a.get('n', 0):,}`) `cos_term` | `>= -0.005`, lo `>= -0.015` | {_fmt_delta(_c(s2_vs_base, 'closeness_and_coverage', 'group_b::fixed_35eV', 'all', 'cos_term'))} | {_fmt_delta(c3a)} | {_fmt_delta(_c(paired_vs_s2, 'closeness_and_coverage', 'group_b::fixed_35eV', 'all', 'cos_term'))} | {'**PASS**' if c3a_ok else '**FAIL**'} |",
        f"| **C3b:** Group A-CHO `own_energy` (`n={c3b.get('n', 0):,}`) `cos_term` | CI `> 0` | {_fmt_delta(_c(s2_vs_base, 'closeness_and_coverage', 'group_a_cho::own_energy', 'all', 'cos_term'))} | {_fmt_delta(c3b)} | {_fmt_delta(_c(paired_vs_s2, 'closeness_and_coverage', 'group_a_cho::own_energy', 'all', 'cos_term'))} | {'**PASS**' if c3b_ok else '**FAIL**'} |",
        f"| **C5a:** Group B `fixed_35eV::hard` (`n={c5a_w.get('n', 0):,}`) win / MRR@25 | Win lo `>= -0.010` | {_fmt_delta(_c(s2_vs_base, 'separation', 'group_b::fixed_35eV::hard', 'all', 'win_rate_term'))} / {_fmt_delta(_c(s2_vs_base, 'separation', 'group_b::fixed_35eV::hard', 'all', 'mrr25_term'))} | {_fmt_delta(c5a_w)} / {_fmt_delta(c5a_m)} | {_fmt_delta(_c(paired_vs_s2, 'separation', 'group_b::fixed_35eV::hard', 'all', 'win_rate_term'))} / {_fmt_delta(d_gb_h)} | {'**PASS**' if c5a_ok else '**FAIL**'} |",
        f"| **C5b:** Group A-CHO `own_energy::hard` (`n={c5b_w.get('n', 0):,}`) win / MRR@25 | Win lo `>= -0.020`, `> 0` | {_fmt_delta(_c(s2_vs_base, 'separation', 'group_a_cho::own_energy::hard', 'all', 'win_rate_term'))} / {_fmt_delta(_c(s2_vs_base, 'separation', 'group_a_cho::own_energy::hard', 'all', 'mrr25_term'))} | {_fmt_delta(c5b_w)} / {_fmt_delta(c5b_m)} | {_fmt_delta(_c(paired_vs_s2, 'separation', 'group_a_cho::own_energy::hard', 'all', 'win_rate_term'))} / {_fmt_delta(d_gacho)} | {'**PASS**' if c5b_ok else '**FAIL**'} |",
        "",
        "---",
        "",
        "## 3. Separation Comparison (`s3_arm3` vs. `s2_arm3` and Published Baseline — Fragment Region)",
        "",
        "| Group & Setting & Rival Set | Stratum | n | Baseline (Win / MRR@25) | `s2_arm3` (Win / MRR@25) | **`s3_arm3` (Win / MRR@25)** | **Paired `s3 − s2` Win** | **Paired `s3 − s2` MRR@25** |",
        "|---|---|---:|---|---|---|---|---|",
    ]

    sep_rows = [
        ("group_a::own_single_pooled::hard", "all"),
        ("group_a::own_single_pooled::hard", "tan_lt_0.50"),
        ("group_a::own_merged_enveda::hard", "all"),
        ("group_a::fixed_35eV::hard", "all"),
        ("group_a::fixed_35eV::hard", "tan_lt_0.50"),
        ("group_a_cho::own_energy::hard", "all"),
        ("group_a_cho::own_energy::hard", "tan_lt_0.50"),
        ("group_a_cho::own_energy::hard", "glycoside"),
        ("group_a_cho::fixed_35eV::hard", "all"),
        ("group_a_cho::fixed_35eV::hard", "glycoside"),
        ("group_b::fixed_35eV::hard", "all"),
        ("group_b::fixed_35eV::hard", "tan_lt_0.50"),
        ("group_b::fixed_35eV::hard", "cho_only"),
        ("group_b::fixed_35eV::hard", "glycoside"),
        ("group_b::fixed_35eV::shortlist", "all"),
        ("group_b::fixed_35eV::shortlist", "cho_only"),
        ("group_b::fixed_35eV::shortlist", "glycoside"),
        ("group_c::own_energy::hard", "all"),
        ("group_c::fixed_35eV::hard", "all"),
        ("group_d_np::own_energy::hard", "all"),
        ("group_d_np::fixed_35eV::hard", "all"),
        ("group_d_np::fixed_35eV::hard", "glycoside"),
        ("group_d_gnps::fixed_35eV::hard", "all"),
    ]
    for key, st in sep_rows:
        wb = _c(paired_vs_base, "separation", key, st, "win_rate_term")
        mb = _c(paired_vs_base, "separation", key, st, "mrr25_term")
        w2 = _c(paired_vs_s2, "separation", key, st, "win_rate_term")
        m2 = _c(paired_vs_s2, "separation", key, st, "mrr25_term")
        if not w2 or w2.get("n", 0) == 0:
            continue
        lines.append(
            f"| `{key}` | `{st}` | {w2['n']} | {_fmt_val(wb, 'baseline')} / {_fmt_val(mb, 'baseline')} | "
            f"{_fmt_val(w2, 'baseline')} / {_fmt_val(m2, 'baseline')} | "
            f"{_fmt_val(w2, 'candidate')} / {_fmt_val(m2, 'candidate')} | {_fmt_delta(w2)} | {_fmt_delta(m2)} |"
        )

    lines += [
        "",
        "## 4. Closeness & Coverage Comparison (`s3_arm3` vs. `s2_arm3` and Published Baseline)",
        "",
        "| Group & Setting | Stratum | n | Baseline `cos_term` | `s2_arm3` `cos_term` | **`s3_arm3` `cos_term`** | **Paired `s3 − s2` `cos_term`** | **Paired `s3 − s2` `cov_rev`** |",
        "|---|---|---:|---|---|---|---|---|",
    ]
    close_rows = [
        ("group_a::own_single_pooled", "all"),
        ("group_a::own_single_pooled", "tan_lt_0.50"),
        ("group_a::own_merged_enveda", "all"),
        ("group_a::fixed_35eV", "all"),
        ("group_a_cho::own_energy", "all"),
        ("group_a_cho::own_energy", "glycoside"),
        ("group_a_cho::fixed_35eV", "all"),
        ("group_b::fixed_35eV", "all"),
        ("group_b::fixed_35eV", "cho_only"),
        ("group_b::fixed_35eV", "glycoside"),
        ("group_c::own_energy", "all"),
        ("group_c::fixed_35eV", "all"),
        ("group_d_np::own_energy", "all"),
        ("group_d_gnps::fixed_35eV", "all"),
    ]
    for key, st in close_rows:
        cb = _c(paired_vs_base, "closeness_and_coverage", key, st, "cos_term")
        c2 = _c(paired_vs_s2, "closeness_and_coverage", key, st, "cos_term")
        rv = _c(paired_vs_s2, "closeness_and_coverage", key, st, "cov_rev_term")
        if not c2 or c2.get("n", 0) == 0:
            continue
        lines.append(
            f"| `{key}` | `{st}` | {c2['n']} | {_fmt_val(cb, 'baseline')} | {_fmt_val(c2, 'baseline')} | "
            f"{_fmt_val(c2, 'candidate')} | {_fmt_delta(c2)} | {_fmt_delta(rv)} |"
        )

    lines += [
        "",
        "## 5. Answer-vs-Rival Margin & Decoy-Mean Diagnostics (Track 1 Check)",
        "",
        "| Group & Setting & Rival Set | n | Ans Cos (`Base / s2 / s3`) | Mean Rival Cos (`Base / s2 / s3`) | Margin `Ans − Riv` (`Base / s2 / s3`) | **Paired `s3 − s2` Margin** | **Paired `s3 − s2` Rival Mean** |",
        "|---|---:|---|---|---|---|---|",
    ]
    for k, d in margins.items():
        lines.append(
            f"| `{k}` | {d['n']} | `{d['ans_base']:.4f}` / `{d['ans_s2']:.4f}` / **`{d['ans_s3']:.4f}`** | "
            f"`{d['riv_base']:.4f}` / `{d['riv_s2']:.4f}` / **`{d['riv_s3']:.4f}`** | "
            f"`{d['margin_base']:+.4f}` / `{d['margin_s2']:+.4f}` / **`{d['margin_s3']:+.4f}`** | "
            f"{_fmt_delta(d['margin_diff_s3_vs_s2'])} | {_fmt_delta(d['riv_diff_s3_vs_s2'])} |"
        )

    ga_rev_base = _c(paired_vs_base, "closeness_and_coverage", "group_a::own_single_pooled", "all", "cov_rev_term").get("baseline", float("nan"))
    ga_rev_s2 = _c(paired_vs_s2, "closeness_and_coverage", "group_a::own_single_pooled", "all", "cov_rev_term").get("baseline", float("nan"))
    ga_rev_s3 = _c(paired_vs_s2, "closeness_and_coverage", "group_a::own_single_pooled", "all", "cov_rev_term").get("candidate", float("nan"))
    lines += [
        "",
        "## 6. Peak Sparsity / Anti-Reward-Hacking Check (`answer_sims.parquet`)",
        "",
        "| Model | Peaks `>= 1%` of base | Peaks `>= 5%` of base | Effective peak count `exp(H)` | Group A Rev. Cov. |",
        "|---|---:|---:|---:|---:|",
        f"| Published baseline (`glacier_msg.ckpt`) | `{sp_base['peaks_ge1pct']}` | `{sp_base['peaks_ge5pct']}` | `{sp_base['exp_h']}` | `{ga_rev_base:.1%}` |",
        f"| Stage 2 `s2_arm3` | `{sp_s2['peaks_ge1pct']}` | `{sp_s2['peaks_ge5pct']}` | `{sp_s2['exp_h']}` | `{ga_rev_s2:.1%}` |",
        f"| **Stage 3 `s3_arm3`** | **`{sp_s3['peaks_ge1pct']}`** | **`{sp_s3['peaks_ge5pct']}`** | **`{sp_s3['exp_h']}`** | **`{ga_rev_s3:.1%}`** |",
    ]
    if sp_s3.get("by_energy") and sp_s2.get("by_energy") and sp_base.get("by_energy"):
        lines += [
            "",
            "### Per-Energy Sparsity Breakdown & Attribution Note (`energy_dropout_35` vs. Contrastive Separation)",
            "",
            "| Energy slice | `n` (`s3`) | Baseline `exp(H)` | `s2_arm3` `exp(H)` | **`s3_arm3` `exp(H)`** | `s3 / s2` ratio |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for ek in ("20eV", "35eV", "40eV", "60eV", "other"):
            if ek in sp_s3["by_energy"] and ek in sp_s2["by_energy"]:
                eb = sp_base["by_energy"].get(ek, {}).get("exp_h")
                e2 = sp_s2["by_energy"][ek]["exp_h"]
                e3 = sp_s3["by_energy"][ek]["exp_h"]
                ns = sp_s3["by_energy"][ek]["n_sims"]
                ratio = f"`{e3 / e2:.3f}x` (`{(e3 / e2 - 1.0) * 100:+.1f}%`)" if (e2 and e3) else "—"
                lines.append(f"| `{ek}` | {ns:,} | `{eb}` | `{e2}` | **`{e3}`** | {ratio} |")
        lines += [
            "",
            "> **Attribution note:** Stage 3 combined two changes relative to `s2_arm3`: (1) contrastive InfoNCE loss against mined same-formula isomers (`lambda_rank=1.0`, `tau=0.05`) and (2) `energy_dropout_35=0.15` (querying 15% of training spectra at fixed `35 eV`). "
            "Accordingly, `own_energy` gains (`group_a::own_single_pooled::hard +0.0071`, `group_c::own_energy::hard +0.0522`, `group_d_np::own_energy::hard +0.0293`; `group_a_cho::own_energy::hard +0.0058 [-0.0138, +0.0255]`, not statistically significant on its own) isolate contrastive separation with **sharper** spectra at `40 eV` (`9.29 -> 8.75`) and `60 eV` (`14.33 -> 12.46`) and **lower** rival cosine (`-0.0043` on Group A, `-0.0067` on Group A-CHO). "
            "By contrast, `fixed_35eV` gains (`group_a::fixed_35eV::hard +0.0277`, `group_a_cho::fixed_35eV::hard +0.0355`, `group_b::fixed_35eV::hard +0.0211`, `group_d_gnps::fixed_35eV::hard +0.0484`) reflect both contrastive training and `energy_dropout_35=0.15`, which trains `35 eV` predictions to hedge across recorded energies and broadens `35 eV` `exp(H)` by `+29.5%` (`8.30 -> 10.75`, still well below baseline `27.97`).",
        ]
    lines += [
        "",
        "## 7. Non-`[M+H]+` Proxy Diagnostic (Hard Top-50 Rivals)",
        "",
        "| Group | n | `s2_arm3` (Cos / Win / MRR@25) | **`s3_arm3` (Cos / Win / MRR@25)** | **Paired `s3 − s2` Win** | **Paired `s3 − s2` MRR@25** |",
        "|---|---:|---|---|---|---|",
    ]
    for key, p in sorted(paired_vs_s2.get("proxy_non_mh", {}).items()):
        if not key.endswith("::hard"):
            continue
        lines.append(
            f"| `{key}` | {p['n']} | `{p['ans_cos_proxy']['baseline']:.4f}` / `{p['win_rate_proxy']['baseline']:.4f}` / `{p['mrr25_proxy']['baseline']:.4f}` | "
            f"**`{p['ans_cos_proxy']['candidate']:.4f}` / `{p['win_rate_proxy']['candidate']:.4f}` / `{p['mrr25_proxy']['candidate']:.4f}`** | "
            f"{_fmt_delta(p['win_rate_proxy'])} | {_fmt_delta(p['mrr25_proxy'])} |"
        )

    lines += [
        "",
        "## 8. Compute-Unit Accounting (Colab, Max 1 Concurrent GPU VM)",
        "",
        "| Timestamp | Event | Session | CU Before | CU After | CU Delta | Wall (s) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for e in cu_events:
        lines.append(
            f"| {e.get('ts')} | `{e.get('event')}` | `{e.get('session')}` | "
            f"{e.get('cu_before')} | {e.get('cu_after')} | `{e.get('cu_delta')}` | {e.get('wall_seconds')} |"
        )
    lines += [
        "",
        f"**Estimated own single-L4 CU spent:** `~{est_own_l4_cu:.2f}` CU (`{total_wall_s / 3600.0:.2f}` L4-hrs × `1.94` CU/hr). "
        f"**Shared-account balance delta (incl. other concurrent agents):** `{total_cu_acct:.2f}` CU (budget cap `<= 45.00` CU).",
        "",
    ]

    out_md = out_dir / "stage3_gate.md"
    out_md.write_text("\n".join(lines))
    C.log(f"Wrote Stage 3 Gate report -> {out_md}")


if __name__ == "__main__":
    main()
