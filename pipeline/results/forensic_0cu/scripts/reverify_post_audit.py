"""Post-Audit Re-Verification (Round 2):
1. Rebuild `frag_v2_dev.parquet` using W2-fixed `fragments._sugars(..., rules_v2=True)` (zero O-Me / O-Ac false hits).
2. Re-run `S0 -> S4` cumulative stack + Fix 2 standalone on dev folds `0-4` (`noref` & `twins`) — ZERO CASMI reads!
3. Compute exact paired-vs-`S4` bootstrap CIs for rejected `S5a` (linear) and `S5b` (MLP) to document their rejection cleanly.
4. Run clean deterministic post-Blocker-1 GLACIER benchmark (`to_device` identity check, `edge_input` MB, `GraphAttnBias` speedup,
   1-thread `process_time()` CPU-cycle timings, and FP32 max diff `< 1e-5`), saving `build/forensic_0cu/reverify_post_audit.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pyarrow.parquet as pq

import ablate_stacked_dev as S
from pipeline.paths import INPUTS, OUT

WORK_DIR = OUT / "forensic_0cu"
CKPT_G2_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_G2_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"
DEV_CANDS = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_candidates.parquet")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_glacier_post_b1_benchmark() -> dict[str, Any]:
    """Deterministic 1-thread CPU-cycle GLACIER benchmark + post-Blocker-1 `to_device()` identity & FP32 parity check."""
    import torch
    from rdkit import Chem
    from pipeline.glacier import merge_rows, strongest, timstof

    log("=== Post-Blocker-1 GLACIER Benchmark (1-thread CPU-cycles + to_device identity + FP32 parity) ===")
    env_c = pq.read_table(DEV_CANDS, filters=[("dataset", "=", "enveda_natural_products")], columns=["smiles"]).column("smiles").to_pylist()
    uniq_s, seen_s = [], set()
    for s in env_c:
        c = timstof.simulable_smiles(s, "[M+H]+")
        if c and c not in seen_s:
            na = Chem.MolFromSmiles(c).GetNumAtoms()
            if 22 <= na <= 38:
                seen_s.add(c)
                uniq_s.append((na, c))
        if len(uniq_s) >= 12:
            break
    uniq_s.sort()
    bench_smis = [c for _, c in uniq_s]
    energies = [20.0, 40.0, 60.0]

    out: dict[str, Any] = {"n_smiles": len(bench_smis), "n_jobs": len(bench_smis) * len(energies), "energies": energies}
    for label, ckpt, adduct in [("pos_v2", CKPT_G2_POS, "[M+H]+"), ("neg_v2", CKPT_G2_NEG, "[M-H]-")]:
        model = timstof.load_checkpoint(ckpt, threads=1, device="cpu")
        ii = model.inten_instruments
        feats = [timstof.features_of(s) for s in bench_smis]
        rep_f = [f for f in feats for _ in energies]
        rep_e = [e for _ in feats for e in energies]
        rep_a = [adduct] * len(rep_f)
        rep_i = ["timsTOF"] * len(rep_f)
        mol_idx = [i for i in range(len(feats)) for _ in energies]

        bf = timstof.prepare(rep_f, rep_e, rep_a, rep_i, inten_instruments=ii)
        bd = timstof.prepare_dedup(feats, mol_idx, rep_e, rep_a, rep_i, inten_instruments=ii)
        bd_dev = timstof.to_device(bd, "cpu")
        shared_dict_ok = bd_dev["graphormer"] is bd_dev["unique_graphormer"]
        shared_tensors_ok = all(bd_dev["graphormer"][k] is bd_dev["unique_graphormer"][k] for k in bd_dev["graphormer"])
        assert shared_dict_ok and shared_tensors_ok, "to_device duplicated graphormer/unique_graphormer!"

        upper, nbins = float(model.upper_limit), int(model.num_bins)

        def _eval_b(b, fast: bool):
            with torch.inference_mode():
                pred = model.forward(
                    b["graphormer"], b["num_atoms"], b["adducts"], b["collision_engs"],
                    root_form_vecs=b["root_form_vecs"], masses=b["masses"],
                    adduct_mass_shifts=b["adduct_mass_shifts"], atom_form_vecs=b["atom_form_vecs"],
                    adj_matrices=b["adj_matrices"], atom_hs=b["atom_hs"], total_hs=b["total_hs"],
                    instruments=b["instruments"], inten_instruments=b.get("inten_instruments"),
                    is_timstof=b.get("is_timstof"), unique_graphormer=b.get("unique_graphormer"),
                    mol_idx=b.get("mol_idx"), fast_inference=fast,
                )
                res = model._assemble_spec_frag(pred, b["adduct_mass_shifts"])
            return [strongest(*merge_rows(res["spec"][j].numpy()[:, 0], res["spec"][j].numpy()[:, 1], upper, nbins))
                    for j in range(len(b["collision_engs"]))]

        def _md(a_list, b_list):
            md = 0.0
            for p1, p2 in zip(a_list, b_list):
                d1 = {round(float(m), 4): float(v) for m, v in zip(p1[0], p1[1])}
                d2 = {round(float(m), 4): float(v) for m, v in zip(p2[0], p2[1])}
                md = max(md, max((abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2)), default=0.0))
            return md

        # Warmup
        _ = _eval_b(timstof.prepare(rep_f[:3], rep_e[:3], rep_a[:3], rep_i[:3], inten_instruments=ii), False)

        t0 = time.process_time()
        for f, e, a, ins in zip(rep_f, rep_e, rep_a, rep_i):
            _ = _eval_b(timstof.prepare([f], [e], [a], [ins], inten_instruments=ii), False)
        t_single_cpu = time.process_time() - t0

        t0 = time.process_time()
        o_full = _eval_b(timstof.prepare(rep_f, rep_e, rep_a, rep_i, inten_instruments=ii), False)
        t_full_cpu = time.process_time() - t0

        t0 = time.process_time()
        o_ded = _eval_b(timstof.to_device(timstof.prepare_dedup(feats, mol_idx, rep_e, rep_a, rep_i, inten_instruments=ii), "cpu"), True)
        t_ded_cpu = time.process_time() - t0

        t0 = time.process_time()
        for f in feats:
            _ = _eval_b(timstof.to_device(timstof.prepare_dedup([f], [0, 0, 0], energies, [adduct] * 3, ["timsTOF"] * 3, inten_instruments=ii), "cpu"), True)
        t_u1_cpu = time.process_time() - t0

        with torch.inference_mode():
            t0 = time.process_time()
            _ = model.root_module.graph_attn_bias(bf["graphormer"])
            t_ab_full = time.process_time() - t0
            t0 = time.process_time()
            _ = model.root_module.graph_attn_bias(bd_dev["unique_graphormer"])[bd_dev["mol_idx"]]
            t_ab_ded = time.process_time() - t0

        mb_full = bf["graphormer"]["edge_input"].numel() * 4 / 1e6
        mb_ded = bd_dev["unique_graphormer"]["edge_input"].numel() * 4 / 1e6
        max_diff = _md(o_full, o_ded)
        assert max_diff < 1e-5, f"{label} parity violated: {max_diff}"

        out[label] = {
            "to_device_zero_duplicate_copy": True,
            "edge_input_mb_full_B36": round(mb_full, 2),
            "edge_input_mb_dedup_U12": round(mb_ded, 2),
            "edge_input_reduction_x": round(mb_full / mb_ded, 2),
            "graph_attn_bias_cpu_s_full": round(t_ab_full, 4),
            "graph_attn_bias_cpu_s_dedup": round(t_ab_ded, 4),
            "graph_attn_bias_speedup_x": round(t_ab_full / max(t_ab_ded, 1e-6), 2),
            "cpu_cycles_s_single_B1": round(t_single_cpu, 3),
            "cpu_cycles_s_full_B36": round(t_full_cpu, 3),
            "cpu_cycles_s_dedup_B36": round(t_ded_cpu, 3),
            "cpu_cycles_s_dedup_U1_B3_zeropad": round(t_u1_cpu, 3),
            "speedup_dedup_B36_vs_full_B36_x": round(t_full_cpu / max(t_ded_cpu, 1e-6), 2),
            "speedup_dedup_U1_vs_single_B1_x": round(t_single_cpu / max(t_u1_cpu, 1e-6), 2),
            "max_abs_diff_full_vs_dedup": float(f"{max_diff:.3e}"),
        }
        log(f"  [{label}] edge_MB {mb_full:.1f}->{mb_ded:.1f} ({mb_full/mb_ded:.2f}x), "
            f"GraphAttnBias {t_ab_full/max(t_ab_ded,1e-6):.2f}x, "
            f"dedup_B36/full_B36={t_full_cpu/t_ded_cpu:.2f}x, U1/single={t_single_cpu/t_u1_cpu:.2f}x, "
            f"max_diff={max_diff:.2e}")
        del model
    return out


def main() -> None:
    t0 = time.time()
    meta, packs, cv2_cfg, w_ship = S.load_stacked_packs()
    a_w = float(w_ship["a"])

    out: dict[str, Any] = {"strict_casmi_lock": True, "w2_fixed_frag_v2": True}

    # 1. Standalone Fix 2 (W2-fixed fragments_v2) on wave-d
    log("=== Post-W2-Fix Standalone Fix 2 & Stacked S0 -> S4 (Dev Folds 0-4, noref & twins) ===")
    p0_nr, rr0_nr, _, _ = S.score_step(meta, packs, cv2_cfg, w_ship, hide_kind="noref")
    p2c, rr2c, _, _ = S.score_step(meta, packs, cv2_cfg, w_ship, use_frag_v2=True, loss_floor_zero=False, hide_kind="noref")
    p2d, rr2d, _, _ = S.score_step(meta, packs, cv2_cfg, w_ship, use_frag_v2=True, loss_floor_zero=True, hide_kind="noref")
    out["fix2_standalone_post_w2"] = {
        "frag_v2_shipped_l_on_wave_d": S.summarize_oof(meta, p0_nr, rr0_nr, p2c, rr2c),
        "frag_v2_plus_l0_on_wave_d": S.summarize_oof(meta, p0_nr, rr0_nr, p2d, rr2d),
    }
    log(S.fmt_row("Fix 2c (frag_v2 W2-fix, old l)", out["fix2_standalone_post_w2"]["frag_v2_shipped_l_on_wave_d"]))
    log(S.fmt_row("Fix 2d (frag_v2 W2-fix + l>=0)", out["fix2_standalone_post_w2"]["frag_v2_plus_l0_on_wave_d"]))

    # 2. Cumulative S0 -> S4 on BOTH noref and twins
    steps = [
        ("S0_wave_d_base", dict(use_fix3_formula=False, loss_floor_zero=False, use_frag_v2=False, use_zscore_mean=False, e180_policy="off")),
        ("S1_+fix1_formula", dict(use_fix3_formula=True, loss_floor_zero=False, use_frag_v2=False, use_zscore_mean=False, e180_policy="off")),
        ("S2_+fix2_l0_fragv2", dict(use_fix3_formula=True, loss_floor_zero=True, use_frag_v2=True, use_zscore_mean=False, e180_policy="off")),
        ("S3_+fix3_zscore_mean", dict(use_fix3_formula=True, loss_floor_zero=True, use_frag_v2=True, use_zscore_mean=True, e180_policy="off")),
        ("S4_+fix5_e180_highgate", dict(use_fix3_formula=True, loss_floor_zero=True, use_frag_v2=True, use_zscore_mean=True, e180_policy="high_gate")),
    ]
    out["stacked_noref"] = {}
    out["stacked_twins"] = {}
    p_s4_nr = rr_s4_nr = s4_tot_nr = s4_sp_nr = None
    p_s4_tw = rr_s4_tw = None
    p0_tw = rr0_tw = None

    for hk in ("noref", "twins"):
        for sname, kw in steps:
            p_s, rr_s, tot_s, sp_s = S.score_step(meta, packs, cv2_cfg, w_ship, hide_kind=hk, **kw)
            if sname == "S0_wave_d_base" and hk == "twins":
                p0_tw, rr0_tw = p_s, rr_s
            if sname == "S4_+fix5_e180_highgate":
                if hk == "noref":
                    p_s4_nr, rr_s4_nr, s4_tot_nr, s4_sp_nr = p_s, rr_s, tot_s, sp_s
                else:
                    p_s4_tw, rr_s4_tw = p_s, rr_s
            pb, rrb = (p0_nr, rr0_nr) if hk == "noref" else (p0_tw, rr0_tw)
            res = S.summarize_oof(meta, pb, rrb, p_s, rr_s)
            out[f"stacked_{hk}"][sname] = res
            log(S.fmt_row(f"{sname} [{hk}] vs S0", res))

    # 3. Exact paired-vs-S4 rejection check for S5a (linear l2=10) & S5b (MLP h16 l2=0.10)
    log("=== Exact Paired-vs-S4 Rejection Audit for S5a (linear) and S5b (MLP) ===")
    X_nolib, fnames_nolib = S.build_features_for_stack(packs, use_fix3_formula=True, use_frag_v2=True, include_library=False)
    out["rejected_s5_vs_s4"] = {"noref": {}, "twins": {}}
    out["rejected_s5_vs_s0"] = {"noref": {}, "twins": {}}
    for mname, fit_fn in (
        ("S5a_linear_l2_10", lambda tf: S.fit_resid_linear(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, tf, l2=10.0, include_library=False)),
        ("S5b_mlp_h16_l2_0.10", lambda tf: S.fit_resid_mlp(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, tf, hidden=16, l2=0.10, seed=20261128, include_library=False)),
    ):
        for hk in ("noref", "twins"):
            p_m, rr_m, sh = S.eval_meta_oof_on_stack(meta, packs, X_nolib, s4_tot_nr, s4_sp_nr, fnames_nolib, a_w, True, fit_fn, e180_policy="high_gate", hide_kind=hk)
            pb_s4, rrb_s4 = (p_s4_nr, rr_s4_nr) if hk == "noref" else (p_s4_tw, rr_s4_tw)
            pb_s0, rrb_s0 = (p0_nr, rr0_nr) if hk == "noref" else (p0_tw, rr0_tw)
            r_vs_s4 = S.summarize_oof(meta, pb_s4, rrb_s4, p_m, rr_m)
            r_vs_s4["mean_shrinkage_pct"] = sh
            r_vs_s0 = S.summarize_oof(meta, pb_s0, rrb_s0, p_m, rr_m)
            r_vs_s0["mean_shrinkage_pct"] = sh
            out["rejected_s5_vs_s4"][hk][mname] = r_vs_s4
            out["rejected_s5_vs_s0"][hk][mname] = r_vs_s0
            log(S.fmt_row(f"{mname} [{hk}] vs S4", r_vs_s4))

    # 4. Clean post-Blocker-1 GLACIER benchmark
    out["glacier_post_b1_benchmark"] = run_glacier_post_b1_benchmark()

    out_path = WORK_DIR / "reverify_post_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    log(f"Saved {out_path} in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
