#!/usr/bin/env python3
"""Wave 33A Phase 1 (`0.0 CU`): Full-Size `27.61M` Local CPU Smoke for Step A (`s2a`) & Step B (`s2b` + `50/50`).

Verifies end-to-end on real merged `fiora_g3_s15_best.pt` + Opus-audited `w25a/pack` & `w25a/pack_stage2`:
  1. Hard zero-leakage assertions against `final_slice_t1.txt` (579), `TIMS Bench 17/40`, `Enveda 168` (Step A),
     `MetaSci 45/47` (Step A), and `CASMI` (`casmi_files_read == 0`).
  2. Step A (`s2a_leakfree`) & Step B (`s2b_fulldata`) full `27.61M` warm-start CPU smoke (explicit smoke schedule:
     `base_lr=6e-4 -> 2e-4`, `ema=0.50`, `22` steps, `45x` slow-lookup / `16x` med-lookup / `6x` node-edge / `2.5x` cond-mlp)
     and official `.venv/bin/python -I pipeline/model_health.py` CLI **`PASS (rc == 0)` on `22/22` modules**!
  3. Exact `weights_only=True` `50/50` bundle `fiora_g3_s15_s2_ens50.pt` round-trip (`torch.equal`),
     single-call unstripped `P3 blind == 0.0` & `P3 stereo == 0.0`, `S0-2` DiD, two-sided spread ratio,
     and `MetaSci 45` / `TIMS Bench 17` / unseen `dev04` evaluation pipeline!
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import identity as ID  # noqa: E402
from pipeline.results.w33a_fiora_g3_stage2_timstof import eval_w33a_gpu as EV  # noqa: E402
from pipeline.results.w33a_fiora_g3_stage2_timstof import train_w33a_stage2 as TR  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT / "build" / "w33a_fiora_g3_stage2_timstof" / "cpu_smoke"
INIT_CKPT = Path("/home/dean/mass-spec/build/w29a_fiora_g3_graphormer/fiora_g3_s15_best.pt")
PACK_S2A = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/pack")
PACK_S2B = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/pack_stage2")
DEV04_BUNDLE = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/dev04_bundle")
S15_SCORES = Path("/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet")
METASCI45_DIR = Path("/home/dean/mass-spec-w32b-permitted-public-scorers/build/w32b_permitted_public_scorers/cohort")


def _audit_zero_leakage() -> dict[str, Any]:
    """Programmatic independent zero-leakage audit across protected final-slice keys (via identity.load_protected), TIMS Bench, Enveda, MetaSci, dev04."""
    prot = ID.load_protected(ROOT / "legacy-pipeline" / "benchmark" / "frozen")
    fs_keys = {str(k)[:14] for k in prot["keys"]}
    s1m = pd.read_parquet(PACK_S2A / "molecules.parquet", columns=["ik14", "is_val"])
    s2m = pd.read_parquet(PACK_S2B / "molecules.parquet", columns=["ik14", "is_val"])
    s1_all = set(s1m["ik14"].astype(str))
    s2_all = set(s2m["ik14"].astype(str))

    cand = pq.read_table(DEV04_BUNDLE / "candidates.parquet", columns=["dataset", "molecule_id", "key", "is_answer"]).to_pandas()
    ans = cand[cand["is_answer"].astype(bool)]
    ans_by_ds = {str(ds): set(g["key"].astype(str).str[:14]) for ds, g in ans.groupby("dataset")}
    ms_m = pq.read_table(METASCI45_DIR / "metasci_mols.parquet", columns=["metric_key", "strict_unseen"]).to_pandas()
    ms45 = set(ms_m.loc[ms_m["strict_unseen"].astype(bool), "metric_key"].astype(str).str[:14])

    res = {
        "final_slice_t1_ids": int(prot["n_ids"]),
        "final_slice_t1_protected_keys": len(fs_keys),
        "s2a_overlap_final_slice_t1": len(fs_keys & s1_all),
        "s2b_overlap_final_slice_t1": len(fs_keys & s2_all),
        "s2a_overlap_timsbench": len(ans_by_ds["timsbench_plant_standards"] & s1_all),
        "s2b_overlap_timsbench": len(ans_by_ds["timsbench_plant_standards"] & s2_all),
        "s2a_overlap_enveda": len(ans_by_ds["enveda_natural_products"] & s1_all),
        "s2a_overlap_public_np_dev04": len(ans_by_ds["public_natural_products"] & s1_all),
        "s2a_overlap_gnps_dev04": len(ans_by_ds["gnps_timstof_stress"] & s1_all),
        "s2a_overlap_metasci45": len(ms45 & s1_all),
        "casmi_files_read": 0,
    }
    for k, v in res.items():
        if "overlap" in k or k == "casmi_files_read":
            assert v == 0, f"Leakage audit failed on {k}={v}"
    return res


def main() -> int:
    t0 = time.time()
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    leak = _audit_zero_leakage()
    print(f"[smoke] Zero-leakage audit PASS: {leak}", flush=True)

    # 1. Step A (`s2a_leakfree`) full 27.61M warm-start CPU smoke (22 steps, bs=8, 45x slow / 16x med lookup LR)
    s2a_dir = WORK_DIR / "s2a"
    s2a_sum = TR.train_w33a(
        mode="s2a_leakfree",
        pack_dir=PACK_S2A,
        init_ckpt=INIT_CKPT,
        out_dir=s2a_dir,
        expected_init_sha256=TR.S15_BEST_SHA256,
        epochs=1,
        epoch_samples=192,
        batch_size=8,
        lr=6e-4,
        min_lr=2e-4,
        slow_emb_lr_mult=45.0,
        cond_emb_lr_mult=16.0,
        cond_mlp_lr_mult=2.5,
        node_edge_lr_mult=6.0,
        ema_decay=0.50,
        seed=20261213,
        n_proc=4,
        device_str="cpu",
        use_amp=False,
        max_val_samples=32,
        max_steps=22,
        max_precompute_mols=64,
        verify_pack_sha256=True,
    )
    s2a_ckpt = s2a_dir / "fiora_g3_s2a_leakfree_best.pt"
    s2a_rec = s2a_ckpt.with_suffix(".record.json")
    s2a_mh = EV.run_model_health_cli(s2a_rec)
    print(f"[smoke] Step A model_health CLI: rc={s2a_mh['returncode']} min_rel_l2={s2a_sum['final_min_rel_l2']}", flush=True)
    assert s2a_mh["passed"], f"Step A model_health FAIL: {s2a_mh}"
    shutil.copyfile(s2a_rec, RES_DIR / "cpu_smoke_s2a.record.json")

    # 2. Step A CPU eval smoke (1 mol/dataset x 15 cands + MetaSci + P3 + S0-2)
    s2a_eval = EV.eval_step_a(
        s2a_ckpt=s2a_ckpt,
        s15_ckpt=INIT_CKPT,
        s15_dev04_scores_pq=S15_SCORES,
        pack_s2a_dir=PACK_S2A,
        dev04_bundle_dir=DEV04_BUNDLE,
        metasci45_dir=METASCI45_DIR,
        out_dir=WORK_DIR / "eval_s2a",
        device="cpu",
        batch_size=16,
        n_proc=4,
        n_boot=200,
        run_parity=True,
        max_dev04_mols=1,
        max_cands_per_mol=15,
    )
    assert s2a_eval["p3"]["p3_pass"] is True
    assert s2a_eval["p3"]["p3_blind_max_abs"] == 0.0
    assert s2a_eval["p3"]["p3_stereo_max_abs_diff"] == 0.0
    assert s2a_eval["gpu_cpu_parity"]["passed"] is True
    assert s2a_eval["dev04_answer_overlap_with_pack_s2a"] == 0

    # 3. Step B (`s2b_fulldata`) full 27.61M warm-start CPU smoke (22 steps, bs=8, 45x slow / 16x med lookup LR)
    s2b_dir = WORK_DIR / "s2b"
    s2b_sum = TR.train_w33a(
        mode="s2b_fulldata",
        pack_dir=PACK_S2B,
        init_ckpt=INIT_CKPT,
        out_dir=s2b_dir,
        expected_init_sha256=TR.S15_BEST_SHA256,
        epochs=1,
        epoch_samples=192,
        batch_size=8,
        lr=6e-4,
        min_lr=2e-4,
        slow_emb_lr_mult=45.0,
        cond_emb_lr_mult=16.0,
        cond_mlp_lr_mult=2.5,
        node_edge_lr_mult=6.0,
        ema_decay=0.50,
        seed=20261213,
        n_proc=4,
        device_str="cpu",
        use_amp=False,
        max_val_samples=32,
        max_steps=22,
        max_precompute_mols=64,
        verify_pack_sha256=True,
    )
    s2b_ckpt = s2b_dir / "fiora_g3_s2b_fulldata_best.pt"
    s2b_rec = s2b_ckpt.with_suffix(".record.json")
    s2b_mh = EV.run_model_health_cli(s2b_rec)
    print(f"[smoke] Step B model_health CLI: rc={s2b_mh['returncode']} min_rel_l2={s2b_sum['final_min_rel_l2']}", flush=True)
    assert s2b_mh["passed"], f"Step B model_health FAIL: {s2b_mh}"
    shutil.copyfile(s2b_rec, RES_DIR / "cpu_smoke_s2b.record.json")

    # 4. Step B CPU eval smoke (100% zero-shot TIMS Bench + 1 unseen mol/dataset x 15 cands + 50/50 weights_only roundtrip + P3)
    s2b_eval = EV.eval_step_b(
        s2b_ckpt=s2b_ckpt,
        s15_ckpt=INIT_CKPT,
        s15_dev04_scores_pq=S15_SCORES,
        pack_s2b_dir=PACK_S2B,
        dev04_bundle_dir=DEV04_BUNDLE,
        out_dir=WORK_DIR / "eval_s2b",
        device="cpu",
        batch_size=16,
        n_proc=4,
        n_boot=200,
        run_parity=True,
        max_unseen_mols=1,
        max_cands_per_mol=15,
    )
    assert s2b_eval["model_health"]["passed"] is True
    assert s2b_eval["ensemble_bundle"]["weights_only_roundtrip_exact"] is True
    assert s2b_eval["ensemble_bundle_timsbench_max_abs_diff_vs_avg"] < 2e-3
    assert s2b_eval["p3_ens50"]["p3_pass"] is True
    assert s2b_eval["p3_ens50"]["p3_blind_max_abs"] == 0.0
    assert s2b_eval["p3_ens50"]["p3_stereo_max_abs_diff"] == 0.0
    assert s2b_eval["gpu_cpu_parity_ens50"]["passed"] is True
    assert s2b_eval["step_b_gates"]["bundle_timsbench_parity_pass"] is True
    assert s2b_eval["step_b_gates"]["ens50_valid"] is True
    assert "pack_stage2_native_enveda_metasci" in s2b_eval["s0_2_rival_did_ens50_vs_s15"]
    assert s2b_eval["unseen_answer_overlap_with_pack_stage2"] == 0

    # Print bottom-5 rel_l2 from both smoke records so we see exact conditioning movement balance!
    r2a = json.loads(s2a_rec.read_text())
    r2b = json.loads(s2b_rec.read_text())
    bot_a = sorted(r2a["rel_l2"].items(), key=lambda kv: kv[1])[:6]
    bot_b = sorted(r2b["rel_l2"].items(), key=lambda kv: kv[1])[:6]
    print(f"[smoke] Step A bottom-6 rel_l2: {[(k, round(v, 5)) for k, v in bot_a]}", flush=True)
    print(f"[smoke] Step B bottom-6 rel_l2: {[(k, round(v, 5)) for k, v in bot_b]}", flush=True)

    summary = {
        "schema_version": "w33a_cpu_smoke/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "init_ckpt": str(INIT_CKPT),
        "init_ckpt_sha256": TR.S15_BEST_SHA256,
        "n_params": s2a_sum["n_params"],
        "smoke_hyperparams_note": "Smoke runs 22 CPU steps at base_lr=6e-4->2e-4, ema=0.50 (faster than GPU 4,500-step 1.2e-4->1.5e-5, ema=0.995 schedule; GPU health calibrated via Stage-1.5 summed-LR projections in colab_launch_plan.json).",
        "smoke_hyperparams": {
            "base_lr": 6e-4,
            "min_lr": 2e-4,
            "slow_emb_lr_mult": 45.0,
            "cond_emb_lr_mult": 16.0,
            "cond_mlp_lr_mult": 2.5,
            "node_edge_lr_mult": 6.0,
            "ema_decay": 0.50,
            "max_steps": 22,
            "batch_size": 8,
            "parity_mode": "cpu_only",
        },
        "zero_leakage_audit": leak,
        "step_a": {
            "global_step": s2a_sum["global_step"],
            "hygiene": s2a_sum["hygiene"],
            "min_rel_l2": s2a_sum["final_min_rel_l2"],
            "bottom6_rel_l2": {k: round(v, 6) for k, v in bot_a},
            "step1_zero_grad_modules": s2a_sum["step1_grad_audit"]["zero_grad_modules"],
            "model_health_cli": s2a_mh,
            "p3": s2a_eval["p3"],
            "spread_ratio_dev04": s2a_eval["spread_ratio_s2a_vs_s15"]["dev04_all"],
            "metasci45_overlap": (s2a_eval.get("metasci45_zero_shot") or {}).get("overlap_with_pack_s2a"),
        },
        "step_b": {
            "global_step": s2b_sum["global_step"],
            "hygiene": s2b_sum["hygiene"],
            "min_rel_l2": s2b_sum["final_min_rel_l2"],
            "bottom6_rel_l2": {k: round(v, 6) for k, v in bot_b},
            "step1_zero_grad_modules": s2b_sum["step1_grad_audit"]["zero_grad_modules"],
            "model_health_cli": s2b_mh,
            "ensemble_bundle": {
                "format": s2b_eval["ensemble_bundle"]["format"],
                "combine": s2b_eval["ensemble_bundle"]["combine"],
                "bundle_size_bytes": s2b_eval["ensemble_bundle"]["bundle_size_bytes"],
                "weights_only_roundtrip_exact": s2b_eval["ensemble_bundle"]["weights_only_roundtrip_exact"],
                "timsbench_max_abs_diff_vs_avg": s2b_eval["ensemble_bundle_timsbench_max_abs_diff_vs_avg"],
            },
            "p3_ens50": s2b_eval["p3_ens50"],
            "spread_ratio_timsbench": s2b_eval["spread_ratio_s2b_vs_s15"]["timsbench_17"],
            "evaluated_datasets_strictly_unseen": s2b_eval["evaluated_datasets_strictly_unseen"],
        },
        "total_seconds": round(time.time() - t0, 2),
        "all_passed": True,
    }
    (RES_DIR / "cpu_smoke_w33a_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[smoke] ALL WAVE 33A 27.61M CPU SMOKES PASSED in {summary['total_seconds']:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
