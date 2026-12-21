#!/usr/bin/env python3
"""0-CU Full-Size (24.90M params) Local CPU Smoke for Wave 35A Phase-2 (Stage-2 + `50/50` Bundle).

Verifies on local CPU BEFORE any Colab GPU call:
  1. Single-hop warm-start from real Stage-1 Ep-16 `subdag_best.pt` (`weights_only=True`,
     `24,901,373` params, pinned SHA-256 `8449129ab1e3...`) on real strided subsets of BOTH
     `pack_s2a` (`s2a_leakfree`) AND `pack_stage2` (`s2b_fulldata`).
  2. `step1_grad_audit["zero_grad_modules"] == []` on BOTH `s2a` and `s2b` (`17/17` modules).
  3. Official `.venv/bin/python -I pipeline/model_health.py` CLI PASS (`rc == 0`, all `17/17`
     `TRACKED_MODULES` `>= 1%`, `0` clamped scalars) on BOTH `cpu_smoke_s2a.record.json` AND
     `cpu_smoke_s2b.record.json`.
  4. Real `24.90M` `subdag_v5_ensemble_v1` `50/50` bundle build (`s1_ep16` + `s2b_smoke`,
     `combine="raw_mean"`, `default_metric="entropy"`), proving:
       - Bit-exact `weights_only=True` roundtrip
       - Strictly `1x` shared stereo-free CPU featurization across both members
       - Exact `0.5 * s1 + 0.5 * s2b` agreement (`<= 1e-6`) across ALL 3 metrics (`hybrid`, `entropy`, `cosine`)
       - Deterministic CPU FP32 `P3 == 0.0` (`p3_blind_max_abs == 0.0`, `p3_stereo_max_abs_diff == 0.0`).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.w35a_subdag_fwd_v5 import eval_stage2 as ES2  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5 import scoring_subdag as SC  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5.colab_run_w35a_s2 import (  # noqa: E402
    DEFAULT_DEV04_BUNDLE,
    DEFAULT_INIT_S1_CKPT,
    DEFAULT_PACK_S2A,
    DEFAULT_PACK_S2B,
    EXPECTED_S1_CKPT_SHA256,
)
from pipeline.results.w35a_subdag_fwd_v5.train_stage2 import train_w35a_stage2  # noqa: E402

RES_DIR = Path(__file__).resolve().parent


def _run_mh_cli(rec_path: Path) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(rec_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return int(proc.returncode), (proc.stdout + proc.stderr).strip()


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix="w35a_s2_cpu_smoke_") as td:
        tmp_dir = Path(td)
        out_s2a = tmp_dir / "s2a"
        out_s2b = tmp_dir / "s2b"

        # 1. Full-size 24.90M warm-start Step A (`s2a_leakfree`) CPU smoke on real pack_s2a
        # Uses exact Stage-2 5-tier differential LR ratios (`40x/20x/10x/5x/2x/1x`) with smoke-scaled
        # base LR (`5.0e-4`) and fast EMA (`0.85`) over 36 steps so EMA cleanly reflects smoke steps.
        s2a_sum = train_w35a_stage2(
            mode="s2a_leakfree",
            pack_dir=DEFAULT_PACK_S2A,
            init_ckpt=DEFAULT_INIT_S1_CKPT,
            out_dir=out_s2a,
            expected_init_sha256=EXPECTED_S1_CKPT_SHA256,
            epochs=2,
            epoch_samples=144,
            batch_size=8,
            lr=5.0e-4,
            min_lr=1.0e-4,
            slow_emb_lr_mult=40.0,
            med_emb_lr_mult=20.0,
            atom_enc_lr_mult=10.0,
            bond_enc_lr_mult=5.0,
            mid_heads_lr_mult=2.0,
            ema_decay=0.85,
            e180_frac=0.22,
            nak_weight=2.0,
            heavy_weight=1.35,
            seed=20261214,
            n_proc=4,
            prefetch_threads=1,
            device_str="cpu",
            use_amp=False,
            max_val_samples=24,
            max_steps=36,
            max_precompute_mols=96,
            verify_pack_sha256=False,
        )

        # 2. Full-size 24.90M warm-start Step B (`s2b_fulldata`) CPU smoke on real pack_stage2
        s2b_sum = train_w35a_stage2(
            mode="s2b_fulldata",
            pack_dir=DEFAULT_PACK_S2B,
            init_ckpt=DEFAULT_INIT_S1_CKPT,
            out_dir=out_s2b,
            expected_init_sha256=EXPECTED_S1_CKPT_SHA256,
            epochs=2,
            epoch_samples=144,
            batch_size=8,
            lr=5.0e-4,
            min_lr=1.0e-4,
            slow_emb_lr_mult=40.0,
            med_emb_lr_mult=20.0,
            atom_enc_lr_mult=10.0,
            bond_enc_lr_mult=5.0,
            mid_heads_lr_mult=2.0,
            ema_decay=0.85,
            e180_frac=0.22,
            nak_weight=2.0,
            heavy_weight=1.35,
            seed=20261215,
            n_proc=4,
            prefetch_threads=1,
            device_str="cpu",
            use_amp=False,
            max_val_samples=24,
            max_steps=36,
            max_precompute_mols=96,
            verify_pack_sha256=False,
        )

        s2a_rec_dst = RES_DIR / "cpu_smoke_s2a.record.json"
        s2b_rec_dst = RES_DIR / "cpu_smoke_s2b.record.json"
        shutil.copy2(out_s2a / "subdag_v5_s2a_leakfree_last.record.json", s2a_rec_dst)
        shutil.copy2(out_s2b / "subdag_v5_s2b_fulldata_last.record.json", s2b_rec_dst)

        rc_s2a, out_mh_s2a = _run_mh_cli(s2a_rec_dst)
        rc_s2b, out_mh_s2b = _run_mh_cli(s2b_rec_dst)
        rec_s2a_j = json.loads(s2a_rec_dst.read_text(encoding="utf-8"))
        rec_s2b_j = json.loads(s2b_rec_dst.read_text(encoding="utf-8"))
        min_s2a_k = min(rec_s2a_j["rel_l2"], key=rec_s2a_j["rel_l2"].get)
        min_s2b_k = min(rec_s2b_j["rel_l2"], key=rec_s2b_j["rel_l2"].get)

        # 3. Build real 24.90M `subdag_v5_ensemble_v1` `50/50` bundle & verify roundtrip + 1x featurization + P3
        s2b_ckpt = out_s2b / "subdag_v5_s2b_fulldata_last.pt"
        ens_path = tmp_dir / "subdag_v5_s1_s2_ens50_smoke.pt"
        ens_man = SC.build_subdag_ensemble_bundle(
            [DEFAULT_INIT_S1_CKPT, s2b_ckpt],
            ens_path,
            member_names=["subdag_v5_s1_ep16_ema", "subdag_v5_s2b_smoke_ema"],
            weights=[0.5, 0.5],
            combine="raw_mean",
            use_ema=True,
            default_metric="entropy",
        )

        # Load small real TIMS Bench 17 slice from dev04_bundle
        cand = pq.read_table(DEFAULT_DEV04_BUNDLE / "candidates.parquet").to_pandas()
        q16 = pq.read_table(DEFAULT_DEV04_BUNDLE / "queries_up_to_16_spectra.parquet").to_pandas()
        tb_c = cand[cand["dataset"] == "timsbench_plant_standards"].head(12).reset_index(drop=True)
        tb_mids_set = set(tb_c["molecule_id"].astype(str))
        tb_q_df = q16[(q16["dataset"] == "timsbench_plant_standards") & (q16["molecule_id"].astype(str).isin(tb_mids_set))]
        tb_q = ES2._build_dev04_query_dict(tb_q_df)
        tb_smis = tb_c["smiles"].astype(str).tolist()
        tb_mids = [f"{d}|{m}" for d, m in zip(tb_c["dataset"].astype(str), tb_c["molecule_id"].astype(str))]

        h_s1 = SC.load_subdag_bundle(DEFAULT_INIT_S1_CKPT, device="cpu")
        h_s2b = SC.load_subdag_bundle(s2b_ckpt, device="cpu")
        h_ens = SC.load_subdag_bundle(ens_path, device="cpu")
        assert h_ens.is_ensemble is True
        assert h_ens.default_metric == "entropy"
        assert h_ens.default_metric_explicit is True
        assert h_s1.is_ensemble is False
        assert h_s1.default_metric == "hybrid"

        sc_s1 = SC.score_subdag_bundle_queries(h_s1, tb_mids, tb_smis, tb_q, device="cpu", batch_size=8, n_proc=1, use_amp=False)
        sc_s2b = SC.score_subdag_bundle_queries(h_s2b, tb_mids, tb_smis, tb_q, device="cpu", batch_size=8, n_proc=1, use_amp=False)

        # Spy on `featurize_smiles_map` to prove strictly 1x shared featurization across both ensemble members
        orig_feat = SC.featurize_smiles_map
        feat_calls: list[int] = []

        def _spy_feat(*a, **kw):
            feat_calls.append(len(a[0]) if a else 0)
            return orig_feat(*a, **kw)

        SC.featurize_smiles_map = _spy_feat
        try:
            sc_ens = SC.score_subdag_bundle_queries(h_ens, tb_mids, tb_smis, tb_q, device="cpu", batch_size=8, n_proc=1, use_amp=False)
        finally:
            SC.featurize_smiles_map = orig_feat

        ens_max_diff: dict[str, float] = {}
        for met in ("hybrid", "entropy", "cosine"):
            avg = 0.5 * sc_s1[met].astype(np.float64) + 0.5 * sc_s2b[met].astype(np.float64)
            ens_max_diff[met] = float(np.max(np.abs(sc_ens[met].astype(np.float64) - avg)))

        p3_ens = SC.run_bundle_p3_and_parity(
            h_ens, tb_mids, tb_smis, tb_q,
            device="cpu", use_amp=False, n_check=min(12, len(tb_smis)), batch_size=8, run_parity=False,
        )["p3"]

    summary = {
        "schema_version": "w35a_s2_cpu_smoke/v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_params": int(s2a_sum["n_params"]),
        "s2a": {
            "global_step": int(s2a_sum["global_step"]),
            "hygiene": s2a_sum["hygiene"],
            "step1_zero_grad_modules": s2a_sum["step1_grad_audit"]["zero_grad_modules"],
            "model_health_cli_rc": rc_s2a,
            "model_health_cli_out": out_mh_s2a,
            "min_rel_l2_module": min_s2a_k,
            "min_rel_l2": round(float(rec_s2a_j["rel_l2"][min_s2a_k]), 6),
            "n_modules_checked": len(rec_s2a_j["rel_l2"]),
        },
        "s2b": {
            "global_step": int(s2b_sum["global_step"]),
            "hygiene": s2b_sum["hygiene"],
            "step1_zero_grad_modules": s2b_sum["step1_grad_audit"]["zero_grad_modules"],
            "model_health_cli_rc": rc_s2b,
            "model_health_cli_out": out_mh_s2b,
            "min_rel_l2_module": min_s2b_k,
            "min_rel_l2": round(float(rec_s2b_j["rel_l2"][min_s2b_k]), 6),
            "n_modules_checked": len(rec_s2b_j["rel_l2"]),
        },
        "ensemble_bundle_smoke": {
            "format": ens_man["format"],
            "combine": ens_man["combine"],
            "default_metric": ens_man["default_metric"],
            "weights_only_roundtrip_exact": ens_man["weights_only_roundtrip_exact"],
            "bundle_size_bytes": ens_man["bundle_size_bytes"],
            "featurize_smiles_map_calls": len(feat_calls),
            "max_abs_diff_vs_manual_50_50": {k: round(v, 9) for k, v in ens_max_diff.items()},
            "p3_ens50": p3_ens,
        },
        "all_checks_passed": bool(
            rc_s2a == 0
            and rc_s2b == 0
            and len(s2a_sum["step1_grad_audit"]["zero_grad_modules"]) == 0
            and len(s2b_sum["step1_grad_audit"]["zero_grad_modules"]) == 0
            and ens_man["weights_only_roundtrip_exact"] is True
            and len(feat_calls) == 1
            and all(v <= 1e-6 for v in ens_max_diff.values())
            and p3_ens["p3_pass"] is True
        ),
    }
    out_json = RES_DIR / "cpu_smoke_s2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    assert summary["all_checks_passed"], "Wave 35A Phase-2 CPU smoke FAILED!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
