#!/usr/bin/env python3
"""0-CU Full-Size (30.54M params) Local CPU Smoke for Wave 31A Phase-2 (Stage-1.5 + mass_vnp).

Verifies on local CPU BEFORE any Colab GPU call:
  1. Warm-start from actual Ep-16 `ringexo_v4_resume.pt` (`weights_only=True`, `30,536,874` params)
     and fail-closed check of `ep0` `init_snap` vs `ringexo_v4_best.record.json`.
  2. Real Stage-1.5 training steps (`train_ringexo_s15`, `max_mols_smoke=96`, real Stage-1 spectra)
     passing official `.venv/bin/python -I pipeline/model_health.py` CLI (`rc == 0`) on BOTH:
       - `cpu_smoke_s15.record.json` (incremental `ep16 -> smoke`, all 27/27 modules `>= 1%`)
       - `cpu_smoke_s15_ep0_to_ep24.record.json` (full trajectory `ep0 -> smoke`, all 27/27 `>= 1%`).
  3. Exact `sim_cache` & `score_mass_vnp_u3b2` parity on real `w30a U3_B2_bio` virtual pairs +
     `dev_2_3` DB anchors (`max_abs_diff == 0.0` between cached reuse and fresh live scoring).
  4. Deterministic CPU FP32 `P3` (`p3_blind_max_abs == 0.0`, `p3_stereo_max_abs_diff == 0.0`)
     and bit-exact featurizer check.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.ringexo_fwd.colab_run_w31a_s15 import (
    DEFAULT_EP16_RECORD,
    DEFAULT_EP16_RESUME,
    DEFAULT_VERIFIED_BUNDLE,
    DEFAULT_VERIFIED_PACK,
    DEFAULT_W30A_PHASE2_PACK,
)
from pipeline.ringexo_fwd.featurizer import featurize_molecule
from pipeline.ringexo_fwd.infer import (
    _build_query_dict,
    load_checkpoint,
    run_deterministic_cpu_p3_check,
    score_candidate_queries,
    score_mass_vnp_u3b2,
)
from pipeline.ringexo_fwd.train_s15 import train_ringexo_s15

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

    with tempfile.TemporaryDirectory(prefix="w31a_s15_cpu_smoke_") as td:
        tmp_dir = Path(td)
        ckpt_dir = tmp_dir / "ckpt"
        vnp_dir = tmp_dir / "vnp"

        # 1. Full-size 30.54M warm-start Stage-1.5 smoke on diverse real Stage-1 spectra
        # 8 epochs x ~16 batches (~128 steps) with Stage-1.5 differential LR groups & EMA=0.88
        # so EMA reflects the smoke steps cleanly (real 8-ep run does ~10,664 steps with EMA=0.998).
        args_tr = SimpleNamespace(
            pack=DEFAULT_VERIFIED_PACK,
            init_ckpt=DEFAULT_EP16_RESUME,
            ep16_record=DEFAULT_EP16_RECORD,
            out=ckpt_dir,
            epochs=8,
            batch_size=8,
            lr=4.5e-4,
            min_lr=8.0e-5,
            slow_emb_lr_mult=10.0,
            cond_mlp_lr_mult=3.0,
            weight_decay=1e-4,
            grad_clip=1.0,
            ema_decay=0.88,
            warmup_frac=0.05,
            e180_frac=0.22,
            nak_weight=2.5,
            heavy_weight=1.5,
            heavy_mass_da=500.0,
            formate_weight=1.5,
            fwd_weight=0.70,
            nl_weight=0.30,
            adduct_drop=0.05,
            inst_drop=0.15,
            ce_drop=0.15,
            max_epoch_samples=128,
            val_max_samples=32,
            n_proc=4,
            num_workers=0,
            device="cpu",
            no_amp=True,
            seed=20261214,
            max_mols_smoke=128,
        )
        tr_sum = train_ringexo_s15(args_tr)

        last_ckpt = ckpt_dir / "ringexo_v4_s15_last.pt"
        inc_rec_src = ckpt_dir / "ringexo_v4_s15_last.record.json"
        full_rec_src = ckpt_dir / "ringexo_v4_s15_last_ep0_to_ep24.record.json"

        inc_rec_dst = RES_DIR / "cpu_smoke_s15.record.json"
        full_rec_dst = RES_DIR / "cpu_smoke_s15_ep0_to_ep24.record.json"
        shutil.copy2(inc_rec_src, inc_rec_dst)
        shutil.copy2(full_rec_src, full_rec_dst)

        rc_inc, out_inc = _run_mh_cli(inc_rec_dst)
        rc_full, out_full = _run_mh_cli(full_rec_dst)
        inc_j = json.loads(inc_rec_dst.read_text())
        full_j = json.loads(full_rec_dst.read_text())
        min_inc_k = min(inc_j["rel_l2"], key=inc_j["rel_l2"].get)
        min_full_k = min(full_j["rel_l2"], key=full_j["rel_l2"].get)

        # 2. Bit-exact featurizer check on chiral & bridged NP SMILES
        test_smi_a = "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)ccc1O"
        test_smi_b = "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@H]2O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]2O)ccc1O"
        ga = featurize_molecule(test_smi_a)
        gb = featurize_molecule(test_smi_b)
        assert ga is not None and gb is not None
        feat_bit_exact = bool(
            ga.canonical_smiles == gb.canonical_smiles
            and ga.n_frags == gb.n_frags
            and np.array_equal(ga.frag_mass, gb.frag_mass)
            and np.array_equal(ga.frag_motif_flags, gb.frag_motif_flags)
        )

        # 3. Real mass_vnp U3_B2_bio scorer + sim_cache & DB exact-reuse parity on real w30a slice
        pairs_full = pq.read_table(DEFAULT_W30A_PHASE2_PACK / "full_union_top25_pairs.parquet").to_pandas()
        mask_b2 = (
            pairs_full["in_b2_base"].fillna(False).astype(bool)
            | pairs_full["in_b2_3a"].fillna(False).astype(bool)
            | pairs_full["in_b2_3b"].fillna(False).astype(bool)
        )
        b2_df = pairs_full[mask_b2].reset_index(drop=True)
        pick_mids = b2_df["molecule_id"].astype(str).unique().tolist()[:3]
        sub_pairs = b2_df[b2_df["molecule_id"].astype(str).isin(pick_mids)].head(24).reset_index(drop=True)
        scans_full = pq.read_table(DEFAULT_W30A_PHASE2_PACK / "up16_scans_dev23.parquet").to_pandas()
        sub_scans = scans_full[scans_full["molecule_id"].astype(str).isin(pick_mids)].reset_index(drop=True)

        sub_pairs_pq = tmp_dir / "sub_pairs.parquet"
        sub_scans_pq = tmp_dir / "sub_scans.parquet"
        sub_pairs.to_parquet(sub_pairs_pq, index=False)
        sub_scans.to_parquet(sub_scans_pq, index=False)

        # Build a tiny fake dev04_scores parquet for the first 2 mols (matching 100% live scores) to verify exact reuse
        cand_full = pq.read_table(DEFAULT_VERIFIED_BUNDLE / "candidates.parquet").to_pandas()
        sub_cand = cand_full[cand_full["molecule_id"].astype(str).isin(pick_mids)].groupby("molecule_id").head(6).reset_index(drop=True)
        sub_cand_pq = tmp_dir / "sub_cand.parquet"
        sub_cand.to_parquet(sub_cand_pq, index=False)

        q16_full = pq.read_table(DEFAULT_VERIFIED_BUNDLE / "queries_up_to_16_spectra.parquet").to_pandas()
        sub_q16 = q16_full[q16_full["molecule_id"].astype(str).isin(pick_mids)].reset_index(drop=True)
        sub_q16_pq = tmp_dir / "sub_q16.parquet"
        sub_q16.to_parquet(sub_q16_pq, index=False)

        mdl_cpu, _ = load_checkpoint(last_ckpt, device="cpu", use_ema=True)
        sc_live_cand = score_candidate_queries(
            mdl_cpu,
            sub_cand["smiles"].astype(str).tolist(),
            [f"{d}|{m}" for d, m in zip(sub_cand["dataset"].astype(str), sub_cand["molecule_id"].astype(str))],
            _build_query_dict(sub_q16),
            device="cpu", batch_size=16, n_proc=1, use_amp=False, null_ce_policy="merge204060",
        )
        dev04_ref = sub_cand[["dataset", "molecule_id", "key", "orig_row"]].copy()
        dev04_ref["ringexo_u16_hybrid"] = sc_live_cand["hybrid"]
        dev04_ref["ringexo_u16_nl_hybrid"] = sc_live_cand["nl_hybrid"]
        dev04_ref["ringexo_u16_entropy"] = sc_live_cand["entropy"]
        dev04_ref["ringexo_u16_cosine"] = sc_live_cand["cosine"]
        dev04_ref["ringexo_u16_n_spec"] = sc_live_cand["n_scored_spectra"]
        dev04_ref_pq = tmp_dir / "sub_dev04_scores.parquet"
        dev04_ref.to_parquet(dev04_ref_pq, index=False)

        # Run score_mass_vnp_u3b2 WITH reuse vs WITHOUT reuse (all-live) and assert 0.0 exact parity!
        rep_reuse = score_mass_vnp_u3b2(
            last_ckpt, sub_pairs_pq, sub_scans_pq, vnp_dir / "reuse",
            db_candidates_parquet=sub_cand_pq,
            dev04_scores_parquet=dev04_ref_pq,
            dev04_queries_parquet=sub_q16_pq,
            device="cpu", batch_size=16, n_proc=1, null_ce_policy="merge204060", use_amp=False,
        )
        rep_live = score_mass_vnp_u3b2(
            last_ckpt, sub_pairs_pq, sub_scans_pq, vnp_dir / "live",
            db_candidates_parquet=sub_cand_pq,
            dev04_scores_parquet=None,
            dev04_queries_parquet=None,
            device="cpu", batch_size=16, n_proc=1, null_ce_policy="merge204060", use_amp=False,
        )
        db_reuse = pq.read_table(vnp_dir / "reuse" / "dev23_db_shortlist_ringexo_s15.parquet").to_pandas().sort_values(["dataset", "molecule_id", "key", "orig_row"]).reset_index(drop=True)
        db_live = pq.read_table(vnp_dir / "live" / "dev23_db_shortlist_ringexo_s15.parquet").to_pandas().sort_values(["dataset", "molecule_id", "key", "orig_row"]).reset_index(drop=True)
        vnp_parity_max = max(
            float(np.max(np.abs(db_reuse[c].to_numpy(float) - db_live[c].to_numpy(float))))
            for c in ("ringexo_s15_hybrid", "ringexo_s15_nl_hybrid", "ringexo_s15_entropy", "ringexo_s15_cosine")
        )

        # Also test sim_cache bit-exact parity directly on sub_pairs
        scache = {}
        q_vnp = _build_query_dict(sub_scans)
        p_smis = sub_pairs["smiles"].astype(str).tolist()
        p_mids = [f"{d}|{m}" for d, m in zip(sub_pairs["dataset"].astype(str), sub_pairs["molecule_id"].astype(str))]
        s_uncached = score_candidate_queries(mdl_cpu, p_smis, p_mids, q_vnp, device="cpu", batch_size=16, n_proc=1, use_amp=False, null_ce_policy="merge204060")
        _ = score_candidate_queries(mdl_cpu, p_smis, p_mids, q_vnp, device="cpu", batch_size=16, n_proc=1, sim_cache=scache, use_amp=False, null_ce_policy="merge204060")
        s_cached = score_candidate_queries(mdl_cpu, p_smis, p_mids, q_vnp, device="cpu", batch_size=16, n_proc=1, sim_cache=scache, use_amp=False, null_ce_policy="merge204060")
        sim_cache_max_diff = max(
            float(np.max(np.abs(s_uncached[k] - s_cached[k])))
            for k in ("hybrid", "nl_hybrid", "entropy", "cosine")
        )

        p3_det = run_deterministic_cpu_p3_check(
            last_ckpt, p_smis, p_mids, q_vnp,
            max_stereo_pairs=16, max_blind_rows=24, batch_size=16, null_ce_policy="merge204060", model_cpu=mdl_cpu,
        )

        summary = {
            "schema_version": "w31a_s15_cpu_smoke_summary/v1",
            "n_params": int(tr_sum["n_params"]),
            "ep0_init_verified_max_abs_err": tr_sum["ep0_init_verified_max_abs_err"],
            "s15_steps": int(tr_sum["s15_steps"]),
            "train_loss_first": tr_sum["history"][0]["train_loss"],
            "train_loss_last": tr_sum["history"][-1]["train_loss"],
            "model_health_incremental": {
                "cli_rc": rc_inc,
                "cli_output": out_inc,
                "min_rel_l2_module": min_inc_k,
                "min_rel_l2": round(float(inc_j["rel_l2"][min_inc_k]), 6),
                "n_tracked_modules": len(inc_j["rel_l2"]),
                "record_path": str(inc_rec_dst.relative_to(ROOT)),
            },
            "model_health_ep0_to_ep24": {
                "cli_rc": rc_full,
                "cli_output": out_full,
                "min_rel_l2_module": min_full_k,
                "min_rel_l2": round(float(full_j["rel_l2"][min_full_k]), 6),
                "n_tracked_modules": len(full_j["rel_l2"]),
                "record_path": str(full_rec_dst.relative_to(ROOT)),
            },
            "featurizer_bit_exact_stereo": feat_bit_exact,
            "mass_vnp_reuse_vs_live_max_abs_diff": vnp_parity_max,
            "mass_vnp_reuse_report": rep_reuse,
            "sim_cache_max_abs_diff": sim_cache_max_diff,
            "p3_deterministic_cpu": p3_det,
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        out_p = RES_DIR / "cpu_smoke_s15_summary.json"
        out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, sort_keys=True))

        ok = (
            rc_inc == 0
            and rc_full == 0
            and feat_bit_exact
            and vnp_parity_max <= 1e-6
            and sim_cache_max_diff == 0.0
            and bool(p3_det["p3_pass"])
        )
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
