"""M7 Diagnostics: Exact W13-C1 per-seed GPU-hour and Colab CU cost audit.

Audits:
  - `build/w13c1_subformula_v2/last.record.json` & `INSTALLED.json`
  - `pipeline/results/track3_w13c_subformula_ranker/colab_train_w13c1.py` (exact L4/A100 segment params)
  - `pipeline/colab_client.py` `APPROX_CU_PER_HR` (`L4 = 2.73`, `A100 = 12.0`, `T4 = 1.2`, `H100 = 18.0`)

Prices `T28` (#75 multi-seed ensemble) and `T32` (E12 v3 curriculum/longer-schedule seed).
ZERO CASMI reads (`casmi_files_read = 0`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import APPROX_CU_PER_HR  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track3_w13c_subformula_ranker import colab_train_w13c1 as CT  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def main() -> int:
    rec_path = INPUTS / "w13c1_subformula_v2" / "last.record.json"
    inst_path = INPUTS / "w13c1_subformula_v2" / "INSTALLED.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    inst = json.loads(inst_path.read_text(encoding="utf-8"))

    # Read exact CLI defaults from colab_train_w13c1.py
    ap = CT.build_argparser()
    defaults = ap.parse_args([])
    l4_prof = CT.gpu_batch_profile("L4")
    a100_prof = CT.gpu_batch_profile("A100")

    n_segments_l4 = 6
    global_step = int(rec["global_step"])
    epoch = int(rec["epoch"])
    eff_bs = int(rec["effective_batch_size"])
    stopped_early = bool(rec["stopped_early"])
    epoch_size = int(defaults.epoch_size)
    nominal_epochs = int(defaults.epochs)
    steps_per_epoch = epoch_size // eff_bs
    nominal_total_steps = nominal_epochs * steps_per_epoch

    max_wall_s = int(defaults.max_wall_seconds)  # 2340 s (39 min) active train cap per segment
    timeout_s = int(defaults.timeout_seconds)    # 2700 s (45 min) timeout cap per segment
    # Typical Colab VM lifecycle overhead per segment (VM boot + pip/code unpack + 2.1 GB pack upload + ckpt download + teardown)
    setup_overhead_s = 360  # 6 min realistic overhead per segment (2340 + 360 = 2700 s = 45 min billed)

    l4_rate = float(APPROX_CU_PER_HR["L4"])
    a100_rate = float(APPROX_CU_PER_HR["A100"])

    # Compute L4 GPU hours and CU under 3 transparent accounting bounds:
    # 1. Pure training wall-clock (lower bound): 6 * max_wall_s
    # 2. Nominal billed VM time (point estimate): 6 * (max_wall_s + setup_overhead_s) == 6 * timeout_s
    # 3. Conservative budget (+15% safety margin for upload jitter / eval pauses)
    train_only_hrs = (n_segments_l4 * max_wall_s) / 3600.0
    billed_nom_hrs = (n_segments_l4 * (max_wall_s + setup_overhead_s)) / 3600.0
    billed_cons_hrs = billed_nom_hrs * 1.15

    train_only_cu = train_only_hrs * l4_rate
    billed_nom_cu = billed_nom_hrs * l4_rate
    billed_cons_cu = billed_cons_hrs * l4_rate

    steps_per_seg = global_step / float(n_segments_l4)
    sec_per_step_l4 = (n_segments_l4 * max_wall_s) / float(global_step)
    cu_per_1k_steps_nom = billed_nom_cu / (global_step / 1000.0)
    cu_per_epoch_nom = billed_nom_cu / float(epoch)

    # A100 reference estimate (2.5x - 3.5x faster than L4 with B=128x4, no grad checkpointing)
    a100_speedup_lo, a100_speedup_hi = 2.5, 3.5
    a100_hrs_hi = train_only_hrs / a100_speedup_lo + 0.20  # +12 min overhead across 2 segments
    a100_hrs_lo = train_only_hrs / a100_speedup_hi + 0.15  # +9 min overhead across 1-2 segments
    a100_cu_lo = a100_hrs_lo * a100_rate
    a100_cu_hi = a100_hrs_hi * a100_rate

    # Pricing T28 (#75: multi-seed W13-C1 ensemble) and T32 (E12: W13-C1 v3 / longer schedule)
    pricing: dict[str, Any] = {
        "per_seed_26ep_l4": {
            "gpu": "L4",
            "segments": n_segments_l4,
            "steps": global_step,
            "train_only_gpu_hrs": round(train_only_hrs, 3),
            "billed_nominal_gpu_hrs": round(billed_nom_hrs, 3),
            "billed_conservative_gpu_hrs": round(billed_cons_hrs, 3),
            "train_only_cu": round(train_only_cu, 2),
            "billed_nominal_cu": round(billed_nom_cu, 2),
            "billed_conservative_cu": round(billed_cons_cu, 2),
        },
        "per_seed_26ep_a100_est": {
            "gpu": "A100",
            "est_speedup_vs_l4": [a100_speedup_lo, a100_speedup_hi],
            "est_billed_gpu_hrs": [round(a100_hrs_lo, 2), round(a100_hrs_hi, 2)],
            "est_billed_cu": [round(a100_cu_lo, 2), round(a100_cu_hi, 2)],
            "note": "L4 is ~1.1x-1.6x cheaper in CU per seed than A100 (at 2.73 vs 12.0 CU/hr), though A100 finishes in 1-2 segments vs 6.",
        },
        "T28_#75_multiseed_ensemble_l4": {
            "2_new_seeds_total_3seed_ens": {
                "nominal_gpu_hrs": round(2 * billed_nom_hrs, 2),
                "nominal_cu": round(2 * billed_nom_cu, 2),
                "conservative_cu_budget": round(2 * billed_cons_cu, 2),
            },
            "3_new_seeds_total_4seed_ens": {
                "nominal_gpu_hrs": round(3 * billed_nom_hrs, 2),
                "nominal_cu": round(3 * billed_nom_cu, 2),
                "conservative_cu_budget": round(3 * billed_cons_cu, 2),
            },
        },
        "T32_E12_v3_retrain_l4": {
            "1_seed_28ep_standard": {
                "nominal_gpu_hrs": round(billed_nom_hrs, 2),
                "nominal_cu": round(billed_nom_cu, 2),
                "conservative_cu_budget": round(billed_cons_cu, 2),
            },
            "1_seed_40ep_extended_10240_steps": {
                "scale_factor": round(10240 / float(global_step), 3),
                "nominal_gpu_hrs": round(billed_nom_hrs * (10240 / float(global_step)), 2),
                "nominal_cu": round(billed_nom_cu * (10240 / float(global_step)), 2),
                "conservative_cu_budget": round(billed_cons_cu * (10240 / float(global_step)), 2),
            },
        },
    }

    report = {
        "schema": "w14_t04_m7_w13c1_cu_audit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "approx_cu_per_hr": dict(APPROX_CU_PER_HR),
        "audited_w13c1_v2_run": {
            "checkpoint_record": str(rec_path),
            "installed_manifest": str(inst_path),
            "source_commit": inst.get("source_commit"),
            "merge_commit": inst.get("merge_commit"),
            "gpu_used": "L4",
            "n_segments": n_segments_l4,
            "epoch": epoch,
            "global_step": global_step,
            "stopped_early": stopped_early,
            "effective_batch_size": eff_bs,
            "epoch_size": epoch_size,
            "steps_per_epoch": steps_per_epoch,
            "nominal_epochs": nominal_epochs,
            "nominal_total_steps": nominal_total_steps,
            "l4_batch_profile": l4_prof,
            "a100_batch_profile": a100_prof,
            "segment_max_wall_seconds": max_wall_s,
            "segment_timeout_seconds": timeout_s,
            "assumed_setup_overhead_seconds_per_segment": setup_overhead_s,
            "avg_steps_per_l4_segment": round(steps_per_seg, 1),
            "avg_sec_per_step_l4": round(sec_per_step_l4, 3),
            "cu_per_1k_steps_l4_nominal": round(cu_per_1k_steps_nom, 2),
            "cu_per_epoch_l4_nominal": round(cu_per_epoch_nom, 3),
        },
        "pricing": pricing,
    }

    out_path = OUT_DIR / "m7_w13c1_cu_audit.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[M7] W13-C1 v2 L4 audit (6 segs, {global_step} steps, ep {epoch}, L4={l4_rate} CU/hr): "
        f"train-only={train_only_hrs:.2f}h ({train_only_cu:.2f} CU) | "
        f"nominal billed={billed_nom_hrs:.2f}h ({billed_nom_cu:.2f} CU) | "
        f"conservative(+15%)={billed_cons_hrs:.2f}h ({billed_cons_cu:.2f} CU) | "
        f"T28(2 seeds)={2*billed_nom_cu:.2f}..{2*billed_cons_cu:.2f} CU, "
        f"T28(3 seeds)={3*billed_nom_cu:.2f}..{3*billed_cons_cu:.2f} CU, "
        f"T32(E12 40ep)={billed_nom_cu*(10240/global_step):.2f}..{billed_cons_cu*(10240/global_step):.2f} CU",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
