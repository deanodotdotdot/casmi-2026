"""PG-05 End-to-End Runner: Paired Orbitrap/QTOF <-> timsTOF Peak-Survival Bridge Gate.

Runs:
  1. Leak-free paired `(IK14, adduct)` corpus extraction (`0` banned keys, `0` CASMI reads).
  2. Evaluation 1 — Track 3 `GLACIER v3` `133k` Orbitrap CHO Data-Bridge Gate (`>= +0.05` F1@1% gate):
     - Primary leak-free 5-fold `IK14`-OOF bridge (`clean_unweighted`) + zero-shot held-out non-`e180` real `timsTOF`
     - Sensitivity A1: `metasci`-only leak-free bridge (`0%` `e180`)
     - Sensitivity A2: `metasci` 10x-upweighted clean bridge
     - Diagnostic Upper Bound A3: 5-fold `IK14`-OOF directly on `5,519` non-`e180` real `timsTOF` pairs
       (strictly diagnostic; NEVER used for Track 1A on `dev04`!)
  3. Evaluation 2 — Track 1A Cross-Instrument Library Likelihood Check (`W13-A1` Follow-Up):
     - Uses ONLY the strictly leak-free `clean_unweighted` bridge (`0` overlap with `dev04` / `final_slice_t1.txt` / CASMI).
     - Separation diagnostics (`enveda_0_4`, `public_natural_products`, `timsbench`, `gnps_0_4`) + variant sweeps on `dev04`.
  4. Exports pure-JSON `bridge_gate_report.json` (`0` `.joblib` files).
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.pregate_pg05_crossinst_bridge.bridge_model import (
    extract_paired_corpora,
    run_bridge_training_and_gate,
)
from pipeline.results.pregate_pg05_crossinst_bridge.track1a_bridge_eval import (
    run_track1a_bridge_evaluation,
)

OUT_DIR = Path(__file__).resolve().parent
F1_GATE_THRESHOLD = 0.05


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
    return obj


def _strip_models(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "full_models"}


def main() -> None:
    t0 = time.perf_counter()
    print("[PG-05] Step 1: Extracting leak-free paired (IK14, adduct) corpora...")
    corpora = extract_paired_corpora(n_workers=4)

    print("[PG-05] Step 2: Running Evaluation 1 (GLACIER v3 133k CHO Data-Bridge Gate)...")
    res_clean = run_bridge_training_and_gate(corpora, metasci_upweight=1.0)

    meta_only = [p for p in corpora["clean_pairs"] if p["tims_lib"] != "enveda-180"]
    res_meta_only = run_bridge_training_and_gate(
        {"clean_pairs": meta_only, "zs_pairs": corpora["zs_pairs"]},
        metasci_upweight=1.0,
    )
    res_up10 = run_bridge_training_and_gate(corpora, metasci_upweight=10.0)

    zs_non_e180 = [p for p in corpora["zs_pairs"] if p["tims_lib"] != "enveda-180"]
    res_ub_non_e180 = run_bridge_training_and_gate(
        {"clean_pairs": zs_non_e180, "zs_pairs": meta_only},
        metasci_upweight=1.0,
    )

    print("[PG-05] Step 3: Running Evaluation 2 (Track 1A Cross-Instrument Library Likelihood Check)...")
    t1a_clean = run_track1a_bridge_evaluation(res_clean["full_models"], model_label="clean_unweighted")

    # Determine explicit gate verdicts
    oof_all_f1_d = res_clean["oof_eval"]["strata"]["all"]["f1_1pct"]["delta"]
    oof_non_e180_f1_d = res_clean["oof_eval"]["strata"]["non_e180"]["f1_1pct"]["delta"]
    oof_cho_f1_d = res_clean["oof_eval"]["strata"]["cho"]["f1_1pct"]["delta"]
    zs_non_e180_f1_d = res_clean["zeroshot_eval"]["strata"]["non_e180"]["f1_1pct"]["delta"]
    zs_cho_f1_d = res_clean["zeroshot_eval"]["strata"]["cho"]["f1_1pct"]["delta"]
    ub_cho_f1_d = res_ub_non_e180["oof_eval"]["strata"]["cho"]["f1_1pct"]["delta"]
    ub_all_f1_d = res_ub_non_e180["oof_eval"]["strata"]["all"]["f1_1pct"]["delta"]

    glacier_bridge_go = bool(
        oof_non_e180_f1_d >= F1_GATE_THRESHOLD
        and oof_cho_f1_d >= F1_GATE_THRESHOLD
        and zs_non_e180_f1_d >= F1_GATE_THRESHOLD
        and zs_cho_f1_d >= F1_GATE_THRESHOLD
    )

    # Check if any Track 1A variant clears positive noref CI without twins damage
    best_t1a_name = None
    best_t1a_np_diff = -999.0
    t1a_any_go = False
    for vname, vd in t1a_clean["variant_sweeps"].items():
        nr_np = vd["noref"]["np_0_4"]
        nr_env = vd["noref"]["enveda_0_4"]
        tw_np = vd["twins"]["np_0_4_has_ref"]
        tw_env = vd["twins"]["enveda_0_4"]
        tw_gp = vd["twins"]["gnps_pubchem_only"]
        tw_tb = vd["twins"]["timsbench"]
        safe_twins = (
            tw_np["diff"] >= -0.0015
            and tw_env["diff"] >= -0.0015
            and tw_gp["diff"] >= -0.0020
            and tw_tb["diff"] >= -0.0015
        )
        if safe_twins and nr_np["diff"] > best_t1a_np_diff:
            best_t1a_np_diff = nr_np["diff"]
            best_t1a_name = vname
        if safe_twins and nr_np["lo"] > 0.0 and nr_env["diff"] > 0.0:
            t1a_any_go = True

    total_sec = round(time.perf_counter() - t0, 2)

    report = {
        "schema_version": "pg05_bridge_gate_report/v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "total_runtime_sec": total_sec,
        "banned_stats": corpora["banned_stats"],
        "corpus_stats": corpora["corpus_stats"],
        "gate_decisions": {
            "glacier_v3_133k_cho_bridge_gate": "GO" if glacier_bridge_go else "NO_GO",
            "glacier_v3_f1_gate_threshold": F1_GATE_THRESHOLD,
            "glacier_v3_key_deltas": {
                "clean_oof_all_f1_1pct_delta": oof_all_f1_d,
                "clean_oof_e180_f1_1pct_delta": res_clean["oof_eval"]["strata"]["e180"]["f1_1pct"]["delta"],
                "clean_oof_non_e180_f1_1pct_delta": oof_non_e180_f1_d,
                "clean_oof_cho_f1_1pct_delta": oof_cho_f1_d,
                "zeroshot_non_e180_f1_1pct_delta": zs_non_e180_f1_d,
                "zeroshot_cho_f1_1pct_delta": zs_cho_f1_d,
                "metasci_only_oof_cho_f1_1pct_delta": res_meta_only["oof_eval"]["strata"]["cho"]["f1_1pct"]["delta"],
                "ub_non_e180_oof_all_f1_1pct_delta": ub_all_f1_d,
                "ub_non_e180_oof_cho_f1_1pct_delta": ub_cho_f1_d,
            },
            "track1a_crossinst_library_gate": "GO" if t1a_any_go else "NO_GO",
            "track1a_best_safe_variant": best_t1a_name,
            "track1a_best_safe_np_0_4_noref_diff": best_t1a_np_diff if best_t1a_name else None,
        },
        "eval1_glacier_bridge": {
            "clean_unweighted": _strip_models(res_clean),
            "metasci_only": _strip_models(res_meta_only),
            "clean_metasci_upweight_10x": _strip_models(res_up10),
            "diagnostic_upper_bound_non_e180_oof": _strip_models(res_ub_non_e180),
        },
        "eval2_track1a_library_likelihood": t1a_clean,
    }

    out_path = OUT_DIR / "bridge_gate_report.json"
    out_path.write_text(json.dumps(_sanitize_json(report), indent=2) + "\n", encoding="utf-8")
    print(f"\n[PG-05] Wrote {out_path} in {total_sec}s")
    print("[PG-05] Gate Decisions:", json.dumps(_sanitize_json(report["gate_decisions"]), indent=2))
    print("\n=== Eval 2 Track 1A Variant Sweeps (vs wave_d_s4_t1a_v2_t1c) ===")
    for vname, vd in t1a_clean["variant_sweeps"].items():
        nr_np = vd["noref"]["np_0_4"]
        nr_env = vd["noref"]["enveda_0_4"]
        tw_np = vd["twins"]["np_0_4_has_ref"]
        tw_env = vd["twins"]["enveda_0_4"]
        tw_tb = vd["twins"]["timsbench"]
        tw_gp = vd["twins"]["gnps_pubchem_only"]
        print(
            f"  {vname:24s} | noref np={nr_np['diff']:+.4f} [{nr_np['lo']:+.4f},{nr_np['hi']:+.4f}] "
            f"env={nr_env['diff']:+.4f} | twins np_ref={tw_np['diff']:+.4f} env={tw_env['diff']:+.4f} "
            f"tb={tw_tb['diff']:+.4f} gp={tw_gp['diff']:+.4f}"
        )


if __name__ == "__main__":
    main()
