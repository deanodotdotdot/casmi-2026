"""Single Locked `boardsim_ac --split sealed_1_3` Check for T35 Winner (`t35_armB_cap3_rk15`).

Evaluates ONLY the single locked winner (`t35_armB_cap3_rk15_nonsealed.json`, trained strictly
on `dev_2_3` with 0 `sealed_1_3` clusters) paired against:
  - `shipped_0492` (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`)
  - `T15` Arm A (`specialist_v3_armA_htop1_zero_nonsealed` + `mc_t1p70_m20_t2p50`)
  - `T15` Arm B (`specialist_v3_armB_place1_unlocked_nonsealed` + `mc_p1_p40_m10_any`)
on `boardsim_ac --split sealed_1_3` (20 x 400 virtual boards, 420 clusters, 0 CASMI reads).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import bayes_slot_allocator as BSA
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import specialist_multicond as SM
from pipeline.results.w14_t35_bayes_rank1_placer import run_t35_bayes_rank1_placer as R

LOCKED_ARM = "t35_armB_cap3_rk15"


def main() -> int:
    t0 = time.time()
    report_path = R.RES_DIR / "t35_bayes_rank1_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("sealed_1_3_reads", 0) > 0:
        raise RuntimeError("sealed_1_3 was already read! Refusing second read.")

    R._log(f"Running SINGLE LOCKED boardsim_ac --split sealed_1_3 check for {LOCKED_ARM}...")
    t07_by_mol = R.load_t07_raw_w13c1_map()
    univ = R.load_dev04_universe(t07_by_mol)
    vouch_noref = R.load_vouch_cache(R.DEV04_DATASETS, mode="noref")

    export_path = R.WORK_DIR / "nonsealed_exports" / f"{LOCKED_ARM}_nonsealed.json"
    locked_alloc = BSA.BayesSlotAllocator.load_json(export_path)
    t15_ns_a = SM.load_multicond_specialist(R.T15_NONSEALED_ARMA_DIR)[0]
    t15_ns_b = SM.load_multicond_specialist(R.T15_NONSEALED_ARMB_DIR)[0]

    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_sealed = BAD.filter_manifest_by_split(manifest_full, split="sealed_1_3", sealed_confirm_locked=True)
    bs_sealed = BAC.BoardSimContext(manifest_sealed, log=R._log)
    assert bs_sealed.casmi_files_read == 0, f"CASMI lock violated: {bs_sealed.casmi_files_read}"
    boards_sealed = BAC.sample_virtual_boards(
        bs_sealed.manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE
    )
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    pol_0492 = spec_0492.build_admission_policy()

    precomp_sealed = R.precompute_boardsim_records(
        bs_sealed, boards_sealed, spec_0492, t07_by_mol, vouch_noref,
        univ["cluster_folds"], univ["parent_smiles_map"],
        arma_models=t15_ns_a, armb_models=t15_ns_b, use_oof_by_fold=False,
    )

    s_0492 = R._eval_ranker_on_boards(
        precomp_sealed,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], pol_0492, top_k=R.CUT) if r["novels"] else list(r["known_rows"][:R.CUT]),
        label="sealed_shipped_0492",
    )
    s_t15a = R._eval_ranker_on_boards(
        precomp_sealed,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armA"], R.T15_ARMA_POLICY, top_k=R.CUT) if r["novels"] else list(r["known_rows"][:R.CUT]),
        label="sealed_t15_armA",
    )
    s_t15b = R._eval_ranker_on_boards(
        precomp_sealed,
        lambda r: LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_t15_armB"], R.T15_ARMB_POLICY, top_k=R.CUT) if r["novels"] else list(r["known_rows"][:R.CUT]),
        label="sealed_t15_armB",
    )
    s_t35 = R._eval_ranker_on_boards(
        precomp_sealed,
        lambda r: locked_alloc.allocate(
            r["known_rows"], r["consensus_by_key"],
            novel_rows=r["novels"], novel_spec_probs=r["p_t15_armA"],
            vouched_rows=r["vouched_rows"], vouched_spec_probs=r["p_vouch_spec"],
            top_k=R.CUT,
        ),
        label=f"sealed_{LOCKED_ARM}",
    )

    sealed_report = {
        "locked_arm": LOCKED_ARM,
        "model_artifact": report["exported_nonsealed_artifacts"][LOCKED_ARM],
        "casmi_files_read": int(bs_sealed.casmi_files_read),
        "base_0492_default": round(s_0492["default_mrr"], 6),
        "base_0492_m6": round(s_0492["m6_mrr"], 6),
        "t15_armA_vs_0492": R.paired_cluster_bootstrap(s_t15a, s_0492),
        "t15_armB_vs_0492": R.paired_cluster_bootstrap(s_t15b, s_0492),
        "t35_vs_0492": R.paired_cluster_bootstrap(s_t35, s_0492),
        "t35_vs_t15_armA": R.paired_cluster_bootstrap(s_t35, s_t15a),
        "t35_vs_t15_armB": R.paired_cluster_bootstrap(s_t35, s_t15b),
    }

    report["sealed_1_3_reads"] = 1
    report["sealed_1_3_locked"] = sealed_report
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    v0 = sealed_report["t35_vs_0492"]
    va = sealed_report["t35_vs_t15_armA"]
    vb = sealed_report["t35_vs_t15_armB"]
    R._log(
        f"SEALED_1_3 LOCKED {LOCKED_ARM} ({time.time()-t0:.1f}s) |\n"
        f"  vs 0492:  def={v0['default']} | m6={v0['m6']} | C1={v0['per_stratum']['Class1_twins']} "
        f"C2A={v0['per_stratum']['Class2A_coconut']} C2B={v0['per_stratum']['Class2B_unannot']} "
        f"C3A={v0['per_stratum']['Class3A_1hop']} C3B={v0['per_stratum']['Class3B_cluster']} "
        f"H1={v0['h_top1_indb']} gen25={v0['mean_gen_in_top25']}\n"
        f"  vs T15A:  def={va['default']} | m6={va['m6']}\n"
        f"  vs T15B:  def={vb['default']} | m6={vb['m6']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
