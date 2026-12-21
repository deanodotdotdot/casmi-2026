"""MA-0A: combine the saved readings into `ma0a_report.json` and apply the pre-declared decision rules (no new reads).

Inputs (this directory): `per_view_scoring_run.json`, `standalone_variants.json`, `cube_readings.json` (pure spectral
`fix3` variance lock: the primary reading), `cube_read_trace.json`, `boardsim_dev_2_3_a2a3.json`,
`boardsim_dev_2_3_a1.json`, `boardsim_dev_2_3_oracle.json`, `view_depth_timing.json`, `std_lock_check.json`, the `judge_*_dev04.json.guard.json`
read traces, and `historical_t33_spbase/cube_readings.json` (the first reading, which locked spectral-plus-formula
variance through a copied column bug; kept only as a labelled historical comparison).

Rules (MA-0A brief and board post #26):
  A1 ships only if the nested-OOF paired difference on the no-GLACIER molecules has a 95% CI above 0 (noref), with no
     Enveda / TIMS Bench regression; otherwise DROP (a second DROP extending graveyard #107).
  A2 IN_DB_KILL_TEST = FAIL when the label-using per-view oracle has an upper 95% bound below +0.0020 on boardsim
     dev_2_3 `m6_sub1_calibrated` AND below +0.0050 on `enveda_0_4` (noref). The oracle applied is the FULL-STACK one
     (`d_oracle_stack`: per molecule, or per board observation, the best final reciprocal rank over flat pooling and
     each single view). The standalone-selected `d_oracle` is reported beside it for reference.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

RES = Path(__file__).resolve().parent
SL = ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_pubchem_only", "np_0_4", "dev_0_4")
MODES = ("noref", "twins", "nolib")


def _j(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def _cube(rec: dict, mode: str = "noref") -> dict:
    return {s: {k: rec[mode][s][k] for k in ("n", "base", "variant", "diff", "ci95", "better", "worse", "tied")} for s in SL}


def _board(rec: dict) -> dict:
    return {
        "expected_board_mrr": rec["expected_board_mrr"],
        "per_stratum": {s: {"delta": v["delta"], "ci95": v["ci95"]} for s, v in rec["per_stratum"].items()},
        "H_top1_indb": rec["H_top1_indb"],
        "n_changed_obs": rec["n_changed_obs"],
    }


def _board_guard(rec: dict) -> dict:
    g = rec["read_guard"]
    return {"all_molecule_reads_guarded": g["all_molecule_reads_guarded"], "n_process_reads": g["n_process_reads"],
            "n_dev_2_3_manifest_molecules": g["n_allowed_molecules"], "datasets": g["datasets"],
            "n_cube_fold_0_4_molecules_allowed": g["n_cube_fold_0_4_molecules_allowed"]}


def main() -> int:
    run = _j("per_view_scoring_run.json")
    sa = _j("standalone_variants.json")
    cube = _j("cube_readings.json")
    hist = _j("historical_t33_spbase/cube_readings.json")
    b23 = _j("boardsim_dev_2_3_a2a3.json")
    b1 = _j("boardsim_dev_2_3_a1.json")
    bor = _j("boardsim_dev_2_3_oracle.json")
    tm = _j("view_depth_timing.json")
    trace = _j("cube_read_trace.json")
    stdl = _j("std_lock_check.json")
    w14 = json.loads((RES.parent / "w14_t33_fast_bundle" / "judge_dev04_t07_t08_020_350_t27.json").read_text(encoding="utf-8"))

    # ---- read locks: measured traces ----
    judge_guards = {}
    for p in sorted(RES.glob("judge_*_dev04.json.guard.json")):
        g = json.loads(p.read_text(encoding="utf-8"))
        judge_guards[p.name] = {"n_reads": g["n_reads"], "all_molecule_reads_guarded": g["all_molecule_reads_guarded"],
                                "cube_reads": g["cube_reads"]}
    locks = {
        "casmi_files_read": 0, "sealed_1_3_rows_scored": 0,
        "how_measured": ("read_guard.py wraps pyarrow.parquet.read_table and pandas.read_parquet in every MA-0A evaluation process "
                         "(file-handle sources included) and pushes the cube's fold 0..4 molecule ids into every read "
                         "keyed by molecule_id or case_id, whatever its directory; each read is logged. The booleans below come from those logs. "
                         "A pathlib.Path source is logged by file name only."),
        "preparation_scripts_without_trace": ("score_per_view.py, build_variants.py and time_view_depth.py do not install read_guard; "
                                              "they filter inside each read with explicit fold 0..4 predicates and their lock fields "
                                              "are written by the script, not measured."),
        "strict_cube_process": {k: trace[k] for k in ("n_reads", "n_molecule_reads", "all_molecule_reads_guarded", "n_allowed_molecules")},
        "judge_receipts": judge_guards,
        "boardsim_a2a3": _board_guard(b23),
        "boardsim_a1": _board_guard(b1),
        "manifest_read": ("BAD.build_timstof_np_expanded_manifest() then filter_manifest_by_split(..., 'dev_2_3') at once, "
                          "before the guard is installed (the pattern the coordinator sanctioned in board post #14: the "
                          "congener split is computed from the whole manifest). No sealed_1_3 row is scored, printed or "
                          "inspected."),
        "history": ("Earlier outputs that read beyond folds 0..4 were deleted and regenerated: the first judge receipts read "
                    "the whole cube file; the second set read the frozen baseline table and the evaluation answers "
                    "without a predicate; a third set and a first guarded cube/board pass read the case_id-keyed "
                    "population tables whole; the first board runs read the cube, the W13-C1 score cache, Reach files "
                    "and spectra before filtering. Every number in this report comes from the final guarded runs."),
    }

    # ---- A1 ----
    a1 = cube["A1"]
    ng = a1["oof_vs_w14_full"]["noref"]["no_glacier"]
    a1_ship = ng["ci95"][0] > 0.0 and all(a1["oof_vs_w14_full"]["noref"][s]["worse"] == 0 for s in ("enveda_0_4", "timsbench"))
    a1_out = {
        "verdict": "KEEP_CANDIDATE" if a1_ship else "DROP",
        **{k: a1[k] for k in ("n_no_glacier", "by_dataset", "by_adducts", "by_regime", "by_fold", "n_t08_w_pub", "n_t08_w_base",
                               "grid", "chosen_w_by_outer_fold", "has_glacier_untouched", "comparison_to_t11_focused_arm")},
        "no_glacier_oof_vs_w14_full": {m: a1["oof_vs_w14_full"][m]["no_glacier"] for m in MODES},
        "slices_noref": {s: a1["oof_vs_w14_full"]["noref"][s] for s in SL},
        "boardsim_dev_2_3_by_weight": {w: _board(r) for w, r in b1["a1_route"].items()},
        "boardsim_n_no_glacier_molecules": b1["n_no_glacier_molecules"],
        "boardsim_n_no_glacier_board_obs": b1["n_no_glacier_board_obs"],
        "historical_t33_spbase": {"chosen_w_by_outer_fold": hist["A1"]["chosen_w_by_outer_fold"],
                                  "no_glacier_noref": hist["A1"]["oof_vs_w14_full"]["noref"]["no_glacier"]},
    }

    # ---- A2 ----
    a2 = {}
    for v in ("b_formate_equal", "c_rel_h1", "c_rel_both", "d_oracle", "d_oracle_single", "d_maxv"):
        a2[v] = {
            "standalone_vs_a_flat": {s: sa["standalone"]["vs_a_flat"][v][s] for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_pubchem_only")},
            "full_stack_dev04_vs_a_flat": {m: _cube(cube["A2"][v], m) for m in MODES},
            "boardsim_dev_2_3_vs_t07_cache": _board(b23["variants"][v]),
        }
    a2["d_oracle"]["note"] = ("standalone-selected: per molecule the view whose STANDALONE rank of the answer is best; "
                              "not an upper bound through the stack")
    a2["d_oracle_stack"] = {
        "definition": ("label-using: per molecule (cube) or per board observation (board) the best FINAL reciprocal rank "
                       "over flat pooling and each single-view cache view_00..view_15, each run through the stack"),
        "views": cube["A2"]["d_oracle_stack"]["_views"],
        "full_stack_dev04_vs_a_flat": {m: _cube(cube["A2"]["d_oracle_stack"], m) for m in MODES},
        "boardsim_dev_2_3_vs_a_flat": _board(bor["oracle_vs_a_flat"]),
        "boardsim_per_view_m6_sub1_vs_a_flat": bor["per_view_vs_a_flat_m6_sub1"],
    }
    env_hi = cube["A2"]["d_oracle_stack"]["noref"]["enveda_0_4"]["ci95"][1]
    b_hi = bor["oracle_vs_a_flat"]["expected_board_mrr"]["m6_sub1_calibrated"]["ci95"][1]
    kill = {
        "rule": ("FAIL if the full-stack single-view oracle's upper 95% bound < +0.0020 on boardsim dev_2_3 "
                 "m6_sub1_calibrated AND < +0.0050 on enveda_0_4 (noref)"),
        "oracle": "d_oracle_stack",
        "enveda_0_4_noref_ci95_hi": env_hi,
        "dev_2_3_m6_sub1_ci95_hi": b_hi,
        "IN_DB_KILL_TEST": "FAIL" if (env_hi < 0.0050 and b_hi < 0.0020) else "PASS",
        "standalone_selected_d_oracle_for_reference": {
            "enveda_0_4_noref_ci95_hi": cube["A2"]["d_oracle"]["noref"]["enveda_0_4"]["ci95"][1],
            "dev_2_3_m6_sub1_ci95_hi": b23["variants"]["d_oracle"]["expected_board_mrr"]["m6_sub1_calibrated"]["ci95"][1]},
        "scope": ("Bounds a per-molecule choice of ONE view (or flat pooling) judged on final ranks; it does not bound "
                  "every possible pooling function (e.g. a per-candidate mixture of views). Cube leg = full w14_full "
                  "stack (Track 1C, then the T08 W13-C1 blend, T27). Board leg = the reduced stack of run_boardsim.py "
                  "(stages 1-4 with T07/T08/T27 and the shipped Reach specialists; T15 v3 and the T35 allocator are not "
                  "refit)."),
        "historical_t33_spbase_d_oracle_enveda_noref": {k: hist["A2"]["d_oracle"]["noref"]["enveda_0_4"][k] for k in ("diff", "ci95")},
    }

    # ---- A3 ----
    t_runs = tm["seconds_runs"]
    a3 = {
        "view_count_histograms": sa["view_count_histograms"],
        "standalone_vs_all": {v: {s: sa["standalone"]["vs_a_flat"][v][s] for s in ("enveda_0_4", "timsbench", "public_np_0_4")} for v in ("v3", "v6", "v9")},
        "full_stack_dev04_vs_all_noref": {v: _cube(cube["A3"]["vs_all"][v]) for v in ("v3", "v6", "v9")},
        "full_stack_dev04_vs_v3_noref": {v: _cube(cube["A3"]["vs_v3"][v]) for v in ("v6", "v9", "all")},
        "boardsim_dev_2_3_vs_t07_cache": {v: _board(b23["variants"][v]) for v in ("v3", "v6", "v9")},
        "cpu_timing": tm,
        "cpu_ratio_all_to_v3": {"median_of_medians": tm["ratio_to_V3"]["all"],
                                "range_over_runs": [min(t_runs["all"]) / max(t_runs["V<=3"]), max(t_runs["all"]) / min(t_runs["V<=3"])],
                                "note": "two runs per depth; the two V<=3 runs differ by 1.8x, so the ratio is not precise"},
    }

    # ---- baseline vs the Wave 14 receipt ----
    base_cmp = {m: {s: {"ma0a_fix3_fold0_4_only": cube["baseline_means"][m][s],
                        "ma0a_t33_fold0_4_only_historical": hist["baseline_means"][m][s],
                        "w14_receipt_t33_whole_cube": w14["report"][m][s]["variant"]} for s in SL} for m in MODES}

    out = {
        "schema": "w15_ma0a_report/v2",
        "compute_units": 0.0, "gpus": 0,
        "locks": locks,
        "per_view_scoring": {k: run[k] for k in ("checkpoint_sha256", "flags", "n_molecules", "n_shortlist_rows", "n_spectra", "wall_seconds")},
        "t07_reproduction": {"standalone_a_flat": {s: sa["standalone"]["baseline_a_flat"][s]["blend"] for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4")},
                             "score_parity": sa["t07_parity"],
                             "full_stack_a_flat_identical_to_t07_cache": cube["a_flat_vs_t07_identical_rr"],
                             "view_buckets_standalone": {s: sa["standalone"]["baseline_a_flat"][s]["by_bucket"] for s in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4")}},
        "baseline_vs_wave14_receipt": {
            "note": ("The Wave 14 receipt scored the whole cube file (3,402 molecules) with a spectral-plus-formula variance "
                     "lock. MA-0A reads folds 0..4 only (3,370 molecules), so Track 1C batch networking forms its batches "
                     "from fewer molecules, and the primary MA-0A reading locks pure spectral variance (fix3). Every MA-0A "
                     "difference is paired inside one context."),
            "by_mode": base_cmp},
        "variance_lock_measured": {"spectral_base": stdl["spectral_base"], "max_abs_std_ratio_err": stdl["max_abs_std_ratio_err"],
                                   "n_calls": sum(r["n_calls"] for r in stdl["runs"].values())},
        "w14_full_dev04_fix3": cube["baseline_means"],
        "boardsim_dev_2_3_reduced_stack_baseline": b23["baseline_expected_board_mrr"],
        "A1_no_glacier_route": a1_out,
        "A2_pooling": a2,
        "A2_kill_test": kill,
        "A3_view_depth": a3,
    }
    (RES / "ma0a_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"A1": a1_out["verdict"], "A1_ng": [ng["diff"], ng["ci95"]],
                      "kill": {k: kill[k] for k in ("enveda_0_4_noref_ci95_hi", "dev_2_3_m6_sub1_ci95_hi", "IN_DB_KILL_TEST")},
                      "locks_ok": [locks["strict_cube_process"]["all_molecule_reads_guarded"],
                                   all(g["all_molecule_reads_guarded"] for g in judge_guards.values()),
                                   locks["boardsim_a2a3"]["all_molecule_reads_guarded"], locks["boardsim_a1"]["all_molecule_reads_guarded"]]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
