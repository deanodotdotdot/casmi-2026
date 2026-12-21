"""Phase 5B: Final Unified Pos+Neg W12 #59 Stacked on `reach_v4_shift` (`main` Champion) — Nested OOF LAO + Official Judge.

Zero GPU, zero CASMI reads, zero writes to main/build/.
Merges all 13,002 Pos + 2,742 net-new Neg Stage-2 scores onto the exact `wave_d_s4` combiner scale,
evaluates unified Pos+Neg `#59` (`839,012`-row `coconut_glacier_parents.parquet`) stacked on
`reach_v4_shift` (`0.50*p_v1 + 0.50*p_v1_shift`) via production `LIR.admit_specialist_candidates`
(`0.0` prod-vs-bench divergence), runs 10,000-rep paired bootstrap vs `reach_v4_shift` & `reach_v3_p12_hygiene`,
and runs official `judge.py lao` + `judge.py dirs`.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_idea36_parent_shift import bench_01_diagnose_and_ensemble as B36
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4_stage2_lao as P4
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4b_stack_on_v4_shift as P4B

RES_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w12_coconut_glacier_parents"
STAGE1_PN_PQ = WORK_OUT / "dev04_pos_neg_stage1_candidates.parquet"
NEG_STAGE2_DIR = WORK_OUT / "stage2_neg_scores"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def merge_neg_stage2_scores(
    st: Mapping[str, Any],
    smap_pos: dict[str, dict[tuple[str, str], dict[str, float]]],
) -> tuple[dict[str, dict[tuple[str, str], dict[str, float]]], dict[str, Any]]:
    """Verify & map the 2,742 net-new Neg Stage-2 scores onto the `wave_d_s4` combiner scale and merge with Pos."""
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)

    smap_pn = {ds: dict(m) for ds, m in smap_pos.items()}
    vrep: dict[str, Any] = {}
    tot_neg = 0

    for ds in ("enveda_natural_products", "public_natural_products"):
        CBS.enforce_casmi_lock(dataset=ds)
        sp = NEG_STAGE2_DIR / ds / "scores.parquet"
        rp = NEG_STAGE2_DIR / ds / "scores.record.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        if rec.get("parity_config", {}).get("tf32_disabled") is not True:
            raise RuntimeError(f"{ds} neg: tf32_disabled is not True")
        df = pq.read_table(sp).to_pandas().rename(columns=P2.RENAME)[P2.STAGE2_COLS].copy()
        df["molecule_id"] = df["molecule_id"].astype(str)
        df["key"] = df["key"].astype(str)
        tot_neg += int(len(df))

        for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
            n_bad = int((~np.isfinite(df[col].to_numpy(np.float64))).sum())
            if n_bad:
                raise RuntimeError(f"{ds} neg: {n_bad} non-finite values in {col}")
        g_or_i = np.isfinite(df["glacier_v2"].to_numpy(np.float64)) | np.isfinite(df["iceberg_bf"].to_numpy(np.float64))
        if not bool(g_or_i.all()):
            raise RuntimeError(f"{ds} neg: {int((~g_or_i).sum())} rows missing both glacier_v2 and iceberg_bf")

        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mol_to_idx = {str(m): i for i, m in enumerate(known["mols"])}
        vm = df["molecule_id"].map(mol_to_idx)
        ok = vm.notna().to_numpy()
        df = df.loc[ok].reset_index(drop=True)
        vm_arr = vm.loc[ok].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr,
            rk_v,
            df["glacier_v2"].to_numpy(np.float64),
            df["flare_v1"].to_numpy(np.float64),
            df["flare_v2"].to_numpy(np.float64),
            df["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        df["rk_v"] = rk_v
        df["sp_neural"] = sp_v
        for r in df.itertuples(index=False):
            smap_pn[ds][(str(r.molecule_id), str(r.key))] = {
                "sp_neural": float(r.sp_neural),
                "rk_v": float(r.rk_v),
                "cos_A_ema": float(r.cos_A_ema),
                "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67),
                "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(r.glacier_v2),
                "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2),
                "iceberg_bf": float(r.iceberg_bf),
            }
        vrep[ds] = {
            "n_scored_neg": int(len(df)),
            "tf32_disabled": True,
            "scores_sha256": rec["output"]["scores_sha256"],
        }
        _log(f"  Verified & mapped Neg [{ds}]: {len(df):,} pairs")
    vrep["total_neg_scored"] = tot_neg
    return smap_pn, vrep


def run_judge_vs_v4shift(
    tag: str,
    st: Mapping[str, Any],
    items_by_mode: Mapping[str, Sequence[Mapping[str, Any]]],
    res_by_mode: Mapping[str, Mapping[str, Any]],
    v4shift_by_mode: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    P2.EVAL_DIR = WORK_OUT / "phase5b_judge_dirs"
    P2.RECORD_DIR = RES_DIR
    out_j: dict[str, Any] = {}
    cand_root = None
    base_root = None
    for mode in MODES:
        cand_root = P2.write_variant_dirs(st, tag, mode, items_by_mode[mode], res_by_mode[mode])
        base_root = P2.write_variant_dirs(st, "reach_v4_shift", mode, items_by_mode[mode], v4shift_by_mode[mode])
        out_j[f"lao_{mode}"] = P2.judge_lao(tag, cand_root, mode)

    dirs_json = RES_DIR / f"judge_dirs_{tag}_condA_vs_v4shift_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
        "--base-noref-dir", str(base_root / "cond_a" / "noref"), "--noref-dir", str(cand_root / "cond_a" / "noref"),
        "--base-twins-dir", str(base_root / "cond_a" / "twins"), "--twins-dir", str(cand_root / "cond_a" / "twins"),
        "--tier", "dev04", "--out-json", str(dirs_json), "--no-log",
    ], check=True)
    out_j["dirs_condA_vs_v4shift"] = json.loads(dirs_json.read_text(encoding="utf-8"))
    return out_j


def main() -> int:
    t0 = time.time()
    P36._register_shift_schema()
    B36.N_WORKERS = 14

    _log("=== Step 1: Loading static dev04 cube & merging 13,002 Pos + 2,742 Neg Stage-2 scores ===")
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    smap_pos, vrep_pos = P4.verify_and_map_stage2_scores(st)
    smap_pn, vrep_neg = merge_neg_stage2_scores(st, smap_pos)

    df_pn = pq.read_table(STAGE1_PN_PQ).to_pandas()
    df_pn["molecule_id"] = df_pn["molecule_id"].astype(str)
    df_pn["key"] = df_pn["key"].astype(str)
    c59_pn_k20 = P4.build_59_cands_by_mol(df_pn, 0.60, 20)

    _log("=== Step 2: Rebuilding `reach_v4_shift` (`0.50*p_v1 + 0.50*p_v1_shift`) & `reach_v3_p12_hygiene` ===")
    items_hyg = {}
    mods_v1 = {}
    probs_v1 = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        m1, pA, pB = P4B.fit_oof_models(hyg_it, LIR.FEATURE_SCHEMA_V1)
        mods_v1[mode] = m1
        probs_v1[mode] = (pA, pB)

    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, _ = B36.build_or_load_shift_sims(items_hyg, q_specs)
    all_csmis = {str(g.get("smiles", "")) for m in MODES for it in items_hyg[m] for novs in (it["novA"], it["novB"]) for g in novs if g.get("smiles")}
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, _ = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    mods_sh = {}
    probs_sh = {}
    for mode in MODES:
        msh, pA, pB = P4B.fit_oof_models(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        mods_sh[mode] = msh
        probs_sh[mode] = (pA, pB)

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}
    res_hyg: dict[str, Any] = {}
    res_v4_shift: dict[str, Any] = {}
    for mode in MODES:
        res_hyg[mode] = B36.eval_with_policy(items_hyg[mode], probs_v1[mode][0], probs_v1[mode][1], P1.REACH_V3_P12)
        pA_50 = B36.blend_probs(probs_v1[mode][0], probs_sh[mode][0], 0.50)
        pB_50 = B36.blend_probs(probs_v1[mode][1], probs_sh[mode][1], 0.50)
        res_v4_shift[mode] = B36.eval_with_policy(items_sh[mode], pA_50, pB_50, B36.REACH_V4_POLICY)
        frames.setdefault("reach_v3_p12_hygiene", {})[mode] = P2.per_molecule_frame(st, res_hyg[mode], mode)
        frames.setdefault("reach_v4_shift", {})[mode] = P2.per_molecule_frame(st, res_v4_shift[mode], mode)

    _log("=== Step 3: Evaluating Unified Pos+Neg `#59` stacked on `reach_v4_shift` ===")
    fb_p4 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=3, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    fb_p8 = LIR.SpecialistAdmissionPolicy(
        kmax=1, protect_top_m=3, min_place=8, protect_library_hits=True,
        prob_threshold_slot1=0.999, prob_threshold_slot2=0.999,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )

    variants = (
        ("p59_posneg_p4_v1", fb_p4, 0.0),
        ("p59_posneg_p4_ens50", fb_p4, 0.50),
        ("p59_posneg_p8_v1", fb_p8, 0.0),
        ("p59_posneg_p8_ens50", fb_p8, 0.50),
    )

    paired_vs_v4shift: dict[str, Any] = {}
    paired_vs_hyg: dict[str, Any] = {}
    summaries: dict[str, Any] = {}
    for tag, pol, alpha in variants:
        for mode in MODES:
            res = P4B.eval_fb_59(items_hyg[mode], res_v4_shift[mode], mods_v1[mode], mods_sh[mode], c59_pn_k20, st, smap_pn, pol, blend_alpha=alpha)
            results.setdefault(tag, {})[mode] = res
            frames.setdefault(tag, {})[mode] = P2.per_molecule_frame(st, res, mode)
        paired_vs_v4shift[tag] = {m: P2.paired_table(frames[tag][m], frames["reach_v4_shift"][m], masks) for m in MODES}
        paired_vs_hyg[tag] = {m: P2.paired_table(frames[tag][m], frames["reach_v3_p12_hygiene"][m], masks) for m in MODES}
        summaries[tag] = {m: P2.slice_summary(frames[tag][m], masks) for m in MODES}
        d = paired_vs_v4shift[tag]["noref"]
        dt = paired_vs_v4shift[tag]["twins"]
        dh = paired_vs_hyg[tag]["noref"]
        s = summaries[tag]["noref"]
        _log(
            f"[{tag:22s}] vs_v4shift noref: np={d['np_annotated']['delta_net25']:+.4f}{d['np_annotated']['delta_net25_ci95']} "
            f"ev={d['enveda_0_4']['delta_net25']:+.4f}{d['enveda_0_4']['delta_net25_ci95']} "
            f"tb={d['timsbench']['delta_net25']:+.4f} cho={d['np_cho']['delta_net25']:+.4f} pc={d['dev_pubchem_only']['delta_net25']:+.4f} "
            f"| tw_np={dt['np_annotated']['delta_net25']:+.4f}{dt['np_annotated']['delta_net25_ci95']} "
            f"| vs_hyg: np={dh['np_annotated']['delta_net25']:+.4f} ev={dh['enveda_0_4']['delta_net25']:+.4f} "
            f"| H1={s['np_annotated']['H_top1']:.4f} genA={s['dev_0_4']['gen_A']:.3f}"
        )

    _log("=== Step 4: Running official `judge.py lao` + `judge.py dirs` on `p59_posneg_p4_v1` & `p59_posneg_p8_v1` ===")
    judge_out = {
        "p59_posneg_p4_v1": run_judge_vs_v4shift("p59_posneg_p4_v1", st, items_hyg, results["p59_posneg_p4_v1"], res_v4_shift),
        "p59_posneg_p8_v1": run_judge_vs_v4shift("p59_posneg_p8_v1", st, items_hyg, results["p59_posneg_p8_v1"], res_v4_shift),
    }
    for jt, jd in judge_out.items():
        for k, v in jd.items():
            _log(f"  judge[{jt}][{k}]: verdict={v.get('verdict')}")

    out = {
        "title": "W12 #59 Phase 5B: Unified Pos+Neg GLACIER v2 PredictedParentIndex Stacked on reach_v4_shift",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "pos_stage2_verification": vrep_pos,
        "neg_stage2_verification": vrep_neg,
        "baselines": {
            "reach_v3_p12_hygiene": {m: P2.slice_summary(frames["reach_v3_p12_hygiene"][m], masks) for m in MODES},
            "reach_v4_shift": {m: P2.slice_summary(frames["reach_v4_shift"][m], masks) for m in MODES},
        },
        "variants": summaries,
        "paired_vs_v4shift": paired_vs_v4shift,
        "paired_vs_hyg": paired_vs_hyg,
        "official_judge": judge_out,
    }
    out_json = RES_DIR / "phase5b_pos_neg_lao_report.json"
    DC._atomic_write_json(out_json, out)
    _log(f"Saved {out_json} in {out['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
