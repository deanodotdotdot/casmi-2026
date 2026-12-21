"""Step 2: End-to-End `dev04` Nested OOF `judge.py lao` + `judge.py dirs` Evaluation for `#59` Parent Retrieval Upgrade.

Evaluates `shipped_p59` and `pareto1/2/3` (plus tail-only `min_place=8` ablations) stacked on
`wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json` (`0.50*p_v1 + 0.50*p_v1_shift`, `#51a` e180-filtered,
`tier1=0.82/1.5, tier2=0.70/1.0, tier3=0.60`) in BOTH `noref` and `twins`.

Hard invariants:
  - ZERO CASMI reads (`CBS.enforce_casmi_lock` on every dataset).
  - ZERO prior shrinkage (`prior = 0.0` on all generated candidates).
  - `H_top1 == 0.0000` enforced (`protect_top_m >= 3`, `min_place >= 4`, `tier1_prob = None`).
  - Frozen OOF live specialist (`v1`, zero refit dilution) + production `LIR.admit_specialist_candidates`.
  - Official `judge.py lao --baseline-lao` + `judge.py dirs --tier dev04` vs `tier_cal_plus_shipped_p59`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4_stage2_lao as P4
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4b_stack_on_v4_shift as P4B
from pipeline.results.track2_w12_idea36_parent_shift import bench_01_diagnose_and_ensemble as B36
from pipeline.results.track2_w13_p59_parent_retrieval import export_step1_colab_plan as EXP
from pipeline.results.track2_w13_p59_parent_retrieval import run_step1_parent_retrieval_sweep as S1

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = S1.WORK_DIR
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
DEFAULT_SCORES_PQ = WORK_DIR / "stage2_colab_scores" / "scores.parquet"
MODES: tuple[str, ...] = ("noref", "twins")
CUT = 25

TIER_CAL_POLICY = S1.TIER_CAL_POLICY

FB_POLICY_P4 = LIR.SpecialistAdmissionPolicy(
    kmax=2,
    protect_top_m=3,
    min_place=4,
    protect_library_hits=True,
    prob_threshold_slot1=0.12,
    prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.5,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)

FB_POLICY_P8 = LIR.SpecialistAdmissionPolicy(
    kmax=1,
    protect_top_m=3,
    min_place=8,
    protect_library_hits=True,
    prob_threshold_slot1=0.999,
    prob_threshold_slot2=0.999,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.5,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_and_map_combined_scores(
    scores_parquet: Path,
    *,
    record_json: Path | None = None,
) -> tuple[dict[str, dict[tuple[str, str], dict[str, float]]], dict[str, Any]]:
    """Verify combined `all_dev04` Stage-2 scores and map onto exact `wave_d_s4` combiner scale per dataset."""
    if not scores_parquet.is_file():
        raise FileNotFoundError(f"Missing Stage-2 scores parquet: {scores_parquet}")

    rec_meta: dict[str, Any] = {}
    if record_json is None:
        cand_rec = scores_parquet.with_name("scores.record.json")
        if cand_rec.is_file():
            record_json = cand_rec
    if record_json is not None and record_json.is_file():
        rec = json.loads(record_json.read_text(encoding="utf-8"))
        if rec.get("parity_config", {}).get("tf32_disabled") is not True:
            raise RuntimeError(f"tf32_disabled is not True in {record_json}")
        rec_meta = {
            "record_json": str(record_json),
            "tf32_disabled": True,
            "scores_sha256": rec.get("output", {}).get("scores_sha256"),
        }

    raw_df = pq.read_table(scores_parquet).to_pandas()
    raw_df = raw_df.rename(columns=P2.RENAME)[P2.STAGE2_COLS].copy()
    raw_df["molecule_id"] = raw_df["molecule_id"].astype(str)
    raw_df["key"] = raw_df["key"].astype(str)

    for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
        n_bad = int((~np.isfinite(raw_df[col].to_numpy(np.float64))).sum())
        if n_bad:
            raise RuntimeError(f"Stage-2 scores have {n_bad} non-finite values in {col}")
    g_or_i = np.isfinite(raw_df["glacier_v2"].to_numpy(np.float64)) | np.isfinite(raw_df["iceberg_bf"].to_numpy(np.float64))
    if not bool(g_or_i.all()):
        raise RuntimeError(f"Stage-2 scores have {int((~g_or_i).sum())} rows missing both glacier_v2 and iceberg_bf")

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)

    smap_by_ds: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    per_ds_counts: dict[str, int] = {}

    for ds in S1.ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mol_to_idx = {str(m): i for i, m in enumerate(known["mols"])}

        # Start with existing SCORE_CACHE rows for this dataset, then overlay newly scored rows
        parts: list[pd.DataFrame] = []
        sc_p = CACHE_DIR / f"{ds}_stage2_scores.parquet"
        if sc_p.is_file():
            cdf = pq.read_table(sc_p).to_pandas().rename(columns=P2.RENAME)[P2.STAGE2_COLS].copy()
            cdf["molecule_id"] = cdf["molecule_id"].astype(str)
            cdf["key"] = cdf["key"].astype(str)
            parts.append(cdf)
        sub_new = raw_df[raw_df["molecule_id"].isin(mol_to_idx)].copy()
        per_ds_counts[ds] = int(len(sub_new))
        parts.append(sub_new)

        df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="last")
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
        ds_map: dict[tuple[str, str], dict[str, float]] = {}
        for r in df.itertuples(index=False):
            ds_map[(str(r.molecule_id), str(r.key))] = {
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
        smap_by_ds[ds] = ds_map
        _log(f"  Mapped [{ds}]: {per_ds_counts[ds]:,} new Stage-2 pairs (+cache -> {len(ds_map):,} total)")

    vrep = {
        **rec_meta,
        "total_new_scored_rows": int(len(raw_df)),
        "per_ds_new_scored": per_ds_counts,
    }
    return smap_by_ds, vrep


def build_config_cands_by_mol(
    cfg: Mapping[str, Any],
    parent_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    edges_df: pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    """Reconstruct exact Stage-1 FLARE-v2 top-K candidate list per molecule for a Pareto config."""
    scores = S1.compute_metric_scores(parent_df)[str(cfg["metric"])]
    min_score = float(cfg["min_score"])
    min_mp = int(cfg["min_mp"])
    max_parents = int(cfg["max_parents"])
    top_k = int(cfg["top_k"])

    edge_lookup: dict[tuple[str, str, int, int], list[tuple[str, str]]] = {}
    for r in edges_df.itertuples(index=False):
        edge_lookup.setdefault(
            (str(r.molecule_id), str(r.parent_ik14), int(r.target_fkey), int(r.delta_idx)), []
        ).append((str(r.key), str(r.best_reaction)))

    cand_lookup = {
        (str(r.molecule_id), str(r.key)): (
            str(r.smiles), int(r.formula_key), float(r.flare_v2), bool(r.keep_A), bool(r.keep_B),
        )
        for r in cand_df.itertuples(index=False)
    }

    p_ik14 = parent_df["parent_ik14"].to_numpy()
    p_tfk = parent_df["target_fkey"].to_numpy(np.int64)
    p_didx = parent_df["delta_idx"].to_numpy(np.int64)
    p_mc = parent_df["modcos"].to_numpy(np.float64)
    p_mp = parent_df["n_matched"].to_numpy(np.int64)

    out: dict[str, list[dict[str, Any]]] = {}
    for mid, idxs in parent_df.groupby("molecule_id", sort=False).groups.items():
        mid_s = str(mid)
        pidxs = np.asarray(idxs, dtype=np.int64)
        sc_m = scores[pidxs]
        mp_m = p_mp[pidxs]
        ok = (sc_m >= min_score) & (mp_m >= min_mp)
        if not np.any(ok):
            continue
        ok_idxs, ok_sc, ok_mp = pidxs[ok], sc_m[ok], mp_m[ok]
        ord_i = np.lexsort((-ok_mp, -ok_sc))

        seen_ik: set[str] = set()
        cand_best: dict[str, tuple[float, float, int, str, str]] = {}
        for oi in ord_i:
            gi = int(ok_idxs[oi])
            ik = str(p_ik14[gi])
            if ik in seen_ik:
                continue
            seen_ik.add(ik)
            psc = float(scores[gi])
            mc_v = float(p_mc[gi])
            mp_v = int(p_mp[gi])
            for ck, rname in edge_lookup.get((mid_s, ik, int(p_tfk[gi]), int(p_didx[gi])), ()):
                prev = cand_best.get(ck)
                if prev is None or psc > prev[0]:
                    cand_best[ck] = (psc, mc_v, mp_v, ik, rname)
            if len(seen_ik) >= max_parents:
                break
        if not cand_best:
            continue

        pre64 = sorted(cand_best.items(), key=lambda x: (-x[1][0], x[0]))[:64]
        rows: list[dict[str, Any]] = []
        for ck, (psc, mc_v, mp_v, pik, rname) in pre64:
            info = cand_lookup.get((mid_s, ck))
            if info is None:
                continue
            smi, fk, fl_sc, kA, kB = info
            rows.append({
                "molecule_id": mid_s,
                "key": ck,
                "smiles": smi,
                "formula_key": fk,
                "best_parent_key": pik,
                "parent_modcos": mc_v,
                "parent_score": psc,
                "parent_n_matched": mp_v,
                "best_reaction": rname,
                "flare_v2": fl_sc,
                "keep_A": kA,
                "keep_B": kB,
            })
        rows.sort(key=lambda r: (-float(r["flare_v2"]), -float(r["parent_score"]), str(r["key"])))
        out[mid_s] = rows[:top_k]
    return out


def eval_p59_variant(
    items: Sequence[Mapping[str, Any]],
    base_res: Mapping[str, Any],
    pA_live_ens: Sequence[np.ndarray],
    pB_live_ens: Sequence[np.ndarray],
    models_v1: Mapping[int, Any],
    cands59: Mapping[str, list[dict[str, Any]]],
    st: Mapping[str, Any],
    smap_59: Mapping[str, Mapping[tuple[str, str], dict[str, float]]],
    policy_59: LIR.SpecialistAdmissionPolicy,
    *,
    trigger: str = "fb_lt2",
) -> dict[str, Any]:
    """Evaluate a `#59` config stacked on `tier_cal` with exact production `LIR.admit_specialist_candidates`."""
    if trigger not in ("fb_lt2", "fb_lt2_or_p30"):
        raise ValueError(f"Unsupported trigger: {trigger!r}")
    out: dict[str, Any] = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}

    for i, it in enumerate(items):
        mid = str(it["molecule_id"])
        ds = str(it["dataset"])
        mA_live = base_res["admA"][i]
        mB_live = base_res["admB"][i]
        raw = cands59.get(mid)
        fold = int(it["fold"])
        if raw and fold in models_v1:
            spec1 = models_v1[fold]
            known_ch_map = st["per_ds"][ds]["known_ch_map"]
            smap_ds = smap_59[ds]

            def _score_and_admit(m_live, krows, lnovs, p_live, cond_col: str):
                if any(bool(r.get("promoted", False)) for r in m_live):
                    return m_live
                n_live = sum(1 for r in m_live if bool(r.get("is_generated", False)))
                if trigger == "fb_lt2":
                    if n_live >= 2:
                        return m_live
                else:
                    max_p = float(np.max(p_live)) if len(p_live) else 0.0
                    if n_live >= 2 and max_p >= 0.30:
                        return m_live
                ctx, fk_map, def_f = P4._build_known_ctx(krows, mid, known_ch_map)
                nov59 = P4._make_59_novels(mid, raw, krows, lnovs, smap_ds, fk_map, def_f, cond_col=cond_col)
                if not nov59:
                    return m_live
                X1 = LIR.extract_pool_features(nov59, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                p = spec1.predict_proba(X1)
                return LIR.admit_specialist_candidates(m_live, nov59, p, policy_59, top_k=CUT)

            mA = _score_and_admit(mA_live, it["rows_A"], it["novA"], pA_live_ens[i], "keep_A")
            mB = _score_and_admit(mB_live, it["rows_B"], it["novB"], pB_live_ens[i], "keep_B")
        else:
            mA, mB = mA_live, mB_live

        out["mid"].append(mid)
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def run_official_judge(
    tag: str,
    base_tag: str,
    st: Mapping[str, Any],
    items_by_mode: Mapping[str, Sequence[Mapping[str, Any]]],
    res_by_mode: Mapping[str, Mapping[str, Any]],
    base_by_mode: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Run official `judge.py lao --baseline-lao` and `judge.py dirs --tier dev04`."""
    judge_dir = WORK_DIR / "step2_judge_dirs"
    P2.EVAL_DIR = judge_dir
    P2.RECORD_DIR = RES_DIR
    out_j: dict[str, Any] = {}
    cand_root = None
    base_root = None

    for mode in MODES:
        cand_root = P2.write_variant_dirs(st, tag, mode, items_by_mode[mode], res_by_mode[mode])
        base_root = P2.write_variant_dirs(st, base_tag, mode, items_by_mode[mode], base_by_mode[mode])

        # Base-A dir (wave_d_s4_t1a)
        base_a_dir = judge_dir / "base_a" / mode
        for ds in S1.ALL_DEV_DATASETS:
            ba = base_a_dir / ds
            ba.mkdir(parents=True, exist_ok=True)
            for fn in ("molecules.parquet", "ranked.parquet"):
                if not (ba / fn).is_file():
                    (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())

        # Save baseline per-mol LAO parquet for --baseline-lao
        base_pm = judge_dir / f"{base_tag}_{mode}_per_mol.parquet"
        base_json = judge_dir / f"judge_lao_{base_tag}_{mode}_dev04.json"
        if not base_pm.is_file():
            subprocess.run([
                sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
                "--base-a-dir", str(base_a_dir),
                "--cond-a-dir", str(base_root / "cond_a" / mode),
                "--cond-b-dir", str(base_root / "cond_b" / mode),
                "--mode", mode, "--tier", "dev04",
                "--save-per-mol-parquet", str(base_pm),
                "--out-json", str(base_json), "--no-log",
            ], check=True)

        inc_json = RES_DIR / f"judge_lao_{tag}_vs_{base_tag}_{mode}_dev04.json"
        subprocess.run([
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
            "--base-a-dir", str(base_a_dir),
            "--cond-a-dir", str(cand_root / "cond_a" / mode),
            "--cond-b-dir", str(cand_root / "cond_b" / mode),
            "--baseline-lao", str(base_pm),
            "--mode", mode, "--tier", "dev04",
            "--out-json", str(inc_json), "--no-log",
        ], check=True)
        out_j[f"lao_inc_{mode}"] = json.loads(inc_json.read_text(encoding="utf-8"))

    dirs_json = RES_DIR / f"judge_dirs_{tag}_condA_vs_{base_tag}_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
        "--base-noref-dir", str(base_root / "cond_a" / "noref"),
        "--noref-dir", str(cand_root / "cond_a" / "noref"),
        "--base-twins-dir", str(base_root / "cond_a" / "twins"),
        "--twins-dir", str(cand_root / "cond_a" / "twins"),
        "--tier", "dev04", "--out-json", str(dirs_json), "--no-log",
    ], check=True)
    out_j["dirs_condA"] = json.loads(dirs_json.read_text(encoding="utf-8"))
    return out_j


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Step 2 dev04 LAO & dirs evaluation for #59 parent retrieval upgrade.")
    ap.add_argument("--scores-parquet", type=Path, default=DEFAULT_SCORES_PQ)
    ap.add_argument("--record-json", type=Path, default=None)
    ap.add_argument("--n-workers", type=int, default=4)
    args = ap.parse_args(argv)

    t0 = time.time()
    P36._register_shift_schema()
    B36.N_WORKERS = max(1, int(args.n_workers))
    B36.WORK_DIR = WORK_DIR
    B36.SIM_CACHE_PATH = WORK_DIR / "glacier_v2_shift_sim_cache.parquet"

    _log("=== Step 2.1: Verifying & mapping combined all_dev04 Stage-2 scores ===")
    smap_59, vrep = verify_and_map_combined_scores(args.scores_parquet, record_json=args.record_json)

    _log("=== Step 2.2: Rebuilding exact `tier_cal` baseline (0.50*p_v1 + 0.50*p_v1_shift, #51a e180) ===")
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]

    items_hyg: dict[str, list[dict[str, Any]]] = {}
    mods_v1: dict[str, dict[int, Any]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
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
    all_csmis = {
        str(g.get("smiles", ""))
        for m in MODES
        for it in items_hyg[m]
        for novs in (it["novA"], it["novB"])
        for g in novs
        if g.get("smiles")
    }
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, _ = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    probs_ens: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    res_tier_cal: dict[str, dict[str, Any]] = {}
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    for mode in MODES:
        _, pA_sh, pB_sh = P4B.fit_oof_models(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        pA_50 = B36.blend_probs(probs_v1[mode][0], pA_sh, 0.50)
        pB_50 = B36.blend_probs(probs_v1[mode][1], pB_sh, 0.50)
        probs_ens[mode] = (pA_50, pB_50)
        res_tier_cal[mode] = B36.eval_with_policy(items_sh[mode], pA_50, pB_50, TIER_CAL_POLICY)
        frames.setdefault("tier_cal_live", {})[mode] = P2.per_molecule_frame(st, res_tier_cal[mode], mode)

    _log("=== Step 2.3: Evaluating shipped #59 and pareto1/2/3 stacked on `tier_cal` ===")
    parent_df = pq.read_table(WORK_DIR / "dev04_loose_parents.parquet").to_pandas()
    cand_df = pq.read_table(WORK_DIR / "dev04_loose_candidates_flare.parquet").to_pandas()
    edges_df = pq.read_table(WORK_DIR / "dev04_loose_edges.parquet").to_pandas()

    variants = []
    for cfg in EXP.PARETO_CONFIGS:
        cands_map = build_config_cands_by_mol(cfg, parent_df, cand_df, edges_df)
        variants.append((f"{cfg['name']}_p4", cfg["trigger"], FB_POLICY_P4, cands_map))
        if cfg["name"] != "shipped_p59":
            variants.append((f"{cfg['name']}_p8", cfg["trigger"], FB_POLICY_P8, cands_map))

    summaries: dict[str, Any] = {}
    paired_vs_tier_cal: dict[str, Any] = {}
    paired_vs_shipped_p59: dict[str, Any] = {}

    for tag, trig, pol, cands_map in variants:
        for mode in MODES:
            res = eval_p59_variant(
                items_hyg[mode],
                res_tier_cal[mode],
                probs_ens[mode][0],
                probs_ens[mode][1],
                mods_v1[mode],
                cands_map,
                st,
                smap_59,
                pol,
                trigger=trig,
            )
            results.setdefault(tag, {})[mode] = res
            frames.setdefault(tag, {})[mode] = P2.per_molecule_frame(st, res, mode)
        summaries[tag] = {m: P2.slice_summary(frames[tag][m], masks) for m in MODES}
        paired_vs_tier_cal[tag] = {m: P2.paired_table(frames[tag][m], frames["tier_cal_live"][m], masks) for m in MODES}

    ship_tag = "shipped_p59_p4"
    for tag, _, _, _ in variants:
        paired_vs_shipped_p59[tag] = {m: P2.paired_table(frames[tag][m], frames[ship_tag][m], masks) for m in MODES}
        d = paired_vs_shipped_p59[tag]["noref"]
        dt = paired_vs_shipped_p59[tag]["twins"]
        s = summaries[tag]["noref"]
        _log(
            f"[{tag:28s}] vs shipped_p59 (noref): "
            f"np={d['np_annotated']['delta_net25']:+.4f}{d['np_annotated']['delta_net25_ci95']} "
            f"ev={d['enveda_0_4']['delta_net25']:+.4f}{d['enveda_0_4']['delta_net25_ci95']} "
            f"tb={d['timsbench']['delta_net25']:+.4f} pc={d['dev_pubchem_only']['delta_net25']:+.4f} "
            f"| tw_np={dt['np_annotated']['delta_net25']:+.4f}{dt['np_annotated']['delta_net25_ci95']} "
            f"| H1={s['np_annotated']['H_top1']:.4f} genA={s['dev_0_4']['gen_A']:.3f}"
        )

    # Pick gate-passing Pareto candidates (H_top1 == 0.0, enveda_0_4 >= 0, timsbench >= 0) + pareto3 diagnostic
    judge_targets = [
        t for t in ("pareto1_fb_lt2_hyb60mp45_p4", "pareto3_p30_hyb60mp45_p4")
        if t in results
    ]
    _log(f"=== Step 2.4: Running official `judge.py lao` + `judge.py dirs` on {judge_targets} ===")
    judge_out = {
        t: run_official_judge(t, ship_tag, st, items_hyg, results[t], results[ship_tag])
        for t in judge_targets
    }

    report = {
        "title": "W13 Track 2 #59 Parent Retrieval Upgrade — Step 2 Full dev04 Evaluation",
        "baseline_profile": "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal",
        "casmi_files_read": 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "stage2_verification": vrep,
        "baseline_tier_cal_live": {m: P2.slice_summary(frames["tier_cal_live"][m], masks) for m in MODES},
        "variants": summaries,
        "paired_vs_tier_cal_live": paired_vs_tier_cal,
        "paired_vs_shipped_p59": paired_vs_shipped_p59,
        "official_judge": judge_out,
    }
    out_json = RES_DIR / "step2_dev04_eval_report.json"
    DC._atomic_write_json(out_json, report)
    _log(f"Saved {out_json} in {report['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
