"""Wave 6 Experiment W6-B + Idea #31: 5-fold nested OOF ablation ladder on top of Reach v3.

Tests on the cached `live` pool (`build/track2_reach_v2/score_cache`, 0 CU CPU, no CASMI files):
  - Baseline: `reach_v3_base` (`live_v1_nested_t3t2`, exact Reach v3 nested tiered placement)
  - Part B1:  `b1_adaptive_kmax` (adaptive kmax: 0 on promoted/strong, 3-4 on weak !promoted)
  - Part B2:  `b2_conv_discount` (multi-parent / multi-family convergence margin discount)
  - Part B3:  `b3_nlc_fixed_pol` and `b3_nlc_nested` (Idea #31 SMARTS sugar/acyl NLC + convergence
              features in `LocalIsomerSpecialist`, schema `v1_nlc`, monotone_cst = +1)
  - Part B4:  Combined stacks (`b1_b2_v1_combined`, `b1_b2_b3_combined`, and strict winner stack)

Every threshold/policy choice for held-out fold f uses inner-OOF probabilities from specialists
that NEVER saw fold f (`assert_no_selection_leak`). All outputs stay inside this worktree's `build/`
and `pipeline/results/track2_adaptive_kmax_nlc/`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.threading_guard import mp_worker_initializer

RES_DIR = Path(__file__).resolve().parent
EVAL_DIR = OUT / "track2_adaptive_kmax_nlc"
DEFAULT_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
EVAL_DATA_ROOT = INPUTS / "evaluation"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _eval_smiles_nlc_chunk(smiles_list: list[str]) -> dict[str, dict[str, bool]]:
    return {s: LIR.smiles_nlc_flags(s) for s in smiles_list}


def load_dev04_nlc_profiles() -> dict[str, dict[str, float]]:
    """Compute per-molecule diagnostic sugar/acyl neutral-loss profiles from dev04 query spectra."""
    profiles: dict[str, dict[str, float]] = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        ds_root = EVAL_DATA_ROOT / ds
        subdirs = [p for p in ds_root.iterdir() if p.is_dir() and (p / "queries" / "up_to_3_spectra.parquet").is_file()]
        if not subdirs:
            raise RuntimeError(f"Could not find queries/up_to_3_spectra.parquet under {ds_root}")
        sp_path = sorted(subdirs)[0] / "queries" / "up_to_3_spectra.parquet"
        sp_df = pq.read_table(
            sp_path,
            columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
        ).to_pandas()
        for mid, grp in sp_df.groupby("molecule_id", sort=False):
            spec_list = [
                (float(r.precursor_mz), r.ms2_mzs, r.ms2_normalized_intensities)
                for r in grp.itertuples(index=False)
            ]
            profiles[str(mid)] = LIR.compute_query_nlc_profile(spec_list)
    _log(f"Loaded NLC MS2 profiles for {len(profiles):,} dev04 molecules")
    return profiles


def attach_nlc_features_to_items(
    items_v1: Sequence[Mapping[str, Any]],
    mol_nlc_profiles: Mapping[str, Mapping[str, float]],
    *,
    n_workers: int = 8,
) -> list[dict[str, Any]]:
    """Clone `items_v1` with RDKit SMARTS NLC features attached and `v1_nlc` feature matrices."""
    unique_smiles: set[str] = set()
    for it in items_v1:
        for g in it["novA"]:
            unique_smiles.add(str(g.get("smiles", "")))
        for g in it["novB"]:
            unique_smiles.add(str(g.get("smiles", "")))
    smi_sorted = sorted(unique_smiles)
    _log(f"Computing RDKit SMARTS NLC flags for {len(smi_sorted):,} unique SMILES (workers={n_workers})")
    t0 = time.time()
    smi_flags: dict[str, dict[str, bool]] = {}
    if n_workers <= 1 or len(smi_sorted) < 500:
        smi_flags = _eval_smiles_nlc_chunk(smi_sorted)
    else:
        chunks = [smi_sorted[i::n_workers] for i in range(n_workers)]
        with ProcessPoolExecutor(max_workers=n_workers, initializer=mp_worker_initializer) as ex:
            for part in ex.map(_eval_smiles_nlc_chunk, chunks):
                smi_flags.update(part)
    _log(f"RDKit SMARTS NLC flags computed in {time.time() - t0:.1f}s")

    out_items: list[dict[str, Any]] = []
    for it in items_v1:
        mid = str(it["molecule_id"])
        q_nlc = mol_nlc_profiles.get(mid, {})
        new_it = dict(it)

        def _enrich(krows: list[dict[str, Any]], novs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray]:
            ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
            fin_all = [x for x in ksp if math.isfinite(x)]
            fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
            # Re-use XA/XB's exact known_ctx by reconstructing the 42-col v1 base and appending 5 cols!
            enriched: list[dict[str, Any]] = []
            for g in novs:
                gc = dict(g)
                flg = smi_flags.get(str(gc.get("smiles", "")), {})
                gc.update(LIR.compute_candidate_nlc_features(flg, q_nlc))
                enriched.append(gc)
            return enriched, np.zeros((0, 0), dtype=np.float64)

        novA, _ = _enrich(it["rows_A"], it["novA"])
        novB, _ = _enrich(it["rows_B"], it["novB"])

        def _append_nlc_cols(X_v1: np.ndarray, novs: list[dict[str, Any]]) -> np.ndarray:
            n = len(novs)
            if n == 0:
                return np.zeros((0, len(LIR.SPECIALIST_FEATURES_V1_NLC)), dtype=np.float64)
            conv = [LIR.candidate_convergence_counts(r) for r in novs]
            extra = np.column_stack([
                np.array([float(c[0]) for c in conv], dtype=np.float64),
                np.array([float(c[1]) for c in conv], dtype=np.float64),
                np.array([float(r.get("nlc_matched_intensity", 0.0)) for r in novs], dtype=np.float64),
                np.array([float(r.get("nlc_n_matched", 0.0)) for r in novs], dtype=np.float64),
                np.array([float(r.get("nlc_missing_labile", 0.0)) for r in novs], dtype=np.float64),
            ])
            return np.nan_to_num(np.hstack([X_v1, extra]), nan=0.0, posinf=0.0, neginf=0.0)

        new_it["novA"] = novA
        new_it["novB"] = novB
        new_it["XA"] = _append_nlc_cols(it["XA"], novA)
        new_it["XB"] = _append_nlc_cols(it["XB"], novB)
        out_items.append(new_it)
    return out_items


def _policy_from_pick(pick: Mapping[str, Any]) -> LIR.SpecialistAdmissionPolicy:
    return replace(
        P2.REACH_V2_POLICY,
        prob_threshold_slot1=pick["prob_threshold_slot1"],
        prob_threshold_slot2=pick["prob_threshold_slot1"],
        tier3_prob=pick["tier3_prob"],
        tier3_margin=pick["tier3_margin"],
        tier2_prob=pick["tier2_prob"],
        tier2_margin=pick["tier2_margin"],
    )


def _ext_policy_key(p: LIR.SpecialistAdmissionPolicy) -> str:
    keys = (
        "prob_threshold_slot1", "prob_threshold_slot2", "prob_threshold_slot3",
        "tier3_prob", "tier3_margin", "tier2_prob", "tier2_margin",
        "adaptive_kmax_strong", "adaptive_kmax_strong_tau",
        "adaptive_kmax_weak", "adaptive_kmax_weak_tau",
        "convergence_min_families", "convergence_margin_discount", "convergence_apply_to_tiers",
    )
    return json.dumps({k: v for k, v in asdict(p).items() if k in keys}, sort_keys=True)


def _ext_simplicity(p: LIR.SpecialistAdmissionPolicy) -> tuple:
    return (
        p.adaptive_kmax_strong is not None,
        p.adaptive_kmax_weak is not None,
        p.convergence_min_families is not None,
        p.convergence_apply_to_tiers,
        p.adaptive_kmax_weak or 2,
        float(p.convergence_margin_discount),
        abs(p.prob_threshold_slot1 - 0.16),
    )


def _b1_grid(base_pol: LIR.SpecialistAdmissionPolicy) -> list[LIR.SpecialistAdmissionPolicy]:
    """Opt-in adaptive kmax grid on top of a fold's Reach v3 base policy."""
    out: list[LIR.SpecialistAdmissionPolicy] = [base_pol]
    seen: set[str] = {_ext_policy_key(base_pol)}

    def _add(p: LIR.SpecialistAdmissionPolicy) -> None:
        p.validate()
        k = _ext_policy_key(p)
        if k not in seen:
            seen.add(k)
            out.append(p)

    # 1. Strong-query suppression alone (promoted only, or promoted / max_known_sp > tau)
    for s_tau in (None, 30.0, 32.0, 34.0):
        for thr in (base_pol.prob_threshold_slot1, 0.12):
            _add(replace(
                base_pol,
                prob_threshold_slot1=thr, prob_threshold_slot2=thr,
                adaptive_kmax_strong=0, adaptive_kmax_strong_tau=s_tau,
            ))

    # 2. Weak-query expansion alone (kmax=3 or 4 on !promoted & max_known_sp <= tau)
    for w_k in (3, 4):
        for w_tau in (None, 24.0, 27.0, 30.0):
            for thr3 in (None, 0.12):
                _add(replace(
                    base_pol,
                    adaptive_kmax_weak=w_k, adaptive_kmax_weak_tau=w_tau,
                    prob_threshold_slot3=thr3,
                ))

    # 3. Combined strong=0 + weak=3/4
    for s_tau in (None, 32.0):
        for w_k in (3, 4):
            for w_tau in (None, 27.0, 30.0):
                for thr in (base_pol.prob_threshold_slot1, 0.12):
                    for thr3 in (None, 0.12):
                        if w_tau is not None and s_tau is not None and w_tau > s_tau:
                            continue
                        _add(replace(
                            base_pol,
                            prob_threshold_slot1=thr, prob_threshold_slot2=thr,
                            prob_threshold_slot3=thr3,
                            adaptive_kmax_strong=0, adaptive_kmax_strong_tau=s_tau,
                            adaptive_kmax_weak=w_k, adaptive_kmax_weak_tau=w_tau,
                        ))
    return out


def _b2_grid(base_pol: LIR.SpecialistAdmissionPolicy) -> list[LIR.SpecialistAdmissionPolicy]:
    """Opt-in multi-parent / multi-family convergence margin discount grid."""
    out: list[LIR.SpecialistAdmissionPolicy] = [base_pol]
    seen: set[str] = {_ext_policy_key(base_pol)}
    for min_fam in (2, 3):
        for disc in (0.5, 1.0, 1.5, 2.0):
            for apply_tiers in (False, True):
                p = replace(
                    base_pol,
                    convergence_min_families=min_fam,
                    convergence_margin_discount=disc,
                    convergence_apply_to_tiers=apply_tiers,
                )
                p.validate()
                k = _ext_policy_key(p)
                if k not in seen:
                    seen.add(k)
                    out.append(p)
    return out


def nested_select_extension(
    st: Mapping[str, Any],
    items_n: Sequence[Mapping[str, Any]],
    pA_n: Sequence[np.ndarray],
    pB_n: Sequence[np.ndarray],
    inner: Mapping[int, Mapping[str, Any]],
    base_picks: Mapping[str, Mapping[str, Any]],
    grid_fn,
    masks: Mapping[str, np.ndarray],
) -> dict[str, LIR.SpecialistAdmissionPolicy]:
    """Leak-free nested LOFO selection of an extension policy on top of each fold's base policy."""
    P2.assert_no_selection_leak(inner)
    fold_arr = st["molecules"]["fold"].astype(str).to_numpy()
    chosen_by_fold: dict[str, LIR.SpecialistAdmissionPolicy] = {}
    for f in [*map(str, FOLDS), "all"]:
        it_s, pA_s, pB_s = P2.selection_inputs(f, items_n, pA_n, pB_n, inner)
        sel = (
            np.isin(fold_arr, [str(x) for x in FOLDS if str(x) != f])
            if f != "all"
            else np.isin(fold_arr, [str(x) for x in FOLDS])
        )
        base_pol = _policy_from_pick(base_picks[f]["final"])
        cands = grid_fn(base_pol)
        frames: dict[str, pd.DataFrame] = {}
        pols: dict[str, LIR.SpecialistAdmissionPolicy] = {}
        for p in cands:
            k = _ext_policy_key(p)
            if k not in frames:
                frames[k] = P2.per_molecule_frame(st, P2.apply_policy(it_s, pA_s, pB_s, p), "noref")
                pols[k] = p
        ref_key = _ext_policy_key(base_pol)
        ref_s = P2.slice_summary(frames[ref_key], masks, sel)
        best_key, best_val = ref_key, ref_s["np_annotated"]["net25"]
        for k in sorted(pols, key=lambda kk: _ext_simplicity(pols[kk])):
            s = P2.slice_summary(frames[k], masks, sel)
            if not P2._feasible(s, ref_s):
                continue
            v = s["np_annotated"]["net25"]
            if v > best_val + 1e-12:
                best_key, best_val = k, v
        chosen_by_fold[f] = pols[best_key]
    return chosen_by_fold


def apply_by_fold(
    items: Sequence[Mapping[str, Any]],
    pA: Sequence[np.ndarray],
    pB: Sequence[np.ndarray],
    pol_by_fold: Mapping[str, LIR.SpecialistAdmissionPolicy],
) -> dict[str, Any]:
    out: dict[str, list[Any]] = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(items, pA, pB):
        fk = str(it["fold"]) if it["fold"] in FOLDS else "all"
        r = P2.apply_policy([it], [a], [b], pol_by_fold[fk])
        for k in out:
            out[k].extend(r[k])
    return out


def write_variant_dirs(st: Mapping[str, Any], name: str, mode: str, items, res) -> Path:
    root = EVAL_DIR / "variants" / name
    by_ds_A: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    by_ds_B: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    for it, a, b in zip(items, res["admA"], res["admB"]):
        by_ds_A[it["dataset"]].extend(a)
        by_ds_B[it["dataset"]].extend(b)
    for ds in DC.DEV_DATASETS:
        mols_df = pq.read_table(st["base_dirs"][(ds, mode)] / "molecules.parquet").to_pandas()
        for cond, rows in (("cond_a", by_ds_A[ds]), ("cond_b", by_ds_B[ds])):
            d = root / cond / mode / ds
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d / "molecules.parquet", compression="zstd")
            df = pd.DataFrame(rows)
            keep = [
                c for c in (
                    "molecule_id", "key", "rank", "source", "is_generated",
                    "prior", "promoted", "smiles", "sp_plus_f", "specialist_prob", "tier_place",
                )
                if c in df.columns
            ]
            pq.write_table(pa.Table.from_pandas(df[keep], preserve_index=False), d / "ranked.parquet", compression="zstd")
        ba = EVAL_DIR / "base_a" / mode / ds
        ba.mkdir(parents=True, exist_ok=True)
        for fn in ("molecules.parquet", "ranked.parquet"):
            if not (ba / fn).is_file():
                (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())
    return root


def run_judge_lao(name: str, root: Path, mode: str) -> dict[str, Any]:
    out_json = RES_DIR / f"judge_lao_{name}_{mode}_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
        "--base-a-dir", str(EVAL_DIR / "base_a" / mode),
        "--cond-a-dir", str(root / "cond_a" / mode),
        "--cond-b-dir", str(root / "cond_b" / mode),
        "--mode", mode, "--tier", "dev04",
        "--out-json", str(out_json), "--no-log",
    ], check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_judge_dirs(name: str, root: Path) -> dict[str, Any]:
    out_json = RES_DIR / f"judge_dirs_{name}_condA_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
        "--base-noref-dir", str(EVAL_DIR / "base_a" / "noref"),
        "--noref-dir", str(root / "cond_a" / "noref"),
        "--base-twins-dir", str(EVAL_DIR / "base_a" / "twins"),
        "--twins-dir", str(root / "cond_a" / "twins"),
        "--tier", "dev04", "--out-json", str(out_json), "--no-log",
    ], check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def place_counts(res: Mapping[str, Any], tkeys_by_mid: Mapping[str, set[str]]) -> dict[str, dict[str, int]]:
    out = {}
    for cond_key, adm_key in (("cond_a", "admA"), ("cond_b", "admB")):
        c = {"p1": 0, "p2": 0, "p3": 0, "p4": 0, "p5_25": 0, "total": 0, "answers": 0}
        for mid, rows in zip(res["mid"], res[adm_key]):
            tk = tkeys_by_mid.get(mid, set())
            for r in rows:
                if not r.get("is_generated"):
                    continue
                rnk = int(r["rank"])
                if rnk > CUT:
                    continue
                c["total"] += 1
                if rnk == 1:
                    c["p1"] += 1
                elif rnk == 2:
                    c["p2"] += 1
                elif rnk == 3:
                    c["p3"] += 1
                elif rnk == 4:
                    c["p4"] += 1
                else:
                    c["p5_25"] += 1
                if str(r["key"]) in tk:
                    c["answers"] += 1
        out[cond_key] = c
    return out


def run_all(cache_dir: Path, *, n_workers: int = 8, skip_judge: bool = False) -> dict[str, Any]:
    t0 = time.time()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    st = P2.load_static(cache_dir)
    masks = st["masks"]
    tkeys_by_mid = st["truth"]

    # 1. Build v1 items and run Reach v3 exact baseline (outer OOF + inner OOF + nested t3t2)
    items_v1 = {mode: P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1) for mode in MODES}
    oof_v1 = {}
    probs_v1 = {}
    for mode in MODES:
        pA, pB, diag = P2.run_oof(items_v1[mode], LIR.FEATURE_SCHEMA_V1)
        probs_v1[mode] = (pA, pB)
        oof_v1[mode] = diag
        _log(f"OOF v1/{mode}: AUROC={diag['mean_np_auroc']} AP={diag['mean_np_ap']}")

    inner_v1 = P2.run_inner_oof(items_v1["noref"], LIR.FEATURE_SCHEMA_V1)
    sel_v1 = P2.nested_selection(st, items_v1["noref"], probs_v1["noref"][0], probs_v1["noref"][1], inner_v1, masks, allow_tier2=True)
    _log("Reach v3 baseline nested selection complete")

    # 2. Part B3: Build v1_nlc items + outer OOF + inner OOF + nested t3t2
    mol_nlc = load_dev04_nlc_profiles()
    items_nlc = {
        mode: attach_nlc_features_to_items(items_v1[mode], mol_nlc, n_workers=n_workers)
        for mode in MODES
    }
    oof_nlc = {}
    probs_nlc = {}
    for mode in MODES:
        pA, pB, diag = P2.run_oof(items_nlc[mode], LIR.FEATURE_SCHEMA_V1_NLC)
        probs_nlc[mode] = (pA, pB)
        oof_nlc[mode] = diag
        _log(f"OOF v1_nlc/{mode}: AUROC={diag['mean_np_auroc']} AP={diag['mean_np_ap']}")

    inner_nlc = P2.run_inner_oof(items_nlc["noref"], LIR.FEATURE_SCHEMA_V1_NLC)
    sel_nlc = P2.nested_selection(st, items_nlc["noref"], probs_nlc["noref"][0], probs_nlc["noref"][1], inner_nlc, masks, allow_tier2=True)
    _log("B3 v1_nlc nested selection complete")

    # 3. Part B1 (adaptive kmax) & Part B2 (convergence discount) on v1
    pols_b1 = nested_select_extension(
        st, items_v1["noref"], probs_v1["noref"][0], probs_v1["noref"][1],
        inner_v1, sel_v1["picks"], _b1_grid, masks,
    )
    _log("B1 adaptive kmax nested selection complete")
    pols_b2 = nested_select_extension(
        st, items_v1["noref"], probs_v1["noref"][0], probs_v1["noref"][1],
        inner_v1, sel_v1["picks"], _b2_grid, masks,
    )
    _log("B2 convergence margin discount nested selection complete")

    # Combined B1 + B2 on v1 (sequential: B2 on top of B1's fold picks)
    def _b1_b2_grid(base_pol: LIR.SpecialistAdmissionPolicy) -> list[LIR.SpecialistAdmissionPolicy]:
        # Combine selected B1 policies with B2 discount grid
        return _b2_grid(base_pol)

    # For clean nested B1+B2, wrap B1 picks into pseudo base_picks or pass directly
    def _nested_b1_b2(items_n, pA_n, pB_n, inner, base_picks) -> dict[str, LIR.SpecialistAdmissionPolicy]:
        p_b1 = nested_select_extension(st, items_n, pA_n, pB_n, inner, base_picks, _b1_grid, masks)
        P2.assert_no_selection_leak(inner)
        fold_arr = st["molecules"]["fold"].astype(str).to_numpy()
        out_p: dict[str, LIR.SpecialistAdmissionPolicy] = {}
        for f in [*map(str, FOLDS), "all"]:
            it_s, pA_s, pB_s = P2.selection_inputs(f, items_n, pA_n, pB_n, inner)
            sel_m = (
                np.isin(fold_arr, [str(x) for x in FOLDS if str(x) != f])
                if f != "all"
                else np.isin(fold_arr, [str(x) for x in FOLDS])
            )
            base_pol = p_b1[f]
            cands = _b2_grid(base_pol)
            frames_loc: dict[str, pd.DataFrame] = {}
            pols_loc: dict[str, LIR.SpecialistAdmissionPolicy] = {}
            for p in cands:
                k = _ext_policy_key(p)
                if k not in frames_loc:
                    frames_loc[k] = P2.per_molecule_frame(st, P2.apply_policy(it_s, pA_s, pB_s, p), "noref")
                    pols_loc[k] = p
            ref_k = _ext_policy_key(base_pol)
            ref_s = P2.slice_summary(frames_loc[ref_k], masks, sel_m)
            best_k, best_v = ref_k, ref_s["np_annotated"]["net25"]
            for k in sorted(pols_loc, key=lambda kk: _ext_simplicity(pols_loc[kk])):
                s = P2.slice_summary(frames_loc[k], masks, sel_m)
                if not P2._feasible(s, ref_s):
                    continue
                if s["np_annotated"]["net25"] > best_v + 1e-12:
                    best_k, best_v = k, s["np_annotated"]["net25"]
            out_p[f] = pols_loc[best_k]
        return out_p

    pols_b1_b2_v1 = _nested_b1_b2(items_v1["noref"], probs_v1["noref"][0], probs_v1["noref"][1], inner_v1, sel_v1["picks"])
    pols_b1_b2_nlc = _nested_b1_b2(items_nlc["noref"], probs_nlc["noref"][0], probs_nlc["noref"][1], inner_nlc, sel_nlc["picks"])
    _log("Combined B1+B2 (v1 and v1_nlc) nested selections complete")

    # 4. Register all variants in both modes
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}
    pcounts: dict[str, dict[str, Any]] = {}

    def _reg(name: str, mode: str, items, res):
        frames.setdefault(name, {})[mode] = P2.per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = (items, res)
        pcounts.setdefault(name, {})[mode] = place_counts(res, tkeys_by_mid)

    v1_base_pols = {f: _policy_from_pick(sel_v1["picks"][f]["final"]) for f in [*map(str, FOLDS), "all"]}
    nlc_base_pols = {f: _policy_from_pick(sel_nlc["picks"][f]["final"]) for f in [*map(str, FOLDS), "all"]}

    for mode in MODES:
        _reg("reach_v3_base", mode, items_v1[mode], apply_by_fold(items_v1[mode], *probs_v1[mode], v1_base_pols))
        _reg("b1_adaptive_kmax", mode, items_v1[mode], apply_by_fold(items_v1[mode], *probs_v1[mode], pols_b1))
        _reg("b2_conv_discount", mode, items_v1[mode], apply_by_fold(items_v1[mode], *probs_v1[mode], pols_b2))
        _reg("b3_nlc_fixed_pol", mode, items_nlc[mode], apply_by_fold(items_nlc[mode], *probs_nlc[mode], v1_base_pols))
        _reg("b3_nlc_nested", mode, items_nlc[mode], apply_by_fold(items_nlc[mode], *probs_nlc[mode], nlc_base_pols))
        _reg("b4_b1_b2_v1", mode, items_v1[mode], apply_by_fold(items_v1[mode], *probs_v1[mode], pols_b1_b2_v1))
        _reg("b4_b1_b2_b3_nlc", mode, items_nlc[mode], apply_by_fold(items_nlc[mode], *probs_nlc[mode], pols_b1_b2_nlc))

    report: dict[str, Any] = {
        "baseline": "reach_v3_base",
        "cache_dir": str(cache_dir),
        "oof": {"v1": oof_v1, "v1_nlc": oof_nlc},
        "picks": {
            "reach_v3_base": {f: asdict(p) for f, p in v1_base_pols.items()},
            "b1_adaptive_kmax": {f: asdict(p) for f, p in pols_b1.items()},
            "b2_conv_discount": {f: asdict(p) for f, p in pols_b2.items()},
            "b3_nlc_nested": {f: asdict(p) for f, p in nlc_base_pols.items()},
            "b4_b1_b2_v1": {f: asdict(p) for f, p in pols_b1_b2_v1.items()},
            "b4_b1_b2_b3_nlc": {f: asdict(p) for f, p in pols_b1_b2_nlc.items()},
        },
        "variants": {},
        "paired_vs_reach_v3": {},
        "place_counts": pcounts,
        "judge": {},
    }

    for name in frames:
        report["variants"][name] = {mode: P2.slice_summary(frames[name][mode], masks) for mode in MODES}
        report["paired_vs_reach_v3"][name] = {
            mode: P2.paired_table(frames[name][mode], frames["reach_v3_base"][mode], masks) for mode in MODES
        }
        nr = report["paired_vs_reach_v3"][name]["noref"]
        _log(
            f"{name:18s} | np_ann={nr['np_annotated']['cand_net25']:+.4f} "
            f"(d={nr['np_annotated']['delta_net25']:+.4f} {nr['np_annotated']['delta_net25_ci95']}) "
            f"| env={nr['enveda_0_4']['cand_net25']:+.4f} (d={nr['enveda_0_4']['delta_net25']:+.4f}) "
            f"| pub={nr['dev_pubchem_only']['cand_net25']:+.4f} (dH={nr['dev_pubchem_only']['delta_H']:+.4f}) "
            f"| genA={report['variants'][name]['noref']['dev_0_4']['gen_A']:.3f} "
            f"| H_top1={report['variants'][name]['noref']['dev_0_4']['H_top1']:.4f}"
        )

    if not skip_judge:
        for name in frames:
            for mode in MODES:
                items, res = results[name][mode]
                root = write_variant_dirs(st, name, mode, items, res)
                rec = run_judge_lao(name, root, mode)
                report["judge"].setdefault(name, {})[f"lao_{mode}"] = {
                    "verdict": rec["verdict"],
                    "reasons": rec.get("reasons"),
                    "np_annotated": rec["slices"]["np_annotated"],
                    "enveda_0_4": rec["slices"]["enveda_0_4"],
                    "dev_pubchem_only": rec["slices"]["dev_pubchem_only"],
                    "dev_0_4": rec["slices"]["dev_0_4"],
                }
            rec_d = run_judge_dirs(name, EVAL_DIR / "variants" / name)
            report["judge"][name]["dirs_condA"] = {
                "verdict": rec_d.get("verdict"),
                "reasons": rec_d.get("reasons"),
            }
            _log(f"judge {name}: " + ", ".join(f"{k}={v.get('verdict')}" for k, v in report["judge"][name].items()))

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(RES_DIR / "ablation_report.json", report)
    _log(f"Done in {report['elapsed_seconds']}s -> {RES_DIR / 'ablation_report.json'}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args(argv)
    run_all(args.cache_dir, n_workers=args.workers, skip_judge=args.skip_judge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
