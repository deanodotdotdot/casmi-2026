"""W10-B Part 2 — Idea #56: Head-to-Head C_i - K_1 Per-Polarity & High-CE Margin Specialist (LocalIsomerDuel)
+ Isolated #40a Fallback + Optional #56 + #57 Combined Evaluation.

0-CU CPU kill-test on dev04 folds 0-4; zero CASMI reads; max 4 CPU cores under nice -n 10;
writes only to this worktree's build/ and pipeline/results/track2_w10b_duel_tier1/.
"""
from __future__ import annotations

import json
import math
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
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w10b_duel_tier1 import run_part1_idea57_tier1 as P57

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w10b_duel_tier1"
SIM_CACHE_PATH = WORK_DIR / "glacier_v2_duel_sim_cache.parquet"
DD_CACHE_PATH = WORK_DIR / "dd_composite_cache.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4")

DUEL_FEATURES_5: tuple[str, ...] = (
    "ranker_margin_vs_K1",
    "flare2_maxsim_margin",
    "worst_polarity_margin",
    "high_ce_glacier_margin",
    "n_spectra_beating_K1",
)
DUEL_FEATURES_6: tuple[str, ...] = DUEL_FEATURES_5 + ("dd_composite",)
SCHEMA_DUEL_5 = "v1_duel5"
SCHEMA_DUEL_6 = "v1_duel6"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _register_duel_schemas() -> None:
    for name, extra in ((SCHEMA_DUEL_5, DUEL_FEATURES_5), (SCHEMA_DUEL_6, DUEL_FEATURES_6)):
        if name not in LIR.FEATURES_BY_SCHEMA:
            LIR.FEATURES_BY_SCHEMA[name] = LIR.SPECIALIST_FEATURES + extra
            LIR.MONOTONE_BY_SCHEMA[name] = LIR.MONOTONE_POS_FEATURES | frozenset(extra)


def _spec_cosine(mz_a: np.ndarray, w_a: np.ndarray, mz_b: np.ndarray, w_b: np.ndarray) -> float:
    """Fast greedy sqrt-cosine similarity between two L2-normalized spectra."""
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0
    matches = P36._match_peaks_greedy(mz_a, w_a, mz_b, w_b, shift=0.0, tol_da=0.015, tol_ppm=20.0)
    if not matches:
        return 0.0
    return float(min(1.0, max(0.0, sum(float(w_a[i] * w_b[j]) for i, j in matches))))


def load_all_sims() -> dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]:
    if not SIM_CACHE_PATH.is_file():
        raise FileNotFoundError(f"Missing sim cache: {SIM_CACHE_PATH}")
    df = pq.read_table(SIM_CACHE_PATH).to_pandas()
    sims: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for r in df.itertuples(index=False):
        m = np.asarray(r.mz, dtype=np.float64)
        w = np.sqrt(np.maximum(np.asarray(r.intensity, dtype=np.float64), 0.0))
        nrm = float(np.linalg.norm(w))
        if nrm > 0.0:
            w = w / nrm
        sims[(str(r.molecule_key), str(r.polarity), int(r.energy_ev))] = (m, w)
    _log(f"Loaded {len(sims):,} total (e35 + e60) simulations from {SIM_CACHE_PATH}")
    return sims


def load_query_spectra_with_ce() -> dict[str, list[dict[str, Any]]]:
    """Load dev04 query spectra with polarity and max collision energy (eV)."""
    q_specs: dict[str, list[dict[str, Any]]] = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pq.read_table(
            sp,
            columns=["molecule_id", "ionization_mode", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        ).to_pandas()
        for mid, grp in df.groupby("molecule_id", sort=False):
            lst = []
            for r in grp.itertuples(index=False):
                pol = "pos" if str(r.ionization_mode).lower().startswith("pos") else "neg"
                pmz = float(r.precursor_mz)
                ce_arr = r.collision_energy_ev
                max_ce = float(max(ce_arr)) if (ce_arr is not None and len(ce_arr) > 0) else float("nan")
                mz_p, w_p = P36._prep_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, precursor_mz=pmz)
                if len(mz_p) > 0:
                    lst.append({"polarity": pol, "max_ce": max_ce, "mz": mz_p, "w": w_p})
            q_specs[str(mid)] = lst
    _log(f"Loaded query spectra with CE metadata for {len(q_specs):,} molecules")
    return q_specs


def load_dd_cache() -> dict[tuple[str, str, str, str], float]:
    if not DD_CACHE_PATH.is_file():
        _log(f"WARNING: {DD_CACHE_PATH} not found; dd_composite will be 0.0")
        return {}
    df = pq.read_table(DD_CACHE_PATH).to_pandas()
    out = {
        (str(r.mode), str(r.cond), str(r.molecule_id), str(r.key)): float(r.dd_composite)
        for r in df.itertuples(index=False)
    }
    _log(f"Loaded {len(out):,} non-zero dd_composite entries from {DD_CACHE_PATH}")
    return out


def compute_duel_features_for_items(
    st: Mapping[str, Any],
    items_by: Mapping[str, list[dict[str, Any]]],
    q_specs: Mapping[str, list[dict[str, Any]]],
    sims: Mapping[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    dd_map: Mapping[tuple[str, str, str, str], float],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Attach the 5 pure (C_i - K_1) duel features (+ dd_composite for 6-feature schema)."""
    out5: dict[str, list[dict[str, Any]]] = {}
    out6: dict[str, list[dict[str, Any]]] = {}
    stats = {"total_rows": 0, "sim_matched_rows": 0, "hice_matched_rows": 0, "both_pol_rows": 0}

    for mode in MODES:
        list5: list[dict[str, Any]] = []
        list6: list[dict[str, Any]] = []
        for it in items_by[mode]:
            ds = str(it["dataset"])
            mid = str(it["molecule_id"])
            kch = st["per_ds"][ds]["known_ch_map"]
            q_list = q_specs.get(mid, [])

            def _featurize(krows: list[dict[str, Any]], novs: list[dict[str, Any]], X_v1: np.ndarray, cond: str) -> tuple[np.ndarray, np.ndarray]:
                n = len(novs)
                if n == 0:
                    return (
                        np.zeros((0, len(LIR.FEATURES_BY_SCHEMA[SCHEMA_DUEL_5])), dtype=np.float64),
                        np.zeros((0, len(LIR.FEATURES_BY_SCHEMA[SCHEMA_DUEL_6])), dtype=np.float64),
                    )
                k1_key = str(krows[0]["key"]) if krows else ""
                k1_ch = kch.get((mid, k1_key))
                k1_rk = float(k1_ch[0]) if (k1_ch is not None and math.isfinite(k1_ch[0])) else 0.0
                k1_gl = float(k1_ch[1]) if (k1_ch is not None and math.isfinite(k1_ch[1])) else 0.0
                k1_f2 = float(k1_ch[3]) if (k1_ch is not None and math.isfinite(k1_ch[3])) else 0.0

                # Precompute K_1 per-spectrum cosine scores
                k1_spec_scores_e35: list[float | None] = []
                k1_spec_scores_e60: list[float | None] = []
                for qs in q_list:
                    pol = qs["polarity"]
                    s35 = sims.get((k1_key, pol, 35))
                    k1_spec_scores_e35.append(_spec_cosine(qs["mz"], qs["w"], s35[0], s35[1]) if (s35 is not None and len(s35[0]) > 0) else None)
                    if pol == "pos" and math.isfinite(qs["max_ce"]) and qs["max_ce"] >= 40.0:
                        s60 = sims.get((k1_key, "pos", 60))
                        k1_spec_scores_e60.append(_spec_cosine(qs["mz"], qs["w"], s60[0], s60[1]) if (s60 is not None and len(s60[0]) > 0) else None)
                    else:
                        k1_spec_scores_e60.append(None)

                rk_m = np.empty(n, dtype=np.float64)
                f2_m = np.empty(n, dtype=np.float64)
                wp_m = np.empty(n, dtype=np.float64)
                hc_m = np.zeros(n, dtype=np.float64)
                nb_m = np.empty(n, dtype=np.float64)
                dd_m = np.empty(n, dtype=np.float64)

                for i, g in enumerate(novs):
                    stats["total_rows"] += 1
                    ck = str(g["key"])
                    rk_m[i] = float(g.get("rk_v", 0.0) or 0.0) - k1_rk
                    f2_m[i] = float(g.get("flare_v2", 0.0) or 0.0) - k1_f2
                    gl_diff = float(g.get("glacier_v2", 0.0) or 0.0) - k1_gl
                    dd_m[i] = float(dd_map.get((mode, cond, mid, ck), 0.0))

                    pol_margins: dict[str, list[float]] = {}
                    hice_margins: list[float] = []
                    n_beat = 0
                    n_valid = 0

                    for qi, qs in enumerate(q_list):
                        pol = qs["polarity"]
                        k1_s35 = k1_spec_scores_e35[qi]
                        c_s35 = sims.get((ck, pol, 35))
                        m35 = None
                        if k1_s35 is not None and c_s35 is not None and len(c_s35[0]) > 0:
                            c_sc35 = _spec_cosine(qs["mz"], qs["w"], c_s35[0], c_s35[1])
                            m35 = c_sc35 - k1_s35
                            pol_margins.setdefault(pol, []).append(m35)

                        m60 = None
                        k1_s60 = k1_spec_scores_e60[qi]
                        if k1_s60 is not None:
                            c_s60 = sims.get((ck, "pos", 60))
                            if c_s60 is not None and len(c_s60[0]) > 0:
                                c_sc60 = _spec_cosine(qs["mz"], qs["w"], c_s60[0], c_s60[1])
                                m60 = c_sc60 - k1_s60
                                hice_margins.append(m60)

                        # Use energy-matched margin when available
                        m_use = m60 if m60 is not None else m35
                        if m_use is not None:
                            n_valid += 1
                            if m_use > 0.0:
                                n_beat += 1

                    if pol_margins:
                        stats["sim_matched_rows"] += 1
                        if len(pol_margins) >= 2:
                            stats["both_pol_rows"] += 1
                        wp_m[i] = min(float(np.mean(v)) for v in pol_margins.values())
                    else:
                        wp_m[i] = gl_diff

                    if hice_margins:
                        stats["hice_matched_rows"] += 1
                        hc_m[i] = float(np.mean(hice_margins))
                    else:
                        hc_m[i] = 0.0

                    if n_valid > 0:
                        nb_m[i] = float(n_beat) / float(n_valid)
                    else:
                        nb_m[i] = 1.0 if gl_diff > 0.0 else 0.0

                extra5 = np.column_stack([rk_m, f2_m, wp_m, hc_m, nb_m])
                extra6 = np.column_stack([rk_m, f2_m, wp_m, hc_m, nb_m, dd_m])
                X5 = np.nan_to_num(np.hstack([X_v1, extra5]), nan=0.0, posinf=0.0, neginf=0.0)
                X6 = np.nan_to_num(np.hstack([X_v1, extra6]), nan=0.0, posinf=0.0, neginf=0.0)
                return X5, X6

            XA5, XA6 = _featurize(it["rows_A"], it["novA"], it["XA"], "A")
            XB5, XB6 = _featurize(it["rows_B"], it["novB"], it["XB"], "B")
            it5 = dict(it)
            it5.update({"XA": XA5, "XB": XB5})
            it6 = dict(it)
            it6.update({"XA": XA6, "XB": XB6})
            # Copy dd_composite onto novA/novB of it6 for optional #56+#57 combo
            dd_col = LIR.FEATURES_BY_SCHEMA[SCHEMA_DUEL_6].index("dd_composite")
            for novs, X in ((it6["novA"], XA6), (it6["novB"], XB6)):
                for i, g in enumerate(novs):
                    g["dd_composite"] = float(X[i, dd_col])
            list5.append(it5)
            list6.append(it6)
        out5[mode] = list5
        out6[mode] = list6
    _log(f"Duel features computed: {stats}")
    return out5, out6, stats


def main() -> int:
    t0 = time.time()
    _register_duel_schemas()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]

    items_raw_v1: dict[str, list[dict[str, Any]]] = {}
    items_hyg_v1: dict[str, list[dict[str, Any]]] = {}
    probs_raw_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    probs_hyg_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    oof_diag: dict[str, Any] = {}

    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_raw_v1[mode] = raw_it
        items_hyg_v1[mode] = hyg_it
        pA_r, pB_r, d_r = P2.run_oof(raw_it, LIR.FEATURE_SCHEMA_V1)
        pA_h, pB_h, d_h = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_raw_v1[mode] = (pA_r, pB_r)
        probs_hyg_v1[mode] = (pA_h, pB_h)
        oof_diag[f"raw_v1_{mode}"] = d_r
        oof_diag[f"hyg_v1_{mode}"] = d_h

    q_specs = load_query_spectra_with_ce()
    sims = load_all_sims()
    dd_map = load_dd_cache()

    items_duel5, items_duel6, feat_stats = compute_duel_features_for_items(st, items_hyg_v1, q_specs, sims, dd_map)

    probs_duel5: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    probs_duel6: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        pA5, pB5, d5 = P2.run_oof(items_duel5[mode], SCHEMA_DUEL_5)
        pA6, pB6, d6 = P2.run_oof(items_duel6[mode], SCHEMA_DUEL_6)
        probs_duel5[mode] = (pA5, pB5)
        probs_duel6[mode] = (pA6, pB6)
        oof_diag[f"duel5_{mode}"] = d5
        oof_diag[f"duel6_{mode}"] = d6
        _log(
            f"OOF [{mode}] v1 AP={oof_diag[f'hyg_v1_{mode}']['mean_np_ap']:.4f} -> "
            f"duel5 AP={d5['mean_np_ap']:.4f} (mono={d5['all_monotone_logit_weights_ge_0']}) -> "
            f"duel6 AP={d6['mean_np_ap']:.4f} (mono={d6['all_monotone_logit_weights_ge_0']})"
        )

    # Verify pure-NumPy HGBR export parity on duel6!
    tr_all = [it for it in items_duel6["noref"] if it["fold"] in FOLDS and len(it["XB"]) > 0]
    X_tr = np.vstack([it["XB"] for it in tr_all])
    y_tr = np.concatenate([it["yB"] for it in tr_all])
    w_tr = np.concatenate([np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0) for it in tr_all])
    spec_full = LIR.LocalIsomerSpecialist(random_state=42, feature_schema=SCHEMA_DUEL_6).fit(X_tr, y_tr, sample_weight=w_tr)
    hgbr_dict = LIR.export_hgbr_to_dict(spec_full.hgbr_, feature_schema=SCHEMA_DUEL_6)
    parity_dp = LIR.hgbr_json_parity(spec_full.hgbr_, hgbr_dict, X_tr[:5000])
    logit_weights_duel6 = {
        f: round(float(spec_full.logit_.w_[j]), 6)
        for j, f in enumerate(LIR.FEATURES_BY_SCHEMA[SCHEMA_DUEL_6])
        if f in DUEL_FEATURES_6
    }
    _log(f"Pure-NumPy HGBR parity on duel6: max |dp| = {parity_dp:.2e} | duel6 logit weights = {logit_weights_duel6}")

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    def _reg(name: str, mode: str, res: dict[str, Any]) -> None:
        frames.setdefault(name, {})[mode] = P2.per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = res

    for mode in MODES:
        _reg("reach_v3_p12", mode, P2.apply_policy(items_raw_v1[mode], probs_raw_v1[mode][0], probs_raw_v1[mode][1], P1.REACH_V3_P12))
        _reg("reach_v3_p12_hygiene", mode, P2.apply_policy(items_hyg_v1[mode], probs_hyg_v1[mode][0], probs_hyg_v1[mode][1], P1.REACH_V3_P12))
        _reg("idea56_duel5", mode, P2.apply_policy(items_duel5[mode], probs_duel5[mode][0], probs_duel5[mode][1], P1.REACH_V3_P12))
        _reg("idea56_duel6", mode, P2.apply_policy(items_duel6[mode], probs_duel6[mode][0], probs_duel6[mode][1], P1.REACH_V3_P12))

    # Also evaluate #56 (duel6) + #57 (nested Tier-1 with inner-fold hard veto) combined!
    _log("Running nested Tier-1 on duel6 (#56 + #57 combined diagnostic)...")
    inner_duel6 = {m: P2.run_inner_oof(items_duel6[m], SCHEMA_DUEL_6) for m in MODES}
    for m in MODES:
        P2.assert_no_selection_leak(inner_duel6[m])
    res_combo, combo_diag = P57.run_nested_tier1(
        st, items_duel6, probs_duel6, inner_duel6, require_dd=True, tag="idea56_57_combo"
    )
    for mode in MODES:
        _reg("idea56_57_combo", mode, res_combo[mode])

    # Paired bootstrap tables against BOTH reach_v3_p12_hygiene and reach_v3_p12
    paired: dict[str, Any] = {}
    for cand in ("idea56_duel5", "idea56_duel6", "idea56_57_combo"):
        for ref_name in ("reach_v3_p12_hygiene", "reach_v3_p12"):
            paired[f"{cand}__vs__{ref_name}"] = {
                mode: P2.paired_table(frames[cand][mode], frames[ref_name][mode], masks)
                for mode in MODES
            }
        d_h = paired[f"{cand}__vs__reach_v3_p12_hygiene"]["noref"]["np_annotated"]
        d_ev = paired[f"{cand}__vs__reach_v3_p12_hygiene"]["noref"]["enveda_0_4"]
        _log(
            f"[SUMMARY {cand:18s} vs hyg noref] np_ann ΔNet25={d_h['delta_net25']:+.4f} {d_h['delta_net25_ci95']} "
            f"(+{d_h['n_better']}/-{d_h['n_worse']}) | ev Δ={d_ev['delta_net25']:+.4f}"
        )

    # Write ranked dirs and run official judge.py lao & dirs
    hyg_root = WORK_DIR / "part1_variants" / "reach_v3_p12_hygiene"
    if not (hyg_root / "cond_a" / "noref").is_dir():
        for mode in MODES:
            hyg_root = P57.write_variant_dirs(st, "reach_v3_p12_hygiene", mode, items_hyg_v1[mode], results["reach_v3_p12_hygiene"][mode])

    judge_out: dict[str, Any] = {}
    for name, it_by in (
        ("idea56_duel5", items_duel5),
        ("idea56_duel6", items_duel6),
        ("idea56_57_combo", items_duel6),
    ):
        judge_out[name] = {}
        root_v = None
        for mode in MODES:
            root_v = P57.write_variant_dirs(st, name, mode, it_by[mode], results[name][mode])
            rec = P57.run_judge_lao(name, root_v, mode)
            judge_out[name][f"lao_{mode}"] = {
                "verdict": rec["verdict"],
                "slices": {s: rec["slices"][s] for s in SLICES if s in rec["slices"]},
            }
        rec_d_hyg = P57.run_judge_dirs(name, root_v, hyg_root / "cond_a" / "noref", hyg_root / "cond_a" / "twins", suffix="condA_vs_hyg")
        rec_d_t1a = P57.run_judge_dirs(name, root_v, WORK_DIR / "base_a" / "noref", WORK_DIR / "base_a" / "twins", suffix="condA_vs_t1a")
        judge_out[name]["dirs_vs_hyg"] = {"verdict": rec_d_hyg.get("verdict"), "reasons": rec_d_hyg.get("reasons")}
        judge_out[name]["dirs_vs_t1a"] = {"verdict": rec_d_t1a.get("verdict"), "reasons": rec_d_t1a.get("reasons")}
        _log(
            f"[JUDGE {name}] lao_noref={judge_out[name]['lao_noref']['verdict']} "
            f"lao_twins={judge_out[name]['lao_twins']['verdict']} "
            f"dirs_vs_hyg={judge_out[name]['dirs_vs_hyg']['verdict']}"
        )

    report = {
        "schema_version": "w10b_part2_idea56/v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "feature_stats": feat_stats,
        "hgbr_json_parity_max_abs_dp": parity_dp,
        "duel6_logit_weights": logit_weights_duel6,
        "oof_diag": oof_diag,
        "combo_nested_diag": combo_diag,
        "variants": {
            name: {mode: P2.slice_summary(frames[name][mode], masks) for mode in MODES}
            for name in frames
        },
        "paired": paired,
        "judge": judge_out,
    }
    out_p = RES_DIR / "part2_idea56_report.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Saved {out_p} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
