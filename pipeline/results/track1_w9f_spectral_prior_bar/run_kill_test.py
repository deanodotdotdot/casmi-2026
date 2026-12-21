"""Idea #53 kill-test: Spectral-plausibility bar (#53a), near-tie npobt bar (#53b),
and standalone delta_max prior-spread soft cap (#53c) on post-shortlist database/vendor priors.

Evaluates incrementally on top of `wave_d_s4_t1a_v2_t1c` across `dev04` (`noref`, `twins`, `nolib`),
with strict 5-fold OOF selection, matched shuffled-`gap` negative controls, and the two non-CASMI
rarity counterfactuals (`pseudo_pubchem_only`, `pseudo_non_obt` on `np_0_4`).
0 GPU CUs, CPU-only, 0 CASMI reads, 0 production files modified.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.evaluation import judge
from pipeline.isomer_rank import score
from pipeline.results.track1_w9d_analogue_prior.common import (
    Dev04T1Av2T1CHarness,
    format_diff,
    paired_diff,
    summarize_against_base,
)
from pipeline.results.track1_w9d_analogue_prior.exp50ab_prior_hygiene import load_index_metadata
from pipeline.results.track1_w9f_spectral_prior_bar import prior_bar as PB

OUT_DIR = Path(__file__).resolve().parent
FOLDS = ("0", "1", "2", "3", "4")
MODES = ("noref", "twins", "nolib")
SHUFFLE_SEED = 20261203


def prepare_ds_features(
    harness: Dev04T1Av2T1CHarness,
    pool_df: pd.DataFrame,
    np_map: dict[str, float],
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Extract per-dataset candidate metadata aligned to `harness.cache[(ds, 'noref')]['sub']`,
    plus molecule-level `np_non_obt` mask."""
    ds_feat: dict[str, dict[str, Any]] = {}
    for ds in judge.DC.DEV_DATASETS:
        d = harness.cache[(ds, "noref")]
        sub = d["sub"]
        keys = sub["key"].astype(str).to_numpy()
        al = pool_df.reindex(keys)
        ann = np.zeros(len(keys), dtype=bool)
        for f in score.ANNOTATION_FLAGS:
            ann |= al[f].fillna(False).to_numpy(dtype=bool)
        obt = al["is_obtainable"].fillna(False).to_numpy(dtype=bool)
        pmid = al["pmid_count"].fillna(0).to_numpy(dtype=np.float64)
        pat = al["patent_count"].fillna(0).to_numpy(dtype=np.float64)
        pop_term = PB.LAM_BASE * score.pop(pmid, pat)
        prior = sub["prior"].to_numpy(dtype=np.float64)
        sp_f = d["tot_pre_t1c"] - prior
        in_sl = sub["in_shortlist"].to_numpy(dtype=bool)
        np_vals = np.array([np_map.get(k, np.nan) for k in keys], dtype=np.float64)
        mol_is_np = np.array([bool(harness.masks["np_0_4"][harness.mid_to_idx[m]]) for m in d["mols"]], dtype=bool)
        ds_feat[ds] = {
            "mol_arr": d["mol_arr"],
            "n_mol": d["n_mol"],
            "in_sl": in_sl,
            "is_ans": d["is_ans"],
            "prior": prior,
            "pop_term": pop_term,
            "sp_f": sp_f,
            "ann": ann,
            "obt": obt,
            "np_vals": np_vals,
            "mol_is_np": mol_is_np,
        }

    # Build molecule-level `np_non_obt` mask (consistent with W9-D)
    ans_rows = harness.base[harness.base["is_answer"]].drop_duplicates("molecule_id", keep="first").set_index("molecule_id")
    ans_obt = np.zeros(len(harness.mids_all), dtype=bool)
    for i, mid in enumerate(harness.mids_all):
        if mid not in ans_rows.index:
            continue
        k = str(ans_rows.at[mid, "key"])
        if k in pool_df.index:
            ans_obt[i] = bool(pool_df.at[k, "is_obtainable"])
    extra_masks = {
        "np_non_obt": harness.masks["np_annotated"] & (~ans_obt),
    }
    return ds_feat, extra_masks


def build_counterfactual_features(
    ds_feat: dict[str, dict[str, Any]],
    *,
    mode: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Build counterfactual per-dataset feature dict and baseline `tot_delta_by_ds` (`prior_cf - prior`)."""
    cf_feat: dict[str, dict[str, Any]] = {}
    base_cf_delta: dict[str, np.ndarray] = {}
    for ds, f in ds_feat.items():
        pr_cf, pop_cf, ann_cf, obt_cf = PB.build_counterfactual_state(
            f["mol_arr"],
            f["n_mol"],
            f["in_sl"],
            f["is_ans"],
            f["prior"],
            f["pop_term"],
            f["ann"],
            f["obt"],
            f["np_vals"],
            f["mol_is_np"],
            mode=mode,
        )
        base_cf_delta[ds] = pr_cf - f["prior"]
        cf_feat[ds] = {
            **f,
            "prior": pr_cf,
            "pop_term": pop_cf,
            "ann": ann_cf,
            "obt": obt_cf,
        }
    return cf_feat, base_cf_delta


def make_delta_fn(spec: dict[str, Any], *, shuffled_override: bool | None = None) -> Callable[[dict[str, Any]], np.ndarray]:
    """Return a function `f -> delta` for a config spec."""
    family = spec["family"]
    shuf = bool(spec.get("shuffled_gap", False)) if shuffled_override is None else bool(shuffled_override)
    seed = int(spec.get("seed", SHUFFLE_SEED))
    if family == "baseline":
        return lambda f: np.zeros(len(f["mol_arr"]), dtype=np.float64)
    if family == "53a":
        return lambda f: PB.apply_53a_spectral_bar(
            f["mol_arr"], f["n_mol"], f["in_sl"], f["sp_f"], f["prior"], f["pop_term"], f["ann"],
            tau=float(spec["tau"]), scale=float(spec["scale"]), decay=str(spec["decay"]),
            shuffled_gap=shuf, seed=seed,
        )
    if family == "53b":
        return lambda f: PB.apply_53b_npobt_bar(
            f["mol_arr"], f["n_mol"], f["in_sl"], f["sp_f"], f["ann"], f["obt"],
            m_thresh=float(spec["m_thresh"]), ramp=str(spec["ramp"]),
            shuffled_gap=shuf, seed=seed,
        )
    if family == "53c":
        return lambda f: PB.apply_53c_prior_cap(
            f["mol_arr"], f["n_mol"], f["in_sl"], f["prior"],
            delta_max=float(spec["delta_max"]), cap_type=str(spec["cap_type"]),
        )
    raise ValueError(f"unknown family {family!r}")


def evaluate_config_real_and_cf(
    harness: Dev04T1Av2T1CHarness,
    ds_feat: dict[str, dict[str, Any]],
    cf_po_feat: dict[str, dict[str, Any]],
    cf_po_base_delta: dict[str, np.ndarray],
    cf_no_feat: dict[str, dict[str, Any]],
    cf_no_base_delta: dict[str, np.ndarray],
    spec: dict[str, Any],
    *,
    shuffled_override: bool | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Evaluate a config on real dev04, pseudo_pubchem_only, and pseudo_non_obt."""
    fn = make_delta_fn(spec, shuffled_override=shuffled_override)
    d_real = {ds: fn(f) for ds, f in ds_feat.items()}
    rr_real, _ = harness.evaluate(tot_delta_by_ds=d_real, modes=MODES, recompute_t1c=True)

    d_po = {ds: cf_po_base_delta[ds] + fn(f) for ds, f in cf_po_feat.items()}
    rr_po, _ = harness.evaluate(tot_delta_by_ds=d_po, modes=MODES, recompute_t1c=True)

    d_no = {ds: cf_no_base_delta[ds] + fn(f) for ds, f in cf_no_feat.items()}
    rr_no, _ = harness.evaluate(tot_delta_by_ds=d_no, modes=MODES, recompute_t1c=True)
    return rr_real, rr_po, rr_no


def run_strict_oof(
    candidate_names: list[str],
    rr_real_map: dict[str, dict[str, np.ndarray]],
    rr_po_map: dict[str, dict[str, np.ndarray]],
    rr_no_map: dict[str, dict[str, np.ndarray]],
    base_rr: dict[str, np.ndarray],
    base_po_rr: dict[str, np.ndarray],
    base_no_rr: dict[str, np.ndarray],
    harness: Dev04T1Av2T1CHarness,
    *,
    primary_slice: str = "dev_0_4",
) -> dict[str, Any]:
    """Strict 5-fold OOF selection: on each fold k, select strictly on folds != k
    subject to real-NP non-harm constraints on folds != k."""
    oof_real = {m: base_rr[m].copy() for m in MODES}
    oof_po = {m: base_po_rr[m].copy() for m in MODES}
    oof_no = {m: base_no_rr[m].copy() for m in MODES}
    selected_per_fold: dict[str, str] = {}

    m_np = harness.masks["np_0_4"]
    m_env = harness.masks["enveda_0_4"]
    m_prim = harness.masks[primary_slice]
    m_pub = harness.masks["dev_pubchem_only"]

    for f in FOLDS:
        in_f = harness.folds == f
        tr = ~in_f

        best_name = "baseline"
        best_key = (-1e9, -1e9)
        for name in ["baseline"] + [c for c in candidate_names if c != "baseline"]:
            rr_c = rr_real_map[name]
            d_np_nr = float((rr_c["noref"][tr & m_np] - base_rr["noref"][tr & m_np]).mean())
            d_env_nr = float((rr_c["noref"][tr & m_env] - base_rr["noref"][tr & m_env]).mean())
            d_np_tw = float((rr_c["twins"][tr & m_np] - base_rr["twins"][tr & m_np]).mean())
            if d_np_nr < -0.0005 or d_env_nr < -0.0010 or d_np_tw < -0.0005:
                continue
            d_prim = float((rr_c["noref"][tr & m_prim] - base_rr["noref"][tr & m_prim]).mean())
            d_pub = float((rr_c["noref"][tr & m_pub] - base_rr["noref"][tr & m_pub]).mean())
            key = (round(d_prim, 8), round(d_pub, 8))
            if key > best_key:
                best_key = key
                best_name = name

        selected_per_fold[f] = best_name
        for m in MODES:
            oof_real[m][in_f] = rr_real_map[best_name][m][in_f]
            oof_po[m][in_f] = rr_po_map[best_name][m][in_f]
            oof_no[m][in_f] = rr_no_map[best_name][m][in_f]

    return {
        "selected_per_fold": selected_per_fold,
        "oof_real": oof_real,
        "oof_po": oof_po,
        "oof_no": oof_no,
    }


def check_keep_gate(
    rep_real: dict[str, Any],
    rep_po_nr: dict[str, Any],
    ctrl_rep_real: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the exact W9-F Keep Gate."""
    nr = rep_real["noref"]
    tw = rep_real["twins"]
    cond_pub = (nr["dev_pubchem_only"]["diff"] >= 0.0030) and (nr["dev_pubchem_only"]["lo"] > 0.0)
    cond_rare = (nr["np_non_obt"]["diff"] >= 0.0030) and (rep_po_nr["diff"] >= 0.0150)
    cond_trigger = bool(cond_pub or cond_rare)
    cond_np_nr = nr["np_0_4"]["diff"] >= -0.0005
    cond_env_nr = nr["enveda_0_4"]["diff"] >= -0.0010
    cond_np_tw = tw["np_0_4"]["diff"] >= -0.0005
    cond_dev_nr = nr["dev_0_4"]["diff"] > 0.0005
    if ctrl_rep_real is not None:
        c_nr = ctrl_rep_real["noref"]
        cond_ctrl = (nr["dev_0_4"]["diff"] > c_nr["dev_0_4"]["diff"]) and (
            nr["dev_pubchem_only"]["diff"] > c_nr["dev_pubchem_only"]["diff"]
        )
    else:
        cond_ctrl = True
    passed = bool(cond_trigger and cond_np_nr and cond_env_nr and cond_np_tw and cond_dev_nr and cond_ctrl)
    return {
        "passed": passed,
        "cond_pub": bool(cond_pub),
        "cond_rare": bool(cond_rare),
        "cond_trigger": cond_trigger,
        "cond_np_nr": bool(cond_np_nr),
        "cond_env_nr": bool(cond_env_nr),
        "cond_np_tw": bool(cond_np_tw),
        "cond_dev_nr": bool(cond_dev_nr),
        "cond_ctrl": bool(cond_ctrl),
    }


def main() -> None:
    t0 = time.time()
    print("Loading Dev04T1Av2T1CHarness and index.arrow metadata...", flush=True)
    harness = Dev04T1Av2T1CHarness()
    uniq_keys = harness.base["key"].astype(str).unique().tolist()
    pool_df, np_map = load_index_metadata(uniq_keys)
    ds_feat, extra_masks = prepare_ds_features(harness, pool_df, np_map)
    print(f"Loaded {len(pool_df):,} keys; np_non_obt={int(extra_masks['np_non_obt'].sum())}", flush=True)

    # 1. Verify exact baseline parity when disabled
    zero_deltas = {
        "53a_disabled": {ds: PB.apply_53a_spectral_bar(f["mol_arr"], f["n_mol"], f["in_sl"], f["sp_f"], f["prior"], f["pop_term"], f["ann"], tau=np.inf, scale=2.0) for ds, f in ds_feat.items()},
        "53b_disabled": {ds: PB.apply_53b_npobt_bar(f["mol_arr"], f["n_mol"], f["in_sl"], f["sp_f"], f["ann"], f["obt"], m_thresh=np.inf) for ds, f in ds_feat.items()},
        "53c_disabled": {ds: PB.apply_53c_prior_cap(f["mol_arr"], f["n_mol"], f["in_sl"], f["prior"], delta_max=np.inf) for ds, f in ds_feat.items()},
    }
    parity_checks: dict[str, float] = {}
    for k, dmap in zero_deltas.items():
        rr_z, _ = harness.evaluate(tot_delta_by_ds=dmap, modes=MODES, recompute_t1c=True)
        max_diff = max(float(np.abs(rr_z[m] - harness.base_rr[m]).max()) for m in MODES)
        parity_checks[k] = max_diff
        assert max_diff == 0.0, f"Baseline parity failed for {k}: {max_diff}"
    print(f"Baseline parity verified: {parity_checks}", flush=True)

    # 2. Build counterfactual baselines
    cf_po_feat, cf_po_base_delta = build_counterfactual_features(ds_feat, mode="pseudo_pubchem_only")
    cf_no_feat, cf_no_base_delta = build_counterfactual_features(ds_feat, mode="pseudo_non_obt")
    base_po_rr, _ = harness.evaluate(tot_delta_by_ds=cf_po_base_delta, modes=MODES, recompute_t1c=True)
    base_no_rr, _ = harness.evaluate(tot_delta_by_ds=cf_no_base_delta, modes=MODES, recompute_t1c=True)
    m_np = harness.masks["np_0_4"]
    print(
        f"Baseline np_0_4 noref: real={harness.base_rr['noref'][m_np].mean():.4f} | "
        f"pseudo_pubchem_only={base_po_rr['noref'][m_np].mean():.4f} | "
        f"pseudo_non_obt={base_no_rr['noref'][m_np].mean():.4f}",
        flush=True,
    )

    # 3. Build config grids
    specs: dict[str, dict[str, Any]] = {"baseline": {"family": "baseline"}}
    names_53a: list[str] = []
    for decay in ("exp", "hinge"):
        for tau in (3.0, 4.5, 6.0, 8.0):
            for scale in (2.0, 4.0):
                nm = f"53a_{decay}_tau{tau:g}_sc{scale:g}"
                specs[nm] = {"family": "53a", "decay": decay, "tau": tau, "scale": scale, "shuffled_gap": False}
                names_53a.append(nm)

    names_53b: list[str] = []
    for ramp in ("step", "linear_0_m", "exp_after_m"):
        for m_t in (0.5, 1.0, 2.0, 3.0):
            nm = f"53b_{ramp}_m{m_t:g}"
            specs[nm] = {"family": "53b", "ramp": ramp, "m_thresh": m_t, "shuffled_gap": False}
            names_53b.append(nm)

    names_53c: list[str] = []
    for cap_type in ("tanh", "hard"):
        for dm in (4.0, 5.5, 7.0, 8.5):
            nm = f"53c_{cap_type}_dmax{dm:g}"
            specs[nm] = {"family": "53c", "cap_type": cap_type, "delta_max": dm}
            names_53c.append(nm)

    rr_real_map: dict[str, dict[str, np.ndarray]] = {"baseline": harness.base_rr}
    rr_po_map: dict[str, dict[str, np.ndarray]] = {"baseline": base_po_rr}
    rr_no_map: dict[str, dict[str, np.ndarray]] = {"baseline": base_no_rr}

    # Matched shuffled-gap controls for #53a and #53b
    ctrl_real_map: dict[str, dict[str, np.ndarray]] = {"baseline": harness.base_rr}
    ctrl_po_map: dict[str, dict[str, np.ndarray]] = {"baseline": base_po_rr}
    ctrl_no_map: dict[str, dict[str, np.ndarray]] = {"baseline": base_no_rr}

    fixed_grid_results: dict[str, Any] = {}
    ctrl_grid_results: dict[str, Any] = {}

    def summarize_full(rr_r, rr_po, rr_no):
        rep_r = summarize_against_base(rr_r, harness.base_rr, harness.masks, harness.has_ref_mask, extra_masks=extra_masks)
        cf_out = {}
        for m in MODES:
            cf_out[m] = {
                "pseudo_pubchem_only": paired_diff(rr_po[m], base_po_rr[m], m_np),
                "pseudo_non_obt": paired_diff(rr_no[m], base_no_rr[m], m_np),
            }
        return {"real": rep_r, "counterfactuals": cf_out}

    all_grid = names_53a + names_53b + names_53c
    print(f"\nRunning {len(all_grid)} fixed-grid configs + {len(names_53a) + len(names_53b)} shuffled-gap controls...", flush=True)
    for nm in all_grid:
        spec = specs[nm]
        rr_r, rr_po, rr_no = evaluate_config_real_and_cf(
            harness, ds_feat, cf_po_feat, cf_po_base_delta, cf_no_feat, cf_no_base_delta, spec
        )
        rr_real_map[nm] = rr_r
        rr_po_map[nm] = rr_po
        rr_no_map[nm] = rr_no
        res = summarize_full(rr_r, rr_po, rr_no)
        fixed_grid_results[nm] = {"spec": spec, **res}

        nr = res["real"]["noref"]
        tw = res["real"]["twins"]
        po_nr = res["counterfactuals"]["noref"]["pseudo_pubchem_only"]
        no_nr = res["counterfactuals"]["noref"]["pseudo_non_obt"]
        print(
            f"  {nm:26s} | pub={nr['dev_pubchem_only']['diff']:+.4f} | np={nr['np_0_4']['diff']:+.4f} | "
            f"env={nr['enveda_0_4']['diff']:+.4f} | np_tw={tw['np_0_4']['diff']:+.4f} | "
            f"dev={nr['dev_0_4']['diff']:+.4f} | nonobt={nr['np_non_obt']['diff']:+.4f} | "
            f"cf_po={po_nr['diff']:+.4f} | cf_no={no_nr['diff']:+.4f}",
            flush=True,
        )

        if spec["family"] in ("53a", "53b"):
            cr, cpo, cno = evaluate_config_real_and_cf(
                harness, ds_feat, cf_po_feat, cf_po_base_delta, cf_no_feat, cf_no_base_delta, spec,
                shuffled_override=True,
            )
            ctrl_real_map[nm] = cr
            ctrl_po_map[nm] = cpo
            ctrl_no_map[nm] = cno
            ctrl_grid_results[nm] = summarize_full(cr, cpo, cno)

    # 4. Strict 5-fold OOF selection per family and combined
    oof_suites = [
        ("53a_oof_dev04", names_53a, "dev_0_4"),
        ("53a_oof_pubchem", names_53a, "dev_pubchem_only"),
        ("53b_oof_dev04", names_53b, "dev_0_4"),
        ("53b_oof_pubchem", names_53b, "dev_pubchem_only"),
        ("53c_oof_dev04", names_53c, "dev_0_4"),
        ("53c_oof_pubchem", names_53c, "dev_pubchem_only"),
        ("all53_oof_dev04", all_grid, "dev_0_4"),
        ("all53_oof_pubchem", all_grid, "dev_pubchem_only"),
    ]
    oof_results: dict[str, Any] = {}
    print("\n=== Strict 5-Fold OOF Selection Results ===", flush=True)
    for suite_name, cand_list, prim_slice in oof_suites:
        oof = run_strict_oof(
            cand_list, rr_real_map, rr_po_map, rr_no_map,
            harness.base_rr, base_po_rr, base_no_rr, harness,
            primary_slice=prim_slice,
        )
        res = summarize_full(oof["oof_real"], oof["oof_po"], oof["oof_no"])

        # Matched shuffled-gap control for OOF (using the exact same per-fold selected configs)
        ctrl_res = None
        if any(specs[nm]["family"] in ("53a", "53b") for nm in oof["selected_per_fold"].values()):
            ctrl_oof_r = {m: harness.base_rr[m].copy() for m in MODES}
            ctrl_oof_po = {m: base_po_rr[m].copy() for m in MODES}
            ctrl_oof_no = {m: base_no_rr[m].copy() for m in MODES}
            for f, nm in oof["selected_per_fold"].items():
                in_f = harness.folds == f
                src_r = ctrl_real_map.get(nm, rr_real_map[nm])
                src_po = ctrl_po_map.get(nm, rr_po_map[nm])
                src_no = ctrl_no_map.get(nm, rr_no_map[nm])
                for m in MODES:
                    ctrl_oof_r[m][in_f] = src_r[m][in_f]
                    ctrl_oof_po[m][in_f] = src_po[m][in_f]
                    ctrl_oof_no[m][in_f] = src_no[m][in_f]
            ctrl_res = summarize_full(ctrl_oof_r, ctrl_oof_po, ctrl_oof_no)

        gate = check_keep_gate(
            res["real"],
            res["counterfactuals"]["noref"]["pseudo_pubchem_only"],
            ctrl_res["real"] if ctrl_res is not None else None,
        )
        oof_results[suite_name] = {
            "primary_slice": prim_slice,
            "selected_per_fold": oof["selected_per_fold"],
            "result": res,
            "shuffled_control": ctrl_res,
            "keep_gate": gate,
        }
        nr = res["real"]["noref"]
        tw = res["real"]["twins"]
        po_nr = res["counterfactuals"]["noref"]["pseudo_pubchem_only"]
        no_nr = res["counterfactuals"]["noref"]["pseudo_non_obt"]
        c_str = ""
        if ctrl_res is not None:
            cnr = ctrl_res["real"]["noref"]
            c_str = f" | ctrl_dev={cnr['dev_0_4']['diff']:+.4f} ctrl_pub={cnr['dev_pubchem_only']['diff']:+.4f}"
        print(
            f"  {suite_name:18s} | folds={list(oof['selected_per_fold'].values())}\n"
            f"    pub={format_diff(nr['dev_pubchem_only'])} | np={format_diff(nr['np_0_4'])} | "
            f"env={format_diff(nr['enveda_0_4'])} | np_tw={format_diff(tw['np_0_4'])}\n"
            f"    dev={format_diff(nr['dev_0_4'])} | nonobt={format_diff(nr['np_non_obt'])} | "
            f"cf_po={format_diff(po_nr)} | cf_no={format_diff(no_nr)}{c_str}\n"
            f"    KEEP_GATE={gate['passed']} ({gate})",
            flush=True,
        )

    out_payload = {
        "meta": {
            "baseline_profile": "wave_d_s4_t1a_v2_t1c",
            "cube_baseline": "wave_d_s4_t1a",
            "boot_reps": int(judge.BOOT),
            "boot_seed": int(judge.BOOT_SEED),
            "shuffle_seed": SHUFFLE_SEED,
            "elapsed_seconds": round(time.time() - t0, 2),
            "baseline_parity_max_abs_diff": parity_checks,
            "baseline_np04_noref_real": round(float(harness.base_rr["noref"][m_np].mean()), 6),
            "baseline_np04_noref_pseudo_pubchem_only": round(float(base_po_rr["noref"][m_np].mean()), 6),
            "baseline_np04_noref_pseudo_non_obt": round(float(base_no_rr["noref"][m_np].mean()), 6),
        },
        "fixed_grid": fixed_grid_results,
        "shuffled_controls": ctrl_grid_results,
        "oof": oof_results,
    }
    out_path = OUT_DIR / "exp53_prior_bar.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\nWrote {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
