"""Wave 14-2 Task Card T14 (E03) — Fast 0-CU Kill-Test & Strict 5-Fold Nested OOF.

Evaluates reference-free synthetic parent-shift features (`syn_core_cos`, `syn_site_gain_cos`,
`syn_harmonic_core_site`, `syn_simile_sim_parent`) on unmeasured-parent (`#59`-equivalent,
`ref_p` masked out) pairs and `syn_seed_diff_adv` on `ΔF=0` seed isomers (`regio_swap`,
`mmp_seed`, `glyco_core`) on `dev04` natural products (`enveda`, `timsbench`, `public_np`).

Hard invariants:
  - 0 CU (CPU only, <= 2 MP workers under nice -n 10, OMP_NUM_THREADS=1).
  - ZERO CASMI reads (strictly dev04 folds 0-4).
  - Strict 5-fold nested OOF via `LIR.LocalIsomerSpecialist` with monotone `+1` on all
    positive spectral concordance features.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import parent_shift as PS
from pipeline.isomer_rank import reference as REF
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w14_t14_p59_seed_shift"
SIM_CACHE_PATH = WORK_DIR / "glacier_v2_syn_sim_cache.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
TOP_K_SIM = 6
N_WORKERS = 2


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _register_schemas() -> None:
    syn_extra = PS.SYNTHETIC_SHIFT_EXTRA_FEATURES
    LIR.FEATURES_BY_SCHEMA["v1_syn"] = LIR.SPECIALIST_FEATURES + syn_extra
    LIR.MONOTONE_BY_SCHEMA["v1_syn"] = LIR.MONOTONE_POS_FEATURES | frozenset(syn_extra)
    LIR.FEATURES_BY_SCHEMA["v1_shift_syn"] = LIR.SPECIALIST_FEATURES_V1_SHIFT + syn_extra
    LIR.MONOTONE_BY_SCHEMA["v1_shift_syn"] = LIR.MONOTONE_POS_FEATURES_V1_SHIFT | frozenset(syn_extra)


def _extract_matrix(novs: Sequence[dict[str, Any]], base_X: np.ndarray, extra_cols: Sequence[str]) -> np.ndarray:
    if len(novs) == 0:
        return np.zeros((0, base_X.shape[1] + len(extra_cols)), dtype=np.float64)
    ext = np.column_stack([
        np.array([float(g.get(c, 0.0) or 0.0) for g in novs], dtype=np.float64)
        for c in extra_cols
    ])
    ext = np.nan_to_num(ext, nan=0.0, posinf=0.0, neginf=0.0)
    return np.hstack([base_X, ext])


def _load_or_simulate(
    needed: dict[tuple[str, str], str],
) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    sims: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if SIM_CACHE_PATH.is_file():
        df = pq.read_table(SIM_CACHE_PATH).to_pandas()
        for r in df.itertuples(index=False):
            m = np.asarray(r.mz, dtype=np.float64)
            w = np.sqrt(np.maximum(np.asarray(r.intensity, dtype=np.float64), 0.0))
            nrm = float(np.linalg.norm(w))
            if nrm > 0.0:
                w = w / nrm
            sims[(str(r.molecule_key), str(r.polarity))] = (m, w)
        _log(f"Loaded {len(sims):,} cached sims from {SIM_CACHE_PATH}")

    missing = {kp: smi for kp, smi in needed.items() if kp not in sims}
    new_rows: list[tuple[str, str, list[float], list[float]]] = []

    # 1. Check read-only GLACIER v2 stores
    if missing:
        for pol, sdir in (
            ("pos", GLACIER_V2_POS_STORE / "timsTOF" / "e35"),
            ("neg", GLACIER_V2_NEG_STORE / "MH_neg" / "timsTOF" / "e35"),
        ):
            want = {k for k, p in missing if p == pol}
            if not want or not sdir.is_dir():
                continue
            for pf in sorted(sdir.rglob("*.parquet")):
                t = pq.read_table(pf, columns=["molecule_key", "mz", "intensity"])
                mkeys = t["molecule_key"].to_pylist()
                hit_idx = [i for i, k in enumerate(mkeys) if str(k) in want and (str(k), pol) not in sims]
                if not hit_idx:
                    continue
                sub = t.take(hit_idx).to_pandas()
                for r in sub.itertuples(index=False):
                    k = str(r.molecule_key)
                    if (k, pol) in sims:
                        continue
                    mz_p, w_p = PS.prep_spectrum(r.mz, r.intensity, top_n=80, floor=0.002)
                    sims[(k, pol)] = (mz_p, w_p)
                    new_rows.append((k, pol, mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist()))
        missing = {kp: smi for kp, smi in needed.items() if kp not in sims}

    # 2. Check #59 coconut_glacier_parents.parquet (0 extra simulations)
    if missing:
        cgp_hits = PS.load_coconut_glacier_parent_sims(set(missing.keys()))
        for (k, pol), (mz_p, w_p) in cgp_hits.items():
            sims[(k, pol)] = (mz_p, w_p)
            new_rows.append((k, pol, mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist()))
        missing = {kp: smi for kp, smi in needed.items() if kp not in sims}

    # 3. Simulate remaining missing SMILES on <= 2 CPU workers
    sim_info: dict[str, Any] = {
        "n_needed": len(needed),
        "n_from_stores": len(needed) - len(missing),
        "n_simulated": len(missing),
        "n_workers": N_WORKERS,
        "elapsed_s": 0.0,
    }
    if missing:
        by_pol: dict[str, list[tuple[str, str]]] = {"pos": [], "neg": []}
        for (k, pol), smi in sorted(missing.items()):
            if smi:
                by_pol[pol].append((k, smi))
        tasks = []
        for pol in ("pos", "neg"):
            arr = by_pol[pol]
            if not arr:
                continue
            csz = max(64, (len(arr) + N_WORKERS * 8 - 1) // (N_WORKERS * 8))
            for i in range(0, len(arr), csz):
                tasks.append((pol, arr[i : i + csz]))
        _log(f"Simulating {len(missing):,} missing SMILES on {N_WORKERS} CPU workers ({len(tasks)} chunks)...")
        t_s = time.time()
        done_n = 0
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=mp_worker_initializer) as ex:
            for part in ex.map(P36._sim_worker, tasks):
                new_rows.extend(part)
                done_n += len(part)
                for k, pol, ml, il in part:
                    m = np.asarray(ml, dtype=np.float64)
                    w = np.sqrt(np.maximum(np.asarray(il, dtype=np.float64), 0.0))
                    nrm = float(np.linalg.norm(w))
                    if nrm > 0.0:
                        w = w / nrm
                    sims[(k, pol)] = (m, w)
                if done_n % 2000 < 250 or done_n >= len(missing):
                    _log(f"  simulated {done_n:,}/{len(missing):,} ({time.time() - t_s:.1f}s)")
        sim_info["elapsed_s"] = round(time.time() - t_s, 1)

    if new_rows:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        seen = set()
        out_rows = []
        for k, pol, ml, il in new_rows:
            if (k, pol) not in seen:
                seen.add((k, pol))
                out_rows.append({"molecule_key": k, "polarity": pol, "mz": ml, "intensity": il})
        if SIM_CACHE_PATH.is_file():
            for r in pq.read_table(SIM_CACHE_PATH).to_pandas().itertuples(index=False):
                kp = (str(r.molecule_key), str(r.polarity))
                if kp not in seen:
                    seen.add(kp)
                    out_rows.append({"molecule_key": kp[0], "polarity": kp[1], "mz": list(r.mz), "intensity": list(r.intensity)})
        DC._atomic_write_parquet(SIM_CACHE_PATH, pd.DataFrame(out_rows))
        _log(f"Saved {len(out_rows):,} cached sims to {SIM_CACHE_PATH}")

    return sims, sim_info


def _oof_probs(items: list[dict[str, Any]], x_key: str, schema: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Strict 5-fold OOF specialist probabilities strictly on `fold in FOLDS` (0..4)."""
    fold_set = set(FOLDS)
    eval_items = [it for it in items if int(it["fold"]) in fold_set and len(it["yB"]) > 0]
    oof_p: list[np.ndarray] = [np.zeros(len(it["yB"]), dtype=np.float64) for it in eval_items]
    mono_ok = True
    for f in FOLDS:
        tr = [it for it in eval_items if int(it["fold"]) in fold_set and int(it["fold"]) != f]
        X_tr = np.vstack([it[x_key] for it in tr])
        y_tr = np.concatenate([it["yB"] for it in tr])
        spec = LIR.LocalIsomerSpecialist(random_state=42 + f, feature_schema=schema).fit(X_tr, y_tr)
        # Check monotone logistic weights >= 0
        feats = LIR.FEATURES_BY_SCHEMA[schema]
        mpos = LIR.MONOTONE_BY_SCHEMA[schema]
        coef = np.asarray(spec.logit_.w_, dtype=np.float64).ravel()
        for ci, fn in enumerate(feats):
            if fn in mpos and float(coef[ci]) < -1e-12:
                mono_ok = False
        for idx, it in enumerate(eval_items):
            if int(it["fold"]) == f:
                oof_p[idx] = spec.predict_proba(it[x_key])
    p_all = np.concatenate(oof_p)
    y_all = np.concatenate([it["yB"] for it in eval_items])
    return p_all, y_all, {"mono_ok": mono_ok, "n_eval_mols": len(eval_items)}


def _safe_ap(y: np.ndarray, s: np.ndarray) -> float:
    if len(y) == 0 or int(y.sum()) == 0 or int(y.sum()) == len(y):
        return float("nan")
    return float(average_precision_score(y, s))


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(y) == 0 or int(y.sum()) == 0 or int(y.sum()) == len(y):
        return float("nan")
    return float(roc_auc_score(y, s))


def main() -> int:
    t0 = time.time()
    _register_schemas()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    raw_it = P2.build_items(st, "live", "noref", LIR.FEATURE_SCHEMA_V1)
    all_items = R51A._filter_items_e180(raw_it, e180)
    fold_set = set(FOLDS)
    np_items = [it for it in all_items if it["is_np"] and int(it["fold"]) in fold_set and len(it["novB"]) > 0]
    _log(f"Loaded {len(np_items):,} NP dev04 folds 0-4 molecules (noref novB; strictly excluding fold==-1)")

    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)

    # Collect needed SMILES for top_k_sim=6 on NP novB (candidates, parents, top-1 known seed S_0)
    all_pkeys: set[str] = set()
    needed: dict[tuple[str, str], str] = {}
    cand_smis: set[str] = set()
    top1_seed_by_mid: dict[str, tuple[str, str]] = {}

    for it in np_items:
        mid = str(it["molecule_id"])
        pols = {qs["polarity"] for qs in q_specs.get(mid, [])}
        if not pols:
            continue
        if it["rows_B"]:
            s0k = str(it["rows_B"][0]["key"])
            s0s = str(it["rows_B"][0].get("smiles", "") or "")
            if s0k and s0s:
                top1_seed_by_mid[mid] = (s0k, s0s)
                for pol in pols:
                    needed[(s0k, pol)] = s0s
        novs = it["novB"]
        sp = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
        for idx in np.argsort(-sp, kind="mergesort")[:TOP_K_SIM]:
            g = novs[int(idx)]
            ck = str(g["key"])
            cs = str(g.get("smiles", "") or "")
            if cs:
                cand_smis.add(cs)
                for pol in pols:
                    needed[(ck, pol)] = cs
            pk = g.get("best_parent_key")
            if pk and str(pk) not in ("", "None"):
                all_pkeys.add(str(pk))

    # Load parent SMILES from clean/combined.parquet
    tbl = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        columns=["molecule_key", "normalized_smiles"],
        filters=[("molecule_key", "in", sorted(all_pkeys))],
    )
    parent_smiles: dict[str, str] = {}
    for mk, smi in zip(tbl["molecule_key"].to_pylist(), tbl["normalized_smiles"].to_pylist()):
        if mk and smi and str(mk) not in parent_smiles:
            parent_smiles[str(mk)] = str(smi)

    for it in np_items:
        mid = str(it["molecule_id"])
        pols = {qs["polarity"] for qs in q_specs.get(mid, [])}
        if not pols:
            continue
        novs = it["novB"]
        sp = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
        for idx in np.argsort(-sp, kind="mergesort")[:TOP_K_SIM]:
            pk = novs[int(idx)].get("best_parent_key")
            if pk and str(pk) in parent_smiles:
                for pol in pols:
                    needed[(str(pk), pol)] = parent_smiles[str(pk)]

    sims, sim_info = _load_or_simulate(needed)
    mass_map = PS.exact_mass_map(sorted(set(parent_smiles.values()) | cand_smis))

    # Build two feature views per molecule:
    # View 1 (REAL): measured parents get dd_*; unmeasured parents get syn_parent; dF=0 get syn_seed
    # View 2 (MASKED_REF / #59-equivalent): ALL parents treated as unmeasured (p_ref_idx < 0 -> syn_parent); dF=0 get syn_seed
    class _EmptyRef:
        n = 0
        adduct_code: dict[str, int] = {}
        def key_index(self, keys: Sequence[str]) -> np.ndarray:
            return np.full(len(keys), -1, dtype=np.int64)

    empty_ref = _EmptyRef()

    # Attach features via production PS.attach_live_shift_features!
    # First: REAL view (per dataset to pass exact hide_codes)
    novs_real_by_mid = {str(it["molecule_id"]): [dict(g) for g in it["novB"]] for it in np_items}
    novs_mask_by_mid = {str(it["molecule_id"]): [dict(g) for g in it["novB"]] for it in np_items}

    stats_real: dict[str, Any] = {}
    for ds in sorted({str(it["dataset"]) for it in np_items}):
        sub_mids = {str(it["molecule_id"]) for it in np_items if str(it["dataset"]) == ds}
        mol_pos, hide_codes = hide_by_ds_mode[(ds, "noref")]
        sub_real = {m: novs_real_by_mid[m] for m in sub_mids}
        stats_real[ds] = PS.attach_live_shift_features(
            sub_real, q_specs, ref, parent_smiles,
            hide_mol_pos=mol_pos, hide_codes=hide_codes,
            top_k_sim=TOP_K_SIM, precomputed_sims=sims,
            enable_synthetic_parent_shift=True,
            top1_seed_by_mid=top1_seed_by_mid,
        )

    stats_mask = PS.attach_live_shift_features(
        novs_mask_by_mid, q_specs, empty_ref, parent_smiles,
        top_k_sim=TOP_K_SIM, precomputed_sims=sims,
        enable_synthetic_parent_shift=True,
        top1_seed_by_mid=top1_seed_by_mid,
    )
    _log(f"Attached features: real={stats_real}, masked={stats_mask}")

    # Assemble matrices and masks
    mask_df0_list = []
    mask_par_list = []
    mask_top6_list = []
    syn_vals_mask: dict[str, list[float]] = {c: [] for c in PS.SYNTHETIC_SHIFT_EXTRA_FEATURES}
    glacier_vals: list[float] = []
    sp_vals: list[float] = []

    for it in np_items:
        mid = str(it["molecule_id"])
        nr = novs_real_by_mid[mid]
        nm = novs_mask_by_mid[mid]
        it["X_v1"] = it["XB"]
        it["X_v1_shift"] = _extract_matrix(nr, it["XB"], PS.SHIFT_EXTRA_FEATURES)
        it["X_v1_shift_syn"] = _extract_matrix(nr, it["X_v1_shift"], PS.SYNTHETIC_SHIFT_EXTRA_FEATURES)
        it["X_v1_syn_masked"] = _extract_matrix(nm, it["XB"], PS.SYNTHETIC_SHIFT_EXTRA_FEATURES)

        sp = np.array([float(g.get("sp_plus_f", -1e9)) for g in nr], dtype=np.float64)
        top6 = set(np.argsort(-sp, kind="mergesort")[:TOP_K_SIM].tolist())
        for idx, (gr, gm) in enumerate(zip(nr, nm)):
            has_pk = bool(gr.get("best_parent_key") and str(gr.get("best_parent_key")) not in ("", "None"))
            mask_par_list.append(has_pk)
            mask_df0_list.append(not has_pk)
            mask_top6_list.append(idx in top6)
            for c in PS.SYNTHETIC_SHIFT_EXTRA_FEATURES:
                syn_vals_mask[c].append(float(gm.get(c, 0.0)))
            gv = gr.get("glacier_v2")
            glacier_vals.append(float(gv) if gv is not None else float("nan"))
            spv = gr.get("sp_plus_f")
            sp_vals.append(float(spv) if spv is not None else float("nan"))

    m_par = np.array(mask_par_list, dtype=bool)
    m_df0 = np.array(mask_df0_list, dtype=bool)
    m_top6 = np.array(mask_top6_list, dtype=bool)
    m_par6 = m_par & m_top6
    m_df06 = m_df0 & m_top6
    m_comb6 = (m_par | m_df0) & m_top6

    # Strict 5-fold nested OOF
    p_v1, y_all, d_v1 = _oof_probs(np_items, "X_v1", LIR.FEATURE_SCHEMA_V1)
    p_sh, _, d_sh = _oof_probs(np_items, "X_v1_shift", LIR.FEATURE_SCHEMA_V1_SHIFT)
    p_sh_syn, _, d_sh_syn = _oof_probs(np_items, "X_v1_shift_syn", "v1_shift_syn")
    p_syn_m, _, d_syn_m = _oof_probs(np_items, "X_v1_syn_masked", "v1_syn")

    p_ens_base = 0.5 * p_v1 + 0.5 * p_sh
    p_ens_sh_syn = 0.5 * p_v1 + 0.5 * p_sh_syn
    p_ens_syn_m = 0.5 * p_v1 + 0.5 * p_syn_m

    def _subset_metrics(name: str, mask: np.ndarray) -> dict[str, Any]:
        yy = y_all[mask]
        return {
            "n": int(mask.sum()),
            "hits": int(yy.sum()),
            "ap_v1": round(_safe_ap(yy, p_v1[mask]), 6),
            "ap_v1_shift": round(_safe_ap(yy, p_sh[mask]), 6),
            "ap_v1_shift_syn": round(_safe_ap(yy, p_sh_syn[mask]), 6),
            "ap_v1_syn_masked": round(_safe_ap(yy, p_syn_m[mask]), 6),
            "ap_ens50_base": round(_safe_ap(yy, p_ens_base[mask]), 6),
            "ap_ens50_sh_syn": round(_safe_ap(yy, p_ens_sh_syn[mask]), 6),
            "ap_ens50_syn_masked": round(_safe_ap(yy, p_ens_syn_m[mask]), 6),
            "delta_sh_syn_vs_sh": round(_safe_ap(yy, p_sh_syn[mask]) - _safe_ap(yy, p_sh[mask]), 6),
            "delta_ens50_sh_syn_vs_base": round(_safe_ap(yy, p_ens_sh_syn[mask]) - _safe_ap(yy, p_ens_base[mask]), 6),
            "delta_syn_masked_vs_v1": round(_safe_ap(yy, p_syn_m[mask]) - _safe_ap(yy, p_v1[mask]), 6),
            "delta_ens50_syn_masked_vs_v1": round(_safe_ap(yy, p_ens_syn_m[mask]) - _safe_ap(yy, p_v1[mask]), 6),
        }

    # Univariate feature diagnostics on top-6 subsets (filtering finite pairs for Pearson r)
    def _finite_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
        ok = np.isfinite(a) & np.isfinite(b)
        n_ok = int(ok.sum())
        if n_ok < 2:
            return 0.0, n_ok
        aa, bb = a[ok], b[ok]
        if float(np.std(aa)) <= 1e-12 or float(np.std(bb)) <= 1e-12:
            return 0.0, n_ok
        return float(np.corrcoef(aa, bb)[0, 1]), n_ok

    g_arr = np.array(glacier_vals, dtype=np.float64)
    sp_arr = np.array(sp_vals, dtype=np.float64)
    univar: dict[str, Any] = {}
    for c in PS.SYNTHETIC_SHIFT_EXTRA_FEATURES:
        v = np.array(syn_vals_mask[c], dtype=np.float64)
        sub_m = m_df06 if c == "syn_seed_diff_adv" else (m_par6 if c != "syn_composite" else m_comb6)
        vs = v[sub_m]
        ys = y_all[sub_m]
        gs = g_arr[sub_m]
        sps = sp_arr[sub_m]
        corr_g, n_g = _finite_corr(vs, gs)
        corr_sp, n_sp = _finite_corr(vs, sps)
        univar[c] = {
            "subset": "df0_top6" if c == "syn_seed_diff_adv" else ("par_top6" if c != "syn_composite" else "comb_top6"),
            "nonzero_frac": round(float(np.mean(np.abs(vs) > 1e-12)), 4),
            "mean_hit": round(float(np.mean(vs[ys == 1])), 5) if int(ys.sum()) else 0.0,
            "mean_decoy": round(float(np.mean(vs[ys == 0])), 5) if int((ys == 0).sum()) else 0.0,
            "auc": round(_safe_auc(ys, vs), 5),
            "ap": round(_safe_ap(ys, vs), 5),
            "corr_glacier_v2": round(corr_g, 4),
            "n_finite_glacier_v2": n_g,
            "corr_sp_plus_f": round(corr_sp, 4),
            "n_finite_sp_plus_f": n_sp,
        }

    subsets = {
        "all_np": _subset_metrics("all_np", np.ones(len(y_all), dtype=bool)),
        "top6_combined_p59sim_plus_df0": _subset_metrics("top6_combined", m_comb6),
        "top6_p59sim_unmeasured_parent": _subset_metrics("top6_p59sim", m_par6),
        "top6_df0_seed_isomers": _subset_metrics("top6_df0", m_df06),
        "all_df0_seed_isomers": _subset_metrics("all_df0", m_df0),
        "all_p59sim_unmeasured_parent": _subset_metrics("all_p59sim", m_par),
    }

    # Kill rule check: OOF AP gain on #59 + dF=0 pairs >= +0.015
    d_comb = subsets["top6_combined_p59sim_plus_df0"]["delta_syn_masked_vs_v1"]
    d_p59 = subsets["top6_p59sim_unmeasured_parent"]["delta_syn_masked_vs_v1"]
    d_df0 = subsets["top6_df0_seed_isomers"]["delta_sh_syn_vs_sh"]
    kill_pass = bool(max(d_comb, d_p59, d_df0) >= 0.015)

    report = {
        "experiment": "w14_t14_p59_seed_shift_kill_test",
        "folds_evaluated": list(FOLDS),
        "n_eval_mols": len(np_items),
        "top_k_sim": TOP_K_SIM,
        "sim_info": sim_info,
        "attach_stats_real": stats_real,
        "attach_stats_masked": stats_mask,
        "monotone_checks": {"v1": d_v1, "v1_shift": d_sh, "v1_shift_syn": d_sh_syn, "v1_syn_masked": d_syn_m},
        "subsets": subsets,
        "univariate": univar,
        "kill_rule_threshold": 0.015,
        "kill_test_pass": kill_pass,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = RES_DIR / "kill_test_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_p} in {report['elapsed_s']}s")
    print(json.dumps({"subsets": subsets, "univariate": univar, "kill_test_pass": kill_pass}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
