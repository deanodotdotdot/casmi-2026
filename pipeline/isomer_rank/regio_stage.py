"""Opt-in same-formula (`ΔF = 0`) spectrally-guided regioisomer augmentation v2 for `isomer_rank`.

Runs strictly AFTER the standard known-candidate scoring and initial ordering when `regio_gen=True`
(off by default; zero code paths touched when `regio_gen=False`):

  1. Seeds `pipeline.formula_to_isomer.regio_gen` from each molecule's Top-`regio_k_seeds` known
     candidates (strictly excluding all known index keys for the seed formula(s) plus the molecule's
     known candidate keys).
  2. Stage-1 contrastive pre-filter: scores generated pools with the active ranker checkpoint(s)
     using frozen known-candidate anchors (`zscore_mean` / `calibrated_mean` / `mean`, so known
     candidates' scores never shift), ranks by `rk_z + regio_prefilter_route_weight * log1p(n_routes)`,
     buffers top `regio_m_gen + 20`, runs LPT parallel `regio_gen.resolve_exact_keys` across all
     molecules to drop any exact-key / tautomer collisions, and retains up to `regio_m_gen` novel
     candidates per molecule.
  3. Live Stage-2 scoring on retained novel candidates using the exact active scorers (routed or
     legacy GLACIER, ICEBERG backfill/ensemble, FLARE v1/v2, known-anchored `frag_v2` / `loss`,
     known-anchored `substructure ana`).
  4. Version 2 Zero-Prior Pure-Spectral Gated Merge (enforces all Track 2 zero-harm rules):
     - Hard slot cap: `1 <= regio_kmax <= 2` generated candidates per molecule in top 25.
     - Protected places 1 and 2 (`regio_protect_top_m >= 2`) plus all library-promoted knowns
       (`promoted=True`), guaranteeing `H_top1 == 0.0000` and zero Rank-2 harm.
     - Zero database prior (`prior = 0.0`): NEVER inherits `top1_prior` and NEVER uses `NP_Score`.
     - Pure zero-prior spectral gating: admits up to `regio_kmax` generated candidates ONLY when
       `sp_gen = sp_plus_f + regio_route_weight * (log1p(n_routes) - log(2)) >= ref_sp + regio_gate_margin`,
       where `ref_sp` is computed from the known candidates' pure zero-prior spectral score
       (`rank1`, `rank2`, `max_top2`, or `max_top5`).
  5. Writes `ranked.parquet` (`ranked/v4` schema, `source="regio_gen"` for novel rows) and
     `molecules.parquet`.

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import REFERENCE_DIR, combiner, fusion, scorers

LOG2 = math.log(2.0)
REGIO_SOURCE = "regio_gen"
VERIFY_BUFFER_EXTRA = 20
MAX_TRACK2_KMAX = 2
MIN_TRACK2_PROTECT_TOP_M = 2
VALID_GATE_ANCHORS: tuple[str, ...] = ("rank1", "rank2", "max_top2", "max_top5")
VALID_INSERT_MODES: tuple[str, ...] = ("after_protected", "spectral_insert")


def validate_regio_options(
    opts: dict[str, Any],
    *,
    listnet_cfg: dict | None = None,
    meta_reranker_cfg: dict | None = None,
    aprior_obj: Any = None,
    aprior_weight: float | None = None,
    combiner_v2_cfg: dict | None = None,
) -> None:
    """Validate opt-in `regio_*` options upfront when `regio_gen=True` (enforcing Track 2 rules)."""
    if not bool(opts.get("regio_gen", False)):
        return
    if listnet_cfg is not None:
        raise ValueError("regio_gen cannot be combined with listnet_model")
    if meta_reranker_cfg is not None:
        raise ValueError("regio_gen cannot be combined with meta_reranker")
    if (
        opts.get("flare_scores") is not None
        or opts.get("flare_v2_scores") is not None
        or opts.get("iceberg_scores") is not None
    ):
        raise ValueError("regio_gen cannot be combined with precomputed score files (flare_scores/flare_v2_scores/iceberg_scores)")
    if aprior_obj is not None:
        eff_ap_w = (
            float(aprior_weight)
            if aprior_weight is not None
            else float((combiner_v2_cfg or {}).get("aprior_weight", 0.0))
        )
        if eff_ap_w > 0.0:
            raise ValueError(f"regio_gen cannot be combined with aprior_model when effective aprior_weight={eff_ap_w} > 0")
    # Explicitly forbid Prototype #1 dead-end prior inheritance / NP_Score double-counting
    if "regio_delta_prior" in opts and opts["regio_delta_prior"] is not None:
        raise ValueError("regio_delta_prior is forbidden in v2 (never inherit top1_prior on generated candidates)")
    if "regio_np_delta_weight" in opts and opts["regio_np_delta_weight"] not in (None, 0, 0.0):
        raise ValueError("regio_np_delta_weight is forbidden in v2 (never double-count NP_Score on generated candidates)")

    for k, lo, hi in (
        ("regio_k_seeds", 1, 100),
        ("regio_m_gen", 1, 500),
        ("regio_kmax", 1, MAX_TRACK2_KMAX),
        ("regio_protect_top_m", MIN_TRACK2_PROTECT_TOP_M, 25),
        ("regio_cap_per_mol", 1, 10000),
        ("regio_workers", 1, 256),
    ):
        v = opts[k]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < lo or int(v) > hi:
            raise ValueError(f"{k} {v!r}: integer in [{lo}, {hi}]")

    anchor = str(opts.get("regio_gate_anchor", "rank1"))
    if anchor not in VALID_GATE_ANCHORS:
        raise ValueError(f"regio_gate_anchor {anchor!r}: must be one of {VALID_GATE_ANCHORS}")

    ins_mode = str(opts.get("regio_insert_mode", "spectral_insert"))
    if ins_mode not in VALID_INSERT_MODES:
        raise ValueError(f"regio_insert_mode {ins_mode!r}: must be one of {VALID_INSERT_MODES}")

    for k, lo, hi in (
        ("regio_gate_margin", -1e3, 1e3),
        ("regio_route_weight", 0.0, 1e3),
        ("regio_prefilter_route_weight", 0.0, 1e3),
    ):
        v = opts[k]
        if isinstance(v, (bool, np.bool_)):
            raise ValueError(f"{k} {v!r}: finite float in [{lo}, {hi}]")
        fv = float(v)
        if not math.isfinite(fv) or fv < lo or fv > hi:
            raise ValueError(f"{k} {v!r}: finite float in [{lo}, {hi}]")


# --------------------------------------------------------------------------------------------- Helpers & known anchors


def _w_for_mol(w: Any, mi: int) -> float:
    if w is None:
        return 0.0
    if np.ndim(w) == 0:
        return float(w)
    return float(w[mi])


def _w_vec(w: Any, mol_arr: np.ndarray) -> np.ndarray:
    if w is None:
        return np.zeros(len(mol_arr), dtype=np.float64)
    if np.ndim(w) == 0:
        return np.full(len(mol_arr), float(w), dtype=np.float64)
    return np.asarray(w, dtype=np.float64)[mol_arr]


def compute_known_zscore_anchors(parts: list[np.ndarray], mol_arr: np.ndarray, n_mol: int) -> dict[str, np.ndarray]:
    """Compute frozen per-molecule `zscore_mean` anchor stats strictly from known candidates."""
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in parts], axis=0)
    base = np.mean(stacked, axis=0)
    fin = np.isfinite(base)
    mf = np.asarray(mol_arr, dtype=np.int64)[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid_m = cnt >= 2.0

    bf = base[fin]
    b_mean = np.bincount(mf, weights=bf, minlength=n_mol) / np.maximum(cnt, 1.0)
    b_diff = bf - b_mean[mf]
    b_var = np.bincount(mf, weights=b_diff * b_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    b_std = np.sqrt(np.maximum(b_var, 0.0))

    n_ck = stacked.shape[0]
    k_means = np.zeros((n_ck, n_mol), dtype=np.float64)
    k_stds = np.zeros((n_ck, n_mol), dtype=np.float64)
    has_vars = np.zeros((n_ck, n_mol), dtype=bool)
    z_sum = np.zeros(mf.shape[0], dtype=np.float64)
    n_active = np.zeros(n_mol, dtype=np.float64)
    for k in range(n_ck):
        pf = stacked[k, fin]
        km = np.bincount(mf, weights=pf, minlength=n_mol) / np.maximum(cnt, 1.0)
        kd = pf - km[mf]
        kv = np.bincount(mf, weights=kd * kd, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
        ks = np.sqrt(np.maximum(kv, 0.0))
        hv = valid_m & (ks > 1e-12)
        k_means[k] = km
        k_stds[k] = ks
        has_vars[k] = hv
        n_active += hv.astype(np.float64)
        z_k = np.where(hv[mf], kd / np.where(hv[mf], ks[mf], 1.0), 0.0)
        z_sum += z_k

    z_avg = z_sum / np.maximum(n_active[mf], 1.0)
    z_mean = np.bincount(mf, weights=z_avg, minlength=n_mol) / np.maximum(cnt, 1.0)
    z_diff = z_avg - z_mean[mf]
    z_var = np.bincount(mf, weights=z_diff * z_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    z_std = np.sqrt(np.maximum(z_var, 0.0))

    ok_m = valid_m & (b_std > 1e-12) & (z_std > 1e-12)
    scale = np.where(ok_m, b_std / np.where(ok_m, z_std, 1.0), 1.0)
    return {
        "b_mean": b_mean,
        "b_std": b_std,
        "k_means": k_means,
        "k_stds": k_stds,
        "has_vars": has_vars,
        "n_active": n_active,
        "z_mean": z_mean,
        "z_std": z_std,
        "ok_m": ok_m,
        "scale": scale,
    }


def apply_anchored_zscore(parts_gen: list[np.ndarray], mol_gen: np.ndarray, anc: dict[str, np.ndarray]) -> np.ndarray:
    """Apply frozen known-candidate `zscore_mean` transform to novel candidates (0.0 shift to knowns)."""
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in parts_gen], axis=0)
    base = np.mean(stacked, axis=0)
    m = np.asarray(mol_gen, dtype=np.int64)
    z_sum = np.zeros(len(m), dtype=np.float64)
    for k in range(stacked.shape[0]):
        hv = anc["has_vars"][k, m]
        ks = anc["k_stds"][k, m]
        km = anc["k_means"][k, m]
        z_k = np.where(hv, (stacked[k] - km) / np.where(hv, ks, 1.0), 0.0)
        z_sum += z_k
    z_avg = z_sum / np.maximum(anc["n_active"][m], 1.0)
    ok = anc["ok_m"][m] & np.isfinite(base)
    return np.where(ok, anc["b_mean"][m] + (z_avg - anc["z_mean"][m]) * anc["scale"][m], base)


def build_combiner_v2_anchors(
    *,
    combiner_v2_cfg: dict[str, Any],
    mol: np.ndarray,
    short: np.ndarray,
    n_mol: int,
    spec: dict[str, Any],
    s: dict[str, Any],
    scores: dict[str, np.ndarray],
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
) -> dict[str, Any]:
    """Compute frozen per-molecule `combiner_v2` linear anchors strictly from known shortlist rows."""
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2

    clean = scv2.validate_config(combiner_v2_cfg)
    channels = clean["channels"]
    scales = clean["channel_scales"]
    corr = np.asarray(clean["channel_corr"], dtype=np.float64)
    k = len(channels)
    s_mol = np.asarray(mol[short], dtype=np.int64)

    z_sl = np.zeros(len(short), dtype=np.float64)
    sp_sl = np.nan_to_num(s["spectral"][short], nan=0.0) if s["spectral"] is not None else z_sl
    sim_sl = np.nan_to_num(s["simulated"][short], nan=0.0) if s["simulated"] is not None else z_sl
    frag_sl = np.nan_to_num(s["fragment"][short], nan=0.0) if s["fragment"] is not None else z_sl
    ana_sl = np.nan_to_num(s["analogue"][short], nan=0.0) if s["analogue"] is not None else z_sl
    frag_loss_ana_short = frag_sl + ana_sl
    has_fla_ch = "frag_loss_ana" in channels
    base_anchor = sp_sl + sim_sl + (frag_loss_ana_short if has_fla_ch else 0.0)

    rk_sl = (raw_ranker_cos_before_flare if raw_ranker_cos_before_flare is not None else scores["cosine"])[short]
    gl_raw_sl = (
        raw_glacier_before_iceberg[short]
        if raw_glacier_before_iceberg is not None
        else (scores["glacier"][short] if "glacier" in scores else np.full(len(short), np.nan, dtype=np.float64))
    )
    gl_bf_sl = (
        scv2.prepare_glacier_with_backfill(
            gl_raw_sl,
            raw_ice_short,
            backfill=clean["iceberg_backfill_into_glacier"],
            backfill_scale=clean["iceberg_backfill_scale"],
        )
        if raw_ice_short is not None
        else np.asarray(gl_raw_sl, dtype=np.float64)
    )

    ch_raw: dict[str, np.ndarray] = {
        "ranker": np.asarray(rk_sl, dtype=np.float64),
        "glacier": gl_bf_sl,
        "frag_loss_ana": frag_loss_ana_short,
    }
    if raw_fl_v1_short is not None:
        ch_raw["flare_v1"] = np.asarray(raw_fl_v1_short, dtype=np.float64)
    if raw_fl_v2_short is not None:
        ch_raw["flare_v2"] = np.asarray(raw_fl_v2_short, dtype=np.float64)
    if raw_ice_short is not None:
        ch_raw["iceberg"] = np.asarray(raw_ice_short, dtype=np.float64)

    z_mat = np.zeros((len(short), k), dtype=np.float64)
    mol_has_mat = np.zeros((n_mol, k), dtype=bool)
    min_by_mol = np.zeros((n_mol, k), dtype=np.float64)
    for ci, ch in enumerate(channels):
        arr = ch_raw.get(ch, np.full(len(short), np.nan, dtype=np.float64))
        filled, mol_has = scv2.fill_channel_within_mol_min(arr, s_mol, n_mol)
        z_mat[:, ci] = filled / float(scales[ch])
        mol_has_mat[:, ci] = mol_has
        fin = np.isfinite(arr)
        min_v = np.full(n_mol, np.inf, dtype=np.float64)
        if fin.any():
            np.minimum.at(min_v, s_mol[fin], arr[fin])
        min_by_mol[:, ci] = np.where(mol_has, min_v, 0.0)

    regimes = scv2.molecule_regimes_from_spectra(spec, n_mol)
    w_by_mol = np.zeros((n_mol, k), dtype=np.float64)
    renorm_by_mol = np.ones(n_mol, dtype=np.float64)
    for mi, r in enumerate(regimes):
        rw = clean["regime_weights"][r]
        for ci, ch in enumerate(channels):
            w_by_mol[mi, ci] = float(rw[ch])
        renorm_by_mol[mi] = float(clean["regime_renorm"][r])

    active = mol_has_mat & (w_by_mol > 0.0)
    w_act = np.where(active, w_by_mol, 0.0)
    mol_scored = w_act.sum(axis=1) > 0.0
    missing_any = (w_by_mol > 0.0) & (~mol_has_mat)
    mol_missing_ch = mol_scored & missing_any.any(axis=1)
    eff_renorm = renorm_by_mol.copy()
    for mi in np.flatnonzero(mol_missing_ch):
        wf, wa = w_by_mol[mi], w_act[mi]
        v_full = float(wf @ corr @ wf)
        v_act = float(wa @ corr @ wa)
        if v_full > 1e-12 and v_act > 1e-12:
            eff_renorm[mi] = renorm_by_mol[mi] * min(max(math.sqrt(v_full / v_act), 0.5), 3.0)
    eff_w = w_act * eff_renorm[:, None]

    raw_new = np.einsum("ij,ij->i", z_mat, eff_w[s_mol], optimize=True)
    cnt = np.bincount(s_mol, minlength=n_mol)
    denom = np.maximum(cnt, 1).astype(np.float64)
    mean_base = np.bincount(s_mol, weights=np.nan_to_num(base_anchor, nan=0.0), minlength=n_mol) / denom
    mean_raw = np.bincount(s_mol, weights=raw_new, minlength=n_mol) / denom
    shift = mean_base - mean_raw if clean["preserve_shortlist_mean"] else np.zeros(n_mol, dtype=np.float64)

    return {
        "channels": list(channels),
        "scales": np.array([float(scales[ch]) for ch in channels], dtype=np.float64),
        "eff_w": eff_w,
        "mol_has": mol_has_mat,
        "min_by_mol": min_by_mol,
        "shift": shift,
        "has_fla_ch": has_fla_ch,
        "ice_bf": bool(clean["iceberg_backfill_into_glacier"]),
        "ice_scale": float(clean["iceberg_backfill_scale"]),
    }


def score_novel_combiner_v2(
    *,
    gen_mol: np.ndarray,
    rk_z: np.ndarray,
    gl_raw: np.ndarray,
    fl1: np.ndarray,
    fl2: np.ndarray,
    ice: np.ndarray,
    frag_loss_ana: np.ndarray,
    anc: dict[str, Any],
) -> np.ndarray:
    """Compute known-anchored `combiner_v2` spectral score for novel candidates."""
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2

    n = len(gen_mol)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    gl_bf = scv2.prepare_glacier_with_backfill(gl_raw, ice, backfill=anc["ice_bf"], backfill_scale=anc["ice_scale"])
    ch_vals = {
        "ranker": np.asarray(rk_z, dtype=np.float64),
        "glacier": gl_bf,
        "flare_v1": np.asarray(fl1, dtype=np.float64),
        "flare_v2": np.asarray(fl2, dtype=np.float64),
        "iceberg": np.asarray(ice, dtype=np.float64),
        "frag_loss_ana": np.asarray(frag_loss_ana, dtype=np.float64),
    }
    k = len(anc["channels"])
    z_mat = np.zeros((n, k), dtype=np.float64)
    m = np.asarray(gen_mol, dtype=np.int64)
    for ci, ch in enumerate(anc["channels"]):
        v = ch_vals[ch]
        has_m = anc["mol_has"][m, ci]
        v_fill = np.where(np.isfinite(v), v, anc["min_by_mol"][m, ci])
        z_mat[:, ci] = np.where(has_m, v_fill / anc["scales"][ci], 0.0)
    return np.einsum("ij,ij->i", z_mat, anc["eff_w"][m], optimize=True) + anc["shift"][m]


def blend_novel_flare_with_shortlist_anchors(
    *,
    gen_mol: np.ndarray,
    gen_rk: np.ndarray,
    gen_fl1: np.ndarray,
    gen_fl2: np.ndarray,
    use_fl1: bool,
    use_fl2: bool,
    mol: np.ndarray,
    short: np.ndarray | None,
    n_mol: int,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    without_cosine: np.ndarray | None,
    flare_weight: float,
    flare_scale: float,
    flare_renorm: float,
    flare_v2_weight: float,
    flare_v2_scale: float,
    preserve_shortlist_mean: bool = True,
) -> np.ndarray:
    """Non-`combiner_v2` FLARE blending for novel candidates with exact frozen known-shortlist
    `preserve_shortlist_mean` shift and per-molecule minimum FLARE fallback (exact parity with
    `flare_scorer.blend_shortlist_cosines`)."""
    from pipeline.flare import scorer as flare_scorer

    eff_rk = np.asarray(gen_rk, dtype=np.float64).copy()
    if len(eff_rk) == 0 or not (use_fl1 or use_fl2):
        return eff_rk

    if use_fl1 and use_fl2:
        raw_fl_gen = flare_scorer.blend_two_flare_scores(
            gen_fl1, gen_fl2, weight_v2=float(flare_v2_weight), scale_v2=float(flare_v2_scale),
        )
    else:
        raw_fl_gen = np.asarray(gen_fl1 if use_fl1 else gen_fl2, dtype=np.float64)

    w_fl, sc_fl, rn_fl = float(flare_weight), float(flare_scale), float(flare_renorm)
    if (
        short is not None
        and len(short) > 0
        and raw_ranker_cos_before_flare is not None
        and (raw_fl_v1_short is not None or raw_fl_v2_short is not None)
    ):
        if raw_fl_v1_short is not None and raw_fl_v2_short is not None:
            raw_fl_known = flare_scorer.blend_two_flare_scores(
                raw_fl_v1_short, raw_fl_v2_short,
                weight_v2=float(flare_v2_weight), scale_v2=float(flare_v2_scale),
            )
        else:
            raw_fl_known = np.asarray(raw_fl_v1_short if raw_fl_v1_short is not None else raw_fl_v2_short, dtype=np.float64)

        mol_arr = np.asarray(mol, dtype=np.int64)
        short_arr = np.asarray(short, dtype=np.int64)
        s_mol = mol_arr[short_arr]
        s_base = np.asarray(raw_ranker_cos_before_flare, dtype=np.float64)[short_arr]
        finite_f = np.isfinite(raw_fl_known)
        mol_has_sl = np.bincount(s_mol, minlength=n_mol) > 0
        mol_ok = np.ones(n_mol, dtype=bool) if without_cosine is None else (~np.asarray(without_cosine, dtype=bool))
        mol_base_ok = np.bincount(s_mol[np.isfinite(s_base)], minlength=n_mol) == np.bincount(s_mol, minlength=n_mol)
        cnt_f = np.bincount(s_mol[finite_f], minlength=n_mol)
        mol_scored = mol_has_sl & mol_ok & mol_base_ok & (cnt_f > 0)

        min_f = np.full(n_mol, np.inf, dtype=np.float64)
        if finite_f.any():
            np.minimum.at(min_f, s_mol[finite_f], raw_fl_known[finite_f])

        shift = np.zeros(n_mol, dtype=np.float64)
        apply_k = mol_scored[s_mol]
        if apply_k.any() and preserve_shortlist_mean:
            flare_filled_k = raw_fl_known.copy()
            fill_k = apply_k & (~finite_f)
            if fill_k.any():
                flare_filled_k[fill_k] = min_f[s_mol[fill_k]]
            am_mol = s_mol[apply_k]
            am_base = s_base[apply_k]
            am_fl = flare_filled_k[apply_k]
            raw_blend_k = rn_fl * ((1.0 - w_fl) * am_base + w_fl * sc_fl * am_fl)
            cnt = np.bincount(am_mol, minlength=n_mol)
            denom = np.maximum(cnt, 1).astype(np.float64)
            mean_base = np.bincount(am_mol, weights=am_base, minlength=n_mol) / denom
            mean_raw = np.bincount(am_mol, weights=raw_blend_k, minlength=n_mol) / denom
            shift = mean_base - mean_raw

        g_mol = np.asarray(gen_mol, dtype=np.int64)
        g_apply = mol_scored[g_mol] & np.isfinite(eff_rk)
        if g_apply.any():
            g_fl = raw_fl_gen.copy()
            g_fill = g_apply & (~np.isfinite(g_fl))
            if g_fill.any():
                g_fl[g_fill] = min_f[g_mol[g_fill]]
            eff_rk[g_apply] = (
                rn_fl * ((1.0 - w_fl) * eff_rk[g_apply] + w_fl * sc_fl * g_fl[g_apply])
                + shift[g_mol[g_apply]]
            )
        return eff_rk

    ok_fl = np.isfinite(raw_fl_gen) & np.isfinite(eff_rk)
    return np.where(ok_fl, rn_fl * ((1.0 - w_fl) * eff_rk + w_fl * sc_fl * raw_fl_gen), eff_rk)


# --------------------------------------------------------------------------------------------- Pure merge policy


def _known_pure_spectral(row: dict[str, Any]) -> float:
    """Extract a known candidate's pure zero-prior spectral + formula score (`score - prior`)."""
    if "sp_plus_f" in row and row["sp_plus_f"] is not None:
        v = float(row["sp_plus_f"])
        if math.isfinite(v):
            return v
    return float(row["score"]) - float(row["prior"])


def merge_molecule_candidates(
    known_rows: list[dict[str, Any]],
    novel_rows: list[dict[str, Any]],
    *,
    kmax: int = 2,
    protect_top_m: int = 2,
    gate_anchor: str = "rank1",
    gate_margin: float = 0.0,
    insert_mode: str = "spectral_insert",
    route_weight: float = 0.0,
    keep: int = 25,
) -> list[dict[str, Any]]:
    """Version 2 Zero-Prior Pure-Spectral Gated Merge for one molecule.

    Hard Track 2 invariants (enforced unconditionally):
      - `1 <= kmax <= 2`: at most `kmax` (<= 2) generated candidates can be admitted per molecule.
      - `protect_top_m >= 2`: the first `min(protect_top_m, len(known_rows))` known candidates stay
        strictly in places `1..M` (guaranteeing `H_top1 == 0.0000` and zero Rank-2 harm).
      - All remaining library-promoted known candidates (`promoted=True`) stay strictly ahead of all
        unpromoted known and novel candidates in their original order.
      - Zero database prior (`prior = 0.0`): generated candidates NEVER inherit `top1_prior` and
        NEVER use `NP_Score`.
      - Pure zero-prior spectral gating (zero route boost vs knowns!):
        A novel candidate is eligible iff its raw pure spectral score `sp_plus_f >= ref_sp + gate_margin`,
        where `ref_sp` is computed strictly from the known candidates' pure zero-prior spectral score
        (`rank1`, `rank2`, `max_top2`, or `max_top5`). `route_weight * (log1p(n_routes) - log(2))` is
        used STRICTLY to rank eligible generated candidates among themselves when selecting top `kmax`,
        never for admission or insertion against known candidates.
      - Placement of up to `kmax` eligible generated candidates after `head + k_prom`:
        * `"after_protected"`: placed right after `head + k_prom` (places >= 3), followed by
          remaining unpromoted known candidates in original order.
        * `"spectral_insert"`: merged into remaining unpromoted known candidates so an admitted
          generated candidate is inserted ahead of an unpromoted known candidate `k` ONLY when
          raw `sp_plus_f > k_sp` (strictly greater pure zero-prior spectral score; known wins ties),
          protecting low-prior PubChem-only true answers that have high pure spectral scores.
      - Emits at most `keep` rows with zero duplicate `key` or `smiles` and zero collision with any
        known candidate.
    """
    if isinstance(kmax, (bool, np.bool_)) or int(kmax) < 1 or int(kmax) > MAX_TRACK2_KMAX:
        raise ValueError(f"kmax must be an integer in [1, {MAX_TRACK2_KMAX}], got {kmax!r}")
    if isinstance(protect_top_m, (bool, np.bool_)) or int(protect_top_m) < MIN_TRACK2_PROTECT_TOP_M:
        raise ValueError(f"protect_top_m must be an integer >= {MIN_TRACK2_PROTECT_TOP_M}, got {protect_top_m!r}")
    if gate_anchor not in VALID_GATE_ANCHORS:
        raise ValueError(f"gate_anchor must be one of {VALID_GATE_ANCHORS}, got {gate_anchor!r}")
    if insert_mode not in VALID_INSERT_MODES:
        raise ValueError(f"insert_mode must be one of {VALID_INSERT_MODES}, got {insert_mode!r}")
    if not math.isfinite(float(gate_margin)):
        raise ValueError(f"gate_margin must be finite, got {gate_margin!r}")
    if not math.isfinite(float(route_weight)) or float(route_weight) < 0.0:
        raise ValueError(f"route_weight must be a finite float >= 0.0, got {route_weight!r}")

    if not known_rows:
        return []
    if not novel_rows:
        return list(known_rows[:keep])

    kmax_i = int(kmax)
    m_prot = min(int(protect_top_m), len(known_rows))
    known_sp = [_known_pure_spectral(r) for r in known_rows]
    if gate_anchor == "rank1":
        ref_sp = known_sp[0]
    elif gate_anchor == "rank2":
        ref_sp = known_sp[1] if len(known_sp) >= 2 else known_sp[0]
    elif gate_anchor == "max_top2":
        ref_sp = max(known_sp[:2])
    else:  # "max_top5"
        ref_sp = max(known_sp[:5])

    if not math.isfinite(ref_sp):
        return list(known_rows[:keep])

    threshold = ref_sp + float(gate_margin)
    known_keys = {str(r["key"]) for r in known_rows}
    known_smis = {str(r["smiles"]) for r in known_rows}

    # Filter strictly by raw pure zero-prior spectral score `sp_plus_f >= threshold` (zero route boost vs knowns!).
    # Use `route_weight * (log1p(n_routes) - log(2))` STRICTLY to rank eligible generated candidates among themselves.
    eligible: list[tuple[float, float, int, dict[str, Any]]] = []
    seen_g_k: set[str] = set()
    seen_g_s: set[str] = set()
    for idx_g, g in enumerate(novel_rows):
        ck = str(g["key"])
        sm = str(g["smiles"])
        if ck in known_keys or sm in known_smis or ck in seen_g_k or sm in seen_g_s:
            continue
        sp_raw = float(g["sp_plus_f"])
        if not math.isfinite(sp_raw) or sp_raw < threshold:
            continue
        rt_term = float(route_weight) * (math.log1p(int(g.get("n_routes", 1))) - LOG2) if float(route_weight) > 0.0 else 0.0
        rank_key = sp_raw + rt_term
        if not math.isfinite(rank_key):
            continue
        seen_g_k.add(ck)
        seen_g_s.add(sm)
        rec = dict(g)
        rec["prior"] = 0.0
        rec["score"] = sp_raw  # strictly raw pure spectral score (never inflated by route_weight)
        rec["promoted"] = False
        rec["source"] = REGIO_SOURCE
        eligible.append((rank_key, sp_raw, int(g.get("s1_rank", idx_g + 1)), rec))

    if not eligible:
        return list(known_rows[:keep])

    eligible.sort(key=lambda x: (-x[0], -x[1], x[2]))
    admitted = [item[3] for item in eligible[:kmax_i]]

    head = list(known_rows[:m_prot])
    rem_k = known_rows[m_prot:]
    k_prom = [r for r in rem_k if bool(r["promoted"])]
    rem_unp = [(r, _known_pure_spectral(r)) for r in rem_k if not bool(r["promoted"])]

    if insert_mode == "after_protected":
        tail = admitted + [r for r, _ in rem_unp]
    else:
        # spectral_insert: insert admitted generated candidate ahead of unpromoted known `k`
        # ONLY when `g_sp > k_sp` (strictly greater pure zero-prior spectral score; known wins ties).
        tail = []
        gi = 0
        ki = 0
        n_g = len(admitted)
        n_k = len(rem_unp)
        while gi < n_g and ki < n_k:
            if float(admitted[gi]["score"]) > rem_unp[ki][1]:
                tail.append(admitted[gi])
                gi += 1
            else:
                tail.append(rem_unp[ki][0])
                ki += 1
        while ki < n_k:
            tail.append(rem_unp[ki][0])
            ki += 1
        while gi < n_g:
            tail.append(admitted[gi])
            gi += 1

    combined = head + k_prom + tail

    # Final defensive deduplication on both competition key and SMILES
    out: list[dict[str, Any]] = []
    seen_k: set[str] = set()
    seen_s: set[str] = set()
    for r in combined:
        ck = str(r["key"])
        sm = str(r["smiles"])
        if ck in seen_k or sm in seen_s:
            continue
        seen_k.add(ck)
        seen_s.add(sm)
        out.append(r)
        if len(out) >= int(keep):
            break
    return out


# --------------------------------------------------------------------------------------------- Stage-1 & Stage-2 scorers


def _score_novel_ranker(
    *,
    cfg: combiner.Configuration,
    spectra: Path,
    molecules: list[str],
    gen_mol: np.ndarray,
    gen_smis: list[str],
    ranker,
    per_ckpt_cos: dict | None,
    known_mol: np.ndarray,
    known_cos: np.ndarray | None,
    threads: int | None,
    processes: int | None,
    log,
) -> np.ndarray:
    """Score novel regioisomers with the exact active contrastive ranker(s), anchored to known stats."""
    n_gen = len(gen_smis)
    if n_gen == 0 or "cosine" not in cfg.scorers or cfg.ranker is None:
        return np.zeros(n_gen, dtype=np.float64)

    from pipeline.isomer_rank import contrastive
    from pipeline.isomer_rank.stage import read_spectra

    setting = cfg.ranker
    table = setting.get("adduct_weights_table")
    if table is None and setting.get("adduct_weights") is not None:
        table = contrastive.resolve_adduct_weights(setting["adduct_weights"])
    pooling = scorers.check_pooling(setting.get("pooling") or scorers.POOLING_BEFORE)
    eff_lse_tau = setting.get("lse_tau")
    eff_default_aw = setting.get("unknown_adduct_weight")

    # Deduplicate unique SMILES across the batch for one-pass Morgan fingerprinting
    uniq_smis = sorted(set(gen_smis))
    s_to_ki = {s: i for i, s in enumerate(uniq_smis)}
    ki_arr = np.array([s_to_ki[s] for s in gen_smis], dtype=np.int64)
    r_spec = read_spectra(spectra, molecules, ranker_columns=True)

    if setting.get("ranker_files"):
        folder = scorers.checkpoint_folder(ranker)
        files, shas = list(setting["ranker_files"]), list(setting["ranker_sha256s"])
        combine_mode = scorers.check_ranker_combine(setting.get("ranker_combine", "mean"))
        rankers = [contrastive.Ranker(folder / name, threads=threads, expected_sha256=sha, log=log) for name, sha in zip(files, shas)]
        res = contrastive.cosines_of_several(
            rankers, gen_mol, ki_arr, lambda codes: [uniq_smis[int(c)] for c in codes],
            r_spec, len(molecules), table, processes=processes, log=log, pooling=pooling,
            lse_tau=eff_lse_tau, default_adduct_weight=eff_default_aw,
        )
        parts_gen = [np.asarray(x["cosine"], dtype=np.float64) for x in res]
        cal_metas = [r.info().get("calibration") or {} for r in rankers]
        if any(getattr(r, "_is_cuda", False) for r in rankers):
            import torch
            del rankers
            torch.cuda.empty_cache()

        if combine_mode == "zscore_mean":
            known_parts = (per_ckpt_cos or {}).get("__ordered__")
            if known_parts is not None and len(known_parts) == len(parts_gen):
                anc = compute_known_zscore_anchors(known_parts, known_mol, len(molecules))
                cos_gen = apply_anchored_zscore(parts_gen, gen_mol, anc)
            else:
                cos_gen = scorers.combine_checkpoint_cosines(parts_gen, gen_mol, mode="zscore_mean")
        elif combine_mode == "calibrated_mean":
            explicit_scales = setting.get("ranker_scales")
            if explicit_scales is not None:
                scales = [float(x) for x in explicit_scales]
            else:
                stds = [float(c.get("within_mol_std") or c.get("cosine_std")) for c in cal_metas]
                ref_std = float(np.median(stds))
                scales = [ref_std / st for st in stds]
            cos_gen = np.mean(np.stack([p * sc for p, sc in zip(parts_gen, scales)]), axis=0)
        else:
            cos_gen = np.mean(np.stack(parts_gen, axis=0), axis=0)
    else:
        r = ranker if isinstance(ranker, contrastive.Ranker) else contrastive.Ranker(
            ranker, threads=threads, expected_sha256=setting.get("ranker_sha256"), log=log,
        )
        res = contrastive.cosines(
            r, gen_mol, ki_arr, lambda codes: [uniq_smis[int(c)] for c in codes],
            r_spec, len(molecules), table, processes=processes, log=log, pooling=pooling,
            lse_tau=eff_lse_tau, default_adduct_weight=eff_default_aw,
        )
        cos_gen = np.asarray(res["cosine"], dtype=np.float64)
        if getattr(r, "_is_cuda", False):
            import torch
            if not isinstance(ranker, contrastive.Ranker):
                del r
            torch.cuda.empty_cache()

    # Fill any rare NaN cosine using frozen known per-molecule minimum (never shifts knowns!)
    if np.isnan(cos_gen).any() and known_cos is not None:
        fin_k = np.isfinite(known_cos)
        k_low = np.full(len(molecules), np.inf, dtype=np.float64)
        if fin_k.any():
            np.minimum.at(k_low, known_mol[fin_k], known_cos[fin_k])
        k_low = np.where(np.isfinite(k_low), k_low, 0.0)
        cos_gen = np.where(np.isfinite(cos_gen), cos_gen, k_low[gen_mol])
    return cos_gen


def _expand_glacier_dirs(base_dirs: list[Path], *, inst: str, ev: float, adduct: str | None = None) -> list[Path]:
    etag = f"e{int(round(ev))}"
    atag = scorers._adduct_tag(adduct) if adduct is not None else None
    out: list[Path] = []
    for d in base_dirs:
        if atag is not None:
            cands = (
                d / atag / inst / etag, d / inst / atag / etag, d / atag / etag,
                d / inst / etag, d / etag, d / inst, d,
            )
        else:
            cands = (d / etag, d / inst / etag, d / inst, d)
        for sub in cands:
            if sub.is_dir():
                out.append(sub)
    return list(dict.fromkeys(out))


def _score_novel_glacier(
    *,
    cfg: combiner.Configuration,
    opts: dict[str, Any],
    gv: dict[str, Any],
    use_routed_glacier: bool,
    use_iceberg: bool,
    spectra: Path,
    molecules: list[str],
    gen_mol: np.ndarray,
    gen_smis: list[str],
    gen_keys: list[str],
    simulations,
    glacier,
    simulation_cache,
    processes: int | None,
    log,
) -> np.ndarray:
    """Score retained novel regioisomers with the exact active GLACIER route (GPU-accelerated if CUDA available)."""
    n_gen = len(gen_smis)
    out = np.full(n_gen, np.nan, dtype=np.float64)
    if n_gen == 0 or "glacier" not in cfg.scorers or cfg.glacier is None:
        return out
    if use_iceberg and opts["iceberg_mode"] == "replace":
        return out

    from pipeline.formula_rank.stage import sha256 as _sha256
    from pipeline.glacier import timstof as _timstof
    from pipeline.isomer_rank import simulated

    procs = scorers.cpus(processes)
    workers = max(1, int(procs) // simulated.THREADS)
    bs_kw = {} if opts["glacier_batch_size"] is None else {"batch_size": int(opts["glacier_batch_size"])}
    keys_all = dict(zip(gen_smis, gen_keys))
    stores = simulated.default_stores() if simulations is None else list(simulations)
    cache = simulated.default_cache() if simulation_cache is None else (None if simulation_cache is False else Path(simulation_cache))

    if not use_routed_glacier:
        sp_map, _ = simulated.query_spectra(spectra, molecules)
        has = np.zeros(len(molecules), dtype=bool)
        has[list(sp_map)] = True
        sel = np.flatnonzero(has[gen_mol])
        if len(sel) == 0:
            return out
        sm_sel = np.array([gen_smis[i] for i in sel.tolist()], dtype=object)
        need = sorted(set(sm_sel.tolist()))
        gcfg = cfg.glacier
        ad, ev, inst, gsha = gcfg["adduct"], float(gcfg["energy_ev"]), gcfg["instrument"], gcfg["glacier_sha256"]
        read_dirs = ([Path(cache)] if cache is not None else []) + [Path(d) for d in stores]
        held = simulated.store_lookup(read_dirs, set(need), glacier_sha256=gsha, log=log, adduct=ad, energy=ev, instrument=inst)
        missing = [x for x in need if x not in held]
        made = {}
        if missing:
            ckpt = glacier
            if ckpt is None:
                from pipeline.glacier import CHECKPOINT as ckpt
            wc = simulated.usable_cache(cache, log) if cache is not None else None
            km = {x: keys_all[x] for x in missing if x in keys_all} if wc is not None else None
            made, _ = simulated.simulate_missing(
                missing, ckpt, gsha, processes=workers, threads=simulated.THREADS, log=log,
                cache=wc, keys=km, of=len(need), adduct=ad, energy=ev, instrument=inst, **bs_kw,
            )
        out[sel] = simulated.cosines(gen_mol[sel], sm_sel, sp_map, {**held, **made}, processes=max(1, int(procs)))
        return out

    # Routed GLACIER (Wave D / S4 timsTOF v2 pos+neg + energy-matched hybrid)
    use_native_neg = bool(gv["use_native_neg"])
    pos_mode = opts["glacier_pos_mode"]
    neg_mode = opts["glacier_neg_mode"]
    use_pos_adducts = (pos_mode == "adduct_energy")
    pos_ckpt = Path(opts["glacier_pos_checkpoint"]).resolve() if opts["glacier_pos_checkpoint"] is not None else None
    neg_ckpt = Path(opts["glacier_neg_checkpoint"]).resolve() if opts["glacier_neg_checkpoint"] is not None else None
    pos_caps = _timstof.checkpoint_capabilities(pos_ckpt) if (use_pos_adducts and pos_ckpt is not None) else None
    neg_caps = _timstof.checkpoint_capabilities(neg_ckpt) if (use_native_neg and neg_ckpt is not None) else None
    eff_pos_adducts = (
        tuple(pos_caps["supported_adducts"])
        if (pos_caps is not None and pos_caps["supported_adducts"])
        else (_timstof.POS_V3_SUPPORTED_ADDUCTS if (pos_caps is not None and pos_caps["pos_adduct_channels"]) else None)
    )
    eff_pos_preserve = bool(pos_caps is not None and pos_caps["pos_adduct_channels"])
    eff_neg_preserve = bool(neg_caps is not None and neg_caps["adduct_ion_channels"])

    sp_map, _ = simulated.query_spectra_routed(
        spectra, molecules,
        null_policy=opts["glacier_null_energy"], merge_mode=opts["glacier_merge_mode"],
        energy_match=bool(opts["glacier_energy_match"]),
        neg_mode=neg_mode if use_native_neg else None,
        neg_instrument=opts["glacier_neg_instrument"],
        pos_mode=pos_mode,
        neg_null_policy=gv["eff_neg_null_energy"] if (use_native_neg and neg_mode == "adduct_energy") else None,
        pos_adducts=eff_pos_adducts,
        neg_preserve_adduct_ions=eff_neg_preserve,
        pos_preserve_adduct_ions=eff_pos_preserve,
        ion_loss_mode=opts["glacier_ion_loss_mode"],
    )
    has = np.zeros(len(molecules), dtype=bool)
    has[list(sp_map)] = True
    sel = np.flatnonzero(has[gen_mol])
    if len(sel) == 0:
        return out
    sel_mol = gen_mol[sel]
    sel_sm = np.array([gen_smis[i] for i in sel.tolist()], dtype=object)

    neg_need_set: set[str] = set()
    neg_need_by_key: dict[tuple[str, float, str], set[str]] = {}
    pos_need_by_e: dict[float, set[str]] = {}
    pos_need_by_key: dict[tuple[str, float], set[str]] = {}
    for m_code, s_val in zip(sel_mol.tolist(), sel_sm.tolist()):
        for entry in sp_map[m_code]:
            fam, plan = entry[4], entry[5]
            if fam == "N":
                if use_native_neg:
                    neg_ad, neg_inst_val = entry[6], entry[7]
                    for ev, _ in plan:
                        neg_need_by_key.setdefault((neg_ad, float(ev), neg_inst_val), set()).add(s_val)
                else:
                    neg_need_set.add(s_val)
            else:
                if use_pos_adducts:
                    pos_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M+H]+"
                    for ev, _ in plan:
                        pos_need_by_key.setdefault((pos_ad, float(ev)), set()).add(s_val)
                else:
                    for ev, _ in plan:
                        pos_need_by_e.setdefault(float(ev), set()).add(s_val)

    gcfg = cfg.glacier
    base_ad, base_ev, base_inst, base_sha = gcfg["adduct"], float(gcfg["energy_ev"]), gcfg["instrument"], gcfg["glacier_sha256"]
    base_stores = [Path(d) for d in stores]
    base_read = ([Path(cache)] if cache is not None else []) + [d for d in base_stores if cache is None or d.resolve() != Path(cache).resolve()]

    # Negative route
    neg_sims: dict = {}
    neg_sims_by_key: dict[tuple[str, float, str], dict] | None = {} if use_native_neg else None
    if use_native_neg and neg_need_by_key:
        neg_sha = _sha256(neg_ckpt) if neg_ckpt is not None else None
        neg_store_dirs = [Path(d) for d in (opts["glacier_neg_simulations"] or ())]
        neg_cache_root = Path(opts["glacier_neg_cache"]) if opts["glacier_neg_cache"] is not None else None
        neg_held: dict[tuple[str, float, str], dict] = {}
        neg_miss: dict[tuple[str, float, str], list[str]] = {}
        neg_caches: dict[tuple[str, float, str], Path | None] = {}
        for k, ws in sorted(neg_need_by_key.items()):
            ad_k, ev_k, inst_k = k
            kc = (neg_cache_root / scorers._adduct_tag(ad_k) / inst_k / f"e{int(round(ev_k))}") if neg_cache_root is not None else None
            rdirs = _expand_glacier_dirs(([kc] if kc is not None else []) + neg_store_dirs, inst=inst_k, ev=ev_k, adduct=ad_k)
            held = simulated.store_lookup(rdirs, ws, glacier_sha256=neg_sha, log=log, adduct=ad_k, energy=ev_k, instrument=inst_k) if rdirs else {}
            neg_held[k] = held
            neg_miss[k] = sorted(ws - set(held))
            neg_caches[k] = kc
        miss_jobs = {k: v for k, v in neg_miss.items() if v}
        made_neg: dict[tuple[str, float, str], dict] = {}
        if miss_jobs:
            if neg_ckpt is None or not neg_ckpt.exists():
                raise RuntimeError(f"regio_gen GLACIER negative checkpoint missing: {neg_ckpt}")
            wc_map = {k: (simulated.usable_cache(neg_caches[k], log) if neg_caches[k] is not None else None) for k in miss_jobs}
            km = {x: keys_all[x] for v in miss_jobs.values() for x in v if x in keys_all} if any(wc_map.values()) else None
            made_neg, _ = simulated.simulate_missing_multi(
                miss_jobs, neg_ckpt, neg_sha, processes=workers, threads=simulated.THREADS,
                log=log, caches=wc_map, keys=km, of_by_setting={k: len(neg_need_by_key[k]) for k in miss_jobs}, **bs_kw,
            )
        assert neg_sims_by_key is not None
        for k in sorted(neg_held):
            neg_sims_by_key[k] = {**neg_held[k], **made_neg.get(k, {})}
    elif not use_native_neg and neg_need_set:
        held = simulated.store_lookup(base_read, neg_need_set, glacier_sha256=base_sha, log=log, adduct=base_ad, energy=base_ev, instrument=base_inst)
        miss = sorted(neg_need_set - set(held))
        made = {}
        if miss:
            ckpt = glacier
            if ckpt is None:
                from pipeline.glacier import CHECKPOINT as ckpt
            wc = simulated.usable_cache(cache, log) if cache is not None else None
            km = {x: keys_all[x] for x in miss if x in keys_all} if wc is not None else None
            made, _ = simulated.simulate_missing(
                miss, ckpt, base_sha, processes=workers, threads=simulated.THREADS, log=log,
                cache=wc, keys=km, of=len(neg_need_set), adduct=base_ad, energy=base_ev, instrument=base_inst, **bs_kw,
            )
        neg_sims = {**held, **made}

    # Positive route
    pos_sha = _sha256(pos_ckpt) if pos_ckpt is not None else base_sha
    pos_inst = str(opts["glacier_pos_instrument"]) if pos_ckpt is not None else base_inst
    if pos_ckpt is not None:
        pos_store_dirs = [Path(d) for d in (opts["glacier_pos_simulations"] or ())]
    else:
        pos_store_dirs = (
            [Path(d) for d in opts["glacier_pos_simulations"]]
            if opts["glacier_pos_simulations"] is not None
            else base_stores
        )
    pos_cache_root = Path(opts["glacier_pos_cache"]) if opts["glacier_pos_cache"] is not None else None
    pos_ckpt_eff = pos_ckpt if pos_ckpt is not None else glacier
    pos_sims_by_energy: dict[float, dict] = {}
    pos_sims_by_key: dict[tuple[str, float], dict] | None = {} if use_pos_adducts else None

    if use_pos_adducts and pos_need_by_key:
        pos_held_k: dict[tuple[str, float], dict] = {}
        pos_miss_k: dict[tuple[str, float, str], list[str]] = {}
        pos_caches_k: dict[tuple[str, float, str], Path | None] = {}
        for (ad_p, ev_p), ws in sorted(pos_need_by_key.items()):
            kc = (pos_cache_root / scorers._adduct_tag(ad_p) / pos_inst / f"e{int(round(ev_p))}") if pos_cache_root is not None else None
            rdirs = _expand_glacier_dirs(([kc] if kc is not None else []) + pos_store_dirs, inst=pos_inst, ev=ev_p, adduct=ad_p)
            held = simulated.store_lookup(rdirs, ws, glacier_sha256=pos_sha, log=log, adduct=ad_p, energy=ev_p, instrument=pos_inst) if rdirs else {}
            pos_held_k[(ad_p, ev_p)] = held
            miss = sorted(ws - set(held))
            if miss:
                pos_miss_k[(ad_p, ev_p, pos_inst)] = miss
                pos_caches_k[(ad_p, ev_p, pos_inst)] = kc
        made_pk: dict[tuple[str, float, str], dict] = {}
        if pos_miss_k:
            ckpt = pos_ckpt_eff
            if ckpt is None:
                from pipeline.glacier import CHECKPOINT as ckpt
            wc_map = {k: (simulated.usable_cache(pos_caches_k[k], log) if pos_caches_k[k] is not None else None) for k in pos_miss_k}
            km = {x: keys_all[x] for v in pos_miss_k.values() for x in v if x in keys_all} if any(wc_map.values()) else None
            made_pk, _ = simulated.simulate_missing_multi(
                pos_miss_k, ckpt, pos_sha, processes=workers, threads=simulated.THREADS,
                log=log, caches=wc_map, keys=km, of_by_setting={k: len(pos_need_by_key[(k[0], k[1])]) for k in pos_miss_k}, **bs_kw,
            )
        assert pos_sims_by_key is not None
        for (ad_p, ev_p), held in sorted(pos_held_k.items()):
            pos_sims_by_key[(ad_p, ev_p)] = {**held, **made_pk.get((ad_p, ev_p, pos_inst), {})}
            if ad_p == "[M+H]+":
                pos_sims_by_energy[ev_p] = pos_sims_by_key[(ad_p, ev_p)]
    elif not use_pos_adducts and pos_need_by_e:
        pos_held_e: dict[float, dict] = {}
        pos_miss_e: dict[tuple[str, float, str], list[str]] = {}
        pos_caches_e: dict[tuple[str, float, str], Path | None] = {}
        for ev_p, ws in sorted(pos_need_by_e.items()):
            kc = (pos_cache_root / pos_inst / f"e{int(round(ev_p))}") if pos_cache_root is not None else None
            rdirs = _expand_glacier_dirs(([kc] if kc is not None else []) + pos_store_dirs, inst=pos_inst, ev=ev_p)
            held = simulated.store_lookup(rdirs, ws, glacier_sha256=pos_sha, log=log, adduct=base_ad, energy=ev_p, instrument=pos_inst) if rdirs else {}
            pos_held_e[ev_p] = held
            miss = sorted(ws - set(held))
            if miss:
                pos_miss_e[(base_ad, ev_p, pos_inst)] = miss
                pos_caches_e[(base_ad, ev_p, pos_inst)] = kc
        made_pe: dict[tuple[str, float, str], dict] = {}
        if pos_miss_e:
            ckpt = pos_ckpt_eff
            if ckpt is None:
                from pipeline.glacier import CHECKPOINT as ckpt
            wc_map = {k: (simulated.usable_cache(pos_caches_e[k], log) if pos_caches_e[k] is not None else None) for k in pos_miss_e}
            km = {x: keys_all[x] for v in pos_miss_e.values() for x in v if x in keys_all} if any(wc_map.values()) else None
            made_pe, _ = simulated.simulate_missing_multi(
                pos_miss_e, ckpt, pos_sha, processes=workers, threads=simulated.THREADS,
                log=log, caches=wc_map, keys=km, of_by_setting={k: len(pos_need_by_e[k[1]]) for k in pos_miss_e}, **bs_kw,
            )
        for ev_p, held in sorted(pos_held_e.items()):
            pos_sims_by_energy[ev_p] = {**held, **made_pe.get((base_ad, ev_p, pos_inst), {})}

    out[sel] = simulated.routed_cosines(
        sel_mol, sel_sm, sp_map, pos_sims_by_energy, neg_sims,
        processes=max(1, int(procs)), metric=opts["glacier_metric"],
        metric_scope=opts["glacier_metric_scope"],
        entropy_weight=float(opts["glacier_entropy_weight"]),
        neg_sims_by_key=neg_sims_by_key, pos_sims_by_key=pos_sims_by_key,
    )
    return out


def _score_novel_flare(
    *,
    cfg: combiner.Configuration,
    opts: dict[str, Any],
    combiner_v2_cfg: dict[str, Any] | None,
    spectra: Path,
    molecules: list[str],
    gen_mol: np.ndarray,
    gen_smis: list[str],
    threads: int | None,
    processes: int | None,
    log,
) -> tuple[np.ndarray, np.ndarray]:
    """Score retained novel regioisomers with FLARE v1 and/or v2 (shared featurization when both active)."""
    n_gen = len(gen_smis)
    fl1 = np.full(n_gen, np.nan, dtype=np.float64)
    fl2 = np.full(n_gen, np.nan, dtype=np.float64)
    c1, c2 = opts.get("flare_checkpoint"), opts.get("flare_v2_checkpoint")
    if n_gen == 0 or (c1 is None and c2 is None):
        return fl1, fl2

    from pipeline.flare import scorer as flare_scorer
    from pipeline.isomer_rank import contrastive
    from pipeline.isomer_rank.stage import read_spectra

    default_aw = (cfg.ranker or {}).get("adduct_weights_table") or (cfg.ranker or {}).get("adduct_weights")
    fl1_aw = opts["flare_adduct_weights"] if opts["flare_adduct_weights"] is not None else (
        combiner_v2_cfg["flare_v1_adduct_weights"]
        if (combiner_v2_cfg is not None and combiner_v2_cfg.get("flare_v1_adduct_weights") is not None)
        else default_aw
    )
    fl2_aw = opts["flare_v2_adduct_weights"] if opts["flare_v2_adduct_weights"] is not None else (
        combiner_v2_cfg["flare_v2_adduct_weights"]
        if (combiner_v2_cfg is not None and combiner_v2_cfg.get("flare_v2_adduct_weights") is not None)
        else fl1_aw
    )
    fl_pool = (cfg.ranker or {}).get("pooling") or scorers.POOLING_BEFORE
    mp = contrastive.lse_v1_params(opts.get("multispec_pool_mode"))
    fl1_lse_tau, fl2_lse_tau = mp["flare_v1_tau"], mp["flare_v2_tau"]
    if mp["active"]:
        fl1_aw = mp["adduct_weights"]
        fl2_aw = mp["adduct_weights"]
    key_col = "flare_score" if opts["flare_mode"] == "combined" else "flare_maxsim"
    fl_spec = read_spectra(spectra, molecules, ranker_columns=True)
    idx_all = np.arange(n_gen, dtype=np.int64)

    if c1 is not None and c2 is not None:
        multi = flare_scorer.score_shortlist_multi(
            [c1, c2], gen_mol, idx_all, gen_smis, fl_spec, len(molecules),
            adduct_weights_tables=[fl1_aw, fl2_aw], pooling=fl_pool, lse_taus=[fl1_lse_tau, fl2_lse_tau],
            threads=threads, processes=processes, log=log,
        )
        fl1 = np.asarray(multi[0][key_col], dtype=np.float64)
        fl2 = np.asarray(multi[1][key_col], dtype=np.float64)
    elif c1 is not None:
        r1 = flare_scorer.score_shortlist(
            c1, gen_mol, idx_all, gen_smis, fl_spec, len(molecules),
            adduct_weights_table=fl1_aw, pooling=fl_pool, lse_tau=fl1_lse_tau, threads=threads, processes=processes, log=log,
        )
        fl1 = np.asarray(r1[key_col], dtype=np.float64)
    elif c2 is not None:
        r2 = flare_scorer.score_shortlist(
            c2, gen_mol, idx_all, gen_smis, fl_spec, len(molecules),
            adduct_weights_table=fl2_aw, pooling=fl_pool, lse_tau=fl2_lse_tau, threads=threads, processes=processes, log=log,
        )
        fl2 = np.asarray(r2[key_col], dtype=np.float64)
    return fl1, fl2


def _score_novel_iceberg(
    *,
    opts: dict[str, Any],
    spectra: Path,
    molecules: list[str],
    gen_mol: np.ndarray,
    gen_smis: list[str],
    gen_glacier: np.ndarray,
    threads: int | None,
    processes: int | None,
    log,
) -> np.ndarray:
    """Score retained novel regioisomers with ICEBERG (backfill / ensemble / replace)."""
    n_gen = len(gen_smis)
    ic_ckpt = opts.get("iceberg_checkpoint")
    if n_gen == 0 or ic_ckpt is None:
        return np.full(n_gen, np.nan, dtype=np.float64)

    from pipeline.iceberg import scorer as iceberg_scorer

    vals, _ = iceberg_scorer.score_shortlist(
        ic_ckpt, spectra, molecules, gen_mol, np.arange(n_gen, dtype=np.int64), gen_smis,
        mode=opts["iceberg_mode"], glacier_scores=gen_glacier,
        instrument=opts["iceberg_instrument"], metric=opts["iceberg_metric"],
        entropy_weight=float(opts["iceberg_entropy_weight"]),
        energy_match=bool(opts["iceberg_energy_match"]), null_energy=opts["iceberg_null_energy"],
        max_nodes=int(opts["iceberg_max_nodes"]),
        simulations=opts["iceberg_simulations"], cache=opts["iceberg_cache"],
        threads=threads, processes=processes, log=log,
    )
    return np.asarray(vals, dtype=np.float64)


def _score_novel_fragments(
    *,
    cfg: combiner.Configuration,
    known_mol: np.ndarray,
    short: np.ndarray | None,
    centre: np.ndarray | None,
    known_fks: np.ndarray,
    known_short_smis: list[str],
    fspec: dict[str, Any],
    of_mol: dict[int, list[int]],
    gen_by_mol: dict[int, list[tuple[int, str, int]]],  # mi -> [(gi, smi, fk), ...]
    n_gen: int,
    processes: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute known-anchored `frag` (and `loss` if weight non-zero) for retained novel regioisomers."""
    out_frag = np.zeros(n_gen, dtype=np.float64)
    out_loss = np.zeros(n_gen, dtype=np.float64)
    if n_gen == 0 or short is None or centre is None or not ({"frag", "loss"} & set(cfg.scorers)):
        return out_frag, out_loss

    from pipeline.isomer_rank import fragment_term, fragments as F

    eps = float(cfg.eps["frag"])
    water = int(cfg.eps.get("frag_water", 0))
    rules_v2 = bool(cfg.eps.get("frag_rules_v2", False))
    need_loss = "loss" in cfg.scorers

    # Index known shortlist positions per active molecule
    active_mis = set(gen_by_mol.keys())
    short_mol = known_mol[short]
    k_pos_by_mol: dict[int, list[int]] = {}
    all_smis: set[str] = set()
    for pos_s, mi in enumerate(short_mol.tolist()):
        if mi in active_mis:
            k_pos_by_mol.setdefault(mi, []).append(pos_s)
            all_smis.add(known_short_smis[pos_s])
    for lst in gen_by_mol.values():
        for _, smi, _ in lst:
            all_smis.add(smi)

    distinct = sorted(all_smis)
    structs_of = dict(zip(distinct, F.structures(distinct, processes=scorers.cpus(processes), rules_v2=rules_v2)))
    f_off = fspec["off"]

    for mi, g_items in gen_by_mol.items():
        k_pos = k_pos_by_mol.get(mi)
        if not k_pos:
            continue
        raw_sp = [
            (fspec["mz"][f_off[i] : f_off[i + 1]], fspec["it"][f_off[i] : f_off[i + 1]], fspec["precursor"][i], fspec["adduct"][i])
            for i in of_mol.get(mi, [])
        ]
        sp_prep = fragment_term.prepared(raw_sp, rules_v2=rules_v2)
        if not sp_prep:
            continue

        k_pos_arr = np.array(k_pos, dtype=np.int64)
        k_rows_idx = short[k_pos_arr]
        k_fks = known_fks[k_rows_idx]
        k_pi = np.asarray(centre[k_pos_arr], dtype=np.float64)
        k_structs = [structs_of[known_short_smis[p]] for p in k_pos]
        k_valid = np.array([s is not None for s in k_structs], dtype=bool)
        if not k_valid.any():
            continue

        g_indices = [gi for gi, _, _ in g_items]
        g_structs = [structs_of[smi] for _, smi, _ in g_items]
        g_fks = [int(fk) for _, _, fk in g_items]
        g_valid = [s is not None for s in g_structs]

        n_k = len(k_structs)
        comb_structs = k_structs + g_structs

        k_groups: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for fk_u in np.unique(k_fks):
            v = np.flatnonzero((k_fks == fk_u) & k_valid)
            if len(v):
                wv = k_pi[v] / k_pi[v].sum()
                k_groups[int(fk_u)] = (v, wv)

        g_frag_m = np.zeros(len(g_items), dtype=np.float64)
        g_loss_m = np.zeros(len(g_items), dtype=np.float64)
        tables: dict = {}
        for sp, _adduct in sp_prep:
            E = F.explain(comb_structs, sp, tables, water)
            E_k, E_g = E[:n_k], E[n_k:]
            logE_g = np.log(eps + E_g)
            log_ebar_by_fk = {fk_u: np.log(eps + (wv @ E_k[v])) for fk_u, (v, wv) in k_groups.items()}
            for loc_i in range(len(g_items)):
                if not g_valid[loc_i]:
                    continue
                leb = log_ebar_by_fk.get(g_fks[loc_i])
                if leb is not None:
                    g_frag_m[loc_i] += float((logE_g[loc_i] - leb) @ sp.w)
        g_frag_m /= len(sp_prep)

        if need_loss:
            strength = np.zeros(len(F.LOSS_NAMES), dtype=np.float64)
            for sp, adduct in sp_prep:
                st = F.loss_strengths(sp).copy()
                drop = fragment_term.ADDUCT_LOSSES.get(adduct)
                if drop is not None:
                    st[F.LOSS_NAMES.index(drop)] = 0.0
                strength = np.maximum(strength, st)
            can = F.can_lose(comb_structs).astype(np.float64)
            can_k, can_g = can[:n_k], can[n_k:]
            can_bar_by_fk = {fk_u: (wv @ can_k[v]) for fk_u, (v, wv) in k_groups.items()}
            for loc_i in range(len(g_items)):
                if not g_valid[loc_i]:
                    continue
                cb = can_bar_by_fk.get(g_fks[loc_i])
                if cb is not None:
                    g_loss_m[loc_i] = float((can_g[loc_i] - cb) @ strength)

        for loc_i, gi in enumerate(g_indices):
            out_frag[gi] = g_frag_m[loc_i]
            out_loss[gi] = g_loss_m[loc_i]

    return out_frag, out_loss


def _score_novel_analogues(
    *,
    cfg: combiner.Configuration,
    molecules: list[str],
    known_mol: np.ndarray,
    short: np.ndarray | None,
    centre: np.ndarray | None,
    known_fks: np.ndarray,
    known_keys: np.ndarray,
    known_short_smis: list[str],
    fspec: dict[str, Any],
    of_mol: dict[int, list[int]],
    reference,
    analogue_reference,
    analogue_hide,
    structures_path,
    gen_by_mol: dict[int, list[tuple[int, str, str, int]]],  # mi -> [(gi, smi, ckey, fk), ...]
    n_gen: int,
    processes: int | None,
    log,
) -> np.ndarray:
    """Compute known-anchored `ana` (`substructure=5, top3, pooled` or shipped form) for novel regioisomers."""
    out_ana = np.zeros(n_gen, dtype=np.float64)
    if n_gen == 0 or short is None or centre is None or "ana" not in cfg.scorers:
        return out_ana

    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term
    from pipeline.isomer_rank.reference import Reference

    a_ref_src = analogue_reference if analogue_reference is not None else (reference if reference is not None else REFERENCE_DIR)
    a_ref = a_ref_src if isinstance(a_ref_src, Reference) else Reference(a_ref_src)
    ref_index = A.AnalogueIndex(a_ref, log=log)
    active_mis = sorted(gen_by_mol.keys())
    active_mids = [molecules[mi] for mi in active_mis]
    a_hidden = A.read_hide(analogue_hide, a_ref, molecules=set(active_mids))[0] if analogue_hide is not None else None
    ana_structs = A.Structures(structures_path) if structures_path is not None else A.Structures()
    form = analogue_term.check_form(cfg.eps.get("ana_form"))
    eps = float(cfg.eps["ana"])
    by_pol = bool(form is not None and form["modes"] == "mean")

    f_off = fspec["off"]

    def _q_of(mi: int):
        idx = of_mol.get(mi, [])
        return A.query_spectra({
            "ms2_mzs": [fspec["mz"][f_off[i] : f_off[i + 1]] for i in idx],
            "ms2_normalized_intensities": [fspec["it"][f_off[i] : f_off[i + 1]] for i in idx],
            "precursor_mz": [fspec["precursor"][i] for i in idx],
            "adduct": [fspec["adduct"][i] for i in idx],
        })

    found = ref_index.find(
        {molecules[mi]: _q_of(mi) for mi in active_mis},
        a_hidden,
        processes=scorers.cpus(processes),
        by_polarity=by_pol,
    )

    short_mol = known_mol[short]
    active_set = set(active_mis)
    k_pos_by_mol: dict[int, list[int]] = {}
    all_smis: set[str] = set()
    for pos_s, mi in enumerate(short_mol.tolist()):
        if mi in active_set:
            k_pos_by_mol.setdefault(mi, []).append(pos_s)
            all_smis.add(known_short_smis[pos_s])
    for lst in gen_by_mol.values():
        for _, smi, _, _ in lst:
            all_smis.add(smi)

    fp_of = {s: A.fingerprint(s) for s in all_smis}

    for mi in active_mis:
        mid = molecules[mi]
        k_pos = k_pos_by_mol.get(mi)
        g_items = gen_by_mol[mi]
        if not k_pos:
            continue
        an_res = found.get(mid)
        if an_res is None:
            continue
        if by_pol:
            an_pooled, an_by_pol = an_res
        else:
            an_pooled, an_by_pol = an_res, None
        if len(an_pooled) == 0:
            continue

        k_pos_arr = np.array(k_pos, dtype=np.int64)
        k_rows_idx = short[k_pos_arr]
        k_fks = known_fks[k_rows_idx]
        k_pi = np.asarray(centre[k_pos_arr], dtype=np.float64)
        k_smis = [known_short_smis[p] for p in k_pos]
        k_keys = known_keys[k_rows_idx]

        g_indices = [gi for gi, _, _, _ in g_items]
        g_smis = [smi for _, smi, _, _ in g_items]
        g_keys = np.array([ck for _, _, ck, _ in g_items], dtype=object)
        g_fks = [int(fk) for _, _, _, fk in g_items]

        n_k = len(k_smis)
        comb_smis = k_smis + g_smis
        comb_keys = np.concatenate([k_keys, g_keys])
        comb_fps = [fp_of[s] for s in comb_smis]
        comb_valid = np.array([f is not None for f in comb_fps], dtype=bool)
        if not comb_valid[:n_k].any():
            continue

        cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in comb_fps])
        afp = ana_structs.of(an_pooled.key)[0]
        if form is None:
            T = A.tanimoto(cf, afp)
            T = np.where(np.asarray(comb_keys, object)[:, None] == np.asarray(an_pooled.key, object)[None, :], 1.0, T)
            T[~comb_valid] = 0.0
            K_all = (T * np.asarray(an_pooled.sim, np.float64)[None, :] ** analogue_term.POWER).max(1)
        else:
            k_sub = min(form["substructure"], len(an_pooled))
            an_smiles = ana_structs.smiles_of(an_pooled.key[:k_sub]) if k_sub else []
            cand_mols = [analogue_term._mol(x) if v else None for x, v in zip(comb_smis, comb_valid)] if k_sub else [None] * len(comb_smis)
            sub = (
                analogue_term.substructure_relation(cand_mols, [analogue_term._mol(x) for x in list(an_smiles)[:k_sub]], an_pooled.shift[:k_sub])
                if k_sub
                else np.zeros((len(comb_smis), 0), dtype=bool)
            )
            if by_pol and an_by_pol is not None:
                lists = [(an_p, ana_structs.of(an_p.key)[0]) for an_p in an_by_pol.values() if len(an_p)]
            else:
                lists = [(an_pooled, afp)]
            K_all = analogue_term.form_K(form, cf, comb_keys, lists, list(an_pooled.key[:k_sub]), sub)
            K_all[~comb_valid] = 0.0

        K_k, K_g = K_all[:n_k], K_all[n_k:]
        log_kbar_by_fk: dict[int, float] = {}
        for fk_u in np.unique(k_fks):
            v = np.flatnonzero((k_fks == fk_u) & comb_valid[:n_k])
            if len(v):
                wv = k_pi[v] / k_pi[v].sum()
                log_kbar_by_fk[int(fk_u)] = float(np.log(eps + float(wv @ K_k[v])))

        for loc_i, gi in enumerate(g_indices):
            if not comb_valid[n_k + loc_i]:
                continue
            lkb = log_kbar_by_fk.get(g_fks[loc_i])
            if lkb is not None:
                out_ana[gi] = float(np.log(eps + K_g[loc_i]) - lkb)

    return out_ana


# --------------------------------------------------------------------------------------------- Main orchestrator


def run_and_write(
    *,
    out: Path,
    candidates: Path,
    spectra: Path,
    molecules: list[str],
    mols,
    mol: np.ndarray,
    rows: np.ndarray,
    keys: pa.Array,
    col: dict[str, np.ndarray],
    s: dict[str, Any],
    term: np.ndarray,
    scores: dict[str, np.ndarray],
    library: np.ndarray,
    lib_spectra: np.ndarray,
    promoted: np.ndarray,
    kept: np.ndarray,
    kept_rank: np.ndarray,
    short: np.ndarray | None,
    centre: np.ndarray | None,
    without_cosine: np.ndarray | None,
    spec: dict[str, Any],
    fspec: dict[str, Any] | None,
    of_mol: dict[int, list[int]] | None,
    cfg: combiner.Configuration,
    opts: dict[str, Any],
    gv: dict[str, Any],
    use_routed_glacier: bool,
    use_flare: bool,
    use_iceberg: bool,
    combiner_v2_cfg: dict[str, Any] | None,
    per_ckpt_cos: dict | None,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
    ranker,
    glacier,
    simulations,
    simulation_cache,
    reference,
    analogue_reference,
    analogue_hide,
    structures_path,
    index_dir: Path | None,
    keep: int,
    threads: int | None,
    processes: int | None,
    smiles_loader,
    regio_exclude_ans_keys: dict[str, set[str] | str] | None = None,
    log=print,
) -> tuple[pa.Table, pa.Table, np.ndarray, dict[str, Any], float]:
    """Run opt-in regioisomer generation, pre-filter, live Stage-2 scoring, Top-M merge, and write outputs."""
    t0 = time.time()
    n_mol = len(molecules)
    k_seeds = int(opts["regio_k_seeds"])
    m_gen = int(opts["regio_m_gen"])
    kmax = int(opts["regio_kmax"])
    protect_m = int(opts["regio_protect_top_m"])
    gate_anchor = str(opts["regio_gate_anchor"])
    gate_margin = float(opts["regio_gate_margin"])
    insert_mode = str(opts["regio_insert_mode"])
    w_route = float(opts["regio_route_weight"])
    pf_w_route = float(opts["regio_prefilter_route_weight"])
    cap_per_mol = int(opts["regio_cap_per_mol"])
    eff_workers = int(opts["regio_workers"])
    if processes is not None and int(processes) < eff_workers:
        eff_workers = max(1, int(processes))

    # Load SMILES for all kept known rows once (reused for seeding AND writing)
    src_kept = rows[kept]
    o_k = np.argsort(src_kept, kind="stable")
    kept_smis = np.empty(len(src_kept), dtype=object)
    if len(src_kept):
        kept_smis[o_k] = smiles_loader(candidates / "candidates.parquet", src_kept[o_k])
    keys_np = keys.to_numpy(zero_copy_only=False)

    # Group kept known rows per molecule (already in exact wave_d_s4 rank order)
    known_by_mol: dict[int, list[dict[str, Any]]] = {mi: [] for mi in range(n_mol)}
    for pos_k, row_i in enumerate(kept.tolist()):
        mi = int(mol[row_i])
        known_by_mol[mi].append({
            "known_idx": row_i,
            "key": str(keys_np[row_i]),
            "smiles": str(kept_smis[pos_k]),
            "formula_key": int(col["formula_key"][row_i]),
            "formula_rank": int(col["formula_rank"][row_i]),
            "score": float(s["score"][row_i]),
            "prior": float(s["prior"][row_i]),
            "formula": float(s["formula"][row_i]),
            "spectral": None if s["spectral"] is None else float(s["spectral"][row_i]),
            "fragment": None if s["fragment"] is None else float(s["fragment"][row_i]),
            "analogue": None if s["analogue"] is None else float(s["analogue"][row_i]),
            "library_cosine": float(library[row_i]),
            "library_spectra": int(lib_spectra[row_i]),
            "promoted": bool(promoted[row_i]),
            "source": fusion.SOURCE,
            "simulated": float(term[row_i]),
        })

    # Per-molecule lookup of known keys, formula_llr, and formula_rank across ALL known candidates
    known_keys_by_mol: dict[int, set[str]] = {}
    fllr_by_mi_fk: dict[tuple[int, int], float] = {}
    frank_by_mi_fk: dict[tuple[int, int], int] = {}
    for row_i in range(len(mol)):
        mi = int(mol[row_i])
        known_keys_by_mol.setdefault(mi, set()).add(str(keys_np[row_i]))
        fk_v = int(col["formula_key"][row_i])
        if (mi, fk_v) not in fllr_by_mi_fk:
            fllr_by_mi_fk[(mi, fk_v)] = float(col["formula_llr"][row_i])
            frank_by_mi_fk[(mi, fk_v)] = int(col["formula_rank"][row_i])

    # Step 1: Collect Top-K_seeds per active molecule and build formula exclude sets from Index
    t_gen0 = time.time()
    seed_fks_needed: set[int] = set()
    seeds_by_mol: dict[int, list[RG.SeedCandidate]] = {}
    for mi in range(n_mol):
        if without_cosine is not None and bool(without_cosine[mi]):
            continue
        k_list = known_by_mol[mi]
        if not k_list:
            continue
        sd_list = [
            RG.SeedCandidate(
                smiles=k_list[j]["smiles"],
                formula_key=int(k_list[j]["formula_key"]),
                rank=j + 1,
                score=float(k_list[j]["score"]),
                key=k_list[j]["key"],
            )
            for j in range(min(k_seeds, len(k_list)))
        ]
        seeds_by_mol[mi] = sd_list
        for sd in sd_list:
            seed_fks_needed.add(int(sd.formula_key))

    # Lookup index keys per unique seed formula once via memory-mapped Index
    idx_keys_by_fk: dict[int, frozenset[str]] = {}
    if index_dir is not None and (Path(index_dir) / "index.arrow").is_file() and seed_fks_needed:
        idx_obj = Index(index_dir)
        for fk in sorted(seed_fks_needed):
            a, b = idx_obj.span(fk)
            if b > a:
                idx_keys_by_fk[fk] = frozenset(idx_obj.table.slice(a, b - a).column("key").to_pylist())
            else:
                idx_keys_by_fk[fk] = frozenset()

    excl_by_mol: dict[int, frozenset[str]] = {}
    batch_items: list[tuple[str, list[RG.SeedCandidate], frozenset[str]]] = []
    mid_to_mi = {m: i for i, m in enumerate(molecules)}
    for mi, sd_list in sorted(seeds_by_mol.items()):
        mid = molecules[mi]
        excl_s: set[str] = set(known_keys_by_mol.get(mi, set()))
        for sd in sd_list:
            excl_s.update(idx_keys_by_fk.get(int(sd.formula_key), frozenset()))
        if regio_exclude_ans_keys is not None and mid in regio_exclude_ans_keys:
            drop_v = regio_exclude_ans_keys[mid]
            if isinstance(drop_v, str):
                excl_s.discard(drop_v)
            else:
                excl_s.difference_update(drop_v)
        excl_f = frozenset(excl_s)
        excl_by_mol[mi] = excl_f
        batch_items.append((mid, sd_list, excl_f))

    raw_pools = RG.generate_batch(
        batch_items,
        key_mode="plain_ik14",
        max_candidates=cap_per_mol,
        processes=eff_workers,
    )
    dt_gen = round(time.time() - t_gen0, 2)
    n_stage1_total = sum(len(v) for v in raw_pools.values())

    # Step 2: Stage-1 contrastive pre-filter + LPT exact key verification
    t_pf0 = time.time()
    flat_mol_s1: list[int] = []
    flat_smis_s1: list[str] = []
    flat_cands_s1: list[RG.RegioCandidate] = []
    pool_spans: dict[int, tuple[int, int]] = {}
    for mid, cands in raw_pools.items():
        if not cands:
            continue
        mi = mid_to_mi[mid]
        a = len(flat_cands_s1)
        for c in cands:
            flat_mol_s1.append(mi)
            flat_smis_s1.append(c.smiles)
            flat_cands_s1.append(c)
        pool_spans[mi] = (a, len(flat_cands_s1))

    if flat_cands_s1:
        s1_rk = _score_novel_ranker(
            cfg=cfg,
            spectra=spectra,
            molecules=molecules,
            gen_mol=np.array(flat_mol_s1, dtype=np.int64),
            gen_smis=flat_smis_s1,
            ranker=ranker,
            per_ckpt_cos=per_ckpt_cos,
            known_mol=mol,
            known_cos=raw_ranker_cos_before_flare if raw_ranker_cos_before_flare is not None else scores.get("cosine"),
            threads=threads,
            processes=processes,
            log=log,
        )
    else:
        s1_rk = np.zeros(0, dtype=np.float64)
    dt_pf_rk = round(time.time() - t_pf0, 2)

    # Buffer top (m_gen + VERIFY_BUFFER_EXTRA) per molecule and verify exact competition_keys in ONE LPT pass
    t_vk0 = time.time()
    buf_by_mol: dict[int, list[tuple[RG.RegioCandidate, float]]] = {}
    all_verify_pairs: list[tuple[str, int]] = []
    buf_limit = m_gen + VERIFY_BUFFER_EXTRA
    for mi, (a, b) in sorted(pool_spans.items()):
        scored_items: list[tuple[float, int, int, str, RG.RegioCandidate, float]] = []
        for pos_i in range(a, b):
            c = flat_cands_s1[pos_i]
            rk_v = float(s1_rk[pos_i])
            pf_sc = rk_v + pf_w_route * math.log1p(int(c.n_routes))
            scored_items.append((pf_sc, int(c.n_routes), -int(c.min_seed_rank), c.smiles, c, rk_v))
        scored_items.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        top_buf = [(x[4], x[5]) for x in scored_items[:buf_limit]]
        buf_by_mol[mi] = top_buf
        for c, _ in top_buf:
            all_verify_pairs.append((c.smiles, int(c.formula_key)))

    key_map = RG.resolve_exact_keys(all_verify_pairs, workers=eff_workers) if all_verify_pairs else {}
    dt_verify = round(time.time() - t_vk0, 2)

    # Filter out any index/known/tautomer collisions and retain up to m_gen strictly novel candidates per molecule
    retained: list[dict[str, Any]] = []
    for mi, buf in sorted(buf_by_mol.items()):
        excl_f = excl_by_mol[mi]
        seen_ck: set[str] = set()
        seen_sm: set[str] = set()
        rk_s1 = 0
        for c, rk_v in buf:
            ck = key_map.get((c.smiles, int(c.formula_key)))
            if ck is None or ck in excl_f or ck in seen_ck or c.smiles in seen_sm:
                continue
            seen_ck.add(ck)
            seen_sm.add(c.smiles)
            rk_s1 += 1
            retained.append({
                "mi": mi,
                "s1_rank": rk_s1,
                "smiles": c.smiles,
                "key": ck,
                "formula_key": int(c.formula_key),
                "n_routes": int(c.n_routes),
                "min_seed_rank": int(c.min_seed_rank),
                "families": "|".join(c.families),
                "rk_z": float(rk_v),
            })
            if rk_s1 >= m_gen:
                break

    n_ret = len(retained)
    log(
        f"  regio_gen: {len(batch_items):,} seeded mols -> {n_stage1_total:,} Stage-1 cands ({dt_gen}s), "
        f"ens4 pre-filter ({dt_pf_rk}s), LPT key verify ({dt_verify}s) -> {n_ret:,} verified novel cands"
    )

    # Step 3: Live Stage-2 scoring on retained novel candidates
    t_s2 = time.time()
    novel_by_mol: dict[int, list[dict[str, Any]]] = {}
    if n_ret > 0:
        gen_mol = np.array([r["mi"] for r in retained], dtype=np.int64)
        gen_smis = [r["smiles"] for r in retained]
        gen_keys = [r["key"] for r in retained]
        gen_fks = np.array([r["formula_key"] for r in retained], dtype=np.uint64)
        gen_rk = np.array([r["rk_z"] for r in retained], dtype=np.float64)

        gen_gl = _score_novel_glacier(
            cfg=cfg, opts=opts, gv=gv, use_routed_glacier=use_routed_glacier, use_iceberg=use_iceberg,
            spectra=spectra, molecules=molecules, gen_mol=gen_mol, gen_smis=gen_smis, gen_keys=gen_keys,
            simulations=simulations, glacier=glacier, simulation_cache=simulation_cache,
            processes=processes, log=log,
        )
        gen_ice = _score_novel_iceberg(
            opts=opts, spectra=spectra, molecules=molecules, gen_mol=gen_mol, gen_smis=gen_smis,
            gen_glacier=gen_gl, threads=threads, processes=processes, log=log,
        )
        gen_fl1, gen_fl2 = _score_novel_flare(
            cfg=cfg, opts=opts, combiner_v2_cfg=combiner_v2_cfg, spectra=spectra, molecules=molecules,
            gen_mol=gen_mol, gen_smis=gen_smis, threads=threads, processes=processes, log=log,
        )

        # Load known shortlist SMILES once if frag or ana is active
        known_short_smis: list[str] = []
        if short is not None and ({"frag", "loss", "ana"} & set(cfg.scorers)):
            known_short_smis = smiles_loader(candidates / "candidates.parquet", rows[short]).tolist()

        if fspec is None and ({"frag", "loss", "ana"} & set(cfg.scorers)):
            fspec, of_mol, _ = scorers.query_spectra(spectra, molecules)

        gen_frag_by_mol: dict[int, list[tuple[int, str, int]]] = {}
        gen_ana_by_mol: dict[int, list[tuple[int, str, str, int]]] = {}
        for gi, r in enumerate(retained):
            gen_frag_by_mol.setdefault(r["mi"], []).append((gi, r["smiles"], r["formula_key"]))
            gen_ana_by_mol.setdefault(r["mi"], []).append((gi, r["smiles"], r["key"], r["formula_key"]))

        gen_frag, gen_loss = _score_novel_fragments(
            cfg=cfg, known_mol=mol, short=short, centre=centre, known_fks=col["formula_key"],
            known_short_smis=known_short_smis, fspec=fspec or {}, of_mol=of_mol or {},
            gen_by_mol=gen_frag_by_mol, n_gen=n_ret, processes=processes,
        )
        gen_ana = _score_novel_analogues(
            cfg=cfg, molecules=molecules, known_mol=mol, short=short, centre=centre,
            known_fks=col["formula_key"], known_keys=keys_np, known_short_smis=known_short_smis,
            fspec=fspec or {}, of_mol=of_mol or {}, reference=reference,
            analogue_reference=analogue_reference, analogue_hide=analogue_hide,
            structures_path=structures_path, gen_by_mol=gen_ana_by_mol,
            n_gen=n_ret, processes=processes, log=log,
        )

        # Step 4: Known-anchored combiner_v2 (or linear combiner) scoring (zero database prior, zero NP_Score)
        a_vec = _w_vec(cfg.weights.get("formula"), gen_mol)
        b_vec = _w_vec(cfg.weights.get("cosine"), gen_mol) if "cosine" in cfg.scorers else np.zeros(n_ret, dtype=np.float64)
        c_vec = _w_vec(cfg.weights.get("glacier"), gen_mol) if "glacier" in cfg.scorers else np.zeros(n_ret, dtype=np.float64)
        f_vec = _w_vec(cfg.weights.get("frag"), gen_mol) if "frag" in cfg.scorers else np.zeros(n_ret, dtype=np.float64)
        l_vec = _w_vec(cfg.weights.get("loss"), gen_mol) if "loss" in cfg.scorers else np.zeros(n_ret, dtype=np.float64)
        an_vec = _w_vec(cfg.weights.get("ana"), gen_mol) if "ana" in cfg.scorers else np.zeros(n_ret, dtype=np.float64)

        fllr_gen = np.array([fllr_by_mi_fk.get((int(mi), int(fk)), 0.0) for mi, fk in zip(gen_mol.tolist(), gen_fks.tolist())], dtype=np.float64)
        formula_term_gen = a_vec * fllr_gen
        frag_term_gen = f_vec * gen_frag + l_vec * gen_loss
        ana_term_gen = an_vec * gen_ana
        fla_term_gen = frag_term_gen + ana_term_gen

        eff_rk = gen_rk
        if combiner_v2_cfg is not None and short is not None:
            cv2_anc = build_combiner_v2_anchors(
                combiner_v2_cfg=combiner_v2_cfg, mol=mol, short=short, n_mol=n_mol, spec=spec,
                s=s, scores=scores, raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
                raw_glacier_before_iceberg=raw_glacier_before_iceberg,
                raw_fl_v1_short=raw_fl_v1_short, raw_fl_v2_short=raw_fl_v2_short, raw_ice_short=raw_ice_short,
            )
            sp_comb_gen = score_novel_combiner_v2(
                gen_mol=gen_mol, rk_z=gen_rk, gl_raw=gen_gl, fl1=gen_fl1, fl2=gen_fl2, ice=gen_ice,
                frag_loss_ana=fla_term_gen, anc=cv2_anc,
            )
            sp_full_gen = sp_comb_gen + (0.0 if cv2_anc["has_fla_ch"] else fla_term_gen)
        else:
            eff_gl = gen_gl.copy()
            if use_iceberg and opts["iceberg_checkpoint"] is not None:
                from pipeline.iceberg import scorer as iceberg_scorer
                eff_gl, _ = iceberg_scorer.blend_with_glacier(
                    eff_gl, np.arange(n_ret, dtype=np.int64), gen_ice,
                    mode=opts["iceberg_mode"], weight=float(opts["iceberg_weight"]), scale=float(opts["iceberg_scale"]),
                )
            eff_rk = gen_rk.copy()
            if use_flare and (opts.get("flare_checkpoint") is not None or opts.get("flare_v2_checkpoint") is not None):
                eff_rk = blend_novel_flare_with_shortlist_anchors(
                    gen_mol=gen_mol, gen_rk=eff_rk, gen_fl1=gen_fl1, gen_fl2=gen_fl2,
                    use_fl1=opts.get("flare_checkpoint") is not None,
                    use_fl2=opts.get("flare_v2_checkpoint") is not None,
                    mol=mol, short=short, n_mol=n_mol,
                    raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
                    raw_fl_v1_short=raw_fl_v1_short, raw_fl_v2_short=raw_fl_v2_short,
                    without_cosine=without_cosine,
                    flare_weight=float(opts["flare_weight"]), flare_scale=float(opts["flare_scale"]),
                    flare_renorm=float(opts["flare_renorm"]),
                    flare_v2_weight=float(opts["flare_v2_weight"]), flare_v2_scale=float(opts["flare_v2_scale"]),
                    preserve_shortlist_mean=True,
                )
            sp_comb_gen = b_vec * np.nan_to_num(eff_rk, nan=0.0) + np.where(np.isfinite(eff_gl), c_vec * eff_gl, 0.0)
            sp_full_gen = sp_comb_gen + fla_term_gen

        sp_plus_f_gen = formula_term_gen + sp_full_gen
        spec_col_gen = b_vec * (gen_rk if (combiner_v2_cfg is not None and short is not None) else eff_rk) if "cosine" in cfg.scorers else None
        sim_col_gen = np.where(np.isfinite(gen_gl), c_vec * gen_gl, np.nan) if "glacier" in cfg.scorers else np.full(n_ret, np.nan)

        for gi, r in enumerate(retained):
            mi = r["mi"]
            fk_v = r["formula_key"]
            novel_by_mol.setdefault(mi, []).append({
                "key": r["key"],
                "smiles": r["smiles"],
                "formula_key": fk_v,
                "formula_rank": int(frank_by_mi_fk.get((mi, fk_v), 1)),
                "formula": float(formula_term_gen[gi]),
                "spectral": None if spec_col_gen is None else float(spec_col_gen[gi]),
                "fragment": None if s["fragment"] is None else float(frag_term_gen[gi]),
                "analogue": None if s["analogue"] is None else float(ana_term_gen[gi]),
                "library_cosine": float("nan"),
                "library_spectra": 0,
                "promoted": False,
                "source": REGIO_SOURCE,
                "simulated": float(sim_col_gen[gi]),
                "sp_plus_f": float(sp_plus_f_gen[gi]),
                "n_routes": int(r["n_routes"]),
                "s1_rank": int(r["s1_rank"]),
            })
    dt_s2 = round(time.time() - t_s2, 2)

    # Step 5: Merge per molecule & write ranked.parquet (ranked/v4) + molecules.parquet
    t_w0 = time.time()
    out_mids: list[str] = []
    out_ranks: list[int] = []
    out_keys: list[str] = []
    out_smis: list[str] = []
    out_fks: list[int] = []
    out_franks: list[int] = []
    out_scores: list[float] = []
    out_priors: list[float] = []
    out_formula: list[float] = []
    out_spectral: list[float | None] = []
    out_fragment: list[float | None] = []
    out_analogue: list[float | None] = []
    out_lib_cos: list[float] = []
    out_lib_spec: list[int] = []
    out_prom: list[bool] = []
    out_source: list[str] = []
    out_sim: list[float] = []

    n_written_by_mol = np.zeros(n_mol, dtype=np.int64)
    n_regio_emitted_top25 = 0
    n_regio_emitted_all = 0
    mols_with_regio_top25 = 0

    for mi in range(n_mol):
        mid = molecules[mi]
        merged_m = merge_molecule_candidates(
            known_by_mol[mi],
            novel_by_mol.get(mi, []),
            kmax=kmax,
            protect_top_m=protect_m,
            gate_anchor=gate_anchor,
            gate_margin=gate_margin,
            insert_mode=insert_mode,
            route_weight=w_route,
            keep=keep,
        )
        n_written_by_mol[mi] = len(merged_m)
        m_reg25 = 0
        for rk_i, row in enumerate(merged_m, start=1):
            out_mids.append(mid)
            out_ranks.append(rk_i)
            out_keys.append(row["key"])
            out_smis.append(row["smiles"])
            out_fks.append(int(row["formula_key"]))
            out_franks.append(int(row["formula_rank"]))
            out_scores.append(float(row["score"]))
            out_priors.append(float(row["prior"]))
            out_formula.append(float(row["formula"]))
            out_spectral.append(row["spectral"])
            out_fragment.append(row["fragment"])
            out_analogue.append(row["analogue"])
            out_lib_cos.append(float(row["library_cosine"]))
            out_lib_spec.append(int(row["library_spectra"]))
            out_prom.append(bool(row["promoted"]))
            out_source.append(str(row["source"]))
            out_sim.append(float(row["simulated"]))
            if row["source"] == REGIO_SOURCE:
                n_regio_emitted_all += 1
                if rk_i <= fusion.MAX_GUESSES:
                    n_regio_emitted_top25 += 1
                    m_reg25 += 1
        if m_reg25 > 0:
            mols_with_regio_top25 += 1

    ranked = pa.table(
        {
            "molecule_id": pa.array(out_mids, pa.string()),
            "rank": pa.array(np.array(out_ranks, dtype=np.int32)),
            "key": pa.array(out_keys, pa.string()),
            "smiles": pa.array(out_smis, pa.string()),
            "formula_key": pa.array(np.array(out_fks, dtype=np.uint64), pa.uint64()),
            "formula_rank": pa.array(np.array(out_franks, dtype=np.int32)),
            "score": pa.array(np.array(out_scores, dtype=np.float64)),
            "prior": pa.array(np.array(out_priors, dtype=np.float64)),
            "formula": pa.array(np.array(out_formula, dtype=np.float64)),
            "spectral": pa.nulls(len(out_mids), pa.float64()) if s["spectral"] is None else pa.array(out_spectral, pa.float64(), from_pandas=True),
            "fragment": pa.nulls(len(out_mids), pa.float64()) if s["fragment"] is None else pa.array(out_fragment, pa.float64()),
            "analogue": pa.nulls(len(out_mids), pa.float64()) if s["analogue"] is None else pa.array(out_analogue, pa.float64()),
            "library_cosine": pa.array(np.array(out_lib_cos, dtype=np.float64), pa.float64(), from_pandas=True),
            "library_spectra": pa.array(np.array(out_lib_spec, dtype=np.int32)),
            "promoted": pa.array(out_prom, pa.bool_()),
            "source": pa.array(out_source, pa.string()),
            "simulated": pa.array(np.array(out_sim, dtype=np.float64), pa.float64(), from_pandas=True),
        },
        schema=fusion.RANKED_SCHEMA,
    )
    if ranked.column("smiles").null_count:
        raise RuntimeError("a kept candidate has no SMILES")
    pq.write_table(ranked, out / "ranked.parquet", compression="zstd")
    write_ranked_s = round(time.time() - t_w0, 1)

    n_cand = np.bincount(mol, minlength=n_mol)
    n_ref = np.bincount(mol, weights=np.isfinite(library), minlength=n_mol).astype(np.int64)
    n_prom = np.bincount(mol, weights=promoted, minlength=n_mol).astype(np.int64)
    n_spec = np.bincount(spec["mol"], minlength=n_mol)
    pos = {m: i for i, m in enumerate(molecules)}
    mt_rows = []
    for r in mols.itertuples(index=False):
        i = pos[r.molecule_id]
        n_w = int(n_written_by_mol[i])
        ranked_ = n_w > 0
        mt_rows.append({
            "molecule_id": r.molecule_id,
            "isomer_status": r.status,
            "status": "ranked" if ranked_ else "fallback",
            "n_spectra": int(n_spec[i]),
            "n_candidates": int(n_cand[i]),
            "n_with_reference": int(n_ref[i]),
            "n_promoted": int(n_prom[i]),
            "n_guesses": int(min(n_w, fusion.MAX_GUESSES)) if ranked_ else 1,
        })
    mt = pa.Table.from_pylist(mt_rows, schema=fusion.MOLECULE_SCHEMA)
    pq.write_table(mt, out / "molecules.parquet", compression="zstd")

    regio_info = {
        "enabled": True,
        "version": RG.VERSION,
        "index_dir": str(index_dir) if index_dir is not None else None,
        "k_seeds": k_seeds,
        "m_gen": m_gen,
        "kmax": kmax,
        "protect_top_m": protect_m,
        "gate_anchor": gate_anchor,
        "gate_margin": gate_margin,
        "insert_mode": insert_mode,
        "route_weight": w_route,
        "prefilter_route_weight": pf_w_route,
        "cap_per_mol": cap_per_mol,
        "workers": eff_workers,
        "molecules_seeded": len(batch_items),
        "stage1_generated": int(n_stage1_total),
        "stage2_retained": int(n_ret),
        "emitted_in_ranked": int(n_regio_emitted_all),
        "emitted_in_top25": int(n_regio_emitted_top25),
        "molecules_with_regio_in_top25": int(mols_with_regio_top25),
        "timing_s": {
            "stage1_generate": dt_gen,
            "stage1_prefilter_ranker": dt_pf_rk,
            "stage1_verify_exact_keys": dt_verify,
            "stage2_live_score": dt_s2,
            "total": round(time.time() - t0, 2),
        },
    }
    log(
        f"  regio_gen merged: {n_regio_emitted_top25:,} novel regioisomers placed in Top-25 across "
        f"{mols_with_regio_top25:,}/{n_mol:,} molecules ({regio_info['timing_s']['total']} s)"
    )
    return ranked, mt, n_prom, regio_info, write_ranked_s
