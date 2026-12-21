"""Zero-Prior Variance-Locked Spectral Combiner v2 (Wave D).

Self-contained pure-NumPy runtime module (ZERO imports from `pipeline.results.*` or `legacy-pipeline`,
ZERO torch/pickle dependencies — safe to bundle directly into Kaggle offline `code.zip`).

Scientific design & hard invariants (honoring all public leaderboard lessons):
  1. ZERO database-prior or identity features: operates STRICTLY over pure-spectral channels
     (`ALLOWED_CHANNELS`: `ranker`, `glacier`, `flare_v1`, `flare_v2`, `iceberg`, `frag_loss_ana`,
     `subformula_ranker`).
     Every database prior (`a * formula_llr`, `prior`, `pop`, `np_annotated`, `np_pubchem_only`,
     `npflag`, `npobt`, `q=1/3`) and hard `S5` library promotion (`fragment_max/entropy`) remain
     100% FROZEN and untouched.
  2. EXACT 0% spectral-weight shrinkage: dev-locked variance renormalization enforces
     `mean_m std(new_spectral_m) == mean_m std(baseline_spectral_m)` so spectral evidence never
     shrinks relative to database priors.
  3. Two low-DOF, overfit-proof combiner families:
     - `linear_vp`: global non-negative weights over standardized pure-spectral channels + single
       variance-preserving `global_renorm` (~4-6 scalar parameters).
     - `context_vp`: L2-regularized (shrunk toward `linear_vp` global weights) non-negative weights
       per spectrum-only adduct regime (`pos_mh`, `pos_na_k`, `pos_other`, `neg_mh`, `neg_other`),
       with per-regime + global exact 0% variance lock.
  4. NaN-safe missing-channel routing:
     - Individual missing/unsimulable candidates within an otherwise scored molecule take that
       molecule's minimum finite value of that channel (conservative fallback).
     - Molecules missing an entire simulator (e.g., `[M+Na]+` without GLACIER) drop that channel
       and apply a dev-locked correlation-aware variance factor so total spectral std stays locked.
  5. Shortlist-mean preservation (`preserve_shortlist_mean=True`): adds a per-molecule scalar shift
     matching the baseline shortlist spectral mean, preserving within-shortlist ordering identically
     while protecting the shortlist-vs-non-shortlist score boundary.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from clean.adducts import norm_adduct

FORMAT_VERSION = "spectral_combiner_v2/v1"
FAMILIES: tuple[str, ...] = ("linear_vp", "context_vp")
ALLOWED_CHANNELS: tuple[str, ...] = (
    "ranker",
    "glacier",
    "flare_v1",
    "flare_v2",
    "iceberg",
    "frag_loss_ana",
    "subformula_ranker",
)
ALLOWED_CHANNEL_SET: frozenset[str] = frozenset(ALLOWED_CHANNELS)
REGIMES: tuple[str, ...] = ("pos_mh", "pos_na_k", "pos_other", "neg_mh", "neg_other")
REGIME_SET: frozenset[str] = frozenset(REGIMES)
ADDUCT_WEIGHT_PRESETS: tuple[str, ...] = ("legacy", "formate_equal", "multi_adduct")
FLARE_MODES: tuple[str, ...] = ("combined", "maxsim")

NA_K_ADDUCTS: frozenset[str] = frozenset({"[M+Na]+", "[M+K]+"})


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _parse_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} {val!r}: boolean is not allowed")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} {val!r}: must be a finite float") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} {val!r}: must be a finite float")
    return out


# ---------------------------------------------------------------------------------------------------
# Spectrum-only regime classification (ZERO candidate/database/identity features)
# ---------------------------------------------------------------------------------------------------

def classify_regime(adducts: Iterable[str | None]) -> str:
    """Classify one molecule strictly from its normalized query spectrum adduct strings.

    Deterministic 5-regime partition:
      1. `pos_mh`    : molecule has `[M+H]+` (positive protonated, incl. dual-mode with `[M+H]+`)
      2. `neg_mh`    : molecule has `[M-H]-` (and no `[M+H]+`; native neg GLACIER)
      3. `pos_na_k`  : all observed adducts are in `{[M+Na]+, [M+K]+}` (GLACIER absent)
      4. `pos_other` : positive-mode molecule without `[M+H]+` and not purely Na/K
                       (e.g., `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`)
      5. `neg_other` : negative-mode molecule without `[M-H]-`
                       (e.g., `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`)
    Fallback when a molecule has no recognized adduct string: `pos_mh`.
    """
    ads: set[str] = set()
    for raw in adducts:
        if raw is None:
            continue
        s = str(raw).strip()
        if not s:
            continue
        na = norm_adduct(s)
        ads.add(na if na else s)
    if not ads:
        return "pos_mh"
    if "[M+H]+" in ads:
        return "pos_mh"
    if "[M-H]-" in ads:
        return "neg_mh"
    if ads <= NA_K_ADDUCTS:
        return "pos_na_k"
    if any(a.endswith("+") for a in ads):
        return "pos_other"
    if any(a.endswith("-") for a in ads):
        return "neg_other"
    return "pos_mh"


def molecule_regimes_from_spectra(spectra: Mapping[str, Any], n_molecules: int) -> list[str]:
    """Return length-`n_molecules` list of regime strings strictly from `spectra['mol']` & `spectra['adduct']`."""
    smol = np.asarray(spectra["mol"], dtype=np.int64)
    adducts = spectra["adduct"]
    by_mol: list[list[str]] = [[] for _ in range(int(n_molecules))]
    for m_i, a in zip(smol.tolist(), adducts):
        if 0 <= m_i < n_molecules:
            by_mol[m_i].append(a)
    return [classify_regime(ads) for ads in by_mol]


# ---------------------------------------------------------------------------------------------------
# Config validation, serialization, and SHA-256 provenance
# ---------------------------------------------------------------------------------------------------

def validate_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate a Spectral Combiner v2 JSON artifact (enforcing zero-prior allowlist & finite weights)."""
    if not isinstance(cfg, Mapping):
        raise ValueError("combiner_v2 config must be a JSON object")
    ver = str(cfg.get("format_version", ""))
    if ver != FORMAT_VERSION:
        raise ValueError(f"unsupported combiner_v2 format_version {ver!r} (expected {FORMAT_VERSION!r})")
    family = str(cfg.get("family", ""))
    if family not in FAMILIES:
        raise ValueError(f"unsupported combiner_v2 family {family!r} (one of {FAMILIES})")

    raw_channels = cfg.get("channels")
    if not isinstance(raw_channels, list) or not raw_channels:
        raise ValueError("combiner_v2 'channels' must be a non-empty list")
    channels = [str(c) for c in raw_channels]
    if len(set(channels)) != len(channels):
        raise ValueError(f"combiner_v2 'channels' contains duplicates: {channels}")
    bad_ch = [c for c in channels if c not in ALLOWED_CHANNEL_SET]
    if bad_ch:
        raise ValueError(
            f"combiner_v2 strictly forbids non-spectral / unknown channel(s) {bad_ch}; "
            f"allowed pure-spectral channels: {ALLOWED_CHANNELS}"
        )

    raw_scales = cfg.get("channel_scales")
    if not isinstance(raw_scales, Mapping):
        raise ValueError("combiner_v2 missing 'channel_scales' dict")
    channel_scales: dict[str, float] = {}
    for ch in channels:
        if ch not in raw_scales:
            raise ValueError(f"combiner_v2 'channel_scales' missing channel {ch!r}")
        sc = _parse_finite_float(raw_scales[ch], f"channel_scales[{ch!r}]")
        if sc <= 0.0:
            raise ValueError(f"channel_scales[{ch!r}]={sc} must be > 0")
        channel_scales[ch] = sc

    target_std = _parse_finite_float(cfg.get("target_spectral_std"), "target_spectral_std")
    if target_std <= 0.0:
        raise ValueError(f"target_spectral_std={target_std} must be > 0")

    def _check_weights(raw_w: Any, label: str) -> dict[str, float]:
        if not isinstance(raw_w, Mapping):
            raise ValueError(f"{label} must be a dict mapping channel -> weight")
        extra_k = [str(k) for k in raw_w if str(k) not in set(channels)]
        if extra_k:
            raise ValueError(f"{label} has unexpected channel(s) not in channels: {extra_k}")
        out_w: dict[str, float] = {}
        total_w = 0.0
        for ch in channels:
            wv = _parse_finite_float(raw_w.get(ch, 0.0), f"{label}[{ch!r}]")
            if wv < 0.0:
                raise ValueError(f"{label}[{ch!r}]={wv} must be >= 0 (non-negative spectral weights)")
            out_w[ch] = wv
            total_w += wv
        if total_w <= 0.0:
            raise ValueError(f"{label} has zero total weight")
        return out_w

    global_weights = _check_weights(cfg.get("global_weights"), "global_weights")
    global_renorm = _parse_finite_float(cfg.get("global_renorm"), "global_renorm")
    if global_renorm <= 0.0:
        raise ValueError(f"global_renorm={global_renorm} must be > 0")

    raw_rw = cfg.get("regime_weights")
    raw_rr = cfg.get("regime_renorm")
    regime_weights: dict[str, dict[str, float]] = {}
    regime_renorm: dict[str, float] = {}
    if family == "linear_vp":
        for r in REGIMES:
            regime_weights[r] = _check_weights(raw_rw[r], f"regime_weights[{r!r}]") if isinstance(raw_rw, Mapping) and r in raw_rw else dict(global_weights)
            rr_val = _parse_finite_float(raw_rr[r], f"regime_renorm[{r!r}]") if isinstance(raw_rr, Mapping) and r in raw_rr else global_renorm
            if rr_val <= 0.0:
                raise ValueError(f"regime_renorm[{r!r}]={rr_val} must be > 0")
            regime_renorm[r] = rr_val
    else:
        if not isinstance(raw_rw, Mapping) or not isinstance(raw_rr, Mapping):
            raise ValueError("context_vp requires 'regime_weights' and 'regime_renorm' dicts")
        for r in REGIMES:
            if r not in raw_rw:
                raise ValueError(f"context_vp 'regime_weights' missing regime {r!r}")
            if r not in raw_rr:
                raise ValueError(f"context_vp 'regime_renorm' missing regime {r!r}")
            regime_weights[r] = _check_weights(raw_rw[r], f"regime_weights[{r!r}]")
            rr_val = _parse_finite_float(raw_rr[r], f"regime_renorm[{r!r}]")
            if rr_val <= 0.0:
                raise ValueError(f"regime_renorm[{r!r}]={rr_val} must be > 0")
            regime_renorm[r] = rr_val

    k = len(channels)
    raw_corr = cfg.get("channel_corr")
    if raw_corr is None:
        corr = np.eye(k, dtype=np.float64)
    else:
        corr = np.asarray(raw_corr, dtype=np.float64)
        if corr.shape != (k, k) or not np.isfinite(corr).all():
            raise ValueError(f"channel_corr must be a finite ({k}, {k}) matrix, got shape {corr.shape}")
        if np.max(np.abs(corr - corr.T)) > 1e-4:
            raise ValueError("channel_corr must be symmetric")
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        corr = np.clip(corr, -1.0, 1.0)

    iceberg_bf = bool(cfg.get("iceberg_backfill_into_glacier", False))
    iceberg_bf_scale = _parse_finite_float(cfg.get("iceberg_backfill_scale", 1.0), "iceberg_backfill_scale")
    if iceberg_bf_scale <= 0.0:
        raise ValueError(f"iceberg_backfill_scale={iceberg_bf_scale} must be > 0")
    aprior_w = _parse_finite_float(cfg.get("aprior_weight", 0.0), "aprior_weight")
    if aprior_w < 0.0:
        raise ValueError(f"aprior_weight={aprior_w} must be >= 0")

    ch_set = set(channels)
    raw_fl_mode = cfg.get("flare_mode")
    raw_fl1_aw = cfg.get("flare_v1_adduct_weights")
    raw_fl2_aw = cfg.get("flare_v2_adduct_weights")
    if "flare_v1" in ch_set or "flare_v2" in ch_set:
        if raw_fl_mode is None or str(raw_fl_mode) not in FLARE_MODES:
            raise ValueError(
                f"combiner_v2 requires valid 'flare_mode' in {FLARE_MODES} when FLARE channels are present (got {raw_fl_mode!r})"
            )
        flare_mode_val = str(raw_fl_mode)
    else:
        flare_mode_val = str(raw_fl_mode) if raw_fl_mode is not None else "combined"
        if flare_mode_val not in FLARE_MODES:
            raise ValueError(f"combiner_v2 invalid 'flare_mode' {flare_mode_val!r} (one of {FLARE_MODES})")

    if "flare_v1" in ch_set:
        if raw_fl1_aw is None or str(raw_fl1_aw) not in ADDUCT_WEIGHT_PRESETS:
            raise ValueError(
                f"combiner_v2 requires explicit 'flare_v1_adduct_weights' in {ADDUCT_WEIGHT_PRESETS} "
                f"when 'flare_v1' is in channels (got {raw_fl1_aw!r})"
            )
        fl1_aw_val: str | None = str(raw_fl1_aw)
    else:
        fl1_aw_val = str(raw_fl1_aw) if raw_fl1_aw is not None else None
        if fl1_aw_val is not None and fl1_aw_val not in ADDUCT_WEIGHT_PRESETS:
            raise ValueError(f"combiner_v2 invalid 'flare_v1_adduct_weights' {fl1_aw_val!r}")

    if "flare_v2" in ch_set:
        if raw_fl2_aw is None or str(raw_fl2_aw) not in ADDUCT_WEIGHT_PRESETS:
            raise ValueError(
                f"combiner_v2 requires explicit 'flare_v2_adduct_weights' in {ADDUCT_WEIGHT_PRESETS} "
                f"when 'flare_v2' is in channels (got {raw_fl2_aw!r})"
            )
        fl2_aw_val: str | None = str(raw_fl2_aw)
    else:
        fl2_aw_val = str(raw_fl2_aw) if raw_fl2_aw is not None else None
        if fl2_aw_val is not None and fl2_aw_val not in ADDUCT_WEIGHT_PRESETS:
            raise ValueError(f"combiner_v2 invalid 'flare_v2_adduct_weights' {fl2_aw_val!r}")

    return {
        "format_version": FORMAT_VERSION,
        "family": family,
        "channels": channels,
        "channel_scales": channel_scales,
        "channel_corr": corr.tolist(),
        "target_spectral_std": target_std,
        "global_weights": global_weights,
        "global_renorm": global_renorm,
        "regime_weights": regime_weights,
        "regime_renorm": regime_renorm,
        "preserve_shortlist_mean": bool(cfg.get("preserve_shortlist_mean", True)),
        "iceberg_backfill_into_glacier": iceberg_bf,
        "iceberg_backfill_scale": iceberg_bf_scale,
        "aprior_weight": aprior_w,
        "flare_mode": flare_mode_val,
        "flare_v1_adduct_weights": fl1_aw_val,
        "flare_v2_adduct_weights": fl2_aw_val,
        "provenance": dict(cfg.get("provenance") or {}),
    }


def save_config(cfg: Mapping[str, Any], path: str | Path) -> str:
    """Validate and atomically write a `combiner_v2.json` artifact; return its SHA-256."""
    clean = validate_config(cfg)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(clean, indent=2) + "\n")
    tmp.replace(p)
    return file_sha256(p)


def load_config(path: str | Path, *, expected_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    """Load, SHA-256 verify (when requested), and strictly validate a `combiner_v2.json` artifact."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: spectral_combiner_v2 JSON artifact does not exist")
    digest = file_sha256(p)
    if expected_sha256 is not None and digest != str(expected_sha256):
        raise RuntimeError(
            f"{p}: spectral_combiner_v2 SHA-256 mismatch ({digest[:12]}... != expected {str(expected_sha256)[:12]}...)"
        )
    raw = json.loads(p.read_text())
    return validate_config(raw), digest


# ---------------------------------------------------------------------------------------------------
# Within-molecule statistics & exact 0% spectral-weight shrinkage variance locking
# ---------------------------------------------------------------------------------------------------

def per_molecule_std(
    values: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
) -> np.ndarray:
    """Compute sample std (`ddof=1`, matching `pandas.Series.std()`) per molecule over finite shortlist rows.

    Returns length-`n_molecules` float64 array (`NaN` for molecules with < 2 finite values).
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    fin = np.isfinite(v)
    out = np.full(int(n_molecules), np.nan, dtype=np.float64)
    if not fin.any():
        return out
    mf = m[fin]
    vf = v[fin]
    cnt = np.bincount(mf, minlength=n_molecules).astype(np.int64)
    valid = cnt >= 2
    if not valid.any():
        return out
    mean = np.zeros(n_molecules, dtype=np.float64)
    mean[valid] = np.bincount(mf, weights=vf, minlength=n_molecules)[valid] / cnt[valid]
    diff = vf - mean[mf]
    ssq = np.bincount(mf, weights=diff * diff, minlength=n_molecules)
    out[valid] = np.sqrt(np.maximum(ssq[valid] / (cnt[valid] - 1), 0.0))
    return out


def mean_within_mol_std(
    values: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
    valid_mol_mask: np.ndarray | None = None,
) -> float:
    """Mean within-molecule shortlist std across eligible molecules (exact match to `groupby('molecule_id').std().mean()`)."""
    stds = per_molecule_std(values, mol_short, n_molecules)
    ok = np.isfinite(stds)
    if valid_mol_mask is not None:
        ok = ok & np.asarray(valid_mol_mask, dtype=bool)
    if not ok.any():
        return float("nan")
    return float(np.mean(stds[ok]))


def fill_channel_within_mol_min(
    values: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Conservative within-molecule NaN fill matching `blend_shortlist_cosines`:

    - Molecules with `>= 1` finite value: missing rows take that molecule's minimum finite value.
    - Molecules with `0` finite values: stay `0.0` in filled array, marked `False` in `mol_has_channel`.
    Returns `(filled_values, mol_has_channel)`.
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    fin = np.isfinite(v)
    cnt = np.bincount(m[fin], minlength=n_molecules) if fin.any() else np.zeros(n_molecules, dtype=np.int64)
    mol_has = cnt > 0
    out = np.zeros(len(v), dtype=np.float64)
    if not fin.any():
        return out, mol_has
    out[fin] = v[fin]
    need_fill = mol_has[m] & (~fin)
    if need_fill.any():
        min_v = np.full(n_molecules, np.inf, dtype=np.float64)
        np.minimum.at(min_v, m[fin], v[fin])
        out[need_fill] = min_v[m[need_fill]]
    return out, mol_has


def prepare_glacier_with_backfill(
    glacier_short: np.ndarray,
    iceberg_short: np.ndarray | None,
    *,
    backfill: bool,
    backfill_scale: float = 1.0,
) -> np.ndarray:
    """Optionally fill NaN GLACIER shortlist rows using variance-scaled ICEBERG similarity."""
    g = np.asarray(glacier_short, dtype=np.float64).copy()
    if not backfill or iceberg_short is None:
        return g
    ice = np.asarray(iceberg_short, dtype=np.float64)
    if len(ice) != len(g):
        raise ValueError(f"iceberg_short length {len(ice)} != glacier_short length {len(g)}")
    bf_mask = (~np.isfinite(g)) & np.isfinite(ice)
    if bf_mask.any():
        g[bf_mask] = float(backfill_scale) * ice[bf_mask]
    return g


def compute_channel_stats(
    mol_short: np.ndarray,
    n_molecules: int,
    channels: list[str],
    channel_values: Mapping[str, np.ndarray],
    valid_mol_mask: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute dev-locked `channel_scales` (mean within-mol std) and pooled within-mol correlation matrix."""
    m = np.asarray(mol_short, dtype=np.int64)
    k = len(channels)
    scales: dict[str, float] = {}
    centered: list[np.ndarray] = []
    has_list: list[np.ndarray] = []
    row_valid = np.ones(len(m), dtype=bool) if valid_mol_mask is None else np.asarray(valid_mol_mask, dtype=bool)[m]

    for ch in channels:
        if ch not in ALLOWED_CHANNEL_SET:
            raise ValueError(f"forbidden channel {ch!r}")
        arr = np.asarray(channel_values[ch], dtype=np.float64)
        filled, mol_has = fill_channel_within_mol_min(arr, m, n_molecules)
        sc = mean_within_mol_std(filled, m, n_molecules, valid_mol_mask=(mol_has if valid_mol_mask is None else (mol_has & valid_mol_mask)))
        if not np.isfinite(sc) or sc <= 1e-12:
            sc = 1.0
        scales[ch] = float(sc)
        # Center within molecule for correlation matrix estimation
        cnt = np.bincount(m, minlength=n_molecules).astype(np.float64)
        mean = np.bincount(m, weights=filled, minlength=n_molecules) / np.maximum(cnt, 1.0)
        z_c = (filled - mean[m]) / sc
        centered.append(z_c)
        has_list.append(mol_has[m] & row_valid)

    corr = np.eye(k, dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            ok = has_list[i] & has_list[j]
            if int(ok.sum()) >= 10:
                xi = centered[i][ok]
                xj = centered[j][ok]
                ni = float(np.linalg.norm(xi))
                nj = float(np.linalg.norm(xj))
                if ni > 1e-12 and nj > 1e-12:
                    c_ij = float(np.clip(np.dot(xi, xj) / (ni * nj), -0.99, 0.99))
                    corr[i, j] = corr[j, i] = c_ij
    # Ensure PSD by tiny eigenvalue floor if needed
    eigvals, eigvecs = np.linalg.eigh(corr)
    if float(eigvals.min()) < 1e-4:
        eigvals = np.maximum(eigvals, 1e-4)
        corr = (eigvecs * eigvals) @ eigvecs.T
        d = np.sqrt(np.maximum(np.diag(corr), 1e-12))
        corr = corr / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
    return scales, corr


def _raw_combine_unscaled(
    channels: list[str],
    z_mat: np.ndarray,
    mol_has_mat: np.ndarray,
    mol_short: np.ndarray,
    regimes: list[str],
    regime_weights: Mapping[str, Mapping[str, float]],
    regime_renorm: Mapping[str, float],
    corr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-row variance-locked spectral score BEFORE shortlist-mean shift.

    Returns `(raw_scores, mol_scored_mask, mol_had_missing_channel_mask)`.
    """
    n_short = len(mol_short)
    n_mol = len(regimes)
    k = len(channels)
    w_by_mol = np.zeros((n_mol, k), dtype=np.float64)
    renorm_by_mol = np.ones(n_mol, dtype=np.float64)
    for mi, r in enumerate(regimes):
        rw = regime_weights[r]
        for ci, ch in enumerate(channels):
            w_by_mol[mi, ci] = float(rw[ch])
        renorm_by_mol[mi] = float(regime_renorm[r])

    # Active weights per molecule (zero out channels with no finite values for that molecule)
    active = mol_has_mat & (w_by_mol > 0.0)
    w_act = np.where(active, w_by_mol, 0.0)
    mol_scored = w_act.sum(axis=1) > 0.0
    missing_any = (w_by_mol > 0.0) & (~mol_has_mat)
    mol_missing_ch = mol_scored & missing_any.any(axis=1)

    # Correlation-aware variance correction for molecules missing >=1 positive-weight channel
    eff_renorm = renorm_by_mol.copy()
    if mol_missing_ch.any():
        for mi in np.flatnonzero(mol_missing_ch):
            wf = w_by_mol[mi]
            wa = w_act[mi]
            v_full = float(wf @ corr @ wf)
            v_act = float(wa @ corr @ wa)
            if v_full > 1e-12 and v_act > 1e-12:
                mult = math.sqrt(v_full / v_act)
                mult = min(max(mult, 0.5), 3.0)
                eff_renorm[mi] = renorm_by_mol[mi] * mult

    eff_w = w_act * eff_renorm[:, None]  # (n_mol, k)
    if n_short == 0:
        return np.zeros(0, dtype=np.float64), mol_scored, mol_missing_ch
    raw = np.einsum("ij,ij->i", z_mat, eff_w[mol_short], optimize=True)
    return raw, mol_scored, mol_missing_ch


def apply_combiner(
    cfg: Mapping[str, Any],
    mol: np.ndarray,
    short: np.ndarray,
    n_molecules: int,
    channel_values: Mapping[str, np.ndarray],
    base_spectral_short: np.ndarray,
    regimes: list[str],
    *,
    without_cosine: np.ndarray | None = None,
    aprior_short: np.ndarray | None = None,
    aprior_weight_override: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply validated Zero-Prior Variance-Locked Spectral Combiner v2 to shortlisted rows.

    Parameters
    ----------
    cfg : validated `combiner_v2.json` dict.
    mol : `(n_all,)` int64 molecule codes.
    short : `(n_short,)` int64 shortlisted row indices.
    n_molecules : total number of molecules.
    channel_values : dict mapping channel name -> `(n_short,)` float64 raw channel values.
        Missing channels (not in `channel_values` or `None`) are treated as all-NaN (gracefully
        dropped with variance renormalization).
    base_spectral_short : `(n_short,)` float64 baseline spectral contribution on shortlist
        (used for `preserve_shortlist_mean` boundary alignment and shrinkage telemetry).
    regimes : length-`n_molecules` list of spectrum-only regime strings (`REGIMES`).
    without_cosine : optional `(n_molecules,)` bool mask; molecules without cosines keep `base_spectral_short`.
    aprior_short : optional `(n_short,)` shortlist-centered APRIOR log-likelihood values.
    aprior_weight_override : optional explicit weight >= 0 overriding `cfg['aprior_weight']`.

    Returns
    -------
    `(new_spectral_short, stats)` where `new_spectral_short` has shape `(n_short,)` float64.
    """
    clean = validate_config(cfg)
    mol_arr = np.asarray(mol, dtype=np.int64)
    short_arr = np.asarray(short, dtype=np.int64)
    n_short = int(len(short_arr))
    base_sp = np.asarray(base_spectral_short, dtype=np.float64)
    if len(base_sp) != n_short:
        raise ValueError(f"base_spectral_short length {len(base_sp)} != len(short) {n_short}")
    if len(regimes) != int(n_molecules):
        raise ValueError(f"regimes length {len(regimes)} != n_molecules {n_molecules}")
    bad_r = [r for r in set(regimes) if r not in REGIME_SET]
    if bad_r:
        raise ValueError(f"unknown regime(s) {bad_r}; expected subset of {REGIMES}")

    if n_short == 0:
        return np.zeros(0, dtype=np.float64), {
            "family": clean["family"],
            "channels": list(clean["channels"]),
            "shortlist_rows": 0,
            "molecules_combined": 0,
            "molecules_fallback_base": 0,
            "molecules_missing_channel": 0,
            "mean_std_base": None,
            "mean_std_new": None,
            "shrinkage_pct": 0.0,
            "aprior_weight": 0.0,
            "regime_counts": {},
        }

    s_mol = mol_arr[short_arr]
    channels = clean["channels"]
    scales = clean["channel_scales"]
    corr = np.asarray(clean["channel_corr"], dtype=np.float64)
    k = len(channels)

    # Optional ICEBERG -> GLACIER NaN backfill inside the single shared code path
    ch_map = dict(channel_values)
    if clean["iceberg_backfill_into_glacier"] and "glacier" in ch_map and ch_map["glacier"] is not None:
        ice_src = ch_map.get("iceberg")
        if ice_src is not None:
            ch_map["glacier"] = prepare_glacier_with_backfill(
                ch_map["glacier"],
                ice_src,
                backfill=True,
                backfill_scale=clean["iceberg_backfill_scale"],
            )

    z_mat = np.zeros((n_short, k), dtype=np.float64)
    mol_has_mat = np.zeros((n_molecules, k), dtype=bool)
    for ci, ch in enumerate(channels):
        raw_arr = ch_map.get(ch)
        if raw_arr is None:
            continue
        arr = np.asarray(raw_arr, dtype=np.float64)
        if len(arr) != n_short:
            raise ValueError(f"channel {ch!r} length {len(arr)} != len(short) {n_short}")
        filled, mol_has = fill_channel_within_mol_min(arr, s_mol, n_molecules)
        z_mat[:, ci] = filled / float(scales[ch])
        mol_has_mat[:, ci] = mol_has

    raw_new, mol_scored, mol_missing_ch = _raw_combine_unscaled(
        channels,
        z_mat,
        mol_has_mat,
        s_mol,
        regimes,
        clean["regime_weights"],
        clean["regime_renorm"],
        corr,
    )

    mol_has_sl = np.bincount(s_mol, minlength=n_molecules) > 0
    mol_ok = np.ones(n_molecules, dtype=bool) if without_cosine is None else (~np.asarray(without_cosine, dtype=bool))
    mol_apply = mol_has_sl & mol_ok & mol_scored
    apply_mask = mol_apply[s_mol]

    out = base_sp.copy()
    if apply_mask.any():
        am_mol = s_mol[apply_mask]
        am_raw = raw_new[apply_mask]
        am_base = base_sp[apply_mask]
        if clean["preserve_shortlist_mean"]:
            cnt = np.bincount(am_mol, minlength=n_molecules)
            denom = np.maximum(cnt, 1).astype(np.float64)
            mean_base = np.bincount(am_mol, weights=np.nan_to_num(am_base, nan=0.0), minlength=n_molecules) / denom
            mean_raw = np.bincount(am_mol, weights=am_raw, minlength=n_molecules) / denom
            shift = mean_base - mean_raw
            new_vals = am_raw + shift[am_mol]
        else:
            new_vals = am_raw
        if not np.isfinite(new_vals).all():
            raise RuntimeError("spectral_combiner_v2 produced non-finite values")
        out[apply_mask] = new_vals

    # Optional additive shortlist-centered APRIOR term (strictly separate from pure-spectral variance lock!)
    ap_w = float(clean["aprior_weight"]) if aprior_weight_override is None else _parse_finite_float(aprior_weight_override, "aprior_weight_override")
    if ap_w < 0.0:
        raise ValueError(f"aprior_weight {ap_w} must be >= 0")
    ap_applied_rows = 0
    if aprior_short is not None and ap_w > 0.0:
        ap_arr = np.asarray(aprior_short, dtype=np.float64)
        if len(ap_arr) != n_short:
            raise ValueError(f"aprior_short length {len(ap_arr)} != len(short) {n_short}")
        ap_clean = np.where(np.isfinite(ap_arr), ap_arr, 0.0)
        out[apply_mask] = out[apply_mask] + ap_w * ap_clean[apply_mask]
        ap_applied_rows = int(apply_mask.sum())

    # Telemetry: empirical within-mol std BEFORE APRIOR (pure-spectral shrinkage check!)
    std_base = mean_within_mol_std(base_sp, s_mol, n_molecules, valid_mol_mask=mol_apply)
    std_new_spectral = mean_within_mol_std(
        out - (ap_w * np.where(np.isfinite(aprior_short), aprior_short, 0.0) if (aprior_short is not None and ap_w > 0.0) else 0.0),
        s_mol,
        n_molecules,
        valid_mol_mask=mol_apply,
    )
    shrink_pct = (
        round(100.0 * (1.0 - std_new_spectral / std_base), 4)
        if (np.isfinite(std_base) and std_base > 0.0 and np.isfinite(std_new_spectral))
        else 0.0
    )
    reg_counts: dict[str, int] = {}
    for mi in np.flatnonzero(mol_has_sl):
        r = regimes[int(mi)]
        reg_counts[r] = reg_counts.get(r, 0) + 1

    stats = {
        "family": clean["family"],
        "channels": list(channels),
        "shortlist_rows": n_short,
        "molecules_combined": int(mol_apply.sum()),
        "molecules_fallback_base": int((mol_has_sl & (~mol_apply)).sum()),
        "molecules_missing_channel": int((mol_apply & mol_missing_ch).sum()),
        "mean_std_base": round(std_base, 6) if np.isfinite(std_base) else None,
        "mean_std_new": round(std_new_spectral, 6) if np.isfinite(std_new_spectral) else None,
        "shrinkage_pct": shrink_pct,
        "aprior_weight": ap_w,
        "aprior_rows": ap_applied_rows,
        "regime_counts": reg_counts,
    }
    return out, stats


# ---------------------------------------------------------------------------------------------------
# Low-DOF, zero-prior, exact variance-locked fitting (`linear_vp` & `context_vp`)
# ---------------------------------------------------------------------------------------------------

def _precompute_mol_groups(
    mol_short: np.ndarray,
    is_answer_short: np.ndarray,
    mol_weights: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Group shortlisted row indices by molecule for molecules that have at least one answer in the shortlist."""
    m = np.asarray(mol_short, dtype=np.int64)
    ans = np.asarray(is_answer_short, dtype=bool)
    mw = np.asarray(mol_weights, dtype=np.float64)
    order = np.argsort(m, kind="stable")
    ms = m[order]
    seg = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1]])
    ends = np.r_[seg[1:], len(order)]

    grp_rows: list[np.ndarray] = []
    grp_ans: list[np.ndarray] = []
    grp_w: list[float] = []
    for a, b in zip(seg.tolist(), ends.tolist()):
        rr = order[a:b]
        mi = int(ms[a])
        if mw[mi] <= 0.0 or len(rr) < 2:
            continue
        a_local = np.flatnonzero(ans[rr])
        if len(a_local) == 0 or len(a_local) == len(rr):
            continue
        grp_rows.append(rr)
        grp_ans.append(a_local)
        grp_w.append(float(mw[mi]))
    w_arr = np.asarray(grp_w, dtype=np.float64)
    if len(w_arr) and w_arr.sum() > 0:
        w_arr = w_arr / w_arr.sum()
    return grp_rows, grp_ans, w_arr


def _listwise_loss_and_grad(
    u: np.ndarray,
    z_mat: np.ndarray,
    fixed_offset: np.ndarray,
    grp_rows: list[np.ndarray],
    grp_ans: list[np.ndarray],
    grp_w: np.ndarray,
    scale_mult: float,
    l2_anchor: np.ndarray | None = None,
    l2_lambda: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Smooth listwise cross-entropy (InfoNCE / ListNet over pure-spectral shortlist) with simplex weights.

    Parameterization: `w = softmax(u)` (`w_k >= 0`, `sum(w) = 1.0`).
    `fixed_offset` holds frozen `prior + a * formula_llr` (NOT optimized — zero prior refit!).
    """
    u_shift = u - float(np.max(u))
    eu = np.exp(u_shift)
    w = eu / float(np.sum(eu))
    k = len(w)

    scores = fixed_offset + scale_mult * (z_mat @ w)
    loss = 0.0
    grad_w = np.zeros(k, dtype=np.float64)

    for rr, a_loc, gw in zip(grp_rows, grp_ans, grp_w.tolist()):
        sc = scores[rr]
        m_sc = float(np.max(sc))
        es = np.exp(sc - m_sc)
        sum_es = float(np.sum(es))
        probs = es / sum_es
        # Multi-positive listwise NLL: -log(sum_{pos} exp(s_pos) / sum_{all} exp(s))
        pos_es = es[a_loc]
        pos_sum = float(np.sum(pos_es))
        loss -= gw * math.log(max(pos_sum / sum_es, 1e-15))
        pos_probs = pos_es / max(pos_sum, 1e-15)
        zr = z_mat[rr]
        exp_all = probs @ zr
        exp_pos = pos_probs @ zr[a_loc]
        grad_w += gw * scale_mult * (exp_all - exp_pos)

    if l2_anchor is not None and l2_lambda > 0.0:
        diff = w - l2_anchor
        loss += 0.5 * float(l2_lambda) * float(np.dot(diff, diff))
        grad_w += float(l2_lambda) * diff

    # Chain rule through softmax: dL/du_i = w_i * (dL/dw_i - sum_j w_j * dL/dw_j)
    dot = float(np.dot(w, grad_w))
    grad_u = w * (grad_w - dot)
    return float(loss), grad_u


def fit_combiner_v2(
    mol_short: np.ndarray,
    n_molecules: int,
    channels: list[str],
    channel_values: Mapping[str, np.ndarray],
    base_spectral_short: np.ndarray,
    frozen_prior_formula_short: np.ndarray,
    is_answer_short: np.ndarray,
    regimes: list[str],
    train_mol_mask: np.ndarray,
    *,
    family: str = "linear_vp",
    mol_sample_weights: np.ndarray | None = None,
    l2_prior_lambda: float = 0.02,
    context_l2_lambda: float = 2.0,
    min_regime_mols: int = 25,
    iceberg_backfill_into_glacier: bool = False,
    iceberg_backfill_scale: float = 1.0,
    flare_mode: str = "combined",
    flare_v1_adduct_weights: str | None = None,
    flare_v2_adduct_weights: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit `linear_vp` or `context_vp` strictly on `train_mol_mask` with EXACT 0% spectral-weight shrinkage.

    - Keeps `frozen_prior_formula_short` (`prior + a * formula_llr`) 100% frozen during listwise fitting!
    - Enforces `mean_within_mol_std(new_spectral) == mean_within_mol_std(base_spectral)` on `train_mol_mask`
      (exact 0% shrinkage to < 1e-9!).
    """
    from scipy.optimize import minimize

    if family not in FAMILIES:
        raise ValueError(f"family {family!r}: one of {FAMILIES}")
    channels = [str(c) for c in channels]
    bad_ch = [c for c in channels if c not in ALLOWED_CHANNEL_SET]
    if bad_ch:
        raise ValueError(f"forbidden channel(s) {bad_ch}; allowed: {ALLOWED_CHANNELS}")

    m = np.asarray(mol_short, dtype=np.int64)
    tr_mask = np.asarray(train_mol_mask, dtype=bool)
    base_sp = np.asarray(base_spectral_short, dtype=np.float64)
    frozen_pf = np.asarray(frozen_prior_formula_short, dtype=np.float64)
    ans = np.asarray(is_answer_short, dtype=bool)
    k = len(channels)

    ch_map = dict(channel_values)
    if iceberg_backfill_into_glacier and "glacier" in ch_map and ch_map["glacier"] is not None and ch_map.get("iceberg") is not None:
        ch_map["glacier"] = prepare_glacier_with_backfill(
            ch_map["glacier"],
            ch_map["iceberg"],
            backfill=True,
            backfill_scale=iceberg_backfill_scale,
        )

    scales, corr = compute_channel_stats(m, n_molecules, channels, ch_map, valid_mol_mask=tr_mask)
    target_std = mean_within_mol_std(base_sp, m, n_molecules, valid_mol_mask=tr_mask)
    if not np.isfinite(target_std) or target_std <= 1e-12:
        raise ValueError(f"target_spectral_std is non-finite or zero ({target_std}) on training molecules")

    z_mat = np.zeros((len(m), k), dtype=np.float64)
    mol_has_mat = np.zeros((n_molecules, k), dtype=bool)
    for ci, ch in enumerate(channels):
        filled, mol_has = fill_channel_within_mol_min(ch_map[ch], m, n_molecules)
        z_mat[:, ci] = filled / float(scales[ch])
        mol_has_mat[:, ci] = mol_has

    if mol_sample_weights is None:
        mw = tr_mask.astype(np.float64)
    else:
        mw = np.where(tr_mask, np.asarray(mol_sample_weights, dtype=np.float64), 0.0)

    # Fit global weights (used directly by linear_vp and as L2 shrinkage anchor for context_vp)
    grp_rows, grp_ans, grp_w = _precompute_mol_groups(m, ans, mw)
    uniform_w = np.full(k, 1.0 / k, dtype=np.float64)
    if len(grp_rows) > 0:
        res_g = minimize(
            _listwise_loss_and_grad,
            x0=np.zeros(k, dtype=np.float64),
            args=(z_mat, frozen_pf, grp_rows, grp_ans, grp_w, target_std, uniform_w, float(l2_prior_lambda)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 200, "ftol": 1e-9},
        )
        u_g = res_g.x - float(np.max(res_g.x))
        w_global = np.exp(u_g)
        w_global = w_global / float(np.sum(w_global))
    else:
        w_global = uniform_w.copy()

    global_w_dict = {ch: float(w_global[ci]) for ci, ch in enumerate(channels)}
    # Exact 0% shrinkage global renorm on train_mol_mask
    raw_g_unscaled, scored_g, _ = _raw_combine_unscaled(
        channels,
        z_mat,
        mol_has_mat,
        m,
        regimes,
        {r: global_w_dict for r in REGIMES},
        {r: 1.0 for r in REGIMES},
        corr,
    )
    emp_std_g = mean_within_mol_std(raw_g_unscaled, m, n_molecules, valid_mol_mask=(tr_mask & scored_g))
    if not np.isfinite(emp_std_g) or emp_std_g <= 1e-12:
        global_renorm = float(target_std)
    else:
        global_renorm = float(target_std / emp_std_g)

    regime_weights: dict[str, dict[str, float]] = {r: dict(global_w_dict) for r in REGIMES}
    regime_renorm: dict[str, float] = {r: float(global_renorm) for r in REGIMES}

    if family == "context_vp":
        reg_arr = np.asarray(regimes, dtype=object)
        u_init = np.log(np.maximum(w_global, 1e-6))
        for r in REGIMES:
            r_mask = tr_mask & (reg_arr == r)
            n_r = int(r_mask.sum())
            if n_r < int(min_regime_mols):
                regime_weights[r] = dict(global_w_dict)
                regime_renorm[r] = float(global_renorm)
                continue
            r_mw = np.where(r_mask, mw, 0.0)
            r_rows, r_ans, r_w = _precompute_mol_groups(m, ans, r_mw)
            if len(r_rows) < max(5, int(min_regime_mols) // 2):
                regime_weights[r] = dict(global_w_dict)
                regime_renorm[r] = float(global_renorm)
                continue
            r_target = mean_within_mol_std(base_sp, m, n_molecules, valid_mol_mask=r_mask)
            if not np.isfinite(r_target) or r_target <= 1e-12:
                r_target = target_std
            # Effective L2 scales inversely with regime sample size so small regimes shrink strongly toward global
            eff_l2 = float(context_l2_lambda) * (200.0 / max(float(n_r), 20.0))
            res_r = minimize(
                _listwise_loss_and_grad,
                x0=u_init.copy(),
                args=(z_mat, frozen_pf, r_rows, r_ans, r_w, r_target, w_global, eff_l2),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 200, "ftol": 1e-9},
            )
            ur = res_r.x - float(np.max(res_r.x))
            wr = np.exp(ur)
            wr = wr / float(np.sum(wr))
            rw_dict = {ch: float(wr[ci]) for ci, ch in enumerate(channels)}
            regime_weights[r] = rw_dict
            raw_r_unscaled, scored_r, _ = _raw_combine_unscaled(
                channels,
                z_mat,
                mol_has_mat,
                m,
                regimes,
                {rr_k: rw_dict for rr_k in REGIMES},
                {rr_k: 1.0 for rr_k in REGIMES},
                corr,
            )
            emp_std_r = mean_within_mol_std(raw_r_unscaled, m, n_molecules, valid_mol_mask=(r_mask & scored_r))
            regime_renorm[r] = float(r_target / emp_std_r) if (np.isfinite(emp_std_r) and emp_std_r > 1e-12) else float(global_renorm)

        # Global exact 0% shrinkage fine-lock across all training molecules
        raw_ctx, scored_ctx, _ = _raw_combine_unscaled(
            channels,
            z_mat,
            mol_has_mat,
            m,
            regimes,
            regime_weights,
            regime_renorm,
            corr,
        )
        emp_std_ctx = mean_within_mol_std(raw_ctx, m, n_molecules, valid_mol_mask=(tr_mask & scored_ctx))
        if np.isfinite(emp_std_ctx) and emp_std_ctx > 1e-12:
            fine_scale = float(target_std / emp_std_ctx)
            regime_renorm = {r: float(v * fine_scale) for r, v in regime_renorm.items()}

    fl1_aw = flare_v1_adduct_weights if flare_v1_adduct_weights is not None else ("legacy" if "flare_v1" in channels else None)
    fl2_aw = flare_v2_adduct_weights if flare_v2_adduct_weights is not None else ("legacy" if "flare_v2" in channels else None)

    cfg = {
        "format_version": FORMAT_VERSION,
        "family": family,
        "channels": channels,
        "channel_scales": scales,
        "channel_corr": corr.tolist(),
        "target_spectral_std": float(target_std),
        "global_weights": global_w_dict,
        "global_renorm": float(global_renorm),
        "regime_weights": regime_weights,
        "regime_renorm": regime_renorm,
        "preserve_shortlist_mean": True,
        "iceberg_backfill_into_glacier": bool(iceberg_backfill_into_glacier),
        "iceberg_backfill_scale": float(iceberg_backfill_scale),
        "aprior_weight": 0.0,
        "flare_mode": str(flare_mode),
        "flare_v1_adduct_weights": fl1_aw,
        "flare_v2_adduct_weights": fl2_aw,
        "provenance": dict(provenance or {}),
    }
    return validate_config(cfg)
