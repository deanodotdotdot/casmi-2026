"""Production pure-NumPy CPU on-the-fly sim-matching augmentation (PG-01 locked spec).

Eliminates domain shortcuts between GLACIER v2 simulated spectra (`sim_spectra.parquet`)
and real experimental spectra (`real_spectra.parquet` / `enveda_0_4` timsTOF) so that
W13-C1 cannot separate simulated spectra from real spectra by peak count, intensity floor,
intensity curve, precursor peak ratio, or stepped-CE metadata (`HGBC AUC 0.994 -> 0.520`).

Zero `torch` imports, zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.isomer_rank.featurise import N_PEAKS

SHARED_SIM_ADDUCTS: tuple[str, ...] = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-")
# Empirical real_spectra.parquet shared-3 adduct mix (PG-01 audit): ~71% / 24.5% / 4.5%
REAL_SHARED_ADDUCT_PROBS: dict[str, float] = {
    "[M+H]+": 0.710,
    "[M-H]-": 0.245,
    "[M+CH2O2-H]-": 0.045,
}
C13_ISOTOPE_SHIFT_DA: float = 1.00335


@dataclass(frozen=True)
class RealSpectrumTemplate:
    """Compact summary of one real spectrum used as an on-the-fly sim-matching target."""

    sorted_inten: np.ndarray  # ascending float32 normalized intensities in [hard_floor, 1.0]
    prec_ratio: float         # max normalized intensity near precursor_mz (0.0 if absent)
    ce_ev: float              # -1.0 if missing
    is_stepped_ce: bool       # False if ce_ev < 0


@dataclass(frozen=True)
class SimAugmentConfig:
    """Reproducible parameters for CPU on-the-fly sim-matching augmentation."""

    version: str = "pg01_sim_aug/v3_online_real_profile"
    max_peaks: int = N_PEAKS
    hard_floor: float = 0.001
    survival_intensity_power: float = 0.65
    interior_log_jitter_std: float = 0.03
    min_peak_upward_jitter_std: float = 0.005
    precursor_tol_da: float = 0.02
    precursor_tol_ppm: float = 20.0
    extra_ce_dropout_prob: float = 0.0
    mz_jitter_ppm: float = 3.0
    enable_c13_backfill: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SimAugmentConfig":
        valid = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in valid})


def extract_real_template(
    mz: np.ndarray | Sequence[float],
    inten: np.ndarray | Sequence[float],
    precursor_mz: float,
    ce_ev: float,
    is_stepped_ce: bool,
    *,
    cfg: SimAugmentConfig = SimAugmentConfig(),
) -> RealSpectrumTemplate:
    """Extract a `RealSpectrumTemplate` from one real spectrum."""
    m = np.asarray(mz, dtype=np.float64)
    it = np.asarray(inten, dtype=np.float64)
    valid = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (it > 0.0)
    m, it = m[valid], it[valid]
    if len(m) > cfg.max_peaks:
        keep = np.sort(np.argsort(it)[-cfg.max_peaks :])
        m, it = m[keep], it[keep]
    if len(it) == 0:
        return RealSpectrumTemplate(
            sorted_inten=np.array([1.0], dtype=np.float32),
            prec_ratio=0.0,
            ce_ev=-1.0,
            is_stepped_ce=False,
        )
    mx = float(it.max())
    if mx > 0.0:
        it = it / mx
    pmz = float(precursor_mz)
    tol = max(cfg.precursor_tol_da, pmz * cfg.precursor_tol_ppm * 1e-6)
    mp = np.abs(m - pmz) <= tol
    pr = float(it[mp].max()) if mp.any() else 0.0
    ce_val = float(ce_ev)
    if not np.isfinite(ce_val) or ce_val < 0.0:
        ce_val = -1.0
        stp = False
    else:
        stp = bool(is_stepped_ce)
    return RealSpectrumTemplate(
        sorted_inten=np.sort(it).astype(np.float32, copy=False),
        prec_ratio=pr,
        ce_ev=ce_val,
        is_stepped_ce=stp,
    )


def augment_sim_with_real_template(
    mz: np.ndarray | Sequence[float],
    inten: np.ndarray | Sequence[float],
    precursor_mz: float,
    ce_ev: float,
    is_stepped_ce: bool,
    template: RealSpectrumTemplate,
    rng: np.random.Generator,
    cfg: SimAugmentConfig = SimAugmentConfig(),
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Deterministically augment one simulated spectrum using an online real spectrum template.

    Returns `(aug_mz, aug_inten, aug_ce_ev, aug_is_stepped_ce)` with `aug_mz` sorted
    ascending, `aug_inten` base-peak normalized, and `len(aug_mz) <= cfg.max_peaks`.
    """
    m = np.asarray(mz, dtype=np.float64).copy()
    it = np.asarray(inten, dtype=np.float64).copy()

    valid = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (it > 0.0)
    m, it = m[valid], it[valid]
    if len(m) == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            -1.0,
            False,
        )

    mx = float(it.max())
    if mx > 0.0:
        it /= mx

    s_tpl = template.sorted_inten.astype(np.float64, copy=False)
    k_tgt = max(1, min(cfg.max_peaks, len(s_tpl)))
    pr = float(template.prec_ratio)
    want_p = pr > 0.0

    pmz = float(precursor_mz)
    tol = max(cfg.precursor_tol_da, pmz * cfg.precursor_tol_ppm * 1e-6)
    is_p = np.abs(m - pmz) <= tol
    fm, fi = m[~is_p], it[~is_p]
    pm, pi = m[is_p], it[is_p]

    kf = max(0, k_tgt - (1 if want_p else 0))

    # 1. Intensity-weighted survival thinning (preserves brightest diagnostic fragments)
    if len(fm) > kf and kf > 0:
        top = int(np.argmax(fi))
        if kf == 1:
            sel = np.array([top], dtype=np.int64)
        else:
            oth = np.arange(len(fm), dtype=np.int64)
            oth = oth[oth != top]
            w = np.power(np.clip(fi[oth], 1e-9, 1.0), cfg.survival_intensity_power)
            u = np.clip(rng.random(len(oth)), 1e-12, 1.0 - 1e-12)
            keys = np.log(w) - np.log(-np.log(u))
            chosen = oth[np.argsort(keys)[-(kf - 1) :]]
            sel = np.concatenate(([top], chosen))
        fm, fi = fm[sel], fi[sel]
    elif kf == 0:
        fm = np.empty(0, dtype=np.float64)
        fi = np.empty(0, dtype=np.float64)
    elif cfg.enable_c13_backfill and len(fm) < kf and len(fm) > 0:
        n_add = kf - len(fm)
        top_idx = np.argsort(fi)[-min(n_add, len(fm)) :]
        extra_m = fm[top_idx] + C13_ISOTOPE_SHIFT_DA
        while len(extra_m) < n_add:
            step = 1 + len(extra_m) // len(fm)
            extra_m = np.append(extra_m, fm[int(rng.integers(0, len(fm)))] + C13_ISOTOPE_SHIFT_DA * step)
        fm = np.concatenate([fm, extra_m[:n_add]])
        fi = np.concatenate([fi, np.full(n_add, 1e-6, dtype=np.float64)])

    # 2. Target intensity profile + boundary-safe log-normal jitter
    n_comb = len(fm) + (1 if want_p else 0)
    if n_comb == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            -1.0,
            False,
        )
    if n_comb == len(s_tpl):
        prof = s_tpl.copy()
    elif n_comb == 1:
        prof = np.array([1.0], dtype=np.float64)
    else:
        prof = np.exp(
            np.interp(
                np.linspace(0.0, 1.0, n_comb),
                np.linspace(0.0, 1.0, len(s_tpl)),
                np.log(np.clip(s_tpl, 1e-4, 1.0)),
            )
        )
        prof[-1] = 1.0

    if n_comb > 2 and (cfg.interior_log_jitter_std > 0.0 or cfg.min_peak_upward_jitter_std > 0.0):
        p0 = float(prof[0])
        jit = np.exp(rng.normal(0.0, cfg.interior_log_jitter_std, size=n_comb))
        jit[0] = 1.0 + abs(float(rng.normal(0.0, cfg.min_peak_upward_jitter_std)))
        jit[-1] = 1.0
        prof = np.sort(np.clip(prof * jit, p0, 1.0))
        prof[-1] = 1.0

    # 3. Rank-preserving intensity assignment + precursor alignment
    if want_p:
        p_val = float(pm[int(np.argmax(pi))]) if len(pm) > 0 else pmz
        p_slot = int(np.argmin(np.abs(prof - pr)))
        f_slots = np.delete(prof, p_slot)
        it_c = np.empty(n_comb, dtype=np.float64)
        if len(fm) > 0:
            frag_rank = np.argsort(fi, kind="mergesort")
            it_frag = np.empty(len(fm), dtype=np.float64)
            it_frag[frag_rank] = f_slots
            it_c[:-1] = it_frag
        it_c[-1] = prof[p_slot]
        m_c = np.append(fm, p_val)
    else:
        m_c = fm
        it_c = np.empty(n_comb, dtype=np.float64)
        frag_rank = np.argsort(fi, kind="mergesort")
        it_c[frag_rank] = prof

    mx2 = float(it_c.max())
    if mx2 > 0.0:
        it_c /= mx2

    # 4. Small m/z calibration jitter (ppm) + ascending sort
    if cfg.mz_jitter_ppm > 0.0 and len(m_c) > 0:
        m_c = m_c * (1.0 + rng.normal(0.0, cfg.mz_jitter_ppm * 1e-6, size=len(m_c)))
    order = np.argsort(m_c)
    m_out = m_c[order].astype(np.float32, copy=False)
    it_out = it_c[order].astype(np.float32, copy=False)

    # 5. Joint CE conditioning alignment + optional extra dropout
    if cfg.extra_ce_dropout_prob > 0.0 and rng.random() < cfg.extra_ce_dropout_prob:
        aug_ce = -1.0
        aug_stp = False
    else:
        aug_ce = float(template.ce_ev)
        aug_stp = bool(template.is_stepped_ce)

    return m_out, it_out, aug_ce, aug_stp


def augment_sim_batch_from_templates(
    mzs: Sequence[Any],
    intens: Sequence[Any],
    precursor_mzs: Sequence[float],
    ce_evs: Sequence[float],
    is_stepped_ces: Sequence[bool],
    templates: Sequence[RealSpectrumTemplate],
    *,
    seed: int = 20261204,
    cfg: SimAugmentConfig = SimAugmentConfig(),
    cycle_without_replacement: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Deterministic batch wrapper pairing simulated spectra with real templates."""
    if len(templates) == 0:
        raise ValueError("templates must be non-empty")
    rng = np.random.default_rng(seed)
    n = len(mzs)
    if cycle_without_replacement and len(templates) >= n:
        tpl_order = rng.permutation(len(templates))[:n]
    else:
        tpl_order = rng.integers(0, len(templates), size=n)

    out_mzs: list[np.ndarray] = []
    out_intens: list[np.ndarray] = []
    out_ce = np.empty(n, dtype=np.float32)
    out_stepped = np.empty(n, dtype=bool)
    for i in range(n):
        m, it, c, s = augment_sim_with_real_template(
            mzs[i],
            intens[i],
            float(precursor_mzs[i]),
            float(ce_evs[i]),
            bool(is_stepped_ces[i]),
            templates[int(tpl_order[i])],
            rng=rng,
            cfg=cfg,
        )
        out_mzs.append(m)
        out_intens.append(it)
        out_ce[i] = c
        out_stepped[i] = s
    return out_mzs, out_intens, out_ce, out_stepped


class RealTemplateBank:
    """In-memory bank of real spectrum templates for fast O(1) online sim augmentation."""

    def __init__(self, templates: Sequence[RealSpectrumTemplate]):
        if not templates:
            raise ValueError("RealTemplateBank requires at least one template")
        self.templates: list[RealSpectrumTemplate] = list(templates)

    def sample(self, rng: np.random.Generator) -> RealSpectrumTemplate:
        return self.templates[int(rng.integers(0, len(self.templates)))]

    def __len__(self) -> int:
        return len(self.templates)

    @classmethod
    def default_fallback(cls, seed: int = 20261204, n: int = 64) -> "RealTemplateBank":
        """Compact synthetic fallback bank for unit tests when real_spectra.parquet is not loaded."""
        rng = np.random.default_rng(seed)
        tpls: list[RealSpectrumTemplate] = []
        for _ in range(n):
            k = int(rng.integers(8, 65))
            raw = np.exp(rng.uniform(np.log(0.002), 0.0, size=k))
            raw = np.sort(raw)
            raw[-1] = 1.0
            pr = float(rng.choice([0.0, 0.05, 0.2, 0.6, 1.0]))
            ce = float(rng.choice([-1.0, 10.0, 20.0, 30.0, 40.0, 60.0]))
            stp = bool(ce >= 0 and rng.random() < 0.25)
            tpls.append(
                RealSpectrumTemplate(
                    sorted_inten=raw.astype(np.float32),
                    prec_ratio=pr,
                    ce_ev=ce,
                    is_stepped_ce=stp,
                )
            )
        return cls(tpls)
