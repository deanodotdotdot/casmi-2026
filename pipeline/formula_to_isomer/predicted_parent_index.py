"""Predicted-spectrum parent index (`PredictedParentIndex`) for unmeasured COCONUT 2.0 precursors (Idea #59).

Grounds 1-step biosynthetic (`vnp_1step`) and MMP (`mmp_edit`) virtual natural product generation
in native `GLACIER v2` `merge204060` simulated spectra of unmeasured, leak-free COCONUT 2.0
structures (`build/w12_coconut_glacier_parents/`).

Hard anti-leakage & graveyard invariants enforced in code:
  - Strictly PARENT-ONLY grounding: NEVER looks up generated novel children in the predicted store
    (obeys `w10e-idea55-isdb-condb-shortcut-04dec`).
  - Strict Condition B self-deletion (`excluded_parent_keys_by_mol`): under Condition B, the
    deleted answer's key / IK14 is masked out of `PredictedParentIndex` before any parent scoring.
  - Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from numba import njit
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA

PROTON_MASS = 1.007276466812
POL_POS = 0
POL_NEG = 1
_LN4 = math.log(4.0)
_SLACK = 1e-9
VALID_PARENT_METRICS = ("modcos", "hybrid_60_mp")


@njit(cache=True)
def _prefix_below_prec_ppi(mz: np.ndarray, prec: float, below_precursor: float) -> int:
    limit = prec - below_precursor
    n = mz.shape[0]
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if mz[mid] < limit:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _entropy_weights_ppi(it: np.ndarray):
    n = it.shape[0]
    p = np.empty(n, np.float64)
    total = 0.0
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            total += v
    if not np.isfinite(total) or total <= 0.0:
        for i in range(n):
            p[i] = 0.0
        return p, False
    s = 0.0
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            pi = v / total
            p[i] = pi
            if pi > 0.0:
                s -= pi * np.log(pi)
        else:
            p[i] = 0.0
    if not np.isfinite(s):
        return p, False
    if s < 3.0:
        w = 0.25 + 0.25 * s
        wtot = 0.0
        for i in range(n):
            if p[i] > 0.0:
                pw = p[i] ** w
                p[i] = pw
                wtot += pw
        if not np.isfinite(wtot) or wtot <= 0.0:
            return p, False
        for i in range(n):
            p[i] /= wtot
    return p, True


@njit(cache=True)
def _modified_cosine_and_entropy_one(
    am: np.ndarray,
    ai: np.ndarray,
    ap: float,
    bm: np.ndarray,
    bi: np.ndarray,
    bp: float,
    delta_mz: float,
    tol: float,
    below_precursor: float,
) -> tuple[float, float, int]:
    """Single-pass modified cosine and Li et al. (2021) modified spectral entropy.

    Returns `(modcos, mod_entropy, n_matched)`. `modcos` and `n_matched` match
    `VNG._modified_cosine_one` bit-for-bit.
    """
    na = _prefix_below_prec_ppi(am, ap, below_precursor)
    nb = _prefix_below_prec_ppi(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0, 0.0, 0
    am = am[:na]
    ai = ai[:na]
    bm = bm[:nb]
    bi = bi[:nb]
    use_shift = abs(delta_mz) > 1e-6

    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - _SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + _SLACK:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - delta_mz
            while j0 < nb and bm[j0] < target - tol - _SLACK:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= target + tol + _SLACK:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    n += 1
                j += 1
    if n == 0:
        return 0.0, 0.0, 0

    sa = np.empty(na, np.float64)
    norm_a = 0.0
    for i in range(na):
        v = ai[i]
        if np.isfinite(v) and v > 0.0:
            sa[i] = np.sqrt(v)
            norm_a += v
        else:
            sa[i] = 0.0
    sb = np.empty(nb, np.float64)
    norm_b = 0.0
    for j in range(nb):
        v = bi[j]
        if np.isfinite(v) and v > 0.0:
            sb[j] = np.sqrt(v)
            norm_b += v
        else:
            sb[j] = 0.0
    denom = np.sqrt(norm_a) * np.sqrt(norm_b)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0, 0.0, 0

    pa, ok_a = _entropy_weights_ppi(ai)
    pb, ok_b = _entropy_weights_ppi(bi)
    do_ent = ok_a and ok_b

    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w_cos = np.empty(n, np.float64)
    w_ent = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - _SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + _SLACK:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w_cos[k] = sa[i] * sb[j]
                if do_ent:
                    av = pa[i]
                    bv = pb[j]
                    if av > 0.0 and bv > 0.0:
                        ab = av + bv
                        w_ent[k] = ab * np.log(ab) - av * np.log(av) - bv * np.log(bv)
                    else:
                        w_ent[k] = 0.0
                else:
                    w_ent[k] = 0.0
                k += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - delta_mz
            while j0 < nb and bm[j0] < target - tol - _SLACK:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= target + tol + _SLACK:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    pi[k] = i
                    pj[k] = j
                    w_cos[k] = sa[i] * sb[j]
                    if do_ent:
                        av = pa[i]
                        bv = pb[j]
                        if av > 0.0 and bv > 0.0:
                            ab = av + bv
                            w_ent[k] = ab * np.log(ab) - av * np.log(av) - bv * np.log(bv)
                        else:
                            w_ent[k] = 0.0
                    else:
                        w_ent[k] = 0.0
                    k += 1
                j += 1

    order = np.argsort(-w_cos, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s_cos = 0.0
    matched = 0
    for t in range(k):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        if w_cos[p] <= 0.0:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s_cos += w_cos[p]
        matched += 1
    mc = s_cos / denom
    if mc > 1.0:
        mc = 1.0

    me = 0.0
    if do_ent:
        order_e = np.argsort(-w_ent, kind="mergesort")
        used_ae = np.zeros(na, np.bool_)
        used_be = np.zeros(nb, np.bool_)
        s_ent = 0.0
        for t in range(k):
            p = order_e[t]
            if used_ae[pi[p]] or used_be[pj[p]]:
                continue
            if w_ent[p] <= 0.0:
                continue
            used_ae[pi[p]] = True
            used_be[pj[p]] = True
            s_ent += w_ent[p]
        me = s_ent / _LN4
        if me < 0.0:
            me = 0.0
        elif me > 1.0:
            me = 1.0
    return mc, me, matched


def _collect_parquet_files(paths: Path | Sequence[Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        paths = [Path(paths)]
    files: list[Path] = []
    for p in paths:
        pp = Path(p)
        if pp.is_file() and pp.suffix == ".parquet":
            files.append(pp)
        elif pp.is_dir():
            files.extend(sorted(pp.rglob("*.parquet")))
    return sorted(set(files))


class PredictedParentIndex:
    """In-memory formula-key-indexed store of GLACIER v2 `merge204060` simulated COCONUT 2.0 parents."""

    def __init__(
        self,
        store_paths: Path | Sequence[Path],
        *,
        exclude_ik14s: set[str] | frozenset[str] | None = None,
        polarities: tuple[str, ...] = ("pos", "neg"),
    ) -> None:
        t0 = time.time()
        files = _collect_parquet_files(store_paths)
        if not files:
            raise FileNotFoundError(f"No Parquet files found under {store_paths!r}")

        excl = {str(k)[:14] for k in exclude_ik14s} if exclude_ik14s else set()
        allowed_pol = set(polarities)

        rows_ik14: list[str] = []
        rows_smi: list[str] = []
        fk_chunks: list[np.ndarray] = []
        mass_chunks: list[np.ndarray] = []
        pol_chunks: list[np.ndarray] = []
        start_chunks: list[np.ndarray] = []
        end_chunks: list[np.ndarray] = []
        mz_chunks: list[np.ndarray | None] = []
        it_chunks: list[np.ndarray | None] = []

        seen_ik_pol: set[tuple[str, int]] = set()
        n_excluded = 0
        peak_cursor = 0
        batch_size = 32_768

        cols = ["ik14", "smiles", "formula_key", "exact_mass", "polarity", "mz", "inten"]
        for fp in files:
            pf = pq.ParquetFile(fp)
            for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
                nb = batch.num_rows
                if nb == 0:
                    continue
                iks = batch.column("ik14").to_pylist()
                smis = batch.column("smiles").to_pylist()
                fks = np.asarray(batch.column("formula_key").to_numpy(zero_copy_only=False), dtype=np.uint64)
                masses = np.asarray(batch.column("exact_mass").to_numpy(zero_copy_only=False), dtype=np.float64)
                pols = batch.column("polarity").to_pylist()

                mz_col = batch.column("mz")
                it_col = batch.column("inten")
                mz_offs_raw = np.asarray(mz_col.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
                it_offs_raw = np.asarray(it_col.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
                mz_base = int(mz_offs_raw[0])
                mz_top = int(mz_offs_raw[-1])
                it_base = int(it_offs_raw[0])
                it_top = int(it_offs_raw[-1])
                mz_vals = np.asarray(mz_col.values.to_numpy(zero_copy_only=False)[mz_base:mz_top], dtype=np.float32)
                it_vals = np.asarray(it_col.values.to_numpy(zero_copy_only=False)[it_base:it_top], dtype=np.float32)
                mz_offs = mz_offs_raw - mz_base
                it_offs = it_offs_raw - it_base
                mz_nulls = mz_col.is_null().to_numpy(zero_copy_only=False) if mz_col.null_count else None
                it_nulls = it_col.is_null().to_numpy(zero_copy_only=False) if it_col.null_count else None

                keep_idx: list[int] = []
                keep_pol: list[int] = []
                keep_ik: list[str] = []
                keep_smi: list[str] = []
                for bi in range(nb):
                    ik = iks[bi]
                    smi = smis[bi]
                    if ik is None or smi is None or not str(smi).strip():
                        continue
                    ik_s = str(ik)[:14]
                    if not ik_s:
                        continue
                    if excl and ik_s in excl:
                        n_excluded += 1
                        continue
                    pol = pols[bi]
                    pol_s = str(pol) if pol is not None else ""
                    if pol_s not in allowed_pol:
                        continue
                    pcode = POL_POS if pol_s == "pos" else POL_NEG
                    if (ik_s, pcode) in seen_ik_pol:
                        continue
                    if (mz_nulls is not None and bool(mz_nulls[bi])) or (it_nulls is not None and bool(it_nulls[bi])):
                        continue
                    m0, m1 = int(mz_offs[bi]), int(mz_offs[bi + 1])
                    i0, i1 = int(it_offs[bi]), int(it_offs[bi + 1])
                    n_pk = m1 - m0
                    if n_pk <= 0 or (i1 - i0) != n_pk:
                        continue
                    seen_ik_pol.add((ik_s, pcode))
                    keep_idx.append(bi)
                    keep_pol.append(pcode)
                    keep_ik.append(ik_s)
                    keep_smi.append(str(smi))

                n_keep = len(keep_idx)
                if n_keep == 0:
                    continue

                rows_ik14.extend(keep_ik)
                rows_smi.extend(keep_smi)
                pol_chunks.append(np.asarray(keep_pol, dtype=np.int8))

                # Fast path: entire batch kept with contiguous mz/inten arrays and already sorted
                all_kept = n_keep == nb and np.array_equal(mz_offs, it_offs)
                batch_sorted = True
                if all_kept and len(mz_vals) > 1:
                    dec = mz_vals[1:] < mz_vals[:-1]
                    if dec.any():
                        b_edges = mz_offs[1:-1]
                        valid_b = b_edges[(b_edges > 0) & (b_edges < len(mz_vals))] - 1
                        dec[valid_b] = False
                        batch_sorted = not bool(dec.any())

                if all_kept and batch_sorted:
                    fk_chunks.append(np.array(fks, dtype=np.uint64, copy=True))
                    mass_chunks.append(np.array(masses, dtype=np.float64, copy=True))
                    mz_c = np.array(mz_vals, dtype=np.float32, copy=True)
                    it_c = np.array(it_vals, dtype=np.float32, copy=True)
                    start_chunks.append(peak_cursor + mz_offs[:-1])
                    end_chunks.append(peak_cursor + mz_offs[1:])
                    peak_cursor += len(mz_c)
                    mz_chunks.append(mz_c)
                    it_chunks.append(it_c)
                else:
                    k_arr = np.asarray(keep_idx, dtype=np.int64)
                    fk_chunks.append(fks[k_arr].copy())
                    mass_chunks.append(masses[k_arr].copy())
                    k_m0 = mz_offs[k_arr]
                    k_m1 = mz_offs[k_arr + 1]
                    k_i0 = it_offs[k_arr]
                    k_lens = k_m1 - k_m0
                    total_b = int(k_lens.sum())
                    mz_c = np.empty(total_b, dtype=np.float32)
                    it_c = np.empty(total_b, dtype=np.float32)
                    st_c = np.empty(n_keep, dtype=np.int64)
                    en_c = np.empty(n_keep, dtype=np.int64)
                    cur_b = 0
                    for j in range(n_keep):
                        m0, m1 = int(k_m0[j]), int(k_m1[j])
                        i0 = int(k_i0[j])
                        ln = m1 - m0
                        pmz = mz_vals[m0:m1]
                        pit = it_vals[i0 : i0 + ln]
                        if ln > 1 and np.any(pmz[1:] < pmz[:-1]):
                            ord_i = np.argsort(pmz, kind="mergesort")
                            pmz = pmz[ord_i]
                            pit = pit[ord_i]
                        mz_c[cur_b : cur_b + ln] = pmz
                        it_c[cur_b : cur_b + ln] = pit
                        st_c[j] = peak_cursor + cur_b
                        cur_b += ln
                        en_c[j] = peak_cursor + cur_b
                    peak_cursor += total_b
                    start_chunks.append(st_c)
                    end_chunks.append(en_c)
                    mz_chunks.append(mz_c)
                    it_chunks.append(it_c)

        del seen_ik_pol
        n = len(rows_ik14)
        self.n_entries = n
        self.n_excluded = n_excluded
        self.n_unique_ik14 = len(set(rows_ik14))

        if n == 0:
            self.formula_keys_all = np.zeros(0, dtype=np.uint64)
            self.unique_fkeys = np.zeros(0, dtype=np.uint64)
            self.starts = np.zeros(1, dtype=np.int64)
            self.ik14s: list[str] = []
            self.smiles: list[str] = []
            self.exact_mass = np.zeros(0, dtype=np.float64)
            self.polarity = np.zeros(0, dtype=np.int8)
            self.precursor_mz = np.zeros(0, dtype=np.float64)
            self.spec_starts = np.zeros(0, dtype=np.int64)
            self.spec_ends = np.zeros(0, dtype=np.int64)
            self.mz_flat = np.zeros(0, dtype=np.float32)
            self.it_flat = np.zeros(0, dtype=np.float32)
            self.seconds_to_build = round(time.time() - t0, 2)
            return

        fk_arr = np.concatenate(fk_chunks)
        del fk_chunks
        mass_arr = np.concatenate(mass_chunks)
        del mass_chunks
        pol_arr = np.concatenate(pol_chunks)
        del pol_chunks
        raw_starts = np.concatenate(start_chunks)
        del start_chunks
        raw_ends = np.concatenate(end_chunks)
        del end_chunks

        order = np.argsort(fk_arr, kind="mergesort")
        self.formula_keys_all = fk_arr[order]
        del fk_arr
        self.ik14s = [rows_ik14[int(i)] for i in order]
        del rows_ik14
        self.smiles = [rows_smi[int(i)] for i in order]
        del rows_smi
        self.exact_mass = mass_arr[order]
        del mass_arr
        self.polarity = pol_arr[order]
        del pol_arr
        self.precursor_mz = np.where(
            self.polarity == POL_POS,
            self.exact_mass + PROTON_MASS,
            self.exact_mass - PROTON_MASS,
        )
        self.spec_starts = raw_starts[order]
        self.spec_ends = raw_ends[order]
        del raw_starts, raw_ends, order

        # Pack contiguous float32 peak arrays while releasing each chunk immediately (no reorder copy)
        self.mz_flat = np.empty(peak_cursor, dtype=np.float32)
        pos = 0
        for ci in range(len(mz_chunks)):
            c = mz_chunks[ci]
            mz_chunks[ci] = None
            if c is not None and len(c):
                self.mz_flat[pos : pos + len(c)] = c
                pos += len(c)
        del mz_chunks

        self.it_flat = np.empty(peak_cursor, dtype=np.float32)
        pos = 0
        for ci in range(len(it_chunks)):
            c = it_chunks[ci]
            it_chunks[ci] = None
            if c is not None and len(c):
                self.it_flat[pos : pos + len(c)] = c
                pos += len(c)
        del it_chunks
        pa.default_memory_pool().release_unused()
        gc.collect()

        first = np.r_[True, self.formula_keys_all[1:] != self.formula_keys_all[:-1]]
        self.unique_fkeys = self.formula_keys_all[first]
        self.starts = np.r_[np.flatnonzero(first), n].astype(np.int64)
        self.seconds_to_build = round(time.time() - t0, 2)

    def span(self, formula_key: int) -> tuple[int, int]:
        fk = np.uint64(formula_key)
        i = int(np.searchsorted(self.unique_fkeys, fk))
        if i < len(self.unique_fkeys) and self.unique_fkeys[i] == fk:
            return int(self.starts[i]), int(self.starts[i + 1])
        return 0, 0


def find_predicted_grounded_parents(
    mol_ids: Sequence[str],
    mol_top_formulas: Mapping[str, Sequence[int]],
    spectra: Mapping[str, Any],
    pred_index: PredictedParentIndex,
    *,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    deltas: Sequence[tuple[int, ...]] = VNG.UNIQUE_DELTAS,
    max_parents_per_mol: int = 8,
    min_modcos: float = 0.50,
    min_matched_peaks: int = 4,
    metric: str = "modcos",
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Find top-K GLACIER v2 predicted-spectrum unmeasured COCONUT 2.0 parents per query molecule.

    Strictly enforces `excluded_parent_keys_by_mol` (Condition B answer masking: never uses the
    deleted answer's key/IK14 as a parent) and polarity matching (`pos` vs `+`, `neg` vs `-`).
    Supports `metric="modcos"` (legacy bit-exact) and `metric="hybrid_60_mp"`
    (`0.50*modcos + 0.35*mod_entropy + 0.15*min(n_matched, 12)/12`).
    """
    if metric not in VALID_PARENT_METRICS:
        raise ValueError(f"Unsupported predicted parent metric {metric!r}; expected one of {VALID_PARENT_METRICS}")
    use_hybrid = metric == "hybrid_60_mp"
    t0 = time.time()
    n_mol = len(mol_ids)
    smol = np.asarray(spectra["mol"], np.int64)
    qprec = np.asarray(spectra["precursor_mz"], np.float64)
    qoff = np.asarray(spectra["off"], np.int64)
    qmz_all = np.asarray(spectra["mz"], np.float64)
    qit_all = np.asarray(spectra["it"], np.float64)
    qpol = np.array([POL_NEG if str(a or "").strip().endswith("-") else POL_POS for a in spectra["adduct"]], dtype=np.int8)

    spec_by_mol: list[list[int]] = [[] for _ in range(n_mol)]
    for si, mi in enumerate(smol.tolist()):
        if 0 <= mi < n_mol:
            spec_by_mol[mi].append(si)

    delta_list = list(deltas)
    delta_masses = [float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in delta_list]

    parents_by_mol: dict[str, list[dict[str, Any]]] = {}
    n_pairs_scored = 0
    n_excluded_hits = 0
    n_mols_with_parent = 0

    for mi, mid in enumerate(mol_ids):
        mid_s = str(mid)
        q_sis = spec_by_mol[mi]
        fkeys = mol_top_formulas.get(mid_s, ())
        if not q_sis or not fkeys:
            parents_by_mol[mid_s] = []
            continue

        # Condition B answer masking: strip both full keys and IK14 prefixes
        excl_raw = excluded_parent_keys_by_mol.get(mid_s, ()) if excluded_parent_keys_by_mol else ()
        excl_ik14 = {str(k)[:14] for k in excl_raw}

        # Pre-extract query spectra slices
        q_slices = []
        for si in q_sis:
            lo, hi = int(qoff[si]), int(qoff[si + 1])
            if hi > lo:
                q_slices.append((int(qpol[si]), float(qprec[si]), qmz_all[lo:hi], qit_all[lo:hi]))
        if not q_slices:
            parents_by_mol[mid_s] = []
            continue
        q_pols_present = {x[0] for x in q_slices}

        best_by_parent: dict[tuple[str, int, tuple[int, ...]], dict[str, Any]] = {}
        for tfk in fkeys:
            tfk_i = int(tfk)
            tc = rules.unpack_keys([tfk_i])[0]
            for di, d in enumerate(delta_list):
                pfk = VNG.parent_formula_key(tc, d)
                if pfk is None:
                    continue
                a, b = pred_index.span(pfk)
                if b <= a:
                    continue
                dmz = delta_masses[di]
                for prow in range(a, b):
                    ppol = int(pred_index.polarity[prow])
                    if ppol not in q_pols_present:
                        continue
                    pik = pred_index.ik14s[prow]
                    if excl_ik14 and pik in excl_ik14:
                        n_excluded_hits += 1
                        continue
                    s0, s1 = int(pred_index.spec_starts[prow]), int(pred_index.spec_ends[prow])
                    pmz = np.asarray(pred_index.mz_flat[s0:s1], dtype=np.float64)
                    pit = np.asarray(pred_index.it_flat[s0:s1], dtype=np.float64)
                    ppr = float(pred_index.precursor_mz[prow])

                    b_sc, b_mc, b_me, b_mp = 0.0, 0.0, 0.0, 0
                    for qp, qpr, qmz, qit in q_slices:
                        if qp != ppol:
                            continue
                        n_pairs_scored += 1
                        if use_hybrid:
                            mc, me, mp = _modified_cosine_and_entropy_one(
                                qmz, qit, qpr, pmz, pit, ppr, dmz, tol, below_precursor
                            )
                            mc_f, me_f, mp_i = float(mc), float(me), int(mp)
                            sc_f = 0.50 * mc_f + 0.35 * me_f + 0.15 * (min(mp_i, 12) / 12.0)
                        else:
                            mc, mp = VNG._modified_cosine_one(qmz, qit, qpr, pmz, pit, ppr, dmz, tol, below_precursor)
                            mc_f, me_f, mp_i = float(mc), 0.0, int(mp)
                            sc_f = mc_f
                        if sc_f > b_sc or (sc_f == b_sc and mp_i > b_mp):
                            b_sc, b_mc, b_me, b_mp = sc_f, mc_f, me_f, mp_i

                    if b_sc >= min_modcos and b_mp >= min_matched_peaks:
                        pkey_id = (pik, tfk_i, d)
                        prev = best_by_parent.get(pkey_id)
                        if prev is None or b_sc > prev["parent_score"]:
                            best_by_parent[pkey_id] = {
                                "target_fkey": tfk_i,
                                "delta": d,
                                "parent_key": pik,
                                "parent_ik14": pik,
                                "parent_smiles": pred_index.smiles[prow],
                                "parent_polarity": "pos" if ppol == POL_POS else "neg",
                                "modcos": b_mc,
                                "mod_entropy": b_me,
                                "parent_score": b_sc,
                                "n_matched": b_mp,
                            }

        ranked = sorted(
            best_by_parent.values(),
            key=lambda r: (-r["parent_score"], -r["n_matched"], r["parent_ik14"]),
        )
        # Keep top max_parents_per_mol unique parent_ik14s
        chosen: list[dict[str, Any]] = []
        seen_ik: set[str] = set()
        for rec in ranked:
            if rec["parent_ik14"] in seen_ik:
                continue
            seen_ik.add(rec["parent_ik14"])
            chosen.append(rec)
            if len(chosen) >= max_parents_per_mol:
                break
        parents_by_mol[mid_s] = chosen
        if chosen:
            n_mols_with_parent += 1

    stats = {
        "n_molecules": n_mol,
        "n_pairs_scored": n_pairs_scored,
        "n_excluded_parent_hits": n_excluded_hits,
        "molecules_with_grounded_parent": n_mols_with_parent,
        "seconds": round(time.time() - t0, 2),
    }
    return parents_by_mol, stats


def generate_predicted_parent_candidates(
    parents_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    idx: Index | None = None,
    *,
    mmp_lib: MEG.MMPLibrary | None = None,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    existing_live_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_virtual_per_mol: int = 24,
    max_products_per_parent: int = 12,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Expand predicted-grounded unmeasured COCONUT 2.0 parents into 1-step novel candidates.

    Strictly parent-only (NEVER looks up generated children in `PredictedParentIndex`).
    Deduplicates against `idx` (exempting `deleted_keys_by_mol` in Condition B) and
    `existing_live_keys_by_mol` (isolated fallback).
    """
    t0 = time.time()
    out: dict[str, list[dict[str, Any]]] = {}
    known_fk_cache: dict[int, set[str]] = {}
    n_total = 0

    def _known_keys(fk: int) -> set[str]:
        if idx is None:
            return set()
        if fk not in known_fk_cache:
            lo, hi = idx.span(fk)
            known_fk_cache[fk] = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
        return known_fk_cache[fk]

    for mid, plist in parents_by_mol.items():
        mid_s = str(mid)
        del_keys = deleted_keys_by_mol.get(mid_s, set()) if deleted_keys_by_mol else set()
        live_keys = existing_live_keys_by_mol.get(mid_s, set()) if existing_live_keys_by_mol else set()

        by_key: dict[str, dict[str, Any]] = {}
        for p in plist:
            raw_psmi = p.get("parent_smiles")
            if raw_psmi is None:
                continue
            psmi = str(raw_psmi).strip()
            if not psmi:
                continue
            tfk = int(p["target_fkey"])
            delta = tuple(int(x) for x in p["delta"])
            pik = str(p["parent_ik14"])
            mc = float(p["modcos"])
            psc = float(p.get("parent_score", mc))
            mp = int(p["n_matched"])
            tc = rules.unpack_keys([tfk])[0]

            kset = _known_keys(tfk) - del_keys if del_keys else _known_keys(tfk)

            # 1. vnp1 CURATED_REACTIONS
            rxns = VNG.REACTIONS_BY_DELTA.get(delta, ())
            if rxns:
                pmol = VNG._prepare_parent_mol(psmi)
                if pmol is not None:
                    for rxn in rxns:
                        for prod_smi in VNG.apply_reaction_to_mol(pmol, rxn, tc, max_products=max_products_per_parent):
                            if not prod_smi:
                                continue
                            try:
                                ck = structures.competition_key(prod_smi)
                            except Exception:
                                continue
                            if not ck or ck in kset or ck in live_keys:
                                continue
                            prev = by_key.get(ck)
                            if prev is None or psc > prev.get("parent_score", prev["parent_modcos"]):
                                by_key[ck] = {
                                    "molecule_id": mid_s,
                                    "key": ck,
                                    "smiles": prod_smi,
                                    "formula_key": tfk,
                                    "source": "pred_parent_vnp1",
                                    "best_parent_key": pik,
                                    "parent_modcos": mc,
                                    "parent_score": psc,
                                    "parent_n_matched": mp,
                                    "best_reaction": rxn.name,
                                    "prior": 0.0,
                                    "is_generated": True,
                                    "promoted": False,
                                }

            # 2. Optional mmp_edit transforms
            if mmp_lib is not None:
                for prod in MEG.apply_mmp_transforms_to_mol(
                    psmi, tfk, delta, mmp_lib, max_products=max_products_per_parent, max_cut_bonds=18, max_h_add_sites=6,
                ):
                    try:
                        ck = structures.competition_key(prod["smiles"])
                    except Exception:
                        continue
                    if not ck or ck in kset or ck in live_keys:
                        continue
                    prev = by_key.get(ck)
                    if prev is None or psc > prev.get("parent_score", prev["parent_modcos"]):
                        by_key[ck] = {
                            "molecule_id": mid_s,
                            "key": ck,
                            "smiles": prod["smiles"],
                            "formula_key": tfk,
                            "source": "pred_parent_mmp",
                            "best_parent_key": pik,
                            "parent_modcos": mc,
                            "parent_score": psc,
                            "parent_n_matched": mp,
                            "best_reaction": str(prod["mmp_tx"]),
                            "prior": 0.0,
                            "is_generated": True,
                            "promoted": False,
                        }

        ranked = sorted(by_key.values(), key=lambda r: (-r.get("parent_score", r["parent_modcos"]), -r["parent_n_matched"], r["key"]))
        kept = ranked[:max_virtual_per_mol]
        out[mid_s] = kept
        n_total += len(kept)

    return out, {"n_molecules": len(out), "n_candidates": n_total, "seconds": round(time.time() - t0, 2)}
