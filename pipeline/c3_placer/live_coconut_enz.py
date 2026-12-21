"""Live Unannotated COCONUT Enzymatic Expansion Module (`pipeline.c3_placer.live_coconut_enz`).

Expands unannotated COCONUT natural products from the bundled GLACIER v2 predicted-parent
store (`coconut_glacier_parents.parquet`, 419,506 unique structures, 839,012 pos+neg
simulated spectra) using ZERO reference spectra:

  1. For a query molecule's blind top-K candidate formulas, gather all COCONUT parents whose
     exact formula equals `F_target - delta` across all 135 curated 1-step biosynthetic
     reactions (`VNG.CURATED_REACTIONS` + `GR.CONJUGATE_REACTIONS`), strictly skipping
     `protected_keys`, `excluded_backfill_keys`, and `excluded_parent_keys`.
  2. Rank candidate parents using TWO zero-reference-spectrum signals:
       - `Sim-GLACIER ModCos`: precursor-shifted modified cosine (`VNG._modified_cosine_one`,
         matching polarity, `tol=0.02`, `below_precursor=1.0`) against the query's real MS2
         spectra.
       - `ens4` cosine via the already-loaded `scorer_bundle.score_ens4_only` (zero extra
         checkpoints, skipping redundant `W13-C1 h1_bce` on cross-formula parents).
  3. Expand the deduplicated union `Top-{top_modcos} Sim-ModCos U Top-{top_ens4} ens4` with
     exact-delta `VNG + GR` reactions (`VNG._prepare_parent_mol` + `VNG.apply_reaction_to_mol`)
     into deduplicated stereo-free exact-formula novel candidates (`batch_competition_keys`),
     strictly excluding `known_by_fk`, `shortlist_keys`, `protected_keys`,
     `excluded_backfill_keys`, and `seen_keys`.
  4. Deterministically cap at `max_products` ordered by best parent rank
     (`min(rk_modcos, rk_ens4)`, tie-broken by best score and competition key) ONLY when raw
     unique products exceed `max_products`. Returned products are intended to bypass Tier-1
     truncation and enter Tier-2 `GLACIER v2 + W13-C1 h2` directly.

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from pipeline.formula import rules
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import virtual_np_grounded as VNG

PROTON_MASS: float = 1.007276
DEFAULT_MODCOS_TOL: float = 0.02
DEFAULT_BELOW_PRECURSOR: float = 1.0  # Matches Check C/C2 (`below_precursor=True` -> 1.0 Da)
DEFAULT_STORE_FILE: str = "$INPUTS/w12_coconut_glacier_parents/coconut_glacier_parents.parquet"
DEFAULT_EXTRA_STORE_FILE: str = "$INPUTS/w17_bioactive_898k/bioactive_898k_parents.parquet"

# 135 curated 1-step natural-product enzymatic reactions (67 VNG + 68 GR), non-zero deltas only.
CURATED_REACTIONS: tuple[VNG.Reaction, ...] = tuple(VNG.CURATED_REACTIONS) + tuple(GR.CONJUGATE_REACTIONS)
RXNS_BY_DELTA: dict[tuple[int, ...], tuple[VNG.Reaction, ...]] = {}
for _rxn in CURATED_REACTIONS:
    _d = tuple(int(x) for x in _rxn.delta)
    if any(x != 0 for x in _d):
        RXNS_BY_DELTA[_d] = (*RXNS_BY_DELTA.get(_d, ()), _rxn)

ALL_DELTAS: tuple[tuple[int, ...], ...] = tuple(RXNS_BY_DELTA.keys())
DELTA_MASS: dict[tuple[int, ...], float] = {
    d: float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in ALL_DELTAS
}


# ----------------------------------------------------------------------------- helpers


def _norm_key_set(keys: Iterable[str] | None) -> frozenset[str]:
    """Normalize key set so both full InChIKeys and 14-char competition keys match cleanly."""
    if not keys:
        return frozenset()
    out: set[str] = set()
    for k in keys:
        s = str(k or "").strip()
        if s:
            out.add(s)
            if len(s) > 14:
                out.add(s[:14])
    return frozenset(out)


def _norm_polarity(val: Any, adduct: Any = None) -> str:
    s = str(val or "").strip().lower()
    if s in ("neg", "-", "negative") or "neg" in s:
        return "neg"
    if s in ("pos", "+", "positive") or "pos" in s:
        return "pos"
    a = str(adduct or "").strip()
    if a.endswith("-"):
        return "neg"
    return "pos"


def _sorted_peak_arrays(mz: Any, inten: Any) -> tuple[np.ndarray, np.ndarray]:
    mz_a = np.ascontiguousarray(np.asarray(mz, dtype=np.float64))
    in_a = np.ascontiguousarray(np.asarray(inten, dtype=np.float64))
    if mz_a.ndim != 1 or in_a.ndim != 1 or mz_a.size == 0 or mz_a.size != in_a.size:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if mz_a.size > 1 and bool(np.any(mz_a[1:] < mz_a[:-1])):
        order = np.argsort(mz_a, kind="stable")
        mz_a = np.ascontiguousarray(mz_a[order], dtype=np.float64)
        in_a = np.ascontiguousarray(in_a[order], dtype=np.float64)
    return mz_a, in_a


def resolve_coconut_store_path(
    store_file: str | Path | None = None,
    *,
    opts: Mapping[str, Any] | None = None,
    base: Path | None = None,
) -> Path:
    """Resolve `coconut_glacier_parents.parquet` across local `$INPUTS`, Kaggle `/tmp`, and `/kaggle/input`.

    Search order:
      1. Direct local resolution of `store_file` (`$INPUTS`, `$ROOT`, `OUT`, absolute, or relative to `base`).
      2. `opts["deep_reach_predicted_parent_store"]` (fast `/tmp` staged copy on Kaggle) when `store_file` is
         unset or shares the same basename.
      3. Kaggle staging directories (`/tmp/deep_reach_predicted_parent_store`, `/tmp/ranker`).
      4. `live_stage.resolve_file(store_file, base)` (includes `/kaggle/input/**/<basename>`).
    """
    from pipeline.c3_placer.live_stage import resolve_file
    from pipeline.paths import INPUTS, OUT, ROOT

    raw = str(store_file or "").strip()
    opt_store = str((opts or {}).get("deep_reach_predicted_parent_store") or "").strip()

    if raw:
        # 1. Fast direct local check (no /kaggle/input glob yet).
        if raw.startswith("$INPUTS/") or raw.startswith("$ROOT/"):
            p = Path(raw.replace("$INPUTS", str(INPUTS), 1).replace("$ROOT", str(ROOT), 1))
            if p.is_file():
                return p
            if raw.startswith("$INPUTS/"):
                branch_p = OUT / raw[len("$INPUTS/") :]
                if branch_p.is_file():
                    return branch_p
            basename = p.name
        else:
            p = Path(raw)
            if p.is_absolute() and p.is_file():
                return p
            if base is not None and (Path(base) / raw).is_file():
                return Path(base) / raw
            basename = p.name

        # 2. Prefer already-staged Kaggle /tmp copy from opts if basenames match.
        if opt_store:
            op = Path(opt_store)
            if op.is_file() and op.name == basename:
                return op

        # 3. Common Kaggle staging directories.
        for d in (Path("/tmp/deep_reach_predicted_parent_store"), Path("/tmp/ranker")):
            cand = d / basename
            if cand.is_file():
                return cand

        # 4. Delegate to live_stage.resolve_file (handles /kaggle/input/**/<basename>).
        return resolve_file(raw, base)

    if opt_store and Path(opt_store).is_file():
        return Path(opt_store)

    return resolve_file(DEFAULT_STORE_FILE, base)


def resolve_extra_parent_store_path(
    extra_store_file: str | Path | None = None,
    *,
    base: Path | None = None,
) -> Path | None:
    """Resolve an optional extra parent structure store (e.g. `bioactive_898k_parents.parquet`).

    Returns `None` when `extra_store_file` is `None` or empty. Otherwise searches:
      1. Direct local `$INPUTS` (including branch `OUT`), `$ROOT`, absolute, or relative to `base`.
      2. Kaggle staging directories (`/tmp/ranker`, `/tmp/deep_reach_predicted_parent_store`).
      3. `live_stage.resolve_file(extra_store_file, base)` (includes `/kaggle/input/**/<basename>`).
    """
    raw = str(extra_store_file or "").strip()
    if not raw:
        return None

    from pipeline.c3_placer.live_stage import resolve_file
    from pipeline.paths import INPUTS, OUT, ROOT

    if raw.startswith("$INPUTS/") or raw.startswith("$ROOT/"):
        p = Path(raw.replace("$INPUTS", str(INPUTS), 1).replace("$ROOT", str(ROOT), 1))
        if p.is_file():
            return p
        if raw.startswith("$INPUTS/"):
            branch_p = OUT / raw[len("$INPUTS/") :]
            if branch_p.is_file():
                return branch_p
        basename = p.name
    else:
        p = Path(raw)
        if p.is_absolute() and p.is_file():
            return p
        if base is not None and (Path(base) / raw).is_file():
            return Path(base) / raw
        basename = p.name

    for d in (Path("/tmp/ranker"), Path("/tmp/deep_reach_predicted_parent_store")):
        cand = d / basename
        if cand.is_file():
            return cand

    return resolve_file(raw, base)


def extract_query_ms2_from_records(
    spectra_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[tuple[np.ndarray, np.ndarray, float, str]]]:
    """Convert already-loaded `live_twohop._spectra_records` dicts to `(mz, inten, prec_mz, pol)` tuples."""
    from pipeline.c3_placer.parent_pool import usable_spectrum

    out: dict[str, list[tuple[np.ndarray, np.ndarray, float, str]]] = {}
    for mid, recs in spectra_by_mol.items():
        lst: list[tuple[np.ndarray, np.ndarray, float, str]] = []
        for r in recs or ():
            if not usable_spectrum(r):
                continue
            mz_a, in_a = _sorted_peak_arrays(r.get("ms2_mzs"), r.get("ms2_normalized_intensities"))
            if mz_a.size == 0:
                continue
            prec = float(r["precursor_mz"])
            pol = _norm_polarity(r.get("ionization_mode"), r.get("adduct"))
            lst.append((mz_a, in_a, prec, pol))
        if lst:
            out[str(mid)] = lst
    return out


def extract_query_ms2_spectra(
    spectra_path: str | Path,
    mids: Sequence[str],
) -> dict[str, list[tuple[np.ndarray, np.ndarray, float, str]]]:
    """Read per-molecule real MS2 spectra `(mz, inten, prec_mz, pol)` once per batch from `spectra_path`."""
    p = Path(spectra_path)
    if not mids or not p.is_file():
        return {}
    import pyarrow.parquet as pq

    from pipeline.c3_placer.parent_pool import usable_spectrum

    avail = set(pq.read_schema(p).names)
    want = [
        c
        for c in ("molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "ionization_mode", "adduct")
        if c in avail
    ]
    if "molecule_id" not in want or "precursor_mz" not in want or "ms2_mzs" not in want:
        return {}
    tbl = pq.read_table(p, columns=want, filters=[("molecule_id", "in", [str(m) for m in mids])])
    d = tbl.to_pydict()
    n = tbl.num_rows
    if n == 0:
        return {}
    mids_col = d["molecule_id"]
    prec_col = d["precursor_mz"]
    mz_col = d["ms2_mzs"]
    it_col = d.get("ms2_normalized_intensities")
    pol_col = d.get("ionization_mode")
    add_col = d.get("adduct")

    out: dict[str, list[tuple[np.ndarray, np.ndarray, float, str]]] = defaultdict(list)
    for i in range(n):
        rec = {
            "precursor_mz": prec_col[i],
            "ms2_mzs": mz_col[i],
            "ms2_normalized_intensities": it_col[i] if it_col is not None else None,
        }
        if not usable_spectrum(rec):
            continue
        mz_a, in_a = _sorted_peak_arrays(rec["ms2_mzs"], rec["ms2_normalized_intensities"])
        if mz_a.size == 0:
            continue
        pol = _norm_polarity(pol_col[i] if pol_col is not None else None, add_col[i] if add_col is not None else None)
        out[str(mids_col[i])].append((mz_a, in_a, float(prec_col[i]), pol))
    return dict(out)


# ----------------------------------------------------------------------------- COCONUT Store


class CoconutEnzStore:
    """Compact in-memory index of unannotated COCONUT parents + pos/neg GLACIER v2 spectra.

    Loads `coconut_glacier_parents.parquet` once per batch into flat float32 peak arrays (~540 MB
    peak data for 839k spectra) indexed by `formula_key` -> parent indices, avoiding per-spectrum
    Python object overhead.
    """

    def __init__(
        self,
        store_path: str | Path,
        *,
        extra_store_path: str | Path | None = None,
        should_stop: Callable[[], bool] | None = None,
        batch_size: int = 65536,
    ) -> None:
        import pyarrow.parquet as pq

        t0 = time.perf_counter()
        self.path = Path(store_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"CoconutEnzStore: missing parquet file {self.path}")
        self.extra_path: Path | None = Path(extra_store_path) if extra_store_path is not None else None
        if self.extra_path is not None and not self.extra_path.is_file():
            raise FileNotFoundError(f"CoconutEnzStore: missing extra parent store {self.extra_path}")

        self.ik14: list[str] = []
        self.smiles: list[str] = []
        self.exact_mass: np.ndarray = np.zeros(0, dtype=np.float64)
        self.formula_key: np.ndarray = np.zeros(0, dtype=np.uint64)
        self.ik_to_pid: dict[str, int] = {}
        self.by_fk: dict[int, list[int]] = defaultdict(list)

        self._pos_mz: np.ndarray = np.zeros(0, dtype=np.float32)
        self._pos_inten: np.ndarray = np.zeros(0, dtype=np.float32)
        self._pos_span: np.ndarray = np.zeros((0, 2), dtype=np.int64)
        self._neg_mz: np.ndarray = np.zeros(0, dtype=np.float32)
        self._neg_inten: np.ndarray = np.zeros(0, dtype=np.float32)
        self._neg_span: np.ndarray = np.zeros((0, 2), dtype=np.int64)
        self.n_coconut_parents: int = 0
        self.n_extra_parents: int = 0
        self.n_total_parents: int = 0
        self.n_pos_spectra: int = 0
        self.n_neg_spectra: int = 0
        self.load_seconds: float = 0.0

        p_fk: list[int] = []
        p_em: list[float] = []
        pos_mz_chunks: list[np.ndarray] = []
        pos_it_chunks: list[np.ndarray] = []
        pos_spans: dict[int, tuple[int, int]] = {}
        pos_cursor = 0
        neg_mz_chunks: list[np.ndarray] = []
        neg_it_chunks: list[np.ndarray] = []
        neg_spans: dict[int, tuple[int, int]] = {}
        neg_cursor = 0

        pf = pq.ParquetFile(str(self.path))
        cols = ["ik14", "smiles", "formula_key", "exact_mass", "polarity", "mz", "inten"]
        for batch in pf.iter_batches(batch_size=max(1024, int(batch_size)), columns=cols):
            if should_stop is not None and should_stop():
                raise TimeoutError("CoconutEnzStore load interrupted by deadline")
            iks = batch.column(0).to_pylist()
            smis = batch.column(1).to_pylist()
            fks = batch.column(2).to_numpy(zero_copy_only=False)
            ems = batch.column(3).to_numpy(zero_copy_only=False)
            pols = batch.column(4).to_pylist()

            mz_arr = batch.column(5)
            it_arr = batch.column(6)
            mz_valid = ~mz_arr.is_null().to_numpy(zero_copy_only=False)
            it_valid = ~it_arr.is_null().to_numpy(zero_copy_only=False)
            mz_offs = mz_arr.offsets.to_numpy(zero_copy_only=False)
            it_offs = it_arr.offsets.to_numpy(zero_copy_only=False)
            mz_vals = mz_arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            it_vals = it_arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

            n_b = len(iks)
            b_pos_mz: list[np.ndarray] = []
            b_pos_it: list[np.ndarray] = []
            b_neg_mz: list[np.ndarray] = []
            b_neg_it: list[np.ndarray] = []

            for i in range(n_b):
                ik = str(iks[i] or "").strip()[:14]
                if not ik:
                    continue
                pid = self.ik_to_pid.get(ik)
                if pid is None:
                    pid = len(self.ik14)
                    self.ik_to_pid[ik] = pid
                    self.ik14.append(ik)
                    self.smiles.append(str(smis[i] or ""))
                    fk_i = int(fks[i])
                    p_fk.append(fk_i)
                    p_em.append(float(ems[i]))
                    self.by_fk[fk_i].append(pid)

                if not (mz_valid[i] and it_valid[i]):
                    continue
                a0, a1 = int(mz_offs[i]), int(mz_offs[i + 1])
                b0, b1 = int(it_offs[i]), int(it_offs[i + 1])
                ln = a1 - a0
                if ln <= 0 or ln != (b1 - b0):
                    continue
                pol = _norm_polarity(pols[i])
                if pol == "pos":
                    if pid not in pos_spans:
                        pos_spans[pid] = (pos_cursor, pos_cursor + ln)
                        pos_cursor += ln
                        b_pos_mz.append(mz_vals[a0:a1])
                        b_pos_it.append(it_vals[b0:b1])
                else:
                    if pid not in neg_spans:
                        neg_spans[pid] = (neg_cursor, neg_cursor + ln)
                        neg_cursor += ln
                        b_neg_mz.append(mz_vals[a0:a1])
                        b_neg_it.append(it_vals[b0:b1])

            if b_pos_mz:
                pos_mz_chunks.append(np.concatenate(b_pos_mz))
                pos_it_chunks.append(np.concatenate(b_pos_it))
            if b_neg_mz:
                neg_mz_chunks.append(np.concatenate(b_neg_mz))
                neg_it_chunks.append(np.concatenate(b_neg_it))

        self.n_coconut_parents = len(self.ik14)

        if self.extra_path is not None:
            epf = pq.ParquetFile(str(self.extra_path))
            ecols = ["ik14", "smiles", "formula_key", "exact_mass"]
            for batch in epf.iter_batches(batch_size=max(1024, int(batch_size)), columns=ecols):
                if should_stop is not None and should_stop():
                    raise TimeoutError("CoconutEnzStore extra store load interrupted by deadline")
                e_iks = batch.column(0).to_pylist()
                e_smis = batch.column(1).to_pylist()
                e_fks = batch.column(2).to_numpy(zero_copy_only=False)
                e_ems = batch.column(3).to_numpy(zero_copy_only=False)
                for i in range(len(e_iks)):
                    ik = str(e_iks[i] or "").strip()[:14]
                    if not ik or ik in self.ik_to_pid:
                        continue
                    pid = len(self.ik14)
                    self.ik_to_pid[ik] = pid
                    self.ik14.append(ik)
                    self.smiles.append(str(e_smis[i] or ""))
                    fk_i = int(e_fks[i])
                    p_fk.append(fk_i)
                    p_em.append(float(e_ems[i]))
                    self.by_fk[fk_i].append(pid)

        n_par = len(self.ik14)
        self.n_extra_parents = n_par - self.n_coconut_parents
        self.n_total_parents = n_par
        self.formula_key = np.asarray(p_fk, dtype=np.uint64)
        self.exact_mass = np.asarray(p_em, dtype=np.float64)
        self.by_fk = dict(self.by_fk)

        self._pos_span = np.zeros((n_par, 2), dtype=np.int64)
        for pid, (s0, s1) in pos_spans.items():
            self._pos_span[pid, 0] = s0
            self._pos_span[pid, 1] = s1
        self._neg_span = np.zeros((n_par, 2), dtype=np.int64)
        for pid, (s0, s1) in neg_spans.items():
            self._neg_span[pid, 0] = s0
            self._neg_span[pid, 1] = s1

        if pos_mz_chunks:
            self._pos_mz = np.concatenate(pos_mz_chunks).astype(np.float32, copy=False)
            self._pos_inten = np.concatenate(pos_it_chunks).astype(np.float32, copy=False)
        del pos_mz_chunks, pos_it_chunks
        if neg_mz_chunks:
            self._neg_mz = np.concatenate(neg_mz_chunks).astype(np.float32, copy=False)
            self._neg_inten = np.concatenate(neg_it_chunks).astype(np.float32, copy=False)
        del neg_mz_chunks, neg_it_chunks

        self.n_pos_spectra = len(pos_spans)
        self.n_neg_spectra = len(neg_spans)
        self.load_seconds = round(time.perf_counter() - t0, 3)

    @property
    def n_parents(self) -> int:
        return len(self.ik14)

    @property
    def n_formulas(self) -> int:
        return len(self.by_fk)

    def get_spectrum(self, pid: int, polarity: str) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Return sorted contiguous float64 `(mz, inten, exact_mass)` for `(pid, polarity)`, or `None`."""
        if polarity == "pos":
            s0 = int(self._pos_span[pid, 0])
            s1 = int(self._pos_span[pid, 1])
            if s1 <= s0:
                return None
            mz = np.asarray(self._pos_mz[s0:s1], dtype=np.float64)
            it = np.asarray(self._pos_inten[s0:s1], dtype=np.float64)
        else:
            s0 = int(self._neg_span[pid, 0])
            s1 = int(self._neg_span[pid, 1])
            if s1 <= s0:
                return None
            mz = np.asarray(self._neg_mz[s0:s1], dtype=np.float64)
            it = np.asarray(self._neg_inten[s0:s1], dtype=np.float64)
        if mz.size > 1 and bool(np.any(mz[1:] < mz[:-1])):
            order = np.argsort(mz, kind="stable")
            mz = np.ascontiguousarray(mz[order], dtype=np.float64)
            it = np.ascontiguousarray(it[order], dtype=np.float64)
        else:
            mz = np.ascontiguousarray(mz, dtype=np.float64)
            it = np.ascontiguousarray(it, dtype=np.float64)
        return mz, it, float(self.exact_mass[pid])

    def spec_for_ik14(self, ik14: str, polarity: str) -> tuple[np.ndarray, np.ndarray, float] | None:
        pid = self.ik_to_pid.get(str(ik14).strip()[:14])
        if pid is None:
            return None
        return self.get_spectrum(pid, _norm_polarity(polarity))

    def close(self) -> None:
        self.ik14.clear()
        self.smiles.clear()
        self.ik_to_pid.clear()
        self.by_fk.clear()
        self.exact_mass = np.zeros(0, dtype=np.float64)
        self.formula_key = np.zeros(0, dtype=np.uint64)
        self._pos_mz = np.zeros(0, dtype=np.float32)
        self._pos_inten = np.zeros(0, dtype=np.float32)
        self._pos_span = np.zeros((0, 2), dtype=np.int64)
        self._neg_mz = np.zeros(0, dtype=np.float32)
        self._neg_inten = np.zeros(0, dtype=np.float32)
        self._neg_span = np.zeros((0, 2), dtype=np.int64)
        self.n_coconut_parents = 0
        self.n_extra_parents = 0
        self.n_total_parents = 0
        self.n_pos_spectra = 0
        self.n_neg_spectra = 0


_STORE_CACHE: dict[tuple[str, str | None], CoconutEnzStore] = {}


def get_coconut_enz_store(
    store_path: str | Path,
    *,
    extra_store_path: str | Path | None = None,
    should_stop: Callable[[], bool] | None = None,
    batch_size: int = 65536,
    use_cache: bool = True,
) -> CoconutEnzStore:
    """Return a `CoconutEnzStore`, optionally cached by `(resolved_store_path, resolved_extra_store_path)`."""
    sp = Path(store_path).resolve()
    ep = Path(extra_store_path).resolve() if extra_store_path is not None else None
    key = (str(sp), str(ep) if ep is not None else None)
    if use_cache:
        cached = _STORE_CACHE.get(key)
        if cached is not None and cached.n_total_parents > 0:
            return cached
    store = CoconutEnzStore(sp, extra_store_path=ep, should_stop=should_stop, batch_size=batch_size)
    if use_cache:
        _STORE_CACHE[key] = store
    return store


def clear_coconut_enz_store_cache() -> None:
    """Close and clear all cached `CoconutEnzStore` instances."""
    for st in _STORE_CACHE.values():
        try:
            st.close()
        except Exception:
            pass
    _STORE_CACHE.clear()


# ----------------------------------------------------------------------------- Per-molecule generation


def _score_ens4_parents(
    scorer_bundle: Any,
    mid: str,
    smiles: Sequence[str],
    *,
    deadline: Any = None,
    chunk_size: int = 512,
    score_ens4_fn: Callable[[Any, str, Sequence[str], Any, int], tuple[np.ndarray, bool]] | None = None,
) -> tuple[np.ndarray, bool]:
    """Score parent SMILES by `ens4` cosine in deadline-bounded chunks."""
    n = len(smiles)
    if n == 0:
        return np.zeros(0, dtype=np.float64), False
    if deadline is not None and deadline.should_stop():
        return np.full(n, np.nan, dtype=np.float64), True
    if score_ens4_fn is not None:
        return score_ens4_fn(scorer_bundle, mid, smiles, deadline, chunk_size)
    if deadline is not None and hasattr(deadline, "remaining_seconds") and hasattr(deadline, "elapsed_seconds"):
        from pipeline.c3_placer.live_glacier_search import _score_ens4_chunked

        return _score_ens4_chunked(scorer_bundle, mid, smiles, deadline=deadline, chunk_size=chunk_size)

    out = np.full(n, np.nan, dtype=np.float64)
    cs = max(1, int(chunk_size))
    s0 = 0
    while s0 < n:
        if deadline is not None and deadline.should_stop():
            return out, True
        s1 = min(n, s0 + cs)
        sub = smiles[s0:s1]
        if hasattr(scorer_bundle, "score_ens4_only"):
            vals = scorer_bundle.score_ens4_only(mid, sub)
        elif hasattr(scorer_bundle, "score_tier1"):
            vals, _ = scorer_bundle.score_tier1(mid, sub, [""] * len(sub))
        else:
            vals = np.full(len(sub), np.nan, dtype=np.float64)
        out[s0:s1] = np.asarray(vals, dtype=np.float64)
        s0 = s1
    return out, False


def generate_coconut_enz_candidates(
    mid: str,
    *,
    store: CoconutEnzStore,
    target_formulas: Sequence[tuple[int, float]],
    query_ms2: Sequence[tuple[np.ndarray, np.ndarray, float, str]],
    scorer_bundle: Any,
    known_by_fk: Mapping[int, frozenset[str]],
    shortlist_keys: frozenset[str],
    protected_keys: frozenset[str],
    excluded_backfill_keys: frozenset[str] = frozenset(),
    excluded_parent_keys: frozenset[str] = frozenset(),
    seen_keys: frozenset[str] | set[str] = frozenset(),
    top_formulas: int = 10,
    top_modcos: int = 100,
    top_ens4: int = 300,
    max_products: int = 800,
    modcos_tol: float = DEFAULT_MODCOS_TOL,
    below_precursor: float | bool = DEFAULT_BELOW_PRECURSOR,
    n_threads: int = 4,
    ens4_chunk_size: int = 512,
    deadline: Any = None,
    score_ens4_fn: Callable[[Any, str, Sequence[str], Any, int], tuple[np.ndarray, bool]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], bool]:
    """Generate novel exact-formula enzymatic products from unannotated COCONUT parents for one molecule.

    Returns `(candidates, stats, hit_deadline)`.
    """
    from pipeline.c3_placer.live_glacier_search import batch_competition_keys

    stats: dict[str, int] = {
        "coconut_parents_cand": 0,
        "coconut_parents_scored": 0,
        "coconut_parents_selected": 0,
        "coconut_prods_raw": 0,
        "coconut_prods_gen": 0,
    }
    if not target_formulas or max_products <= 0 or top_formulas <= 0 or (top_modcos <= 0 and top_ens4 <= 0):
        return [], stats, False
    if deadline is not None and deadline.should_stop():
        return [], stats, True

    excl_parents = (
        _norm_key_set(protected_keys)
        | _norm_key_set(excluded_backfill_keys)
        | _norm_key_set(excluded_parent_keys)
    )
    excl_cands = (
        _norm_key_set(shortlist_keys)
        | _norm_key_set(protected_keys)
        | _norm_key_set(excluded_backfill_keys)
        | _norm_key_set(seen_keys)
    )

    # 1. Gather all matching-delta COCONUT parents across target_formulas[:top_formulas].
    #    pid -> list of (delta, target_fk, formula_rank, formula_llr, target_counts)
    by_pid: dict[int, list[tuple[tuple[int, ...], int, int, float, np.ndarray]]] = {}
    seen_pid_dfk: set[tuple[int, tuple[int, ...], int]] = set()
    active_formulas = list(target_formulas[: int(top_formulas)])

    for f_rank, (fk_raw, llr_raw) in enumerate(active_formulas, start=1):
        if deadline is not None and deadline.should_stop():
            return [], stats, True
        fk = int(fk_raw)
        llr = float(llr_raw)
        fc = rules.unpack_keys([fk])[0].astype(np.int64)
        for delta in ALL_DELTAS:
            pfk = VNG.parent_formula_key(fc, delta)
            if pfk is None:
                continue
            pids = store.by_fk.get(int(pfk))
            if not pids:
                continue
            for pid in pids:
                ik = store.ik14[pid]
                if ik in excl_parents:
                    continue
                sig = (pid, delta, fk)
                if sig in seen_pid_dfk:
                    continue
                seen_pid_dfk.add(sig)
                by_pid.setdefault(pid, []).append((delta, fk, f_rank, llr, fc))

    if not by_pid:
        return [], stats, False

    # Deterministic parent ordering independent of parquet row order.
    cand_pids = sorted(by_pid.keys(), key=lambda pid: store.ik14[pid])
    n_par = len(cand_pids)
    stats["coconut_parents_cand"] = n_par

    if deadline is not None and deadline.should_stop():
        return [], stats, True

    # 2a. Signal 2 (`ens4` cosine using already-loaded scorer_bundle, skipping W13-C1 h1_bce).
    p_smis = [store.smiles[pid] for pid in cand_pids]
    e4_scores, stopped_e4 = _score_ens4_parents(
        scorer_bundle,
        str(mid),
        p_smis,
        deadline=deadline,
        chunk_size=ens4_chunk_size,
        score_ens4_fn=score_ens4_fn,
    )
    if stopped_e4:
        return [], stats, True

    # 2b. Signal 1 (`Sim-GLACIER ModCos` against query's real MS2 spectra, matching polarity).
    #     Extra parents without simulated spectra have (0, 0) spans and are skipped in O(1).
    tol = float(modcos_tol)
    below_prec = float(below_precursor)
    mc_scores = np.zeros(n_par, dtype=np.float64)
    mp_scores = np.zeros(n_par, dtype=np.int32)
    is_coco_par = np.array([pid < store.n_coconut_parents for pid in cand_pids], dtype=bool)
    q_specs = list(query_ms2 or ())

    if q_specs:
        pos_span = store._pos_span
        neg_span = store._neg_span
        for i, pid in enumerate(cand_pids):
            if (i & 31) == 0 and deadline is not None and deadline.should_stop():
                return [], stats, True
            if pos_span[pid, 1] <= pos_span[pid, 0] and neg_span[pid, 1] <= neg_span[pid, 0]:
                continue
            dmzs = {DELTA_MASS[t[0]] for t in by_pid[pid]}
            best_mc = 0.0
            best_mp = 0
            for qmz, qin, qprec, pol in q_specs:
                sp = store.get_spectrum(pid, pol)
                if sp is None:
                    continue
                pmz_a, pin_a, pmass = sp
                if pmz_a.size == 0:
                    continue
                pprec = pmass + (PROTON_MASS if pol == "pos" else -PROTON_MASS)
                for dmz in dmzs:
                    mc, mp = VNG._modified_cosine_one(
                        qmz, qin, float(qprec), pmz_a, pin_a, float(pprec), float(dmz), tol, below_prec
                    )
                    if mc > best_mc or (mc == best_mc and mp > best_mp):
                        best_mc = float(mc)
                        best_mp = int(mp)
            mc_scores[i] = best_mc
            mp_scores[i] = best_mp

    stats["coconut_parents_scored"] = n_par

    # 3. Select deduplicated union Top-{top_modcos} Sim-ModCos U Top-{top_ens4} ens4.
    #    When extra (spectrum-less) parents are loaded, keep them out of Sim-ModCos top-K slots
    #    so they are ranked strictly by ens4 (while extra_store_path=None stays bit-exact).
    if store.n_extra_parents > 0:
        safe_mc = np.where(is_coco_par & np.isfinite(mc_scores), mc_scores, -np.inf)
    else:
        safe_mc = np.where(np.isfinite(mc_scores), mc_scores, -np.inf)
    safe_e4 = np.where(np.isfinite(e4_scores), e4_scores, -np.inf)
    ord_mc = np.argsort(-safe_mc, kind="mergesort")
    ord_e4 = np.argsort(-safe_e4, kind="mergesort")

    rk_mc = np.empty(n_par, dtype=np.int64)
    rk_mc[ord_mc] = np.arange(n_par, dtype=np.int64)
    rk_e4 = np.empty(n_par, dtype=np.int64)
    rk_e4[ord_e4] = np.arange(n_par, dtype=np.int64)

    k_mc = max(0, int(top_modcos))
    k_e4 = max(0, int(top_ens4))
    mc_top = ord_mc[:k_mc].tolist()
    if store.n_extra_parents > 0:
        mc_top = [i for i in mc_top if is_coco_par[i]]
    sel_p_idx = list(dict.fromkeys(mc_top + ord_e4[:k_e4].tolist()))
    stats["coconut_parents_selected"] = len(sel_p_idx)
    if not sel_p_idx:
        return [], stats, False

    # 4. Expand matching VNG + GR reactions on selected parents.
    raw_rows: list[tuple[str, int, int, float, str, str, int, float, float, float]] = []
    hit_deadline = False

    for idx in sel_p_idx:
        if deadline is not None and deadline.should_stop():
            hit_deadline = True
            break
        pid = cand_pids[idx]
        ik = store.ik14[pid]
        psmi = store.smiles[pid]
        pmol = VNG._prepare_parent_mol(psmi)
        if pmol is None:
            continue
        if store.n_extra_parents > 0 and not is_coco_par[idx]:
            best_rank = int(rk_e4[idx])
        else:
            best_rank = int(min(rk_mc[idx], rk_e4[idx]))
        p_mc = float(mc_scores[idx]) if math.isfinite(mc_scores[idx]) else 0.0
        p_mp = float(mp_scores[idx])
        p_e4 = float(e4_scores[idx]) if math.isfinite(e4_scores[idx]) else -1e9
        p_score = p_e4 if (store.n_extra_parents > 0 and not is_coco_par[idx]) else max(p_mc, p_e4)

        for delta, fk, f_rank, llr, fc in by_pid[pid]:
            for rxn in RXNS_BY_DELTA.get(delta, ()):
                prods = VNG.apply_reaction_to_mol(pmol, rxn, fc)
                for prod_smi in prods:
                    raw_rows.append((prod_smi, fk, f_rank, llr, rxn.name, ik, best_rank, p_mc, p_mp, p_score))

    if not raw_rows:
        return [], stats, hit_deadline

    # Batch-compute stereo-free competition keys once across all generated product SMILES.
    unique_smis = list(dict.fromkeys(r[0] for r in raw_rows))
    unique_keys = batch_competition_keys(unique_smis, n_threads=n_threads)
    smi_to_key = dict(zip(unique_smis, unique_keys))

    known_norm: dict[int, frozenset[str]] = {}
    prods_by_key: dict[str, dict[str, Any]] = {}

    for prod_smi, fk, f_rank, llr, rxn_name, p_ik, best_rank, p_mc, p_mp, p_score in raw_rows:
        ck = smi_to_key.get(prod_smi, "")
        if not ck or ck in excl_cands:
            continue
        k_fk = known_norm.get(fk)
        if k_fk is None:
            k_fk = _norm_key_set(known_by_fk.get(fk, ()))
            known_norm[fk] = k_fk
        if ck in k_fk:
            continue

        cur = prods_by_key.get(ck)
        if cur is None:
            prods_by_key[ck] = {
                "key": ck,
                "smiles": prod_smi,
                "formula_key": int(fk),
                "formula_rank": int(f_rank),
                "formula_llr": float(llr),
                "edit_hops": 1.0,
                "n_routes": 1.0,
                "parent_modcos": float(p_mc),
                "parent_n_matched": float(p_mp),
                "min_parent_rank": float(best_rank + 1),
                "best_parent_key": str(p_ik),
                "seed_source": "coconut_enz",
                "operator": str(rxn_name),
                "search_round": 0,
                "round_found": 0,
                "_sort_rank": int(best_rank),
                "_sort_score": float(p_score),
            }
        else:
            cur["n_routes"] += 1.0
            if best_rank < cur["_sort_rank"] or (best_rank == cur["_sort_rank"] and p_score > cur["_sort_score"]):
                cur["_sort_rank"] = int(best_rank)
                cur["_sort_score"] = float(p_score)
                cur["min_parent_rank"] = float(best_rank + 1)
                cur["best_parent_key"] = str(p_ik)
                cur["operator"] = str(rxn_name)
                cur["smiles"] = prod_smi
            if p_mc > cur["parent_modcos"]:
                cur["parent_modcos"] = float(p_mc)
            if p_mp > cur["parent_n_matched"]:
                cur["parent_n_matched"] = float(p_mp)

    stats["coconut_prods_raw"] = len(prods_by_key)
    if not prods_by_key:
        return [], stats, hit_deadline

    # 5. Deterministic ordering by best parent rank (`min(rk_modcos, rk_ens4)`), tie-broken by score & key.
    ordered = sorted(
        prods_by_key.values(),
        key=lambda r: (r["_sort_rank"], -r["_sort_score"], r["key"]),
    )
    cap = int(max_products)
    if len(ordered) > cap:
        ordered = ordered[:cap]
    for r in ordered:
        r.pop("_sort_rank", None)
        r.pop("_sort_score", None)

    stats["coconut_prods_gen"] = len(ordered)
    return ordered, stats, hit_deadline
