"""Phase 0 headroom audit for dual-parent complementary-peak recombination (Deep Research Idea #29, Track 2).

The idea: when no single reference parent holds both the core and the substituent of a missing answer, take two
spectrally matched reference parents P_i and P_j of the query, cut each once with RDKit's `rdMMPA` (one cut), and
stitch a piece of P_i to a piece of P_j when the two pieces' formulas add up to the query's formula. The research
report keeps only pairs whose matched query peaks expand each other's coverage:
|mask_i U mask_j| >= max(|mask_i|, |mask_j|) + 2.

This script measures how many answers that rule can reach before anything is built. It reads no label except to
delete the answer (Condition B) and to check whether a generated structure is the answer.

Terms
-----
- Condition A: the answer is present in the index (harm side). Condition B: the answer is deleted from the index and
  may not be a parent (gain side). A parent is "the answer" when its key is one of the answer's accepted keys
  (`metric_key`), the answer's plain InChIKey block (`plain_ik14`), or the key of any reference spectrum that the
  `noref` hide file hides for that molecule (the answer's identity group, aliases included).
- Target formulas: the top-2 formulas by `formula_rank` of the dev04 cube's candidate rows; in Condition B, of the
  rows left after the answer's rows are deleted (what the formula stage passes on with the answer deleted). The
  evaluation runs' formula stage used 10 ppm with no timsTOF offset (recorded per dataset).
- Parent sets (both measured; neither reads a label beyond the deletion):
  * `open`: the 12 reference-library parents (`RefParentIndex`) with the highest modified cosine >= 0.45 to any of
    the query's spectra, over every reference spectrum of the query's adduct (or the shipped compatible adduct) whose
    parent's neutral mass is within 350 Da of the query's (precursor-derived) neutral mass. The mass shift is the
    neutral mass difference. This is the widest honest reading of "the top-12 parents".
  * `shipped_deltas`: the 12 best parents (modified cosine >= 0.45) that the shipped parent searches can find: parents
    whose formula is one of the shipped formula differences (vnp1 curated, vnp2 two-step, glyco conjugate, and the
    top-120 mined MMP differences) away from a target formula (`virtual_np_grounded.find_grounded_parents`).
- Peak mask of a parent: for each query spectrum, the query peaks matched (directly or shifted) by that parent's
  best-scoring visible reference spectrum under the query spectrum's adduct (or compatible adduct); the union over the
  molecule's query spectra.
- Stitch: every one-cut piece of P_i joined to every one-cut piece of P_j (i != j) by one single bond between the
  atoms that carried the cut, kept when the two pieces' formulas (without the cut marker) sum exactly to a target
  formula, the product sanitizes in RDKit, is one connected neutral molecule, is simulable (3 to 100 heavy atoms, the
  ten elements, degree <= 8) and passes the sanity filters of `mmp_edit_gen` (no peroxide, gem-diol, cumulene,
  N-OH, O-N-O, S-O). A product is new when its competition key is neither in the index at its formula (the answer's
  keys exempted in Condition B) nor the key of one of the molecule's parents.

The record (per dataset, and for the slices np_0_4 and enveda_0_4; molecules of folds 0 to 4 only)
---------------------------------------------------------------------------------------------------
(a) Oracle: molecules whose answer is generated as a new structure in Condition B from some pair of the molecule's
    parents, without the peak-mask rule; split by whether the shipped single-source generators already produce the
    answer before the pre-filter (the provisional raw Stage-1 rows plus the shipped MMP and glyco pools).
(b) The same with the peak-mask rule, and the candidates per molecule the rule generates (mean, median, maximum).
(c) Of (b): the molecules whose answer the provisional shipped Reach v2 Stage-1 pool (`live`) does not hold.
(d) Of the audit's scaffold-hop misses (`failure_anatomy_np04.json`), how many are in (c) (computed by `scaffold`).
(e) Condition A load: new candidates per molecule before any pre-filter.

Stop rule (pre-registered, committed before the run)
----------------------------------------------------
Stop at Phase 0 when (c) on np_0_4 in `noref` (Condition B, peak-mask rule) is under 12 molecules for BOTH parent
sets (the larger of the two counts is the one read). Then no production module is built.

Bounds (per molecule): 12 parents per set; one cut per parent, at most 40 cuttable bonds (`rdMMPA` returns nothing
for a parent with more, which is counted); the two target formulas; at most 200,000 stitch attempts (a molecule that
hits it is counted).

Sub-commands
------------
  search    --dataset DS   the open neighbour search (mode- and condition-independent), pairs >= 0.45 kept
  audit     --dataset DS   parents, masks, stitching and answer checks for every mode, condition and parent set
  scaffold                 the audit's bucket for every (c) molecule, with the audit's own helper functions
  summarize                the committed record `phase0_headroom.json` and the stop decision

Reads no CASMI file. Writes only this checkout's `build/track2_dual_parent_recomb/` and this folder. CPU only: numba
uses at most 4 threads, the RDKit pool at most 4 processes, each pinned to one thread.
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.formula import rules
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, SLACK, TOL_DA, njit
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
WORK = OUT / "track2_dual_parent_recomb"
SIBLING_ROOT = Path("/home/dean/mass-spec-exp-w5-reach-v3-placement/build/track2_reach_v2")
NP_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
DEV_DATASETS: tuple[str, ...] = (*NP_DATASETS, "gnps_timstof_stress")
MODES: tuple[str, ...] = ("noref", "twins")
CONDS: tuple[str, ...] = ("A", "B")
PARENT_SETS: tuple[str, ...] = ("open", "shipped_deltas")
STOP_MIN_DISJOINT = 12


@dataclass(frozen=True)
class AuditConfig:
    top_parents: int = 12
    min_modcos: float = 0.45
    min_matched_peaks: int = 2
    mass_window_da: float = 350.0
    cross_adduct: bool = True
    n_top_formulas: int = 2
    max_cut_bonds: int = 40
    coverage_margin: int = 2
    max_stitches_per_mol: int = 200_000
    mmp_top_n_deltas: int = 120
    processes: int = 4
    search_batch_pairs: int = 4_000_000


CFG = AuditConfig()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dec(k) -> str:
    return k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k)


# ---------------------------------------------------------------------------------------------------------------
# Modified cosine that also returns the matched query peaks (same greedy matching as virtual_np_grounded)
# ---------------------------------------------------------------------------------------------------------------

@njit(cache=False)
def _prefix(mz, prec, below):
    n = mz.shape[0]
    if n == 0 or not np.isfinite(below) or below <= 0.0 or not np.isfinite(prec) or prec <= 0.0:
        return n
    cut = prec - below
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if mz[mid] <= cut:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=False)
def modcos_with_mask(am, ai, ap, bm, bi, bp, delta_mz, tol, below):
    """(score, n_matched, used_query_peak_mask) with the exact greedy rule of `_modified_cosine_one`."""
    used_out = np.zeros(am.shape[0], np.bool_)
    na = _prefix(am, ap, below)
    nb = _prefix(bm, bp, below)
    if na == 0 or nb == 0:
        return 0.0, 0, used_out
    use_shift = abs(delta_mz) > 1e-6
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - delta_mz
            while j0 < nb and bm[j0] < target - tol - SLACK:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= target + tol + SLACK:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    n += 1
                j += 1
    if n == 0:
        return 0.0, 0, used_out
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
        return 0.0, 0, used_out
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w[k] = sa[i] * sb[j]
                k += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - delta_mz
            while j0 < nb and bm[j0] < target - tol - SLACK:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= target + tol + SLACK:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    pi[k] = i
                    pj[k] = j
                    w[k] = sa[i] * sb[j]
                    k += 1
                j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    matched = 0
    for t in range(k):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        if w[p] <= 0.0:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s += w[p]
        matched += 1
    score = s / denom
    if score > 1.0:
        score = 1.0
    for i in range(na):
        used_out[i] = used_a[i]
    return score, matched, used_out


# ---------------------------------------------------------------------------------------------------------------
# Context: molecules, answers, target formulas, spectra, hide lists, parents
# ---------------------------------------------------------------------------------------------------------------

def _neutral_mass(prec: float, adduct: str) -> float:
    from clean.adducts import ADDUCTS

    spec = ADDUCTS.get(adduct)
    if spec is None or not np.isfinite(prec):
        return float("nan")
    z, n_m, shift = spec
    return float((prec * abs(z) - shift) / n_m)


def shipped_deltas() -> tuple[tuple[int, ...], ...]:
    from pipeline.formula_to_isomer import glyco_recomb as GR
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    from pipeline.isomer_rank import deep_reach_wide as DRW

    lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
    out = list(VNG.UNIQUE_DELTAS) + list(DRW.TWO_STEP_DELTAS) + list(GR.CONJUGATE_DELTAS) + list(lib.nonzero_deltas[: CFG.mmp_top_n_deltas])
    return tuple(dict.fromkeys(tuple(int(x) for x in d) for d in out))


def top_formulas_from_rows(df: pd.DataFrame, n: int) -> list[int]:
    """Top-n distinct formula keys of one molecule's candidate rows by formula_rank (stable)."""
    seen: list[int] = []
    for fk in df.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
        f = int(fk)
        if f not in seen:
            seen.append(f)
            if len(seen) >= n:
                break
    return seen


def load_context(ds: str) -> dict[str, Any]:
    from pipeline.evaluation import catalog as CAT
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import colab_batch_score as CBS
    from pipeline.isomer_rank import virtual_np_stage as VNS

    CBS.enforce_casmi_lock(dataset=ds)
    if ds not in DEV_DATASETS:
        raise ValueError(f"{ds} is not a development dataset")
    _, molecules, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    m = molecules[(molecules["dataset"].astype(str) == ds) & (molecules["fold"].astype(str) != "external_check")]
    mols = sorted(m["molecule_id"].astype(str).tolist())
    truth = J._load_truth_keys([ds], base=base)
    ans = CAT.answers(ds)
    alias: dict[str, set[str]] = {}
    ans_smiles: dict[str, str] = {}
    for cid, grp in ans.groupby("case_id", sort=False):
        alias[str(cid)] = set(grp["metric_key"].astype(str)) | set(grp["plain_ik14"].astype(str))
        ans_smiles[str(cid)] = str(grp["answer_smiles"].iloc[0])
    for mid in mols:
        alias.setdefault(mid, set()).update(truth.get(mid, set()))
    b = base[base["dataset"].astype(str) == ds]
    by_mid = {str(k): g for k, g in b.groupby("molecule_id", sort=False)}
    top_f: dict[str, dict[str, list[int]]] = {"A": {}, "B": {}}
    for mid in mols:
        g = by_mid.get(mid)
        if g is None or g.empty:
            top_f["A"][mid], top_f["B"][mid] = [], []
            continue
        top_f["A"][mid] = top_formulas_from_rows(g, CFG.n_top_formulas)
        g_b = g[~g["key"].astype(str).isin(alias[mid])]
        top_f["B"][mid] = top_formulas_from_rows(g_b, CFG.n_top_formulas)
    spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    CBS.enforce_casmi_lock(dataset=ds, spectra_path=spectra_path)
    fs = VNS.load_flat_spectra(spectra_path, mols)
    frec = json.loads((INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula" / "record.json").read_text())
    return {
        "ds": ds,
        "mols": mols,
        "truth": {mid: set(truth.get(mid, set())) for mid in mols},
        "alias": {mid: alias[mid] for mid in mols},
        "ans_smiles": ans_smiles,
        "top_f": top_f,
        "fs": fs,
        "spectra_path": spectra_path,
        "formula_window": {"ppm": frec.get("config", {}).get("ppm"), "adducts": frec.get("config", {}).get("adducts")},
    }


class ParentTables:
    """Reference spectra -> parent (RefParentIndex row), parent neutral masses, per-adduct mass-sorted spectra."""

    def __init__(self):
        from pipeline.formula_to_isomer import virtual_np_grounded as VNG
        from pipeline.formula_to_isomer.lookup import Index
        from pipeline.isomer_rank.reference import Reference

        t0 = time.time()
        self.ref = Reference()
        self.idx = Index()
        self.pidx = VNG.RefParentIndex(self.idx, self.ref, np_only=False)
        nkeys = len(self.ref.keys)
        self.key2row = np.full(nkeys, -1, np.int64)
        rows = np.arange(self.pidx.n_parents, dtype=np.int64)
        kix = np.asarray(self.pidx.ref_key_idx, np.int64)
        self.n_dup_keys = int(len(kix) - len(np.unique(kix)))
        self.key2row[kix[::-1]] = rows[::-1]  # first row wins
        pmass = rules.unpack_keys(self.pidx.formula_keys_all.astype(np.uint64)).astype(np.float64) @ rules.MASSES
        self.key_mass = np.full(nkeys, np.nan)
        self.key_mass[kix[::-1]] = pmass[::-1]
        self.key_fkey = np.zeros(nkeys, np.uint64)
        self.key_fkey[kix[::-1]] = self.pidx.formula_keys_all[::-1]
        self.skey = np.asarray(self.ref.spectrum_key, np.int64)
        self.sadd = np.asarray(self.ref.spectrum_adduct, np.int64)
        self.smass = self.key_mass[self.skey]
        self._by_add: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.seconds = round(time.time() - t0, 1)

    def by_adduct(self, code: int) -> tuple[np.ndarray, np.ndarray]:
        if code not in self._by_add:
            sel = np.flatnonzero((self.sadd == code) & np.isfinite(self.smass))
            o = np.argsort(self.smass[sel], kind="mergesort")
            self._by_add[code] = (sel[o], self.smass[sel[o]])
        return self._by_add[code]

    def key_str(self, kidx: int) -> str:
        return _dec(self.ref.keys[int(kidx)])

    def parent_smiles(self, kidx: int) -> str:
        return str(self.pidx.smiles[int(self.key2row[int(kidx)])])


def query_adduct_codes(fs: Mapping[str, Any], ref) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS

    ac = np.array([ref.adduct_code.get(a, -1) for a in fs["adduct"]], np.int64)
    cc = np.array([ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in fs["adduct"]], np.int64)
    if not CFG.cross_adduct:
        cc[:] = -1
    qm = np.array([_neutral_mass(float(p), str(a)) for p, a in zip(fs["precursor_mz"], fs["adduct"])], np.float64)
    return ac, cc, qm


# ---------------------------------------------------------------------------------------------------------------
# search: open neighbour search
# ---------------------------------------------------------------------------------------------------------------

def run_search(ds: str) -> dict[str, Any]:
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG

    t0 = time.time()
    ctx = load_context(ds)
    pt = ParentTables()
    ref, fs = pt.ref, ctx["fs"]
    ac, cc, qm = query_adduct_codes(fs, ref)
    nq = len(fs["mol"])
    keep_q, keep_r, keep_s, keep_m = [], [], [], []
    buf_q, buf_r, buf_d = [], [], []
    n_buf = 0
    n_scored = 0

    def flush():
        nonlocal buf_q, buf_r, buf_d, n_buf, n_scored
        if not buf_q:
            return
        q = np.concatenate(buf_q)
        r = np.concatenate(buf_r)
        d = np.concatenate(buf_d)
        s, m = VNG.pair_modified_cosines(
            q, r, d, fs["mz"], fs["it"], fs["off"], fs["precursor_mz"], ref.peak_mz, ref.peak_intensity,
            ref.spectrum_peak_starts, ref.spectrum_precursor_mz, min_matched_peaks=CFG.min_matched_peaks,
        )
        ok = s >= CFG.min_modcos
        keep_q.append(q[ok].astype(np.int32))
        keep_r.append(r[ok].astype(np.int64))
        keep_s.append(s[ok].astype(np.float32))
        keep_m.append(m[ok].astype(np.int16))
        n_scored += len(q)
        buf_q, buf_r, buf_d, n_buf = [], [], [], 0

    for qi in range(nq):
        if not np.isfinite(qm[qi]):
            continue
        codes = [int(ac[qi])]
        if cc[qi] >= 0 and cc[qi] != ac[qi]:
            codes.append(int(cc[qi]))
        for code in codes:
            if code < 0:
                continue
            sidx, smass = pt.by_adduct(code)
            lo = int(np.searchsorted(smass, qm[qi] - CFG.mass_window_da, "left"))
            hi = int(np.searchsorted(smass, qm[qi] + CFG.mass_window_da, "right"))
            if hi <= lo:
                continue
            sel = sidx[lo:hi]
            buf_q.append(np.full(len(sel), qi, np.int64))
            buf_r.append(sel.astype(np.int64))
            buf_d.append((qm[qi] - smass[lo:hi]).astype(np.float64))
            n_buf += len(sel)
        if n_buf >= CFG.search_batch_pairs:
            flush()
        if qi % 200 == 0:
            _log(f"[{ds}] search q {qi}/{nq}: scored {n_scored:,}, kept {sum(map(len, keep_q)):,} ({time.time() - t0:.0f} s)")
    flush()
    q = np.concatenate(keep_q) if keep_q else np.zeros(0, np.int32)
    r = np.concatenate(keep_r) if keep_r else np.zeros(0, np.int64)
    s = np.concatenate(keep_s) if keep_s else np.zeros(0, np.float32)
    m = np.concatenate(keep_m) if keep_m else np.zeros(0, np.int16)
    out = WORK / "search" / f"{ds}_open_pairs.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, q=q, r=r, s=s, m=m)
    meta = {
        "dataset": ds,
        "n_molecules": len(ctx["mols"]),
        "n_query_spectra": int(nq),
        "pairs_scored": int(n_scored),
        "pairs_kept_ge_min_modcos": int(len(q)),
        "seconds": round(time.time() - t0, 1),
        "config": asdict(CFG),
        "numba_threads": os.environ.get("NUMBA_NUM_THREADS"),
    }
    (WORK / "search" / f"{ds}_open_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    _log(f"[{ds}] search done: {meta}")
    return meta


# ---------------------------------------------------------------------------------------------------------------
# Generation worker (no labels): fragment parents once, stitch pieces of two different parents to target formulas
# ---------------------------------------------------------------------------------------------------------------

_FRAG_CACHE: dict[str, list[tuple[str, tuple[int, ...]]]] = {}
_STITCH_CACHE: dict[tuple[str, str], str | None] = {}
_KEY_CACHE: dict[str, str | None] = {}


def fragment_parent(smiles: str, max_cut_bonds: int) -> list[tuple[str, tuple[int, ...]]]:
    """Distinct one-cut pieces (canonical SMILES with one [*:1], element counts without the marker)."""
    if smiles in _FRAG_CACHE:
        return _FRAG_CACHE[smiles]
    from rdkit import Chem
    from rdkit.Chem import rdMMPA

    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG

    out: dict[str, tuple[int, ...]] = {}
    mol = VNG._prepare_parent_mol(smiles)
    if mol is not None:
        Chem.RemoveStereochemistry(mol)
        try:
            frags = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False, maxCutBonds=max_cut_bonds)
        except Exception:  # noqa: BLE001
            frags = ()
        for _core, chains in frags:
            if not chains or "." not in chains:
                continue
            parts = chains.split(".")
            if len(parts) != 2:
                continue
            for p in parts:
                pm = Chem.MolFromSmiles(p)
                if pm is None:
                    continue
                cs = Chem.MolToSmiles(pm)
                if cs in out:
                    continue
                c = MEG._formula_counts_mol(pm)
                if c is None or int(c.sum()) == 0:
                    continue
                out[cs] = tuple(int(x) for x in c)
    res = sorted(out.items())
    _FRAG_CACHE[smiles] = res
    return res


def stitch_pieces(a: str, b: str, target_counts: Sequence[int]) -> str | None:
    """Join two one-cut pieces; the stereo-free canonical SMILES if every validity check passes, else None."""
    ck = (a, b) if a <= b else (b, a)
    if ck in _STITCH_CACHE:
        return _STITCH_CACHE[ck]
    from rdkit import Chem

    from pipeline.formula_to_isomer import mmp_edit_gen as MEG

    smi = None
    mol = MEG._stitch_context_and_rgroup(ck[0], ck[1])
    if mol is not None and len(Chem.GetMolFrags(mol)) == 1 and MEG._is_simulable_and_sane(mol, parent_small_rings=10**6):
        c = MEG._formula_counts_mol(mol)
        if c is not None and tuple(int(x) for x in c) == tuple(int(x) for x in target_counts) and rules.valid(c.reshape(1, -1))[0]:
            s = Chem.MolToSmiles(mol, isomericSmiles=False)
            if s and "." not in s:
                smi = s
    _STITCH_CACHE[ck] = smi
    return smi


def generate_for_molecule(task: tuple) -> dict[str, Any]:
    """task = (molecule_id, [parent smiles], [target formula keys], max_cut_bonds, max_stitches).

    Returns every valid stitched structure with its competition key and every unordered parent pair (i < j) that
    makes it. Reads no label."""
    from pipeline.formula_to_isomer import structures

    mid, parent_smiles, tfks, max_cut_bonds, max_stitch = task
    t0 = time.time()
    pieces = [fragment_parent(s, max_cut_bonds) for s in parent_smiles]
    by_formula: dict[tuple[int, ...], list[tuple[int, str]]] = {}
    for pi, plist in enumerate(pieces):
        for smi, c in plist:
            by_formula.setdefault(c, []).append((pi, smi))
    prods: dict[tuple[int, str], dict[str, Any]] = {}
    n_attempt = 0
    truncated = False
    for tfk in tfks:
        tc = tuple(int(x) for x in rules.unpack_keys([int(tfk)])[0])
        for pi, plist in enumerate(pieces):
            if truncated:
                break
            for a, ca in plist:
                need = tuple(t - x for t, x in zip(tc, ca))
                if min(need) < 0:
                    continue
                for pj, b in by_formula.get(need, ()):
                    if pj <= pi:
                        continue
                    n_attempt += 1
                    if n_attempt > max_stitch:
                        truncated = True
                        break
                    smi = stitch_pieces(a, b, tc)
                    if smi is None:
                        continue
                    rec = prods.get((int(tfk), smi))
                    if rec is None:
                        prods[(int(tfk), smi)] = {"pairs": {(pi, pj)}, "ex": (pi, pj, a, b)}
                    else:
                        rec["pairs"].add((pi, pj))
                if truncated:
                    break
    out_rows = []
    for (tfk, smi), rec in prods.items():
        if smi not in _KEY_CACHE:
            _KEY_CACHE[smi] = structures.competition_key(smi)
        k = _KEY_CACHE[smi]
        if not k:
            continue
        out_rows.append({"tfk": tfk, "smiles": smi, "key": k, "pairs": sorted(rec["pairs"]), "ex": rec["ex"]})
    return {
        "molecule_id": mid,
        "products": out_rows,
        "n_attempts": n_attempt,
        "truncated": truncated,
        "n_parents_no_pieces": int(sum(1 for p in pieces if not p)),
        "seconds": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------------------------------------------
# audit: parents per (mode, condition, set), masks, generation, answer checks
# ---------------------------------------------------------------------------------------------------------------

def _hidden_by_mol(hidden: np.ndarray, n_ref: int) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}
    for code in np.asarray(hidden, np.int64).tolist():
        out.setdefault(code // n_ref, set()).add(code % n_ref)
    return out


def open_parents(
    pairs: Mapping[str, np.ndarray], fs_mol: np.ndarray, pt: ParentTables, hidden_by_mol: Mapping[int, set[int]],
    excluded_by_mol: Mapping[int, set[str]] | None, n_mol: int,
) -> dict[int, list[tuple[int, float, int]]]:
    """Top parents per molecule from the stored open-search pairs: [(key index, best score, matched)]."""
    q, r, s, m = pairs["q"], pairs["r"], pairs["s"], pairs["m"]
    mol = fs_mol[q]
    kidx = pt.skey[r]
    df = pd.DataFrame({"mol": mol, "r": r, "k": kidx, "s": s, "m": m})
    out: dict[int, list[tuple[int, float, int]]] = {}
    for mi, g in df.groupby("mol", sort=True):
        hid = hidden_by_mol.get(int(mi), set())
        if hid:
            g = g[~g["r"].isin(hid)]
        if g.empty:
            continue
        g = g.sort_values(["s", "m"], ascending=[False, False], kind="mergesort").drop_duplicates("k", keep="first")
        excl = excluded_by_mol.get(int(mi), set()) if excluded_by_mol else set()
        rows: list[tuple[int, float, int, str]] = []
        for k, sc, mm in zip(g["k"].to_numpy(), g["s"].to_numpy(), g["m"].to_numpy()):
            ks = pt.key_str(int(k))
            if ks in excl or pt.key2row[int(k)] < 0:
                continue
            rows.append((int(k), float(sc), int(mm), ks))
            if len(rows) >= 3 * CFG.top_parents:
                break
        rows.sort(key=lambda x: (-x[1], -x[2], x[3]))
        out[int(mi)] = [(k, sc, mm) for k, sc, mm, _ in rows[: CFG.top_parents]]
    return out


def shipped_parents(
    ctx: Mapping[str, Any], cond: str, pt: ParentTables, hidden: np.ndarray, excluded: Mapping[str, set[str]] | None,
    deltas: Sequence[tuple[int, ...]],
) -> dict[int, list[tuple[int, float, int]]]:
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG

    mols = ctx["mols"]
    found, _ = VNG.find_grounded_parents(
        mols, ctx["top_f"][cond], ctx["fs"], pt.ref, pt.pidx, hidden=hidden, excluded_parent_keys_by_mol=excluded,
        deltas=deltas, max_parents_per_mol=8 * CFG.top_parents, min_modcos=CFG.min_modcos,
        min_matched_peaks=CFG.min_matched_peaks,
    )
    out: dict[int, list[tuple[int, float, int]]] = {}
    for mi, mid in enumerate(mols):
        best: dict[str, tuple[float, int]] = {}
        for p in found.get(mid, ()):
            pk = str(p["parent_key"])
            cur = best.get(pk)
            if cur is None or (float(p["modcos"]), int(p["n_matched"])) > cur:
                best[pk] = (float(p["modcos"]), int(p["n_matched"]))
        rows = sorted(best.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))[: CFG.top_parents]
        if not rows:
            continue
        kix = pt.ref.key_index([k for k, _ in rows])
        out[mi] = [(int(k), sc, mm) for k, (_, (sc, mm)) in zip(kix, rows) if int(k) >= 0]
    return out


def parent_mask(
    mi: int, kidx: int, qidx: np.ndarray, fs: Mapping[str, Any], ac: np.ndarray, cc: np.ndarray, qm: np.ndarray,
    pt: ParentTables, hid: set[int],
) -> frozenset[tuple[int, int]]:
    """Query peaks matched by the parent's best visible reference spectrum, per query spectrum, united."""
    ref = pt.ref
    pmass = float(pt.key_mass[kidx])
    out: set[tuple[int, int]] = set()
    for q in qidx.tolist():
        codes = [int(ac[q])] + ([int(cc[q])] if cc[q] >= 0 and cc[q] != ac[q] else [])
        best_s, best_u = 0.0, None
        a0, a1 = int(fs["off"][q]), int(fs["off"][q + 1])
        am, ai, ap = fs["mz"][a0:a1], fs["it"][a0:a1], float(fs["precursor_mz"][q])
        dmz = float(qm[q] - pmass) if np.isfinite(qm[q]) else 0.0
        for code in codes:
            if code < 0:
                continue
            st, sp = ref.groups(np.array([kidx], np.int64), np.array([code], np.int64))
            for rr in range(int(st[0]), int(sp[0])):
                if rr in hid:
                    continue
                b0, b1 = int(ref.spectrum_peak_starts[rr]), int(ref.spectrum_peak_starts[rr + 1])
                sc, mp, used = modcos_with_mask(
                    am, ai, ap, np.asarray(ref.peak_mz[b0:b1], np.float64), np.asarray(ref.peak_intensity[b0:b1], np.float64),
                    float(ref.spectrum_precursor_mz[rr]), dmz, TOL_DA, BELOW_PRECURSOR,
                )
                if CFG.min_matched_peaks > 1 and mp < CFG.min_matched_peaks:
                    sc = sc * (mp / float(CFG.min_matched_peaks))
                if sc > best_s:
                    best_s, best_u = sc, used
        if best_u is not None:
            out.update((q, int(p)) for p in np.flatnonzero(best_u))
    return frozenset(out)


def covers(m1: frozenset, m2: frozenset) -> bool:
    return len(m1 | m2) >= max(len(m1), len(m2)) + CFG.coverage_margin


def load_shipped_keys(ds: str, mode: str) -> dict[str, Any]:
    """Provisional Reach v2 pools of the sibling worktree (read only): live pool (B) and raw single-source rows (B)."""
    out: dict[str, Any] = {"files": {}}
    live_p = SIBLING_ROOT / "score_cache" / "pools" / f"{ds}_{mode}_live.parquet"
    if live_p.is_file():
        lv = pd.read_parquet(live_p, columns=["molecule_id", "condition", "key"])
        lv = lv[lv["condition"] == "B"]
        out["live_B"] = {str(k): set(g["key"].astype(str)) for k, g in lv.groupby("molecule_id")}
        out["files"][str(live_p)] = {"bytes": live_p.stat().st_size, "sha256": _sha256(live_p)}
    else:
        out["live_B"] = None
    raw: dict[str, set[str]] = {}
    raw_p = SIBLING_ROOT / "stage1" / f"{ds}_{mode}_raw.parquet"
    if raw_p.is_file():
        rw = pd.read_parquet(raw_p, columns=["cond", "molecule_id", "key"])
        rw = rw[rw["cond"] == "B"]
        for k, g in rw.groupby("molecule_id"):
            raw.setdefault(str(k), set()).update(g["key"].astype(str))
        out["files"][str(raw_p)] = {"bytes": raw_p.stat().st_size, "sha256": _sha256(raw_p)}
    for pool in ("mmp_live", "glyco_live"):
        gp = SIBLING_ROOT / "score_cache" / f"{ds}_{mode}_{pool}_gen_v1.json"
        if gp.is_file():
            d = json.loads(gp.read_text())
            for k, rows in d.get("mB", {}).items():
                raw.setdefault(str(k), set()).update(str(r["key"]) for r in rows)
            out["files"][str(gp)] = {"bytes": gp.stat().st_size, "sha256": _sha256(gp)}
    out["raw_B"] = raw if raw_p.is_file() else None
    return out


def run_audit(ds: str) -> dict[str, Any]:
    from pipeline.isomer_rank.library_match import read_hide
    from pipeline.threading_guard import mp_worker_initializer

    t0 = time.time()
    ctx = load_context(ds)
    pt = ParentTables()
    ref, fs, mols = pt.ref, ctx["fs"], ctx["mols"]
    n_mol = len(mols)
    fs_mol = np.asarray(fs["mol"], np.int64)
    ac, cc, qm = query_adduct_codes(fs, ref)
    q_of_mol = {mi: np.flatnonzero(fs_mol == mi) for mi in range(n_mol)}
    hidden = {}
    hidden_by = {}
    for mode in MODES:
        hp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
        hidden[mode], _ = read_hide(hp, mols, ref)
        hidden_by[mode] = _hidden_by_mol(hidden[mode], ref.n)
    # Condition B exclusions: answer keys, plain InChIKey block, and keys of the noref-hidden spectra (identity group)
    excl_b: dict[str, set[str]] = {}
    n_group_keys = []
    for mi, mid in enumerate(mols):
        gkeys = {pt.key_str(int(pt.skey[r])) for r in hidden_by["noref"].get(mi, set())}
        n_group_keys.append(len(gkeys - ctx["alias"][mid]))
        excl_b[mid] = set(ctx["alias"][mid]) | gkeys
    excl_b_idx = {mi: excl_b[mid] for mi, mid in enumerate(mols)}

    search_p = WORK / "search" / f"{ds}_open_pairs.npz"
    have_open = search_p.is_file()
    pairs = dict(np.load(search_p)) if have_open else None
    deltas = shipped_deltas()

    parents: dict[tuple[str, str, str], dict[int, list[tuple[int, float, int]]]] = {}
    for mode in MODES:
        for cond in CONDS:
            ex_idx = excl_b_idx if cond == "B" else None
            ex_mid = excl_b if cond == "B" else None
            if have_open:
                parents[(mode, cond, "open")] = open_parents(pairs, fs_mol, pt, hidden_by[mode], ex_idx, n_mol)
            parents[(mode, cond, "shipped_deltas")] = shipped_parents(ctx, cond, pt, hidden[mode], ex_mid, deltas)
            _log(f"[{ds}] parents {mode}/{cond}: open={'yes' if have_open else 'no'} ({time.time() - t0:.0f} s)")
    # the answer is never a parent in Condition B (asserted, every set and mode)
    n_answer_parent_A = 0
    for (mode, cond, pset), by in parents.items():
        for mi, plist in by.items():
            pkeys = {pt.key_str(k) for k, _, _ in plist}
            hit = bool(pkeys & ctx["alias"][mols[mi]])
            if cond == "B" and hit:
                raise AssertionError(f"answer is a parent in Condition B: {ds} {mols[mi]} {mode} {pset}")
            if cond == "A" and hit:
                n_answer_parent_A += 1

    # masks per (mode, parent key) for every molecule
    masks: dict[tuple[str, int, int], frozenset] = {}
    for (mode, cond, pset), by in parents.items():
        for mi, plist in by.items():
            for k, _, _ in plist:
                if (mode, mi, k) not in masks:
                    masks[(mode, mi, k)] = parent_mask(mi, k, q_of_mol[mi], fs, ac, cc, qm, pt, hidden_by[mode].get(mi, set()))
    _log(f"[{ds}] masks: {len(masks):,} ({time.time() - t0:.0f} s)")

    # union parents and union target formulas per molecule, generated once
    tasks = []
    union_idx: dict[int, dict[int, int]] = {}
    for mi, mid in enumerate(mols):
        ks: list[int] = []
        for by in parents.values():
            for k, _, _ in by.get(mi, ()):
                if k not in ks:
                    ks.append(k)
        tf = list(dict.fromkeys([*ctx["top_f"]["A"][mid], *ctx["top_f"]["B"][mid]]))
        union_idx[mi] = {k: i for i, k in enumerate(ks)}
        if len(ks) >= 2 and tf:
            tasks.append((mid, [pt.parent_smiles(k) for k in ks], tf, CFG.max_cut_bonds, CFG.max_stitches_per_mol))
    _log(f"[{ds}] generating for {len(tasks)} molecules with >= 2 parents ({time.time() - t0:.0f} s)")
    gen: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(CFG.processes, mp_context=get_context("spawn"), initializer=mp_worker_initializer, initargs=(1, 0)) as ex:
        for i, res in enumerate(ex.map(generate_for_molecule, tasks, chunksize=1)):
            gen[res["molecule_id"]] = res
            if i % 50 == 0:
                _log(f"[{ds}] generated {i + 1}/{len(tasks)} ({time.time() - t0:.0f} s)")

    # evaluation per (mode, condition, parent set)
    idx_cache: dict[int, set[str]] = {}

    def index_keys(fk: int) -> set[str]:
        if fk not in idx_cache:
            a, b = pt.idx.span(fk)
            idx_cache[fk] = set(pt.idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()
        return idx_cache[fk]

    shipped_by_mode = {mode: load_shipped_keys(ds, mode) for mode in MODES}
    per_mol: list[dict[str, Any]] = []
    for (mode, cond, pset), by in parents.items():
        for mi, mid in enumerate(mols):
            plist = by.get(mi, [])
            alias = ctx["alias"][mid]
            row: dict[str, Any] = {
                "molecule_id": mid, "mode": mode, "cond": cond, "pset": pset, "n_parents": len(plist),
                "top_f": [str(x) for x in ctx["top_f"][cond][mid]],
                "answer_formula_in_top_f": None,
            }
            g = gen.get(mid)
            u = union_idx[mi]
            sel = {u[k]: (k, sc) for k, sc, _ in plist}
            pkeys = {pt.key_str(k) for k, _, _ in plist}
            mk = {u[k]: masks[(mode, mi, k)] for k, _, _ in plist}
            pairs_all = [(i, j) for i in sel for j in sel if i < j]
            cov = {(i, j): covers(mk[i], mk[j]) for (i, j) in pairs_all}
            row["n_pairs_all"] = len(pairs_all)
            row["n_pairs_mask"] = int(sum(cov.values()))
            tfs = set(int(x) for x in ctx["top_f"][cond][mid])
            new_all, new_mask, val_all, val_mask = set(), set(), set(), set()
            ans_all = ans_mask = ans_known = False
            ans_ex = None
            if g is not None:
                for p in g["products"]:
                    if p["tfk"] not in tfs:
                        continue
                    pp = [tuple(x) for x in p["pairs"] if x[0] in sel and x[1] in sel]
                    if not pp:
                        continue
                    pm = [x for x in pp if cov.get(x, False)]
                    k = p["key"]
                    known = index_keys(p["tfk"])
                    is_known = (k in known and not (cond == "B" and k in alias)) or k in pkeys
                    val_all.add(k)
                    if pm:
                        val_mask.add(k)
                    if not is_known:
                        new_all.add(k)
                        if pm:
                            new_mask.add(k)
                    if k in alias:
                        if is_known:
                            ans_known = True
                        else:
                            ans_all = True
                            ans_mask = ans_mask or bool(pm)
                            if ans_ex is None or (pm and not ans_ex["mask"]):
                                i, j, a, b = p["ex"]
                                use = pm[0] if pm else pp[0]
                                ans_ex = {
                                    "mask": bool(pm), "smiles": p["smiles"], "formula_rank_of_target": ctx["top_f"][cond][mid].index(p["tfk"]) + 1,
                                    "parent_i": pt.key_str(sel[use[0]][0]), "parent_j": pt.key_str(sel[use[1]][0]),
                                    "modcos_i": round(sel[use[0]][1], 4), "modcos_j": round(sel[use[1]][1], 4),
                                    "smiles_i": pt.parent_smiles(sel[use[0]][0]), "smiles_j": pt.parent_smiles(sel[use[1]][0]),
                                    "mask_i": len(mk[use[0]]), "mask_j": len(mk[use[1]]), "mask_union": len(mk[use[0]] | mk[use[1]]),
                                    "example_pieces": [a, b], "example_pair": [i, j],
                                }
            row.update({
                "n_valid_all": len(val_all), "n_valid_mask": len(val_mask), "n_new_all": len(new_all), "n_new_mask": len(new_mask),
                "answer_new_all": ans_all, "answer_new_mask": ans_mask, "answer_stitched_known": ans_known, "answer_example": ans_ex,
                "truncated": bool(g["truncated"]) if g else False, "n_attempts": int(g["n_attempts"]) if g else 0,
            })
            sh = shipped_by_mode[mode]
            row["answer_in_live_B"] = None if sh["live_B"] is None else bool(sh["live_B"].get(mid, set()) & alias)
            row["answer_in_shipped_raw_B"] = None if sh["raw_B"] is None else bool(sh["raw_B"].get(mid, set()) & alias)
            per_mol.append(row)

    out = {
        "dataset": ds,
        "n_molecules": n_mol,
        "formula_window": ctx["formula_window"],
        "n_mols_topf_B_differs_from_A": int(sum(ctx["top_f"]["A"][m] != ctx["top_f"]["B"][m] for m in mols)),
        "n_mols_answer_group_has_extra_keys": int(sum(1 for x in n_group_keys if x > 0)),
        "n_answer_parent_condition_A": n_answer_parent_A,
        "have_open_search": have_open,
        "n_shipped_deltas": len(deltas),
        "parent_tables": {"n_parents": int(pt.pidx.n_parents), "n_dup_keys": pt.n_dup_keys},
        "generation": {
            "n_tasks": len(tasks),
            "n_truncated": int(sum(1 for g in gen.values() if g["truncated"])),
            "max_attempts": int(max((g["n_attempts"] for g in gen.values()), default=0)),
            "n_parents_without_pieces": int(sum(g["n_parents_no_pieces"] for g in gen.values())),
            "seconds_total": round(sum(g["seconds"] for g in gen.values()), 1),
        },
        "shipped_files": {mode: shipped_by_mode[mode]["files"] for mode in MODES},
        "seconds": round(time.time() - t0, 1),
        "config": asdict(CFG),
        "per_molecule": per_mol,
    }
    p = WORK / "audit" / f"{ds}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out) + "\n")
    _log(f"[{ds}] audit written {p} ({out['seconds']} s)")
    return out


# ---------------------------------------------------------------------------------------------------------------
# scaffold: the failure-anatomy bucket of every (c) molecule (the audit's own helpers)
# ---------------------------------------------------------------------------------------------------------------

def _c_molecules(audits: Mapping[str, Any]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for ds, a in audits.items():
        for r in a["per_molecule"]:
            if r["cond"] == "B" and r["answer_new_mask"] and r["answer_in_live_B"] is False:
                out.setdefault(ds, set()).add(r["molecule_id"])
    return out


def run_scaffold() -> dict[str, Any]:
    """Bucket each (c) molecule with the rules of `track2_mmp_edit/audit_misses.py` (seeds: top-5 of the frozen
    wave_d_s4_t1a noref list with the answer deleted; near parents: the 40 RefParentIndex parents most similar to the
    answer). Labels are used here only to classify, never to generate."""
    import importlib.util

    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors

    from pipeline.evaluation import catalog as CAT
    from pipeline.evaluation import frozen_baselines as FB
    from pipeline.isomer_rank import virtual_np_stage as VNS
    from pipeline.isomer_rank.library_match import read_hide

    spec = importlib.util.spec_from_file_location("audit_misses", ROOT / "pipeline/results/track2_mmp_edit/audit_misses.py")
    AM = importlib.util.module_from_spec(spec)
    sys.modules["audit_misses"] = AM
    spec.loader.exec_module(AM)

    audits = {ds: json.loads((WORK / "audit" / f"{ds}.json").read_text()) for ds in NP_DATASETS if (WORK / "audit" / f"{ds}.json").is_file()}
    cm = _c_molecules(audits)
    pt = ParentTables()
    ref = pt.ref
    p_fps, p_meta = [], []
    for pi in range(pt.pidx.n_parents):
        smi = pt.pidx.smiles[pi]
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            continue
        mass = Descriptors.ExactMolWt(m)
        if mass < 80.0 or mass > 1400.0:
            continue
        p_fps.append(AM._fp(m))
        p_meta.append((pt.pidx.keys[pi], smi, int(pt.pidx.ref_key_idx[pi]), float(mass)))
    _log(f"scaffold: {len(p_fps):,} parent fingerprints")
    out: dict[str, Any] = {}
    for ds, mids in cm.items():
        ctx = load_context(ds)
        base_dir = FB.resolve_baseline_dirs("wave_d_s4_t1a", [ds], ("noref",))[(ds, "noref")]
        rk = pq.read_table(base_dir / "ranked.parquet").to_pandas()
        by_mid = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk.groupby("molecule_id", sort=False)}
        hidden, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet", ctx["mols"], ref)
        mol_idx = {m: i for i, m in enumerate(ctx["mols"])}
        flat = VNS.load_flat_spectra(ctx["spectra_path"], ctx["mols"])
        ans = CAT.answers(ds)
        smi_by = {str(c): str(g["answer_smiles"].iloc[0]) for c, g in ans.groupby("case_id")}
        for mid in sorted(mids):
            smi_t = smi_by.get(mid, "")
            mol_t = Chem.MolFromSmiles(smi_t)
            if mol_t is None:
                out[mid] = {"dataset": ds, "bucket": "unparsable"}
                continue
            mt = Chem.Mol(mol_t)
            Chem.RemoveStereochemistry(mt)
            smi_c = Chem.MolToSmiles(mt, isomericSmiles=False)
            counts_t = AM._formula_counts(mol_t)
            fk_t = int(rules.pack_keys(counts_t.reshape(1, -1))[0]) if rules.valid(counts_t.reshape(1, -1))[0] else -1
            mass_t = float(Descriptors.ExactMolWt(mol_t))
            df = by_mid.get(mid)
            tk = ctx["alias"][mid]
            df_b = df[~df["key"].astype(str).isin(tk)] if df is not None else None
            top2 = top_formulas_from_rows(df_b, 2) if df_b is not None and not df_b.empty else []
            seeds = [] if df_b is None else [str(s) for s in df_b.head(5)["smiles"]]
            idx1, hctx, idx2 = AM._mmp_1cut_index(mol_t), AM._h_stripped_contexts(mol_t), AM._mmp_2cut_cores(mol_t)
            mur, gmur, fp_t = AM._murcko_exact(mol_t), AM._murcko_generic(mol_t), AM._fp(mol_t)
            best_seed_tan, seed_m, seed_gm, seed_rel = 0.0, False, False, "none"
            for s in seeds:
                ms = Chem.MolFromSmiles(s)
                if ms is None:
                    continue
                best_seed_tan = max(best_seed_tan, float(DataStructs.TanimotoSimilarity(fp_t, AM._fp(ms))))
                seed_m |= bool(mur and AM._murcko_exact(ms) == mur)
                seed_gm |= bool(gmur and AM._murcko_generic(ms) == gmur)
                if not seed_rel.startswith("1cut"):
                    rel, _ = AM._check_mmp_relation(mol_t, smi_c, idx1, hctx, idx2, ms)
                    if rel != "none" and (seed_rel == "none" or rel.startswith("1cut")):
                        seed_rel = rel
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp_t, p_fps), np.float32)
            top = np.argpartition(-sims, min(40, len(sims) - 1))[:40]
            top = top[np.argsort(-sims[top])]
            best_ref_tan = best_ref_mc = 0.0
            ref_m45 = ref_gm45 = False
            ref_rel45 = "none"
            for j in top:
                pkey, psmi, pkidx, pmass = p_meta[int(j)]
                if pkey in tk:
                    continue
                dm = mass_t - pmass
                if abs(dm) > 350.0:
                    continue
                mc = AM._max_modcos_to_parent_key(mol_idx[mid], pkidx, flat, ref, hidden, dm)
                mp = Chem.MolFromSmiles(psmi)
                if mp is None:
                    continue
                best_ref_tan = max(best_ref_tan, float(sims[int(j)]))
                best_ref_mc = max(best_ref_mc, mc)
                if mur and AM._murcko_exact(mp) == mur and mc >= 0.45:
                    ref_m45 = True
                if gmur and AM._murcko_generic(mp) == gmur and mc >= 0.45:
                    ref_gm45 = True
                if (float(sims[int(j)]) >= 0.35 or mc >= 0.45) and mc >= 0.45:
                    rel, _ = AM._check_mmp_relation(mol_t, smi_c, idx1, hctx, idx2, mp)
                    if rel != "none" and (ref_rel45 == "none" or (rel.startswith("1cut") and not ref_rel45.startswith("1cut"))):
                        ref_rel45 = rel
            if fk_t not in top2:
                bucket = "1_wrong_top2_formula"
            elif seed_rel.startswith("1cut"):
                bucket = "2_seed_mmp_1cut"
            elif ref_rel45.startswith("1cut"):
                bucket = "3_ref_mmp_1cut_mc45"
            elif seed_rel == "2cut_mmp":
                bucket = "4_seed_mmp_2cut"
            elif ref_rel45 == "2cut_mmp":
                bucket = "5_ref_mmp_2cut_mc45"
            elif seed_m or ref_m45:
                bucket = "6_same_murcko_gt2cut"
            elif seed_gm or ref_gm45:
                bucket = "7_same_generic_scaffold"
            elif best_seed_tan >= 0.50 or best_ref_mc >= 0.50 or best_ref_tan >= 0.55:
                bucket = "8_scaffold_hop_near_neighbor"
            else:
                bucket = "9_de_novo_distant_scaffold"
            out[mid] = {"dataset": ds, "bucket": bucket, "best_seed_tan": round(best_seed_tan, 3),
                        "best_ref_tan": round(best_ref_tan, 3), "best_ref_modcos": round(best_ref_mc, 3)}
            _log(f"scaffold {ds} {mid}: {bucket}")
    p = WORK / "scaffold_buckets.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---------------------------------------------------------------------------------------------------------------
# summarize: the committed record and the stop decision
# ---------------------------------------------------------------------------------------------------------------

def _stats(vals: Sequence[int]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, np.float64)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3), "median": float(np.median(a)), "max": int(a.max()),
            "share_nonzero": round(float((a > 0).mean()), 4)}


def run_summarize() -> dict[str, Any]:
    audits = {ds: json.loads((WORK / "audit" / f"{ds}.json").read_text()) for ds in DEV_DATASETS if (WORK / "audit" / f"{ds}.json").is_file()}
    slices = {ds: [ds] for ds in audits}
    slices["np_0_4"] = [d for d in NP_DATASETS if d in audits]
    slices["enveda_0_4"] = [d for d in ("enveda_natural_products",) if d in audits]
    anatomy = json.loads((ROOT / "pipeline/results/track2_mmp_edit/failure_anatomy_np04.json").read_text())
    env_hops = sorted(r["molecule_id"] for r in anatomy["enveda_26_details"] if r["bucket"].startswith("8_"))
    sc_p = WORK / "scaffold_buckets.json"
    buckets = json.loads(sc_p.read_text()) if sc_p.is_file() else None

    table: dict[str, Any] = {}
    for sname, dsl in slices.items():
        rows = [r for d in dsl for r in audits[d]["per_molecule"]]
        n_mol = sum(audits[d]["n_molecules"] for d in dsl)
        t_s: dict[str, Any] = {"n_molecules": n_mol}
        for pset in PARENT_SETS:
            for mode in MODES:
                rb = [r for r in rows if r["pset"] == pset and r["mode"] == mode and r["cond"] == "B"]
                ra = [r for r in rows if r["pset"] == pset and r["mode"] == mode and r["cond"] == "A"]
                if not rb:
                    continue
                a_ids = [r["molecule_id"] for r in rb if r["answer_new_all"]]
                b_ids = [r["molecule_id"] for r in rb if r["answer_new_mask"]]
                raw_known = all(r["answer_in_shipped_raw_B"] is not None for r in rb)
                live_known = all(r["answer_in_live_B"] is not None for r in rb)
                c_ids = [r["molecule_id"] for r in rb if r["answer_new_mask"] and r["answer_in_live_B"] is False] if live_known else None
                c_all_ids = [r["molecule_id"] for r in rb if r["answer_new_all"] and r["answer_in_live_B"] is False] if live_known else None
                ent = {
                    "a_oracle_no_mask": len(a_ids),
                    "a_split_single_source_raw_has_answer": (sum(1 for r in rb if r["answer_new_all"] and r["answer_in_shipped_raw_B"]) if raw_known else None),
                    "a_split_single_source_raw_lacks_answer": (sum(1 for r in rb if r["answer_new_all"] and not r["answer_in_shipped_raw_B"]) if raw_known else None),
                    "b_with_mask_rule": len(b_ids),
                    "b_new_candidates_per_mol_B_mask": _stats([r["n_new_mask"] for r in rb]),
                    "b_new_candidates_per_mol_B_no_mask": _stats([r["n_new_all"] for r in rb]),
                    "b_valid_structures_per_mol_B_mask": _stats([r["n_valid_mask"] for r in rb]),
                    "c_disjoint_from_live_pool_mask": (len(c_ids) if c_ids is not None else None),
                    "c_disjoint_from_live_pool_no_mask": (len(c_all_ids) if c_all_ids is not None else None),
                    "c_molecule_ids": c_ids,
                    "e_condA_new_candidates_per_mol_mask": _stats([r["n_new_mask"] for r in ra]),
                    "e_condA_new_candidates_per_mol_no_mask": _stats([r["n_new_all"] for r in ra]),
                    "parents_per_mol_B": _stats([r["n_parents"] for r in rb]),
                    "mols_with_ge2_parents_B": int(sum(1 for r in rb if r["n_parents"] >= 2)),
                    "mask_pairs_share_B": round(float(sum(r["n_pairs_mask"] for r in rb) / max(1, sum(r["n_pairs_all"] for r in rb))), 4),
                    "answer_stitched_but_known_A": int(sum(1 for r in ra if r["answer_stitched_known"])),
                }
                if c_ids is not None:
                    ent["d_enveda_scaffold_hop_ids_in_c"] = sorted(set(c_ids) & set(env_hops))
                    if buckets is not None:
                        ent["d_bucket_of_c"] = dict(sorted(pd.Series([buckets.get(m, {}).get("bucket", "not_computed") for m in c_ids]).value_counts().to_dict().items())) if c_ids else {}
                t_s[f"{pset}/{mode}"] = ent
        table[sname] = t_s

    def _c(sname: str, pset: str, mode: str = "noref"):
        return table.get(sname, {}).get(f"{pset}/{mode}", {}).get("c_disjoint_from_live_pool_mask")

    c_vals = {p: _c("np_0_4", p) for p in PARENT_SETS}
    readable = [v for v in c_vals.values() if v is not None]
    best = max(readable) if readable else None
    decision = "STOP" if best is not None and best < STOP_MIN_DISJOINT else ("PASS" if best is not None else "UNREAD")
    examples = []
    for ds, a in audits.items():
        for r in a["per_molecule"]:
            if r["cond"] == "B" and r["mode"] == "noref" and r["answer_new_all"] and r["answer_example"]:
                examples.append({"dataset": ds, "molecule_id": r["molecule_id"], "pset": r["pset"],
                                 "in_live_pool": r["answer_in_live_B"], "mask_rule": r["answer_new_mask"], **r["answer_example"]})
    shipped_files: dict[str, Any] = {}
    for ds, a in audits.items():
        for mode, files in a["shipped_files"].items():
            for f, v in files.items():
                shipped_files[f] = v
    search_meta = {}
    for ds in DEV_DATASETS:
        mp = WORK / "search" / f"{ds}_open_meta.json"
        if mp.is_file():
            search_meta[ds] = json.loads(mp.read_text())
    rec = {
        "what": "Phase 0 headroom audit for dual-parent complementary-peak recombination (Deep Research Idea #29); see phase0_headroom_audit.py",
        "stop_rule": f"stop when (c) on np_0_4 noref (Condition B, peak-mask rule) is under {STOP_MIN_DISJOINT} for both parent sets",
        "c_np_0_4_noref": c_vals,
        "decision": decision,
        "config": asdict(CFG),
        "datasets_audited": sorted(audits),
        "formula_window": {ds: a["formula_window"] for ds, a in audits.items()},
        "per_dataset_checks": {ds: {k: a[k] for k in ("n_molecules", "n_mols_topf_B_differs_from_A", "n_mols_answer_group_has_extra_keys",
                                                       "n_answer_parent_condition_A", "have_open_search", "n_shipped_deltas", "generation", "seconds")}
                               for ds, a in audits.items()},
        "open_search": search_meta,
        "table": table,
        "enveda_scaffold_hop_ids_from_failure_anatomy": env_hops,
        "scaffold_buckets_of_c": buckets,
        "provisional_baseline": {
            "what": "Reach v2 Stage-1 pools rebuilt by worktree exp-w5-reach-v3-placement (not yet installed on main): "
                    "`live` = wide (10/6/10) + glyco_live + mmp_live, Condition B rows; raw = unfiltered vnp1/vnp2/regio rows plus the mmp_live and glyco_live pools",
            "files": shipped_files,
            "recheck": "re-read (c) against the installed score_cache/pools/{ds}_{mode}_live.parquet once the integrator installs it",
        },
        "examples_noref_B": examples[:60],
        "casmi_files_read": 0,
    }
    out = RES_DIR / "phase0_headroom.json"
    out.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    _log(f"decision {decision}: (c) np_0_4 noref = {c_vals}")
    return rec


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("search", "audit"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True, choices=DEV_DATASETS)
    sub.add_parser("scaffold")
    sub.add_parser("summarize")
    a = ap.parse_args(argv)
    if a.cmd == "search":
        run_search(a.dataset)
    elif a.cmd == "audit":
        run_audit(a.dataset)
    elif a.cmd == "scaffold":
        run_scaffold()
    else:
        run_summarize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
