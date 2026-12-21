"""Shared constants, paths, negative-mode spectral views, sparsity metrics and bootstrap helpers for Experiment 3."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS, OUT  # noqa: E402

BUILD = OUT / "glacier_neg"
TABLE_DIR = BUILD / "table"
GATE_DIR = BUILD / "gate"
STAGE0_DIR = BUILD / "stage0"
STAGE1_DIR = BUILD / "stage1"
STAGE2_DIR = BUILD / "stage2"
DOWNSTREAM_DIR = BUILD / "downstream"
COLAB_DIR = BUILD / "colab"
RESULTS_DIR = ROOT / "pipeline" / "results" / "glacier_neg"

# Shared read-only inputs (main checkout)
COMBINED = INPUTS / "clean" / "combined.parquet"
ISOMER_INDEX = INPUTS / "formula_to_isomer" / "index"
POOL = INPUTS / "pool" / "pool.parquet"
PLACEHOLDER = INPUTS / "predict" / "placeholder_answers.parquet"
ALL_MOLECULES = INPUTS / "answers_at_places_2_to_25" / "dataset" / "all_molecules.parquet"
GLACIER_CKPT = INPUTS / "glacier" / "glacier_msg.ckpt"
GLACIER_SHA256 = "f43322c71802eafd1fe35886598df9b95649c9074a24d5fb5b84733159ea8fdb"
MSG_LABELS = INPUTS / "rankers" / "glacier" / "downloads" / "msg_all_extracted" / "data" / "msg_all" / "labels.tsv"
MSG_SPLIT = INPUTS / "rankers" / "glacier" / "downloads" / "msg_all_extracted" / "data" / "msg_all" / "splits" / "split.tsv"
MSG_NORM_CACHE = INPUTS / "evaluation" / "_cache" / "corpus_norm_7fcfbad0c8a9a8da.parquet"
FROZEN = ROOT / "legacy-pipeline" / "benchmark" / "frozen"
CAPTURE_DEFAULT = ROOT.parent / "mass-spec-dataset-answer-places-2-to-25" / "build" / "answers_at_places_2_to_25" / "capture"

# Negative-mode chemistry & spectral comparison constants (exact match to clean/adducts.py & simulated.py)
PROTON = 1.007276
CL = 34.969402
HCOOH = 46.005479
H2O = 18.010565

NEG_ADDUCTS: tuple[str, ...] = ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-")
NEG_ADDUCT_SET = frozenset(NEG_ADDUCTS)
NEG_LOSSES: tuple[str, ...] = ("H2O", "2H2O", "CO2", "CO")
ION_LOSS: dict[str, float] = {
    "[M+CH2O2-H]-": HCOOH,
    "[M+Cl]-": CL + PROTON,
}
PLUSKAL_CL_CONTAMINANT_MZ = 173.54
PLUSKAL_CL_CONTAMINANT_TOL_DA = 0.02

TOL_DA = 0.01
TOL_PPM = 15.0
TERM_FLOOR = 0.005
TERM_MEASURED_TOP = 60
TERM_SIMULATED_TOP = 100
TERM_BELOW_PRECURSOR = 1.5
FULL_ABOVE_PRECURSOR = 0.05
FULL_TOP = 100
GLACIER_UPPER_LIMIT = 1500.0
GLACIER_NUM_BINS = 150000
GLACIER_SCALE = (GLACIER_NUM_BINS - 1) / GLACIER_UPPER_LIMIT

BOOT_DRAWS = 2000
BOOT_SEED = 0

BAD_LABEL_FLAGS = frozenset({"low_resolution", "ion_trap_cid", "charged_structure", "chimeric"})
ALLOWED_INSTRUMENTS = ("Orbitrap", "QTOF", "timsTOF")
DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
ENVEDA_MERGE_WEIGHTS = {20.0: 0.507, 40.0: 0.331, 60.0: 0.162}

NP_LIBS = frozenset({
    "enveda-np-examples",
    "tims_bench:plant_spikein_lib",
    "boku_flavonoids",
    "cembio_oxylipins",
    "mona_natural_products:BEH_C18_Natural_Products_Pos",
    "mona_natural_products:BEH_C18_Natural_Products_Neg",
    "mona_natural_products:VF-NPL-QE",
    "mona_natural_products:VF-NPL-QTOF",
    "massbank_2026.03",
    "mona",
    "massbank",
    "riken",
    "pluskal_ms2",
    "msdial",
})


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def write_json(doc: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n")
    tmp.rename(path)


def shown(path: str | Path) -> str:
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def parse_label_flags(raw) -> set[str]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return set()
    return {tok.strip() for tok in str(raw).split(",") if tok.strip()}


def has_bad_flag(raw) -> bool:
    return bool(parse_label_flags(raw) & BAD_LABEL_FLAGS)


def parse_valid_energies(raw) -> list[float]:
    if raw is None:
        return []
    out = set()
    for x in raw:
        if x is None:
            continue
        v = float(x)
        if math.isfinite(v) and 0.0 < v <= 200.0:
            out.add(v)
    return sorted(out)


# ------------------------------------------------------------------------------------------------ negative spectral views


def neg_compared_precursor_mz(precursor_mz: float, adduct: str) -> float:
    """Reference deprotonated ion m/z: [M-H]- for [M-H]-, formate, and [M+Cl]-; [M-H2O-H]- for water-loss."""
    return float(precursor_mz) - ION_LOSS.get(adduct, 0.0)


def neg_full_cut(precursor_mz: float, adduct: str, max_mz: float = GLACIER_UPPER_LIMIT) -> float:
    """Full-spectrum training/scoring cut: [M-H]- + 0.05 Da for [M-H]-/formate/Cl, [M-H2O-H]- + 0.05 Da for water-loss."""
    return min(neg_compared_precursor_mz(precursor_mz, adduct) + FULL_ABOVE_PRECURSOR, max_mz - 1e-6)


def neg_term_cut(precursor_mz: float, adduct: str) -> float:
    """Ranking-term fragment-region cut: exact match to pipeline/isomer_rank/simulated.py (compared ion - 1.5 Da)."""
    return neg_compared_precursor_mz(precursor_mz, adduct) - TERM_BELOW_PRECURSOR


def neg_term_peaks(mz, it, precursor_mz: float, adduct: str = "[M-H]-"):
    """Exact match to simulated.py's peaks_of for negative-family adducts: >=0.5% base, <= term_cut, top 60, unit sqrt."""
    if adduct not in NEG_ADDUCT_SET or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o] / it.max()
    cut = neg_term_cut(precursor_mz, adduct)
    keep = (it >= TERM_FLOOR) & (mz <= cut)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > TERM_MEASURED_TOP:
        sel = np.sort(np.argsort(-it, kind="stable")[:TERM_MEASURED_TOP])
        mz, it = mz[sel], it[sel]
    w = np.sqrt(it)
    return cut, mz, w / np.linalg.norm(w), it


def neg_full_cleaned_peaks(mz, it, precursor_mz: float, adduct: str = "[M-H]-", max_mz: float = GLACIER_UPPER_LIMIT):
    """Negative-mode full cleaned view: <= [M-H]- + 0.05 Da (formate/Cl strip adduct loss!), top 100, unit sqrt weights."""
    if adduct not in NEG_ADDUCT_SET or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o] / it.max()
    cut = neg_full_cut(precursor_mz, adduct, max_mz=max_mz)
    keep = mz <= cut
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > FULL_TOP:
        sel = np.sort(np.argsort(-it, kind="stable")[:FULL_TOP])
        mz, it = mz[sel], it[sel]
    w = np.sqrt(it)
    return cut, mz, w / np.linalg.norm(w), it


def filter_pluskal_cl_contaminant(
    mz,
    it,
    ingest_lib: str,
    adduct: str,
    target_mz: float = PLUSKAL_CL_CONTAMINANT_MZ,
    tol_da: float = PLUSKAL_CL_CONTAMINANT_TOL_DA,
    renormalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove the `pluskal_ms2` `[M+Cl]-` background contaminant peak at `m/z 173.54 (±0.02 Da)`.

    Leaves all other libraries, adducts, and peaks untouched. When `renormalize=True` (default) and the
    removed contaminant included the base peak (lowering the remaining positive peak maximum), rescales
    remaining intensities to base peak `1.0`. Handles `None` and empty-after-filter spectra safely.
    Returns `(filtered_mz, filtered_it, n_peaks_removed)`.
    """
    if mz is None or it is None:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0
    mz_arr = np.asarray(mz, dtype=np.float64).reshape(-1)
    it_arr = np.asarray(it, dtype=np.float64).reshape(-1)
    if str(ingest_lib) != "pluskal_ms2" or str(adduct) != "[M+Cl]-" or len(mz_arr) == 0:
        return mz_arr, it_arr, 0
    is_contam = np.isfinite(mz_arr) & (np.abs(mz_arr - float(target_mz)) <= float(tol_da) + 1e-12)
    n_removed = int(is_contam.sum())
    if n_removed == 0:
        return mz_arr, it_arr, 0
    rem_mz = mz_arr[~is_contam]
    rem_it = it_arr[~is_contam]
    if renormalize and len(rem_it) > 0:
        orig_pos = it_arr[np.isfinite(it_arr) & (it_arr > 0.0)]
        rem_pos = rem_it[np.isfinite(rem_it) & (rem_it > 0.0)]
        if len(orig_pos) > 0 and len(rem_pos) > 0:
            orig_max = float(orig_pos.max())
            rem_max = float(rem_pos.max())
            if rem_max < orig_max and rem_max > 0.0:
                rem_it = rem_it / rem_max
    return rem_mz, rem_it, n_removed


def weight_target_peaks(
    mz: np.ndarray,
    it: np.ndarray,
    term_cut: float,
    precursor_weight: float = 1.0,
) -> np.ndarray:
    """Compute unit-norm sqrt target weights, optionally downweighting precursor-region peaks (`mz > term_cut`).

    When `precursor_weight == 1.0` (default), returns exact `sqrt(it) / ||sqrt(it)||`.
    When `precursor_weight < 1.0` and fragment peaks (`mz <= term_cut`) are present, scales precursor-region
    weights by `precursor_weight` before L2 normalization so low-energy Orbitrap `[M+Cl]-` precursor peaks
    do not dominate the spectral loss.
    """
    pw = float(precursor_weight)
    if not math.isfinite(pw) or pw < 0.0:
        raise ValueError(f"precursor_weight must be a finite number >= 0, got {precursor_weight}")
    it_arr = np.asarray(it, dtype=np.float64)
    it_clean = np.where(np.isfinite(it_arr) & (it_arr > 0.0), it_arr, 0.0)
    w = np.sqrt(it_clean)
    if pw != 1.0 and len(w) > 0:
        mz_arr = np.asarray(mz, dtype=np.float64)
        is_prec = np.isfinite(mz_arr) & (mz_arr > float(term_cut))
        if is_prec.any() and ((~is_prec) & (w > 0.0)).any():
            w = np.where(is_prec, w * pw, w)
    nw = float(np.linalg.norm(w))
    if not math.isfinite(nw) or nw <= 0.0:
        return np.zeros(len(w), dtype=np.float32)
    return (w / nw).astype(np.float32)


def matched_cosine_unit(
    mmz: np.ndarray,
    mw: np.ndarray,
    smz: np.ndarray,
    sw: np.ndarray,
    tol_da: float = TOL_DA,
    tol_ppm: float = TOL_PPM,
) -> float:
    if len(mmz) == 0 or len(smz) == 0:
        return 0.0
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * mmz)
    lo = np.searchsorted(smz, mmz - tol, "left")
    hi = np.searchsorted(smz, mmz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return 0.0
    i = np.repeat(np.arange(len(mmz)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = mw[i] * sw[j]
    if cnt.max() == 1 and len(np.unique(j)) == len(j):
        return float(prod.sum())
    o = np.lexsort((j, i, -prod))
    used_i = np.zeros(len(mmz), dtype=bool)
    used_j = np.zeros(len(smz), dtype=bool)
    s = 0.0
    for k in o:
        ii, jj = int(i[k]), int(j[k])
        if not used_i[ii] and not used_j[jj]:
            used_i[ii] = True
            used_j[jj] = True
            s += float(prod[k])
    return float(s)


def prep_sim_for_view(smz: np.ndarray, sit: np.ndarray, cut: float, top_k: int = TERM_SIMULATED_TOP) -> tuple[np.ndarray, np.ndarray]:
    smz = np.asarray(smz, dtype=np.float64)
    sit = np.asarray(sit, dtype=np.float64)
    keep = (smz <= cut) & (sit > 0)
    smz, sit = smz[keep], sit[keep]
    if len(smz) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if len(smz) > top_k:
        sel = np.sort(np.argsort(-sit, kind="stable")[:top_k])
        smz, sit = smz[sel], sit[sel]
    b = np.sqrt(np.clip(sit, 0.0, None))
    nb = float(np.linalg.norm(b))
    if nb == 0.0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return smz, b / nb


def cosine_against_sim(
    cut: float,
    mmz: np.ndarray,
    mw: np.ndarray,
    smz: np.ndarray,
    sit: np.ndarray,
    shift: float = 0.0,
    sim_top: int = TERM_SIMULATED_TOP,
) -> float:
    if len(smz) == 0:
        return 0.0
    shifted = smz + shift if shift != 0.0 else smz
    pmz, pw = prep_sim_for_view(shifted, sit, cut, top_k=sim_top)
    return matched_cosine_unit(mmz, mw, pmz, pw)


def summed_spectra(
    sims: list[tuple[np.ndarray, np.ndarray]],
    weights: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    mzs, its = [], []
    if weights is None:
        weights = [1.0] * len(sims)
    for (m, it), w in zip(sims, weights):
        m = np.asarray(m, dtype=np.float64)
        it = np.asarray(it, dtype=np.float64)
        if len(m) == 0:
            continue
        mx = float(it.max())
        if mx <= 0.0:
            continue
        mzs.append(m)
        its.append((it / mx) * float(w))
    if not mzs:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    mz = np.concatenate(mzs)
    it = np.concatenate(its)
    b = np.floor(mz * GLACIER_SCALE).astype(np.int64)
    o = np.lexsort((-it, b))
    b, mz, it = b[o], mz[o], it[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return mz[first], np.add.reduceat(it, np.flatnonzero(first))


def coverage_forward(mmz: np.ndarray, mit: np.ndarray, cand_mz: np.ndarray, tol_da: float = TOL_DA, tol_ppm: float = TOL_PPM) -> float:
    tot = float(mit.sum())
    if len(mmz) == 0 or tot <= 0.0 or len(cand_mz) == 0:
        return 0.0
    idx = np.searchsorted(cand_mz, mmz)
    lo = np.clip(idx - 1, 0, len(cand_mz) - 1)
    hi = np.clip(idx, 0, len(cand_mz) - 1)
    d = np.minimum(np.abs(cand_mz[lo] - mmz), np.abs(cand_mz[hi] - mmz))
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * mmz)
    return float(mit[d <= tol].sum() / tot)


def coverage_reverse(smz: np.ndarray, sit: np.ndarray, mmz: np.ndarray, tol_da: float = TOL_DA, tol_ppm: float = TOL_PPM) -> float:
    tot = float(sit.sum())
    if len(smz) == 0 or tot <= 0.0 or len(mmz) == 0:
        return 0.0
    idx = np.searchsorted(mmz, smz)
    lo = np.clip(idx - 1, 0, len(mmz) - 1)
    hi = np.clip(idx, 0, len(mmz) - 1)
    d = np.minimum(np.abs(mmz[lo] - smz), np.abs(mmz[hi] - smz))
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * smz)
    return float(sit[d <= tol].sum() / tot)


def sparsity_metrics(intensities: np.ndarray) -> tuple[int, int, float]:
    """Return (n_ge_1pct, n_ge_5pct, exp_entropy) for positive peak intensities."""
    it = np.asarray(intensities, dtype=np.float64)
    it = it[np.isfinite(it) & (it > 0)]
    if len(it) == 0:
        return 0, 0, 0.0
    mx = float(it.max())
    rel = it / mx
    n1 = int((rel >= 0.01).sum())
    n5 = int((rel >= 0.05).sum())
    p = it / float(it.sum())
    h = -float(np.sum(p * np.log(np.clip(p, 1e-15, None))))
    return n1, n5, float(math.exp(h))


def separation_metrics(answer_score: float, rival_scores: np.ndarray) -> tuple[float, float]:
    r = np.asarray(rival_scores, dtype=np.float64)
    if len(r) == 0:
        return float("nan"), 1.0
    better = int((r > answer_score).sum())
    tied = int((r == answer_score).sum())
    worse = int((r < answer_score).sum())
    win_rate = (worse + 0.5 * tied) / len(r)
    if tied == 0:
        rank = better + 1
        mrr25 = 1.0 / rank if rank <= 25 else 0.0
    else:
        ranks = np.arange(better + 1, better + 2 + tied)
        mrr25 = float(np.mean(np.where(ranks <= 25, 1.0 / ranks, 0.0)))
    return float(win_rate), float(mrr25)


def bootstrap_interval(values: np.ndarray, clusters=None, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> list[float]:
    d = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(d)
    d = d[ok]
    if len(d) == 0:
        return [float("nan"), float("nan")]
    if clusters is None:
        sums = d
        counts = np.ones(len(d), dtype=np.float64)
    else:
        c = np.asarray(clusters)[ok]
        _, inv = np.unique(c, return_inverse=True)
        sums = np.bincount(inv, weights=d)
        counts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(draws, len(sums)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def paired_summary(a: np.ndarray, b: np.ndarray, clusters=None) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    c = np.asarray(clusters)[ok] if clusters is not None else None
    if len(a) == 0:
        return {"n": 0, "baseline": float("nan"), "candidate": float("nan"), "diff": float("nan"), "ci95": [float("nan"), float("nan")]}
    diff = b - a
    return {
        "n": int(len(a)),
        "clusters": int(len(np.unique(c))) if c is not None else int(len(a)),
        "baseline": float(a.mean()),
        "candidate": float(b.mean()),
        "diff": float(diff.mean()),
        "ci95": bootstrap_interval(diff, c),
        "up": int((diff > 0).sum()),
        "down": int((diff < 0).sum()),
    }


def single_summary(a: np.ndarray, clusters=None) -> dict:
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a)
    a = a[ok]
    c = np.asarray(clusters)[ok] if clusters is not None else None
    if len(a) == 0:
        return {"n": 0, "mean": float("nan"), "ci95": [float("nan"), float("nan")]}
    return {
        "n": int(len(a)),
        "clusters": int(len(np.unique(c))) if c is not None else int(len(a)),
        "mean": float(a.mean()),
        "ci95": bootstrap_interval(a, c),
    }


_GLYCOSIDE_SMARTS = None


def is_glycoside(smiles: str) -> bool:
    global _GLYCOSIDE_SMARTS
    from rdkit import Chem

    if _GLYCOSIDE_SMARTS is None:
        _GLYCOSIDE_SMARTS = [
            Chem.MolFromSmarts("[C;R1]1([#7,#8,#16])[C;R1]([#8])[C;R1]([#8])[C;R1]([#8])[C;R1]([#6,#8])[O;R1]1"),
            Chem.MolFromSmarts("[C;R1]1([#7,#8])[C;R1][C;R1]([#8])[C;R1]([#8])[C;R1][O;R1]1"),
        ]
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return False
    return any(mol.HasSubstructMatch(p) for p in _GLYCOSIDE_SMARTS)


def is_cho_only(smiles: str) -> bool:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return False
    elems = {a.GetSymbol() for a in mol.GetAtoms()}
    return bool(elems) and elems <= {"C", "H", "O"}
