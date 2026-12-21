"""Shared paths, metrics, cosines, bootstrap, glycoside classification and leakage helpers for simulator-timstof."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
from pipeline.paths import INPUTS, OUT  # noqa: E402

BUILD = OUT / "simulator_timstof"
TABLE_DIR = BUILD / "table"
GATE_DIR = BUILD / "gate"
STAGE0_DIR = BUILD / "stage0"
STAGE1_DIR = BUILD / "stage1"
COLAB_DIR = BUILD / "colab"
RESULTS_DIR = ROOT / "pipeline" / "results" / "simulator_timstof"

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

# Spectral comparison constants (exact match to pipeline/isomer_rank/simulated.py & simulator-timstof.md)
PROTON = 1.007276
NH4 = 18.033823
CL = 34.969402
HCOOH = 46.005479
FAMILY = {
    "[M+H]+": "H",
    "[M+NH4]+": "H",
    "[M-H2O+H]+": "H",
    "[M-2H2O+H]+": "H",
    "[M-H]-": "N",
    "[M+CH2O2-H]-": "N",
    "[M+Cl]-": "N",
    "[M-H2O-H]-": "N",
}
ION_LOSS = {"[M+NH4]+": NH4 - PROTON, "[M+CH2O2-H]-": HCOOH, "[M+Cl]-": CL + PROTON}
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
# Real enveda-180 base-peak-intensity merge shares at (20, 40, 60) eV (simulator-timstof.md §4.3)
ENVEDA_MERGE_WEIGHTS = {20.0: 0.507, 40.0: 0.331, 60.0: 0.162}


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
    """Return sorted unique finite energies in (0, 200] eV from a list/array column."""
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


# ------------------------------------------------------------------------------------------------ spectral views & cosines


def term_peaks(mz, it, precursor_mz: float, adduct: str = "[M+H]+"):
    """Term's rule (pipeline/isomer_rank/simulated.py): >=0.5% base peak, <= cut, top 60, unit sqrt weights."""
    if adduct not in FAMILY or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o] / it.max()
    cut = float(precursor_mz) - ION_LOSS.get(adduct, 0.0) - TERM_BELOW_PRECURSOR
    keep = (it >= TERM_FLOOR) & (mz <= cut)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > TERM_MEASURED_TOP:
        sel = np.sort(np.argsort(-it, kind="stable")[:TERM_MEASURED_TOP])
        mz, it = mz[sel], it[sel]
    w = np.sqrt(it)
    return cut, mz, w / np.linalg.norm(w), it


def full_cleaned_peaks(mz, it, precursor_mz: float, max_mz: float = GLACIER_UPPER_LIMIT):
    """Full cleaned view (simulator-timstof.md §5.1, §7): <= precursor + 0.05 Da (and < max_mz), top 100, no extra floor."""
    if precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o] / it.max()
    cut = min(float(precursor_mz) + FULL_ABOVE_PRECURSOR, max_mz - 1e-6)
    keep = mz <= cut
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > FULL_TOP:
        sel = np.sort(np.argsort(-it, kind="stable")[:FULL_TOP])
        mz, it = mz[sel], it[sel]
    w = np.sqrt(it)
    return cut, mz, w / np.linalg.norm(w), it


def matched_cosine_unit(
    mmz: np.ndarray,
    mw: np.ndarray,
    smz: np.ndarray,
    sw: np.ndarray,
    tol_da: float = TOL_DA,
    tol_ppm: float = TOL_PPM,
) -> float:
    """One-to-one greedy matched-peak cosine on ascending m/z and unit-norm weight vectors (exact match to simulated.py & pilot_diagnosis.py)."""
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
    """Filter simulated peaks to `smz <= cut`, keep `top_k` strongest in ascending m/z, return (mz, unit_sqrt_w)."""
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
    """Matched-peak cosine between preprocessed measured peaks and raw (ascending) simulated peaks."""
    if len(smz) == 0:
        return 0.0
    shifted = smz + shift if shift != 0.0 else smz
    pmz, pw = prep_sim_for_view(shifted, sit, cut, top_k=sim_top)
    return matched_cosine_unit(mmz, mw, pmz, pw)


def summed_spectra(
    sims: list[tuple[np.ndarray, np.ndarray]],
    weights: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine single-energy simulations per 0.01 Da bin after base-peak scaling each energy (matches training_table.py).

    Optional `weights` scales each energy's base-peak-normalized spectrum before summing (e.g. ENVEDA_MERGE_WEIGHTS).
    """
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
    """Share of measured linear intensity whose m/z lies within max(tol_da, tol_ppm) of any sorted `cand_mz`."""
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
    """Share of simulated linear intensity whose m/z meets any sorted measured peak `mmz` within tolerance."""
    tot = float(sit.sum())
    if len(smz) == 0 or tot <= 0.0 or len(mmz) == 0:
        return 0.0
    idx = np.searchsorted(mmz, smz)
    lo = np.clip(idx - 1, 0, len(mmz) - 1)
    hi = np.clip(idx, 0, len(mmz) - 1)
    d = np.minimum(np.abs(mmz[lo] - smz), np.abs(mmz[hi] - smz))
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * smz)
    return float(sit[d <= tol].sum() / tot)


def oracle_intensity_spectrum(
    mmz: np.ndarray,
    mit: np.ndarray,
    cand_mz: np.ndarray,
    cut: float,
    tol_da: float = TOL_DA,
    tol_ppm: float = TOL_PPM,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-fragment answer oracle: keep candidate masses <= cut and assign each the matched measured intensity.

    If multiple measured peaks fall within tolerance of a candidate mass (or one measured peak matches multiple
    candidate masses), assign each measured peak to its nearest candidate mass <= cut (1-to-1 best match per measured
    peak) so the oracle does not double-count measured peaks and gives the exact fixed-fragment closeness ceiling.
    """
    cand = cand_mz[cand_mz <= cut]
    if len(mmz) == 0 or len(cand) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    idx = np.searchsorted(cand, mmz)
    lo = np.clip(idx - 1, 0, len(cand) - 1)
    hi = np.clip(idx, 0, len(cand) - 1)
    d_lo = np.abs(cand[lo] - mmz)
    d_hi = np.abs(cand[hi] - mmz)
    best = np.where(d_lo <= d_hi, lo, hi)
    best_d = np.minimum(d_lo, d_hi)
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * mmz)
    hit = best_d <= tol
    if not hit.any():
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    inten = np.zeros(len(cand), dtype=np.float64)
    np.maximum.at(inten, best[hit], mit[hit])
    pos = inten > 0
    return cand[pos], inten[pos]


# ------------------------------------------------------------------------------------------------ separation & bootstrap


def separation_metrics(answer_score: float, rival_scores: np.ndarray) -> tuple[float, float]:
    """Return (pairwise_win_rate, mrr25) with exact tie handling (average rank / tie counts half).

    If `rival_scores` is empty, returns (nan, 1.0).
    """
    r = np.asarray(rival_scores, dtype=np.float64)
    if len(r) == 0:
        return float("nan"), 1.0
    better = int((r > answer_score).sum())
    tied = int((r == answer_score).sum())
    worse = int((r < answer_score).sum())
    win_rate = (worse + 0.5 * tied) / len(r)
    # Expected reciprocal rank under uniform tie-breaking among (1 + tied) tied items at ranks (better+1 .. better+1+tied)
    if tied == 0:
        rank = better + 1
        mrr25 = 1.0 / rank if rank <= 25 else 0.0
    else:
        ranks = np.arange(better + 1, better + 2 + tied)
        mrr25 = float(np.mean(np.where(ranks <= 25, 1.0 / ranks, 0.0)))
    return float(win_rate), float(mrr25)


def bootstrap_interval(values: np.ndarray, clusters=None, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> list[float]:
    """2,000-draw cluster bootstrap 95% interval (seed 0), matching pilot_readings.py:128-140."""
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
    """Paired difference (b - a, i.e. candidate minus baseline) with 95% cluster bootstrap interval."""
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


# ------------------------------------------------------------------------------------------------ chemistry helpers


_GLYCOSIDE_SMARTS = None


def is_glycoside(smiles: str) -> bool:
    """Detect common O-/N-/C-glycoside sugar rings (pyranose or furanose with >=2 ring-oxygenated carbons + glycosidic linkage)."""
    global _GLYCOSIDE_SMARTS
    from rdkit import Chem

    if _GLYCOSIDE_SMARTS is None:
        # 5- or 6-membered saturated oxygen heterocycle bearing >=2 OH/OR substituents + O/N/S glycosidic atom (incl. aromatic N in nucleosides)
        _GLYCOSIDE_SMARTS = [
            Chem.MolFromSmarts("[C;R1]1([#7,#8,#16])[C;R1]([#8])[C;R1]([#8])[C;R1]([#8])[C;R1]([#6,#8])[O;R1]1"),
            Chem.MolFromSmarts("[C;R1]1([#7,#8,#16])[C;R1]([#8])[C;R1]([#8])[C;R1]([#6,#8])[O;R1]1"),
            # Deoxy-sugar pyranose (e.g. rhamnose / fucose / digitoxose)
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


def morgan_fps(smiles_list: list[str], radius: int = 2, fp_size: int = 2048):
    """Compute RDKit Morgan fingerprints for a list of SMILES (None for unparsable)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        out.append(gen.GetFingerprint(m) if m is not None else None)
    return out
