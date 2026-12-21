"""The competition's metric, reproduced offline (README.md "Scorer rules"): MRR@25 over the molecules of the answer
key; a guess matches when its heavy-atom composition equals the answer's and its metric key (stereochemistry
removed, RDKit canonical tautomer, InChIKey first block, RDKit 2026.03.3) equals the answer's; an unparseable guess
is a miss, and so is a guess RDKit parses but InChI cannot take (no metric key; RDKit's InChI raises on it, and the
organisers' metric may too, so serving never submits one: predict.merge.dedup_by_metric_key); an empty guess list,
more than 25 guesses, a duplicate molecule_id or a NaN makes the submission an error; a molecule missing from the
submission scores 0; unknown ids are ignored; an answer may list several accepted structures joined by ';'. Plus
the diagnostics the benchmark reports: hit@k, formula accuracy, slices, bootstrap intervals and paired differences.
Metric keys are cached on disk (build/benchmark/key_cache.parquet).
"""
from __future__ import annotations

import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import BUILD  # noqa: E402

from labtools.paths import cache_path, file_hash
from labtools.artifacts import locked
from rdkit import __version__ as _rdkit_version

KEY_CACHE = cache_path("build/benchmark/key_cache.parquet", signature=file_hash(__file__) + _rdkit_version)
# The format rules live with the prediction path; the scorer re-exports them so its callers see one vocabulary.
from predict.submission import MAX_GUESSES, SubmissionError, read_submission, split_guesses, validate_submission, write_submission  # noqa: E402,F401


_TE = None
_KEY_CACHE_STATE = None  # one (resolved path, file stamp, dictionary) for this process


def clear_key_cache() -> None:
    """Release the in-memory metric-key cache, e.g. when an evaluation run ends."""
    global _KEY_CACHE_STATE
    _KEY_CACHE_STATE = None


def _key_cache_stamp(path: Path):
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _load_key_cache(path: Path) -> dict:
    global _KEY_CACHE_STATE
    stamp = _key_cache_stamp(path)
    if _KEY_CACHE_STATE is None or _KEY_CACHE_STATE[:2] != (path, stamp):
        clear_key_cache()
        cache = {}
        if stamp is not None:
            c = pd.read_parquet(path)
            cache = dict(zip(c["smiles"], zip(c["key"], c["composition"])))
        _KEY_CACHE_STATE = path, stamp, cache
    return _KEY_CACHE_STATE[2]


def key_and_composition(smiles: str) -> tuple[str | None, str | None]:
    """(metric key, heavy-atom composition such as 'C8N4O2') of one SMILES; (None, None) when it does not parse, and
    (None, its composition) when RDKit parses it but InChI cannot take it (both are misses, rank_submission)."""
    global _TE
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None, None
    counts = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    comp = "".join(f"{el}{counts[el]}" for el in sorted(counts))
    Chem.RemoveStereochemistry(mol)
    if _TE is None:
        _TE = rdMolStandardize.TautomerEnumerator()
    try:
        key = Chem.MolToInchiKey(_TE.Canonicalize(mol))[:14] or None
    except Exception:  # noqa: BLE001
        try:
            key = Chem.MolToInchiKey(mol)[:14] or None
        except Exception:  # noqa: BLE001  (e.g. a cation RDKit parses but cannot kekulize again, results/rankers/scope/README.md)
            key = None
    return key, comp


def keys_and_compositions(smiles_list, processes: int = 12) -> dict:
    """Serialize read/merge/write so concurrent callers cannot discard each other's keys."""
    with locked(Path(KEY_CACHE).with_suffix(".lock")):
        return _keys_and_compositions_locked(smiles_list, processes)


def _keys_and_compositions_locked(smiles_list, processes: int = 12) -> dict:
    """{smiles: (key, composition)} through the disk cache and a process pool. Reuse the loaded cache until its path,
    file identity, size or timestamps change; clear_key_cache() releases it explicitly."""
    global _KEY_CACHE_STATE
    uniq = sorted({s for s in smiles_list if isinstance(s, str) and s})
    path = Path(KEY_CACHE).resolve()
    cache = _load_key_cache(path)
    todo = [s for s in uniq if s not in cache]
    if todo:
        if len(todo) < 2000 or processes <= 1:
            new = [key_and_composition(s) for s in todo]
        else:
            with get_context("spawn").Pool(processes) as pool:
                new = pool.map(key_and_composition, todo, chunksize=200)
        clear_key_cache()  # a failed write must not leave unpersisted entries in the retained cache
        cache.update(zip(todo, new))
        path.parent.mkdir(parents=True, exist_ok=True)
        from rankers.common import write_atomic
        write_atomic(pd.DataFrame({"smiles": list(cache), "key": [v[0] for v in cache.values()],
                                   "composition": [v[1] for v in cache.values()]}), path)
        _KEY_CACHE_STATE = path, _key_cache_stamp(path), cache
    return {s: cache[s] for s in uniq}


def rank_submission(submission: pd.DataFrame, answers: pd.DataFrame, processes: int = 12) -> pd.DataFrame:
    """Per answer molecule: rank of the first correct guess (0 = miss), the reciprocal rank, and whether the top
    guess and any guess have the answer's heavy-atom composition. `answers` needs molecule_id and smiles."""
    guesses = validate_submission(submission)
    ids = answers["molecule_id"].astype(str).tolist()
    accepted = [split_guesses(s) for s in answers["smiles"]]
    scored = {mid: guesses[mid] for mid in ids if mid in guesses}
    kc = keys_and_compositions([s for g in scored.values() for s in g] + [s for a in accepted for s in a], processes)
    rows = []
    for mid, structs in zip(ids, accepted):
        acc = [kc[s] for s in structs if kc[s][0] is not None]
        if not acc:
            raise ValueError(f"answer {mid!r} has no parseable structure")
        g = scored.get(mid)
        if g is None:
            rows.append((mid, 0, 0.0, False, False, False, 0))
            continue
        rank, top_formula, any_formula, n_valid = 0, False, False, 0
        for i, s in enumerate(g, start=1):
            key, comp = kc[s]
            if key is None:
                continue
            n_valid += 1
            formula_ok = any(comp == a_comp for _, a_comp in acc)
            if i == 1:
                top_formula = formula_ok
            any_formula = any_formula or formula_ok
            if rank == 0 and any(comp == a_comp and key == a_key for a_key, a_comp in acc):
                rank = i
        rows.append((mid, rank, 1.0 / rank if rank else 0.0, True, top_formula, any_formula, n_valid))
    return pd.DataFrame(rows, columns=["molecule_id", "rank", "rr", "submitted", "formula_top1", "formula_any", "n_valid"])


def summary(per: pd.DataFrame) -> dict:
    r = per["rank"].to_numpy()
    if len(r) == 0:
        return {"n": 0}
    return {"n": int(len(r)), "mrr": float(per["rr"].mean()), "hit@1": float((r == 1).mean()), "hit@5": float(((r >= 1) & (r <= 5)).mean()),
            "hit@25": float(((r >= 1) & (r <= 25)).mean()), "formula_top1": float(per["formula_top1"].mean()), "formula_any": float(per["formula_any"].mean())}


def bootstrap_ci(values: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap interval of the mean over molecules."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    if len(values) == 0:
        return float("nan"), float("nan")
    means = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_difference(per_a: pd.DataFrame, per_b: pd.DataFrame, n: int = 1000, seed: int = 0) -> dict:
    """MRR(a) - MRR(b) over the same molecules with a paired bootstrap interval and the share of resamples > 0."""
    m = per_a[["molecule_id", "rr"]].merge(per_b[["molecule_id", "rr"]], on="molecule_id", suffixes=("_a", "_b"))
    d = (m["rr_a"] - m["rr_b"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]) if len(d) else np.array([np.nan])
    return {"n": int(len(d)), "difference": float(d.mean()) if len(d) else float("nan"), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "share_positive": float((boots > 0).mean())}


def score(submission: pd.DataFrame, answers: pd.DataFrame, slices=("slice", "mass_bin", "in_coconut", "refs", "ion_modes"), processes: int = 12):
    """(scores dict, per-molecule table): the metric, hit@k, formula accuracy, the bootstrap interval and per-slice
    summaries over the columns of `answers` named in `slices`."""
    answers = answers.copy()
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    per = rank_submission(submission, answers, processes)
    out = summary(per)
    out["mrr_ci95"] = list(bootstrap_ci(per["rr"].to_numpy()))
    out["n_submitted"] = int(per["submitted"].sum())
    joined = per.merge(answers, on="molecule_id", how="left")
    out["slices"] = {c: {str(v): summary(g) for v, g in joined.groupby(c, dropna=False, sort=True)} for c in slices if c in joined.columns}
    return out, per
