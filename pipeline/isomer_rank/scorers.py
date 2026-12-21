"""The ranking stage's second step (pipeline/docs/ranking-stage-decoupled.md, sections 3 and 6): the scorers. Each is one
function of the query's spectra and the candidate's structure (or, for the formula fit, of the formula ranking stage's
reading), returns one number per candidate row and holds no weight; the combiner (combiner.py) weighs them.

  formula   the formula ranking stage's log-likelihood ratio of the candidate's formula (formula_llr), every row
  cosine    the contrastive ranker's cosine (contrastive.py, or a dev cache of it), every row: its molecule's spectra
            pooled by the set's pooling (POOLINGS); a row without one takes its molecule's lowest, and a molecule without
            any is marked for combiner.no_cosine_rule
  glacier   GLACIER's simulated-spectrum cosine (simulated.py), the shortlisted rows of a molecule with a comparable
            spectrum; NaN for every other row
  frag      the peaks given the candidate's bond-cut fragments, against its formula's other shortlisted candidates
  loss      the observed diagnostic losses the candidate can make, against the same candidates (fragment_term.py)
  ana       the candidate's likeness to the library molecules whose spectra match the query under a mass shift, against
            the same candidates (analogue_term.py)
  batch     the candidate's likeness to the first candidates of the run's other molecules whose spectra match the query
            under a mass shift, against its formula's other candidates in the first pass's first 100 (batch_term.py): a
            second pass, read from the order of the score with every other scorer

frag, loss and ana are zero outside the shortlist and centred with explicit weights (shortlist.centring_weights, by
the set's centring: the shortlist's probabilities or equal weights). The stage computes only the scorers its
configuration names.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula_rank.stage import quantiles

SCORERS = ("formula", "cosine", "glacier", "frag", "loss", "ana", "batch")
WEIGHTED_MEAN, CAPPED = "weighted-mean", "capped"
RANKER_COMBINE_MODES = ("mean", "zscore_mean", "calibrated_mean")
POOLINGS = {  # how the ranker's cosine pools a molecule's spectra, each weighted by its adduct (contrastive.ADDUCT_WEIGHTS): a property of a set
    WEIGHTED_MEAN: "sum(w * cos) / sum(w) over the molecule's used spectra: the adduct-weighted mean, as every shipped set was fitted and scored",
    CAPPED: "sum(w * cos) / max(sum(w), 1): the weighted mean when the weights sum to 1 or more (an [M+H]+ or [M-H]- spectrum, weight 1, among "
            "them); a molecule whose spectra are of weak adducts only keeps them at their weight (one [M+Na]+ spectrum: a fifth)"}
POOLING_BEFORE = WEIGHTED_MEAN  # the pooling of every set and run before the pooling was named (14 November 2026)


def check_ranker_combine(mode: str) -> str:
    if mode not in RANKER_COMBINE_MODES:
        raise ValueError(f"ranker_combine {mode!r} is not one of {RANKER_COMBINE_MODES} (pipeline/isomer_rank/scorers.py)")
    return mode


def combine_checkpoint_cosines(parts, mol: np.ndarray, mode: str = "mean") -> np.ndarray:
    """Combine per-checkpoint pooled cosine arrays across a multi-checkpoint ranker ensemble.

    - `"mean"` (legacy default): unweighted arithmetic mean across checkpoints (exact bit-for-bit parity).
    - `"zscore_mean"` (opt-in): within each molecule's finite rows, z-score each checkpoint independently,
      average the z-scores across checkpoints, and rescale each molecule back to the exact mean and sample std
      of the arithmetic mean (`0.0%` spectral shrinkage; removes inter-checkpoint std skew).
    """
    check_ranker_combine(mode)
    if mode == "calibrated_mean":
        raise ValueError(
            "combine_checkpoint_cosines does not support mode='calibrated_mean' directly; "
            "use checkpoint_mean() with stored checkpoint calibration metadata or explicit ranker_scales"
        )
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in parts], axis=0)
    base = np.mean(stacked, axis=0)
    if mode == "mean" or stacked.shape[0] < 2 or stacked.shape[1] == 0:
        return base
    m = np.asarray(mol, dtype=np.int64)
    n_mol = int(m.max()) + 1
    fin = np.isfinite(base)
    if not fin.any():
        return base
    mf = m[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid_m = cnt >= 2.0
    if not valid_m.any():
        return base

    # Exact per-molecule mean & sample std (ddof=1) of the arithmetic-mean baseline
    bf = base[fin]
    b_mean = np.bincount(mf, weights=bf, minlength=n_mol) / np.maximum(cnt, 1.0)
    b_diff = bf - b_mean[mf]
    b_var = np.bincount(mf, weights=b_diff * b_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    b_std = np.sqrt(np.maximum(b_var, 0.0))

    # Within-molecule z-score for each checkpoint, then unweighted average of z-scores
    z_sum = np.zeros(mf.shape[0], dtype=np.float64)
    n_active = np.zeros(n_mol, dtype=np.float64)
    for k in range(stacked.shape[0]):
        pf = stacked[k, fin]
        k_mean = np.bincount(mf, weights=pf, minlength=n_mol) / np.maximum(cnt, 1.0)
        k_diff = pf - k_mean[mf]
        k_var = np.bincount(mf, weights=k_diff * k_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
        k_std = np.sqrt(np.maximum(k_var, 0.0))
        has_var = valid_m & (k_std > 1e-12)
        n_active += has_var.astype(np.float64)
        z_k = np.where(has_var[mf], k_diff / np.where(has_var[mf], k_std[mf], 1.0), 0.0)
        z_sum += z_k
    z_avg = z_sum / np.maximum(n_active[mf], 1.0)

    # Rescale z_avg within each molecule back to exact (b_mean, b_std) -> 0% spectral shrinkage
    z_mean = np.bincount(mf, weights=z_avg, minlength=n_mol) / np.maximum(cnt, 1.0)
    z_diff = z_avg - z_mean[mf]
    z_var = np.bincount(mf, weights=z_diff * z_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    z_std = np.sqrt(np.maximum(z_var, 0.0))

    ok_m = valid_m & (b_std > 1e-12) & (z_std > 1e-12)
    scale = np.where(ok_m, b_std / np.where(ok_m, z_std, 1.0), 1.0)
    rescaled = np.where(ok_m[mf], b_mean[mf] + z_diff * scale[mf], bf)
    out = base.copy()
    out[fin] = rescaled
    return out


def check_pooling(pooling: str) -> str:
    if pooling not in POOLINGS:
        raise ValueError(f"the pooling {pooling!r} is not one of {list(POOLINGS)} (pipeline/isomer_rank/scorers.py)")
    return pooling


def cpus(processes: int | None) -> int:
    return processes if processes is not None else len(os.sched_getaffinity(0))


# ------------------------------------------------------------------------------------------------- the formula fit

def formula_fit(col: dict) -> np.ndarray:
    """The formula ranking stage's log-likelihood ratio of each row's formula."""
    return np.asarray(col["formula_llr"], np.float64)


# -------------------------------------------------------------------------------------------------- the ranker

def ranker_cosine(setting: dict, candidates: Path, spectra_path: Path, molecules: list[str], mol: np.ndarray, rows: np.ndarray,
                  ki: np.ndarray, ranker, cosines, threads, processes, log, queries: dict | None = None,
                  per_checkpoint: dict | None = None, lse_tau: float | None = None,
                  model_cache: dict | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """The contrastive ranker's cosine of every kept row: from the dev cache (`cosines`) or computed with the checkpoint
    `ranker` (contrastive.py), with the adduct weights, checkpoint and pooling the set's `setting` names (combiner.Configuration.ranker). Returns the cosines
    (float64; a row without one takes its molecule's lowest, NaN for every row of a molecule without any), the
    molecules without any (bool per molecule: combiner.no_cosine_rule) and the record. `queries`, when given a dict, is
    filled with {molecule code: (n, d) float32 the query spectra's embeddings the cosine read} (the embedding-analogue
    scorer's queries: embedding_term.used_rows of each molecule's spectra). `per_checkpoint`, when given a dict, is
    filled with {checkpoint_filename: raw pooled cosine array} for multi-checkpoint ensembles (used by Wave 2 ListNet)."""
    from pipeline.isomer_rank.contrastive import resolve_adduct_weights
    from pipeline.isomer_rank.fusion import get_active_mass_vnp_cache
    from pipeline.isomer_rank.stage import read_spectra
    t0 = time.time()
    if model_cache is None:
        model_cache = get_active_mass_vnp_cache()
    table = setting.get("adduct_weights_table")
    if table is None and setting.get("adduct_weights") is not None:
        table = resolve_adduct_weights(setting["adduct_weights"])
    pooling = check_pooling(setting.get("pooling") or POOLING_BEFORE)
    inst_ov = setting.get("instrument_override")
    eff_lse_tau = lse_tau if lse_tau is not None else setting.get("lse_tau")
    if setting.get("ranker_files"):  # a set that names several checkpoints: the mean of their cosines
        cos, info = checkpoint_mean(setting, candidates, spectra_path, molecules, mol, rows, ki, cosines, threads, processes, log, table, pooling,
                                    folder=checkpoint_folder(ranker), queries=queries, per_checkpoint=per_checkpoint, lse_tau=eff_lse_tau,
                                    model_cache=model_cache)
    elif cosines is not None:
        if eff_lse_tau is not None:
            raise ValueError("multispec_pool_mode='lse_v1' (lse_tau) cannot be used with precomputed linear cosine cache")
        if inst_ov is not None:
            raise ValueError(
                f"ranker_instrument_override={inst_ov!r} cannot be used with precomputed dev cosine cache; "
                "compute cosines live or pass override-matched scores"
            )
        from pipeline.isomer_rank.cosine_cache import Cache
        cache = Cache(cosines)
        cache.check(candidates, spectra_path, setting.get("ranker_sha256"))
        cos = cache.combine(table, pooling=pooling)[rows]
        if queries is not None:
            qv = np.load(cache.path / "query_vectors.npy", mmap_mode="r")
            sm, peaks = cache.spectra.mol.to_numpy(np.int64), cache.spectra.n_peaks.to_numpy() > 0
            for m in np.unique(sm):
                idx = np.flatnonzero(sm == m)
                v = np.asarray(qv[idx], np.float32)
                queries[int(m)] = v[_used(v, peaks[idx])]
        info = {"source": "cache", "cache": cache.describe(), "ranker_sha256": cache.record["ranker"]["sha256"], "spectra_counts": cache.record["spectra"]["counts"],
                "model": ranker_text(cache.record["ranker"])}
    else:
        from pipeline.isomer_rank import contrastive
        r = ranker if isinstance(ranker, contrastive.Ranker) else contrastive.Ranker(ranker, threads=threads, expected_sha256=setting.get("ranker_sha256"), log=log)
        spec = read_spectra(spectra_path, molecules, ranker_columns=True)
        f = pq.ParquetFile(candidates / "candidates.parquet")
        first = np.zeros(int(ki.max()) + 1 if len(ki) else 0, np.int64)
        first[ki[::-1]] = rows[::-1]  # each key's first kept row
        smiles = pa.chunked_array(f.read(columns=["smiles"]).column("smiles").chunks).combine_chunks().take(pa.array(first)).cast(pa.string())
        res = contrastive.cosines(r, mol, ki, lambda codes: smiles.take(pa.array(codes)).to_pylist(), spec, len(molecules), table,
                                  processes=processes, log=log, pooling=pooling, instrument_override=inst_ov, lse_tau=eff_lse_tau,
                                  default_adduct_weight=setting.get("unknown_adduct_weight"))
        cos = res["cosine"]
        if queries is not None:
            sm, peaks = np.asarray(spec["mol"], np.int64), np.diff(spec["off"]) > 0
            for m in np.unique(sm):
                idx = np.flatnonzero(sm == m)
                v = np.asarray(res["query_vectors"][idx], np.float32)
                queries[int(m)] = v[_used(v, peaks[idx])]
        info = {"source": "computed", "ranker": r.info(), "ranker_sha256": r.sha256, "instrument_override": inst_ov,
                "spectra_columns": spec["ranker_columns"], "spectra_counts": spec["counts"], "counts": res["counts"],
                "timing_s": {**res["timing_s"], "load": r.seconds_to_load}, "model": ranker_text(r.info())}
        if getattr(r, "_is_cuda", False):
            import torch
            if not isinstance(ranker, contrastive.Ranker):
                del r
            torch.cuda.empty_cache()
    cos, without, fill = fill_missing_cosines(cos, mol, len(molecules))
    info.update(fill)
    info["pooling"] = {"name": pooling, "rule": POOLINGS[pooling], **({"lse_tau": float(eff_lse_tau)} if eff_lse_tau is not None else {})}
    info["molecules_without_a_cosine_examples"] = [molecules[m] for m in np.flatnonzero(without)[:10]]
    info["seconds"] = round(time.time() - t0, 1)
    return cos, without, info


def ensemble_sha256(sha256s) -> str:
    """One digest of several checkpoints, in their order: what a set that extends a set naming several checkpoints records
    as the ranker's SHA-256 it was fitted on (`ranker_sha256`)."""
    import hashlib
    return hashlib.sha256("+".join(sha256s).encode()).hexdigest()


def query_sha256() -> str:
    """The checkpoint whose spectrum tower made the embedding-analogue scorer's embeddings file, and so the one whose query
    embeddings that scorer reads: the shipped `ranker` set's (sim67; embedding_analogues.md)."""
    from pipeline.isomer_rank import weights as W
    return W.COMBINER["ranker"]["ranker_sha256"]


def checkpoint_folder(ranker) -> Path:
    """Where a set that names several checkpoints (`ranker_files`) reads them: the stage's `ranker` when it is a
    directory (the Kaggle notebook's copy of the ranker dataset's checkpoints), else RANKER_DIR. The stage refuses a
    `ranker` that names a path which is not a directory before it gets here (combiner.needs), so one checkpoint's file
    is never set aside silently."""
    from pipeline.isomer_rank import RANKER_DIR
    return Path(ranker) if isinstance(ranker, (str, Path)) and Path(ranker).is_dir() else RANKER_DIR


def resolve_ranker_checkpoint(name: str, folder: Path | None = None) -> Path:
    """Resolve one checkpoint filename of a multi-checkpoint ensemble.

    When an explicit custom `folder` (distinct from shared `RANKER_DIR`) is given—such as Kaggle's `/tmp/ranker`
    staging folder or a test fixture directory—read strictly from `folder / name`. Under the default `RANKER_DIR`,
    search this checkout's own `OUT/isomer_rank/ranker/` first and then shared `RANKER_DIR` (`INPUTS/isomer_rank/ranker/`)
    so worktree-trained checkpoints resolve cleanly beside shared legacy checkpoints without copying or symlinking them.
    """
    from pipeline.isomer_rank import BUILD, RANKER_DIR
    if folder is not None and Path(folder).resolve() != RANKER_DIR.resolve():
        return Path(folder) / name
    out_dir = BUILD / "ranker"
    for cand_dir in (out_dir, RANKER_DIR):
        p = cand_dir / name
        if p.exists():
            return p
    return RANKER_DIR / name


def checkpoint_mean(setting: dict, candidates: Path, spectra_path: Path, molecules: list[str], mol: np.ndarray, rows: np.ndarray, ki: np.ndarray,
                    cosines, threads, processes, log, table, pooling, folder: Path | None = None, queries: dict | None = None,
                    per_checkpoint: dict | None = None, lse_tau: float | None = None,
                    model_cache: dict | None = None) -> tuple[np.ndarray, dict]:
    """The ranker's cosine of a set that names several checkpoints (`ranker_files`, each held to its SHA-256 in
    `ranker_sha256s`): the mean over the checkpoints of each one's cosine, each pooled over the molecule's spectra as one
    checkpoint's is (`ranker_combine`: "mean", the only rule). Read from dev caches when `cosines` names one per checkpoint
    (a list, in the set's order), else computed with each checkpoint in turn, read from `folder` (checkpoint_folder:
    the stage's `ranker` when it is a directory, else pipeline/isomer_rank/RANKER_DIR). A row
    without a cosine of one checkpoint has none (NaN); fill_missing_cosines then applies as for one checkpoint.
    `queries`, when a dict, is filled as ranker_cosine fills it, with the query embeddings of the checkpoint the
    embeddings file of the embedding-analogue scorer was made with: the shipped `ranker` set's (QUERY_CHECKPOINT)."""
    from pipeline.isomer_rank import RANKER_DIR
    folder = RANKER_DIR if folder is None else Path(folder)
    files, shas = list(setting["ranker_files"]), list(setting["ranker_sha256s"])
    combine_mode = check_ranker_combine(setting.get("ranker_combine", "mean"))
    inst_ov = setting.get("instrument_override")
    if len(files) != len(shas) or len(files) < 2:
        raise ValueError(f"a set of several checkpoints names two or more files, one SHA-256 each, combined by one of {RANKER_COMBINE_MODES}: {files}, {shas}")
    if ensemble_sha256(shas) != setting.get("ranker_sha256"):
        raise ValueError("the set's ranker_sha256 is not the digest of its checkpoints' SHA-256s (scorers.ensemble_sha256)")
    parts, infos, cal_metas = [], [], []
    if cosines is not None:
        if lse_tau is not None:
            raise ValueError("multispec_pool_mode='lse_v1' (lse_tau) cannot be used with precomputed linear cosine caches")
        if inst_ov is not None:
            raise ValueError(
                f"ranker_instrument_override={inst_ov!r} cannot be used with precomputed dev cosine caches; "
                "compute cosines live or pass override-matched scores"
            )
        from pipeline.isomer_rank.cosine_cache import Cache
        if isinstance(cosines, (str, Path)) or len(cosines) != len(files):
            raise ValueError(f"a set of {len(files)} checkpoints reads one cosine cache per checkpoint, in its order ({files})")
        for d, sha in zip(cosines, shas):
            cache = Cache(d)
            cache.check(candidates, spectra_path, sha)
            parts.append(cache.combine(table, pooling=pooling)[rows])
            infos.append({"source": "cache", "cache": cache.describe()})
            rec = getattr(cache, "record", None) or {}
            cal_metas.append(((rec.get("ranker") or {}).get("calibration")) or {})
            if queries is not None and sha == query_sha256():
                qv = np.load(cache.path / "query_vectors.npy", mmap_mode="r")
                sm, peaks = cache.spectra.mol.to_numpy(np.int64), cache.spectra.n_peaks.to_numpy() > 0
                for m in np.unique(sm):
                    idx = np.flatnonzero(sm == m)
                    v = np.asarray(qv[idx], np.float32)
                    queries[int(m)] = v[_used(v, peaks[idx])]
    else:
        from pipeline.isomer_rank import contrastive
        from pipeline.isomer_rank.stage import read_spectra
        spec = read_spectra(spectra_path, molecules, ranker_columns=True)
        f = pq.ParquetFile(candidates / "candidates.parquet")
        first = np.zeros(int(ki.max()) + 1 if len(ki) else 0, np.int64)
        first[ki[::-1]] = rows[::-1]  # each key's first kept row
        smiles = pa.chunked_array(f.read(columns=["smiles"]).column("smiles").chunks).combine_chunks().take(pa.array(first)).cast(pa.string())
        rankers = [contrastive.Ranker(resolve_ranker_checkpoint(name, folder), threads=threads, expected_sha256=sha, log=log) for name, sha in zip(files, shas)]
        res = contrastive.cosines_of_several(rankers, mol, ki, lambda codes: smiles.take(pa.array(codes)).to_pylist(), spec, len(molecules), table,
                                             processes=processes, log=log, pooling=pooling, instrument_override=inst_ov, lse_tau=lse_tau,
                                             default_adduct_weight=setting.get("unknown_adduct_weight"))  # the candidates fingerprinted once for every checkpoint
        for r, x in zip(rankers, res):
            parts.append(x["cosine"])
            if queries is not None and r.sha256 == query_sha256():
                sm, peaks = np.asarray(spec["mol"], np.int64), np.diff(spec["off"]) > 0
                for m in np.unique(sm):
                    idx = np.flatnonzero(sm == m)
                    v = np.asarray(x["query_vectors"][idx], np.float32)
                    queries[int(m)] = v[_used(v, peaks[idx])]
            r_info = r.info()
            infos.append({"source": "computed", "ranker": r_info, "counts": x["counts"], "timing_s": {**x["timing_s"], "load": r.seconds_to_load}})
            cal_metas.append(r_info.get("calibration") or {})
        had_cuda = any(getattr(rk, "_is_cuda", False) for rk in rankers)
        if model_cache is not None:
            for rk in rankers:
                if getattr(rk, "_is_cuda", False):
                    rk.model.to("cpu")
                    rk.device = "cpu"
                    rk._is_cuda = False
            model_cache["ens4_rankers"] = list(rankers)
            model_cache["ens4_files"] = list(files)
            model_cache["ens4_query_vectors"] = [np.asarray(x["query_vectors"], dtype=np.float32) for x in res]
            model_cache["ens4_spec"] = spec
        r = None
        del rankers
        if had_cuda:
            import torch
            torch.cuda.empty_cache()
    if queries is not None and query_sha256() not in shas:
        raise ValueError(f"the embedding-analogue scorer reads the query embeddings of the shipped ranker set's checkpoint ({query_sha256()[:12]}...), "
                         f"which this set's checkpoints {files} do not hold")
    if per_checkpoint is not None:
        ordered = [np.asarray(part, np.float64) for part in parts]
        per_checkpoint["__ordered__"] = ordered
        for fname, part in zip(files, ordered):
            per_checkpoint[fname] = part
    if combine_mode == "calibrated_mean":
        # Align each checkpoint's cosine spread using stored validation calibration std (prevents 1.69x skew!)
        explicit_scales = setting.get("ranker_scales")
        if explicit_scales is not None:
            if len(explicit_scales) != len(parts):
                raise ValueError(f"ranker_scales length ({len(explicit_scales)}) must match ranker_files ({len(parts)})")
            scales = [float(s) for s in explicit_scales]
            if any((not np.isfinite(s)) or s <= 0.0 for s in scales):
                raise ValueError(f"ranker_scales must all be finite and strictly positive, got {scales}")
        else:
            stds: list[float | None] = []
            for cal in cal_metas:
                raw_st = cal.get("within_mol_std")
                if raw_st is None:
                    raw_st = cal.get("cosine_std")
                if raw_st is None:
                    stds.append(None)
                else:
                    st_f = float(raw_st)
                    stds.append(st_f if (np.isfinite(st_f) and st_f > 1e-6) else None)
            present = [s for s in stds if s is not None]
            if not present:
                raise ValueError(
                    "ranker_combine='calibrated_mean' requires stored validation calibration metadata on checkpoints "
                    "or explicit positive 'ranker_scales'"
                )
            if len(present) < len(stds):
                missing_files = [fn for fn, s in zip(files, stds) if s is None]
                raise ValueError(
                    f"ranker_combine='calibrated_mean' cannot mix calibrated and uncalibrated checkpoints ({missing_files} "
                    "lack valid within_mol_std/cosine_std); pass explicit positive 'ranker_scales' for mixed legacy+v3 ensembles"
                )
            ref_std = float(np.median(present))
            scales = [ref_std / float(s) for s in stds]
        cal_parts = [np.asarray(p, np.float64) * sc for p, sc in zip(parts, scales)]
        cos = np.mean(np.stack(cal_parts), axis=0)
        combine_desc = f"variance-calibrated mean over checkpoints (scales={[round(s, 4) for s in scales]})"
    else:
        cos = combine_checkpoint_cosines(parts, mol, mode=combine_mode)
        combine_desc = (
            "the mean over the checkpoints of each one's pooled cosine"
            if combine_mode == "mean"
            else "within-molecule z-score mean over the checkpoints, rescaled per molecule to preserve exact base mean and std (0% shrinkage)"
        )
    names = ", ".join(files)
    return cos, {"source": infos[0]["source"], "checkpoints": [{"file": n, "sha256": h, **i} for n, h, i in zip(files, shas, infos)],
                 "combine": combine_desc, "ranker_combine": combine_mode, "instrument_override": inst_ov,
                 "ranker_sha256": setting["ranker_sha256"],
                 "model": f"the {combine_mode} of the contrastive rankers {names} (pipeline/isomer_rank/model.py)"
                          if combine_mode != "mean"
                          else f"the mean of the contrastive rankers {names} (pipeline/isomer_rank/model.py)"}


def _used(vectors: np.ndarray, has_peaks: np.ndarray) -> np.ndarray:
    from pipeline.isomer_rank.embedding_term import used_rows
    return used_rows(vectors, has_peaks)


def ranker_text(ranker: dict) -> str:
    """The contrastive ranker a run's cosines came from, in words for the record: its run name and file (from the loaded
    checkpoint, or from the record of the cosine cache read in its place)."""
    name = ranker.get("run") or "of SHA-256 " + str(ranker.get("sha256"))[:12] + "..."
    where = f", {Path(ranker['path']).name}" if ranker.get("path") else ""
    return f"the contrastive ranker {name}{where} (pipeline/isomer_rank/model.py)"


def fill_missing_cosines(cos: np.ndarray, mol: np.ndarray, n_molecules: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """A row without a cosine (a SMILES RDKit cannot parse) takes its molecule's lowest; a molecule none of whose rows
    has one (none of its spectra has a finite embedding) keeps NaN and is marked, to be scored by
    combiner.no_cosine_rule. Returns the cosines, the marked molecules (bool per molecule) and the counts."""
    cos = np.asarray(cos, np.float64)
    mol = np.asarray(mol, np.int64)
    missing = np.isnan(cos)
    has = np.bincount(mol[~missing], minlength=n_molecules) > 0
    without = ~has & (np.bincount(mol, minlength=n_molecules) > 0)
    if missing.any():
        low = np.full(n_molecules, np.inf)
        np.minimum.at(low, mol[~missing], cos[~missing])
        cos = np.where(missing & has[mol], low[mol], cos)
    return cos, without, {"rows_without_cosine": int((missing & has[mol]).sum()), "molecules_without_a_cosine": int(without.sum()),
                          "rows_of_molecules_without_a_cosine": int(without[mol].sum())}


# ------------------------------------------------------------------------------------------------------- GLACIER

def glacier_cosine(cfg: dict, candidates: Path, spectra_path: Path, molecules: list[str], mol: np.ndarray, rows: np.ndarray, short: np.ndarray,
                   simulations, glacier, processes: int, log, cache=None, batch_size: int | None = None,
                   model_cache: dict | None = None) -> tuple[np.ndarray, dict]:
    """GLACIER's cosine of each shortlisted row (`short`, sorted) whose molecule has a comparable spectrum (NaN for every
    other row), at the setting `cfg` names (the set ranker-glacier: its checkpoint's SHA-256; simulated.py's adduct, energy
    and instrument), and the record. The simulations are read from `cache` and then the stores `simulations`; the rest
    are simulated and, with a `cache`, appended to it."""
    from pipeline.isomer_rank import simulated
    from pipeline.isomer_rank.fusion import get_active_mass_vnp_cache
    from pipeline.isomer_rank.stage import column_of, smiles_of
    t0 = time.time()
    if model_cache is None:
        model_cache = get_active_mass_vnp_cache()
    spectra, spectra_counts = simulated.query_spectra(spectra_path, molecules)
    has = np.zeros(len(molecules), bool)
    has[list(spectra)] = True
    sel = short[has[mol[short]]]
    sm = smiles_of(candidates / "candidates.parquet", rows[sel])
    need = sorted(set(sm))
    t1 = time.time()
    adduct, energy, instrument = cfg["adduct"], float(cfg["energy_ev"]), cfg["instrument"]
    stores = [Path(d) for d in (simulations or ())]
    read = ([Path(cache)] if cache is not None else []) + [d for d in stores if cache is None or d.resolve() != Path(cache).resolve()]
    held = simulated.store_lookup(read, set(need), glacier_sha256=cfg["glacier_sha256"], log=log,
                                  adduct=adduct, energy=energy, instrument=instrument)
    t2 = time.time()
    missing = [x for x in need if x not in held]
    if missing and glacier is None:
        from pipeline.glacier import CHECKPOINT as glacier
    if missing and not Path(glacier).exists():
        raise RuntimeError(f"GLACIER's term needs {len(missing):,} structures that no store holds simulated, and GLACIER's checkpoint {glacier} is not "
                           "there (pipeline/glacier/bulk.py install). Install it, pass stores that hold them (--simulations), or run the set that needs "
                           "no spectrum model: --weights formula-only")
    workers = max(1, int(processes) // simulated.THREADS)
    sim_mode = "on CUDA GPU" if (missing and simulated._resolve_device("auto").startswith("cuda")) else f"on {workers} x {simulated.THREADS} threads"
    log(f"  GLACIER: {len(sel):,} candidates of {int(has.sum()):,} molecules with a comparable spectrum, {len(need):,} structures: "
        f"{len(held):,} from the stores, {len(missing):,} to simulate {sim_mode}")
    keys, write_cache = None, simulated.usable_cache(cache, log) if missing else None
    if write_cache is not None:
        miss = set(missing)
        kk = column_of(candidates / "candidates.parquet", rows[sel], "key")
        keys = {x: k for x, k in zip(sm, kk) if x in miss}
    bs_kw = {} if batch_size is None else {"batch_size": int(batch_size)}
    mc_kw = {} if model_cache is None else {"model_cache": model_cache}
    made, sim_counts = simulated.simulate_missing(missing, glacier, cfg["glacier_sha256"], processes=workers, threads=simulated.THREADS, log=log,
                                                  cache=write_cache, keys=keys, of=len(need),
                                                  adduct=adduct, energy=energy, instrument=instrument, **bs_kw, **mc_kw)  # the limit on raised simulations: a share of every structure read
    t3 = time.time()
    sims = {**held, **made}
    cos = simulated.cosines(mol[sel], sm, spectra, sims, processes=max(1, int(processes)))
    out = np.full(len(mol), np.nan)
    out[sel] = cos
    info = {"adduct": cfg["adduct"], "energy_ev": cfg["energy_ev"], "instrument": cfg["instrument"], "glacier_sha256": cfg["glacier_sha256"], "rule": simulated.RULE,
            "spectra": spectra_counts, "molecules_with_the_term": int(len(np.unique(mol[sel]))),
            "candidates_with_the_term": int(len(sel)), "structures": len(need), "from_the_stores": len(held),
            "stores": [str(d) for d in stores], "cache": None if cache is None else str(cache), "glacier": None if not missing else str(glacier),
            "simulation": sim_counts,
            "empty_simulations": int(sum(len(sims[x][0]) == 0 for x in need)),
            "cosine_quantiles": quantiles(cos) if len(cos) else None,
            "timing_s": {"select": round(t1 - t0, 1), "stores": round(t2 - t1, 1), "simulate": round(t3 - t2, 1), "cosines": round(time.time() - t3, 1)},
            "seconds": round(time.time() - t0, 1)}
    log(f"  GLACIER: {len(sel):,} candidates scored ({info['seconds']} s: simulating {info['timing_s']['simulate']} s, cosines {info['timing_s']['cosines']} s)")
    return out, info


def _adduct_tag(adduct: str) -> str:
    """Filesystem-safe subdirectory name for a GLACIER adduct store."""
    return {
        "[M+H]+": "MH_pos",
        "[M+NH4]+": "MNH4_pos",
        "[M-H2O+H]+": "M_H2O_pos",
        "[M-2H2O+H]+": "M_2H2O_pos",
        "[M+H-2H2O]+": "M_2H2O_pos",
        "[M+Na]+": "MNa_pos",
        "[M+K]+": "MK_pos",
        "[M-H]-": "MH_neg",
        "[M+CH2O2-H]-": "MFormate_neg",
        "[M+CHO2]-": "MFormate_neg",
        "[M+Cl]-": "MCl_neg",
        "[M-H2O-H]-": "M_H2O_neg",
    }.get(adduct, "".join(ch if ch.isalnum() else "_" for ch in adduct).strip("_"))


def glacier_routed(
    cfg: dict,
    candidates: Path,
    spectra_path: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray,
    simulations,
    glacier,
    processes: int,
    log,
    cache=None,
    pos_checkpoint=None,
    pos_simulations=None,
    pos_instrument: str = "timsTOF",
    pos_cache=None,
    pos_mode: str = "mh",
    neg_checkpoint=None,
    neg_simulations=None,
    neg_instrument: str = "timsTOF",
    neg_cache=None,
    neg_mode: str = "mh35",
    neg_null_energy: str | None = "35ev",
    energy_match: bool = False,
    null_energy: str = "35ev",
    merge_mode: str = "bpi",
    metric: str = "cosine",
    metric_scope: str = "all",
    entropy_weight: float = 0.5,
    rich_out: dict | None = None,
    pos_preserve_adduct_ions: bool | None = None,
    neg_preserve_adduct_ions: bool | None = None,
    pos_adducts: tuple[str, ...] | set[str] | None = None,
    batch_size: int | None = None,
    ion_loss_mode: str = "legacy",
    model_cache: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Opt-in polarity-routed, energy-matched, and/or spectral-entropy GLACIER scorer.

    Routes positive-family (`H`) spectra to `pos_checkpoint` (or base `glacier` if `pos_checkpoint` is None) at
    matched grid collision energies (`energy_match=True`, grid `{20, 35, 40, 60, 80}` eV) or fixed `35 eV` (with
    optional native positive adduct routing via `pos_mode='adduct_energy'`, automatically admitting `[M+Na]+`/`[M+K]+`
    and preserving intact `[M+H]+`/`[F+NH4]+` ions when `pos_checkpoint` declares `pos_adduct_channels=True`), and
    routes negative-family (`N`) spectra either to the base checkpoint shifted by `-2 H+` (legacy, when `neg_checkpoint`
    and `neg_simulations` are None) or natively with zero shift to `neg_checkpoint` / `neg_simulations` (`neg_mode` in
    `('mh35', 'adduct_energy')`, honoring `neg_null_energy` and automatically preserving intact `[M-H]-` and `[F+Cl]-`
    fragments when `neg_checkpoint` declares `adduct_ion_channels=True`).
    """
    from pipeline.formula_rank.stage import sha256 as _sha256
    from pipeline.glacier import timstof as _timstof
    from pipeline.isomer_rank import simulated
    from pipeline.isomer_rank.fusion import get_active_mass_vnp_cache
    from pipeline.isomer_rank.stage import column_of, smiles_of

    t0 = time.time()
    if model_cache is None:
        model_cache = get_active_mass_vnp_cache()
    bs_kw = {} if batch_size is None else {"batch_size": int(batch_size)}
    mc_kw = {} if model_cache is None else {"model_cache": model_cache}
    use_native_neg = (neg_checkpoint is not None or neg_simulations is not None or neg_cache is not None)
    use_pos_adducts = (pos_mode == "adduct_energy")
    pos_caps = _timstof.checkpoint_capabilities(pos_checkpoint) if (use_pos_adducts and pos_checkpoint is not None) else None
    neg_caps = _timstof.checkpoint_capabilities(neg_checkpoint) if (use_native_neg and neg_checkpoint is not None) else None

    if pos_adducts is not None:
        eff_pos_adducts = tuple(str(a) for a in pos_adducts)
    elif pos_caps is not None and pos_caps["supported_adducts"]:
        eff_pos_adducts = tuple(pos_caps["supported_adducts"])
    elif pos_caps is not None and pos_caps["pos_adduct_channels"]:
        eff_pos_adducts = _timstof.POS_V3_SUPPORTED_ADDUCTS
    else:
        eff_pos_adducts = None

    eff_pos_preserve = (
        bool(pos_preserve_adduct_ions)
        if pos_preserve_adduct_ions is not None
        else bool(pos_caps is not None and pos_caps["pos_adduct_channels"])
    )
    # Only disable legacy ION_LOSS stripping on negative checkpoints that explicitly declare `adduct_ion_channels=True`
    # (GLACIER v3 native negative). All legacy checkpoints (`s2_neg.pt`, `s3_neg_v2.pt`, `glacier_msg.ckpt`) have
    # `adduct_ion_channels=False` and stay 100% unchanged on legacy ION_LOSS cuts unless explicitly overridden.
    eff_neg_preserve = (
        bool(neg_preserve_adduct_ions)
        if neg_preserve_adduct_ions is not None
        else bool(neg_caps is not None and neg_caps["adduct_ion_channels"])
    )

    spectra, spectra_counts = simulated.query_spectra_routed(
        spectra_path, molecules, null_policy=null_energy, merge_mode=merge_mode, energy_match=energy_match,
        neg_mode=neg_mode if use_native_neg else None, neg_instrument=neg_instrument,
        pos_mode=pos_mode,
        neg_null_policy=("35ev" if neg_null_energy is None else neg_null_energy) if (use_native_neg and neg_mode == "adduct_energy") else None,
        pos_adducts=eff_pos_adducts,
        neg_preserve_adduct_ions=eff_neg_preserve,
        pos_preserve_adduct_ions=eff_pos_preserve,
        ion_loss_mode=ion_loss_mode,
    )
    has = np.zeros(len(molecules), bool)
    has[list(spectra)] = True
    sel = short[has[mol[short]]]
    sm = smiles_of(candidates / "candidates.parquet", rows[sel])
    sel_mol = mol[sel]

    # Collect exact SMILES needed for negative-family spectra and per-energy (or per-adduct+energy) positive-family spectra
    neg_need_set: set[str] = set()
    neg_need_by_key: dict[tuple[str, float, str], set[str]] = {}
    pos_need_by_e: dict[float, set[str]] = {}
    pos_need_by_key: dict[tuple[str, float], set[str]] = {}
    for m_code, s_val in zip(sel_mol.tolist(), sm.tolist()):
        for entry in spectra[m_code]:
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

    adduct = cfg["adduct"]
    base_energy = float(cfg["energy_ev"])
    base_inst = cfg["instrument"]
    base_sha = cfg["glacier_sha256"]
    base_stores = [Path(d) for d in (simulations or ())]
    base_read = ([Path(cache)] if cache is not None else []) + [d for d in base_stores if cache is None or d.resolve() != Path(cache).resolve()]

    # Helper to resolve/simulate a set of SMILES for (ckpt, sha, stores, write_cache, adduct, energy, instrument)
    workers = max(1, int(processes) // simulated.THREADS)
    all_keys: dict[str, str] | None = None

    def _get_keys(miss_set: set[str]) -> dict[str, str]:
        nonlocal all_keys
        if all_keys is None:
            kk = column_of(candidates / "candidates.parquet", rows[sel], "key")
            all_keys = {x: k for x, k in zip(sm, kk)}
        return {x: all_keys[x] for x in miss_set if x in all_keys}

    def _resolve_sims(want_set: set[str], read_dirs: list[Path], write_dir, ckpt_path, expected_sha: str | None,
                      ev: float, inst: str, of: int | None = None, sim_adduct: str = adduct,
                      allow_default_ckpt: bool = True) -> tuple[dict, dict, Path | None]:
        if not want_set:
            return {}, {"structures": 0, "from_stores": 0, "simulated": 0}, None
        held = simulated.store_lookup(read_dirs, want_set, glacier_sha256=expected_sha, log=log,
                                      adduct=sim_adduct, energy=ev, instrument=inst)
        missing = sorted(want_set - set(held))
        made, sim_counts, used_ckpt = {}, {"simulated_here": 0}, None
        if missing:
            if ckpt_path is None:
                if not allow_default_ckpt:
                    raise RuntimeError(
                        f"GLACIER native negative term needs {len(missing):,} structures for ({sim_adduct}, {ev:g} eV, {inst}) "
                        "missing from stores, and --glacier-neg checkpoint was not provided"
                    )
                from pipeline.glacier import CHECKPOINT as ckpt_path
            used_ckpt = Path(ckpt_path)
            if not used_ckpt.exists():
                raise RuntimeError(f"GLACIER routed term needs {len(missing):,} structures at {sim_adduct} {ev} eV ({inst}) missing from stores, "
                                   f"and checkpoint {used_ckpt} does not exist")
            wc = simulated.usable_cache(write_dir, log) if write_dir is not None else None
            keys_map = _get_keys(set(missing)) if wc is not None else None
            made, sim_counts = simulated.simulate_missing(
                missing, used_ckpt, expected_sha, processes=workers, threads=simulated.THREADS,
                log=log, cache=wc, keys=keys_map, of=len(want_set) if of is None else int(of),
                adduct=sim_adduct, energy=ev, instrument=inst, **bs_kw,
            )
        return ({**held, **made},
                {"structures": len(want_set), "from_stores": len(held), "simulated": len(missing), "sim_counts": sim_counts},
                used_ckpt)

    t1 = time.time()
    use_neg_ckpt = Path(neg_checkpoint).resolve() if neg_checkpoint is not None else None
    neg_sha: str | None = _sha256(use_neg_ckpt) if use_neg_ckpt is not None else (None if use_native_neg else base_sha)
    if use_native_neg:
        neg_store_dirs = (
            simulated.default_neg_stores()
            if (neg_simulations is None and use_neg_ckpt is not None)
            else [Path(d) for d in (neg_simulations or ())]
        )
    else:
        neg_store_dirs = base_stores
    neg_sims: dict = {}
    neg_sims_by_key: dict[tuple[str, float, str], dict] | None = None
    neg_info: dict = {}
    base_ckpt_used: Path | None = None

    if use_native_neg:
        neg_sims_by_key = {}
        neg_info_by_key: dict[str, dict] = {}
        neg_held: dict[tuple[str, float, str], dict] = {}
        neg_missing: dict[tuple[str, float, str], list[str]] = {}
        neg_cache_dirs: dict[tuple[str, float, str], Path | None] = {}
        neg_want_n: dict[tuple[str, float, str], int] = {}
        for (neg_ad, ev, neg_inst_val), want_set in sorted(neg_need_by_key.items()):
            atag = _adduct_tag(neg_ad)
            etag = f"e{int(round(ev))}"
            key_cache = (Path(neg_cache) / atag / neg_inst_val / etag) if neg_cache is not None else None
            key_read = ([key_cache] if key_cache is not None else []) + neg_store_dirs
            expanded_neg: list[Path] = []
            for d in key_read:
                for sub in (
                    d / atag / neg_inst_val / etag,
                    d / neg_inst_val / atag / etag,
                    d / atag / etag,
                    d / neg_inst_val / etag,
                    d / etag,
                    d / neg_inst_val,
                    d,
                ):
                    if sub.is_dir():
                        expanded_neg.append(sub)
            expanded_neg = list(dict.fromkeys(expanded_neg))
            held = simulated.store_lookup(
                expanded_neg, want_set, glacier_sha256=neg_sha, log=log,
                adduct=neg_ad, energy=ev, instrument=neg_inst_val,
                require_sha256=(use_neg_ckpt is not None),
            )
            k = (neg_ad, ev, neg_inst_val)
            neg_held[k] = held
            neg_missing[k] = sorted(want_set - set(held))
            neg_cache_dirs[k] = key_cache
            neg_want_n[k] = len(want_set)

        neg_miss_keys = [k for k, m in neg_missing.items() if m]
        neg_made_by_key: dict[tuple[str, float, str], dict] = {k: {} for k in neg_held}
        neg_sim_counts_by_key: dict[tuple[str, float, str], dict] = {k: {"simulated_here": 0} for k in neg_held}
        if neg_miss_keys:
            if use_neg_ckpt is None:
                k0 = neg_miss_keys[0]
                raise RuntimeError(
                    f"GLACIER native negative term needs {len(neg_missing[k0]):,} structures for ({k0[0]}, {k0[1]:g} eV, {k0[2]}) "
                    "missing from stores, and --glacier-neg checkpoint was not provided"
                )
            if not use_neg_ckpt.exists():
                k0 = neg_miss_keys[0]
                raise RuntimeError(
                    f"GLACIER routed term needs {len(neg_missing[k0]):,} structures at {k0[0]} {k0[1]} eV ({k0[2]}) missing from stores, "
                    f"and checkpoint {use_neg_ckpt} does not exist"
                )
            if len(neg_miss_keys) == 1:
                k0 = neg_miss_keys[0]
                wc = simulated.usable_cache(neg_cache_dirs[k0], log) if neg_cache_dirs[k0] is not None else None
                keys_map = _get_keys(set(neg_missing[k0])) if wc is not None else None
                made_k, sim_c = simulated.simulate_missing(
                    neg_missing[k0], use_neg_ckpt, neg_sha, processes=workers, threads=simulated.THREADS,
                    log=log, cache=wc, keys=keys_map, of=neg_want_n[k0],
                    adduct=k0[0], energy=k0[1], instrument=k0[2], **bs_kw,
                )
                neg_made_by_key[k0] = made_k
                neg_sim_counts_by_key[k0] = sim_c
            else:
                wc_map = {
                    k: (simulated.usable_cache(neg_cache_dirs[k], log) if neg_cache_dirs[k] is not None else None)
                    for k in neg_miss_keys
                }
                all_miss = set().union(*(neg_missing[k] for k in neg_miss_keys))
                keys_map = _get_keys(all_miss) if any(wc_map.values()) else None
                made_multi, multi_counts = simulated.simulate_missing_multi(
                    {k: neg_missing[k] for k in neg_miss_keys},
                    use_neg_ckpt, neg_sha, processes=workers, threads=simulated.THREADS,
                    log=log, caches=wc_map, keys=keys_map,
                    of_by_setting={k: neg_want_n[k] for k in neg_miss_keys}, **bs_kw, **mc_kw,
                )
                for k in neg_miss_keys:
                    neg_made_by_key[k] = made_multi[k]
                    k_label = f"{k[0]}|{k[2]}|{k[1]:g}"
                    neg_sim_counts_by_key[k] = {
                        **multi_counts["by_setting"].get(k_label, {"simulated_here": len(neg_missing[k])}),
                        "multi_grouped": True,
                        "multi_unique_smiles": multi_counts["unique_smiles"],
                        "multi_seconds": multi_counts["seconds"],
                    }

        for k in sorted(neg_held):
            neg_ad, ev, neg_inst_val = k
            neg_sims_by_key[k] = {**neg_held[k], **neg_made_by_key[k]}
            neg_info_by_key[f"{neg_ad}|{neg_inst_val}|{ev:g}"] = {
                "structures": neg_want_n[k],
                "from_stores": len(neg_held[k]),
                "simulated": len(neg_missing[k]),
                "sim_counts": neg_sim_counts_by_key[k],
            }
        neg_info = neg_info_by_key
    else:
        neg_sims, neg_info, neg_ckpt_used = _resolve_sims(neg_need_set, base_read, cache, glacier, base_sha, base_energy, base_inst)
        base_ckpt_used = neg_ckpt_used

    use_pos_ckpt = Path(pos_checkpoint).resolve() if pos_checkpoint is not None else None
    if use_pos_ckpt is not None:
        pos_sha = _sha256(use_pos_ckpt)
        pos_inst = str(pos_instrument)
        pos_store_dirs = simulated.default_pos_stores() if pos_simulations is None else [Path(d) for d in pos_simulations]
        pos_ckpt_arg = use_pos_ckpt
    else:
        pos_sha = base_sha
        pos_inst = base_inst
        pos_store_dirs = [Path(d) for d in pos_simulations] if pos_simulations is not None else base_stores
        pos_ckpt_arg = glacier

    pos_sims_by_energy: dict[float, dict] = {}
    pos_sims_by_key: dict[tuple[str, float], dict] | None = {} if use_pos_adducts else None
    pos_info_by_energy: dict[str, dict] = {}
    if use_pos_adducts:
        pos_held_k: dict[tuple[str, float], dict] = {}
        pos_missing_k: dict[tuple[str, float], list[str]] = {}
        pos_cache_dirs_k: dict[tuple[str, float], Path | None] = {}
        pos_want_n_k: dict[tuple[str, float], int] = {}
        for (pos_ad, ev), want_set in sorted(pos_need_by_key.items()):
            atag = _adduct_tag(pos_ad)
            etag = f"e{int(round(ev))}"
            key_cache = (Path(pos_cache) / atag / pos_inst / etag) if pos_cache is not None else None
            key_read = ([key_cache] if key_cache is not None else []) + pos_store_dirs
            expanded_pos: list[Path] = []
            for d in key_read:
                for sub in (
                    d / atag / pos_inst / etag,
                    d / pos_inst / atag / etag,
                    d / atag / etag,
                    d / pos_inst / etag,
                    d / etag,
                    d / pos_inst,
                    d,
                ):
                    if sub.is_dir():
                        expanded_pos.append(sub)
            expanded_pos = list(dict.fromkeys(expanded_pos))
            held = simulated.store_lookup(
                expanded_pos, want_set, glacier_sha256=pos_sha, log=log,
                adduct=pos_ad, energy=ev, instrument=pos_inst,
                require_sha256=(use_pos_ckpt is not None),
            )
            k = (pos_ad, ev)
            pos_held_k[k] = held
            pos_missing_k[k] = sorted(want_set - set(held))
            pos_cache_dirs_k[k] = key_cache
            pos_want_n_k[k] = len(want_set)
        pos_miss_keys = [k for k, m in pos_missing_k.items() if m]
        pos_made_k: dict[tuple[str, float], dict] = {k: {} for k in pos_held_k}
        pos_sim_counts_k: dict[tuple[str, float], dict] = {k: {"simulated_here": 0} for k in pos_held_k}
        if pos_miss_keys:
            ckpt_pos = pos_ckpt_arg
            if ckpt_pos is None:
                from pipeline.glacier import CHECKPOINT as ckpt_pos
            used_pos_ckpt = Path(ckpt_pos)
            if not used_pos_ckpt.exists():
                k0 = pos_miss_keys[0]
                raise RuntimeError(
                    f"GLACIER routed term needs {len(pos_missing_k[k0]):,} structures at {k0[0]} {k0[1]} eV ({pos_inst}) missing from stores, "
                    f"and checkpoint {used_pos_ckpt} does not exist"
                )
            if use_pos_ckpt is None and base_ckpt_used is None:
                base_ckpt_used = used_pos_ckpt
            if len(pos_miss_keys) == 1:
                k0 = pos_miss_keys[0]
                wc = simulated.usable_cache(pos_cache_dirs_k[k0], log) if pos_cache_dirs_k[k0] is not None else None
                keys_map = _get_keys(set(pos_missing_k[k0])) if wc is not None else None
                made_e, sim_c = simulated.simulate_missing(
                    pos_missing_k[k0], used_pos_ckpt, pos_sha, processes=workers, threads=simulated.THREADS,
                    log=log, cache=wc, keys=keys_map, of=pos_want_n_k[k0],
                    adduct=k0[0], energy=k0[1], instrument=pos_inst, **bs_kw,
                )
                pos_made_k[k0] = made_e
                pos_sim_counts_k[k0] = sim_c
            else:
                wc_map = {
                    (k[0], k[1], pos_inst): (simulated.usable_cache(pos_cache_dirs_k[k], log) if pos_cache_dirs_k[k] is not None else None)
                    for k in pos_miss_keys
                }
                all_miss = set().union(*(pos_missing_k[k] for k in pos_miss_keys))
                keys_map = _get_keys(all_miss) if any(wc_map.values()) else None
                made_multi, multi_counts = simulated.simulate_missing_multi(
                    {(k[0], k[1], pos_inst): pos_missing_k[k] for k in pos_miss_keys},
                    used_pos_ckpt, pos_sha, processes=workers, threads=simulated.THREADS,
                    log=log, caches=wc_map, keys=keys_map,
                    of_by_setting={(k[0], k[1], pos_inst): pos_want_n_k[k] for k in pos_miss_keys}, **bs_kw, **mc_kw,
                )
                for k in pos_miss_keys:
                    st = (k[0], k[1], pos_inst)
                    pos_made_k[k] = made_multi[st]
                    k_label = f"{k[0]}|{pos_inst}|{k[1]:g}"
                    pos_sim_counts_k[k] = {
                        **multi_counts["by_setting"].get(k_label, {"simulated_here": len(pos_missing_k[k])}),
                        "multi_grouped": True,
                        "multi_unique_smiles": multi_counts["unique_smiles"],
                        "multi_seconds": multi_counts["seconds"],
                    }
        assert pos_sims_by_key is not None
        for k in sorted(pos_held_k):
            pos_sims_by_key[k] = {**pos_held_k[k], **pos_made_k[k]}
            if k[0] == "[M+H]+":
                pos_sims_by_energy[k[1]] = pos_sims_by_key[k]
            pos_info_by_energy[f"{k[0]}|{pos_inst}|{k[1]:g}"] = {
                "structures": pos_want_n_k[k],
                "from_stores": len(pos_held_k[k]),
                "simulated": len(pos_missing_k[k]),
                "sim_counts": pos_sim_counts_k[k],
            }
    else:
        pos_held: dict[float, dict] = {}
        pos_missing: dict[float, list[str]] = {}
        pos_cache_dirs: dict[float, Path | None] = {}
        pos_want_n: dict[float, int] = {}
        for ev, want_set in sorted(pos_need_by_e.items()):
            # Reuse neg_sims when positive route uses the exact same checkpoint, stores, cache, energy, and instrument
            if (use_pos_ckpt is None and pos_simulations is None and pos_cache is None
                    and ev == base_energy and pos_inst == base_inst):
                if use_native_neg:
                    sims_e, info_e, ext_ckpt_used = _resolve_sims(
                        want_set, base_read, cache, glacier, base_sha, base_energy, base_inst, of=len(want_set),
                    )
                    if ext_ckpt_used is not None and base_ckpt_used is None:
                        base_ckpt_used = ext_ckpt_used
                    pos_sims_by_energy[ev] = sims_e
                    pos_info_by_energy[str(ev)] = info_e
                else:
                    extra = want_set - set(neg_sims)
                    ext_info: dict = {"structures": 0, "from_stores": 0, "simulated": 0}
                    if extra:
                        ext_sims, ext_info, ext_ckpt_used = _resolve_sims(
                            extra, base_read, cache, glacier, base_sha, base_energy, base_inst,
                            of=len(want_set | set(neg_sims)),
                        )
                        neg_sims.update(ext_sims)
                        if ext_ckpt_used is not None and base_ckpt_used is None:
                            base_ckpt_used = ext_ckpt_used
                    pos_sims_by_energy[ev] = neg_sims
                    pos_info_by_energy[str(ev)] = {
                        "structures": len(want_set),
                        "reused_base": True,
                        "reused_from_neg": len(want_set) - len(extra),
                        "extra": ext_info,
                    }
                continue
            ev_cache = (Path(pos_cache) / pos_inst / f"e{int(round(ev))}") if pos_cache is not None else None
            ev_read = ([ev_cache] if ev_cache is not None else []) + pos_store_dirs
            # Also look in `<store>/e<int>` subdirectories automatically if present
            expanded_read: list[Path] = []
            etag = f"e{int(round(ev))}"
            for d in ev_read:
                if (d / etag).is_dir():
                    expanded_read.append(d / etag)
                if (d / pos_inst / etag).is_dir():
                    expanded_read.append(d / pos_inst / etag)
                if (d / pos_inst).is_dir():
                    expanded_read.append(d / pos_inst)
                expanded_read.append(d)
            expanded_read = list(dict.fromkeys(expanded_read))
            held = simulated.store_lookup(
                expanded_read, want_set, glacier_sha256=pos_sha, log=log,
                adduct=adduct, energy=ev, instrument=pos_inst,
                require_sha256=(use_pos_ckpt is not None),
            )
            pos_held[ev] = held
            pos_missing[ev] = sorted(want_set - set(held))
            pos_cache_dirs[ev] = ev_cache
            pos_want_n[ev] = len(want_set)

        pos_miss_evs = [ev for ev, m in pos_missing.items() if m]
        pos_made_by_ev: dict[float, dict] = {ev: {} for ev in pos_held}
        pos_sim_counts_by_ev: dict[float, dict] = {ev: {"simulated_here": 0} for ev in pos_held}
        if pos_miss_evs:
            ckpt_pos = pos_ckpt_arg
            if ckpt_pos is None:
                from pipeline.glacier import CHECKPOINT as ckpt_pos
            used_pos_ckpt = Path(ckpt_pos)
            if not used_pos_ckpt.exists():
                ev0 = pos_miss_evs[0]
                raise RuntimeError(
                    f"GLACIER routed term needs {len(pos_missing[ev0]):,} structures at {adduct} {ev0} eV ({pos_inst}) missing from stores, "
                    f"and checkpoint {used_pos_ckpt} does not exist"
                )
            if use_pos_ckpt is None and base_ckpt_used is None:
                base_ckpt_used = used_pos_ckpt
            if len(pos_miss_evs) == 1:
                ev0 = pos_miss_evs[0]
                wc = simulated.usable_cache(pos_cache_dirs[ev0], log) if pos_cache_dirs[ev0] is not None else None
                keys_map = _get_keys(set(pos_missing[ev0])) if wc is not None else None
                made_e, sim_c = simulated.simulate_missing(
                    pos_missing[ev0], used_pos_ckpt, pos_sha, processes=workers, threads=simulated.THREADS,
                    log=log, cache=wc, keys=keys_map, of=pos_want_n[ev0],
                    adduct=adduct, energy=ev0, instrument=pos_inst, **bs_kw,
                )
                pos_made_by_ev[ev0] = made_e
                pos_sim_counts_by_ev[ev0] = sim_c
            else:
                wc_map = {
                    (adduct, ev, pos_inst): (simulated.usable_cache(pos_cache_dirs[ev], log) if pos_cache_dirs[ev] is not None else None)
                    for ev in pos_miss_evs
                }
                all_miss = set().union(*(pos_missing[ev] for ev in pos_miss_evs))
                keys_map = _get_keys(all_miss) if any(wc_map.values()) else None
                made_multi, multi_counts = simulated.simulate_missing_multi(
                    {(adduct, ev, pos_inst): pos_missing[ev] for ev in pos_miss_evs},
                    used_pos_ckpt, pos_sha, processes=workers, threads=simulated.THREADS,
                    log=log, caches=wc_map, keys=keys_map,
                    of_by_setting={(adduct, ev, pos_inst): pos_want_n[ev] for ev in pos_miss_evs}, **bs_kw, **mc_kw,
                )
                for ev in pos_miss_evs:
                    st = (adduct, ev, pos_inst)
                    pos_made_by_ev[ev] = made_multi[st]
                    k_label = f"{adduct}|{pos_inst}|{ev:g}"
                    pos_sim_counts_by_ev[ev] = {
                        **multi_counts["by_setting"].get(k_label, {"simulated_here": len(pos_missing[ev])}),
                        "multi_grouped": True,
                        "multi_unique_smiles": multi_counts["unique_smiles"],
                        "multi_seconds": multi_counts["seconds"],
                    }

        for ev in sorted(pos_held):
            pos_sims_by_energy[ev] = {**pos_held[ev], **pos_made_by_ev[ev]}
            pos_info_by_energy[str(ev)] = {
                "structures": pos_want_n[ev],
                "from_stores": len(pos_held[ev]),
                "simulated": len(pos_missing[ev]),
                "sim_counts": pos_sim_counts_by_ev[ev],
            }

    t2 = time.time()
    cos = simulated.routed_cosines(
        sel_mol, sm, spectra, pos_sims_by_energy, neg_sims,
        processes=max(1, int(processes)), metric=metric, metric_scope=metric_scope,
        entropy_weight=entropy_weight, neg_sims_by_key=neg_sims_by_key,
        pos_sims_by_key=pos_sims_by_key,
    )
    if rich_out is not None:
        from pipeline.isomer_rank import setrank as SR
        rich_sel = SR.routed_rich_metrics(
            sel_mol, sm, spectra, pos_sims_by_energy, neg_sims,
            processes=max(1, int(processes)), neg_sims_by_key=neg_sims_by_key,
            entropy_weight=entropy_weight, pos_sims_by_key=pos_sims_by_key,
        )
        rich_out["sel"] = sel
        rich_out["rich_sel"] = rich_sel
        rich_out["query_ctx"] = SR.extract_query_context_per_molecule(spectra, len(molecules))
    out = np.full(len(mol), np.nan)
    out[sel] = cos
    pos_desc = f"{use_pos_ckpt.name} ({pos_inst})" if use_pos_ckpt is not None else f"base GLACIER ({pos_inst})"
    energy_desc = (f"energy-matched on {simulated.ENERGY_GRID} eV (null={null_energy}, merge={merge_mode})"
                   if energy_match else f"fixed {base_energy:g} eV")
    eff_neg_null_val = "35ev" if neg_null_energy is None else str(neg_null_energy)
    if use_native_neg:
        neg_src = use_neg_ckpt.name if use_neg_ckpt is not None else "native negative stores"
        eff_neg_null_lbl = null_energy if eff_neg_null_val in ("inherit", "match") else eff_neg_null_val
        neg_mode_desc = (f"native [M-H]- at 35 eV ({neg_instrument}), zero shift" if neg_mode == "mh35"
                         else f"native adduct+energy matched on {simulated.ENERGY_GRID} eV ({neg_instrument}, null={eff_neg_null_lbl}, merge={merge_mode}), zero shift")
        neg_desc = f"{neg_src} ({neg_mode_desc})"
    else:
        neg_desc = f"base GLACIER at {base_energy:g} eV ({base_inst}) shifted by -2 protons"
    metric_desc = (f"hybrid ({1.0 - float(entropy_weight):.2f} cosine + {float(entropy_weight):.2f} weighted entropy)"
                   if metric == "hybrid" else ("weighted spectral entropy" if metric == "entropy" else "matched-peak cosine"))
    routed_rule = (
        f"c * the mean over the molecule's comparable query spectra of polarity-routed GLACIER {metric_desc} "
        f"(scope={metric_scope}): positive family against {pos_desc} {energy_desc}; "
        f"negative family against {neg_desc}"
    )
    info = {
        "routed": True,
        "adduct": adduct,
        "energy_ev": base_energy,
        "instrument": base_inst,
        "glacier_sha256": base_sha,
        "pos_checkpoint": None if use_pos_ckpt is None else str(use_pos_ckpt),
        "pos_glacier_sha256": pos_sha,
        "pos_instrument": pos_inst,
        "pos_mode": str(pos_mode),
        "pos_adducts": list(eff_pos_adducts) if eff_pos_adducts is not None else None,
        "pos_preserve_adduct_ions": bool(eff_pos_preserve),
        "neg_native": bool(use_native_neg),
        "neg_checkpoint": None if use_neg_ckpt is None else str(use_neg_ckpt),
        "neg_glacier_sha256": neg_sha,
        "neg_instrument": str(neg_instrument) if use_native_neg else base_inst,
        "neg_mode": str(neg_mode) if use_native_neg else "legacy_shift",
        "neg_null_energy": eff_neg_null_val,
        "neg_preserve_adduct_ions": bool(eff_neg_preserve),
        "energy_match": bool(energy_match),
        "null_energy": null_energy,
        "ion_loss_mode": ion_loss_mode,
        "batch_size": batch_size,
        "merge_mode": merge_mode,
        "metric": metric,
        "metric_scope": metric_scope,
        "entropy_weight": float(entropy_weight),
        "rule": routed_rule,
        "spectra": spectra_counts,
        "molecules_with_the_term": int(len(np.unique(sel_mol))),
        "candidates_with_the_term": int(len(sel)),
        "neg_simulations": neg_info,
        "pos_simulations_by_energy": pos_info_by_energy,
        "stores": [str(d) for d in base_stores],
        "pos_stores": [str(d) for d in pos_store_dirs],
        "neg_stores": [str(d) for d in neg_store_dirs],
        "cache": None if cache is None else str(cache),
        "pos_cache": None if pos_cache is None else str(pos_cache),
        "neg_cache": None if neg_cache is None else str(neg_cache),
        "glacier": None if base_ckpt_used is None else str(base_ckpt_used),
        "cosine_quantiles": quantiles(cos) if len(cos) else None,
        "timing_s": {"select": round(t1 - t0, 1), "stores_and_sim": round(t2 - t1, 1), "cosines": round(time.time() - t2, 1)},
        "seconds": round(time.time() - t0, 1),
    }
    log(f"  GLACIER (routed, metric={metric}, energy_match={energy_match}, neg_native={use_native_neg}): {len(sel):,} candidates scored ({info['seconds']} s)")
    return out, info


# --------------------------------------------------------------------------------------- the fragments and losses

def query_spectra(spectra_path, molecules: list[str]) -> tuple[dict, dict, dict]:
    """The molecules' query spectra as the fragment and analogue scorers read them (stage.read_spectra with the
    precursors): the flat arrays and each molecule's spectrum positions."""
    from pipeline.isomer_rank.stage import read_spectra
    fspec = read_spectra(spectra_path, molecules, ranker_columns=True)
    of_mol: dict = {}
    for i, m in enumerate(fspec["mol"]):
        of_mol.setdefault(int(m), []).append(i)
    return fspec, of_mol, fspec["counts"]


def fragments(candidates: Path, rows: np.ndarray, mol: np.ndarray, short: np.ndarray, centre: np.ndarray, formula_key: np.ndarray, fspec: dict,
              of_mol: dict, scope: int, eps: float, processes: int | None, log, water: int = 0, rules_v2: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """frag and loss of every row (zero outside the shortlist `short`), centred with `centre` (one weight per
    shortlisted row), and the record (fragment_term.terms)."""
    from pipeline.isomer_rank import fragment_term
    from pipeline.isomer_rank.stage import smiles_of
    f_off = fspec["off"]

    def spectra_of(m):
        return [(fspec["mz"][f_off[i]:f_off[i + 1]], fspec["it"][f_off[i]:f_off[i + 1]], fspec["precursor"][i], fspec["adduct"][i]) for i in of_mol.get(m, [])]

    return fragment_term.terms(mol, short, centre, formula_key, lambda r: smiles_of(candidates / "candidates.parquet", rows[r]), spectra_of,
                               n_scope=scope, eps=eps, processes=cpus(processes), log=log, water=water, rules_v2=rules_v2)


# ---------------------------------------------------------------------------------------------------- the analogues

def analogues(candidates: Path, rows: np.ndarray, mol: np.ndarray, short: np.ndarray, centre: np.ndarray, formula_key: np.ndarray, keys: np.ndarray,
              molecules: list[str], fspec: dict, of_mol: dict, reference, analogue_hide, structures, scope: int, eps: float, processes: int | None,
              log, form: dict | None = None) -> tuple[np.ndarray, dict]:
    """ana of every row (zero outside the shortlist `short`), centred with `centre`, and the record
    (analogue_term.terms): the analogue search over the reference file `reference` (a directory or an open Reference)
    without the spectra `analogue_hide` names, and the library molecules' fingerprints `structures`."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term
    from pipeline.isomer_rank.reference import Reference
    from pipeline.isomer_rank.stage import smiles_of
    a_ref = reference if isinstance(reference, Reference) else Reference(reference)
    index = A.AnalogueIndex(a_ref, log=log)
    a_hidden, a_hide_info = (A.read_hide(analogue_hide, a_ref, molecules=set(molecules)) if analogue_hide is not None else (None, None))
    st = A.Structures(structures) if structures is not None else A.Structures()
    f_off = fspec["off"]

    def query_of(m):
        idx = of_mol.get(m, [])
        return A.query_spectra({"ms2_mzs": [fspec["mz"][f_off[i]:f_off[i + 1]] for i in idx], "ms2_normalized_intensities": [fspec["it"][f_off[i]:f_off[i + 1]] for i in idx],
                                "precursor_mz": [fspec["precursor"][i] for i in idx], "adduct": [fspec["adduct"][i] for i in idx]})

    ana, info = analogue_term.terms(mol, short, centre, formula_key, keys, lambda r: smiles_of(candidates / "candidates.parquet", rows[r]), query_of, molecules,
                                    index, st, a_hidden, n_scope=scope, eps=eps, processes=cpus(processes), log=log, form=form)
    info.update({"reference": str(a_ref.path), "hide": a_hide_info, "structures": str(structures if structures is not None else A.STRUCTURES_FILE)})
    return ana, info


# ------------------------------------------------------------------------------------------- the embedding analogues

def embedding_analogues(candidates: Path, rows: np.ndarray, mol: np.ndarray, short: np.ndarray, centre: np.ndarray, formula_key: np.ndarray, keys: np.ndarray,
                        molecules: list[str], queries: dict, library, analogue_hide, structures, constants: dict, log) -> tuple[np.ndarray, dict]:
    """emb of every row (zero outside the shortlist `short`), centred with `centre`, and the record
    (embedding_term.terms): the search of the embeddings file `library` (a directory or an open embedding_term.Library)
    with the query vectors the ranker's cosine read (`queries`), without the reference spectra `analogue_hide` names
    (the analogue term's hide file, by observation key), and the library molecules' fingerprints `structures`."""
    import pyarrow.parquet as pq_
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import embedding_term as ET
    from pipeline.isomer_rank.stage import smiles_of
    lib = library if isinstance(library, ET.Library) else ET.Library(library if library is not None else ET.LIBRARY_DIR)
    hidden, hide_info = None, None
    if analogue_hide is not None:
        h = pq_.read_table(analogue_hide, columns=["molecule_id", "observation_key"]).to_pandas()
        h = h[h.molecule_id.isin(set(molecules))]
        hidden = {m: [str(x).encode() for x in g.observation_key] for m, g in h.groupby("molecule_id")}
        hide_info = {"path": str(analogue_hide), "molecules": len(hidden), "observation_keys": int(len(h))}
    st = A.Structures(structures) if structures is not None else A.Structures()
    emb, info = ET.terms(mol, short, centre, formula_key, keys, lambda r: smiles_of(candidates / "candidates.parquet", rows[r]), queries, molecules, lib, st,
                         hidden, k=int(constants["embedding_k"]), tau=float(constants["embedding_tau"]), eps=float(constants["embedding_eps"]), log=log)
    info.update({"hide": hide_info, "structures": str(structures if structures is not None else A.STRUCTURES_FILE)})
    return emb, info


def batch(candidates: Path, rows: np.ndarray, mol: np.ndarray, perm: np.ndarray, n_mol: int, formula_key: np.ndarray, keys: np.ndarray, fspec: dict,
          of_mol: dict, eps: float, processes: int | None, log) -> tuple[np.ndarray, dict]:
    """batch of every row (zero outside each molecule's first batch_term.SCOPE rows of the first pass's order `perm`)
    and the record (batch_term.terms): the run's molecules are the batch."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import batch_term
    from pipeline.isomer_rank.stage import smiles_of
    f_off = fspec["off"]

    def query_of(m):
        idx = of_mol.get(m, [])
        return A.query_spectra({"ms2_mzs": [fspec["mz"][f_off[i]:f_off[i + 1]] for i in idx], "ms2_normalized_intensities": [fspec["it"][f_off[i]:f_off[i + 1]] for i in idx],
                                "precursor_mz": [fspec["precursor"][i] for i in idx], "adduct": [fspec["adduct"][i] for i in idx]})

    return batch_term.terms(perm, mol, n_mol, keys, formula_key, lambda r: smiles_of(candidates / "candidates.parquet", rows[r]),
                            [query_of(m) for m in range(n_mol)], eps=eps, processes=cpus(processes), log=log)
