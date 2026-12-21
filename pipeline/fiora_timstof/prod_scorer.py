"""Production forward-physics slot integration for FIORA-timsTOF v2.

Blends `FIORA-timsTOF v2` (`entropy`, `hybrid`, or `cosine` similarity over up to
`fiora_v2_max_spectra` query spectra per molecule) directly into `scores["glacier"]`
before `ICEBERG` backfill and `combiner_v2`:
  - When `GLACIER v2` has >= 2 finite shortlist scores (`sd_g > 1e-12`) and `FIORA v2` has
    >= 2 finite shortlist scores (`sd_f > 1e-12`): forms the per-molecule z-score blend
    `(1 - alpha) * z(GLACIER) + alpha * z(FIORA)` and rescales to the exact original
    `(mean_g, sd_g)` of `GLACIER v2` (`stdR == 1.0`, `0%` prior shrinkage).
  - When `GLACIER v2` is absent on a molecule (`< 2` finite scores, e.g. `[M+Na]+`/`[M+K]+`
    adducts) and `fill_na_k=True`: fills `scores["glacier"]` directly with `FIORA v2`.
  - When `fiora_v2_weight <= 0.0` or `fiora_v2_checkpoint is None`: strict no-op (zero work,
    bit-exact OFF parity).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pyarrow.parquet as pq
import torch

from pipeline.fiora_timstof.chemistry import strip_stereo
from pipeline.fiora_timstof.model import FioraTimsTOFConfig, FioraTimsTOFModel, load_checkpoint
from pipeline.fiora_timstof.scoring import featurize_smiles_map, score_candidate_queries

VALID_METRICS = ("entropy", "hybrid", "cosine")
ENSEMBLE_FORMAT = "fiora_timstof_ensemble_v1"
VALID_ENSEMBLE_COMBINE = ("raw_mean",)


@dataclass
class FioraEnsembleHandle:
    """In-memory handle for a `fiora_timstof_ensemble_v1` multi-checkpoint forward simulator."""

    models: list[FioraTimsTOFModel]
    weights: list[float]
    combine: str
    member_names: list[str]
    max_frags: int

    def to(self, device: str | torch.device) -> FioraEnsembleHandle:
        for m in self.models:
            m.to(device)
        return self

    def eval(self) -> FioraEnsembleHandle:
        for m in self.models:
            m.eval()
        return self


def peek_ckpt_max_frags(ckpt_path: str | Path) -> int:
    """Inspect `max_frags` for either a single FIORA checkpoint or a `fiora_timstof_ensemble_v1` bundle."""
    raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and raw.get("format") == ENSEMBLE_FORMAT:
        members = raw.get("members") or ()
        if members:
            return max(int((m.get("config") or {}).get("max_frags", 256)) for m in members)
        return int(raw.get("max_frags", 256))
    return int((raw.get("config") or {}).get("max_frags", 256))


def load_fiora_bundle(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[FioraTimsTOFModel | FioraEnsembleHandle, dict[str, Any]]:
    """Load either a single FIORA v2 checkpoint or a `fiora_timstof_ensemble_v1` bundle (`weights_only=True`).

    Single checkpoints return the exact `FioraTimsTOFModel` (bit-identical to `load_checkpoint`).
    Ensemble bundles return a `FioraEnsembleHandle` with validated non-negative normalized weights.
    """
    p = Path(ckpt_path)
    raw = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and raw.get("format") == ENSEMBLE_FORMAT:
        combine = str(raw.get("combine", "raw_mean"))
        if combine not in VALID_ENSEMBLE_COMBINE:
            raise ValueError(f"Unsupported FIORA ensemble combine mode {combine!r}; expected {VALID_ENSEMBLE_COMBINE}")
        members = raw.get("members")
        if not isinstance(members, list) or len(members) < 1:
            raise ValueError(f"FIORA ensemble bundle {p} has no members")
        raw_w = raw.get("weights")
        if raw_w is None:
            weights = [1.0 / len(members)] * len(members)
        else:
            weights = [float(x) for x in raw_w]
        if len(weights) != len(members):
            raise ValueError(f"FIORA ensemble weights length {len(weights)} != members length {len(members)}")
        if any((not np.isfinite(x)) or (x < 0.0) for x in weights) or sum(weights) <= 0.0:
            raise ValueError(f"FIORA ensemble weights must be finite, >= 0, with positive sum; got {weights}")
        w_sum = sum(weights)
        norm_w = [x / w_sum for x in weights]

        models: list[FioraTimsTOFModel] = []
        names: list[str] = []
        max_frags = 0
        for idx, m in enumerate(members):
            cfg = FioraTimsTOFConfig(**m["config"])
            model = FioraTimsTOFModel(cfg)
            sd = m["ema_state_dict"] if (use_ema and "ema_state_dict" in m) else m["state_dict"]
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
            models.append(model)
            names.append(str(m.get("name", f"member_{idx}")))
            max_frags = max(max_frags, int(cfg.max_frags))

        handle = FioraEnsembleHandle(
            models=models,
            weights=norm_w,
            combine=combine,
            member_names=names,
            max_frags=max_frags,
        )
        return handle, dict(raw.get("meta") or {})

    # Single checkpoint path: exact parity with `load_checkpoint`
    cfg = FioraTimsTOFConfig(**raw["config"])
    model = FioraTimsTOFModel(cfg)
    sd = raw["ema_state_dict"] if (use_ema and "ema_state_dict" in raw) else raw["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, dict(raw.get("meta") or {})


def score_fiora_bundle_queries(
    model_or_handle: FioraTimsTOFModel | FioraEnsembleHandle,
    candidate_smiles: list[str],
    candidate_mol_ids: list[str],
    query_spectra_by_mol: dict[str, list[dict[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 256,
    n_proc: int = 4,
    graph_cache: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Score candidates against query spectra for either a single model or a `FioraEnsembleHandle`.

    Single models delegate directly to `score_candidate_queries` (bit-exact unchanged).
    Ensembles pre-featurize unique SMILES once into a shared graph cache and compute the exact
    NaN-safe physical weighted mean across members for `hybrid`, `cosine`, and `entropy`.
    """
    if not isinstance(model_or_handle, FioraEnsembleHandle):
        return score_candidate_queries(
            model_or_handle,
            candidate_smiles,
            candidate_mol_ids,
            query_spectra_by_mol,
            device=device,
            batch_size=batch_size,
            n_proc=n_proc,
            graph_cache=graph_cache,
        )

    n_rows = len(candidate_smiles)
    if n_rows == 0:
        return {
            "hybrid": np.zeros(0, dtype=np.float64),
            "cosine": np.zeros(0, dtype=np.float64),
            "entropy": np.zeros(0, dtype=np.float64),
            "n_scored_spectra": np.zeros(0, dtype=np.int32),
        }

    gmap: dict[str, Any] = {} if graph_cache is None else graph_cache
    need = sorted({c for c in (strip_stereo(s) for s in candidate_smiles) if c is not None and c not in gmap})
    if need:
        gmap.update(featurize_smiles_map(need, n_proc=max(1, int(n_proc)), max_frags=model_or_handle.max_frags))

    acc = {k: np.zeros(n_rows, dtype=np.float64) for k in ("hybrid", "cosine", "entropy")}
    wsum = {k: np.zeros(n_rows, dtype=np.float64) for k in ("hybrid", "cosine", "entropy")}
    out_cnt = np.zeros(n_rows, dtype=np.int32)

    for m, w in zip(model_or_handle.models, model_or_handle.weights):
        if w <= 0.0:
            continue
        res_i = score_candidate_queries(
            m,
            candidate_smiles,
            candidate_mol_ids,
            query_spectra_by_mol,
            device=device,
            batch_size=batch_size,
            n_proc=1,
            graph_cache=gmap,
        )
        cnt_i = np.asarray(res_i["n_scored_spectra"], dtype=np.int32)
        out_cnt = np.maximum(out_cnt, cnt_i)
        for k in ("hybrid", "cosine", "entropy"):
            val_i = np.asarray(res_i[k], dtype=np.float64)
            ok = (cnt_i > 0) & np.isfinite(val_i)
            if ok.any():
                acc[k][ok] += w * val_i[ok]
                wsum[k][ok] += w

    out: dict[str, np.ndarray] = {"n_scored_spectra": out_cnt}
    for k in ("hybrid", "cosine", "entropy"):
        arr = np.zeros(n_rows, dtype=np.float64)
        has = wsum[k] > 0.0
        if has.any():
            arr[has] = acc[k][has] / wsum[k][has]
        out[k] = arr
    return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    if fin.sum() < 2:
        return np.zeros(len(arr), dtype=np.float64)
    mu = float(np.mean(arr[fin]))
    sd = float(np.std(arr[fin]))
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros(len(arr), dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    out[fin] = (arr[fin] - mu) / sd
    return out


def load_query_spectra_by_mol(
    spectra_path: Path,
    molecules: list[str] | set[str],
    *,
    max_spectra: int = 16,
) -> dict[str, list[dict[str, Any]]]:
    """Load cleaned `spectra/v1` rows grouped by `molecule_id`, capped at `max_spectra` per molecule."""
    pf = pq.ParquetFile(spectra_path)
    avail = set(pf.schema_arrow.names)
    want = [
        c
        for c in (
            "molecule_id",
            "spectrum_id",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "adduct",
            "ionization_mode",
            "instrument_type",
            "precursor_mz",
            "collision_energy_ev",
            "collision_energy_orig",
        )
        if c in avail
    ]
    tbl = pf.read(columns=want)
    cols = {c: tbl.column(c).to_pylist() for c in want}
    mol_set = set(str(m) for m in molecules)
    n = len(cols.get("molecule_id", ()))
    out: dict[str, list[dict[str, Any]]] = {}
    cap = max(1, int(max_spectra))
    for i in range(n):
        mid = str(cols["molecule_id"][i])
        if mid not in mol_set:
            continue
        lst = out.setdefault(mid, [])
        if len(lst) >= cap:
            continue
        ce_ev = cols["collision_energy_ev"][i] if "collision_energy_ev" in cols else None
        if ce_ev is None and "collision_energy_orig" in cols:
            ce_ev = cols["collision_energy_orig"][i]
        lst.append({
            "mz": cols["ms2_mzs"][i] if "ms2_mzs" in cols else None,
            "inten": cols["ms2_normalized_intensities"][i] if "ms2_normalized_intensities" in cols else None,
            "adduct": cols["adduct"][i] if "adduct" in cols else None,
            "ionization_mode": cols["ionization_mode"][i] if "ionization_mode" in cols else None,
            "instrument_type": cols["instrument_type"][i] if "instrument_type" in cols else None,
            "precursor_mz": cols["precursor_mz"][i] if "precursor_mz" in cols else 0.0,
            "ce_ev": ce_ev,
        })
    return out


def blend_fiora_into_glacier_slot(
    glacier_scores: np.ndarray,
    fiora_scores: np.ndarray,
    mol_arr: np.ndarray,
    short_idx: np.ndarray,
    n_mol: int,
    alpha: float,
    *,
    fill_na_k: bool = True,
) -> tuple[np.ndarray, dict[str, int]]:
    """Variance-preserving per-molecule blend `(1 - alpha) * z(GLACIER) + alpha * z(FIORA)` into `glacier_scores`.

    Preserves exact `(mean, std)` of `GLACIER v2` whenever `GLACIER v2` is finite (`stdR == 1.0`,
    `0%` prior shrinkage). Optionally backfills GLACIER-absent molecules (`< 2` finite GLACIER scores,
    e.g. `[M+Na]+`/`[M+K]+`) directly with finite `FIORA v2` scores.
    """
    out = np.asarray(glacier_scores, dtype=np.float64).copy()
    stats = {"n_blended": 0, "n_backfilled": 0, "n_skipped": 0}
    alpha = float(alpha)
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"fiora_v2_weight must be in [0, 1], got {alpha}")
    if alpha <= 0.0 or len(short_idx) == 0:
        return out, stats

    fi = np.asarray(fiora_scores, dtype=np.float64)
    sl_mol = np.asarray(mol_arr, dtype=np.int64)[short_idx]
    order = np.argsort(sl_mol, kind="mergesort")
    m_sorted = sl_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = short_idx[order[a:b]]
        gv = out[rows]
        fv = fi[rows]
        g_fin = np.isfinite(gv)
        f_fin = np.isfinite(fv)
        if f_fin.sum() < 2 or float(np.nanstd(fv)) <= 1e-12:
            stats["n_skipped"] += 1
            continue
        if g_fin.sum() >= 2:
            sd_g = float(np.nanstd(gv))
            if sd_g <= 1e-12:
                stats["n_skipped"] += 1
                continue
            mu_g = float(np.nanmean(gv))
            g_fill = np.where(g_fin, gv, float(np.nanmin(gv[g_fin])))
            f_fill = np.where(f_fin, fv, float(np.nanmin(fv[f_fin])))
            zg = _zscore_1d(g_fill)
            zf = _zscore_1d(f_fill)
            comb = (1.0 - alpha) * zg + alpha * zf
            sd_c = float(np.std(comb))
            if sd_c > 1e-12:
                out[rows] = mu_g + (comb - float(np.mean(comb))) * (sd_g / sd_c)
                stats["n_blended"] += 1
            else:
                stats["n_skipped"] += 1
        elif fill_na_k:
            out[rows] = np.where(f_fin, fv, np.nan)
            stats["n_backfilled"] += 1
        else:
            stats["n_skipped"] += 1
    return out, stats


def _score_shortlist_rows(
    ckpt_path: Path,
    short_smiles: list[str],
    short_mol_ids: list[str],
    query_by_mol: dict[str, list[dict[str, Any]]],
    *,
    metric: str = "entropy",
    batch_size: int = 256,
    n_proc: int = 4,
    model_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run FIORA-timsTOF v2 inference over shortlist rows (auto-sharding across multiple CUDA GPUs)."""
    n_rows = len(short_smiles)
    if n_rows == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32), {"device": "none", "n_gpus": 0}

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    uniq_mols = sorted(set(short_mol_ids))

    if n_gpus >= 2 and len(uniq_mols) >= 2:
        # Pre-featurize unique stereo-free SMILES once in the main thread (no fork-in-thread, zero duplicate work)
        max_frags = peek_ckpt_max_frags(ckpt_path)
        need = sorted({c for c in (strip_stereo(s) for s in short_smiles) if c is not None})
        shared_gmap = featurize_smiles_map(need, n_proc=max(1, int(n_proc)), max_frags=max_frags) if need else {}

        # Deterministic molecule-level sharding across GPUs (keeps each molecule intact on one GPU)
        shards = [set(uniq_mols[g::n_gpus]) for g in range(n_gpus)]
        out_val = np.zeros(n_rows, dtype=np.float64)
        out_cnt = np.zeros(n_rows, dtype=np.int32)
        member_meta: dict[str, Any] = {"n_members": 1, "ensemble_format": None}

        def _worker(g_idx: int) -> tuple[list[int], dict[str, np.ndarray]]:
            mset = shards[g_idx]
            idxs = [i for i, m in enumerate(short_mol_ids) if m in mset]
            if not idxs:
                return idxs, {metric: np.zeros(0, dtype=np.float64), "n_scored_spectra": np.zeros(0, dtype=np.int32)}
            dev = torch.device(f"cuda:{g_idx}")
            handle, _ = load_fiora_bundle(ckpt_path, device=dev)
            if g_idx == 0 and isinstance(handle, FioraEnsembleHandle):
                member_meta["n_members"] = len(handle.models)
                member_meta["ensemble_format"] = ENSEMBLE_FORMAT
            sub_q = {m: query_by_mol[m] for m in mset if m in query_by_mol}
            res = score_fiora_bundle_queries(
                handle,
                [short_smiles[i] for i in idxs],
                [short_mol_ids[i] for i in idxs],
                sub_q,
                device=dev,
                batch_size=batch_size,
                n_proc=1,
                graph_cache=shared_gmap,
            )
            if g_idx == 0 and model_cache is not None:
                model_cache["fiora_v2_model"] = handle.to("cpu")
            else:
                del handle
            return idxs, res

        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            for idxs, res in pool.map(_worker, range(n_gpus)):
                if idxs:
                    ii = np.asarray(idxs, dtype=np.int64)
                    out_val[ii] = res[metric]
                    out_cnt[ii] = res["n_scored_spectra"]
        torch.cuda.empty_cache()
        return out_val, out_cnt, {"device": f"cuda:0..{n_gpus - 1}", "n_gpus": n_gpus, **member_meta}

    dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    handle, _ = load_fiora_bundle(ckpt_path, device=dev)
    is_ens = isinstance(handle, FioraEnsembleHandle)
    res = score_fiora_bundle_queries(
        handle,
        short_smiles,
        short_mol_ids,
        query_by_mol,
        device=dev,
        batch_size=batch_size,
        n_proc=max(1, int(n_proc)),
    )
    if model_cache is not None:
        model_cache["fiora_v2_model"] = handle.to("cpu") if n_gpus >= 1 else handle
        if n_gpus >= 1:
            torch.cuda.empty_cache()
    return res[metric], res["n_scored_spectra"], {
        "device": str(dev),
        "n_gpus": n_gpus,
        "n_members": len(handle.models) if is_ens else 1,
        "ensemble_format": ENSEMBLE_FORMAT if is_ens else None,
    }


def score_shortlist_for_glacier_slot(
    *,
    candidates: Path,
    spectra: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray,
    smiles_loader: Callable[[Path, np.ndarray], np.ndarray],
    checkpoint: str | Path,
    weight: float,
    metric: str = "entropy",
    max_spectra: int = 16,
    fill_na_k: bool = True,
    batch_size: int = 256,
    processes: int | None = None,
    model_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score shortlist rows with FIORA-timsTOF v2 and return `full_fiora` + metadata ready for forward-slot blending."""
    t0 = time.time()
    metric = str(metric)
    if metric not in VALID_METRICS:
        raise ValueError(f"fiora_v2_metric must be one of {VALID_METRICS}, got {metric!r}")
    weight = float(weight)
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"fiora_v2_checkpoint not found: {ckpt_path}")

    n_cand = len(mol)
    short = np.asarray(short, dtype=np.int64)
    full_fiora = np.full(n_cand, np.nan, dtype=np.float64)
    if len(short) == 0:
        return {
            "full_fiora": full_fiora,
            "weight": weight,
            "fill_na_k": bool(fill_na_k),
            "info": {
                "active": True,
                "checkpoint": str(ckpt_path),
                "checkpoint_sha256": _file_sha256(ckpt_path),
                "weight": weight,
                "metric": metric,
                "max_spectra": int(max_spectra),
                "fill_na_k": bool(fill_na_k),
                "n_shortlist_rows": 0,
                "n_scored_rows": 0,
                "device": "none",
                "n_gpus": 0,
                "seconds": round(time.time() - t0, 2),
            },
        }

    cand_pq = candidates / "candidates.parquet" if Path(candidates).is_dir() else Path(candidates)
    row_idx = np.asarray(rows, dtype=np.int64)[short]
    sort_ord = np.argsort(row_idx, kind="mergesort")
    sorted_smis = smiles_loader(cand_pq, row_idx[sort_ord])
    short_smis = np.empty(len(short), dtype=object)
    short_smis[sort_ord] = sorted_smis
    short_smiles_list = [str(s) if s is not None else "" for s in short_smis.tolist()]
    short_mol_ids = [str(molecules[int(mol[s])]) for s in short]

    query_by_mol = load_query_spectra_by_mol(Path(spectra), molecules, max_spectra=int(max_spectra))
    if model_cache is not None:
        model_cache["fiora_v2_query_by_mol"] = query_by_mol
    n_proc = min(4, max(1, int(processes or 4)))
    val_short, cnt_short, dev_info = _score_shortlist_rows(
        ckpt_path,
        short_smiles_list,
        short_mol_ids,
        query_by_mol,
        metric=metric,
        batch_size=int(batch_size),
        n_proc=n_proc,
        model_cache=model_cache,
    )
    scored_mask = cnt_short > 0
    full_fiora[short[scored_mask]] = val_short[scored_mask]
    secs = round(time.time() - t0, 2)
    return {
        "full_fiora": full_fiora,
        "weight": weight,
        "fill_na_k": bool(fill_na_k),
        "info": {
            "active": True,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": _file_sha256(ckpt_path),
            "weight": weight,
            "metric": metric,
            "max_spectra": int(max_spectra),
            "fill_na_k": bool(fill_na_k),
            "n_shortlist_rows": int(len(short)),
            "n_scored_rows": int(scored_mask.sum()),
            **dev_info,
            "seconds": secs,
        },
    }


def apply_fiora_v2_forward_slot(
    *,
    candidates: Path,
    spectra: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray,
    glacier_scores: np.ndarray,
    smiles_loader: Callable[[Path, np.ndarray], np.ndarray],
    checkpoint: str | Path,
    weight: float,
    metric: str = "entropy",
    max_spectra: int = 16,
    fill_na_k: bool = True,
    batch_size: int = 256,
    processes: int | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score shortlist candidates with FIORA-timsTOF v2 and blend into `glacier_scores` (`stdR == 1.0`)."""
    weight = float(weight)
    if weight <= 0.0:
        return np.asarray(glacier_scores, dtype=np.float64).copy(), {"active": False, "weight": 0.0}

    scored = score_shortlist_for_glacier_slot(
        candidates=candidates,
        spectra=spectra,
        molecules=molecules,
        mol=mol,
        rows=rows,
        short=short,
        smiles_loader=smiles_loader,
        checkpoint=checkpoint,
        weight=weight,
        metric=metric,
        max_spectra=max_spectra,
        fill_na_k=fill_na_k,
        batch_size=batch_size,
        processes=processes,
    )
    blended, blend_stats = blend_fiora_into_glacier_slot(
        glacier_scores,
        scored["full_fiora"],
        mol,
        np.asarray(short, dtype=np.int64),
        len(molecules),
        weight,
        fill_na_k=bool(fill_na_k),
    )
    info = {**scored["info"], **blend_stats}
    if log is not None:
        log(
            f"  fiora_v2: alpha={weight:.3f} metric={metric} max_spec={max_spectra} "
            f"blended={blend_stats['n_blended']} backfilled={blend_stats['n_backfilled']} "
            f"dev={info['device']} ({info['seconds']:.1f}s)"
        )
    return blended, info
