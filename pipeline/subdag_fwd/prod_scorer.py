"""Opt-in production inference scorer for Wave 35A `SubDAG-512` (Hierarchical 3-Cut Fragmentation-DAG Forward Simulator).

Features:
  - Loads single `subdag_v5` checkpoints (e.g., `subdag_v5_s2b_fulldata_best.pt`) OR
    `subdag_v5_ensemble_v1` `50/50` bundles (`subdag_v5_s1_s2_ens50.pt`, `combine == "raw_mean"`)
    strictly via `weights_only=True`.
  - Uses `null_ce_policy="merge204060"` and `max_spectra=16` by default, resolving `metric` cleanly
    from caller override -> checkpoint/bundle metadata (`default_metric`) -> `"hybrid"` fallback.
  - Shares `1x` stereo-free pure-RDKit CPU graph featurization across BOTH ensemble members AND
    multi-GPU (`cuda:0..N-1`) molecule shards.
  - Hardware-checked BF16 guard (`torch.cuda.get_device_capability(dev)[0] >= 8 and
    torch.cuda.is_bf16_supported()`): runs rock-solid native FP32 on Kaggle Turing Tesla T4 (`sm_75`)
    and CPU, and verified BF16 (`r >= 0.9999`) on Ampere/Ada GPUs (L4/A100).
  - Supports blind query-scan routing `"all"` (default, covering `[M+H]+`, `[M-H]-`, `[M+Na]+`,
    `[M+K]+`, `[M+FA-H]-`, `[M+Cl]-`, etc.) or `"non_nak"`.
  - Provides variance-locked per-molecule score blending (`stdR == 1.0`, `0%` prior shrinkage,
    `weight >= 0`), and strict bit-exact no-op when `checkpoint is None` or `weight <= 0.0`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch

from pipeline.fiora_g3.chemistry import ADDUCT_TO_ID, adduct_id, strip_stereo
from pipeline.subdag_fwd.featurizer import MAX_FRAGS
from pipeline.subdag_fwd.infer import (
    DEFAULT_METRIC,
    DEFAULT_NULL_CE_POLICY,
    ENSEMBLE_FORMAT,
    SINGLE_FORMAT,
    VALID_COMBINE_MODES,
    VALID_METRICS,
    VALID_NULL_CE_POLICIES,
    featurize_smiles_map,
    load_subdag_bundle,
    score_subdag_bundle_queries,
)
from pipeline.subdag_fwd.model import is_bf16_amp_supported

DEFAULT_MAX_SPECTRA: int = 16
DEFAULT_BATCH_SIZE: int = 96
VALID_ROUTINGS: tuple[str, ...] = ("all", "non_nak")
NON_NAK_EXCLUDED_ADDUCTS: tuple[str, ...] = ("[M+Na]+", "[M+K]+")
NON_NAK_EXCLUDED_ADDUCT_IDS: frozenset[int] = frozenset(
    {ADDUCT_TO_ID["[M+Na]+"], ADDUCT_TO_ID["[M+K]+"]}
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        return np.zeros(len(arr), dtype=np.float64)
    mu = float(np.mean(arr[fin]))
    sd = float(np.std(arr[fin]))
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros(len(arr), dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    out[fin] = (arr[fin] - mu) / sd
    return out


def _peek_ckpt_meta(ckpt_path: Path) -> dict[str, Any]:
    """Inspect graph limits, bundle format, weights, and `default_metric` strictly via `weights_only=True`."""
    p = Path(ckpt_path)
    raw = torch.load(p, map_location="cpu", weights_only=True)
    raw_dm = None
    if isinstance(raw, dict):
        raw_dm = raw.get("default_metric")
        if raw_dm is None and isinstance(raw.get("meta"), dict):
            raw_dm = raw["meta"].get("default_metric")
    if raw_dm is None:
        default_metric = DEFAULT_METRIC
        default_metric_explicit = False
    else:
        default_metric = str(raw_dm)
        if default_metric not in VALID_METRICS:
            raise ValueError(f"Unsupported default_metric={default_metric!r} in {p}; expected one of {VALID_METRICS}")
        default_metric_explicit = True

    if isinstance(raw, dict) and raw.get("format") == ENSEMBLE_FORMAT:
        members = raw.get("members") or ()
        if len(members) < 2:
            raise ValueError(f"Ensemble bundle {p} must have >= 2 members")
        weights = [float(x) for x in raw.get("weights", [1.0 / len(members)] * len(members))]
        w_sum = sum(weights)
        if (
            len(weights) != len(members)
            or any((not math.isfinite(x)) or x < 0.0 for x in weights)
            or (not math.isfinite(w_sum))
            or w_sum <= 0.0
        ):
            raise ValueError(f"Invalid weights in ensemble bundle {p}: {weights}")
        combine = str(raw.get("combine", "raw_mean"))
        if combine not in VALID_COMBINE_MODES:
            raise ValueError(f"Unsupported combine={combine!r} in {p}; expected one of {VALID_COMBINE_MODES}")
        mf = max(int((m.get("config") or {}).get("max_frags", MAX_FRAGS)) for m in members)
        return {
            "max_frags": mf,
            "default_metric": default_metric,
            "default_metric_explicit": default_metric_explicit,
            "bundle_format": ENSEMBLE_FORMAT,
            "combine": combine,
            "is_ensemble": True,
            "n_members": len(members),
        }

    cfg = (raw.get("config") or {}) if isinstance(raw, dict) else {}
    return {
        "max_frags": int(cfg.get("max_frags", MAX_FRAGS)),
        "default_metric": default_metric,
        "default_metric_explicit": default_metric_explicit,
        "bundle_format": SINGLE_FORMAT,
        "combine": "raw_mean",
        "is_ensemble": False,
        "n_members": 1,
    }


def _resolve_metric_choice(
    metric: str | None,
    default_metric: str,
    default_metric_explicit: bool,
) -> tuple[str, str]:
    if metric is not None:
        m = str(metric)
        if m not in VALID_METRICS:
            raise ValueError(f"subdag metric must be one of {VALID_METRICS}, got {metric!r}")
        return m, "explicit"
    return str(default_metric), ("checkpoint_metadata" if default_metric_explicit else "default_fallback")


def load_query_spectra_by_mol(
    spectra_path: Path,
    molecules: Sequence[str] | set[str],
    *,
    max_spectra: int = DEFAULT_MAX_SPECTRA,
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
    mol_set = {str(m) for m in molecules}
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
        inst = cols["instrument_type"][i] if "instrument_type" in cols else None
        lst.append({
            "mz": cols["ms2_mzs"][i] if "ms2_mzs" in cols else None,
            "inten": cols["ms2_normalized_intensities"][i] if "ms2_normalized_intensities" in cols else None,
            "adduct": cols["adduct"][i] if "adduct" in cols else None,
            "ionization_mode": cols["ionization_mode"][i] if "ionization_mode" in cols else None,
            "instrument_class": inst,
            "instrument_type": inst,
            "precursor_mz": cols["precursor_mz"][i] if "precursor_mz" in cols else 0.0,
            "ce_ev": ce_ev,
        })
    return out


def compute_active_mol_mask(
    molecules: Sequence[str],
    query_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    routing: str = "all",
) -> np.ndarray:
    """Strictly blind query-scan routing mask (`"all"` = any molecule with scans; `"non_nak"` excludes `[M+Na]+`/`[M+K]+`)."""
    if routing not in VALID_ROUTINGS:
        raise ValueError(f"Unsupported routing={routing!r}; expected one of {VALID_ROUTINGS}")
    mask = np.zeros(len(molecules), dtype=bool)
    for mi, mid in enumerate(molecules):
        specs = query_by_mol.get(str(mid))
        if not specs:
            continue
        if routing == "non_nak":
            has_nak = any(adduct_id(sp.get("adduct")) in NON_NAK_EXCLUDED_ADDUCT_IDS for sp in specs)
            mask[mi] = not has_nak
        else:
            mask[mi] = True
    return mask


def blend_subdag_into_scores(
    base_scores: np.ndarray,
    subdag_scores: np.ndarray,
    sl_mol: np.ndarray,
    n_mol: int,
    *,
    weight: float,
    active_mol_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Variance-locked per-molecule blend (`stdR == 1.0`, `0%` prior shrinkage, `weight >= 0`).

    For each active molecule with >= 2 finite `base_scores` and `subdag_scores` shortlist entries
    (both with non-zero std), computes `(1 - w) * z(base) + w * z(subdag)` and rescales to the exact
    original `(mean, std)` of `base_scores`. Masked molecules and `weight <= 0.0` are bit-exact no-ops.
    """
    out = np.asarray(base_scores, dtype=np.float64).copy()
    w = float(weight)
    if not np.isfinite(w) or w < 0.0 or w > 1.0:
        raise ValueError(f"subdag weight must be finite in [0, 1], got {weight!r}")
    stats: dict[str, Any] = {
        "weight": w,
        "n_blended": 0,
        "n_skipped_masked": 0,
        "n_skipped_other": 0,
        "mean_std_ratio": 1.0,
        "max_abs_std_ratio_err": 0.0,
        "max_std_err": 0.0,
        "max_mean_err": 0.0,
        "prior_shrinkage_pct": 0.0,
    }
    if w <= 0.0 or len(out) == 0:
        return out, stats

    add = np.asarray(subdag_scores, dtype=np.float64)
    if len(add) != len(out):
        raise ValueError(f"subdag_scores length {len(add)} != base_scores length {len(out)}")
    m_arr = np.asarray(sl_mol, dtype=np.int64)
    order = np.argsort(m_arr, kind="mergesort")
    m_sorted = m_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    std_ratios: list[float] = []
    for mi in range(n_mol):
        if active_mol_mask is not None and not bool(active_mol_mask[mi]):
            stats["n_skipped_masked"] += 1
            continue
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            stats["n_skipped_other"] += 1
            continue
        rows = order[a:b]
        bv = out[rows]
        av = add[rows]
        bf = np.isfinite(bv)
        af = np.isfinite(av)
        if int(bf.sum()) < 2 or int(af.sum()) < 2:
            stats["n_skipped_other"] += 1
            continue
        mu_b = float(np.nanmean(bv))
        sd_b = float(np.nanstd(bv))
        sd_a = float(np.nanstd(av))
        if sd_b <= 1e-12 or sd_a <= 1e-12:
            stats["n_skipped_other"] += 1
            continue
        b_fill = np.where(bf, bv, float(np.nanmin(bv[bf])))
        a_fill = np.where(af, av, float(np.nanmin(av[af])))
        comb = (1.0 - w) * _zscore_1d(b_fill) + w * _zscore_1d(a_fill)
        sd_c = float(np.std(comb))
        if sd_c <= 1e-12:
            stats["n_skipped_other"] += 1
            continue
        new_v = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
        out[rows] = new_v
        sd_new = float(np.std(new_v))
        ratio = sd_new / sd_b
        std_ratios.append(ratio)
        stats["n_blended"] += 1
        stats["max_abs_std_ratio_err"] = max(stats["max_abs_std_ratio_err"], abs(ratio - 1.0))
        stats["max_std_err"] = max(stats["max_std_err"], abs(sd_new - sd_b))
        stats["max_mean_err"] = max(stats["max_mean_err"], abs(float(np.mean(new_v)) - mu_b))

    if std_ratios:
        stats["mean_std_ratio"] = float(np.mean(std_ratios))
    return out, stats


def _resolve_devices(devices: Sequence[str | torch.device] | None = None) -> list[torch.device]:
    if devices is not None:
        devs = [torch.device(d) for d in devices]
        if not devs:
            raise ValueError("devices sequence must be non-empty when provided")
        return devs
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 1:
        return [torch.device(f"cuda:{g}") for g in range(n_gpus)]
    return [torch.device("cpu")]


def score_queries_subdag(
    ckpt_path: str | Path,
    active_mol_ids: list[str],
    active_smiles: list[str],
    query_by_mol: dict[str, list[dict[str, Any]]],
    *,
    metric: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_proc: int = 4,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    devices: Sequence[str | torch.device] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Score `(active_mol_ids, active_smiles)` with single `subdag_v5` OR `subdag_v5_ensemble_v1`.

    Performs `1x` shared stereo-free CPU featurization across ensemble members AND multi-device
    molecule shards, automatically enforcing native FP32 on Tesla T4 (`sm_75`) and CPU while using
    native BF16 on Ampere/Ada (`sm_80+`).
    """
    if null_ce_policy not in VALID_NULL_CE_POLICIES:
        raise ValueError(f"Unsupported null_ce_policy={null_ce_policy!r}; expected one of {VALID_NULL_CE_POLICIES}")
    if len(active_mol_ids) != len(active_smiles):
        raise ValueError(f"len(active_mol_ids)={len(active_mol_ids)} != len(active_smiles)={len(active_smiles)}")
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"subdag checkpoint not found: {p}")

    n_rows = len(active_smiles)
    if n_rows == 0:
        cm = _peek_ckpt_meta(p)
        resolved_metric, metric_source = _resolve_metric_choice(metric, cm["default_metric"], cm["default_metric_explicit"])
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int32),
            {
                "metric": resolved_metric,
                "metric_source": metric_source,
                "bundle_format": cm["bundle_format"],
                "combine": cm["combine"],
                "shared_featurization": True,
                "device": "none",
                "n_gpus": 0,
                "use_amp_bf16": False,
                "n_members": int(cm["n_members"]),
                "is_ensemble": bool(cm["is_ensemble"]),
            },
        )

    devs = _resolve_devices(devices)
    n_devs = len(devs)
    n_gpus = sum(1 for d in devs if d.type == "cuda")
    use_amp_bf16 = bool(n_gpus == n_devs and n_gpus >= 1 and all(is_bf16_amp_supported(d) for d in devs))
    uniq_mols = sorted(set(active_mol_ids))

    if n_devs >= 2 and len(uniq_mols) >= 2:
        cm = _peek_ckpt_meta(p)
        resolved_metric, metric_source = _resolve_metric_choice(metric, cm["default_metric"], cm["default_metric_explicit"])
        max_frags = int(cm["max_frags"])
        need = sorted({c for c in (strip_stereo(s) for s in active_smiles) if c is not None})
        shared_gmap = (
            featurize_smiles_map(need, n_proc=max(1, int(n_proc)), max_frags=max_frags)
            if need
            else {}
        )

        shards = [set(uniq_mols[g::n_devs]) for g in range(n_devs)]
        out_val = np.zeros(n_rows, dtype=np.float64)
        out_cnt = np.zeros(n_rows, dtype=np.int32)
        meta: dict[str, Any] = {
            "metric": resolved_metric,
            "metric_source": metric_source,
            "bundle_format": cm["bundle_format"],
            "combine": cm["combine"],
            "shared_featurization": True,
            "n_members": int(cm["n_members"]),
            "is_ensemble": bool(cm["is_ensemble"]),
        }

        def _worker(shard_idx: int) -> tuple[list[int], dict[str, np.ndarray]]:
            mset = shards[shard_idx]
            idxs = [i for i, m in enumerate(active_mol_ids) if m in mset]
            if not idxs:
                return idxs, {resolved_metric: np.zeros(0, dtype=np.float64), "n_scored_spectra": np.zeros(0, dtype=np.int32)}
            dev = devs[shard_idx]
            handle = load_subdag_bundle(p, device=dev)
            if shard_idx == 0:
                meta["n_members"] = len(handle.models)
                meta["is_ensemble"] = bool(handle.is_ensemble)
            sub_q = {m: query_by_mol[m] for m in mset if m in query_by_mol}
            res = score_subdag_bundle_queries(
                handle,
                [active_mol_ids[i] for i in idxs],
                [active_smiles[i] for i in idxs],
                sub_q,
                device=dev,
                batch_size=int(batch_size),
                n_proc=1,
                use_amp=use_amp_bf16,
                null_ce_policy=null_ce_policy,
                graph_cache=shared_gmap,
            )
            del handle
            return idxs, res

        with ThreadPoolExecutor(max_workers=n_devs) as pool:
            for idxs, res in pool.map(_worker, range(n_devs)):
                if idxs:
                    ii = np.asarray(idxs, dtype=np.int64)
                    out_val[ii] = res[resolved_metric]
                    out_cnt[ii] = res["n_scored_spectra"]
        if n_gpus >= 1:
            torch.cuda.empty_cache()
        dev_str = f"cuda:0..{n_gpus - 1}" if (n_gpus == n_devs) else ",".join(str(d) for d in devs)
        return out_val, out_cnt, {
            "device": dev_str,
            "n_gpus": n_gpus,
            "use_amp_bf16": use_amp_bf16,
            **meta,
        }

    dev = devs[0]
    handle = load_subdag_bundle(p, device=dev)
    resolved_metric, metric_source = _resolve_metric_choice(metric, handle.default_metric, handle.default_metric_explicit)
    res = score_subdag_bundle_queries(
        handle,
        active_mol_ids,
        active_smiles,
        query_by_mol,
        device=dev,
        batch_size=int(batch_size),
        n_proc=max(1, int(n_proc)),
        use_amp=use_amp_bf16,
        null_ce_policy=null_ce_policy,
    )
    n_members = len(handle.models)
    is_ens = bool(handle.is_ensemble)
    combine = str(handle.combine)
    del handle
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res[resolved_metric], res["n_scored_spectra"], {
        "metric": resolved_metric,
        "metric_source": metric_source,
        "bundle_format": ENSEMBLE_FORMAT if is_ens else SINGLE_FORMAT,
        "combine": combine,
        "shared_featurization": True,
        "device": str(dev),
        "n_gpus": n_gpus,
        "use_amp_bf16": use_amp_bf16,
        "n_members": n_members,
        "is_ensemble": is_ens,
    }


def score_shortlist_subdag(
    *,
    candidates: Path,
    spectra: Path,
    molecules: Sequence[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray,
    smiles_loader: Callable[[Path, np.ndarray], np.ndarray],
    checkpoint: str | Path | None,
    weight: float,
    metric: str | None = None,
    routing: str = "all",
    max_spectra: int = DEFAULT_MAX_SPECTRA,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    batch_size: int = DEFAULT_BATCH_SIZE,
    processes: int | None = None,
    model_cache: dict[str, Any] | None = None,
    devices: Sequence[str | torch.device] | None = None,
) -> dict[str, Any]:
    """Score shortlist rows with `SubDAG-512` (single or `50/50` bundle). Strict no-op if `checkpoint is None` or `weight <= 0.0`."""
    t0 = time.time()
    if metric is not None:
        metric = str(metric)
        if metric not in VALID_METRICS:
            raise ValueError(f"subdag metric must be one of {VALID_METRICS}, got {metric!r}")
    if routing not in VALID_ROUTINGS:
        raise ValueError(f"subdag routing must be one of {VALID_ROUTINGS}, got {routing!r}")
    weight = float(weight)
    if not np.isfinite(weight) or weight < 0.0 or weight > 1.0:
        raise ValueError(f"subdag weight must be finite in [0, 1], got {weight!r}")

    short = np.asarray(short, dtype=np.int64)
    n_short = int(len(short))
    n_mol = int(len(molecules))
    short_subdag = np.full(n_short, np.nan, dtype=np.float64)

    if checkpoint is None or weight <= 0.0:
        return {
            "short_subdag": short_subdag,
            "active_mol_mask": np.zeros(n_mol, dtype=bool),
            "weight": weight,
            "info": {
                "active": False,
                "checkpoint": str(checkpoint) if checkpoint is not None else None,
                "checkpoint_sha256": None,
                "weight": weight,
                "metric": metric or DEFAULT_METRIC,
                "metric_source": "explicit" if metric is not None else "inactive",
                "bundle_format": None,
                "combine": None,
                "shared_featurization": True,
                "max_spectra": int(max_spectra),
                "null_ce_policy": str(null_ce_policy),
                "routing": str(routing),
                "n_mols": n_mol,
                "n_active_mols": 0,
                "n_shortlist_rows": n_short,
                "n_active_rows": 0,
                "n_scored_rows": 0,
                "device": "none",
                "n_gpus": 0,
                "use_amp_bf16": False,
                "n_members": 0,
                "is_ensemble": False,
                "seconds": round(time.time() - t0, 2),
            },
        }

    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"subdag_checkpoint not found: {ckpt_path}")

    cache_key = ("subdag_fwd_query_by_mol", str(Path(spectra)), int(max_spectra))
    if model_cache is not None and cache_key in model_cache:
        query_by_mol = model_cache[cache_key]
    else:
        query_by_mol = load_query_spectra_by_mol(Path(spectra), molecules, max_spectra=int(max_spectra))
        if model_cache is not None:
            model_cache[cache_key] = query_by_mol

    active_mol_mask = compute_active_mol_mask(molecules, query_by_mol, routing=routing)
    n_active_mols = int(active_mol_mask.sum())
    sl_mol = np.asarray(mol, dtype=np.int64)[short] if n_short > 0 else np.zeros(0, dtype=np.int64)
    active_pos = np.flatnonzero(active_mol_mask[sl_mol]) if n_short > 0 else np.zeros(0, dtype=np.int64)

    if n_short == 0 or n_active_mols == 0 or len(active_pos) == 0:
        cm = _peek_ckpt_meta(ckpt_path)
        resolved_metric, metric_source = _resolve_metric_choice(metric, cm["default_metric"], cm["default_metric_explicit"])
        return {
            "short_subdag": short_subdag,
            "active_mol_mask": active_mol_mask,
            "weight": weight,
            "info": {
                "active": True,
                "checkpoint": str(ckpt_path),
                "checkpoint_sha256": _file_sha256(ckpt_path),
                "weight": weight,
                "metric": resolved_metric,
                "metric_source": metric_source,
                "bundle_format": cm["bundle_format"],
                "combine": cm["combine"],
                "shared_featurization": True,
                "max_spectra": int(max_spectra),
                "null_ce_policy": str(null_ce_policy),
                "routing": str(routing),
                "n_mols": n_mol,
                "n_active_mols": n_active_mols,
                "n_shortlist_rows": n_short,
                "n_active_rows": 0,
                "n_scored_rows": 0,
                "device": "none",
                "n_gpus": 0,
                "use_amp_bf16": False,
                "n_members": int(cm["n_members"]),
                "is_ensemble": bool(cm["is_ensemble"]),
                "seconds": round(time.time() - t0, 2),
            },
        }

    cand_pq = candidates / "candidates.parquet" if Path(candidates).is_dir() else Path(candidates)
    active_short = short[active_pos]
    row_idx = np.asarray(rows, dtype=np.int64)[active_short]
    sort_ord = np.argsort(row_idx, kind="mergesort")
    sorted_smis = smiles_loader(cand_pq, row_idx[sort_ord])
    active_smis = np.empty(len(active_pos), dtype=object)
    active_smis[sort_ord] = sorted_smis
    active_smiles_list = [str(s) if s is not None else "" for s in active_smis.tolist()]
    active_mol_ids = [str(molecules[int(sl_mol[p])]) for p in active_pos]

    n_proc = min(4, max(1, int(processes or 4)))
    val_act, cnt_act, dev_info = score_queries_subdag(
        ckpt_path,
        active_mol_ids,
        active_smiles_list,
        query_by_mol,
        metric=metric,
        batch_size=int(batch_size),
        n_proc=n_proc,
        null_ce_policy=null_ce_policy,
        devices=devices,
    )
    scored_mask = cnt_act > 0
    short_subdag[active_pos[scored_mask]] = val_act[scored_mask]
    return {
        "short_subdag": short_subdag,
        "active_mol_mask": active_mol_mask,
        "weight": weight,
        "info": {
            "active": True,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": _file_sha256(ckpt_path),
            "weight": weight,
            "max_spectra": int(max_spectra),
            "null_ce_policy": str(null_ce_policy),
            "routing": str(routing),
            "n_mols": n_mol,
            "n_active_mols": n_active_mols,
            "n_shortlist_rows": n_short,
            "n_active_rows": int(len(active_pos)),
            "n_scored_rows": int(scored_mask.sum()),
            **dev_info,
            "seconds": round(time.time() - t0, 2),
        },
    }
