"""Production dedicated-channel scorer for Wave 29A / Wave 33A `FIORA-Graphormer v3`.

Implements the exact verified `opt_a_non_nak` 5th `combiner_v2` channel integration:
  - Loads single `fiora_g3_s15_best.pt` OR `fiora_g3_ensemble_v1` bundles (`combine == "raw_mean"`,
    e.g., Wave 33A `50/50` `fiora_g3_s15_s2_ens50.pt`) strictly via `weights_only=True`.
  - Uses `null_ce_policy="merge204060"`, `max_spectra=16`, and resolves `metric` cleanly from
    checkpoint/bundle metadata (`ckpt.get("default_metric", "hybrid")`) when not overridden by caller
    (single-ckpt `fiora_g3_s15_best.pt` has no `default_metric` -> `"hybrid"` bit-exact `0.0` parity;
    Wave 33A `fiora_g3_s15_s2_ens50.pt` sets `"default_metric": "entropy"`).
  - Shares `1x` stereo-free CPU graph featurization across BOTH ensemble members AND multi-GPU shards!
  - Strictly blind query-scan adduct routing (`non_nak`): ONLY scores and blends molecules whose
    query scans contain NO `[M+Na]+` and NO `[M+K]+`; Na/K molecules remain bit-exact unchanged
    on `FIORA v2`.
  - Applies exact per-molecule variance-locked blending (`stdR == 1.0`, `0%` prior shrinkage,
    `weight >= 0`):
        comb = (1 - w) * z(cv2) + w * z(fg3)
        new_sp = mean(cv2) + (comb - mean(comb)) * (std(cv2) / std(comb))
  - Supports multi-GPU (`cuda:0..N-1`) molecule-level sharding on Kaggle `2x T4` with rock-solid
    FP32 on Turing T4 (where native BF16 is unsupported) and verified BF16 (`r >= 0.99998`) on
    Ampere/Ada GPUs (L4/A100), plus clean CPU fallback.
  - Strict no-op when `fiora_g3_checkpoint is None` or `fiora_g3_weight <= 0.0`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch

from pipeline.fiora_g3.chemistry import ADDUCT_TO_ID, adduct_id, strip_stereo
from pipeline.fiora_g3.infer import (
    DEFAULT_METRIC,
    DEFAULT_NULL_CE_POLICY,
    ENSEMBLE_FORMAT,
    SINGLE_FORMAT,
    VALID_COMBINE_MODES,
    VALID_METRICS,
    load_fiora_g3_bundle,
    score_fiora_g3_bundle_queries,
)
from pipeline.fiora_g3.scoring import cuda_bf16_native_supported, featurize_smiles_map

DEFAULT_MAX_SPECTRA = 16
DEFAULT_BATCH_SIZE = 64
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
    """Read graph limits, bundle format, combine mode, and optional `default_metric` (`weights_only=True`)."""
    p = Path(ckpt_path)
    raw = torch.load(p, map_location="cpu", weights_only=True)
    raw_dm = raw.get("default_metric") if isinstance(raw, dict) else None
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
        combine = str(raw.get("combine", "raw_mean"))
        if combine not in VALID_COMBINE_MODES:
            raise ValueError(f"Unsupported combine={combine!r} in {p}; expected one of {VALID_COMBINE_MODES}")
        mf = max(int((m.get("config") or {}).get("max_frags", 320)) for m in members)
        ms = max(int((m.get("config") or {}).get("max_spd", 16)) for m in members)
        return {
            "max_frags": mf,
            "max_spd": ms,
            "default_metric": default_metric,
            "default_metric_explicit": default_metric_explicit,
            "bundle_format": ENSEMBLE_FORMAT,
            "combine": combine,
            "is_ensemble": True,
            "n_members": len(members),
        }

    cfg = (raw.get("config") or {}) if isinstance(raw, dict) else {}
    return {
        "max_frags": int(cfg.get("max_frags", 320)),
        "max_spd": int(cfg.get("max_spd", 16)),
        "default_metric": default_metric,
        "default_metric_explicit": default_metric_explicit,
        "bundle_format": SINGLE_FORMAT,
        "combine": "raw_mean",
        "is_ensemble": False,
        "n_members": 1,
    }


def _peek_ckpt_graph_limits(ckpt_path: Path) -> tuple[int, int]:
    """Read `(max_frags, max_spd)` from a single checkpoint or ensemble bundle (`weights_only=True`)."""
    meta = _peek_ckpt_meta(ckpt_path)
    return int(meta["max_frags"]), int(meta["max_spd"])


def _resolve_metric_choice(metric: str | None, default_metric: str, default_metric_explicit: bool) -> tuple[str, str]:
    if metric is not None:
        m = str(metric)
        if m not in VALID_METRICS:
            raise ValueError(f"fiora_g3 metric must be one of {VALID_METRICS}, got {metric!r}")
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


def compute_non_nak_mol_mask(
    molecules: Sequence[str],
    query_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
) -> np.ndarray:
    """Strictly blind query-scan adduct routing mask (`True` iff molecule has scans and zero `[M+Na]+`/`[M+K]+`)."""
    mask = np.zeros(len(molecules), dtype=bool)
    for mi, mid in enumerate(molecules):
        specs = query_by_mol.get(str(mid))
        if not specs:
            continue
        has_nak = any(adduct_id(sp.get("adduct")) in NON_NAK_EXCLUDED_ADDUCT_IDS for sp in specs)
        mask[mi] = not has_nak
    return mask


def blend_fiora_g3_into_combiner_v2(
    cv2_short: np.ndarray,
    fg3_short: np.ndarray,
    sl_mol: np.ndarray,
    n_mol: int,
    *,
    weight: float,
    non_nak_mol_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Variance-locked per-molecule 5th `combiner_v2` channel blend (`stdR == 1.0`, `0%` prior shrinkage).

    For each active non-Na/K molecule with >= 2 finite `cv2_short` and `fg3_short` shortlist scores
    (both with non-zero variance), blends `(1 - w) * z(cv2) + w * z(fg3)` and rescales to the exact
    original `(mean, std)` of `cv2_short`. Na/K molecules (and zero-weight calls) are bit-exact no-ops.
    """
    out = np.asarray(cv2_short, dtype=np.float64).copy()
    w = float(weight)
    if not np.isfinite(w) or w < 0.0 or w > 1.0:
        raise ValueError(f"fiora_g3_weight must be finite in [0, 1], got {weight!r}")
    stats: dict[str, Any] = {
        "weight": w,
        "n_blended": 0,
        "n_skipped_nak": 0,
        "n_skipped_other": 0,
        "mean_std_ratio": 1.0,
        "max_abs_std_ratio_err": 0.0,
        "max_std_err": 0.0,
        "max_mean_err": 0.0,
        "prior_shrinkage_pct": 0.0,
    }
    if w <= 0.0 or len(out) == 0:
        return out, stats

    add = np.asarray(fg3_short, dtype=np.float64)
    if len(add) != len(out):
        raise ValueError(f"fg3_short length {len(add)} != cv2_short length {len(out)}")
    m_arr = np.asarray(sl_mol, dtype=np.int64)
    order = np.argsort(m_arr, kind="mergesort")
    m_sorted = m_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    std_ratios: list[float] = []
    for mi in range(n_mol):
        if non_nak_mol_mask is not None and not bool(non_nak_mol_mask[mi]):
            stats["n_skipped_nak"] += 1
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


def _score_active_rows(
    ckpt_path: Path,
    active_smiles: list[str],
    active_mol_ids: list[str],
    query_by_mol: dict[str, list[dict[str, Any]]],
    *,
    metric: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_proc: int = 4,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run FIORA-G3 inference on active non-Na/K shortlist rows (1x shared featurization, multi-GPU auto-sharding, T4-safe FP32)."""
    n_rows = len(active_smiles)
    if n_rows == 0:
        cm = _peek_ckpt_meta(ckpt_path)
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

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    # Verified native BF16 on Ampere/Ada (sm_80+: L4/A100); rock-solid native FP32 on Turing (Tesla T4, sm_75) and CPU.
    use_amp_bf16 = bool(n_gpus >= 1 and all(cuda_bf16_native_supported(g) for g in range(n_gpus)))
    uniq_mols = sorted(set(active_mol_ids))

    if n_gpus >= 2 and len(uniq_mols) >= 2:
        cm = _peek_ckpt_meta(ckpt_path)
        resolved_metric, metric_source = _resolve_metric_choice(metric, cm["default_metric"], cm["default_metric_explicit"])
        max_frags, max_spd = int(cm["max_frags"]), int(cm["max_spd"])
        need = sorted({c for c in (strip_stereo(s) for s in active_smiles) if c is not None})
        shared_gmap = (
            featurize_smiles_map(need, n_proc=max(1, int(n_proc)), max_frags=max_frags, max_spd=max_spd)
            if need
            else {}
        )

        shards = [set(uniq_mols[g::n_gpus]) for g in range(n_gpus)]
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

        def _worker(g_idx: int) -> tuple[list[int], dict[str, np.ndarray]]:
            mset = shards[g_idx]
            idxs = [i for i, m in enumerate(active_mol_ids) if m in mset]
            if not idxs:
                return idxs, {resolved_metric: np.zeros(0, dtype=np.float64), "n_scored_spectra": np.zeros(0, dtype=np.int32)}
            dev = torch.device(f"cuda:{g_idx}")
            handle = load_fiora_g3_bundle(ckpt_path, device=dev)
            if g_idx == 0:
                meta["n_members"] = len(handle.models)
                meta["is_ensemble"] = bool(handle.is_ensemble)
            sub_q = {m: query_by_mol[m] for m in mset if m in query_by_mol}
            res = score_fiora_g3_bundle_queries(
                handle,
                [active_smiles[i] for i in idxs],
                [active_mol_ids[i] for i in idxs],
                sub_q,
                device=dev,
                batch_size=int(batch_size),
                n_proc=1,
                null_ce_policy=null_ce_policy,
                graph_cache=shared_gmap,
                use_amp=use_amp_bf16,
            )
            del handle
            return idxs, res

        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            for idxs, res in pool.map(_worker, range(n_gpus)):
                if idxs:
                    ii = np.asarray(idxs, dtype=np.int64)
                    out_val[ii] = res[resolved_metric]
                    out_cnt[ii] = res["n_scored_spectra"]
        torch.cuda.empty_cache()
        return out_val, out_cnt, {
            "device": f"cuda:0..{n_gpus - 1}",
            "n_gpus": n_gpus,
            "use_amp_bf16": use_amp_bf16,
            **meta,
        }

    dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    handle = load_fiora_g3_bundle(ckpt_path, device=dev)
    resolved_metric, metric_source = _resolve_metric_choice(metric, handle.default_metric, handle.default_metric_explicit)
    res = score_fiora_g3_bundle_queries(
        handle,
        active_smiles,
        active_mol_ids,
        query_by_mol,
        device=dev,
        batch_size=int(batch_size),
        n_proc=max(1, int(n_proc)),
        null_ce_policy=null_ce_policy,
        use_amp=use_amp_bf16,
    )
    n_members = len(handle.models)
    is_ens = bool(handle.is_ensemble)
    combine = str(handle.combine)
    del handle
    if n_gpus >= 1:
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


def score_shortlist_fiora_g3(
    *,
    candidates: Path,
    spectra: Path,
    molecules: Sequence[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray,
    smiles_loader: Callable[[Path, np.ndarray], np.ndarray],
    checkpoint: str | Path,
    weight: float,
    metric: str | None = None,
    max_spectra: int = DEFAULT_MAX_SPECTRA,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    batch_size: int = DEFAULT_BATCH_SIZE,
    processes: int | None = None,
    model_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score non-Na/K shortlist rows with FIORA-Graphormer v3 and return payload for `combiner_v2`."""
    t0 = time.time()
    if metric is not None:
        metric = str(metric)
        if metric not in VALID_METRICS:
            raise ValueError(f"fiora_g3 metric must be one of {VALID_METRICS}, got {metric!r}")
    weight = float(weight)
    if not np.isfinite(weight) or weight < 0.0 or weight > 1.0:
        raise ValueError(f"fiora_g3_weight must be in [0, 1], got {weight!r}")
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"fiora_g3_checkpoint not found: {ckpt_path}")

    short = np.asarray(short, dtype=np.int64)
    n_short = int(len(short))
    n_mol = int(len(molecules))
    short_fg3 = np.full(n_short, np.nan, dtype=np.float64)

    cache_key = ("fiora_g3_query_by_mol", str(Path(spectra)), int(max_spectra))
    if model_cache is not None and cache_key in model_cache:
        query_by_mol = model_cache[cache_key]
    else:
        query_by_mol = load_query_spectra_by_mol(Path(spectra), molecules, max_spectra=int(max_spectra))
        if model_cache is not None:
            model_cache[cache_key] = query_by_mol

    non_nak_mol_mask = compute_non_nak_mol_mask(molecules, query_by_mol)
    n_non_nak = int(non_nak_mol_mask.sum())
    n_nak_excl = int(n_mol - n_non_nak)

    if n_short == 0 or weight <= 0.0 or n_non_nak == 0:
        cm = _peek_ckpt_meta(ckpt_path)
        resolved_metric, metric_source = _resolve_metric_choice(metric, cm["default_metric"], cm["default_metric_explicit"])
        return {
            "short_fg3": short_fg3,
            "non_nak_mol_mask": non_nak_mol_mask,
            "weight": weight,
            "info": {
                "active": bool(weight > 0.0),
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
                "routing": "non_nak",
                "n_mols": n_mol,
                "n_non_nak_mols": n_non_nak,
                "n_nak_excluded_mols": n_nak_excl,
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

    sl_mol = np.asarray(mol, dtype=np.int64)[short]
    active_pos = np.flatnonzero(non_nak_mol_mask[sl_mol])
    if len(active_pos) == 0:
        cm = _peek_ckpt_meta(ckpt_path)
        resolved_metric, metric_source = _resolve_metric_choice(metric, cm["default_metric"], cm["default_metric_explicit"])
        return {
            "short_fg3": short_fg3,
            "non_nak_mol_mask": non_nak_mol_mask,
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
                "routing": "non_nak",
                "n_mols": n_mol,
                "n_non_nak_mols": n_non_nak,
                "n_nak_excluded_mols": n_nak_excl,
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
    val_act, cnt_act, dev_info = _score_active_rows(
        ckpt_path,
        active_smiles_list,
        active_mol_ids,
        query_by_mol,
        metric=metric,
        batch_size=int(batch_size),
        n_proc=n_proc,
        null_ce_policy=null_ce_policy,
    )
    scored_mask = cnt_act > 0
    short_fg3[active_pos[scored_mask]] = val_act[scored_mask]
    secs = round(time.time() - t0, 2)
    return {
        "short_fg3": short_fg3,
        "non_nak_mol_mask": non_nak_mol_mask,
        "weight": weight,
        "info": {
            "active": True,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": _file_sha256(ckpt_path),
            "weight": weight,
            "max_spectra": int(max_spectra),
            "null_ce_policy": str(null_ce_policy),
            "routing": "non_nak",
            "n_mols": n_mol,
            "n_non_nak_mols": n_non_nak,
            "n_nak_excluded_mols": n_nak_excl,
            "n_shortlist_rows": n_short,
            "n_active_rows": int(len(active_pos)),
            "n_scored_rows": int(scored_mask.sum()),
            **dev_info,
            "seconds": secs,
        },
    }
