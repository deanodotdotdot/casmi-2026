"""Wave 36A declarative multi-forward physics runner (`extra_forward_spec/v1`).

Supports blind query-scan adduct-routed forward physics ensembles inside EITHER:
  - `"target": "glacier_slot"` (RECOMMENDED DEFAULT — blends into `ch_vals["glacier"]` right
    after `fiora_v2` and BEFORE `scv2.apply_combiner(...)`, preserving **100.00%** of `FLARE v1+v2`
    [42.43%] stereo-sensitive weights and `ens4` [20.15%], zero `Class 3A` regression, `0%` prior
    shrinkage, exact per-molecule `stdR == 1.0` on the `glacier` slot!), OR
  - `"target": "combiner_v2"` (dedicated variance-locked channel blend after `scv2.apply_combiner`).

Supported model families (lazily imported per active family, strictly `weights_only=True`):
  - `fiora_g3` (`pipeline.fiora_g3.infer`: single checkpoint OR `fiora_g3_ensemble_v1`, 1x shared feat)
  - `ringexo_v4` (`pipeline.ringexo_fwd.infer`: single checkpoint OR `ringexo_v4_ensemble_v1`, 1x shared feat)
  - `subdag_v5` (`pipeline.subdag_fwd.prod_scorer`: single checkpoint OR `subdag_v5_ensemble_v1`, 1x shared feat)

Hardware safety:
  - Uses `cuda_bf16_native_supported` (`get_device_capability(dev)[0] >= 8 and is_bf16_supported()`)
    so Kaggle `2x T4` (`sm_75`) strictly runs native FP32 while Ampere/Ada (`L4`/`A100`) uses BF16.
  - Multi-GPU `cuda:0..N-1` molecule-level sharding with `1x` shared stereo-free CPU featurization
    computed once BEFORE the worker thread pool.
  - Lazy molecule filtering: each model ONLY featurizes/scores molecules with positive routed weight
    `w_k[mol] > 0.0` (ZERO duplicate scoring on complementary adduct splits!).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch

from pipeline.paths import INPUTS, OUT, ROOT

SCHEMA_VERSION = "extra_forward_spec/v1"
VALID_TARGETS: tuple[str, ...] = ("glacier_slot", "combiner_v2")
VALID_FAMILIES: tuple[str, ...] = ("fiora_g3", "ringexo_v4", "subdag_v5")
VALID_PREDICATES: tuple[str, ...] = (
    "has_na_k",
    "non_nak",
    "has_formate",
    "has_cl",
    "non_nak_no_fa",
    "other_non_nak",
    "all",
)
VALID_NULL_CE_POLICIES: tuple[str, ...] = ("merge204060", "null_emb")
FAMILY_VALID_METRICS: dict[str, tuple[str, ...]] = {
    "fiora_g3": ("hybrid", "entropy", "cosine"),
    "ringexo_v4": ("hybrid", "entropy", "cosine", "nl_hybrid"),
    "subdag_v5": ("hybrid", "entropy", "cosine"),
}
NAK_ADDUCT_STRS: frozenset[str] = frozenset({"[M+Na]+", "M+Na", "[M+K]+", "M+K"})
FORMATE_STRS: frozenset[str] = frozenset({"[M+CH2O2-H]-", "[M+FA-H]-", "[M+HCOO]-", "[M+CHO2]-", "[M+HCOOH-H]-"})
CL_STRS: frozenset[str] = frozenset({"[M+Cl]-", "M+Cl"})


def cuda_bf16_native_supported(device: str | torch.device | int | None = None) -> bool:
    """Return True strictly on Ampere/Ada+ (`sm_80+`) CUDA GPUs with hardware BF16 (T4 `sm_75` stays FP32!)."""
    if not torch.cuda.is_available():
        return False
    dev = 0 if device is None else (torch.device(device) if not isinstance(device, (int, torch.device)) else device)
    if isinstance(dev, torch.device) and dev.type != "cuda":
        return False
    major, _minor = torch.cuda.get_device_capability(dev)
    return bool(int(major) >= 8 and torch.cuda.is_bf16_supported())


def _load_query_spectra_by_mol(
    spectra_path: Path,
    molecules: Sequence[str] | set[str],
    *,
    max_spectra: int = 16,
) -> dict[str, list[dict[str, Any]]]:
    """Load cleaned `spectra/v1` rows grouped by `molecule_id`, capped at `max_spectra` per molecule (zero family imports)."""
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


def resolve_checkpoint_path(
    raw_path: str | Path,
    *,
    spec_dir: Path | None = None,
    kaggle_input_root: Path | None = None,
) -> Path | None:
    """Resolve a checkpoint path across `$INPUTS`/`$ROOT`/`$OUT`, co-located `spec_dir`, and `/kaggle/input/**`."""
    raw = str(raw_path or "").strip()
    if not raw:
        return None
    env_inputs = os.environ.get("MASS_SPEC_INPUTS", "").strip()
    inputs_dir = Path(env_inputs).expanduser().resolve() if env_inputs else INPUTS
    for prefix, base in (("$INPUTS/", inputs_dir), ("$ROOT/", ROOT), ("$OUT/", OUT)):
        if raw.startswith(prefix):
            rel = raw[len(prefix) :]
            cand = base / rel
            if cand.is_file():
                return cand
            if prefix == "$INPUTS/" and not env_inputs and (OUT / rel).is_file():
                return OUT / rel
            # Fall through to spec_dir / recursive Kaggle basename lookup when staged into a Kaggle dataset!
            raw = Path(rel).name
            break

    p = Path(raw)
    if p.is_absolute():
        if p.is_file():
            return p
        # Fall through to basename lookup if staged on Kaggle
    else:
        search_bases = ([spec_dir] if spec_dir is not None else []) + [ROOT, inputs_dir]
        if not env_inputs:
            search_bases.append(OUT)
        for base in search_bases:
            cand = base / raw
            if cand.is_file():
                return cand

    bname = p.name
    if spec_dir is not None and (spec_dir / bname).is_file():
        return spec_dir / bname

    k_root = kaggle_input_root if kaggle_input_root is not None else Path("/kaggle/input")
    if k_root.is_dir():
        pattern = os.path.join(glob.escape(str(k_root)), "**", glob.escape(bname))
        hits = [Path(h) for h in sorted(glob.glob(pattern, recursive=True)) if Path(h).is_file()]
        uniq = sorted({Path(os.path.realpath(h)) for h in hits})
        if len(uniq) == 1:
            return uniq[0]
        if len(uniq) > 1:
            raise RuntimeError(f"extra_forward: ambiguous Kaggle checkpoint basename {bname!r}: {uniq}")
    return None


def load_and_validate_spec(spec_path: str | Path) -> dict[str, Any]:
    """Load and strictly validate an `extra_forward_spec/v1` JSON artifact."""
    p = Path(spec_path)
    if not p.is_file():
        raise FileNotFoundError(f"extra_forward_spec not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"extra_forward_spec {p} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"extra_forward_spec {p} must be a JSON object")
    sv = str(raw.get("schema_version", ""))
    if sv != SCHEMA_VERSION:
        raise ValueError(f"unsupported extra_forward_spec schema_version {sv!r} (expected {SCHEMA_VERSION!r})")
    name = str(raw.get("name", "")).strip()
    if not name:
        raise ValueError(f"extra_forward_spec {p} requires non-empty 'name'")

    target = str(raw.get("target", "glacier_slot"))
    if target not in VALID_TARGETS:
        raise ValueError(f"unsupported target {target!r} (expected one of {VALID_TARGETS})")
    strict_cv2_std_lock = bool(raw.get("strict_cv2_std_lock", False))
    null_ce_policy = str(raw.get("null_ce_policy", "merge204060"))
    if null_ce_policy not in VALID_NULL_CE_POLICIES:
        raise ValueError(f"unsupported null_ce_policy {null_ce_policy!r} (expected one of {VALID_NULL_CE_POLICIES})")
    max_spectra = int(raw.get("max_spectra", 16))
    if not (1 <= max_spectra <= 64):
        raise ValueError(f"max_spectra={max_spectra} out of range [1, 64]")

    vlock = raw.get("variance_lock") or {}
    if not isinstance(vlock, Mapping):
        raise ValueError("variance_lock must be a JSON object")
    if float(vlock.get("std_ratio", 1.0)) != 1.0:
        raise ValueError(f"variance_lock.std_ratio must be 1.0, got {vlock.get('std_ratio')!r}")
    if float(vlock.get("prior_shrinkage_pct", 0.0)) != 0.0:
        raise ValueError(f"variance_lock.prior_shrinkage_pct must be 0.0, got {vlock.get('prior_shrinkage_pct')!r}")

    raw_models = raw.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError("extra_forward_spec requires non-empty 'models' list")
    models: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in raw_models:
        if not isinstance(entry, Mapping):
            raise ValueError("each entry in 'models' must be a JSON object")
        mid = str(entry.get("id", "")).strip()
        if not mid or mid in seen_ids:
            raise ValueError(f"duplicate or empty model id {mid!r}")
        seen_ids.add(mid)
        fam = str(entry.get("family", "")).strip()
        if fam not in VALID_FAMILIES:
            raise ValueError(f"model {mid!r}: unsupported family {fam!r} (one of {VALID_FAMILIES})")
        ckpt = str(entry.get("checkpoint", "")).strip()
        if not ckpt:
            raise ValueError(f"model {mid!r}: missing 'checkpoint'")
        metric_raw = entry.get("metric")
        metric = None if metric_raw is None else str(metric_raw).strip()
        if metric is not None and metric not in FAMILY_VALID_METRICS[fam]:
            raise ValueError(f"model {mid!r}: metric {metric!r} invalid for family {fam!r} ({FAMILY_VALID_METRICS[fam]})")
        sha_raw = entry.get("sha256")
        sha = None if not sha_raw else str(sha_raw).strip().lower()
        if sha is not None and (len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
            raise ValueError(f"model {mid!r}: invalid sha256 {sha_raw!r}")
        bs = int(entry.get("batch_size", 64))
        if not (1 <= bs <= 512):
            raise ValueError(f"model {mid!r}: batch_size={bs} out of range [1, 512]")
        models.append({
            "id": mid,
            "family": fam,
            "checkpoint": ckpt,
            "sha256": sha,
            "metric": metric,
            "batch_size": bs,
        })

    routing = raw.get("adduct_routing")
    if not isinstance(routing, Mapping):
        raise ValueError("extra_forward_spec requires 'adduct_routing' object")
    rmode = str(routing.get("mode", ""))
    if rmode != "blind_query_scan_adducts":
        raise ValueError(f"adduct_routing.mode must be 'blind_query_scan_adducts', got {rmode!r}")
    raw_rules = routing.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError("adduct_routing.rules must be a non-empty list")
    rules: list[dict[str, Any]] = []
    for r in raw_rules:
        if not isinstance(r, Mapping):
            raise ValueError("each rule in adduct_routing.rules must be an object")
        pred = str(r.get("when", "")).strip()
        if pred not in VALID_PREDICATES:
            raise ValueError(f"unsupported routing predicate {pred!r} (expected one of {VALID_PREDICATES})")
        wmap_raw = r.get("weights")
        if not isinstance(wmap_raw, Mapping):
            raise ValueError(f"rule {pred!r}: 'weights' must be an object")
        wmap: dict[str, float] = {}
        for k_id, w_val in wmap_raw.items():
            ks = str(k_id)
            if ks not in seen_ids:
                raise ValueError(f"rule {pred!r}: unknown model id {ks!r} (not in models {sorted(seen_ids)})")
            if isinstance(w_val, bool):
                raise ValueError(f"rule {pred!r}: bool weight forbidden for {ks!r}")
            wf = float(w_val)
            if not np.isfinite(wf) or wf < 0.0 or wf >= 1.0:
                raise ValueError(f"rule {pred!r}: weight for {ks!r} must be finite in [0.0, 1.0), got {w_val!r}")
            if wf > 0.0:
                wmap[ks] = wf
        if sum(wmap.values()) >= 1.0:
            raise ValueError(f"rule {pred!r}: sum of weights {sum(wmap.values()):.4f} >= 1.0")
        rules.append({"when": pred, "weights": wmap})

    return {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "spec_path": str(p),
        "spec_sha256": _file_sha256(p),
        "target": target,
        "strict_cv2_std_lock": strict_cv2_std_lock,
        "null_ce_policy": null_ce_policy,
        "max_spectra": max_spectra,
        "models": models,
        "adduct_routing": {"mode": rmode, "rules": rules},
    }


def compute_blind_adduct_predicates(
    molecules: Sequence[str],
    query_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, np.ndarray]:
    """Compute strictly blind query-scan adduct routing predicates (ZERO candidate/truth info!)."""
    n = len(molecules)
    has_scan = np.zeros(n, dtype=bool)
    has_nak = np.zeros(n, dtype=bool)
    has_fa = np.zeros(n, dtype=bool)
    has_cl = np.zeros(n, dtype=bool)
    for mi, mid in enumerate(molecules):
        specs = query_by_mol.get(str(mid))
        if not specs:
            continue
        has_scan[mi] = True
        for sp in specs:
            ad_raw = str(sp.get("adduct") or "").strip()
            if ad_raw in NAK_ADDUCT_STRS:
                has_nak[mi] = True
            if ad_raw in FORMATE_STRS:
                has_fa[mi] = True
            if ad_raw in CL_STRS:
                has_cl[mi] = True
    non_nak = has_scan & (~has_nak)
    non_nak_no_fa = non_nak & (~has_fa)
    return {
        "has_na_k": has_nak,
        "non_nak": non_nak,
        "has_formate": has_fa,
        "has_cl": has_cl,
        "non_nak_no_fa": non_nak_no_fa,
        "other_non_nak": non_nak_no_fa,
        "all": has_scan,
    }


def compute_routed_weight_vectors(
    spec: Mapping[str, Any],
    predicates: Mapping[str, np.ndarray],
    n_mol: int,
) -> dict[str, np.ndarray]:
    """Evaluate declarative `adduct_routing.rules` into per-model weight vectors `(n_mol,)`.

    Raises ValueError if any molecule's total extra-forward weight reaches or exceeds `1.0`.
    """
    w_by_model = {m["id"]: np.zeros(n_mol, dtype=np.float64) for m in spec["models"]}
    for rule in spec["adduct_routing"]["rules"]:
        pmask = np.asarray(predicates[rule["when"]], dtype=bool)
        if not pmask.any():
            continue
        for mid, wv in rule["weights"].items():
            w_by_model[mid][pmask] += float(wv)
    tot = np.zeros(n_mol, dtype=np.float64)
    for mid, vec in w_by_model.items():
        if float(np.min(vec)) < 0.0:
            raise ValueError(f"Negative weight produced for model {mid!r}")
        tot += vec
    if n_mol > 0 and float(np.max(tot)) >= 1.0 - 1e-12:
        bad = int(np.argmax(tot))
        raise ValueError(f"Molecule {bad} summed extra_forward weight {tot[bad]:.6f} >= 1.0")
    return w_by_model


def _blend_multichannel_core(
    base_short: np.ndarray,
    scores_by_model: Mapping[str, np.ndarray],
    weights_by_model: Mapping[str, np.ndarray],
    sl_mol: np.ndarray,
    n_mol: int,
    *,
    allow_backfill: bool,
    label: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Shared variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) per-molecule multi-channel blend."""
    out = np.asarray(base_short, dtype=np.float64).copy()
    n_short = len(out)
    active_mol_mask = np.zeros(n_mol, dtype=bool)
    stats: dict[str, Any] = {
        "target": label,
        "n_blended": 0,
        "n_backfilled": 0,
        "n_skipped_unrouted": 0,
        "n_skipped_other": 0,
        "mean_std_ratio": 1.0,
        "max_abs_std_ratio_err": 0.0,
        "max_std_err": 0.0,
        "max_mean_err": 0.0,
        "prior_shrinkage_pct": 0.0,
    }
    if n_short == 0 or not scores_by_model:
        return out, active_mol_mask, stats

    model_ids = [m_id for m_id in weights_by_model if m_id in scores_by_model]
    arrs = {m_id: np.asarray(scores_by_model[m_id], dtype=np.float64) for m_id in model_ids}
    wvecs = {m_id: np.asarray(weights_by_model[m_id], dtype=np.float64) for m_id in model_ids}
    for m_id, a in arrs.items():
        if len(a) != n_short:
            raise ValueError(f"extra_forward {m_id!r} score length {len(a)} != shortlist length {n_short}")

    m_arr = np.asarray(sl_mol, dtype=np.int64)
    order = np.argsort(m_arr, kind="mergesort")
    m_sorted = m_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    std_ratios: list[float] = []
    for mi in range(n_mol):
        active_m: list[tuple[str, float]] = []
        w_sum = 0.0
        for m_id in model_ids:
            wi = float(wvecs[m_id][mi])
            if wi < 0.0:
                raise ValueError(f"Negative weight {wi} forbidden on model {m_id!r}")
            if wi > 0.0:
                active_m.append((m_id, wi))
                w_sum += wi
        if not active_m or w_sum <= 0.0:
            stats["n_skipped_unrouted"] += 1
            continue
        if w_sum >= 1.0:
            raise ValueError(f"Sum of extra_forward weights {w_sum:.6f} >= 1.0 on mol {mi}")

        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            stats["n_skipped_other"] += 1
            continue
        rows = order[a:b]

        valid_ch: list[tuple[np.ndarray, float, np.ndarray]] = []
        w_valid = 0.0
        for m_id, wi in active_m:
            av = arrs[m_id][rows]
            af = np.isfinite(av)
            if int(af.sum()) < 2:
                continue
            if float(np.nanstd(av)) <= 1e-12:
                continue
            a_fill = np.where(af, av, float(np.nanmin(av[af])))
            valid_ch.append((_zscore_1d(a_fill), wi, av))
            w_valid += wi
        if not valid_ch or w_valid <= 0.0:
            stats["n_skipped_other"] += 1
            continue

        bv = out[rows]
        bf = np.isfinite(bv)
        has_b = (int(bf.sum()) >= 2) and (float(np.nanstd(bv)) > 1e-12)
        if has_b:
            mu_b = float(np.nanmean(bv))
            sd_b = float(np.nanstd(bv))
            b_fill = np.where(bf, bv, float(np.nanmin(bv[bf])))
            comb = max(0.0, 1.0 - w_valid) * _zscore_1d(b_fill)
            for za, wi, _ in valid_ch:
                comb = comb + wi * za
            sd_c = float(np.std(comb))
            if sd_c <= 1e-12:
                stats["n_skipped_other"] += 1
                continue
            nv = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
            out[rows] = nv
            active_mol_mask[mi] = True
            sd_new = float(np.std(nv))
            ratio = sd_new / sd_b
            std_ratios.append(ratio)
            stats["n_blended"] += 1
            stats["max_abs_std_ratio_err"] = max(stats["max_abs_std_ratio_err"], abs(ratio - 1.0))
            stats["max_std_err"] = max(stats["max_std_err"], abs(sd_new - sd_b))
            stats["max_mean_err"] = max(stats["max_mean_err"], abs(float(np.mean(nv)) - mu_b))
        elif allow_backfill:
            ref_av = valid_ch[0][2]
            mu_r = float(np.nanmean(ref_av))
            sd_r = float(np.nanstd(ref_av))
            comb = np.zeros(len(rows), dtype=np.float64)
            for za, wi, _ in valid_ch:
                comb = comb + (wi / w_valid) * za
            sd_c = float(np.std(comb))
            if sd_c <= 1e-12:
                stats["n_skipped_other"] += 1
                continue
            out[rows] = mu_r + (comb - float(np.mean(comb))) * (sd_r / sd_c)
            active_mol_mask[mi] = True
            stats["n_backfilled"] += 1
        else:
            stats["n_skipped_other"] += 1

    if stats["max_abs_std_ratio_err"] >= 1e-10:
        raise AssertionError(f"extra_forward {label} variance lock broken: {stats['max_abs_std_ratio_err']}")
    if std_ratios:
        stats["mean_std_ratio"] = float(np.mean(std_ratios))
    return out, active_mol_mask, stats


def blend_extra_forward_into_glacier_slot(
    glacier_short: np.ndarray,
    scores_by_model: Mapping[str, np.ndarray],
    weights_by_model: Mapping[str, np.ndarray],
    sl_mol: np.ndarray,
    n_mol: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Blend extra forward channels STRICTLY INSIDE `combiner_v2`'s `glacier` slot (`stdR == 1.0`,
    preserving `100.00%` of `FLARE v1+v2` & `ens4` weights and `0%` prior shrinkage)."""
    return _blend_multichannel_core(
        glacier_short, scores_by_model, weights_by_model, sl_mol, n_mol,
        allow_backfill=True, label="glacier_slot",
    )


def blend_extra_forward_into_combiner_v2(
    cv2_short: np.ndarray,
    scores_by_model: Mapping[str, np.ndarray],
    weights_by_model: Mapping[str, np.ndarray],
    sl_mol: np.ndarray,
    n_mol: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Blend extra forward channels onto post-`combiner_v2` spectral scores (`stdR == 1.0`, `0%` prior shrinkage)."""
    return _blend_multichannel_core(
        cv2_short, scores_by_model, weights_by_model, sl_mol, n_mol,
        allow_backfill=False, label="combiner_v2",
    )


def _score_family_fiora_g3(
    ckpt_path: Path,
    active_smiles: list[str],
    active_mol_ids: list[str],
    query_by_mol: dict[str, list[dict[str, Any]]],
    *,
    metric: str | None,
    batch_size: int,
    n_proc: int,
    null_ce_policy: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from pipeline.fiora_g3.prod_scorer import _score_active_rows

    return _score_active_rows(
        ckpt_path,
        active_smiles,
        active_mol_ids,
        query_by_mol,
        metric=metric,
        batch_size=batch_size,
        n_proc=n_proc,
        null_ce_policy=null_ce_policy,
    )


def _score_family_ringexo_v4(
    ckpt_path: Path,
    active_smiles: list[str],
    active_mol_ids: list[str],
    query_by_mol: dict[str, list[dict[str, Any]]],
    *,
    metric: str | None,
    batch_size: int,
    n_proc: int,
    null_ce_policy: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Score active rows using `pipeline.ringexo_fwd.infer` (single OR `ringexo_v4_ensemble_v1`, 1x shared feat, T4-safe FP32)."""
    from pipeline.ringexo_fwd.featurizer import strip_stereo as rx_strip_stereo
    from pipeline.ringexo_fwd.infer import (
        VALID_METRICS as RX_VALID_METRICS,
        featurize_smiles_map as rx_feat_map,
        load_ringexo_bundle,
        score_ringexo_bundle_queries,
    )

    n_rows = len(active_smiles)
    if n_rows == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32), {
            "metric": metric or "entropy", "device": "none", "n_gpus": 0, "use_amp_bf16": False, "shared_featurization": True,
        }

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_amp_bf16 = bool(n_gpus >= 1 and all(cuda_bf16_native_supported(g) for g in range(n_gpus)))
    uniq_mols = sorted(set(active_mol_ids))

    if n_gpus >= 2 and len(uniq_mols) >= 2:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and raw.get("format") == "ringexo_v4_ensemble_v1":
            members = raw.get("members") or ()
            max_frags = max(int((m.get("config") or {}).get("max_frags", 416)) for m in members)
            max_rings = max(int((m.get("config") or {}).get("max_rings", 24)) for m in members)
            n_members, is_ens, bfmt = len(members), True, "ringexo_v4_ensemble_v1"
        else:
            cfg = (raw.get("config") or {}) if isinstance(raw, dict) else {}
            max_frags, max_rings = int(cfg.get("max_frags", 416)), int(cfg.get("max_rings", 24))
            n_members, is_ens, bfmt = 1, False, "ringexo_v4_single_v1"
        dm = str(raw.get("default_metric", "nl_hybrid")) if isinstance(raw, dict) else "nl_hybrid"
        resolved_metric = str(metric or dm)
        if resolved_metric not in RX_VALID_METRICS:
            raise ValueError(f"ringexo_v4 metric {resolved_metric!r} not in {RX_VALID_METRICS}")
        del raw

        need = sorted({c for c in (rx_strip_stereo(s) for s in active_smiles) if c is not None})
        shared_gmap = rx_feat_map(need, n_proc=max(1, int(n_proc)), max_frags=max_frags, max_rings=max_rings) if need else {}
        shards = [set(uniq_mols[g::n_gpus]) for g in range(n_gpus)]
        out_val = np.zeros(n_rows, dtype=np.float64)
        out_cnt = np.zeros(n_rows, dtype=np.int32)

        def _worker(g_idx: int) -> tuple[list[int], dict[str, np.ndarray]]:
            mset = shards[g_idx]
            idxs = [i for i, m in enumerate(active_mol_ids) if m in mset]
            if not idxs:
                return idxs, {resolved_metric: np.zeros(0, dtype=np.float64), "n_scored_spectra": np.zeros(0, dtype=np.int32)}
            dev = torch.device(f"cuda:{g_idx}")
            handle = load_ringexo_bundle(ckpt_path, device=dev)
            sub_q = {m: query_by_mol[m] for m in mset if m in query_by_mol}
            res = score_ringexo_bundle_queries(
                handle,
                [active_smiles[i] for i in idxs],
                [active_mol_ids[i] for i in idxs],
                sub_q,
                device=dev,
                batch_size=int(batch_size),
                n_proc=1,
                graph_cache=shared_gmap,
                use_amp=use_amp_bf16,
                null_ce_policy=null_ce_policy,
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
            "metric": resolved_metric,
            "bundle_format": bfmt,
            "shared_featurization": True,
            "device": f"cuda:0..{n_gpus - 1}",
            "n_gpus": n_gpus,
            "use_amp_bf16": use_amp_bf16,
            "n_members": n_members,
            "is_ensemble": is_ens,
        }

    dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    handle = load_ringexo_bundle(ckpt_path, device=dev)
    resolved_metric = str(metric or getattr(handle, "default_metric", "nl_hybrid"))
    if resolved_metric not in RX_VALID_METRICS:
        raise ValueError(f"ringexo_v4 metric {resolved_metric!r} not in {RX_VALID_METRICS}")
    res = score_ringexo_bundle_queries(
        handle,
        active_smiles,
        active_mol_ids,
        query_by_mol,
        device=dev,
        batch_size=int(batch_size),
        n_proc=max(1, int(n_proc)),
        use_amp=use_amp_bf16,
        null_ce_policy=null_ce_policy,
    )
    n_members = len(handle.models)
    is_ens = bool(handle.is_ensemble)
    del handle
    if n_gpus >= 1:
        torch.cuda.empty_cache()
    return res[resolved_metric].astype(np.float64), res["n_scored_spectra"].astype(np.int32), {
        "metric": resolved_metric,
        "bundle_format": "ringexo_v4_ensemble_v1" if is_ens else "ringexo_v4_single_v1",
        "shared_featurization": True,
        "device": str(dev),
        "n_gpus": n_gpus,
        "use_amp_bf16": use_amp_bf16,
        "n_members": n_members,
        "is_ensemble": is_ens,
    }


def _score_family_subdag_v5(
    ckpt_path: Path,
    active_smiles: list[str],
    active_mol_ids: list[str],
    query_by_mol: dict[str, list[dict[str, Any]]],
    *,
    metric: str | None,
    batch_size: int,
    n_proc: int,
    null_ce_policy: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Score active rows via `pipeline.subdag_fwd.prod_scorer.score_queries_subdag`
    (single OR `subdag_v5_ensemble_v1`, 1x pre-thread-pool shared featurization, T4-safe native FP32)."""
    from pipeline.subdag_fwd.prod_scorer import score_queries_subdag

    subdag_null_ce = "native" if str(null_ce_policy) == "null_emb" else str(null_ce_policy)
    vals, cnts, dev_info = score_queries_subdag(
        ckpt_path,
        active_mol_ids,
        active_smiles,
        query_by_mol,
        metric=metric,
        batch_size=int(batch_size),
        n_proc=max(1, int(n_proc)),
        null_ce_policy=subdag_null_ce,
    )
    return vals.astype(np.float64), cnts.astype(np.int32), dev_info


_FAMILY_SCORERS: dict[str, Callable[..., tuple[np.ndarray, np.ndarray, dict[str, Any]]]] = {
    "fiora_g3": _score_family_fiora_g3,
    "ringexo_v4": _score_family_ringexo_v4,
    "subdag_v5": _score_family_subdag_v5,
}


def score_shortlist_extra_forward(
    *,
    candidates: Path,
    spectra: Path,
    molecules: Sequence[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray,
    smiles_loader: Callable[[Path, np.ndarray], np.ndarray],
    spec_path: str | Path,
    processes: int | None = None,
    model_cache: dict[str, Any] | None = None,
    kaggle_input_root: Path | None = None,
) -> dict[str, Any]:
    """Score routed shortlist rows for every active model declared in `extra_forward_spec/v1`.

    Performs strictly blind query-scan adduct routing BEFORE loading/scoring any model so zero
    redundant featurization or inference runs on molecules with routed weight `0.0`.
    """
    t0 = time.time()
    spec_p = Path(spec_path)
    spec = load_and_validate_spec(spec_p)

    short = np.asarray(short, dtype=np.int64)
    n_short = int(len(short))
    n_mol = int(len(molecules))
    max_spectra = int(spec["max_spectra"])
    null_ce_policy = str(spec["null_ce_policy"])

    cache_key = ("extra_forward_query_by_mol", str(Path(spectra)), max_spectra)
    if model_cache is not None and cache_key in model_cache:
        query_by_mol = model_cache[cache_key]
    else:
        query_by_mol = _load_query_spectra_by_mol(Path(spectra), molecules, max_spectra=max_spectra)
        if model_cache is not None:
            model_cache[cache_key] = query_by_mol

    predicates = compute_blind_adduct_predicates(molecules, query_by_mol)
    weights_by_model = compute_routed_weight_vectors(spec, predicates, n_mol)
    sl_mol = np.asarray(mol, dtype=np.int64)[short]
    cand_pq = candidates / "candidates.parquet" if Path(candidates).is_dir() else Path(candidates)
    n_proc = min(4, max(1, int(processes or 4)))

    # Lazily load shortlist SMILES once ONLY for the union of active shortlist positions
    union_mol_active = np.zeros(n_mol, dtype=bool)
    for wv in weights_by_model.values():
        union_mol_active |= wv > 0.0
    union_pos = np.flatnonzero(union_mol_active[sl_mol]) if n_short > 0 else np.zeros(0, dtype=np.int64)
    pos_to_smi: dict[int, str] = {}
    if len(union_pos) > 0:
        row_idx = np.asarray(rows, dtype=np.int64)[short[union_pos]]
        sort_ord = np.argsort(row_idx, kind="mergesort")
        sorted_smis = smiles_loader(cand_pq, row_idx[sort_ord])
        smis_arr = np.empty(len(union_pos), dtype=object)
        smis_arr[sort_ord] = sorted_smis
        for p_idx, s_val in zip(union_pos.tolist(), smis_arr.tolist()):
            pos_to_smi[int(p_idx)] = str(s_val) if s_val is not None else ""

    scores_by_model: dict[str, np.ndarray] = {}
    model_infos: dict[str, dict[str, Any]] = {}

    for mcfg in spec["models"]:
        mid = str(mcfg["id"])
        fam = str(mcfg["family"])
        wvec = weights_by_model[mid]
        active_mols_mask = wvec > 0.0
        n_active_mols = int(active_mols_mask.sum())
        active_pos = np.flatnonzero(active_mols_mask[sl_mol]) if (n_short > 0 and n_active_mols > 0) else np.zeros(0, dtype=np.int64)
        short_scores = np.full(n_short, np.nan, dtype=np.float64)

        ckpt_resolved = resolve_checkpoint_path(
            mcfg["checkpoint"], spec_dir=spec_p.parent, kaggle_input_root=kaggle_input_root,
        )
        if ckpt_resolved is None or not ckpt_resolved.is_file():
            raise FileNotFoundError(
                f"extra_forward {mid!r} ({fam}) checkpoint not found: {mcfg['checkpoint']}"
            )
        actual_sha = _file_sha256(ckpt_resolved)
        if mcfg["sha256"] and actual_sha != mcfg["sha256"]:
            raise ValueError(
                f"extra_forward {mid!r} SHA-256 mismatch on {ckpt_resolved}: got {actual_sha}, expected {mcfg['sha256']}"
            )
        if len(active_pos) == 0:
            scores_by_model[mid] = short_scores
            model_infos[mid] = {
                "family": fam,
                "active": False,
                "n_active_mols": n_active_mols,
                "n_active_rows": 0,
                "n_scored_rows": 0,
                "checkpoint": str(ckpt_resolved),
                "checkpoint_sha256": actual_sha,
                "metric": mcfg["metric"],
                "device": "none",
                "seconds": 0.0,
            }
            continue

        t_m = time.time()
        act_smis = [pos_to_smi[int(p)] for p in active_pos.tolist()]
        act_mids = [str(molecules[int(sl_mol[p])]) for p in active_pos.tolist()]
        scorer_fn = _FAMILY_SCORERS[fam]
        vals_act, cnt_act, dev_info = scorer_fn(
            ckpt_resolved,
            act_smis,
            act_mids,
            query_by_mol,
            metric=mcfg["metric"],
            batch_size=int(mcfg["batch_size"]),
            n_proc=n_proc,
            null_ce_policy=null_ce_policy,
        )
        scored_mask = cnt_act > 0
        short_scores[active_pos[scored_mask]] = vals_act[scored_mask]
        scores_by_model[mid] = short_scores
        model_infos[mid] = {
            "family": fam,
            "active": True,
            "n_active_mols": n_active_mols,
            "n_active_rows": int(len(active_pos)),
            "n_scored_rows": int(scored_mask.sum()),
            "checkpoint": str(ckpt_resolved),
            "checkpoint_sha256": actual_sha,
            **dev_info,
            "seconds": round(time.time() - t_m, 2),
        }

    return {
        "spec": spec,
        "target": str(spec["target"]),
        "strict_cv2_std_lock": bool(spec["strict_cv2_std_lock"]),
        "scores_by_model": scores_by_model,
        "weights_by_model": weights_by_model,
        "info": {
            "schema_version": SCHEMA_VERSION,
            "name": str(spec["name"]),
            "spec_path": str(spec_p),
            "spec_sha256": str(spec["spec_sha256"]),
            "target": str(spec["target"]),
            "strict_cv2_std_lock": bool(spec["strict_cv2_std_lock"]),
            "null_ce_policy": null_ce_policy,
            "max_spectra": max_spectra,
            "n_mols": n_mol,
            "n_shortlist_rows": n_short,
            "predicate_counts": {k: int(v.sum()) for k, v in predicates.items()},
            "models": model_infos,
            "seconds": round(time.time() - t0, 2),
        },
    }
