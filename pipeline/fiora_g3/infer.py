"""Clean inference, `merge204060` null-CE support, `weights_only=True` 50/50 ensemble bundle,
and `mass_vnp` (`w30a U3_B2_bio`) / zero-shot `TIMS Bench 17` GPU/CPU scoring for FIORA-Graphormer v3.

All checkpoints and ensemble bundles load strictly with `torch.load(..., weights_only=True)`.
Zero CASMI / `sealed_1_3` / `final_slice_t1` paths are ever accepted.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.fiora_g3.chemistry import MolCleavageGraphV3, strip_stereo  # noqa: E402
from pipeline.fiora_g3.model import FioraG3Config, FioraG3Model, load_checkpoint  # noqa: E402
from pipeline.fiora_g3.scoring import featurize_smiles_map, score_candidate_queries  # noqa: E402

ENSEMBLE_FORMAT = "fiora_g3_ensemble_v1"
SINGLE_FORMAT = "fiora_g3_single_v1"
ENSEMBLE_SCHEMA_VERSION = "fiora_g3_ensemble/v1"
VALID_COMBINE_MODES: tuple[str, ...] = ("raw_mean",)
VALID_METRICS: tuple[str, ...] = ("hybrid", "entropy", "cosine")
DEFAULT_METRIC = "hybrid"
VALID_NULL_CE_POLICIES: tuple[str, ...] = ("native", "stepped204060", "merge204060")
DEFAULT_NULL_CE_POLICY = "merge204060"


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _guard(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, path)


def _write_json_atomic(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class FioraG3BundleHandle:
    """Loaded single-checkpoint or multi-member `fiora_g3_ensemble_v1` inference handle."""

    models: list[FioraG3Model]
    weights: list[float]
    member_names: list[str]
    combine: str
    max_frags: int
    max_spd: int
    is_ensemble: bool
    meta: dict[str, Any]
    default_metric: str = DEFAULT_METRIC
    default_metric_explicit: bool = False


def build_fiora_g3_ensemble_bundle(
    member_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    member_names: Sequence[str] | None = None,
    weights: Sequence[float] | None = None,
    combine: str = "raw_mean",
    default_metric: str | None = None,
    use_ema: bool = True,
    manifest_out: str | Path | None = None,
) -> dict[str, Any]:
    """Pack 2+ `FIORA-Graphormer v3` EMA checkpoints into one lossless `weights_only=True` `.pt` bundle."""
    paths = [Path(p) for p in member_paths]
    if len(paths) < 2:
        raise ValueError(f"Ensemble requires >= 2 members, got {len(paths)}")
    if combine not in VALID_COMBINE_MODES:
        raise ValueError(f"combine must be one of {VALID_COMBINE_MODES}, got {combine!r}")
    if default_metric is not None and str(default_metric) not in VALID_METRICS:
        raise ValueError(f"default_metric must be one of {VALID_METRICS}, got {default_metric!r}")

    raw_w = [1.0 / len(paths)] * len(paths) if weights is None else [float(x) for x in weights]
    if len(raw_w) != len(paths) or any((not math.isfinite(x)) or x < 0.0 for x in raw_w) or sum(raw_w) <= 0.0:
        raise ValueError(f"Invalid member weights: {raw_w}")
    w_sum = sum(raw_w)
    norm_w = [x / w_sum for x in raw_w]

    names = [str(n) for n in member_names] if member_names is not None else [p.stem for p in paths]
    if len(names) != len(paths):
        raise ValueError(f"len(member_names)={len(names)} != len(members)={len(paths)}")

    members_payload: list[dict[str, Any]] = []
    member_shas: list[str] = []
    member_summary: list[dict[str, Any]] = []
    max_frags = 0
    max_spd = 0

    for p, nm, w in zip(paths, names, norm_w):
        if not p.is_file():
            raise FileNotFoundError(f"Member checkpoint not found: {p}")
        sha = _sha256_file(p)
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and ckpt.get("format") == ENSEMBLE_FORMAT:
            raise ValueError(f"Refusing to nest ensemble inside ensemble: {p}")
        if not isinstance(ckpt, dict) or "config" not in ckpt:
            raise ValueError(f"Invalid FIORA-G3 single checkpoint: {p}")

        cfg_dict = dict(ckpt["config"])
        cfg = FioraG3Config(**cfg_dict)
        sd_key = "ema_state_dict" if (use_ema and ckpt.get("ema_state_dict") is not None) else "state_dict"
        raw_sd = ckpt[sd_key]

        # Strict structural compatibility + tensor finiteness check
        probe = FioraG3Model(cfg)
        probe.load_state_dict(raw_sd, strict=True)
        del probe

        clean_sd: dict[str, torch.Tensor] = {}
        n_params = 0
        for k, v in raw_sd.items():
            t = v.detach().cpu().contiguous()
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite parameter {k!r} in {p}")
            clean_sd[str(k)] = t
            n_params += int(t.numel())

        max_frags = max(max_frags, int(cfg.max_frags))
        max_spd = max(max_spd, int(cfg.max_spd))
        member_shas.append(sha)
        members_payload.append({
            "name": nm,
            "config": cfg_dict,
            "state_dict": clean_sd,
            "source_sha256": sha,
            "source_filename": p.name,
            "source_state_key": sd_key,
            "n_params": n_params,
        })
        member_summary.append({
            "name": nm,
            "source_path": str(p),
            "source_size_bytes": int(p.stat().st_size),
            "source_sha256": sha,
            "source_state_key": sd_key,
            "weight": w,
            "n_params": n_params,
            "max_frags": int(cfg.max_frags),
            "max_spd": int(cfg.max_spd),
            "epoch": (ckpt.get("meta") or {}).get("epoch"),
            "global_step": (ckpt.get("meta") or {}).get("global_step"),
        })

    built_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload: dict[str, Any] = {
        "format": ENSEMBLE_FORMAT,
        "schema_version": ENSEMBLE_SCHEMA_VERSION,
        "combine": str(combine),
        "weights": list(norm_w),
        "max_frags": int(max_frags),
        "max_spd": int(max_spd),
        "member_names": list(names),
        "member_sha256s": list(member_shas),
        "members": members_payload,
        "meta": {
            "builder": "pipeline/fiora_g3/infer.py",
            "built_utc": built_utc,
            "n_members": len(members_payload),
            "combine": str(combine),
            "weights": list(norm_w),
            "member_names": list(names),
            "member_sha256s": list(member_shas),
        },
    }
    if default_metric is not None:
        payload["default_metric"] = str(default_metric)
        payload["meta"]["default_metric"] = str(default_metric)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out)

    # Bit-exact `weights_only=True` reload verification
    reloaded = torch.load(out, map_location="cpu", weights_only=True)
    assert reloaded.get("format") == ENSEMBLE_FORMAT
    assert len(reloaded.get("members", [])) == len(members_payload)
    for m_orig, m_rel in zip(members_payload, reloaded["members"]):
        assert set(m_orig["state_dict"].keys()) == set(m_rel["state_dict"].keys())
        for k, t_orig in m_orig["state_dict"].items():
            assert torch.equal(t_orig, m_rel["state_dict"][k]), f"Roundtrip mismatch on {m_orig['name']}:{k}"

    manifest = {
        "format": ENSEMBLE_FORMAT,
        "schema_version": ENSEMBLE_SCHEMA_VERSION,
        "built_utc": built_utc,
        "bundle_path": str(out),
        "bundle_size_bytes": int(out.stat().st_size),
        "bundle_sha256": _sha256_file(out),
        "combine": str(combine),
        "default_metric": str(default_metric) if default_metric is not None else DEFAULT_METRIC,
        "weights": list(norm_w),
        "max_frags": int(max_frags),
        "max_spd": int(max_spd),
        "weights_only_roundtrip_exact": True,
        "members": member_summary,
    }
    if manifest_out is not None:
        _write_json_atomic(manifest, Path(manifest_out))
    return manifest


def _resolve_raw_default_metric(raw: Any, path: Path) -> tuple[str, bool]:
    """Read optional `default_metric` metadata from a checkpoint/bundle, defaulting strictly to `hybrid`."""
    raw_dm = raw.get("default_metric") if isinstance(raw, dict) else None
    if raw_dm is None:
        return DEFAULT_METRIC, False
    dm = str(raw_dm)
    if dm not in VALID_METRICS:
        raise ValueError(f"Unsupported default_metric={dm!r} in {path}; expected one of {VALID_METRICS}")
    return dm, True


def load_fiora_g3_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> FioraG3BundleHandle:
    """Load either a single `FioraG3Model` checkpoint OR a `fiora_g3_ensemble_v1` bundle (`weights_only=True`)."""
    p = Path(path)
    raw = torch.load(p, map_location="cpu", weights_only=True)
    default_metric, default_metric_explicit = _resolve_raw_default_metric(raw, p)
    if isinstance(raw, dict) and raw.get("format") == ENSEMBLE_FORMAT:
        members = raw.get("members") or []
        if len(members) < 2:
            raise ValueError(f"Ensemble bundle {p} must have >= 2 members")
        weights = [float(x) for x in raw.get("weights", [1.0 / len(members)] * len(members))]
        w_sum = sum(weights)
        if len(weights) != len(members) or w_sum <= 0.0:
            raise ValueError(f"Invalid weights in ensemble bundle {p}: {weights}")
        weights = [w / w_sum for w in weights]
        combine = str(raw.get("combine", "raw_mean"))
        if combine not in VALID_COMBINE_MODES:
            raise ValueError(f"Unsupported combine={combine!r} in {p}")
        models: list[FioraG3Model] = []
        names: list[str] = []
        max_frags, max_spd = 0, 0
        for m in members:
            cfg = FioraG3Config(**dict(m["config"]))
            mdl = FioraG3Model(cfg)
            mdl.load_state_dict(m["state_dict"], strict=True)
            mdl.to(device).eval()
            models.append(mdl)
            names.append(str(m.get("name", f"member_{len(models)}")))
            max_frags = max(max_frags, int(cfg.max_frags))
            max_spd = max(max_spd, int(cfg.max_spd))
        return FioraG3BundleHandle(
            models=models,
            weights=weights,
            member_names=names,
            combine=combine,
            max_frags=max_frags,
            max_spd=max_spd,
            is_ensemble=True,
            meta=dict(raw.get("meta", {})),
            default_metric=default_metric,
            default_metric_explicit=default_metric_explicit,
        )

    mdl, meta = load_checkpoint(p, device=device, use_ema=use_ema)
    return FioraG3BundleHandle(
        models=[mdl],
        weights=[1.0],
        member_names=[p.stem],
        combine="raw_mean",
        max_frags=int(mdl.cfg.max_frags),
        max_spd=int(mdl.cfg.max_spd),
        is_ensemble=False,
        meta=meta,
        default_metric=default_metric,
        default_metric_explicit=default_metric_explicit,
    )


def score_fiora_g3_bundle_queries(
    handle: FioraG3BundleHandle,
    candidate_smiles: list[str],
    candidate_mol_ids: list[str],
    query_spectra_by_mol: dict[str, list[dict[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    n_proc: int = 4,
    instrument_override: int | None = None,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    graph_cache: dict[str, MolCleavageGraphV3 | None] | None = None,
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Score candidate rows using a single model or `50/50` physical-mean ensemble with `merge204060` support."""
    if null_ce_policy not in VALID_NULL_CE_POLICIES:
        raise ValueError(f"Unsupported null_ce_policy={null_ce_policy!r}; expected one of {VALID_NULL_CE_POLICIES}")
    n_rows = len(candidate_smiles)
    if n_rows == 0:
        return {
            "hybrid": np.zeros(0, dtype=np.float64),
            "cosine": np.zeros(0, dtype=np.float64),
            "entropy": np.zeros(0, dtype=np.float64),
            "n_scored_spectra": np.zeros(0, dtype=np.int32),
        }

    # Share one stereo-free cleavage graph cache across all members!
    shared_gmap: dict[str, MolCleavageGraphV3 | None] = {} if graph_cache is None else graph_cache
    canon_smiles = [strip_stereo(s) for s in candidate_smiles]
    need = [c for c in set(canon_smiles) if c is not None and c not in shared_gmap]
    if need:
        shared_gmap.update(
            featurize_smiles_map(need, n_proc=n_proc, max_frags=handle.max_frags, max_spd=handle.max_spd)
        )

    if len(handle.models) == 1:
        return score_candidate_queries(
            handle.models[0],
            candidate_smiles,
            candidate_mol_ids,
            query_spectra_by_mol,
            device=device,
            batch_size=batch_size,
            n_proc=1,
            instrument_override=instrument_override,
            null_ce_policy=null_ce_policy,
            graph_cache=shared_gmap,
            use_amp=use_amp,
        )

    hyb = np.zeros(n_rows, dtype=np.float64)
    cos = np.zeros(n_rows, dtype=np.float64)
    ent = np.zeros(n_rows, dtype=np.float64)
    cnt: np.ndarray | None = None
    for mdl, w in zip(handle.models, handle.weights):
        s_m = score_candidate_queries(
            mdl,
            candidate_smiles,
            candidate_mol_ids,
            query_spectra_by_mol,
            device=device,
            batch_size=batch_size,
            n_proc=1,
            instrument_override=instrument_override,
            null_ce_policy=null_ce_policy,
            graph_cache=shared_gmap,
            use_amp=use_amp,
        )
        hyb += w * s_m["hybrid"]
        cos += w * s_m["cosine"]
        ent += w * s_m["entropy"]
        if cnt is None:
            cnt = s_m["n_scored_spectra"].copy()
    return {
        "hybrid": hyb,
        "cosine": cos,
        "entropy": ent,
        "n_scored_spectra": cnt if cnt is not None else np.zeros(n_rows, dtype=np.int32),
    }


def run_single_call_p3_check(
    handle: FioraG3BundleHandle,
    candidate_smiles: list[str],
    candidate_mol_ids: list[str],
    query_spectra_by_mol: dict[str, list[dict[str, Any]]],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    use_amp: bool = True,
    max_stereo_pairs: int = 1000,
) -> dict[str, Any]:
    """Fresh uncached P3 check: blind empty-spectra == 0.0 AND single-call unstripped stereo == 0.0."""
    blind_q = {
        k: [{
            "mz": [], "inten": [], "precursor_mz": v[0]["precursor_mz"], "adduct": v[0]["adduct"],
            "ionization_mode": v[0]["ionization_mode"], "instrument_class": v[0]["instrument_class"],
            "instrument_type": v[0]["instrument_type"], "ce_ev": v[0]["ce_ev"],
        }]
        for k, v in query_spectra_by_mol.items() if v
    }
    s_blind = score_fiora_g3_bundle_queries(
        handle,
        candidate_smiles[: min(len(candidate_smiles), 2000)],
        candidate_mol_ids[: min(len(candidate_mol_ids), 2000)],
        blind_q,
        device=device,
        batch_size=batch_size,
        n_proc=1,
        null_ce_policy=null_ce_policy,
        graph_cache=None,
        use_amp=use_amp,
    )
    max_blind = float(np.max(np.abs(s_blind["hybrid"]))) if len(s_blind["hybrid"]) else 0.0

    stereo_idx = [i for i, s in enumerate(candidate_smiles) if ("@" in s or "/" in s or "\\" in s)][:max_stereo_pairs]
    max_stereo_diff = 0.0
    if stereo_idx:
        st_raw = [candidate_smiles[i] for i in stereo_idx]
        st_strip = [strip_stereo(s) or s for s in st_raw]
        st_mids = [candidate_mol_ids[i] for i in stereo_idx]
        st_both = score_fiora_g3_bundle_queries(
            handle,
            st_raw + st_strip,
            st_mids + st_mids,
            query_spectra_by_mol,
            device=device,
            batch_size=batch_size,
            n_proc=1,
            null_ce_policy=null_ce_policy,
            graph_cache=None,
            use_amp=use_amp,
        )
        n_st = len(stereo_idx)
        max_stereo_diff = float(np.max(np.abs(st_both["hybrid"][:n_st] - st_both["hybrid"][n_st:])))

    return {
        "p3_blind_max_abs": max_blind,
        "p3_blind_pass": bool(max_blind == 0.0),
        "p3_stereo_n_checked": len(stereo_idx),
        "p3_stereo_max_abs_diff": max_stereo_diff,
        "p3_stereo_pass": bool(max_stereo_diff == 0.0),
        "p3_pass": bool(max_blind == 0.0 and max_stereo_diff == 0.0),
    }


def run_bundle_gpu_cpu_parity_check(
    bundle_path: str | Path,
    candidate_smiles: list[str],
    candidate_mol_ids: list[str],
    query_spectra_by_mol: dict[str, list[dict[str, Any]]],
    *,
    n_rows: int = 200,
    batch_size: int = 64,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    min_pearson_r: float = 0.9999,
    min_bf16_pearson_r: float = 0.999,
) -> dict[str, Any]:
    """200-row GPU-vs-CPU parity check for either a single checkpoint or a `50/50` ensemble bundle."""
    k = min(int(n_rows), len(candidate_smiles))
    if k == 0:
        return {"status": "skipped_empty", "passed": True, "n_rows": 0}
    smis = candidate_smiles[:k]
    mids = candidate_mol_ids[:k]

    h_cpu = load_fiora_g3_bundle(bundle_path, device="cpu", use_ema=True)
    gmap = featurize_smiles_map(
        [c for s in smis if (c := strip_stereo(s)) is not None],
        n_proc=1,
        max_frags=h_cpu.max_frags,
        max_spd=h_cpu.max_spd,
    )
    s_cpu = score_fiora_g3_bundle_queries(
        h_cpu, smis, mids, query_spectra_by_mol,
        device="cpu", batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=False,
    )
    if not torch.cuda.is_available():
        return {"status": "cpu_only", "passed": True, "n_rows": k, "cpu_mean_hybrid": float(np.mean(s_cpu["hybrid"]))}

    h_gpu = load_fiora_g3_bundle(bundle_path, device="cuda", use_ema=True)
    s_gpu_fp32 = score_fiora_g3_bundle_queries(
        h_gpu, smis, mids, query_spectra_by_mol,
        device="cuda", batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=False,
    )
    s_gpu_amp = score_fiora_g3_bundle_queries(
        h_gpu, smis, mids, query_spectra_by_mol,
        device="cuda", batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=True,
    )

    def _cmp(sg: dict[str, np.ndarray], thresh: float) -> dict[str, Any]:
        a = s_cpu["hybrid"]
        b = sg["hybrid"]
        max_diff = float(np.max(np.abs(a - b)))
        r = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else (1.0 if max_diff < 1e-6 else 0.0)
        return {
            "passed": bool(math.isfinite(r) and r >= thresh),
            "pearson_r_hybrid": round(r, 8),
            "max_abs_diff_hybrid": round(max_diff, 8),
            "max_abs_diff_cosine": round(float(np.max(np.abs(s_cpu["cosine"] - sg["cosine"]))), 8),
            "max_abs_diff_entropy": round(float(np.max(np.abs(s_cpu["entropy"] - sg["entropy"]))), 8),
        }

    fp32_cmp = _cmp(s_gpu_fp32, min_pearson_r)
    amp_cmp = _cmp(s_gpu_amp, min_bf16_pearson_r)
    passed = bool(fp32_cmp["passed"] and amp_cmp["passed"])
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "n_rows": k,
        "is_ensemble": h_cpu.is_ensemble,
        "null_ce_policy": null_ce_policy,
        "pearson_r_hybrid": fp32_cmp["pearson_r_hybrid"],
        "max_abs_diff_hybrid": fp32_cmp["max_abs_diff_hybrid"],
        "fp32_gpu_vs_cpu": fp32_cmp,
        "prod_bf16_gpu_vs_cpu": amp_cmp,
    }


def _norm_ce_tuple(v: Any) -> tuple[float, ...]:
    if v is None:
        return ()
    if isinstance(v, (list, tuple, np.ndarray)):
        out = []
        for x in v:
            if x is None:
                continue
            try:
                fx = float(x)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fx):
                out.append(round(fx, 4))
        return tuple(out)
    try:
        fx = float(v)
    except (TypeError, ValueError):
        return ()
    return (round(fx, 4),) if math.isfinite(fx) else ()


def _query_full_signatures(scans_df: pd.DataFrame) -> dict[tuple[str, str], list[tuple[Any, ...]]]:
    """Full-spectrum canonical signature per `(dataset, molecule_id)` covering adduct,
    ionization_mode, instrument_type, collision_energy_ev, precursor_mz, and EVERY peak (m/z, int).
    Used to prove 100% query equality before reusing already-scored `dev04` rows.
    """
    sigs: dict[tuple[str, str], list[tuple[Any, ...]]] = {}
    has_ion = "ionization_mode" in scans_df.columns
    for (d, m), grp in scans_df.groupby(["dataset", "molecule_id"], sort=False):
        rows: list[tuple[Any, ...]] = []
        for r in grp.itertuples(index=False):
            adduct = str(getattr(r, "adduct", ""))
            ion = str(getattr(r, "ionization_mode", "")) if has_ion else ""
            inst = str(getattr(r, "instrument_type", ""))
            ce = _norm_ce_tuple(getattr(r, "collision_energy_ev", None))
            prec_raw = getattr(r, "precursor_mz", None)
            try:
                prec = round(float(prec_raw), 5) if (prec_raw is not None and math.isfinite(float(prec_raw))) else None
            except (TypeError, ValueError):
                prec = None
            pmz = tuple(round(float(x), 5) for x in getattr(r, "ms2_mzs", []))
            pint = tuple(round(float(x), 5) for x in getattr(r, "ms2_normalized_intensities", []))
            rows.append((adduct, ion, inst, ce, prec, pmz, pint))
        rows.sort()
        sigs[(str(d), str(m))] = rows
    return sigs


def score_mass_vnp_u3b2(
    ckpt_path: Path,
    pairs_parquet: Path,
    scans_parquet: Path,
    out_dir: Path,
    *,
    db_candidates_parquet: Path | None = None,
    dev04_scores_parquet: Path | None = None,
    dev04_queries_parquet: Path | None = None,
    device: str = "cuda",
    batch_size: int = 64,
    n_proc: int = 8,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Score Stage-1.5 `FIORA-G3` on `w30a` `top25_U3_B2_bio` (`31,261` virtual pairs) AND
    `boardsim_ac dev_2_3` DB shortlist anchors on the EXACT SAME `up16_scans_dev23` queries!

    When `dev04_scores_parquet` and `dev04_queries_parquet` (from the exact same checkpoint &
    `null_ce_policy`) are supplied, compares full-spectrum per-query signatures:
      - Queries whose scans (adduct, ionization_mode, instrument, CE, precursor_mz, ALL peaks)
        match `dev04` 100% identically reuse Step-3's already-computed `fg3_u16_*` scores;
      - EVERY query whose scans differ (e.g., 13 TIMS Bench adduct updates + 5 Enveda CE updates
        in `up16_scans_dev23.parquet`) is scored LIVE on GPU against `scans_parquet`!
    If `dev04_scores_parquet` / `dev04_queries_parquet` are omitted, scores ALL `dev_2_3` DB rows live.
    """
    from pipeline.fiora_g3.eval_gpu import _build_query_dict

    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_parquet = _guard(Path(pairs_parquet))
    scans_parquet = _guard(Path(scans_parquet))

    pairs_df = pq.read_table(pairs_parquet).to_pandas()
    if all(c in pairs_df.columns for c in ("in_b2_base", "in_b2_3a", "in_b2_3b")):
        mask_b2 = (
            pairs_df["in_b2_base"].fillna(False).astype(bool)
            | pairs_df["in_b2_3a"].fillna(False).astype(bool)
            | pairs_df["in_b2_3b"].fillna(False).astype(bool)
        )
        pairs_df = pairs_df[mask_b2].reset_index(drop=True)

    keep_cols = [c for c in ("dataset", "molecule_id", "smiles", "comp_key", "formula_key", "mol_idx", "cand_row_idx") if c in pairs_df.columns]
    pairs_df = pairs_df[keep_cols].copy()

    scans_df = pq.read_table(scans_parquet).to_pandas()
    q_map = _build_query_dict(scans_df)

    handle = load_fiora_g3_bundle(ckpt_path, device=device, use_ema=True)
    c_smiles = pairs_df["smiles"].astype(str).tolist()
    c_mids = [f"{d}|{m}" for d, m in zip(pairs_df["dataset"].astype(str), pairs_df["molecule_id"].astype(str))]

    shared_gmap: dict[str, MolCleavageGraphV3 | None] = {}
    _log(
        f"Scoring mass_vnp U3_B2_bio ({len(pairs_df):,} pairs, {pairs_df['smiles'].nunique():,} unique SMILES, "
        f"{len(q_map):,} queries, null_ce={null_ce_policy}) on {device}..."
    )
    scores = score_fiora_g3_bundle_queries(
        handle, c_smiles, c_mids, q_map,
        device=device, batch_size=batch_size, n_proc=n_proc,
        null_ce_policy=null_ce_policy, graph_cache=shared_gmap, use_amp=use_amp,
    )
    out_df = pairs_df.copy()
    out_df["fg3_s15_hybrid"] = scores["hybrid"]
    out_df["fg3_s15_entropy"] = scores["entropy"]
    out_df["fg3_s15_cosine"] = scores["cosine"]
    out_df["fg3_s15_n_spec"] = scores["n_scored_spectra"]

    vnp_out_pq = out_dir / "top25_U3_B2_bio_fg3_s15_dev23.parquet"
    _write_parquet_atomic(out_df, vnp_out_pq)

    p3 = run_single_call_p3_check(
        handle, c_smiles[:1000], c_mids[:1000], q_map,
        device=device, batch_size=batch_size, null_ce_policy=null_ce_policy, use_amp=use_amp, max_stereo_pairs=500,
    )

    db_rows_scored = 0
    db_rows_reused = 0
    db_rows_rescored_live = 0
    db_differing_queries = 0
    db_mean_hybrid = None
    db_out_pq = out_dir / "dev23_db_shortlist_fg3_s15.parquet"
    if db_candidates_parquet is not None and Path(db_candidates_parquet).is_file():
        cand_df = pq.read_table(
            _guard(Path(db_candidates_parquet)),
            columns=["dataset", "molecule_id", "key", "orig_row", "smiles"],
        ).to_pandas()
        q_keys = set(zip(scans_df["dataset"].astype(str), scans_df["molecule_id"].astype(str)))
        sub_db = cand_df[
            [(d, m) in q_keys for d, m in zip(cand_df["dataset"].astype(str), cand_df["molecule_id"].astype(str))]
        ].reset_index(drop=True)

        exact_reuse_keys: set[tuple[str, str]] = set()
        reused_parts: list[pd.DataFrame] = []
        if (
            len(sub_db) > 0
            and dev04_scores_parquet is not None
            and Path(dev04_scores_parquet).is_file()
            and dev04_queries_parquet is not None
            and Path(dev04_queries_parquet).is_file()
        ):
            dev04_q_df = pq.read_table(_guard(Path(dev04_queries_parquet))).to_pandas()
            sig_dev23 = _query_full_signatures(scans_df)
            sig_dev04 = _query_full_signatures(dev04_q_df)
            dev04_sc_df = pq.read_table(
                _guard(Path(dev04_scores_parquet)),
                columns=["dataset", "molecule_id", "key", "orig_row", "fg3_u16_hybrid", "fg3_u16_entropy", "fg3_u16_cosine", "fg3_u16_n_spec"],
            ).to_pandas()
            scored_keys = set(zip(dev04_sc_df["dataset"].astype(str), dev04_sc_df["molecule_id"].astype(str)))
            for k, v in sig_dev23.items():
                if k in scored_keys and sig_dev04.get(k) == v:
                    exact_reuse_keys.add(k)
            if exact_reuse_keys:
                reused_df = dev04_sc_df[
                    [(d, m) in exact_reuse_keys for d, m in zip(dev04_sc_df["dataset"].astype(str), dev04_sc_df["molecule_id"].astype(str))]
                ].copy()
                reused_df = reused_df.rename(columns={
                    "fg3_u16_hybrid": "fg3_s15_hybrid",
                    "fg3_u16_entropy": "fg3_s15_entropy",
                    "fg3_u16_cosine": "fg3_s15_cosine",
                    "fg3_u16_n_spec": "fg3_s15_n_spec",
                })
                reused_parts.append(reused_df[["dataset", "molecule_id", "key", "orig_row", "fg3_s15_hybrid", "fg3_s15_entropy", "fg3_s15_cosine", "fg3_s15_n_spec"]])
                db_rows_reused = int(len(reused_df))

        live_db = sub_db[
            [(d, m) not in exact_reuse_keys for d, m in zip(sub_db["dataset"].astype(str), sub_db["molecule_id"].astype(str))]
        ].reset_index(drop=True)
        db_differing_queries = int(len(set(zip(live_db["dataset"].astype(str), live_db["molecule_id"].astype(str)))))
        if len(live_db) > 0:
            db_smis = live_db["smiles"].astype(str).tolist()
            db_mids = [f"{d}|{m}" for d, m in zip(live_db["dataset"].astype(str), live_db["molecule_id"].astype(str))]
            _log(
                f"Scoring exact-query-aligned dev_2_3 DB shortlist live ({len(live_db):,} rows across "
                f"{db_differing_queries} differing queries, {live_db['smiles'].nunique():,} unique SMILES; "
                f"{db_rows_reused:,} identical-query rows reused from Step-3 dev04_scores)..."
            )
            db_sc = score_fiora_g3_bundle_queries(
                handle, db_smis, db_mids, q_map,
                device=device, batch_size=batch_size, n_proc=n_proc,
                null_ce_policy=null_ce_policy, graph_cache=shared_gmap, use_amp=use_amp,
            )
            live_out = live_db[["dataset", "molecule_id", "key", "orig_row"]].copy()
            live_out["fg3_s15_hybrid"] = db_sc["hybrid"]
            live_out["fg3_s15_entropy"] = db_sc["entropy"]
            live_out["fg3_s15_cosine"] = db_sc["cosine"]
            live_out["fg3_s15_n_spec"] = db_sc["n_scored_spectra"]
            reused_parts.append(live_out)
            db_rows_rescored_live = int(len(live_out))

        if reused_parts:
            db_out = pd.concat(reused_parts, ignore_index=True)
            _write_parquet_atomic(db_out, db_out_pq)
            db_rows_scored = int(len(db_out))
            db_mean_hybrid = round(float(np.mean(db_out["fg3_s15_hybrid"].to_numpy(dtype=np.float64))), 5)

    rep = {
        "schema_version": "w29a_mass_vnp_score/v2",
        "checkpoint": str(ckpt_path.name),
        "null_ce_policy": str(null_ce_policy),
        "n_virtual_pairs": int(len(out_df)),
        "n_unique_virtual_smiles": int(out_df["smiles"].nunique()),
        "n_queries": int(len(q_map)),
        "virtual_mean_hybrid": round(float(np.mean(scores["hybrid"])) if len(scores["hybrid"]) else 0.0, 5),
        "virtual_mean_entropy": round(float(np.mean(scores["entropy"])) if len(scores["entropy"]) else 0.0, 5),
        "virtual_finite_frac": round(float(np.isfinite(scores["hybrid"]).mean()) if len(scores["hybrid"]) else 1.0, 6),
        "db_shortlist_dev23_exact_query_aligned": bool(db_rows_scored > 0),
        "db_shortlist_dev23_rows_scored": db_rows_scored,
        "db_shortlist_dev23_rows_reused_exact_match": db_rows_reused,
        "db_shortlist_dev23_rows_rescored_live": db_rows_rescored_live,
        "db_shortlist_dev23_differing_queries": db_differing_queries,
        "db_shortlist_dev23_mean_hybrid": db_mean_hybrid,
        "p3": p3,
        "elapsed_seconds": round(time.time() - t0, 1),
        "casmi_files_read": 0,
    }
    _write_json_atomic(rep, out_dir / "mass_vnp_s15_report.json")
    _log(
        f"Finished mass_vnp U3_B2_bio ({len(out_df):,} virtual + {db_rows_scored:,} aligned DB rows "
        f"[{db_rows_reused:,} exact-reused + {db_rows_rescored_live:,} live-rescored across "
        f"{db_differing_queries} differing queries]) in {rep['elapsed_seconds']}s (p3_pass={p3['p3_pass']})"
    )
    return rep


def score_stage2_timsbench_ens50(
    s15_ckpt: Path,
    s2_ckpt: Path,
    bundle_dir: Path,
    out_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = 64,
    n_proc: int = 4,
    null_ce_policy: str = DEFAULT_NULL_CE_POLICY,
    use_amp: bool = True,
    run_parity: bool = True,
) -> dict[str, Any]:
    """Build `fiora_g3_s15_s2_ens50.pt` AND evaluate strictly on 100% zero-shot `TIMS Bench 17`!

    NEVER evaluates Stage-2 on Enveda, Public NP, or GNPS as clean holdouts (those are in `pack_stage2`).
    """
    from pipeline.fiora_g3.eval_gpu import _build_query_dict, _compute_diagnostics

    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = _guard(Path(bundle_dir))

    ens_path = out_dir / "fiora_g3_s15_s2_ens50.pt"
    ens_manifest = build_fiora_g3_ensemble_bundle(
        [s15_ckpt, s2_ckpt],
        ens_path,
        member_names=["fiora_g3_stage15", "fiora_g3_stage2"],
        weights=[0.5, 0.5],
        combine="raw_mean",
        use_ema=True,
        manifest_out=out_dir / "fiora_g3_s15_s2_ens50_manifest.json",
    )

    mols = pq.read_table(bundle_dir / "molecules.parquet").to_pandas()
    cand = pq.read_table(bundle_dir / "candidates.parquet").to_pandas()
    q16 = pq.read_table(bundle_dir / "queries_up_to_16_spectra.parquet").to_pandas()
    # STRICT ZERO-SHOT ONLY: timsbench_plant_standards (0 IK14 overlap with pack_stage2!)
    ds_only = "timsbench_plant_standards"
    mols = mols[mols["dataset"] == ds_only].reset_index(drop=True)
    cand = cand[cand["dataset"] == ds_only].reset_index(drop=True)
    q16 = q16[q16["dataset"] == ds_only].reset_index(drop=True)
    q16_map = _build_query_dict(q16)

    c_smiles = cand["smiles"].astype(str).tolist()
    c_mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]
    uniq = sorted({c for s in cand["smiles"].astype(str).unique() if (c := strip_stereo(s)) is not None})

    h_s15 = load_fiora_g3_bundle(s15_ckpt, device=device, use_ema=True)
    h_s2 = load_fiora_g3_bundle(s2_ckpt, device=device, use_ema=True)
    h_ens = load_fiora_g3_bundle(ens_path, device=device, use_ema=True)
    gmap = featurize_smiles_map(uniq, n_proc=n_proc, max_frags=h_ens.max_frags, max_spd=h_ens.max_spd)

    sc_s15 = score_fiora_g3_bundle_queries(
        h_s15, c_smiles, c_mids, q16_map, device=device, batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=use_amp,
    )
    sc_s2 = score_fiora_g3_bundle_queries(
        h_s2, c_smiles, c_mids, q16_map, device=device, batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=use_amp,
    )
    sc_ens = score_fiora_g3_bundle_queries(
        h_ens, c_smiles, c_mids, q16_map, device=device, batch_size=batch_size, n_proc=1,
        null_ce_policy=null_ce_policy, graph_cache=gmap, use_amp=use_amp,
    )

    # Check two-sided per-query spread ratio (AGENTS.md: max(r, 1/r) <= 1.25x for direct raw_mean averaging)
    spread_ratios = []
    for _mid, grp in cand.groupby("molecule_id"):
        idx = grp.index.to_numpy()
        sd1 = float(np.std(sc_s15["hybrid"][idx]))
        sd2 = float(np.std(sc_s2["hybrid"][idx]))
        if sd1 > 1e-9 and sd2 > 1e-9:
            spread_ratios.append(sd2 / sd1)
    med_spread_ratio = float(np.median(spread_ratios)) if spread_ratios else 1.0
    two_sided_spread_ratio = max(med_spread_ratio, 1.0 / med_spread_ratio) if med_spread_ratio > 1e-9 else float("inf")
    spread_ratio_pass = bool(math.isfinite(two_sided_spread_ratio) and two_sided_spread_ratio <= 1.25)
    if not spread_ratio_pass:
        _log(
            f"WARNING: Two-sided per-query spread ratio {two_sided_spread_ratio:.4f}x exceeds 1.25x "
            f"(median s2/s15={med_spread_ratio:.4f}x); calibrate score scales before direct raw_mean averaging!"
        )

    out_df = cand[["dataset", "molecule_id", "key", "orig_row"]].copy()
    for pref, sc in (("fg3_s15", sc_s15), ("fg3_s2", sc_s2), ("fg3_ens50", sc_ens)):
        out_df[f"{pref}_u16_hybrid"] = sc["hybrid"]
        out_df[f"{pref}_u16_entropy"] = sc["entropy"]
        out_df[f"{pref}_u16_cosine"] = sc["cosine"]
    _write_parquet_atomic(out_df, out_dir / "timsbench_scores_s2_ens50.parquet")

    p3 = run_single_call_p3_check(
        h_ens, c_smiles, c_mids, q16_map,
        device=device, batch_size=batch_size, null_ce_policy=null_ce_policy, use_amp=use_amp,
    )
    parity = (
        run_bundle_gpu_cpu_parity_check(
            ens_path, c_smiles, c_mids, q16_map,
            n_rows=min(200, len(c_smiles)), batch_size=64, null_ce_policy=null_ce_policy,
        )
        if run_parity
        else None
    )

    rep = {
        "schema_version": "w29a_stage2_timsbench_eval/v1",
        "evaluated_dataset_strictly_zero_shot": ds_only,
        "null_ce_policy": str(null_ce_policy),
        "n_molecules": int(len(mols)),
        "n_candidate_rows": int(len(cand)),
        "ensemble_bundle": ens_manifest,
        "s2_over_s15_median_spread_ratio": round(med_spread_ratio, 4),
        "two_sided_spread_ratio": round(two_sided_spread_ratio, 4),
        "spread_ratio_le_1_25_pass": spread_ratio_pass,
        "diagnostics_s15": _compute_diagnostics(cand, sc_s15, mols),
        "diagnostics_s2_solo": _compute_diagnostics(cand, sc_s2, mols),
        "diagnostics_ens50": _compute_diagnostics(cand, sc_ens, mols),
        "p3": p3,
        "gpu_cpu_parity": parity,
        "elapsed_seconds": round(time.time() - t0, 1),
        "casmi_files_read": 0,
    }
    _write_json_atomic(rep, out_dir / "eval_stage2_timsbench_report.json")
    _log(
        f"Finished Stage-2 zero-shot TIMS Bench eval in {rep['elapsed_seconds']}s "
        f"(p3_pass={p3['p3_pass']}, spread_ratio={med_spread_ratio:.4f})"
    )
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FIORA-Graphormer v3 inference, ensemble bundling, and mass_vnp/TIMS scoring.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-ens50")
    b.add_argument("--s15", type=Path, required=True)
    b.add_argument("--s2", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--manifest-out", type=Path, default=None)

    m = sub.add_parser("score-mass-vnp")
    m.add_argument("--ckpt", type=Path, required=True)
    m.add_argument("--pairs", type=Path, required=True)
    m.add_argument("--scans", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--db-candidates", type=Path, default=None)
    m.add_argument("--dev04-scores", type=Path, default=None)
    m.add_argument("--dev04-queries", type=Path, default=None)
    m.add_argument("--device", type=str, default="cuda")
    m.add_argument("--batch-size", type=int, default=64)
    m.add_argument("--n-proc", type=int, default=8)
    m.add_argument("--null-ce-policy", choices=VALID_NULL_CE_POLICIES, default=DEFAULT_NULL_CE_POLICY)
    m.add_argument("--no-amp", action="store_true")

    t = sub.add_parser("eval-stage2-timsbench")
    t.add_argument("--s15", type=Path, required=True)
    t.add_argument("--s2", type=Path, required=True)
    t.add_argument("--bundle", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--device", type=str, default="cuda")
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--n-proc", type=int, default=4)
    t.add_argument("--null-ce-policy", choices=VALID_NULL_CE_POLICIES, default=DEFAULT_NULL_CE_POLICY)
    t.add_argument("--no-amp", action="store_true")
    t.add_argument("--no-parity", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "build-ens50":
        man = build_fiora_g3_ensemble_bundle(
            [args.s15, args.s2],
            args.out,
            member_names=["fiora_g3_stage15", "fiora_g3_stage2"],
            weights=[0.5, 0.5],
            combine="raw_mean",
            use_ema=True,
            manifest_out=args.manifest_out,
        )
        print(json.dumps(man, indent=2, sort_keys=True))
    elif args.cmd == "score-mass-vnp":
        score_mass_vnp_u3b2(
            args.ckpt, args.pairs, args.scans, args.out,
            db_candidates_parquet=args.db_candidates,
            dev04_scores_parquet=args.dev04_scores,
            dev04_queries_parquet=args.dev04_queries,
            device=args.device, batch_size=args.batch_size, n_proc=args.n_proc,
            null_ce_policy=args.null_ce_policy, use_amp=(not args.no_amp),
        )
    else:
        score_stage2_timsbench_ens50(
            args.s15, args.s2, args.bundle, args.out,
            device=args.device, batch_size=args.batch_size, n_proc=args.n_proc,
            null_ce_policy=args.null_ce_policy, use_amp=(not args.no_amp), run_parity=(not args.no_parity),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
