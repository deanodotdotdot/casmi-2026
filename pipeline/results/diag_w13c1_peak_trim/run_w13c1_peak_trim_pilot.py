"""Astra CPU-Only Throughput & Parity Pilot: W13-C1 Spectrum-Tower Masked-Peak Length Bucketing / Trimming.

Strict locks:
  - 1 spare CPU core ONLY, kernel-enforced via Linux CPU affinity (`taskset -c <single_core>`)
    BEFORE Python launches (`assert len(os.sched_getaffinity(0)) == 1`), plus `nice -n 15`,
    `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`,
    `VECLIB_MAXIMUM_THREADS=1`, `NUMBA_NUM_THREADS=1`, `ARROW_NUM_THREADS=1`,
    `pyarrow.set_cpu_count(1)`, `pyarrow.set_io_thread_count(1)`, `torch.set_num_threads(1)`,
    `torch.set_num_interop_threads(1)` — asserted and logged at BOTH start and end of run.
  - 0 CU, NO training, NO GPU, dev folds 0-4 ONLY (`0` CASMI, `0` sealed_1_3, `0` external_check).
  - ZERO production code edits (`pipeline/subformula_ranker/*` stays untouched).
  - Bounded <= 3-minute controlled 1-core protocol:
      * Full TIMS Bench (`17` dev04 mols, `44` conditional-adduct parity scans — explicitly labeled).
      * Deterministic bounded Enveda slice: first `25` Enveda dev04 molecules sorted by `molecule_id`
        (exact valid-peak length distributions are reported for BOTH the full `168`-mol / `423`-scan
        Enveda set AND the `25`-mol bounded timing slice).
      * Full 10-case mandatory edge-case mask parity suite (`0, 1, 2, 7, 8, 9, 15, 32, 64`, mixed).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["ARROW_NUM_THREADS"] = "1"

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge  # noqa: E402
from pipeline.evaluation.cube_hooks import (  # noqa: E402
    apply_conditional_pubchem_blend,
    assert_no_casmi_dataset,
    extract_shortlist_spectral_base,
    shortlist_mask,
)
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.data import (  # noqa: E402
    UNKNOWN_ADDUCT_ID,
    encode_adduct_id,
    encode_energy_vec,
    encode_polarity_id,
)
from pipeline.subformula_ranker.scorer import (  # noqa: E402
    _SPEC_ARRAY_KEYS,
    SubformulaRankerScorer,
    _zscore_1d,
    parse_collision_energy,
)
from pipeline.subformula_ranker.tokenizer import (  # noqa: E402
    infer_adduct_from_precursor,
    tokenize_spectrum,
)

OUT_DIR = Path(__file__).resolve().parent
REPORT_JSON = OUT_DIR / "w13c1_peak_trim_report.json"

CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"

TARGET_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards")
DEV_FOLDS: set[str] = {"0", "1", "2", "3", "4"}
MODES: tuple[str, ...] = ("noref", "twins")

ENVEDA_SLICE_N_MOLS: int = 25
SPEC_BATCH_SIZE: int = 64
MOL_BATCH_SIZE: int = 256
BUCKET_WIDTH: int = 8

# Frozen T33 conditional-blend weights (zero fitting)
T33_COND_MODE = "mol_top1_pubchem"
T33_W_BASE = 0.02
T33_W_PUB = 0.35
T33_H1_FRAC = 0.25

EARLY_STOP_SPEEDUP_THRESHOLD_PCT = 2.0


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_proc_status_field(field: str) -> str | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(f"{field}:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return parts[1]
    except OSError:
        return None
    return None


def _read_vm_hwm_mb() -> float | None:
    val = _read_proc_status_field("VmHWM")
    return round(float(val) / 1024.0, 3) if val is not None else None


def _read_ru_maxrss_mb() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 3)


def _snapshot_thread_and_affinity() -> dict[str, Any]:
    affinity = sorted(os.sched_getaffinity(0))
    assert len(affinity) == 1, f"Expected single-core CPU affinity (taskset -c <core>), got {affinity}"
    nt = int(torch.get_num_threads())
    ni = int(torch.get_num_interop_threads())
    assert nt == 1, f"Expected torch.get_num_threads() == 1, got {nt}"
    assert ni == 1, f"Expected torch.get_num_interop_threads() == 1, got {ni}"
    os_threads_raw = _read_proc_status_field("Threads")
    return {
        "cpu_affinity": affinity,
        "torch_num_threads": nt,
        "torch_num_interop_threads": ni,
        "numba_num_threads": int(numba.get_num_threads()),
        "pyarrow_cpu_count": int(pa.cpu_count()),
        "pyarrow_io_thread_count": int(pa.io_thread_count()),
        "os_process_threads": int(os_threads_raw) if os_threads_raw is not None else None,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
        "veclib_maximum_threads": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "numba_env_threads": os.environ.get("NUMBA_NUM_THREADS"),
        "arrow_env_threads": os.environ.get("ARROW_NUM_THREADS"),
    }


def _load_annotated_keys() -> set[str]:
    df = pq.read_table(FLAGS_PQ).to_pandas()
    ann = np.zeros(len(df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in df.columns:
            ann |= df[col].fillna(False).to_numpy(dtype=bool)
    return set(df.loc[ann, "key"].astype(str).tolist())


def _build_mol_spectra_from_read_spectra(
    spectra_path: Path,
    molecules: list[str],
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Exact replica of `apply_stage_subformula_ranker` in `pipeline/subformula_ranker/scorer.py:767-791`."""
    sfr_spec = read_spectra(spectra_path, molecules, ranker_columns=True)
    mol_spectra: dict[int, list[dict[str, Any]]] = {}
    s_off = sfr_spec["off"]
    energies = sfr_spec.get("energies")
    polarities = sfr_spec.get("polarity")
    for si in range(len(sfr_spec["mol"])):
        mi = int(sfr_spec["mol"][si])
        a0, a1 = int(s_off[si]), int(s_off[si + 1])
        adduct_str = str(sfr_spec["adduct"][si])
        if polarities is not None and polarities[si] is not None:
            pol_val: str | None = str(polarities[si])
        elif adduct_str.endswith("+"):
            pol_val = "positive"
        elif adduct_str.endswith("-"):
            pol_val = "negative"
        else:
            pol_val = None
        mol_spectra.setdefault(mi, []).append({
            "mzs": sfr_spec["mz"][a0:a1],
            "intensities": sfr_spec["it"][a0:a1],
            "precursor_mz": float(sfr_spec["precursor_mz"][si]),
            "adduct": adduct_str,
            "polarity": pol_val,
            "collision_energy_ev": energies[si] if energies is not None else None,
        })
    return mol_spectra, sfr_spec


def _valid_peak_count_raw(rec: Mapping[str, Any]) -> int:
    mzs = rec["mzs"]
    ints = rec["intensities"]
    return int(np.sum(np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0)))


def _load_dev04_replay_bundle(*, enveda_limit: int = ENVEDA_SLICE_N_MOLS) -> dict[str, Any]:
    """Load strictly dev04 folds 0-4 (0 CASMI, 0 sealed_1_3, 0 external_check).

    Returns:
      - Full Enveda (`168` mols, `423` scans) raw + per-formula batch-row peak lengths.
      - Bounded timing/parity bundle: first `enveda_limit` (25) Enveda dev04 mols sorted by `molecule_id`
        + full TIMS Bench (`17` dev04 mols, `44` conditional-adduct parity scans).
    """
    _, molecules_all, base_all, channels_all = DC.load_cube()
    DC.assert_no_casmi(molecules_all["dataset"].unique().tolist())
    DC.assert_no_casmi(base_all["dataset"].unique().tolist())

    ext_rows_dropped = int((~molecules_all["fold"].astype(str).isin(DEV_FOLDS)).sum())
    mols_all_dev = molecules_all[
        molecules_all["fold"].astype(str).isin(DEV_FOLDS)
        & molecules_all["dataset"].astype(str).isin(TARGET_DATASETS)
    ].copy().reset_index(drop=True)
    assert set(mols_all_dev["fold"].astype(str).unique()).issubset(DEV_FOLDS)

    # Full Enveda 168-mol raw scan peak-length summary
    env_full_mols = sorted(
        mols_all_dev[mols_all_dev["dataset"].astype(str) == "enveda_natural_products"]["molecule_id"]
        .astype(str)
        .unique()
        .tolist()
    )
    env_spec_path = DC._spectra_parquet_for("enveda_natural_products")
    env_full_mol_spectra, env_full_sfr = _build_mol_spectra_from_read_spectra(env_spec_path, env_full_mols)
    env_full_raw_lens = np.array(
        [_valid_peak_count_raw(rec) for recs in env_full_mol_spectra.values() for rec in recs],
        dtype=np.int64,
    )

    # Deterministic bounded Enveda slice: first 25 molecules sorted by molecule_id
    env_slice_mols = set(env_full_mols[:enveda_limit])
    tb_mols = set(
        mols_all_dev[mols_all_dev["dataset"].astype(str) == "timsbench_plant_standards"]["molecule_id"]
        .astype(str)
        .unique()
        .tolist()
    )
    allowed_pairs = {("enveda_natural_products", m) for m in env_slice_mols} | {
        ("timsbench_plant_standards", m) for m in tb_mols
    }

    mols_dev = mols_all_dev[
        [
            (str(d), str(m)) in allowed_pairs
            for d, m in zip(mols_all_dev["dataset"].astype(str), mols_all_dev["molecule_id"].astype(str))
        ]
    ].copy().reset_index(drop=True)

    keep_base_mask = np.array(
        [
            (str(d), str(m)) in allowed_pairs
            for d, m in zip(base_all["dataset"].astype(str), base_all["molecule_id"].astype(str))
        ],
        dtype=bool,
    )
    keep_idx = np.flatnonzero(keep_base_mask)
    base_dev = base_all.iloc[keep_idx].reset_index(drop=True)
    channels_dev = {k: df.iloc[keep_idx].reset_index(drop=True) for k, df in channels_all.items()}

    datasets: dict[str, dict[str, Any]] = {}
    for ds in TARGET_DATASETS:
        assert_no_casmi_dataset(ds)
        sub_b = base_dev[base_dev["dataset"].astype(str) == ds].reset_index(drop=True)
        mols_sorted = sorted(sub_b["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols_sorted)}
        mol_arr = sub_b["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        sl_mask = shortlist_mask(len(sub_b), {"candidates": sub_b})
        sl_idx = np.flatnonzero(sl_mask)

        spectra_path = DC._spectra_parquet_for(ds)
        mol_spectra, sfr_spec = _build_mol_spectra_from_read_spectra(spectra_path, mols_sorted)

        datasets[ds] = {
            "dataset": ds,
            "spectra_path": str(spectra_path),
            "sub_base": sub_b,
            "mols": mols_sorted,
            "n_mol": len(mols_sorted),
            "mol_arr": mol_arr,
            "sl_idx": sl_idx,
            "mol_short": mol_arr[sl_idx],
            "smiles_short": [str(s or "") for s in sub_b["smiles"].to_numpy()[sl_idx].tolist()],
            "mids_short": sub_b["molecule_id"].astype(str).to_numpy()[sl_idx],
            "keys_short": sub_b["key"].astype(str).to_numpy()[sl_idx],
            "rows_short": sub_b["orig_row"].to_numpy(dtype=np.int64)[sl_idx],
            "is_ans_short": sub_b["is_answer"].to_numpy(dtype=bool)[sl_idx],
            "mol_spectra": mol_spectra,
            "n_raw_scans_kept": int(len(sfr_spec["mol"])),
        }

    return {
        "mols_dev": mols_dev,
        "base_dev": base_dev,
        "channels_dev": channels_dev,
        "ext_rows_dropped": ext_rows_dropped,
        "enveda_full_168_info": {
            "n_molecules": len(env_full_mols),
            "n_raw_scans_kept": int(len(env_full_sfr["mol"])),
            "raw_peak_lengths": env_full_raw_lens,
        },
        "datasets": datasets,
    }


def _summarize_lengths(
    lengths: np.ndarray,
    *,
    max_peaks: int = 64,
    batch_size: int = SPEC_BATCH_SIZE,
    bucket_width: int = BUCKET_WIDTH,
) -> dict[str, Any]:
    arr = np.asarray(lengths, dtype=np.int64)
    n = int(len(arr))
    if n == 0:
        return {"n": 0}
    capped = np.minimum(arr, max_peaks)
    b8_row = np.clip(((capped + bucket_width - 1) // bucket_width) * bucket_width, bucket_width, max_peaks)
    exact_row = np.maximum(1, capped)

    order = np.argsort(capped, kind="mergesort")
    sorted_c = capped[order]
    exact_batch_ops = 0
    n_batches_exact = 0
    for i in range(0, n, batch_size):
        chunk = sorted_c[i : i + batch_size]
        l_max = max(1, int(chunk.max()))
        exact_batch_ops += len(chunk) * (l_max * l_max)
        n_batches_exact += 1

    b8_batch_ops = 0
    n_batches_b8 = 0
    for b_len in range(bucket_width, max_peaks + 1, bucket_width):
        cnt = int(np.sum(b8_row == b_len))
        if cnt == 0:
            continue
        nb = (cnt + batch_size - 1) // batch_size
        n_batches_b8 += nb
        b8_batch_ops += cnt * (b_len * b_len)

    base_ops = n * (max_peaks * max_peaks)
    return {
        "n": n,
        "min": int(arr.min()),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "median": round(float(np.median(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 3),
        "pct_eq_0": round(100.0 * float(np.mean(capped == 0)), 2),
        "pct_le_16": round(100.0 * float(np.mean(capped <= 16)), 2),
        "pct_le_32": round(100.0 * float(np.mean(capped <= 32)), 2),
        "pct_eq_64": round(100.0 * float(np.mean(capped == max_peaks)), 2),
        "projected_l2_ops_frac_row_exact_vs_64sq": round(float(np.sum(exact_row * exact_row)) / base_ops, 4),
        "projected_l2_ops_frac_row_bucket8_vs_64sq": round(float(np.sum(b8_row * b8_row)) / base_ops, 4),
        "projected_l2_ops_frac_batch64_exact_vs_64sq": round(float(exact_batch_ops) / base_ops, 4),
        "projected_l2_ops_frac_batch64_bucket8_vs_64sq": round(float(b8_batch_ops) / base_ops, 4),
        "n_batches_baseline_64": int((n + batch_size - 1) // batch_size),
        "n_batches_trimmed_exact_64": int(n_batches_exact),
        "n_batches_trimmed_bucket8_64": int(n_batches_b8),
    }


def _build_per_candidate_formula_groups(
    scorer: SubformulaRankerScorer,
    mol_short: np.ndarray,
    smiles_short: Sequence[str],
    mol_spectra: Mapping[int, Sequence[Mapping[str, Any]]],
    n_mol: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[int, dict[str, tuple[list[int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]]],
    list[tuple[int, str]],
]:
    order = np.argsort(mol_short, kind="mergesort")
    m_sorted = mol_short[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    mol_form_groups: dict[int, dict[str, tuple[list[int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]]] = {}
    unique_pairs: list[tuple[int, str]] = []
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if a >= b or not mol_spectra.get(mi):
            continue
        groups: dict[str, tuple[list[int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {}
        for pos in order[a:b]:
            smi = smiles_short[int(pos)]
            item = scorer._smi_cache.get(smi)
            if item is None:
                continue
            form = scorer._get_smiles_formula(smi, neutralize=True)
            if form not in groups:
                groups[form] = ([], [])
                unique_pairs.append((mi, form))
            groups[form][0].append(int(pos))
            groups[form][1].append(item)
        if groups:
            mol_form_groups[mi] = groups
    return order, starts, ends, mol_form_groups, unique_pairs


def _tokenize_spec_pairs(
    scorer: SubformulaRankerScorer,
    mol_spectra: Mapping[int, Sequence[Mapping[str, Any]]],
    pairs: Sequence[tuple[int, str]],
    *,
    infer_missing_adduct: bool = True,
) -> dict[str, Any]:
    flat_toks: list[dict[str, Any]] = []
    flat_add: list[int] = []
    flat_pol: list[int] = []
    flat_en: list[np.ndarray] = []
    flat_stp: list[int] = []
    pair_slices: list[tuple[tuple[int, str], int, int]] = []

    for mi, form in pairs:
        recs = mol_spectra.get(mi)
        if not recs:
            continue
        s0 = len(flat_toks)
        for rec in recs:
            mzs = rec.get("mzs")
            if mzs is None:
                mzs = rec.get("ms2_mzs")
            ints = rec.get("intensities")
            if ints is None:
                ints = rec.get("ms2_normalized_intensities")
            pmz = float(rec["precursor_mz"])
            adduct = str(rec["adduct"])
            pol_hint = rec.get("polarity")
            eff_adduct = adduct
            if infer_missing_adduct and encode_adduct_id(adduct) == UNKNOWN_ADDUCT_ID:
                inferred = infer_adduct_from_precursor(pmz, form, polarity=pol_hint)
                if inferred is not None:
                    eff_adduct = inferred
            tok = tokenize_spectrum(mzs, ints, pmz, form, eff_adduct, cfg=scorer.tok_cfg)
            pm = tok["peak_mask"]
            nv = int(pm.sum())
            if nv > 0:
                assert bool(pm[:nv].all()) and not bool(pm[nv:].any()), "Non-contiguous peak_mask!"
            else:
                assert not bool(pm.any()), "Non-zero peak_mask for nv==0!"
            flat_toks.append(tok)
            flat_add.append(encode_adduct_id(eff_adduct))
            flat_pol.append(
                encode_polarity_id(eff_adduct, pol_hint)
                if infer_missing_adduct
                else encode_polarity_id(eff_adduct)
            )
            ce_v, stp_v = parse_collision_energy(rec.get("collision_energy_ev"))
            flat_en.append(encode_energy_vec(ce_v))
            flat_stp.append(stp_v)
        pair_slices.append(((int(mi), str(form)), s0, len(flat_toks)))

    return {
        "flat_toks": flat_toks,
        "flat_add": flat_add,
        "flat_pol": flat_pol,
        "flat_en": flat_en,
        "flat_stp": flat_stp,
        "pair_slices": pair_slices,
    }


def _encode_tokenized_baseline(
    scorer: SubformulaRankerScorer,
    tok_pack: Mapping[str, Any],
    *,
    batch_size: int = SPEC_BATCH_SIZE,
) -> dict[tuple[int, str], dict[str, Any]]:
    flat_toks = tok_pack["flat_toks"]
    flat_add = tok_pack["flat_add"]
    flat_pol = tok_pack["flat_pol"]
    flat_en = tok_pack["flat_en"]
    flat_stp = tok_pack["flat_stp"]
    pair_slices = tok_pack["pair_slices"]
    if not flat_toks:
        return {}

    all_pt: list[torch.Tensor] = []
    all_pm: list[torch.Tensor] = []
    all_pw: list[torch.Tensor] = []
    all_gv: list[torch.Tensor] = []
    all_fp: list[torch.Tensor] = []

    with torch.inference_mode():
        for i in range(0, len(flat_toks), batch_size):
            j = min(i + batch_size, len(flat_toks))
            chunk = flat_toks[i:j]
            sb: dict[str, torch.Tensor] = {
                k: torch.from_numpy(np.stack([t[k] for t in chunk], axis=0)).to(scorer.device)
                for k in _SPEC_ARRAY_KEYS
            }
            sb["precursor_mz"] = torch.tensor(
                [float(t["precursor_mz"]) for t in chunk], dtype=torch.float32, device=scorer.device
            )
            sb["adduct_id"] = torch.tensor(flat_add[i:j], dtype=torch.long, device=scorer.device)
            sb["polarity_id"] = torch.tensor(flat_pol[i:j], dtype=torch.long, device=scorer.device)
            sb["energy_vec"] = torch.from_numpy(np.stack(flat_en[i:j], axis=0)).to(scorer.device)
            sb["is_stepped_ce"] = torch.tensor(flat_stp[i:j], dtype=torch.long, device=scorer.device)
            enc = scorer.model.encode_spectra(sb)
            all_pt.append(enc["peak_tokens"].detach().to(dtype=torch.float32, device="cpu"))
            all_pm.append(enc["peak_mask"].detach().cpu())
            all_pw.append(enc["peak_weights"].detach().to(dtype=torch.float32, device="cpu"))
            all_gv.append(enc["global_vec"].detach().to(dtype=torch.float32, device="cpu"))
            all_fp.append(enc["fp_logits"].detach().to(dtype=torch.float32, device="cpu"))

    pt_cat = torch.cat(all_pt, dim=0)
    pm_cat = torch.cat(all_pm, dim=0)
    pw_cat = torch.cat(all_pw, dim=0)
    gv_cat = torch.cat(all_gv, dim=0)
    fp_cat = torch.cat(all_fp, dim=0)

    out: dict[tuple[int, str], dict[str, Any]] = {}
    for pair_key, s0, s1 in pair_slices:
        out[pair_key] = {
            "peak_tokens": pt_cat[s0:s1],
            "peak_mask": pm_cat[s0:s1],
            "peak_weights": pw_cat[s0:s1],
            "global_vec": gv_cat[s0:s1],
            "mean_fp_logits": fp_cat[s0:s1].mean(dim=0).numpy().astype(np.float64),
        }
    return out


def _encode_tokenized_trimmed(
    scorer: SubformulaRankerScorer,
    tok_pack: Mapping[str, Any],
    *,
    mode: str = "exact",
    batch_size: int = SPEC_BATCH_SIZE,
    bucket_width: int = BUCKET_WIDTH,
) -> dict[tuple[int, str], dict[str, Any]]:
    flat_toks = tok_pack["flat_toks"]
    flat_add = tok_pack["flat_add"]
    flat_pol = tok_pack["flat_pol"]
    flat_en = tok_pack["flat_en"]
    flat_stp = tok_pack["flat_stp"]
    pair_slices = tok_pack["pair_slices"]
    n_rows = len(flat_toks)
    if n_rows == 0:
        return {}

    max_peaks = int(flat_toks[0]["peak_mask"].shape[0])
    d_int = int(scorer.model.cfg.d_int)
    fp_bits = int(scorer.model.cfg.fp_bits)

    valid_lens = np.fromiter(
        (int(t["peak_mask"].sum()) for t in flat_toks), dtype=np.int64, count=n_rows
    )

    batches: list[tuple[np.ndarray, int]] = []
    if mode == "exact":
        order = np.argsort(valid_lens, kind="mergesort")
        for i in range(0, n_rows, batch_size):
            b_idx = order[i : i + batch_size]
            l_max = max(1, int(valid_lens[b_idx].max()))
            batches.append((b_idx, l_max))
    elif mode == "bucket8":
        bucket_ids = np.clip(
            ((valid_lens + bucket_width - 1) // bucket_width) * bucket_width,
            bucket_width,
            max_peaks,
        )
        for b_len in range(bucket_width, max_peaks + 1, bucket_width):
            idx_in_b = np.flatnonzero(bucket_ids == b_len)
            if len(idx_in_b) == 0:
                continue
            for i in range(0, len(idx_in_b), batch_size):
                b_idx = idx_in_b[i : i + batch_size]
                batches.append((b_idx, int(b_len)))
    else:
        raise ValueError(f"Unknown trimming mode: {mode!r}")

    pt_out = torch.zeros((n_rows, max_peaks, d_int), dtype=torch.float32)
    pm_out = torch.zeros((n_rows, max_peaks), dtype=torch.bool)
    pw_out = torch.zeros((n_rows, max_peaks), dtype=torch.float32)
    gv_out = torch.empty((n_rows, d_int), dtype=torch.float32)
    fp_out = torch.empty((n_rows, fp_bits), dtype=torch.float32)

    with torch.inference_mode():
        for b_idx, l_max in batches:
            idx_list = b_idx.tolist()
            sb: dict[str, torch.Tensor] = {
                k: torch.from_numpy(
                    np.stack([flat_toks[r][k][:l_max] for r in idx_list], axis=0)
                ).to(scorer.device)
                for k in _SPEC_ARRAY_KEYS
            }
            sb["precursor_mz"] = torch.tensor(
                [float(flat_toks[r]["precursor_mz"]) for r in idx_list],
                dtype=torch.float32,
                device=scorer.device,
            )
            sb["adduct_id"] = torch.tensor(
                [flat_add[r] for r in idx_list], dtype=torch.long, device=scorer.device
            )
            sb["polarity_id"] = torch.tensor(
                [flat_pol[r] for r in idx_list], dtype=torch.long, device=scorer.device
            )
            sb["energy_vec"] = torch.from_numpy(
                np.stack([flat_en[r] for r in idx_list], axis=0)
            ).to(scorer.device)
            sb["is_stepped_ce"] = torch.tensor(
                [flat_stp[r] for r in idx_list], dtype=torch.long, device=scorer.device
            )
            enc = scorer.model.encode_spectra(sb)
            b_idx_t = torch.from_numpy(b_idx)
            pt_out[b_idx_t, :l_max] = enc["peak_tokens"].detach().to(dtype=torch.float32, device="cpu")
            pm_out[b_idx_t, :l_max] = enc["peak_mask"].detach().cpu()
            pw_out[b_idx_t, :l_max] = enc["peak_weights"].detach().to(dtype=torch.float32, device="cpu")
            gv_out[b_idx_t] = enc["global_vec"].detach().to(dtype=torch.float32, device="cpu")
            fp_out[b_idx_t] = enc["fp_logits"].detach().to(dtype=torch.float32, device="cpu")

    out: dict[tuple[int, str], dict[str, Any]] = {}
    for pair_key, s0, s1 in pair_slices:
        out[pair_key] = {
            "peak_tokens": pt_out[s0:s1],
            "peak_mask": pm_out[s0:s1],
            "peak_weights": pw_out[s0:s1],
            "global_vec": gv_out[s0:s1],
            "mean_fp_logits": fp_out[s0:s1].mean(dim=0).numpy().astype(np.float64),
        }
    return out


def _score_stage_d(
    scorer: SubformulaRankerScorer,
    *,
    n_short: int,
    order: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    mol_form_groups: Mapping[int, Mapping[str, tuple[list[int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]]],
    spec_enc_by_pair: Mapping[tuple[int, str], dict[str, Any]],
) -> dict[str, np.ndarray]:
    h2 = np.full(n_short, np.nan, dtype=np.float64)
    h1_bce = np.full(n_short, np.nan, dtype=np.float64)
    z_h2 = np.zeros(n_short, dtype=np.float64)
    z_h1_bce = np.zeros(n_short, dtype=np.float64)

    with torch.inference_mode():
        for mi, groups in mol_form_groups.items():
            a, b = int(starts[mi]), int(ends[mi])
            idx = order[a:b]
            scored_any = False
            for form, (grp_pos, grp_items) in groups.items():
                s_enc = spec_enc_by_pair.get((mi, form))
                if s_enc is None or not grp_pos:
                    continue
                h2_vals, h1_vals = scorer._score_cached_items(s_enc, grp_items)
                grp_arr = np.asarray(grp_pos, dtype=np.int64)
                h2[grp_arr] = h2_vals
                h1_bce[grp_arr] = h1_vals
                scored_any = True
            if scored_any:
                z_h2[idx] = _zscore_1d(h2[idx])
                z_h1_bce[idx] = _zscore_1d(h1_bce[idx])

    return {"h2": h2, "h1_bce": h1_bce, "z_h2": z_h2, "z_h1_bce": z_h1_bce}


def _run_4stage_timed(
    scorer: SubformulaRankerScorer,
    ds_bundle: Mapping[str, Any],
    *,
    spec_mode: str = "baseline",
    clear_smi_cache: bool = True,
    return_outputs: bool = False,
) -> dict[str, Any]:
    if clear_smi_cache:
        scorer._smi_cache.clear()
        scorer._smi_formula_cache.clear()
        scorer._smi_neutral_formula_cache.clear()

    mol_short = ds_bundle["mol_short"]
    smiles_short = ds_bundle["smiles_short"]
    mol_spectra = ds_bundle["mol_spectra"]
    n_mol = int(ds_bundle["n_mol"])
    n_short = len(smiles_short)

    t0 = time.perf_counter()

    # Stage (b): Candidate molecule graph + FP5286 encoding
    tb0 = time.perf_counter()
    scorer._ensure_smiles_encoded(smiles_short)
    t_graph = time.perf_counter() - tb0

    # Stage (a): Subformula tokenization
    ta0 = time.perf_counter()
    order, starts, ends, mol_form_groups, unique_pairs = _build_per_candidate_formula_groups(
        scorer, mol_short, smiles_short, mol_spectra, n_mol
    )
    tok_pack = _tokenize_spec_pairs(scorer, mol_spectra, unique_pairs, infer_missing_adduct=True)
    t_tokenize = time.perf_counter() - ta0

    # Stage (c): Spectrum tower forward
    tc0 = time.perf_counter()
    if spec_mode == "baseline":
        spec_enc = _encode_tokenized_baseline(scorer, tok_pack, batch_size=SPEC_BATCH_SIZE)
    elif spec_mode == "trimmed_exact":
        spec_enc = _encode_tokenized_trimmed(scorer, tok_pack, mode="exact", batch_size=SPEC_BATCH_SIZE)
    elif spec_mode == "trimmed_bucket8":
        spec_enc = _encode_tokenized_trimmed(
            scorer, tok_pack, mode="bucket8", batch_size=SPEC_BATCH_SIZE, bucket_width=BUCKET_WIDTH
        )
    else:
        raise ValueError(f"Unknown spec_mode: {spec_mode!r}")
    t_spec = time.perf_counter() - tc0

    # Stage (d): Head-1 + Head-2 scoring
    td0 = time.perf_counter()
    scores = _score_stage_d(
        scorer,
        n_short=n_short,
        order=order,
        starts=starts,
        ends=ends,
        mol_form_groups=mol_form_groups,
        spec_enc_by_pair=spec_enc,
    )
    t_score = time.perf_counter() - td0
    t_total = time.perf_counter() - t0

    res: dict[str, Any] = {
        "stage_a_tokenize_s": round(t_tokenize, 4),
        "stage_b_graph_fp5286_s": round(t_graph, 4),
        "stage_c_spec_tower_s": round(t_spec, 4),
        "stage_d_h1_h2_score_s": round(t_score, 4),
        "total_e2e_s": round(t_total, 4),
        "n_unique_pairs": len(unique_pairs),
        "n_tokenized_rows": len(tok_pack["flat_toks"]),
    }
    if t_total > 0:
        res["stage_shares_pct"] = {
            "stage_a_tokenize_pct": round(100.0 * t_tokenize / t_total, 2),
            "stage_b_graph_fp5286_pct": round(100.0 * t_graph / t_total, 2),
            "stage_c_spec_tower_pct": round(100.0 * t_spec / t_total, 2),
            "stage_d_h1_h2_score_pct": round(100.0 * t_score / t_total, 2),
        }
    if return_outputs:
        res["tok_pack"] = tok_pack
        res["spec_enc"] = spec_enc
        res["scores"] = scores
        res["mol_form_groups"] = mol_form_groups
        res["order"] = order
        res["starts"] = starts
        res["ends"] = ends
    return res


def _run_cold_worker(mode: str, out_path: Path) -> None:
    """Isolated fresh-subprocess cold pass for clean full 4-stage E2E timing + uncontaminated peak RAM."""
    start_env = _snapshot_thread_and_affinity()
    bundle = _load_dev04_replay_bundle(enveda_limit=ENVEDA_SLICE_N_MOLS)
    scorer = SubformulaRankerScorer(
        CKPT_PATH,
        device="cpu",
        use_amp=False,
        mol_batch_size=MOL_BATCH_SIZE,
        spec_batch_size=SPEC_BATCH_SIZE,
    )
    per_ds: dict[str, Any] = {}
    for ds in TARGET_DATASETS:
        per_ds[ds] = _run_4stage_timed(
            scorer, bundle["datasets"][ds], spec_mode=mode, clear_smi_cache=True, return_outputs=False
        )
    comb_a = sum(per_ds[d]["stage_a_tokenize_s"] for d in TARGET_DATASETS)
    comb_b = sum(per_ds[d]["stage_b_graph_fp5286_s"] for d in TARGET_DATASETS)
    comb_c = sum(per_ds[d]["stage_c_spec_tower_s"] for d in TARGET_DATASETS)
    comb_d = sum(per_ds[d]["stage_d_h1_h2_score_s"] for d in TARGET_DATASETS)
    comb_tot = sum(per_ds[d]["total_e2e_s"] for d in TARGET_DATASETS)
    end_env = _snapshot_thread_and_affinity()
    payload = {
        "mode": mode,
        "threads_start": start_env,
        "threads_end": end_env,
        "per_dataset": per_ds,
        "combined": {
            "stage_a_tokenize_s": round(comb_a, 4),
            "stage_b_graph_fp5286_s": round(comb_b, 4),
            "stage_c_spec_tower_s": round(comb_c, 4),
            "stage_d_h1_h2_score_s": round(comb_d, 4),
            "total_e2e_s": round(comb_tot, 4),
        },
        "peak_ram_vm_hwm_mb": _read_vm_hwm_mb(),
        "peak_ram_ru_maxrss_mb": _read_ru_maxrss_mb(),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _compare_spec_enc(
    base_enc: Mapping[tuple[int, str], dict[str, Any]],
    trim_enc: Mapping[tuple[int, str], dict[str, Any]],
) -> dict[str, Any]:
    assert set(base_enc.keys()) == set(trim_enc.keys()), "Pair keys mismatch!"
    fp_diffs: list[np.ndarray] = []
    gv_diffs: list[np.ndarray] = []
    pw_diffs: list[np.ndarray] = []
    pt_valid_diffs: list[np.ndarray] = []
    pt_masked_max = 0.0
    pt_masked_sum = 0.0
    pt_masked_cnt = 0
    mask_exact = True
    shapes_exact = True
    any_nan = False

    for k in base_enc:
        b = base_enc[k]
        t = trim_enc[k]
        for field in ("peak_tokens", "peak_mask", "peak_weights", "global_vec", "mean_fp_logits"):
            if tuple(np.shape(b[field])) != tuple(np.shape(t[field])):
                shapes_exact = False
        if not torch.equal(b["peak_mask"], t["peak_mask"]):
            mask_exact = False
        for arr in (
            t["peak_tokens"].numpy(),
            t["peak_weights"].numpy(),
            t["global_vec"].numpy(),
            t["mean_fp_logits"],
        ):
            if not np.all(np.isfinite(arr)):
                any_nan = True

        fp_diffs.append(np.abs(b["mean_fp_logits"] - t["mean_fp_logits"]))
        gv_diffs.append(np.abs(b["global_vec"].numpy() - t["global_vec"].numpy()))
        pw_diffs.append(np.abs(b["peak_weights"].numpy() - t["peak_weights"].numpy()))

        pm = b["peak_mask"].numpy()
        pt_diff = np.abs(b["peak_tokens"].numpy() - t["peak_tokens"].numpy())
        if pm.any():
            pt_valid_diffs.append(pt_diff[pm])
        if (~pm).any():
            m_vals = pt_diff[~pm]
            pt_masked_max = max(pt_masked_max, float(m_vals.max()))
            pt_masked_sum += float(m_vals.sum())
            pt_masked_cnt += int(m_vals.size)

    def _agg(chunks: list[np.ndarray]) -> dict[str, float]:
        if not chunks:
            return {"max_abs_diff": 0.0, "mean_abs_diff": 0.0}
        cat = np.concatenate([c.ravel() for c in chunks])
        return {
            "max_abs_diff": float(f"{float(cat.max()):.3e}"),
            "mean_abs_diff": float(f"{float(cat.mean()):.3e}"),
        }

    return {
        "shapes_exact_equal": shapes_exact,
        "peak_mask_exact_equal": mask_exact,
        "any_non_finite": any_nan,
        "mean_fp_logits": _agg(fp_diffs),
        "global_vec": _agg(gv_diffs),
        "peak_weights": _agg(pw_diffs),
        "peak_tokens_valid": _agg(pt_valid_diffs),
        "peak_tokens_masked": {
            "max_abs_diff": float(f"{pt_masked_max:.3e}"),
            "mean_abs_diff": float(f"{(pt_masked_sum / pt_masked_cnt if pt_masked_cnt else 0.0):.3e}"),
        },
    }


def _compare_score_arrays(
    base_sc: Mapping[str, np.ndarray],
    trim_sc: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ch in ("h1_bce", "h2", "z_h1_bce", "z_h2"):
        a = np.asarray(base_sc[ch], dtype=np.float64)
        b = np.asarray(trim_sc[ch], dtype=np.float64)
        fin_a = np.isfinite(a)
        fin_b = np.isfinite(b)
        assert np.array_equal(fin_a, fin_b), f"Finite mask mismatch on {ch}"
        diff = np.abs(a[fin_a] - b[fin_b]) if fin_a.any() else np.zeros(1)
        out[ch] = {
            "n_finite": int(fin_a.sum()),
            "max_abs_diff": float(f"{float(diff.max()):.3e}"),
            "mean_abs_diff": float(f"{float(diff.mean()):.3e}"),
        }
    return out


def _compare_standalone_h12_ranks(
    base_sc: Mapping[str, np.ndarray],
    trim_sc: Mapping[str, np.ndarray],
    mol_short: np.ndarray,
    is_ans_short: np.ndarray,
    n_mol: int,
    *,
    h1_frac: float = T33_H1_FRAC,
) -> dict[str, Any]:
    zb_base = (1.0 - h1_frac) * np.nan_to_num(base_sc["z_h2"], nan=0.0) + h1_frac * np.nan_to_num(
        base_sc["z_h1_bce"], nan=0.0
    )
    zb_trim = (1.0 - h1_frac) * np.nan_to_num(trim_sc["z_h2"], nan=0.0) + h1_frac * np.nan_to_num(
        trim_sc["z_h1_bce"], nan=0.0
    )
    order = np.argsort(mol_short, kind="mergesort")
    ms = mol_short[order]
    starts = np.searchsorted(ms, np.arange(n_mol))
    ends = np.r_[starts[1:], len(ms)]

    rr_base = np.zeros(n_mol, dtype=np.float64)
    rr_trim = np.zeros(n_mol, dtype=np.float64)
    ans_rank_flips = 0
    full_order_flips = 0

    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        idx = order[a:b]
        sc_b = zb_base[idx]
        sc_t = zb_trim[idx]
        if not np.any(sc_b != 0.0) and not np.any(sc_t != 0.0):
            continue
        rk_b = np.argsort(-sc_b, kind="mergesort")
        rk_t = np.argsort(-sc_t, kind="mergesort")
        if not np.array_equal(rk_b, rk_t):
            full_order_flips += 1
        ans_local = np.flatnonzero(is_ans_short[idx])
        if len(ans_local) > 0:
            pb = min(int(np.flatnonzero(rk_b == al)[0]) + 1 for al in ans_local)
            pt = min(int(np.flatnonzero(rk_t == al)[0]) + 1 for al in ans_local)
            if pb != pt:
                ans_rank_flips += 1
            rr_base[mi] = (1.0 / pb) if pb <= 25 else 0.0
            rr_trim[mi] = (1.0 / pt) if pt <= 25 else 0.0

    return {
        "n_molecules": int(n_mol),
        "mrr25_baseline": round(float(np.mean(rr_base)), 6),
        "mrr25_trimmed": round(float(np.mean(rr_trim)), 6),
        "max_abs_rr_diff": float(f"{float(np.max(np.abs(rr_base - rr_trim))):.3e}"),
        "answer_rank_flips": int(ans_rank_flips),
        "full_candidate_order_flips": int(full_order_flips),
    }


def _eval_full_stack_t33_parity(
    bundle: Mapping[str, Any],
    scores_by_arm: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    ann_keys: set[str],
    arm_a: str,
    arm_b: str,
) -> dict[str, Any]:
    mols_dev = bundle["mols_dev"]
    base_dev = bundle["base_dev"]
    channels_dev = bundle["channels_dev"]
    spec = judge.preset_arrangement("wave_d_s4_t1a")

    arm_maps: dict[str, dict[str, dict[tuple[str, str, int], tuple[float, float]]]] = {}
    for arm in (arm_a, arm_b):
        arm_maps[arm] = {}
        for ds in TARGET_DATASETS:
            ds_b = bundle["datasets"][ds]
            sc = scores_by_arm[arm][ds]
            arm_maps[arm][ds] = {
                (str(m), str(k), int(r)): (float(h2), float(h1))
                for m, k, r, h2, h1 in zip(
                    ds_b["mids_short"], ds_b["keys_short"], ds_b["rows_short"], sc["h2"], sc["h1_bce"]
                )
            }

    tots_by_arm: dict[str, dict[tuple[str, str], np.ndarray]] = {arm_a: {}, arm_b: {}}
    std_err_by_arm: dict[str, float] = {arm_a: 0.0, arm_b: 0.0}

    def _make_hook(arm_name: str):
        def _hook(ds: str, ctx: dict[str, Any]):
            assert_no_casmi_dataset(ds)
            tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            sl_mask = shortlist_mask(len(cand), ctx)
            sl_idx = np.flatnonzero(sl_mask)
            if len(sl_idx) == 0:
                tots_by_arm[arm_name][(ds, str(ctx.get("mode", "")))] = tot_base.copy()
                return tot_base, lib_v, cut_v

            mids = cand["molecule_id"].astype(str).to_numpy()
            keys = cand["key"].astype(str).to_numpy()
            rows = cand["orig_row"].to_numpy(dtype=np.int64)
            ds_map = arm_maps[arm_name].get(str(ds), {})

            h2_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
            h1_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
            for j, r in enumerate(sl_idx):
                hit = ds_map.get((mids[r], keys[r], int(rows[r])))
                if hit is not None:
                    h2_sl[j], h1_sl[j] = hit

            is_pub_sl = np.array([keys[r] not in ann_keys for r in sl_idx], dtype=bool)
            sp_base_sl = extract_shortlist_spectral_base(tot_base, ctx, sl_idx)
            tot_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0)
            mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
            n_mol = len(ctx["mols"])

            sp_new_sl, bstats = apply_conditional_pubchem_blend(
                sp_base_sl,
                h2_sl,
                mol_arr[sl_idx],
                n_mol,
                base_score=tot_base_sl,
                is_pubchem_only=is_pub_sl,
                raw_secondary=h1_sl,
                mode=T33_COND_MODE,
                w_base=T33_W_BASE,
                w_pub=T33_W_PUB,
                secondary_frac=T33_H1_FRAC,
            )
            err = float(bstats.get("max_abs_std_ratio_err", 0.0))
            if err > 1e-6:
                raise RuntimeError(f"Variance lock violated: {bstats}")
            std_err_by_arm[arm_name] = max(std_err_by_arm[arm_name], err)

            tot_new = tot_base.copy()
            tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
            tots_by_arm[arm_name][(ds, str(ctx.get("mode", "")))] = tot_new.copy()
            return tot_new, lib_v, cut_v

        return _hook

    df_a = judge.score_arrangement_on_cube(
        mols_dev, base_dev, channels_dev, spec, tier="dev04", modes=MODES, hook=_make_hook(arm_a)
    )
    df_b = judge.score_arrangement_on_cube(
        mols_dev, base_dev, channels_dev, spec, tier="dev04", modes=MODES, hook=_make_hook(arm_b)
    )
    df_a["dataset"] = mols_dev["dataset"].astype(str).to_numpy()
    df_b["dataset"] = mols_dev["dataset"].astype(str).to_numpy()

    out: dict[str, Any] = {
        "max_abs_std_ratio_err_baseline": std_err_by_arm[arm_a],
        "max_abs_std_ratio_err_trimmed": std_err_by_arm[arm_b],
        "by_dataset_mode": {},
    }
    for ds in TARGET_DATASETS:
        sub_a = df_a[df_a["dataset"] == ds]
        sub_b = df_b[df_b["dataset"] == ds]
        ds_b = bundle["datasets"][ds]
        mol_arr = ds_b["mol_arr"]
        n_mol = ds_b["n_mol"]
        order = np.argsort(mol_arr, kind="mergesort")
        ms = mol_arr[order]
        starts = np.searchsorted(ms, np.arange(n_mol))
        ends = np.r_[starts[1:], len(ms)]

        for mode in MODES:
            rr_a = sub_a[f"rr_{mode}"].to_numpy(dtype=np.float64)
            rr_b = sub_b[f"rr_{mode}"].to_numpy(dtype=np.float64)
            place_a = sub_a[f"place_{mode}"].to_numpy(dtype=np.int64)
            place_b = sub_b[f"place_{mode}"].to_numpy(dtype=np.int64)
            ans_flips = int(np.sum(place_a != place_b))

            tot_a = tots_by_arm[arm_a][(ds, mode)]
            tot_b = tots_by_arm[arm_b][(ds, mode)]
            full_order_flips = 0
            for mi in range(n_mol):
                a, b = int(starts[mi]), int(ends[mi])
                if b <= a:
                    continue
                idx = order[a:b]
                rk_a = np.argsort(-np.nan_to_num(tot_a[idx], nan=-1e30), kind="mergesort")
                rk_b = np.argsort(-np.nan_to_num(tot_b[idx], nan=-1e30), kind="mergesort")
                if not np.array_equal(rk_a, rk_b):
                    full_order_flips += 1

            out["by_dataset_mode"][f"{ds}__{mode}"] = {
                "n_molecules": int(len(rr_a)),
                "mrr25_baseline": round(float(np.mean(rr_a)), 6),
                "mrr25_trimmed": round(float(np.mean(rr_b)), 6),
                "top1_baseline": int(np.sum(rr_a >= 1.0 - 1e-12)),
                "top1_trimmed": int(np.sum(rr_b >= 1.0 - 1e-12)),
                "hit25_baseline": round(float(np.mean(rr_a > 0.0)), 6),
                "hit25_trimmed": round(float(np.mean(rr_b > 0.0)), 6),
                "max_abs_rr_diff": float(f"{float(np.max(np.abs(rr_a - rr_b))):.3e}"),
                "answer_rank_flips": ans_flips,
                "full_candidate_order_flips": int(full_order_flips),
            }
    return out


def _make_synthetic_tok(scorer: SubformulaRankerScorer, n_peaks: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    if n_peaks == 0:
        mzs = np.array([], dtype=np.float64)
        ints = np.array([], dtype=np.float64)
    else:
        mzs = np.sort(rng.uniform(55.0, 420.0, size=n_peaks))
        ints = rng.uniform(0.02, 1.0, size=n_peaks)
    tok = tokenize_spectrum(
        mzs,
        ints,
        precursor_mz=450.2145,
        formula_str="C22H28O8N2",
        adduct="[M+H]+",
        cfg=scorer.tok_cfg,
    )
    assert int(tok["peak_mask"].sum()) == n_peaks
    return tok


def _run_edge_case_suite(scorer: SubformulaRankerScorer) -> dict[str, Any]:
    cases: dict[str, list[int]] = {
        "empty_0": [0],
        "singleton_1": [1],
        "short_2": [2],
        "short_7": [7],
        "short_8": [8],
        "short_9": [9],
        "short_15": [15],
        "short_32": [32],
        "full_64": [64],
        "mixed_scrambled_0_1_7_8_9_32_64": [64, 0, 9, 1, 32, 7, 8],
    }

    results: dict[str, Any] = {}
    all_pass = True

    for cname, lens in cases.items():
        flat_toks = [_make_synthetic_tok(scorer, ln, seed=1000 + i * 31 + ln) for i, ln in enumerate(lens)]
        n_rows = len(flat_toks)
        tok_pack = {
            "flat_toks": flat_toks,
            "flat_add": [encode_adduct_id("[M+H]+")] * n_rows,
            "flat_pol": [encode_polarity_id("[M+H]+", "positive")] * n_rows,
            "flat_en": [encode_energy_vec(30.0)] * n_rows,
            "flat_stp": [0] * n_rows,
            "pair_slices": [((i, "C22H28O8N2"), i, i + 1) for i in range(n_rows)],
        }
        base_enc = _encode_tokenized_baseline(scorer, tok_pack, batch_size=SPEC_BATCH_SIZE)
        case_out: dict[str, Any] = {"valid_lengths": lens}
        for tmode in ("exact", "bucket8"):
            trim_enc = _encode_tokenized_trimmed(
                scorer, tok_pack, mode=tmode, batch_size=SPEC_BATCH_SIZE, bucket_width=BUCKET_WIDTH
            )
            cmp = _compare_spec_enc(base_enc, trim_enc)
            ok = (
                cmp["shapes_exact_equal"]
                and cmp["peak_mask_exact_equal"]
                and not cmp["any_non_finite"]
                and cmp["mean_fp_logits"]["max_abs_diff"] < 1e-4
                and cmp["global_vec"]["max_abs_diff"] < 1e-4
                and cmp["peak_tokens_valid"]["max_abs_diff"] < 1e-4
                and cmp["peak_tokens_masked"]["max_abs_diff"] == 0.0
                and cmp["peak_weights"]["max_abs_diff"] < 1e-4
            )
            cmp["passed"] = ok
            if not ok:
                all_pass = False
            case_out[f"trimmed_{tmode}"] = cmp
        results[cname] = case_out

    return {"all_passed": all_pass, "cases": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-cold", choices=("baseline", "trimmed_exact"), default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_cold is not None:
        assert args.worker_out is not None
        _run_cold_worker(args.worker_cold, args.worker_out)
        return

    t_pilot0 = time.perf_counter()
    start_env = _snapshot_thread_and_affinity()
    pinned_core = int(start_env["cpu_affinity"][0])
    _log(
        f"=== Astra CPU-Only W13-C1 Peak-Trim Bounded Pinned Pilot "
        f"(affinity={start_env['cpu_affinity']}, torch={start_env['torch_num_threads']}/{start_env['torch_num_interop_threads']}, "
        f"numba={start_env['numba_num_threads']}, pa={start_env['pyarrow_cpu_count']}/{start_env['pyarrow_io_thread_count']}, "
        f"os_threads={start_env['os_process_threads']}) ==="
    )

    bundle = _load_dev04_replay_bundle(enveda_limit=ENVEDA_SLICE_N_MOLS)
    ann_keys = _load_annotated_keys()

    scorer = SubformulaRankerScorer(
        CKPT_PATH,
        device="cpu",
        use_amp=False,
        mol_batch_size=MOL_BATCH_SIZE,
        spec_batch_size=SPEC_BATCH_SIZE,
    )

    # ------------------------------------------------------------------
    # STEP 1: 4-Stage Baseline Profile + Valid-Peak Length Distributions
    # ------------------------------------------------------------------
    _log("Step 1: Running 4-stage unmodified baseline profile (max_peaks=64, spec_batch_size=64, 1 pinned core)...")
    step1_profile: dict[str, Any] = {}
    length_dists: dict[str, Any] = {
        "enveda_full_168_mols_raw_scans": {
            "n_molecules": int(bundle["enveda_full_168_info"]["n_molecules"]),
            "n_raw_scans_kept": int(bundle["enveda_full_168_info"]["n_raw_scans_kept"]),
            "raw_scans": _summarize_lengths(bundle["enveda_full_168_info"]["raw_peak_lengths"]),
        }
    }
    baseline_outputs: dict[str, dict[str, Any]] = {}

    all_raw_lens: list[int] = []
    all_tok_lens: list[int] = []

    for ds in TARGET_DATASETS:
        ds_b = bundle["datasets"][ds]
        raw_lens = [_valid_peak_count_raw(rec) for recs in ds_b["mol_spectra"].values() for rec in recs]
        all_raw_lens.extend(raw_lens)

        res = _run_4stage_timed(scorer, ds_b, spec_mode="baseline", clear_smi_cache=True, return_outputs=True)
        tok_lens = [int(t["peak_mask"].sum()) for t in res["tok_pack"]["flat_toks"]]
        all_tok_lens.extend(tok_lens)

        ds_label = f"{ds}_slice25" if ds == "enveda_natural_products" else ds
        length_dists[ds_label] = {
            "n_molecules": int(ds_b["n_mol"]),
            "n_raw_scans_kept": int(ds_b["n_raw_scans_kept"]),
            "n_unique_mol_formula_pairs": int(res["n_unique_pairs"]),
            "raw_scans": _summarize_lengths(np.asarray(raw_lens, dtype=np.int64)),
            "tokenized_batch_rows": _summarize_lengths(np.asarray(tok_lens, dtype=np.int64)),
        }
        step1_profile[ds] = {
            "n_molecules": int(ds_b["n_mol"]),
            "is_bounded_slice": bool(ds == "enveda_natural_products"),
            **{
                k: v
                for k, v in res.items()
                if k not in ("tok_pack", "spec_enc", "scores", "mol_form_groups", "order", "starts", "ends")
            },
        }
        baseline_outputs[ds] = res
        _log(
            f"  [Step 1] {ds_label}: total={res['total_e2e_s']:.2f}s | "
            f"tok={res['stage_a_tokenize_s']:.2f}s ({res['stage_shares_pct']['stage_a_tokenize_pct']:.1f}%), "
            f"graph={res['stage_b_graph_fp5286_s']:.2f}s ({res['stage_shares_pct']['stage_b_graph_fp5286_pct']:.1f}%), "
            f"spec={res['stage_c_spec_tower_s']:.2f}s ({res['stage_shares_pct']['stage_c_spec_tower_pct']:.1f}%), "
            f"h1h2={res['stage_d_h1_h2_score_s']:.2f}s ({res['stage_shares_pct']['stage_d_h1_h2_score_pct']:.1f}%)"
        )

    length_dists["combined_bounded_42mols"] = {
        "n_molecules": int(sum(bundle["datasets"][d]["n_mol"] for d in TARGET_DATASETS)),
        "n_raw_scans_kept": int(sum(bundle["datasets"][d]["n_raw_scans_kept"] for d in TARGET_DATASETS)),
        "n_unique_mol_formula_pairs": int(sum(step1_profile[d]["n_unique_pairs"] for d in TARGET_DATASETS)),
        "raw_scans": _summarize_lengths(np.asarray(all_raw_lens, dtype=np.int64)),
        "tokenized_batch_rows": _summarize_lengths(np.asarray(all_tok_lens, dtype=np.int64)),
    }

    comb_a = sum(step1_profile[d]["stage_a_tokenize_s"] for d in TARGET_DATASETS)
    comb_b = sum(step1_profile[d]["stage_b_graph_fp5286_s"] for d in TARGET_DATASETS)
    comb_c = sum(step1_profile[d]["stage_c_spec_tower_s"] for d in TARGET_DATASETS)
    comb_d = sum(step1_profile[d]["stage_d_h1_h2_score_s"] for d in TARGET_DATASETS)
    comb_tot = sum(step1_profile[d]["total_e2e_s"] for d in TARGET_DATASETS)
    spec_share_comb_pct = round(100.0 * comb_c / comb_tot, 2) if comb_tot > 0 else 0.0
    ops_frac_exact = float(
        length_dists["combined_bounded_42mols"]["tokenized_batch_rows"]["projected_l2_ops_frac_batch64_exact_vs_64sq"]
    )
    proj_e2e_saved_pct = round(spec_share_comb_pct * (1.0 - ops_frac_exact), 2)
    early_stop_triggered = proj_e2e_saved_pct < EARLY_STOP_SPEEDUP_THRESHOLD_PCT

    step1_profile["combined_bounded_42mols"] = {
        "n_molecules": int(sum(bundle["datasets"][d]["n_mol"] for d in TARGET_DATASETS)),
        "stage_a_tokenize_s": round(comb_a, 4),
        "stage_b_graph_fp5286_s": round(comb_b, 4),
        "stage_c_spec_tower_s": round(comb_c, 4),
        "stage_d_h1_h2_score_s": round(comb_d, 4),
        "total_e2e_s": round(comb_tot, 4),
        "stage_shares_pct": {
            "stage_a_tokenize_pct": round(100.0 * comb_a / comb_tot, 2),
            "stage_b_graph_fp5286_pct": round(100.0 * comb_b / comb_tot, 2),
            "stage_c_spec_tower_pct": spec_share_comb_pct,
            "stage_d_h1_h2_score_pct": round(100.0 * comb_d / comb_tot, 2),
        },
        "projected_e2e_speedup_upper_bound_if_spec_zero_pct": spec_share_comb_pct,
        "projected_e2e_speedup_from_l2_ops_pct": proj_e2e_saved_pct,
        "astra_early_stop_gate": {
            "threshold_pct": EARLY_STOP_SPEEDUP_THRESHOLD_PCT,
            "triggered": early_stop_triggered,
            "spec_tower_share_combined_pct": spec_share_comb_pct,
            "projected_e2e_speedup_combined_pct": proj_e2e_saved_pct,
            "note": (
                f"Projected end-to-end speedup ({proj_e2e_saved_pct:.2f}%) is below 2.0% threshold."
                if early_stop_triggered
                else f"Spectrum tower is {spec_share_comb_pct:.2f}% of combined 4-stage wall time "
                f"(projected end-to-end speedup {proj_e2e_saved_pct:.2f}% >= 2.0%)."
            ),
        },
    }

    # ------------------------------------------------------------------
    # STEP 3a: Replay FP32 Parity & Rank Agreement (Exact + Bucket8)
    # ------------------------------------------------------------------
    _log("Step 3a: Computing trimmed_exact and trimmed_bucket8 replay parity & H12/T33 rank agreement...")
    scores_by_arm: dict[str, dict[str, dict[str, np.ndarray]]] = {
        "baseline": {ds: baseline_outputs[ds]["scores"] for ds in TARGET_DATASETS},
        "trimmed_exact": {},
        "trimmed_bucket8": {},
    }
    replay_parity: dict[str, Any] = {}

    for trim_arm, tmode in (("trimmed_exact", "exact"), ("trimmed_bucket8", "bucket8")):
        arm_par: dict[str, Any] = {}
        for ds in TARGET_DATASETS:
            b_res = baseline_outputs[ds]
            ds_b = bundle["datasets"][ds]
            spec_enc_t = _encode_tokenized_trimmed(
                scorer, b_res["tok_pack"], mode=tmode, batch_size=SPEC_BATCH_SIZE, bucket_width=BUCKET_WIDTH
            )
            sc_t = _score_stage_d(
                scorer,
                n_short=len(ds_b["smiles_short"]),
                order=b_res["order"],
                starts=b_res["starts"],
                ends=b_res["ends"],
                mol_form_groups=b_res["mol_form_groups"],
                spec_enc_by_pair=spec_enc_t,
            )
            scores_by_arm[trim_arm][ds] = sc_t
            arm_par[ds] = {
                "spec_tower_fp32": _compare_spec_enc(b_res["spec_enc"], spec_enc_t),
                "scorer_arrays_fp32": _compare_score_arrays(b_res["scores"], sc_t),
                "standalone_h12_ranks": _compare_standalone_h12_ranks(
                    b_res["scores"], sc_t, ds_b["mol_short"], ds_b["is_ans_short"], ds_b["n_mol"]
                ),
            }
        arm_par["full_stack_t33_ranks"] = _eval_full_stack_t33_parity(
            bundle, scores_by_arm, ann_keys, "baseline", trim_arm
        )
        replay_parity[trim_arm] = arm_par
        _log(
            f"  [Parity {trim_arm}] Enveda25 max|d_fp|={arm_par['enveda_natural_products']['spec_tower_fp32']['mean_fp_logits']['max_abs_diff']:.2e}, "
            f"max|d_h2|={arm_par['enveda_natural_products']['scorer_arrays_fp32']['h2']['max_abs_diff']:.2e}, "
            f"H12 flips={arm_par['enveda_natural_products']['standalone_h12_ranks']['answer_rank_flips']}, "
            f"T33 noref flips={arm_par['full_stack_t33_ranks']['by_dataset_mode']['enveda_natural_products__noref']['answer_rank_flips']}"
        )

    # ------------------------------------------------------------------
    # STEP 3b: Mandatory 10-Case Edge-Case Mask Suite
    # ------------------------------------------------------------------
    _log("Step 3b: Running mandatory 10-case edge-case mask parity suite...")
    edge_suite = _run_edge_case_suite(scorer)
    _log(f"  [Edge Suite] all_passed={edge_suite['all_passed']} ({len(edge_suite['cases'])} cases)")

    # ------------------------------------------------------------------
    # STEP 2a: Warm Alternating ABABAB Timings (1 pinned core)
    # ------------------------------------------------------------------
    _log("Step 2a: Running warm alternating ABABAB timings (1 pinned core)...")
    warm_spec_tower: dict[str, Any] = {}
    for ds in TARGET_DATASETS:
        tok_pack = baseline_outputs[ds]["tok_pack"]
        times_base: list[float] = []
        times_exact: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            _encode_tokenized_baseline(scorer, tok_pack, batch_size=SPEC_BATCH_SIZE)
            times_base.append(round(time.perf_counter() - t0, 4))

            t0 = time.perf_counter()
            _encode_tokenized_trimmed(scorer, tok_pack, mode="exact", batch_size=SPEC_BATCH_SIZE)
            times_exact.append(round(time.perf_counter() - t0, 4))

        # 1 warm reference pass for bucket8
        t0 = time.perf_counter()
        _encode_tokenized_trimmed(
            scorer, tok_pack, mode="bucket8", batch_size=SPEC_BATCH_SIZE, bucket_width=BUCKET_WIDTH
        )
        t_b8 = round(time.perf_counter() - t0, 4)

        mb = float(np.mean(times_base))
        me = float(np.mean(times_exact))
        warm_spec_tower[ds] = {
            "n_passes_ababab": 3,
            "n_rows": len(tok_pack["flat_toks"]),
            "baseline_s": times_base,
            "trimmed_exact_s": times_exact,
            "baseline_mean_s": round(mb, 4),
            "baseline_median_s": round(float(np.median(times_base)), 4),
            "trimmed_exact_mean_s": round(me, 4),
            "trimmed_exact_median_s": round(float(np.median(times_exact)), 4),
            "trimmed_exact_speedup_x": round(mb / me, 4) if me > 0 else None,
            "trimmed_exact_wall_saved_pct": round(100.0 * (mb - me) / mb, 2) if mb > 0 else None,
            "trimmed_bucket8_1pass_s": t_b8,
            "trimmed_bucket8_speedup_x": round(mb / t_b8, 4) if t_b8 > 0 else None,
            "trimmed_bucket8_wall_saved_pct": round(100.0 * (mb - t_b8) / mb, 2) if mb > 0 else None,
        }
        _log(
            f"  [Warm Spec {ds}] base={mb:.3f}s | exact={me:.3f}s ({mb/me:.2f}x, {100*(mb-me)/mb:+.1f}%) | "
            f"bucket8={t_b8:.3f}s ({mb/t_b8:.2f}x, {100*(mb-t_b8)/mb:+.1f}%)"
        )

    cb_s = sum(warm_spec_tower[d]["baseline_mean_s"] for d in TARGET_DATASETS)
    ce_s = sum(warm_spec_tower[d]["trimmed_exact_mean_s"] for d in TARGET_DATASETS)
    warm_spec_tower["combined_bounded_42mols"] = {
        "baseline_mean_s": round(cb_s, 4),
        "trimmed_exact_mean_s": round(ce_s, 4),
        "trimmed_exact_speedup_x": round(cb_s / ce_s, 4) if ce_s > 0 else None,
        "trimmed_exact_wall_saved_pct": round(100.0 * (cb_s - ce_s) / cb_s, 2) if cb_s > 0 else None,
    }

    # Warm alternating ABAB full 4-stage E2E on TIMS Bench (2x ABAB) + warm tok+spec+h1h2 (2x ABAB) on Enveda25
    tb_e2e_base: list[float] = []
    tb_e2e_exact: list[float] = []
    for _ in range(2):
        rb = _run_4stage_timed(scorer, bundle["datasets"]["timsbench_plant_standards"], spec_mode="baseline", clear_smi_cache=True)
        tb_e2e_base.append(rb["total_e2e_s"])
        rt = _run_4stage_timed(scorer, bundle["datasets"]["timsbench_plant_standards"], spec_mode="trimmed_exact", clear_smi_cache=True)
        tb_e2e_exact.append(rt["total_e2e_s"])

    # Ensure Enveda25 SMILES cached once, then 2x ABAB warm tok+spec+h1h2
    scorer._ensure_smiles_encoded(bundle["datasets"]["enveda_natural_products"]["smiles_short"])
    env_ng_base: list[float] = []
    env_ng_exact: list[float] = []
    for _ in range(2):
        rb = _run_4stage_timed(scorer, bundle["datasets"]["enveda_natural_products"], spec_mode="baseline", clear_smi_cache=False)
        env_ng_base.append(rb["total_e2e_s"])
        rt = _run_4stage_timed(scorer, bundle["datasets"]["enveda_natural_products"], spec_mode="trimmed_exact", clear_smi_cache=False)
        env_ng_exact.append(rt["total_e2e_s"])

    fb_m, ft_m = float(np.mean(tb_e2e_base)), float(np.mean(tb_e2e_exact))
    enb_m, ent_m = float(np.mean(env_ng_base)), float(np.mean(env_ng_exact))
    warm_e2e = {
        "timsbench_full_4stage_uncached_abab": {
            "n_passes": 2,
            "baseline_s": tb_e2e_base,
            "trimmed_exact_s": tb_e2e_exact,
            "baseline_mean_s": round(fb_m, 4),
            "trimmed_exact_mean_s": round(ft_m, 4),
            "speedup_x": round(fb_m / ft_m, 4) if ft_m > 0 else None,
            "wall_saved_pct": round(100.0 * (fb_m - ft_m) / fb_m, 2) if fb_m > 0 else None,
        },
        "enveda25_warm_smiles_cache_tok_spec_h1h2_abab": {
            "n_passes": 2,
            "baseline_s": env_ng_base,
            "trimmed_exact_s": env_ng_exact,
            "baseline_mean_s": round(enb_m, 4),
            "trimmed_exact_mean_s": round(ent_m, 4),
            "speedup_x": round(enb_m / ent_m, 4) if ent_m > 0 else None,
            "wall_saved_pct": round(100.0 * (enb_m - ent_m) / enb_m, 2) if enb_m > 0 else None,
        },
    }
    _log(
        f"  [Warm E2E] timsbench 4-stage(2x): base={fb_m:.2f}s vs exact={ft_m:.2f}s ({100*(fb_m-ft_m)/fb_m:+.2f}%) | "
        f"enveda25 tok+spec+h1h2(2x): base={enb_m:.2f}s vs exact={ent_m:.2f}s ({100*(enb_m-ent_m)/enb_m:+.2f}%)"
    )

    del baseline_outputs, scorer
    gc.collect()

    # ------------------------------------------------------------------
    # STEP 2b: Cold Isolated Fresh Subprocesses (Baseline vs Trimmed Exact)
    # ------------------------------------------------------------------
    _log(f"Step 2b: Running isolated cold subprocesses pinned to core {pinned_core} (full 4-stage E2E + Peak RAM)...")
    cold_results: dict[str, Any] = {}
    sub_env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
        "ARROW_NUM_THREADS",
    ):
        sub_env[k] = "1"

    with tempfile.TemporaryDirectory(prefix="w13c1_peak_trim_") as tmpd:
        for cmode in ("baseline", "trimmed_exact"):
            out_p = Path(tmpd) / f"cold_{cmode}.json"
            cmd = [
                "taskset",
                "-c",
                str(pinned_core),
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                "--worker-cold",
                cmode,
                "--worker-out",
                str(out_p),
            ]
            subprocess.run(cmd, env=sub_env, check=True)
            cold_results[cmode] = json.loads(out_p.read_text(encoding="utf-8"))
            assert cold_results[cmode]["threads_start"]["torch_num_threads"] == 1
            assert cold_results[cmode]["threads_end"]["torch_num_threads"] == 1
            assert cold_results[cmode]["threads_start"]["cpu_affinity"] == [pinned_core]
            assert cold_results[cmode]["threads_end"]["cpu_affinity"] == [pinned_core]
            _log(
                f"  [Cold Subproc {cmode}] comb_e2e={cold_results[cmode]['combined']['total_e2e_s']:.2f}s, "
                f"comb_spec={cold_results[cmode]['combined']['stage_c_spec_tower_s']:.2f}s, "
                f"VmHWM={cold_results[cmode]['peak_ram_vm_hwm_mb']} MiB, "
                f"ru_maxrss={cold_results[cmode]['peak_ram_ru_maxrss_mb']} MiB"
            )

    cb = cold_results["baseline"]
    ct = cold_results["trimmed_exact"]
    cb_e2e = cb["combined"]["total_e2e_s"]
    ct_e2e = ct["combined"]["total_e2e_s"]
    cb_spec = cb["combined"]["stage_c_spec_tower_s"]
    ct_spec = ct["combined"]["stage_c_spec_tower_s"]
    cold_deltas: dict[str, Any] = {
        "combined_bounded_42mols": {
            "spec_speedup_x": round(cb_spec / ct_spec, 4) if ct_spec > 0 else None,
            "spec_wall_saved_pct": round(100.0 * (cb_spec - ct_spec) / cb_spec, 2) if cb_spec > 0 else None,
            "e2e_speedup_x": round(cb_e2e / ct_e2e, 4) if ct_e2e > 0 else None,
            "e2e_wall_saved_pct": round(100.0 * (cb_e2e - ct_e2e) / cb_e2e, 2) if cb_e2e > 0 else None,
            "delta_vm_hwm_mb": (
                round(ct["peak_ram_vm_hwm_mb"] - cb["peak_ram_vm_hwm_mb"], 3)
                if (ct["peak_ram_vm_hwm_mb"] is not None and cb["peak_ram_vm_hwm_mb"] is not None)
                else None
            ),
            "delta_ru_maxrss_mb": round(ct["peak_ram_ru_maxrss_mb"] - cb["peak_ram_ru_maxrss_mb"], 3),
        },
        "per_dataset": {},
    }
    for ds in TARGET_DATASETS:
        ds_b = cb["per_dataset"][ds]
        ds_t = ct["per_dataset"][ds]
        cold_deltas["per_dataset"][ds] = {
            "spec_speedup_x": round(ds_b["stage_c_spec_tower_s"] / ds_t["stage_c_spec_tower_s"], 4),
            "spec_wall_saved_pct": round(
                100.0 * (ds_b["stage_c_spec_tower_s"] - ds_t["stage_c_spec_tower_s"]) / ds_b["stage_c_spec_tower_s"], 2
            ),
            "e2e_speedup_x": round(ds_b["total_e2e_s"] / ds_t["total_e2e_s"], 4),
            "e2e_wall_saved_pct": round(
                100.0 * (ds_b["total_e2e_s"] - ds_t["total_e2e_s"]) / ds_b["total_e2e_s"], 2
            ),
        }

    end_env = _snapshot_thread_and_affinity()
    elapsed_total_s = round(time.perf_counter() - t_pilot0, 2)

    parity_ok = (
        edge_suite["all_passed"]
        and replay_parity["trimmed_exact"]["enveda_natural_products"]["standalone_h12_ranks"]["answer_rank_flips"] == 0
        and replay_parity["trimmed_exact"]["timsbench_plant_standards"]["standalone_h12_ranks"]["answer_rank_flips"] == 0
        and all(
            v["answer_rank_flips"] == 0 and v["full_candidate_order_flips"] == 0
            for v in replay_parity["trimmed_exact"]["full_stack_t33_ranks"]["by_dataset_mode"].values()
        )
    )
    warm_spec_saved = warm_spec_tower["combined_bounded_42mols"]["trimmed_exact_wall_saved_pct"]
    warm_spec_x = warm_spec_tower["combined_bounded_42mols"]["trimmed_exact_speedup_x"]
    cold_e2e_saved = cold_deltas["combined_bounded_42mols"]["e2e_wall_saved_pct"]
    cold_spec_saved = cold_deltas["combined_bounded_42mols"]["spec_wall_saved_pct"]

    if not parity_ok:
        rec_verdict = "DO_NOT_SHIP_PARITY_FAILURE"
        rec_reason = "Parity or rank-agreement check failed."
    elif cold_e2e_saved is not None and cold_e2e_saved >= 5.0:
        rec_verdict = "WORTH_IMPLEMENTING_IN_PRODUCTION"
        rec_reason = (
            f"Exact FP32 parity (0 rank flips on H12 and T33 noref/twins, 10/10 edge cases pass) with "
            f"{warm_spec_x:.2f}x ({warm_spec_saved:.1f}% saved) warm spectrum-tower speedup and "
            f"{cold_e2e_saved:.2f}% cold full 4-stage CPU end-to-end savings."
        )
    else:
        rec_verdict = "LOW_END_TO_END_ROI_ON_CPU_DEFER_OR_OPTIONAL"
        env_b8_saved = warm_spec_tower["enveda_natural_products"]["trimmed_bucket8_wall_saved_pct"]
        tb_b8_saved = warm_spec_tower["timsbench_plant_standards"]["trimmed_bucket8_wall_saved_pct"]
        rec_reason = (
            f"Exact FP32 parity (0 rank flips on H12 and T33 noref/twins, 10/10 edge cases pass) and "
            f"{warm_spec_x:.2f}x ({warm_spec_saved:.1f}% saved) warm / {cold_spec_saved:.1f}% cold "
            f"spectrum-tower speedup for trimmed_exact (and +{env_b8_saved:.1f}% Enveda25 / +{tb_b8_saved:.1f}% "
            f"TIMS Bench warm spec-tower savings for trimmed_bucket8), but spectrum tower is only "
            f"{spec_share_comb_pct:.2f}% of combined 4-stage CPU wall time (graph+FP5286 is "
            f"{step1_profile['combined_bounded_42mols']['stage_shares_pct']['stage_b_graph_fp5286_pct']:.1f}%), "
            f"yielding {cold_e2e_saved:.2f}% cold full 4-stage CPU end-to-end savings."
        )

    report: dict[str, Any] = {
        "schema_version": "diag_w13c1_peak_trim/v1",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_total_s": elapsed_total_s,
        "env_and_locks": {
            "threads_start": start_env,
            "threads_end": end_env,
            "torch_num_threads": start_env["torch_num_threads"],
            "torch_num_interop_threads": start_env["torch_num_interop_threads"],
            "device": "cpu",
            "use_amp": False,
            "spec_batch_size": SPEC_BATCH_SIZE,
            "mol_batch_size": MOL_BATCH_SIZE,
            "bucket_width": BUCKET_WIDTH,
            "per_candidate_formula": True,
            "infer_missing_adduct": True,
            "enveda_bounded_slice_n_mols": ENVEDA_SLICE_N_MOLS,
            "enveda_bounded_slice_note": (
                "Deterministic first 25 Enveda dev04 molecules sorted by molecule_id; bounded to keep "
                "strictly single-core (taskset -c 31) total runtime <= 3 minutes. Full 168-mol / 423-scan "
                "Enveda raw peak-length distribution is also reported verbatim."
            ),
            "pre_cap_incident_and_root_cause": (
                "An earlier unpinned run (PID 1588103) spiked to 25.9 real cores across 37 threads at "
                "09:36 UTC despite OMP_NUM_THREADS=1 / MKL_NUM_THREADS=1 / OPENBLAS_NUM_THREADS=1. "
                "Direct diagnostic verification showed that without Linux CPU affinity pinning before "
                "Python startup, PyTorch initializes interop=32 threads, Numba defaults to 32 threads, "
                "and PyArrow initializes an 8-thread IO pool. All pre-cap timings from PID 1588103 were "
                "discarded and are NOT reported; every timing in this report comes exclusively from a "
                "fresh run launched under `taskset -c 31` with kernel-verified single-core affinity."
            ),
            "ckpt_path": str(CKPT_PATH),
            "ckpt_sha256": _sha256(CKPT_PATH),
            "compute_units": 0.0,
            "casmi_files_read": 0,
            "sealed_1_3_files_read": 0,
            "external_check_rows_dropped": int(bundle["ext_rows_dropped"]),
            "timsbench_parity_view_notice": (
                "evaluation_runs/timsbench_plant_standards/up_to_3_spectra/spectra/spectra.parquet "
                "(44 scans across 17 dev04 molecules) is a documented conditional-adduct parity view "
                "against dev04_cube, used solely for controlled replay benchmarking and parity verification."
            ),
        },
        "length_distributions": length_dists,
        "step1_baseline_4stage_profile": step1_profile,
        "step2_throughput_and_ram": {
            "cold_isolated_subprocesses": cold_results,
            "cold_deltas": cold_deltas,
            "warm_alternating_ababab": {
                "spectrum_tower_only": warm_spec_tower,
                "end_to_end_score_shortlist": warm_e2e,
            },
        },
        "step3_fp32_parity_and_ranks": {
            "replay_parity": replay_parity,
            "edge_case_mask_suite": edge_suite,
        },
        "recommendation": {
            "verdict": rec_verdict,
            "parity_ok": parity_ok,
            "reason": rec_reason,
        },
    }

    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"Done in {elapsed_total_s:.2f}s -> {REPORT_JSON}")
    _log(f"Recommendation: {rec_verdict} — {rec_reason}")


if __name__ == "__main__":
    main()
