"""Compute exact descriptive statistics behind T24 README.md (0 CU, 0 CASMI reads).

Outputs pipeline/results/w14_t24_timstof_templates/descriptive_stats.json so every
number cited in README.md, summary.json, and the proposed graveyard.jsonl line is
reproducibly backed by a committed script and JSON.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS, OUT
from pipeline.results.pregate_pg01_pack_audit.run_pg01_domain_audit import (
    _load_domains_and_templates,
)
from pipeline.results.pregate_pg01_pack_audit.sim_augment import (
    FEATURE_NAMES_NO_ADDUCT,
    SHARED_SIM_ADDUCTS,
    extract_spectrum_features,
)
from pipeline.subformula_ranker.sim_augment import (
    SimAugmentConfig,
    TimstofTemplateBank,
    augment_sim_batch_from_timstof_bank,
    classify_adduct_class,
)
from pipeline.threading_guard import configure_worker_threads

TIMSBENCH_PATH = INPUTS / "w12_timsbench_iimn" / "timsbench_27studies_spectra.parquet"
PIPER_PATH = INPUTS / "track3_timstof_ssl_piper" / "spectra.parquet"
OUT_NPZ = OUT / "w14_t24_timstof_templates" / "timstof_np_templates.npz"
OUT_JSON = Path(__file__).resolve().parent / "descriptive_stats.json"


def _summarize_features(X: np.ndarray) -> dict[str, float]:
    idx = {name: i for i, name in enumerate(FEATURE_NAMES_NO_ADDUCT)}
    return {
        "n_rows": int(len(X)),
        "median_ce_ev_clipped": round(float(np.median(X[:, idx["ce_ev_clipped"]])), 4),
        "frac_ce_missing": round(float(np.mean(X[:, idx["is_ce_missing"]])), 4),
        "frac_stepped_ce": round(float(np.mean(X[:, idx["is_stepped_ce"]])), 4),
        "median_num_peaks": round(float(np.median(X[:, idx["num_peaks"]])), 2),
        "median_min_inten": round(float(np.median(X[:, idx["min_inten"]])), 5),
        "median_q50_inten": round(float(np.median(X[:, idx["q50_inten"]])), 5),
        "median_frac_lt_005": round(float(np.median(X[:, idx["frac_lt_005"]])), 4),
        "median_frac_lt_01": round(float(np.median(X[:, idx["frac_lt_01"]])), 4),
        "median_precursor_peak_ratio": round(float(np.median(X[:, idx["precursor_peak_ratio"]])), 5),
    }


def main() -> None:
    t0 = time.perf_counter()
    configure_worker_threads(1)
    rng = np.random.default_rng(20261205)

    # 1. Exact full-pool metadata on timsbench_27studies (non-piper used rows)
    tb = pq.read_table(
        TIMSBENCH_PATH,
        columns=["precursor_mz", "polarity", "adduct_raw", "ce_ev", "ce_raw", "mz", "inten", "overlaps_piper_study"],
    )
    not_piper = ~tb["overlaps_piper_study"].to_numpy()
    tb_used_idx = np.where(not_piper)[0]
    tb_ce_all = tb["ce_ev"].to_numpy()[tb_used_idx]
    tb_ce_raw_used = [tb["ce_raw"][int(i)].as_py() or "" for i in tb_used_idx]
    tb_add_used = [tb["adduct_raw"][int(i)].as_py() or "" for i in tb_used_idx]
    tb_pol_used = [tb["polarity"][int(i)].as_py() or "" for i in tb_used_idx]

    tb_missing_ce_n = int((~np.isfinite(tb_ce_all)).sum())
    tb_stepped_n = int(sum(("," in s) or ("-" in s) for s in tb_ce_raw_used))
    tb_protonated_n = int(sum(classify_adduct_class(a) == 1 for a in tb_add_used))
    tb_alkali_n = int(sum(classify_adduct_class(a) == 2 for a in tb_add_used))
    tb_neg_n = int(sum(p == "-" for p in tb_pol_used))

    # Fixed-seed 20,000-row sample for timsbench spectral feature medians
    tb_samp_idx = np.sort(rng.choice(tb_used_idx, size=20000, replace=False))
    tb_sub = tb.take(tb_samp_idx)
    tb_ce_s = tb_sub["ce_ev"].to_numpy().astype(np.float64)
    tb_ce_s = np.where(np.isfinite(tb_ce_s), tb_ce_s, -1.0)
    tb_stp_s = np.array([("," in (s or "")) or ("-" in (s or "")) for s in tb_sub["ce_raw"].to_pylist()], dtype=bool)
    X_tb, _ = extract_spectrum_features(
        tb_sub["mz"].to_pylist(),
        tb_sub["inten"].to_pylist(),
        tb_sub["precursor_mz"].to_numpy(),
        tb_ce_s,
        tb_stp_s,
        ["[M+H]+"] * len(tb_samp_idx),
        include_adduct=False,
    )

    # 2. Exact full-pool metadata on piper_ssl (kept & ~excluded_overlap)
    pp = pq.read_table(
        PIPER_PATH,
        columns=["precursor_mz", "polarity", "collision_energy_ev", "mz", "intensity", "kept", "excluded_overlap"],
    )
    pp_used_idx = np.where(pp["kept"].to_numpy() & (~pp["excluded_overlap"].to_numpy()))[0]
    pp_ce_all = pp["collision_energy_ev"].to_numpy()[pp_used_idx]
    pp_pol_used = [pp["polarity"][int(i)].as_py() or "" for i in pp_used_idx]
    pp_ce20_n = int(np.sum(np.isclose(pp_ce_all, 20.0)))
    pp_neg_n = int(sum(p == "-" for p in pp_pol_used))

    pp_samp_idx = np.sort(rng.choice(pp_used_idx, size=20000, replace=False))
    pp_sub = pp.take(pp_samp_idx)
    X_pp, _ = extract_spectrum_features(
        pp_sub["mz"].to_pylist(),
        pp_sub["intensity"].to_pylist(),
        pp_sub["precursor_mz"].to_numpy(),
        pp_sub["collision_energy_ev"].to_numpy().astype(np.float64),
        np.zeros(len(pp_samp_idx), dtype=bool),
        ["[M+H]+"] * len(pp_samp_idx),
        include_adduct=False,
    )

    # 3. Stored timstof_np_templates.npz exact stats
    with np.load(OUT_NPZ, allow_pickle=False) as z:
        bin_keys = z["bin_keys"]
        bin_counts = z["bin_counts"]
        tpl_is_stepped = z["tpl_is_stepped"]
        tpl_k_peaks = z["tpl_k_peaks"]
    prot_bin_mask = bin_keys[:, 1] == 1
    prot_pool_rows = int(bin_counts[prot_bin_mask].sum())
    total_pool_rows = int(bin_counts.sum())
    stored_stepped_n = int(tpl_is_stepped.sum())

    # 4. Exact PG-01 domains (enveda_0_4 all & shared-3, real_mix e180 share, timstof_np_unlabelled augmented sims)
    domains, _ = _load_domains_and_templates(n_per_domain=8000, seed=20261204)
    env = domains["enveda_0_4"]
    X_env_all, _ = extract_spectrum_features(
        env["mz_clean001"], env["inten_clean001"], env["precursor_mz"], env["ce_ev"], env["is_stepped_ce"], env["adduct"], include_adduct=False
    )
    env_sh_mask = np.array([a in SHARED_SIM_ADDUCTS for a in env["adduct"]], dtype=bool)
    X_env_sh = X_env_all[env_sh_mask]

    shared = set(SHARED_SIM_ADDUCTS)
    n_e180_sh = sum(1 for a in domains["real_e180"]["adduct"] if a in shared)
    n_other_sh = sum(1 for a in domains["real_other"]["adduct"] if a in shared)

    # Augment exact 16,000 sims with TimstofTemplateBank (matching run_t24_domain_killtest.py)
    bank = TimstofTemplateBank.from_npz(OUT_NPZ)
    cfg_tims = SimAugmentConfig(template_source="timstof_np_unlabelled")
    aug_X_parts: list[np.ndarray] = []
    mh_ce40_peaks: list[int] = []
    for idx_d, name in enumerate(("glacier_v2_coconut", "glacier_v2_cho50k")):
        d = domains[name]
        mzs, intens, ces, stepped = augment_sim_batch_from_timstof_bank(
            d["mz"],
            d["inten"],
            d["precursor_mz"],
            d["ce_ev"],
            d["is_stepped_ce"],
            d["adduct"],
            bank,
            seed=20261204 + (idx_d + 2) * 1009,
            cfg=cfg_tims,
        )
        Xd, _ = extract_spectrum_features(
            mzs, intens, d["precursor_mz"], ces, stepped, d["adduct"], include_adduct=False
        )
        aug_X_parts.append(Xd)
        for m_arr, add, ce_raw in zip(mzs, d["adduct"], d["ce_ev"]):
            if add == "[M+H]+" and abs(float(ce_raw) - 40.0) < 1e-3:
                mh_ce40_peaks.append(len(m_arr))
    X_aug_tims = np.vstack(aug_X_parts)

    payload: dict[str, Any] = {
        "schema_version": "w14_t24_descriptive_stats/v1",
        "casmi_files_read": 0,
        "enveda_0_4_clean001_all": {
            **_summarize_features(X_env_all),
            "n_stepped_ce": int(np.sum(env["is_stepped_ce"])),
        },
        "enveda_0_4_clean001_shared3": {
            **_summarize_features(X_env_sh),
            "n_stepped_ce": int(np.sum(env["is_stepped_ce"][env_sh_mask])),
        },
        "timsbench_27studies_non_piper": {
            "n_used_rows": int(len(tb_used_idx)),
            "n_missing_ce": tb_missing_ce_n,
            "frac_missing_ce": round(tb_missing_ce_n / len(tb_used_idx), 4),
            "n_stepped_ce_flagged": tb_stepped_n,
            "frac_stepped_ce_flagged": round(tb_stepped_n / len(tb_used_idx), 4),
            "n_protonated_labelled": tb_protonated_n,
            "n_alkali_labelled": tb_alkali_n,
            "n_negative_polarity": tb_neg_n,
            "sample_20k_features": _summarize_features(X_tb),
        },
        "piper_ssl_kept_non_overlap": {
            "n_used_rows": int(len(pp_used_idx)),
            "n_ce_20ev": pp_ce20_n,
            "frac_ce_20ev": round(pp_ce20_n / len(pp_used_idx), 4),
            "n_stepped_ce": 0,
            "n_negative_polarity": pp_neg_n,
            "sample_20k_features": _summarize_features(X_pp),
        },
        "stored_timstof_npz": {
            "total_ingested_rows": total_pool_rows,
            "protonated_bin_rows": prot_pool_rows,
            "frac_protonated_bin_rows": round(prot_pool_rows / total_pool_rows, 5),
            "n_stored_templates": int(len(tpl_is_stepped)),
            "n_stored_stepped": stored_stepped_n,
            "frac_stored_stepped": round(stored_stepped_n / len(tpl_is_stepped), 4),
            "median_stored_k_peaks": round(float(np.median(tpl_k_peaks)), 2),
        },
        "augmented_sims_timstof_np_unlabelled": {
            **_summarize_features(X_aug_tims),
            "mh_ce40_n_rows": int(len(mh_ce40_peaks)),
            "mh_ce40_median_num_peaks": round(float(np.median(mh_ce40_peaks)), 2),
        },
        "legacy_pg01_real_mix_eval_composition": {
            "n_real_e180_shared3": int(n_e180_sh),
            "n_real_other_shared3": int(n_other_sh),
            "n_total_shared3": int(n_e180_sh + n_other_sh),
            "frac_real_e180_shared3": round(n_e180_sh / max(n_e180_sh + n_other_sh, 1), 4),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
