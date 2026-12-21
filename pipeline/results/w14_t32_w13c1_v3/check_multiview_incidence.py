"""Measure multi-spectrum molecule incidence (V > 1 views across polarities and adducts).

Evaluates:
  - `enveda_0_4` (Enveda natural products, folds 0-4, primary denominator)
  - `np_both_polarities` (Public natural products with both + and - polarities) and
    `public_natural_products` overall (primary denominator)
  - `boardsim_ac dev_2_3` (open 2/3 split only via `boardsim_ac_data.filter_manifest_by_split`)
  - `w13_unified_timstof_pack` `real_spectra.parquet` (training multi-view availability)

Strict locks:
  - ZERO `sealed_1_3` reads
  - ZERO `external_check` / CASMI reads (`casmi_files_read == 0`)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "multiview_incidence.json"


def _norm_pol(pol: Any, adduct: Any) -> str:
    p = str(pol or "").strip().lower()
    if p in ("+", "pos", "positive", "1"):
        return "+"
    if p in ("-", "neg", "negative", "0"):
        return "-"
    a = str(adduct or "").strip()
    if a.endswith("+"):
        return "+"
    if a.endswith("-"):
        return "-"
    return "?"


def _summarize_views(mol_views: dict[str, list[tuple[str, str]]]) -> dict[str, Any]:
    """Summarize view count, multi-adduct, and dual-polarity incidence from `{mol_id: [(pol, adduct), ...]}`."""
    n_mols = len(mol_views)
    if n_mols == 0:
        return {
            "n_molecules": 0,
            "n_spectra": 0,
            "n_v_gt_1": 0,
            "frac_v_gt_1": 0.0,
            "n_multi_adduct": 0,
            "frac_multi_adduct": 0.0,
            "n_dual_polarity": 0,
            "frac_dual_polarity": 0.0,
            "mean_views": 0.0,
            "max_views": 0,
            "view_count_hist": {},
        }
    v_counts: list[int] = []
    n_multi_add = 0
    n_dual_pol = 0
    hist: dict[str, int] = {}
    for views in mol_views.values():
        v = len(views)
        v_counts.append(v)
        k = str(v) if v <= 6 else "7+"
        hist[k] = hist.get(k, 0) + 1
        adducts = {a for _, a in views if a}
        pols = {p for p, _ in views if p in ("+", "-")}
        if len(adducts) > 1:
            n_multi_add += 1
        if len(pols) > 1:
            n_dual_pol += 1
    n_v_gt_1 = sum(1 for v in v_counts if v > 1)
    return {
        "n_molecules": int(n_mols),
        "n_spectra": int(sum(v_counts)),
        "n_v_gt_1": int(n_v_gt_1),
        "frac_v_gt_1": round(n_v_gt_1 / n_mols, 4),
        "n_multi_adduct": int(n_multi_add),
        "frac_multi_adduct": round(n_multi_add / n_mols, 4),
        "n_dual_polarity": int(n_dual_pol),
        "frac_dual_polarity": round(n_dual_pol / n_mols, 4),
        "mean_views": round(float(np.mean(v_counts)), 3),
        "max_views": int(max(v_counts)),
        "view_count_hist": dict(sorted(hist.items(), key=lambda kv: (99 if kv[0] == "7+" else int(kv[0])))),
    }


def _load_catalog_views(dataset_name: str) -> dict[str, list[tuple[str, str]]]:
    if "casmi" in dataset_name.lower():
        raise RuntimeError(f"STRICT CASMI LOCK: refusing to read {dataset_name}")
    qp = catalog.query_path(dataset_name)
    tbl = pq.read_table(qp, columns=["molecule_id", "adduct", "ionization_mode"])
    mids = tbl["molecule_id"].to_pylist()
    adds = tbl["adduct"].to_pylist()
    pols = tbl["ionization_mode"].to_pylist()
    out: dict[str, list[tuple[str, str]]] = {}
    for m, a, p in zip(mids, adds, pols):
        out.setdefault(str(m), []).append((_norm_pol(p, a), str(a or "")))
    return out


def main() -> int:
    # 1. enveda_0_4 (primary denominator, folds 0-4)
    env_pop = catalog.population("enveda_natural_products")
    env_elig = env_pop[env_pop["in_primary_denominator"].astype(bool)]
    if "fold" in env_elig.columns:
        env_elig = env_elig[env_elig["fold"].isin([0, 1, 2, 3, 4, "0", "1", "2", "3", "4"])]
    env_ids = set(env_elig["case_id"].astype(str).tolist())
    env_all_views = _load_catalog_views("enveda_natural_products")
    env_views = {m: env_all_views.get(m, []) for m in env_ids if env_all_views.get(m)}

    # 2. public_natural_products & np_both_polarities
    np_pop = catalog.population("public_natural_products")
    np_elig = np_pop[np_pop["in_primary_denominator"].astype(bool)]
    np_ids = set(np_elig["case_id"].astype(str).tolist())
    np_all_views = _load_catalog_views("public_natural_products")
    np_views = {m: np_all_views.get(m, []) for m in np_ids if np_all_views.get(m)}
    np_both_views = {
        m: vs
        for m, vs in np_views.items()
        if len({p for p, _ in vs if p in ("+", "-")}) > 1
    }

    # 3. boardsim_ac dev_2_3 (strictly open dev_2_3 split; ZERO sealed_1_3 reads!)
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev23 = BAD.filter_manifest_by_split(
        manifest_full, split="dev_2_3", sealed_confirm_locked=False
    )
    if "in_primary_pool" in manifest_dev23.columns:
        manifest_dev23 = manifest_dev23[manifest_dev23["in_primary_pool"].astype(bool)]

    ds_cache: dict[str, dict[str, list[tuple[str, str]]]] = {}
    bs_views: dict[str, list[tuple[str, str]]] = {}
    for _, row in manifest_dev23.iterrows():
        ds = str(row["dataset"])
        mid = str(row["molecule_id"])
        if ds not in ds_cache:
            if ds in ("enveda_natural_products", "public_natural_products", "gnps_timstof_stress", "timsbench_plant_standards"):
                ds_cache[ds] = _load_catalog_views(ds)
            else:
                ds_cache[ds] = {}
        vs = ds_cache[ds].get(mid)
        if vs:
            bs_views[f"{ds}::{mid}"] = vs

    # 4. w13_unified_timstof_pack real_spectra.parquet training pool multi-view incidence
    pack_real_path = INPUTS / "w13_unified_timstof_pack" / "real_spectra.parquet"
    pack_views_summary: dict[str, Any] = {}
    if pack_real_path.is_file():
        rt = pq.read_table(pack_real_path, columns=["mol_idx", "adduct", "polarity"])
        r_mid = rt["mol_idx"].to_numpy(zero_copy_only=False)
        r_add = rt["adduct"].to_pylist()
        r_pol = rt["polarity"].to_pylist()
        p_views: dict[str, list[tuple[str, str]]] = {}
        for m, a, p in zip(r_mid, r_add, r_pol):
            p_views.setdefault(str(int(m)), []).append((_norm_pol(p, a), str(a or "")))
        pack_views_summary = _summarize_views(p_views)

    report = {
        "schema_version": "w14_t32_multiview_incidence/v1",
        "locks": {
            "casmi_files_read": 0,
            "sealed_1_3_read": False,
            "external_check_read": False,
        },
        "datasets": {
            "enveda_0_4": _summarize_views(env_views),
            "np_both_polarities": _summarize_views(np_both_views),
            "public_natural_products_primary": _summarize_views(np_views),
            "boardsim_ac_dev_2_3": _summarize_views(bs_views),
            "w13_pack_real_spectra": pack_views_summary,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
