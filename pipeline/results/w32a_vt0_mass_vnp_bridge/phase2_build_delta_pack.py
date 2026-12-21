#!/usr/bin/env python3
"""Wave 32A Phase 2 — Step 2 (0.0 CU Local CPU, <= 4 workers, nice -n 10):
Fail-Closed 6-Cache Manifest & 15-Pair `0.000e+00` Pointwise Invariance Verification
(`W19A + W20C + W23B + W24B + W26B + W30A`), Blind Delta Pack Builder (`clean_lp_top400`,
and `clean_lp_top400 ∪ clean_lp_all` if `all` adds `< 500` extra net-new pairs!), and
Fresh Slate-Matched Blind `F7-AnaCross` Packing (`t72_violations == 0`, `0` truth columns).

Zero GPU compute (0.0 CU), zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt`
overlap, zero Tier-2 parents, `allow_pickle=False` everywhere.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, OpenedPathManifest  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as W19A_P2  # noqa: E402
from pipeline.results.w30a_u3_clean_np_rxns import phase2_build_delta_pack as W30A_P2B  # noqa: E402

OUT_DIR = OUT / "w32a_vt0_mass_vnp_bridge"
CACHE_SNAP_DIR = OUT_DIR / "caches"
PACK_DIR = OUT_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"

W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W23B_BUILD = Path("/home/dean/mass-spec-w23b-mass-vnp-v3-reach/build/w23b_mass_vnp_v3_reach")
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W26B_BUILD = Path("/home/dean/mass-spec-w26b-c3-2step-mitm-reach/build/w26b_c3_2step_mitm_reach")
W30A_BUILD = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns")

POINTWISE_COLS = W30A_P2B.POINTWISE_COLS
REQUIRED_FINITE_PW_COLS = W30A_P2B.REQUIRED_FINITE_PW_COLS

CACHE_ORDER_6: tuple[tuple[str, str], ...] = (
    ("w19a", "w19a_neural_cache"),
    ("w20c", "w20c_neural_cache"),
    ("w23b", "w23b_neural_cache"),
    ("w24b", "w24b_neural_cache"),
    ("w26b", "w26b_neural_cache"),
    ("w30a", "w30a_neural_cache"),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_and_write_cache_manifest(manifest_path: Path = DEFAULT_CACHE_MANIFEST) -> dict[str, Any]:
    """Build fail-closed SHA-256 hash-pinned 6-cache manifest for Wave 32A Phase 2."""
    specs: list[tuple[str, Path, str]] = [
        ("w19a_neural_cache", W20C_BUILD / "w19a_top50_neural_scores_dev23.parquet", "W19A verified T4 neural cache (61,805 dev_2_3 rows)"),
        ("w20c_neural_cache", W20C_BUILD / "top25_neural_scores_dev23.parquet", "W20C verified T4 neural cache (32,428 dev_2_3 rows)"),
        ("w23b_neural_cache", W23B_BUILD / "top25_neural_scores_dev23.parquet", "W23B verified T4 neural cache (31,349 dev_2_3 rows)"),
        ("w24b_neural_cache", W24B_BUILD / "top25_neural_scores_dev23.parquet", "W24B verified T4 neural cache (31,078 dev_2_3 rows)"),
        ("w26b_neural_cache", W26B_BUILD / "top30_neural_scores_dev23.parquet", "W26B verified L4 neural cache (37,842 dev_2_3 rows)"),
        ("w30a_neural_cache", W30A_BUILD / "top25_union_neural_scores_dev23.parquet", "W30A verified T4 union neural cache (37,089 dev_2_3 rows)"),
        ("w30a_b2_neural_cache", W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet", "W30A U3_B2_bio exact baseline neural cache (31,261 dev_2_3 rows)"),
        ("w30a_top25_b2", W30A_BUILD / "top25_U3_B2_bio_dev23.parquet", "W30A U3_B2_bio Stage-1 Top-25 baseline table"),
        ("w32a_top25_top400", OUT_DIR / "top25_clean_lp_top400_dev23.parquet", "W32A Clean-LP Full Top-400 Stage-1 Top-25 table (primary)"),
        ("w32a_top25_all", OUT_DIR / "top25_clean_lp_all_dev23.parquet", "W32A Clean-LP Full ALL Stage-1 Top-25 table"),
        ("queries_dev23", W20C_BUILD / "queries_dev23.parquet", "1,175 boardsim_ac dev_2_3 query metadata table (0 CASMI, 0 sealed_1_3)"),
        ("boardsim_0501_w22b_cache", W24B_BUILD / "boardsim_0501_w22b_cache.json", "Verified boardsim_ac dev_2_3 baseline cache (base_0501 + base_0501_w22b)"),
        ("np_class3_0501_w22b_cache", W24B_BUILD / "np_class3_0501_w22b_cache.json", "Verified real 637-NP Class 3A/3B baseline cache"),
    ]
    files_obj: dict[str, Any] = {}
    for key, p, role in specs:
        if not p.is_file():
            raise FileNotFoundError(f"Required manifest source missing for {key!r}: {p}")
        files_obj[key] = {
            "path": str(p),
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "role": role,
        }
    manifest = {
        "schema_version": "w32a_phase2_cache_manifest/v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "Fail-closed SHA-256 hash-pinned 6-cache manifest (W19A + W20C + W23B + W24B + W26B + W30A) for Wave 32A Phase 2.",
        "files": files_obj,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_cache_manifest(manifest_path: Path = DEFAULT_CACHE_MANIFEST) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing hash-pinned cache manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "w32a_phase2_cache_manifest/v1" or "files" not in data:
        raise ValueError(f"Invalid cache manifest schema in {manifest_path}")
    return data


def verify_manifest_file(
    manifest: Mapping[str, Any],
    key: str,
    override_path: Path | None = None,
) -> Path:
    return W30A_P2B.verify_manifest_file(manifest, key, override_path=override_path)


def classify_cache_reuse_6way(
    full_pairs: pd.DataFrame,
    named_caches: list[tuple[str, pd.DataFrame]],
    anacross_tags: tuple[tuple[str, str, bool], ...],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    pw_sets = [(name, W30A_P2B._valid_pointwise_keys(df)) for name, df in named_caches]
    out = full_pairs.copy()
    ds_l = out["dataset"].astype(str).tolist()
    mid_l = out["molecule_id"].astype(str).tolist()
    smi_l = out["smiles"].astype(str).tolist()

    pw_src: list[str] = []
    for d, m, s in zip(ds_l, mid_l, smi_l):
        k3 = (d, m, s)
        src = "none"
        for cname, cset in pw_sets:
            if k3 in cset:
                src = cname
                break
        pw_src.append(src)

    out["pw_cache_source"] = pw_src
    out["in_pw_cache"] = out["pw_cache_source"] != "none"
    # Stage 6 ALWAYS runs fresh slate-matched F7-AnaCross on GPU (0 stale AnaCross reused!)
    out["has_cached_anacross_3a"] = False
    out["has_cached_anacross_3b"] = False
    for tag, cond_col, _ in anacross_tags:
        out[f"needs_{tag}_gpu"] = out[cond_col].astype(bool)

    n_full = int(len(out))
    by_src = {name: int((out["pw_cache_source"] == name).sum()) for name, _ in named_caches}
    n_pw_cached = int(sum(by_src.values()))
    n_pw_new = int((~out["in_pw_cache"]).sum())
    assert n_pw_cached + n_pw_new == n_full

    stats = {
        "n_full_union_pairs": n_full,
        "n_in_union_3a_pairs": int(out["in_3a"].sum()),
        "n_in_union_3b_pairs": int(out["in_3b"].sum()),
        "pointwise_6ch": {
            **{f"n_cached_from_{k}": v for k, v in by_src.items()},
            "n_cached_total": n_pw_cached,
            "n_net_new_full_6ch_pairs": n_pw_new,
            "reuse_pct": round(100.0 * n_pw_cached / max(1, n_full), 2),
        },
        "anacross_strict_keyed": {
            "slates": [t for t, _, _ in anacross_tags],
            "zero_3a_into_3b_copy": True,
        },
    }
    return out, stats


def project_colab_t4_cost(n_delta_pw_pairs: int, slate_sizes: Mapping[str, int]) -> dict[str, Any]:
    """Calibrated directly to measured W20C/W24B/W30A Colab T4 Option-A runs."""
    est_s15_t4_s = round(1805.0 * (float(n_delta_pw_pairs) / 10815.0), 1)
    est_s25_t4_opt_a_s = round(est_s15_t4_s * 0.80, 1)
    est_ana_by_slate: dict[str, float] = {}
    for tag, n_rows in slate_sizes.items():
        if tag.endswith("_3b"):
            est_ana_by_slate[tag] = round(192.7 * (float(n_rows) / 30280.0), 1)
        else:
            est_ana_by_slate[tag] = round(210.7 * (float(n_rows) / 32428.0), 1)
    est_ana_tot = round(sum(est_ana_by_slate.values()), 1)
    est_overhead_s = 360.0
    est_wall_s = round(est_s25_t4_opt_a_s + est_ana_tot + est_overhead_s, 1)
    est_hrs = est_wall_s / 3600.0
    return {
        "calibration_source": "W20C/W24B/W30A T4 Option A (10,815 pw=1805s*0.80, 32,428 ana3a=210.7s, 30,280 ana3b=192.7s, overhead=360s)",
        "t4_option_a_ens4_prescored": {
            "est_stages_2_to_5_seconds": est_s25_t4_opt_a_s,
            "est_stage_6_anacross_by_slate_seconds": est_ana_by_slate,
            "est_stage_6_anacross_total_seconds": est_ana_tot,
            "est_vm_overhead_seconds": est_overhead_s,
            "est_total_wall_seconds": est_wall_s,
            "est_total_minutes": round(est_wall_s / 60.0, 1),
            "est_cu_nominal_1p20_hr": round(est_hrs * 1.20, 2),
            "est_cu_conservative_1p96_hr": round(est_hrs * 1.96, 2),
            "recommended_timeout_seconds": 3600,
            "hard_cu_cap": 2.0,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-parity-mols", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--pack-mode", choices=("auto", "both", "top400_only"), default="auto")
    ap.add_argument("--skip-anacross-pack", action="store_true", default=False)
    args = ap.parse_args()
    n_w = max(1, min(int(args.workers), 4))

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Decide whether to pack BOTH (top400 ∪ all) or top400_only (< 500 extra net-new rule)
    s1_rep = json.loads((RES_DIR / "phase2_clean_lp_parity_and_top25_report.json").read_text(encoding="utf-8"))
    if args.pack_mode == "auto":
        pack_both = bool(s1_rep["six_cache_union_sizing"]["pack_both_in_one_t4_pass"])
    else:
        pack_both = args.pack_mode == "both"
    packed_arms = ["clean_lp_top400", "clean_lp_all"] if pack_both else ["clean_lp_top400"]
    log(f"=== Wave 32A Phase 2 Step 2: Fail-Closed 6-Cache Delta Pack (packed_arms={packed_arms}, workers={n_w}) ===")

    # 2. Build & verify fail-closed SHA-256 6-cache manifest
    manifest = build_and_write_cache_manifest(args.cache_manifest)
    for req_k in manifest["files"]:
        verify_manifest_file(manifest, req_k)

    # Snapshot verified caches locally into gitignored build/w32a_vt0_mass_vnp_bridge/caches/
    snap_specs = (
        ("w19a_neural_cache", "w19a_top50_neural_scores_dev23.parquet"),
        ("w20c_neural_cache", "w20c_top25_neural_scores_dev23.parquet"),
        ("w23b_neural_cache", "w23b_top25_neural_scores_dev23.parquet"),
        ("w24b_neural_cache", "w24b_top25_neural_scores_dev23.parquet"),
        ("w26b_neural_cache", "w26b_top30_neural_scores_dev23.parquet"),
        ("w30a_neural_cache", "w30a_top25_union_neural_scores_dev23.parquet"),
        ("w30a_b2_neural_cache", "w30a_top25_U3_B2_bio_neural_scores_dev23.parquet"),
    )
    for mkey, dst_name in snap_specs:
        src_p = verify_manifest_file(manifest, mkey)
        dst_p = CACHE_SNAP_DIR / dst_name
        if not dst_p.is_file():
            shutil.copy2(src_p, dst_p)
        verify_manifest_file(manifest, mkey, override_path=dst_p)

    # 3. Assert 15-pair (6-way) 0.000e+00 pointwise invariance across W19A..W30A!
    cache_cols = ["dataset", "molecule_id", "smiles", "comp_key", "in_3a", "in_3b"] + list(POINTWISE_COLS)
    named_caches: list[tuple[str, pd.DataFrame]] = []
    for cname, mkey in CACHE_ORDER_6:
        df_c = pd.read_parquet(verify_manifest_file(manifest, mkey), columns=cache_cols)
        BAD.assert_no_casmi(df_c["dataset"].astype(str).unique().tolist())
        named_caches.append((cname, df_c))

    pw_inv_15pair: list[dict[str, Any]] = []
    for i in range(len(named_caches)):
        for j in range(i + 1, len(named_caches)):
            na, dfa = named_caches[i]
            nb, dfb = named_caches[j]
            r_inv = W30A_P2B.verify_pointwise_pair_invariance(dfa, dfb, name_a=na, name_b=nb, tol=0.0)
            pw_inv_15pair.append(r_inv)
    log(
        f"Verified ALL {len(pw_inv_15pair)}/15 6-way pointwise invariance pairs (W19A..W30A): "
        f"max_abs={max(r['max_abs_diff_all_16_pw'] for r in pw_inv_15pair):.3e}, "
        f"nan_mis={sum(r['nan_mismatch_total'] for r in pw_inv_15pair)}"
    )

    # 4. Load queries_dev23 & Top-25 arm tables
    queries_ord = pd.read_parquet(verify_manifest_file(manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    assert list(queries_ord["query_idx"].to_numpy()) == list(range(len(queries_ord)))
    BAD.assert_no_casmi(queries_ord["dataset"].astype(str).unique().tolist())
    assert set(queries_ord["board_split"].astype(str)) == {"dev_2_3"}
    final_slice_ov = W30A_P2B._check_zero_final_slice_overlap(queries_ord)
    queries_ord["mol_idx"] = np.arange(len(queries_ord), dtype=np.int32)
    pair_to_midx = {
        (str(d), str(m)): int(i)
        for d, m, i in zip(queries_ord["dataset"], queries_ord["molecule_id"], queries_ord["mol_idx"])
    }

    t400_top25 = pd.read_parquet(verify_manifest_file(manifest, "w32a_top25_top400"))
    all_top25 = pd.read_parquet(verify_manifest_file(manifest, "w32a_top25_all")) if pack_both else None

    arm_dfs: list[tuple[str, pd.DataFrame]] = [("t400", t400_top25)]
    if all_top25 is not None:
        arm_dfs.append(("all", all_top25))

    def _cond_set(df: pd.DataFrame, cond: str) -> set[tuple[str, str, str]]:
        sub = df.loc[df["condition"] == cond]
        return set(zip(sub["dataset"].astype(str), sub["molecule_id"].astype(str), sub["smiles"].astype(str)))

    union_df = pd.concat([df for _, df in arm_dfs], ignore_index=True)
    first_meta = union_df.drop_duplicates(subset=["dataset", "molecule_id", "smiles"], keep="first")[
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]
    ].copy()
    full_pairs = first_meta.copy()
    full_pairs["mol_idx"] = [pair_to_midx[(str(d), str(m))] for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])]
    full_pairs = full_pairs.sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    full_pairs["cand_row_idx"] = np.arange(len(full_pairs), dtype=np.int32)

    row_keys = list(zip(full_pairs["dataset"].astype(str), full_pairs["molecule_id"].astype(str), full_pairs["smiles"].astype(str)))
    in_3a_any = np.zeros(len(full_pairs), dtype=np.bool_)
    in_3b_any = np.zeros(len(full_pairs), dtype=np.bool_)
    anacross_tags_l: list[tuple[str, str, bool]] = []
    slate_sizes: dict[str, int] = {}

    for pfx, df_a in arm_dfs:
        s_base, s_3a, s_3b = _cond_set(df_a, "base"), _cond_set(df_a, "3a"), _cond_set(df_a, "3b")
        full_pairs[f"in_{pfx}_base"] = [k in s_base for k in row_keys]
        full_pairs[f"in_{pfx}_3a"] = [k in s_3a for k in row_keys]
        full_pairs[f"in_{pfx}_3b"] = [k in s_3b for k in row_keys]
        in_3a_any |= full_pairs[f"in_{pfx}_3a"].to_numpy(dtype=np.bool_)
        in_3b_any |= full_pairs[f"in_{pfx}_3b"].to_numpy(dtype=np.bool_)
        anacross_tags_l.append((f"anacross_{pfx}_3a", f"in_{pfx}_3a", False))
        anacross_tags_l.append((f"anacross_{pfx}_3b", f"in_{pfx}_3b", True))
        slate_sizes[f"anacross_{pfx}_3a"] = int(full_pairs[f"in_{pfx}_3a"].sum())
        slate_sizes[f"anacross_{pfx}_3b"] = int(full_pairs[f"in_{pfx}_3b"].sum())

    full_pairs["in_3a"] = in_3a_any
    full_pairs["in_3b"] = in_3b_any
    anacross_tags = tuple(anacross_tags_l)

    full_pairs, cache_stats = classify_cache_reuse_6way(full_pairs, named_caches, anacross_tags)

    # 5. Select deterministic 10 diverse parity molecules covering ALL 6 caches (w19a..w30a)!
    cached_by_mol = (
        full_pairs[full_pairs["in_pw_cache"]]
        .groupby(["dataset", "molecule_id"], sort=True)
        .agg(
            n_cached=("in_pw_cache", "size"),
            n_w19a=("pw_cache_source", lambda s: int((s == "w19a").sum())),
            n_w20c=("pw_cache_source", lambda s: int((s == "w20c").sum())),
            n_w23b=("pw_cache_source", lambda s: int((s == "w23b").sum())),
            n_w24b=("pw_cache_source", lambda s: int((s == "w24b").sum())),
            n_w26b=("pw_cache_source", lambda s: int((s == "w26b").sum())),
            n_w30a=("pw_cache_source", lambda s: int((s == "w30a").sum())),
        )
        .reset_index()
    )
    parity_mols: list[tuple[str, str]] = []
    quotas = [
        ("enveda_natural_products", 4),
        ("timsbench_plant_standards", 1),
        ("gnps_timstof_stress", max(1, int(args.n_parity_mols) - 5)),
    ]
    for ds_q, q_n in quotas:
        sub_c = cached_by_mol[(cached_by_mol["dataset"] == ds_q) & (cached_by_mol["n_cached"] >= 5)].copy()
        sub_c["n_sources"] = sum((sub_c[f"n_{src}"] > 0).astype(int) for src, _ in CACHE_ORDER_6)
        sub_c = sub_c.sort_values(
            ["n_sources", "n_w30a", "n_w26b", "n_w24b", "n_cached", "molecule_id"],
            ascending=[False, False, False, False, False, True],
        )
        for r in sub_c.head(q_n).itertuples(index=False):
            parity_mols.append((str(r.dataset), str(r.molecule_id)))
    parity_mol_set = set(parity_mols)
    assert len(parity_mol_set) == int(args.n_parity_mols)

    full_pairs["is_parity_mol"] = [
        (str(d), str(m)) in parity_mol_set for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])
    ]
    full_pairs["in_delta_pass"] = (~full_pairs["in_pw_cache"]) | (full_pairs["in_pw_cache"] & full_pairs["is_parity_mol"])

    delta_pairs = full_pairs[full_pairs["in_delta_pass"]].copy().reset_index(drop=True)
    delta_pairs["delta_cand_row_idx"] = np.arange(len(delta_pairs), dtype=np.int32)
    delta_pairs["full_cand_row_idx"] = delta_pairs["cand_row_idx"].astype(np.int32)
    delta_pairs["cand_row_idx"] = delta_pairs["delta_cand_row_idx"].astype(np.int32)

    n_parity_rows = int((full_pairs["in_pw_cache"] & full_pairs["is_parity_mol"]).sum())
    n_par_by_src = {
        src: int(((full_pairs["pw_cache_source"] == src) & full_pairs["is_parity_mol"]).sum())
        for src, _ in CACHE_ORDER_6
    }
    for src, cnt in n_par_by_src.items():
        assert cnt >= 1, f"Parity selection missing coverage of cache source {src!r}: {n_par_by_src}"
    n_delta = int(len(delta_pairs))
    n_delta_uniq_smi = int(delta_pairs["smiles"].nunique())
    log(
        f"Selected {len(parity_mols)} parity mols ({n_parity_rows} cached overlap rows across ALL 6 caches: {n_par_by_src}) -> "
        f"{n_delta:,} total delta pairs ({n_delta_uniq_smi:,} unique SMILES)"
    )

    # 6. Write strictly blind parquet files (ZERO truth columns!)
    full_p = PACK_DIR / "full_union_top25_pairs.parquet"
    delta_p = PACK_DIR / "delta_pairs.parquet"
    q_blind_p = PACK_DIR / "queries_blind_dev23.parquet"
    full_pairs.to_parquet(full_p, index=False, compression="zstd")
    delta_pairs.to_parquet(delta_p, index=False, compression="zstd")
    blind_cols = [c for c in W19A_P2.BLIND_QUERY_UPLOAD_COLS if c in queries_ord.columns]
    queries_blind_df = queries_ord[blind_cols].copy()
    assert not (set(queries_blind_df.columns) & W19A_P2.BANNED_TRUTH_UPLOAD_COLS)
    queries_blind_df.to_parquet(q_blind_p, index=False, compression="zstd")

    # 7. Pack exact up_to_16 query spectra (reuse verified W30A up16_scans_dev23 if identical, or rebuild cleanly)
    opm = OpenedPathManifest()
    scan_rows: list[dict[str, Any]] = []
    for ds in sorted(queries_ord["dataset"].astype(str).unique().tolist()):
        BAD.assert_no_casmi([ds])
        h = DEV_DATASET_HASHES[ds]
        ids = sorted(queries_ord.loc[queries_ord["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        qdir = INPUTS / "evaluation" / ds / h / "queries"
        p16 = qdir / (
            "up_to_16_spectra__conditional_adducts.parquet" if ds == "timsbench_plant_standards" else "up_to_16_spectra.parquet"
        )
        q16 = opm.read_parquet(
            p16,
            columns=[
                "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
                "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev",
            ],
            filters=[("molecule_id", "in", ids)],
        )
        q16 = q16.sort_values(["molecule_id", "spectrum_id"], kind="mergesort").reset_index(drop=True)
        ctr: dict[str, int] = {}
        for r in q16.itertuples(index=False):
            mid = str(r.molecule_id)
            s_idx = ctr.get(mid, 0)
            ctr[mid] = s_idx + 1
            ad = norm_adduct(r.adduct)
            pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
            mz_a = np.asarray(r.ms2_mzs if r.ms2_mzs is not None else [], dtype=np.float64)
            it_a = np.asarray(r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [], dtype=np.float64)
            ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
            mz_a, it_a = mz_a[ok], it_a[ok]
            if len(mz_a) > 1 and (np.diff(mz_a) < 0).any():
                o = np.argsort(mz_a, kind="stable")
                mz_a, it_a = mz_a[o], it_a[o]
            scan_rows.append({
                "scan_global_id": int(len(scan_rows)),
                "dataset": ds,
                "molecule_id": mid,
                "mol_idx": int(pair_to_midx[(ds, mid)]),
                "scan_idx": int(s_idx),
                "spectrum_id": str(r.spectrum_id),
                "adduct": ad,
                "polarity": "neg" if ad.endswith("-") else "pos",
                "ionization_mode": str(r.ionization_mode) if r.ionization_mode is not None else "",
                "instrument_type": str(r.instrument_type) if r.instrument_type is not None else "",
                "precursor_mz": pmz,
                "ms2_mzs": mz_a.tolist(),
                "ms2_normalized_intensities": it_a.tolist(),
                "collision_energy_ev": [float(x) for x in W19A_P2._parse_energies(r.collision_energy_ev)],
            })
    scans_df = pd.DataFrame(scan_rows)
    scans_p = PACK_DIR / "up16_scans_dev23.parquet"
    scans_df.to_parquet(scans_p, index=False, compression="zstd")
    log(f"Packed {scans_p.name}: {len(scans_df):,} scans ({scans_p.stat().st_size / 1e6:.2f} MB)")

    # 8. Pack fresh slate-matched leak-free F7-AnaCross bundles (strict T < 0.72 on 3b!)
    ana_info: dict[str, Any] = {}
    if not args.skip_anacross_pack:
        log(f"Packing {len(anacross_tags)} exact slate-matched F7-AnaCross bundles ({[t for t, _, _ in anacross_tags]}, workers={n_w})...")
        for tag, ccol, excl_t72 in anacross_tags:
            info = W19A_P2._pack_anacross_bundle_for_condition(
                tag, full_pairs, scans_df, queries_ord, cond_col=ccol, exclude_t72=excl_t72,
                pack_dir=PACK_DIR, n_proc=n_w,
            )
            if excl_t72:
                assert int(info["t72_violations"]) == 0, f"LEAK: T>=0.72 violation in {tag}!"
            ana_info[tag] = info
            log(f"  Packed {tag}: units={info.get('n_units', '?')}, jobs={info.get('n_jobs', '?')}, t72_violations={info.get('t72_violations', 0)}")

    # 9. Build blind upload tarball & assert ZERO truth columns inside every parquet member!
    tar_files = ["full_union_top25_pairs.parquet", "delta_pairs.parquet", "queries_blind_dev23.parquet", "up16_scans_dev23.parquet"]
    if not args.skip_anacross_pack:
        for tag, _, _ in anacross_tags:
            tar_files.extend([f"{tag}.npz", f"{tag}_layout.json", f"{tag}_meta.parquet"])
    tar_path = PACK_DIR / "phase2_delta_data.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for fn in tar_files:
            tf.add(PACK_DIR / fn, arcname=fn)
    tar_schemas = W19A_P2.assert_no_truth_columns_in_tarball(tar_path)

    gpu_proj = project_colab_t4_cost(n_delta, slate_sizes)
    out_manifest = {
        "schema_version": "w32a_phase2_delta_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "packed_arms": packed_arms,
        "anacross_slates": [[t, c] for t, c, _ in anacross_tags],
        "n_tier2_parents": 0,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": final_slice_ov,
        "truth_columns_in_tarball": 0,
        "cache_manifest_path": str(args.cache_manifest),
        "cache_manifest_sha256": sha256_file(args.cache_manifest),
        "reused_neural_caches": {
            f"{mkey}_sha256": manifest["files"][mkey]["sha256"]
            for _cname, mkey in CACHE_ORDER_6
        } | {"pointwise_invariance_15pair_verified": pw_inv_15pair},
        "counts": {
            "n_molecules": int(len(queries_ord)),
            "n_scans": int(len(scans_df)),
            "n_full_union_unique_smiles": int(full_pairs["smiles"].nunique()),
            "slate_sizes": slate_sizes,
            **cache_stats,
            "n_parity_10mol_overlap_pairs": n_parity_rows,
            "n_parity_10mol_by_source": n_par_by_src,
            "n_delta_pass_pairs_total": n_delta,
            "n_delta_pass_unique_smiles": n_delta_uniq_smi,
        },
        "parity_10mols": [{"dataset": d, "molecule_id": m} for d, m in parity_mols],
        "anacross_bundles": ana_info,
        "tar_parquet_schemas": tar_schemas,
        "tar_path": str(tar_path),
        "tar_bytes": int(tar_path.stat().st_size),
        "tar_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "tar_sha256": sha256_file(tar_path),
        "gpu_projection": gpu_proj,
        "seconds": round(time.time() - t0, 1),
    }
    (PACK_DIR / "pack_manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
    (RES_DIR / "phase2_delta_pack_manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
    t4p = gpu_proj["t4_option_a_ens4_prescored"]
    log(
        f"DELTA PACK COMPLETE: {tar_path.name} ({out_manifest['tar_mb']} MB, SHA={out_manifest['tar_sha256'][:16]}) | "
        f"Union={cache_stats['n_full_union_pairs']:,} | 6-way cached={cache_stats['pointwise_6ch']['n_cached_total']:,} ({cache_stats['pointwise_6ch']['reuse_pct']}%) | "
        f"Net-new={cache_stats['pointwise_6ch']['n_net_new_full_6ch_pairs']:,} (+{n_parity_rows:,} parity = {n_delta:,} delta pass, {n_delta_uniq_smi:,} uniq SMILES) | "
        f"Est T4 Option-A: ~{t4p['est_total_minutes']} min (~{t4p['est_cu_nominal_1p20_hr']}–{t4p['est_cu_conservative_1p96_hr']} CU) | {out_manifest['seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
