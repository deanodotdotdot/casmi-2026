"""Phase-0 Kill-Test for Idea #61: Empirical [20, 40, 60] eV Stepped-Ramp Merge
Weights + 0-CU dev04 GLACIER v2 Evaluation + Leak-Free CHO Stepped-Energy Isomer
Pair Inventory.

Zero GPU, zero CASMI reads, strictly leak-free (excludes collect_banned_keys() |
final_slice_t1.txt). Does NOT modify any production code.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/wave11_phase0_audits/audit_idea61_stepped.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MAIN_ROOT = Path("/home/dean/mass-spec")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(threads=1)

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import cosine as COS
from pipeline.isomer_rank import simulated as SIM

OUT_JSON = ROOT / "pipeline/results/wave11_phase0_audits/audit_idea61_stepped.json"
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
SEED = 20261203


def is_cho_formula(formula: str | None) -> bool:
    if not formula or not isinstance(formula, str):
        return False
    elems = {m.group(1) for m in _ELEM_RE.finditer(formula)}
    return bool(elems) and elems.issubset({"C", "H", "O"}) and "C" in elems


def ce_tuple(val: Any) -> tuple[float, ...]:
    if val is None:
        return ()
    try:
        vals = [round(float(x), 1) for x in val if np.isfinite(float(x)) and float(x) > 0]
        return tuple(sorted(set(vals)))
    except Exception:
        return ()


def fit_stepped_weights_on_e180(
    comb_e180: pd.DataFrame, max_quads: int = 3000
) -> dict[str, Any]:
    """Fit optimal (w_20, w_40, w_60) maximizing entropy & hybrid similarity to real stepped [20,40,60] spectra."""
    print("[#61] Part A: Finding leak-free enveda-180 (20, 40, 60, stepped[20,40,60]) quadruples...")
    e180 = comb_e180.copy()
    e180["ce_t"] = [ce_tuple(x) for x in e180["collision_energy_ev"]]
    needed = {(20.0,), (40.0,), (60.0,), (20.0, 40.0, 60.0)}
    e180 = e180[e180["ce_t"].isin(needed)]

    # Group by (molecule_key, adduct) -> keep first row per ce_t
    e180_dedup = e180.drop_duplicates(subset=["molecule_key", "adduct", "ce_t"])
    grp_counts = e180_dedup.groupby(["molecule_key", "adduct"])["ce_t"].nunique()
    complete_pairs = grp_counts[grp_counts == 4].index
    print(f"[#61] Complete leak-free enveda-180 (20/40/60 + stepped) quadruples: {len(complete_pairs):,}")

    # Filter to complete pairs
    idx_set = set(complete_pairs.tolist())
    mask = [
        (mk, ad) in idx_set
        for mk, ad in zip(e180_dedup["molecule_key"], e180_dedup["adduct"])
    ]
    comp_df = e180_dedup[mask].copy()
    comp_df["is_cho"] = comp_df["molecular_formula"].map(is_cho_formula).astype(bool)

    n_cho_quads = int(
        comp_df[comp_df["is_cho"]].groupby(["molecule_key", "adduct"]).ngroups
    )
    n_pos_quads = int(
        comp_df[comp_df["ionization_mode"] == "positive"].groupby(["molecule_key", "adduct"]).ngroups
    )
    n_neg_quads = int(
        comp_df[comp_df["ionization_mode"] == "negative"].groupby(["molecule_key", "adduct"]).ngroups
    )

    # Sample up to max_quads quadruples (include all CHO up to 1000, rest stratified pos/neg)
    rng = np.random.default_rng(SEED)
    pair_meta = (
        comp_df.drop_duplicates(subset=["molecule_key", "adduct"])[
            ["molecule_key", "adduct", "ionization_mode", "is_cho"]
        ]
        .reset_index(drop=True)
    )
    cho_idx = pair_meta.index[pair_meta["is_cho"]].to_numpy()
    non_cho_pos = pair_meta.index[(~pair_meta["is_cho"]) & (pair_meta["ionization_mode"] == "positive")].to_numpy()
    non_cho_neg = pair_meta.index[(~pair_meta["is_cho"]) & (pair_meta["ionization_mode"] == "negative")].to_numpy()

    sel_parts = []
    if len(cho_idx) > 0:
        k = min(len(cho_idx), 1000)
        sel_parts.append(rng.choice(cho_idx, size=k, replace=False))
    rem = max_quads - sum(len(p) for p in sel_parts)
    if rem > 0 and len(non_cho_pos) > 0:
        k = min(len(non_cho_pos), rem // 2)
        sel_parts.append(rng.choice(non_cho_pos, size=k, replace=False))
    rem = max_quads - sum(len(p) for p in sel_parts)
    if rem > 0 and len(non_cho_neg) > 0:
        k = min(len(non_cho_neg), rem)
        sel_parts.append(rng.choice(non_cho_neg, size=k, replace=False))
    sel_idx = np.concatenate(sel_parts) if sel_parts else np.array([], dtype=np.int64)
    sel_pairs = set(
        zip(
            pair_meta.loc[sel_idx, "molecule_key"],
            pair_meta.loc[sel_idx, "adduct"],
        )
    )

    sub_df = comp_df[
        [
            (mk, ad) in sel_pairs
            for mk, ad in zip(comp_df["molecule_key"], comp_df["adduct"])
        ]
    ]

    # Pack quadruples into fast tuples: (pmz, is_pos, is_cho, (m20,i20), (m40,i40), (m60,i60), (mst,ist))
    quads: list[tuple[float, bool, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for (mk, ad), g in sub_df.groupby(["molecule_key", "adduct"], sort=False):
        by_ce = {}
        pmz = 0.0
        is_pos = True
        is_cho = False
        for r in g.itertuples(index=False):
            m = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            if m.size > 1 and np.any(m[1:] < m[:-1]):
                o = np.argsort(m, kind="mergesort")
                m, it = m[o], it[o]
            by_ce[r.ce_t] = (m, it)
            pmz = float(r.precursor_mz)
            is_pos = (r.ionization_mode == "positive")
            is_cho = bool(r.is_cho)
        if len(by_ce) == 4:
            m20, i20 = by_ce[(20.0,)]
            m40, i40 = by_ce[(40.0,)]
            m60, i60 = by_ce[(60.0,)]
            mst, ist = by_ce[(20.0, 40.0, 60.0)]
            if mst.size >= 2 and (m20.size + m40.size + m60.size) >= 2:
                quads.append((pmz, is_pos, is_cho, m20, i20, m40, i40, m60, i60, mst, ist))

    print(f"[#61] Evaluating simplex weight grid on {len(quads)} sampled quadruples...")

    def eval_weights(w20: float, w40: float, w60: float) -> dict[str, float]:
        ent_all, cos_all, hyb_all = [], [], []
        ent_pos, ent_neg, ent_cho = [], [], []
        for pmz, is_pos, is_cho, m20, i20, m40, i40, m60, i60, mst, ist in quads:
            mmz, mit = SIM.merge_energy_spectra([(m20, i20, w20), (m40, i40, w40), (m60, i60, w60)])
            if mmz.size == 0:
                e, c = 0.0, 0.0
            else:
                e = COS.entropy_similarity(mmz, mit, pmz, mst, ist, pmz)
                c = COS.fragment_cosine(mmz, mit, pmz, mst, ist, pmz)
            h = 0.5 * e + 0.5 * c
            ent_all.append(e)
            cos_all.append(c)
            hyb_all.append(h)
            if is_pos:
                ent_pos.append(e)
            else:
                ent_neg.append(e)
            if is_cho:
                ent_cho.append(e)
        return {
            "w20": round(w20, 4),
            "w40": round(w40, 4),
            "w60": round(w60, 4),
            "mean_entropy": round(float(np.mean(ent_all)), 5),
            "mean_cosine": round(float(np.mean(cos_all)), 5),
            "mean_hybrid": round(float(np.mean(hyb_all)), 5),
            "mean_entropy_pos": round(float(np.mean(ent_pos)), 5) if ent_pos else None,
            "mean_entropy_neg": round(float(np.mean(ent_neg)), 5) if ent_neg else None,
            "mean_entropy_cho": round(float(np.mean(ent_cho)), 5) if ent_cho else None,
        }

    # Coarse simplex grid (step 0.10) + key baselines
    grid_results = []
    for i in range(1, 10):
        w20 = i * 0.1
        for j in range(1, 10 - i):
            w40 = j * 0.1
            w60 = round(1.0 - w20 - w40, 4)
            if w60 <= 0.0:
                continue
            grid_results.append(eval_weights(w20, w40, w60))

    best_coarse = max(grid_results, key=lambda r: r["mean_hybrid"])
    # Fine grid (+/- 0.08 step 0.02 around best_coarse)
    fine_results = []
    for d20 in (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06):
        for d40 in (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06):
            w20 = round(best_coarse["w20"] + d20, 4)
            w40 = round(best_coarse["w40"] + d40, 4)
            w60 = round(1.0 - w20 - w40, 4)
            if w20 > 0.02 and w40 > 0.02 and w60 > 0.02:
                fine_results.append(eval_weights(w20, w40, w60))

    best_fit = max(grid_results + fine_results, key=lambda r: r["mean_hybrid"])
    best_pos = max(grid_results + fine_results, key=lambda r: r["mean_entropy_pos"] or -1.0)
    best_neg = max(grid_results + fine_results, key=lambda r: r["mean_entropy_neg"] or -1.0)
    best_cho = max(grid_results + fine_results, key=lambda r: r["mean_entropy_cho"] or -1.0)

    res_equal = eval_weights(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    res_shipped = eval_weights(0.507, 0.331, 0.162)

    return {
        "total_complete_quadruples": int(len(complete_pairs)),
        "complete_quadruples_pos": n_pos_quads,
        "complete_quadruples_neg": n_neg_quads,
        "complete_quadruples_cho": n_cho_quads,
        "sampled_quadruples_evaluated": len(quads),
        "equal_weights": res_equal,
        "shipped_enveda_merge_weights": res_shipped,
        "best_empirical_overall": best_fit,
        "best_empirical_pos": best_pos,
        "best_empirical_neg": best_neg,
        "best_empirical_cho": best_cho,
        "delta_empirical_vs_equal_hybrid": round(best_fit["mean_hybrid"] - res_equal["mean_hybrid"], 5),
        "delta_empirical_vs_shipped_hybrid": round(best_fit["mean_hybrid"] - res_shipped["mean_hybrid"], 5),
        "delta_shipped_vs_equal_hybrid": round(res_shipped["mean_hybrid"] - res_equal["mean_hybrid"], 5),
    }


def eval_dev04_glacier_v2_weights(
    empirical_weights: tuple[tuple[float, float], ...],
) -> dict[str, Any]:
    """Evaluate standalone GLACIER v2 MRR on dev04 null-energy & stepped-merge queries at 0 CU."""
    print("[#61] Part B: Evaluating 0-CU standalone GLACIER v2 MRR on dev04 (equal vs shipped vs empirical)...")
    cdir = DC.resolve_cube_dir()
    _, mol_df, base_df, _ = DC.load_cube(cdir, channels=[])

    # Load truth keys for dev04
    dev04_ds = (
        "enveda_natural_products",
        "timsbench_plant_standards",
        "public_natural_products",
        "gnps_timstof_stress",
    )
    truth = J._load_truth_keys(dev04_ds, base=base_df)

    # Map dataset -> queries parquet path (up_to_3_spectra.parquet)
    eval_root = MAIN_ROOT / "build/evaluation"
    ds_query_paths: dict[str, Path] = {}
    for ds in dev04_ds:
        pqs = list((eval_root / ds).rglob("queries/up_to_3_spectra.parquet"))
        if pqs:
            ds_query_paths[ds] = pqs[0]

    # Inspect which molecules have null CE or stepped [20,40,60] CE in each dataset
    affected_mols_by_ds: dict[str, set[str]] = defaultdict(set)
    ce_summary_by_ds: dict[str, dict[str, int]] = {}
    for ds, qp in ds_query_paths.items():
        qdf = pd.read_parquet(qp, columns=["molecule_id", "collision_energy_ev", "adduct"])
        c_null = 0
        c_step204060 = 0
        c_step_other = 0
        c_single = 0
        for mid, ce in zip(qdf["molecule_id"], qdf["collision_energy_ev"]):
            ct = ce_tuple(ce)
            if len(ct) == 0:
                c_null += 1
                affected_mols_by_ds[ds].add(str(mid))
            elif ct == (20.0, 40.0, 60.0):
                c_step204060 += 1
                affected_mols_by_ds[ds].add(str(mid))
            elif len(ct) > 1:
                c_step_other += 1
            else:
                c_single += 1
        ce_summary_by_ds[ds] = {
            "total_spectra": int(len(qdf)),
            "null_ce_spectra": c_null,
            "stepped_204060_spectra": c_step204060,
            "stepped_other_spectra": c_step_other,
            "single_ce_spectra": c_single,
            "affected_molecules": len(affected_mols_by_ds[ds]),
        }

    # Pre-load GLACIER v2 pos (20, 35, 40, 60 eV timsTOF) & neg (35 eV [M-H]- timsTOF) stores for affected candidates
    pos_root = MAIN_ROOT / "build/glacier_v2/simulations_pos/timsTOF"
    neg_root = MAIN_ROOT / "build/glacier_v2/simulations_neg/MH_neg/timsTOF"
    pos_grid = (20.0, 35.0, 40.0, 60.0)

    # Collect all candidate SMILES across affected dev04 molecules once
    affected_pairs = {
        (ds, mid) for ds, mids in affected_mols_by_ds.items() for mid in mids
    }
    base_aff = base_df[
        [
            (str(d), str(m)) in affected_pairs
            for d, m in zip(base_df["dataset"], base_df["molecule_id"])
        ]
    ].copy()
    want_smiles = set(base_aff["smiles"].dropna().astype(str).unique().tolist())
    print(f"[#61] Loading GLACIER v2 stores for {len(want_smiles):,} candidate SMILES across {len(affected_pairs)} affected dev04 molecules...")

    pos_sims_by_energy: dict[float, dict] = {}
    for ev in pos_grid:
        sdir = pos_root / f"e{int(ev)}"
        pos_sims_by_energy[ev] = SIM.store_lookup(
            [sdir], want_smiles, adduct="[M+H]+", energy=ev, instrument="timsTOF"
        )
    neg_sims = SIM.store_lookup(
        [neg_root / "e35"], want_smiles, adduct="[M-H]-", energy=35.0, instrument="timsTOF"
    )
    print(
        "[#61] Store coverage (SMILES found): "
        + ", ".join(f"pos_e{int(ev)}={len(d)}" for ev, d in pos_sims_by_energy.items())
        + f", neg_e35={len(neg_sims)}"
    )

    configs = {
        "equal_333_333_333": ("equal", ((20.0, 1.0 / 3.0), (40.0, 1.0 / 3.0), (60.0, 1.0 / 3.0))),
        "shipped_507_331_162": ("bpi", ((20.0, 0.507), (40.0, 0.331), (60.0, 0.162))),
        "empirical_e180_fit": ("bpi", empirical_weights),
    }

    orig_weights = SIM.ENVEDA_MERGE_WEIGHTS
    mrr_results: dict[str, Any] = {}

    try:
        for cname, (mmode, w_tuple) in configs.items():
            SIM.ENVEDA_MERGE_WEIGHTS = w_tuple
            per_ds_mrr: dict[str, dict[str, Any]] = {}
            affected_rrs: list[float] = []

            for ds in dev04_ds:
                qp = ds_query_paths.get(ds)
                if qp is None:
                    continue
                ds_mols = sorted(affected_mols_by_ds[ds])
                if not ds_mols:
                    per_ds_mrr[ds] = {"n_affected_mols": 0, "mrr_affected": None}
                    continue
                sub_base = base_aff[(base_aff["dataset"] == ds) & (base_aff["molecule_id"].isin(ds_mols))].copy()
                if len(sub_base) == 0:
                    per_ds_mrr[ds] = {"n_affected_mols": 0, "mrr_affected": None}
                    continue

                # Score candidates via SIM.routed_cosines (matching production glacier_v2: hybrid entropy_weight=0.5, merge204060)
                mols_ordered = sorted(sub_base["molecule_id"].unique().tolist())
                mol_to_code = {m: i for i, m in enumerate(mols_ordered)}
                q_spec, _ = SIM.query_spectra_routed(
                    qp,
                    mols_ordered,
                    grid=pos_grid,
                    null_policy="merge204060",
                    merge_mode=mmode,
                    pos_mode="mh",
                    neg_mode="mh35",
                )
                c_mol = sub_base["molecule_id"].map(mol_to_code).to_numpy(dtype=np.int64)
                c_smi = sub_base["smiles"].astype(str).to_numpy()
                # Filter to candidates present in the exact energy stores needed by q_spec[m]
                sim_mask = np.array(
                    [
                        (m in q_spec)
                        and all(
                            s in pos_sims_by_energy[ev]
                            for sp in q_spec[m]
                            if sp[4] == "H"
                            for ev, _ in sp[5]
                        )
                        and (s in neg_sims or not any(sp[4] == "N" for sp in q_spec[m]))
                        for m, s in zip(c_mol, c_smi)
                    ],
                    dtype=bool,
                )
                scores = np.full(len(sub_base), -1.0, dtype=np.float64)
                if sim_mask.any():
                    scores[sim_mask] = SIM.routed_cosines(
                        c_mol[sim_mask],
                        c_smi[sim_mask],
                        q_spec,
                        pos_sims_by_energy,
                        neg_sims,
                        processes=1,
                        metric="hybrid",
                        metric_scope="all",
                        entropy_weight=0.5,
                    )
                sub_base["_score"] = np.where(np.isfinite(scores), scores, -1.0)
                sub_base["_simulated"] = sim_mask

                # Compute exact MRR@25 on affected molecules that have >=1 simulated candidate
                ds_rrs = []
                for mid, g in sub_base.groupby("molecule_id", sort=False):
                    if not g["_simulated"].any():
                        continue
                    tkeys = truth.get(str(mid), set())
                    if not tkeys:
                        continue
                    g_sorted = g[g["_simulated"]].sort_values("_score", ascending=False, kind="mergesort")
                    top_keys = g_sorted["key"].iloc[:25].tolist()
                    rr = 0.0
                    for rank_idx, k in enumerate(top_keys, start=1):
                        if k in tkeys:
                            rr = 1.0 / rank_idx
                            break
                    ds_rrs.append(rr)
                    affected_rrs.append(rr)

                per_ds_mrr[ds] = {
                    "n_affected_mols_scored": len(ds_rrs),
                    "mrr_affected": round(float(np.mean(ds_rrs)), 5) if ds_rrs else None,
                    "top1_affected": round(float(np.mean([1.0 if r == 1.0 else 0.0 for r in ds_rrs])), 5) if ds_rrs else None,
                }

            mrr_results[cname] = {
                "merge_mode": mmode,
                "weights": [[float(e), round(float(w), 4)] for e, w in w_tuple],
                "n_affected_mols_total": len(affected_rrs),
                "mean_mrr_affected": round(float(np.mean(affected_rrs)), 5) if affected_rrs else None,
                "per_dataset": per_ds_mrr,
            }
    finally:
        SIM.ENVEDA_MERGE_WEIGHTS = orig_weights

    eq_mrr = mrr_results["equal_333_333_333"]["mean_mrr_affected"] or 0.0
    sh_mrr = mrr_results["shipped_507_331_162"]["mean_mrr_affected"] or 0.0
    em_mrr = mrr_results["empirical_e180_fit"]["mean_mrr_affected"] or 0.0

    return {
        "ce_summary_by_dataset": ce_summary_by_ds,
        "standalone_glacier_v2_mrr_on_affected_dev04": mrr_results,
        "delta_empirical_vs_equal_mrr": round(em_mrr - eq_mrr, 5),
        "delta_empirical_vs_shipped_mrr": round(em_mrr - sh_mrr, 5),
        "delta_shipped_vs_equal_mrr": round(sh_mrr - eq_mrr, 5),
    }


def inventory_cho_stepped_and_isomer_pairs(
    comb: pd.DataFrame, banned: set[str]
) -> dict[str, Any]:
    """Count leak-free CHO stepped-energy + same-formula isomer pairs across libraries."""
    print("[#61] Part C: Auditing leak-free CHO stepped-energy & same-formula isomer pairs...")
    nb = comb[~comb["molecule_key"].isin(banned) & ~comb["inchikey14"].isin(banned)].copy()
    nb["is_cho"] = nb["molecular_formula"].map(is_cho_formula).astype(bool)
    nb["ce_t"] = [ce_tuple(x) for x in nb["collision_energy_ev"]]

    lib_stats: dict[str, Any] = {}
    for lib_name, mask in (
        ("enveda-180", nb["ingest_lib"] == "enveda-180"),
        ("multims2", nb["ingest_lib"] == "multims2"),
        ("boku_flavonoids", nb["ingest_lib"] == "boku_flavonoids"),
        ("VF-NPL", nb["ingest_lib"].str.contains("VF-NPL", na=False)),
        ("all_non_e180", nb["ingest_lib"] != "enveda-180"),
        ("all_combined", pd.Series(True, index=nb.index)),
    ):
        sub = nb[mask]
        sub_cho = sub[sub["is_cho"]]
        # Stepped spectra (len(ce_t) > 1)
        sub_cho_step = sub_cho[sub_cho["ce_t"].map(len) > 1]
        # Multi-energy compounds (>= 2 distinct CEs for same molecule)
        ce_per_mol = sub_cho.groupby("molecule_key")["ce_t"].nunique()
        multi_ce_mols = set(ce_per_mol[ce_per_mol >= 2].index.tolist())
        # Same-formula isomer pairs among leak-free CHO compounds
        mol_form = sub_cho.drop_duplicates("molecule_key")[["molecule_key", "molecular_formula"]]
        form_counts = mol_form["molecular_formula"].value_counts()
        isomer_forms = set(form_counts[form_counts >= 2].index.tolist())
        cho_mols_with_isomer = int(mol_form["molecular_formula"].isin(isomer_forms).sum())
        total_isomer_pairs = int(sum(int(c) * (int(c) - 1) // 2 for c in form_counts[form_counts >= 2]))

        # Same-formula isomer pairs specifically among multi-CE / stepped CHO molecules
        step_or_multi_mols = set(sub_cho_step["molecule_key"].unique().tolist()) | multi_ce_mols
        sm_form = mol_form[mol_form["molecule_key"].isin(step_or_multi_mols)]
        sm_fcounts = sm_form["molecular_formula"].value_counts()
        sm_mols_with_isomer = int(sm_form["molecular_formula"].isin(sm_fcounts[sm_fcounts >= 2].index).sum())
        sm_isomer_pairs = int(sum(int(c) * (int(c) - 1) // 2 for c in sm_fcounts[sm_fcounts >= 2]))

        lib_stats[lib_name] = {
            "leak_free_spectra": int(len(sub)),
            "leak_free_unique_keys": int(sub["molecule_key"].nunique()),
            "leak_free_cho_spectra": int(len(sub_cho)),
            "leak_free_cho_unique_keys": int(sub_cho["molecule_key"].nunique()),
            "leak_free_cho_stepped_spectra": int(len(sub_cho_step)),
            "leak_free_cho_stepped_unique_keys": int(sub_cho_step["molecule_key"].nunique()),
            "leak_free_cho_multi_ce_unique_keys": len(multi_ce_mols),
            "leak_free_cho_mols_with_same_formula_isomer": cho_mols_with_isomer,
            "leak_free_cho_same_formula_isomer_pairs": total_isomer_pairs,
            "leak_free_cho_stepped_or_multi_ce_mols_with_isomer": sm_mols_with_isomer,
            "leak_free_cho_stepped_or_multi_ce_isomer_pairs": sm_isomer_pairs,
        }
    return lib_stats


def main() -> None:
    t0 = time.time()
    print("[#61] Collecting banned keys (zero CASMI reads)...")
    banned, ban_stats = collect_banned_keys(MAIN_ROOT)

    print("[#61] Loading combined.parquet metadata + enveda-180 peaks...")
    comb_meta = pd.read_parquet(
        MAIN_ROOT / "build/clean/combined.parquet",
        columns=[
            "ingest_lib",
            "molecule_key",
            "inchikey14",
            "molecular_formula",
            "ionization_mode",
            "adduct",
            "precursor_mz",
            "collision_energy_ev",
        ],
    )
    lib_inventory = inventory_cho_stepped_and_isomer_pairs(comb_meta, banned)

    # Load full peaks ONLY for leak-free enveda-180 rows (filtered read via pyarrow)
    e180_full = pd.read_parquet(
        MAIN_ROOT / "build/clean/combined.parquet",
        columns=[
            "ingest_lib",
            "molecule_key",
            "inchikey14",
            "molecular_formula",
            "ionization_mode",
            "adduct",
            "precursor_mz",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
        filters=[("ingest_lib", "==", "enveda-180")],
    )
    e180_nb = e180_full[~e180_full["molecule_key"].isin(banned) & ~e180_full["inchikey14"].isin(banned)]
    fit_summary = fit_stepped_weights_on_e180(e180_nb, max_quads=3000)

    bf = fit_summary["best_empirical_overall"]
    emp_tuple = ((20.0, float(bf["w20"])), (40.0, float(bf["w40"])), (60.0, float(bf["w60"])))
    dev04_eval = eval_dev04_glacier_v2_weights(emp_tuple)

    # Verdict logic for Idea #61:
    # 1. Check whether empirical merge weights beat BOTH equal AND already-shipped ENVEDA_MERGE_WEIGHTS (0.507/0.331/0.162) on dev04.
    # 2. Check whether enough leak-free CHO stepped-energy + same-formula isomer pairs exist for a 3k-step GLACIER v2 warm-start.
    cho_sm_mols = lib_inventory["all_combined"]["leak_free_cho_stepped_or_multi_ce_mols_with_isomer"]
    cho_sm_pairs = lib_inventory["all_combined"]["leak_free_cho_stepped_or_multi_ce_isomer_pairs"]
    delta_emp_vs_shipped = dev04_eval["delta_empirical_vs_shipped_mrr"]
    delta_emp_vs_equal = dev04_eval["delta_empirical_vs_equal_mrr"]

    # PASS if either 0-CU empirical merge beats shipped ENVEDA_MERGE_WEIGHTS by >= +0.002 MRR OR
    # sufficient leak-free CHO stepped/multi-CE + same-formula isomer pairs exist (>= 2,000 CHO molecules / >= 5,000 pairs) for a 3k-step GLACIER v2 warm-start.
    # Record both sub-verdicts explicitly so the coordinator sees the exact picture!
    pass_0cu_weight_tweak = delta_emp_vs_shipped >= 0.002
    pass_3k_warmstart_data = (cho_sm_mols >= 2000) and (cho_sm_pairs >= 5000)
    verdict = "PASS" if (pass_0cu_weight_tweak or pass_3k_warmstart_data) else "KILL"

    result = {
        "idea": 61,
        "name": "Empirical [20, 40, 60] eV Stepped-Ramp Merge Weights + 0-CU dev04 GLACIER v2 Eval + CHO Warm-Start Inventory",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": verdict,
        "sub_verdicts": {
            "0cu_merge_weight_recalibration_vs_shipped_enveda_weights": "PASS" if pass_0cu_weight_tweak else "NO_GAIN_ALREADY_SHIPPED",
            "glacier_v2_3k_step_cho_stepped_isomer_warmstart_data": "PASS" if pass_3k_warmstart_data else "KILL",
            "note": "pipeline/isomer_rank/simulated.py ALREADY ships ENVEDA_MERGE_WEIGHTS = (0.507, 0.331, 0.162) for merge204060.",
        },
        "leakage_guard": ban_stats,
        "part_a_enveda180_weight_fit": fit_summary,
        "part_b_dev04_0cu_glacier_v2_eval": dev04_eval,
        "part_c_cho_stepped_isomer_inventory": lib_inventory,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[#61] DONE in {result['elapsed_s']}s -> verdict={verdict} | written to {OUT_JSON}")
    print("Part A best fit:", json.dumps(fit_summary["best_empirical_overall"]))
    print("Part A shipped:", json.dumps(fit_summary["shipped_enveda_merge_weights"]))
    print("Part A equal:", json.dumps(fit_summary["equal_weights"]))
    print("Part B dev04 MRR:", json.dumps(dev04_eval["standalone_glacier_v2_mrr_on_affected_dev04"], indent=2))
    print("Part C all_combined CHO:", json.dumps(lib_inventory["all_combined"], indent=2))


if __name__ == "__main__":
    main()
