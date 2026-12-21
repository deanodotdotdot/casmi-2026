"""Measurement M11 (multi-formula shortlists) & Probe 3 (missing/nan adduct) audit on dev04_cube and boardsim_ac dev_2_3.

STRICT CASMI LOCK:
  - Calls `assert_no_casmi(...)` on all loaded datasets.
  - NEVER reads `build/evaluation/casmi*` or `fold == "external_check"`.
  - NEVER reads `boardsim_ac --split sealed_1_3`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

from pipeline.evaluation import boardsim_ac as BA  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation.dev04_cube import DEFAULT_SHARED_CUBE, DEV_DATASETS, assert_no_casmi  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.subformula_ranker.tokenizer import ADDUCT_TO_ID  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def _smi_to_formula(smi: str, cache: dict[str, str]) -> str:
    if smi in cache:
        return cache[smi]
    mol = Chem.MolFromSmiles(smi) if smi else None
    form = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
    cache[smi] = form
    return form


def _summarize_shortlist_formulas(
    df: pd.DataFrame,
    *,
    smi_cache: dict[str, str],
) -> dict[str, Any]:
    """Compute M11 multi-formula shortlist statistics grouped by (dataset, molecule_id)."""
    per_ds: dict[str, dict[str, int]] = {}
    all_stats = {
        "n_molecules": 0,
        "n_multi_formula_shortlist": 0,
        "n_multi_formula_all_cands": 0,
        "n_cand0_ne_truth_shortlist": 0,
        "n_cand0_ne_truth_all_cands": 0,
        "n_truth_in_shortlist": 0,
        "n_multi_formula_and_truth_in_shortlist": 0,
        "n_cand0_ne_truth_when_truth_in_shortlist": 0,
        "max_distinct_formulas_shortlist": 0,
    }
    formula_counts_hist: dict[int, int] = {}

    for (ds, mid), grp in df.groupby(["dataset", "molecule_id"], sort=False):
        ds_s = str(ds)
        d = per_ds.setdefault(
            ds_s,
            {
                "n_molecules": 0,
                "n_multi_formula_shortlist": 0,
                "n_multi_formula_all_cands": 0,
                "n_cand0_ne_truth_shortlist": 0,
                "n_cand0_ne_truth_all_cands": 0,
                "n_truth_in_shortlist": 0,
                "n_multi_formula_and_truth_in_shortlist": 0,
                "n_cand0_ne_truth_when_truth_in_shortlist": 0,
            },
        )
        d["n_molecules"] += 1
        all_stats["n_molecules"] += 1

        all_smis = grp["smiles"].astype(str).tolist()
        all_forms = [_smi_to_formula(s, smi_cache) for s in all_smis]
        uniq_all = {f for f in all_forms if f}
        if len(uniq_all) > 1:
            d["n_multi_formula_all_cands"] += 1
            all_stats["n_multi_formula_all_cands"] += 1

        # Truth formula (from is_answer row)
        ans_mask = grp["is_answer"].to_numpy(dtype=bool)
        truth_form = ""
        if ans_mask.any():
            ans_idx = int(np.flatnonzero(ans_mask)[0])
            truth_form = all_forms[ans_idx]

        # All-cand cand0 formula (matches eval_w13c1_dev04.py:263-265)
        cand0_all = next((f for f in all_forms if f), "")
        if truth_form and cand0_all and cand0_all != truth_form:
            d["n_cand0_ne_truth_all_cands"] += 1
            all_stats["n_cand0_ne_truth_all_cands"] += 1

        # Shortlist rows (matches scorer.py:407-414)
        sl_mask = grp["in_shortlist"].to_numpy(dtype=bool)
        sl_forms = [f for f, m in zip(all_forms, sl_mask) if m and f]
        uniq_sl = set(sl_forms)
        n_uniq_sl = len(uniq_sl)
        formula_counts_hist[n_uniq_sl] = formula_counts_hist.get(n_uniq_sl, 0) + 1
        if n_uniq_sl > all_stats["max_distinct_formulas_shortlist"]:
            all_stats["max_distinct_formulas_shortlist"] = n_uniq_sl

        truth_in_sl = bool((ans_mask & sl_mask).any())
        if truth_in_sl:
            d["n_truth_in_shortlist"] += 1
            all_stats["n_truth_in_shortlist"] += 1

        if n_uniq_sl > 1:
            d["n_multi_formula_shortlist"] += 1
            all_stats["n_multi_formula_shortlist"] += 1
            if truth_in_sl:
                d["n_multi_formula_and_truth_in_shortlist"] += 1
                all_stats["n_multi_formula_and_truth_in_shortlist"] += 1

        cand0_sl = sl_forms[0] if sl_forms else ""
        if truth_form and cand0_sl and cand0_sl != truth_form:
            d["n_cand0_ne_truth_shortlist"] += 1
            all_stats["n_cand0_ne_truth_shortlist"] += 1
            if truth_in_sl:
                d["n_cand0_ne_truth_when_truth_in_shortlist"] += 1
                all_stats["n_cand0_ne_truth_when_truth_in_shortlist"] += 1

    def _add_rates(s: dict[str, int]) -> dict[str, Any]:
        n = max(1, s["n_molecules"])
        n_tr = max(1, s["n_truth_in_shortlist"])
        out = dict(s)
        out["frac_multi_formula_shortlist"] = round(s["n_multi_formula_shortlist"] / n, 5)
        out["frac_cand0_ne_truth_shortlist"] = round(s["n_cand0_ne_truth_shortlist"] / n, 5)
        out["frac_cand0_ne_truth_when_truth_in_shortlist"] = round(
            s["n_cand0_ne_truth_when_truth_in_shortlist"] / n_tr, 5
        )
        return out

    return {
        "overall": _add_rates(all_stats),
        "by_dataset": {ds: _add_rates(st) for ds, st in sorted(per_ds.items())},
        "distinct_formula_count_hist_shortlist": {str(k): int(v) for k, v in sorted(formula_counts_hist.items())},
    }


def main() -> None:
    smi_cache: dict[str, str] = {}

    # 1. dev04_cube M11
    mols_df = pq.read_table(DEFAULT_SHARED_CUBE / "molecules.parquet").to_pandas()
    cands_df = pq.read_table(DEFAULT_SHARED_CUBE / "base_candidates.parquet").to_pandas()
    assert_no_casmi(mols_df["dataset"].unique().tolist())
    assert_no_casmi(cands_df["dataset"].unique().tolist())

    # Filter strictly to dev04 folds 0..4 (matching eval_w13c1_dev04.py)
    dev_mols = mols_df[mols_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})].copy()
    dev_keys = set(zip(dev_mols["dataset"].astype(str), dev_mols["molecule_id"].astype(str)))
    cands_dev = cands_df[
        [
            (str(d), str(m)) in dev_keys
            for d, m in zip(cands_df["dataset"].astype(str), cands_df["molecule_id"].astype(str))
        ]
    ].copy()
    m11_dev04 = _summarize_shortlist_formulas(cands_dev, smi_cache=smi_cache)

    # 2. boardsim_ac --split dev_2_3 M11
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev23 = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    truth_keys_by_pair: dict[tuple[str, str], set[str]] = {}
    for _, row in manifest_dev23.iterrows():
        pair = (str(row["dataset"]), str(row["molecule_id"]))
        acc = str(row.get("accepted_keys_csv", "") or "")
        tkeys = {k for k in acc.split("|") if k}
        pk = str(row.get("primary_key", "") or "")
        if pk:
            tkeys.add(pk)
        truth_keys_by_pair[pair] = tkeys
    ctx_dev23 = BA.BoardSimContext(manifest_dev23, log=lambda s: None)
    bs_rows = []
    for (ds, mid), cdf in ctx_dev23.mol_cands.items():
        pair = (str(ds), str(mid))
        tkeys = truth_keys_by_pair.get(pair, set())
        sub = cdf[["smiles", "in_shortlist"]].copy()
        sub["is_answer"] = cdf["key"].astype(str).isin(tkeys)
        sub["dataset"] = str(ds)
        sub["molecule_id"] = str(mid)
        bs_rows.append(sub)
    bs_df = pd.concat(bs_rows, ignore_index=True)
    m11_boardsim_dev23 = _summarize_shortlist_formulas(bs_df, smi_cache=smi_cache)

    # 3. Probe 3 missing/nan adduct audit on dev04_cube
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    adduct_audit_by_ds: dict[str, Any] = {}
    timsbench_details: list[dict[str, Any]] = []
    total_spec = 0
    total_bad_spec = 0
    total_bad_mols = 0
    for ds in DEV_DATASETS:
        sp = Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
        sdf = pq.read_table(sp, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs"]).to_pandas()
        ds_ids = set(dev_mols[dev_mols["dataset"] == ds]["molecule_id"].astype(str))
        sdf["molecule_id"] = sdf["molecule_id"].astype(str)
        sdf = sdf[sdf["molecule_id"].isin(ds_ids)].copy()
        n_sp = len(sdf)
        bad_mask = [ADDUCT_TO_ID.get(str(a), -1) < 0 for a in sdf["adduct"].tolist()]
        bad_df = sdf[bad_mask]
        n_bad = len(bad_df)
        n_bad_mols = int(bad_df["molecule_id"].nunique())
        total_spec += n_sp
        total_bad_spec += n_bad
        total_bad_mols += n_bad_mols
        adduct_audit_by_ds[ds] = {
            "n_spectra": n_sp,
            "n_unknown_adduct_spectra": n_bad,
            "n_unknown_adduct_molecules": n_bad_mols,
            "unknown_adduct_values": {
                str(k): int(v) for k, v in bad_df["adduct"].astype(str).value_counts(dropna=False).items()
            },
        }
        if ds == "timsbench_plant_standards":
            for mid, grp in bad_df.groupby("molecule_id", sort=True):
                ans = cands_dev[
                    (cands_dev["dataset"] == ds)
                    & (cands_dev["molecule_id"].astype(str) == mid)
                    & (cands_dev["is_answer"].astype(bool))
                ]
                truth_smi = str(ans["smiles"].iloc[0]) if len(ans) else ""
                mol_obj = Chem.MolFromSmiles(truth_smi) if truth_smi else None
                form = rdMolDescriptors.CalcMolFormula(mol_obj) if mol_obj is not None else ""
                m_exact = float(rdMolDescriptors.CalcExactMolWt(mol_obj)) if mol_obj is not None else 0.0
                timsbench_details.append({
                    "molecule_id": mid,
                    "n_spectra": len(grp),
                    "formula": form,
                    "exact_mass": round(m_exact, 6),
                    "precursor_mzs": [round(float(x), 6) for x in grp["precursor_mz"].tolist()],
                    "adducts": [str(x) for x in grp["adduct"].tolist()],
                    "n_peaks": [int(len(x)) for x in grp["ms2_mzs"].tolist()],
                })

    report = {
        "casmi_files_read": 0,
        "m11_dev04_cube": m11_dev04,
        "m11_boardsim_dev_2_3": m11_boardsim_dev23,
        "probe3_adduct_audit_dev04": {
            "total_spectra": total_spec,
            "total_unknown_adduct_spectra": total_bad_spec,
            "total_unknown_adduct_molecules": total_bad_mols,
            "by_dataset": adduct_audit_by_ds,
            "timsbench_molecules": timsbench_details,
        },
    }
    out_path = OUT_DIR / "m11_and_adduct_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n=== M11 dev04_cube ===")
    print(json.dumps(m11_dev04, indent=2))
    print("\n=== M11 boardsim_ac dev_2_3 ===")
    print(json.dumps(m11_boardsim_dev23, indent=2))
    print("\n=== Probe 3 adduct audit (dev04) ===")
    print(json.dumps(report["probe3_adduct_audit_dev04"]["by_dataset"], indent=2))


if __name__ == "__main__":
    main()
