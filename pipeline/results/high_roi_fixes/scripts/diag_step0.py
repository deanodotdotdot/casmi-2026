"""Step 0 diagnostic: inspect instrument_type, dev_cache columns, and exact root cause of P/S/Hal formula_rank collapse.
Strictly dev folds 0-4 unseen only (ZERO CASMI access).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.evaluation import catalog
from pipeline.formula import rules as frules, stage as fstage
from pipeline.formula_to_isomer import lookup as flookup

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EVAL_RUNS = Path("/home/dean/mass-spec/build/evaluation_runs")
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
AUDIT_PATH = Path("/tmp/mass-spec-gap-audit/dev_unseen_enriched.parquet")
TEST_PARQUET = Path("/home/dean/mass-spec/data/competition/test.parquet")


def main() -> None:
    print("=== 1. test.parquet & Dev Datasets instrument_type + schema ===")
    te = pq.read_table(TEST_PARQUET)
    print("test.parquet columns:", te.schema.names)
    if "instrument_type" in te.schema.names:
        print("test.parquet instrument_type:", te.column("instrument_type").to_pandas().value_counts(dropna=False).to_dict())
    else:
        print("test.parquet has NO instrument_type column")

    for ds in DEV_DATASETS:
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sch = pq.read_schema(sp_p)
        t = pq.read_table(sp_p, columns=["molecule_id", "instrument_type"] if "instrument_type" in sch.names else ["molecule_id"])
        inst_vc = t.column("instrument_type").to_pandas().value_counts(dropna=False).head(10).to_dict() if "instrument_type" in sch.names else "MISSING"
        print(f"  {ds:26s}: inst_vc={inst_vc}")

    print("\n=== 2. setrank/dev_cache schema & meta fold distribution ===")
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    print("meta columns:", list(meta.columns))
    print("meta dataset x fold:\n", pd.crosstab(meta["dataset"], meta["fold"].astype(str)))
    env_cache = pq.read_table(SETRANK_DEV_CACHE / "enveda_natural_products.parquet")
    print("dev_cache columns:", env_cache.schema.names)
    ec_df = env_cache.to_pandas()
    print(f"enveda dev_cache rows={len(ec_df)}, in_shortlist={ec_df['in_shortlist'].sum()}, mols={ec_df['molecule_id'].nunique()}")

    print("\n=== 3. Exact Formula Rank Failure Autopsy (Enveda Cl misses + P/S/Hal on Dev Folds 0-4) ===")
    audit = pq.read_table(AUDIT_PATH).to_pandas()
    audit04 = audit[audit["fold"].astype(str) != "external_check"].copy()
    print(f"audit total={len(audit)}, folds 0-4={len(audit04)}")

    # Print Enveda Gate 3 misses & top formulas competing with them
    idx = flookup.Index()
    for ds, target_ids, label in [
        ("enveda_natural_products", ["ev-9e90a5499f0f0c88", "ev-e82c037e3af3b4d4"], "Enveda Gate-3 Cl misses"),
    ]:
        print(f"\n--- {label} ---")
        fr_p = EVAL_RUNS / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet"
        fm_p = EVAL_RUNS / ds / "up_to_3_spectra" / "formula"
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sc_df = pq.read_table(fr_p, filters=[("molecule_id", "in", target_ids)]).to_pandas()
        sp_df = pq.read_table(sp_p, filters=[("molecule_id", "in", target_ids)]).to_pandas()
        for mid in target_ids:
            arow = audit[audit["molecule_id"] == mid].iloc[0]
            true_fk = int(arow["true_fk"])
            g = sc_df[sc_df["molecule_id"] == mid].copy().reset_index(drop=True)
            g["rank"] = np.arange(1, len(g) + 1)
            cnts = frules.unpack_keys(g["formula_key"].to_numpy(np.uint64))
            g["formula_str"] = frules.formula_strings(cnts)
            g["mass"] = frules.mass_of(cnts)
            spans = idx.spans(g["formula_key"].to_numpy(np.uint64))
            g["n_idx"] = spans[:, 1] - spans[:, 0]
            # Compute ppm vs consensus neutral mass (raw and -1.5 ppm corrected)
            spm = sp_df[sp_df["molecule_id"] == mid]
            nms = [fstage.neutral_mass(float(r.precursor_mz), norm_adduct(str(r.adduct))) for r in spm.itertuples()]
            cons = float(np.median(nms))
            g["ppm_raw"] = (g["mass"] - cons) / cons * 1e6
            cons_corr = float(np.median([fstage.neutral_mass(float(r.precursor_mz) / (1.0 + 1.5e-6), norm_adduct(str(r.adduct))) for r in spm.itertuples()]))
            g["ppm_corr15"] = (g["mass"] - cons_corr) / cons_corr * 1e6
            print(f"\nMolecule {mid}: TRUE={arow['formula']} (fk={true_fk}, mass={arow['exact_mass']:.5f}, cons={cons:.5f}, ppm_raw={arow['med_signed_ppm']:+.2f})")
            ans_r = g[g["formula_key"] == true_fk]
            show = pd.concat([g.head(8), ans_r]).drop_duplicates(subset=["formula_key"])
            cols = ["rank", "formula_str", "explained", "llr_hits", "llr", "deviation", "log_ions", "log_pairs", "n_idx", "ppm_raw", "ppm_corr15"]
            print(show[cols].to_string(index=False))

    # Systematic comparison of TRUE vs RANK-1 WRONG formula across P, S, Hal, CHO, CHNO on dev folds 0-4!
    print("\n=== 4. Systematic Comparison: True Formula vs Rank-1 Winner by Element Class (Dev Folds 0-4) ===")
    rows_cmp = []
    for ds in DEV_DATASETS:
        sub = audit04[(audit04["dataset"] == ds) & audit04["g3_in_scored"]].copy()
        if len(sub) == 0:
            continue
        mids = sub["molecule_id"].tolist()
        fr_p = EVAL_RUNS / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet"
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sc_df = pq.read_table(fr_p, filters=[("molecule_id", "in", mids)]).to_pandas()
        sp_df = pq.read_table(sp_p, columns=["molecule_id", "adduct", "precursor_mz"], filters=[("molecule_id", "in", mids)]).to_pandas()
        cons_map = {}
        for mid, g in sp_df.groupby("molecule_id", sort=False):
            nms = []
            for a, p in zip(g["adduct"].tolist(), g["precursor_mz"].to_numpy(float)):
                na = norm_adduct(a)
                if na in ADDUCTS and np.isfinite(p) and p > 0:
                    nms.append(fstage.neutral_mass(p, na))
            if nms:
                cons_map[mid] = float(np.median(nms))

        sc_by_m = {m: g for m, g in sc_df.groupby("molecule_id", sort=False)}
        for r in sub.itertuples(index=False):
            g = sc_by_m.get(r.molecule_id)
            if g is None or len(g) == 0:
                continue
            top1 = g.iloc[0]
            hit = g[g["formula_key"] == int(r.true_fk)]
            if len(hit) == 0:
                continue
            ans = hit.iloc[0]
            c_top = frules.unpack_keys(np.array([int(top1["formula_key"])], np.uint64))[0]
            c_ans = frules.unpack_keys(np.array([int(ans["formula_key"])], np.uint64))[0]
            m_top = float(frules.mass_of(c_top[None, :])[0])
            m_ans = float(frules.mass_of(c_ans[None, :])[0])
            cons = cons_map.get(r.molecule_id, np.nan)
            # Element counts: N(2), O(3), P(4), S(5), F(6), Cl(7), Br(8), I(9)
            n_het_types_top = int(np.sum(c_top[2:] > 0))
            n_het_types_ans = int(np.sum(c_ans[2:] > 0))
            n_rare_top = int(np.sum(c_top[4:] > 0))
            n_rare_ans = int(np.sum(c_ans[4:] > 0))
            rows_cmp.append({
                "dataset": ds,
                "molecule_id": r.molecule_id,
                "elem_class": r.elem_class,
                "exact_mass": r.exact_mass,
                "is_top1": int(top1["formula_key"]) == int(ans["formula_key"]),
                "ans_rank": r.ans_score_rank,
                "n_scored": len(g),
                "ans_expl": float(ans["explained"]),
                "top1_expl": float(top1["explained"]),
                "d_expl": float(ans["explained"] - top1["explained"]),
                "ans_llr": float(ans["llr"]),
                "top1_llr": float(top1["llr"]),
                "d_llr": float(ans["llr"] - top1["llr"]),
                "ans_llr_hits": float(ans["llr_hits"]),
                "top1_llr_hits": float(top1["llr_hits"]),
                "ans_dev": float(ans["deviation"]),
                "top1_dev": float(top1["deviation"]),
                "ans_log_ions": float(ans["log_ions"]),
                "top1_log_ions": float(top1["log_ions"]),
                "d_log_ions": float(ans["log_ions"] - top1["log_ions"]),
                "ans_log_pairs": float(ans["log_pairs"]),
                "top1_log_pairs": float(top1["log_pairs"]),
                "d_log_pairs": float(ans["log_pairs"] - top1["log_pairs"]),
                "ans_het_types": n_het_types_ans,
                "top1_het_types": n_het_types_top,
                "ans_rare_types": n_rare_ans,
                "top1_rare_types": n_rare_top,
                "top1_is_CHO": int(np.sum(c_top[2:] > 0) <= 1 and c_top[2] == 0 and np.sum(c_top[4:]) == 0),
                "top1_is_CHNO": int(np.sum(c_top[4:]) == 0),
                "ans_abs_ppm": abs((m_ans - cons) / cons * 1e6) if np.isfinite(cons) else np.nan,
                "top1_abs_ppm": abs((m_top - cons) / cons * 1e6) if np.isfinite(cons) else np.nan,
            })
    cdf = pd.DataFrame(rows_cmp)
    for ec in ["CHO_only", "CHNO_only", "P_containing", "S_containing", "Halogenated"]:
        s = cdf[cdf["elem_class"] == ec]
        wrong = s[~s["is_top1"]]
        print(
            f"{ec:14s} (n={len(s):4d}, Top1={100*s['is_top1'].mean():5.1f}%, Top10={100*(s['ans_rank']<=10).mean():5.1f}%): "
            f"when WRONG (n={len(wrong):4d}): med d_expl(ans-top1)={wrong['d_expl'].median():+.3f}, "
            f"med d_llr={wrong['d_llr'].median():+.3f}, med d_log_ions={wrong['d_log_ions'].median():+.2f}, "
            f"med d_log_pairs={wrong['d_log_pairs'].median():+.2f}, "
            f"ans_expl>=top1_expl: {100*(wrong['d_expl']>=-1e-6).mean():4.1f}%, "
            f"top1_is_CHNO={100*wrong['top1_is_CHNO'].mean():4.1f}%, "
            f"med het_types ans={wrong['ans_het_types'].median():.1f} vs top1={wrong['top1_het_types'].median():.1f}, "
            f"med |ppm| ans={wrong['ans_abs_ppm'].median():.2f} vs top1={wrong['top1_abs_ppm'].median():.2f}"
        )


if __name__ == "__main__":
    main()
