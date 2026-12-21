"""Summarize locked external CASMI results (`judge_casmi_external.json`) and compute
10,000-rep paired bootstrap `has_ref_twins` stats on `casmi2022_transfer` and `casmi2017`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import catalog, judge
from pipeline.paths import OUT


def main() -> None:
    rec_dir = Path(__file__).parent
    judge.enforce_casmi_guard(
        ["casmi2022_transfer", "casmi2017"],
        casmi_locked=True,
        reviewer_pass_record=rec_dir / "reviewer_pass_record.md",
    )

    d = json.loads((rec_dir / "judge_casmi_external.json").read_text())
    for mode in ("noref", "twins", "nolib"):
        print(f"=== {mode} ===")
        for ds in ("casmi2022_transfer", "casmi2017"):
            st = d["summary"][mode][ds]["strata"]
            for k in ("all", "unseen_noref", "unseen_noref_annotated", "unseen_noref_pubchem_only"):
                if k in st:
                    r = st[k]
                    print(
                        f"  {ds:18s} {k:26s} (n={r['n']:3d}): {r['base']:.4f}->{r['variant']:.4f} "
                        f"diff={r['diff']:+.4f} CI=[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] "
                        f"+{r['better']}/-{r['worse']} T1={r['top1_base']}->{r['top1_var']}"
                    )

    hrt_out = {}
    print("\n=== has_ref_twins (10,000-rep paired bootstrap) ===")
    for ds in ("casmi2022_transfer", "casmi2017"):
        ans_df = catalog.answers(ds)
        id_col = "case_id" if "case_id" in ans_df.columns else "molecule_id"
        k_col = "metric_key" if "metric_key" in ans_df.columns else "key"
        truth = {str(cid): set(grp[k_col].astype(str).tolist()) for cid, grp in ans_df.groupby(id_col, sort=False)}
        b_df = pq.read_table(OUT / f"casmi_external/t1a_twins/{ds}/ranked.parquet", columns=["molecule_id", "key", "rank", "library_cosine"]).to_pandas()
        v_df = pq.read_table(OUT / f"casmi_external/v2_twins/{ds}/ranked.parquet", columns=["molecule_id", "key", "rank", "library_cosine"]).to_pandas()
        b_df["mid"] = b_df["molecule_id"].astype(str)
        v_df["mid"] = v_df["molecule_id"].astype(str)
        b_df["is_ans"] = [k in truth.get(m, ()) for m, k in zip(b_df["mid"], b_df["key"].astype(str))]
        v_df["is_ans"] = [k in truth.get(m, ()) for m, k in zip(v_df["mid"], v_df["key"].astype(str))]
        # Per molecule: best answer rank & whether any answer candidate has a visible reference in twins
        b_ans = b_df[b_df["is_ans"]].groupby("mid").agg(rank=("rank", "min"), has_lib=("library_cosine", lambda s: bool(np.isfinite(s).any())))
        v_ans = v_df[v_df["is_ans"]].groupby("mid").agg(rank=("rank", "min"))
        # Also match judge's exact complement of unseen_noref (94 for casmi2022, 144 for casmi2017)
        pop = catalog.population(ds)
        p_id = "case_id" if "case_id" in pop.columns else "molecule_id"
        if "in_reference_library" in pop.columns:
            hrt_mids = sorted(pop.loc[pop["in_reference_library"].astype(bool), p_id].astype(str).tolist())
        else:
            hrt_mids = sorted(b_ans.index[b_ans["has_lib"]].tolist())
        b_pl = np.array([float(b_ans.at[m, "rank"]) if m in b_ans.index else np.nan for m in hrt_mids])
        v_pl = np.array([float(v_ans.at[m, "rank"]) if m in v_ans.index else np.nan for m in hrt_mids])
        b_rr = np.where(np.isfinite(b_pl) & (b_pl <= 25), 1.0 / b_pl, 0.0)
        v_rr = np.where(np.isfinite(v_pl) & (v_pl <= 25), 1.0 / v_pl, 0.0)
        r = judge.paired_boot(b_rr, v_rr, b_pl, v_pl, n_boot=10000)
        r["top1_base"] = int((b_pl == 1).sum())
        r["top1_var"] = int((v_pl == 1).sum())
        hrt_out[ds] = r
        print(
            f"  {ds:18s} has_ref_twins (n={r['n']:3d}): {r['base']:.4f}->{r['variant']:.4f} "
            f"diff={r['diff']:+.4f} CI=[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] "
            f"+{r['better']}/-{r['worse']} T1={r['top1_base']}->{r['top1_var']}"
        )

    out_p = rec_dir / "casmi_has_ref_twins.json"
    out_p.write_text(json.dumps(hrt_out, indent=2) + "\n")
    print(f"\nWrote {out_p}")


if __name__ == "__main__":
    main()
