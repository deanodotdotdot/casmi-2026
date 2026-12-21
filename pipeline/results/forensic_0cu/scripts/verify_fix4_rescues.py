"""Verify Fix 4 Shortlist Rescue Impact & Live End-to-End `stage.py` / `kaggle_upload` Smoke Check.

STRICT CASMI LOCK: inspects strictly dev folds 0-4 NP molecules (`enveda_natural_products`,
`timsbench_plant_standards`, `public_natural_products`). ZERO reads of CASMI 2022 / CASMI 2017!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.deploy import kaggle_upload
from pipeline.isomer_rank import (
    annotation_kind,
    combiner,
    contrastive,
    cosine_cache,
    score,
    scorers,
    shortlist,
    stage,
    structure_prior,
)
from pipeline.paths import INPUTS, OUT

NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
EVAL_RUNS = INPUTS / "evaluation_runs"
EVAL_RUNS_SIM67 = INPUTS / "evaluation_runs_sim67"
RV22_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines")
SIM67_COSINES = INPUTS / "evaluation_cosines" / "sim67"
FINAL30B_COSINES = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading/cosines/final30B")
WORK_DIR = OUT / "forensic_0cu"
RESULTS_DIR = ROOT / "pipeline" / "results" / "forensic_0cu"
ENS4_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_shortlist_rescued_ranks() -> dict[str, Any]:
    """Identify the exact unseen NP dev folds 0-4 molecules rescued by Fix 4 shortlist variants and compute
    their exact post-npflag+npobt Stage-1 rank & Top-25 conversion ceiling (strictly zero CASMI)."""
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    w_ship = combiner.resolve(ENS4_SET)
    aw_fe = contrastive.resolve_adduct_weights("formate_equal")
    obt_table = annotation_kind.default_table()

    rescued_details: dict[str, list[dict[str, Any]]] = {
        "K100_npflag+npobt": [],
        "K150_npflag+npobt": [],
        "K150_annQ100": [],
        "K200_annQ100": [],
    }
    configs = [
        ("K100_base", 100, False, False, None),
        ("K100_npflag+npobt", 100, True, True, None),
        ("K150_npflag+npobt", 150, True, True, None),
        ("K150_annQ100", 150, False, False, 100),
        ("K200_annQ100", 200, False, False, 100),
    ]

    for ds in NP_DATASETS:
        sub_m = meta[(meta["dataset"] == ds) & (meta["fold"].astype(str) != "external_check")].copy()
        mids = sorted(sub_m["molecule_id"].tolist())
        df_sr = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet", columns=["molecule_id", "key", "is_answer"]).to_pandas()
        ans_map = dict(zip(df_sr.loc[df_sr["is_answer"], "molecule_id"], df_sr.loc[df_sr["is_answer"], "key"]))

        cands_dir = EVAL_RUNS_SIM67 / ds / "up_to_3_spectra" / "formula_to_isomer"
        schema_names = pq.read_schema(cands_dir / "candidates.parquet").names
        cols_read = stage.CANDIDATE_COLUMNS + (["np_score"] if "np_score" in schema_names else [])
        t = pq.read_table(cands_dir / "candidates.parquet", columns=cols_read)
        all_mols = sorted(pq.read_table(cands_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
        mol_all = pc.index_in(t.column("molecule_id"), value_set=pa.array(all_mols, pa.string())).to_numpy().astype(np.int64)
        keys_all = t.column("key").combine_chunks().cast(pa.string())
        ki_all = pc.dictionary_encode(keys_all).indices.to_numpy().astype(np.int64)
        _, first = np.unique(mol_all * (int(ki_all.max()) + 1) + ki_all, return_index=True)
        rows = np.sort(first)

        want_codes = {i for i, m in enumerate(all_mols) if m in set(mids)}
        sel_rows = rows[np.isin(mol_all[rows], list(want_codes))]
        mol_sub_old = mol_all[sel_rows]
        sub_mols_present = sorted({all_mols[i] for i in np.unique(mol_sub_old).tolist()})
        remap = {all_mols.index(m): i for i, m in enumerate(sub_mols_present)}
        mol_arr = np.array([remap[int(x)] for x in mol_sub_old], dtype=np.int64)
        n_mol = len(sub_mols_present)
        col = {c: t.column(c).to_numpy(zero_copy_only=False)[sel_rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys_sub = keys_all.take(pa.array(sel_rows))
        keys_np = keys_sub.to_numpy(zero_copy_only=False)

        c_a = cosine_cache.Cache(RV22_COSINES / "v2v2_A_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[sel_rows]
        c_b = cosine_cache.Cache(RV22_COSINES / "v2v2_B_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[sel_rows]
        c_s = cosine_cache.Cache(SIM67_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[sel_rows]
        c_f = cosine_cache.Cache(FINAL30B_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[sel_rows]
        cos_ens4 = 0.25 * (c_a + c_b + c_s + c_f)
        cos_ens4, _, _ = scorers.fill_missing_cosines(cos_ens4, mol_arr, n_mol)

        ann = score.annotated(col)
        np_vals, _ = structure_prior.resolve_np_scores(
            cands_dir / "candidates.parquet", sel_rows, keys=keys_sub, processes=8,
            smiles_loader=lambda idx: stage.smiles_of(cands_dir / "candidates.parquet", idx),
        )
        share = structure_prior.share_spread(mol_arr, ann, np_vals, float(w_ship["np_annotated"]), float(w_ship["np_pubchem_only"]))
        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, float(w_ship["npflag"]))
        ob = annotation_kind.obtainable(keys_sub, obt_table)
        flag_obt = annotation_kind.spread(ann, ob, float(w_ship["npobt"]))

        is_ans_row = np.array([keys_np[i] == ans_map.get(sub_mols_present[mol_arr[i]], None) for i in range(len(mol_arr))], dtype=bool)

        # Full post-npflag+npobt Stage-1 score (with exact shipped weights, before GLACIER/FLARE)
        s_full_prior = score.terms(
            ann, mol_arr, col["formula_llr"], col["pmid_count"], col["patent_count"],
            float(w_ship["a"]), float(w_ship["lambda"]), score.Q, n_mol,
            cosine=cos_ens4, b=float(w_ship["b"]), n_taxa=col["n_taxa"],
            spread=share * flag_np * flag_obt,
        )["score"]
        perm_full, _ = score.order(mol_arr, s_full_prior, col["formula_rank"], None, score.CUTOFF)
        pm_full = mol_arr[perm_full]
        starts = np.searchsorted(pm_full, np.arange(n_mol))
        ends = np.r_[starts[1:], len(perm_full)]
        rank_full_s1 = {}
        for mi in range(n_mol):
            rows_m = perm_full[starts[mi] : ends[mi]]
            hits = np.flatnonzero(is_ans_row[rows_m])
            if len(hits):
                rank_full_s1[mi] = int(hits[0] + 1)

        sl_hits: dict[str, np.ndarray] = {}
        rank_base_s1: dict[int, int] = {}
        for cname, k_cap, use_npf, use_npo, ann_q in configs:
            sp = share * (flag_np if use_npf else 1.0) * (flag_obt if use_npo else 1.0)
            s1 = score.terms(
                ann, mol_arr, col["formula_llr"], col["pmid_count"], col["patent_count"],
                float(w_ship["a"]), float(w_ship["lambda"]), score.Q, n_mol,
                cosine=cos_ens4, b=float(w_ship["b"]), n_taxa=col["n_taxa"], spread=sp,
            )["score"]
            if cname == "K100_base":
                p0, _ = score.order(mol_arr, s1, col["formula_rank"], None, score.CUTOFF)
                pm0 = mol_arr[p0]
                st0 = np.searchsorted(pm0, np.arange(n_mol))
                en0 = np.r_[st0[1:], len(p0)]
                for mi in range(n_mol):
                    rm = p0[st0[mi] : en0[mi]]
                    h0 = np.flatnonzero(is_ans_row[rm])
                    if len(h0):
                        rank_base_s1[mi] = int(h0[0] + 1)
            sl_idx = shortlist.rows(mol_arr, s1, col["formula_rank"], k_cap, annotated=ann if ann_q is not None else None, annotated_quota=ann_q)
            in_sl = np.zeros(len(mol_arr), dtype=bool)
            in_sl[sl_idx] = True
            sl_hits[cname] = np.bincount(mol_arr[in_sl & is_ans_row], minlength=n_mol) > 0

        for cname in rescued_details:
            resc = np.flatnonzero(sl_hits[cname] & (~sl_hits["K100_base"]))
            for mi in resc.tolist():
                rescued_details[cname].append({
                    "dataset": ds,
                    "molecule_id": sub_mols_present[mi],
                    "rank_base_pre_shortlist": rank_base_s1.get(mi),
                    "rank_after_npflag_npobt_s1": rank_full_s1.get(mi),
                })

    summary = {}
    for cname, rows in rescued_details.items():
        top25_already = sum(1 for r in rows if r["rank_after_npflag_npobt_s1"] is not None and r["rank_after_npflag_npobt_s1"] <= 25)
        mrr_floor_s1 = sum(1.0 / r["rank_after_npflag_npobt_s1"] for r in rows if r["rank_after_npflag_npobt_s1"] is not None and r["rank_after_npflag_npobt_s1"] <= 25) / 1029.0
        summary[cname] = {
            "n_rescued": len(rows),
            "n_already_top25_before_glacier": top25_already,
            "s1_mrr_at_25_contribution_np_0_4": round(mrr_floor_s1, 4),
            "by_dataset": {ds: sum(1 for r in rows if r["dataset"] == ds) for ds in NP_DATASETS},
            "details": rows,
        }
        log(f"  [Fix 4 rescue] {cname:20s}: n_rescued={len(rows)} ({summary[cname]['by_dataset']}), "
            f"already_top25_s1={top25_already}, s1_mrr_floor={mrr_floor_s1:+.4f}")
    return summary


def live_end_to_end_smoke() -> dict[str, Any]:
    """Run real `pipeline/isomer_rank/stage.py` CLI on a 5-molecule Enveda subset with all winning opt-in flags
    AND verify `kaggle_upload.code_dir()` builds cleanly with zero `pipeline.results` runtime imports."""
    log("=== Live End-to-End `stage.py` + `kaggle_upload.code_dir()` Smoke Verification ===")
    mlp_json = RESULTS_DIR / "meta_reranker_mlp_dev.json"
    lin_json = RESULTS_DIR / "meta_reranker_linear_dev.json"
    assert mlp_json.is_file() and lin_json.is_file(), "Run ablate_stacked_dev.py first!"

    with tempfile.TemporaryDirectory(prefix="forensic_0cu_smoke_") as td:
        tdp = Path(td)
        # Build a tiny 5-molecule Enveda formula_to_isomer & spectra subset
        f2i_src = EVAL_RUNS_SIM67 / "enveda_natural_products" / "up_to_3_spectra" / "formula_to_isomer"
        sp_src = EVAL_RUNS / "enveda_natural_products" / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        mols_all = pq.read_table(f2i_src / "molecules.parquet").to_pandas()
        sub_mols = mols_all.head(5).copy()
        mids = sub_mols["molecule_id"].tolist()

        sub_f2i = tdp / "f2i"
        sub_f2i.mkdir()
        pq.write_table(pa.Table.from_pandas(sub_mols, preserve_index=False), sub_f2i / "molecules.parquet")
        cand_t = pq.read_table(f2i_src / "candidates.parquet", filters=[("molecule_id", "in", mids)])
        pq.write_table(cand_t, sub_f2i / "candidates.parquet")
        rec_f2i = json.loads((f2i_src / "record.json").read_text())
        (sub_f2i / "record.json").write_text(json.dumps(rec_f2i))

        sub_sp = tdp / "spectra.parquet"
        sp_t = pq.read_table(sp_src, filters=[("molecule_id", "in", mids)])
        pq.write_table(sp_t, sub_sp)

        out_dir = tdp / "rank_out"
        cmd = [
            str(ROOT / ".venv" / "bin" / "python"), "-I", str(ROOT / "pipeline" / "isomer_rank" / "stage.py"),
            "--candidates", str(sub_f2i),
            "--spectra", str(sp_src),
            "--out", str(out_dir),
            "--weights", "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable",
            "--library-mode", "fragment_max",
            "--e180-library-policy", "high_gate",
            "--e180-high-gate-cutoff", "0.90",
            "--e180-high-gate-min-matched", "4",
            "--e180-exclude-keys", str(WORK_DIR / "e180_only_keys.npy"),
            "--loss-weight-floor", "0.0",
            "--fragment-rules-v2",
            "--ranker-combine", "zscore_mean",
            "--npflag-before-shortlist",
            "--npobt-before-shortlist",
            "--shortlist-annotated-quota", "50",
            "--glacier-batch-size", "48",
            "--glacier-neg-null-energy", "merge204060",
            "--glacier-ion-loss-mode", "legacy",
            "--meta-reranker", str(mlp_json),
            "--spectral-combiner-v2", str(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"),
            "--shortlist-size", "25",
            "--no-simulation-cache",
            "--glacier-pos", str(INPUTS / "glacier" / "s3_arm3_v2.pt"),
            "--glacier-neg", str(INPUTS / "glacier" / "s3_neg_v2.pt"),
            "--glacier-neg-mode", "adduct_energy",
            "--glacier-neg-instrument", "timsTOF",
            "--glacier-energy-match",
            "--glacier-metric", "hybrid",
            "--glacier-null-energy", "merge204060",
            "--glacier-pos-simulations", "/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_arm3_v2_from_s3v1_dev",
            "--glacier-neg-simulations", "/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_neg_v2_from_v1_dev",
            "--flare-checkpoint", str(INPUTS / "flare" / "flare_v1_last.pt"),
            "--flare-v2-checkpoint", str(INPUTS / "flare" / "flare_v2_ema.pt"),
            "--iceberg-checkpoint", str(INPUTS / "iceberg" / "iceberg_timstof_contr_last.pt"),
            "--iceberg-mode", "backfill",
            "--processes", "2",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            log(f"  SMOKE FAILED ({proc.returncode}):\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}")
            raise RuntimeError(f"Live stage.py smoke failed: {proc.returncode}")
        rec = json.loads((out_dir / "record.json").read_text())
        top_df = pq.read_table(out_dir / "ranked.parquet").to_pandas()
        log(f"  stage.py live 5-mol smoke PASSED in {elapsed:.1f}s (rows={len(top_df)}, meta_reranker={rec.get('meta_reranker', {}).get('family')}, e180={rec.get('e180_library_policy')})")

        # Verify kaggle_upload.code_dir() builds clean code.zip with meta_reranker.py and 0 pipeline/results files
        import zipfile
        code_stage = kaggle_upload.code_dir()
        with zipfile.ZipFile(code_stage / "code.zip") as zf:
            znames = zf.namelist()
        assert "pipeline/isomer_rank/meta_reranker.py" in znames
        assert not any(n.startswith("pipeline/results/") for n in znames)
        log(f"  kaggle_upload.code_dir() smoke PASSED ({len(znames)} files in code.zip)")
        return {
            "stage_smoke_passed": True,
            "stage_smoke_seconds": round(elapsed, 1),
            "ranked_rows": int(len(top_df)),
            "record_keys": {
                "loss_weight_floor": rec.get("loss_weight_floor"),
                "fragment_rules_v2": rec.get("fragment_rules_v2"),
                "ranker_combine": rec.get("ranker_combine"),
                "npflag_before_shortlist": rec.get("npflag_before_shortlist"),
                "npobt_before_shortlist": rec.get("npobt_before_shortlist"),
                "shortlist_annotated_quota": rec.get("shortlist_annotated_quota"),
                "e180_library_policy": rec.get("e180_library_policy"),
                "meta_reranker": rec.get("meta_reranker"),
            },
            "kaggle_code_dir_passed": True,
            "code_zip_files": len(znames),
        }


def main() -> None:
    out = {
        "strict_casmi_lock": True,
        "fix4_rescues": check_shortlist_rescued_ranks(),
        "live_smoke": live_end_to_end_smoke(),
    }
    p = WORK_DIR / "verify_fix4_and_smoke.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    log(f"Saved {p}")


if __name__ == "__main__":
    main()
