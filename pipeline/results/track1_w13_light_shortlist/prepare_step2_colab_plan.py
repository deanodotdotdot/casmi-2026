"""W13-A2 Step 2 Prep: Export Net-New Boundary Candidates & Generate Verified 0-CU Colab Batch Plan.

Reads the cached Fix 3 dev04 candidates and ens4_AB_ema cosines built in Step 1, extracts the exact
net-new boundary rows (`short_variant \\ short_base`) for:
  1. `superset_global_K200` (union of `global_K200_half_noobt`, `global_K200_half_noobt_aq100`, `global_K200_full`),
  2. `light350_K200_aq100` (`light350_K200_half_noobt_aq100`),
  3. `transition84` (all 84 recall-transition molecules across global K=200 variants; <= 10,000 net-new rows).

Then invokes `pipeline/isomer_rank/colab_batch_score.py --mode plan` (0-CU dry run, zero Colab CLI calls)
to produce verified Colab GPU batch-scoring plans and computes the Kaggle 2x T4 runtime projections stacked
with `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59`.

STRICT RULES:
  - ZERO CASMI reads.
  - ZERO GPU allocations.
  - Writes ONLY under this worktree's `build/w13a2_shortlist/colab_batch/` and
    `pipeline/results/track1_w13_light_shortlist/`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.isomer_rank import (
    annotation_kind,
    combiner,
    score,
    shortlist,
    structure_prior,
)
from pipeline.paths import INPUTS, OUT

DEV_DATASETS: tuple[str, ...] = (
    "timsbench_plant_standards",
    "enveda_natural_products",
    "public_natural_products",
    "gnps_timstof_stress",
)
ENS4_WEIGHT_SET = (
    "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
)
DEV04_CUBE_DIR = INPUTS / "dev04_cube"
WORK_OUT = OUT / "w13a2_shortlist"
DEV04_CAND_ROOT = WORK_OUT / "dev04_candidates"
ENS4_CACHE_ROOT = WORK_OUT / "ens4_cosines"
COLAB_BATCH_DIR = WORK_OUT / "colab_batch"
RESULT_DIR = ROOT / "pipeline" / "results" / "track1_w13_light_shortlist"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_colab_plan(cand_path: Path, spec_path: Path, out_dir: Path, session: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py"),
        "--mode", "plan",
        "--candidates", str(cand_path),
        "--spectra", str(spec_path),
        "--out", str(out_dir),
        "--profile", "wave_d_s4_t1a_v2_t1c",
        "--scorers", "glacier_v2,flare_v1,flare_v2,iceberg",
        "--gpu", "L4",
        "--fallback-gpu", "T4,A100",
        "--max-cu-budget", "15.0",
        "--session", session,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Extract the JSON object from stdout
    txt = res.stdout.strip()
    start = txt.find("{")
    if start < 0:
        raise RuntimeError(f"Expected JSON output from colab_batch_score.py --mode plan, got:\n{txt}")
    return json.loads(txt[start:])


def main() -> int:
    COLAB_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    step1 = json.loads((RESULT_DIR / "step1_audit.json").read_text())
    mol_meta = pd.read_parquet(DEV04_CUBE_DIR / "molecules.parquet")

    # Identify all 84 transition molecules (union across global K=200 variants)
    trans_mids: set[tuple[str, str]] = set()
    for vn in ("global_K200_full", "global_K200_half_noobt", "global_K200_half_noobt_aq100"):
        for item in step1["transitions"].get(vn, []):
            trans_mids.add((str(item["dataset"]), str(item["molecule_id"])))
    log(f"Union of global K=200 recall-transition molecules: {len(trans_mids)}")

    cfg_base = combiner.configure(
        ENS4_WEIGHT_SET, [], score.Q, log=lambda _m: None,
        npflag_before_shortlist=True, npobt_before_shortlist=True,
    )
    sw = cfg_base.shortlist_weights
    base_fo = combiner.resolve(combiner.FORMULA_ONLY)

    # Load FLARE cache to filter out already-cached FLARE pairs when reporting uncached counts
    fl_v2_pairs: set[tuple[str, str]] = set()
    for d in sorted((INPUTS / "flare" / "cache").iterdir()):
        if not d.is_dir():
            continue
        meta = json.loads((d / "meta.json").read_text())
        if float(meta.get("adduct_weights", {}).get("[M+CH2O2-H]-", 0.3)) >= 0.99:
            for p in d.glob("*.parquet"):
                t = pq.read_table(p, columns=["molecule_id", "smiles"])
                for m, s in zip(t.column("molecule_id").to_pylist(), t.column("smiles").to_pylist()):
                    fl_v2_pairs.add((m, s))

    rows_superset: list[dict[str, Any]] = []
    rows_light350: list[dict[str, Any]] = []
    rows_trans84: list[dict[str, Any]] = []
    spec_tables: list[pa.Table] = []

    for ds in DEV_DATASETS:
        ds_meta = mol_meta[mol_meta["dataset"] == ds].copy()
        meta_by_mid = ds_meta.set_index("molecule_id").to_dict(orient="index")
        cand_dir = DEV04_CAND_ROOT / ds
        spec_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"

        t_cand = pq.read_table(
            cand_dir / "candidates.parquet",
            columns=[
                "molecule_id", "formula_rank", "formula_llr", "key", "smiles",
                "pmid_count", "patent_count", "n_taxa", "np_score", *score.ANNOTATION_FLAGS,
            ],
        )
        molecules = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist()
        n_mol = len(molecules)
        mid_to_idx = {m: i for i, m in enumerate(molecules)}
        mol = np.array([mid_to_idx[m] for m in t_cand.column("molecule_id").to_pylist()], dtype=np.int64)
        keys = t_cand.column("key").combine_chunks().cast(pa.string())
        keys_list = keys.to_pylist()
        smiles_list = t_cand.column("smiles").to_pylist()

        col = {
            "formula_rank": t_cand.column("formula_rank").to_numpy(zero_copy_only=False).astype(np.int64),
            "formula_llr": t_cand.column("formula_llr").to_numpy(zero_copy_only=False).astype(np.float64),
            "pmid_count": t_cand.column("pmid_count").to_numpy(zero_copy_only=False).astype(np.float64),
            "patent_count": t_cand.column("patent_count").to_numpy(zero_copy_only=False).astype(np.float64),
            "n_taxa": t_cand.column("n_taxa").to_numpy(zero_copy_only=False).astype(np.float64),
        }
        for fl_name in score.ANNOTATION_FLAGS:
            col[fl_name] = t_cand.column(fl_name).to_numpy(zero_copy_only=False).astype(bool)

        z = np.load(ENS4_CACHE_ROOT / f"{ds}.npz")
        cos, without_cosine = z["cos"], z["without_cosine"]

        ann = score.annotated(col)
        np_vals = t_cand.column("np_score").to_numpy(zero_copy_only=False).astype(np.float64)
        wa, wp = float(cfg_base.weights["np_annotated"]), float(cfg_base.weights["np_pubchem_only"])
        share = structure_prior.share_spread(mol, ann, np_vals, wa, wp)
        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, cfg_base.weights["npflag"])
        ob = annotation_kind.obtainable(keys, annotation_kind.default_table())
        flag_obt = annotation_kind.spread(ann, ob, cfg_base.weights["npobt"])

        a_arr = np.where(without_cosine, float(base_fo["a"]), float(sw["a"]))
        lam_arr = np.where(without_cosine, float(base_fo["lambda"]), float(sw["lambda"]))
        b_arr = np.where(without_cosine, 0.0, float(sw["b"]))
        c_clean = np.where(without_cosine[mol], 0.0, cos)

        s1_base = score.terms(
            ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
            a_arr, lam_arr, score.Q, n_mol,
            cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0,
            spread=share * (flag_np * flag_obt),
        )["score"]
        s1_soft = score.terms(
            ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
            a_arr, lam_arr, score.Q, n_mol,
            cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0,
            spread=share * (flag_np ** 0.5),
        )["score"]

        mol_is_dev04 = np.array([bool(meta_by_mid[m]["is_dev04"]) for m in molecules], dtype=bool)
        mol_light350 = np.array([float(meta_by_mid[m]["neutral_mass"]) <= 350.0 for m in molecules], dtype=bool)

        sh_base = set(shortlist.rows(mol, s1_base, col["formula_rank"], n=100).tolist())
        sh_g200_full = shortlist.rows(mol, s1_base, col["formula_rank"], n=200)
        sh_g200_soft = shortlist.rows(mol, s1_soft, col["formula_rank"], n=200)
        sh_g200_aq100 = shortlist.rows(mol, s1_soft, col["formula_rank"], n=200, annotated=ann, annotated_quota=100)

        sh_g200_aq100_set = set(sh_g200_aq100.tolist())
        union_global = np.unique(np.concatenate([sh_g200_full, sh_g200_soft, sh_g200_aq100]))
        for r in union_global.tolist():
            if r in sh_base:
                continue
            mi = int(mol[r])
            if not mol_is_dev04[mi]:
                continue
            mid = molecules[mi]
            smi = smiles_list[r]
            rec = {"dataset": ds, "molecule_id": mid, "key": keys_list[r], "smiles": smi}
            rows_superset.append(rec)
            if mol_light350[mi] and r in sh_g200_aq100_set:
                rows_light350.append(rec)
            if (ds, mid) in trans_mids:
                rows_trans84.append(rec)

        # Collect dev04 spectra for unified spectra parquet
        dev_mids_ds = [m for m, ok in zip(molecules, mol_is_dev04) if ok]
        st = pq.read_table(spec_path, filters=[("molecule_id", "in", dev_mids_ds)])
        spec_tables.append(st)

    # Deduplicate spectra on (molecule_id, spectrum_id if present) and save
    spec_all = pa.concat_tables(spec_tables, promote_options="default")
    spec_out = COLAB_BATCH_DIR / "dev04_spectra.parquet"
    pq.write_table(spec_all, spec_out)

    df_sup = pd.DataFrame(rows_superset).drop_duplicates(subset=["molecule_id", "key"])
    df_l350 = pd.DataFrame(rows_light350).drop_duplicates(subset=["molecule_id", "key"])
    df_t84 = pd.DataFrame(rows_trans84).drop_duplicates(subset=["molecule_id", "key"])

    # Also filter to uncached FLARE rows for exact count
    uncached_sup = sum(1 for m, s in zip(df_sup["molecule_id"], df_sup["smiles"]) if (m, s) not in fl_v2_pairs)
    uncached_l350 = sum(1 for m, s in zip(df_l350["molecule_id"], df_l350["smiles"]) if (m, s) not in fl_v2_pairs)
    uncached_t84 = sum(1 for m, s in zip(df_t84["molecule_id"], df_t84["smiles"]) if (m, s) not in fl_v2_pairs)

    sup_path = COLAB_BATCH_DIR / "boundary_superset_global_k200.parquet"
    l350_path = COLAB_BATCH_DIR / "boundary_light350_k200_aq100.parquet"
    t84_path = COLAB_BATCH_DIR / "boundary_transition84.parquet"
    df_sup.to_parquet(sup_path, index=False)
    df_l350.to_parquet(l350_path, index=False)
    df_t84.to_parquet(t84_path, index=False)

    log(f"Exported superset_global_k200: {len(df_sup):,} pairs ({df_sup['smiles'].nunique():,} uniq SMILES, {uncached_sup:,} uncached FLARE)")
    log(f"Exported light350_k200_aq100:  {len(df_l350):,} pairs ({df_l350['smiles'].nunique():,} uniq SMILES, {uncached_l350:,} uncached FLARE)")
    log(f"Exported transition84:         {len(df_t84):,} pairs ({df_t84['smiles'].nunique():,} uniq SMILES, {uncached_t84:,} uncached FLARE)")

    # Run 0-CU colab_batch_score.py --mode plan on superset & light350
    plan_sup = run_colab_plan(sup_path, spec_out, COLAB_BATCH_DIR / "scores_superset", "w13a2-shortlist-superset")
    plan_l350 = run_colab_plan(l350_path, spec_out, COLAB_BATCH_DIR / "scores_light350", "w13a2-shortlist-light350")

    # Compute Kaggle 2x T4 runtime projections stacked with wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59
    # Grounded in SUBMISSIONS.md + shortlist_k200/summary.md:
    #   wave_d_s4 base (K=100, 1.000x): ~55.0 min (~20.0 min fixed formula/ranker/I/O + ~35.0 min shortlist-proportional GLACIER+FLARE+ICEBERG+frag/ana)
    #   reach_v4_shift_p59 overhead: ~50.0 min (reach_v4_shift ~45 min + #59 ~5 min) -> ~105.0 min total baseline
    base_fixed_min = 20.0
    base_sl_min = 35.0
    reach_v4_p59_min = 50.0
    rt_proj: dict[str, Any] = {}
    for vname, cs in step1["cache_coverage"].items():
        mult = float(cs["shortlist_multiplier"])
        s4_min = base_fixed_min + base_sl_min * mult
        stacked_min = s4_min + reach_v4_p59_min
        rt_proj[vname] = {
            "shortlist_multiplier": mult,
            "projected_s4_2xT4_min": round(s4_min, 1),
            "projected_stacked_reach_v4_p59_2xT4_min": round(stacked_min, 1),
            "passes_220min_keep_gate": stacked_min <= 220.0,
            "passes_390min_budget": stacked_min <= 390.0,
        }

    bundle = {
        "schema_version": "w13a2_colab_batch_plan/v1",
        "counts": {
            "superset_global_k200": {
                "pairs": int(len(df_sup)),
                "unique_smiles": int(df_sup["smiles"].nunique()),
                "uncached_flare_pairs": int(uncached_sup),
                "parquet": str(sup_path),
            },
            "light350_k200_aq100": {
                "pairs": int(len(df_l350)),
                "unique_smiles": int(df_l350["smiles"].nunique()),
                "uncached_flare_pairs": int(uncached_l350),
                "parquet": str(l350_path),
            },
            "transition84": {
                "pairs": int(len(df_t84)),
                "unique_smiles": int(df_t84["smiles"].nunique()),
                "uncached_flare_pairs": int(uncached_t84),
                "parquet": str(t84_path),
            },
            "spectra_parquet": str(spec_out),
        },
        "colab_plan_superset_global_k200": plan_sup,
        "colab_plan_light350_k200_aq100": plan_l350,
        "kaggle_2xT4_runtime_projections": rt_proj,
    }
    out_json = RESULT_DIR / "colab_batch_plan.json"
    out_json.write_text(json.dumps(bundle, indent=2) + "\n")
    log(f"Wrote {out_json}")
    print("\n=== KAGGLE 2x T4 RUNTIME PROJECTIONS (stacked with reach_v4_shift_p59) ===")
    for vname, rp in rt_proj.items():
        print(
            f"  {vname:<42} mult={rp['shortlist_multiplier']:.3f}x -> "
            f"S4={rp['projected_s4_2xT4_min']:5.1f} min | "
            f"stacked_reach_v4_p59={rp['projected_stacked_reach_v4_p59_2xT4_min']:5.1f} min "
            f"(<=220m: {rp['passes_220min_keep_gate']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
