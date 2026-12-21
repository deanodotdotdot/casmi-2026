"""W13-A2 Step 2b: Export Missing `base_K100 \\ dev04_cube` Rows into 2 Balanced L4 Shards.

Live Fix 3 `formula_to_isomer` puts `77,027` rows into `base_K100` across `dev04` that were absent
from the legacy `dev04_cube/base_candidates.parquet`. Leaving those rows `NaN` in `base_K100` while
scoring `101..200` on Colab creates an asymmetric missing-score artifact (`95` answers affected).

This script exports ONLY those missing `base_K100` rows (`is_dev04` molecules, `0` CASMI) into 2
workload-balanced `L4`-only shards (`~38.5k` rows, `~18-20 min` on `L4`, `~1.8 CU` total expected)
and runs `colab_batch_score.py --mode plan` (`0 CU`) on each shard.
"""
from __future__ import annotations

import json
import shlex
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

from clean.adducts import norm_adduct
from pipeline.isomer_rank import (
    annotation_kind,
    combiner,
    score,
    shortlist,
    simulated,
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
BACKFILL_DIR = COLAB_BATCH_DIR / "base_backfill"
RESULT_DIR = ROOT / "pipeline" / "results" / "track1_w13_light_shortlist"

N_SHARDS = 2
TIMEOUT_SECONDS = 3300
MAX_CU_PER_SHARD = 3.0
L4_SIMS_PER_SEC = 100.0
L4_FLARE_SMILES_PER_SEC = 180.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def estimate_glacier_sims_per_mol(cand_df: pd.DataFrame, spec_df: pd.DataFrame) -> dict[str, int]:
    pos_e_by_mol: dict[str, set[float]] = {}
    neg_ae_by_mol: dict[str, set[tuple[str, float]]] = {}
    for mid, add_raw, ce_val in zip(
        spec_df["molecule_id"].tolist(),
        spec_df["adduct"].tolist(),
        spec_df["collision_energy_ev"].tolist(),
    ):
        a = norm_adduct(add_raw)
        if a is None:
            continue
        if not a.endswith("-"):
            plan = simulated.resolve_energy_plan(ce_val, null_policy="merge204060")
            s = pos_e_by_mol.setdefault(str(mid), set())
            for e, _w in plan:
                s.add(float(e))
        else:
            plan = simulated.resolve_energy_plan(ce_val, null_policy="35ev")
            s = neg_ae_by_mol.setdefault(str(mid), set())
            for e, _w in plan:
                s.add((a, float(e)))
    uniq_smi_per_mol = cand_df.groupby("molecule_id")["smiles"].nunique().to_dict()
    return {
        str(mid): int(n_smi) * (len(pos_e_by_mol.get(str(mid), ())) + len(neg_ae_by_mol.get(str(mid), ())))
        for mid, n_smi in uniq_smi_per_mol.items()
    }


def run_colab_plan(cand_path: Path, spec_path: Path, out_dir: Path, session: str) -> tuple[dict[str, Any], list[str]]:
    base_args = [
        "--candidates", str(cand_path),
        "--spectra", str(spec_path),
        "--out", str(out_dir),
        "--profile", "wave_d_s4_t1a_v2_t1c",
        "--scorers", "glacier_v2,flare_v1,flare_v2,iceberg",
        "--gpu", "L4",
        "--fallback-gpu", "",
        "--timeout-seconds", str(TIMEOUT_SECONDS),
        "--max-cu-budget", str(MAX_CU_PER_SHARD),
        "--session", session,
    ]
    plan_cmd = [sys.executable, "-I", str(ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py"), "--mode", "plan", *base_args]
    colab_cmd = [".venv/bin/python", "-I", "pipeline/isomer_rank/colab_batch_score.py", "--mode", "colab", *base_args]
    res = subprocess.run(plan_cmd, capture_output=True, text=True, check=True)
    txt = res.stdout.strip()
    start = txt.find("{")
    if start < 0:
        raise RuntimeError(f"Expected JSON from colab_batch_score.py --mode plan, got:\n{txt}")
    return json.loads(txt[start:]), colab_cmd


def main() -> int:
    BACKFILL_DIR.mkdir(parents=True, exist_ok=True)
    bc = pq.read_table(DEV04_CUBE_DIR / "base_candidates.parquet", columns=["molecule_id", "key"])
    cube_mk = set(zip(bc.column("molecule_id").to_pylist(), bc.column("key").to_pylist()))
    mol_meta = pd.read_parquet(DEV04_CUBE_DIR / "molecules.parquet")

    cfg_base = combiner.configure(
        ENS4_WEIGHT_SET, [], score.Q, log=lambda _m: None,
        npflag_before_shortlist=True, npobt_before_shortlist=True,
    )
    sw = cfg_base.shortlist_weights
    base_fo = combiner.resolve(combiner.FORMULA_ONLY)

    missing_rows: list[dict[str, Any]] = []
    for ds in DEV_DATASETS:
        ds_meta = mol_meta[mol_meta["dataset"] == ds].copy()
        meta_by_mid = ds_meta.set_index("molecule_id").to_dict(orient="index")
        cand_dir = DEV04_CAND_ROOT / ds
        t_cand = pq.read_table(
            cand_dir / "candidates.parquet",
            columns=[
                "molecule_id", "formula_rank", "formula_llr", "key", "smiles",
                "pmid_count", "patent_count", "n_taxa", "np_score", *score.ANNOTATION_FLAGS,
            ],
        )
        molecules = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist()
        mid_to_idx = {m: i for i, m in enumerate(molecules)}
        mol = np.array([mid_to_idx[m] for m in t_cand.column("molecule_id").to_pylist()], dtype=np.int64)
        keys = t_cand.column("key").combine_chunks().cast(pa.string())
        keys_l = keys.to_pylist()
        smis_l = t_cand.column("smiles").to_pylist()
        col = {c: t_cand.column(c).to_numpy(zero_copy_only=False) for c in ("formula_rank", "formula_llr", "pmid_count", "patent_count", "n_taxa", *score.ANNOTATION_FLAGS)}
        z = np.load(ENS4_CACHE_ROOT / f"{ds}.npz")
        cos, wc = z["cos"], z["without_cosine"]
        ann = score.annotated(col)
        share = structure_prior.share_spread(mol, ann, t_cand.column("np_score").to_numpy(zero_copy_only=False).astype(np.float64), float(cfg_base.weights["np_annotated"]), float(cfg_base.weights["np_pubchem_only"]))
        flag_np = annotation_kind.spread(ann, annotation_kind.flagged(col), cfg_base.weights["npflag"])
        flag_obt = annotation_kind.spread(ann, annotation_kind.obtainable(keys, annotation_kind.default_table()), cfg_base.weights["npobt"])
        s1_base = score.terms(
            ann, mol, col["formula_llr"].astype(float), col["pmid_count"].astype(float), col["patent_count"].astype(float),
            np.where(wc, float(base_fo["a"]), float(sw["a"])),
            np.where(wc, float(base_fo["lambda"]), float(sw["lambda"])),
            score.Q, len(molecules),
            cosine=np.where(wc[mol], 0.0, cos), b=np.where(wc, 0.0, float(sw["b"])),
            n_taxa=col["n_taxa"].astype(float), organism=0.0, spread=share * flag_np * flag_obt,
        )["score"]
        sh_base = shortlist.rows(mol, s1_base, col["formula_rank"].astype(np.int64), n=100)
        mol_is_dev04 = np.array([bool(meta_by_mid[m]["is_dev04"]) for m in molecules], dtype=bool)
        for r in sh_base.tolist():
            mi = int(mol[r])
            if not mol_is_dev04[mi]:
                continue
            mid = molecules[mi]
            k = keys_l[r]
            if (mid, k) not in cube_mk:
                missing_rows.append({"dataset": ds, "molecule_id": mid, "key": k, "smiles": smis_l[r]})

    cand_df = pd.DataFrame(missing_rows).drop_duplicates(subset=["molecule_id", "key"]).reset_index(drop=True)
    spec_df = pd.read_parquet(COLAB_BATCH_DIR / "dev04_spectra.parquet")
    assert not cand_df["molecule_id"].astype(str).str.lower().str.contains("casmi").any()

    est_sims = estimate_glacier_sims_per_mol(cand_df, spec_df)
    total_est_sims = sum(est_sims.values())
    log(f"Missing base_K100 rows (is_dev04): {len(cand_df):,} rows, {len(est_sims):,} mols, est GLACIER v2 sims={total_est_sims:,}")

    sorted_mols = sorted(est_sims.items(), key=lambda kv: (-kv[1], kv[0]))
    shard_mols: list[list[str]] = [[] for _ in range(N_SHARDS)]
    shard_loads = [0] * N_SHARDS
    for mid, load in sorted_mols:
        best_s = int(np.argmin(shard_loads))
        shard_mols[best_s].append(mid)
        shard_loads[best_s] += load

    shard_records: list[dict[str, Any]] = []
    for si in range(N_SHARDS):
        mset = set(shard_mols[si])
        sc = cand_df[cand_df["molecule_id"].isin(mset)].reset_index(drop=True)
        ss = spec_df[spec_df["molecule_id"].isin(mset)].reset_index(drop=True)
        c_out = BACKFILL_DIR / f"backfill_shard_{si}.parquet"
        s_out = BACKFILL_DIR / f"spectra_backfill_{si}.parquet"
        sc.to_parquet(c_out, index=False)
        ss.to_parquet(s_out, index=False)
        score_out = BACKFILL_DIR / f"scores_backfill_{si}"
        session_name = f"w13a2-base-bf-{si}"
        plan_json, colab_cmd = run_colab_plan(c_out, s_out, score_out, session_name)
        n_uniq_smi = int(sc["smiles"].nunique())
        est_min = shard_loads[si] / L4_SIMS_PER_SEC / 60.0 + n_uniq_smi / L4_FLARE_SMILES_PER_SEC / 60.0 + 2.0
        shard_records.append({
            "shard_id": si,
            "session": session_name,
            "candidates_parquet": str(c_out),
            "spectra_parquet": str(s_out),
            "scores_out_dir": str(score_out),
            "n_molecules": len(mset),
            "n_rows": int(len(sc)),
            "n_unique_smiles": n_uniq_smi,
            "est_glacier_v2_sims": int(shard_loads[si]),
            "est_l4_minutes": round(est_min, 1),
            "fits_3300s_timeout": est_min <= 45.0,
            "colab_cmd": shlex.join(colab_cmd),
            "plan": plan_json,
        })
        log(f"  backfill_{si}: mols={len(mset):>4}, rows={len(sc):>6,}, uniq_smi={n_uniq_smi:>6,}, est_g2_sims={shard_loads[si]:>7,}, est_L4={est_min:4.1f} min")

    out_bundle = {
        "schema_version": "w13a2_colab_base_backfill_2shards/v1",
        "n_shards": N_SHARDS,
        "gpu": "L4",
        "fallback_gpu": "",
        "timeout_seconds": TIMEOUT_SECONDS,
        "total_rows": int(len(cand_df)),
        "total_molecules": int(len(est_sims)),
        "total_est_glacier_v2_sims": int(total_est_sims),
        "total_worst_case_cu": round(sum(r["plan"]["cu_budget"]["worst_case_cu"] for r in shard_records), 3),
        "total_expected_cu": round(sum(r["est_l4_minutes"] / 60.0 * 2.73 for r in shard_records), 2),
        "all_shards_within_budget": all(r["plan"]["cu_budget"]["within_budget"] for r in shard_records),
        "all_shards_fit_timeout": all(r["fits_3300s_timeout"] for r in shard_records),
        "all_shards_zero_cu_dry_run": all(r["plan"]["zero_cu_dry_run"] for r in shard_records),
        "shards": shard_records,
    }
    out_json = RESULT_DIR / "colab_batch_plan_base_backfill_2shards.json"
    out_json.write_text(json.dumps(out_bundle, indent=2) + "\n")
    log(f"Wrote {out_json} (total_rows={len(cand_df):,}, expected_cu={out_bundle['total_expected_cu']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
