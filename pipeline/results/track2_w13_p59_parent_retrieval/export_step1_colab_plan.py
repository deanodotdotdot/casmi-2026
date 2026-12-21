"""Export exact Stage-2 Colab scoring plan (`0 CU`, `--mode plan`) for Step 1 Pareto-optimal #59 configs.

Exports the exact deduplicated union of uncached `(molecule_id, key, smiles)` candidates across:
  1. `shipped_p59`:              `fb_lt2`,        `modcos >= 0.60`,       `mp>=4`, `P=12`, `k=20`
  2. `pareto1_fb_lt2_hyb60mp45`: `fb_lt2`,        `hybrid_60_mp >= 0.45`, `mp>=4`, `P=20`, `k=20`
  3. `pareto2_p30_modcos40`:     `fb_lt2_or_p30`, `modcos >= 0.40`,       `mp>=4`, `P=20`, `k=20`
  4. `pareto3_p30_hyb60mp45`:    `fb_lt2_or_p30`, `hybrid_60_mp >= 0.45`, `mp>=4`, `P=20`, `k=20`

Scoring this single union ONCE on Colab GPU (~0.30 CU, well under 2.0 CU) enables exact apples-to-apples
Stage-2 `dev04` nested OOF `judge.py lao` + `judge.py dirs` evaluation of all 4 configs (plus intermediate
thresholds 0.50/0.45/0.40) stacked on `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json`.

Zero GPU calls, zero CASMI reads, zero writes to `/home/dean/mass-spec/build/`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.results.track2_w13_p59_parent_retrieval import run_step1_parent_retrieval_sweep as S1

RES_DIR = Path(__file__).resolve().parent
PLAN_DIR = S1.WORK_DIR / "stage2_colab_plan"

PARETO_CONFIGS: tuple[dict[str, Any], ...] = (
    {"name": "shipped_p59", "metric": "modcos", "min_score": 0.60, "min_mp": 4, "max_parents": 12, "trigger": "fb_lt2", "top_k": 20},
    {"name": "pareto1_fb_lt2_hyb60mp45", "metric": "hybrid_60_mp", "min_score": 0.45, "min_mp": 4, "max_parents": 20, "trigger": "fb_lt2", "top_k": 20},
    {"name": "pareto2_p30_modcos40", "metric": "modcos", "min_score": 0.40, "min_mp": 4, "max_parents": 20, "trigger": "fb_lt2_or_p30", "top_k": 20},
    {"name": "pareto3_p30_hyb60mp45", "metric": "hybrid_60_mp", "min_score": 0.45, "min_mp": 4, "max_parents": 20, "trigger": "fb_lt2_or_p30", "top_k": 20},
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    mol_meta, _, _, _, _, _ = S1.build_tier_cal_mol_meta()
    parent_df = pq.read_table(S1.WORK_DIR / "dev04_loose_parents.parquet").to_pandas()
    cand_df = pq.read_table(S1.WORK_DIR / "dev04_loose_candidates_flare.parquet").to_pandas()
    edges_df = pq.read_table(S1.WORK_DIR / "dev04_loose_edges.parquet").to_pandas()

    metric_arrays = S1.compute_metric_scores(parent_df)
    edge_lookup: dict[tuple[str, str, int, int], list[str]] = {}
    for r in edges_df.itertuples(index=False):
        edge_lookup.setdefault((str(r.molecule_id), str(r.parent_ik14), int(r.target_fkey), int(r.delta_idx)), []).append(str(r.key))
    cand_lookup = {
        (str(r.molecule_id), str(r.key)): (
            str(r.dataset), str(r.smiles), int(r.formula_key), float(r.flare_v2),
            bool(r.keep_A), bool(r.keep_B), bool(r.is_answer), bool(r.in_score_cache),
        )
        for r in cand_df.itertuples(index=False)
    }
    mol_to_pidxs = {str(mid): np.asarray(idxs, dtype=np.int64) for mid, idxs in parent_df.groupby("molecule_id", sort=False).groups.items()}
    p_ik14 = parent_df["parent_ik14"].to_numpy()
    p_tfk = parent_df["target_fkey"].to_numpy(np.int64)
    p_didx = parent_df["delta_idx"].to_numpy(np.int64)
    p_mp = parent_df["n_matched"].to_numpy(np.int64)

    trig_defs = {
        "fb_lt2": lambda v, c: v[f"unprom_{c}"] and v[f"n_live_{c}"] < 2,
        "fb_lt2_or_p30": lambda v, c: v[f"unprom_{c}"] and (v[f"n_live_{c}"] < 2 or v[f"max_p_{c}"] < 0.30),
    }
    trig_mols = {
        k: ({m for m, v in mol_meta.items() if fn(v, "A")}, {m for m, v in mol_meta.items() if fn(v, "B")})
        for k, fn in trig_defs.items()
    }

    union_by_ds: dict[str, dict[tuple[str, str], dict[str, Any]]] = {ds: {} for ds in S1.ALL_DEV_DATASETS}
    per_cfg_counts: dict[str, dict[str, int]] = {}

    for cfg in PARETO_CONFIGS:
        scores = metric_arrays[cfg["metric"]]
        sA, sB = trig_mols[cfg["trigger"]]
        sU = sA | sB
        n_tot = 0
        n_unc = 0
        for mid in sU:
            pidxs = mol_to_pidxs.get(mid)
            if pidxs is None:
                continue
            sc_m, mp_m = scores[pidxs], p_mp[pidxs]
            ok = (sc_m >= cfg["min_score"]) & (mp_m >= cfg["min_mp"])
            if not np.any(ok):
                continue
            ok_idxs, ok_sc, ok_mp = pidxs[ok], sc_m[ok], mp_m[ok]
            ord_i = np.lexsort((-ok_mp, -ok_sc))
            seen_ik, cand_best = set(), {}
            for oi in ord_i:
                gi = int(ok_idxs[oi])
                ik = str(p_ik14[gi])
                if ik in seen_ik:
                    continue
                seen_ik.add(ik)
                psc = float(scores[gi])
                for ck in edge_lookup.get((mid, ik, int(p_tfk[gi]), int(p_didx[gi])), ()):
                    if ck not in cand_best or psc > cand_best[ck]:
                        cand_best[ck] = psc
                if len(seen_ik) >= cfg["max_parents"]:
                    break
            if not cand_best:
                continue
            in_A, in_B = mid in sA, mid in sB
            pre64 = sorted(cand_best.items(), key=lambda x: (-x[1], x[0]))[:64]
            c_rows = []
            for ck, psc in pre64:
                info = cand_lookup.get((mid, ck))
                if info is None:
                    continue
                ds, smi, fk, fl, kA, kB, is_ans, in_sc = info
                uA, uB = in_A and kA, in_B and kB
                if uA or uB:
                    c_rows.append((fl, psc, ck, ds, smi, fk, in_sc))
            if not c_rows:
                continue
            c_rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
            for _, _, ck, ds, smi, fk, in_sc in c_rows[: cfg["top_k"]]:
                n_tot += 1
                if not in_sc:
                    n_unc += 1
                    union_by_ds[ds][(mid, ck)] = {
                        "molecule_id": mid,
                        "key": ck,
                        "smiles": smi,
                        "formula_key": fk,
                    }
        per_cfg_counts[cfg["name"]] = {"total_pairs_AB": n_tot, "uncached_pairs_AB": n_unc}

    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    plans: dict[str, Any] = {}
    tot_union_uncached = 0
    for ds in S1.ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        rows = sorted(union_by_ds[ds].values(), key=lambda r: (r["molecule_id"], r["key"]))
        tot_union_uncached += len(rows)
        ds_dir = PLAN_DIR / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        cand_p = ds_dir / "candidates.parquet"
        df_ds = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "key", "smiles", "formula_key"])
        pq.write_table(pa.Table.from_pandas(df_ds, preserve_index=False), cand_p, compression="zstd")
        plan = CBS.build_plan(cand_p, ds_dir, dataset=ds, profile="wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal")
        plans[ds] = {
            "n_uncached_pairs": len(rows),
            "candidates_parquet": str(cand_p),
            "candidates_sha256": _sha256(cand_p),
            "colab_plan": plan,
        }

    # Build ONE combined all_dev04 batch (`candidates.parquet` + `spectra.parquet`) so 2.54 GB checkpoints upload ONCE!
    all_dir = PLAN_DIR / "all_dev04"
    all_dir.mkdir(parents=True, exist_ok=True)
    all_cand_rows: list[dict[str, Any]] = []
    all_spec_tables: list[pa.Table] = []
    seen_mol_ds: dict[str, str] = {}
    for ds in S1.ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        ds_rows = sorted(union_by_ds[ds].values(), key=lambda r: (r["molecule_id"], r["key"]))
        ds_mids = {r["molecule_id"] for r in ds_rows}
        for m in ds_mids:
            if m in seen_mol_ds:
                raise RuntimeError(f"molecule_id collision across datasets: {m} in {seen_mol_ds[m]} and {ds}")
            seen_mol_ds[m] = ds
        all_cand_rows.extend(ds_rows)
        sp_path = S1.INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sdf = pq.read_table(sp_path).to_pandas()
        sdf = sdf[sdf["molecule_id"].astype(str).isin(ds_mids)].copy()
        all_spec_tables.append(pa.Table.from_pandas(sdf, preserve_index=False))

    cand_all_p = all_dir / "candidates.parquet"
    spec_all_p = all_dir / "spectra.parquet"
    df_all_cands = pd.DataFrame(sorted(all_cand_rows, key=lambda r: (r["molecule_id"], r["key"])))
    pq.write_table(pa.Table.from_pandas(df_all_cands, preserve_index=False), cand_all_p, compression="zstd")
    spec_all_tbl = pa.concat_tables(all_spec_tables, promote_options="default")
    pq.write_table(spec_all_tbl, spec_all_p, compression="zstd")
    all_plan = CBS.build_plan(
        cand_all_p,
        all_dir,
        spectra_path=spec_all_p,
        profile="wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal",
    )
    all_dev04_bundle = {
        "n_uncached_pairs": int(len(df_all_cands)),
        "n_unique_molecules": int(len(seen_mol_ds)),
        "n_molecule_id_collisions": 0,
        "n_spectra_rows": int(spec_all_tbl.num_rows),
        "candidates_parquet": str(cand_all_p),
        "candidates_sha256": _sha256(cand_all_p),
        "candidates_bytes": int(cand_all_p.stat().st_size),
        "spectra_parquet": str(spec_all_p),
        "spectra_sha256": _sha256(spec_all_p),
        "spectra_bytes": int(spec_all_p.stat().st_size),
        "colab_plan": all_plan,
    }

    # Estimate Colab CU: ~0.12 CU per 10,000 pairs on L4/T4 (conservative upper bound ~0.18 CU / 10k)
    est_cu_t4 = round((tot_union_uncached / 10000.0) * 0.12, 3)
    est_cu_upper = round((tot_union_uncached / 10000.0) * 0.18, 3)
    summary = {
        "title": "W13 Track 2 #59 Parent Retrieval Upgrade — Step 1 Stage-2 Colab Scoring Plan",
        "status": "PRE_GPU_REVIEW_NEEDED",
        "casmi_files_read": 0,
        "compute_cu_spent": 0.0,
        "pareto_configs": list(PARETO_CONFIGS),
        "per_config_counts": per_cfg_counts,
        "total_union_uncached_pairs": tot_union_uncached,
        "est_colab_cu_nominal": est_cu_t4,
        "est_colab_cu_upper": est_cu_upper,
        "budget_cap_cu": 2.0,
        "within_budget": est_cu_upper <= 2.0,
        "elapsed_sec": round(time.time() - t0, 2),
        "all_dev04_combined": all_dev04_bundle,
        "plans": plans,
    }
    out_json = RES_DIR / "stage2_colab_plans.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {tot_union_uncached:,} union uncached pairs across 4 dev04 datasets (~{est_cu_t4:.2f}–{est_cu_upper:.2f} CU <= 2.0 CU) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
