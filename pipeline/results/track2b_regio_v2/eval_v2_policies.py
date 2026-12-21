"""Sweep Track 2B v2 zero-prior gated policies on dev04 live scores and emit standard ranked_dirs for official judge.py.

STRICT CASMI LOCK: dev folds 0-4 only (`DEV_DATASETS`, `fold != "external_check"`).
Uses `pipeline.isomer_rank.regio_stage.merge_molecule_candidates` directly so sweep and emitted
`ranked.parquet` files execute the exact production v2 merge code.
"""
from __future__ import annotations

import argparse
import json
import math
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

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import fusion, regio_stage as RS
from pipeline.paths import OUT
from pipeline.results.track2b_regio_v2.run_dev04_lao import build_known_state


def _build_known_rows_by_ds_mode(
    state: dict[str, dict[str, Any]],
    mode: str,
    keep_known: int = 30,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Build Top-`keep_known` known candidate row dicts per `(ds, mid)` in exact `wave_d_s4` rank order."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for ds, pk in state.items():
        ord_m = pk["orders"][mode]
        perm, prom, starts, ends, lib = ord_m["perm"], ord_m["prom"], ord_m["starts"], ord_m["ends"], ord_m["lib"]
        w = pk["weights"]
        ds_map: dict[str, list[dict[str, Any]]] = {}
        for mi, mid in enumerate(pk["mols"]):
            a, b = int(starts[mi]), int(ends[mi])
            rows_m: list[dict[str, Any]] = []
            for r in perm[a : min(b, a + keep_known)].tolist():
                rows_m.append({
                    "key": str(pk["keys"][r]),
                    "smiles": str(pk["smiles"][r]),
                    "formula_key": int(pk["fk"][r]),
                    "formula_rank": int(pk["frank"][r]),
                    "score": float(pk["tot_base"][r]),
                    "prior": float(pk["prior"][r]),
                    "formula": float(w["a"] * pk["fllr"][r]),
                    "spectral": float(w["b"] * pk["rk"][r]) if math.isfinite(float(pk["rk"][r])) else None,
                    "fragment": float(w["f"] * pk["frag_v2"][r] + w["l"] * pk["loss_v2"][r]),
                    "analogue": float(w["an"] * pk["ana"][r]),
                    "library_cosine": float(lib[r]),
                    "library_spectra": 1 if math.isfinite(float(lib[r])) else 0,
                    "promoted": bool(prom[r]),
                    "source": fusion.SOURCE,
                    "simulated": float(w["c"] * pk["gl"][r]) if math.isfinite(float(pk["gl"][r])) else float("nan"),
                    "sp_plus_f": float(pk["sp_plus_f"][r]),
                })
            ds_map[mid] = rows_m
        out[ds] = ds_map
    return out


def _group_novel_rows(scored_df: pd.DataFrame) -> dict[tuple[str, str, str, str], list[dict[str, Any]]]:
    """Group live-scored novel candidate dicts by `(cond, mode, ds, mid)`."""
    out: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in scored_df.itertuples(index=False):
        key_t = (str(r.cond), str(r.mode), str(r.dataset), str(r.molecule_id))
        out.setdefault(key_t, []).append({
            "key": str(r.key),
            "smiles": str(r.smiles),
            "formula_key": int(r.formula_key),
            "formula_rank": int(r.formula_rank),
            "formula": float(r.formula),
            "spectral": float(r.rk_z) if math.isfinite(float(r.rk_z)) else None,
            "fragment": float(r.frag_v2),
            "analogue": float(r.ana),
            "library_cosine": float("nan"),
            "library_spectra": 0,
            "promoted": False,
            "source": RS.REGIO_SOURCE,
            "simulated": float(r.g2_hybrid) if math.isfinite(float(r.g2_hybrid)) else float("nan"),
            "sp_plus_f": float(r.sp_plus_f),
            "n_routes": int(r.n_routes),
            "s1_rank": int(r.s1_rank),
        })
    return out


def _eval_one_policy(
    molecules: pd.DataFrame,
    truth: dict[str, set[str]],
    known_A: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
    known_B: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
    novel_map: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    *,
    policy: dict[str, Any],
    base_pm_by_mode: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    dev_mols = molecules[molecules["fold"].astype(str) != "external_check"].reset_index(drop=True)
    mids_all = dev_mols["molecule_id"].astype(str).tolist()
    ds_of_mid = dict(zip(dev_mols["molecule_id"].astype(str), dev_mols["dataset"].astype(str)))

    out_modes: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        pl_vA, rr_vA, ng_vA = [], [], []
        pl_vB, rr_vB = [], []
        for mid in mids_all:
            ds = ds_of_mid[mid]
            ans_k = truth.get(mid, set())
            kA = known_A[mode][ds].get(mid, [])
            nA = novel_map.get(("A", mode, ds, mid), [])
            mA = RS.merge_molecule_candidates(kA, nA, keep=25, **policy)
            p_a = float("nan")
            n_g = 0
            for rk_i, row in enumerate(mA, start=1):
                if row["source"] != fusion.SOURCE:
                    n_g += 1
                if math.isnan(p_a) and row["key"] in ans_k:
                    p_a = float(rk_i)
            pl_vA.append(p_a)
            rr_vA.append(0.0 if math.isnan(p_a) else 1.0 / p_a)
            ng_vA.append(n_g)

            kB = known_B[mode][ds].get(mid, [])
            nB = novel_map.get(("B", mode, ds, mid), [])
            mB = RS.merge_molecule_candidates(kB, nB, keep=25, **policy)
            p_b = float("nan")
            for rk_i, row in enumerate(mB, start=1):
                if row["key"] in ans_k:
                    p_b = float(rk_i)
                    break
            pl_vB.append(p_b)
            rr_vB.append(0.0 if math.isnan(p_b) else 1.0 / p_b)

        vA_df = pd.DataFrame({"molecule_id": mids_all, f"place_{mode}": pl_vA, f"rr_{mode}": rr_vA, "n_gen_in_top25": ng_vA})
        vB_df = pd.DataFrame({"molecule_id": mids_all, f"place_{mode}": pl_vB, f"rr_{mode}": rr_vB})
        res = judge.evaluate_lao(dev_mols, base_pm_by_mode[mode], vA_df, vB_df, tier="dev04", mode=mode, n_boot=0)
        out_modes[mode] = res
    return out_modes


def _write_ranked_dir(
    root_dir: Path,
    known_by_ds: dict[str, dict[str, list[dict[str, Any]]]],
    novel_map: dict[tuple[str, str, str, str], list[dict[str, Any]]] | None,
    *,
    cond: str,
    mode: str,
    policy: dict[str, Any] | None,
) -> None:
    for ds, ds_map in known_by_ds.items():
        ds_dir = root_dir / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        out_mids, out_ranks, out_keys, out_smis = [], [], [], []
        out_fks, out_franks, out_scores, out_priors = [], [], [], []
        out_formula, out_spectral, out_fragment, out_analogue = [], [], [], []
        out_lib_cos, out_lib_spec, out_prom, out_source, out_sim = [], [], [], [], []
        mt_rows = []
        for mid in sorted(ds_map.keys()):
            k_rows = ds_map[mid]
            if policy is not None and novel_map is not None:
                n_rows = novel_map.get((cond, mode, ds, mid), [])
                merged = RS.merge_molecule_candidates(k_rows, n_rows, keep=25, **policy)
            else:
                merged = list(k_rows[:25])
            n_w = len(merged)
            n_prom = sum(1 for r in merged if r["promoted"])
            mt_rows.append({
                "molecule_id": mid,
                "isomer_status": "ok" if n_w > 0 else "empty",
                "status": "ranked" if n_w > 0 else "fallback",
                "n_spectra": 1,
                "n_candidates": n_w,
                "n_with_reference": sum(1 for r in merged if math.isfinite(r["library_cosine"])),
                "n_promoted": n_prom,
                "n_guesses": min(n_w, 25) if n_w > 0 else 1,
            })
            for rk_i, row in enumerate(merged, start=1):
                out_mids.append(mid)
                out_ranks.append(rk_i)
                out_keys.append(row["key"])
                out_smis.append(row["smiles"])
                out_fks.append(int(row["formula_key"]))
                out_franks.append(int(row["formula_rank"]))
                out_scores.append(float(row["score"]))
                out_priors.append(float(row["prior"]))
                out_formula.append(float(row["formula"]))
                out_spectral.append(row["spectral"])
                out_fragment.append(row["fragment"])
                out_analogue.append(row["analogue"])
                out_lib_cos.append(float(row["library_cosine"]))
                out_lib_spec.append(int(row["library_spectra"]))
                out_prom.append(bool(row["promoted"]))
                out_source.append(str(row["source"]))
                out_sim.append(float(row["simulated"]))

        ranked = pa.table(
            {
                "molecule_id": pa.array(out_mids, pa.string()),
                "rank": pa.array(np.array(out_ranks, dtype=np.int32)),
                "key": pa.array(out_keys, pa.string()),
                "smiles": pa.array(out_smis, pa.string()),
                "formula_key": pa.array(np.array(out_fks, dtype=np.uint64), pa.uint64()),
                "formula_rank": pa.array(np.array(out_franks, dtype=np.int32)),
                "score": pa.array(np.array(out_scores, dtype=np.float64)),
                "prior": pa.array(np.array(out_priors, dtype=np.float64)),
                "formula": pa.array(np.array(out_formula, dtype=np.float64)),
                "spectral": pa.array(out_spectral, pa.float64(), from_pandas=True),
                "fragment": pa.array(out_fragment, pa.float64(), from_pandas=True),
                "analogue": pa.array(out_analogue, pa.float64(), from_pandas=True),
                "library_cosine": pa.array(np.array(out_lib_cos, dtype=np.float64), pa.float64(), from_pandas=True),
                "library_spectra": pa.array(np.array(out_lib_spec, dtype=np.int32)),
                "promoted": pa.array(out_prom, pa.bool_()),
                "source": pa.array(out_source, pa.string()),
                "simulated": pa.array(np.array(out_sim, dtype=np.float64), pa.float64(), from_pandas=True),
            },
            schema=fusion.RANKED_SCHEMA,
        )
        pq.write_table(ranked, ds_dir / "ranked.parquet", compression="zstd")
        mt = pa.Table.from_pylist(mt_rows, schema=fusion.MOLECULE_SCHEMA)
        pq.write_table(mt, ds_dir / "molecules.parquet", compression="zstd")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sweep Track 2B v2 policies and write standard ranked_dirs for judge.py.")
    ap.add_argument("--scores", type=Path, default=OUT / "track2b_regio_v2" / "stage2_live_scores.parquet")
    ap.add_argument("--out-sweep", type=Path, default=ROOT / "pipeline" / "results" / "track2b_regio_v2" / "policy_sweep.json")
    ap.add_argument("--ranked-root", type=Path, default=OUT / "track2b_regio_v2" / "ranked_dirs")
    ap.add_argument("--emit-policy-json", type=str, default=None, help="Optional JSON policy override instead of auto-selecting best")
    args = ap.parse_args()

    t0 = time.time()
    cdir = DC.resolve_cube_dir(None)
    _, molecules, base, channels = DC.load_cube(cdir, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill"])
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())
    truth = judge._load_truth_keys(DC.DEV_DATASETS, base=base)

    state_A = build_known_state(molecules, base, channels, cond="A")
    state_B = build_known_state(molecules, base, channels, cond="B")
    known_A = {m: _build_known_rows_by_ds_mode(state_A, m) for m in ("noref", "twins")}
    known_B = {m: _build_known_rows_by_ds_mode(state_B, m) for m in ("noref", "twins")}

    scored_df = pd.read_parquet(args.scores)
    novel_map = _group_novel_rows(scored_df)

    # Precompute baseline Condition A per-molecule tables
    dev_mols = molecules[molecules["fold"].astype(str) != "external_check"].reset_index(drop=True)
    mids_all = dev_mols["molecule_id"].astype(str).tolist()
    ds_of_mid = dict(zip(dev_mols["molecule_id"].astype(str), dev_mols["dataset"].astype(str)))
    base_pm_by_mode: dict[str, pd.DataFrame] = {}
    for mode in ("noref", "twins"):
        pl_b, rr_b = [], []
        for mid in mids_all:
            ans_k = truth.get(mid, set())
            kA = known_A[mode][ds_of_mid[mid]].get(mid, [])[:25]
            p = float("nan")
            for rk_i, row in enumerate(kA, start=1):
                if row["key"] in ans_k:
                    p = float(rk_i)
                    break
            pl_b.append(p)
            rr_b.append(0.0 if math.isnan(p) else 1.0 / p)
        base_pm_by_mode[mode] = pd.DataFrame({"molecule_id": mids_all, f"place_{mode}": pl_b, f"rr_{mode}": rr_b})

    # Sweep Track 2B v2 policies
    sweep_rows: list[dict[str, Any]] = []
    for kmax in (1, 2):
        for insert_mode in ("spectral_insert", "after_protected"):
            for gate_anchor in ("rank1", "rank2", "max_top2", "max_top5"):
                for route_weight in (0.0, 0.5, 1.0):
                    for gate_margin in (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
                        pol = {
                            "kmax": kmax,
                            "protect_top_m": 2,
                            "gate_anchor": gate_anchor,
                            "gate_margin": gate_margin,
                            "insert_mode": insert_mode,
                            "route_weight": route_weight,
                        }
                        res = _eval_one_policy(molecules, truth, known_A, known_B, novel_map, policy=pol, base_pm_by_mode=base_pm_by_mode)
                        nr = res["noref"]
                        tw = res["twins"]
                        nr_s = nr["slices"]
                        tw_s = tw["slices"]
                        cond_a_safe = (
                            nr_s["np_0_4"]["H_mrr25"] >= -0.0005
                            and nr_s["enveda_0_4"]["H_mrr25"] >= -0.005
                            and nr_s["dev_pubchem_only"]["H_mrr25"] >= -0.005
                            and tw_s["np_0_4"]["H_mrr25"] >= -0.003
                            and nr_s["dev_0_4"]["H_top1"] == 0.0
                            and tw_s["dev_0_4"]["H_top1"] == 0.0
                        )
                        passes_all = (nr["verdict"] == "KEEP") and (tw["verdict"] == "KEEP") and cond_a_safe
                        sweep_rows.append({
                            "policy": pol,
                            "passes_all": passes_all,
                            "cond_a_safe": cond_a_safe,
                            "nr_verdict": nr["verdict"],
                            "tw_verdict": tw["verdict"],
                            "nr_ann_net25": nr_s["np_annotated"]["net_p25"],
                            "nr_ann_net35": nr_s["np_annotated"]["net_p35"],
                            "nr_ann_G": nr_s["np_annotated"]["G_mrr25"],
                            "nr_ann_H": nr_s["np_annotated"]["H_mrr25"],
                            "nr_np04_H": nr_s["np_0_4"]["H_mrr25"],
                            "nr_env_net25": nr_s["enveda_0_4"]["net_p25"],
                            "nr_env_H": nr_s["enveda_0_4"]["H_mrr25"],
                            "nr_pub_net25": nr_s["dev_pubchem_only"]["net_p25"],
                            "nr_pub_H": nr_s["dev_pubchem_only"]["H_mrr25"],
                            "nr_pub_G": nr_s["dev_pubchem_only"]["G_mrr25"],
                            "nr_mean_gen": nr_s["dev_0_4"]["mean_gen_in_top25"],
                            "tw_ann_net25": tw_s["np_annotated"]["net_p25"],
                            "tw_np04_H": tw_s["np_0_4"]["H_mrr25"],
                            "tw_pub_net25": tw_s["dev_pubchem_only"]["net_p25"],
                        })

    sweep_rows.sort(key=lambda r: (not r["passes_all"], -(r["nr_ann_net25"] + 0.5 * r["nr_pub_net25"])))
    args.out_sweep.parent.mkdir(parents=True, exist_ok=True)
    args.out_sweep.write_text(json.dumps({"n_policies": len(sweep_rows), "top20": sweep_rows[:20], "all": sweep_rows}, indent=2) + "\n")

    print(f"Swept {len(sweep_rows)} policies in {time.time() - t0:.1f}s. Top 12:")
    for r in sweep_rows[:12]:
        p = r["policy"]
        print(
            f"  pass={str(r['passes_all']):<5s} k={p['kmax']} {p['insert_mode']:<15s} {p['gate_anchor']:<8s} m={p['gate_margin']:+5.2f} rt={p['route_weight']:.1f} | "
            f"AnnNet25={r['nr_ann_net25']:+.4f} (G={r['nr_ann_G']:.4f} H={r['nr_ann_H']:+.4f}) "
            f"PubNet25={r['nr_pub_net25']:+.4f} (H={r['nr_pub_H']:+.4f}) EnvNet25={r['nr_env_net25']:+.4f} gen={r['nr_mean_gen']:.2f} "
            f"twH={r['tw_np04_H']:+.4f}"
        )

    if args.emit_policy_json:
        chosen = json.loads(args.emit_policy_json)
    else:
        chosen = sweep_rows[0]["policy"]

    print(f"\nWriting standard ranked_dirs for chosen policy: {json.dumps(chosen)}")
    for mode in ("noref", "twins"):
        _write_ranked_dir(args.ranked_root / "base_A" / mode, known_A[mode], None, cond="A", mode=mode, policy=None)
        _write_ranked_dir(args.ranked_root / "var_A" / mode, known_A[mode], novel_map, cond="A", mode=mode, policy=chosen)
        _write_ranked_dir(args.ranked_root / "var_B" / mode, known_B[mode], novel_map, cond="B", mode=mode, policy=chosen)
    (args.ranked_root / "chosen_policy.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print(f"Done writing ranked_dirs under {args.ranked_root}!")


if __name__ == "__main__":
    main()
