"""Strict leak, exact-formula, novelty, blind-control, and cluster-bootstrap CI forensics
for the Colab L4 `w16-w1a-glacier-search` run (0.0 CU CPU ONLY, 0 CASMI/sealed_1_3 reads).

Usage:
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/forensics_w1a.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402


def cluster_bootstrap_ci(
    values: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    uc, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(inv, weights=vals, minlength=len(uc))
    cnts = np.bincount(inv, minlength=len(uc))
    est = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        s = rng.integers(0, len(uc), size=len(uc))
        est[i] = sums[s].sum() / max(1, cnts[s].sum())
    return round(float(np.percentile(est, 2.5)), 4), round(float(np.percentile(est, 97.5)), 4)


def _fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test p-value for 2x2 table [[a, b], [c, d]] using math.comb."""
    n = a + b + c + d
    r1 = a + b
    c1 = a + c

    def _p(x: int) -> float:
        return (math.comb(r1, x) * math.comb(n - r1, c1 - x)) / math.comb(n, c1)

    p_obs = _p(a)
    lo = max(0, r1 + c1 - n)
    hi = min(r1, c1)
    return float(sum(_p(x) for x in range(lo, hi + 1) if _p(x) <= p_obs + 1e-12))


def run_forensics(
    scored_path: Path,
    truth_path: Path,
    pack_dir: Path,
    blind_map_path: Path,
    out_json: Path,
    *,
    n_boot: int = 2000,
) -> dict[str, Any]:
    t0 = time.time()
    C.log(f"Loading scored table: {scored_path}")
    df = pd.read_parquet(scored_path)
    truth_df = pd.read_parquet(truth_path)
    excl_df = pd.read_parquet(pack_dir / "excluded_keys.parquet")
    seeds_df = pd.read_parquet(pack_dir / "seeds_round0.parquet")
    bmap = json.loads(blind_map_path.read_text())
    prot_keys = C.load_protected_keys()

    n_rows = int(len(df))
    C.log(f"Checking {n_rows:,} total scored rows (real + blind) for leaks & formula integrity...")

    # 1. Leak & validity checks across ALL 87,510 rows
    excl_pairs = set(zip(excl_df["query_id"].astype(int), excl_df["key"].astype(str)))
    n_excl_violations = sum(
        1 for q, k in zip(df["query_id"].astype(int), df["key"].astype(str)) if (q, k) in excl_pairs
    )
    n_prot_violations = int(df["key"].astype(str).isin(prot_keys).sum())
    n_stereo_violations = int(
        sum(any(tok in s for tok in C.STEREO_TOKENS) for s in df["smiles"].astype(str))
    )
    n_multicomp_violations = int(df["smiles"].astype(str).str.contains(".", regex=False).sum())
    n_glacier_nan = int((~np.isfinite(df["glacier_v2"])).sum())
    n_tier2_nan = int((~np.isfinite(df["tier2_score"])).sum())

    # Exact formula check across ALL unique (smiles, formula) pairs in all 87,510 rows
    uniq_sf = df[["smiles", "formula"]].drop_duplicates()
    bad_sf: set[tuple[str, str]] = set()
    for s, f in zip(uniq_sf["smiles"].astype(str), uniq_sf["formula"].astype(str)):
        mf = C.mol_formula(s)
        if mf != f:
            bad_sf.add((s, f))
    n_formula_violations = (
        sum(1 for s, f in zip(df["smiles"].astype(str), df["formula"].astype(str)) if (s, f) in bad_sf)
        if bad_sf
        else 0
    )

    # 2. Blind-control forensics (inspect the 2 blind rescues: seed vs search!)
    truth_by_q = {int(r.query_id): r._asdict() for r in truth_df.itertuples(index=False)}
    real_df = df[~df["is_blind_control"].astype(bool)].copy()
    blind_df = df[df["is_blind_control"].astype(bool)].copy()

    blind_rescue_details: list[dict[str, Any]] = []
    paired_20_real_seed = 0
    paired_20_real_search = 0
    paired_20_blind_seed = 0
    paired_20_blind_search = 0

    for bm in bmap:
        bqid = int(bm["blind_query_id"])
        tqid = int(bm["target_query_id"])
        trow = truth_by_q[tqid]
        tkey = str(trow["truth_key"])

        # Blind hits
        bsub = blind_df[blind_df["query_id"] == bqid].copy()
        if len(bsub):
            bsub = bsub.sort_values("tier2_score", ascending=False, kind="mergesort").reset_index(drop=True)
            bhits = bsub[bsub["key"].astype(str) == tkey]
            if len(bhits):
                rf = int(bhits.iloc[0]["round_found"])
                op = str(bhits.iloc[0]["operator"])
                rk = int(bhits.index[0]) + 1
                is_seed = rf == 0
                if is_seed:
                    paired_20_blind_seed += 1
                else:
                    paired_20_blind_search += 1
                blind_rescue_details.append(
                    {
                        "blind_query_id": bqid,
                        "target_query_id": tqid,
                        "donor_query_id": int(bm["donor_query_id"]),
                        "dataset": str(trow["dataset"]),
                        "molecule_id": str(trow["molecule_id"]),
                        "stratum": str(trow["stratum"]),
                        "round_found": rf,
                        "operator": op,
                        "is_round0_seed": is_seed,
                        "final_rank": rk,
                        "glacier_v2": round(float(bhits.iloc[0]["glacier_v2"]), 4),
                    }
                )

        # Paired real hits on the same 20 target queries
        rsub = real_df[real_df["query_id"] == tqid]
        rhits = rsub[rsub["key"].astype(str) == tkey]
        if len(rhits):
            if int(rhits["round_found"].min()) == 0:
                paired_20_real_seed += 1
            else:
                paired_20_real_search += 1

    # 3. Verify ALL 23 search-created rescues (Rounds 1-3) are strictly novel
    r0_seed_keys_by_q: dict[int, set[str]] = {}
    r0_seed_smis_by_q: dict[int, set[str]] = {}
    for r in seeds_df.itertuples(index=False):
        q = int(r.query_id)
        r0_seed_keys_by_q.setdefault(q, set()).add(str(r.key))
        r0_seed_smis_by_q.setdefault(q, set()).add(str(r.smiles))

    excl_by_q: dict[int, set[str]] = {}
    for r in excl_df.itertuples(index=False):
        excl_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

    search_rescues: list[dict[str, Any]] = []
    seed_rescues: list[dict[str, Any]] = []
    n_novel_violations = 0

    for qid, trow in sorted(truth_by_q.items()):
        tkey = str(trow["truth_key"])
        qsub = real_df[real_df["query_id"] == qid].copy()
        hits = qsub[qsub["key"].astype(str) == tkey]
        if len(hits) == 0:
            continue
        hits = hits.sort_values("round_found", kind="mergesort")
        h0 = hits.iloc[0]
        rf = int(h0["round_found"])
        op = str(h0["operator"])
        smi = str(h0["smiles"])
        if rf == 0:
            seed_rescues.append({"query_id": qid, "operator": op})
        else:
            in_r0_keys = tkey in r0_seed_keys_by_q.get(qid, set())
            in_r0_smis = smi in r0_seed_smis_by_q.get(qid, set())
            in_excl = tkey in excl_by_q.get(qid, set())
            in_prot = tkey in prot_keys
            is_strictly_novel = not (in_r0_keys or in_r0_smis or in_excl or in_prot)
            if not is_strictly_novel:
                n_novel_violations += 1
            search_rescues.append(
                {
                    "query_id": qid,
                    "dataset": str(trow["dataset"]),
                    "molecule_id": str(trow["molecule_id"]),
                    "stratum": str(trow["stratum"]),
                    "is_formula_wall_4_10": bool(trow.get("is_formula_wall_4_10", False)),
                    "round_found": rf,
                    "operator": op,
                    "parent_key": str(h0["parent_key"]),
                    "in_r0_seed_keys": in_r0_keys,
                    "in_r0_seed_smiles": in_r0_smis,
                    "in_excluded_u_base_or_unmasked_index": in_excl,
                    "in_protected_keys": in_prot,
                    "strictly_novel": is_strictly_novel,
                }
            )

    # Fisher exact test: real search Round 1-3 rescue rate (23/124) vs blind search Round 1-3 rescue rate
    n_real_q = len(truth_by_q)
    n_blind_q = len(bmap)
    n_real_search = len(search_rescues)
    p_search_vs_blind = _fisher_exact_two_sided(
        n_real_search, n_real_q - n_real_search, paired_20_blind_search, n_blind_q - paired_20_blind_search
    )

    # 4. 95% cluster-bootstrap CIs across rounds & strata (including paired R2 - R0 lift)
    qids = sorted(truth_by_q.keys())
    clusters_all = np.array([str(truth_by_q[q]["cluster_id"]) for q in qids])
    strata_all = np.array([str(truth_by_q[q]["stratum"]) for q in qids])
    fw_all = np.array([bool(truth_by_q[q].get("is_formula_wall_4_10", False)) for q in qids])

    per_q_round: dict[int, dict[str, np.ndarray]] = {}
    for r in range(4):
        h1, h5, h25, hall = [], [], [], []
        for qid in qids:
            tkey = str(truth_by_q[qid]["truth_key"])
            cum = real_df[(real_df["query_id"] == qid) & (real_df["round_found"] <= r)].copy()
            cum = cum.drop_duplicates("key", keep="first").sort_values(
                "tier2_score", ascending=False, kind="mergesort"
            ).reset_index(drop=True)
            hits = cum[cum["key"].astype(str) == tkey]
            rk = int(hits.index[0]) + 1 if len(hits) else 0
            h1.append(1.0 if rk == 1 else 0.0)
            h5.append(1.0 if 1 <= rk <= 5 else 0.0)
            h25.append(1.0 if 1 <= rk <= 25 else 0.0)
            hall.append(1.0 if rk >= 1 else 0.0)
        per_q_round[r] = {
            "hit@1": np.array(h1),
            "hit@5": np.array(h5),
            "hit@25": np.array(h25),
            "hit@all": np.array(hall),
        }

    masks = {
        "all": np.ones(len(qids), dtype=bool),
        "enveda": strata_all == "enveda",
        "boardsim_t_lt_0.60": strata_all == "boardsim_t_lt_0.60",
        "boardsim_t_ge_0.60": strata_all == "boardsim_t_ge_0.60",
        "formula_wall_4_10": fw_all,
    }

    bootstrap_cis: dict[str, Any] = {}
    for name, mask in masks.items():
        cl = clusters_all[mask]
        st_ci: dict[str, Any] = {"n": int(mask.sum()), "n_clusters": int(len(np.unique(cl)))}
        for r in range(4):
            st_ci[f"round_{r}"] = {}
            for m_name in ("hit@1", "hit@5", "hit@25", "hit@all"):
                v = per_q_round[r][m_name][mask]
                lo, hi = cluster_bootstrap_ci(v, cl, n_boot=n_boot, seed=0)
                st_ci[f"round_{r}"][m_name] = {
                    "count": int(v.sum()),
                    "rate": round(float(v.mean()), 4),
                    "ci95": [lo, hi],
                }
        # Paired Round 2 minus Round 0 net-new search lift
        diff_all = per_q_round[2]["hit@all"][mask] - per_q_round[0]["hit@all"][mask]
        lo_d, hi_d = cluster_bootstrap_ci(diff_all, cl, n_boot=n_boot, seed=0)
        st_ci["paired_r2_minus_r0_hit_all"] = {
            "net_new_count": int(diff_all.sum()),
            "delta_rate": round(float(diff_all.mean()), 4),
            "ci95": [lo_d, hi_d],
        }
        diff_25_r1 = per_q_round[1]["hit@25"][mask] - per_q_round[0]["hit@25"][mask]
        lo_25, hi_25 = cluster_bootstrap_ci(diff_25_r1, cl, n_boot=n_boot, seed=0)
        st_ci["paired_r1_minus_r0_hit25"] = {
            "net_new_count": int(diff_25_r1.sum()),
            "delta_rate": round(float(diff_25_r1.mean()), 4),
            "ci95": [lo_25, hi_25],
        }
        bootstrap_cis[name] = st_ci

    out = {
        "schema": "w16_w1a_glacier_search_forensics/v1",
        "cu_spent": 0.0,
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "global_integrity_all_rows": {
            "total_rows_checked": n_rows,
            "excluded_key_violations": int(n_excl_violations),
            "protected_key_violations": int(n_prot_violations),
            "exact_formula_violations": int(n_formula_violations),
            "stereo_token_violations": int(n_stereo_violations),
            "multicomponent_violations": int(n_multicomp_violations),
            "glacier_v2_nan_rows": int(n_glacier_nan),
            "tier2_score_nan_rows": int(n_tier2_nan),
            "all_checks_passed": bool(
                n_excl_violations == 0
                and n_prot_violations == 0
                and n_formula_violations == 0
                and n_stereo_violations == 0
                and n_multicomp_violations == 0
                and n_glacier_nan == 0
                and n_tier2_nan == 0
            ),
        },
        "blind_control_forensics": {
            "n_blind_queries": n_blind_q,
            "blind_total_rescues": len(blind_rescue_details),
            "blind_round0_seed_rescues": paired_20_blind_seed,
            "blind_round1_3_search_rescues": paired_20_blind_search,
            "blind_round1_3_search_rate": round(paired_20_blind_search / max(1, n_blind_q), 4),
            "real_round1_3_search_rescues": n_real_search,
            "real_round1_3_search_rate": round(n_real_search / max(1, n_real_q), 4),
            "fisher_exact_p_real_vs_blind_search": round(p_search_vs_blind, 6),
            "paired_same_20_queries": {
                "real_round0_seed_rescues": paired_20_real_seed,
                "real_round1_3_search_rescues": paired_20_real_search,
                "blind_round0_seed_rescues": paired_20_blind_seed,
                "blind_round1_3_search_rescues": paired_20_blind_search,
            },
            "blind_rescue_details": blind_rescue_details,
        },
        "search_rescue_novelty_audit": {
            "n_round0_seed_rescues": len(seed_rescues),
            "n_search_created_rescues": len(search_rescues),
            "n_strictly_novel": int(sum(1 for r in search_rescues if r["strictly_novel"])),
            "n_novelty_violations": int(n_novel_violations),
            "all_23_strictly_novel": bool(len(search_rescues) == 23 and n_novel_violations == 0),
            "details": search_rescues,
        },
        "cluster_bootstrap_cis": bootstrap_cis,
        "seconds": round(time.time() - t0, 2),
    }
    C.dump_json(out_json, out)
    C.log(f"Forensics written to {out_json} in {out['seconds']}s")
    C.log(f"  Global integrity: {out['global_integrity_all_rows']}")
    C.log(f"  Blind control: { {k: v for k, v in out['blind_control_forensics'].items() if k != 'blind_rescue_details'} }")
    C.log(f"  Blind rescue details: {blind_rescue_details}")
    C.log(
        f"  Novelty audit: {out['search_rescue_novelty_audit']['n_strictly_novel']}/"
        f"{out['search_rescue_novelty_audit']['n_search_created_rescues']} strictly novel "
        f"(violations={n_novel_violations})"
    )
    C.log(
        f"  Paired R2-R0 Hit@all lift: +{bootstrap_cis['all']['paired_r2_minus_r0_hit_all']['net_new_count']}/124 "
        f"= +{bootstrap_cis['all']['paired_r2_minus_r0_hit_all']['delta_rate']:.4f} "
        f"95% CI {bootstrap_cis['all']['paired_r2_minus_r0_hit_all']['ci95']}"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--scored",
        type=Path,
        default=C.WORK / "colab_w16-w1a-glacier-search" / "out" / "all_scored.parquet",
    )
    ap.add_argument("--truth", type=Path, default=C.WORK / "cohort_124_truth.parquet")
    ap.add_argument("--pack", type=Path, default=C.WORK / "w1a_gpu_pack")
    ap.add_argument("--blind-map", type=Path, default=C.WORK / "blind_control_map.json")
    ap.add_argument("--out-json", type=Path, default=C.RESULTS / "w1a_l4_forensics.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    out = run_forensics(a.scored, a.truth, a.pack, a.blind_map, a.out_json, n_boot=a.n_boot)
    if not out["global_integrity_all_rows"]["all_checks_passed"]:
        raise SystemExit("Global integrity check FAILED!")
    if not out["search_rescue_novelty_audit"]["all_23_strictly_novel"]:
        raise SystemExit("Search rescue novelty audit FAILED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
