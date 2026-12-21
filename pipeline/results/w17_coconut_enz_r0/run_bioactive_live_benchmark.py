"""Live module benchmark comparing COCONUT-420k vs Bioactive-898k in `live_coconut_enz.py`.

Runs strictly on CPU (`0.0 CU`), ZERO CASMI / sealed / held-out reads:
  1. All 24 Enveda `B_tier3b` hard misses from `cohort_124_truth.parquet` (plus the 16-unsolved subset
     not hit by W950r R0-1 or E2 Stage-1), comparing:
       - `COCONUT-420k` (`100 Sim-ModCos U 300 ens4, max_products=800`)
       - `Bioactive-898k` (`100 Sim-ModCos U 500 ens4, max_products=1000`)
  2. Deterministic 60-query `boardsim_ac` `B_tier3b` miss slice (`20` Enveda + `40` GNPS from
     `cohort_124_truth.parquet`), measuring hit rate, median/mean/max products generated, and
     median/mean CPU sec/query under strict Class 3B `T < 0.72` parent exclusion.

Usage:
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
        pipeline/results/w17_coconut_enz_r0/run_bioactive_live_benchmark.py --threads 16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from pipeline.c3_placer import live_coconut_enz as LCE  # noqa: E402
from pipeline.c3_placer import live_glacier_search as LGS  # noqa: E402
from pipeline.formula import rules  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

HERE = Path(__file__).resolve().parent
TRUTH_PATH = INPUTS / "w16_w1a_glacier_search/cohort_124_truth.parquet"
W950R_PATH = Path("/home/dean/mass-spec-w16-w1a-v2-search/build/w16_w1a_v2_search/colab_w16-w1a-v2-search-w950r/out/all_scored_v2.parquet")
E2_S1_PATH = Path("/home/dean/mass-spec-w17-e2-big1d-polish/build/w17_e2_big1d_polish/local_s1_canon/out/stage1_denovo.parquet")
PACK_DIR = Path("/home/dean/mass-spec-w16-w1a-v2-search/build/w16_w1a_v2_search/w1a_v2_gpu_pack")

_MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class _MultiDatasetEns4Bundle:
    """Loads the 4 production `ens4` rankers ONCE and caches query embeddings across datasets."""

    def __init__(self, dataset_specs: list[tuple[Path, list[str]]], *, n_threads: int = 8) -> None:
        from pipeline.isomer_rank import contrastive as CON
        from pipeline.isomer_rank.stage import read_spectra
        from pipeline.tier1_fast.scorer import Tier1FastScorer

        ens4_paths = LGS.resolve_ens4_paths({}, base=None)
        rankers = [CON.Ranker(p, device="cpu", threads=n_threads, log=lambda *_: None) for p in ens4_paths]
        self._ens4_q: dict[str, tuple[list[np.ndarray], np.ndarray] | None] = {}

        for sp_path, mids in dataset_specs:
            if not mids:
                continue
            spec = read_spectra(Path(sp_path), list(mids), ranker_columns=True)
            has_peaks = np.diff(spec["off"]) > 0
            smol = np.asarray(spec["mol"], dtype=np.int64)
            w_all = CON.adduct_weights(spec["adduct"], None)
            q_in = CON.query_inputs(spec)
            q_embs = [np.asarray(r.embed_spectra(*q_in), dtype=np.float32) for r in rankers]
            finite_all = np.ones(len(smol), dtype=bool)
            for qe in q_embs:
                if len(qe):
                    finite_all &= np.isfinite(qe).all(axis=1)
            for local_m, mid in enumerate(mids):
                sp_idx = np.flatnonzero(smol == local_m)
                if not len(sp_idx):
                    self._ens4_q[str(mid)] = None
                    continue
                use = CON.used_spectra(has_peaks[sp_idx], finite_all[sp_idx])
                if not np.any(use):
                    self._ens4_q[str(mid)] = None
                    continue
                sp_used = sp_idx[use]
                self._ens4_q[str(mid)] = ([qe[sp_used] for qe in q_embs], w_all[sp_used].astype(np.float32))

        struct_encoders = [r.model.structure_encoder for r in rankers]
        del rankers
        self.tier1 = Tier1FastScorer(
            structure_encoders=struct_encoders,
            device="cpu",
            bit_exact=False,
            cuda_precision="fp32",
            n_threads=n_threads,
        )

    def score_ens4_only(self, mid: str, smiles) -> np.ndarray:
        n = len(smiles)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        q_pair = self._ens4_q.get(str(mid))
        if q_pair is None:
            return np.full(n, np.nan, dtype=np.float64)
        q_vecs, add_w = q_pair
        feat = self.tier1.featurize_smiles(smiles, include_compkey=False, query_fp_logits=None)
        lens, idx, cnt = feat["ens4"]
        return np.asarray(
            self.tier1.score_ens4_from_sparse(lens, idx, cnt, q_vecs, adduct_weights=add_w, pooling="weighted-mean"),
            dtype=np.float64,
        )


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "hits": 0, "hit_rate": 0.0}
    hits = sum(1 for r in rows if r["hit_0hop"])
    times = [r["seconds"] for r in rows]
    prods = [r["n_prods_gen"] for r in rows]
    cands = [r["n_cand_parents"] for r in rows]
    return {
        "n": n,
        "hits": hits,
        "hit_rate": round(hits / n, 4),
        "hit_qids": [r["query_id"] for r in rows if r["hit_0hop"]],
        "median_prods_gen": round(float(np.median(prods)), 1),
        "mean_prods_gen": round(float(np.mean(prods)), 1),
        "max_prods_gen": int(max(prods)),
        "median_cand_parents": round(float(np.median(cands)), 1),
        "mean_cand_parents": round(float(np.mean(cands)), 1),
        "median_seconds_per_query": round(float(np.median(times)), 3),
        "mean_seconds_per_query": round(float(np.mean(times)), 3),
        "max_seconds_per_query": round(float(np.max(times)), 3),
    }


def _eval_config(
    label: str,
    df_queries: pd.DataFrame,
    *,
    store: LCE.CoconutEnzStore,
    ens4_bundle: _MultiDatasetEns4Bundle,
    q_ms2_map: dict[str, list],
    excl_by_q: dict[int, frozenset[str]],
    t_excl_by_q: dict[int, frozenset[str]],
    top_formulas: int,
    top_modcos: int,
    top_ens4: int,
    max_products: int,
    n_threads: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in df_queries.itertuples(index=False):
        qid = int(r.query_id)
        mid = str(r.molecule_id)
        tkey = str(r.truth_key)
        blind_forms = json.loads(str(r.blind_formulas_json))[:top_formulas]
        target_formulas: list[tuple[int, float]] = []
        for fi, fstr in enumerate(blind_forms):
            fc = rules.parse_formula(fstr)
            if fc is not None:
                fk = int(rules.pack_keys(np.asarray([fc], dtype=np.int64))[0])
                target_formulas.append((fk, -0.1 * fi))

        tq0 = time.perf_counter()
        cands, st, _ = LCE.generate_coconut_enz_candidates(
            mid,
            store=store,
            target_formulas=target_formulas,
            query_ms2=q_ms2_map.get(mid, ()),
            scorer_bundle=ens4_bundle,
            known_by_fk={},
            shortlist_keys=frozenset(),
            protected_keys=frozenset(),
            excluded_backfill_keys=excl_by_q.get(qid, frozenset()),
            excluded_parent_keys=t_excl_by_q.get(qid, frozenset({tkey})),
            top_formulas=top_formulas,
            top_modcos=top_modcos,
            top_ens4=top_ens4,
            max_products=max_products,
            n_threads=n_threads,
        )
        dt_q = round(time.perf_counter() - tq0, 3)
        matched = [c for c in cands if c["key"] == tkey]
        is_hit = len(matched) > 0
        hit_parent_is_extra = None
        if is_hit:
            p_ik = matched[0]["best_parent_key"]
            pid = store.ik_to_pid.get(p_ik)
            hit_parent_is_extra = bool(pid is not None and pid >= store.n_coconut_parents)
        rows.append({
            "config": label,
            "query_id": qid,
            "molecule_id": mid,
            "dataset": str(r.dataset),
            "in_enveda_16_unsolved": bool(r.in_enveda_16_unsolved),
            "in_slice60": bool(r.in_slice60),
            "mass": round(float(r.exact_mass), 1),
            "n_cand_parents": st["coconut_parents_cand"],
            "n_sel_parents": st["coconut_parents_selected"],
            "n_prods_raw": st["coconut_prods_raw"],
            "n_prods_gen": st["coconut_prods_gen"],
            "seconds": dt_q,
            "hit_0hop": is_hit,
            "hit_operator": matched[0]["operator"] if matched else None,
            "hit_parent_key": matched[0]["best_parent_key"] if matched else None,
            "hit_parent_is_extra": hit_parent_is_extra,
            "hit_min_parent_rank": matched[0]["min_parent_rank"] if matched else None,
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live COCONUT-420k vs Bioactive-898k module benchmark.")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", type=Path, default=HERE / "bioactive_898k_live_benchmark.json")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    truth = pd.read_parquet(TRUTH_PATH)
    excl_df = pd.read_parquet(PACK_DIR / "excluded_keys.parquet")
    excl_by_q: dict[int, frozenset[str]] = {
        int(q): frozenset(g["key"].astype(str).tolist())
        for q, g in excl_df.groupby("query_id", sort=False)
    }

    # Identify the 16 unsolved Enveda queries (not hit by W950r R0-1 or E2 Stage-1)
    unsolved_env_qids: set[int] = set()
    if W950R_PATH.is_file() and E2_S1_PATH.is_file():
        w950 = pd.read_parquet(W950R_PATH)
        w950 = w950[~w950["is_blind_control"]]
        e2s1 = pd.read_parquet(E2_S1_PATH)
        e2s1 = e2s1[~e2s1["is_blind_control"]]
        tmap = dict(zip(truth["query_id"], truth["truth_key"]))
        w_hits = {int(q) for q, g in w950[w950["round_found"] <= 1].groupby("query_id") if (g["key"] == tmap.get(int(q))).any()}
        e2_hits = {int(q) for q, g in e2s1.groupby("query_id") if (g["key"] == tmap.get(int(q))).any()}
        unsolved_env_qids = {
            int(q) for q in truth.loc[truth["dataset"] == "enveda_natural_products", "query_id"]
            if int(q) not in (w_hits | e2_hits)
        }

    # Build evaluation cohort: ALL 24 Enveda hard misses + deterministic 40 GNPS B_tier3b misses (= 64 queries total;
    # slice60 = deterministic first 20 Enveda + 40 GNPS).
    env_df = truth[truth["dataset"] == "enveda_natural_products"].sort_values("query_id").reset_index(drop=True)
    gnps_all = truth[truth["dataset"] == "gnps_timstof_stress"].sort_values("query_id").reset_index(drop=True)
    gnps_idx = np.linspace(0, len(gnps_all) - 1, 40, dtype=int)
    gnps_df = gnps_all.iloc[gnps_idx].reset_index(drop=True)

    env_slice20_qids = set(env_df["query_id"].iloc[:20].astype(int).tolist())
    gnps_slice40_qids = set(gnps_df["query_id"].astype(int).tolist())

    cohort = pd.concat([env_df, gnps_df], ignore_index=True)
    cohort["in_enveda_16_unsolved"] = cohort["query_id"].astype(int).isin(unsolved_env_qids)
    cohort["in_slice60"] = cohort["query_id"].astype(int).isin(env_slice20_qids | gnps_slice40_qids)

    plan = json.loads((PACK_DIR / "plan.json").read_text())
    sp_env = PACK_DIR / plan["spectra3_files"]["enveda_natural_products"]
    sp_gnps = PACK_DIR / plan["spectra3_files"]["gnps_timstof_stress"]
    mids_env = sorted(set(env_df["molecule_id"].astype(str)))
    mids_gnps = sorted(set(gnps_df["molecule_id"].astype(str)))

    # Load stores & production ens4 bundle ONCE
    coco_path = LCE.resolve_coconut_store_path()
    extra_path = LCE.resolve_extra_parent_store_path(LCE.DEFAULT_EXTRA_STORE_FILE)
    assert extra_path is not None and extra_path.is_file(), f"Missing {LCE.DEFAULT_EXTRA_STORE_FILE}"

    store_coco = LCE.CoconutEnzStore(coco_path)
    store_bio = LCE.CoconutEnzStore(coco_path, extra_store_path=extra_path)
    print(
        f"[load] COCONUT-420k={store_coco.n_total_parents:,} ({store_coco.load_seconds:.2f}s) | "
        f"Bioactive-898k={store_bio.n_total_parents:,} (coco={store_bio.n_coconut_parents:,} + "
        f"extra={store_bio.n_extra_parents:,}, {store_bio.load_seconds:.2f}s)",
        flush=True,
    )

    ens4_bundle = _MultiDatasetEns4Bundle([(sp_env, mids_env), (sp_gnps, mids_gnps)], n_threads=args.threads)
    q_ms2_map: dict[str, list] = {}
    q_ms2_map.update(LCE.extract_query_ms2_spectra(sp_env, mids_env))
    q_ms2_map.update(LCE.extract_query_ms2_spectra(sp_gnps, mids_gnps))

    # Precompute strict Class 3B (T >= 0.72) excluded parent keys ONCE across the superset store_bio
    t_fp0 = time.perf_counter()
    fp_cache: dict[int, Any] = {}
    t_excl_by_q: dict[int, frozenset[str]] = {}
    for r in cohort.itertuples(index=False):
        qid = int(r.query_id)
        tkey = str(r.truth_key)
        tmol = Chem.MolFromSmiles(str(r.truth_smiles))
        tfp = _MFPGEN.GetFingerprint(tmol)
        excl_q = excl_by_q.get(qid, frozenset())
        blind_forms = json.loads(str(r.blind_formulas_json))[:10]
        t_excl: set[str] = {tkey}
        checked: set[int] = set()
        for fstr in blind_forms:
            fc = rules.parse_formula(fstr)
            if fc is None:
                continue
            for delta in LCE.ALL_DELTAS:
                pfk = LCE.VNG.parent_formula_key(fc, delta)
                if pfk is None:
                    continue
                for pid in store_bio.by_fk.get(int(pfk), ()):
                    if pid in checked:
                        continue
                    checked.add(pid)
                    ik = store_bio.ik14[pid]
                    if ik in excl_q or ik == tkey:
                        continue
                    pfp = fp_cache.get(pid)
                    if pfp is None and pid not in fp_cache:
                        pm = Chem.MolFromSmiles(store_bio.smiles[pid])
                        pfp = _MFPGEN.GetFingerprint(pm) if pm is not None else False
                        fp_cache[pid] = pfp
                    if pfp is False or float(DataStructs.TanimotoSimilarity(tfp, pfp)) >= 0.72:
                        t_excl.add(ik)
        t_excl_by_q[qid] = frozenset(t_excl)
    t_fp = round(time.perf_counter() - t_fp0, 2)
    print(f"[T<0.72] Precomputed strict Class 3B parent exclusions for {len(cohort)} queries in {t_fp:.2f}s (fps={len(fp_cache):,})", flush=True)

    # Evaluate COCONUT-420k (100MC U 300e4, max 800) vs Bioactive-898k (100MC U 500e4, max 1000)
    rows_coco = _eval_config(
        "coconut_420k",
        cohort,
        store=store_coco,
        ens4_bundle=ens4_bundle,
        q_ms2_map=q_ms2_map,
        excl_by_q=excl_by_q,
        t_excl_by_q=t_excl_by_q,
        top_formulas=10,
        top_modcos=100,
        top_ens4=300,
        max_products=800,
        n_threads=args.threads,
    )
    rows_bio = _eval_config(
        "bioactive_898k",
        cohort,
        store=store_bio,
        ens4_bundle=ens4_bundle,
        q_ms2_map=q_ms2_map,
        excl_by_q=excl_by_q,
        t_excl_by_q=t_excl_by_q,
        top_formulas=10,
        top_modcos=100,
        top_ens4=500,
        max_products=1000,
        n_threads=args.threads,
    )

    def _slice_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "enveda_16_unsolved": _summarize([r for r in rows if r["in_enveda_16_unsolved"]]),
            "enveda_24_all": _summarize([r for r in rows if r["dataset"] == "enveda_natural_products"]),
            "slice60_all": _summarize([r for r in rows if r["in_slice60"]]),
            "slice60_enveda_20": _summarize([r for r in rows if r["in_slice60"] and r["dataset"] == "enveda_natural_products"]),
            "slice60_gnps_40": _summarize([r for r in rows if r["in_slice60"] and r["dataset"] == "gnps_timstof_stress"]),
        }

    sum_coco = _slice_summary(rows_coco)
    sum_bio = _slice_summary(rows_bio)

    # Extra-store net gains & losses
    coco_hit_q = {r["query_id"] for r in rows_coco if r["hit_0hop"]}
    bio_hit_q = {r["query_id"] for r in rows_bio if r["hit_0hop"]}
    gained = sorted(bio_hit_q - coco_hit_q)
    lost = sorted(coco_hit_q - bio_hit_q)

    report = {
        "schema": "w17_bioactive_898k_live_benchmark/v1",
        "threads": args.threads,
        "stores": {
            "coconut_420k": {
                "path": str(coco_path),
                "n_coconut_parents": store_coco.n_coconut_parents,
                "n_extra_parents": store_coco.n_extra_parents,
                "n_total_parents": store_coco.n_total_parents,
                "load_seconds": store_coco.load_seconds,
            },
            "bioactive_898k": {
                "path": str(coco_path),
                "extra_path": str(extra_path),
                "n_coconut_parents": store_bio.n_coconut_parents,
                "n_extra_parents": store_bio.n_extra_parents,
                "n_total_parents": store_bio.n_total_parents,
                "load_seconds": store_bio.load_seconds,
            },
        },
        "configs": {
            "coconut_420k": {"top_formulas": 10, "top_modcos": 100, "top_ens4": 300, "max_products": 800},
            "bioactive_898k": {"top_formulas": 10, "top_modcos": 100, "top_ens4": 500, "max_products": 1000},
        },
        "summary": {
            "coconut_420k": sum_coco,
            "bioactive_898k": sum_bio,
        },
        "paired_delta": {
            "gained_qids": gained,
            "lost_qids": lost,
            "net_gain_all64": len(gained) - len(lost),
            "enveda_24_delta_hits": sum_bio["enveda_24_all"]["hits"] - sum_coco["enveda_24_all"]["hits"],
            "enveda_16_delta_hits": sum_bio["enveda_16_unsolved"]["hits"] - sum_coco["enveda_16_unsolved"]["hits"],
            "slice60_delta_hits": sum_bio["slice60_all"]["hits"] - sum_coco["slice60_all"]["hits"],
            "slice60_gnps_40_delta_hits": sum_bio["slice60_gnps_40"]["hits"] - sum_coco["slice60_gnps_40"]["hits"],
        },
        "total_seconds": round(time.perf_counter() - t0, 2),
        "rows_coconut_420k": rows_coco,
        "rows_bioactive_898k": rows_bio,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for k in ("enveda_16_unsolved", "enveda_24_all", "slice60_all", "slice60_enveda_20", "slice60_gnps_40"):
        sc, sb = sum_coco[k], sum_bio[k]
        print(
            f"[{k}] COCONUT={sc['hits']}/{sc['n']} ({sc['hit_rate']*100:.1f}%, med_prods={sc['median_prods_gen']}, "
            f"med_s={sc['median_seconds_per_query']}s) -> "
            f"Bioactive={sb['hits']}/{sb['n']} ({sb['hit_rate']*100:.1f}%, med_prods={sb['median_prods_gen']}, "
            f"mean_prods={sb['mean_prods_gen']}, max={sb['max_prods_gen']}, "
            f"med_s={sb['median_seconds_per_query']}s, mean_s={sb['mean_seconds_per_query']}s)",
            flush=True,
        )
    print(f"[paired] gained={gained} | lost={lost} | total={report['total_seconds']}s -> {args.out}", flush=True)

    store_coco.close()
    store_bio.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
