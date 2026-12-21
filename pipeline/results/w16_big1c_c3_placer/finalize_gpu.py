"""After the Colab scoring run: parity, AnaCross finalize, score attachment and the leakage audit (CPU, 0 CU).

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/finalize_gpu.py \
        --episodes full --run-dir build/w16_big1c_c3_placer/colab_w16-c3-placer-score

Phase 2 (`--reuse-w13c1 <Phase-1 out dir>`): W13-C1 scores of generated rows already scored in Phase 1 are attached
from that run; the fresh spectral stack (two-hop and de novo rows) passes its own parity check against the one-hop
Stage-2 cache and is mapped onto `ranker_z` / `sp_neural` with the board context's per-molecule statistics.

Writes `cands_{episodes}_scored.parquet` (the training table for `run_oof.py --scores`) and
`finalize_{episodes}_receipt.json` (parity, coverage per condition x source x answer, audit).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.c3_placer import anacross_pack as AP  # noqa: E402
from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.c3_placer import gpu_score as G  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"


def parity_split(man: pd.DataFrame, w13: pd.DataFrame, pack: Path, q: pd.DataFrame) -> tuple[dict, dict]:
    """Parity against the T07 cache on SHORTLISTED known rows (the cache's live domain), and a CPU re-score of every
    parity row that misses the cache tolerance: the T07 cache scored the 0.4% of known rows outside the W13-C1
    shortlist in another context (first GPU run: 1 of 3 such rows differed by 0.055 while the CPU re-score of the
    same SMILES equals the GPU value). Passes iff shortlist parity passes and every rechecked row has
    |GPU - CPU| <= 1e-4."""
    import pyarrow.parquet as pq

    from pipeline.paths import INPUTS
    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard

    k = ["dataset", "molecule_id", "key", "smiles"]
    pr = man[man["parity_kind"] == "known_w13c1"]
    with ReadGuard(HERE / "finalize_read_guard.json") as guard:
        guard.dev_ids = set(q["molecule_id"].astype(str))
        b = pq.read_table(INPUTS / "dev04_cube/base_candidates.parquet",
                          columns=["dataset", "molecule_id", "key", "in_shortlist"],
                          filters=[("molecule_id", "in", sorted(set(pr["molecule_id"])))]).to_pandas()
        sl = set(map(tuple, b.loc[b["in_shortlist"].astype(bool), ["dataset", "molecule_id", "key"]].to_numpy()))
        in_sl = np.array([(d, m, kk) in sl for d, m, kk in zip(pr["dataset"], pr["molecule_id"], pr["key"])])
        rep = G.parity_report(pr[in_sl], None, w13)
        rep["scope"] = f"shortlisted known parity rows ({int(in_sl.sum())} of {len(pr)})"
        g = pr.merge(w13[w13["parity_kind"] == "known_w13c1"].drop(columns=["parity_kind"]), on=k)
        bad = g[(g["w13c1_h2"] - g["ref_w13c1_h2"]).abs() > G.PARITY_TOL["w13c1_h2"]]
        recheck = {"n": int(len(bad)), "rows": []}
        if len(bad):
            plan = json.loads((pack / "plan.json").read_text())
            cpu = G.score_w13c1(bad.assign(parity_kind="known_w13c1", need_w13c1=True),
                                {d: pack / p for d, p in plan["spectra16"].items()}, INPUTS / G.W13C1_FILE,
                                OUT_DIR / "finalize_cpu_recheck", device="cpu")
            m = bad.merge(cpu[k + ["w13c1_h2"]].rename(columns={"w13c1_h2": "cpu"}), on=k)
            for r in m.itertuples(index=False):
                recheck["rows"].append({"dataset": r.dataset, "molecule_id": r.molecule_id, "key": r.key,
                                        "gpu": float(r.w13c1_h2), "cpu": float(r.cpu), "t07": float(r.ref_w13c1_h2),
                                        "in_shortlist": (r.dataset, r.molecule_id, r.key) in sl})
            recheck["max_gpu_cpu"] = float((m["w13c1_h2"] - m["cpu"]).abs().max())
            recheck["passed"] = bool(len(m) == len(bad) and recheck["max_gpu_cpu"] <= 1e-4)
        else:
            recheck["passed"] = True
    rep["passed"] = bool(rep["passed"] and recheck["passed"])
    return rep, recheck


def board_known_stats(q: pd.DataFrame) -> dict:
    """`BoardSimContext.known_by_ds` of the episode cohort (the statistics that scaled the one-hop Stage-2 rows)."""
    from pipeline.evaluation import boardsim_ac as BAC
    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard
    from pipeline.results.w16_big1c_c3_placer import build_episodes as BE

    with ReadGuard(HERE / "finalize_board_read_guard.json") as guard:
        cohort = BE.read_cohort(guard, False)
        cohort = cohort[cohort.molecule_id.astype(str).isin(set(q.molecule_id.astype(str)))]
        guard.dev_ids = set(cohort.molecule_id.astype(str))
        with guard.delegated_phase():
            ctx = BAC.BoardSimContext(cohort, cache_dir=OUT_DIR / "board", load_bdn=False, load_reach=True)
    return ctx.known_by_ds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="full")
    ap.add_argument("--run-dir", type=Path, required=True, help="local run dir holding out/ (extracted out.tgz)")
    ap.add_argument("--reuse-w13c1", type=Path, default=None, help="out/ dir of the run whose W13-C1 rows are reused")
    a = ap.parse_args(argv)
    t0 = time.time()
    run = a.run_dir / "out"
    st = json.loads((run / "status.json").read_text())
    if not st.get("complete"):
        raise SystemExit("the remote run did not complete; resume it before finalizing")
    pack = OUT_DIR / f"gpu_pack_{a.episodes}"
    man = pd.read_parquet(pack / "manifest.parquet")
    q = pd.read_parquet(OUT_DIR / f"queries_{a.episodes}.parquet")
    c = pd.read_parquet(OUT_DIR / f"cands_{a.episodes}.parquet")
    c, sym = EP.check_source_symmetry(q, c)
    q = EP.refresh_query_counts(q, c)
    w13 = pd.concat([pd.read_parquet(f) for f in sorted((run / "w13c1").glob("*.parquet"))], ignore_index=True)
    parity_all = G.parity_report(man, None, w13)
    parity, recheck = parity_split(man, w13, pack, q)
    if not parity["passed"]:
        raise SystemExit(f"parity FAILED locally: {json.dumps(parity)}; recheck {json.dumps(recheck)}")
    reused = 0
    if a.reuse_w13c1:
        from pipeline.results.w16_big1c_c3_placer.prepare_gpu_pack import load_w13c1_outputs

        prev = load_w13c1_outputs(a.reuse_w13c1)
        need = man[~man["need_w13c1"].astype(bool) & (man["parity_kind"] != "known_w13c1")]
        prev = prev.merge(need[["dataset", "molecule_id", "key", "smiles"]], on=["dataset", "molecule_id", "key", "smiles"])
        reused = int(len(prev))
        w13 = pd.concat([w13, prev[w13.columns]], ignore_index=True)
    spec = None
    spectral_parity = None
    sp_files = sorted((run / "spectral").glob("*.parquet"))
    if sp_files:
        spec = pd.concat([pd.read_parquet(f) for f in sp_files], ignore_index=True)
        spectral_parity = G.parity_report(man, spec, None)
        if not spectral_parity["passed"]:
            raise SystemExit(f"spectral parity FAILED: {json.dumps(spectral_parity)}")
        spec = G.map_spectral_to_live_scale(spec[spec["parity_kind"] != "known_w13c1"], board_known_stats(q))
    zf = sorted((run / "anacross").glob("anacross_sets__*.npz"))
    if len(zf) != 2:
        raise SystemExit(f"expected 2 AnaCross z files (2 seeds), found {len(zf)}")
    pot = AP.finalize(pack / "anacross_sets", zf, c)
    scored = G.attach_scores(c, w13=w13, spectral=spec, anacross=pot)
    audit = EP.leakage_audit(q, scored)
    scored.to_parquet(OUT_DIR / f"cands_{a.episodes}_scored.parquet", index=False)
    cov = {}
    scored["_cond"] = scored["episode_id"].str.rsplit(":", n=1).str[-1]
    for (cond, src, tr), g in scored.groupby(["_cond", "source", "is_truth"]):
        cov[f"{cond}|{src}|{'answer' if tr else 'other'}"] = {
            "n": int(len(g)), **{col: round(float(pd.to_numeric(g[col], errors="coerce").notna().mean()), 4)
                                 for col in ("w13c1_h2", "anacross_pot", "glacier_v2", "flare_v2", "ranker_z",
                                             "sp_neural") if col in g.columns}}
    rec = {"schema": "c3_placer_finalize/v1", "episodes": a.episodes, "remote_status": st, "parity_local": parity,
           "parity_all_rows_vs_t07": parity_all, "parity_cpu_recheck": recheck, "spectral_parity": spectral_parity,
           "w13c1_reused_rows": reused, "w13c1_reused_from": str(a.reuse_w13c1) if a.reuse_w13c1 else None,
           "source_symmetry": sym, "n_rows": int(len(scored)), "n_anacross_rows": int(len(pot)),
           "coverage": cov, "leakage_audit": {k: v for k, v in audit.items() if k != "mask_presence_answer_vs_other"},
           "mask_presence_answer_vs_other": audit["mask_presence_answer_vs_other"],
           "seconds": round(time.time() - t0, 1)}
    (HERE / f"finalize_{a.episodes}_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({"parity": parity, "n_rows": rec["n_rows"], "n_anacross_rows": rec["n_anacross_rows"],
                      "violations": audit["violations"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
