"""Nested cluster-disjoint OOF reading of the placer on the episode tables (CPU; GPU-ready via --device).

Arms: `full` (every feature) and `blind` (spectrum-blind ablation: every spectral score and every spectrum-derived
provenance feature masked; formula LLR, prior, ranks and generator structure remain). For each arm and each placement
mode (rank4plus control, rank23_strict, rank13_cal) the outer readings use each fold's own policy, chosen on inner
OOF predictions of the training folds only.

Readings (unrounded, paired by molecule, 95% cluster bootstrap): per condition; Enveda natural products and TIMS
Bench plant standards Cond A (`A_noref`), Cond B (`B_tier3a`), cluster-out (`B_tier3b`) and Joint ((A + B) / 2);
H_top1 over the in-database conditions; the stratum-weighted expectation (`m6_sub1_calibrated`) over the
`dev_2_3` cohort. Also a final model fit on every episode (the Phase-1 candidate checkpoint) with its health record.

    OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/run_oof.py --tag full
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.c3_placer import model as M  # noqa: E402
from pipeline.c3_placer import placement as P  # noqa: E402
from pipeline.c3_placer import schema as S  # noqa: E402
from pipeline.c3_placer import train as T  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
ANCHORS = {"enveda_natural_products": "enveda_0_4", "timsbench_plant_standards": "timsbench"}
WEIGHTS = BAC.BOARD_WEIGHT_PRESETS[BAC.PRIMARY_BOARD_WEIGHT_PRESET]


def log(s: str) -> None:
    print(time.strftime("%H:%M:%S"), s, flush=True)


def anchor_readings(rows: list[dict]) -> dict:
    out = {}
    for ds, name in ANCHORS.items():
        r = [x for x in rows if x["dataset"] == ds]
        if not r:
            continue
        by = {}
        for x in r:
            by.setdefault(x["molecule_id"], {})[x["condition"]] = x
        res = {}
        for lab, c in (("cond_a", "A_noref"), ("cond_b", "B_tier3a"), ("cluster_out", "B_tier3b")):
            rr = [v[c] for v in by.values() if c in v]
            d = np.array([x["mrr_new"] - x["mrr_base"] for x in rr])
            m, lo, hi = P.paired_cluster_bootstrap(d, [x["cluster_id"] for x in rr])
            res[lab] = {"n": len(rr), "base": float(np.mean([x["mrr_base"] for x in rr])) if rr else 0.0,
                        "new": float(np.mean([x["mrr_new"] for x in rr])) if rr else 0.0, "diff": m, "ci95": [lo, hi],
                        "regressions": [{"molecule_id": x["molecule_id"], "diff": x["mrr_new"] - x["mrr_base"]}
                                        for x in rr if x["mrr_new"] < x["mrr_base"]]}
        jj = [v for v in by.values() if "A_noref" in v and "B_tier3a" in v]
        d = np.array([(v["A_noref"]["mrr_new"] + v["B_tier3a"]["mrr_new"] - v["A_noref"]["mrr_base"]
                       - v["B_tier3a"]["mrr_base"]) / 2 for v in jj])
        m, lo, hi = P.paired_cluster_bootstrap(d, [v["A_noref"]["cluster_id"] for v in jj])
        res["joint"] = {"n": len(jj), "diff": m, "ci95": [lo, hi]}
        out[name] = res
    return out


def readings(rows: list[dict]) -> dict:
    sm = P.summarize(rows, weights=WEIGHTS, cond_to_stratum=S.COND_TO_STRATUM)
    sm["anchors"] = anchor_readings(rows)
    return sm


def run_arm(q, c, *, blind, inner, fit_kw, log_fn, grid="v2", workers=1) -> tuple[dict, dict]:
    r13 = P.Policy("rank13_cal", theta=0.5, gamma=1.0, theta1=0.75, gamma1=3.0)
    res = T.nested_oof(q, c, weights=WEIGHTS, inner=inner, fit_kw=fit_kw, blind=blind, log=log_fn,
                       modes=T.SELECT_MODES, grid=grid, workers=workers,
                       fixed_policies=None if inner else {
                           "rank4plus": P.Policy("rank4plus", theta=0.5),
                           "rank23_strict": P.Policy("rank23_strict", theta=0.5, gamma=1.0),
                           "rank13_cal": r13, "rank13_safe": r13})
    out = {}
    for mode in T.SELECT_MODES:
        rows = T.apply_chosen(res, c, mode)
        out[mode] = {"readings": readings(rows), "chosen": {str(f): v[mode] for f, v in res["chosen"].items()}}
    return res, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="full")
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no-inner", action="store_true", help="smoke: fixed policies instead of inner selection")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-blind", action="store_true")
    ap.add_argument("--arms", default="", help="comma list of arms (full, blind); overrides --skip-blind")
    ap.add_argument("--policy-grid", choices=T.POLICY_GRIDS, default="v2",
                    help="v1: the grid of the Phase 0 to Phase 2 readings; v2: #262 (rank13_cal holds rank23_strict)")
    ap.add_argument("--workers", type=int, default=1, help="outer folds run in parallel processes, 1 thread each")
    ap.add_argument("--cands-tag", default="", help="read queries_/cands_<this>.parquet instead of --episodes")
    ap.add_argument("--d-model", type=int, default=160)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--scores", type=Path, default=None, help="candidate table with GPU scores attached (Phase 1)")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(4, a.threads)))
    tag = a.tag or a.episodes
    t0 = time.time()
    src = a.cands_tag or a.episodes
    q = pd.read_parquet(OUT_DIR / f"queries_{src}.parquet")
    c = pd.read_parquet(OUT_DIR / f"cands_{src}.parquet")
    c, sym = EP.check_source_symmetry(q, c)
    q = EP.refresh_query_counts(q, c)
    if a.scores:  # fresh GPU scores (W13-C1 for generated rows, AnaCross for all rows), attached by gpu_score
        c = pd.read_parquet(a.scores)
    audit = EP.leakage_audit(q, c)
    log(f"{len(q)} episodes, {len(c)} candidate rows after the source-symmetry guard: "
        + json.dumps({k: v["kept"] for k, v in sym.items()}))
    cfg = M.PlacerConfig(d_model=a.d_model, n_layers=a.layers, d_ff=int(a.d_model * 2.8) // 8 * 8)
    fit_kw = {"epochs": a.epochs, "cfg": cfg}
    report: dict = {"schema": "c3_placer_oof/v1", "episodes": a.episodes, "n_episodes": int(len(q)),
                    "n_candidates": int(len(c)), "source_symmetry": sym, "leakage_audit": {
                        k: v for k, v in audit.items() if k != "mask_presence_answer_vs_other"},
                    "mask_presence_answer_vs_other": audit["mask_presence_answer_vs_other"],
                    "weights": WEIGHTS, "weights_preset": BAC.PRIMARY_BOARD_WEIGHT_PRESET,
                    "inner_policy_selection": not a.no_inner, "epochs": a.epochs, "config": cfg.to_dict(),
                    "policy_grid": a.policy_grid, "selections": {k: list(v) for k, v in T.SELECTIONS.items()},
                    "n_params": int(sum(p.numel() for p in M.C3Placer(cfg).parameters())),
                    "base_by_condition": {k: float(v) for k, v in q.groupby("condition")["base_mrr"].mean().items()},
                    "truth_in_set_by_condition": {
                        k: {"known": float(g["truth_in_known"].mean()), "generated": float(g["truth_in_novel"].mean())}
                        for k, g in q.groupby("condition")}}
    arms = {"full": ()} if a.skip_blind else {"full": (), "blind": T.SPECTRAL_BLIND}
    if a.arms:
        arms = {x: {"full": (), "blind": T.SPECTRAL_BLIND}[x] for x in a.arms.split(",") if x}
    deploy = {}
    oof_tables = []
    for arm, blind in arms.items():
        log(f"arm {arm}")
        res, out = run_arm(q, c, blind=blind, inner=not a.no_inner, fit_kw=fit_kw, log_fn=log, grid=a.policy_grid,
                           workers=a.workers)
        report[arm] = out
        if arm == "full":
            # Deployment policy per selection rule: the same rule applied to the outer OOF predictions of every
            # episode (the nested per-fold choices above are what the readings measure).
            eps = EP.episodes_for_policy(res["queries"], c, res["oof_probs"], res["oof_admit"])
            for m in T.SELECT_MODES:
                pol, info = T.select(eps, m, weights=WEIGHTS, grid=a.policy_grid)
                deploy[m] = {"policy": pol.to_dict(), "on_outer_oof": info}
            report["deploy_policies"] = deploy
        for e, p in res["oof_probs"].items():
            oof_tables.append({"arm": arm, "episode_id": e, "probs": json.dumps([round(float(x), 6) for x in p]),
                               "p_admit": res["oof_admit"][e]})
        for i, (mdl, info) in enumerate(res["models"]):
            rec = M.health_record(mdl, info["init_params"], {"fold": i, "arm": arm, "best_val_loss": info["best_val_loss"],
                                                             "n_train": info["n_train"]})
            report.setdefault("fold_health", {}).setdefault(arm, []).append(
                {"fold": i, "min_rel_l2": min(rec["rel_l2"].values()), "conditioning_norms": rec["conditioning_norms"],
                 "monotone_weights": rec["monotone_weights"], "epochs_run": len(info["history"])})
    pd.DataFrame(oof_tables).to_parquet(OUT_DIR / f"oof_{tag}.parquet", index=False)
    # Final model on every episode (the Phase-1 candidate) + its model_health record.
    mdl, info = T.fit_model(q, c, seed=7, **fit_kw)
    ck = OUT_DIR / f"c3_placer_{tag}.pt"
    M.save_checkpoint(ck, mdl, {"episodes": a.episodes, "tag": tag, "policy_grid": a.policy_grid,
                                "deploy_policies": deploy,
                                "nested_policies": {m: report["full"][m]["chosen"] for m in T.SELECT_MODES}
                                if "full" in report else {}})
    rec = M.health_record(mdl, info["init_params"], {"episodes": a.episodes, "best_val_loss": info["best_val_loss"],
                                                     "n_train": info["n_train"], "history": info["history"]})
    rp = OUT_DIR / f"c3_placer_{tag}.record.json"
    rp.write_text(json.dumps(rec, indent=2) + "\n")
    hc = subprocess.run([sys.executable, "-I", str(ROOT / "pipeline/model_health.py"), str(rp)], capture_output=True,
                        text=True)
    report["final_model"] = {"checkpoint": str(ck.relative_to(OUT)), "record": rec, "model_health_exit": hc.returncode,
                             "model_health_stdout": hc.stdout.strip()[-2000:]}
    report["seconds"] = round(time.time() - t0, 1)
    (HERE / f"oof_report_{tag}.json").write_text(json.dumps(report, indent=2, allow_nan=True) + "\n")
    log(f"done in {report['seconds']} s; model_health exit {hc.returncode}")
    for arm in arms:
        for mode in T.SELECT_MODES:
            w = report[arm][mode]["readings"].get("weighted", {})
            log(f"{arm:5s} {mode:14s} weighted {w.get('diff', 0):+.5f} {w.get('ci95')} H_top1="
                f"{report[arm][mode]['readings']['H_top1']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
