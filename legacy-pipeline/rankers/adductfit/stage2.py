"""Stage 2 of en-adduct (results/rankers/adductfit/PREREGISTRATION_STAGE2.md): the readings of the two refits.

  cross    candidate refit against base refit on tier-1 dev: the two lab runs' prediction files (the recipe's `predict`
           stages, registered serving) through the recipe's own `evaluate` adapter with the same suite inputs
  report   the three comparisons (candidate vs champion, base vs champion, candidate vs base): the five paired deltas
           and the expected board delta (rankers.realistic.board_reading, "kept" and "mean" terms); the tier-2
           out-of-fold delta of candidate against base; the trees' total-gain share of adductfit's columns
  cost     the scorer's wall time per candidate: a fresh scorer (no cache) scores a seeded sample of tier-1 dev class-2
           lists of the bundle's top-300 table on 4 processes (Kaggle's CPUs), projected to the placeholder's 400
           molecules at a Kaggle-to-remote ratio of 6 (the ratio results/rankers/iceberg/README.md used for the laptop)

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/adductfit/stage2.py cross
  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/adductfit/stage2.py report
  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/adductfit/stage2.py cost
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.adductfit.refit import BUNDLE  # noqa: E402
from rankers.common import RESULTS, ROOT, dump, git_commit, log  # noqa: E402

OUT = RESULTS / "adductfit"
WORK = ROOT / "build" / "rankers" / "adductfit"
VARIANTS = ("ordinary", "kept", "resampled")
GROUPS = ("class1_refs", "class2_A", "class2_B", "regrouped_kept", "regrouped_resampled")
BOOT, SEED = 2000, 0


def latest_run(name: str) -> dict:
    """The newest completed pipeline run of an experiment (build/lab/<name>/pipeline-*/run.json)."""
    runs = []
    for p in (ROOT / "build" / "lab" / name).glob("pipeline-*/run.json"):
        r = json.loads(p.read_text())
        if not r.get("error") and any(s["name"] == "evaluate" for s in r.get("stages", [])):
            runs.append((p.stat().st_mtime, p, r))
    if not runs:
        raise SystemExit(f"no completed run of {name}")
    _, p, r = max(runs, key=lambda x: x[0])
    r["_path"] = str(p)
    return r


def artifact(run: dict, stage: str) -> Path:
    return Path(next(s["artifact"] for s in run["stages"] if s["name"] == stage)) / "outputs"


def evaluate_locations(run: dict) -> dict:
    return next(s for s in run["plan"]["stages"] if s["name"] == "evaluate")["locations"]


def cross() -> None:
    from labtools.stages.evaluate import run as evaluate_stage
    cand, base = latest_run("en-adduct"), latest_run("en-adduct-base")
    loc = dict(evaluate_locations(cand))
    other = evaluate_locations(base)
    shared = {k: v for k, v in loc.items() if not k.startswith(("candidate_", "baseline_"))}
    if any(other[k] != v for k, v in shared.items()):
        raise SystemExit("the two runs' evaluate stages read different suite inputs")
    for v in VARIANTS:
        loc[f"baseline_{v}"] = str(artifact(base, f"candidate_{v}") / "predictions.parquet")
        loc[f"candidate_{v}"] = str(artifact(cand, f"candidate_{v}") / "predictions.parquet")
    ws = WORK / "cross"
    ws.mkdir(parents=True, exist_ok=False)
    request = {"inputs": loc, "parameters": {"candidate_name": "en-adduct-refit", "baseline_name": "en-adduct-base-refit"},
               "outputs": {"evaluation": str(ws / "evaluation")}, "workspace": str(ws)}
    (ws / "request.json").write_text(json.dumps({**request, "runs": [cand["_path"], base["_path"]]}, indent=1) + "\n")
    evaluate_stage(request)
    log(f"cross evaluation written to {ws / 'evaluation'}")


def result_of(path: Path) -> dict:
    return json.loads((path / "result.json").read_text())


def comparison(res: dict) -> dict:
    """The five paired deltas with their intervals and the expected board delta."""
    from rankers import realistic as R
    out = {"promotion": res["promotion"]["status"], "molecules_selected": len(res["selection"]["molecule_ids"]), "groups": {}}
    parts = {}
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}
    for g in GROUPS:
        rd = res["readings"][g]
        out["groups"][g] = {"n": rd.get("n"), "candidate": rd.get("candidate_mrr"), "baseline": rd.get("baseline_mrr"), "paired": rd["paired"]}
        pm = pd.DataFrame(res["per_molecule"][g])
        cand_rr = [c for c in pm.columns if c.endswith("_rr") and c.startswith("candidate")]
        base_rr = [c for c in pm.columns if c.endswith("_rr") and c.startswith("baseline")]
        if len(cand_rr) != 1 or len(base_rr) != 1:
            raise SystemExit(f"per-molecule columns not understood: {list(pm.columns)}")
        if g in name_of:
            parts[name_of[g]] = (pm["molecule_id"].astype(str).to_numpy(), (pm[cand_rr[0]] - pm[base_rr[0]]).to_numpy(np.float64))
    out["expected_board"] = {term: R.board_reading(parts, regrouped=term) for term in ("kept", "mean")}
    return out


def tier2_oof() -> dict:
    """Candidate against base on the plain tier-2 rows, out of fold: per condition MRR@25 of the margins' order (ties by
    S4's position; one row per metric key where the suite's metric keys name it), class 2 and the 20/40/40 mix, paired
    over molecules with a bootstrap (BOOT resamples, SEED)."""
    import benchmark.merge_rerank as MR
    cand = pd.read_parquet(BUNDLE / "candidates_t2_ordinary/candidates.parquet", columns=["condition", "molecule_id", "candidate_key", "position", "is_answer"])
    for c in ("condition", "molecule_id", "candidate_key"):
        cand[c] = cand[c].astype(str)
    keys = pd.read_parquet(BUNDLE / "policy/metric_keys.parquet")[["candidate_key", "metric_key"]].drop_duplicates("candidate_key")
    mk = cand["candidate_key"].map(keys.set_index("candidate_key")["metric_key"])
    rr = {}
    for arm in ("base", "adductfit"):
        o = pd.read_parquet(WORK / f"fit_{arm}" / "oof.parquet")
        o = o[o["table"] == "ordinary"]
        d = cand.merge(o[["condition", "molecule_id", "candidate_key", "margin"]], on=["condition", "molecule_id", "candidate_key"], how="inner", validate="one_to_one")
        if len(d) != len(o):
            raise SystemExit("OOF rows outside the candidate table")
        d["metric_key"] = d["candidate_key"].map(keys.set_index("candidate_key")["metric_key"])
        d = d.sort_values(["condition", "molecule_id", "position"]).reset_index(drop=True)
        ids = np.array(sorted(d["molecule_id"].unique()))
        code = {m: i for i, m in enumerate(ids)}
        mol = d["molecule_id"].map(code).to_numpy()
        cond = d["condition"].map({c: i for i, c in enumerate(MR.CONDITIONS)}).to_numpy()

        class T:  # the Tier interface order_key and rr_by_condition read
            pass
        t = T()
        t.n, t.ids, t.position, t.y = len(d), ids, d["position"].to_numpy(), d["is_answer"].to_numpy(bool)
        t.cond_code, t.group = cond, cond * len(ids) + mol
        t.metric_key = d["metric_key"].to_numpy(object)
        t.X = None
        key = MR.order_key(t, d["margin"].to_numpy(np.float64), "A")
        rr[arm] = (ids, MR.rr_by_condition(t, key))
    ids = rr["base"][0]
    if not np.array_equal(ids, rr["adductfit"][0]):
        raise SystemExit("the two arms' OOF molecules differ")
    out = {"molecules": len(ids), "metric_keys_missing_rows": int(mk.isna().sum())}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), (BOOT, len(ids)))
    for name, f in (("class2", lambda r: r["class2"]), ("class1", lambda r: r["class1"]), ("20/40/40", lambda r: MR.mix(r, "mostly new (20/40/40)"))):
        a, b = f(rr["adductfit"][1]), f(rr["base"][1])
        diff = a - b
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        out[name] = {"candidate": round(float(a.mean()), 4), "base": round(float(b.mean()), 4), "difference": round(float(diff.mean()), 4),
                     "ci95": [round(float(lo), 4), round(float(hi), 4)]}
    return out


def gain_share() -> dict:
    t = json.loads((WORK / "fit_adductfit" / "training.json").read_text())
    g = t.get("total_gain")
    if not g:
        return {"note": "no total_gain recorded"}
    tot = sum(g.values())
    ours = {k: v for k, v in g.items() if k.startswith("adductfit_")}
    top = sorted(ours.items(), key=lambda x: -x[1])
    return {"share": round(sum(ours.values()) / tot, 4), "features_used": len(ours),
            "by_column": {k: round(v / tot, 4) for k, v in top},
            "rank_of_best_column": 1 + sum(1 for v in g.values() if v > (top[0][1] if top else 0))}


def report() -> None:
    from rankers import realistic as R
    doc = {"git_commit": git_commit(), "preregistration": "results/rankers/adductfit/PREREGISTRATION_STAGE2.md"}
    cand, base = latest_run("en-adduct"), latest_run("en-adduct-base")
    doc["runs"] = {"candidate": cand["_path"], "base": base["_path"]}
    doc["comparisons"] = {
        "candidate_vs_champion": comparison(result_of(artifact(cand, "evaluate") / "evaluation")),
        "base_vs_champion": comparison(result_of(artifact(base, "evaluate") / "evaluation")),
        "candidate_vs_base": comparison(result_of(WORK / "cross" / "evaluation")),
    }
    for arm in ("base", "adductfit"):
        t = json.loads((WORK / f"fit_{arm}" / "training.json").read_text())
        doc[f"fit_{arm}"] = {"rounds": t["rounds"], "seconds": t.get("seconds"), "inner_metric": t.get("inner_metric"),
                             "outer_fold_rounds": [f["rounds"] for f in t["folds"]]}
    doc["tier2_out_of_fold_candidate_vs_base"] = tier2_oof()
    doc["gain"] = gain_share()

    def ok(c):
        b = doc["comparisons"][c]["expected_board"]["kept"].get("0.2")
        return bool(b and b["delta"] > 0 and b["ci95"][0] >= 0)
    doc["verdict"] = {"candidate_vs_champion_meets_bar": ok("candidate_vs_champion"), "candidate_vs_base_meets_bar": ok("candidate_vs_base")}
    doc["verdict"]["worth_a_follow_up"] = doc["verdict"]["candidate_vs_champion_meets_bar"] and doc["verdict"]["candidate_vs_base_meets_bar"]
    out = OUT / "stage2.json"
    if out.exists():
        raise SystemExit(f"{out} exists: completed evidence is never overwritten")
    dump(doc, out)
    (OUT / "stage2.md").write_text(markdown(doc))
    log(json.dumps(doc["verdict"]))


def markdown(doc: dict) -> str:
    def cell(p):
        return f"{p['difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]"
    L = ["# en-adduct stage 2 (tier-1 dev, dev-v2-top300 policy)", "", f"Commit {doc['git_commit']}.", "",
         "| comparison | class1 refs | class2 A | class2 B | regrouped kept | regrouped resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in doc["comparisons"].items():
        b = c["expected_board"]["kept"]
        board = [f"{b[k]['delta']:+.4f} [{b[k]['ci95'][0]:+.4f}, {b[k]['ci95'][1]:+.4f}]" if b.get(k) else "n/a" for k in ("0", "0.1", "0.2", "0.3")]
        L.append(f"| {name} | " + " | ".join(cell(c["groups"][g]["paired"]) for g in GROUPS) + " | " + " | ".join(board) + " |")
    L += ["", "Board with the mean regrouped term (kept and resampled), p2B 0.2: " +
          ", ".join(f"{n} {c['expected_board']['mean'].get('0.2')}" for n, c in doc["comparisons"].items()), "",
          f"Tier 2 out of fold, candidate against base: {json.dumps(doc['tier2_out_of_fold_candidate_vs_base'])}", "",
          f"Trees' total-gain share of adductfit's columns: {json.dumps(doc['gain'])}", "",
          f"Fits: base {json.dumps(doc['fit_base'])}; candidate {json.dumps(doc['fit_adductfit'])}", "",
          f"Verdict: {json.dumps(doc['verdict'])}"]
    return "\n".join(L) + "\n"


def cost() -> None:
    """Wall seconds per candidate of a fresh scorer on 4 processes, on seeded dev class-2 lists of the bundle's top-300
    tier-1 table; projected to 400 molecules x 300 candidates at a Kaggle-to-remote ratio of 6."""
    import predict.scorers.adductfit as A
    from predict.scorers import Context, MoleculeInput
    from rankers.adductfit.tables import pool_smiles
    cand = pd.read_parquet(BUNDLE / "candidates_ordinary/candidates.parquet", columns=["condition", "molecule_id", "candidate_key", "position"],
                           filters=[("condition", "==", "class2")])
    cand["molecule_id"] = cand["molecule_id"].astype(str)
    mids = sorted(cand["molecule_id"].unique())
    rng = np.random.default_rng(SEED)
    sample = sorted(rng.choice(mids, size=100, replace=False).tolist())
    cand = cand[cand["molecule_id"].isin(sample)].sort_values(["molecule_id", "position"])
    q = pd.read_parquet(BUNDLE / "queries_t1/queries.parquet", filters=[("molecule_id", "in", sample)])
    q["molecule_id"] = q["molecule_id"].astype(str)
    rows = {m: g for m, g in q.groupby("molecule_id")}
    smiles = pool_smiles(cand["candidate_key"].unique())
    mols = [MoleculeInput(m, rows[m], g["candidate_key"].tolist(), [smiles[k] for k in g["candidate_key"]]) for m, g in cand.groupby("molecule_id")]
    n = sum(len(m.keys) for m in mols)
    sc = A.AdductfitScorer()
    t = time.time()
    sc.score(mols, Context(mode="serve", processes=4, log=lambda s: None))
    secs = time.time() - t
    per = secs / n
    proj = 400 * 300 * per * 6
    doc = {"git_commit": git_commit(), "molecules": len(mols), "candidates": n, "processes": 4, "seconds": round(secs, 2),
           "seconds_per_candidate": round(per, 7), "kaggle_ratio": 6, "projected_seconds_400x300_on_kaggle": round(proj, 1),
           "budget_seconds": 2500, "within_budget": bool(proj < 2500),
           "note": "fresh scorer (no structure cache), pool start-up included; the remote's wall time times 6 for Kaggle's CPUs"}
    dump(doc, OUT / "cost.json")
    log(json.dumps(doc))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("cross", "report", "cost"))
    a = ap.parse_args()
    {"cross": cross, "report": report, "cost": cost}[a.what]()


if __name__ == "__main__":
    main()
