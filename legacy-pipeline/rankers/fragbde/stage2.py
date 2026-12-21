"""Stage 2 of en-bondcut (results/rankers/fragbde/PREREGISTRATION_STAGE2.md): the readings of the two refits. Adapted
from en-adduct's rankers/adductfit/stage2.py (commit 5d9d3eb, /home/dean/mass-spec-en-adduct; copied, not imported);
`basecheck` is new, en-adduct's `cost` is rankers/fragbde/cost.py here.

  basecheck  this worktree's base refit against en-adduct's: inputs.json (input sha256s and parameters) and model.json
             without meta.trained_on; identical -> en-adduct's base dev run (en-adduct-base) serves as the base reading,
             otherwise this worktree's (en-bondcut-base, rankers/fragbde/base_refit.json) must be run
  cross      candidate refit against base refit on tier-1 dev: the two lab runs' prediction files (the recipe's `predict`
             stages, registered serving) through the recipe's own `evaluate` adapter with the same suite inputs
  report     the three comparisons (candidate vs champion, base vs champion, candidate vs base): the five paired deltas
             and the expected board delta (rankers.realistic.board_reading, "kept" and "mean" terms); the tier-2
             out-of-fold delta of candidate against base; the trees' total-gain share of fragbde's columns

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/stage2.py basecheck
  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/stage2.py cross
  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/stage2.py report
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

from rankers.fragbde.refit import BUNDLE  # noqa: E402
from rankers.common import RESULTS, ROOT, dump, git_commit, log  # noqa: E402

OUT = RESULTS / "fragbde"
WORK = ROOT / "build" / "rankers" / "fragbde"
ADDUCT = Path("/home/dean/mass-spec-en-adduct")  # en-adduct's worktree, read only
CANDIDATE_RUN = "en-bondcut-stage2"
VARIANTS = ("ordinary", "kept", "resampled")
GROUPS = ("class1_refs", "class2_A", "class2_B", "regrouped_kept", "regrouped_resampled")
BOOT, SEED = 2000, 0


def latest_run(name: str, root: Path = ROOT) -> dict:
    """The newest completed pipeline run of an experiment (<root>/build/lab/<name>/pipeline-*/run.json)."""
    runs = []
    for p in (root / "build" / "lab" / name).glob("pipeline-*/run.json"):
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


def base_run() -> dict:
    """The base dev run basecheck chose: en-adduct's (identical base model) or this worktree's."""
    chk = json.loads((WORK / "basecheck.json").read_text())
    return latest_run("en-adduct-base", ADDUCT) if chk["identical"] else latest_run("en-bondcut-base")


def basecheck() -> None:
    """Is this worktree's base refit en-adduct's? The same inputs (paths and sha256) and parameters, and the same model
    with meta.trained_on (the wrapper's name) removed."""
    mine, theirs = WORK / "fit_base", ADDUCT / "build" / "rankers" / "adductfit" / "fit_base"
    a, b = json.loads((mine / "inputs.json").read_text()), json.loads((theirs / "inputs.json").read_text())
    ma, mb = json.loads((mine / "model.json").read_text()), json.loads((theirs / "model.json").read_text())
    ta, tb = ma["meta"].pop("trained_on"), mb["meta"].pop("trained_on")
    ra, rb = json.loads((mine / "training.json").read_text()), json.loads((theirs / "training.json").read_text())
    doc = {"git_commit": git_commit(), "mine": str(mine), "theirs": str(theirs),
           "inputs_identical": a["inputs"] == b["inputs"], "parameters_identical": a["parameters"] == b["parameters"],
           "model_identical_without_trained_on": ma == mb, "trained_on": [ta, tb],
           "rounds": [ra["rounds"], rb["rounds"]], "fold_rounds": [[f["rounds"] for f in ra["folds"]], [f["rounds"] for f in rb["folds"]]],
           "inner_metric": [ra.get("inner_metric"), rb.get("inner_metric")]}
    doc["identical"] = bool(doc["inputs_identical"] and doc["parameters_identical"] and doc["model_identical_without_trained_on"])
    dump(doc, WORK / "basecheck.json")
    dump(doc, OUT / "basecheck.json")
    log(json.dumps({k: v for k, v in doc.items() if k not in ("mine", "theirs")}))


def cross() -> None:
    from labtools.stages.evaluate import run as evaluate_stage
    cand, base = latest_run(CANDIDATE_RUN), base_run()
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
    request = {"inputs": loc, "parameters": {"candidate_name": "en-bondcut-refit", "baseline_name": "base-refit"},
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
    for arm in ("base", "fragbde"):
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
    if not np.array_equal(ids, rr["fragbde"][0]):
        raise SystemExit("the two arms' OOF molecules differ")
    out = {"molecules": len(ids), "metric_keys_missing_rows": int(mk.isna().sum())}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), (BOOT, len(ids)))
    for name, f in (("class2", lambda r: r["class2"]), ("class1", lambda r: r["class1"]), ("20/40/40", lambda r: MR.mix(r, "mostly new (20/40/40)"))):
        a, b = f(rr["fragbde"][1]), f(rr["base"][1])
        diff = a - b
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        out[name] = {"candidate": round(float(a.mean()), 4), "base": round(float(b.mean()), 4), "difference": round(float(diff.mean()), 4),
                     "ci95": [round(float(lo), 4), round(float(hi), 4)]}
    return out


def gain_share() -> dict:
    t = json.loads((WORK / "fit_fragbde" / "training.json").read_text())
    g = t.get("total_gain")
    if not g:
        return {"note": "no total_gain recorded"}
    tot = sum(g.values())
    ours = {k: v for k, v in g.items() if k.startswith("fragbde_")}
    top = sorted(ours.items(), key=lambda x: -x[1])
    return {"share": round(sum(ours.values()) / tot, 4), "features_used": len(ours),
            "by_column": {k: round(v / tot, 4) for k, v in top},
            "rank_of_best_column": 1 + sum(1 for v in g.values() if v > (top[0][1] if top else 0))}


def report() -> None:
    from rankers import realistic as R
    doc = {"git_commit": git_commit(), "preregistration": "results/rankers/fragbde/PREREGISTRATION_STAGE2.md",
           "status": "user-directed stage 2, outside the original pre-registration, exploratory",
           "basecheck": json.loads((WORK / "basecheck.json").read_text())["identical"]}
    cand, base = latest_run(CANDIDATE_RUN), base_run()
    doc["runs"] = {"candidate": cand["_path"], "base": base["_path"]}
    doc["comparisons"] = {
        "candidate_vs_champion": comparison(result_of(artifact(cand, "evaluate") / "evaluation")),
        "base_vs_champion": comparison(result_of(artifact(base, "evaluate") / "evaluation")),
        "candidate_vs_base": comparison(result_of(WORK / "cross" / "evaluation")),
    }
    for arm in ("base", "fragbde"):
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
    L = ["# en-bondcut stage 2 (user-directed, exploratory; tier-1 dev, dev-v2-top300 policy)", "", f"Commit {doc['git_commit']}.", "",
         "| comparison | class1 refs | class2 A | class2 B | regrouped kept | regrouped resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in doc["comparisons"].items():
        b = c["expected_board"]["kept"]
        board = [f"{b[k]['delta']:+.4f} [{b[k]['ci95'][0]:+.4f}, {b[k]['ci95'][1]:+.4f}]" if b.get(k) else "n/a" for k in ("0", "0.1", "0.2", "0.3")]
        L.append(f"| {name} | " + " | ".join(cell(c["groups"][g]["paired"]) for g in GROUPS) + " | " + " | ".join(board) + " |")
    L += ["", "Board with the mean regrouped term (kept and resampled), p2B 0.2: " +
          ", ".join(f"{n} {c['expected_board']['mean'].get('0.2')}" for n, c in doc["comparisons"].items()), "",
          f"Tier 2 out of fold, candidate against base: {json.dumps(doc['tier2_out_of_fold_candidate_vs_base'])}", "",
          f"Trees' total-gain share of fragbde's columns: {json.dumps(doc['gain'])}", "",
          f"Fits: base {json.dumps(doc['fit_base'])}; candidate {json.dumps(doc['fit_fragbde'])}", "",
          f"Verdict: {json.dumps(doc['verdict'])}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("basecheck", "cross", "report"))
    a = ap.parse_args()
    {"basecheck": basecheck, "cross": cross, "report": report}[a.what]()


if __name__ == "__main__":
    main()
